import Foundation
import CryptoKit
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

private enum Sampler: String, Decodable {
    case native, ollama
}

// Ollama 0.40.21 (e0e73013), mlxrunner/sample and mlx/topk.go.
// One row with neutral penalties, top_p = 1 and min_p = 0.
private enum OllamaSampler {
    static func key(seed: UInt64, step: Int) -> MLXArray {
        // step starts at 1, corresponding to Ollama's draw counter plus one.
        var z = seed &+ (0x9e3779b97f4a7c15 &* UInt64(step))
        z = (z ^ (z >> 30)) &* 0xbf58476d1ce4e5b9
        z = (z ^ (z >> 27)) &* 0x94d049bb133111eb
        return MLXRandom.key(z ^ (z >> 31))
    }

    static func topK(_ logits: MLXArray, k: Int) -> MLXArray {
        let width = 2048
        let rows = logits.size / width
        let end = rows * width
        if rows == 0 || k >= width {
            return argPartition(-logits, kth: k - 1, axis: -1)[..<k]
        }
        // Retain the candidate order, including ties and the partial last chunk.
        let matrix = logits[..<end].reshaped(rows, width)
        let local = argPartition(-matrix, kth: k - 1, axis: -1)[0..., ..<k].asType(.int32)
        let offsets = MLXArray((0..<rows).map { Int32($0 * width) }).reshaped(rows, 1)
        var candidates = (local + offsets).reshaped(-1)
        if end < logits.size {
            candidates = concatenated([candidates, MLXArray((end..<logits.size).map(Int32.init))])
        }
        let winners = argPartition(-logits[candidates], kth: k - 1, axis: -1)[..<k]
        return candidates[winners]
    }

    static func draw(_ logits: MLXArray, k: Int, temperature: Float, seed: UInt64, step: Int) -> Int32 {
        let ids = topK(logits, k: k)
        let probs = softmax(logits[ids] / temperature, precise: true)
        let floor = Float(1e-20)
        let normalized = probs / maximum(sum(probs), floor)
        let scores = which(normalized .<= 0, MLXArray(-Float.infinity), MLX.log(maximum(normalized, floor)))
        let pick = MLXRandom.categorical(scores, key: key(seed: seed, step: step))
        return ids[pick].item(Int32.self)
    }
}

private struct Request: Decodable {
    let sampler: Sampler?
    let speculative: Bool?
    let tokens: [Int32]
    let limit: Int
    let seed: UInt64
    let temperature: Float
    let topK: Int
    let thinking: Bool
    // After this many thinking tokens, thinkingClose is fed in the model's place and the answer starts.
    let thinkingBudget: Int?
    let thinkingClose: [Int32]?
    let cacheSession: String?
    let sharedTokens: Int?
    // A saved checkpoint of this prompt's first loadTokens tokens. The server compared them.
    let load: String?
    let loadTokens: Int?
    let verify: Bool?
    let side: Bool?
}

// One live timeline. Store the recurrent state at a chunk boundary and trim
// the attention and index caches back to that boundary on the next match.
private struct Prefix {
    static let chunk = 512
    let session: String
    let tokens: [Int32]
    let storage: KVCacheStorage
    let checkpoint: KVCacheStorage.Checkpoint
    let streams: [MLXArray]

    func matches(_ request: Request) -> Bool {
        request.cacheSession == session && request.tokens.count > tokens.count
            && (request.speculative != true || !streams.isEmpty)
            && checkpoint.processedTokenCount == tokens.count
            && request.tokens.starts(with: tokens)
    }
}

private struct Command: Decodable {
    let save: String?
}

private enum DiskError: Error {
    case checkpoint, layers
}

// One file per layer, so saving copies a single layer at a time instead of the whole cache.
private func savePrefix(_ prefix: Prefix, to path: String) throws {
    guard prefix.storage.restore(prefix.checkpoint) else { throw DiskError.checkpoint }
    let folder = URL(fileURLWithPath: path, isDirectory: true)
    for (index, layer) in prefix.storage.cache.enumerated() {
        try savePromptCache(url: folder.appendingPathComponent("layer-\(index).safetensors"), cache: [layer])
        Memory.clearCache()
    }
    if !prefix.streams.isEmpty {
        let rows = Dictionary(uniqueKeysWithValues: prefix.streams.enumerated().map { (String($0), $1) })
        try save(arrays: rows, url: folder.appendingPathComponent("streams.safetensors"))
    }
}

private func loadPrefix(_ request: Request, session: String, count: Int, path: String,
                        layers: Int) throws -> Prefix {
    let folder = URL(fileURLWithPath: path, isDirectory: true)
    let cache = try (0 ..< layers).map { index -> KVCache in
        let layer = try loadPromptCacheSnapshot(url: folder.appendingPathComponent("layer-\(index).safetensors")).cache
        guard layer.count == 1 else { throw DiskError.layers }
        return layer[0]
    }
    var streams = [MLXArray]()
    let file = folder.appendingPathComponent("streams.safetensors")
    if FileManager.default.fileExists(atPath: file.path) {
        let rows = try loadArrays(url: file)
        streams = try (0 ..< rows.count).map {
            guard let row = rows[String($0)] else { throw DiskError.layers }
            return row
        }
        eval(streams)
    }
    let storage = KVCacheStorage(cache, plan: .disabled, processedTokenCount: count)
    guard let checkpoint = storage.checkpoint() else { throw DiskError.checkpoint }
    eval(checkpoint)
    return Prefix(session: session, tokens: Array(request.tokens[..<count]), storage: storage,
                  checkpoint: checkpoint, streams: streams)
}

// A checkpoint alone would trim the live timeline. Freeze an independent
// copy of every leaf before the first user turn, then fork it on each hit.
private struct SharedPrefix {
    let tokens: [Int32]
    let streams: [MLXArray]
    private let layers: [KVCache]

    init(ids: [Int32], storage: KVCacheStorage, streams: [MLXArray]) {
        self.streams = streams
        tokens = Array(ids.prefix(storage.processedTokenCount))
        layers = storage.cache.map { $0.copy() }
        eval(layers)
    }

    func fork() -> KVCacheStorage {
        let copy = layers.map { $0.copy() }
        eval(copy)
        return KVCacheStorage(copy, plan: .disabled, processedTokenCount: tokens.count)
    }
}

private enum DraftError: Error {
    case missingWeights, missingStreams, invalidPrefill, noToken, unsupportedSampler
}

private func loadDrafter(_ model: Qwen4ExpModel) throws -> Qwen4ExpMTPDraftModel {
    let head = Qwen4ExpMTPDraftModel(try read("config", Qwen4ExpConfiguration.self))
    let folder = dir.appendingPathComponent("mtp", isDirectory: true)
    var weights = [String: MLXArray]()
    for file in try FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)
        where file.pathExtension == "safetensors" {
        for (name, value) in try loadArrays(url: file) {
            guard name.hasPrefix("mtp."), weights.updateValue(value, forKey: name) == nil else {
                throw DraftError.missingWeights
            }
        }
    }
    let tensors = try head.sanitize(weights: weights)
    try head.update(parameters: ModuleParameters.unflattened(tensors), verify: [.all])
    head.train(false)
    try head.validateCompatibility(with: model)
    eval(head)
    return head
}

// MLX initializes Qwen4's stateful head from the full prompt, even after a KV hit.
// Supply Tern's already evaluated prefill once. MLX owns every subsequent forward,
// acceptance decision and one-position hybrid cache rewind.
private final class PreparedTarget: Module, Qwen4ExpMTPTarget, SpeculativeCacheRewindModel {
    let model: Qwen4ExpModel
    private var prompt: LMOutput?
    var qwen4ExpModel: Qwen4ExpModelInner { model.qwen4ExpModel }
    var qwen4ExpLMHead: Linear? { model.qwen4ExpLMHead }
    var maximumNativeTargetCacheRewind: Int { model.maximumNativeTargetCacheRewind }

    init(model: Qwen4ExpModel, logits: MLXArray, streams: [MLXArray]) {
        self.model = model
        let state = qwen4ExpMTPState(nil, streams: concatenated(streams, axis: 1))
        self.prompt = LMOutput(logits: logits.reshaped(1, 1, -1), state: state)
        super.init()
    }

    func prepare(_ input: LMInput, cache: [KVCache], state: LMOutput.State?,
                 prefill: PrefillParameters) throws -> PrepareResult {
        guard let prompt, state?[mtpEmitFlagKey] == true,
              prompt.state?[mtpLastHiddenStatesKey]?.dim(1) == input.text.tokens.size
        else { throw DraftError.invalidPrefill }
        self.prompt = nil
        return .logits(prompt)
    }

    func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
        model(input, cache: cache, state: state)
    }

    func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try model.newCache(parameters: parameters)
    }
}

private func event(_ values: [String: Any]) throws {
    var line = try JSONSerialization.data(withJSONObject: values)
    line.append(10)
    try FileHandle.standardOutput.write(contentsOf: line)
}

private func generate(_ request: Request, model: Qwen4ExpModel, drafter: Qwen4ExpMTPDraftModel?, prefix: inout Prefix?,
                      shared: inout SharedPrefix?) throws {
    let ids = request.tokens
    var streams = [MLXArray]()
    // Always recompute the last (possibly full) chunk for the next-token logits.
    let boundary = (ids.count - 1) / Prefix.chunk * Prefix.chunk
    // The adapter caps this at the end of the leading system turns.
    let eligible = request.cacheSession == nil ? 0 : max(0, request.sharedTokens ?? 0)
    let shareAt = min(boundary, 7 * Prefix.chunk, eligible / Prefix.chunk * Prefix.chunk)
    let storage: KVCacheStorage
    var outcome = request.cacheSession == nil ? "off" : (boundary == 0 ? "short" : "miss")
    var restored = "hit"
    if let path = request.load, let count = request.loadTokens, let session = request.cacheSession,
        prefix?.matches(request) != true, count <= boundary {
        // Free the other conversation before reading this one.
        prefix = nil
        Memory.clearCache()
        if let saved = try? loadPrefix(request, session: session, count: count, path: path,
                                       layers: try model.newCache(parameters: nil).count),
            saved.matches(request)
        {
            prefix = saved
            restored = "disk"
        }
    }
    if let previous = prefix, previous.matches(request),
        previous.storage.restore(previous.checkpoint)
    {
        storage = previous.storage
        if drafter != nil { streams = previous.streams }
        outcome = restored
    } else {
        prefix = nil
        if let snapshot = shared, shareAt >= snapshot.tokens.count,
            drafter == nil || !snapshot.streams.isEmpty,
            ids.starts(with: snapshot.tokens)
        {
            storage = snapshot.fork()
            if drafter != nil { streams = snapshot.streams }
            outcome = "shared"
        } else {
            if shareAt > 0 { shared = nil }
            storage = KVCacheStorage(try model.newCache(parameters: nil), plan: .disabled)
        }
    }
    let reused = storage.processedTokenCount
    func savePrivate() {
        guard let session = request.cacheSession else { return }
        if let checkpoint = storage.checkpoint() {
            eval(checkpoint)
            prefix = Prefix(session: session, tokens: Array(ids[..<boundary]),
                            storage: storage, checkpoint: checkpoint, streams: streams)
        } else {
            prefix = nil
            outcome = "unsupported"
        }
    }
    // A shared hit can land exactly at the final private checkpoint.
    if outcome == "shared" && reused == boundary { savePrivate() }
    try event(["processed": reused, "cached": reused, "cache_result": outcome])
    var active = storage
    func forward(_ ids: [Int32]) -> MLXArray {
        let tokens = MLXArray(ids).reshaped(1, -1)
        let result = model.nextTokenLogits(.init(tokens: tokens), cache: active.cache, state: nil)
            .logits[0, -1, 0...].asType(.float32)
        active.commitProcessedTokens(ids.count)
        return result
    }
    let sampler = request.sampler ?? .native
    if sampler == .native { MLXRandom.seed(request.seed) }
    var logits = MLXArray(Float(0))
    let prefillStart = Date()
    for i in stride(from: reused, to: ids.count, by: Prefix.chunk) {
        let end = min(ids.count, i + Prefix.chunk)
        if drafter != nil {
            var state = LMOutput.State()
            state[mtpEmitFlagKey] = true
            // Preserve the reference projection's row count. Qwen4's MTP
            // prepare projects just the last row and can change rounding.
            let tokens = MLXArray(Array(ids[i..<end])).reshaped(1, -1)
            let output = model(.init(tokens: tokens), cache: storage.cache, state: state)
            guard let rows = output.state?[mtpLastHiddenStatesKey], rows.dim(1) == end - i
            else { throw DraftError.missingStreams }
            streams.append(rows)
            logits = output.logits[0, -1, 0...].asType(.float32)
            storage.commitProcessedTokens(end - i)
            eval(rows, logits, storage.cache)
        } else {
            logits = forward(Array(ids[i..<end]))
            eval(logits, storage.cache)
        }
        if end == shareAt {
            shared = SharedPrefix(ids: ids, storage: storage, streams: streams)
        }
        if end == boundary { savePrivate() }
        try event(["processed": end])
    }
    var iterator: MTPSpeculativeTokenIterator?
    if let drafter {
        let greedy = request.temperature == 0 || request.topK == 1
        guard greedy || sampler == .native else { throw DraftError.unsupportedSampler }
        let parameters = GenerateParameters(maxTokens: request.limit,
            temperature: greedy ? 0 : request.temperature, topK: request.topK, seed: request.seed)
        // The iterator accounts for the complete prompt returned by PreparedTarget
        // exactly once. Reuse the physical leaves and transfer the checkpoint to
        // the iterator's timeline before any verification rounds can mutate it.
        let timeline = KVCacheStorage(storage.cache, plan: .disabled, processedTokenCount: 0)
        iterator = try MTPSpeculativeTokenIterator(input: LMInput(tokens: MLXArray(ids)),
            mainModel: PreparedTarget(model: model, logits: logits, streams: streams),
            drafter: drafter, mainCacheStorage: timeline, parameters: parameters, blockSize: 2)
        guard timeline.processedTokenCount == ids.count else { throw DraftError.invalidPrefill }
        active = timeline
        if let saved = prefix {
            prefix = Prefix(session: saved.session, tokens: saved.tokens, storage: timeline,
                            checkpoint: saved.checkpoint, streams: saved.streams)
        }
        streams.removeAll()
    }
    var metrics: [String: Any] = [
        "speculative": iterator != nil,
        "sampler": sampler.rawValue, "cached": reused, "cache_result": outcome, "saved": prefix?.tokens.count ?? 0,
        "shared_saved": shareAt > 0 ? (shared?.tokens.count ?? 0) : 0,
        "prefill_seconds": -prefillStart.timeIntervalSinceNow,
    ]
    if request.verify == true {
        // Optional equality check of the full, unfiltered next-token scores.
        let digest = logits.asArray(Float.self).withUnsafeBytes { SHA256.hash(data: $0) }
        metrics["logits_sha256"] = digest.map { String(format: "%02x", $0) }.joined()
    }
    var thinking = request.thinking
    var hidden = 0
    var emitted = [Int32]()
    var forced = 0
    func settleDrafting() {
        guard let drafted = iterator else { return }
        metrics["draft_proposed"] = drafted.proposedCount
        metrics["draft_accepted"] = drafted.acceptedCount
        metrics["draft_fallback"] = drafted.passthroughReason
        // No generated state is reused. The next private hit restores
        // the prompt checkpoint, including all recurrent leaves.
        discardSpeculativePromptCacheCheckpoints(active.cache)
        iterator = nil
    }
    let decodeStart = Date()
    for step in 1...request.limit {
        let id: Int32
        if iterator != nil {
            guard let token = iterator?.next() else { throw DraftError.noToken }
            iterator?.recordEmittedToken(token)
            id = Int32(token)
        } else if request.temperature == 0 || request.topK == 1 {
            id = argMax(logits).item(Int32.self)
        } else if sampler == .ollama {
            id = OllamaSampler.draw(logits, k: request.topK, temperature: request.temperature,
                                   seed: request.seed, step: step)
        } else {
            let k = request.topK
            let top = argPartition(-logits, kth: k - 1, axis: -1)[..<k]
            let pick = MLXRandom.categorical(logits[top] / request.temperature)
            id = top[pick].item(Int32.self)
        }
        let end = id == 248046 || id == 248044
        if !end {
            if id == 248068 { thinking = true }
            if thinking || id == 248069 {
                hidden += 1
                if id == 248069 { thinking = false }
                if hidden % 32 == 0 { try event(["thinking_tokens": hidden]) }
            } else {
                try event(["token": id])
            }
        }
        if end || step + forced >= request.limit {
            settleDrafting()
            metrics["finish"] = end ? "stop" : "length"
            metrics["count"] = step + forced
            metrics["thinking_capped"] = forced > 0
            metrics["decode_seconds"] = -decodeStart.timeIntervalSinceNow
            metrics["reasoning"] = hidden
            metrics["peak_bytes"] = Memory.peakMemory
            try event(metrics)
            return
        }
        emitted.append(id)
        // The cache can hold a drafted token that is not emitted yet. Then wait for the next step.
        if let budget = request.thinkingBudget, let close = request.thinkingClose,
            thinking, forced == 0, hidden >= budget, step + close.count < request.limit,
            active.processedTokenCount <= ids.count + step
        {
            let unread = emitted[(active.processedTokenCount - ids.count)...]
            settleDrafting()
            // Read generated tokens one at a time, as ordinary decoding does. Drafting may have read the
            // last one already, and a different grouping rounds differently.
            for token in unread { _ = forward([token]) }
            logits = forward(close)
            forced = close.count
            hidden += forced
            thinking = false
        } else if iterator == nil {
            logits = forward([id])
        }
    }
}

func serve(_ model: Qwen4ExpModel) throws {
    eval(model)
    Memory.clearCache()
    try event(["ready": true, "supports_speculative": true])
    var prefix: Prefix?
    var shared: SharedPrefix?
    var drafter: Qwen4ExpMTPDraftModel?
    // A second, small pair of caches. Forced tool calls use it, so they leave the main conversation alone.
    var sidePrefix: Prefix?
    var sideShared: SharedPrefix?
    while let line = readLine() {
        let request = try JSONDecoder().decode(Request.self, from: Data(line.utf8))
        if request.speculative == true && drafter == nil { drafter = try loadDrafter(model) }
        let side = request.side == true
        if side { swap(&prefix, &sidePrefix); swap(&shared, &sideShared) }
        try generate(request, model: model, drafter: request.speculative == true ? drafter : nil,
                     prefix: &prefix, shared: &shared)
        if side { swap(&prefix, &sidePrefix); swap(&shared, &sideShared) }
        Memory.clearCache()
    }
}
