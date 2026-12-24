// Isolated experiment for the pinned, text-only Ollama Qwen4 35B checkpoint.
import Foundation
import MLX
import MLXNN
import MLXLLM
import MLXLMCommon

let dir = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
let task = CommandLine.arguments[2]
let start = Date()
func log(_ msg: String) {
    let text = String(format: "%.1fs  %.2f GiB peak  ", -start.timeIntervalSinceNow,
                      Double(Memory.peakMemory) / 1073741824) + msg + "\n"
    FileHandle.standardError.write(Data(text.utf8))
}
func read<T: Decodable>(_ name: String, _ type: T.Type) throws -> T {
    try JSONDecoder().decode(type, from: Data(contentsOf: dir.appendingPathComponent(name + ".json")))
}
func testScales() throws {
    let references = try read("ref", [String: [Float]].self)
    precondition(references.count == 3)
    for key in references.keys.sorted() {
        let a = try loadArrays(url: dir.appendingPathComponent(key + ".safetensors"))
        let w = a[key]!, scales = a[key + ".scale"]!, g = a[key + ".global_scale"]!
        let out: MLXArray
        if w.ndim == 3 {
            let x = MLXArray([Float(1)] + [Float](repeating: 0, count: 511)).reshaped(1, 1, 512)
            let ids = MLXArray([UInt32(0), 1, 137, 255])
            out = gatherQuantizedMM(x.asType(.bfloat16), w, scales: scales, rhsIndices: ids,
                groupSize: 16, bits: 4, mode: .nvfp4, globalScale: g * 2688)[0..., 0, 0]
        } else {
            let ids = MLXArray([Int32(0), 1, 17])
            let rows = dequantized(w[ids], scales: scales[ids], biases: nil,
                groupSize: 16, bits: 4, mode: .nvfp4)
            out = (rows * g).asType(rows.dtype)[0..., 0]
        }
        let values = out.asType(.float32).asArray(Float.self)
        log("\(key) \(values)")
        precondition(values.count == references[key]!.count)
        for (v, r) in zip(values, references[key]!) {
            precondition(r != 0 && abs(v - r) < 0.005 * abs(r), "NVFP4 scale mismatch")
        }
    }
}
func loadModel() throws -> Qwen4ExpModel {
    let mapped = !CommandLine.arguments.contains("--resident")
    var shards = [Int: MLXArray]()
    if mapped {
        let table = try MappedNGrams(dir)
        RoomTrace.lookup = table.lookup
        for (index, part) in table.shards.enumerated() {
            shards[index] = MLXArray([part.factor])
        }
        log("mapped 128 n-gram shards read-only")
    }
    let model = Qwen4ExpModel(try read("config", Qwen4ExpConfiguration.self))
    var weights = [String: MLXArray]()
    var banks = 0
    let urls = try FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)
    for url in urls where url.pathExtension == "safetensors" {
        if mapped && url.lastPathComponent.hasPrefix(NGramShard.prefix) { continue }
        for (raw, original) in try loadArrays(url: url) {
            var key = raw.replacingOccurrences(of: ".weight.scale", with: ".scales")
                .replacingOccurrences(of: ".weight.global_scale", with: ".global_scale")
                .replacingOccurrences(of: ".mlp.experts.", with: ".mlp.switch_mlp.")
            var v = original
            if key.hasSuffix(".global_scale") {
                if let range = key.range(of: ".ngram_embedding.shard_") {
                    let i = Int(key[range.upperBound...].prefix(while: { $0.isNumber }))!
                    precondition(shards.updateValue(v.reshaped(1), forKey: i) == nil)
                    continue
                }
                precondition(key.contains(".switch_mlp.") && v.shape == [256])
                v = v * 2688
                banks += 1
            }
            if key.contains(".switch_mlp.gate_up_proj.") {
                let gate = key.replacingOccurrences(of: ".gate_up_proj.", with: ".gate_proj.")
                key = key.replacingOccurrences(of: ".gate_up_proj.", with: ".up_proj.")
                if v.ndim == 3 {
                    precondition(v.dim(1) == 1024)
                    weights[gate] = v[0..., ..<512, 0...].contiguous()
                    v = v[0..., 512..., 0...].contiguous()
                } else {
                    precondition(v.shape == [256])
                    weights[gate] = v
                }
            }
            precondition(weights.updateValue(v, forKey: key) == nil)
        }
    }
    precondition(shards.count == 128 && banks == 80)
    weights["model.language_model.layers.1.ple.ple_embedding.shard_scales"] =
        concatenated((0..<128).map { shards[$0]! })
    weights = try model.sanitize(weights: weights)
    let unpack = task == "unpack"
    if unpack {
        let keys = weights.keys.filter { $0.hasSuffix(".scales") && !$0.contains(".switch_mlp.") && !$0.contains(".ngram_embedding.") }
        precondition(keys.count == 385)
        for key in keys {
            let name = String(key.dropLast(7)) + ".weight"
            let scales = weights.removeValue(forKey: key)!
            weights[name] = dequantized(weights[name]!, scales: scales, biases: nil,
                groupSize: 32, bits: 8, mode: .mxfp8, dtype: .bfloat16)
        }
    }
    var nv = 0, mx = 0
    quantize(model: model) { path, _ -> (groupSize: Int, bits: Int, mode: QuantizationMode)? in
        guard weights[path + ".scales"] != nil else { return nil }
        if path.contains(".switch_mlp.") || path.contains(".ngram_embedding.") {
            nv += 1
            return (16, 4, .nvfp4)
        }
        mx += 1
        return (32, 8, .mxfp8)
    }
    log("quantized layers nvfp4=\(nv), mxfp8=\(mx)")
    precondition(nv == (mapped ? 120 : 136) && mx == (unpack ? 0 : 385))
    try model.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
    model.train(false)
    try model.prepare()
    return model
}
func run(_ model: Qwen4ExpModel, name: String, seed: UInt64) throws {
    let ids = try read(name, [Int32].self)
    let cache = try model.newCache(parameters: nil)
    func forward(_ input: [Int32]) -> MLXArray {
        let tokens = MLXArray(input).reshaped(1, -1)
        return model.nextTokenLogits(.init(tokens: tokens), cache: cache, state: nil)
            .logits[0, -1, 0...].asType(.float32)
    }
    var logits = MLXArray(Float(0))
    MLXRandom.seed(seed)
    let forced = ["fixed", "unpack", "trace", "matrix"].contains(task)
    let chunk = forced ? [512, 512, 64, 4, 8, 9, 16, 8, 8][Int(seed)] : (task == "short" ? 4 : 512)
    for i in stride(from: 0, to: ids.count, by: chunk) {
        let end = min(ids.count, i + chunk)
        logits = forward(Array(ids[i..<end]))
        eval(logits, cache)
        if end == ids.count || end == 512 || end % 8192 == 0 { log("prefill \(end)/\(ids.count)") }
    }
    if task == "digit" {
        // The entire fixed continuation is already in the tokenized prompt.
        let top = argSort(-logits)[..<20]
        let lp = logSoftmax(logits, axis: -1)
        let data: [String: Any] = ["input": ids.count, "peak": Memory.peakMemory,
            "elapsed": -start.timeIntervalSinceNow, "ids": top.asArray(UInt32.self),
            "logprobs": lp[top].asArray(Float.self), "two": lp[17].item(Float.self),
            "four": lp[19].item(Float.self), "gap": (logits[17] - logits[19]).item(Float.self)]
        print(String(decoding: try JSONSerialization.data(withJSONObject: data), as: UTF8.self))
        return
    }
    if forced {
        // Close the thinking block, supply a JSON prefix and ask for the next digit.
        // Same input, checked once as a chunk and once as single-token decode.
        let prefix: [Int32] = [248069, 4754, 306, 3147, 49, 18, 2129, 927, 763]
        if seed == 0 || seed == 7 {
            if task == "trace" { RoomTrace.rows = [] }
            logits = forward(prefix)
        }
        else if seed == 8 {
            logits = forward(Array(prefix.prefix(8)))
            eval(logits, cache)
            if task == "trace" { RoomTrace.rows = [] }
            logits = forward([prefix[8]])
        }
        else { for id in prefix { logits = forward([id]); eval(logits, cache) } }
        if let rows = RoomTrace.rows {
            precondition(rows.count == 40)
            let filename = "step-\(seed).npy"
            try MLX.save(array: stacked(rows), url: dir.appendingPathComponent(filename))
            RoomTrace.rows = nil
        }
        let p = softmax(logits, axis: -1)
        let top = argSort(-logits)[..<5]
        let data: [String: Any] = ["step": seed, "ids": top.asArray(UInt32.self),
            "probs": p[top].asArray(Float.self), "two": p[17].item(Float.self),
            "three": p[18].item(Float.self)]
        print(String(decoding: try JSONSerialization.data(withJSONObject: data), as: UTF8.self))
        return
    }
    var histogram = [Int32: Int]()
    var visible = [Int32]()
    var closed = false, count = 0, finish = "length"
    let cap = name == "short" ? 1024 : 5825
    for _ in 0..<cap {
        let top = argPartition(-logits, kth: 19, axis: -1)[..<20]
        let pick = MLXRandom.categorical(logits[top] / Float(0.3))
        let id = top[pick].item(Int32.self)
        count += 1
        histogram[id, default: 0] += 1
        if count % 128 == 0 { log("generated \(count), distinct \(histogram.count), most frequent \(histogram.values.max()!), closed \(closed)") }
        if id == 248046 || id == 248044 { finish = "stop"; break }
        if closed { visible.append(id) }
        if id == 248069 { closed = true }
        logits = forward([id])
    }
    let report: [String: Any] = ["case": name, "seed": seed, "input": ids.count, "count": count,
        "closed": closed, "visible": visible, "finish": finish, "peak": Memory.peakMemory,
        "elapsed": -start.timeIntervalSinceNow]
    print(String(decoding: try JSONSerialization.data(withJSONObject: report), as: UTF8.self))
}
Memory.cacheLimit = 512 * 1024 * 1024
try testScales()
log("scale check passed")
#if LOCAL_QWEN_SERVER
precondition(task == "serve")
try serve(try loadModel())
#else
if task != "scales" {
    precondition(["load", "short", "long", "fixed", "unpack", "trace", "matrix", "wide", "digit"].contains(task))
    let model = try loadModel()
    log("strict checkpoint accepted")
    eval(model)
    Memory.clearCache()
    log("weights materialized")
    if task == "trace" || task == "matrix" {
        let steps: [UInt64] = task == "trace" ? [7, 8] : [0, 1, 2, 5, 6]
        for step in steps { try run(model, name: "short", seed: step) }
    } else if ["fixed", "unpack"].contains(task) {
        for step in (task == "unpack" ? [0, 1, 5, 4] : [4, 7, 8]) { try run(model, name: "short", seed: UInt64(step)) }
    } else if task == "digit" {
        try run(model, name: CommandLine.arguments[3] + "-digit", seed: 0)
    } else if task != "load" {
        try run(model, name: task == "wide" ? "short" : task, seed: UInt64(CommandLine.arguments[3])!)
    }
}
#endif
