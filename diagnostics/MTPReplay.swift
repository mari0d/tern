// Only inserted into the temporary trace executable. Each score digest covers
// every float32 logit in vocabulary order, before argmax or normalization.
private func logRows(_ input: MLXArray, _ output: MLXArray) {
    let ids = input.asArray(Int32.self)
    let scores = output.reshaped(ids.count, -1).asType(.float32)
    var rows = [[String: Any]]()
    for i in ids.indices {
        let row = scores[i]
        let top = argPartition(-row, kth: 1, axis: -1)[..<2]
        let digest = row.asArray(Float.self).withUnsafeBytes { SHA256.hash(data: $0) }
        rows.append(["sha": digest.map { String(format: "%02x", $0) }.joined(),
                     "argmax": argMax(row).item(Int32.self),
                     "ids": top.asArray(Int32.self), "scores": row[top].asArray(Float.self)])
    }
    try! event(["inputs": ids, "rows": rows])
}

// Positive IDs are committed. A negative final value encodes a discarded
// lookahead ID as -(id+1). Only the ordinary target is evaluated here.
private func replay(_ groups: [[Int32]], model: Qwen4ExpModel, storage: KVCacheStorage) throws {
    for group in groups {
        let trim = group.last! < 0
        let tokens = MLXArray(group.map { $0 < 0 ? -1 - $0 : $0 }).reshaped(1, -1)
        discardSpeculativePromptCacheCheckpoints(storage.cache)
        var state = LMOutput.State()
        state[mtpEmitFlagKey] = true
        if group.count == 2 { state[mtpCacheCheckpointIndexKey] = 1 }
        let output = model(.init(tokens: tokens), cache: storage.cache, state: state)
        logRows(tokens, output.logits)
        if trim {
            guard rewindSpeculativePromptCache(storage.cache, numTokens: 1) == 1
            else { throw DraftError.invalidPrefill }
        }
        storage.commitProcessedTokens(group.count - (trim ? 1 : 0))
    }
    try event(["finish": "replayed", "processed": storage.processedTokenCount])
}
