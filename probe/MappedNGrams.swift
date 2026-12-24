import Darwin
import Foundation
import MLX

// Specific to the staged text checkpoint. All mappings are private and read-only.
// Compressed rows are copied into MLX arrays before their backing pages can be evicted.
final class NGramShard {
    static let rows = 1_250_028
    static let prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_"
    let base: UnsafeMutableRawPointer
    let count: Int
    let weights: UnsafeRawPointer
    let scales: UnsafeRawPointer
    let factor: Float

    init(_ dir: URL, _ i: Int) throws {
        let name = Self.prefix + String(i) + ".weight"
        let f = try FileHandle(forReadingFrom: dir.appendingPathComponent(name + ".safetensors"))
        defer { try? f.close() }
        let size = Int(try f.seekToEnd())
        try f.seek(toOffset: 0)
        let n = Int(try f.read(upToCount: 8)!.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) })
        precondition(n > 0 && n < 65536)
        let header = try JSONSerialization.jsonObject(with: f.read(upToCount: n)!) as! [String: Any]
        let rows = Self.rows
        func offset(_ suffix: String, _ dtype: String, _ shape: [Int], _ length: Int) -> Int {
            let h = header[name + suffix] as! [String: Any]
            let offsets = h["data_offsets"] as! [Int]
            precondition(h["dtype"] as? String == dtype && h["shape"] as? [Int] == shape)
            precondition(offsets[0] >= 0 && offsets[1] - offsets[0] == length && 8+n+offsets[1] <= size)
            return 8 + n + offsets[0]
        }
        let w = offset("", "U32", [rows, 16], rows * 64)
        let s = offset(".scale", "U8", [rows, 8], rows * 8)
        let g = offset(".global_scale", "F32", [], 4)
        let address = mmap(nil, size, PROT_READ, MAP_PRIVATE, f.fileDescriptor, 0)
        guard let address, address != MAP_FAILED else { throw POSIXError(.ENOMEM) }
        base = address
        count = size
        weights = UnsafeRawPointer(address + w)
        scales = UnsafeRawPointer(address + s)
        factor = address.loadUnaligned(fromByteOffset: g, as: Float.self)
        precondition(factor.isFinite && factor > 0)
    }

    deinit { munmap(base, count) }
}

final class MappedNGrams {
    let shards: [NGramShard]

    init(_ dir: URL) throws {
        shards = try (0..<128).map { try NGramShard(dir, $0) }
    }

    func lookup(_ globalRows: MLXArray, _ factors: MLXArray) -> MLXArray {
        precondition(globalRows.ndim == 3 && globalRows.dim(2) == 16)
        let ids = globalRows.asType(.int64).asArray(Int64.self)
        let n = ids.count
        var words = [UInt32](repeating: 0, count: n * 16)
        var scales = [UInt8](repeating: 0, count: n * 8)
        var indexes = [Int32](repeating: 0, count: n)
        words.withUnsafeMutableBytes { w in
            scales.withUnsafeMutableBytes { s in
                for (i, id) in ids.enumerated() {
                    precondition(id >= 0 && id < 128 * NGramShard.rows)
                    let (bank, row) = Int(id).quotientAndRemainder(dividingBy: NGramShard.rows)
                    let source = shards[bank]
                    indexes[i] = Int32(bank)
                    memcpy(w.baseAddress! + 64*i, source.weights + 64*row, 64)
                    memcpy(s.baseAddress! + 8*i, source.scales + 8*row, 8)
                }
            }
        }
        let rows = dequantized(MLXArray(words).reshaped(n, 16),
            scales: MLXArray(scales).reshaped(n, 8), biases: nil, groupSize: 16, bits: 4, mode: .nvfp4)
        let scaled = (rows * factors[MLXArray(indexes)].reshaped(n, 1)).asType(rows.dtype)
        return scaled.reshaped(globalRows.dim(0), globalRows.dim(1), 2048)
    }
}
