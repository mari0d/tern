"""Check bit for bit that the two-row MXFP8 kernel reduces each row as the single-row kernel does.

Builds a temporary release worker with a self-test request. For every MXFP8 projection in the
model, it multiplies random BF16 input pairs three ways: with the two-row verification kernel,
with stock qmv_wide, and one row at a time with the single-row kernel used by ordinary decoding.
It counts output values that differ from the single-row results. The two-row kernel must have
none. Stock qmv_wide is a positive control: it sums in another order, so some of its values
should differ, which shows the test can detect a change in order.
"""
import json
from pathlib import Path
import tempfile

from common import RUNTIME, process, require

SELFTEST = '''
private func pairKernelSelfTest(_ model: Qwen4ExpModel, trials: Int) throws {
    let layers = model.modules().compactMap { $0 as? QuantizedLinear }.filter { $0.mode == .mxfp8 }
    var rows = [[String: Any]]()
    for (index, layer) in layers.enumerated() {
        let k = layer.scales.dim(-1) * layer.groupSize
        var pair = 0, wide = 0, values = 0
        for trial in 0 ..< trials {
            let key = MLXRandom.key(UInt64(index * 1_000 + trial))
            let x = MLXRandom.normal([1, 2, k], key: key).asType(.bfloat16)
            eval(x)
            tern_set_verifying(1)
            let twoRow = layer(x)
            eval(twoRow)
            tern_set_verifying(0)
            let stock = layer(x)
            eval(stock)
            let first = layer(x[0..., 0 ..< 1, 0...])
            let second = layer(x[0..., 1 ..< 2, 0...])
            let single = concatenated([first, second], axis: 1).asType(.float32)
            eval(single)
            pair += (twoRow.asType(.float32) .!= single).sum().item(Int.self)
            wide += (stock.asType(.float32) .!= single).sum().item(Int.self)
            values += single.size
        }
        rows.append(["layer": index, "k": k, "n": layer.scales.dim(0), "values": values,
                     "pair_mismatches": pair, "wide_mismatches": wide])
    }
    try event(["finish": "selftest", "layers": rows])
}
'''


def change(src, old, new):
    require(src.count(old) == 1, 'Unexpected patched source: '+old)
    return src.replace(old, new)


def selftest_binary(folder):
    from build_release import link, prepare as prepare_source
    prepare_source(folder)
    w = (folder/'Worker.swift').read_text()
    w = change(w, 'let verify: Bool?', 'let verify: Bool?\n    let selftest: Int?')
    w = change(w, '        if request.speculative == true && drafter == nil { drafter = try loadDrafter(model) }',
               '''        if let trials = request.selftest {
            try pairKernelSelfTest(model, trials: trials)
            continue
        }
        if request.speculative == true && drafter == nil { drafter = try loadDrafter(model) }''')
    (folder/'Worker.swift').write_text(w+SELFTEST)
    (folder/'mlx.metallib').symlink_to(RUNTIME/'mlx.metallib')
    return link(folder)


def main(dest, trials):
    with tempfile.TemporaryDirectory(dir=RUNTIME) as tmp:
        folder = Path(tmp)
        with process(folder, selftest_binary(folder)) as proc:
            proc.stdin.write(json.dumps(dict(tokens=[1], limit=1, seed=0, temperature=0, topK=1,
                                             thinking=False, selftest=trials)).encode()+b'\n')
            proc.stdin.flush()
            event = json.loads(proc.stdout.readline())
    rows = event['layers']
    (dest/'layers.json').write_text(json.dumps(rows, indent=1)+'\n')
    values = sum(r['values'] for r in rows)
    pair = sum(r['pair_mismatches'] for r in rows)
    wide = sum(r['wide_mismatches'] for r in rows)
    shapes = sorted({(r['n'], r['k']) for r in rows})
    print(f'{len(rows)} MXFP8 projections, {len(shapes)} shapes, {trials} input pairs each, {values} output values')
    print(f'two-row kernel: {pair} values differ from single-row decoding')
    print(f'stock qmv_wide (control): {wide} values differ in '
          f'{sum(r["wide_mismatches"] > 0 for r in rows)} projections')
    require(wide > 0, 'Control found no differences; the test cannot detect a change in order')
    require(pair == 0, 'The two-row kernel changed a result')
    print('pair kernel check passed')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('out', type=Path, help='new directory for per-layer results')
    parser.add_argument('--trials', type=int, default=8, help='random input pairs per projection')
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    main(args.out, args.trials)
