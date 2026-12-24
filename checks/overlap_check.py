"""Measure GPU idle time between ordinary decode steps, and what overlapping CPU and GPU work recovers.

The ordinary greedy loop reads each token with .item(), which waits for the GPU, and only then
builds the next step's graph while the GPU waits. This builds a temporary worker with two
switches per request. Timing splits each step into graph building (GPU idle unless pipelined)
and waiting for the result. pipeline=true keeps the chosen token on the GPU, builds and launches
step n+1 from it with asyncEval, and only then reads token n. The arithmetic is unchanged, so the
tokens must match. Runs alternate on cache hits after one prefill per prompt.
"""
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import median
import tempfile

from common import RUNTIME, prepare, process, request, require, tokenizer, wait_ready
from decode_scaling import LIMIT, body

FORWARD_ARRAY = '''
    // A lazy token from argMax, so the next step can be built before it is read.
    func forwardArray(_ token: MLXArray) -> MLXArray {
        let tokens = token.asType(.int32).reshaped(1, 1)
        let result = model.nextTokenLogits(.init(tokens: tokens), cache: storage.cache, state: nil)
            .logits[0, -1, 0...].asType(.float32)
        storage.commitProcessedTokens(1)
        return result
    }
    let sampler = request.sampler ?? .native'''

PIPELINED = '''        } else if pipelined {
            let token = pending ?? argMax(logits)
            let built = Date()
            let nextLogits = forwardArray(token)
            let nextToken = argMax(nextLogits)
            asyncEval(nextToken)
            buildSeconds += -built.timeIntervalSinceNow
            let waited = Date()
            id = token.item(Int32.self)
            waitSeconds += -waited.timeIntervalSinceNow
            pending = nextToken
            logits = nextLogits
        } else if request.temperature == 0 || request.topK == 1 {
            // asyncEval returns once the step is encoded; nothing else is queued here.
            let token = argMax(logits)
            let encoded = Date()
            let encodedCPU = processCPUSeconds()
            asyncEval(token)
            encodeSeconds += -encoded.timeIntervalSinceNow
            encodeCPUSeconds += processCPUSeconds() - encodedCPU
            let waited = Date()
            id = token.item(Int32.self)
            waitSeconds += -waited.timeIntervalSinceNow'''


def change(src, old, new):
    require(src.count(old) == 1, 'Unexpected patched source: '+old)
    return src.replace(old, new)


def overlap_binary(folder):
    from build_release import link, prepare as prepare_source
    prepare_source(folder)
    w = (folder/'Worker.swift').read_text()
    w = change(w, 'let verify: Bool?', 'let verify: Bool?\n    let pipeline: Bool?')
    w = change(w, '    let sampler = request.sampler ?? .native', FORWARD_ARRAY)
    w = change(w, '    let decodeStart = Date()', '''    let decodeStart = Date()
    var buildSeconds = 0.0, waitSeconds = 0.0, encodeSeconds = 0.0, encodeCPUSeconds = 0.0
    let decodeCPU = processCPUSeconds()
    var pending: MLXArray? = nil
    let pipelined = request.pipeline == true && drafter == nil && (request.temperature == 0 || request.topK == 1)''')
    w = change(w, '''        } else if request.temperature == 0 || request.topK == 1 {
            id = argMax(logits).item(Int32.self)''', PIPELINED)
    w = change(w, 'if iterator == nil { logits = forward([id]) }', '''if iterator == nil && !pipelined {
            let built = Date()
            logits = forward([id])
            buildSeconds += -built.timeIntervalSinceNow
        }''')
    w = change(w, '            metrics["decode_seconds"] = -decodeStart.timeIntervalSinceNow', '''            metrics["decode_seconds"] = -decodeStart.timeIntervalSinceNow
            metrics["build_seconds"] = buildSeconds
            metrics["wait_seconds"] = waitSeconds
            metrics["encode_seconds"] = encodeSeconds
            metrics["encode_cpu_seconds"] = encodeCPUSeconds
            metrics["decode_cpu_seconds"] = processCPUSeconds() - decodeCPU''')
    w += '''
// CPU time of all threads in this process, to tell busy encoding from waiting.
private func processCPUSeconds() -> Double {
    var time = timespec()
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &time)
    return Double(time.tv_sec) + Double(time.tv_nsec) / 1e9
}
'''
    (folder/'Worker.swift').write_text(w)
    (folder/'mlx.metallib').symlink_to(RUNTIME/'mlx.metallib')
    return link(folder)


def run(dest, sizes, rounds):
    tok = tokenizer()
    rng = random.Random(1226)
    rows = []
    modes = {'serial': dict(speculative=False, pipeline=False), 'pipelined': dict(speculative=False, pipeline=True),
             'drafting': dict(speculative=True, pipeline=False)}
    with tempfile.TemporaryDirectory(dir=RUNTIME) as tmp:
        folder = Path(tmp)
        with process(folder, overlap_binary(folder)) as proc:
            for n, size in enumerate(sizes, 1):
                req, _ = prepare(dict(body(size), tern_cache=f'{n:032x}'), tok, shared_prefix=False)
                schedule = ['warm']
                for _ in range(rounds):
                    order = list(modes)
                    rng.shuffle(order)
                    schedule += order
                for mode in schedule:
                    wait_ready()
                    ids, _, m = request(proc, dict(req, **modes.get(mode, modes['drafting'])))
                    row = dict(m)
                    row.update(size=size, mode=mode, input=len(req['tokens']),
                               ms_per_token=round(1000*m['decode_seconds']/m['count'], 3),
                               build_ms=round(1000*m.get('build_seconds', 0)/m['count'], 3),
                               wait_ms=round(1000*m.get('wait_seconds', 0)/m['count'], 3),
                               encode_ms=round(1000*m.get('encode_seconds', 0)/m['count'], 3),
                               encode_cpu_ms=round(1000*m.get('encode_cpu_seconds', 0)/m['count'], 3),
                               cpu_ms=round(1000*m.get('decode_cpu_seconds', 0)/m['count'], 3),
                               tokens_sha256=sha256(json.dumps(ids).encode()).hexdigest())
                    require(row['count'] == LIMIT, 'Generation stopped early')
                    rows.append(row)
                    with (dest/'events.jsonl').open('a') as f:
                        print(json.dumps(row), file=f)
                    print(size, f'{mode:>9}', row['cache_result'], f"{row['ms_per_token']:.2f} ms/token",
                          f"build {row['build_ms']:.2f}", f"encode {row['encode_ms']:.2f} (cpu {row['encode_cpu_ms']:.2f})", f"wait {row['wait_ms']:.2f}", f"cpu {row['cpu_ms']:.2f}", row['tokens_sha256'][:12], flush=True)
    out = {}
    for size in sizes:
        group = [r for r in rows if r['size'] == size and r['cache_result'] == 'hit']
        entry = dict(input=group[0]['input'])
        reference = next(r['tokens_sha256'] for r in group if r['mode'] == 'serial')
        for mode in modes:
            runs = [r for r in group if r['mode'] == mode]
            entry[mode] = {k: round(median(r[k] for r in runs), 2) for k in ('ms_per_token', 'build_ms', 'encode_ms', 'encode_cpu_ms', 'wait_ms', 'cpu_ms')}
            entry[mode]['same_output'] = all(r['tokens_sha256'] == reference for r in runs)
        entry['pipelining_change'] = f"{entry['pipelined']['ms_per_token']/entry['serial']['ms_per_token']-1:+.1%}"
        out[size] = entry
    (dest/'summary.json').write_text(json.dumps(out, indent=2)+'\n')
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('out', type=Path, help='new directory for events and summary')
    parser.add_argument('sizes', nargs='*', default=['8k', '32k', '128k'])
    parser.add_argument('--rounds', type=int, default=3)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    run(args.out, args.sizes, args.rounds)
