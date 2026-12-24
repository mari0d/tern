"""Measure what each verification kernel correction costs in drafted decode speed.

Builds a temporary release worker whose corrections can be chosen per request with a bitmask:
1 routes two-row BF16 products through batched single-row gemv, 2 keeps two-row MXFP8 products
off qmv_wide, 4 reduces one-column BF16 products row by row, and 8 runs two-row MXFP8 products
through the shared-read pair kernel, which keeps the single-row reduction order. Each prompt is prefilled once.
All configurations then run on cache hits, in a shuffled order each round, together with ordinary
decoding as the reference. The temporary worker is never installed or served.
"""
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import median
import tempfile

from common import RUNTIME, prepare, process, request, require, tokenizer, wait_ready
from decode_scaling import LIMIT, body

# 'all' is the current release. Without bit 8, MXFP8 pairs run the single-row kernel once per row.
CONFIGS = {'all': 15, 'without pair kernel': 7, 'no BF16 gemv': 14, 'no MXFP8 correction': 5,
           'no one-column': 11, 'none': 0}


def change(src, old, new, count=1):
    require(src.count(old) == count, 'Unexpected patched source: '+old)
    return src.replace(old, new)


def selectable_binary(folder):
    from build_release import link, prepare as prepare_source
    prepare_source(folder)
    m = (folder/'matmul.cpp').read_text()
    m = change(m, 'std::atomic<bool> tern_verifying{false};', 'std::atomic<int> tern_verifying{0};')
    m = change(m, 'tern_verifying.store(enabled != 0);', 'tern_verifying.store(enabled);')
    # The patch adds the N > 1 gemv route first, then the one-column route.
    old = 'tern_verifying.load()) {'
    require(m.count(old) == 2, 'Unexpected patched matmul.cpp')
    for bit in (1, 4):
        i = m.index(old)
        m = m[:i]+f'(tern_verifying.load() & {bit})) {{'+m[i+len(old):]
    (folder/'matmul.cpp').write_text(m)
    q = (folder/'quantized.cpp').read_text()
    q = change(q, 'extern std::atomic<bool> tern_verifying;', 'extern std::atomic<int> tern_verifying;')
    q = change(q, '&& tern_verifying.load()))', '&& (tern_verifying.load() & 2)))')
    q = change(q, 'mode == "mxfp8" && tern_verifying.load() && !biases',
               'mode == "mxfp8" && (tern_verifying.load() & 8) && !biases')
    (folder/'quantized.cpp').write_text(q)
    w = (folder/'Worker.swift').read_text()
    w = change(w, 'let verify: Bool?', 'let verify: Bool?\n    let dispatch: Int32?')
    w = change(w, 'tern_set_verifying(1)', 'tern_set_verifying(request.dispatch ?? 15)')
    (folder/'Worker.swift').write_text(w)
    (folder/'mlx.metallib').symlink_to(RUNTIME/'mlx.metallib')
    return link(folder)


def summary(rows, sizes):
    out = {}
    for size in sizes:
        group = [r for r in rows if r['size'] == size and r['cache_result'] == 'hit']
        if not group:
            continue
        plain = [r for r in group if r['config'] == 'ordinary']
        reference = plain[0]['tokens_sha256'] if plain else None
        entry = dict(input=group[0]['input'])
        for config in ['ordinary', *CONFIGS]:
            runs = [r for r in group if r['config'] == config]
            entry[config] = dict(ms_per_token=round(median(r['ms_per_token'] for r in runs), 2),
                                 ms_per_round=round(median(r['ms_per_round'] for r in runs), 2),
                                 accepted=f"{runs[0].get('draft_accepted')}/{runs[0].get('draft_proposed')}",
                                 same_output_as_ordinary=all(r['tokens_sha256'] == reference for r in runs))
        for unit in ('ms_per_token', 'ms_per_round'):
            full, stock = entry['all'][unit], entry['none'][unit]
            entry['correction_cost_'+unit] = f'{full/stock-1:+.1%}'
            for config in CONFIGS:
                if config not in ('all', 'none'):
                    entry[config]['vs_all_'+unit] = f"{entry[config][unit]/full-1:+.1%}"
        out[size] = entry
    return out


def run(dest, sizes, rounds):
    tok = tokenizer()
    rng = random.Random(1225)
    rows = []
    with tempfile.TemporaryDirectory(dir=RUNTIME) as tmp:
        folder = Path(tmp)
        with process(folder, selectable_binary(folder)) as proc:
            for n, size in enumerate(sizes, 1):
                req, _ = prepare(dict(body(size), tern_cache=f'{n:032x}'), tok, shared_prefix=False)
                schedule = [('warm', None)]
                for _ in range(rounds):
                    order = ['ordinary', *CONFIGS]
                    rng.shuffle(order)
                    schedule += [(c, None) for c in order]
                for config, _ in schedule:
                    wait_ready()
                    draft = config != 'ordinary'
                    bits = 15 if config == 'warm' else CONFIGS.get(config, 15)
                    ids, _, m = request(proc, dict(req, speculative=draft, dispatch=bits))
                    row = dict(m)
                    # A round verifies one proposal and emits one token plus any accepted draft,
                    # so per-round time separates kernel speed from luck in acceptance.
                    rounds_run = m['count'] - (m.get('draft_accepted') or 0)
                    row.update(size=size, config=config, input=len(req['tokens']),
                               ms_per_token=round(1000*m['decode_seconds']/m['count'], 3),
                               ms_per_round=round(1000*m['decode_seconds']/rounds_run, 3),
                               tokens_sha256=sha256(json.dumps(ids).encode()).hexdigest())
                    require(row['count'] == LIMIT, 'Generation stopped early')
                    rows.append(row)
                    with (dest/'events.jsonl').open('a') as f:
                        print(json.dumps(row), file=f)
                    print(size, f'{config:>14}', row['cache_result'], f"{row['ms_per_token']:.2f} ms/token",
                          f"{row['ms_per_round']:.2f} ms/round",
                          row.get('draft_accepted'), row.get('draft_proposed'), row['tokens_sha256'][:12], flush=True)
    result = summary(rows, sizes)
    (dest/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('out', type=Path, help='new directory for events and summary')
    parser.add_argument('sizes', nargs='*', default=['8k', '32k', '128k'])
    parser.add_argument('--rounds', type=int, default=3)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    (args.out/'plan.json').write_text(json.dumps(dict(sizes=args.sizes, rounds=args.rounds, configs=CONFIGS,
                                                      limit=LIMIT), indent=2)+'\n')
    run(args.out, args.sizes, args.rounds)
