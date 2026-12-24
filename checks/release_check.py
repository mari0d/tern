"""Compare release greedy tokens, first-token scores, cache restores and tool calls across modes.

Each prompt runs cold with drafting, then ordinary and drafted on a private cache hit, and
drafted on a shared hit where one exists. Output, prompt and score hashes must agree in every
mode. Prompts at 2,045 to 2,049 tokens sit on the dense/sparse attention switch.
"""
from hashlib import sha256
import json
from pathlib import Path
import tempfile

from common import (BINARY, FILE, MERGE, MODEL, QUESTION, ROOT, RUNTIME, coding_task, history,
                    prepare, process, request, require, room_request, tokenizer, user, wait_ready)
from chat import parse_calls


def cases():
    for length, word in [(682, ' apple'), (2045, ' blue'), (2046, ' orange'), (2047, ' pear'), (2048, ' red'), (2049, ' green')]:
        system = 'Return only the requested answer.\n'+word*(length-62)
        body = dict(model=MODEL, reasoning_effort='none', temperature=0, seed=4303, tern_verify=True,
                    **coding_task(dict(role='system', content=system)))
        if length != 682:
            body['max_tokens'] = 48
        yield str(length), body
    for size in ['8k', '32k', '128k']:
        turns = history(size)+[dict(role='assistant', content='20'), user(QUESTION)]
        yield size, room_request(turns)


def check(rows):
    first = rows[0]
    expected = [(True, 'miss'), (False, 'hit'), (True, 'hit')]
    if first['shared_saved']:
        expected.append((True, 'shared'))
    require([(r['speculative'], r['cache_result']) for r in rows] == expected, 'Missing mode or cache control')
    for i, row in enumerate(rows):
        draft = row['speculative']
        require(row['verification_dispatch'] == ('serial_reductions' if draft else 'off'), 'Dispatch')
        require(not row.get('draft_fallback') and row['reasoning'] == 0, 'Unexpected fallback')
        if draft:
            steps = row['verification_boundary_steps']
            require(0 <= steps <= 1 and (not steps or row['input'] <= 2047 < row['input']+row['count']),
                    'Unexpected boundary step')
            if row['input'] == 2047:
                require(steps == 1, 'Missed attention transition')
            require(0 < row['draft_proposed'] <= row['count'] and
                    0 <= row['draft_accepted'] <= row['draft_proposed'], 'Draft accounting')
        require(row['cache_result'] == row['expected_cache'] and row['cached'] == row['expected_cached'], 'Cache')
        if 'scores' in first:
            require(row['scores'] == first['scores'], f"Score drift at {row['case']} on run {i}")
        for key in ('input', 'prompt_sha256', 'logits_sha256', 'tokens_sha256', 'count', 'finish'):
            require(row[key] == first[key], f"{row['case']} run {i} changed {key}")


def trace_binary(folder):
    # A temporary worker that logs every target score row. Never installed or served.
    from build_release import prepare as prepare_source, link
    prepare_source(folder)
    path = folder/'Worker.swift'
    src = path.read_text()
    for old, new in [
        ('        model(input, cache: cache, state: state)', """        let output = model(input, cache: cache, state: state)
        logRows(input.tokens,output.logits)
        return output"""),
        ('if iterator == nil { logits = forward([id]) }', """if iterator == nil {
            logits = forward([id])
            logRows(MLXArray([id]),logits)
        }""")]:
        require(src.count(old) == 1, 'Unexpected forward call')
        src = src.replace(old, new)
    helper = (ROOT/'diagnostics/MTPReplay.swift').read_text().split('// Positive IDs')[0]
    path.write_text(src+'\n'+helper)
    (folder/'mlx.metallib').symlink_to(RUNTIME/'mlx.metallib')
    return link(folder)


def retained(ids, blocks, metrics):
    """The score digest of every committed position, aligned across drafted and ordinary runs."""
    scores = []
    rejected = 0
    for b in blocks:
        k = len(scores)
        group = b['inputs']
        require(group[0] == ids[k] and 1 <= len(group) <= 2 and len(group) == len(b['rows']), 'Wrong history')
        keep = len(group)
        if keep == 2 and (k+1 == len(ids) or group[1] != ids[k+1]):
            keep = 1
            # An accepted EOS may leave an unused bonus row.
            rejected += group[1] != b['rows'][0]['argmax']
        scores.extend(b['rows'][:keep])
    require(len(scores) == metrics['count']-1, 'Missing scores')
    require([s['argmax'] for s in scores[:len(ids)-1]] == ids[1:], 'Non-greedy result')
    if metrics['finish'] == 'stop':
        require(scores[-1]['argmax'] in (248046, 248044), 'Missing stop')
    require(sum(len(b['inputs']) == 2 for b in blocks) == metrics.get('draft_proposed', 0) and
            metrics.get('draft_proposed', 0)-metrics.get('draft_accepted', 0) == rejected, 'Draft count')
    return [s['sha'] for s in scores]


def run(folder, dest, selected, trace):
    tok = tokenizer()
    with process(folder, trace_binary(folder) if trace else BINARY) as proc:
        for n, (label, body) in enumerate(cases(), 1):
            if label not in selected:
                continue
            wait_ready()
            req, schemas = prepare(dict(body, tern_cache=f'{n:032x}', tern_verify=True), tok, shared_prefix=True)
            length = len(req['tokens'])
            if label.isdigit():
                require(length == int(label), 'Unexpected synthetic prompt length')
            private = (length-1)//512*512
            shared = req['sharedTokens']
            runs = [(True, 'miss', 0), (False, 'hit', private), (True, 'hit', private)]
            if shared:
                runs.append((True, 'shared', shared))
            rows = []
            for draft, expected, cached in runs:
                wait_ready()
                session = f'{n+100:032x}' if expected == 'shared' else req['cacheSession']
                ids, blocks, metrics = request(proc, dict(req, speculative=draft, cacheSession=session))
                require(metrics['speculative'] == draft, 'Wrong mode')
                row = dict(case=label, expected_cache=expected, expected_cached=cached, input=length,
                           prompt_sha256=sha256(json.dumps(req['tokens']).encode()).hexdigest(),
                           tokens_sha256=sha256(json.dumps(ids).encode()).hexdigest(), **metrics)
                if trace:
                    row['scores'] = retained(ids, blocks, metrics)
                if label == '682':
                    row['matches_baseline'] = ids == MERGE['tokens'] and metrics['logits_sha256'] == MERGE['logits_sha256']
                if schemas:
                    row['tool_text'] = tok.decode(ids, skip_special_tokens=False)
                rows.append(row)
                print(label, length, 'draft' if draft else 'plain', row['cache_result'], row['cached'], row['count'],
                      row['tokens_sha256'][:12], row['logits_sha256'][:12], row.get('verification_boundary_steps'), flush=True)
                with (dest/'events.jsonl').open('a') as f:
                    print(json.dumps(row), file=f)
            check(rows)
            if label == '682':
                require(all(r['matches_baseline'] for r in rows), 'Original merge regression')
            if schemas:
                calls = parse_calls(rows[0]['tool_text'].strip(), schemas)
                require(len(calls) == 1 and calls[0]['function']['name'] == 'read_file' and
                        json.loads(calls[0]['function']['arguments']) == dict(file_path=FILE), 'Tool request')
    print('release check passed:', ', '.join(selected))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('out', type=Path, help='new directory for plan.json and events.jsonl')
    parser.add_argument('cases', nargs='*', help='682 2045 2046 2047 2048 2049 8k 32k 128k (default: all)')
    parser.add_argument('--trace', action='store_true', help='also compare every retained score vector')
    args = parser.parse_args()
    if set(args.cases)-{k for k, _ in cases()}:
        parser.error('Unknown case')
    args.out.mkdir(parents=True)
    selected = args.cases or [label for label, _ in cases()]
    (args.out/'plan.json').write_text(json.dumps(dict(cases=selected, trace=args.trace,
        worker=sha256(BINARY.read_bytes()).hexdigest()), indent=2)+'\n')
    with tempfile.TemporaryDirectory(dir=RUNTIME) as tmp:
        run(Path(tmp), args.out, selected, args.trace)
