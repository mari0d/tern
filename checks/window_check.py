"""Run drafting to the end of the 262,144-token window and compare it with ordinary decoding.

A synthetic 256K-token history asks for its field notes verbatim, so generation runs until the
window is full. The prompt runs cold with drafting, then ordinary and drafted on a private cache
hit. All three must produce the same tokens and finish exactly at the window. With the default
--trace, every retained score vector must match as well. --speed adds the same three runs on the
installed worker without tracing, for timing and memory.
"""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile
import threading
import time

from common import (BINARY, MODEL, RUNTIME, history, prepare, process, request, require,
                    tokenizer, user, wait_ready)
from chat import WINDOW
from release_check import retained, trace_binary

TASK = 'Copy every source line with prefix N, from the first to the last, exactly as supplied. Return plain text only.'


class Pressure:
    """Sample macOS memory pressure and swap while a run is in progress."""

    def __init__(self, log):
        self.log, self.worst, self.stop = log, 1, threading.Event()
        self.on_critical = None
        self.thread = threading.Thread(target=self.watch, daemon=True)

    def watch(self):
        with self.log.open('a') as f:
            while not self.stop.wait(5):
                level = int(subprocess.check_output(['sysctl', '-n', 'kern.memorystatus_vm_pressure_level']))
                swap = subprocess.check_output(['sysctl', '-n', 'vm.swapusage'], text=True).strip()
                self.worst = max(self.worst, level)
                print(json.dumps(dict(t=round(time.time()), level=level, swap=swap)), file=f, flush=True)
                if level >= 4 and self.on_critical:
                    self.on_critical()

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()


def body(tok, size='256k', total=WINDOW):
    turns = history(size)
    turns[-1] = user(TASK)
    data = dict(model=MODEL, messages=turns, reasoning_effort='none', temperature=0, seed=4303,
                tern_cache='5'*32, tern_verify=True, max_tokens=1)
    probe, _ = prepare(data, tok)
    room = total - len(probe['tokens'])
    require(0 < room <= 16384, 'The prompt leaves no valid output budget')
    req, _ = prepare(dict(data, max_tokens=room), tok)
    return req


def runs(folder, dest, binary, label, tok, req, trace, total):
    private = (len(req['tokens'])-1)//512*512
    rows = []
    with process(folder, binary) as proc, Pressure(dest/'pressure.jsonl') as watch:
        watch.on_critical = proc.kill
        for draft, expected, cached in [(True, 'miss', 0), (False, 'hit', private), (True, 'hit', private)]:
            wait_ready()
            started = time.monotonic()
            ids, blocks, metrics = request(proc, dict(req, speculative=draft))
            require(watch.worst < 4, 'Critical memory pressure')
            row = dict(metrics)
            row.update(mode=label, expected_cache=expected, input=len(req['tokens']),
                       tokens_sha256=sha256(json.dumps(ids).encode()).hexdigest(), wall=round(time.monotonic()-started, 1),
                       ms_per_token=round(1000*metrics['decode_seconds']/metrics['count'], 2), worst_pressure=watch.worst)
            with (dest/'raw.jsonl').open('a') as f:
                print(json.dumps(row), file=f)
            require(row['speculative'] == draft, 'Wrong mode')
            require(row['cache_result'] == expected and row['cached'] == cached, 'Cache')
            require(row['finish'] == 'length' and row['input']+row['count'] == total, 'Did not reach the window')
            require(row['verification_dispatch'] == ('serial_reductions' if draft else 'off'), 'Dispatch')
            if draft:
                require(row['draft_proposed'] > 0 and not row.get('draft_fallback'), 'Drafting inactive')
            if trace:
                row['scores'] = retained(ids, blocks, metrics)
            rows.append(row)
            print(label, 'draft' if draft else 'plain', row['cache_result'], row['input'], '+', row['count'], '=',
                  row['input']+row['count'], row['tokens_sha256'][:12], f"{row['ms_per_token']} ms/token",
                  row.get('draft_accepted'), row.get('draft_proposed'), f"peak {row['peak_bytes']/2**30:.1f} GiB",
                  f"prefill {row['prefill_seconds']:.0f} s", flush=True)
            with (dest/'events.jsonl').open('a') as f:
                print(json.dumps({k: v for k, v in row.items() if k != 'scores'}), file=f)
    require(len({r['tokens_sha256'] for r in rows}) == 1, f'{label}: output differs between modes')
    require(len({r['logits_sha256'] for r in rows}) == 1, f'{label}: first-token scores differ')
    if trace:
        for r in rows[1:]:
            drift = next((i for i, (x, y) in enumerate(zip(rows[0]['scores'], r['scores'])) if x != y), None)
            require(drift is None and len(r['scores']) == len(rows[0]['scores']),
                    f'{label}: score drift at retained position {drift}')
        print(label, 'all', len(rows[0]['scores']), 'retained score vectors match in every mode', flush=True)
    return rows


def main(dest, trace, speed, size, total):
    tok = tokenizer()
    req = body(tok, size, total)
    (dest/'plan.json').write_text(json.dumps(dict(input=len(req['tokens']), limit=req['limit'], task=TASK,
        size=size, total=total, trace=trace, speed=speed, worker=sha256(BINARY.read_bytes()).hexdigest()), indent=2)+'\n')
    if trace:
        with tempfile.TemporaryDirectory(dir=RUNTIME) as tmp:
            runs(Path(tmp), dest, trace_binary(Path(tmp)), 'traced', tok, req, True, total)
    if speed:
        with tempfile.TemporaryDirectory(dir=RUNTIME) as tmp:
            runs(Path(tmp), dest, BINARY, 'installed', tok, req, False, total)
    print('window check passed')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('out', type=Path, help='new directory for the plan, events and memory log')
    parser.add_argument('--no-trace', dest='trace', action='store_false', help='skip the traced score comparison')
    parser.add_argument('--speed', action='store_true', help='also time the installed worker')
    parser.add_argument('--size', default='256k', choices=['8k', '32k', '64k', '128k', '256k'],
                        help='synthetic history to start from (a smaller one makes a quick smoke test)')
    parser.add_argument('--total', type=int, default=WINDOW, help='prompt plus output to reach (default: the full window)')
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    main(args.out, args.trace, args.speed, args.size, args.total)
