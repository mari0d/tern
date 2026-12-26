"""Live check: a conversation saved to disk continues exactly like one kept in memory.

Compares every token and a hash of the full scores for the first one.

Usage: disk_check.py OUTPUT [--worker FOLDER] [sizes...]
FOLDER holds a worker-release to test before installing it (default: the installed one).
"""
import argparse
import json
from pathlib import Path
import time

from common import RUNTIME, history, prepare, require, room_request, stage_drafter, stage_weights, tokenizer, user, wait_ready
from diskcache import DiskCache
from server import Engine

SESSION, OTHER = 'd'*32, 'e'*32


def run(engine, request):
    started, tokens = time.monotonic(), []
    for event in engine.generate(request):
        if 'token' in event:
            tokens.append(event['token'])
    last = engine.last
    require(not last.get('draft_fallback'), 'Unexpected draft fallback')
    require(bool(last.get('speculative')) == request['speculative'], 'Wrong decoding mode')
    return (tokens, last['logits_sha256']), dict(result=last['cache_result'], cached=last['cached'], prefill=round(last['prefill_seconds'], 2),
                        total=round(time.monotonic()-started, 2), peak=round(last['peak_bytes']/2**30, 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('sizes', nargs='*', default=['8k', '32k', '128k'])
    parser.add_argument('--worker', type=Path, default=RUNTIME)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    view = args.output/'weights'
    stage_weights(view)
    stage_drafter(view)
    tok, results = tokenizer(), []

    def build(turns, session, drafting):
        data = dict(room_request(turns), tern_cache=session, tern_speculative=drafting)
        return dict(prepare(data, tok)[0], speculative=drafting)

    wait_ready()
    engine = Engine(view)
    engine.worker = args.worker/'worker-release'
    engine.memory.notifications = False
    engine.disk = DiskCache(dict(version=1, check=True), args.output/'cache')
    try:
        for size in args.sizes:
            for drafting in (False, True):
                first = history(size)
                second = [*first, dict(role='assistant', content='Noted.'), user('Now describe the conversation so far in a long paragraph.')]
                one, two = build(first, SESSION, drafting), build(second, SESSION, drafting)
                engine.close(keep=False)
                engine.disk.clear()
                run(engine, one)
                memory, kept = run(engine, two)
                require(kept['result'] == 'hit', f'Expected a memory hit: {kept}')
                # The same again, with an unload between the turns.
                engine.close(keep=False)
                engine.disk.clear()
                run(engine, one)
                started = time.monotonic()
                engine.close()
                saving = round(time.monotonic()-started, 2)
                require(engine.disk.summary()['conversations'] == 1, 'Nothing was saved')
                gigabytes = engine.disk.summary()['gigabytes']
                disk, loaded = run(engine, two)
                require(loaded['result'] == 'disk' and loaded['cached'] == kept['cached'], f'Expected a disk hit: {loaded}')
                require(disk == memory, f'{size} drafting={drafting}: different scores or tokens after loading from disk')
                # Another conversation takes over, then this one comes back without an unload.
                run(engine, build([user('Say hello. '*1500)], OTHER, drafting))
                back, returned = run(engine, two)
                require(returned['result'] == 'disk' and back == memory, f'Switching back failed: {returned}')
                results.append(dict(size=size, drafting=drafting, tokens=len(memory[0]), saving=saving, gigabytes=gigabytes,
                                    memory=kept, disk=loaded, switched=returned))
                print(json.dumps(results[-1]), flush=True)
                (args.output/'results.json').write_text(json.dumps(results, indent=1))
    finally:
        engine.close(keep=False)
        engine.disk.clear()
    print('disk check passed')


if __name__ == '__main__':
    main()
