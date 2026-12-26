"""Live check: short forced tool calls leave the main conversation's cache alone.

Usage: side_check.py OUTPUT [--worker FOLDER] [--size 32k]
"""
import argparse
import json
from pathlib import Path

from common import RUNTIME, history, prepare, require, room_request, stage_drafter, stage_weights, tokenizer, user, wait_ready
from disk_check import SESSION, run
from server import Engine, completion

VERDICT = dict(type='function', function=dict(name='verdict', description='Give the verdict.', parameters=dict(
    type='object', required=['even'], additionalProperties=False, properties=dict(even=dict(type='boolean')))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--worker', type=Path, default=RUNTIME)
    parser.add_argument('--size', default='32k')
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    view = args.output/'weights'
    stage_weights(view)
    stage_drafter(view)
    tok = tokenizer()

    def build(turns, drafting, **kw):
        data = dict(room_request(turns), tern_cache=SESSION, **kw)
        return dict(prepare(data, tok, shared_prefix=True)[0], speculative=drafting)

    def side(number, drafting):
        turns = [dict(role='system', content='Decide whether the number is even.'+' Be careful.'*1200), user(f'The number is {number}.')]
        request = build(turns, drafting, tools=[VERDICT], tool_choice='required')
        opening = request.pop('opening')
        (tokens, _), metrics = run(engine, dict(request, side=True))
        events = [*(dict(token=t) for t in tokens), dict(finish='stop')]
        message = completion(events, tok, dict(verdict=VERDICT['function']['parameters']), lambda _: None, opening)[0]
        verdict = json.loads(message['tool_calls'][0]['function']['arguments'])
        require(verdict==dict(even=number%2==0), f'Unexpected verdict for {number}: {verdict}')
        return metrics

    wait_ready()
    engine = Engine(view)
    engine.worker = args.worker/'worker-release'
    engine.memory.notifications = False
    results = []
    try:
        for drafting in (False, True):
            first = history(args.size)
            second = [*first, dict(role='assistant', content='Noted.'), user('Now describe the conversation so far in a long paragraph.')]
            engine.close(keep=False)
            run(engine, build(first, drafting))
            alone, before = run(engine, build(second, drafting))
            engine.close(keep=False)
            run(engine, build(first, drafting))
            sides = [side(n, drafting) for n in (4, 7, 12)]
            after, metrics = run(engine, build(second, drafting))
            require(engine.side_supported and metrics['result']=='hit' and metrics['cached']==before['cached'],
                    f'The main cache was lost: {metrics}')
            require(after==alone, 'Different scores or tokens after side requests')
            require(sides[1]['cached']>0 and sides[2]['cached']>0, f'Side requests were not cached: {sides}')
            results.append(dict(drafting=drafting, tokens=len(alone[0]), before=before, sides=sides, after=metrics))
            print(json.dumps(results[-1]), flush=True)
        (args.output/'results.json').write_text(json.dumps(results, indent=1))
    finally:
        engine.close(keep=False)
    print('side check passed')


if __name__ == '__main__':
    main()
