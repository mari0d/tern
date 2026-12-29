"""Check the thinking budget on the release worker: python3 checks/budget_check.py

A capped reply must be the same with and without drafting, stay inside its output limit, still allow a
tool call, and leave the prompt cache as good as new for the next turn."""
import json
from pathlib import Path
import tempfile

from common import MODEL, TOOLS, process, require, tokenizer, user, wait_ready
from chat import prepare

TASK = user('Three switches outside a closed room control three lamps inside. You may enter once. '
            'Compare at least four strategies in detail, then name the best one in two sentences.')
SESSION = '7'*32


def run(proc, tok, turns, budget, draft, **options):
    data = dict(model=MODEL, messages=turns, temperature=0, seed=4303, max_tokens=700,
                tern_thinking_budget=budget, **options)
    request = dict(prepare(data, tok)[0], speculative=draft)
    proc.stdin.write(json.dumps(request).encode()+b'\n')
    proc.stdin.flush()
    tokens = []
    for line in proc.stdout:
        event = json.loads(line)
        if 'token' in event:
            tokens.append(event['token'])
        elif 'finish' in event:
            print(f"budget {budget} draft {draft}: thinking {event['reasoning']} total {event['count']} "
                  f"capped {event['thinking_capped']} {event['finish']} cache {event['cache_result']} "
                  f"{event['decode_seconds']:.1f}s", flush=True)
            require(event['count'] <= request['limit'], 'Output limit exceeded')
            return tokens, event, request
    raise RuntimeError('Worker stopped')


def main():
    tok = tokenizer()
    wait_ready()
    with tempfile.TemporaryDirectory() as tmp, process(Path(tmp)) as proc:
        # Consecutive budgets land on both positions of a two-token drafting round.
        for budget in (40, 41, 42, 43, 150):
            plain, a, request = run(proc, tok, [TASK], budget, False)
            drafted, b, _ = run(proc, tok, [TASK], budget, True)
            require(a['thinking_capped'] and b['thinking_capped'], 'The budget was not reached')
            require(a['reasoning'] == b['reasoning'] == budget+len(request['thinkingClose']), 'Wrong cut')
            same = next((i for i, pair in enumerate(zip(plain, drafted)) if pair[0] != pair[1]), None)
            require(plain and plain == drafted, f'Drafting changed a capped reply at visible token {same}')
        print(tok.decode(plain)[:400], flush=True)

        # The next turn after a capped reply: cached and uncached must agree.
        long = user('Reference notes, not needed for the task.\n'+'Lamp log entry: nothing to report.\n'*150)
        run(proc, tok, [long, dict(role='assistant', content='Noted.'), TASK], 60, True, tern_cache=SESSION)
        following = [long, dict(role='assistant', content='Noted.'), TASK,
                     dict(role='assistant', content='Use heat.'), user('Why does heat help? One sentence.')]
        warm, c, _ = run(proc, tok, following, 60, True, tern_cache=SESSION)
        cold, _, _ = run(proc, tok, following, 60, True)
        require(c['cache_result'] == 'hit', 'A capped reply lost the prompt cache')
        require(warm == cold, 'A capped reply damaged the prompt cache')

        # A tool call straight after the cap.
        ask = user('Think carefully about which tool fits, then read the file /tmp/notes.txt with a tool.')
        for draft in (False, True):
            tokens, d, _ = run(proc, tok, [ask], 12, draft, tools=TOOLS)
            require(not d['thinking_capped'] or 248058 in tokens, 'No tool call after the cap')
    print('budget check passed')


if __name__ == '__main__':
    main()
