"""Exercise the server end to end on the private port with drafting enabled.

Checks cache misses, private and shared hits, streaming, output budgets, seeded sampling,
reasoning and the drafted merge exercise against ordinary decoding.
"""
import argparse
import hashlib
import json
from pathlib import Path

from common import MODEL, PRIVATE as PORT, call, coding_task, isolated


def run():
    records = []
    system = 'Return only the requested answer.\n' + ' apple'*620
    user = 'Ignore this padding.\n' + ' pear'*540 + '\nWrite the integers 1 through 20 separated by commas.'
    body = dict(model=MODEL,reasoning_effort='none',temperature=0,seed=4303,max_tokens=96,
                messages=[dict(role='system',content=system),dict(role='user',content=user)],
                tern_cache='a'*32,tern_verify=True)

    def ask(label,**options):
        result = call(PORT,dict(body,**options))
        last = call(PORT)['last']
        answer = result['choices'][0]['message']['content']
        records.append(dict(label=label,reply_sha256=hashlib.sha256(answer.encode()).hexdigest(),**last))
        print(label,last['cache_result'],last['count'],last.get('draft_accepted'),last.get('draft_proposed'),
              last['seconds'],flush=True)
        assert last['speculative'] == options.get('tern_speculative',True)
        assert not last.get('draft_fallback')
        assert last['count']==result['usage']['completion_tokens']
        return answer,last

    ref,base = ask('reference',tern_speculative=False)
    cold,first = ask('cold')
    warm,second = ask('private',stream=True,stream_options=dict(include_usage=True))
    shared,third = ask('shared',tern_cache='b'*32)
    assert [row['cache_result'] for row in (base,first,second,third)]==['miss','miss','hit','shared']
    assert first['draft_proposed']>0 and first['draft_accepted']>0
    assert first['logits_sha256']==second['logits_sha256']==third['logits_sha256']
    assert cold==warm==shared and cold
    assert cold.replace(' ','').strip()==','.join(str(x) for x in range(1,21))
    assert cold==ref and base['logits_sha256']==first['logits_sha256']
    for limit in (1,2,3):
        _,row = ask('budget',max_tokens=limit)
        assert row['finish']=='length' and row['count']==limit
        assert row['draft_proposed']==int(limit==3)
    sample,one = ask('sample',temperature=0.3)
    repeat,two = ask('sample repeat',temperature=0.3)
    assert sample==repeat and one['draft_proposed']>0
    plain,restored = ask('reference restored',tern_speculative=False)
    assert plain==ref and restored['logits_sha256']==base['logits_sha256']
    task = coding_task(body["messages"][0])
    # Alternate order, with a fresh private ID and the same 512-token shared hit.
    answers = {}
    for i,draft in enumerate((False,True,True,False,False,True)):
        text,row = ask('code speculative' if draft else 'code reference',tern_speculative=draft,
                       tern_cache=f'{i+1:032x}',**task)
        assert row['cache_result']=='shared' and row['cached']==512
        if draft in answers:
            assert text==answers[draft][0] and row['logits_sha256']==answers[draft][1]['logits_sha256']
        answers[draft] = text,row
    normal,baseline = answers[False]
    code,stats = answers[True]
    again,replay = ask('code replay',tern_cache=f'{6:032x}',**task)
    assert replay['cache_result']=='hit'
    assert stats['draft_proposed']>stats['draft_accepted']>0
    assert code==again and stats['logits_sha256']==replay['logits_sha256']
    assert baseline['logits_sha256']==stats['logits_sha256']
    print('code match',normal==code)
    sampled,draw = ask('sampled code',temperature=0.3,**task)
    repeated,repeat_draw = ask('sampled code replay',temperature=0.3,**task)
    assert sampled==repeated and draw['draft_proposed']>draw['draft_accepted']>0
    assert repeat_draw['cache_result']=='hit'
    _,reasoning = ask('reasoning',reasoning_effort='low',temperature=0.3,tern_cache=None,max_tokens=96,
                      messages=[dict(role='user',content='What is 18 times 13? Reply with the integer only.')])
    assert reasoning['cache_result']=='off' and reasoning['reasoning']>0
    cleared = call(PORT,clear=True)
    assert cleared['cleared']
    assert call(PORT)['status']['phase']=='unloaded'
    return records



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='new JSON file for the per-request metrics')
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error('Choose a new results file')
    with isolated():
        rows = run()
    if args.output:
        with args.output.open('x') as f:
            json.dump(rows, f, indent=2)
            f.write('\n')
    print('http check passed')
