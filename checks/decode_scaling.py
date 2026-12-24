"""Compare ordinary and drafted decode speed as the prompt grows, on the installed release worker.

Each length runs once cold, then three ordinary and three drafted requests on cache hits in
alternating order. Every run generates the same number of tokens; any output divergence between
modes is reported.
"""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import tempfile

from common import BINARY, MODEL, RUNTIME, history, prepare, process, request, require, tokenizer, user, wait_ready

SIZES = ('8k','32k','64k','128k')
LIMIT = 384
TASK = ('Write a Python module that loads the room records above into dataclasses, validates every '
            'capacity, and prints a summary table grouped by building. Include docstrings, type hints and comments.')
# Alternate the order so drift in machine state affects both modes alike.
ORDER = (False,True,True,False,False,True)


def body(size):
    turns = history(size)
    turns[-1] = user(TASK)
    return dict(model=MODEL,messages=turns,reasoning_effort='none',temperature=0,seed=4303,max_tokens=LIMIT)


def summary(rows):
    out = {}
    for size in SIZES:
        group = [r for r in rows if r['size']==size and r['cache_result']=='hit']
        if not group:
            continue
        entry = dict(input=group[0]['input'],count=group[0]['count'])
        for draft,mode in ((False,'ordinary'),(True,'drafting')):
            runs = [r for r in group if r['speculative']==draft]
            entry[mode+'_ms_per_token'] = round(median(r['ms_per_token'] for r in runs),2)
            if draft:
                entry['accepted'] = f"{runs[0]['draft_accepted']}/{runs[0]['draft_proposed']}"
        entry['drafting_change'] = f"{entry['drafting_ms_per_token']/entry['ordinary_ms_per_token']-1:+.1%}"
        entry['outputs_match'] = len({r['tokens_sha256'] for r in group})==1
        out[size] = entry
    return out


def run(dest, sizes):
    tok = tokenizer()
    rows = []
    with tempfile.TemporaryDirectory(dir=RUNTIME) as tmp, process(Path(tmp),BINARY) as proc:
        for n,size in enumerate(sizes,1):
            req,_ = prepare(dict(body(size),tern_cache=f'{n:032x}'),tok,shared_prefix=False)
            private = (len(req['tokens'])-1)//512*512
            outputs = set()
            for i,draft in enumerate((True,)+ORDER):
                wait_ready()
                ids,_,metrics = request(proc,dict(req,speculative=draft))
                expected = 'miss' if i==0 else 'hit'
                require(metrics['speculative']==draft and metrics['cache_result']==expected
                        and metrics['cached']==(0 if i==0 else private),'Unexpected mode or cache')
                if draft:
                    require(metrics['verification_dispatch']=='serial_reductions'
                            and not metrics.get('draft_fallback'),'Uncorrected or fallback drafting')
                digest = sha256(json.dumps(ids).encode()).hexdigest()
                outputs.add(digest)
                # Generated tokens stay in the run directory under .runtime for divergence checks.
                with (dest/'tokens.jsonl').open('a') as f:
                    print(json.dumps(dict(size=size,run=i,speculative=draft,ids=ids)),file=f)
                row = dict(size=size,input=len(req['tokens']),run=i,tokens_sha256=digest,
                           ms_per_token=1000*metrics['decode_seconds']/metrics['count'],
                           **{k:metrics.get(k) for k in ('speculative','cache_result','cached','count','finish',
                              'decode_seconds','prefill_seconds','draft_proposed','draft_accepted','peak_bytes')})
                rows.append(row)
                with (dest/'events.jsonl').open('a') as f:
                    print(json.dumps(row),file=f)
                print(size,row['input'],'draft' if draft else 'plain',row['cache_result'],row['count'],
                      f"{row['ms_per_token']:.2f} ms/token",row['draft_accepted'],row['draft_proposed'],digest[:12],flush=True)
            # Greedy drafting should reproduce ordinary decoding token for token. Record any
            # divergence instead of stopping, so timing at every length is still collected.
            if len(outputs)!=1:
                print(size,'OUTPUT DIVERGED between modes',sorted(o[:12] for o in outputs),flush=True)
    result = summary(rows)
    (dest/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('sizes',nargs='*',default=list(SIZES))
    args = parser.parse_args()
    if set(args.sizes)-set(SIZES):
        parser.error('Unknown size')
    args.out.mkdir(parents=True)
    (args.out/'plan.json').write_text(json.dumps(dict(sizes=args.sizes,limit=LIMIT,order=ORDER,question=TASK,
        worker=sha256(BINARY.read_bytes()).hexdigest()),indent=2)+'\n')
    run(args.out,args.sizes)
