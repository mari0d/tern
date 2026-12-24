"""Live check: a client that disconnects mid-generation leaves the worker loaded and its cache usable."""
import json
import socket
import time

from common import MODEL, PRIVATE as PORT, RUNTIME, call, isolated


def body(pad=1500, **kw):
    return dict(model=MODEL, reasoning_effort='none', temperature=0, seed=4303, max_tokens=4000,
                tern_cache='c'*32, messages=[dict(role='system', content='Padding.\n'+' apple'*pad),
                dict(role='user', content='Count from 1 to 3000, one number per line.')], **kw)

def abandon(payload, wait):
    """Send a request and close the socket after `wait` seconds without reading."""
    key = (RUNTIME/f'key-{PORT}').read_text()
    raw = json.dumps(payload).encode()
    s = socket.create_connection(('127.0.0.1', PORT))
    s.sendall(b'POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n'
              b'Authorization: Bearer '+key.encode()+b'\r\nContent-Length: '+str(len(raw)).encode()+b'\r\n\r\n'+raw)
    time.sleep(wait)
    s.close()

def settle():
    for _ in range(240):
        h = call(PORT)
        if h['status']['phase'] in ('idle', 'unloaded'):
            return h
        time.sleep(0.5)
    raise RuntimeError('still busy')

with isolated():
    for spec in (False, True):  # load the worker and drafter, save both private checkpoints
        call(PORT, dict(body(tern_speculative=spec), max_tokens=1))
    for label, spec, wait in [('decode, non-streaming', False, 4), ('decode, streaming', False, 4),
                               ('decode, drafting', True, 4), ('prefill, cold', False, 0.5)]:
        if label.startswith('prefill'):
            call(PORT, clear=True)
        pad = 20000 if label.startswith('prefill') else 1500
        payload = body(pad, tern_speculative=spec, stream=label.endswith('streaming'))
        t = time.monotonic()
        abandon(payload, wait)
        h = settle()
        last = h['last'] or {}
        print(label, 'phase', h['status']['phase'], 'finish', last.get('finish'), 'count', last.get('count'),
              'stopped after', round(time.monotonic()-t, 1), 's', flush=True)
        assert h['status']['phase'] == 'idle' and last.get('finish') == 'cancel', h
        if label.startswith('prefill'):
            assert last['count'] == 0, last
        else:
            assert 0 < last['count'] < 4000, last
        # The worker is still resident and the next request reuses the prompt.
        r = call(PORT, dict(body(pad, tern_speculative=spec), max_tokens=8))
        nxt = call(PORT)['last']
        print('  next', nxt['cache_result'], nxt['cached'], nxt['count'], nxt['finish'], flush=True)
        assert nxt['finish'] == 'length' and nxt['count'] == 8
        assert nxt['cache_result'] in (('shared','miss') if label.startswith('prefill') else ('hit',)), nxt
print('cancel check passed')
