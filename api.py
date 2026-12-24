"""Minimal client for a running Tern server: health, cache clear and chat completions."""
import argparse
import json
from http.client import HTTPConnection
from pathlib import Path

RUNTIME = Path(__file__).resolve().parent/'.runtime'


class NotRunning(RuntimeError):
    def __init__(self, port):
        super().__init__(f'No Tern server on port {port}. Run bin/tern serve first.')


def key(port):
    """The bearer key the server writes for this port. It changes on every start."""
    try:
        return (RUNTIME/f'key-{port}').read_text()
    except FileNotFoundError:
        raise NotRunning(port) from None


def call(port, body=None, *, clear=False, timeout=1200):
    """GET /health, POST /cache/clear, or POST a chat completion and return the parsed reply."""
    c = HTTPConnection('127.0.0.1', port, timeout=timeout)
    try:
        path = '/cache/clear' if clear else ('/v1/chat/completions' if body else '/health')
        try:
            c.request('POST' if body or clear else 'GET', path, json.dumps(body) if body else None,
                      {'Authorization': 'Bearer '+key(port), 'Content-Type': 'application/json'})
        except ConnectionRefusedError:
            # A server that was killed leaves its key file behind.
            raise NotRunning(port) from None
        r = c.getresponse()
        if r.status != 200:
            raise RuntimeError((r.status, r.read()[:160]))
        if not body or not body.get('stream'):
            return json.load(r)
        pieces, usage, finish = [], None, None
        for line in r:
            if line == b'data: [DONE]\n':
                if not finish:
                    raise RuntimeError('incomplete stream')
                return dict(usage=usage, choices=[dict(message=dict(content=''.join(pieces)), finish_reason=finish)])
            if line.startswith(b'data: '):
                event = json.loads(line[6:])
                if 'error' in event:
                    raise RuntimeError(event['error'])
                usage = event.get('usage') or usage
                for ch in event['choices']:
                    pieces.append(ch['delta'].get('content') or '')
                    finish = ch.get('finish_reason') or finish
        raise RuntimeError('missing terminal event')
    finally:
        c.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['status', 'clear'])
    p.add_argument('--port', type=int, default=11541)
    args = p.parse_args()
    try:
        print(json.dumps(call(args.port, clear=args.command == 'clear'), indent=2))
    except NotRunning as exc:
        raise SystemExit(str(exc))
