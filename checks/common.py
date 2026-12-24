"""Shared pieces for the release checks: fixtures, the worker pipe protocol and an isolated server."""
from contextlib import contextmanager
import gzip
import json
from pathlib import Path
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from api import NotRunning, call  # noqa: E402
from chat import MODEL, prepare  # noqa: E402
from model import stage_drafter, stage_weights, tokenizer  # noqa: E402
from server import RUNTIME, check_idle  # noqa: E402

FIXTURES = Path(__file__).resolve().parent/'fixtures'
BINARY = RUNTIME/'worker-release'
REGULAR, PRIVATE = 11541, 11542

_fixture = json.loads(gzip.decompress((FIXTURES/'histories.json.gz').read_bytes()))
TOOLS, QUESTION, FILE = _fixture['tools'], _fixture['question'], _fixture['file']
MERGE = json.loads((FIXTURES/'merge-682.json').read_text())


def require(ok, why):
    if not ok:
        raise ValueError(why)


def user(text):
    return dict(role='user', content=text)


def history(size):
    """A synthetic room-record conversation of about 8K, 32K, 64K or 128K tokens."""
    return json.loads(json.dumps(_fixture['histories'][size]))


def room_request(turns):
    return dict(model=MODEL, messages=turns, tools=TOOLS, reasoning_effort='none',
                max_tokens=128, temperature=0, seed=4303, tern_verify=True)


def coding_task(system):
    return dict(messages=[system, user(
        'In Python, write a stable merge of two sorted iterators using only next and yield. '
        'Handle empty iterators. Explain how ties are handled.')], max_tokens=180)


def phase(port):
    try:
        return call(port)['status']['phase']
    except NotRunning:
        return None  # No key, or one left behind by a killed server.


def idle():
    """Refuse to start while another model is resident or memory pressure is elevated."""
    check_idle()
    for port in (REGULAR, PRIVATE):
        require(phase(port) in (None, 'unloaded'), f'Resident Tern on port {port}')


def wait_ready():
    # A model load can briefly raise pressure. Pause until it returns to normal.
    for attempt in range(21):
        try:
            idle()
            return
        except RuntimeError as error:
            if 'memory pressure' not in str(error) or attempt == 20:
                raise
            if attempt % 6 == 0:
                print('Waiting for normal memory pressure', attempt*5, flush=True)
            time.sleep(5)


@contextmanager
def process(folder, binary=BINARY):
    """A worker on a private pipe, outside any HTTP server."""
    idle()
    view = folder/'weights'
    if not view.exists():
        stage_weights(view)
        stage_drafter(view)
    with subprocess.Popen([binary, view, 'serve'], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            ready = json.loads(proc.stdout.readline())
            require(ready.get('ready') and ready.get('supports_speculative'), 'Worker unavailable')
            yield proc
        finally:
            proc.terminate()
            proc.wait(timeout=15)


def request(proc, req):
    """Send one request. Returns the visible tokens, any traced score blocks and the final metrics."""
    proc.stdin.write(json.dumps(req).encode()+b'\n')
    proc.stdin.flush()
    tokens, blocks = [], []
    for line in proc.stdout:
        event = json.loads(line)
        if 'token' in event:
            tokens.append(event['token'])
        elif 'rows' in event:
            blocks.append(event)
        elif 'finish' in event:
            require(not event.get('draft_fallback') and not event.get('reasoning'), 'Unexpected fallback or reasoning')
            return tokens, blocks, event
    raise RuntimeError('Worker stopped')


@contextmanager
def isolated():
    """A release server with drafting enabled on the private port, while the regular one is idle."""
    check_idle()
    require(phase(REGULAR) in (None, 'unloaded'), 'Regular Tern worker in use')
    require(phase(PRIVATE) is None, 'Test port already in use')
    cmd = [sys.executable, '-B', str(ROOT/'server.py'), '--port', str(PRIVATE), '--release', '--speculative']
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as proc:
        try:
            require(proc.stdout.readline().startswith('Tern ready') and call(PRIVATE)['speculative'],
                    'Speculative release server unavailable')
            # Keep reading the per-request log so a long run never blocks the server.
            threading.Thread(target=lambda: proc.stdout.read(), daemon=True).start()
            yield proc
        finally:
            proc.terminate()
            proc.wait(timeout=15)
