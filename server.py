"""Tern, a local Qwen4 endpoint with shared system and tool prefixes for cached sessions."""
import argparse
import hashlib
import json
import os
import re
import secrets
import select
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from tokenizers.decoders import DecodeStream
from chat import MODEL, WINDOW, Invalid, parse_calls, prepare, require

from diskcache import MIN_TOKENS, DiskCache
from memory import Watch
from model import MANIFEST, stage_drafter, stage_weights, tokenizer

HERE = Path(__file__).resolve().parent
RUNTIME = HERE/'.runtime'
PROBE = HERE/'probe'


CALL_END = 248059  # </tool_call>
SIDE_TOKENS = 16384
QUEUE = 8  # Requests that may wait for the active one.
QUEUE_SECONDS = 900
START_SECONDS = 300  # Loading the model normally takes seconds.


class MemoryPressure(RuntimeError):
    """macOS reports memory pressure above normal."""


LOW_MEMORY = ('Tern stopped because Mac memory pressure is elevated, and unloaded the model. Close some large '
              'apps, then try again. The next reply will take longer to start.')


def pressure_level():
    """macOS memory pressure: 1 normal, 2 elevated, 4 critical."""
    return int(subprocess.check_output(['sysctl','-n','kern.memorystatus_vm_pressure_level']))


class PressureGuard:
    """Tolerate brief pressure. Stop when it lasts over 30 seconds, or at once if critical."""
    LIMIT = 30

    def __init__(self):
        self.since = None

    def elevated(self):
        level, now = pressure_level(), time.monotonic()
        if level==1:
            self.since = None
            return False
        self.since = now if self.since is None else self.since
        if level>=4 or now-self.since>self.LIMIT:
            raise MemoryPressure('Mac memory pressure is elevated')
        return True


def check_ollama():
    conn = HTTPConnection('127.0.0.1',11434,timeout=2)
    try:
        conn.request('GET','/api/ps')
        resident = json.load(conn.getresponse())['models']
    except ConnectionRefusedError:
        resident = False  # Ollama itself is optional.
    except (OSError,ValueError,KeyError,TypeError):
        # A stalled Ollama may be loading a model. Report it, never mistake
        # its timeout for the client hanging up.
        raise RuntimeError('Ollama did not answer the resident-model check') from None
    finally:
        conn.close()
    if resident:
        raise RuntimeError('Ollama has a resident model. Wait for it to expire.')


def check_idle():
    """The strict check for benchmarks and validation: no tolerance for pressure."""
    check_ollama()
    if pressure_level()!=1:
        raise MemoryPressure('Mac memory pressure is elevated')


class Engine:
    def __init__(self, view, *, release=True):
        self.view = view
        self.worker = RUNTIME/('worker-release' if release else 'worker')
        self.speculative_supported = False
        self.disk = None
        self.disk_supported = False
        self.held = None  # Session and tokens of the worker's private checkpoint.
        self.active = None  # The same for a request in progress, and whether it is a side request.
        self.side_supported = False
        self.critical = False
        self.proc = None
        self.cancel_fd = None
        self.error = None
        self.memory = Watch()
        self.idle_guard = PressureGuard()
        self.idle_polled = 0
        self.lock = threading.Lock()
        self.status = dict(phase='unloaded')
        self.last = None
        self.idle_since = time.monotonic()

    def save(self):
        """Keep the private checkpoint on disk before the worker loses it. Best effort."""
        if not (self.disk and self.disk_supported and self.held and self.proc and self.proc.poll() is None):
            return
        session, tokens = self.held
        if len(tokens)<MIN_TOKENS or self.disk.current(session,tokens):
            return
        proc, started = self.proc, time.monotonic()
        timer = threading.Timer(90,proc.kill)
        partial = None
        try:
            # Checkpoints take about 40 KB per token with drafting data. Allow twice that.
            partial = self.disk.begin(session,tokens,80_000*len(tokens))
            if partial is None:
                print('conversation cache not saved: too little free disk space',flush=True)
                return
            self.status = dict(phase='saving')
            timer.start()
            proc.stdin.write(json.dumps(dict(save=str(partial))).encode()+b'\n')
            proc.stdin.flush()
            reply = json.loads(proc.stdout.readline())
            if reply.get('saved_to_disk') and reply['tokens']==len(tokens):
                self.disk.commit(session,partial,tokens,reply['drafting'])
                print(f'conversation cache saved: {len(tokens)} tokens in {time.monotonic()-started:.1f} s',flush=True)
        except (OSError,ValueError,KeyError) as exc:
            print('conversation cache not saved:',type(exc).__name__,flush=True)
        finally:
            timer.cancel()
            if partial is not None:
                shutil.rmtree(partial,ignore_errors=True)

    def close(self, keep=True):
        """Unload the worker. With keep, first save its checkpoint. Only do that while it is idle."""
        if keep:
            self.save()
        self.held = self.active = None
        if self.proc:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
            self.proc.stdin.close()
            self.proc.stdout.close()
            self.proc = None
        if self.cancel_fd is not None:
            os.close(self.cancel_fd)
            self.cancel_fd = None
        self.status = dict(phase='unloaded')

    def crowded(self):
        """While idle, whether lasting memory pressure means the model should go early."""
        now = time.monotonic()
        if now-self.idle_polled>5:
            # A request may have run since the last look. Only count unbroken idle readings.
            if now-self.idle_polled>10:
                self.idle_guard.since = None
            self.idle_polled = now
            try:
                self.idle_guard.elevated()
            except MemoryPressure:
                self.critical = pressure_level()>=4
                return True
        return False

    def stop_and_save(self):
        """After lasting memory pressure: end the active request, keep its checkpoint, unload."""
        if self.active and self.proc and self.cancel_fd is not None:
            timer = threading.Timer(60,self.proc.kill)
            timer.start()
            try:
                os.write(self.cancel_fd,b'x')
                for line in self.proc.stdout:
                    event = json.loads(line)
                    if 'finish' in event:
                        self.keep(event)
                        break
            except (OSError,ValueError):
                self.held = None
            finally:
                timer.cancel()
        self.close()

    def keep(self, event):
        """Record which checkpoint the worker holds once a request has ended."""
        session, tokens, side = self.active
        if not side:
            self.held = (session,tokens[:event['saved']]) if session and event.get('saved') else None
        self.active = None

    def cancel(self, events, timeout=120):
        """Stop the active generation and keep the worker and its caches.

        The worker checks between prefill chunks and decode steps. One chunk of
        a very long prompt takes about a second. Kill the worker if it fails
        to finish in time or cannot be cancelled."""
        proc = self.proc
        if self.status.get('phase')=='waiting':
            # Nothing was sent to the worker yet.
            events.close()
            self.status = dict(phase='unloaded' if proc is None else 'idle')
            return
        if proc is not None and self.status.get('phase')=='idle':
            return  # The worker already finished. Its next request drains nothing.
        if proc is None or self.cancel_fd is None:
            return self.close(keep=False)
        timer = threading.Timer(timeout,proc.kill)
        try:
            os.write(self.cancel_fd,b'x')
            timer.start()
            for event in events:
                if 'finish' in event:
                    return
        except Exception:
            pass
        finally:
            timer.cancel()
        self.close(keep=False)

    def generate(self, request):
        started = time.monotonic()
        check_ollama()
        guard = PressureGuard()
        while guard.elevated():
            # Loading or prefilling now would add to the pressure. Give it time to clear.
            self.status = dict(phase='waiting')
            yield dict(waiting=True)
            time.sleep(1)
        size = len(request['tokens'])
        self.memory.start(size,loaded=self.proc is not None and self.proc.poll() is None)
        if self.proc is None or self.proc.poll() is not None:
            self.close(keep=False)
            self.status = dict(phase='loading')
            read_end, self.cancel_fd = os.pipe()
            try:
                self.proc = subprocess.Popen([self.worker,self.view,'serve'],
                                             stdin=subprocess.PIPE,stdout=subprocess.PIPE,pass_fds=(read_end,),
                                             env=dict(os.environ,TERN_CANCEL_FD=str(read_end)))
            finally:
                os.close(read_end)
            # A worker that hangs here would hold the lock, and every later request, for good.
            timer = threading.Timer(START_SECONDS,self.proc.kill)
            timer.start()
            try:
                line = self.proc.stdout.readline()
            finally:
                timer.cancel()
            if not line:
                raise RuntimeError('The worker stopped or took too long while loading the model')
            ready = json.loads(line)
            if not ready['ready']:
                raise RuntimeError('Worker unavailable')
            self.disk_supported = ready.get('supports_disk',False)
            self.side_supported = ready.get('supports_side',False)
            if not ready.get('supports_cancel'):
                # The debug worker cannot stop early. Cancelling it means a reload.
                os.close(self.cancel_fd)
                self.cancel_fd = None
            # The debug worker has stock kernels and no attention-boundary step.
            self.speculative_supported = (ready.get('supports_speculative',False)
                                          and self.worker.name=='worker-release')
        if request.get('speculative') and not self.speculative_supported:
            raise RuntimeError('Speculative decoding needs the corrected release worker')
        session, tokens = request.get('cacheSession'), request['tokens']
        side = request.get('side',False) and self.side_supported
        if self.disk and self.disk_supported and not side:
            held = self.held and self.held[0]==session and tokens[:len(self.held[1])]==self.held[1]
            if not held:
                drafting = request.get('speculative',False)
                # Looking first marks the match as recently used, so saving does not evict it.
                found = session and self.disk.find(session,tokens,drafting)
                self.save()  # Another conversation is about to replace this one.
                # Saving can replace that match with a longer one, so look again.
                found = session and self.disk.find(session,tokens,drafting)
                if found:
                    request = dict(request,load=str(found[0]),loadTokens=found[1])
        self.active = (session,tokens,side)
        if not side:
            self.held = None
        self.status = dict(phase='prefill',input=size,processed=0,cached=0)
        try:
            self.proc.stdin.write(json.dumps(request).encode()+b'\n')
            self.proc.stdin.flush()
        except OSError:
            raise RuntimeError('Worker terminated') from None
        last_check = last_pressure = time.monotonic()
        for line in self.proc.stdout:
            now = time.monotonic()
            self.memory.poll()
            if now-last_pressure>2:
                guard.elevated()
                last_pressure = now
            if now-last_check>10:
                check_ollama()
                last_check = now
            if 'finish' in (event:=json.loads(line)):
                if (request.get('speculative') and event['finish']!='cancel'
                        and event.get('verification_dispatch')!='serial_reductions'):
                    # A release binary from before the kernel correction.
                    raise RuntimeError('Rebuild the Tern release worker for corrected speculative decoding')
                self.last = dict(event,input=size,seconds=round(now-started,3))
                self.error = None
                self.keep(event)
                print(json.dumps(self.last),flush=True)
                self.status = dict(phase='idle',saved=event['saved'])
                self.idle_since = now
                self.memory.finished()
                yield event
                return
            if 'processed' in event:
                self.status.update(event)
            else:
                self.status.update(phase='decode')
                if 'thinking_tokens' in event:
                    self.status.update(event)
            yield event
        raise RuntimeError('Worker terminated')


class ClientGone(Exception):
    """The client closed its connection during generation."""


class ToolCallError(RuntimeError):
    """The model finished normally but its tool call could not be parsed."""


def completion(events, tok, schemas, emit, opening=()):
    decoder = DecodeStream(skip_special_tokens=False)
    content, tool = [], list(opening)
    for event in events:
        if 'finish' in event:
            calls = []
            if tool and event['finish']=='stop':
                try:
                    calls = parse_calls(tok.decode(tool,skip_special_tokens=False),schemas)
                except Exception:
                    raise ToolCallError('the model produced an invalid tool call') from None
                for index, call in enumerate(calls):
                    emit(dict(tool_calls=[dict(index=index,**call)]))
            msg = dict(role='assistant',content=''.join(content))
            if calls:
                msg['tool_calls'] = calls
            return msg, ('tool_calls' if calls else event['finish']), event
        if 'token' not in event:
            emit(None)
            continue
        token = event['token']
        if opening and tool[-1]==CALL_END:
            emit(None)  # A forced call is complete. Ignore any comment after it.
        elif tool or (token==248058 and schemas):
            tool.append(token)
            emit(None)
        else:
            text = decoder.step(tok,token)
            if text:
                content.append(text)
                emit(dict(content=text))
    raise RuntimeError('Missing end of generation')


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def reply(self, code, data):
        raw = json.dumps(data).encode()
        self.send_response(code)
        self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def authorized(self):
        if self.headers.get('Origin') or not secrets.compare_digest(
                self.headers.get('Authorization','').encode(),self.server.auth):
            self.reply(401,dict(error=dict(message='local key required')))
            return False
        return True

    def do_GET(self):
        if not self.authorized():
            return
        if self.path=='/v1/models':
            return self.reply(200,dict(object='list',data=[dict(id=MODEL,object='model',
                                   owned_by='local',created=0,context_length=WINDOW)]))
        if self.path=='/health':
            engine = self.server.engine
            return self.reply(200,dict(model=MODEL,mode='opt-in',worker=engine.worker.name,
                                       shared_prefix=self.server.shared_prefix,speculative=self.server.speculative,
                                       status=engine.status,error=engine.error,
                                       memory_warning=engine.memory.warning,
                                       disk_cache=engine.disk.summary() if engine.disk else None,last=engine.last))
        self.reply(404,{})

    def do_POST(self):
        if not self.authorized():
            return
        if self.path not in ('/v1/chat/completions','/cache/clear'):
            return self.reply(404,{})
        engine = self.server.engine
        self.streaming = False
        self.events = None
        if not engine.lock.acquire(False) and not self.wait_turn():
            return
        try:
            if self.path=='/cache/clear':
                engine.close(keep=False)
                if engine.disk:
                    engine.disk.clear()
                engine.last = engine.error = None
                return self.reply(200,dict(cleared=True))
            try:
                self.connection.settimeout(30)
                n = int(self.headers.get('Content-Length','0'))
                require(0<n<=16*1024*1024 and not self.headers.get('Transfer-Encoding'),'size')
                data = json.loads(self.rfile.read(n))
                request,schemas = prepare(data,self.server.tok,shared_prefix=self.server.shared_prefix)
                draft = data.get('tern_speculative',self.server.speculative)
                require(type(draft) is bool,'invalid speculation flag')
                if request['sampler']=='ollama' and 'tern_speculative' not in data:
                    # This sampler drafts only when greedy. The default must not break its requests.
                    draft = draft and (request['temperature']==0 or request['topK']==1)
                if draft:
                    if not self.server.speculative:
                        return self.reply(400,dict(error=dict(message='Drafting is off. Start Tern without --no-speculative')))
                    if request['sampler']=='ollama' and request['temperature']>0 and request['topK']>1:
                        return self.reply(400,dict(error=dict(message=
                            'Use the native sampler for speculation or set tern_speculative to false')))
                    request['speculative'] = True
            except (TypeError,ValueError,KeyError,AttributeError,RecursionError) as exc:
                reason = str(exc) if isinstance(exc,Invalid) else type(exc).__name__
                print(time.strftime('%Y-%m-%d %H:%M:%S'),'request rejected:',reason,flush=True)
                return self.reply(400,dict(error=dict(message='invalid or unsupported Qwen4 request: '+reason)))
            self.respond(data,request,schemas)
        except (BrokenPipeError,ConnectionResetError,TimeoutError,ClientGone):
            # The client left or stopped reading. Keep the loaded worker.
            if self.events is not None:
                engine.cancel(self.events)
        except Exception as exc:
            if isinstance(exc,MemoryPressure) and self.events is not None and pressure_level()<4:
                # Stop generating, then keep the checkpoint so the conversation resumes quickly.
                engine.stop_and_save()
            elif not isinstance(exc,ToolCallError):
                engine.close(keep=False)
            message = (LOW_MEMORY if isinstance(exc,MemoryPressure) else
                       str(exc) if isinstance(exc,RuntimeError) else 'generation or tool parsing failed')
            # Kept until a request succeeds, so status can explain an unloaded worker.
            engine.error = dict(message=message,time=time.strftime('%Y-%m-%d %H:%M:%S'))
            print(engine.error['time'],'request failed:',type(exc).__name__,message,flush=True)
            if self.streaming:
                self.sse(dict(error=dict(message=message)))
            else:
                self.reply(503,dict(error=dict(message=message)))
        finally:
            engine.lock.release()

    def wait_turn(self):
        """Wait for the active request, so an agent's side requests and subagents are not refused."""
        server, busy = self.server, dict(error=dict(message='another request is active'))
        if self.path!='/v1/chat/completions':
            self.reply(429,busy)
            return False
        with server.waiting_lock:
            full = server.waiting>=QUEUE
            server.waiting += not full
        if full:
            self.reply(429,busy)
            return False
        deadline = time.monotonic()+QUEUE_SECONDS
        try:
            while not self.client_gone():
                if server.engine.lock.acquire(timeout=0.5):
                    return True
                if time.monotonic()>deadline:
                    self.reply(429,dict(error=dict(message='waited too long for the active request')))
                    return False
            return False
        finally:
            with server.waiting_lock:
                server.waiting -= 1

    def client_gone(self):
        """True once the peer has closed. Non-streaming replies write nothing
        until the end, so poll the socket instead of waiting for a write error."""
        try:
            if not select.select([self.connection],[],[],0)[0]:
                return False
            return self.connection.recv(1,socket.MSG_PEEK)==b''
        except (OSError,ValueError):
            return True

    def sse(self, packet):
        self.wfile.write(b'data: '+json.dumps(packet).encode()+b'\n\n')

    def respond(self,data,request,schemas):
        base = dict(id='chatcmpl-'+secrets.token_hex(10),created=int(time.time()),model=MODEL)
        def chunk(delta,finish=None):
            self.sse(dict(**base,object='chat.completion.chunk',
                          choices=[dict(index=0,delta=delta,finish_reason=finish)]))
        probed = time.monotonic()
        def emit(delta):
            nonlocal probed
            if time.monotonic()-probed>0.5:
                probed = time.monotonic()
                if self.client_gone():
                    raise ClientGone()
            if self.streaming:
                if delta is None:
                    self.wfile.write(b': progress\n\n')
                else:
                    chunk(delta)
        if data.get('stream'):
            self.send_response(200)
            self.send_header('Content-Type','text/event-stream')
            self.send_header('Cache-Control','no-cache')
            self.end_headers()
            self.streaming = True
            chunk(dict(role='assistant'))
        opening = request.pop('opening',())
        # Short forced calls, such as an agent's permission checks, get their own small cache.
        if opening and len(request['tokens'])<=SIDE_TOKENS:
            request['side'] = True
        events = self.events = self.server.engine.generate(request)
        msg,finish,last = completion(events,self.server.tok,schemas,emit,opening)
        n = len(request['tokens'])
        usage = dict(prompt_tokens=n,completion_tokens=last['count'],total_tokens=n+last['count'],
                     prompt_tokens_details=dict(cached_tokens=last.get('cached',0)),
                     completion_tokens_details=dict(reasoning_tokens=last['reasoning']))
        if self.streaming:
            chunk({},finish)
            if (data.get('stream_options') or {}).get('include_usage'):
                self.sse(dict(**base,object='chat.completion.chunk',choices=[],usage=usage))
            self.wfile.write(b'data: [DONE]\n\n')
        else:
            self.reply(200,dict(**base,object='chat.completion',usage=usage,
                                choices=[dict(index=0,message=msg,finish_reason=finish)]))


class LocalServer(ThreadingHTTPServer):
    waiting = 0  # Requests waiting for the active one.
    waiting_lock = threading.Lock()
    pruned = float('-inf')  # When old conversation caches were last removed.

    def service_actions(self):
        e = self.engine
        if e.disk and time.monotonic()-self.pruned>3600 and e.lock.acquire(False):
            self.pruned = time.monotonic()
            try:
                e.disk.prune()
            finally:
                e.lock.release()
        if e.proc and e.lock.acquire(False):
            try:
                e.critical = False
                if time.monotonic()-e.idle_since>self.idle or e.crowded():
                    e.close(keep=not e.critical)
            finally:
                e.lock.release()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=11541)
    parser.add_argument('--speculative',action=argparse.BooleanOptionalAction,default=None,
                        help='draft with the Qwen4 MTP head (default: on, off for --debug)')
    parser.add_argument('--shared-prefix',action=argparse.BooleanOptionalAction,default=True,
                        help='reuse matching system and tool prefixes across cached sessions (default: on)')
    parser.add_argument('--idle',type=int,default=3600,
                        help='seconds without a request before the model and its caches unload (default: 3600)')
    parser.add_argument('--disk-cache',action=argparse.BooleanOptionalAction,default=False,
                        help='keep conversation caches in ~/Library/Caches/tern across unloads (default: off)')
    parser.add_argument('--notify',action=argparse.BooleanOptionalAction,default=True,
                        help='show a macOS notification when memory runs low (default: on)')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--release',action='store_true',help='run the optimized worker (default)')
    mode.add_argument('--debug',dest='release',action='store_false',help='run the worker built by build.sh --debug')
    parser.set_defaults(release=True)
    args = parser.parse_args(argv)
    if args.speculative and not args.release:
        parser.error('--speculative needs the corrected release worker, not --debug')
    if args.speculative is None:
        args.speculative = args.release
    if not os.access(RUNTIME/('worker-release' if args.release else 'worker'),os.X_OK):
        build = './build.sh' + ('' if args.release else ' --debug')
        parser.error('Build the selected worker first with '+build)
    return args


def bearer(path):
    """Keep one key per port, so open clients survive a restart. Delete the file to replace it."""
    try:
        key = path.read_text()
        if re.fullmatch('[0-9a-f]{64}',key):
            return key
    except FileNotFoundError:
        pass
    key = secrets.token_hex(32)
    path.write_text(key)
    return key


def main():
    args = parse_args()
    os.umask(0o077)
    expected = json.loads((PROBE/'origin.json').read_text())['shader_sha256']
    with (RUNTIME/'mlx.metallib').open('rb') as f:
        require(hashlib.file_digest(f,'sha256').hexdigest()==expected,'shader mismatch')
    with tempfile.TemporaryDirectory(dir=RUNTIME) as tmp, LocalServer(('127.0.0.1',args.port),Handler) as s:
        view = Path(tmp)/'weights'
        stage_weights(view)
        if args.speculative:
            stage_drafter(view)
        s.tok = tokenizer()
        s.engine = Engine(view,release=args.release)
        s.engine.memory.notifications = args.notify
        if args.disk_cache:
            with s.engine.worker.open('rb') as f:
                build = hashlib.file_digest(f,'sha256').hexdigest()
            s.engine.disk = DiskCache(dict(version=1,worker=build,model=MANIFEST))
        s.idle = args.idle
        s.shared_prefix = args.shared_prefix
        s.speculative = args.speculative
        s.auth = ('Bearer '+bearer(RUNTIME/f'key-{s.server_port}')).encode()
        signal.signal(signal.SIGTERM,signal.default_int_handler)
        signal.signal(signal.SIGHUP,signal.default_int_handler)
        try:
            print(f'Tern ready at http://127.0.0.1:{s.server_port}/v1',flush=True)
            s.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            # A reply in progress still owns the worker, so only save when it is free.
            s.engine.close(keep=s.engine.lock.acquire(False))


if __name__=='__main__':
    main()
