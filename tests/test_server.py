"""Server and adapter checks. No GPU, sockets to other hosts or inference needed."""
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import threading
import time
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent/'checks'))
from chat import MODEL, parse_calls, prepare, previous, render  # noqa: E402
from server import Engine, Handler, LocalServer, completion, parse_args, tokenizer  # noqa: E402

# Token counts and hashes of the release-check prompts as validated on the GPU.
VALIDATED = {
    '682': (682, '622cfa6703b05f87080da58fb42b89561ae9825c1c1ba8ece13308fd2bcd0705'),
    '2045': (2045, '834c4575a9d5d014c3a8a6d7d0ed722af56abd994753bd328f36cd39ff5aaa36'),
    '2046': (2046, '423d8634acaacd3638b181fae69e29f26aa64e76fd9eba26032cafc3c197aefe'),
    '2047': (2047, '61eabf1a11cb8ec9dc8ca8febf2b5362f3ce27dda0944b7d6145a6968b61f4a6'),
    '2048': (2048, '82b409adb32c2e9c118d830927a0cb082f6e05dd26b0c444c129833a98fe53fe'),
    '2049': (2049, 'b70f852419c9ee73dfc9af5017fd47925fc7dd05d60df51c4854de1f31c1d900'),
    '8k': (8316, 'd0ff0b02687b7a2d62c6a9072b24c08519e8b1347c2bee468076ee778f64a160'),
    '32k': (32863, '26fbf98e2dbb1fc1f720947dcbcda3893aa58b7606177bf5298bc5ddb6266a94'),
    '128k': (131201, '201f31abb2ee6b4b6c6b3198ba84a5ba636927ddc62b39ab64f79f50321ddb53'),
}

READ = dict(name='read_file',parameters=dict(type='object',properties={
    'file_path':dict(type='string'),'offset':dict(type='integer')},required=['file_path'],
    additionalProperties=False))
CALL = '<tool_call>\n<function=read_file>\n<parameter=file_path>\n002\n</parameter>\n' \
       '<parameter=offset>\n2\n</parameter>\n</function>\n</tool_call>'
TOOLS = [dict(type='function',function=READ)]
SCHEMAS = {'read_file': READ['parameters']}
MSG = dict(role='user',content='Hi')
REQUEST = dict(model=MODEL,messages=[MSG])


class WorkerModeTests(unittest.TestCase):
    def test_release_default_and_explicit_modes(self):
        self.assertEqual(Engine(None).worker.name,'worker-release')
        with patch('server.os.access',return_value=True) as access:
            for flags, expected in [([], 'worker-release'), (['--release'], 'worker-release'),
                                    (['--debug'], 'worker')]:
                engine = Engine(None,release=parse_args(flags).release)
                self.assertEqual(engine.worker.name,expected)
                self.assertEqual(access.call_args.args[0],engine.worker)

    def test_no_fallback_or_conflicting_modes(self):
        with patch('server.os.access',return_value=False), patch('sys.stderr',new=io.StringIO()) as err:
            for flags in [[], ['--debug'], ['--release','--debug']]:
                with self.assertRaises(SystemExit) as failure:
                    parse_args(flags)
                self.assertEqual(failure.exception.code,2)
            self.assertIn('build.sh\n',err.getvalue())
            self.assertIn('build.sh --debug',err.getvalue())
            self.assertIn('not allowed with argument',err.getvalue())


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = tokenizer()

    def setUp(self):
        # Option parsing checks for a built worker. These tests need none.
        built = patch('server.os.access',return_value=True)
        built.start()
        self.addCleanup(built.stop)

    def events(self, text='hi', finish='stop', cached=0):
        ids = self.tok.encode(text,add_special_tokens=False).ids
        yield dict(processed=77)
        yield dict(thinking_tokens=32)
        yield from (dict(token=i) for i in ids)
        yield dict(finish=finish,count=len(ids)+33,reasoning=32,cached=cached)

    def test_validated_prompts(self):
        from release_check import cases
        for n,(label,body) in enumerate(cases(),1):
            with self.subTest(label=label):
                req,_ = prepare(dict(body,tern_cache=f'{n:032x}'),self.tok,shared_prefix=True)
                digest = sha256(json.dumps(req['tokens']).encode()).hexdigest()
                self.assertEqual((len(req['tokens']),digest),VALIDATED[label])

    def test_options(self):
        data,_ = prepare(dict(REQUEST,seed=0,temperature=0,reasoning_effort='none'),self.tok)
        self.assertFalse(data['thinking'])
        self.assertEqual(data['tokens'][-1],248069)
        self.assertEqual(data['seed'],0)
        for invalid in [dict(model='other'),dict(n=2),dict(top_p=.7),dict(temperature=float('nan')),
                        dict(top_k=-1),dict(max_tokens=16385),dict(seed=-1),dict(stop='x'),
                        dict(messages=[]),dict(messages=[dict(role='tool',tool_call_id='foo')]),
                        dict(messages=[dict(role='user',content=[dict(type='image_url')])])]:
            with self.subTest(invalid=invalid),self.assertRaises(ValueError):
                prepare({**REQUEST,**invalid},self.tok)
        with patch('chat.encode',return_value=([1]*262143,[0]*262143)):
            with self.assertRaises(ValueError):
                prepare(dict(REQUEST,max_tokens=2),self.tok)

    def test_thinking_budget(self):
        data,_ = prepare(REQUEST,self.tok)
        self.assertNotIn('thinkingBudget',data)
        for name in ('thinking_budget','tern_thinking_budget'):
            data,_ = prepare({**REQUEST,name:8192},self.tok)
            self.assertEqual(data['thinkingBudget'],8192)
            self.assertEqual(data['thinkingClose'].count(248069),1)
        data,_ = prepare(dict(REQUEST,thinking_budget=9,tern_thinking_budget=8),self.tok)
        self.assertEqual(data['thinkingBudget'],8)
        # A budget above the output limit shrinks. A tiny output limit leaves no room for one.
        data,_ = prepare(dict(REQUEST,thinking_budget=32768,max_tokens=4000),self.tok)
        self.assertEqual(data['thinkingBudget'],2000)
        self.assertNotIn('thinkingBudget',prepare(dict(REQUEST,thinking_budget=99,max_tokens=8),self.tok)[0])
        self.assertNotIn('thinkingBudget',
                         prepare(dict(REQUEST,thinking_budget=99,reasoning_effort='none'),self.tok)[0])
        self.assertFalse(prepare(dict(REQUEST,thinking_budget=0),self.tok)[0]['thinking'])
        for bad in (-1,True,'8192',1.5):
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                prepare(dict(REQUEST,thinking_budget=bad),self.tok)

    def test_sampler_is_opt_in(self):
        req = dict(REQUEST,seed=4303,temperature=0.3)
        native,_ = prepare(req,self.tok)
        self.assertEqual(native['sampler'],'native')
        for mode in ('native','ollama'):
            self.assertEqual(prepare(dict(req,tern_sampler=mode),self.tok)[0],dict(native,sampler=mode))
        for invalid in (None,'','other',False,[],{}):
            with self.assertRaises(ValueError):
                prepare(dict(req,tern_sampler=invalid),self.tok)

    def test_cache_is_opt_in(self):
        default,_ = prepare(REQUEST,self.tok)
        self.assertIsNone(default['cacheSession'])
        self.assertFalse(default['verify'])
        key = '0123456789abcdef'*2
        request,_ = prepare(dict(REQUEST,tern_cache=key,tern_verify=True),self.tok)
        self.assertEqual(request['cacheSession'],key)
        self.assertTrue(request['verify'])
        self.assertEqual(request['tokens'],default['tokens'])
        for value in ('',True,42,[],key+'0','q'*32):
            with self.assertRaises(ValueError):
                prepare(dict(REQUEST,tern_cache=value),self.tok)
        with self.assertRaises(ValueError):
            prepare(dict(REQUEST,tern_verify='yes'),self.tok)

    def test_shared_prefix_policy(self):
        key = 'a'*32
        system = dict(role='system',content='東京 alpha '*2500)
        user = dict(role='user',content='bravo '*4000)
        req = dict(REQUEST,tern_cache=key,messages=[system,user])
        def size(data,default=False):
            return prepare(data,self.tok,shared_prefix=default)[0]['sharedTokens']
        self.assertEqual(size(req),0)
        self.assertEqual(size(req,True),3584)
        self.assertEqual(size(dict(req,tern_shared_prefix=True)),3584)
        self.assertEqual(size(dict(req,tern_shared_prefix=False),True),0)
        self.assertEqual(size(dict(req,tern_cache=None),True),0)
        self.assertEqual(size(dict(req,messages=[user,system,user]),True),0)
        self.assertEqual(size(dict(req,messages=[dict(role='developer',content='猫 '*350),user]),True),512)
        for bad in ('on',1,None,[]):
            with self.assertRaises(ValueError):
                size(dict(req,tern_shared_prefix=bad))
        self.assertTrue(parse_args([]).shared_prefix)
        self.assertFalse(parse_args(['--no-shared-prefix']).shared_prefix)
        self.assertTrue(parse_args(['--shared-prefix']).shared_prefix)

    def test_idle_unload(self):
        engine = Mock(lock=threading.Lock(),idle_since=time.monotonic())
        engine.crowded.return_value = False
        server = Mock(engine=engine,idle=90,pruned=0)
        LocalServer.service_actions(server)
        engine.close.assert_not_called()
        engine.idle_since -= 91
        with engine.lock:
            LocalServer.service_actions(server)
            engine.close.assert_not_called()
        LocalServer.service_actions(server)
        engine.close.assert_called_once()
        self.assertFalse(engine.lock.locked())

    def test_idle_worker_yields_to_memory_pressure(self):
        engine = Mock(lock=threading.Lock(),idle_since=time.monotonic())
        engine.crowded.return_value = True
        LocalServer.service_actions(Mock(engine=engine,idle=3600,pruned=0))
        engine.close.assert_called_once()
        def crowded(levels, step=6):
            engine = Engine('view')
            out = False
            for i,level in enumerate(levels):
                with patch('server.pressure_level',return_value=level), \
                        patch('server.time.monotonic',return_value=1000+step*i):
                    out = engine.crowded() or out
            return out
        self.assertTrue(crowded([1]+[2]*8))
        self.assertFalse(crowded([1,2,2,1]*6))
        self.assertFalse(crowded([2]*8,step=20))  # Requests ran in between.
        self.assertTrue(crowded([1,4]))

    def test_key_survives_restart(self):
        from tempfile import TemporaryDirectory
        from server import bearer
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'key-1'
            first = bearer(path)
            self.assertRegex(first,'^[0-9a-f]{64}$')
            self.assertEqual(bearer(path),first)
            path.write_text('damaged')
            self.assertNotEqual(bearer(path),'damaged')

    def test_round_trip(self):
        calls = parse_calls(CALL+'\n'+CALL,SCHEMAS)
        self.assertEqual(previous(calls[0]),CALL)
        self.assertEqual(json.loads(calls[0]['function']['arguments']),dict(file_path='002',offset=2))
        results = [dict(role='tool',content=f'result-{i}',tool_call_id=c['id']) for i,c in enumerate(calls)]
        prompt,registry = render([MSG,dict(role='assistant',content=None,tool_calls=calls),*results[::-1]],
                                 tools=TOOLS)
        self.assertEqual(registry,SCHEMAS)
        self.assertLess(prompt.index('result-0'),prompt.index('result-1'))
        self.assertIn('<think></think>'+CALL,prompt)
        self.assertTrue(prompt.endswith('<|im_start|>assistant\n<think>'))

    def test_bad_calls(self):
        for bad in [CALL+'garbage',CALL+CALL[:-9],CALL.replace('read_file','other'),
                    CALL.replace('file_path','unknown'),CALL.replace('\n2\n','\nfalse\n'),
                    CALL.replace('offset','file_path'),'<tool_call><function=read_file></function></tool_call>']:
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                parse_calls(bad,SCHEMAS)

    def test_missing_last_tag(self):
        bare = CALL.removesuffix('</tool_call>').rstrip()
        for text,count in ((bare,1),(bare+'\n',1),(CALL+'\n'+bare,2)):
            with self.subTest(text=text):
                calls = parse_calls(text,SCHEMAS)
                self.assertEqual([previous(c) for c in calls],[CALL]*count)
        for bad in (bare+'\nDone.',bare+CALL,bare.removesuffix('</function>'),bare+'\n</tool'):
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                parse_calls(bad,SCHEMAS)
        msg,finish,_ = completion(self.events(bare,'length'),self.tok,SCHEMAS,lambda _: None)
        self.assertEqual((msg.get('tool_calls'),finish),(None,'length'))

    def test_truncated_call_never_emitted(self):
        parts = []
        msg,finish,_ = completion(self.events(CALL,'length'),self.tok,SCHEMAS,parts.append)
        self.assertNotIn('tool_calls',msg)
        self.assertEqual(finish,'length')
        self.assertFalse(any(parts))

    def test_streaming_unicode(self):
        text = 'Bücher • สวัสดี 🇹🇭\n'
        out = []
        msg,reason,_ = completion(self.events(text),self.tok,{},out.append)
        self.assertEqual(msg['content'],text)
        self.assertEqual(''.join(d['content'] for d in out if d),text)
        self.assertEqual(reason,'stop')

    def handler(self, body, text, auth='Bearer test', path='/v1/chat/completions', busy=False, cached=0, flags=()):
        h = Handler.__new__(Handler)
        args = parse_args(flags)
        h.server = Mock(auth=b'Bearer test',tok=self.tok,shared_prefix=args.shared_prefix,
                        speculative=args.speculative)
        h.server.engine.generate.return_value = self.events(text,cached=cached)
        h.path = path
        h.server.engine.lock.acquire.return_value = not busy
        raw = json.dumps(body).encode()
        h.headers = {'Content-Length':str(len(raw)), 'Authorization':auth}
        h.rfile = io.BytesIO(raw)
        h.wfile = io.BytesIO()
        h.connection = Mock()
        h.client_gone = Mock(return_value=False)
        h.send_response = Mock()
        h.send_header = Mock()
        h.end_headers = Mock()
        h.do_POST()
        return h

    def test_shared_prefix_endpoint_default(self):
        key = 'a'*32
        messages = [dict(role='system',content=' shared'*1200),dict(role='user',content='hello')]
        for flags,session,expected in [((),key,1024),(('--no-shared-prefix',),key,0),((),None,0)]:
            body = dict(REQUEST,messages=messages)
            if session:
                body['tern_cache'] = session
            h = self.handler(body,'hello',flags=flags)
            request = h.server.engine.generate.call_args.args[0]
            self.assertEqual(request['cacheSession'],session)
            self.assertEqual(request['sharedTokens'],expected)

    def test_speculative_policy(self):
        flags,off = (),('--no-speculative',)
        for mode,params,expected in [
            (off,{},False),(flags,{},True),(('--speculative',),{},True),(flags,dict(tern_speculative=False),False),
            # The Ollama-compatible sampler can't draft when sampling, so the default steps aside.
            (flags,dict(tern_sampler='ollama'),False),(off,dict(tern_sampler='ollama'),False),
            (flags,dict(tern_sampler='ollama',temperature=0),True),
            (flags,dict(tern_sampler='ollama',top_k=1),True),
            (flags,dict(tern_sampler='ollama',tern_speculative=False),False),
        ]:
            h = self.handler(dict(REQUEST,**params),'hello',flags=mode)
            request = h.server.engine.generate.call_args.args[0]
            self.assertIs(request.get('speculative',False),expected)
        for mode,params in [(off,dict(tern_speculative=True)),(flags,dict(tern_sampler='ollama',tern_speculative=True)),
                            (flags,dict(tern_speculative=1)),(flags,dict(tern_speculative=None))]:
            h = self.handler(dict(REQUEST,**params),'hello',flags=mode)
            h.send_response.assert_called_once_with(400)
            h.server.engine.generate.assert_not_called()

    def test_invalid_tool_call_keeps_worker(self):
        # The worker finished normally. Only the reply is unusable.
        for stream in (False,True):
            h = self.handler(dict(REQUEST,tools=TOOLS,stream=stream),CALL+'garbage')
            h.server.engine.close.assert_not_called()
            h.server.engine.lock.release.assert_called_once()
            self.assertIn(b'invalid tool call',h.wfile.getvalue())
            self.assertNotIn(b'garbage',h.wfile.getvalue())
            if not stream:
                h.send_response.assert_called_once_with(503)
        h = self.handler(REQUEST,'hello')
        h.server.engine.generate.return_value = iter([dict(processed=1)])
        h.rfile.seek(0)
        h.wfile = io.BytesIO()
        h.do_POST()
        h.server.engine.close.assert_called_once()

    def test_pressure_must_last(self):
        from server import MemoryPressure, PressureGuard
        def run(levels, step=2):
            guard = PressureGuard()
            for i,level in enumerate(levels):
                with patch('server.pressure_level',return_value=level), \
                        patch('server.time.monotonic',return_value=100+step*i):
                    guard.elevated()
        run([1,2,2,1]*20)
        run([2]*16)  # Exactly 30 seconds is still tolerated.
        run([2]*15+[1]+[2]*15)
        for levels in ([2]*17,[1,1,4]):
            with self.assertRaises(MemoryPressure):
                run(levels)

    def test_waits_for_pressure_to_clear(self):
        ready = json.dumps(dict(ready=True)).encode()+b'\n'
        done = json.dumps(dict(finish='stop',saved=0,count=1)).encode()+b'\n'
        engine = Engine('view')
        proc = Mock(stdout=io.BytesIO(ready+done))
        with patch('server.check_ollama'), patch('server.pressure_level',side_effect=[2,2,1]), \
                patch('server.time.sleep'), patch('builtins.print'), patch.object(engine.memory,'start'), \
                patch('server.subprocess.Popen',return_value=proc) as spawn:
            events = engine.generate(dict(tokens=[1]))
            self.assertEqual(next(events),dict(waiting=True))
            self.assertEqual(engine.status['phase'],'waiting')
            spawn.assert_not_called()
            self.assertEqual(list(events)[-1]['finish'],'stop')
        # A client that leaves while waiting must not start its request later.
        engine = Engine('view')
        with patch('server.check_ollama'), patch('server.pressure_level',return_value=2), \
                patch('server.subprocess.Popen') as spawn:
            events = engine.generate(dict(tokens=[1]))
            next(events)
            engine.cancel(events)
            self.assertEqual(list(events),[])
            self.assertEqual(engine.status['phase'],'unloaded')
            spawn.assert_not_called()

    def test_worker_that_never_starts(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp, patch('server.check_ollama'), \
                patch('server.pressure_level',return_value=1), patch('server.START_SECONDS',0.3):
            for script in ('exec sleep 60','exit 1'):
                with self.subTest(script=script):
                    engine = Engine('view')
                    engine.worker = Path(tmp)/'worker'
                    engine.worker.write_text('#!/bin/sh\n'+script+'\n')
                    engine.worker.chmod(0o700)
                    started = time.monotonic()
                    with patch.object(engine.memory,'start'), self.assertRaisesRegex(RuntimeError,'loading the model'):
                        list(engine.generate(dict(tokens=[1])))
                    self.assertLess(time.monotonic()-started,10)
                    engine.close(keep=False)
                    self.assertEqual(engine.status['phase'],'unloaded')

    def test_memory_pressure_is_explained(self):
        from server import MemoryPressure
        def interrupted():
            yield from list(self.events('partial'))[:-1]
            raise MemoryPressure('Mac memory pressure is elevated')
        for stream in (False,True):
            h = self.handler(REQUEST,'hello')
            h.server.engine.reset_mock()
            h.server.engine.generate.return_value = interrupted()
            body = json.dumps(dict(REQUEST,stream=stream)).encode()
            h.headers['Content-Length'] = str(len(body))
            h.rfile, h.wfile = io.BytesIO(body), io.BytesIO()
            with patch('builtins.print') as log, patch('server.pressure_level',return_value=2):
                h.do_POST()
            # Lasting pressure keeps the conversation on disk. Critical pressure is tested below.
            h.server.engine.stop_and_save.assert_called_once()
            h.server.engine.close.assert_not_called()
            self.assertIn(b'Close some large apps',h.wfile.getvalue())
            self.assertIn('memory pressure',h.server.engine.error['message'])
            self.assertTrue(h.server.engine.error['time'])
            self.assertIn('MemoryPressure',log.call_args.args)

    def test_critical_memory_pressure_unloads_at_once(self):
        from server import MemoryPressure
        def interrupted():
            yield from list(self.events('partial'))[:-1]
            raise MemoryPressure('Mac memory pressure is critical')
        h = self.handler(REQUEST,'hello')
        h.server.engine.reset_mock()
        h.server.engine.generate.return_value = interrupted()
        body = json.dumps(REQUEST).encode()
        h.headers['Content-Length'] = str(len(body))
        h.rfile, h.wfile = io.BytesIO(body), io.BytesIO()
        with patch('builtins.print'), patch('server.pressure_level',return_value=4):
            h.do_POST()
        h.server.engine.stop_and_save.assert_not_called()
        h.server.engine.close.assert_called_once_with(keep=False)

    def test_ollama_check_failures_are_reported(self):
        from server import check_idle
        for failure,message in [(TimeoutError(),'did not answer'),(ConnectionResetError(),'did not answer')]:
            with patch('server.HTTPConnection') as conn:
                conn.return_value.request.side_effect = failure
                with self.assertRaisesRegex(RuntimeError,message):
                    check_idle()
        with patch('server.HTTPConnection') as conn, patch('server.subprocess.check_output',return_value=b'1\n'):
            conn.return_value.request.side_effect = ConnectionRefusedError()
            check_idle()
            conn.return_value.request.side_effect = None
            with patch('server.json.load',return_value=dict(models=[1])):
                with self.assertRaisesRegex(RuntimeError,'resident model'):
                    check_idle()

    def test_drafting_requires_corrected_release(self):
        with patch('server.os.access',return_value=True), patch('sys.stderr',new=io.StringIO()) as err:
            with self.assertRaises(SystemExit):
                parse_args(['--debug','--speculative'])
            self.assertIn('corrected release worker',err.getvalue())
            for mode,expected in [([],True),(['--release'],True),(['--debug'],False),
                                  (['--no-speculative'],False),(['--debug','--no-speculative'],False)]:
                self.assertIs(parse_args(mode).speculative,expected)
        request = dict(tokens=[1],speculative=True)
        ready = json.dumps(dict(ready=True,supports_speculative=True)).encode()+b'\n'
        done = dict(finish='stop',saved=0,count=1)
        for release,dispatch,ok in [(False,'serial_reductions',False),(True,None,False),
                                    (True,'serial_reductions',True)]:
            row = dict(done,verification_dispatch=dispatch) if dispatch else done
            proc = Mock(stdout=io.BytesIO(ready+json.dumps(row).encode()+b'\n'))
            proc.poll.return_value = None
            engine = Engine('view',release=release)
            with patch('server.check_ollama'), patch('server.pressure_level',return_value=1), \
                    patch('server.subprocess.Popen',return_value=proc), \
                    patch('builtins.print'):
                if ok:
                    self.assertEqual(list(engine.generate(request))[-1]['finish'],'stop')
                else:
                    with self.assertRaisesRegex(RuntimeError,'release worker'):
                        list(engine.generate(request))
            self.assertEqual(proc.stdin.write.called,release)

    def test_disconnect_cancels_and_keeps_worker(self):
        for stream in (False,True):
            h = Handler.__new__(Handler)
            h.client_gone = Mock(side_effect=[False,True])
            h.server = Mock(tok=self.tok)
            h.streaming = stream
            h.wfile = io.BytesIO()
            h.send_response = h.send_header = h.end_headers = Mock()
            events = self.events('hello world '*20)
            h.server.engine.generate.return_value = events
            with patch('server.time.monotonic',side_effect=[float(i) for i in range(1000)]):
                with self.assertRaises(Exception) as gone:
                    h.respond(dict(stream=stream),dict(tokens=[1]),{})
            self.assertEqual(type(gone.exception).__name__,'ClientGone')
            self.assertIs(h.events,events)

    def test_engine_cancel(self):
        import os
        engine = Engine('view')
        r,w = os.pipe()
        engine.proc, engine.cancel_fd = Mock(), w
        engine.status = dict(phase='decode')
        done = dict(finish='cancel',saved=0)
        engine.cancel(iter([dict(token=1),done]))
        self.assertEqual(os.read(r,8),b'x')
        engine.proc.kill.assert_not_called()
        self.assertIsNotNone(engine.proc)
        # A worker that never finishes, or one that cannot be cancelled, is unloaded.
        for fd in (os.dup(w),None):
            engine.proc, engine.cancel_fd = Mock(), fd
            with patch.object(engine,'close') as close:
                engine.cancel(iter([dict(token=1)]))
                close.assert_called_once()
        # Already finished: nothing to cancel.
        engine.proc, engine.status = Mock(), dict(phase='idle')
        with patch.object(engine,'close') as close, patch('server.os.write') as write:
            engine.cancel(iter([]))
            close.assert_not_called()
            write.assert_not_called()
        os.close(r); os.close(w)

    def test_client_gone_probe(self):
        import socket
        h = Handler.__new__(Handler)
        a,b = socket.socketpair()
        h.connection = a
        self.assertFalse(h.client_gone())
        b.send(b'x')
        self.assertFalse(h.client_gone())
        self.assertEqual(a.recv(1),b'x')
        b.close()
        self.assertTrue(h.client_gone())
        a.close()
        self.assertTrue(h.client_gone())

    def test_rejection_names_the_reason_only(self):
        for bad,reason in [(dict(tool_choice='required'),'tool_choice needs tools'),(dict(tool_choice='always'),'unsupported tool_choice'),(dict(messages=[dict(role='user')]*1,stop='private words'),'unsupported generation option')]:
            with patch('builtins.print') as log:
                h = self.handler(dict(REQUEST,**bad),'hello')
            h.send_response.assert_called_once_with(400)
            self.assertIn(reason,json.loads(h.wfile.getvalue())['error']['message'])
            self.assertIn(reason,log.call_args.args)
            self.assertNotIn('private',str(log.call_args)+h.wfile.getvalue().decode())

    VERDICT = dict(type='function',function=dict(name='respond_in_schema',description='Respond',parameters=dict(
        type='object',required=['shouldBlock'],additionalProperties=False,
        properties=dict(shouldBlock=dict(type='boolean')))))
    OTHER = dict(type='function',function=dict(name='other',parameters=dict(type='object',properties={})))

    def test_required_tool_call(self):
        rest = '<parameter=shouldBlock>\nFalse\n</parameter>\n</function>\n</tool_call> \nThe command is safe.'
        named = dict(type='function',function=dict(name='respond_in_schema'))
        for choice,tools,text in [('required',[self.VERDICT],rest),(named,[self.OTHER,self.VERDICT],rest),
                                  ('required',[self.OTHER,self.VERDICT],'respond_in_schema>\n'+rest)]:
            h = self.handler(dict(REQUEST,reasoning_effort='high',tools=tools,tool_choice=choice),text)
            sent = h.server.engine.generate.call_args.args[0]
            opening = '<function=' if text!=rest else '<function=respond_in_schema>\n'
            self.assertTrue(self.tok.decode(sent['tokens'],skip_special_tokens=False).endswith(
                '<|im_start|>assistant\n<think></think><tool_call>\n'+opening))
            self.assertFalse(sent['thinking'])
            self.assertTrue(sent['side'])
            self.assertNotIn('opening',sent)
            result = json.loads(h.wfile.getvalue())['choices'][0]
            self.assertEqual(result['finish_reason'],'tool_calls')
            call = result['message']['tool_calls'][0]['function']
            self.assertEqual((call['name'],json.loads(call['arguments'])),('respond_in_schema',dict(shouldBlock=False)))

    def test_required_tool_call_never_guesses(self):
        # An incomplete or wrongly typed verdict is an error, so the client asks its user.
        for text in ('</function>\n</tool_call>','<parameter=shouldBlock>\nmaybe\n</parameter>\n</function>\n</tool_call>'):
            with patch('builtins.print'):
                h = self.handler(dict(REQUEST,tools=[self.VERDICT],tool_choice='required'),text)
            h.send_response.assert_called_once_with(503)

    def test_unknown_named_tool(self):
        with patch('builtins.print'):
            h = self.handler(dict(REQUEST,tools=[self.OTHER],tool_choice=dict(type='function',function=dict(name='x'))),'')
        h.send_response.assert_called_once_with(400)

    def test_long_forced_calls_use_the_main_cache(self):
        body = dict(REQUEST,tools=[self.VERDICT],tool_choice='required',messages=[dict(role='user',content=' a'*17000)])
        with patch('builtins.print'):
            h = self.handler(body,'')
        self.assertNotIn('side',h.server.engine.generate.call_args.args[0])

    def queue(self, waiting=0, gone=False):
        h = Handler.__new__(Handler)
        h.path = '/v1/chat/completions'
        h.server = Mock(waiting=waiting,waiting_lock=threading.Lock())
        h.server.engine.lock = threading.Lock()
        h.server.engine.lock.acquire()
        h.client_gone = Mock(return_value=gone)
        h.reply = Mock()
        return h

    def test_queue(self):
        h = self.queue()
        threading.Timer(0.2,h.server.engine.lock.release).start()
        self.assertTrue(h.wait_turn())
        self.assertTrue(h.server.engine.lock.locked())
        self.assertEqual(h.server.waiting,0)
        full = self.queue(waiting=8)
        self.assertFalse(full.wait_turn())
        full.reply.assert_called_once()
        self.assertEqual((full.reply.call_args.args[0],full.server.waiting),(429,8))
        gone = self.queue(gone=True)
        self.assertFalse(gone.wait_turn())
        gone.reply.assert_not_called()
        with patch('server.QUEUE_SECONDS',-1):
            late = self.queue()
            self.assertFalse(late.wait_turn())
        self.assertEqual(late.reply.call_args.args[0],429)

    def test_explicit_clear(self):
        clear = self.handler({},'',path='/cache/clear')
        clear.server.engine.close.assert_called_once()
        clear.server.engine.generate.assert_not_called()
        clear.server.engine.lock.release.assert_called_once()
        self.assertEqual(json.loads(clear.wfile.getvalue()),{'cleared':True})
        for auth,busy,status in [('Bearer wrong',False,401),('Bearer test',True,429)]:
            h = self.handler({},'',auth=auth,path='/cache/clear',busy=busy)
            h.server.engine.close.assert_not_called()
            h.send_response.assert_called_once_with(status)

    def test_endpoint_auth(self):
        h = self.handler(REQUEST,'hi','Bearer wrong')
        h.send_response.assert_called_once_with(401)
        h.server.engine.generate.assert_not_called()

    def test_plain_endpoint(self):
        h = self.handler(REQUEST,'hello')
        result = json.loads(h.wfile.getvalue())
        self.assertEqual(result['choices'][0]['message']['content'],'hello')
        self.assertEqual(result['usage']['prompt_tokens_details']['cached_tokens'],0)
        self.assertEqual(result['usage']['completion_tokens_details']['reasoning_tokens'],32)
        h.server.engine.lock.release.assert_called_once()

    def test_stream_tool_endpoint(self):
        body = dict(REQUEST,messages=[dict(MSG,content=' word'*600)],tern_cache='a'*32,
                    tools=TOOLS,stream=True,stream_options={'include_usage':True})
        h = self.handler(body,CALL,cached=512)
        data = [line[6:] for line in h.wfile.getvalue().splitlines() if line.startswith(b'data: ')]
        self.assertEqual(data.pop(),b'[DONE]')
        role,call,finish,usage = map(json.loads,data)
        self.assertEqual(role['choices'][0]['delta']['role'],'assistant')
        tool, = call['choices'][0]['delta']['tool_calls']
        self.assertEqual(previous(tool),CALL)
        self.assertEqual(finish['choices'][0]['finish_reason'],'tool_calls')
        self.assertEqual(usage['usage']['prompt_tokens_details']['cached_tokens'],512)
        self.assertGreater(usage['usage']['prompt_tokens'],512)
        self.assertNotIn(b'<tool_call>',h.wfile.getvalue())


if __name__=='__main__':
    unittest.main()
