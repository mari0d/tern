"""Conversation caches on disk: matching, privacy, limits and the server's save and load decisions."""
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import Mock, patch

from diskcache import DiskCache
from server import Engine, LocalServer, MemoryPressure

ID = dict(version=1,worker='w',model='m')
A = list(range(3000))


def write(cache, session, tokens, drafting=True):
    partial = cache.begin(session,tokens,0)
    (partial/'layer-0.safetensors').write_bytes(b'x'*100)
    cache.commit(session,partial,tokens,drafting)


class Store(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)/'tern'
        self.cache = DiskCache(ID,self.root)

    def test_exact_prefix_only(self):
        write(self.cache,'a',A)
        self.assertEqual(self.cache.find('a',[*A,1],True)[1],3000)
        self.assertTrue(self.cache.current('a',A))
        self.assertIsNone(self.cache.find('a',A,True))  # Nothing left to compute from.
        self.assertIsNone(self.cache.find('a',[*A[:-1],9,1],True))
        self.assertIsNone(self.cache.find('b',[*A,1],True))
        write(self.cache,'plain',A,drafting=False)
        self.assertIsNone(self.cache.find('plain',[*A,1],True))
        self.assertIsNotNone(self.cache.find('plain',[*A,1],False))

    def test_conversations_share_a_session(self):
        b = [*A[:1000],*range(50000,53000)]  # The same system prompt, then different text.
        write(self.cache,'s',A)
        write(self.cache,'s',b)
        self.assertEqual(self.cache.find('s',[*A,1],True)[1],3000)
        self.assertEqual(self.cache.find('s',[*b,1],True)[1],4000)
        # A later turn replaces only its own conversation.
        write(self.cache,'s',[*A,1,2])
        self.assertEqual(self.cache.summary()['conversations'],2)
        self.assertEqual(self.cache.find('s',[*A,1,2,3],True)[1],3002)
        self.assertEqual(self.cache.find('s',[*b,1],True)[1],4000)
        # A checkpoint without drafting data does not replace one that has it.
        write(self.cache,'s',[*A,1,2,3],drafting=False)
        self.assertEqual(self.cache.find('s',[*A,1,2,3,4],True)[1],3002)
        self.assertEqual(self.cache.find('s',[*A,1,2,3,4],False)[1],3003)

    def test_first_version_folders_still_load(self):
        write(self.cache,'s',A)
        folder = self.cache.saved()[0][1]
        meta = json.loads((folder/'meta.json').read_text())
        old = self.root/meta.pop('session')
        (folder/'meta.json').write_text(json.dumps(meta))
        folder.rename(old)
        self.assertEqual(DiskCache(ID,self.root).find('s',[*A,1],True),(old,3000))

    def test_other_builds_and_unfinished_saves_are_removed(self):
        write(self.cache,'a',A)
        self.cache.begin('b',A,0)
        self.assertIsNotNone(DiskCache(ID,self.root).find('a',[*A,1],True))
        self.assertEqual(len(list(self.root.iterdir())),1)
        self.assertIsNone(DiskCache(dict(ID,worker='new'),self.root).find('a',[*A,1],True))
        self.assertEqual(list(self.root.iterdir()),[])

    def test_private_and_nameless(self):
        os.umask(0o022)
        write(self.cache,'secret-session',A)
        self.assertEqual(self.root.stat().st_mode & 0o77,0)
        self.assertEqual(self.cache.saved()[0][1].stat().st_mode & 0o77,0)
        self.assertNotIn('secret',str(list(self.root.rglob('*'))))

    def test_limits(self):
        def age(name, seconds):
            os.utime(self.cache.find(name,[*A,1],True)[0]/'meta.json',(time.time()-seconds,)*2)
        for i,name in enumerate('abcdefghij'):
            write(self.cache,name,A)
            age(name,100-i)
        self.assertEqual(self.cache.summary()['conversations'],8)
        self.assertIsNone(self.cache.find('b',[*A,1],True))
        self.assertIsNotNone(self.cache.find('j',[*A,1],True))
        for i,name in enumerate('cdefghij'):
            age(name,100-i)
        self.cache.prune(room=3*13_000)  # Each takes a little over 12,000 bytes.
        self.assertEqual(self.cache.summary()['conversations'],3)
        self.assertIsNotNone(self.cache.find('j',[*A,1],True))
        for name in 'hij':
            age(name,8*86400)
        self.cache.prune()
        self.assertEqual(self.cache.summary()['conversations'],0)
        with patch('diskcache.shutil.disk_usage',return_value=Mock(free=21*2**30)):
            self.assertIsNone(self.cache.begin('a',A,2*2**30))


class Worker:
    """Stands in for the Swift worker's pipe. Replies are queued as requests arrive."""
    def __init__(self):
        self.requests, self.replies = [], []
        self.stdin, self.stdout = Mock(write=self.write), self
        self.poll = lambda: None
        self.kill = self.terminate = self.wait = Mock()
        self.close = Mock()

    def write(self, raw):
        r = json.loads(raw)
        self.requests.append(r)
        if 'save' in r:
            self.replies.append(dict(saved_to_disk=True,tokens=self.saved,drafting=True))
        else:
            self.saved = (len(r['tokens'])-1)//512*512
            self.replies.append(dict(finish='stop',saved=self.saved,count=1))

    def readline(self):
        return json.dumps(self.replies.pop(0)).encode()

    def __iter__(self):
        while self.replies:
            yield self.readline()


class Decisions(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for target,value in [('server.check_ollama',None),('server.pressure_level',1),('builtins.print',None)]:
            p = patch(target,return_value=value)
            p.start()
            self.addCleanup(p.stop)
        self.engine = Engine('view')
        self.engine.memory = Mock()
        self.engine.disk = DiskCache(ID,Path(tmp.name)/'t')
        self.start()

    def start(self):
        self.engine.proc = self.worker = Worker()
        self.engine.disk_supported = self.engine.side_supported = True

    def ask(self, session, tokens):
        list(self.engine.generate(dict(tokens=tokens,cacheSession=session)))
        return [r for r in self.worker.requests if 'tokens' in r][-1]

    def saves(self):
        return sum('save' in r for r in self.worker.requests)

    def test_unload_then_resume(self):
        self.assertNotIn('load',self.ask('a',A))
        self.engine.close()
        self.assertEqual(self.saves(),1)
        self.start()
        r = self.ask('a',[*A,7,8])
        self.assertEqual(r['loadTokens'],2560)
        # In memory now, so the next turn needs no disk.
        self.assertNotIn('load',self.ask('a',[*A,7,8,9]))
        # Unchanged checkpoints are not written twice.
        self.engine.close()
        self.assertEqual(self.saves(),0)

    def test_switching_conversations(self):
        b = list(range(9000,13000))
        self.ask('a',A)
        self.ask('b',b)
        self.assertEqual(self.saves(),1)
        self.assertEqual(self.ask('a',[*A,1])['loadTokens'],2560)
        self.assertEqual(self.saves(),2)
        self.ask(None,[1,2,3])  # A request without a session also replaces it.
        self.assertEqual(self.ask('b',[*b,1])['loadTokens'],3584)

    def test_two_conversations_in_one_session(self):
        b = [*A[:600],*range(9000,13000)]
        self.ask('s',A)
        self.assertNotIn('load',self.ask('s',b))
        for turn in range(3):
            self.assertEqual(self.ask('s',[*A,*range(turn)])['loadTokens'],2560)
            self.assertEqual(self.ask('s',[*b,*range(turn)])['loadTokens'],4096)
        self.assertEqual(self.engine.disk.summary()['conversations'],2)

    def test_going_back_to_an_earlier_turn(self):
        self.ask('s',A)
        self.engine.close()
        self.start()
        self.ask('s',[*A,*range(70000,72000)])
        # The saved earlier turn is replaced by the longer one, so it must not be offered.
        r = self.ask('s',[*A,*range(80000,82000)])
        self.assertTrue('load' not in r or Path(r['load']).exists())

    def test_saving_does_not_evict_the_one_needed(self):
        b = list(range(9000,13000))
        self.ask('s',b)
        with patch('diskcache.KEEP',2):
            self.ask('s',A)
            write(self.engine.disk,'other',A)
            self.assertIn('load',self.ask('s',[*b,1]))

    def test_side_requests_leave_the_conversation_alone(self):
        self.ask('s',A)
        for _ in range(2):
            list(self.engine.generate(dict(tokens=list(range(500,4000)),cacheSession='s',side=True)))
            self.assertNotIn('load',self.worker.requests[-1])
        self.assertEqual(self.saves(),0)
        self.assertEqual(self.engine.held,('s',A[:2560]))
        self.assertNotIn('load',self.ask('s',[*A,1]))
        self.engine.close()
        self.assertIsNotNone(self.engine.disk.find('s',[*A,1],True))
        self.assertEqual(self.engine.disk.summary()['conversations'],1)

    def test_pressure_during_a_side_request_keeps_the_conversation(self):
        self.ask('s',A)
        self.engine.cancel_fd = os.open(os.devnull,os.O_WRONLY)
        self.engine.active = ('s',[1]*3000,True)
        self.worker.replies = [dict(token=1),dict(finish='cancel',saved=512,count=3)]
        self.engine.stop_and_save()
        self.assertEqual(self.engine.disk.find('s',[*A,1],True)[1],2560)

    def test_small_or_disabled(self):
        self.ask('a',A[:1500])
        self.engine.close()
        self.assertEqual(self.saves(),0)
        self.start()
        self.engine.disk = None
        self.ask('a',A)
        self.engine.close()
        self.assertEqual(self.saves(),0)

    def test_lasting_pressure_stops_then_saves(self):
        self.engine.cancel_fd = os.open(os.devnull,os.O_WRONLY)
        self.engine.active = ('a',A,False)
        self.worker.saved = 2560
        self.worker.replies = [dict(token=1),dict(finish='cancel',saved=2560,count=3)]
        self.engine.stop_and_save()
        self.assertEqual(self.engine.disk.find('a',[*A,1],True)[1],2560)
        self.assertIsNone(self.engine.proc)

    def test_critical_pressure_skips_saving(self):
        self.ask('a',A)
        with patch('server.pressure_level',return_value=4), patch('server.time.monotonic',return_value=1e9):
            LocalServer.service_actions(Mock(engine=self.engine,idle=1e12,pruned=0))
        self.assertEqual(self.saves(),0)
        self.assertIsNone(self.engine.proc)
        # That does not stop a later, ordinary unload from saving.
        self.start()
        self.ask('a',A)
        LocalServer.service_actions(Mock(engine=self.engine,idle=-1e12,pruned=0))
        self.assertEqual(self.saves(),1)

    def test_old_caches_expire_while_running(self):
        write(self.engine.disk,'old',A)
        os.utime(self.engine.disk.saved()[0][1]/'meta.json',(time.time()-8*86400,)*2)
        self.engine.proc = None
        LocalServer.service_actions(Mock(engine=self.engine,idle=1e12,pruned=float('-inf')))
        self.assertEqual(self.engine.disk.summary()['conversations'],0)


if __name__=='__main__':
    unittest.main()
