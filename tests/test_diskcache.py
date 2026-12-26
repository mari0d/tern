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
    partial = cache.begin(session,0)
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

    def test_other_builds_and_unfinished_saves_are_removed(self):
        write(self.cache,'a',A)
        self.cache.begin('b',0)
        self.assertIsNotNone(DiskCache(ID,self.root).find('a',[*A,1],True))
        self.assertEqual(len(list(self.root.iterdir())),1)
        self.assertIsNone(DiskCache(dict(ID,worker='new'),self.root).find('a',[*A,1],True))
        self.assertEqual(list(self.root.iterdir()),[])

    def test_private_and_nameless(self):
        os.umask(0o022)
        write(self.cache,'secret-session',A)
        self.assertEqual(self.root.stat().st_mode & 0o77,0)
        self.assertEqual(self.cache.folder('secret-session').stat().st_mode & 0o77,0)
        self.assertNotIn('secret',str(list(self.root.rglob('*'))))

    def test_limits(self):
        for i,name in enumerate('abcde'):
            write(self.cache,name,A)
            os.utime(self.cache.folder(name)/'meta.json',(time.time()-100+i,)*2)
        self.assertEqual(self.cache.summary()['conversations'],3)
        self.assertIsNone(self.cache.find('a',[*A,1],True))
        self.assertIsNotNone(self.cache.find('e',[*A,1],True))
        for name in 'cde':
            os.utime(self.cache.folder(name)/'meta.json',(time.time()-8*86400,)*2)
        self.cache.prune()
        self.assertEqual(self.cache.summary()['conversations'],0)
        with patch('diskcache.shutil.disk_usage',return_value=Mock(free=21*2**30)):
            self.assertIsNone(self.cache.begin('a',2*2**30))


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
        self.engine.disk_supported = True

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
        self.engine.active = ('a',A)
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
        os.utime(self.engine.disk.folder('old')/'meta.json',(time.time()-8*86400,)*2)
        self.engine.proc = None
        LocalServer.service_actions(Mock(engine=self.engine,idle=1e12,pruned=float('-inf')))
        self.assertEqual(self.engine.disk.summary()['conversations'],0)


if __name__=='__main__':
    unittest.main()
