"""Check the pinned worker build and sparse-attention transition without a GPU."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import build_release as build

sys.path.insert(0, str(Path(__file__).resolve().parent.parent/'checks'))
from release_check import retained  # noqa: E402


class ReleaseChecks(unittest.TestCase):
    def test_pinned_build(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            with patch.object(build, 'METAL', path):
                (path/'matmul.cpp').write_text('different revision')
                with self.assertRaisesRegex(ValueError,'Unexpected matmul'):
                    build.prepare(path)
            with patch.object(build, 'RUNTIME', path):
                f = path/'source/Libraries/MLXLMCommon/MTPSpeculativeTokenIterator.swift'
                f.parent.mkdir(parents=True)
                f.write_text('different revision')
                with self.assertRaisesRegex(ValueError,'Unexpected MTP'):
                    build.prepare_iterator()
                self.assertEqual(f.read_text(),'different revision')

    def test_nonunique_build_command(self):
        cmd = ['clang','-o','/a/metal.cpp.o']
        self.assertEqual(build.recipe([cmd],'/metal.cpp.o'),cmd)
        for commands in ([],[cmd,cmd]):
            with self.assertRaises(ValueError):
                build.recipe(commands,'/metal.cpp.o')

    def test_trace_stop_and_rejection(self):
        def block(inputs,outputs):
            return dict(inputs=inputs,rows=[dict(argmax=t,sha=str(t)) for t in outputs])
        trace = [block([4,9],[5,6]),block([5,248046],[248046,8])]
        meta = dict(count=3,finish='stop',draft_proposed=2,draft_accepted=1)
        self.assertEqual(retained([4,5],trace,meta),['5','248046'])
        with self.assertRaises(ValueError):
            retained([4,5],trace,dict(meta,draft_accepted=2))
