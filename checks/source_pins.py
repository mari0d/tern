"""Check, without a GPU, that the pinned upstream sources still match and all patches apply.

Clones mlx-swift-lm and MLX Swift at the revisions the build uses into a temporary directory,
verifies the digests build_release.py expects, then applies probe/loader.patch and both release
patches. Used by CI, and useful before a rebuild.
"""
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import build_release as build  # noqa: E402

LM_REPO = 'https://github.com/ml-explore/mlx-swift-lm.git'


def run(*args, cwd=None):
    subprocess.run(args, cwd=cwd, check=True, stdout=subprocess.DEVNULL)


def apply(patch, cwd, *extra):
    with patch.open('rb') as f:
        subprocess.run(['patch', '-f', '-F', '0', '-p1', *extra], stdin=f, cwd=cwd, check=True,
                       stdout=subprocess.DEVNULL)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    lm_pin = re.search(r'^pin=([0-9a-f]{40})$', (ROOT/'build.sh').read_text(), re.M)[1]
    pins = {p['identity']: p for p in json.loads((ROOT/'probe/Package.resolved').read_text())['pins']}
    mlx = pins['mlx-swift']
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        lm = tmp/'mlx-swift-lm'
        run('git', 'clone', '--quiet', '--filter=blob:none', LM_REPO, str(lm))
        run('git', 'checkout', '--quiet', '--detach', lm_pin, cwd=lm)
        apply(ROOT/'probe/loader.patch', lm)
        iterator = lm/build.ITERATOR.removeprefix('source/')
        assert digest(iterator) == build.ORIGINAL_ITERATOR, 'mlx-swift-lm iterator changed'
        work = tmp/'iterator'
        work.mkdir()
        shutil.copyfile(iterator, work/iterator.name)
        apply(ROOT/'patches/release-boundary.patch', work)
        assert digest(work/iterator.name) == build.PATCHED_ITERATOR, 'boundary patch result changed'
        apply(ROOT/'patches/release-boundary.patch', work, '-R')
        assert digest(work/iterator.name) == build.ORIGINAL_ITERATOR, 'boundary patch does not reverse'
        print('mlx-swift-lm', lm_pin[:12], 'loader and boundary patches apply')

        swift = tmp/'mlx-swift'
        run('git', 'clone', '--quiet', '--filter=blob:none', mlx['location'], str(swift))
        run('git', 'checkout', '--quiet', '--detach', mlx['state']['revision'], cwd=swift)
        run('git', 'submodule', 'update', '--quiet', '--init', '--filter=blob:none', 'Source/Cmlx/mlx', cwd=swift)
        metal = swift/'Source/Cmlx/mlx/mlx/backend/metal'
        dispatch = tmp/'dispatch'
        dispatch.mkdir()
        for name, expected in build.PINS.items():
            assert digest(metal/name) == expected, f'MLX {name} changed'
            shutil.copyfile(metal/name, dispatch/name)
        shutil.copyfile(ROOT/'Worker.swift', dispatch/'Worker.swift')
        apply(ROOT/'patches/release-dispatch.patch', dispatch)
        print('mlx-swift', mlx['state']['version'], 'dispatch patch applies to matmul.cpp, quantized.cpp, Worker.swift')


if __name__ == '__main__':
    main()
