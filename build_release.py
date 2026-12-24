"""Link Tern's release worker with two private replacements for pinned MLX objects."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
RUNTIME = HERE / '.runtime'
BUILD = RUNTIME / 'build'
COMMON = RUNTIME / 'source/RoomProbe'
METAL = BUILD / 'checkouts/mlx-swift/Source/Cmlx/mlx/mlx/backend/metal'
# Review kernel layouts and rerun the score controls before changing MLX.
PINS = {
    'matmul.cpp': '1938bb9dd26370cae70099bb1e4469838aa528749d7e30a0105c49c39b48401d',
    'quantized.cpp': '242cc50dd4e69ccd0750f6cc4e1832066f66ba11d03ef04101e311823094e6b2',
}


ITERATOR = 'source/Libraries/MLXLMCommon/MTPSpeculativeTokenIterator.swift'
ORIGINAL_ITERATOR = '7958d6ebf622841d71393aa4dae5405b8091bc1f70ce78ff6df8b3cffcbc15b3'
PATCHED_ITERATOR = 'a46e8fdb1d4aa846eb69b644010a61774d6c09f83623a84ebed6efb68588f601'


def set_iterator(patched):
    """Put the shared source tree's MTP iterator in the requested state.

    Release builds apply release-boundary.patch, alongside loader.patch, to the
    Tern-owned mlx-swift-lm tree. Debug builds restore the stock file. Reject
    any other revision, including upstream drift."""
    path = RUNTIME / ITERATOR
    want, have = ((PATCHED_ITERATOR, ORIGINAL_ITERATOR) if patched else
                  (ORIGINAL_ITERATOR, PATCHED_ITERATOR))
    digest = sha256(path.read_bytes()).hexdigest()
    if digest == want:
        return
    if digest != have:
        raise ValueError('Unexpected MTP iterator. Review patches/release-boundary.patch first.')
    with tempfile.TemporaryDirectory(dir=RUNTIME) as tmp:
        candidate = Path(tmp) / path.name
        shutil.copyfile(path, candidate)
        with (HERE / 'patches/release-boundary.patch').open('rb') as patch:
            subprocess.run(['patch', '-f', '-F', '0', '-p1', *([] if patched else ['-R'])],
                           stdin=patch, cwd=tmp, check=True, stdout=subprocess.DEVNULL)
        if sha256(candidate.read_bytes()).hexdigest() != want:
            raise ValueError('Unexpected MTP iterator patch result')
        candidate.replace(path)


def prepare_iterator():
    set_iterator(True)


def prepare(folder):
    for name, digest in PINS.items():
        source = (METAL / name).read_bytes()
        if sha256(source).hexdigest() != digest:
            raise ValueError(f'Unexpected {name} in MLX. Review patches/release-dispatch.patch first.')
        (folder / name).write_bytes(source)
    shutil.copyfile(COMMON / 'Worker.swift', folder / 'Worker.swift')
    with (HERE / 'patches/release-dispatch.patch').open('rb') as patch:
        subprocess.run(['patch', '-f', '-F', '0', '-p1'], stdin=patch, cwd=folder, check=True)
    (folder / 'Dispatch.h').write_text('void tern_set_verifying(int enabled);\n')


def recipe(commands, suffix):
    matches = [cmd for cmd in commands if any(arg.endswith(suffix) for arg in cmd)]
    if len(matches) != 1:
        raise ValueError(f'Expected one SwiftPM command for {suffix}, found {len(matches)}')
    return matches[0].copy()


def link(folder):
    commands = [json.loads(line.split('args: ', 1)[1])
                for line in (BUILD / 'release.yaml').read_text().splitlines() if 'args: [' in line]
    objects = (BUILD / 'release/RoomProbe.product/Objects.LinkFileList').read_text().splitlines()
    for name in PINS:
        # Reuse SwiftPM's exact Metal host compiler settings and redirect all
        # output to the temporary tree. Never edit the shared dependency cache.
        suffix = '/Cmlx.build/mlx/mlx/backend/metal/' + name + '.o'
        cmd = recipe(commands, suffix)
        original = cmd[cmd.index('-o') + 1]
        if objects.count(original) != 1 or Path(cmd[cmd.index('-c') + 1]) != METAL / name:
            raise ValueError('Unrecognized MLX object layout for ' + name)
        target = folder / (name + '.o')
        for flag, path in [('-c', folder / name), ('-o', target), ('-MF', folder / (name + '.d'))]:
            cmd[cmd.index(flag) + 1] = str(path)
        subprocess.run(cmd, cwd=folder, check=True)
        objects[objects.index(original)] = str(target)

    # Compile the release entry point against the SwiftPM modules, excluding
    # the unmodified worker's objects. The C header gives Swift the exact ABI.
    deps = [x for x in objects if '/RoomProbe.build/' not in x]
    (folder / 'deps.txt').write_text(''.join(x+'\n' for x in deps))
    swift = recipe(commands, '/RoomProbe.build/sources')
    flags = swift[swift.index('-I'):]
    flags.remove('-parseable-output')
    start = flags.index('-entry-point-function-name') - 1
    if flags[start:start+4] != ['-Xfrontend','-entry-point-function-name','-Xfrontend','RoomProbe_main']:
        raise ValueError('SwiftPM entry point changed')
    del flags[start:start+4]
    subprocess.run([swift[0], '-module-name', 'RoomProbe', '-emit-executable', *flags,
                    '-import-objc-header', 'Dispatch.h', COMMON/'main.swift', COMMON/'MappedNGrams.swift',
                    'Worker.swift', '@deps.txt', '-lc++', '-framework', 'Foundation', '-framework', 'Metal',
                    '-framework', 'Accelerate', '-o', 'worker-release'], cwd=folder, check=True)
    return folder / 'worker-release'


if __name__ == '__main__':
    import sys
    if sys.argv[1:] in (['--prepare-iterator'], ['--restore-iterator']):
        set_iterator(sys.argv[1] == '--prepare-iterator')
        sys.exit(0)
    with tempfile.TemporaryDirectory(dir=RUNTIME) as tmp:
        prepare(Path(tmp))
        link(Path(tmp)).replace(RUNTIME / 'worker-release.new')
