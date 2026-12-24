"""Extract only the version-matched shader library in a fresh test directory."""
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen
import zipfile


def main():
    with urlopen('https://pypi.org/pypi/mlx-metal/0.32.5/json', timeout=25) as response:
        files = json.load(response)['urls']
    expected = json.loads(Path(__file__).with_name("origin.json").read_text())
    wheel, = [row for row in files if row["filename"] == expected["wheel"] and not row["yanked"]]
    if wheel["digests"]["sha256"] != expected["sha256"]:
        raise ValueError("wheel differs from recorded build")
    if not wheel['url'].startswith('https://files.pythonhosted.org/'):
        raise ValueError('unexpected host')
    with urlopen(wheel['url'], timeout=120) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != wheel['digests']['sha256']:
        raise ValueError('wheel digest differs from PyPI')
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        name, = [k for k in archive.namelist() if k.endswith('/mlx.metallib')]
        shaders = archive.read(name)
    if name != expected['member'] or hashlib.sha256(shaders).hexdigest() != expected['shader_sha256']:
        raise ValueError("unexpected shader library")
    dest = Path('metal-0.32.5')
    dest.mkdir(mode=0o700)
    (dest / 'mlx.metallib').write_bytes(shaders)
    record = dict(wheel=wheel['filename'], sha256=wheel['digests']['sha256'],
                  member=name, shader_sha256=hashlib.sha256(shaders).hexdigest())
    print(record)
    (dest / 'origin.json').write_text(json.dumps(record, indent=2) + '\n')


if __name__ == '__main__':
    main()
