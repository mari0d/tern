"""The one Qwen4 checkpoint Tern is tuned and validated for, read from the local Ollama store.

Tern pins the MLX safetensors manifest of `qwen4:35b-a3b` by digest. `ollama pull qwen4:35b-a3b`
stores it, and the tag name plays no part after that. Weights are never copied: the worker
reads them through a temporary directory of symlinks.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import struct

# MLX safetensors manifest listed by the qwen4:35b-a3b manifest list.
MANIFEST = 'sha256:8669a5d169d3bcf633bb3b7fa6e2cfde3ec41d81468e213e4a1738958d256d91'
TOKENIZER = 'tokenizer-compat/tokenizer.json'
COUNTS = {'plain': 429, 'mxfp8': 465, 'nvfp4': 208}
DOWN = 'model.language_model.layers.0.mlp.experts.down_proj.weight'
PLE = 'model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_'
FP4 = [0, .5, 1, 1.5, 2, 3, 4, 6]


def store():
    return Path(os.environ.get('OLLAMA_MODELS', Path.home()/'.ollama/models'))


def blob(digest):
    return store()/'blobs'/digest.replace(':', '-')


def manifest():
    path = blob(MANIFEST)
    if not path.exists():
        raise FileNotFoundError('Pinned Qwen4 weights not found. Run: ollama pull qwen4:35b-a3b')
    raw = path.read_bytes()
    if 'sha256:'+hashlib.sha256(raw).hexdigest() != MANIFEST:
        raise ValueError('Pinned Qwen4 manifest is corrupt')
    return json.loads(raw)['layers']


def layer(name):
    match = [x for x in manifest() if x.get('name') == name]
    if len(match) != 1:
        raise ValueError('Pinned manifest has no unique '+name)
    return match[0]


def tokenizer():
    from tokenizers import Tokenizer
    entry = layer(TOKENIZER)
    path = blob(entry['digest'])
    if 'sha256:'+hashlib.sha256(path.read_bytes()).hexdigest() != entry['digest']:
        raise ValueError('Tokenizer mismatch')
    return Tokenizer.from_file(str(path))


def sample(f, start, header, key, row):
    """Independent scalar reference for the first NVFP4 coefficient of a row."""
    def read(suffix, offset, count=1):
        a, b = header[key + suffix]['data_offsets']
        if offset < 0 or a + offset + count > b:
            raise ValueError(key)
        f.seek(start + a + offset)
        return f.read(count)
    width = header[key]['shape'][-1] * 8
    x = read('', row * width // 2)[0] & 15
    scale = read('.scale', row * width // 16)[0]
    exp, frac = divmod(scale, 8)
    if scale >= 127:
        raise ValueError('unexpected E4M3 scale')
    multiplier = (1 + frac / 8) * 2 ** (exp - 7) if exp else frac / 512
    bank = row // 2048 if key == DOWN else 0
    g = struct.unpack('<f', read('.global_scale', 4 * bank, 4))[0]
    return (-1 if x >= 8 else 1) * FP4[x % 8] * multiplier * g


def stage_weights(dest):
    """A view of the target model: config, tensors and reference coefficients for the loader."""
    dest.mkdir(mode=0o700)
    refs, counts = {}, {}
    for entry in manifest():
        path = blob(entry['digest'])
        if entry.get('name') == 'config.json':
            (dest/'config.json').symlink_to(path)
        if not entry['mediaType'].endswith('.tensor'):
            continue
        with path.open('rb') as f:
            n, = struct.unpack('<Q', f.read(8))
            if n > 1_000_000 or path.stat().st_size != entry['size']:
                raise ValueError(path)
            h = json.loads(f.read(n))
            mode = h.pop('__metadata__', {}).get('quant_type', 'plain')
            key = min(h, key=len)
            if key.startswith(('model.visual.', 'mtp.')):
                continue
            if key in (DOWN, PLE + '0.weight', PLE + '127.weight'):
                rows = [0, 2048, 2048 * 137, 2048 * 255] if key == DOWN else [0, 1, 17]
                refs[key] = [sample(f, n + 8, h, key, row) for row in rows]
            if mode == 'nvfp4':
                a, b = h[key + '.global_scale']['data_offsets']
                f.seek(8 + n + a)
                gs = struct.unpack('<%df' % ((b - a) // 4), f.read(b - a))
                if len(gs) != (1 if key.startswith(PLE) else 256) or not all(
                        g > 0 and math.isfinite(g) for g in gs):
                    raise ValueError(key)
            counts[mode] = counts.get(mode, 0) + 1
            (dest/(key + '.safetensors')).symlink_to(path)
    if counts != COUNTS:
        raise ValueError(counts)
    (dest/'ref.json').write_text(json.dumps(refs))
    return counts, refs


def stage_drafter(view):
    """Link the 31 multi-token prediction head tensors beside the target view."""
    folder = view/'mtp'
    folder.mkdir(mode=0o700)
    layers = [x for x in manifest() if x.get('name', '').startswith('mtp.') and x['mediaType'].endswith('.tensor')]
    if len(layers) != 31:
        raise ValueError('expected the pinned Qwen4 MTP head')
    for i, entry in enumerate(layers):
        path = blob(entry['digest'])
        if path.stat().st_size != entry['size']:
            raise ValueError('invalid draft weight size')
        (folder/f'{i}.safetensors').symlink_to(path)
