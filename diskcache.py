"""Private prompt checkpoints kept on disk while no model is loaded.

A checkpoint holds the conversation's tokens and the model state for them, which together reveal its
text. Folders are readable by the owner only. A checkpoint is offered only when its tokens exactly
begin the new prompt, and only to the worker build and model that wrote it.
"""
from array import array
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

ROOT = Path.home()/'Library/Caches/tern'
KEEP = 3
MAX_AGE = 7*24*3600
MIN_FREE = 20*2**30
MIN_TOKENS = 2048


def pack(tokens):
    return array('i',tokens).tobytes()


class DiskCache:
    def __init__(self, identity, root=ROOT):
        self.identity = identity
        self.root = root
        root.mkdir(mode=0o700,parents=True,exist_ok=True)
        os.chmod(root,0o700)
        for folder in root.iterdir():
            # Unfinished saves, and checkpoints from another build or model.
            if folder.is_dir() and self.meta(folder) is None:
                shutil.rmtree(folder,ignore_errors=True)
        self.prune()

    def folder(self, session):
        return self.root/hashlib.sha256(session.encode()).hexdigest()[:32]

    def meta(self, folder):
        try:
            meta = json.loads((folder/'meta.json').read_text())
            return meta if meta['identity']==self.identity else None
        except (OSError,ValueError,KeyError,TypeError):
            return None

    def find(self, session, tokens, drafting):
        """The checkpoint this prompt extends, as (folder, token count), or None."""
        folder = self.folder(session)
        meta = self.meta(folder)
        if not meta or meta['tokens']>=len(tokens) or (drafting and not meta['drafting']):
            return None
        try:
            saved = (folder/'tokens').read_bytes()
        except OSError:
            return None
        if saved!=pack(tokens[:meta['tokens']]):
            return None
        os.utime(folder/'meta.json')
        return folder, meta['tokens']

    def current(self, session, tokens):
        """Whether exactly these tokens are already saved."""
        folder = self.folder(session)
        meta = self.meta(folder)
        try:
            return bool(meta) and meta['tokens']==len(tokens) and (folder/'tokens').read_bytes()==pack(tokens)
        except OSError:
            return False

    def begin(self, session, estimate):
        """An empty folder for a new checkpoint, or None if the disk is too full."""
        self.prune(keep=KEEP-1,spare=session)
        if shutil.disk_usage(self.root).free<MIN_FREE+estimate:
            return None
        partial = self.folder(session).with_suffix('.partial')
        shutil.rmtree(partial,ignore_errors=True)
        partial.mkdir(mode=0o700)
        return partial

    def commit(self, session, partial, tokens, drafting):
        (partial/'tokens').write_bytes(pack(tokens))
        # Written last: a folder without it is an unfinished save.
        (partial/'meta.json').write_text(json.dumps(dict(identity=self.identity,tokens=len(tokens),drafting=drafting)))
        folder = self.folder(session)
        shutil.rmtree(folder,ignore_errors=True)
        partial.rename(folder)

    def saved(self):
        """Complete checkpoints, most recently used first."""
        found = []
        for folder in self.root.iterdir():
            try:
                found.append(((folder/'meta.json').stat().st_mtime,folder))
            except OSError:
                pass
        return sorted(found,reverse=True)

    def prune(self, keep=KEEP, spare=None):
        spare = spare and self.folder(spare)
        others = [x for x in self.saved() if x[1]!=spare]
        for i,(used,folder) in enumerate(others):
            if i>=keep or time.time()-used>MAX_AGE:
                shutil.rmtree(folder,ignore_errors=True)

    def clear(self):
        for folder in self.root.iterdir():
            shutil.rmtree(folder,ignore_errors=True)

    def summary(self):
        saved = [folder for _,folder in self.saved()]
        size = sum(f.stat().st_size for folder in saved for f in folder.iterdir())
        return dict(conversations=len(saved),gigabytes=round(size/1e9,1))
