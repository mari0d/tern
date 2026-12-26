"""Private prompt checkpoints kept on disk while no model is loaded.

A checkpoint holds the conversation's tokens and the model state for them, which together reveal its
text. Folders are readable by the owner only. One session can hold several conversations, told apart by
their tokens. A checkpoint is offered only when its tokens exactly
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
KEEP = 8
MAX_BYTES = 30*10**9
MAX_AGE = 7*24*3600
MIN_FREE = 20*2**30
MIN_TOKENS = 2048


def pack(tokens):
    return array('i',tokens).tobytes()


def digest(data):
    return hashlib.sha256(data if isinstance(data,bytes) else data.encode()).hexdigest()[:32]


def size(folder):
    return sum(f.stat().st_size for f in folder.iterdir())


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

    def meta(self, folder):
        try:
            meta = json.loads((folder/'meta.json').read_text())
            return meta if meta['identity']==self.identity else None
        except (OSError,ValueError,KeyError,TypeError):
            return None

    def matching(self, session, tokens):
        """This session's checkpoints that begin these tokens or equal them, as (count, meta, folder)."""
        found = []
        for _,folder in self.saved():
            meta = self.meta(folder)
            # The first version kept one checkpoint per session, in a folder named after it.
            if not meta or meta.get('session',folder.name)!=digest(session) or meta['tokens']>len(tokens):
                continue
            try:
                if (folder/'tokens').read_bytes()==pack(tokens[:meta['tokens']]):
                    found.append((meta['tokens'],meta,folder))
            except OSError:
                pass
        return sorted(found,key=lambda x: x[0],reverse=True)

    def find(self, session, tokens, drafting):
        """The longest checkpoint this prompt extends, as (folder, token count), or None."""
        for count,meta,folder in self.matching(session,tokens):
            if count<len(tokens) and (meta['drafting'] or not drafting):
                os.utime(folder/'meta.json')
                return folder, count
        return None

    def current(self, session, tokens):
        """Whether exactly these tokens are already saved."""
        return any(count==len(tokens) for count,_,_ in self.matching(session,tokens))

    def begin(self, session, tokens, estimate):
        """An empty folder for a new checkpoint, or None if the disk is too full."""
        # Earlier turns of this conversation are replaced on commit, so they need no room.
        self.prune(KEEP-1,MAX_BYTES-estimate,{folder for _,_,folder in self.matching(session,tokens)})
        if shutil.disk_usage(self.root).free<MIN_FREE+estimate:
            return None
        partial = self.root/(digest(session.encode()+pack(tokens))+'.partial')
        shutil.rmtree(partial,ignore_errors=True)
        partial.mkdir(mode=0o700)
        return partial

    def commit(self, session, partial, tokens, drafting):
        replaced = [folder for _,meta,folder in self.matching(session,tokens) if drafting or not meta['drafting']]
        (partial/'tokens').write_bytes(pack(tokens))
        # Written last: a folder without it is an unfinished save.
        (partial/'meta.json').write_text(json.dumps(dict(identity=self.identity,session=digest(session),
                                                         tokens=len(tokens),drafting=drafting)))
        folder = partial.with_suffix('')
        shutil.rmtree(folder,ignore_errors=True)
        partial.rename(folder)
        for old in replaced:
            if old!=folder:
                shutil.rmtree(old,ignore_errors=True)

    def saved(self):
        """Complete checkpoints, most recently used first."""
        found = []
        for folder in self.root.iterdir():
            try:
                found.append(((folder/'meta.json').stat().st_mtime,folder))
            except OSError:
                pass
        return sorted(found,reverse=True)

    def prune(self, keep=KEEP, room=MAX_BYTES, spare=()):
        """Remove the least recently used checkpoints beyond either limit, and expired ones."""
        for used,folder in self.saved():
            if folder in spare:
                continue
            keep, room = keep-1, room-size(folder)
            if keep<0 or room<0 or time.time()-used>MAX_AGE:
                shutil.rmtree(folder,ignore_errors=True)

    def clear(self):
        for folder in self.root.iterdir():
            shutil.rmtree(folder,ignore_errors=True)

    def summary(self):
        saved = [folder for _,folder in self.saved()]
        return dict(conversations=len(saved),gigabytes=round(sum(map(size,saved))/1e9,1))
