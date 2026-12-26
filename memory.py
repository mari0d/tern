"""Early warning before macOS memory pressure stops a request. Best effort: it never fails one.

Two signals, measured on a 48 GiB M4 Pro. Before a request, the worker's peak follows the prompt
length closely, so adding what everything else uses predicts a tight fit. Sizes that have already
finished comfortably are not warned about again. During one,
kern.memorystatus_level (the percentage of memory not wired or compressed) fell below 25 about 86
seconds before the first macOS pressure warning on a full window, and never on prompts to 131K.
"""
import re
from statistics import median
import subprocess
import time

GIB = 2**30
LEVEL = 25
FULL = 0.95
QUIET = 600


def worker_peak(tokens):
    """Peak worker memory in bytes for a prompt of this many tokens, with drafting."""
    return (22.6+6.1e-5*tokens)*GIB


def read(*command):
    return subprocess.check_output(command,text=True,timeout=2)


def used():
    """Memory held by apps and the system: anonymous, wired and compressed."""
    out = read('vm_stat')
    page = int(re.search(r'page size of (\d+)',out)[1])
    return page*sum(int(re.search(name+r':\s+(\d+)',out)[1])
                    for name in ('Anonymous pages','Pages wired down','Pages occupied by compressor'))


def notify(text):
    # Fixed wording and numbers only. Never pass request content here.
    subprocess.Popen(['osascript','-e',f'display notification "{text}" with title "Tern"'],
                     stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)


class Watch:
    def __init__(self, notifications=True):
        self.notifications = notifications
        self.warning = None
        self.others = None
        self.total = None  # Forecast use for the current request.
        self.proven = 0    # The largest forecast that has finished without running low.
        self.levels = []
        self.polled = self.notified = float('-inf')

    def start(self, tokens, loaded):
        """Forecast a request. Other memory use can only be measured while no model is loaded."""
        self.warning, self.total, self.levels = None, None, []
        try:
            if not loaded:
                self.others = used()
            total = int(read('sysctl','-n','hw.memsize'))
            need = worker_peak(tokens)
            if self.others is not None:
                self.total = self.others+need
            # macOS can often compress or swap other apps, so trust what has already worked.
            if self.total is not None and self.total>max(FULL*total,1.05*self.proven):
                self.warn(f'This prompt needs about {need/GIB:.0f} GB and may not fit in memory. '
                          'Close some large apps now so Tern does not have to stop.')
        except Exception:
            pass

    def poll(self):
        now = time.monotonic()
        if now-self.polled<2:
            return
        self.polled = now
        try:
            self.levels = [*self.levels[-2:],int(read('sysctl','-n','kern.memorystatus_level'))]
            if len(self.levels)==3 and median(self.levels)<LEVEL:
                self.warn('Memory is running low. Close some large apps soon, or Tern may have to stop this reply.')
        except Exception:
            pass

    def finished(self):
        """A request completed. Its size is proven unless memory ran low along the way."""
        low = len(self.levels)==3 and median(self.levels)<LEVEL
        if self.total is not None and not low:
            self.proven = max(self.proven,self.total)

    def warn(self, message):
        if self.warning is None:
            self.warning = dict(message=message,time=time.strftime('%Y-%m-%d %H:%M:%S'))
            print(self.warning['time'],'memory warning:',message,flush=True)
        if self.notifications and time.monotonic()-self.notified>QUIET:
            self.notified = time.monotonic()
            notify(message)
