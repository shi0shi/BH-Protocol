"""Everything a BH test prints is also appended to bh_results_log.txt (next to the programs), so results are never lost
when the terminal window closes."""
import os
import sys
import time

LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bh_results_log.txt")


class _Tee:
    def __init__(self, a, f):
        self.a, self.f = a, f

    def write(self, s):
        self.a.write(s)
        try:
            self.f.write(s); self.f.flush()
        except Exception:
            pass

    def flush(self):
        self.a.flush()

    def __getattr__(self, k):
        return getattr(self.a, k)


def start(name):
    try:
        f = open(LOG, "a", encoding="utf-8")
        f.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M')}  {name} {' '.join(sys.argv[1:])}\n")
        sys.stdout = _Tee(sys.stdout, f)
        print(f"(this output is also saved in {LOG})")
    except Exception:
        pass
