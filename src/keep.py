"""What every run writes into its own folder, for run.py, dash.py and hf_upload.py. A killed job never leaves half a file."""
import json, os, time
from pathlib import Path
import numpy as np, torch


def put(path, write):
    """write(temporary file), then rename."""
    tmp = Path(f"{path}.part"); write(tmp); os.replace(tmp, path)


def array(path, z):
    def write(f):
        with open(f, "wb") as o: np.save(o, z)
    put(path, write)


def lines(d):
    out = []
    try:
        for l in open(Path(d) / "log.jsonl"):
            try: out.append(json.loads(l))
            except ValueError: pass                                 # cut off by a kill
    except OSError: pass
    return out


class Run:
    def __init__(self, d): self.d = Path(d) if d else None; self.last = 0; self.d and self.d.mkdir(parents=True, exist_ok=True)
    def lines(self, keep=None):
        """Log lines so far. keep: drop later ones, whose checkpoint was never saved."""
        l = lines(self.d) if self.d else []
        if self.d and l[:keep] != l or self.d and keep is not None: l = l[:keep]; put(self.d / "log.jsonl", lambda f: f.write_text("".join(json.dumps(x) + "\n" for x in l)))
        return l
    def log(self, **k):
        if self.d:
            with open(self.d / "log.jsonl", "a") as f: f.write(json.dumps(k) + "\n")
    def progress(self, ep, it, ipe, every=5):
        if self.d and time.time() - self.last > every: self.last = time.time(); put(self.d / "progress.json", lambda f: f.write_text(json.dumps(dict(ep=ep, it=it, ipe=ipe, t=time.time()))))
    def save(self, x, name="ckpt.pt"):
        if self.d: put(self.d / name, lambda f: torch.save(x, f))
    def done(self):
        if not self.d: return
        if torch.cuda.is_available(): g = 2**30; put(self.d / "memory.json", lambda f: f.write_text(json.dumps(dict(used_gib=round(torch.cuda.max_memory_allocated() / g, 1), held_gib=round(torch.cuda.max_memory_reserved() / g, 1)))))
        (self.d / "DONE").touch()


def stage(msg): print(f"STAGE {time.time():.0f} {msg}", flush=True)
