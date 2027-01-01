"""Reads every saved tile once with a ready-made model and keeps its numbers for each tile. Safe to stop and restart.
Tile and patch averages follow each model's own page: H-optimus-0 1,536 numbers, Virchow 2,560, Midnight-12k 3,072.

    python src/embed.py --run runs/read-hoptimus-kidney --weights bundle/models/h-optimus-0 --datasets sorce,tcga_kirc
"""
import argparse, csv, io, os, time
from pathlib import Path
import torch, pyarrow.parquet as pq
from PIL import Image
from safetensors.torch import save_file
from torch.utils.data import DataLoader, Dataset
import numpy as np
from keep import Run, lines, stage

HOPT, IMAGENET, HALF = ((0.707223, 0.578729, 0.703617), (0.211883, 0.230117, 0.177517)), ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)), ((.5,) * 3, (.5,) * 3)
MODELS = {"h-optimus-0": ("bioptimus/H-optimus-0", HOPT), "virchow": ("paige-ai/Virchow", IMAGENET), "midnight": ("kaiko-ai/midnight", HALF), "test": ("", HOPT)}


def load(name, weights, dev):
    where = MODELS[name][0]
    if name == "test": return lambda x: x.float().mean((2, 3)).repeat(1, 512)
    if name == "midnight":
        from transformers import AutoModel
        m = AutoModel.from_pretrained(weights or where).to(dev).eval(); join = lambda t: torch.cat([t[:, 0], t[:, 1:].mean(1)], 1)
        return lambda x: join(m(x).last_hidden_state)
    import timm
    src = f"local-dir:{weights}" if weights else f"hf-hub:{where}"
    if name == "h-optimus-0": return timm.create_model(src, pretrained=True, init_values=1e-5, dynamic_img_size=False).to(dev).eval()
    m = timm.create_model(src, pretrained=True, mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU).to(dev).eval(); skip = m.num_prefix_tokens
    if tuple(m.pretrained_cfg["mean"]) != IMAGENET[0]: raise SystemExit("Virchow's own settings ask for other colours. Fix MODELS first.")
    def run(x): t = m.forward_features(x); return torch.cat([t[:, 0], t[:, skip:].mean(1)], 1)
    return run


class Slides(Dataset):
    """One item is one slide, so opening files happens beside the graphics card, not in front of it."""
    def __init__(self, files): self.files = files
    def __len__(self): return len(self.files)
    def __getitem__(self, i):
        t = pq.ParquetFile(self.files[i]).read(columns=["image", "x", "y"]).to_pydict()
        return str(self.files[i]), torch.from_numpy(np.stack([np.asarray(Image.open(io.BytesIO(b["bytes"])).convert("RGB")) for b in t["image"]])), torch.tensor(list(zip(t["x"], t["y"])))


class Parts(Dataset):
    """Slides cut in full (src/full.py), up to 40,000 tiles each. One item is 2,048 tiles, so a slide never has to fit in memory as pictures."""
    def __init__(self, files, n=2048):
        from full import Tiles
        self.t = [Tiles(f) for f in files]; self.at = [(k, i, min(i + n, len(t))) for k, t in enumerate(self.t) for i in range(0, len(t), n)]
        if short := [t.f.name for t in self.t if len(t) < len(t.at) - 1]: raise SystemExit(f"{len(short)} slides were trimmed before this model read them, for example {short[0]}. Cut them again.")
    def __len__(self): return len(self.at)
    def __getitem__(self, j):
        k, i, e = self.at[j]; t = self.t[k]; return k, e == len(t), torch.from_numpy(np.stack([np.asarray(Image.open(io.BytesIO(t[q])).convert("RGB")) for q in range(i, e)]))


def main():
    p = argparse.ArgumentParser(); p.add_argument("--data", default="data/pathology-slide-tiles"); p.add_argument("--full", help="a set from src/full.py: read all its tiles into features-full"); p.add_argument("--part", help="3/8: the third of eight runs that share the slides"); p.add_argument("--out", default=""); p.add_argument("--model", default="h-optimus-0", choices=MODELS)
    p.add_argument("--datasets", default="", help="empty means all"); p.add_argument("--batch", type=int, default=256); p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 2)); p.add_argument("--limit", type=int); p.add_argument("--run", help="folder for the log, progress and DONE")
    p.add_argument("--weights", help="folder with config.json and the weights, if this computer isn't signed in to Hugging Face"); a = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu" and a.model != "test": raise SystemExit("PyTorch can't see the graphics card. Run: bash slurm.sh gpu")
    out, want = Path(a.out or ("features-full" if a.full else "features")) / a.model, set(filter(None, a.datasets.split(",")))
    files = [f for f in sorted(Path(a.data).glob("data/*/*/*.parquet")) if not want or f.parent.name in want]
    if a.full: files = [Path("full") / r["dataset"] / f"{r['slide']}.jpgs" for r in csv.DictReader(open(f"prepared/{a.full}/index.csv"))]
    if a.part: i, n = map(int, a.part.split("/")); files = files[i - 1::n]
    todo = [f for f in files if not (out / f.parent.name / f"{f.stem}.safetensors").exists()][:a.limit]
    print(len(files), "slides,", len(todo), "to read", flush=True)
    if not files: raise SystemExit("No tile files for these datasets. Run: bash slurm.sh setup")
    run, ready = Run(a.run), len(files) - len(todo); stage("loading the model")
    net = load(a.model, a.weights, dev)
    n, t0 = 0, time.time(); mean, std = (torch.tensor(q, device=dev).view(1, 3, 1, 1) for q in MODELS[a.model][1])
    with torch.inference_mode(), torch.autocast(dev, torch.float16, enabled=dev == "cuda"):
        read = lambda x: torch.cat([net((b.to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255 - mean) / std).float().cpu() for b in x.split(a.batch)])

        def slides():
            feed = lambda d: DataLoader(d, batch_size=None, num_workers=a.workers, pin_memory=dev == "cuda")
            if not a.full:
                for name, x, xy in feed(Slides(todo)): yield name, read(x), xy
                return
            d, got = Parts(todo), []
            for j, last, x in feed(d):
                got.append(read(x).half())
                if last: yield str(todo[j]), torch.cat(got), torch.from_numpy(d.t[j].xy); got = []
        for k, (name, f, xy) in enumerate(slides(), 1):
            if not torch.isfinite(f).all(): raise SystemExit(f"Invalid numbers for {name}. Stopping.")
            name = Path(name); dest = out / name.parent.name / f"{name.stem}.safetensors"; dest.parent.mkdir(parents=True, exist_ok=True)
            save_file({"features": f.half(), "coords": xy}, str(dest) + ".part", metadata={"model": a.model}); os.replace(str(dest) + ".part", dest)
            n += len(f)
            run.progress(len(lines(a.run)) if a.run else 0, ready + k, len(files))
            if k % 50 == 0 or k == len(todo): run.log(ep=len(lines(a.run)) if a.run else 0, loss=0., sec=round(time.time() - t0), slides=ready + k, of=len(files))
            if k % 50 == 0 or k == len(todo): print(f"{k} of {len(todo)} slides, {n / (time.time() - t0):.0f} tiles a second", flush=True)
    if a.limit is None: run.done()


if __name__ == "__main__": main()
