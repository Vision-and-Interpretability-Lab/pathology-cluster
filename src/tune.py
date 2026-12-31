"""The two other arms of the team's first test. Both learn from the tiles themselves, not from saved numbers.

    python src/tune.py --task kidney_grade --arm scratch --fold 0 --out runs/scratch-kidney-grade-fold1                                      # ordinary network (ResNet-18), random start
    python src/tune.py --task kidney_grade --arm tuned --fold 0 --out runs/tuned-kidney-grade-fold1 --weights bundle/models/h-optimus-0      # H-optimus-0 with small added weights (LoRA, rank 16)

One run is one of the five folds, so each gets its own graphics card. compare.py averages the five. Same patients, folds and validation patients as
train_heads.py, so the scores can be compared. It never opens the test. It saves after every epoch and continues from there.
"""
import argparse, csv, io, json, sys, time
from pathlib import Path
import numpy as np, pyarrow.parquet as pq, timm, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from concurrent.futures import ThreadPoolExecutor
from embed import HOPT, IMAGENET
from keep import Run, array, stage
from train_heads import Head, scores, main_score, safe, DEV

p = argparse.ArgumentParser(); p.add_argument("--task", required=True); p.add_argument("--arm", required=True, choices=["scratch", "tuned"]); p.add_argument("--fold", type=int, default=0, choices=range(5)); p.add_argument("--out", required=True, help="the run folder"); p.add_argument("--weights"); p.add_argument("--data", default="data/pathology-slide-tiles")
p.add_argument("--keep", type=int, default=128, help="tiles of each slide held in memory"); p.add_argument("--slides", type=int, default=8, help="slides in a step"); p.add_argument("--tiles", type=int, default=16, help="tiles of each slide in a step"); p.add_argument("--epochs", type=int, default=0); p.add_argument("--stop_ep", type=int, default=0, help="stop after this epoch, to continue later")
p.add_argument("--bench", type=int, default=0, help="only time this many steps"); p.add_argument("--tiny", action="store_true", help="a small stand-in model, to check the code")


class LoRA(nn.Module):
    def __init__(self, base, rank=16, drop=.1):
        super().__init__(); self.base = base.requires_grad_(False); self.a = nn.Linear(base.in_features, rank, bias=False); self.b = nn.Linear(rank, base.out_features, bias=False); self.drop = nn.Dropout(drop); nn.init.zeros_(self.b.weight)
    def forward(self, x): return self.base(x) + self.b(self.a(self.drop(x)))      # scale 16 / rank 16 = 1


class Net(nn.Module):
    def __init__(self, a, outs):
        super().__init__(); self.arm = a.arm
        if a.arm == "scratch": self.body = timm.create_model("resnet18", pretrained=False, num_classes=0); look = IMAGENET
        else:
            self.body = timm.create_model("vit_tiny_patch16_224", num_classes=0) if a.tiny else timm.create_model(f"local-dir:{a.weights}" if a.weights else "hf-hub:bioptimus/H-optimus-0", pretrained=True, init_values=1e-5, dynamic_img_size=False)
            self.body.requires_grad_(False); self.body.set_grad_checkpointing(True); look = HOPT
            for b in self.body.blocks: b.attn.qkv = LoRA(b.attn.qkv)
        self.head = Head("attention", outs, self.body.num_features)
        self.register_buffer("mean", torch.tensor(look[0]).view(1, 3, 1, 1), persistent=False); self.register_buffer("std", torch.tensor(look[1]).view(1, 3, 1, 1), persistent=False)

    def forward(self, x):                                         # slides, tiles, 3, 224, 224 as whole numbers 0 to 255
        s, t = x.shape[:2]; x = x.flatten(0, 1).float() / 255
        if self.training:                                         # flips, quarter turns and small colour changes, since labs stain differently
            if torch.rand(1) < .5: x = x.flip(3)
            x = torch.rot90(x, int(torch.randint(4, (1,))), (2, 3)); k = lambda r: 1 + (torch.rand(len(x), 3, 1, 1, device=x.device) - .5) * r
            x = (x * k(.3) + (k(.2) - 1)).clamp(0, 1)
        f = self.body((x - self.mean) / self.std).view(s, t, -1).float()
        return self.head(f, torch.ones(s, t, dtype=torch.bool, device=x.device))


def main():
    a = p.parse_args(); epochs = a.epochs or (60 if a.arm == "scratch" else 20); patience = 10 if a.arm == "scratch" else 5; amp = lambda: torch.autocast(DEV, torch.bfloat16, enabled=DEV == "cuda")
    where = {r["dataset"] + r["slide_id"]: r["file"] for r in csv.DictReader(open(Path(a.data) / "slides.csv", encoding="utf-8"))}
    rows = [r for r in csv.DictReader(open(f"tasks/{a.task}.csv", encoding="utf-8")) if r["split"] in ("train", "validation")]
    if "label" not in rows[0]: raise SystemExit("This script is for tasks with labels, not relapse.")
    names = sorted({r["label"] for r in rows}); y = np.array([names.index(r["label"]) for r in rows]); group = np.array([r["patient_id"] for r in rows]); part = np.array([r["split"] for r in rows]); ds = np.array([r["dataset"] for r in rows])
    T, V = np.flatnonzero(part == "train"), np.flatnonzero(part == "validation"); print(a.task, a.arm, "fold", a.fold + 1, "train", len(T), "validation", len(V), names, flush=True)
    d = argparse.Namespace(surv=False, y=y, classes=names); tr, va = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(y[T], y[T], group[T]))[a.fold]; tr, va = T[tr], T[va]

    def load(r):
        b = pq.ParquetFile(Path(a.data) / where[r["dataset"] + r["slide_id"]]).read(columns=["image"]).to_pydict()["image"]      # already in random order
        return torch.from_numpy(np.stack([np.asarray(Image.open(io.BytesIO(q["bytes"])).convert("RGB")) for q in b[:a.keep]])).permute(0, 3, 1, 2)
    stage(f"reading the tiles of {len(rows)} slides")
    with ThreadPoolExecutor(8) as ex: x = list(ex.map(load, rows))

    def predict(m, idx, n):
        m.eval(); out = []
        with torch.inference_mode(), amp():
            for i in idx: out.append(m(x[i][None, :n].to(DEV)).float().cpu().numpy())
        return np.concatenate(out)

    stage("loading the model"); torch.manual_seed(a.fold); rng = np.random.default_rng(a.fold); m = Net(a, len(names)).to(DEV)
    mine = lambda: {k: q.detach().cpu().clone() for k, q in m.state_dict().items() if a.arm == "scratch" or "qkv.a" in k or "qkv.b." in k or k.startswith("head.")}
    small, large = [q for q in m.body.parameters() if q.requires_grad], list(m.head.parameters())
    opt = torch.optim.AdamW([dict(params=small, lr=3e-4 if a.arm == "scratch" else 1e-4), dict(params=large, lr=3e-4)], weight_decay=1e-4)
    w = 1 / np.bincount(y[tr])[y[tr]]; w /= w.sum(); steps = max(1, len(tr) // a.slides)

    def step():
        i = rng.choice(tr, a.slides, p=w); n = min(a.tiles, min(len(x[k]) for k in i))
        xb = torch.stack([x[k][torch.from_numpy(rng.choice(len(x[k]), n, replace=False))] for k in i]).to(DEV)
        with amp(): o = m(xb)
        loss = F.cross_entropy(o.float(), torch.tensor(y[i], device=DEV)); opt.zero_grad(); loss.backward(); opt.step(); return float(loss.detach())

    if a.bench:                                                   # real steps at full size, then real scoring, and the hours they add up to
        m.train(); [step() for _ in range(5)]; t = time.time(); [step() for _ in range(a.bench)]; one = (time.time() - t) / a.bench
        t = time.time(); some = va[:10]; predict(m, some, 64); score = (time.time() - t) / len(some) * len(va); peak = torch.cuda.max_memory_allocated() / 2**30 if DEV == "cuda" else 0
        print(f"bench: {one * 1000:.0f} ms/step, {steps} steps and {one * steps + score:.0f} s/epoch, peak {peak:.1f} GiB, at most {(one * steps + score) * epochs / 3600:.2f} hours", flush=True); return

    run = Run(a.out); best, state, wait, e0 = -1., None, 0, 0
    if (run.d / "ckpt.pt").exists():
        c = torch.load(run.d / "ckpt.pt", map_location="cpu", weights_only=False); m.load_state_dict(c["model"], strict=False); opt.load_state_dict(c["opt"]); best, state, wait, e0 = c["best"], c["state"], c["wait"], c["ep"] + 1
        rng.bit_generator.state = c["rng"]; torch.set_rng_state(c["torch"]); c["cuda"] is None or torch.cuda.set_rng_state(c["cuda"]); print("continuing after epoch", e0, flush=True)
    run.lines(keep=e0)
    for e in range(e0, epochs):
        if wait >= patience: break
        if a.stop_ep and e >= a.stop_ep: return
        m.train(); t0 = time.time(); total = 0.
        for it in range(steps): total += step(); run.progress(e, it + 1, steps)
        s = main_score(scores(predict(m, va, 64), d, va))
        if s > best: best, wait, state = s, 0, mine()
        else: wait += 1
        run.log(ep=e, loss=round(total / steps, 4), sec=round(time.time() - t0, 1), score=round(s, 4), best=round(best, 4))
        run.save(dict(model=mine(), opt=opt.state_dict(), ep=e, best=best, state=state, wait=wait, rng=rng.bit_generator.state, torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state() if DEV == "cuda" else None))
        print("epoch", e + 1, "loss %.3f" % (total / steps), "score %.3f" % s, "best %.3f" % best, flush=True)
    stage("scoring the validation patients"); m.load_state_dict(state, strict=False); run.save(state, "best.pt"); z = predict(m, V, a.keep); array(run.d / "validation_logits.npy", z)
    s = scores(z, d, V); each = {str(h): scores(z[ds[V] == h], d, V[ds[V] == h]) for h in sorted(set(ds[V]))}
    (run.d / "result.json").write_text(json.dumps(dict(task=a.task, arm=a.arm, fold=a.fold, classes=names, inner_fold=float(best), validation=s, by_hospital=each), indent=1)); print("fold", a.fold + 1, round(best, 3), "validation", s, flush=True); run.done()


if __name__ == "__main__": main()
