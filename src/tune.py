"""The two other arms of the team's first test. Both learn from the tiles themselves, not from saved numbers.

    python src/tune.py --task kidney_grade --arm scratch --fold 0 --out runs/scratch-kidney-grade-fold1                                      # ordinary network (ResNet-18), random start
    python src/tune.py --task kidney_grade --arm tuned --fold 0 --out runs/tuned-kidney-grade-fold1 --weights bundle/models/h-optimus-0      # H-optimus-0 with small added weights (LoRA, rank 16)

One run is one of the five folds, so each gets its own graphics card. compare.py averages the five. Same patients, folds and validation patients as
train_heads.py, so the scores can be compared. It never opens the test. It saves after every epoch and continues from there.
"""
import argparse, collections, csv, io, json, os, time
from pathlib import Path
import numpy as np, pyarrow.parquet as pq, timm, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from embed import HOPT, IMAGENET
from fair import chances, finite, folds, recolour, site, unit, warnings, within
from full import Tiles
from keep import Run, answers, array, stage
from lora import LoRA
from train_heads import Head, cox, scores, main_score, safe, DEV

p = argparse.ArgumentParser(); p.add_argument("--task", required=True); p.add_argument("--arm", required=True, choices=["scratch", "tuned"]); p.add_argument("--fold", type=int, default=0, choices=range(5)); p.add_argument("--out", required=True, help="the run folder"); p.add_argument("--weights"); p.add_argument("--data", default="data/pathology-slide-tiles")
p.add_argument("--full", action="store_true", help="tiles from src/full.py: training draws from up to 12,000 of each slide instead of 270, and final scores use 2,000"); p.add_argument("--keep", type=int, default=0, help="tiles of each slide held in memory"); p.add_argument("--slides", type=int, default=8, help="slides in a step"); p.add_argument("--tiles", type=int, default=16, help="tiles of each slide in a step"); p.add_argument("--epochs", type=int, default=0); p.add_argument("--stop_ep", type=int, default=0, help="stop after this epoch, to continue later")
p.add_argument("--bench", type=int, default=0, help="only time this many steps"); p.add_argument("--tiny", action="store_true", help="a small stand-in model, to check the code")


class Net(nn.Module):
    def __init__(self, a, outs):
        super().__init__(); self.arm = a.arm; self.amount = .4 if a.task.startswith("her2") else 1.      # the strength of the brown is the answer for HER2
        if a.arm == "scratch": self.body = timm.create_model(f"local-dir:{a.weights}" if a.weights else "resnet18", pretrained=bool(a.weights), num_classes=0); look = IMAGENET      # --weights: starts from ordinary photos
        else:
            self.body = timm.create_model("vit_tiny_patch16_224", num_classes=0) if a.tiny else timm.create_model(f"local-dir:{a.weights}" if a.weights else "hf-hub:bioptimus/H-optimus-0", pretrained=True, init_values=1e-5, dynamic_img_size=False)
            self.body.requires_grad_(False); self.body.set_grad_checkpointing(True); look = HOPT
            for b in self.body.blocks: b.attn.qkv = LoRA(b.attn.qkv)
        self.head = Head("attention", outs, self.body.num_features)
        self.register_buffer("mean", torch.tensor(look[0]).view(1, 3, 1, 1), persistent=False); self.register_buffer("std", torch.tensor(look[1]).view(1, 3, 1, 1), persistent=False)

    def forward(self, x):                                         # slides, tiles, 3, 224, 224 as whole numbers 0 to 255
        s, t = x.shape[:2]; x = x.flatten(0, 1).float() / 255
        if self.training:                                         # flips, quarter turns and another lab's colours
            if torch.rand(1) < .5: x = x.flip(3)
            x = torch.rot90(x, int(torch.randint(4, (1,))), (2, 3)); x = recolour(x, self.amount)
        x = (x - self.mean) / self.std; f = (self.body(x) if self.training else torch.cat([self.body(q) for q in x.split(256)])).view(s, t, -1).float()
        return self.head(f, torch.ones(s, t, dtype=torch.bool, device=x.device))


def main():
    a = p.parse_args(); epochs = a.epochs or (60 if a.arm == "scratch" else 20); patience, least = (10, 30) if a.arm == "scratch" else (5, 10); amp = lambda: torch.autocast(DEV, torch.bfloat16, enabled=DEV == "cuda")
    where = {r["dataset"] + r["slide_id"]: r["file"] for r in csv.DictReader(open(Path(a.data) / "slides.csv", encoding="utf-8"))}
    rows = [r for r in csv.DictReader(open(f"tasks/{a.task}.csv", encoding="utf-8")) if r["split"] in ("train", "validation")]
    surv = "event" in rows[0]                                     # relapse: who relapses sooner? More slides in a step, since it compares patients with each other
    if surv: a.slides, a.tiles = 2 * a.slides, a.tiles // 2
    names = ["risk"] if surv else sorted({r["label"] for r in rows}); y = np.array([int(r["event"]) if surv else names.index(r["label"]) for r in rows]); who = [(r["dataset"], r["slide_id"], r["patient_id"]) for r in rows]; units, sites = np.array([unit(*q) for q in who]), np.array([site(*q) for q in who]); part = np.array([r["split"] for r in rows]); ds = np.array([r["dataset"] for r in rows])
    T, V = np.flatnonzero(part == "train"), np.flatnonzero(part == "validation")
    if set(units[T]) & set(units[V]): raise SystemExit("A patient or a TCGA hospital is in both training and validation. Fix the split first.")
    print(a.task, a.arm, "fold", a.fold + 1, "train", len(T), "validation", len(V), names, flush=True)
    d = argparse.Namespace(surv=surv, y=y, classes=names, time=np.array([float(r["time"]) if surv else 0 for r in rows], np.float32)); tr, va = folds(y[T], units[T], 0)[a.fold]; tr, va = T[tr], T[va]

    a.keep = a.keep or (2000 if a.full else 270); look = 256 if a.full else 64      # look: tiles of each held-out slide for the score after every round

    def load(r):                                                  # kept as JPEG, so thousands of slides with all their tiles fit in memory
        if a.full: t = Tiles(Path("full") / r["dataset"] / f"{safe(r['slide_id'])}.jpgs");  return t
        f = Path(a.data) / where.get(r["dataset"] + r["slide_id"], f"data/{r['split']}/{r['dataset']}/{safe(r['slide_id'])}.parquet")
        return [q["bytes"] for q in pq.ParquetFile(f).read(columns=["image"]).to_pydict()["image"][:a.keep]]      # already in random order
    stage(f"reading the tiles of {len(rows)} slides"); pool, ahead = ThreadPoolExecutor(max(4, min(12, (os.cpu_count() or 8) // 2))), ThreadPoolExecutor(2)
    x = list(pool.map(load, rows)); pixels = lambda b: np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))

    def batches(wanted):                                          # unpacks the next few while the card works, so it doesn't wait
        def one(w): t = torch.from_numpy(np.stack(list(pool.map(pixels, [x[k][q] for k, qs in w for q in qs])))).permute(0, 3, 1, 2).unflatten(0, (len(w), -1)).contiguous(); return t.pin_memory() if DEV == "cuda" else t
        line = collections.deque()
        for w in wanted:
            line.append(ahead.submit(one, w))
            if len(line) > 3: yield line.popleft().result()
        while line: yield line.popleft().result()

    def predict(m, idx, n):
        m.eval(); out = []
        with torch.inference_mode(), amp():
            for b in batches([[(i, range(min(n, len(x[i]))))] for i in idx]): out.append(m(b.to(DEV, non_blocking=True)).float().cpu().numpy())
        return np.concatenate(out)

    stage("loading the model"); torch.manual_seed(a.fold); rng = np.random.default_rng(a.fold); m = Net(a, len(names)).to(DEV)
    mine = lambda: {k: q.detach().cpu().clone() for k, q in m.state_dict().items() if a.arm == "scratch" or "qkv.a" in k or "qkv.b." in k or k.startswith("head.")}
    small, large = [q for q in m.body.parameters() if q.requires_grad], list(m.head.parameters())
    known = np.random.default_rng(a.fold).permutation(tr)[:max(40, min(len(va), 80))]      # some training slides, scored like the held-out ones: a growing gap means overfitting
    opt = torch.optim.AdamW([dict(params=small, lr=3e-4 if a.arm == "scratch" else 1e-4), dict(params=large, lr=3e-4)], weight_decay=.05); rate = [g["lr"] for g in opt.param_groups]
    w = chances(y[tr], sites[tr]); steps = max(1, len(tr) // a.slides); at, norms = 0, []

    def plain(z, k):                                              # the loss on slides it doesn't learn from, without soft labels
        o = torch.from_numpy(z).float(); return float(cox(o[:, 0], torch.tensor(d.time[k]), torch.tensor(y[k]).float()) if surv else F.cross_entropy(o, torch.tensor(y[k])))

    def epoch(n):
        nonlocal at
        picks, slides = [], []
        for _ in range(n):
            i = rng.choice(tr, a.slides, p=None if surv else w, replace=not surv); k = min(a.tiles, min(len(x[q]) for q in i)); slides.append(i); picks.append([(q, rng.choice(len(x[q]), k, replace=False)) for q in i])
        for i, xb in zip(slides, batches(picks)):                 # a gentle start, then smaller and smaller steps
            share = min(1, (at + 1) / steps) * (.05 + .95 * (1 + np.cos(np.pi * min(1, at / (steps * epochs)))) / 2); at += 1
            for g, l in zip(opt.param_groups, rate): g["lr"] = l * share
            with amp(): o = m(xb.to(DEV, non_blocking=True))
            loss = cox(o.float()[:, 0], torch.tensor(d.time[i], device=DEV), torch.tensor(y[i], device=DEV).float()) if surv else F.cross_entropy(o.float(), torch.tensor(y[i], device=DEV), label_smoothing=.05)
            opt.zero_grad(); finite(loss).backward(); norms.append(float(nn.utils.clip_grad_norm_(small + large, 1.))); opt.step(); yield float(loss.detach())

    if a.bench:                                                   # real steps at full size, then real scoring, and the hours they add up to
        m.train(); list(epoch(5)); t = time.time(); list(epoch(a.bench)); one = (time.time() - t) / a.bench
        t = time.time(); some = va[:10]; predict(m, some, look); score = (time.time() - t) / len(some) * len(va); peak = torch.cuda.max_memory_allocated() / 2**30 if DEV == "cuda" else 0
        print(f"bench: {one * 1000:.0f} ms/step, {steps} steps and {one * steps + score:.0f} s/epoch, peak {peak:.1f} GiB, at most {(one * steps + score) * epochs / 3600:.2f} hours", flush=True); return

    run = Run(a.out); best, state, wait, e0 = -1., None, 0, 0
    if (run.d / "ckpt.pt").exists():
        c = torch.load(run.d / "ckpt.pt", map_location="cpu", weights_only=False); m.load_state_dict(c["model"], strict=False); opt.load_state_dict(c["opt"]); best, state, wait, e0 = c["best"], c["state"], c["wait"], c["ep"] + 1
        rng.bit_generator.state = c["rng"]; torch.set_rng_state(c["torch"]); c["cuda"] is None or torch.cuda.set_rng_state(c["cuda"]); at = e0 * steps; print("continuing after epoch", e0, flush=True)
    run.lines(keep=e0)
    for e in range(e0, epochs):
        if wait >= patience and e >= least: break                  # never on the first few noisy scores
        if a.stop_ep and e >= a.stop_ep: return
        m.train(); t0 = time.time(); total = 0.; norms.clear()
        for it, l in enumerate(epoch(steps)): total += l; run.progress(e, it + 1, steps)
        held = predict(m, va, look); s = main_score(scores(held, d, va)); seen = main_score(scores(predict(m, known, look), d, known)); s = 0. if np.isnan(s) else s      # a fold without one of the answers
        if s > best: best, wait, state = s, 0, mine()
        else: wait += 1
        run.log(ep=e, loss=round(total / steps, 4), sec=round(time.time() - t0, 1), score=round(s, 4), best=round(best, 4), train_score=round(seen, 4), gap=round(seen - s, 4), held_loss=round(plain(held, va), 4), lr=[g["lr"] for g in opt.param_groups], grad=round(float(np.mean(norms)), 4), grad_most=round(max(norms), 4), clipped=round(float(np.mean(np.array(norms) > 1)), 3))
        with open(run.d / "rounds.jsonl", "a") as f: f.write(json.dumps(dict(ep=e, rows=va.tolist(), held=[[round(float(v), 4) for v in q] for q in held])) + "\n")      # after a stop an epoch can be here twice: the later one counts
        run.save(dict(model=mine(), opt=opt.state_dict(), ep=e, best=best, state=state, wait=wait, rng=rng.bit_generator.state, torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state() if DEV == "cuda" else None))
        print("epoch", e + 1, "loss %.3f" % (total / steps), "score %.3f" % s, "on training patients %.3f" % seen, "best %.3f" % best, flush=True)
    stage("scoring the validation patients"); m.load_state_dict(state, strict=False); run.save(state, "best.pt"); z = predict(m, V, a.keep); array(run.d / "validation_logits.npy", z)
    answers(run.d / "predictions.csv", names, [("held-out fold", [rows[i] for i in va], predict(m, va, a.keep)), ("validation", [rows[i] for i in V], z)])
    s = scores(z, d, V); each = {str(h): scores(z[ds[V] == h], d, V[ds[V] == h]) for h in sorted(set(ds[V]))}
    known = max(run.lines(), key=lambda l: l["score"])["train_score"]; inside = None if surv else within(y[V], torch.softmax(torch.from_numpy(z), 1).numpy(), sites[V]); warn = warnings(known, best, inside, main_score(s))
    (run.d / "result.json").write_text(json.dumps(dict(task=a.task, arm=a.arm, fold=a.fold, classes=names, inner_fold=float(best), training=known, validation=s, within_hospital=inside, by_hospital=each, warnings=warn), indent=1)); print("fold", a.fold + 1, round(best, 3), "validation", s, "within a hospital", inside, *warn, flush=True); run.done()


if __name__ == "__main__": main()
