"""Outlines and cell names: gives every pixel an answer. H-optimus-0 reads the picture, and a small decoder draws, helped by the picture itself for fine edges.

    python src/outline.py --set breast-tissue --arm frozen --out runs/outline-breast-tissue-frozen --weights bundle/models/h-optimus-0

frozen: H-optimus-0 stays unchanged, only the decoder learns. tuned: small added weights (LoRA) learn too. scratch: a ResNet-34 from a random start with
the same decoder. Pictures come from prepared/<set>, made by prep.py, without the outside test. Score: Dice for each answer, 1 is a perfect overlap,
over all validation pictures together. It saves after every epoch and continues from there.
"""
import argparse, csv, json, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, timm, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from embed import HOPT, IMAGENET
from fair import finite, recolour, warnings
from keep import Run, stage
from lora import LoRA
DEV, S = "cuda" if torch.cuda.is_available() else "cpu", 224

p = argparse.ArgumentParser(); p.add_argument("--set", required=True); p.add_argument("--arm", required=True, choices=["frozen", "tuned", "scratch"]); p.add_argument("--out", required=True); p.add_argument("--weights"); p.add_argument("--epochs", type=int, default=40); p.add_argument("--steps", type=int, default=400); p.add_argument("--batch", type=int, default=32)
p.add_argument("--patience", type=int, default=8); p.add_argument("--stop_ep", type=int, default=0); p.add_argument("--bench", type=int, default=0); p.add_argument("--tiny", action="store_true")
conv = lambda a, b: nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.GroupNorm(8, b), nn.GELU(), nn.Conv2d(b, b, 3, padding=1, bias=False), nn.GroupNorm(8, b), nn.GELU())


class Net(nn.Module):
    def __init__(self, a, outs):
        super().__init__(); self.arm = a.arm
        if a.arm == "scratch": self.body = timm.create_model(f"local-dir:{a.weights}" if a.weights else "resnet34", pretrained=bool(a.weights), features_only=True, out_indices=(1, 2, 3, 4)); dims, look = self.body.feature_info.channels(), IMAGENET
        else:
            self.body = timm.create_model("vit_tiny_patch16_224", num_classes=0) if a.tiny else timm.create_model(f"local-dir:{a.weights}", pretrained=True, init_values=1e-5, dynamic_img_size=False)
            self.body.requires_grad_(False); look, n = HOPT, len(self.body.blocks); self.take = [n * i // 4 - 1 for i in (1, 2, 3, 4)]; dims = [self.body.num_features] * 4
            if a.arm == "tuned":
                self.body.set_grad_checkpointing(True)
                for b in self.body.blocks: b.attn.qkv = LoRA(b.attn.qkv)
        self.join = nn.ModuleList(nn.Conv2d(d, 192, 1) for d in dims); self.fine = nn.ModuleList([conv(3, 32), conv(32, 64), conv(64, 128)])
        self.up = nn.ModuleList([conv(192 + 128, 128), conv(128 + 64, 64), conv(64 + 32, 32)]); self.out = nn.Conv2d(32, outs, 1)
        self.register_buffer("mean", torch.tensor(look[0]).view(1, 3, 1, 1), persistent=False); self.register_buffer("std", torch.tensor(look[1]).view(1, 3, 1, 1), persistent=False)

    def forward(self, x):
        x = (x - self.mean) / self.std
        if self.arm == "scratch": f = self.body(x)
        else:
            with torch.set_grad_enabled(self.arm == "tuned" and torch.is_grad_enabled()): f = self.body.forward_intermediates(x, indices=self.take, norm=True, output_fmt="NCHW", intermediates_only=True)
        a = self.fine[0](x); b = self.fine[1](F.avg_pool2d(a, 2)); c = self.fine[2](F.avg_pool2d(b, 2)); to = lambda t, like: F.interpolate(t.float(), size=like.shape[-2:], mode="bilinear", align_corners=False)
        y = sum(to(j(t), c) for j, t in zip(self.join, f)); y = self.up[0](torch.cat([y, c], 1)); y = self.up[1](torch.cat([to(y, b), b], 1)); y = self.up[2](torch.cat([to(y, a), a], 1)); return self.out(y)


def dice(table):
    """One number for each answer from the table of truth by answer. None if the answer never occurs."""
    t = table.astype(float); both = t.diagonal(); n = t.sum(0) + t.sum(1); return [float(2 * b / q) if t.sum(1)[i] else None for i, (b, q) in enumerate(zip(both, n))]


def main():
    a = p.parse_args(); base = Path("prepared") / a.set; names = json.loads((base / "answers.json").read_text()); rows = list(csv.DictReader(open(base / "index.csv", encoding="utf-8"))); amp = lambda: torch.autocast(DEV, torch.bfloat16, enabled=DEV == "cuda")
    part = {s: [r for r in rows if r["split"] == s] for s in ("train", "validation")}
    if {r["group"] for r in part["train"]} & {r["group"] for r in part["validation"]}: raise SystemExit("A patient is in both training and validation. Fix the split first.")
    print(a.set, a.arm, "train", len(part["train"]), "validation", len(part["validation"]), names, flush=True); stage(f"reading {len(rows)} pictures")
    read = lambda r: (torch.from_numpy(np.array(Image.open(base / "images" / f"{r['name']}.png").convert("RGB"))).permute(2, 0, 1), torch.from_numpy(np.array(Image.open(base / "masks" / f"{r['name']}.png"))))
    with ThreadPoolExecutor(8) as ex: x = {s: list(ex.map(read, q)) for s, q in part.items()}
    n = sum(torch.bincount(m.flatten().long(), minlength=256)[:len(names)].double() for _, m in x["train"]); w = (n.sum() / n.clamp(min=1)).sqrt().clamp(max=50); w = (w / w.mean()).float().to(DEV)
    stage("loading the model"); torch.manual_seed(0); rng = np.random.default_rng(0); m = Net(a, len(names)).to(DEV)
    mine = lambda: {k: q.detach().cpu().clone() for k, q in m.state_dict().items() if a.arm == "scratch" or not k.startswith("body.") or "qkv.a" in k or "qkv.b." in k}
    small = [q for k, q in m.named_parameters() if q.requires_grad and k.startswith("body.")]; large = [q for k, q in m.named_parameters() if not k.startswith("body.")]
    opt = torch.optim.AdamW([dict(params=small, lr=3e-4 if a.arm == "scratch" else 1e-4), dict(params=large, lr=3e-4)] if small else large, lr=3e-4, weight_decay=.05)
    known = [x["train"][i] for i in np.random.default_rng(1).permutation(len(x["train"]))[:max(20, min(len(x["validation"]), 100))]]      # some training pictures, scored like the held-out ones

    norms = []

    def step():
        xs, ys = [], []
        for i in rng.integers(len(x["train"]), size=a.batch):
            q, t = x["train"][i]; h, v = (int(rng.integers(max(1, d - S + 1))) for d in t.shape); k = int(rng.integers(4)); q, t = q[:, h:h + S, v:v + S], t[h:h + S, v:v + S]
            if rng.random() < .5: q, t = q.flip(2), t.flip(1)
            xs.append(torch.rot90(q, k, (1, 2)).contiguous()); ys.append(torch.rot90(t, k, (0, 1)).contiguous())
        q, t = torch.stack(xs).to(DEV).float() / 255, torch.stack(ys).to(DEV).long(); q = recolour(q)      # labs stain differently
        with amp(): o = m(q)
        o = o.float(); ok = (t != 255)[:, None]; pr = o.softmax(1) * ok; hot = F.one_hot(t.where(t != 255, 0), len(names)).permute(0, 3, 1, 2) * ok; there = hot.sum((0, 2, 3)) > 0
        d = 1 - ((2 * (pr * hot).sum((0, 2, 3)) + 1) / (pr.sum((0, 2, 3)) + hot.sum((0, 2, 3)) + 1))[there].mean() if there.any() else 0.
        loss = (F.cross_entropy(o, t, w, ignore_index=255) if ok.any() else o.sum() * 0) + d; opt.zero_grad(); finite(loss).backward(); norms.append(float(nn.utils.clip_grad_norm_(small + large, 1.))); opt.step(); return float(loss.detach())

    @torch.inference_mode()
    def answer(q):                                               # overlapping windows over the whole picture, averaged
        m.eval(); H, W = q.shape[1:]; at = [(h, v) for h in sorted({*range(0, max(1, H - S), S * 3 // 4), max(0, H - S)}) for v in sorted({*range(0, max(1, W - S), S * 3 // 4), max(0, W - S)})]; o = torch.zeros(len(names), H, W, device=DEV)
        for i in range(0, len(at), 32):
            with amp(): z = m(torch.stack([q[:, h:h + S, v:v + S] for h, v in at[i:i + 32]]).to(DEV).float() / 255)
            for (h, v), r in zip(at[i:i + 32], z.float().softmax(1)): o[:, h:h + S, v:v + S] += r
        return o

    def judge(items, each=None):
        """each: a list that gets one table and one loss for every picture."""
        table = np.zeros((len(names),) * 2, np.int64)
        for q, t in items:
            p = answer(q); right = (p / p.sum(0)).gather(0, t.to(DEV).long().clamp(max=len(names) - 1)[None])[0].clamp(min=1e-6).log().neg().cpu().numpy(); t, g = t.numpy(), p.argmax(0).cpu().numpy(); ok = t != 255
            one = np.bincount(t[ok].astype(int) * len(names) + g[ok], minlength=len(names) ** 2).reshape(len(names), -1); table += one
            if each is not None: each.append((one, float(right[ok].mean()) if ok.any() else None))
        return table

    @torch.inference_mode()
    def found(items, near=30, each=None):
        """For dividing cells: how many are found, and how many alarms are right? A find counts within 30 pixels of a marked cell."""
        from scipy import ndimage
        hit = alarms = real = 0

        def spots(z, least):
            l, n = ndimage.label(z); return [c for c, k in zip(ndimage.center_of_mass(z, l, range(1, n + 1)), np.bincount(l.ravel())[1:]) if k >= least] if n else []
        for q, t in items:
            t = t.numpy(); a, b = spots(answer(q).argmax(0).cpu().numpy() == 1, 200), spots(t == 1, 1); alarms += len(a); real += len(b); left = list(b); was = hit
            for c in a:
                k = min(range(len(left)), key=lambda i: np.hypot(c[0] - left[i][0], c[1] - left[i][1]), default=None)
                if k is not None and np.hypot(c[0] - left[k][0], c[1] - left[k][1]) <= near: hit += 1; left.pop(k)
            if each is not None: each.append((len(b), len(a), hit - was))
        return dict(f1=2 * hit / max(1, alarms + real), found=hit / max(1, real), right_alarms=hit / max(1, alarms), marked=real)
    main_score = lambda d: float(np.mean([q for q in d if q is not None]))

    if a.bench:
        m.train(); [step() for _ in range(3)]; t = time.time(); [step() for _ in range(a.bench)]; one = (time.time() - t) / a.bench; some = x["validation"][:5]; t = time.time(); judge(some); score = (time.time() - t) / len(some) * len(x["validation"])
        peak = torch.cuda.max_memory_allocated() / 2**30 if DEV == "cuda" else 0; print(f"bench: {one * 1000:.0f} ms/step, {a.steps} steps and {one * a.steps + score:.0f} s/epoch, peak {peak:.1f} GiB, at most {(one * a.steps + score) * a.epochs / 3600:.2f} hours", flush=True); return

    run = Run(a.out); best, state, wait, e0 = -1., None, 0, 0
    if (run.d / "ckpt.pt").exists():
        c = torch.load(run.d / "ckpt.pt", map_location="cpu", weights_only=False); m.load_state_dict(c["model"], strict=False); opt.load_state_dict(c["opt"]); best, state, wait, e0 = c["best"], c["state"], c["wait"], c["ep"] + 1
        rng.bit_generator.state = c["rng"]; torch.set_rng_state(c["torch"]); c["cuda"] is None or torch.cuda.set_rng_state(c["cuda"]); print("continuing after epoch", e0, flush=True)
    run.lines(keep=e0)
    for e in range(e0, a.epochs):
        if wait >= a.patience and e >= min(15, a.epochs): break
        if a.stop_ep and e >= a.stop_ep: return
        m.train(); t0 = time.time(); total = 0.; norms.clear()
        for it in range(a.steps): total += step(); run.progress(e, it + 1, a.steps)
        pics = []; d = dice(judge(x["validation"], pics)); s = main_score(d); seen = main_score(dice(judge(known)))
        if s > best: best, wait, state = s, 0, mine()
        else: wait += 1
        run.log(ep=e, loss=round(total / a.steps, 4), sec=round(time.time() - t0, 1), score=round(s, 4), best=round(best, 4), train_score=round(seen, 4), gap=round(seen - s, 4), dice=[q if q is None else round(q, 4) for q in d], held_loss=round(float(np.mean([l for _, l in pics if l is not None])), 4), lr=[g["lr"] for g in opt.param_groups], grad=round(float(np.mean(norms)), 4), grad_most=round(max(norms), 4), clipped=round(float(np.mean(np.array(norms) > 1)), 3))
        run.save(dict(model=mine(), opt=opt.state_dict(), ep=e, best=best, state=state, wait=wait, rng=rng.bit_generator.state, torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state() if DEV == "cuda" else None))
        print("epoch", e + 1, "loss %.3f" % (total / a.steps), "dice %.3f" % s, "on training pictures %.3f" % seen, "best %.3f" % best, flush=True)
    stage("scoring the validation pictures"); m.load_state_dict(state, strict=False); run.save(state, "best.pt"); pics, cells = [], []; table = judge(x["validation"], pics); finds = {"finds": found(x["validation"], each=cells)} if "dividing cell" in names else {}; d = dice(table); seen = max(run.lines(), key=lambda l: l["score"])["train_score"]; warn = warnings(seen, main_score(d))
    with open(run.d / "pictures.csv", "w", newline="") as f:      # one line for each picture, so a range by patient or by tumour type can be worked out later
        w = csv.writer(f); w.writerow(["name", "group", "loss", *(["marked", "alarms", "hits"] if cells else []), *(f"{t} -> {g}" for t in names for g in names)])
        for i, (r, (t, l)) in enumerate(zip(part["validation"], pics)): w.writerow([r["name"], r["group"], l, *(cells[i] if cells else ()), *t.ravel().tolist()])
    (run.d / "result.json").write_text(json.dumps(dict(set=a.set, arm=a.arm, answers=names, mean_dice=main_score(d), training=seen, warnings=warn, dice=dict(zip(names, d)), **finds, truth_by_answer=table.tolist()), indent=1)); print(a.set, a.arm, {k: q and round(q, 3) for k, q in zip(names, d)}, flush=True); run.done()


if __name__ == "__main__": main()
