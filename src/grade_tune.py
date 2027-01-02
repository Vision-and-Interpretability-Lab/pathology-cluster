"""Tunes H-optimus-0 on kidney grade again, with what went wrong the first time put right. A copy of tune.py (tuned arm), which stays as it is.

    python src/grade_tune.py --task kidney_grade --zoom z050 --fold 0 --out runs/grade-t1-050-fold1 --weights bundle/models/h-optimus-0

What is different: only tumour tiles; 32 tiles of a slide in each step, not 16; scored on the same number of tiles all the time; and a number of rounds fixed beforehand instead of the best
round on the held-out patients, which picked luck. Same five parts, so the scores compare with grade.py. It saves after every round and continues from there.
Tiles (full.py's, all clean): at both zooms the same places, the tumour tiles (grade.tumour, scored at 0.5) among the 2,000 places that have a 0.25 tile and a
0.5 tile (grade.pair), so the two zooms differ in zoom alone. At 0.5 these are early tiles of the file, but some may lie past 2,000: T1 at 0.5 stops on a file that
`full.py trim` has cut. A slide with fewer than grade.LEAST of them is left out of both and counted. Learning: at most --tiles random tiles of a slide a step; a slide with fewer gives
all it has, masked, and the other slides of the step keep their --tiles. Scoring: the first --score of a slide's places in the 0.25 file's (random) order, always the same.
--frozen: the control. The same patients, places, head, draws and rounds, with the model left as it is (LoRA added but never trained, so it adds nothing).
"""
import argparse, collections, io, os, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, timm, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from embed import HOPT
from fair import chances, finite, recolour
from grade import LEAST, Study, auc, cohort, finish, memory, pair, release, tiles_file, tumour
from keep import Run, stage
from lora import LoRA
from train_heads import DEV, Head


class Net(nn.Module):
    def __init__(self, a):
        super().__init__(); self.body = timm.create_model("vit_tiny_patch16_224", num_classes=0) if a.tiny else timm.create_model(f"local-dir:{a.weights}", pretrained=True, init_values=1e-5, dynamic_img_size=False)
        self.body.requires_grad_(False); self.body.set_grad_checkpointing(not a.frozen)
        for b in self.body.blocks: b.attn.qkv = LoRA(b.attn.qkv).requires_grad_(False) if a.frozen else LoRA(b.attn.qkv)      # frozen: its second layer stays at zero. Otherwise only LoRA's own two layers learn
        self.head = Head("attention", 2, self.body.num_features); self.register_buffer("mean", torch.tensor(HOPT[0]).view(1, 3, 1, 1), persistent=False); self.register_buffer("std", torch.tensor(HOPT[1]).view(1, 3, 1, 1), persistent=False)

    def forward(self, x, mask):                                   # x: slides, tiles, 3, 224, 224 as whole numbers 0 to 255; mask: which tiles are real
        x = x[mask].float() / 255
        if self.training:
            if torch.rand(1) < .5: x = x.flip(3)
            x = torch.rot90(x, int(torch.randint(4, (1,))), (2, 3)); x = recolour(x)
        f = self.body((x - self.mean) / self.std).float(); h = f.new_zeros(*mask.shape, f.shape[1]); h[mask] = f; return self.head(h, mask)


def places(ds, slide, zoom):
    """The tumour places of a slide in the tile file of this zoom, the same places at both zooms: the 0.25 tiles that have a 0.5 tile at their place (grade.pair)
    and are tumour (grade.tumour, scored at 0.5), in the 0.25 file's random order. Gives (places, None) or (None, why the slide is left out)."""
    i025, i050 = pair(ds, slide); t, why = tumour(slide, "z025", np.load(tiles_file("z025", ds, slide).with_suffix(".npz"))["xy"])
    if t is None: return None, why
    ok = np.isin(i025, t); got = (i025 if zoom == "z025" else i050)[ok]
    return (got, None) if len(got) >= LEAST else (None, f"{len(got)} tumour tiles at places with both zooms, fewer than {LEAST}")


def pictures(file, want):
    """The JPEGs of these tiles of a full.py file. A 0.5 file cut down to 2,000 tiles by `full.py trim` lacks some of them: then T1 stops rather than use others."""
    from full import Tiles
    t = Tiles(file)
    if len(want) and int(max(want)) >= len(t): raise SystemExit(f"{file} has {len(t)} tiles and T1 needs tile {int(max(want))}: it was trimmed (full.py trim). T1 at 0.5 must run before the trim.")
    return [t[int(i)] for i in want]


def main():
    p = argparse.ArgumentParser(); p.add_argument("--task", default="kidney_grade"); p.add_argument("--zoom", required=True, choices=["z050", "z025"]); p.add_argument("--fold", type=int, required=True, choices=range(5)); p.add_argument("--out", required=True); p.add_argument("--weights")
    p.add_argument("--keep", type=int, default=1000, help="tumour tiles of a slide to learn from"); p.add_argument("--score", type=int, default=270, help="tiles of a slide for every score"); p.add_argument("--slides", type=int, default=8); p.add_argument("--tiles", type=int, default=32); p.add_argument("--epochs", type=int, default=6, help="fixed: the first tuning runs gained nothing after the first few rounds")
    p.add_argument("--stop_ep", type=int, default=0, help="stop after this round, to continue later"); p.add_argument("--tiny", action="store_true", help="a small stand-in model, to check the code"); p.add_argument("--frozen", action="store_true", help="the control: the model is not tuned, only the head learns"); a = p.parse_args()
    st = Study(a.task); amp = lambda: torch.autocast(DEV, torch.bfloat16, enabled=DEV == "cuda"); where = lambda r: tiles_file(a.zoom, r["dataset"], r["slide_id"]); stage("finding the tumour places"); why = {}
    for i, r in enumerate(st.rows):
        if not all(tiles_file(z, r["dataset"], r["slide_id"]).exists() for z in ("z050", "z025")): why[i] = "no tiles"; continue
        got, w = places(r["dataset"], r["slide_id"], a.zoom)
        if got is None: why[i] = w
        else: r["places"] = got
    lost = sorted(why); gone = sum(w == "no tiles" for w in why.values())
    if gone > .03 * len(st.rows): raise SystemExit(f"{gone} slides have no tiles")
    tr, te, V = (np.setdiff1d(q, lost) for q in (*st.outer[a.fold], st.V)); left = dict(training=len(st.outer[a.fold][0]) - len(tr), held_out=len(st.outer[a.fold][1]) - len(te), validation=len(st.V) - len(V), reasons=dict(collections.Counter(w if w == "no tiles" else "too few tumour tiles" for w in why.values())))
    print("part", a.fold + 1, "training", len(tr), "held-out", len(te), "validation", len(V), "left out", left, flush=True); stage(f"reading the tumour tiles of {len(st.rows) - len(lost)} slides")
    pool, ahead = ThreadPoolExecutor(max(4, min(12, (os.cpu_count() or 8) // 2))), ThreadPoolExecutor(2); load = lambda i: [] if i in why else pictures(where(st.rows[i]), st.rows[i]["places"][:a.keep if i in tr else a.score]); x = list(pool.map(load, range(len(st.rows)))); pixels = lambda b: np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))

    def batches(wanted):                                          # unpacks the next few while the card works, so it doesn't wait. Short slides are padded and masked
        def one(w):
            t, mask = np.zeros((len(w), max(len(qs) for _, qs in w), 224, 224, 3), np.uint8), torch.zeros(len(w), max(len(qs) for _, qs in w), dtype=torch.bool)
            for j, (k, qs) in enumerate(w): t[j, :len(qs)] = list(pool.map(pixels, [x[k][q] for q in qs])); mask[j, :len(qs)] = True
            t = torch.from_numpy(t).permute(0, 1, 4, 2, 3).contiguous(); return (t.pin_memory(), mask) if DEV == "cuda" else (t, mask)
        line = collections.deque()
        for w in wanted:
            line.append(ahead.submit(one, w))
            if len(line) > 3: yield line.popleft().result()
        while line: yield line.popleft().result()

    def predict(idx):                                             # always the same tiles of a slide, and always as many
        m.eval(); out = []
        with torch.inference_mode(), amp():
            for b, mask in batches([[(i, range(min(a.score, len(x[i]))))] for i in idx]): z = m(b.to(DEV, non_blocking=True), mask.to(DEV)).float().cpu().numpy(); out.append(z[:, 0] - z[:, 1])
        return np.concatenate(out)

    stage("loading the model"); torch.manual_seed(a.fold); rng = np.random.default_rng(a.fold); m = Net(a).to(DEV); mine = lambda: {k: q.detach().cpu().clone() for k, q in m.state_dict().items() if "qkv.a" in k or "qkv.b." in k or k.startswith("head.")}
    small, large = [q for q in m.body.parameters() if q.requires_grad], list(m.head.parameters()); known = np.random.default_rng(a.fold).permutation(tr)[:40]; opt = torch.optim.AdamW([g for g in (dict(params=small, lr=1e-4), dict(params=large, lr=3e-4)) if g["params"]], weight_decay=.05); rate = [g["lr"] for g in opt.param_groups]
    w, steps, at, e0, run = chances(st.y[tr], st.site[tr]), max(1, len(tr) // a.slides), 0, 0, Run(a.out)
    tag, sig = release(), cohort(st, why); c = torch.load(run.d / "ckpt.pt", map_location="cpu", weights_only=False) if (run.d / "ckpt.pt").exists() else None
    if c is not None and (c.get("release"), c.get("cohort")) != (tag, sig): print("the saved round is from another release or other patients: starting again", flush=True); c = None
    if c is not None: m.load_state_dict(c["model"], strict=False); opt.load_state_dict(c["opt"]); e0 = c["ep"] + 1; at = e0 * steps; rng.bit_generator.state = c["rng"]; torch.set_rng_state(c["torch"]); c["cuda"] is None or torch.cuda.set_rng_state(c["cuda"]); print("continuing after round", e0, flush=True)
    run.lines(keep=e0)
    for e in range(e0, a.epochs):
        if a.stop_ep and e >= a.stop_ep: return
        m.train(); t0, total, norms, picks = time.time(), 0., [], []
        for _ in range(steps): i = rng.choice(tr, a.slides, p=w); picks.append([(q, rng.choice(len(x[q]), min(a.tiles, len(x[q])), replace=False)) for q in i])
        torch.cuda.is_available() and torch.cuda.reset_peak_memory_stats()
        for it, (b, (xb, mb)) in enumerate(zip(picks, batches(picks))):
            share = min(1, (at + 1) / steps) * (.05 + .95 * (1 + np.cos(np.pi * min(1, at / (steps * a.epochs)))) / 2); at += 1
            for g, l in zip(opt.param_groups, rate): g["lr"] = l * share
            with amp(): o = m(xb.to(DEV, non_blocking=True), mb.to(DEV))
            loss = F.cross_entropy(o.float(), torch.tensor(st.y[[q for q, _ in b]], device=DEV), label_smoothing=.05); opt.zero_grad(); finite(loss).backward(); norms.append(float(nn.utils.clip_grad_norm_(small + large, 1.))); opt.step(); total += float(loss.detach()); run.progress(e, it + 1, steps)
        s, seen = (auc(predict(q), st.high[q], ~st.high[q]) for q in (te, known))      # only to look at: nothing is chosen by it
        run.log(ep=e, loss=round(total / steps, 4), sec=round(time.time() - t0, 1), score=round(s, 4), train_score=round(seen, 4), gap=round(seen - s, 4), lr=[g["lr"] for g in opt.param_groups], grad=round(float(np.mean(norms)), 4), clipped=round(float(np.mean(np.array(norms) > 1)), 3), **memory())
        run.save(dict(model=mine(), opt=opt.state_dict(), ep=e, rng=rng.bit_generator.state, torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state() if DEV == "cuda" else None, release=tag, cohort=sig)); print("round", e + 1, "loss %.3f" % (total / steps), "held-out %.3f" % s, "on training patients %.3f" % seen, flush=True)
    stage("scoring"); run.save(mine(), "best.pt"); held, val = np.full(len(st.rows), np.nan), np.full(len(st.rows), np.nan); held[te], val[V] = predict(te), predict(V); finish(run, st, dict(arm="frozen" if a.frozen else "tune", zoom=a.zoom, fold=a.fold, rounds=a.epochs, left_out=left, least=LEAST, memory=memory()), held=held, val=val, why=np.array([why.get(i, "") for i in range(len(st.rows))]))


if __name__ == "__main__": main()
