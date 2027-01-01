"""Tumour maps: a small head that says for each tile whether it shows tumour, on the saved H-optimus-0 numbers.

    python src/tiles.py --set tumour-map --out runs/tumour-map      kidney, lung and glioma, from TCGA slides with outlines
    python src/tiles.py --set lymph-node --out runs/lymph-node-map  breast cancer in lymph nodes, from CAMELYON16

 Compares a straight line with a small network, and the simpler one wins within 0.01. Score: AUC over the
tiles of each validation slide, averaged over slides, so knowing the hospital or the organ doesn't help. For lymph nodes also over whole slides, by
their most suspicious tile: which node has cancer?
"""
import argparse, csv, json, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from safetensors.torch import load_file
from sklearn.metrics import roc_auc_score
from fair import finite, unit, warnings
from keep import Run, put, stage
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def net(kind, dim): return nn.Linear(dim, 1) if kind == "line" else nn.Sequential(nn.Linear(dim, 256), nn.ReLU(), nn.Dropout(.25), nn.Linear(256, 1))


def main():
    p = argparse.ArgumentParser(); p.add_argument("--set", default="tumour-map"); p.add_argument("--out", required=True); p.add_argument("--features", default="features/h-optimus-0"); p.add_argument("--epochs", type=int, default=30); a = p.parse_args(); base = Path("prepared") / a.set
    rows = list(csv.DictReader(open(base / "index.csv", encoding="utf-8"))); d = {"train": [], "validation": []}; stage(f"reading the numbers of {len(rows)} slides")
    if {r["group"] for r in rows if r["split"] == "train"} & {r["group"] for r in rows if r["split"] == "validation"}: raise SystemExit("A patient is in both training and validation.")
    if {unit(r["dataset"], r["slide"], r["group"]) for r in rows if r["split"] == "train"} & {unit(r["dataset"], r["slide"], r["group"]) for r in rows if r["split"] == "validation"}: raise SystemExit("A TCGA hospital is in both training and validation.")
    for r in rows:
        f = load_file(Path(a.features) / r["dataset"] / f"{r['slide']}.safetensors"); t = np.load(base / "tiles" / f"{r['name']}.npz")
        if not np.array_equal(f["coords"].numpy(), t["xy"]): raise SystemExit(f"{r['name']}: the tiles are in another order than the outlines")
        k = t["label"] >= 0; d[r["split"]].append((r["dataset"], f["features"][torch.from_numpy(k)], t["label"][k].astype(np.float32)))
    x = torch.cat([q[1] for q in d["train"]]).to(DEV); y = torch.from_numpy(np.concatenate([q[2] for q in d["train"]])).to(DEV)
    some = x[torch.randperm(len(x), device=DEV)[:200000]].float(); mean, std = some.mean(0), some.std(0).clamp(min=1e-3); del some
    # every slide and both answers count the same, however many tiles they have
    w = torch.from_numpy(np.concatenate([1 / np.array([(q[2] == v).sum() for v in q[2]]) for q in d["train"]])).double().to(DEV); run = Run(a.out); run.lines(keep=0); res, ep, n = {}, 0, 4096

    known = [d["train"][i] for i in np.random.default_rng(1).permutation(len(d["train"]))[:max(20, len(d["validation"]))]]

    def judge(m, on=None):
        m.eval(); each, top, truth = {}, [], []
        with torch.inference_mode():
            for ds, f, t in on or d["validation"]:
                if not len(t): continue
                z = m((f.to(DEV).float() - mean) / std)[:, 0].cpu().numpy(); top.append(z.max()); truth.append(t.max())
                if len(set(t)) == 2: each.setdefault(ds, []).append(roc_auc_score(t, z))
        slides = float(roc_auc_score(truth, top)) if len(set(truth)) == 2 else None
        return float(np.mean(sum(each.values(), []))), {k: [round(float(np.mean(v)), 4), len(v)] for k, v in sorted(each.items())}, slides
    for kind in ("line", "network"):
        torch.manual_seed(0); m = net(kind, x.shape[1]).to(DEV); opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-2); best, state, wait = -1, None, 0; steps = min(500, max(100, len(x) // n)); w0 = w / w.sum(); cum = w0.cumsum(0)
        for _ in range(a.epochs):
            m.train(); t0, total = time.time(), 0.
            for it in range(steps):
                i = torch.searchsorted(cum, torch.rand(n, device=DEV, dtype=torch.double)).clamp(max=len(x) - 1); loss = F.binary_cross_entropy_with_logits(m((x[i].float() - mean) / std)[:, 0], y[i]); opt.zero_grad(); finite(loss).backward(); opt.step(); total += float(loss.detach()); run.progress(ep, it + 1, steps)
            s = judge(m)[0]; seen = judge(m, known)[0]
            if s > best: best, wait, state = s, 0, {k: v.cpu().clone() for k, v in m.state_dict().items()}
            else: wait += 1
            run.log(ep=ep, loss=round(total / steps, 4), sec=round(time.time() - t0, 1), score=round(s, 4), best=round(best, 4), train_score=round(seen, 4), gap=round(seen - s, 4), kind=kind); ep += 1
            if wait >= 5: break
        m.load_state_dict(state); s, each, slides = judge(m); seen = judge(m, known)[0]; res[kind] = dict(training=seen, warnings=warnings(seen, s), auc=s, by_organ=each, whole_slides=slides, state=state); print(kind, round(s, 3), each, slides, flush=True)
    pick = "line" if res["line"]["auc"] >= res["network"]["auc"] - .01 else "network"
    put(run.d / "best.pt", lambda f: torch.save(dict(kind=pick, state=res[pick]["state"], mean=mean.cpu(), std=std.cpu()), f))
    (run.d / "result.json").write_text(json.dumps(dict(set=a.set, pick=pick, scores={k: {q: v[q] for q in ("auc", "training", "warnings", "by_organ", "whole_slides")} for k, v in res.items()}), indent=1)); run.done()


if __name__ == "__main__": main()
