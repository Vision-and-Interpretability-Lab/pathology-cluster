"""Slide heads on saved H-optimus-0 numbers. The big model is never changed here.

    python src/train_heads.py fit  --task kidney_grade --out runs/heads-kidney-grade     # trains attention, max and mean heads on training patients
    python src/train_heads.py lock --task kidney_grade --out runs/heads-kidney-grade     # picks one on validation patients and freezes it
    python src/train_heads.py test --task kidney_grade --out runs/heads-kidney-grade     # opens the outside test, once
The queue only ever runs fit. lock and test are typed by a person, after the choice is agreed. A stopped fit continues with the next head.

tasks/<task>.csv has: dataset, slide_id, patient_id, split (train, validation, test), and label, or time and event.
"""
import argparse, csv, json, time, zlib
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, confusion_matrix
from fair import chances, finite, folds, site, unit, warnings, within
from keep import Run, answers, array, put

POOLS, SEEDS, FOLDS = ("attention", "max", "mean"), 3, 5
DEV = "cuda" if torch.cuda.is_available() else "cpu"
safe = lambda s: "".join(c if c.isalnum() or c in "._-" else "_" for c in s)


class Head(nn.Module):
    """attention = gated ABMIL. max and mean are the simple rivals it has to beat."""
    def __init__(self, pool, outs, dim=1536, hidden=256, drop=.25):
        super().__init__(); self.pool = pool
        if pool == "mean":
            self.out = nn.Linear(dim, outs); return
        self.inp = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(drop)); self.out = nn.Linear(hidden, outs)
        if pool == "attention":
            self.v, self.u, self.w = nn.Linear(hidden, hidden), nn.Linear(hidden, hidden), nn.Linear(hidden, 1)

    def forward(self, x, mask, attention=False):
        if self.pool == "mean":
            return self.out((x * mask[..., None]).sum(1) / mask.sum(1, keepdim=True))
        h = self.inp(x)
        if self.pool == "max":
            return self.out(h.masked_fill(~mask[..., None], -1e4).amax(1))
        a = self.w(torch.tanh(self.v(h)) * torch.sigmoid(self.u(h))).squeeze(-1).masked_fill(~mask, -1e9).softmax(1)
        o = self.out((a[..., None] * h).sum(1))
        return (o, a) if attention else o


def cox(risk, time, event):
    """Breslow loss. Someone still being followed counts as at risk until their last visit."""
    order = torch.argsort(time, descending=True); risk, time, event = risk[order], time[order], event[order]
    total = torch.logcumsumexp(risk, 0); last = torch.searchsorted(-time, -time, right=True) - 1      # ties share one risk set
    return -((risk - total[last]) * event).sum() / event.sum().clamp(min=1)


def c_index(risk, time, event):
    good = pairs = 0.
    for i in np.flatnonzero(event):
        later = time > time[i]; pairs += later.sum(); good += (risk[i] > risk[later]).sum() + .5 * (risk[i] == risk[later]).sum()
    return good / pairs if pairs else float("nan")


class Data:
    def __init__(self, task, splits, feats, classes=None, center=False, first=0):
        rows = [r for r in csv.DictReader(open(f"tasks/{task}.csv", encoding="utf-8")) if r["split"] in splits]
        self.rows, missing = [], []
        for r in rows:
            r["path"] = Path(feats) / r["dataset"] / f"{safe(r['slide_id'])}.safetensors"
            (self.rows if r["path"].exists() else missing).append(r)
        if missing: raise SystemExit(f"{len(missing)} slides have no saved numbers yet, for example {missing[0]['dataset']} {missing[0]['slide_id']}. Start its read run first.")
        if not rows: raise SystemExit(f"{task} has no {sorted(splits)[0]} patients. We have no slides for that yet.")
        self.surv = "event" in rows[0]
        if self.surv:
            self.time = np.array([float(r["time"]) for r in self.rows], np.float32); self.y = np.array([int(r["event"]) for r in self.rows]); self.classes = ["risk"]
        else:
            self.classes = classes or sorted({r["label"] for r in self.rows}); self.y = np.array([self.classes.index(r["label"]) for r in self.rows]); self.time = np.zeros(len(self.y), np.float32)
        self.x = [safe_open(r["path"], "pt").get_slice("features")[:first] if first else load_file(r["path"])["features"] for r in self.rows]      # tiles are in random order, so the first ones are a fair sample
        self.group = np.array([r["patient_id"] for r in self.rows]); self.ds = np.array([r["dataset"] for r in self.rows])
        who = [(r["dataset"], r["slide_id"], r["patient_id"]) for r in self.rows]; self.site, self.unit = np.array([site(*w) for w in who]), np.array([unit(*w) for w in who])
        size = sum(x.numel() * 2 for x in self.x)
        if DEV == "cuda" and size < .5 * torch.cuda.mem_get_info()[0]: self.x = [x.to(DEV) for x in self.x]      # no copying at every step, so the card never waits
        if center:                                                  # takes out each hospital's average look, no labels needed
            for d in set(self.ds):
                i = np.flatnonzero(self.ds == d); m = torch.stack([self.x[k].float().mean(0) for k in i]).mean(0)
                for k in i: self.x[k] = (self.x[k].float() - m).half()

    def batch(self, idx, k=None, rng=None):
        xs = []
        for i in idx:
            x = self.x[i]
            if k and len(x) > k: x = x[torch.from_numpy(rng.choice(len(x), k, replace=False)).to(x.device)]
            xs.append(x)
        on = xs[0].device; mask = torch.zeros(len(xs), max(map(len, xs)), dtype=torch.bool, device=on); out = torch.zeros(*mask.shape, xs[0].shape[1], device=on)
        for j, x in enumerate(xs): out[j, :len(x)] = x.float(); mask[j, :len(x)] = True
        return out.to(DEV), mask.to(DEV)


def scores(logits, d, idx):
    if d.surv: return {"c_index": float(c_index(logits[:, 0], d.time[idx], d.y[idx]))}
    p, y = torch.softmax(torch.from_numpy(logits), 1).numpy(), d.y[idx]
    have = np.unique(y)
    auc = float("nan") if len(have) < 2 else roc_auc_score(y, p[:, 1]) if p.shape[1] == 2 else np.mean([roc_auc_score(y == c, p[:, c]) for c in have])
    return {"auc": float(auc), "balanced_accuracy": float(balanced_accuracy_score(y, p.argmax(1)))}


main_score = lambda s: s.get("auc", s.get("c_index"))


@torch.inference_mode()
def predict(m, d, idx):
    m.eval(); return np.concatenate([m(*d.batch(idx[i:i + 16])).float().cpu().numpy() for i in range(0, len(idx), 16)])


def train_one(d, tr, va, pool, seed, a):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = Head(pool, len(d.classes), d.x[0].shape[1]).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4 if d.surv else 3e-4, weight_decay=1e-2)
    k = max(8, int(np.median([len(d.x[i]) for i in tr])) // 2); k = min(k, a.most) if a.most else k      # new ones at every step, so all of them are used
    w = chances(d.y[tr], d.site[tr])
    best, state, wait, curve = -1, None, 0, []
    for epoch in range(a.epochs):
        m.train(); total, norms = [], []
        for _ in range(max(40, len(tr) // a.batch)):               # as many steps for few patients as for many, and about as many as a tuned run gets
            i = rng.choice(tr, a.batch, p=w, replace=not d.surv or len(tr) < a.batch); o = m(*d.batch(i, k, rng))
            if d.surv: loss = cox(o[:, 0], torch.tensor(d.time[i], device=DEV), torch.tensor(d.y[i], device=DEV).float())
            else: loss = F.cross_entropy(o, torch.tensor(d.y[i], device=DEV), label_smoothing=.05)
            opt.zero_grad(); finite(loss).backward(); norms.append(float(nn.utils.clip_grad_norm_(m.parameters(), 1.))); opt.step(); total.append(float(loss.detach()))
        s = main_score(scores(predict(m, d, va), d, va)); s = 0 if np.isnan(s) else s; curve.append([round(float(np.mean(total)), 4), round(float(s), 4), round(max(norms), 3)])      # loss, score on the held-out fold, biggest gradient
        if s > best: best, wait, state = s, 0, {q: v.detach().cpu().clone() for q, v in m.state_dict().items()}
        else:
            wait += 1
            if wait >= 10: break
    m.load_state_dict(state); m.rounds, m.curve = epoch + 1, curve; m.known = main_score(scores(predict(m, d, tr), d, tr)); return m, best


def fit(a):
    d = Data(a.task, {"train"}, a.features, center=a.center, first=a.first); v = Data(a.task, {"validation"}, a.features, d.classes, a.center, a.first)
    if set(d.unit) & set(v.unit): raise SystemExit("A patient or a TCGA hospital is in both training and validation. Fix the split first.")
    name = a.task
    if a.patients:                                                # for the curve: how much does each extra patient help?
        rng, keep = np.random.default_rng(a.draw), []
        for c in np.unique(d.y):
            who = np.unique(d.group[d.y == c]); n = max(FOLDS, round(a.patients * len(who) / len(np.unique(d.group)))); keep += list(np.flatnonzero(np.isin(d.group, rng.permutation(who)[:n]) & (d.y == c)))
        keep = np.sort(keep); d.x = [d.x[i] for i in keep]; d.y, d.time, d.group, d.ds, d.site, d.unit, d.rows = d.y[keep], d.time[keep], d.group[keep], d.ds[keep], d.site[keep], d.unit[keep], [d.rows[i] for i in keep]; name += f"_{a.patients}_patients"
    print(name, "train", len(d.y), np.bincount(d.y).tolist(), "validation", len(v.y), np.bincount(v.y).tolist(), "answers", d.classes, flush=True)
    run = Run(a.out); old = {(l["pool"], l["seed"], l["fold"]): (l["score"], l["train_score"]) for l in run.lines()}; ep, total = 0, len(a.pools) * SEEDS * FOLDS
    for pool in a.pools:
        out = Path(a.out) / pool; out.mkdir(parents=True, exist_ok=True); logits, inner, known, held = [], [], [], []
        for seed in range(SEEDS):
            for f, (tr, va) in enumerate(folds(d.y, d.unit, seed, FOLDS)):
                at = out / f"s{seed}f{f}"; run.progress(ep, 0, total, 0)
                if (pool, seed, f) not in old:                     # each head has its own seed, so skipping finished ones changes nothing
                    t0 = time.time(); m, b = train_one(d, tr, va, pool, 100 * seed + f, a); z = predict(m, v, np.arange(len(v.y)))
                    put(f"{at}.pt", lambda q: torch.save(m.state_dict(), q)); array(f"{at}_validation.npy", z); array(f"{at}_held_out.npy", predict(m, d, va))
                    run.log(ep=ep, loss=round(1 - b, 4), sec=round(time.time() - t0, 1), pool=pool, seed=seed, fold=f, score=b, train_score=m.known, gap=round(m.known - b, 4), rounds=m.rounds, curve=m.curve); old[pool, seed, f] = b, m.known
                inner.append(old[pool, seed, f][0]); known.append(old[pool, seed, f][1]); logits.append(np.load(f"{at}_validation.npy")); held.append((f"held-out fold, seed {seed}", [d.rows[i] for i in va], np.load(f"{at}_held_out.npy"))); ep += 1
        z = np.mean(logits, 0); s = scores(z, v, np.arange(len(v.y)))
        each = {str(h): scores(z[v.ds == h], v, np.flatnonzero(v.ds == h)) for h in sorted(set(v.ds))}       # a head that only knows the hospital fails here
        inside = None if d.surv else within(v.y, torch.softmax(torch.from_numpy(z), 1).numpy(), v.site); warn = warnings(np.mean(known), np.mean(inner), inside, main_score(s))
        np.save(out / "validation_logits.npy", z); answers(out / "predictions.csv", d.classes, [*held, ("validation", v.rows, z)])
        (out / "result.json").write_text(json.dumps(dict(task=a.task, pool=pool, classes=d.classes, survival=d.surv, center=a.center, inner_folds=[round(float(np.mean(inner)), 4), round(float(np.std(inner)), 4)], training=round(float(np.mean(known)), 4), validation=s, within_hospital=inside, by_hospital=each, warnings=warn), indent=1))
        print(pool, "training %.3f" % np.mean(known), "folds %.3f" % np.mean(inner), "validation", {q: round(x, 3) for q, x in s.items()}, {h: round(main_score(x), 3) for h, x in each.items()}, "within a hospital", inside, *warn, flush=True)
    run.done()


def lock(a):
    base = Path(a.out)
    if (base / "lock.json").exists(): raise SystemExit("Already locked. Test results only mean something if the choice stays fixed.")
    r = {p: json.loads((base / p / "result.json").read_text()) for p in POOLS if (base / p / "result.json").exists()}
    v = {p: main_score(x["validation"]) for p, x in r.items()}; top = max(v.values())
    pick = next(p for p in ("mean", "max", "attention") if p in v and v[p] >= top - .01)       # within 0.01 the simpler head wins
    d = Data(a.task, {"validation"}, a.features, r[pick]["classes"], r[pick]["center"]); t = 1.
    if not d.surv:                                                # calibration: one number that makes "80% sure" mean 80%
        z, y = torch.from_numpy(np.load(base / pick / "validation_logits.npy")).double(), torch.from_numpy(d.y)
        t = float(min(np.geomspace(.1, 10, 200), key=lambda q: F.cross_entropy(z / q, y).item()))
    tr = Data(a.task, {"train"}, a.features, r[pick]["classes"], r[pick]["center"]); mean = torch.stack([x.float().mean(0) for x in tr.x]).cpu().numpy()
    mu = mean.mean(0); q = min(64, len(mean) // 4); _, sv, vt = np.linalg.svd(mean - mu, full_matrices=False)
    scale = sv[:q] / np.sqrt(len(mean)); far = lambda x: (((x - mu) @ vt[:q].T / scale) ** 2).sum(1)
    limit = float(np.quantile(far(torch.stack([x.float().mean(0) for x in d.x]).cpu().numpy()), .95))
    np.savez(base / "familiar.npz", mu=mu, vt=vt[:q], scale=scale, limit=limit)
    (base / "lock.json").write_text(json.dumps(dict(pick=pick, validation=v, temperature=t, unfamiliar_above=limit, models_crc={f.name: zlib.crc32(f.read_bytes()) for f in sorted((base / pick).glob("*.pt"))}), indent=1))
    print("locked", pick, {p: round(x, 3) for p, x in v.items()}, "temperature", round(t, 2))


def test(a):
    base = Path(a.out)
    if not (base / "lock.json").exists(): raise SystemExit("Lock a choice first.")
    if (base / "test.json").exists(): raise SystemExit("This test was already opened. See " + str(base / "test.json"))
    l = json.loads((base / "lock.json").read_text()); r = json.loads((base / l["pick"] / "result.json").read_text())
    d = Data(a.task, {"test"}, a.features, r["classes"], r["center"]); idx = np.arange(len(d.y)); z = []
    for f in sorted((base / l["pick"]).glob("*.pt")):
        if zlib.crc32(f.read_bytes()) != l["models_crc"].get(f.name): raise SystemExit(f"{f.name} changed after the lock.")
        m = Head(l["pick"], len(d.classes), d.x[0].shape[1]).to(DEV); m.load_state_dict(torch.load(f, map_location=DEV, weights_only=True)); z.append(predict(m, d, idx))
    z = np.mean(z, 0) / l["temperature"]; n = np.load(base / "familiar.npz"); mean = torch.stack([x.float().mean(0) for x in d.x]).cpu().numpy()
    odd = (((mean - n["mu"]) @ n["vt"].T / n["scale"]) ** 2).sum(1) > n["limit"]
    rng, res, who = np.random.default_rng(0), {}, np.unique(d.group)
    where = {g: np.flatnonzero(d.group == g) for g in who}
    for name, keep in [("all", idx), *[(str(h), np.flatnonzero(d.ds == h)) for h in sorted(set(d.ds))]]:
        s = scores(z[keep], d, keep); inside, boot = set(keep), []
        for _ in range(1000):                                     # patients are drawn, not slides
            i = np.concatenate([where[g] for g in rng.choice(who, len(who))]); i = i[np.isin(i, keep)]
            if len(i) and len(np.unique(d.y[i])) > 1: boot.append(main_score(scores(z[i], d, i)))
        s["range_95"] = [round(float(x), 3) for x in np.nanpercentile(boot, [2.5, 97.5])] if boot else None
        s["slides"] = len(keep); s["counts"] = np.bincount(d.y[keep], minlength=2 if d.surv else len(d.classes)).tolist(); s["unfamiliar"] = float(odd[keep].mean())
        if not d.surv: s["table_truth_by_answer"] = confusion_matrix(d.y[keep], z[keep].argmax(1), labels=range(len(d.classes))).tolist()
        res[name] = s
    few = min(np.bincount(d.y, minlength=2 if d.surv else len(d.classes))) < 100
    (base / "test.json").write_text(json.dumps(dict(task=a.task, answers=d.classes, pick=l["pick"], draft_only=bool(few), results=res), indent=1))
    with open(base / "test_predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); p = z if d.surv else torch.softmax(torch.from_numpy(z), 1).numpy(); w.writerow(["dataset", "slide_id", "patient_id", "truth", "time", *d.classes, "unfamiliar"])
        for i, x in enumerate(d.rows): w.writerow([x["dataset"], x["slide_id"], x["patient_id"], d.y[i] if d.surv else d.classes[d.y[i]], d.time[i] if d.surv else "", *[round(float(q), 4) for q in p[i]], bool(odd[i])])
    print(json.dumps(res, indent=1)); print("Draft only: under 100 test patients in one group." if few else "")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("do", choices=["fit", "lock", "test"]); p.add_argument("--task", required=True); p.add_argument("--features", default="features/h-optimus-0"); p.add_argument("--out", required=True, help="the run folder")
    p.add_argument("--pools", nargs="+", default=list(POOLS), choices=POOLS); p.add_argument("--epochs", type=int, default=100); p.add_argument("--batch", type=int, default=32); p.add_argument("--center", action="store_true", help="subtract each hospital's average")
    p.add_argument("--first", type=int, default=0, help="use only this many tiles of each slide, a random choice"); p.add_argument("--most", type=int, default=0, help="at most this many tiles of each slide in one step, new ones every time"); p.add_argument("--patients", type=int, help="fit only: train on about this many patients"); p.add_argument("--draw", type=int, default=0, help="with --patients: another random choice of them")
    a = p.parse_args(); dict(fit=fit, lock=lock, test=test)[a.do](a)
