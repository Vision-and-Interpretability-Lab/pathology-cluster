"""Kidney grade study on SORCE: one idea a run, all on the same patients, so the runs can be compared patient by patient. Order and reasons were written down before the first result.

    python src/grade.py --task kidney_grade --arm today --out runs/grade-a0-today

Each of the five held-out parts is exactly the one of tune.py. The training patients of a part are divided in five again (the inner parts). Each of the five
small models learns on four inner parts and stops early on a fifth of those four, never on the inner part it answers for; their average answers for the
held-out patients. So nothing, not even when to stop, is chosen on patients whose answers are scored, at either level.
Each run writes scores.npz, with the slide, patient and part of every row, so it is joined by name, never by position:
    held   the held-out answer of every training patient          val    the validation patients, averaged over the five parts
    inner  for each part, the answer of each of its training patients from the inner model that never saw it. A6 picks its base arm on these only
    why    why a slide was left out ('' if it was not). Left out means: no numbers, no tiles, fewer than LEAST tumour tiles (tumour arms), no nuclei (A6)
A5 also keeps cum and val_cum (P(grade > 1), P(> 2), P(> 3)) and classes (P(grade 1) to P(4)); held is the log-odds of P(grade >= 3), g4 that of P(grade 4).
"""
import argparse, collections, copy, csv, functools, hashlib, json, resource, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from safetensors.torch import load_file
from fair import chances, finite, folds, site, unit
from keep import Run, answers, put, stage
from train_heads import DEV, Head, safe

SUFFIX = {"z050": "", "z050p": "", "z025": ".z025", "z025p": ".z025", "z100": ".z100", "z200": ".z200"}      # full.py's file names: the 0.5 tiles plain, the zoom sets with the zoom
SETS = {"full-kidney-grade": ("full-kidney-grade",), "full-kidney-grade-zooms": ("full-kidney-grade-zooms", "full-kidney-grade-z025", "full-kidney-grade-z100", "full-kidney-grade-z200")}      # full.py's two sets, and the lists each writes (the zooms set: one per zoom, then its own, last)
numbers = lambda z, ds, slide: Path("features/h-optimus-0" if z == "today" else "features-full/h-optimus-0") / ds / f"{safe(slide)}{SUFFIX.get(z, '')}.safetensors"
tiles_file = lambda z, ds, slide: Path("full") / ds / f"{safe(slide)}{SUFFIX[z]}.jpgs"      # full.Tiles reads it; its .npz beside it has xy and step
ARMS = {                                                          # which tiles (zoom, how many at most), only tumour?, how
    "today": ([("today", 270)], False, "head"), "nall": ([("z050", None)], False, "head"),      # tile counts at 0.5 are mrudduni's full-heads runs; nall is A5's binary twin
    "z025": ([("z025p", 2000)], False, "head"), "z050": ([("z050p", 2000)], False, "head"), "z100": ([("z100", None)], False, "head"), "z200": ([("z200", None)], False, "head"), "both": ([("z050p", 2000), ("z100", None)], False, "head"),
    "tumour050": ([("z050", None)], True, "head"), "tumour100": ([("z100", None)], True, "head"), "worst": ([("z050", None)], True, "worst"), "order": ([("z050", None)], False, "order"),
    "nucleoli": (None, None, "nucleoli"), "plus": (None, None, "plus")}
CHOICE = {n: f"runs/grade-{n}" for n in ("a0-today", "a2-025", "a2-050", "a2-100", "a2-200", "a2-both", "a3-tumour-050", "a3-tumour-100", "a4-worst", "a5-order")}      # the arms that `plus` may build on, in this order for ties
TOP = (.5, .75, .9, .95, .99)                                    # worst areas: the mean of the tiles above this share
TODAY = "today's tiles"                                          # the release mark of arms that read only features/h-optimus-0 (A0)
CUT, LEAST = .5, 20                                              # a tumour tile scores above CUT; a slide with fewer than LEAST of them is left out of the tumour arms, never filled up
CAP = 65536                                                      # tiles in one pass through a head: 65,536 x 1,536 numbers are 0.4 GiB as float32


class Study:
    """Patients, answers and the division into parts. i counts the rows of the task table, like in tune.py."""
    def __init__(self, task="kidney_grade", data="data/pathology-slide-tiles"):
        self.rows = [r for r in csv.DictReader(open(f"tasks/{task}.csv", encoding="utf-8")) if r["split"] in ("train", "validation")]; names = sorted({r["label"] for r in self.rows}); who = [(r["dataset"], r["slide_id"], r["patient_id"]) for r in self.rows]
        if names != ["high", "low"]: raise SystemExit(f"{task} has other answers than low and high")
        self.y = np.array([names.index(r["label"]) for r in self.rows]); self.high = self.y == 0; self.unit, self.site = np.array([unit(*q) for q in who]), np.array([site(*q) for q in who])
        self.dataset, self.slide, self.patient = (np.array([q[k] for q in who]) for k in range(3))
        part = np.array([r["split"] for r in self.rows]); self.T, self.V = np.flatnonzero(part == "train"), np.flatnonzero(part == "validation")
        if set(self.unit[self.T]) & set(self.unit[self.V]): raise SystemExit("A patient or a TCGA hospital is in both training and validation. Fix the split first.")
        g = {(r["dataset"], r["patient_id"]): r["isup"] for r in csv.DictReader(open(Path(data) / "labels" / "labels_kidney.csv", encoding="utf-8"))}; self.grade = np.array([int(g[r["dataset"], r["patient_id"]]) for r in self.rows])
        if not np.array_equal(self.grade >= 3, self.high): raise SystemExit("The four grades and low or high don't fit together.")
        self.outer = [(self.T[a], self.T[b]) for a, b in folds(self.y[self.T], self.unit[self.T], 0)]; self.part = np.full(len(self.rows), -1)
        for f, (_, b) in enumerate(self.outer): self.part[b] = f

    def inner(self, f): tr = self.outer[f][0]; return [(tr[a], tr[b]) for a, b in folds(self.y[tr], self.unit[tr], 10 + f)]


def auc(s, pos, neg, group=None, w=None):
    """Chance that a slide of pos scores above one of neg, over pairs of the same group: answers of different models are never compared. w: how often each slide counts."""
    p, n = np.flatnonzero(pos & ~np.isnan(s)), np.flatnonzero(neg & ~np.isnan(s)); k = (s[p][:, None] > s[n]) + .5 * (s[p][:, None] == s[n])
    if group is None: group = np.zeros(len(s))
    m = (group[p][:, None] == group[n]).astype(float)
    if w is not None: m = m * w[p][:, None] * w[n]
    return float((k * m).sum() / m.sum()) if m.sum() else float("nan")


def both(st, idx, what):
    if len(set(st.high[idx])) < 2: raise SystemExit(f"{what}: {len(idx)} slides and only one answer among them after the exclusions. Stopping rather than scoring that.")


def tumour(slide, zoom, xy=None):
    """Tumour tiles of a slide as places in its tile file, rising: a finite score (for coarse zooms: enough of the place scored, see grade_tumour.COVER) above
    CUT and at most 1. Only those count against LEAST. Every tile of full.py is clean already (it keeps clean tiles only).
    Gives (places, None), or (None, reason) if the zoom has no score or fewer than LEAST such tiles. xy: the tile corners of the numbers, checked against the scores."""
    q = np.load(f"features/grade-tumour/{safe(slide)}.npz")
    if "release" in q.files and str(q["release"]) != release(): raise SystemExit(f"{slide}: the tumour scores were made from another release ({q['release']}, now {release()}). Run grade-tumour again.")
    if zoom not in q.files: return None, f"no tumour score at {zoom}"
    if xy is not None and not np.array_equal(q[f"{zoom}_xy"], xy): raise SystemExit(f"{slide} {zoom}: the tumour scores belong to other tiles or another order than the numbers. Run grade-tumour again.")
    p = q[zoom]; i = np.flatnonzero(np.isfinite(p) & (p > CUT) & (p <= 1))
    return (i, None) if len(i) >= LEAST else (None, f"{len(i)} tumour tiles at {zoom}, fewer than {LEAST}")


def pair(ds, slide):
    """The 0.25 tiles and the 0.5 tiles at the same places, in the 0.25 file's (random) order: (places in the z025 file, places in the z050 file).
    full.py puts a 0.25 tile in the middle of a 0.5 tissue tile, its corner a quarter of the 0.5 step further. A place missing at 0.5 (not clean there, or past
    the 12,000) is left out."""
    a, b = (np.load(tiles_file(z, ds, slide).with_suffix(".npz")) for z in ("z025", "z050")); at = {(x, y): j for j, (x, y) in enumerate(b["xy"].tolist())}; k = int(b["step"]) // 4
    got = [(i, at.get((x - k, y - k))) for i, (x, y) in enumerate(a["xy"].tolist())]; got = [q for q in got if q[1] is not None]
    return np.array([i for i, _ in got], int), np.array([j for _, j in got], int)


@functools.lru_cache(None)
def release():
    """One fingerprint of the tiles every grade arm but A0 reads: both of full.py's sets must be whole (their own prepared/<set>/index.csv, written last), and
    each list is hashed with the .npz of every slide it names (the tiles' byte offsets and corners: a slide cut again, even to the same number of tiles, changes
    it; `full.py trim` doesn't touch it). So a set arriving later can't change the release of a finished arm, and arms can't start before both are here."""
    out = []
    for n, lists in SETS.items():
        if not (Path("prepared") / n / "index.csv").exists(): raise SystemExit(f"{n} is not whole yet (no prepared/{n}/index.csv). Every grade arm but A0 needs both {' and '.join(SETS)}.")
        h = hashlib.sha256()
        for q in (Path("prepared") / m / "index.csv" for m in lists):
            if not q.exists(): h.update(f"no {q}".encode()); continue
            h.update(q.read_bytes())
            for r in csv.DictReader(open(q, encoding="utf-8")): f = Path("full") / r["dataset"] / f"{r['slide']}.npz"; h.update(f.read_bytes() if f.exists() else f"no {f}".encode())
        out.append(f"{n} {h.hexdigest()[:12]}")
    return "; ".join(out)


def cohort(st, why):
    """Fingerprint of the ordered rows (dataset, slide, patient, part, grade) and of which are left out and why."""
    return hashlib.sha256("".join(f"{a}|{b}|{c}|{d}|{g}|{why.get(i, '')}\n" for i, (a, b, c, d, g) in enumerate(zip(st.dataset, st.slide, st.patient, st.part, st.grade))).encode()).hexdigest()[:16]


def memory():
    """Most memory used so far by this process, and most on the card since the last reset."""
    return dict(rss_gib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**30 if sys.platform == "darwin" else 2**20), 2), gpu_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else 0.)


class Bags:
    """The numbers of every slide's tiles (features-full, from full.py's tiles; A0 reads today's 270), in the computer's memory; groups of slides go to the card
    one at a time (chunks). Two zooms together get a mark that says which is which. A slide is left out, with its reason in why, if a zoom has no numbers, no
    tile, or (only tumour) fewer than LEAST tumour tiles. At 0.5 "all" means all the tiles full.py kept: up to 12,000 random clean tiles."""
    def __init__(self, st, parts, only_tumour):
        self.x, self.why, lost = [None] * len(st.rows), {}, []; stage(f"reading the numbers of {len(st.rows)} slides")
        for i, r in enumerate(st.rows):
            out, why = [], None
            for k, (z, most) in enumerate(parts):
                q = numbers(z, r["dataset"], r["slide_id"])
                if not q.exists(): why = f"no numbers at {z}"; lost.append(i); break
                t = load_file(q); x = t["features"]; keep = np.arange(len(x))
                if z != "today" and not np.array_equal(t["coords"].numpy(), np.load(tiles_file(z, r["dataset"], r["slide_id"]).with_suffix(".npz"))["xy"]): raise SystemExit(f"{q}: the numbers are not those of the tiles in full/ now. Read them again.")
                if z in ("z025p", "z050p"):                        # A2: the 0.25 and the 0.5 tiles at the same places, in the same order
                    if not all(tiles_file(v, r["dataset"], r["slide_id"]).with_suffix(".npz").exists() for v in ("z025", "z050")): why = "no tile list at 0.25 or 0.5"; lost.append(i); break
                    keep = pair(r["dataset"], r["slide_id"])[0 if z == "z025p" else 1]
                if only_tumour:
                    keep, why = tumour(r["slide_id"], z, t["coords"].numpy())
                    if keep is None: break
                if not len(keep): why = f"no tiles at {z}"; break
                x = x[torch.from_numpy(keep[:most])]; out.append(torch.cat([x, F.one_hot(torch.full((len(x),), k), len(parts)).to(x.dtype)], 1) if len(parts) > 1 else x)
            if why: self.why[i] = why
            else: self.x[i] = torch.cat(out)
        if len(lost) > .03 * len(st.rows): raise SystemExit(f"{len(lost)} slides have no saved numbers")
        n = [len(x) for x in self.x if x is not None]; print("slides", len(n), "left out", len(self.why), dict(collections.Counter(w.split(" at ")[0] if "tumour tiles" not in w else "too few tumour tiles" for w in self.why.values())), "tiles a slide: median", int(np.median(n)), "least", min(n), "most", max(n), flush=True)

    def have(self, idx): return np.array([i for i in idx if self.x[i] is not None], int)


def chunks(d, idx, k=None, rng=None):
    """The slides idx in groups of similar length, at most CAP tiles each with padding, each group on the card in turn: (positions in idx, tiles, mask).
    k: at most k random tiles of each slide, drawn in the order of idx as train_heads.Data.batch does."""
    xs = []
    for i in idx:
        x = d.x[i]
        if k and len(x) > k: x = x[torch.from_numpy(rng.choice(len(x), k, replace=False))]
        xs.append(x)

    def out(g):
        b, mk = torch.zeros(len(g), len(xs[g[-1]]), xs[g[0]].shape[1]), torch.zeros(len(g), len(xs[g[-1]]), dtype=torch.bool)
        for r, j in enumerate(g): b[r, :len(xs[j])] = xs[j].float(); mk[r, :len(xs[j])] = True
        return np.array(g), b.to(DEV), mk.to(DEV)
    g = []
    for j in np.argsort([len(x) for x in xs], kind="stable"):
        if g and (len(g) + 1) * len(xs[j]) > CAP: yield out(g); g = []
        g.append(j)
    if g: yield out(g)


@torch.inference_mode()
def predict(m, d, idx):
    m.eval(); out = None
    for j, xb, mb in chunks(d, idx):
        o = m(xb, mb).float().cpu().numpy(); out = np.zeros((len(idx), o.shape[1]), np.float32) if out is None else out; out[j] = o
    return out


class Ordered(nn.Module):
    """A5: the attention head gives one score, three rising cutpoints turn it into the log-odds of grade > 1, > 2, > 3, so the four grade chances are never negative."""
    def __init__(self, dim): super().__init__(); self.head = Head("attention", 1, dim); self.first = nn.Parameter(torch.tensor(-1.)); self.gaps = nn.Parameter(torch.zeros(2))
    def forward(self, x, mask): return self.head(x, mask) - torch.cat([self.first[None], self.first + F.softplus(self.gaps).cumsum(0)])


def ordinal(o, grade):
    """Minus the log chance of the true grade, from the three log-odds."""
    c = torch.sigmoid(o); p = torch.cat([1 - c[:, :1], c[:, :-1] - c[:, 1:], c[:, -1:]], 1); return -torch.log(p.gather(1, grade[:, None] - 1).clamp(min=1e-7)).mean()


def head(d, st, tr, va, order, seed, epochs=100, size=32):
    """The attention head of train_heads.py, trained the same way, stopping early on va. order: grades 1 to 4 in order (Ordered) instead of low or high.
    A step's 32 slides go to the card in groups of at most CAP tiles; the losses add up to the loss of the whole step."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed); dim = d.x[tr[0]].shape[1]; m = (Ordered(dim) if order else Head("attention", 2, dim)).to(DEV); opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-2)
    k = max(8, int(np.median([len(d.x[i]) for i in tr])) // 2); w = chances(st.y[tr], st.site[tr]); best, state, wait = -1, None, 0
    for _ in range(epochs):
        m.train()
        for _ in range(max(40, len(tr) // size)):
            i = rng.choice(tr, size, p=w, replace=True); opt.zero_grad()
            for j, xb, mb in chunks(d, i, k, rng):
                o = m(xb, mb); loss = ordinal(o, torch.tensor(st.grade[i[j]], device=DEV)) if order else F.cross_entropy(o, torch.tensor(st.y[i[j]], device=DEV), label_smoothing=.05)
                finite(loss * len(j) / size).backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step()
        s = auc(score(predict(m, d, va), order), st.high[va], ~st.high[va])
        if s > best: best, wait, state = s, 0, {q: v.detach().clone() for q, v in m.state_dict().items()}
        else:
            wait += 1
            if wait >= 10: break
    m.load_state_dict(state); return m


def score(z, order): return z[:, 1] if order else z[:, 0] - z[:, 1]      # classes are high, low. order: the log-odds of grade > 2
logit = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / np.clip(1 - p, 1e-7, 1))


def scorer(d, st, tr, seed, steps=1000, n=4096):
    """A straight line that tells tiles of grade 1 and 2 from tiles of grade 4; grade 3 isn't used. Every slide counts the same, and both answers.
    The tiles of each step are drawn from the computer's memory; the training tiles are never all on the card at once."""
    tr = tr[st.grade[tr] != 3]; four = st.grade[tr] == 4; both(st, tr, "A4 clear cases"); p = 1 / np.bincount(four, minlength=2)[four.astype(int)]; p /= p.sum(); size = np.array([len(d.x[i]) for i in tr]); rng = np.random.default_rng(seed); torch.manual_seed(seed)

    def draw(k):
        s = np.sort(rng.choice(len(tr), k, p=p)); t = (rng.random(k) * size[s]).astype(np.int64); u, a = np.unique(s, return_index=True)
        return torch.cat([d.x[tr[q]][torch.from_numpy(t[i:j])] for q, i, j in zip(u, a, np.r_[a[1:], k])]).to(DEV).float(), torch.from_numpy(four[s].astype(np.float32)).to(DEV)
    some, _ = draw(20000); mean, std = some.mean(0), some.std(0).clamp(min=1e-3); m = nn.Linear(some.shape[1], 1).to(DEV); nn.init.zeros_(m.weight); nn.init.zeros_(m.bias); opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-2)      # from zero, as a logistic regression: no random start to wash out
    for _ in range(steps): x, y = draw(n); loss = F.binary_cross_entropy_with_logits(m((x - mean) / std)[:, 0], y); opt.zero_grad(); finite(loss).backward(); opt.step()
    return m, mean, std


@torch.inference_mode()
def tops(line, d, idx, shares=TOP):
    """For each slide of idx: the mean of its tile scores above each share."""
    m, mean, std = line; out = []
    for i in idx: z = torch.cat([m((x.to(DEV).float() - mean) / std)[:, 0] for x in d.x[i].split(CAP)]).sort().values; out.append([float(z[min(len(z) - 1, int(q * len(z))):].mean()) for q in shares])
    return np.array(out, np.float32).reshape(-1, len(shares))


def refit(d, st, tr, line, share, seed, steps=300, size=32, most=512):
    """A4's final tile scorer: starts from the clear-case line and learns from every training grade, grade 3 included. A slide's score is the mean of its tile scores
    above share (of at most `most` random tiles in a step), and the loss asks it to be high for grade 3 and 4. Slides are shown as in the heads (fair.chances),
    for a fixed number of steps, so nothing is chosen on held-out patients."""
    m, mean, std = line; m = copy.deepcopy(m); rng = np.random.default_rng(seed); torch.manual_seed(seed); w = chances(st.y[tr], st.site[tr]); opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=1e-2)
    for _ in range(steps):
        i = rng.choice(tr, size, p=w); s = []
        for q in i:
            x = d.x[q]; x = x[torch.from_numpy(rng.choice(len(x), most, replace=False))] if len(x) > most else x; z = m((x.to(DEV).float() - mean) / std)[:, 0].sort().values; s.append(z[min(len(z) - 1, int(share * len(z))):].mean())
        loss = F.binary_cross_entropy_with_logits(torch.stack(s), torch.tensor(st.high[i] * .95 + .025, dtype=torch.float32, device=DEV)); opt.zero_grad(); finite(loss).backward(); opt.step()
    return m, mean, std


def worst_fit(d, st, tr, splits, seed):
    """A4 inside the patients tr alone. The share is picked on splits (parts of tr) with clear-case lines; then a line is fitted on all of tr and refitted with every
    grade at that share. Gives the index of the share, and idx -> slide scores."""
    z, g = np.full((len(st.rows), len(TOP)), np.nan), np.full(len(st.rows), -1)
    for j, (a, b) in enumerate(splits): z[b] = tops(scorer(d, st, a, seed + j), d, b); g[b] = j
    got = [auc(z[tr, q], st.high[tr], ~st.high[tr], g[tr]) for q in range(len(TOP))]; ok = [q for q in range(len(TOP)) if np.isfinite(got[q])]
    if not ok: raise SystemExit("A4: no share gives a score inside the training patients")
    k = max(ok, key=lambda q: (got[q], -q)); m = refit(d, st, tr, scorer(d, st, tr, seed + 9), TOP[k], seed + 9)      # ties: the smaller share
    return k, lambda idx: tops(m, d, idx, (TOP[k],))[:, 0]


def line(x, y):
    """Logistic regression on a few columns."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)).fit(x, y).decision_function


def nuclei(st):
    """A6's numbers for each slide from runs/grade-nuclei/slides.csv. A slide without them is NaN, with its reason."""
    t = {r["slide"]: r for r in csv.DictReader(open("runs/grade-nuclei/slides.csv", encoding="utf-8"))}; names = [k for k in next(iter(t.values()), {}) if k not in ("slide", "reason")]
    if not names: raise SystemExit("runs/grade-nuclei/slides.csv has no slides or no columns")
    x, why = np.full((len(st.rows), len(names)), np.nan), {}
    for i, r in enumerate(st.rows):
        q = t.get(r["slide_id"])
        if q is None: why[i] = "not in the nuclei table"
        elif q.get("reason"): why[i] = q["reason"]
        else: x[i] = [float(q[k]) for k in names]
    return x, why


def align(s, st):
    """The arrays of one run's scores.npz in the order of st's rows, found by dataset and slide, after checking patient and part. NaN ('' for text) for rows
    the run doesn't have. Gives (arrays, None) or (None, why they can't be used)."""
    if "slide" not in s: return None, "made by an older grade.py, without slide names"
    N = len(s["slide"]); at = {(a, b): i for i, (a, b) in enumerate(zip(s["dataset"], s["slide"]))}; j = np.array([at.get((r["dataset"], r["slide_id"]), -1) for r in st.rows]); ok = j >= 0
    if (s["patient"][j[ok]] != st.patient[ok]).any(): return None, "another patient for the same slide"
    if (s["fold"][j[ok]] != st.part[ok]).any(): return None, "another division into parts"
    out = {}
    for k, v in s.items():
        ax = 2 if k == "each" else 1 if k in ("inner", "val_each", "ref_val_each") else 0      # each is (part, inner model, slide); inner and val_each (part, slide); the others (slide, ...)
        if v.ndim <= ax or v.shape[ax] != N: out[k] = v; continue
        t = np.take(v, np.where(ok, j, 0), axis=ax); miss = [slice(None)] * v.ndim; miss[ax] = ~ok
        t = t.astype(float) if v.dtype.kind in "fiub" else t
        t[tuple(miss)] = np.nan if t.dtype.kind == "f" else ""
        out[k] = t
    return out, None


def scores(path, st):
    q = dict(np.load(f"{path}/scores.npz")); s, why = align(q, st)
    if s is None: raise SystemExit(f"{path}: {why}. Run it again.")
    return s


def main():
    p = argparse.ArgumentParser(); p.add_argument("--task", default="kidney_grade"); p.add_argument("--arm", required=True, choices=ARMS); p.add_argument("--out", required=True); p.add_argument("--epochs", type=int, default=100); a = p.parse_args()
    st = Study(a.task); parts, only, how = ARMS[a.arm]; run = Run(a.out); order = how == "order"; n = len(st.rows); nan = lambda *s: np.full(s, np.nan); held, val, inner, base_held, base_val, notes = nan(n), nan(5, n), nan(5, n), nan(n), nan(5, n), []
    cum, val_cum, each = nan(n, 3), nan(5, n, 3), nan(5, 5, n)      # each: every inner model's own answers for the held-out and validation rows, for A6 plus
    if how in ("nucleoli", "plus"): x, why = nuclei(st); ok = np.isfinite(x).all(1); have = lambda idx: idx[ok[idx]]
    else: d = Bags(st, parts, only); have, why = d.have, d.why
    V = have(st.V); both(st, V, "validation"); run.lines(keep=0); left = {"validation": int(len(st.V) - len(V))}
    tag = TODAY if parts and all(z == "today" for z, _ in parts) else release(); sig = cohort(st, why)      # A0 reads today's tiles only: no grade release
    for f, (tr, te) in enumerate(st.outer):
        t0, kept = time.time(), run.d / f"part{f}.npz"; tr, te = have(tr), have(te); note = ""; left[f"part {f + 1}"] = int(len(st.outer[f][1]) - len(te)); both(st, tr, f"part {f + 1} training"); both(st, te, f"part {f + 1} held-out")
        torch.cuda.is_available() and torch.cuda.reset_peak_memory_stats()
        fresh = kept.exists() and (lambda q: "cohort" in q.files and str(q["cohort"]) == sig and str(q["release"]) == tag)(np.load(kept))
        if kept.exists() and not fresh: print("part", f + 1, "was saved from another release or other patients: made again", flush=True)
        if fresh:                                                 # finished before this job began, from the same release and patients
            q = np.load(kept); held[te], val[f], inner[f], base_held[te], base_val[f], cum[te], val_cum[f], note = q["held"][te], q["val"], q["inner"], q["base_held"][te], q["base_val"], q["cum"][te], q["val_cum"], str(q["note"]); each[f] = q["each"]
        elif how in ("head", "order"):
            out = []
            for j, (a1, b1) in enumerate(st.inner(f)):
                a1, b1 = have(a1), have(b1); a2, b2 = (a1[q] for q in folds(st.y[a1], st.unit[a1], 20 + 5 * f + j)[0]); [both(st, q, f"part {f + 1}, inner {j + 1}") for q in (a2, b2, b1)]      # stops on b2, a fifth of a1
                m = head(d, st, a2, b2, order, 100 * f + j, a.epochs); z = predict(m, d, np.r_[b1, te, V]); inner[f, b1] = score(z[:len(b1)], order); each[f, j, np.r_[te, V]] = score(z[len(b1):], order); out.append(z[len(b1):]); run.progress(f, 5 * f + j + 1, 25, 0)
            if order: c = np.mean(1 / (1 + np.exp(-np.array(out))), 0); z = logit(c); cum[te], val_cum[f, V] = c[:len(te)], c[len(te):]      # the five models' chances, averaged
            else: z = np.mean(out, 0)
            held[te], val[f, V] = score(z, order)[:len(te)], score(z, order)[len(te):]
        elif how == "worst":
            k, s = worst_fit(d, st, tr, [(have(a1), have(b1)) for a1, b1 in st.inner(f)], 1000 * f); held[te], val[f, V] = s(te), s(V); note = f"tiles above {TOP[k]:.0%}"
            for j, (a1, b1) in enumerate(st.inner(f)):            # the answers A6 picks on: both steps again, inside a1 alone
                a1, b1 = have(a1), have(b1); _, s1 = worst_fit(d, st, a1, [(a1[q], a1[r]) for q, r in folds(st.y[a1], st.unit[a1], 20 + 5 * f + j)], 1000 * f + 100 * (j + 1)); inner[f, b1] = s1(b1); each[f, j, np.r_[te, V]] = s1(np.r_[te, V]); run.progress(f, 5 * f + j + 1, 25, 0)
        else:
            x1 = x
            if how == "plus":                                     # builds on the arm that was best inside this part's training patients, all arms judged on the same ones
                arms = {q: scores(r, st) for q, r in CHOICE.items()}; common = tr
                for q, r in arms.items():
                    if str(r["release"]) not in (TODAY, release()): raise SystemExit(f"{CHOICE[q]} was made from release {r['release']}, the tiles now are {release()}. Run it again.")
                for s in arms.values(): common = common[np.isfinite(s["inner"][f][common])]
                both(st, common, f"part {f + 1}, patients all arms answer for"); g = inner_part(st, f); got = {q: auc(s["inner"][f][common], st.high[common], ~st.high[common], g[common]) for q, s in arms.items()}
                for q in CHOICE:
                    if np.isfinite(got[q]) and (not note or got[q] > got[note]): note = q      # ties: the earlier arm
                if not note: raise SystemExit(f"part {f + 1}: no arm has a score inside the training patients")
                s = arms[note]
                if "each" not in s: raise SystemExit(f"{CHOICE[note]} has no answers of its single inner models. Run it again with this grade.py.")
                # Stacking on single inner models only: model j's answers are put on the scale of its own answers for its inner part (training patients), the
                # training rows use those inner answers, and each held-out or validation row is answered through each model j in turn, then averaged.
                # So no held-out or validation row, not even unlabelled, shapes any fitted number.
                g, q, t2 = inner_part(st, f), s["inner"][f], np.r_[te, V]; scale = [(np.nanmean(q[g == j]), max(float(np.nanstd(q[g == j])), 1e-9)) for j in range(5)]
                base = nan(n); base[tr] = [(q[i] - scale[g[i]][0]) / scale[g[i]][1] if g[i] >= 0 else np.nan for i in tr]; x1 = np.c_[base, x]
            use = lambda idx: idx[np.isfinite(x1[idx]).all(1)]
            if how == "nucleoli":                                 # plus has no inner answers: they would need yet another level of parts
                for a1, b1 in st.inner(f): a1, b1 = use(a1), use(b1); both(st, a1, f"part {f + 1} inner"); inner[f, b1] = line(x1[a1], st.high[a1])(x1[b1])
            both(st, use(tr), f"part {f + 1}, training patients with every number"); g = line(x1[use(tr)], st.high[use(tr)])
            if how == "plus":                                     # and the same stack without the nuclei, on the same rows: plus minus that is the nuclei's own effect
                g0 = line(x1[use(tr)][:, :1], st.high[use(tr)]); pj, p0 = nan(5, n), nan(5, n)
                for j in range(5): b = (s["each"][f, j] - scale[j][0]) / scale[j][1]; xj = np.c_[b, x]; fine = t2[np.isfinite(xj[t2]).all(1)]; pj[j, fine] = g(xj[fine]); p0[j, fine] = g0(xj[fine][:, :1])
                held[te], val[f, V], base_held[te], base_val[f, V] = whole(pj)[te], whole(pj)[V], whole(p0)[te], whole(p0)[V]
                both(st, te[np.isfinite(held[te])], f"part {f + 1}, held-out patients with every number")
            else: held[use(te)] = g(x1[use(te)]); val[f, use(V)] = g(x1[use(V)])
        put(kept, lambda q: save(q, held=held, val=val[f], inner=inner[f], base_held=base_held, base_val=base_val[f], cum=cum, val_cum=val_cum[f], each=each[f], note=note, release=tag, cohort=sig)); notes.append(note)
        s, seen = auc(held[te], st.high[te], ~st.high[te]), auc(inner[f], st.high, ~st.high, inner_part(st, f)); mem = memory()
        run.log(ep=f, loss=round(1 - s, 4), sec=round(time.time() - t0, 1), score=round(s, 4), inner=round(seen, 4), note=note, left_out=left[f"part {f + 1}"], **mem); print("part", f + 1, "held-out %.3f" % s, "inside training patients %.3f" % seen, note, mem, flush=True)
    extra = dict(ref_held=base_held, ref_val=whole(base_val), ref_val_each=base_val) if how == "plus" else {}      # plus: the same stack without the nuclei
    if order: c = whole(val_cum.transpose(0, 2, 1)).T; extra = dict(cum=cum, val_cum=c, classes=classes(cum), val_classes=classes(c), g4=logit(cum[:, 2]), val_g4=logit(c[:, 2]))
    reasons = dict(collections.Counter(w for w in why.values()))
    finish(run, st, dict(arm=a.arm, picked=dict(collections.Counter(filter(None, notes))), left_out=left, reasons=reasons, memory=memory()), release=np.array(tag), cohort=np.array(sig), held=held, val=whole(val), val_each=val, inner=inner, each=each, why=np.array([why.get(i, "") for i in range(n)]), **extra)


classes = lambda c: np.c_[1 - c[:, 0], c[:, 0] - c[:, 1], c[:, 1] - c[:, 2], c[:, 2]]      # P(grade 1) to P(grade 4) from P(> 1), P(> 2), P(> 3)


def inner_part(st, f):
    """Which of the five models inside part f answered for each slide."""
    g = np.full(len(st.rows), -1)
    for j, (_, b) in enumerate(st.inner(f)): g[b] = j
    return g


def save(path, **k):
    with open(path, "wb") as f: np.savez(f, **k)


mean = lambda v: np.where(np.isnan(v).all(0), np.nan, np.nansum(v, 0) / np.maximum(1, (~np.isnan(v)).sum(0)))
whole = lambda v: np.where(np.isfinite(v).all(0), np.where(np.isfinite(v), v, 0).mean(0), np.nan)      # the mean only where all five parts answered: no partial ensembles


def finish(run, st, about, **s):
    """scores.npz with the slide, patient and part of every row, then the answers and result.json, then the table so far, then DONE."""
    s = dict(s, slide=st.slide, dataset=st.dataset, patient=st.patient, fold=st.part); "release" in s or s.update(release=np.array(release()))
    put(run.d / "scores.npz", lambda f: save(f, **s)); T, V = (np.array([i for i in idx if not np.isnan(s[k][i])], int) for idx, k in ((st.T, "held"), (st.V, "val")))
    answers(run.d / "predictions.csv", ["score for high grade"], [("held-out fold", [st.rows[i] for i in T], s["held"][T][:, None]), ("validation", [st.rows[i] for i in V], s["val"][V][:, None])])
    put(run.d / "result.json", lambda f: f.write_text(json.dumps(dict(about, held_out=auc(s["held"], st.high, ~st.high, st.part), validation=auc(s["val"], st.high, ~st.high), slides=[len(T), len(V)], release=str(s["release"])), indent=1)))
    import grade_compare
    try: grade_compare.main([])
    except (Exception, SystemExit) as e: print("the table was not updated:", type(e).__name__, e, flush=True)      # the last step of the study (grade-compare) makes it again
    run.done()


if __name__ == "__main__": main()
