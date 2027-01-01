"""Guards against overfitting, shared by every training script.

TCGA puts each cancer type in its own project, and every hospital stains and scans in its own way, so a model can learn the hospital and not the disease.
So for TCGA, whole hospitals are kept apart: between training and validation (src/tcga_hospitals.csv) and between the five folds. Training also shows each
hospital equally often for every answer, as far as the data allows, and changes the colours as another lab would.
"""
import csv, functools, re
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from sklearn.metrics import roc_auc_score


@functools.lru_cache(None)
def hospitals():
    """code in a TCGA patient's name -> (number of the hospital, training or validation). One hospital can have several codes, one for each project."""
    return {r["code"]: (r["hospital"], r["split"]) for r in csv.DictReader(open(Path(__file__).with_name("tcga_hospitals.csv"), encoding="utf-8"))}


is_tcga = lambda dataset: dataset.startswith("tcga")


def tcga(patient):
    code = patient.split("-")[1]
    if code not in hospitals(): raise SystemExit(f"TCGA hospital code {code} isn't in src/tcga_hospitals.csv")
    return hospitals()[code]


def split(dataset, patient, old):
    """Outside tests stay what they are. Only the choice between training and validation is made by hospital."""
    return tcga(patient)[1] if is_tcga(dataset) and old != "test" and patient[5:7] in hospitals() else old      # cancers we don't train on, such as liver, aren't in the list


def site(dataset, slide, patient):
    if is_tcga(dataset): return f"TCGA hospital {tcga(patient)[0]}"
    m = re.fullmatch(r"(tumor|normal)_(\d+)", slide)
    if m: return "Radboud" if int(m[2]) <= (70 if m[1] == "tumor" else 100) else "Utrecht"      # CAMELYON16 numbers its two hospitals in this order
    return dataset


def unit(dataset, slide, patient):
    """What must never be on both sides: the hospital for TCGA, otherwise the patient."""
    return site(dataset, slide, patient) if is_tcga(dataset) else f"{dataset} {patient}"


def folds(y, units, seed, n=5):
    """Five folds that keep units whole. Hospitals differ a lot in size, so the biggest are placed first, each in the fold that needs it most, and the most
    even of 60 draws is taken. Always the same for the same input."""
    y, units = np.asarray(y), np.asarray(units); best = None; names, at = np.unique(units, return_inverse=True); k = int(y.max()) + 1; have = np.zeros((len(names), k)); np.add.at(have, (at, y), 1)
    share = np.maximum(have.sum(0) / n, 1e-9); part = have / share; rng = np.random.default_rng(1000 + seed)
    for _ in range(60):
        full, where = np.zeros((n, k)), np.zeros(len(names), int)
        for u in np.argsort(-part.max(1) * rng.uniform(.6, 1.4, len(names))):
            cost = ((full + part[u]) ** 2).sum(1) - (full ** 2).sum(1); f = int(np.argmin(cost + rng.uniform(0, 1e-6, n))); where[u] = f; full[f] += part[u]
        off = float(np.abs(full - 1).max()) + 100 * int((full == 0).sum())      # an answer missing from a fold: only if it can't be helped
        if all((np.delete(full, f, 0).sum(0) > 0).all() for f in range(n)) and (best is None or off < best[0]): best = off, where[at]
    if best is None: raise SystemExit("An answer comes from too few hospitals to keep them apart in five folds.")
    return [(np.flatnonzero(best[1] != f), np.flatnonzero(best[1] == f)) for f in range(n)]


def chances(y, sites):
    """How often to show each slide: every answer equally often, and inside each answer the hospitals in the same mix, so the hospital says as little as
    possible about the answer. No slide is shown more than five times as often as the average of its answer."""
    y, sites = np.asarray(y), np.asarray(sites); w = np.zeros(len(y))
    for c in np.unique(y):
        i = np.flatnonzero(y == c)
        v = np.array([(sites == h).sum() / (sites[i] == h).sum() for h in sites[i]]); v = np.minimum(v / v.mean(), 5); w[i] = v / v.sum()
    return w / w.sum()


def within(y, p, sites):
    """AUC from pairs of slides of the same hospital only, so knowing the hospital doesn't help. p: one column for each answer. None under 30 pairs."""
    y, p, sites = np.asarray(y), np.asarray(p), np.asarray(sites); out = []
    for c in (range(p.shape[1]) if p.shape[1] > 2 else [1]):
        good = pairs = 0.
        for h in np.unique(sites):
            a, b = p[(sites == h) & (y == c), c], p[(sites == h) & (y != c), c]
            if len(a) and len(b): good += roc_auc_score([1] * len(a) + [0] * len(b), np.r_[a, b]) * len(a) * len(b); pairs += len(a) * len(b)
        if pairs >= 30: out.append(good / pairs)
    return round(float(np.mean(out)), 4) if out else None


HED = torch.tensor([[.65, .70, .29], [.07, .99, .11], [.27, .57, .78]])


@torch.autocast("cuda", enabled=False)
def recolour(x, amount=1.):
    """x: pictures, 3, height, width, from 0 to 1. Another lab's look: more or less of each dye, brightness, tint, and sometimes a little blur."""
    n, d = len(x), x.device; r = lambda s: 1 + (torch.rand(n, 3, 1, 1, device=d) - .5) * 2 * s * amount
    m = HED.to(d); m = m / m.norm(dim=1, keepdim=True); od = -torch.log(x.float().clamp(1 / 255, 1)); dye = torch.einsum("nchw,cd->ndhw", od, torch.linalg.inv(m))
    x = torch.exp(-torch.einsum("ndhw,dc->nchw", dye * r(.25) + (r(.03) - 1), m)).clamp(0, 1); x = (x * r(.1) + (r(.05) - 1)).clamp(0, 1)
    k = torch.rand(n, device=d) < .2 * amount
    return torch.where(k[:, None, None, None], F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, 1), x)


def finite(loss):
    if not torch.isfinite(loss): raise SystemExit("The loss is not a number any more. Stopping this run.")
    return loss


def warnings(train, held, inside=None, overall=None):
    """Plain words for result.json and the table. train and held are scores of the same kind."""
    w = []
    if train is not None and held is not None and train - held > .15: w.append(f"much better on patients it learned from ({train:.2f}) than on new ones ({held:.2f})")
    if inside is not None and overall is not None and overall - inside > .1: w.append(f"weaker inside one hospital ({inside:.2f}) than overall ({overall:.2f}), so part of the score is the hospital")
    return w
