"""The table of the kidney grade study: runs/grade_study.csv. Made again, as far as it goes, whenever an arm ends, and last by its own run (grade-compare), which
writes DONE only after the table. By hand, any time: python src/grade_compare.py

Everything is per patient: a patient's score is the mean of their slides' scores, and AUCs compare only patients of the same one of the five parts (different
models are never compared). Runs are joined by dataset and slide name, with patient and part checked, never by position.
Per arm: the patients it answers for; its AUC with the range that holds 95% of 2,000 redraws of the patients (hospitals for TCGA); the patients it shares with
the reference (today's tiles, A0), both AUCs on those and the change, with its 95% range and a two-sided p from the same redraws; its AUC on the patients
every finished arm answers for; validation on the patients it shares with A0 (decides nothing).
One contrast is primary, declared before any result (PRIMARY); every other row is exploratory, and only its Holm-adjusted p may call a win. Tuned runs (T1)
count only with all five parts; before that their rows are provisional and stay out of Holm.
"""
import argparse, csv, fcntl, json, os, re, sys
from pathlib import Path
import numpy as np
from grade import TODAY, Study, align, auc, mean, release, whole
from keep import Run

BASE, PRIMARY = "grade-a0-today", "grade-a3-tumour-050"          # PRIMARY: idea 1 of PLAN.md (all tumour tissue), ranked first before any result
HEAD = ["arm", "what", "status", "role", "release", "patients", "slides", "slides left out", "AUC", "low", "high", "compared with", "paired patients", "AUC on paired", "reference AUC on paired",
        "change", "change low", "change high", "p", "Holm p", "verdict", "shared patients", "AUC on shared", "validation paired patients", "validation AUC", "reference validation AUC",
        "grade 2 against 3", "grade 3 against 4", "grade 3 against 4 by", "picked"]
NOTE = (f"# primary contrast, declared before any result: {PRIMARY} against {BASE} on the held-out parts, per patient, paired redraws of patients (hospitals for TCGA). "
        "Every other row is exploratory: a win needs Holm p under 0.05 over those rows. T1 rows count only with 5 of 5 parts; before that they are provisional and outside Holm.")


class Patients:
    """Slide rows to patients. A patient's score is the mean of their slides' finite scores."""
    def __init__(self, st):
        key = np.char.add(np.char.add(st.dataset.astype(str), "|"), st.patient.astype(str)); self.key, self.at = np.unique(key, return_inverse=True); first = np.zeros(len(self.key), int); first[self.at[::-1]] = np.arange(len(key))[::-1]
        self.high, self.grade, self.part, self.unit = st.high[first], st.grade[first], st.part[first], st.unit[first]
        if (self.part[self.at] != st.part).any() or (self.high[self.at] != st.high).any(): raise SystemExit("A patient's slides differ in part or answer")

    def __call__(self, v):
        ok = np.isfinite(v); n = np.bincount(self.at, ok, len(self.key)); return np.where(n > 0, np.bincount(self.at, np.where(ok, v, 0), len(self.key)) / np.maximum(n, 1), np.nan)


def aucs(s, pos, neg, group, W):
    """auc for every row of weights W at once."""
    p, n = np.flatnonzero(pos & np.isfinite(s)), np.flatnonzero(neg & np.isfinite(s))
    if not len(p) or not len(n): return np.full(len(W), np.nan)
    g = (group[p][:, None] == group[n]).astype(float); k = ((s[p][:, None] > s[n]) + .5 * (s[p][:, None] == s[n])) * g
    top, bot = ((W[:, p] @ k) * W[:, n]).sum(1), ((W[:, p] @ g) * W[:, n]).sum(1); return np.where(bot > 0, top / np.maximum(bot, 1e-12), np.nan)


def arms(st):
    """(planned arm names, name -> dict(what, s: arrays of the first run, held, val, parts done, tuned)). One-fold T1 runs of the same arm are put together.
    An arm is not usable if its runs come from different releases, from another release than the tiles now (A0 and A5 read no grade tiles), or if a T1 fold is
    there twice or answers for patients outside its part."""
    runs, out, planned = {}, {}, []
    try: now = release()
    except SystemExit as e: now = f"not whole: {e}"                  # only A0 can be usable then
    for e in json.load(open("experiments.json")):
        d, n = Path(f"runs/{e['name']}"), re.sub(r"-fold\d$", "", e["name"])
        if e["script"] not in ("grade.py", "grade_tune.py"): continue
        planned += [n] * (n not in planned)
        if (d / "scores.npz").exists() and (d / "result.json").exists(): runs.setdefault(n, []).append((e, d))
    for n, got in runs.items():
        parts, why, folds = [], None, []
        for e, d in got:
            s, why = align(dict(np.load(d / "scores.npz", allow_pickle=False)), st)
            if s is None: break
            parts.append(s); r = json.loads((d / "result.json").read_text())
            if e["script"] == "grade_tune.py":
                folds.append(r.get("fold")); have = np.isfinite(s["held"])
                if (st.part[have] != r.get("fold")).any(): why = f"{e['name']} answers for held-out patients outside its part"; break
        tuned = got[0][0]["script"] == "grade_tune.py"; what = got[0][0]["about"].split(", fold")[0]; rel = sorted({str(s.get("release", "")) for s in parts})
        if not why and len(folds) != len(set(folds)): why = f"a part is there twice: {sorted(folds)}"
        if not why and not set(folds) <= set(range(5)): why = f"parts other than 0 to 4: {sorted(folds)}"
        if not why and tuned and any(not np.array_equal(p.get("why"), parts[0].get("why")) for p in parts): why = "its parts left out different slides"      # the same patients in every part
        if not why and len(rel) > 1: why = f"its runs come from {len(rel)} releases: {', '.join(rel)}"
        if not why and rel[0] not in (TODAY, now): why = f"made from release {rel[0]}, the tiles now are {now}"
        if why: out[n] = dict(what=what, why=why); continue
        picked = json.loads((got[0][1] / "result.json").read_text()).get("picked", {})
        out[n] = dict(what=what, s=parts[0], held=mean(np.stack([s["held"] for s in parts])), val=whole(np.stack([s["val"] for s in parts])) if not tuned or sorted(folds) == list(range(5)) else np.full(len(st.rows), np.nan), done=len(set(folds)) if tuned else 5, tuned=tuned, picked=" ".join(f"{k} {v}" for k, v in picked.items()),
                      release=str(parts[0].get("release", "")), g4=parts[0].get("g4"))
    return planned, out


def holm(p):
    """Holm-adjusted p for a list (NaN stays NaN)."""
    p = np.asarray(p, float); out = np.full(len(p), np.nan); i = np.flatnonzero(np.isfinite(p)); o = i[np.argsort(p[i], kind="stable")]; run = 0.
    for r, j in enumerate(o): run = max(run, min(1., (len(o) - r) * p[j])); out[j] = run
    return out


def main(argv=None, draws=2000):
    p = argparse.ArgumentParser(); p.add_argument("--out", help="the run folder of grade-compare: DONE is written there after the table"); p.add_argument("--task", default="kidney_grade"); a = p.parse_args(argv)
    lock = open("runs/grade_study.lock", "w"); fcntl.flock(lock, fcntl.LOCK_EX)      # two runs may end together: the second counts both
    st = Study(a.task); P = Patients(st); planned, got = arms(st); T = P.part >= 0; V = ~T; hi = P.high; r3 = lambda v: "" if v is None or not np.isfinite(v) else round(float(v), 3)
    who, at = np.unique(P.unit, return_inverse=True); rng = np.random.default_rng(0); W = np.stack([np.bincount(rng.integers(0, len(who), len(who)), minlength=len(who))[at] for _ in range(draws)]).astype(float)
    for n, g in got.items():
        if "held" in g: g["hp"], g["vp"] = np.where(T, P(g["held"]), np.nan), np.where(V, P(g["val"]), np.nan)
    final = [n for n, g in got.items() if "hp" in g and not (g["tuned"] and g["done"] < 5)]; shared = T.copy()
    for n in final: shared &= np.isfinite(got[n]["hp"])
    base = got.get(BASE, {}); lines = []; usable = [n for n in planned if "hp" in got.get(n, {}) and (not got[n]["tuned"] or got[n]["done"] == 5)]; complete = len(usable) == len(planned)
    releases = sorted({got[n]["release"] for n in got if "hp" in got[n]}); family = f"{len(usable)} of {len(planned)} planned arms finished and usable"

    def contrast(a, b):
        """Paired: AUCs of a and b on the patients both answer for, the change, its 95% range, two-sided p."""
        ok = np.isfinite(a) & np.isfinite(b); x, y = np.where(ok, a, np.nan), np.where(ok, b, np.nan); d = aucs(x, hi, ~hi, P.part, W) - aucs(y, hi, ~hi, P.part, W); d = d[np.isfinite(d)]
        pv = min(1., 2 * min((d <= 0).mean(), (d >= 0).mean())) if len(d) else np.nan
        return [int(ok.sum()), r3(auc(x, hi, ~hi, P.part)), r3(auc(y, hi, ~hi, P.part)), r3(auc(x, hi, ~hi, P.part) - auc(y, hi, ~hi, P.part)), *(map(r3, np.percentile(d, [2.5, 97.5])) if len(d) else ("", "")), r3(pv)], pv

    def row(n, g, ref, refname, role):
        slides = np.isfinite(g["held"][st.T]).sum(); h = g["hp"]; b = aucs(h, hi, ~hi, P.part, W); c, pv = contrast(h, ref["hp"]) if ref and "hp" in ref else (["", "", "", "", "", "", ""], np.nan)
        whole = g["done"] == 5 and (not ref or ref.get("done") == 5)      # validation only between complete ensembles
        vok = (np.isfinite(g["vp"]) & np.isfinite(ref["vp"]) if ref and "vp" in ref else np.isfinite(g["vp"])) & whole; g4 = P(g["g4"]) if g.get("g4") is not None else h
        status = f"{g['done']} of 5 parts" if g["tuned"] else "5 of 5 parts"
        return dict(p=pv, role=role, cells=[n, g["what"], status if g["done"] == 5 else "provisional: " + status, role, g["release"], int(np.isfinite(h).sum()), int(slides), int(len(st.T) - slides), r3(auc(h, hi, ~hi, P.part)), *map(r3, np.nanpercentile(b, [2.5, 97.5])),
                    refname, *c, None, None, int((shared & np.isfinite(h)).sum()), r3(auc(np.where(shared, h, np.nan), hi, ~hi, P.part)), int(vok.sum()), r3(auc(np.where(vok, g["vp"], np.nan), hi, ~hi)), r3(auc(np.where(vok, ref["vp"], np.nan), hi, ~hi)) if ref and "vp" in ref else "",
                    r3(auc(h, P.grade == 3, P.grade == 2, P.part)), r3(auc(g4, P.grade == 4, P.grade == 3, P.part)), "P(grade 4) of the ordered model" if g.get("g4") is not None else "high-grade score", g["picked"]])

    for n, g in got.items():
        if "hp" not in g: lines.append(dict(p=np.nan, role="not usable", cells=[n, g["what"], "not usable: " + g["why"], *[""] * (len(HEAD) - 3)])); continue
        role = "reference" if n == BASE else "provisional" if g["tuned"] and g["done"] < 5 else "primary" if n == PRIMARY else "exploratory"
        lines.append(row(n, g, None if n == BASE else base, "" if n == BASE else BASE, role))
        if "ref_held" in g["s"]:                                  # A6 plus against the same stack without the nuclei (same base, rows and fitting): the nuclei's own effect
            b = dict(g, held=g["s"]["ref_held"], val=g["s"]["ref_val"], hp=np.where(T, P(g["s"]["ref_held"]), np.nan), vp=np.where(V, P(g["s"]["ref_val"]), np.nan), what="the same stack without the nuclei", g4=None)
            lines.append(row(n + ", without the nuclei", b, None, "", "reference")); lines.append(row(n + ", nuclei effect", g, b, n + ", without the nuclei", "exploratory"))
        if n == "grade-a5-order" and "hp" in got.get("grade-a5-binary", {}):      # the four grades in order against low or high, on the same tiles and head
            q = got["grade-a5-binary"]; lines.append(row(n + ", against binary on the same tiles", g, q, "grade-a5-binary", "exploratory"))
        if g["tuned"] and n + "-frozen" in got and "hp" in got[n + "-frozen"]:      # tuning against the same run with the model frozen
            f = got[n + "-frozen"]; lines.append(row(n + ", against frozen", g, f, n + "-frozen", "exploratory" if g["done"] == 5 and f["done"] == 5 else "provisional"))
    ex = [i for i, l in enumerate(lines) if l["role"] == "exploratory"]; adj = holm([lines[i]["p"] for i in ex]); k = HEAD.index("Holm p")
    for i, l in enumerate(lines):
        c = l["cells"]
        if len(c) < len(HEAD) or l["role"] == "not usable": continue
        if not complete: c[k], c[k + 1] = "", f"provisional: {family}"; continue      # no Holm and no win call before the planned family is complete
        lo, up, ch = c[HEAD.index("change low")], c[HEAD.index("change high")], c[HEAD.index("change")]; hp = adj[ex.index(i)] if i in ex else np.nan; c[k] = r3(hp)
        c[k + 1] = ("better" if lo != "" and lo > 0 else "worse" if up != "" and up < 0 else "not shown") if l["role"] == "primary" else ("better (Holm)" if ch > 0 else "worse (Holm)") if np.isfinite(hp) and hp < .05 else "not shown" if l["role"] == "exploratory" else l["role"]
    rows = [l["cells"] for l in lines]
    note = f"{NOTE} Now: {family}{'' if complete else ', so no Holm p and no verdicts yet'}; releases among usable arms: {len(releases)} ({'; '.join(releases)})."
    with open("runs/grade_study.csv.part", "w", newline="") as f: f.write(note + "\n"); csv.writer(f).writerows([HEAD, *rows])
    os.replace("runs/grade_study.csv.part", "runs/grade_study.csv"); print(note); w = csv.writer(sys.stdout); w.writerows([HEAD, *rows]); sys.stdout.flush()
    if a.out: Run(a.out).done()                                   # only after the table is in place


if __name__ == "__main__": main()
