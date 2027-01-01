"""The table for the team's first test: every finished arm on the same validation patients. Never looks at an outside test.
    python compare.py        prints it and writes runs/compare.csv
AUC: 0.5 is a coin flip, 1 is perfect. The five folds of a trained arm are averaged into one answer per patient, like the small heads.
training: patients it learned from. new folds and validation: patients (for TCGA, whole hospitals) it never saw. Much higher on the left than on the right
means overfitting. in hospital: from pairs of patients of the same hospital only, so far below validation means it partly recognises the hospital.
"""
import csv, glob, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f"{ROOT}/src")
from sklearn.metrics import roc_auc_score
from train_heads import c_index
from fair import site, within
p_all = lambda z: np.exp(z - z.max(1, keepdims=True)) / np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True)
EXP, rows = json.load(open(f"{ROOT}/experiments.json")), []
read = lambda p: json.load(open(p))
main = lambda s: s.get("auc", s.get("c_index"))
for g, t in dict.fromkeys((e["group"], e["flags"].split("--task ")[1].split()[0]) for e in EXP if e["script"] == "tune.py"):
    d = [f"{ROOT}/runs/{e['name']}" for e in EXP if e["group"] == g and f"--task {t} " in e["flags"] + " " and os.path.exists(f"{ROOT}/runs/{e['name']}/DONE")]
    if not d: continue
    r = [read(f"{q}/result.json") for q in d]; v = [x for x in csv.DictReader(open(f"{ROOT}/tasks/{t}.csv")) if x["split"] == "validation"]
    z, h, surv = np.mean([np.load(f"{q}/validation_logits.npy") for q in d], 0), np.array([x["dataset"] for x in v]), "event" in v[0]
    y = np.array([int(x["event"]) if surv else r[0]["classes"].index(x["label"]) for x in v]); when = np.array([float(x["time"]) if surv else 0 for x in v])

    def score(k):
        if surv: return round(float(c_index(z[k, 0], when[k], y[k])), 3)
        p = np.exp(z[k] - z[k].max(1, keepdims=True)); p /= p.sum(1, keepdims=True); have = sorted(set(y[k]))
        return None if len(have) < 2 else round(float(roc_auc_score(y[k], p[:, 1]) if p.shape[1] == 2 else np.mean([roc_auc_score(y[k] == c, p[:, c]) for c in have])), 3)
    rows.append([t, g, f"{len(d)} of 5 folds", round(float(np.mean([x["training"] for x in r])), 3), round(float(np.mean([x["inner_fold"] for x in r])), 3), score(h == h), None if surv else within(y, p_all(z), np.array([site(x["dataset"], x["slide_id"], x["patient_id"]) for x in v])), " ".join(f"{q} {score(h == q)}" for q in sorted(set(h)))])
for e in EXP:
    if e["script"] != "train_heads.py": continue
    for f in sorted(glob.glob(f"{ROOT}/runs/{e['name']}/*/result.json")):
        r = read(f); rows.append([r["task"], f"{e['name']}, {r['pool']}", "15 heads", r["training"], r["inner_folds"][0], round(main(r["validation"]), 3), r["within_hospital"], " ".join(f"{k} {main(x):.3f}" for k, x in r["by_hospital"].items())])
for e in EXP:                                                    # outlines: mean Dice. Tumour map: AUC per slide. Small picture sets: balanced accuracy over five folds
    f = f"{ROOT}/runs/{e['name']}/result.json"
    if e["group"] not in ("outline", "small") or not os.path.exists(f"{ROOT}/runs/{e['name']}/DONE"): continue
    r = read(f)
    if "dice" in r: x, more, kind = r["mean_dice"], " ".join(f"{k} {v:.2f}" for k, v in r["dice"].items() if v is not None) + (f" | finds {r['finds']['found']:.2f}, right alarms {r['finds']['right_alarms']:.2f}, F1 {r['finds']['f1']:.2f}" if "finds" in r else ""), "Dice"; t = r["training"]
    elif "scores" in r: q = r["scores"][r["pick"]]; x, more, kind = q["auc"], " ".join(f"{k} {v[0]}" for k, v in q["by_organ"].items()), "AUC"; t = q["training"]
    else: x, more, kind = r["balanced_accuracy"], " ".join(f"{k} {v:.2f}" for k, v in r["auc_each"].items()), "balanced acc."; t = r["training"]
    rows.append([r["set"], e["name"], kind, round(t, 3), "", round(x, 3), "", more])
rows.sort(key=lambda r: (r[0], -(r[5] or 0))); head = ["task", "arm", "models", "training", "new folds", "validation", "in hospital", "by dataset"]
os.makedirs(f"{ROOT}/runs", exist_ok=True)
with open(f"{ROOT}/runs/compare.csv", "w", newline="") as f: csv.writer(f).writerows([head, *rows])
for r in [head, *rows]: print(f"{r[0]:<24}{r[1]:<44}{r[2]:<14}{r[3]!s:<10}{r[4]!s:<11}{r[5]!s:<12}{str('-' if r[6] is None else r[6]):<13}{r[7]}")
if not rows: print("No finished run yet.")
