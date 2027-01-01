"""The table for the team's first test: every finished arm on the same validation patients. Never looks at an outside test.
    python compare.py        prints it and writes runs/compare.csv
AUC: 0.5 is a coin flip, 1 is perfect. The five folds of a trained arm are averaged into one answer per patient, like the small heads.
"""
import csv, glob, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f"{ROOT}/src")
from sklearn.metrics import roc_auc_score
EXP, rows = json.load(open(f"{ROOT}/experiments.json")), []
read = lambda p: json.load(open(p))
main = lambda s: s.get("auc", s.get("c_index"))
for g in ("tuned", "scratch", "tuned-tcga", "scratch-tcga"):
    d = [f"{ROOT}/runs/{e['name']}" for e in EXP if e["group"] == g and os.path.exists(f"{ROOT}/runs/{e['name']}/DONE")]
    if not d: continue
    r = [read(f"{q}/result.json") for q in d]; v = [x for x in csv.DictReader(open(f"{ROOT}/tasks/{r[0]['task']}.csv")) if x["split"] == "validation"]
    z, y, h = np.mean([np.load(f"{q}/validation_logits.npy") for q in d], 0), np.array([r[0]["classes"].index(x["label"]) for x in v]), np.array([x["dataset"] for x in v])
    p = z[:, 1] - z[:, 0]; auc = lambda k: round(float(roc_auc_score(y[k], p[k])), 3) if len(set(y[k])) == 2 else None
    rows.append([r[0]["task"], g, f"{len(d)} of 5 folds", round(float(np.mean([x["inner_fold"] for x in r])), 3), auc(h == h), " ".join(f"{q} {auc(h == q)}" for q in sorted(set(h)))])
for e in EXP:
    if e["group"] != "heads": continue
    for f in sorted(glob.glob(f"{ROOT}/runs/{e['name']}/*/result.json")):
        r = read(f); rows.append([r["task"], f"{e['name']}, {r['pool']}", "15 heads", r["inner_folds"][0], round(main(r["validation"]), 3), " ".join(f"{k} {main(x):.3f}" for k, x in r["by_hospital"].items())])
for e in EXP:                                                    # outlines: mean Dice. Tumour map: AUC per slide. Small picture sets: balanced accuracy over five folds
    f = f"{ROOT}/runs/{e['name']}/result.json"
    if e["group"] not in ("outline", "small") or not os.path.exists(f"{ROOT}/runs/{e['name']}/DONE"): continue
    r = read(f)
    if "dice" in r: x, more, kind = r["mean_dice"], " ".join(f"{k} {v:.2f}" for k, v in r["dice"].items() if v is not None) + (f" | finds {r['finds']['found']:.2f}, right alarms {r['finds']['right_alarms']:.2f}, F1 {r['finds']['f1']:.2f}" if "finds" in r else ""), "Dice"
    elif "scores" in r: q = r["scores"][r["pick"]]; x, more, kind = q["auc"], " ".join(f"{k} {v[0]}" for k, v in q["by_organ"].items()), "AUC"
    else: x, more, kind = r["balanced_accuracy"], " ".join(f"{k} {v:.2f}" for k, v in r["auc_each"].items()), "balanced acc."
    rows.append([r["set"], e["name"], kind, "", round(x, 3), more])
rows.sort(key=lambda r: (r[0], -(r[4] or 0))); head = ["task", "arm", "models", "folds", "validation", "by hospital"]
os.makedirs(f"{ROOT}/runs", exist_ok=True)
with open(f"{ROOT}/runs/compare.csv", "w", newline="") as f: csv.writer(f).writerows([head, *rows])
for r in [head, *rows]: print(f"{r[0]:<24}{r[1]:<44}{r[2]:<14}{r[3]!s:<8}{r[4]!s:<12}{r[5]}")
if not rows: print("No finished run yet.")
