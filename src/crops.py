"""Small sets with one answer for a whole picture: the type of a dividing cell, and the HER2 score of an overview picture.
A ready-made model reads each picture, and a straight-line head (logistic regression) is fitted on its numbers.

    python src/crops.py --set mitosis-type --model h-optimus-0 --weights bundle/models/h-optimus-0 --out runs/mitosis-type-hoptimus

Score: five folds, no patient in both sides of a fold, and every picture is judged by a head that never saw its patient. How strongly the head is held
back is chosen inside each training side only. Big pictures are cut into tiles without empty background, and their numbers are averaged.
"""
import argparse, csv, json, pickle, time
from pathlib import Path
import numpy as np, torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from embed import MODELS, load
from fair import warnings
from keep import Run, array, put, stage
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def tiles(f):
    x = Image.open(f); solid = Image.new("RGBA", x.size, "white"); solid.alpha_composite(x.convert("RGBA")); x = solid.convert("RGB")
    if max(x.size) <= 224: return np.array(x.resize((224, 224), Image.BICUBIC))[None]
    z = np.array(x); z = np.pad(z, ((0, -z.shape[0] % 224), (0, -z.shape[1] % 224), (0, 0)), constant_values=255)
    t = z.reshape(z.shape[0] // 224, 224, -1, 224, 3).swapaxes(1, 2).reshape(-1, 224, 224, 3); full = (t.min(-1) < 220).mean((1, 2)); return t[full >= min(.2, full.max())]


def main():
    p = argparse.ArgumentParser(); p.add_argument("--set", required=True); p.add_argument("--model", required=True, choices=MODELS); p.add_argument("--weights"); p.add_argument("--out", required=True); a = p.parse_args()
    base = Path("prepared") / a.set; rows = list(csv.DictReader(open(base / "index.csv", encoding="utf-8"))); names = sorted({r["label"] for r in rows}); y = np.array([names.index(r["label"]) for r in rows]); g = np.array([r["group"] for r in rows]); run = Run(a.out); run.lines(keep=0); saved = run.d / "numbers.npy"; t0 = time.time()
    if not saved.exists():
        stage("loading the model"); net = load(a.model, a.weights, DEV); mean, std = (torch.tensor(q, device=DEV).view(1, 3, 1, 1) for q in MODELS[a.model][1]); out, wait, sizes = [], [], []

        def flush():
            with torch.inference_mode(), torch.autocast(DEV, torch.float16, enabled=DEV == "cuda"):
                z = torch.cat([net((torch.from_numpy(b).to(DEV).permute(0, 3, 1, 2).float() / 255 - mean) / std).float().cpu() for b in np.array_split(np.concatenate(wait), max(1, sum(sizes) // 256))])
            out.extend(q.mean(0).numpy() for q in z.split(sizes)); wait.clear(); sizes.clear()
        for i, r in enumerate(rows, 1):
            t = tiles(base / "images" / r["name"]); wait.append(t); sizes.append(len(t)); run.progress(0, i, len(rows))
            if sum(sizes) >= 256 or i == len(rows): flush()
        x = np.stack(out)
        if not np.isfinite(x).all(): raise SystemExit("Invalid numbers. Stopping.")
        array(saved, x)
    x = np.load(saved); stage("fitting the heads"); grid = (1e-4, 1e-3, 1e-2, 1e-1, 1.); head = lambda c: make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=2000)); split = lambda n, seed: StratifiedGroupKFold(n, shuffle=True, random_state=seed)

    def choose(k):
        s = np.zeros(len(grid))
        for tr, va in split(3, 1).split(x[k], y[k], g[k]):
            for j, c in enumerate(grid): s[j] += balanced_accuracy_score(y[k][va], head(c).fit(x[k][tr], y[k][tr]).predict(x[k][va]))
        return grid[int(s.argmax())]
    prob, known = np.zeros((len(y), len(names))), []
    for f, (tr, va) in enumerate(split(5, 0).split(x, y, g)):
        t1 = time.time(); m = head(choose(tr)).fit(x[tr], y[tr]); prob[np.ix_(va, m.classes_)] = m.predict_proba(x[va]); s = balanced_accuracy_score(y[va], prob[va].argmax(1)); known.append(balanced_accuracy_score(y[tr], m.predict(x[tr]))); run.log(ep=f, loss=round(1 - s, 4), sec=round(time.time() - t1, 1), score=round(s, 4), train_score=round(known[-1], 4), gap=round(known[-1] - s, 4)); print("fold", f + 1, round(s, 3), "on training patients", round(known[-1], 3), flush=True)
    c = choose(np.arange(len(y))); put(run.d / "head.pkl", lambda q: q.write_bytes(pickle.dumps(head(c).fit(x, y)))); array(run.d / "fold_answers.npy", prob); o = prob.argmax(1)
    res = dict(set=a.set, model=a.model, answers=names, pictures=len(y), balanced_accuracy=float(balanced_accuracy_score(y, o)), training=float(np.mean(known)), warnings=warnings(np.mean(known), balanced_accuracy_score(y, o)), auc_each={n: float(roc_auc_score(y == i, prob[:, i])) for i, n in enumerate(names)}, truth_by_answer=confusion_matrix(y, o).tolist())
    if a.set.startswith("her2"): res["weighted_kappa"] = float(cohen_kappa_score(y, o, weights="quadratic"))
    if {"atypical", "typical"} <= set(names):                    # the question that matters to a doctor, among true divisions only
        i, j = names.index("atypical"), names.index("typical"); k = (y == i) | (y == j); res["auc_atypical_vs_typical"] = float(roc_auc_score(y[k] == i, prob[k, i] / (prob[k, i] + prob[k, j] + 1e-12)))
    (run.d / "result.json").write_text(json.dumps(res, indent=1)); print({k: v for k, v in res.items() if k != "truth_by_answer"}, flush=True); run.done()


if __name__ == "__main__": main()
