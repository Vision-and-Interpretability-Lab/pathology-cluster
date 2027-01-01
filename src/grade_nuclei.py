"""Measures what the ISUP grade is defined by: can the nucleolus be seen, and how big is it? On the tumour tiles at 0.25 microns a pixel. No learning, every step can be looked at.

    python src/grade_nuclei.py --task kidney_grade --out runs/grade-nuclei

1. Nuclei: the blue dye alone (colour deconvolution), Otsu's threshold, holes filled, touching ones parted by watershed, 12 to 200 square microns, none cut by the border.
2. Nucleoli: inside a nucleus, away from its edge, compact spots of 0.5 to 3 microns that take up more green light than what is around them. That finds dark and red ones.
Writes slides.csv, one row for each slide of the task, and about 30 pictures in runs/grade-qc: left the tile, right the same with nuclei in green and nucleoli in yellow.
A slide without numbers has its reason in the column reason: no tiles at 0.25, fewer than grade.LEAST tumour tiles, or fewer than FEW nuclei. It is never dropped silently.
The limits are guesses from textbooks, fixed here before any slide was scored. Nobody has compared them with a pathologist's marks: a person checks the pictures
(grade 2 against grade 4, training patients only) for tissue and detection quality, and the limits are not changed on any score.
"""
import argparse, csv, io, os, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np, pyarrow.parquet as pq
from PIL import Image
from scipy import ndimage as nd
from fair import HED
from keep import Run, put
from train_heads import safe

UM = .25; M = np.linalg.inv((HED / HED.norm(dim=1, keepdim=True)).numpy()); disc = lambda um: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(um / UM / 2) + 1,) * 2)
FEW = 20                                                          # nuclei a slide needs at least
NAMES = ["nuclei_per_tile", "share_with_nucleolus", "share_over_1.5um", "nucleolus_um_p50", "nucleolus_um_p75", "nucleolus_um_p90", "nucleolus_um_p95", "nucleus_um2_p50", "nucleus_um2_p90", "share_in_worst_tenth_of_tiles"]


def find(im):
    """im: red, green, blue. Gives the numbered nuclei, the numbered nucleoli, and for each nucleus its area and the width of its biggest nucleolus in microns (0: none)."""
    od = -np.log((im.astype(np.float32) + 1) / 256); blue = cv2.GaussianBlur((od @ M)[..., 0].astype(np.float32), (0, 0), 1.5); b = np.clip(blue * 100, 0, 255).astype(np.uint8); cut, _ = cv2.threshold(b, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = nd.binary_fill_holes(b > max(cut, 15)); m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, disc(1.5)); far = cv2.GaussianBlur(cv2.distanceTransform(m, cv2.DIST_L2, 5), (0, 0), 2)
    peak = (far == cv2.dilate(far, disc(5))) & (far > 1.2 / UM); mark, n = nd.label(peak, np.ones((3, 3))); mark = mark.astype(np.int32) + 1; mark[(m > 0) & (mark == 1)] = 0; top = np.clip(far / max(far.max(), 1e-6) * 255, 0, 255).astype(np.uint8)
    # OpenCV floods where neighbours differ least. With 0 outside and 255 at the rim, the outside comes in last
    lab = cv2.watershed(cv2.merge([np.where(m > 0, 255 - top, 0).astype(np.uint8)] * 3), mark) - 1; lab[(lab < 0) | (m == 0)] = 0; area = np.bincount(lab.ravel(), minlength=n + 1) * UM ** 2; edge = np.unique(np.r_[lab[1], lab[-2], lab[:, 1], lab[:, -2]])      # OpenCV leaves the outermost row empty
    good = (area >= 12) & (area <= 200); good[0] = False; good[edge] = False; lab[~good[lab]] = 0
    inside = np.zeros(lab.shape, bool); p = np.pad(lab, 1); inside = (lab > 0) & (p[:-2, 1:-1] == lab) & (p[2:, 1:-1] == lab) & (p[1:-1, :-2] == lab) & (p[1:-1, 2:] == lab); inside = cv2.erode(inside.astype(np.uint8), disc(1)) > 0
    green = cv2.GaussianBlur(od[..., 1], (0, 0), .7); rise = cv2.morphologyEx(green, cv2.MORPH_TOPHAT, disc(4)); spot, k = nd.label((rise > .15) & inside); width = np.zeros(n + 1)
    for s, box in enumerate(nd.find_objects(spot), 1):
        q = spot[box] == s; rim = q & (rise[box] < rise[box][q].max() / 2); spot[box][rim] = 0; q &= ~rim      # its edge is where it has fallen to half
        d = 2 * np.sqrt(q.sum() / np.pi) * UM
        if .5 <= d <= 3 and q.sum() >= 4 and q.sum() >= .5 * np.pi / 4 * max(np.ptp(v) + 1 for v in np.nonzero(q)) ** 2: i = np.bincount(lab[box][q]).argmax(); width[i] = max(width[i], d)
        else: spot[box][q] = 0
    return lab, spot, area[good], width[good]


def tiles(f, which=None):
    t = pq.read_table(f, columns=["image"]).column("image"); return [np.asarray(Image.open(io.BytesIO(t[int(i)]["bytes"].as_py())).convert("RGB")) for i in (range(len(t)) if which is None else which)]


def places(slide, f):
    """The clean tumour tiles of a slide at 0.25 (the close view's own clean mark, then the count against grade.LEAST), after checking that the tumour scores
    are for the tiles of this file in this order."""
    from grade import clean, tumour
    t = pq.read_table(f, columns=["x", "y"]); xy = np.c_[t.column("x").to_numpy(), t.column("y").to_numpy()]; return tumour(slide, "z025", xy, clean("z025", slide, len(xy)))


def one(job):
    cv2.setNumThreads(1); slide, file = job; area, width, per = [], [], []
    if file is None: return slide, "no tiles at 0.25 microns"
    which, why = places(slide, file)
    if which is None: return slide, why
    for im in tiles(file, which):
        _, _, a, w = find(im); area.append(a); width.append(w)
        if len(a) >= 5: per.append((w > 0).mean())
    n, a, w = len(area), np.concatenate(area), np.concatenate(width); seen = w[w > 0]
    if len(a) < FEW: return slide, f"{len(a)} nuclei, fewer than {FEW}"      # too few to say anything
    return slide, [len(a) / n, (w > 0).mean(), (w > 1.5).mean(), *(np.percentile(seen, [50, 75, 90, 95]) if len(seen) else [0.] * 4), *np.percentile(a, [50, 90]), np.quantile(per, .9) if per else (w > 0).mean()]


def picture(im):
    lab, spot, _, w = find(im); big = cv2.resize(im, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC); out = big.copy()
    for m, colour in ((lab, (0, 200, 0)), (spot, (255, 230, 0))):
        for i in np.unique(m[m > 0]): c, _ = cv2.findContours(cv2.resize((m == i).astype(np.uint8), None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(out, c, -1, colour, 1)
    return np.hstack([big, np.full((big.shape[0], 8, 3), 255, np.uint8), out]), len(w), int((w > 0).sum())


def main():
    from grade import Study, tile_files
    p = argparse.ArgumentParser(); p.add_argument("--task", default="kidney_grade"); p.add_argument("--out", required=True); p.add_argument("--qc", default="runs/grade-qc"); p.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 2)); a = p.parse_args(); st, run, t0 = Study(a.task), Run(a.out), time.time(); run.lines(keep=0)
    where = tile_files("z025"); jobs = [(r["slide_id"], where.get(safe(r["slide_id"]))) for r in st.rows]; res = {}; Path(a.qc).mkdir(parents=True, exist_ok=True)
    for g in (2, 4):                                              # training patients only. The first three of each grade, five tumour tiles each
        for i in [i for i in st.T if st.grade[i] == g and safe(st.rows[i]["slide_id"]) in where][:3]:
            s = st.rows[i]["slide_id"]; which, _ = places(s, where[safe(s)])
            if which is None: continue
            which = which[:5]
            for j, im in zip(which, tiles(where[safe(s)], which)): pic, n, k = picture(im); Image.fromarray(pic).save(Path(a.qc) / f"grade{g}_{safe(s)}_tile{j}_{n}nuclei_{k}with_nucleolus.jpg", quality=90)
    with ProcessPoolExecutor(a.workers) as ex:
        for k, (s, v) in enumerate(ex.map(one, jobs), 1): res[s] = v; run.progress(0, k, len(jobs))
    few = {s: v for s, v in res.items() if isinstance(v, str)}; print(len(res), "slides,", len(few), "without numbers:", few, flush=True)

    def write(f):
        with open(f, "w", newline="") as o: w = csv.writer(o); w.writerow(["slide", *NAMES, "reason"]); w.writerows([s, *([""] * len(NAMES) + [v] if isinstance(v, str) else [round(float(x), 5) for x in v] + [""])] for s, v in res.items())
    put(run.d / "slides.csv", write); run.log(ep=0, loss=0., sec=round(time.time() - t0), slides=len(res) - len(few)); run.done()


if __name__ == "__main__": main()
