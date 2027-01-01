"""Turns each downloaded picture set into one common form, prepared/<set>/: images/*.png, masks/*.png (0, 1, 2... are the answers, 255 is "don't
count this pixel"), index.csv (name, group, split) and answers.json. Finished sets are skipped. Called by `setup.sh more`.

    python src/prep.py [SET ...]

Test patients are left out here, so no training run can see them. Splits are always by patient, or by something bigger.
"""
import csv, io, json, os, random, re, shutil, sys, tempfile, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
import fair

B, OUT, TILES = Path("bundle"), Path("prepared"), Path("data/pathology-slide-tiles")
OUTLINES, CELLS, HER2 = B / "pathology-outlines", B / "pathology-cells", B / "pathology-her2"
grey = lambda f: np.array(Image.open(f)); keep_apart = lambda names, share, seed=0: set(random.Random(seed).sample(sorted(names), max(1, round(len(names) * share))))


def lookup(pairs):                                               # any value not named here becomes 255
    t = np.full(256, 255, np.uint8)
    for k, v in pairs.items(): t[k] = v
    return t


def save(out, answers, items):
    """items: (name, patient or other group, split, function giving picture and mask)."""
    for d in ("images", "masks"): (out / d).mkdir(parents=True)
    where = {}
    for n, g, s, _ in items:
        if where.setdefault(g, s) != s: raise SystemExit(f"{out.name}: {g} is in two splits")
    if {i[2] for i in items} != {"train", "validation"} or len({i[0] for i in items}) != len(items): raise SystemExit(f"{out.name}: training or validation is empty, or a name is used twice")

    def one(i):
        x, m = i[3](); m = m.astype(np.uint8)
        if x.shape != (*m.shape, 3) or x.dtype != np.uint8: raise SystemExit(f"{i[0]}: picture {x.shape} and mask {m.shape} don't fit")
        Image.fromarray(x).save(out / "images" / f"{i[0]}.png", compress_level=1); Image.fromarray(m).save(out / "masks" / f"{i[0]}.png"); return np.bincount(m.ravel(), minlength=256)
    with ThreadPoolExecutor(8) as ex: n = sum(ex.map(one, items))
    if n[len(answers):255].sum() or not n[:len(answers)].all(): raise SystemExit(f"{out.name}: the masks hold other values than expected: {np.flatnonzero(n).tolist()}")
    with open(out / "index.csv", "w", newline="", encoding="utf-8") as f: w = csv.writer(f); w.writerow(["name", "group", "split"]); w.writerows(i[:3] for i in items)
    (out / "answers.json").write_text(json.dumps(answers))
    print("  ", {s: sum(i[2] == s for i in items) for s in ("train", "validation")}, "pictures,", len(where), "groups, share of pixels", {a: round(float(n[k] / n[:255].sum()), 3) for k, a in enumerate(answers)}, flush=True)


def one_zip(folder):
    z = sorted(folder.glob("*.zip"))
    if len(z) != 1: raise SystemExit(f"{folder}: expected one zip, found {len(z)}")
    return zipfile.ZipFile(z[0])


def inner(z, end, tmp):                                          # a zip inside a zip has to be on disk before it can be read
    n = [i for i in z.namelist() if i.endswith(end) and "__MACOSX" not in i]
    if len(n) != 1: raise SystemExit(f"expected one {end}, found {n}")
    with z.open(n[0]) as a, open(tmp / Path(end).name, "wb") as b: shutil.copyfileobj(a, b, 1 << 22)
    return zipfile.ZipFile(tmp / Path(end).name)


def unpack(z, tmp, wanted):                                      # only plain files we ask for, and only inside tmp
    for i in z.infolist():
        if not i.is_dir() and "__MACOSX" not in i.filename and not Path(i.filename).name.startswith("._") and wanted(i.filename):
            if not (tmp / i.filename).resolve().is_relative_to(tmp.resolve()): raise SystemExit("odd path in a zip")
            z.extract(i, tmp)


def panoptils(cells):
    """Breast, 0.25 microns a pixel. The set's hand-marked patients are all in its bigger part too, so whole hospitals are kept apart."""
    files = {k: sorted((OUTLINES / "PanopTILs" / k).glob("**/rgbs/*.png")) for k in ("manual", "expanded")}; who = lambda f: f.name[:12]
    hand = {who(f) for f in files["manual"]}; every = hand | {who(f) for f in files["expanded"]}; sites = sorted({x[5:7] for x in every}); random.Random(0).shuffle(sites); part, size = {}, {"test": 0, "validation": 0}
    for h in sites:
        k, m = sum(x[5:7] == h for x in hand), sum(x[5:7] == h for x in every)
        s = part[h] = "test" if size["test"] + k <= .32 * len(hand) and k else "validation" if size["validation"] + m <= .12 * len(every) else "train"
        if s != "train": size[s] += k if s == "test" else m
    tissue, kinds = lookup({1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 4, 7: 4, 8: 5}), lookup({9: 0, 1: 1, 2: 2, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6})

    def read(f, manual):
        x, m = Image.open(f).convert("RGB"), np.array(Image.open(f.parent.parent / "masks" / f.name).convert("RGB"))
        if not cells:                                            # tissue is read at 0.5 microns, the scale H-optimus-0 knows
            half = (x.width // 2, x.height // 2); return np.array(x.resize(half, Image.BOX)), np.array(Image.fromarray(tissue[m[..., 0]]).resize(half, Image.NEAREST))
        y = kinds[m[..., 1]]; y[(m[..., 2] == 1) & (y != 255) & (y != 0)] = 7
        if manual:                                               # cells were marked in a small box only. Outside it, "no cell" means "nobody looked"
            r, c = np.nonzero((m[..., 1] > 0) & (m[..., 1] < 9)); box = np.full(y.shape, 255, np.uint8)
            if len(r): b = np.s_[r.min():r.max() + 1, c.min():c.max() + 1]; box[b] = y[b]
            y = box
        return np.array(x), y
    # cells are judged on hand-made marks only: the bigger part was marked by a model
    items = [(f"{k}_{f.stem}", who(f), part[who(f)[5:7]], lambda f=f, k=k: read(f, k == "manual")) for k in files for f in files[k] if part[who(f)[5:7]] != "test" and not (cells and k == "expanded" and part[who(f)[5:7]] == "validation")]
    return ["background", "cancer cell", "stromal cell", "lymphocyte", "plasma cell", "normal epithelial cell", "other cell", "cell edge"] if cells else ["cancer", "stroma", "immune cells", "normal epithelium", "blood, dead or other", "empty"], items


def rings(kind, tmp):
    """Prostate glands. Names look like P1_D10_10_10_9.png and the set's own split shares codes, so whole P codes are kept apart: P2 and P7 are the closed test, P3 and P8 the validation."""
    z = one_zip(OUTLINES / "RINGS"); folder = {"glands": "MANUAL GLANDS", "tumour": "MANUAL TUMOR"}[kind]; code = lambda n: Path(n).name.split("_")[0]
    for t in ("TRAIN", "TEST"): unpack(inner(z, f"/{t}.zip", tmp), tmp, lambda n: Path(n).parent.name in ("IMAGES", folder) and code(n) not in ("P2", "P7"))
    read = lambda f: (np.array(Image.open(f).convert("RGB")), (np.array(Image.open(f.parent.parent / folder / f.name).convert("L")) > 0).astype(np.uint8))
    return ["not gland", "gland"] if kind == "glands" else ["not tumour", "tumour"], [(f.stem, code(f.name), "validation" if code(f.name) in ("P3", "P8") else "train", lambda f=f: read(f)) for f in sorted(tmp.glob("*/IMAGES/*.png"))]


def sicap(tmp):
    """Prostate growth patterns, about 1 micron a pixel. The set's own test patients stay closed."""
    import openpyxl
    z = inner(one_zip(OUTLINES / "SICAPv2"), "/SICAPv2.zip", tmp); names = z.namelist(); find = lambda end: next(n for n in names if n.endswith(end) and "__MACOSX" not in n)

    def sheet(end):
        r = list(openpyxl.load_workbook(io.BytesIO(z.read(find(end))), read_only=True).active.iter_rows(values_only=True)); return [dict(zip([str(h).strip().lower() for h in r[0]], q)) for q in r[1:] if q[0] is not None]
    test, train = ({Path(str(r["image_name"])).stem for r in sheet(f"partition/Test/{t}.xlsx")} for t in ("Test", "Train")); who = {str(r["slide_id"]).strip(): str(r["patient_id"]).strip() for r in sheet("wsi_labels.xlsx")}
    patient = lambda n: who[n.split("_")[0]]
    if {patient(n) for n in test} & {patient(n) for n in train}: raise SystemExit("SICAPv2: a test patient is also in training")
    unpack(z, tmp, lambda n: Path(n).stem in train and Path(n).parent.name in ("images", "masks")); aside = keep_apart({patient(n) for n in train}, .15)
    got = {k: {f.stem: f for f in tmp.glob(f"**/{k}/*") if f.is_file()} for k in ("images", "masks")}; t = lookup({0: 0, 3: 1, 4: 2, 5: 3})
    if not train <= got["images"].keys() & got["masks"].keys(): raise SystemExit("SICAPv2: some training pictures or masks are missing")

    def read(n):
        m = grey(got["masks"][n]); return np.array(Image.open(got["images"][n]).convert("RGB")), t[m if m.ndim == 2 else m[..., 0]]
    return ["not cancer", "pattern 3", "pattern 4", "pattern 5"], [(n, patient(n), "validation" if patient(n) in aside else "train", lambda n=n: read(n)) for n in sorted(train)]


def nuinsseg(tmp):
    """Cell nuclei in 31 organs. No patient codes, so whole organs are kept apart."""
    unpack(one_zip(CELLS / "NuInsSeg"), tmp, lambda n: "/tissue images/" in n or "/label masks/" in n or "/vague areas/mask binary/" in n)
    f = sorted(tmp.glob("*/tissue images/*.png")); aside = keep_apart({q.parent.parent.name for q in f}, .2)

    def read(q):
        top = q.parent.parent; m = grey(top / "label masks" / f"{q.stem}.tif").astype(np.int64); edge = np.zeros(m.shape, bool)
        for ax in (0, 1):                                        # the rim of each nucleus is its own answer, so nuclei that touch can be counted
            a, b = (np.s_[1:], np.s_[:-1]) if ax == 0 else (np.s_[:, 1:], np.s_[:, :-1]); d = m[a] != m[b]; edge[a] |= d; edge[b] |= d
        y = (m > 0).astype(np.uint8); y[edge & (m > 0)] = 2; v = top / "vague areas" / "mask binary" / f"{q.stem}.png"
        if v.exists(): v = grey(v); y[(v if v.ndim == 2 else v[..., :3].max(-1)) > 0] = 255
        return np.array(Image.open(q).convert("RGB")), y
    return ["background", "nucleus", "nucleus edge"], [(q.stem, q.parent.parent.name, "validation" if q.parent.parent.name in aside else "train", lambda q=q: read(q)) for q in f]


def tumour_map(out):
    """For every saved tile of a TCGA slide with an outline: is its centre inside the tumour? The files hold full-size pixels, and repeat their
    header line before each polygon. A slide can carry a second piece nobody outlined, so "no tumour" is only taken from within 2 mm of an outline."""
    import pyarrow.parquet as pq, shapely
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    rid = re.compile(r"[0-9A-Fa-f]{8}(?:-[0-9A-Fa-f]{4}){3}-[0-9A-Fa-f]{12}"); slides = {}
    for r in csv.DictReader(open(TILES / "slides.csv", encoding="utf-8")):
        r["split"] = fair.split(r["dataset"], r["patient_id"], r["split"])      # TCGA: whole hospitals in validation
        if r["status"] == "on Hugging Face" and r["split"] in ("train", "validation") and (TILES / r["file"]).exists(): slides.setdefault(r["slide_id"][:23].upper(), []).append(r)
    rows, odd = [], 0; (out / "tiles").mkdir(parents=True)
    for z in sorted((OUTLINES / "TCGA-outlines").glob("*.zip")):
        z = zipfile.ZipFile(z)
        for n in sorted(i for i in z.namelist() if i.endswith(".csv") and "__MACOSX" not in i):
            for r in slides.get(Path(n).name[:23].upper(), []):
                a, b = rid.search(Path(n).name), rid.search(r["slide_id"])
                if a and b and a[0].lower() != b[0].lower(): continue      # another scan of the same block
                polys = []
                for l in z.read(n).decode("utf-8", "replace").splitlines():
                    if "X_base" in l: polys.append([])
                    elif l.strip(): polys[-1].append([float(v) for v in l.split(",")[:2]])
                good = []
                for q in polys:
                    if len(q) < 4: continue
                    p = Polygon(q); c = p.buffer(0); full = abs(p.area)
                    if full and c.area >= .8 * full: good.append(c)
                    else: odd += 1
                if not good: continue
                t = pq.ParquetFile(TILES / r["file"]).read(columns=["x", "y", "slide_mpp"]).to_pydict(); mpp = float(t["slide_mpp"][0]); gap = 10 / mpp
                m = unary_union([g.buffer(gap) for g in good]).buffer(-gap); shapely.prepare(m)      # closes the thin gaps between squares
                x, y = np.array(t["x"]) + 56 / mpp, np.array(t["y"]) + 56 / mpp; inside = shapely.contains_xy(m, x, y); points = shapely.points(x, y)
                near = shapely.distance(points, m.boundary) * mpp; label = np.where(inside, 1, np.where(near <= 2000, 0, -1)); label[near < 60] = -1      # on the line itself
                if (label >= 0).any(): name = f"{r['dataset']}__{Path(r['file']).stem}"; np.savez(out / "tiles" / f"{name}.npz", label=label.astype(np.int8), xy=np.array([t["x"], t["y"]]).T); rows.append([name, r["dataset"], Path(r["file"]).stem, r["patient_id"], r["split"], int((label == 1).sum()), int((label == 0).sum())])
    if len({(r[3], r[4]) for r in rows}) != len({r[3] for r in rows}) or {r[4] for r in rows} != {"train", "validation"}: raise SystemExit("tumour map: no slides in one part, or a patient is in two")
    with open(out / "index.csv", "w", newline="", encoding="utf-8") as f: w = csv.writer(f); w.writerow(["name", "dataset", "slide", "group", "split", "inside", "outside"]); w.writerows(rows)
    print("  ", len(rows), "slides,", sum(r[5] for r in rows), "tiles inside,", sum(r[6] for r in rows), "outside,", odd, "broken outlines left out", flush=True)


def pictures(out, items):                                        # for crops.py: one answer for a whole picture
    (out / "images").mkdir(parents=True, exist_ok=True)
    with open(out / "index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["name", "group", "label"])
        for n, g, l, q in items: shutil.copyfile(q, out / "images" / n); w.writerow([n, g, l])
    print("  ", len(items), "pictures,", {l: sum(i[2] == l for i in items) for l in sorted({i[2] for i in items})}, flush=True)


def mitosis(out, tmp):
    """The set's three folds are joined. New folds are made by patient (the first number in the name)."""
    unpack(one_zip(CELLS / "Mitosis-subtyping"), tmp, lambda n: n.endswith(".png")); seen = {}
    for q in sorted(tmp.glob("**/images/*/*.png")):
        if seen.setdefault(q.name, q).parent.name != q.parent.name: raise SystemExit(f"{q.name} has two answers")
    pictures(out, [(n, n.split("_")[0], q.parent.name, q) for n, q in seen.items()])


def adel(out, tmp):
    unpack(one_zip(HER2 / "ADEL"), tmp, lambda n: n.endswith((".png", "labels.csv"))); t = list(csv.DictReader(open(next(tmp.glob("**/labels.csv")), encoding="utf-8-sig"))); f = {q.stem: q for q in tmp.glob("**/images/*.png")}
    score = next(k for k in t[0] if "score" in k.lower()); name = next(k for k in t[0] if Path(str(t[0][k])).stem in f)
    pictures(out, [(f"{Path(r[name]).stem}.png", Path(r[name]).stem, f"HER2 {int(float(r[score]))}", f[Path(r[name]).stem]) for r in t if r[score].strip()])


MASKS = {"breast-tissue": lambda t: panoptils(False), "breast-cells": lambda t: panoptils(True), "prostate-glands": lambda t: rings("glands", t), "prostate-tumour": lambda t: rings("tumour", t), "prostate-patterns": sicap, "nuclei": nuinsseg}
OTHER = {"tumour-map": lambda o, t: tumour_map(o), "mitosis-type": mitosis, "her2-overview": adel}

if __name__ == "__main__":
    bad = []
    for s in sys.argv[1:] or [*MASKS, *OTHER]:
        done, part = OUT / s, OUT / f"{s}.part"
        if done.exists(): print(s, "is ready"); continue
        print(s, flush=True); shutil.rmtree(part, ignore_errors=True); part.mkdir(parents=True)
        try:                                                     # one odd set must not hold up the others
            with tempfile.TemporaryDirectory(dir=OUT) as t:
                if s in MASKS: save(part, *MASKS[s](Path(t)))
                else: OTHER[s](part, Path(t))
            os.replace(part, done)
        except (Exception, SystemExit) as e: print(f"   NOT READY: {type(e).__name__}: {e}", flush=True); bad.append(s); shutil.rmtree(part, ignore_errors=True)
    if bad: sys.exit("Not ready: " + ", ".join(bad))
