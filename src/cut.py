"""Cuts big public slides into tiles as they arrive, so the slides are never all on disk. Called by `setup.sh slides`, on a machine with internet.

    python src/cut.py lymph-node     CAMELYON16 (CC0): is there cancer in a lymph node, and where? Every tissue tile. 270 slides, 530 GB to read
    python src/cut.py dividing-cells MIDOG++ (CC0): where are the dividing cells, and what only looks like one? Seven tumour types. About 50 GB to read
    python src/cut.py prostate-crowd CrowdGleason (CC BY 4.0): prostate growth patterns from a second hospital, named by trainee pathologists. 16 GB
    python src/cut.py her2-full      ADEL: HER2 score of a whole slide at full detail. RESEARCH ONLY, apart from all product models. 365 GB, one archive at a time
    python src/cut.py breast-grade   the grade of those ductal cancers, after breast-type. Only a small table to read
    python src/cut.py breast-type    TCGA breast: ductal or lobular? Up to 270 clean tiles of one slide per patient. About 1,000 GB to read

Tiles are 224 pixels at 0.5 microns a pixel, like all our others. Safe to stop and restart: finished slides are skipped, and every download is checked
against the owner's own checksum. The owners' own test slides and pictures (CAMELYON16, MIDOG++, CrowdGleason) stay closed: no training run can see them.
"""
import argparse, collections, csv, hashlib, heapq, http.client, io, json, os, re, shutil, tarfile, tempfile, time, urllib.parse, urllib.request, zipfile
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np, openslide, pyarrow as pa, pyarrow.parquet as pq, shapely
from PIL import Image
from shapely.geometry import Polygon
from shapely.ops import unary_union

TILE, MPP, DATA, CAM = 224, .5, Path("data/pathology-slide-tiles/data"), "https://camelyon-dataset.s3.us-west-2.amazonaws.com/CAMELYON16/"
GDC = "https://api.gdc.cancer.gov/"
# tumour areas of these slides are only partly marked, by the owners' own list, so nothing outside the marks counts as normal
PARTLY = {f"tumor_{i:03d}" for i in (10, 15, 18, 20, 25, 29, 33, 34, 44, 46, 51, 54, 55, 56, 67, 79, 85, 92, 95, 110)}
part = lambda who: "validation" if int(hashlib.sha256(who.encode()).hexdigest()[:8], 16) % 100 < 15 else "train"


class NotHE(Exception): pass


def get(url, tries=5):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r: return r.read()
        except (OSError, http.client.HTTPException):
            if k == tries - 1: raise
            time.sleep(5 * 2 ** k)


def fetch(url, to, md5):
    """One file, in one piece, going on where a dropped connection left off. Only tries that brought nothing new count, and only eight of those in a row end it."""
    k, last, wrong = 0, -1, 0
    while True:
        have = to.stat().st_size if to.exists() else 0; k = 0 if have > last else k + 1; last = have
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {}), timeout=120) as r, open(to, "ab" if have and r.status == 206 else "wb") as f:
                size = r.headers.get("Content-Length"); size = size and int(size) + f.tell(); shutil.copyfileobj(r, f, 1 << 22)
                if size and f.tell() < size: raise ConnectionError("cut off")      # Python says nothing when a file ends too early
        except (OSError, http.client.HTTPException) as e:
            if getattr(e, "code", 0) == 416 and have: pass        # nothing left to ask for: on to the checksum
            elif k >= 7 or getattr(e, "errno", 0) in (28, 122): raise      # 28, 122: the disk is full
            else:
                print(f"{to.name}: {type(e).__name__} after {(to.stat().st_size if to.exists() else 0) / 1e9:.1f} GB, going on", flush=True); time.sleep(min(120, 5 * 2 ** k)); continue
        h = hashlib.md5() if len(md5) == 32 else hashlib.sha256()
        with open(to, "rb") as f:
            while b := f.read(1 << 22): h.update(b)
        if h.hexdigest() == md5: return
        to.unlink(); last = -1; wrong += 1
        if wrong == 3: raise IOError("the checksum is wrong after every try")


def on_white(im): return Image.alpha_composite(Image.new("RGBA", im.size, "white"), im.convert("RGBA")).convert("RGB")


def tissue(s):
    """Corners of tiles that hold at least a quarter tissue, in full-size pixels."""
    mpp = float(s.properties[openslide.PROPERTY_NAME_MPP_X])
    if not .05 < mpp <= MPP * 1.1: raise ValueError(f"unusable scale {mpp}")
    step = round(TILE * MPP / mpp); w, h = s.dimensions; a = np.asarray(s.get_thumbnail((max(1, w * 8 // step), max(1, h * 8 // step))).convert("RGB"))
    sat = cv2.medianBlur(cv2.cvtColor(a, cv2.COLOR_RGB2HSV)[..., 1], 5); cut, _ = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU); mask = (sat > max(cut * .7, 12)) & (a.max(-1) > 40); ky, kx = a.shape[0] / h, a.shape[1] / w; out = []
    for y in range(0, h - step + 1, step):
        for x in range(0, w - step + 1, step):
            m = mask[int(y * ky):max(int(y * ky) + 1, int((y + step) * ky)), int(x * kx):max(int(x * kx) + 1, int((x + step) * kx))]
            if m.size and m.mean() >= .25: out.append((x, y))
    if not out: raise ValueError("no tissue found")
    q = cv2.cvtColor(a, cv2.COLOR_RGB2HSV); hue = q[..., 0][(q[..., 1] > 30) & (q[..., 2] > 50)]      # the owners' lists hold a few antibody stains, brown on blue
    if ((hue >= 3) & (hue < 30)).mean() > .1 and ((hue >= 135) & (hue < 179)).mean() < .25: raise NotHE("not the ordinary pink and purple stain")
    return np.array(out), step, mpp


def clean(im):                                                   # drops glass, black borders, pen and badly blurred tiles
    hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV); seen = ((hsv[..., 1] > 20) & (hsv[..., 2] > 40)).mean(); pen = (((hsv[..., 0] > 35) & (hsv[..., 0] < 110) & (hsv[..., 1] > 80)) | (im.max(-1) < 40)).mean()
    return seen > .25 and pen < .25 and cv2.Laplacian(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var() > 15


def marks(name):
    """The marked tumour of a CAMELYON16 slide, minus the areas its owners cut out again."""
    area = {"Tumor": [], "Exclusion": []}
    for a in ET.fromstring(get(f"{CAM}annotations/{name}.xml")).iter("Annotation"):
        q = [(float(c.get("X")), float(c.get("Y"))) for c in sorted(a.iter("Coordinate"), key=lambda c: float(c.get("Order")))]; g = a.get("PartOfGroup")
        if len(q) >= 3: area["Exclusion" if g == "Exclusion" else "Tumor"].append(Polygon(q).buffer(0))
    if not area["Tumor"]: raise ValueError("a tumour slide without marks")
    return unary_union(area["Tumor"]).difference(unary_union(area["Exclusion"]))


def one(r):
    cv2.setNumThreads(1); dest = DATA / r["split"] / r["dataset"] / f"{r['slide']}.parquet"
    if dest.exists(): return r["slide"], ""
    if shutil.disk_usage(".").free < ROOM: return r["slide"], "NoRoom"
    tmp = Path(tempfile.mkdtemp(dir=os.environ["CUT_TMP"])); t0 = time.time()
    try:
        path = tmp / f"slide{r['ending']}"; fetch(r["url"], path, r["md5"]); t1 = time.time()
        with openslide.OpenSlide(str(path)) as s:
            xy, step, mpp = tissue(s); level = s.get_best_level_for_downsample(step / TILE * 1.01); size = round(step / s.level_downsamples[level]); rng = np.random.default_rng(int(hashlib.sha256(r["slide"].encode()).hexdigest()[:8], 16)); rows = []
            for i in rng.permutation(len(xy)):
                x, y = map(int, xy[i]); im = np.asarray(on_white(s.read_region((x, y), level, (size, size))))
                if size != TILE: im = cv2.resize(im, (TILE, TILE), interpolation=cv2.INTER_AREA)
                if r["most"] and not clean(im): continue
                rows.append(dict(image=dict(bytes=cv2.imencode(".jpg", im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes(), path=None), x=x, y=y, slide_mpp=mpp))
                if len(rows) == r["most"]: break
        if not rows: raise ValueError("no clean tiles")
        if r["dataset"] == "camelyon16":
            at = np.array([(q["x"], q["y"]) for q in rows]); label = np.zeros(len(at), np.int8)
            if r["label"] == "tumour":
                m = marks(r["slide"]); shapely.prepare(m); share = shapely.area(shapely.intersection(shapely.box(at[:, 0], at[:, 1], at[:, 0] + step, at[:, 1] + step), m)) / step ** 2
                label[:] = -1 if r["slide"] in PARTLY else 0; label[share > 0] = -1; label[share >= .25] = 1      # a tile with only a sliver of tumour doesn't count
            f = Path("prepared/lymph-node.part/tiles") / f"camelyon16__{r['slide']}"; f.parent.mkdir(parents=True, exist_ok=True); np.savez(f"{f}.part.npz", label=label, xy=at); os.replace(f"{f}.part.npz", f"{f}.npz")
        dest.parent.mkdir(parents=True, exist_ok=True); pq.write_table(pa.Table.from_pylist(rows), f"{dest}.part", compression="none"); os.replace(f"{dest}.part", dest)
        print(f"{r['slide']}: {len(rows)} tiles, {path.stat().st_size / 1e9:.1f} GB in {t1 - t0:.0f} s, cut in {time.time() - t1:.0f} s", flush=True); return r["slide"], ""
    except Exception as e: print(f"{r['slide']}: {type(e).__name__}: {e}"[:300], flush=True); return r["slide"], type(e).__name__
    finally: shutil.rmtree(tmp, ignore_errors=True)


def lymph():
    out = []
    for l in get(CAM + "checksums.md5").decode().splitlines():
        md5, f = l.split(maxsplit=1); f = f.lstrip("*"); n = Path(f).stem
        if f.startswith("images/") and n.startswith(("normal_", "tumor_")): out.append(dict(dataset="camelyon16", slide=n, patient=n, split=part("camelyon16|" + n), label="tumour" if n.startswith("tumor") else "normal", url=CAM + f, md5=md5, ending=".tif", most=0))
    if len(out) != 270: raise SystemExit(f"Expected 270 CAMELYON16 training slides, the list has {len(out)}")
    return out


def breast():
    import fair                                                  # here, so that cutting alone does not need PyTorch
    want = {"op": "and", "content": [{"op": "in", "content": {"field": f, "value": [v]}} for f, v in (("cases.project.project_id", "TCGA-BRCA"), ("data_format", "SVS"), ("experimental_strategy", "Diagnostic Slide"), ("access", "open"))]}
    q = urllib.parse.urlencode(dict(filters=json.dumps(want), size=5000, fields="file_id,file_name,md5sum,cases.submitter_id,cases.diagnoses.primary_diagnosis")); d = json.loads(get(f"{GDC}files?{q}"))["data"]["hits"]; best = {}
    for h in sorted(d, key=lambda h: h["file_name"]):
        c = h["cases"][0]; t = {x.get("primary_diagnosis", "").lower() for x in c.get("diagnoses", [])}; duct, lob = any(x.startswith("infiltrating duct carcinoma") for x in t), any(x.startswith("lobular carcinoma") for x in t)
        if duct == lob or any("mixed" in x or " and " in x for x in t): continue      # mixed or another type
        best.setdefault(c["submitter_id"], dict(dataset="tcga_brca", slide=Path(h["file_name"]).stem, patient=c["submitter_id"], split=fair.tcga(c["submitter_id"])[1], label="ductal" if duct else "lobular", url=f"{GDC}data/{h['file_id']}", md5=h["md5sum"], ending=".svs", most=270))
    n = [r["label"] for r in best.values()]; print("patients: ductal", n.count("ductal"), "lobular", n.count("lobular"), flush=True)
    if n.count("lobular") < 100 or n.count("ductal") < 500: raise SystemExit("Far fewer patients than expected. The owner's list may have changed.")
    return list(best.values())


def cells(r):
    """One MIDOG++ picture. Keeps the 512 pixel windows that hold a marked cell, and as many without one. Each mark becomes a round spot."""
    out = Path("prepared/dividing-cells.part"); done = out / "done" / f"{r['name']}.json"
    if done.exists(): return r["name"], ""
    tmp = Path(tempfile.mkdtemp(dir=os.environ["CUT_TMP"]))
    try:
        fetch(r["url"], tmp / "a.tiff", r["md5"]); im = np.asarray(Image.open(tmp / "a.tiff").convert("RGB")); m = np.zeros(im.shape[:2], np.uint8)
        for kind, value in ((2, 2), (1, 1)):                     # dividing cells last, so a look-alike never covers one
            for b, k in r["marks"]:
                if k == kind: cv2.circle(m, (round((b[0] + b[2]) / 2), round((b[1] + b[3]) / 2)), 20, value, -1)
        at = [(y, x) for y in range(0, m.shape[0] - 511, 512) for x in range(0, m.shape[1] - 511, 512)]; full = [q for q in at if m[q[0]:q[0] + 512, q[1]:q[1] + 512].any()]; empty = [q for q in at if q not in set(full)]; names = []
        rng = np.random.default_rng(int(Path(r["name"]).stem)); keep = full + [empty[i] for i in rng.permutation(len(empty))[:max(4, len(full))]]
        for y, x in keep:
            n = f"{Path(r['name']).stem}_{y}_{x}"; names.append(n); Image.fromarray(im[y:y + 512, x:x + 512]).save(out / "images" / f"{n}.png", compress_level=1); Image.fromarray(m[y:y + 512, x:x + 512]).save(out / "masks" / f"{n}.png")
        done.write_text(json.dumps(names)); print(r["name"], len(full), "windows with marks,", len(names) - len(full), "without", flush=True); return r["name"], ""
    except Exception as e: print(f"{r['name']}: {type(e).__name__}: {e}"[:300], flush=True); return r["name"], type(e).__name__
    finally: shutil.rmtree(tmp, ignore_errors=True)


def dividing_cells(a, out):
    fig = "https://ndownloader.figshare.com/files/"; j = json.loads(checked(fig + "41265615", "686c91bcabcc079a000a5be13cc2f542")); own = csv.DictReader(io.StringIO(checked(fig + "41332611", "65a95814f30a9ebf8312906d2cd7f0ea").decode("utf-8-sig")), delimiter=";")
    use = {int(r["Slide"]) for r in own if r["Dataset"].strip().lower().startswith("train")}; marks = collections.defaultdict(list); [marks[q["image_id"]].append((q["bbox"], q["category_id"])) for q in j["annotations"]]      # bbox is left, top, right, bottom here
    rows = [dict(r, marks=marks[int(Path(r["name"]).stem)]) for r in csv.DictReader(open("src/midog.csv")) if int(Path(r["name"]).stem) in use]      # pictures 151 to 200 have no marks and aren't in this list
    if not 250 < len(rows) < 503: raise SystemExit(f"{len(rows)} training pictures, expected most of 503")
    if a.only: rows = [r for r in rows if r["name"] in a.only.split(",")]
    for d in ("images", "masks", "done"): (out / d).mkdir(parents=True, exist_ok=True)
    for t in range(3):
        with ProcessPoolExecutor(min(2, a.workers)) as ex: bad = [n for n, w in ex.map(cells, rows) if w]
        if not bad: break
        time.sleep(0 if a.only else 300)                         # figshare turns away anyone who asks too often
    if a.only: return print("tried", len(rows), "bad", bad)
    if bad: raise SystemExit(f"{len(bad)} pictures failed. Run it again: finished ones are skipped.")
    (out / "answers.json").write_text(json.dumps(["background", "dividing cell", "look-alike"]))
    with open(out / "index.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["name", "group", "split"])
        for r in rows: g = Path(r["name"]).stem; w.writerows([n, g, part("midog|" + g)] for n in json.loads((out / "done" / f"{r['name']}.json").read_text()))
    os.replace(out, "prepared/dividing-cells"); print("dividing-cells is ready:", len(rows), "pictures")


def checked(url, md5):
    b = get(url)
    if hashlib.md5(b).hexdigest() != md5: raise SystemExit(f"wrong checksum: {url}")
    return b


def prostate_crowd(a, out):
    """Only patches that at least two trainees named and most of them named alike. The owners' own test slides are left out, also where their names turn up in training."""
    z = "https://zenodo.org/api/records/14178894/files/{}/content"; notes = zipfile.ZipFile(io.BytesIO(checked(z.format("Annotations.zip"), "7dc40c923f77a251ae564977647938b1"))); slide = lambda n: n.split("_row_")[0]
    table = {t: list(csv.DictReader(io.StringIO(notes.read(next(n for n in notes.namelist() if n.endswith(f"{t}.csv") and "__MACOSX" not in n)).decode("utf-8-sig")))) for t in ("train", "val", "test")}; closed = {slide(r["Patch filename"]) for r in table["test"]}; label = {}
    for r in table["train"] + table["val"]:
        v = [int(float(r[f"marker{i}"])) for i in range(1, 8)]; v = [x for x in v if x >= 0]; n = collections.Counter(v).most_common(1)
        if slide(r["Patch filename"]) not in closed and len(v) >= 2 and n[0][1] * 2 > len(v): label[Path(r["Patch filename"]).name] = ("not cancer", "pattern 3", "pattern 4", "pattern 5")[n[0][0]]
    print(len(label), "patches", collections.Counter(label.values()), "from", len({slide(n) for n in label}), "slides", flush=True)
    if a.only: return
    big = Path("bundle/slides_big/patches.zip"); big.parent.mkdir(parents=True, exist_ok=True); fetch(z.format("Patches.zip"), big, "dd7c63e595793aad46c07b0f0578e0b1"); (out / "images").mkdir(parents=True, exist_ok=True); rows = []
    with zipfile.ZipFile(big) as q:
        for i in q.infolist():
            f = Path(i.filename); n = f.stem if f.stem in label else f.name
            if n not in label or "__MACOSX" in i.filename or i.is_dir(): continue
            (out / "images" / f.name).write_bytes(q.read(i)); rows.append([f.name, slide(n), label.pop(n)])
    if label: raise SystemExit(f"{len(label)} patches are not in the zip, for example {next(iter(label))}")
    big.unlink()
    with open(out / "index.csv", "w", newline="") as f: w = csv.writer(f); w.writerow(["name", "group", "label"]); w.writerows(rows)
    os.replace(out, "prepared/prostate-crowd"); print("prostate-crowd is ready:", len(rows), "patches")


PING = ("https://static-content.springer.com/esm/art%3A10.1038%2Fsrep27545/MediaObjects/41598_2016_BFsrep27545_MOESM89_ESM.xls", "a7d6491aaa6499f706db5619235fce74")      # Supplementary Table 1 of Ping and others, Scientific Reports 2016, 6:27545


def breast_grade(out):
    """Grade 1, 2 or 3 of the ductal TCGA breast cancers, from hospital reports that Ping and others collected. Uses the tiles of breast-type. Two
    questions: the three grades, and grade 3 against the rest, since grade 1 is rare."""
    import xlrd
    if not Path("prepared/breast-type/index.csv").exists(): raise SystemExit("breast-type has to be ready first")      # its table is written before its index, so only the index says it is finished
    s = xlrd.open_workbook(file_contents=checked(*PING)).sheet_by_index(0); rows = [[str(v).strip() for v in s.row_values(i)] for i in range(s.nrows)]; top = next(i for i, r in enumerate(rows) if "CASE ID" in [v.upper() for v in r]); head = [v.lower() for v in rows[top]]; who, g = head.index("case id"), head.index("overall grade"); grade = {}
    for r in rows[top + 1:]:
        if r[who].startswith("TCGA-") and r[g] and float(r[g]) in (1, 2, 3): grade[r[who][:12]] = int(float(r[g]))
    have = [(r, grade[r["patient_id"]]) for r in csv.DictReader(open("tasks/breast_type.csv", encoding="utf-8")) if r["label"] == "ductal" and r["patient_id"] in grade]
    if len(grade) < 600 or len(have) < 500: raise SystemExit(f"only {len(grade)} grades, {len(have)} of them with slides")
    for t, name in (("breast_grade", lambda q: f"grade {q}"), ("breast_grade_high", lambda q: "grade 3" if q == 3 else "grade 1 or 2")):
        with open(f"tasks/{t}.csv.part", "w", newline="") as f: w = csv.writer(f); w.writerow(["dataset", "slide_id", "patient_id", "split", "label"]); w.writerows([r["dataset"], r["slide_id"], r["patient_id"], r["split"], name(q)] for r, q in have)
        os.replace(f"tasks/{t}.csv.part", f"tasks/{t}.csv")
    out.mkdir(parents=True, exist_ok=True); (out / "index.csv").write_text("slide,split\n" + "".join(f"{r['slide_id']},{r['split']}\n" for r, _ in have)); print("breast-grade is ready:", sorted(collections.Counter((r["split"], q) for r, q in have).items()))


ROOM = 30e9      # bytes that stay free for the training, which saves its work on the same disk. Cutting stops before that and goes on when there is space again
ADEL = "aidosSarsembayev/adel_dataset_1"


def region(name, data, most=600):
    """One 10,000 pixel picture at 40x, read at half size (about 0.5 microns a pixel). Gives every clean tile a fixed random number."""
    cv2.setNumThreads(1); im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_REDUCED_COLOR_2); k = int(re.findall(r"(\d+)$", Path(name).stem)[0]); rng = np.random.default_rng(int(hashlib.sha256(Path(name).stem.encode()).hexdigest()[:8], 16)); out = []
    for y in range(0, im.shape[0] - TILE + 1, TILE):
        for x in range(0, im.shape[1] - TILE + 1, TILE):
            t, r = im[y:y + TILE, x:x + TILE], float(rng.random()); hsv = cv2.cvtColor(t, cv2.COLOR_BGR2HSV)      # brown on blue here, so the colour rules of clean() don't fit
            if ((hsv[..., 1] > 20) & (hsv[..., 2] > 40)).mean() > .25 and (t.max(-1) < 40).mean() < .25 and cv2.Laplacian(cv2.cvtColor(t, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var() > 15: out.append((r, k * 100000 + 2 * x, 2 * y, t.copy()))
    return [(r, x, y, cv2.imencode(".jpg", t, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()) for r, x, y, t in heapq.nlargest(most, out, key=lambda q: q[:3])]


def her2(a, tmp):
    """The owners give no patients, so the ten or so slides of one archive, numbered in a row, always stay together. Up to 600 random tiles of each slide."""
    from sklearn.model_selection import StratifiedGroupKFold
    z = zipfile.ZipFile(next(Path("bundle/pathology-her2/ADEL").glob("*.zip"))); n = next(n for n in z.namelist() if n.endswith("labels.csv") and "__MACOSX" not in n); t = list(csv.DictReader(io.StringIO(z.read(n).decode("utf-8-sig")))); score = next(k for k in t[0] if "score" in k.lower()); name = next(k for k in t[0] if "name" in k.lower())
    number = lambda s: int(re.findall(r"(\d+)", s.replace("HER2", ""))[0]); plain = lambda s: f"HER2_{number(s):03d}"; label = {plain(r[name]): f"HER2 {int(float(r[score]))}" for r in t if r[score].strip()}; hub = f"https://huggingface.co/api/datasets/{ADEL}"; rev = json.loads(get(hub))["sha"]; files = [f for f in json.loads(get(f"{hub}/tree/{rev}/data")) if f["path"].endswith(".tar.gz")]
    if len(label) != sum(bool(r[score].strip()) for r in t): raise SystemExit("ADEL: two labels for one slide number")
    spans = {f["path"]: tuple(map(int, re.findall(r"_(\d+)_(\d+)\.tar", f["path"])[0])) for f in files}; where = {s: next((p for p, (i, j) in spans.items() if i <= number(s) <= j), None) for s in label}; lost = [s for s, p in where.items() if p is None]
    if len(files) != 43 or lost: raise SystemExit(f"ADEL looks different now: {len(files)} archives, {len(lost)} labelled slides in none of them")
    names = sorted(label); y, g = [label[s] for s in names], [where[s] for s in names]; aside = {g[i] for i in next(iter(StratifiedGroupKFold(6, shuffle=True, random_state=0).split(y, y, g)))[1]}; split = lambda s: "validation" if where[s] in aside else "train"; (tmp / "done").mkdir(parents=True, exist_ok=True)
    for f in files:
        done = tmp / "done" / f"{Path(f['path']).name}.json"
        if done.exists(): continue
        if shutil.disk_usage(".").free < ROOM: raise SystemExit("under 30 GB free, kept for the training")
        t0 = time.time(); big = Path("bundle/slides_big") / Path(f["path"]).name; big.parent.mkdir(parents=True, exist_ok=True); fetch(f"https://huggingface.co/datasets/{ADEL}/resolve/{rev}/{f['path']}", big, f["lfs"]["oid"]); best = collections.defaultdict(list); wait = collections.deque()

        def put(s, j): best[s] = heapq.nlargest(600, best[s] + j.result(), key=lambda q: q[:3])
        with tarfile.open(big, "r:*") as q, ThreadPoolExecutor(a.workers) as ex:      # the archives are plain tar in spite of their names
            for m in q:
                if not m.isfile() or Path(m.name).suffix.lower() not in (".jpg", ".jpeg") or Path(m.name).name.startswith("._") or not re.search(r"\d", Path(m.name).parent.name): continue
                s = plain(Path(m.name).parent.name)
                if s not in label: continue
                wait.append((s, ex.submit(region, m.name, q.extractfile(m).read())))
                while len(wait) > 2 * a.workers: put(*wait.popleft())
            while wait: put(*wait.popleft())
        big.unlink()
        for s, rows in best.items():
            dest = DATA / split(s) / "adel" / f"{s}.parquet"; dest.parent.mkdir(parents=True, exist_ok=True)
            if rows: pq.write_table(pa.Table.from_pylist([dict(image=dict(bytes=b, path=None), x=x, y=y_, slide_mpp=.25) for _, x, y_, b in rows]), f"{dest}.part", compression="none"); os.replace(f"{dest}.part", dest)
        done.write_text(json.dumps({s: len(r) for s, r in best.items()})); print(Path(f["path"]).name, len(best), "slides,", sum(map(len, best.values())), "tiles,", round(time.time() - t0), "s", flush=True)
    good = [s for s in names if (DATA / split(s) / "adel" / f"{s}.parquet").exists()]
    if len(good) < .95 * len(names): raise SystemExit(f"only {len(good)} of {len(names)} labelled slides have tiles")
    os.makedirs("tasks", exist_ok=True)
    with open("tasks/her2_research.csv.part", "w", newline="") as f: w = csv.writer(f); w.writerow(["dataset", "slide_id", "patient_id", "split", "label"]); w.writerows(["adel", s, Path(where[s]).name.split(".")[0], split(s), label[s]] for s in good)
    os.replace("tasks/her2_research.csv.part", "tasks/her2_research.csv")
    with open(tmp / "index.csv", "w", newline="") as f: w = csv.writer(f); w.writerow(["slide", "group", "split", "label"]); w.writerows([s, where[s], split(s), label[s]] for s in good)
    os.replace(tmp, "prepared/her2-full"); print("her2-full is ready:", len(good), "slides", collections.Counter((split(s), label[s]) for s in good))


def main():
    p = argparse.ArgumentParser(); p.add_argument("set", choices=["dividing-cells", "prostate-crowd", "lymph-node", "breast-type", "breast-grade", "her2-full"]); p.add_argument("--workers", type=int, default=4); p.add_argument("--only", help="slides to try, by name"); a = p.parse_args(); out = Path("prepared") / a.set
    if os.environ.get("CUT_LOCKED") != a.set:                    # setup.sh holds this set's lock already. Called by hand: the same lock, so no two cut one set
        import fcntl; global LOCK; os.makedirs("runs", exist_ok=True); LOCK = open(f"runs/slides-{a.set}.lock", "w")
        try: fcntl.flock(LOCK, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: raise SystemExit(f"{a.set} is being cut by another worker")
    if (out / "index.csv").exists(): return print(a.set, "is ready")
    if a.set == "breast-grade": return breast_grade(out)
    need = {"her2-full": 30, "lymph-node": 90, "breast-type": 25, "dividing-cells": 25, "prostate-crowd": 45}[a.set]; free = shutil.disk_usage(".").free / 1e9
    if free < need and not a.only: raise SystemExit(f"{a.set} needs {need} GB free, and {free:.0f} are.")
    os.environ["CUT_TMP"] = f"bundle/slides_tmp-{a.set}"; shutil.rmtree(os.environ["CUT_TMP"], ignore_errors=True); os.makedirs(os.environ["CUT_TMP"]); tmp = Path("prepared") / f"{a.set}.part"
    if a.set == "dividing-cells": return dividing_cells(a, tmp)
    if a.set == "prostate-crowd": return prostate_crowd(a, tmp)
    if a.set == "her2-full": return her2(a, tmp)
    rows = lymph() if a.set == "lymph-node" else breast()
    if a.only: rows = [r for r in rows if r["slide"] in a.only.split(",")]
    other = set()
    for t in range(2):
        with ProcessPoolExecutor(a.workers) as ex: why = dict(ex.map(one, [r for r in rows if r["slide"] not in other]))
        other |= {n for n, w in why.items() if w == "NotHE"}; bad = [n for n, w in why.items() if w and w != "NotHE"]
        if not bad: break
    if a.only: return print("tried", len(rows), "bad", bad, "other stains", other)
    if len(bad) > .03 * len(rows): raise SystemExit(f"{len(bad)} of {len(rows)} slides failed. Run it again: finished ones are skipped.")
    if "NoRoom" in why.values(): raise SystemExit(f"stopped with {sum(w == 'NoRoom' for w in why.values())} slides to go: under 30 GB free, kept for the training")
    good = [r for r in rows if r["slide"] not in {*bad, *other}]; tmp.mkdir(parents=True, exist_ok=True); os.makedirs("tasks", exist_ok=True); task = "tasks/" + a.set.replace("-", "_") + ".csv"
    with open(task + ".part", "w", newline="") as f: w = csv.writer(f); w.writerow(["dataset", "slide_id", "patient_id", "split", "label"]); w.writerows([r["dataset"], r["slide"], r["patient"], r["split"], r["label"]] for r in good)
    os.replace(task + ".part", task)
    with open(tmp / "index.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["name", "dataset", "slide", "group", "split", "inside", "outside"])
        for r in good:
            t = np.load(tmp / "tiles" / f"camelyon16__{r['slide']}.npz")["label"] if a.set == "lymph-node" else np.zeros(0); w.writerow([f"{r['dataset']}__{r['slide']}", r["dataset"], r["slide"], r["patient"], r["split"], int((t == 1).sum()), int((t == 0).sum())])
    os.replace(tmp, out); print(a.set, "is ready:", len(good), "slides, left out:", bad, "other stains:", sorted(other))


if __name__ == "__main__": main()
