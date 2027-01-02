"""Cuts up to 12,000 clean tissue tiles of each slide, or every one with --most 0, where the first sample had 270. Runs where there is internet, without a graphics card.

    python src/full.py cut full-kidney-grade --workers 8      SORCE and TCGA clear cell, the slides of the kidney grade question
    python src/full.py cut full-kidney                        the other kidney slides. Also: full-glioma, full-lung, full-breast
    python src/full.py trim full-kidney-grade                 after the read runs: keeps 2,000 random tiles of each slide for tuning, deletes the rest.
                                                              It waits for unfinished runs that read the tiles past 2,000 ("untrimmed" in experiments.json); --force: not
    python src/full.py get full-kidney-grade --repo NAME/REPO   instead of cutting: fetches bundles that src/vm.py cut and src/push.py uploaded
    python src/full.py count                                  what is here
    python src/full.py list full-kidney-grade-z100            the list of slides for src/vm.py (lists/SET.csv in the bucket)

Other zooms for the kidney grade study, SORCE only: full-kidney-grade-zooms downloads each slide once and cuts three files from it, beside the 0.5 one with the
zoom in their names: full/sorce/<slide>.z025.jpgs (0.25 microns a pixel, 2,000 tiles, each in the middle of a 0.5 tissue tile in the same random order), .z100
and .z200 (1.0 and 2.0, every clean tissue tile). Its bundles hold all three files of a slide; once they are here, full-kidney-grade-z025, -z100 and -z200 each
get their own index, for embed.py --full. The 0.5 sets are cut as before.

Each slide is downloaded, cut and deleted again. It becomes full/<dataset>/<slide>.jpgs, its tiles one after another in random order, and a small .npz
with where each begins and where it was on the slide. Because the order is random, the first 2,000 are a fair sample. Safe to stop and start again.
"""
import argparse, zipfile, collections, csv, hashlib, json, os, shutil, tempfile, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

OUT, KEEP, ROOM = Path("full"), 2000, 60e9      # ROOM: disk space that always stays free
SETS = {"full-kidney-grade": ("kidney_grade_with_tcga",), "full-kidney": ("kidney_type", "kidney_relapse"), "full-glioma": ("glioma_idh", "glioma_1p19q", "glioma_grade"), "full-lung": ("lung_type", "lung_egfr"), "full-breast": ("breast_type",)}
ZOOM = {"full-kidney-grade-z025": (.25, 2000), "full-kidney-grade-z100": (1., 0), "full-kidney-grade-z200": (2., 0)}      # microns a pixel, and tiles kept (0: all)
ZOOMS = "full-kidney-grade-zooms"                                # one download of each slide, the three zooms cut from it
SETS.update({z: ("kidney_grade",) for z in [*ZOOM, ZOOMS]})
tail = lambda s: "." + s.rsplit("-", 1)[1] if s in ZOOM else ".z100" if s == ZOOMS else ""      # in the file names, so a zoom never meets the 0.5 tiles of the same slide. The zooms set knows a slide by its 1.0 file
views = lambda s: list(ZOOM) if s == ZOOMS else [s]              # the files a set makes of each slide
def name(s, r):
    """A slide's place in full/ and in the bundles."""
    import readers as e
    return f"{r['dataset']}/{e.Image_ok(r['slide_id'])}{tail(s)}"


def put(f, write): write(Path(f"{f}.part")); os.replace(f"{f}.part", f)


def whole(f, size=None, trimmed=False):
    """A tile file and its list, both complete: the file ends where a tile ends (the last one, or with trimmed any one) and that tile is a whole JPEG. size: and this long."""
    try:
        at, n = np.load(f.with_suffix(".npz"))["at"], f.stat().st_size; k = int(np.searchsorted(at, n))
        if k < 1 or k >= len(at) or at[k] != n or not trimmed and k != len(at) - 1 or size is not None and n != size: return False
        with open(f, "rb") as o: o.seek(int(at[k - 1])); a = o.read(2); o.seek(n - 2); b = o.read(2)
        return a == b"\xff\xd8" and b == b"\xff\xd9"
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile): return False      # a cut-off or empty .npz: fetched again


def files_of(s, key):
    """The tile files of one slide of set s in full/, from its name in a bundle (the zooms set: by its 1.0 file)."""
    base = key[:-len(tail(s))] if tail(s) else key
    return [OUT / f"{base}{tail(v)}.jpgs" for v in views(s)]


class Tiles:
    """The tiles of one slide. Nothing is loaded until it is asked for, and runs on one machine share what the system keeps in memory."""
    def __init__(self, f):
        f = Path(f); z = np.load(f.with_suffix(".npz")); self.at, self.xy = z["at"], z["xy"]; self.f = f; self.b = None; size = f.stat().st_size; self.n = int(np.searchsorted(self.at, size, side="right") - 1)
        if self.n < 1 or self.at[self.n] != size: raise SystemExit(f"{f} doesn't match its list of tiles. Delete both files and cut again.")
    def __len__(self): return self.n
    def __getitem__(self, i):
        if self.b is None: self.b = np.memmap(self.f, np.uint8, "r")
        return self.b[self.at[i]:self.at[i + 1]].tobytes()


def tiles_of(path, name, f, most=0, scale=.5):
    """Cuts a slide into f. most: stop at this many clean tiles, a random choice; 0 means all of them. Returns tiles kept, tiles with tissue, bytes.
    scale: microns a pixel. Coarser: tiles on a grid 2 or 4 times wider, with tissue if a quarter of their 0.5 tiles have it. Finer: one tile in the middle of
    each 0.5 tissue tile, taken in the same random order as the 0.5 ones."""
    import cv2, readers as e
    cv2.setNumThreads(1); f = Path(f); f.parent.mkdir(parents=True, exist_ok=True); at, xy, got = [0], [], {}
    with e.open_slide(path) as s:
        where, step, mpp = e.tissue_tiles(s, .25)
        if scale > .5: k = round(scale / .5); c = collections.Counter((x // (k * step) * k * step, y // (k * step) * k * step) for x, y in where.tolist()); where = np.array([q for q, v in sorted(c.items()) if v >= k * k / 4], np.int32); step *= k
        elif scale < .5: where = where + step // 4; step //= 2
        level = s.get_best_level_for_downsample(step / e.TILE * 1.01); n = round(step / s.level_downsamples[level])
        order = np.random.default_rng(int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)).permutation(len(where)); side = 6 if n == step else 1; start, end = 0, min(len(where), int(most * 1.05) or len(where))
        while start < end and (not most or len(got) < most):      # a few more than wanted, since some turn out blank or blurred, and then more if that wasn't enough
            blocks = collections.defaultdict(list)                # neighbours are read together, so the slide's own squares are unpacked once
            for k in range(start, end): x, y = map(int, where[order[k]]); blocks[(y // (side * step), x // (side * step)) if side > 1 else k].append((k, x, y))
            for _, q in sorted(blocks.items()):
                x0, y0 = min(x for _, x, _ in q), min(y for _, _, y in q); w, h = (max(x for _, x, _ in q) - x0 + n, max(y for _, _, y in q) - y0 + n) if side > 1 else (n, n); big = np.asarray(e.on_white(s.read_region((x0, y0), level, (w, h))))
                for k, x, y in q:
                    im = big[y - y0:y - y0 + n, x - x0:x - x0 + n]
                    im = cv2.resize(im, (e.TILE, e.TILE), interpolation=cv2.INTER_AREA) if n != e.TILE else np.ascontiguousarray(im)
                    if e.clean(im): got[k] = (cv2.imencode(".jpg", im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes(), x, y)
            start, end = end, min(len(where), end + max(200, most // 20))
    if not got: raise ValueError("no clean tiles")
    with open(f"{f}.part", "wb") as o:
        for k in sorted(got)[:most or None]: b, x, y = got[k]; o.write(b); at.append(at[-1] + len(b)); xy.append((x, y))
    put(f.with_suffix(".npz"), lambda p: np.savez(open(p, "wb"), at=np.array(at, np.int64), xy=np.array(xy, np.int32), step=step, mpp=mpp, found=len(where), scale=scale)); os.replace(f"{f}.part", f); return len(xy), len(where), at[-1]


def cut_views(path, r, s, out, most):
    """Cuts one slide into every file that set s makes of it, under out. Gives the tiles and tissue places of all of them, the bytes of the file that names the slide
    (a bundle's list checks that one), and the bytes of all."""
    n = found = b = total = 0
    for v in views(s):
        k, f, size = tiles_of(path, r["slide_id"], Path(out) / f"{name(v, r)}.jpgs", ZOOM[v][1] if v in ZOOM else most, ZOOM.get(v, (.5,))[0])
        n, found, b, total = n + k, found + f, size if name(v, r) == name(s, r) else b, total + size
    return n, found, b, total


def one(job):
    import readers as e
    r, room, most, s = job; f = OUT / f"{name(s, r)}.jpgs"; files = [OUT / f"{name(v, r)}.jpgs" for v in views(s)]
    if all(whole(q, trimmed=True) for q in files): return f.stem, ""
    if shutil.disk_usage(".").free < room: return f.stem, "NoRoom"
    Path("bundle/slides_tmp").mkdir(parents=True, exist_ok=True); d, t0 = Path(tempfile.mkdtemp(dir="bundle/slides_tmp")), time.time()
    try:
        path, size = e.fetch(r["url"], d); t1, c0 = time.time(), time.process_time(); n, found, b, _ = cut_views(path, r, s, OUT, most)
        print(f"{f.stem}: {n} tiles of {found}, {b / 1e6:.0f} MB, slide {size / 1e9:.2f} GB in {t1 - t0:.0f} s, cut in {time.time() - t1:.0f} s, processor {time.process_time() - c0:.0f} s", flush=True); return f.stem, ""
    except Exception as x: print(f"{f.stem}: {type(x).__name__}: {x}"[:300], flush=True); return f.stem, type(x).__name__
    finally: shutil.rmtree(d, ignore_errors=True); [Path(f"{q}.part").unlink(missing_ok=True) for q in files]


def rows(name):
    """Training and validation slides of these questions. Never a test slide."""
    want = {}
    for t in SETS[name]:
        for r in csv.DictReader(open(f"tasks/{t}.csv", encoding="utf-8")):
            if r["split"] in ("train", "validation"): want[r["dataset"], r["slide_id"]] = r
    if name == "full-breast": from cut import breast; url = {("tcga_brca", r["slide"]): r["url"] for r in breast()}
    else: url = {(r["dataset"], r["slide_id"]): r["url"] for r in csv.DictReader(open("data/pathology-slide-tiles/slides.csv", encoding="utf-8"))}
    if lost := [k for k in want if not url.get(k)]: raise SystemExit(f"{len(lost)} slides have no address, for example {lost[0]}")
    return [dict(r, url=url[k]) for k, r in sorted(want.items())]


def cut(a):
    todo = rows(a.set)[:a.limit]; print(f"{a.set}: {len(todo)} slides", flush=True)
    for t in range(3):
        with ProcessPoolExecutor(a.workers) as ex: why = dict(ex.map(one, [(r, a.room, a.most, a.set) for r in todo]))
        bad = {n: w for n, w in why.items() if w}
        if "NoRoom" in bad.values(): raise SystemExit(f"Less than {a.room / 1e9:.0f} GB free, so it stopped. Finished slides are kept. Run the read runs and trim, or free some space, then start it again.")
        if not bad: break
    if len(bad) > .03 * len(todo): raise SystemExit(f"{len(bad)} of {len(todo)} slides failed. Run it again: finished ones are skipped.")
    if not a.limit: ready(a, todo)


def ready(a, todo):
    """Writes the list that tells run.py the set is here: one for each kind of file the set makes (the zooms set: one for each zoom), and its own, written last."""
    bad = [r["slide_id"] for r in todo if not all(whole(OUT / f"{name(v, r)}.jpgs", trimmed=True) for v in views(a.set))]
    if bad: raise SystemExit(f"{len(bad)} of {len(todo)} slides are not here yet, for example {bad[0]}. Run it again: finished ones are skipped.")
    for s in [v for v in views(a.set) if v != a.set] + [a.set]:
        n = collections.Counter(); d = Path("prepared") / s; d.mkdir(parents=True, exist_ok=True)

        def write(p):
            with open(p, "w", newline="") as o:
                w = csv.writer(o); w.writerow(["dataset", "slide", "tiles"])
                for r in todo:
                    f = OUT / f"{name(s, r)}.jpgs"
                    if f.exists(): k = len(Tiles(f)); n["slides"] += 1; n["tiles"] += k; w.writerow([r["dataset"], f.stem, k])
        put(d / "index.csv", write); print(s, "is ready:", dict(n), flush=True)


def get(a):
    """Bundles from a public Hugging Face set: each is checked, unpacked into full/ and deleted."""
    from huggingface_hub import HfApi, hf_hub_download; import tarfile
    api, tmp = HfApi(token=False), Path("bundle/tiles_tmp"); kw = dict(repo_id=a.repo, repo_type="dataset", token=False); names = [n for n in api.list_repo_files(**kw) if n.startswith(f"bundles/{a.set}/") and n.endswith(".json")]; print(len(names), "bundles", flush=True)

    def take(n):
        for k in range(20):
            try: return fetch(n)
            except Exception as x:
                if k == 19: raise
                print(f"{n}: {type(x).__name__}: {x}"[:200] + ". Again in a minute", flush=True); time.sleep(60)

    def fetch(n):
        j = json.loads(Path(hf_hub_download(filename=n, local_dir=tmp, **kw)).read_text()); want = [OUT / f"{s}.jpgs" for s in j["slides"]]
        if all(whole(f, g["bytes"] if f == OUT / f"{k}.jpgs" else None) for k, g in j["slides"].items() for f in files_of(a.set, k)): return      # every file of every slide whole; else the bundle comes again
        if shutil.disk_usage(".").free < a.room + 2 * j["size"]: raise SystemExit(f"Less than {a.room / 1e9:.0f} GB free, so it stopped. What is here is kept.")
        t = Path(hf_hub_download(filename=n[:-5] + ".tar", local_dir=tmp, **kw)); h = hashlib.md5()
        with open(t, "rb") as s:
            while b := s.read(1 << 24): h.update(b)
        if h.hexdigest() != j["md5"]: t.unlink(); raise IOError("wrong checksum")
        with tarfile.open(t) as q: q.extractall(".", members=[m for m in q if m.isfile() and m.name.startswith("full/")], filter="data")
        t.unlink(); print(f"{n}: {len(want)} slides", flush=True)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(a.workers) as ex: list(ex.map(take, names))
    ready(a, rows(a.set))


def trim(a):
    """Only slides that every model has read in full lose tiles, and only after their saved numbers are counted."""
    from safetensors import safe_open
    saved = kept = 0; import readers as e
    if a.set in ZOOM or a.set == ZOOMS: raise SystemExit(f"{a.set} is kept whole")
    wait = [e["name"] for e in json.load(open("experiments.json")) if a.set in e.get("untrimmed", []) and not Path(f"runs/{e['name']}/DONE").exists()]
    if wait and not a.force: raise SystemExit(f"Not trimmed: {len(wait)} unfinished runs still read all tiles of {a.set}: {', '.join(wait)}. Trim once they are finished, or with --force if they are given up.")
    for r in rows(a.set):
        f = OUT / r["dataset"] / f"{e.Image_ok(r['slide_id'])}.jpgs"
        if not f.exists(): continue
        t = Tiles(f); ok = len(t) > KEEP
        for m in ("h-optimus-0", "virchow"):
            q = Path("features-full") / m / r["dataset"] / f"{f.stem}.safetensors"
            if ok: ok = q.exists() and safe_open(q, "pt").get_slice("features").get_shape()[0] == len(t.at) - 1
        if not ok: kept += 1; continue
        size = f.stat().st_size; os.truncate(f, int(t.at[KEEP])); saved += size - int(t.at[KEEP])
    print(f"{saved / 1e9:.0f} GB freed. {kept} slides unchanged: small, trimmed before, or not read by both models yet")


def listing(a):
    """The list that src/vm.py takes its slides from: gcloud storage cp it to gs://BUCKET/lists/SET.csv."""
    import sys; w = csv.writer(sys.stdout); w.writerow(["dataset", "slide_id", "url", "gb"]); w.writerows([r["dataset"], r["slide_id"], r["url"], r.get("gb", "")] for r in rows(a.set))


def count(a):
    for d in sorted(OUT.glob("*")):
        f = [Tiles(q) for q in sorted(d.glob("*.jpgs"))]; print(f"{d.name}: {len(f)} slides, {sum(len(q.at) - 1 for q in f):,} tiles cut, {sum(map(len, f)):,} here, {sum(q.f.stat().st_size for q in f) / 1e9:.1f} GB")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("do", choices=["cut", "get", "trim", "count", "list"]); p.add_argument("set", nargs="?", choices=SETS); p.add_argument("--workers", type=int, default=4); p.add_argument("--limit", type=int); p.add_argument("--most", type=int, default=12000, help="clean tiles of each slide, a random choice. 0: all"); p.add_argument("--repo"); p.add_argument("--room", type=float, default=ROOM); p.add_argument("--force", action="store_true", help="trim: even while runs that read all tiles are unfinished"); a = p.parse_args()
    if a.do != "count" and not a.set: raise SystemExit("Which set? " + ", ".join(SETS))
    dict(cut=cut, get=get, trim=trim, count=count, list=listing)[a.do](a)
