"""Cuts slides on several rented computers at once. Each runs this same command; they share one private bucket and take slides from one list, so none is done twice.

    python src/vm.py --set full-kidney-grade --store gs://BUCKET --down 4 --workers 16

Three things go on side by side: aria2c downloads slides, each in many pieces at once; the processors cut the ones that have arrived; and finished slides are packed
into bundles of about 4 GB, which go to the bucket. No key is needed for the slides, and none of ours is ever on these computers.
In the bucket: lists/SET.csv (dataset, slide_id, url, gb), claims/, bundles/SET/*.tar with a .json each (size, MD5, what is inside), machines/*.json (how it goes).
"""
import argparse, csv, hashlib, io, json, os, queue, re, shutil, socket, subprocess, tarfile, tempfile, threading, time, urllib.parse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import requests
import readers as e
from full import cut_views, name as slide_name      # name: a local of send() below

STALE = 2.5 * 3600      # a slide that someone took this long ago without delivering is free again


class Bucket:
    def __init__(self, at): from google.cloud import storage; self.b = storage.Client().bucket(at[5:].strip("/"))
    def names(self, p): return {b.name: b.time_created.timestamp() for b in self.b.list_blobs(prefix=p)}
    def read(self, n): return self.b.blob(n).download_as_bytes()
    def write(self, n, b): self.b.blob(n).upload_from_string(b)
    def send(self, n, f): self.b.blob(n, chunk_size=1 << 26).upload_from_filename(str(f), timeout=900, checksum="md5")
    def fetch(self, n, f): self.b.blob(n).download_to_filename(str(f), timeout=900)
    def drop(self, n):
        try: self.b.blob(n).delete()
        except Exception: pass
    def claim(self, n):
        from google.api_core.exceptions import PreconditionFailed
        try: self.b.blob(n).upload_from_string(b"", if_generation_match=0); return True
        except PreconditionFailed: return False


class Folder:
    """The same with a plain folder, for testing."""
    def __init__(self, at): self.d = Path(at)
    def names(self, p): return {f.relative_to(self.d).as_posix(): f.stat().st_mtime for f in self.d.rglob("*") if f.is_file() and f.relative_to(self.d).as_posix().startswith(p)}
    def read(self, n): return (self.d / n).read_bytes()
    def write(self, n, b): (self.d / n).parent.mkdir(parents=True, exist_ok=True); (self.d / n).write_bytes(b if isinstance(b, bytes) else b.encode())
    def send(self, n, f): (self.d / n).parent.mkdir(parents=True, exist_ok=True); shutil.copy(f, self.d / n)
    def fetch(self, n, f): shutil.copy(self.d / n, f)
    def drop(self, n): (self.d / n).unlink(missing_ok=True)
    def claim(self, n):
        (self.d / n).parent.mkdir(parents=True, exist_ok=True)
        try: os.close(os.open(self.d / n, os.O_CREAT | os.O_EXCL)); return True
        except FileExistsError: return False


def keys(url):
    """The files of a slide that is a folder in a public Amazon bucket."""
    bucket, prefix = url[5:].rstrip("*").split("/", 1); base, out, more = f"https://{bucket}.s3.amazonaws.com/", [], None
    while True:
        for k in range(6):
            try: x = requests.get(base, params={"list-type": 2, "prefix": prefix, **({"continuation-token": more} if more else {})}, timeout=60); x.raise_for_status(); break
            except requests.RequestException:
                if k == 5: raise
                time.sleep(3 * 2 ** k)
        out += [base + urllib.parse.quote(q) for q in re.findall(r"<Key>(.*?)</Key>", x.text)]; m = re.search(r"<NextContinuationToken>(.*?)<", x.text)
        if not m: break
        more = m[1]
    if not out: raise IOError("nothing at this address")
    return out


def download(r, d, pieces):
    """aria2c, each file in several pieces at once. An archive that drops or refuses connections makes it stop, so it is started again and goes on where it was.
    Only tries that brought nothing new count, and only eight of those in a row end it."""
    many = r["url"].startswith("s3://"); todo = keys(r["url"]) if many else [r["url"]]; names = [f"{i}.dcm" for i in range(len(todo))] if many else [e.Image_ok(os.path.basename(urllib.parse.urlparse(r["url"]).path)) or "slide"]
    size = lambda: sum(f.stat().st_blocks * 512 for f in d.rglob("*") if f.is_file()); idle, have = 0, 0; t0 = time.time()
    while True:
        p = subprocess.run(["aria2c", "-i", "-", "-d", str(d), "-j", "8", "-x", str(pieces), "-s", str(pieces), "-k", "8M", "--continue=true", "--auto-save-interval=5", "--file-allocation=none", "--max-tries=8", "--retry-wait=10", "--timeout=60", "--console-log-level=error", "--summary-interval=0", "--download-result=hide", "--auto-file-renaming=false", "--allow-overwrite=true"],
                           input="".join(f"{u}\n  out={n}\n" for u, n in zip(todo, names)), text=True, capture_output=True, timeout=7200)
        if not p.returncode: break
        now = size(); idle = 0 if now > have + 1e7 else idle + 1; have = max(have, now); why = f"aria2c {p.returncode}: {' '.join((p.stdout + p.stderr).split())[-160:]}"
        if idle >= 8 or time.time() - t0 > 7200: raise IOError(why)
        print(f"{r['dataset']}/{r['slide_id']}: dropped at {now / 1e9:.1f} GB, going on. {why}", flush=True); time.sleep(min(120, 10 * 2 ** idle))
    if not many: return d / names[0]
    import openslide
    for n in names:                                               # any level opens the whole slide
        try: openslide.OpenSlide(str(d / n)).close(); return d / n
        except openslide.OpenSlideError: pass
    e.DicomSlide(d).close(); return d


def side_by_side(rows):
    """Big slides first, and the sources mixed, so one slow archive doesn't leave the processors waiting."""
    out = []
    for d in {r["dataset"] for r in rows}: q = sorted((r for r in rows if r["dataset"] == d), key=lambda r: -float(r["gb"] or 0)); out += [((i + .5) / len(q), d, i, r) for i, r in enumerate(q)]
    return [x[3] for x in sorted(out, key=lambda x: x[:3])]


def cut(path, r, d, most, s):
    t, c = time.time(), time.process_time()
    try: n, found, b, total = cut_views(path, r, s, Path(d) / "out", most); return dict(tiles=n, found=found, bytes=b, **({"all": total} if total != b else {}), sec=round(time.time() - t), cpu=round(time.process_time() - c))
    except Exception as x: return dict(why=f"{type(x).__name__}: {x}"[:300])


def main():
    p = argparse.ArgumentParser(); p.add_argument("--set", required=True); p.add_argument("--store", required=True); p.add_argument("--down", type=int, default=4, help="slides arriving at once"); p.add_argument("--slow", type=int, default=2, help="of those, at most this many from an archive's own server, so that the fast Amazon ones don't wait for it"); p.add_argument("--pieces", type=int, default=4); p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--most", type=int, default=12000); p.add_argument("--bundle", type=float, default=4e9); p.add_argument("--work", default="work"); p.add_argument("--room", type=float, default=30e9); p.add_argument("--limit", type=int); a = p.parse_args()
    S = Bucket(a.store) if a.store.startswith("gs://") else Folder(a.store); me = f"{socket.gethostname()}-{os.getpid()}"; work = Path(a.work); shutil.rmtree(work, ignore_errors=True); work.mkdir(parents=True)
    R = {slide_name(a.set, r): r for r in side_by_side(list(csv.DictReader(io.StringIO(S.read(f"lists/{a.set}.csv").decode()))))}; R = dict(list(R.items())[:a.limit])
    lock, seen = threading.Lock(), {}; stat = dict(machine=me, set=a.set, got=0, got_gb=0., cut=0, tiles=0, sent=0, sent_gb=0., cpu=0, failed={}, began=time.time(), end=False); ready, packed = queue.Queue(a.workers), queue.Queue(); claim = lambda k: f"claims/{a.set}/{k}"

    def delivered():
        for n in S.names(f"bundles/{a.set}/"):
            if n.endswith(".json") and n not in seen: seen[n] = set(json.loads(S.read(n))["slides"])
        return set().union(*seen.values()) if seen else set()

    def next_one():
        """A slide that nobody has taken. None when all are delivered or being done by someone, "" when only slides from a busy archive are left."""
        with lock:
            if not todo or time.time() - todo_at[0] > 300:
                old, done = S.names(f"claims/{a.set}/"), delivered(); todo[:] = []; todo_at[0] = time.time()
                for k in R:
                    if k in done or stat["failed"].get(k, [0])[0] >= 3: continue
                    t = old.get(claim(k))
                    if t and time.time() - t > STALE: S.drop(claim(k)); t = None
                    if not t: todo.append(k)
            for k in list(todo):
                if slow(k) and busy[0] >= a.slow: continue
                todo.remove(k)
                if S.claim(claim(k)): busy[0] += slow(k); return k
            return "" if todo else None
    todo, todo_at, busy, slow = [], [0.], [0], lambda k: not R[k]["url"].startswith("s3://")

    def failed(k, why): stat["failed"][k] = [stat["failed"].get(k, [0])[0] + 1, why]; print(k, why, flush=True); S.drop(claim(k))

    def get():
        while True:
            while shutil.disk_usage(work).free < a.room: time.sleep(10)
            k = next_one()
            if k is None: return
            if not k: time.sleep(5); continue
            d = Path(tempfile.mkdtemp(dir=work))
            try: path = download(R[k], d, a.pieces); size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
            except Exception as x: shutil.rmtree(d, ignore_errors=True); failed(k, f"{type(x).__name__}: {x}"[:300]); time.sleep(5); continue
            finally:
                with lock: busy[0] -= slow(k)
            stat["got"] += 1; stat["got_gb"] += size / 1e9; ready.put((k, path, d))      # waits here when the processors are behind

    def pack():
        """Finished slides, 4 GB at a time. The .json comes after the .tar, so a bundle counts only once it is whole."""
        n, now, size = 0, [], 0

        def send():
            nonlocal n, now, size
            if not now: return
            f = work / "bundle.tar"; name = f"bundles/{a.set}/{me}-{n:04d}"
            with tarfile.open(f, "w") as t:
                for k, d, _ in now:
                    for q in sorted((d / "out").rglob("*.*")): t.add(q, f"full/{q.relative_to(d / 'out').as_posix()}")
            h = hashlib.md5()
            with open(f, "rb") as s:
                while b := s.read(1 << 24): h.update(b)
            for i in range(6):
                try: S.send(f"{name}.tar", f); S.write(f"{name}.json", json.dumps(dict(size=f.stat().st_size, md5=h.hexdigest(), slides={k: g for k, _, g in now}))); break
                except Exception as x:
                    print("sending:", type(x).__name__, str(x)[:200], flush=True)
                    if i == 5: raise
                    time.sleep(10 * 2 ** i)
            stat["sent"] += len(now); stat["sent_gb"] += f.stat().st_size / 1e9; f.unlink(); [shutil.rmtree(d, ignore_errors=True) for _, d, _ in now]; n += 1; now, size = [], 0
        while (x := packed.get()) is not None:
            now.append(x); size += x[2].get("all", x[2]["bytes"])      # all: the zooms set's three files of a slide
            if size >= a.bundle: send()
        send()

    def tell():
        rx0, t0 = 0, time.time()
        while True:
            try: rx = sum(int(l.split()[1]) for l in open("/proc/net/dev").readlines()[2:] if not l.strip().startswith("lo"))
            except (OSError, ValueError): rx = 0
            s = dict(stat, now=time.time(), waiting=ready.qsize(), load=os.getloadavg()[0], free_gb=round(shutil.disk_usage(work).free / 1e9), mb_s=round((rx - rx0) / 1e6 / max(1, time.time() - t0)) if rx0 else 0); rx0, t0 = rx, time.time()
            try: S.write(f"machines/{a.set}/{me}.json", json.dumps(s)); print({k: round(v, 1) if isinstance(v, float) else v for k, v in s.items() if k not in ("began", "now", "failed", "machine", "set")}, flush=True)
            except Exception as x: print("status:", type(x).__name__, flush=True)
            if stat["end"]: return
            time.sleep(60)
    teller = threading.Thread(target=tell, daemon=True); teller.start(); packer = threading.Thread(target=pack); packer.start(); free = threading.Semaphore(a.workers)
    with ProcessPoolExecutor(a.workers) as ex:
        for again in range(3):                                    # again: slides that failed, or that a stopped computer never delivered
            left = [threading.Thread(target=get) for _ in range(a.down)]; [t.start() for t in left]; jobs = []
            while any(t.is_alive() for t in left) or not ready.empty():
                try: k, path, d = ready.get(timeout=2)
                except queue.Empty: continue
                free.acquire(); j = ex.submit(cut, path, R[k], d, a.most, a.set); jobs.append(j)

                def over(j, k=k, d=d, path=path):
                    free.release(); g = dict(why=f"{type(j.exception()).__name__}") if j.exception() else j.result()
                    if "why" in g: shutil.rmtree(d, ignore_errors=True); return failed(k, g["why"])
                    for q in d.iterdir():                         # the slide itself goes at once
                        if q.name != "out": shutil.rmtree(q) if q.is_dir() else q.unlink()
                    stat["cut"] += 1; stat["tiles"] += g["tiles"]; stat["cpu"] += g["cpu"]; packed.put((k, d, g))
                j.add_done_callback(over)
            [j.exception() for j in jobs]; time.sleep(1); todo[:] = []
    packed.put(None); packer.join(); stat["end"] = True; S.write(f"machines/{a.set}/{me}.json", json.dumps(dict(stat, now=time.time()))); print("finished", json.dumps({k: v for k, v in stat.items() if k != "failed"}), "failed", stat["failed"], flush=True)


if __name__ == "__main__": main()
