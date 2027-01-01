"""Sends finished bundles from the bucket to a Hugging Face set, with its fast transfer (Xet), while other computers still cut.

    python src/push.py --set full-kidney-grade --store gs://BUCKET --repo NAME/REPO        the key comes from HF_TOKEN and needs write access to this one repo only

Skips what is there already, and checks size and SHA-256 on Hugging Face after every upload. With --until-done it ends when every slide of the list has arrived
or nothing new has come for an hour.
"""
import argparse, csv, hashlib, io, json, os, shutil, time
from pathlib import Path
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
from huggingface_hub import HfApi
import readers as e
from vm import Bucket, Folder


def sha(f):
    h = hashlib.sha256()
    with open(f, "rb") as s:
        while b := s.read(1 << 24): h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(); p.add_argument("--set", required=True); p.add_argument("--store", required=True); p.add_argument("--repo", required=True); p.add_argument("--work", default="push"); p.add_argument("--at-once", type=int, default=8); p.add_argument("--until-done", action="store_true"); a = p.parse_args()
    S = Bucket(a.store) if a.store.startswith("gs://") else Folder(a.store); api = HfApi(token=os.environ["HF_TOKEN"]); kw = dict(repo_id=a.repo, repo_type="dataset"); tmp = Path(a.work)
    want = {f"{r['dataset']}/{e.Image_ok(r['slide_id'])}" for r in csv.DictReader(io.StringIO(S.read(f"lists/{a.set}.csv").decode()))}; quiet = time.time(); gb = 0.; t0 = time.time()
    while True:
        there = {x.path: (x.size, x.lfs.sha256 if getattr(x, "lfs", None) else None) for x in api.list_repo_tree(**kw, path_in_repo="", recursive=True) if getattr(x, "size", None) is not None}
        names = sorted(n for n in S.names(f"bundles/{a.set}/") if n.endswith(".json")); new = [n for n in names if n not in there][:a.at_once]
        if new:
            shutil.rmtree(tmp, ignore_errors=True); check = {}
            for n in new:
                j = json.loads(S.read(n))
                for q in (n[:-5] + ".tar", n): f = tmp / q; f.parent.mkdir(parents=True, exist_ok=True); S.fetch(q, f)
                f = tmp / (n[:-5] + ".tar"); check[n[:-5] + ".tar"] = (j["size"], sha(f))
                if f.stat().st_size != j["size"]: raise SystemExit(f"{n}: the bundle has the wrong size")
            api.upload_folder(**kw, folder_path=str(tmp), commit_message=f"{a.set}: {len(new)} bundles"); got = {x.path: (x.size, x.lfs.sha256 if x.lfs else None) for x in api.get_paths_info(**kw, paths=list(check))}
            if bad := [q for q, v in check.items() if got.get(q) != v]: raise SystemExit(f"not the same on Hugging Face: {bad[:3]}")
            gb += sum(v[0] for v in check.values()) / 1e9; quiet = time.time(); print(f"{len(new)} bundles sent and checked, {gb:.0f} GB, {gb * 1000 / (time.time() - t0):.0f} MB/s on average", flush=True); continue
        have = set().union(*(json.loads(S.read(n))["slides"] for n in names)) if names else set()
        if not a.until_done or want <= have or time.time() - quiet > 3600: print(f"{len(have & want)} of {len(want)} slides are on Hugging Face, in {len(names)} bundles", flush=True); return
        time.sleep(60)


if __name__ == "__main__": main()
