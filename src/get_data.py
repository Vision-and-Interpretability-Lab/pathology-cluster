"""Downloads the slide tiles, the label files and the base models, and checks every file's SHA-256. Run by setup.sh on the login machine.
    python src/get_data.py --datasets sorce,tcga_kirc --models h-optimus-0          download what is missing
    python src/get_data.py --datasets sorce,tcga_kirc --models h-optimus-0 --check  only say whether everything is here
    python src/get_data.py --more                                                   the outline, cell and HER2 pictures
The key comes from HF_READ_TOKEN, for this one command. It is never saved and the machine's own Hugging Face login is never used.
"""
import argparse, fnmatch, hashlib, json, os, sys, threading, time
from pathlib import Path

p = argparse.ArgumentParser(); p.add_argument("--datasets", default="", help="names"); p.add_argument("--more", action="store_true"); p.add_argument("--models", default=""); p.add_argument("--check", action="store_true"); a = p.parse_args()
B, TILES, REV = Path("bundle"), "pathology-slide-tiles", "da89ca7e46bf7c4be5111bb5d9333e09f21674bb"      # the labels with the corrected SORCE link
MODELS = {"h-optimus-0": ("bioptimus/H-optimus-0", None), "virchow": ("paige-ai/Virchow", None), "midnight": ("kaiko-ai/midnight", None)}
MORE = {"pathology-outlines": ("2b6bc31a0fd1203f919539b91136705ed06782c2", [f"TCGA-outlines/{c}.zip" for c in ("KIRC", "KIRP", "LGG", "GBM", "LUAD", "LUSC")] + ["PanopTILs/*/rgbs/*.png", "PanopTILs/*/masks/*.png", "SICAPv2/*.zip", "RINGS/*.zip"]),
        "pathology-cells": ("6b794e476062bb78adfa577b1b070b3df5fbcc66", ["NuInsSeg/*.zip", "Mitosis-subtyping/*.zip"]), "pathology-her2": ("d00308685c0c25e7aacbcd474e453a09bde96af5", ["ADEL/*.zip"])}
want = [] if a.more else [(TILES, "dataset", REV, B / "pathology-slide-tiles", q) for q in [["*.csv", "*.md"], *[[f"data/*/{d}/*"] for d in a.datasets.split(",")]]]      # one part for each dataset: run.py starts a run as soon as its parts are recorded as checked
if a.more: want += [(r, "dataset", rev, B / r, q) for r, (rev, q) in MORE.items()]
models = [(MODELS[m][0], "model", None, B / "models" / m, ["config.json", "*.safetensors", "pytorch_model.bin", "*.md"]) for m in filter(None, a.models.split(","))]
step = max(1, (len(want) - 1) // max(1, len(models)))      # a model is one big file, a dataset hundreds of small ones. Mixed, the limit on requests (5,000 in 5 minutes) has time to recover
for k in range(len(models), 0, -1): want.insert(1 + step * k, models[k - 1])
key = [json.dumps([w[0], w[4]]) for w in want]
have = json.loads((B / "checked.json").read_text()) if (B / "checked.json").exists() else {}
here = lambda k: k in have and all((B / f).exists() and (B / f).stat().st_size == n for f, n in have[k].items())
missing = [(k, w) for k, w in zip(key, want) if not here(k)]
if a.check: sys.exit(3 if missing else 0)
if not missing: sys.exit(print("Data and models are here already."))
token = os.environ.get("HF_READ_TOKEN")
if not token: sys.exit("No key given. The tiles are private and two of the models need accepted terms.")
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"      # watch() writes lines for the log instead
os.environ["HF_HUB_DISABLE_XET"] = "1"      # its extra request for each file runs into the limit of 1,000 in 5 minutes, and then it crashes
from huggingface_hub import HfApi, snapshot_download


def patient(ask, tries=30):
    """ask(), again after a minute if Hugging Face's request limit or the connection got in the way. Files that are here already are kept."""
    for k in range(tries):
        try: return ask()
        except Exception as e:
            if k == tries - 1 or getattr(getattr(e, "response", None), "status_code", 0) in (401, 403, 404) or getattr(e, "errno", 0) in (28, 122): raise      # no access, or the disk is full
            print(f"   {type(e).__name__}: {str(e)[:150]}. Going on in a minute", flush=True); time.sleep(60)


def watch(what, files, to, stop, every=20):
    """A line every 20 seconds: how much is here, how fast it comes, how long it will still take."""
    total, seen = sum(f.size for f in files), []
    while True:
        over = stop.wait(every if seen else 0); got = [f.size for f in files if (to / f.rfilename).exists()]; here = sum(got)
        for f in to.glob(".cache/huggingface/download/**/*.incomplete"):
            try: here += f.stat().st_size
            except OSError: pass      # just finished
        seen = (seen + [(time.time(), here)])[-4:]; t, b = seen[-1][0] - seen[0][0], seen[-1][1] - seen[0][1]; speed = b / t if t else 0
        left = f", {speed / 1e6:.1f} MB/s, " + (f"about {(total - here) / speed / 60:.0f} min left" if speed > 1e4 else "nothing arriving right now") if t and here < total else ""
        print(f"   {what}: {len(got)} of {len(files)} files, {here / 1e9:.2f} of {total / 1e9:.2f} GB{left}", flush=True)
        if over: return


me = patient(lambda: HfApi(token=token).whoami()["name"])      # the tiles are in the account the key belongs to


def sha(f):
    h = hashlib.sha256()
    with open(f, "rb") as s:
        while b := s.read(1 << 22): h.update(b)
    return h.hexdigest()


def part(k, repo, kind, rev, to, patterns):
    if repo == TILES or repo in MORE: repo = f"{me}/{repo}"
    info = patient(lambda: HfApi(token=token).repo_info(repo, repo_type=kind, revision=rev, files_metadata=True))
    files = [f for f in info.siblings if any(fnmatch.fnmatch(f.rfilename, q) for q in patterns)]
    if kind == "model" and any(f.rfilename.endswith(".safetensors") for f in files): files = [f for f in files if not f.rfilename.endswith(".bin")]
    if not files: sys.exit(f"{repo}: none of the expected files are there")
    print(f"-> {repo}: {len(files)} files, {sum(f.size for f in files) / 1e9:.1f} GB", flush=True)
    what = patterns[0].split("/")[2] if repo.endswith(TILES) and "/" in patterns[0] else repo.split("/")[1]; t0, stop = time.time(), threading.Event(); log = threading.Thread(target=watch, args=(what, files, to, stop), daemon=True); log.start()
    try: patient(lambda: snapshot_download(repo, repo_type=kind, revision=info.sha, local_dir=to, allow_patterns=[f.rfilename for f in files], token=token))
    finally: stop.set(); log.join()
    print(f"   {what}: downloaded in {(time.time() - t0) / 60:.1f} min, checking every file", flush=True); ok = {}
    for f in files:
        path = to / f.rfilename
        if path.stat().st_size != f.size or f.lfs and sha(path) != f.lfs.sha256: path.unlink(); sys.exit(f"BAD FILE: {path}. Removed. Run setup again.")
        ok[str(path.relative_to(B))] = f.size
    have[k] = ok; tmp = B / "checked.json.part"; tmp.write_text(json.dumps(have)); os.replace(tmp, B / "checked.json")
    print(f"   {what}: all correct, its runs can start. Version {info.sha[:8]}", flush=True)


if not (B / "plain").exists():      # half files from the other way of downloading have gaps
    for f in B.glob("**/.cache/huggingface/download/**/*.incomplete"): f.unlink()
    B.mkdir(exist_ok=True); (B / "plain").touch()
bad = []
for k, w in missing:      # one part not working out must not hold up the others
    try: part(k, *w)
    except (Exception, SystemExit) as e: bad.append(w[0]); print(f"   NOT DOWNLOADED: {w[0]} {w[4][0]}: {type(e).__name__}: {e}", flush=True)
if bad: sys.exit(f"{len(bad)} parts are missing: {', '.join(bad)}")
