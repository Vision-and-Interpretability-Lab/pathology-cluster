"""Downloads the slide tiles, the label files and the base models, and checks every file's SHA-256. Run by setup.sh on the login machine.
    python src/get_data.py --datasets sorce,tcga_kirc --models h-optimus-0          download what is missing
    python src/get_data.py --datasets sorce,tcga_kirc --models h-optimus-0 --check  only say whether everything is here
The key comes from HF_READ_TOKEN, for this one command. It is never saved and the machine's own Hugging Face login is never used.
"""
import argparse, fnmatch, hashlib, json, os, sys
from pathlib import Path

p = argparse.ArgumentParser(); p.add_argument("--datasets", required=True, help="names, or all"); p.add_argument("--models", default=""); p.add_argument("--check", action="store_true"); a = p.parse_args()
B, TILES, REV = Path("bundle"), "pathology-slide-tiles", "da89ca7e46bf7c4be5111bb5d9333e09f21674bb"      # the labels with the corrected SORCE link
MODELS = {"h-optimus-0": ("bioptimus/H-optimus-0", None), "virchow": ("paige-ai/Virchow", None), "midnight": ("kaiko-ai/midnight", None)}
want = [(TILES, "dataset", REV, B / "pathology-slide-tiles", ["*.csv", "*.md"] + [f"data/*/{d}/*" for d in (["*"] if a.datasets == "all" else a.datasets.split(","))])]
want += [(MODELS[m][0], "model", None, B / "models" / m, ["config.json", "*.safetensors", "pytorch_model.bin", "*.md"]) for m in filter(None, a.models.split(","))]
key = [json.dumps([w[0], w[4]]) for w in want]
have = json.loads((B / "checked.json").read_text()) if (B / "checked.json").exists() else {}
here = lambda k: k in have and all((B / f).exists() and (B / f).stat().st_size == n for f, n in have[k].items())
missing = [(k, w) for k, w in zip(key, want) if not here(k)]
if a.check: sys.exit(3 if missing else 0)
if not missing: sys.exit(print("Data and models are here already."))
token = os.environ.get("HF_READ_TOKEN")
if not token: sys.exit("No key given. The tiles are private and two of the models need accepted terms.")
from huggingface_hub import HfApi, snapshot_download
me = HfApi(token=token).whoami()["name"]      # the tiles are in the account the key belongs to


def sha(f):
    h = hashlib.sha256()
    with open(f, "rb") as s:
        while b := s.read(1 << 22): h.update(b)
    return h.hexdigest()


for k, (repo, kind, rev, to, patterns) in missing:
    if repo == TILES: repo = f"{me}/{repo}"
    info = HfApi(token=token).repo_info(repo, repo_type=kind, revision=rev, files_metadata=True)
    files = [f for f in info.siblings if any(fnmatch.fnmatch(f.rfilename, q) for q in patterns)]
    if kind == "model" and any(f.rfilename.endswith(".safetensors") for f in files): files = [f for f in files if not f.rfilename.endswith(".bin")]
    print(f"-> {repo}: {len(files)} files, {sum(f.size for f in files) / 1e9:.1f} GB", flush=True)
    snapshot_download(repo, repo_type=kind, revision=info.sha, local_dir=to, allow_patterns=[f.rfilename for f in files], token=token)
    print("   checking them", flush=True); ok = {}
    for f in files:
        path = to / f.rfilename
        if path.stat().st_size != f.size or f.lfs and sha(path) != f.lfs.sha256: path.unlink(); sys.exit(f"BAD FILE: {path}. Removed. Run setup again.")
        ok[str(path.relative_to(B))] = f.size
    have[k] = ok; tmp = B / "checked.json.part"; tmp.write_text(json.dumps(have)); os.replace(tmp, B / "checked.json")
    print(f"   all correct, version {info.sha[:8]}")
