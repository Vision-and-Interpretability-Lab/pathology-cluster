"""Uploads runs/ to Hugging Face: scores, logs and trained weights. Called by slurm.sh and run.py.
    python hf_upload.py setup   once: creates the repo and remembers its name
    python hf_upload.py all     everything that is new or changed, then compares the repo with this folder
    python hf_upload.py backup  on the login machine: like due, but only while the last upload failed
    python hf_upload.py due     only runs that finished, or passed a 10th step, since their last upload
The key is HF_TOKEN, set by slurm.sh and passed to the jobs by Slurm. Without it nothing is uploaded: a login saved on the
machine is never used. Repo: Vail-Holos/pathology-runs, private, or HF_REPO=name/repo. Tiles and tile numbers are never uploaded. Each run folder holds its own copy of the patient table, which is, so that repo stays private.
In uploaded text the folder and user names of this machine are replaced.
"""
import fcntl, getpass, glob, json, os, shutil, subprocess, sys, tempfile, time

ROOT = os.path.dirname(os.path.abspath(__file__))
RUNS = f"{ROOT}/runs"
REPO = "Vail-Holos/pathology-runs"
HF = f"{RUNS}/.hf"
SKIP = (".part", ".tmp", "lock", "alive.json", "progress.json", "hf.log")


def load(p, default):
    try:
        with open(p) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def save(p, x):
    tmp = f"{p}.{os.uname().nodename}.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(x, f, indent=1)
    os.replace(tmp, p)


def say(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


def local():
    """{path in the repo: (size, mtime)} of everything worth keeping."""
    out = {}
    for p in glob.glob(f"{RUNS}/**", recursive=True):   # leaves out hidden folders such as .hf
        if os.path.isfile(p) and not p.endswith(SKIP):
            s = os.stat(p)
            out[os.path.relpath(p, RUNS)] = [s.st_size, s.st_mtime_ns]
    return out


def step_of(run):
    """Changes when the run passes a step."""
    d = f"{RUNS}/{run}"
    try:
        with open(f"{d}/log.jsonl") as f:
            ep = json.loads(f.read().strip().split("\n")[-1])["ep"] + 1
    except (OSError, ValueError, IndexError):
        return None
    return [ep // 10 * 10, *["finished"] * os.path.exists(f"{d}/DONE")]


def upload(api, repo, files, now, msg):
    """One commit. Checkpoints go in as hard links (they are only ever replaced, never rewritten), text as a cleaned copy."""
    user, home = getpass.getuser(), os.path.expanduser("~")
    with tempfile.TemporaryDirectory(dir=HF) as t:
        for f in files:
            src, dst = f"{RUNS}/{f}", f"{t}/{f}"
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if f.endswith((".json", ".jsonl", ".log", ".txt", ".csv")):
                with open(src, errors="replace") as a, open(dst, "w") as b:
                    b.write(a.read().replace(ROOT, ".").replace(home, "~").replace(user, "user"))
            else:
                try:
                    os.link(src, dst)
                except OSError:
                    shutil.copy(src, dst)
        with open(f"{t}/scores.txt", "w") as b:
            b.write(subprocess.run([sys.executable, f"{ROOT}/dash.py", "--once"], capture_output=True, text=True).stdout.replace(user, "user"))
        with open(f"{t}/README.md", "w") as b:   # the repo's front page: which folder is which experiment
            b.write("# Pathology training runs\n\nValidation scores only, no outside test: `scores.txt` and `compare.csv`.\n\n| Run | What it is |\n|---|---|\n" +
                    "".join(f"| `{e['name']}` | {e['about']} |\n" for e in load(f"{ROOT}/experiments.json", [])))
        api.upload_folder(repo_id=repo, folder_path=t, commit_message=msg)
    up = load(f"{HF}/uploaded.json", {})
    up.update({f: now[f] for f in files})
    save(f"{HF}/uploaded.json", up)


def main(mode):
    from huggingface_hub import HfApi
    key = os.environ.get("HF_TOKEN")
    if not key:
        sys.exit("No key, so nothing is uploaded. Run: bash slurm.sh upload")
    os.makedirs(HF, exist_ok=True)
    api = HfApi(token=key)
    if mode == "setup":
        repo = os.environ.get("HF_REPO") or REPO
        try:
            api.create_repo(repo, private=True, exist_ok=True)
        except Exception as e:
            sys.exit(f"Can't create or open {repo}. Does the key have write access there?\n{e}")
        if not api.model_info(repo).private and os.environ.get("ALLOW_PUBLIC") != "1":
            sys.exit(f"{repo} already exists and is public. Nothing was uploaded. Use another name with HF_REPO, or ALLOW_PUBLIC=1 if that is meant.")
        old = load(f"{HF}/config.json", {}).get("repo")
        if old != repo:   # another repo starts from nothing
            for f in ("uploaded.json", "steps.json"):
                if os.path.exists(f"{HF}/{f}"):
                    os.remove(f"{HF}/{f}")
        save(f"{HF}/config.json", dict(repo=repo))
        print(f"Uploads go to https://huggingface.co/{repo}")
        return
    repo = load(f"{HF}/config.json", {}).get("repo")
    if not repo:
        sys.exit("Not set up. Run: bash slurm.sh upload")
    if mode == "backup":
        if load(f"{HF}/status.json", {}).get("ok", True):
            return
        mode = "due"
    last = load(f"{HF}/status.json", {})
    if mode == "due" and last.get("ok") and 0 <= time.time() - last.get("t", 0) < 300:   # at most every 5 minutes, for the same reason
        return
    lock = open(f"{HF}/lock", "w")   # one upload at a time; the periodic one just comes back later
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | (fcntl.LOCK_NB if mode == "due" else 0))
    except BlockingIOError:
        return
    except OSError:   # a file system without locks
        pass

    runs = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(f"{RUNS}/*/log.jsonl"))
    steps, done = {r: step_of(r) for r in runs}, load(f"{HF}/steps.json", {})
    if mode == "due":
        runs = [r for r in runs if steps[r] and steps[r] != done.get(r)]
        if not runs:
            return
    subprocess.run([sys.executable, f"{ROOT}/compare.py"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([sys.executable, f"{ROOT}/cluster_status.py", "results saved: " + ", ".join(runs)])
    now, up = local(), load(f"{HF}/uploaded.json", {})
    new = [f for f in now if now[f] != up.get(f)]
    small = [f for f in new if not f.endswith((".pt", ".npy")) and (mode == "all" or "/" not in f or f.split("/")[0] in runs)]
    if small:   # first, so the scores are safe within seconds
        say(f"uploading scores and logs: {len(small)} files")
        upload(api, repo, small, now, f"scores and logs of {len(runs)} runs")
    packs, size = [[[], []]], 0   # many runs in one commit, up to 5 GB: Hugging Face takes about 128 commits an hour, then makes everyone wait for an hour
    for r in runs:
        big = [f for f in new if f.endswith((".pt", ".npy")) and f.startswith(r + "/")]
        if packs[-1][1] and size + sum(now[f][0] for f in big) > 5e9:
            packs, size = packs + [[[], []]], 0
        packs[-1][0].append(r)
        packs[-1][1] += big
        size += sum(now[f][0] for f in big)
    for rs, big in packs:
        if big:
            say(f"uploading weights of {len(rs)} runs: {len(big)} files, {sum(now[f][0] for f in big) / 1e9:.1f} GB")
            upload(api, repo, big, now, f"weights of {len(rs)} runs: " + ", ".join(rs[:8]) + (", ..." if len(rs) > 8 else ""))
        done = load(f"{HF}/steps.json", {})
        done.update({r: steps[r] for r in rs if steps.get(r)})
        save(f"{HF}/steps.json", done)
        say(f"uploaded: {', '.join(rs)}" if rs else "nothing new to upload")
    if mode == "all":
        there = {f.path: f.size for f in api.list_repo_tree(repo, recursive=True) if hasattr(f, "size")}
        bad = [f for f in now if f not in there or f.endswith(".pt") and there[f] != now[f][0]]
        if bad:
            raise RuntimeError(f"not complete, {len(bad)} files are missing or differ: {', '.join(bad[:5])}")
        say(f"ALL UPLOADED AND CHECKED: {len(now)} files, {sum(v[0] for v in now.values()) / 1e9:.1f} GB")
        print(f"https://huggingface.co/{repo}")
    save(f"{HF}/status.json", dict(t=time.time(), ok=True))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    try:
        main(mode)
    except KeyboardInterrupt:
        sys.exit("\nStopped. Run it again to continue.")
    except Exception as e:   # a failed upload must be visible, and never reaches the training
        if os.path.isdir(HF):
            save(f"{HF}/status.json", dict(t=time.time(), ok=False, host=os.uname().nodename, error=f"{type(e).__name__}: {str(e).strip()[:200]}"))
        say(f"UPLOAD FAILED: {type(e).__name__}: {str(e).strip()[:600]}")
        sys.exit(1)
