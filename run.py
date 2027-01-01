"""Runs the queue on every GPU PyTorch can see, one run per GPU. Started by slurm_job.sh.

The runs, their names and what they are: experiments.json. A killed or timed-out run continues where it stopped, and a finished one is never
repeated. A run with "needs" waits for those runs, and is given up if one of them is. Only training and validation: no outside test, ever.
    python run.py NAME+NAME...          these runs or groups
    python run.py --plan [NAME ...]     only say what would run
    python run.py --sets NAME ...       the picture sets these runs still need
"""
import fcntl, json, os, subprocess, sys, threading, time, urllib.error, urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
RUNS = f"{ROOT}/runs"
EXP = json.load(open(f"{ROOT}/experiments.json"))
JOBS = {e["name"]: e for e in EXP}
HF_RUNS = "Vail-Holos/pathology-runs"
MAX_FAILS = 3
assert len(JOBS) == len(EXP) and all(n in JOBS for e in EXP for n in e["needs"]), "experiments.json: a name is used twice, or a run needs one that isn't there"
mutex, running, given_up, told = threading.Lock(), set(), set(), set()
done = lambda n: os.path.exists(f"{RUNS}/{n}/DONE")


def chosen(names):
    """Runs of these names and groups, those that others need first."""
    out = [e["name"] for n in names for e in EXP if n in ("all", e["name"], e["group"])]
    return sorted(dict.fromkeys(out), key=lambda n: not any(n in JOBS[m]["needs"] for m in out))


def wanted(do):
    """What a job should run: what it was started with, plus what `slurm.sh start` added while it waited."""
    try:
        do += "+" + "+".join(open(f"{RUNS}/added.txt").read().split())
    except OSError:
        pass
    return chosen(do.split("+"))


def unprepared(n):
    return [s for s in JOBS[n].get("sets", []) if not os.path.exists(f"{ROOT}/prepared/{s}/index.csv")]


def command(n, out=None):
    return [sys.executable, f"src/{JOBS[n]['script']}", *(["fit"] if JOBS[n]["script"] == "train_heads.py" else []), *JOBS[n]["flags"].split(),
            "--run" if JOBS[n]["script"] == "embed.py" else "--out", out or f"runs/{n}"]


def say(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


def gpus():
    """[(id for CUDA_VISIBLE_DEVICES, name, GiB)], asked in a child process so this one never holds GPU memory."""
    code = ("import torch, json; print('GPUS' + json.dumps([[torch.cuda.get_device_name(i), "
            "torch.cuda.get_device_properties(i).total_memory / 2**30] for i in range(torch.cuda.device_count())]))")
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    out = [l for l in p.stdout.splitlines() if l.startswith("GPUS")]
    found = json.loads(out[0][4:]) if out else []
    if not found:
        sys.exit("PyTorch can't see a GPU. Run: bash slurm.sh gpu\n" + p.stderr[-1500:])
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    ids = [x.strip() for x in vis.split(",")] if vis else [str(i) for i in range(len(found))]
    return [(i, n, m) for i, (n, m) in zip(ids, found)]


def state(n, **kw):
    with open(f"{RUNS}/{n}/state.tmp", "w") as f:
        json.dump(dict(kw, desc=JOBS[n]["about"], t=time.time(), host=os.uname().nodename), f)
    os.replace(f"{RUNS}/{n}/state.tmp", f"{RUNS}/{n}/state.json")


def do(n, gpu):
    drop = ("RANK", "WORLD_SIZE", "LOCAL_RANK", "HF_TOKEN", "HF_READ_TOKEN")   # a cluster may set the first three; training never needs a key
    env = {k: v for k, v in os.environ.items() if k not in drop}
    state(n, status="training", gpu=gpu)
    with open(f"{RUNS}/{n}/train.log", "a") as f:
        f.write(f"\n+ {' '.join(command(n))}\n")
        f.flush()
        rc = subprocess.run(command(n), cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                            env=dict(env, CUDA_VISIBLE_DEVICES=gpu, PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="8")).returncode
    return rc == 0 and done(n)


def waits(n, names):
    """True while it can't start because of another run. Gives it up if that one gave up or won't be run."""
    for g in JOBS[n]["needs"]:
        if done(g):
            continue
        lost = g in given_up or g not in names
        if lost or n not in told:
            say(f"{n} " + (f"given up: {g} is not finished" if lost else f"waits for {g}"))
            os.makedirs(f"{RUNS}/{n}", exist_ok=True)
            state(n, status="failed" if lost else "waiting")
            told.add(n)
        if lost:
            given_up.add(n)
        return True
    return False


def take(names):
    """The first run that can start now, with its lock held; None if there is none."""
    with mutex:
        for n in names:
            if n in running or n in given_up or done(n) or waits(n, names):
                continue
            os.makedirs(f"{RUNS}/{n}", exist_ok=True)
            f = open(f"{RUNS}/{n}/lock", "w")
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:   # another run.py (a second allocation) has it
                f.close()
                continue
            except OSError:   # a file system without locks
                pass
            running.add(n)
            return n, f
    return None


def heartbeat():
    """For dash.py, which may run on another machine (the login machine)."""
    while True:
        with open(f"{RUNS}/alive.tmp", "w") as f:
            json.dump(dict(t=time.time(), host=os.uname().nodename), f)
        os.replace(f"{RUNS}/alive.tmp", f"{RUNS}/alive.json")
        time.sleep(15)


def uploader(mode="due"):
    """hf_upload.py in its own process, so a slow or failed upload never touches the training. "due" runs for as long as the queue does."""
    while os.environ.get("HF_TOKEN") and os.path.exists(f"{RUNS}/.hf/config.json"):
        with open(f"{RUNS}/hf.log", "a") as f:
            subprocess.run([sys.executable, f"{ROOT}/hf_upload.py", mode], stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        if mode != "due":
            return
        time.sleep(60)


def page():
    """If the login machine stops updating the live page, this machine steps in. Clocks aren't compared: only whether the last update changed."""
    last = None
    while os.path.exists(f"{RUNS}/page_repo.json"):
        time.sleep(900)
        try:
            now = open(f"{RUNS}/page_state.json").read()
        except OSError:
            now = None
        if now == last:
            subprocess.run([sys.executable, f"{ROOT}/page.py", "once"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
        last = now


def worker(gpu, name, gib, names, fails):
    while True:
        t = take(names)
        if t is None:
            if all(done(n) or n in given_up for n in names):
                return
            time.sleep(5)
            continue
        n, lock = t
        say(f"GPU {gpu}: {n}")
        try:
            ok = do(n, gpu)
        except Exception as e:   # a full disk, a missing file: count it, keep the other GPUs going
            ok = False
            say(f"{n}: {type(e).__name__}: {e}")
        with mutex:
            if ok:
                say(f"GPU {gpu}: {n} finished")
                state(n, status="finished")
            else:
                fails[n] = fails.get(n, 0) + 1
                say(f"{n} FAILED ({fails[n]} of {MAX_FAILS}), see: bash slurm.sh log {n}")
                if fails[n] >= MAX_FAILS:
                    given_up.add(n)
                state(n, status="failed" if n in given_up else "retrying")
            running.discard(n)
        lock.close()


def on_hf(n):
    """Files of a run on Hugging Face; [] if none, None if it can't be checked."""
    try:
        repo = json.load(open(f"{RUNS}/.hf/config.json"))["repo"]
    except (OSError, ValueError, KeyError):
        repo = HF_RUNS
    key = os.environ.get("HF_TOKEN")   # the results repo is private
    try:
        q = urllib.request.Request(f"https://huggingface.co/api/models/{repo}/tree/main/{n}", headers={"Authorization": f"Bearer {key}"} if key else {})
        with urllib.request.urlopen(q, timeout=15) as r:
            return [os.path.basename(f["path"]) for f in json.load(r)]
    except urllib.error.HTTPError as e:
        return [] if e.code == 404 else None
    except (OSError, ValueError):
        return None


def plan(names):
    """For slurm.sh start: checks the names, leaves out what is finished here or on Hugging Face, prints the rest for the job."""
    note = lambda *a: print(*a, file=sys.stderr)
    groups = list(dict.fromkeys(e["group"] for e in EXP))
    wrong = [n for n in names if n not in [*JOBS, *groups, "all"]]
    if wrong or not names:
        sys.exit((f"No run called {', '.join(wrong)}. " if wrong else "Say which runs. ") + "Groups:\n  " + "\n  ".join(groups) + "\nNames:\n  " + "\n  ".join(JOBS))
    go, unchecked = [], False
    for n in chosen(names):
        if unprepared(n):
            note(f"  LATER  {n:<36} its pictures are not here yet, see setup more and setup slides")
            continue
        started, hf = os.path.exists(f"{RUNS}/{n}/log.jsonl"), []
        if not done(n) and not started:
            hf = on_hf(n)
            unchecked |= hf is None
        if done(n) or hf and "DONE" in hf:
            note(f"  SKIP   {n:<36} already finished" + ("" if done(n) else ", its results are on Hugging Face"))
        elif hf and "log.jsonl" in hf:
            note(f"  SKIP   {n:<36} already started on another machine: Hugging Face has part of it")
        else:
            go.append(n)
            note(f"  RUN    {n:<36} " + ("continues" if started else "starts"))
    lost = {g for n in go for g in JOBS[n]["needs"] if not done(g) and g not in go}
    if lost:
        sys.exit(f"These have to be started too, or first: {' '.join(sorted(lost))}")
    if unchecked:
        note("  (couldn't check Hugging Face, so only this machine was looked at)")
    if not go:
        sys.exit("Nothing to run.")
    print("+".join(go))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--sets"]:   # for go.sh: which picture sets do these runs still need?
        sys.exit(print(" ".join(sorted({s for n in chosen(sys.argv[2:]) if not done(n) for s in unprepared(n)}))))
    if sys.argv[1:2] == ["--plan"]:
        plan(sys.argv[2:])
        sys.exit()
    names = wanted(sys.argv[1] if len(sys.argv) > 1 else "")
    if not names:
        sys.exit("nothing to run")
    g = gpus()
    os.makedirs(RUNS, exist_ok=True)
    say(f"{', '.join(names)}, {len(g)} GPU(s): " + ", ".join(f"{i} = {n}, {m:.0f} GiB" for i, n, m in g))
    threading.Thread(target=heartbeat, daemon=True).start()
    threading.Thread(target=uploader, daemon=True).start()
    threading.Thread(target=page, daemon=True).start()
    th = [threading.Thread(target=worker, args=(*x, names, fails)) for fails in [{}] for x in g]
    [t.start() for t in th]
    [t.join() for t in th]
    say("QUEUE DONE" if all(map(done, names)) else "QUEUE ENDED" + (f", gave up on: {', '.join(sorted(given_up))}" if given_up else ""))
    uploader("all")
    sys.exit(bool(given_up))
