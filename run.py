"""Runs the queue on every GPU PyTorch can see, and puts several small runs on one GPU when they fit. Started by slurm_job.sh.

The runs, their names and what they are: experiments.json. A killed or timed-out run continues where it stopped, and a finished one is never
repeated. A run with "needs" waits for those runs, and is given up if one of them is. Only training and validation: no outside test, ever.
    python run.py NAME+NAME...          these runs or groups
    python run.py NAME+NAME... --polite   on a shared computer: starts nothing new while someone else's program is on the card, or while runs/PAUSE exists
    python run.py --plan [NAME ...]     only say what would run
    python run.py --sets NAME ...       the picture sets and other data these runs still need
    python run.py --ready NAME ...      the runs whose data is here
    python run.py --failed NAME ...     the runs that were given up
    python run.py --left NAME ...       the runs that are neither finished nor given up
    python run.py --todo NAME ...       the runs whose data is here and that are neither finished nor given up
Data may still be arriving while a job trains: new runs join the job as `slurm.sh start` adds them.
"""
import glob, hashlib, json, os, platform, re, shutil, subprocess, sys, threading, time, urllib.error, urllib.request
try:
    import fcntl
except ImportError:   # Windows
    fcntl = None
    import msvcrt

ROOT = os.path.dirname(os.path.abspath(__file__))
RUNS = f"{ROOT}/runs"
EXP = json.load(open(f"{ROOT}/experiments.json"))
JOBS = {e["name"]: e for e in EXP}
SIDE = int(os.environ.get("SIDE", 6))   # at most this many runs on one GPU
HF_RUNS = "Vail-Holos/pathology-runs"
HUB = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
MAX_FAILS = 3
assert len(JOBS) == len(EXP) and all(n in JOBS for e in EXP for n in e["needs"]), "experiments.json: a name is used twice, or a run needs one that isn't there"
mutex, running, given_up, told, good = threading.Lock(), {}, set(), set(), set()   # running: name -> (GPU, GiB it may need)
seen, pids, began, SPARE = {}, {}, {}, 2   # GiB left free on every GPU
mutex_table = threading.Lock()
done = lambda n: os.path.exists(f"{RUNS}/{n}/DONE")
GRADE = "grade-study"   # these and the extra runs come after the 168 first ones, see later(), chosen() and take()
# Up to mrudduni's fbb1033 a failure was counted against all of src/ together. For each commit the cluster may have run (7aed05c, acc4d08, 614b5fe, fbb1033): that
# hash, and the first 12 digits of the SHA-1 of each first run's script then. A run whose script is still the same keeps its count, whatever else changed in src/ since
OLD = {
    "9cd60eee54e10dcb623021aa5c26984d40420cdd": {"crops.py": "2086ba01ba53", "embed.py": "e3463fa80eca", "outline.py": "45179d78c22a", "tiles.py": "96af36516143", "train_heads.py": "4b4ddf7173e9", "tune.py": "65ec39f35f34"},
    "c7e911fec06f7aec6b5d342412969eb3ef37bfec": {"crops.py": "2086ba01ba53", "embed.py": "e3463fa80eca", "outline.py": "45179d78c22a", "tiles.py": "96af36516143", "train_heads.py": "4b4ddf7173e9", "tune.py": "65ec39f35f34"},
    "ec02beb0aa2e5f0cd7be2f6f99550521dc53c5a6": {"crops.py": "2086ba01ba53", "embed.py": "a4922bf8d259", "outline.py": "45179d78c22a", "tiles.py": "96af36516143", "train_heads.py": "dc7148e97074", "tune.py": "4d7fc9dc06cb"},
    "8c28f7fed94230786c85d5eae07443070ace6ff7": {"crops.py": "2086ba01ba53", "embed.py": "a4922bf8d259", "outline.py": "45179d78c22a", "tiles.py": "96af36516143", "train_heads.py": "dc7148e97074", "tune.py": "4d7fc9dc06cb"},
}


def uses(script, seen=None):
    """The files of src/ that a script reads in, itself included."""
    seen = set() if seen is None else seen
    if script in seen or not os.path.exists(f"{ROOT}/src/{script}"):
        return seen
    seen.add(script)
    for m in re.finditer(r"^[ \t]*(?:from[ \t]+(\w+)[ \t]+import|import[ \t]+([\w., \t]+))", open(f"{ROOT}/src/{script}").read(), re.M):
        for name in [m.group(1)] if m.group(1) else [q.split()[0].split(".")[0] for q in m.group(2).split(",") if q.strip()]:
            uses(name + ".py", seen)
    return seen


def code(n, seen={}):
    """The hash of the files this run's script uses, so new files elsewhere in src/ don't reset its count of failures."""
    s = JOBS[n]["script"]
    if s not in seen:
        seen[s] = hashlib.sha1(b"".join(open(f"{ROOT}/src/{f}", "rb").read() for f in sorted(uses(s)))).hexdigest()
    return seen[s]


def tries(n, now=None):
    """How often this run has failed with this code, over all jobs. Changed code starts from 0. now: write it down."""
    p = f"{RUNS}/{n}/fails.json"
    if now is not None:
        json.dump(dict(code=code(n), n=now), open(p, "w"))
    try:
        d = json.load(open(p))
        return d["n"] if d["code"] == code(n) or d["code"] in OLD and OLD[d["code"]].get(JOBS[n]["script"]) == hashlib.sha1(open(f"{ROOT}/src/{JOBS[n]['script']}", "rb").read()).hexdigest()[:12] else 0
    except (OSError, ValueError, KeyError):
        return 0


def dead(n):
    """Failed for good, or needs one that has."""
    return not done(n) and (tries(n) >= MAX_FAILS or any(dead(g) for g in JOBS[n]["needs"]))


def chosen(names):
    """Runs of these names and groups: the 168 first runs before the later ones (the `extra` runs of the 12,000 tiles and the grade study), then those that others need
    first, then the long ones, so no GPU is left alone with a long run at the end. Among the first runs only first runs count as needing one, so no later run moves one forward."""
    out = [e["name"] for n in names for e in EXP if n in (e["name"], e["group"]) or n == "all" and not e.get("extra")]
    for n in out: out += [g for g in JOBS[n]["needs"] if g not in out]      # and what those need: `all` leaves the extra runs out, but the grade study needs some of them
    return sorted(dict.fromkeys(out), key=lambda n: (later(n), not any(n in JOBS[m]["needs"] for m in out if later(m) == later(n)), -JOBS[n].get("long", 0)))


def later(n):
    """A run that waits for the 168 first ones: the extra runs and the grade study."""
    return bool(JOBS[n].get("extra")) or JOBS[n]["group"] == GRADE


def older_left(names):
    """First runs among these that are ready, or running, and neither finished nor given up. While there is one, no later run is planned."""
    return [n for n in chosen(names) if not later(n) and not done(n) and not dead(n) and ready(n)]


def wanted(do):
    """What a job should run: what it was started with, plus what `slurm.sh start` added while it waited."""
    try:
        do += "+" + "+".join(open(f"{RUNS}/added.txt").read().split())
    except OSError:
        pass
    return chosen(do.split("+"))


def here(seen={}):
    """Names of the datasets and models that are downloaded and checked."""
    p = f"{ROOT}/bundle/checked.json"
    try:
        t = os.stat(p).st_mtime_ns
        if seen.get("t") != t:
            f = [x.split("/") for part in json.load(open(p)).values() for x in part]
            seen.update(t=t, names={x[3] for x in f if x[:2] == ["pathology-slide-tiles", "data"]} | {x[1] for x in f if x[0] == "models"})
    except (OSError, ValueError):
        return set()
    return seen["names"]


def unprepared(n):
    """What this run still needs: picture sets, datasets, models."""
    return [s for s in JOBS[n].get("sets", []) if not os.path.exists(f"{ROOT}/prepared/{s}/index.csv")] + [x for x in JOBS[n]["datasets"] + JOBS[n]["models"] if x not in here()]


def ready(n):
    return not unprepared(n) and all(done(g) or ready(g) for g in JOBS[n]["needs"])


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
    try:
        with open(f"{RUNS}/{n}/state.tmp", "w") as f:
            json.dump(dict(kw, desc=JOBS[n]["about"], t=time.time(), host=platform.node()), f)
        os.replace(f"{RUNS}/{n}/state.tmp", f"{RUNS}/{n}/state.json")
    except OSError as e:   # only for the dashboard: a full disk must not stop the queue, nor Windows, when another copy writes it at the same moment
        say(f"{n}: state not written: {e}")


def origin(n, gpu):
    """One line for each try in origin.jsonl: which code, packages, table and weights. `git pull` can change the code between two tries of a run."""
    import importlib.metadata   # here, since the page also loads this file on the login machine, with an older Python
    try:
        sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
        f = JOBS[n]["flags"].split(); opt = lambda k: f[f.index(k) + 1] if k in f else None
        table = f"{ROOT}/tasks/{opt('--task')}.csv" if opt("--task") else f"{ROOT}/prepared/{opt('--set') or 'tumour-map'}/index.csv" if JOBS[n]["script"] != "embed.py" else f"{ROOT}/data/pathology-slide-tiles/slides.csv"
        git = subprocess.run(["git", "-c", f"safe.directory={ROOT}", "-C", ROOT, "log", "-1", "--format=%H"], capture_output=True, text=True).stdout.strip() if shutil.which("git") else ""
        d = dict(t=time.time(), host=platform.node(), slurm=os.environ.get("SLURM_JOB_ID"), gpu=gpu, commit=git, code={os.path.relpath(p, ROOT): sha(p) for p in sorted(glob.glob(f"{ROOT}/*.py") + glob.glob(f"{ROOT}/src/*.py"))},
                 command=command(n)[1:], table=os.path.relpath(table, ROOT), table_sha=sha(table), python=platform.python_version(), packages={x.metadata["Name"]: x.version for x in importlib.metadata.distributions()},
                 weights={p: s for part in json.load(open(f"{ROOT}/bundle/checked.json")).values() for p, s in part.items() if opt("--weights") and p.startswith(opt("--weights")[7:] + "/")})
        with open(f"{RUNS}/{n}/origin.jsonl", "a") as o:
            o.write(json.dumps(d) + "\n")
        if JOBS[n]["script"] != "embed.py":
            shutil.copyfile(table, f"{RUNS}/{n}/table.csv")
    except Exception as e:   # never a reason not to train
        say(f"{n}: origin not saved: {type(e).__name__}: {e}")


def do(n, gpu):
    drop = ("RANK", "WORLD_SIZE", "LOCAL_RANK", "HF_TOKEN", "HF_READ_TOKEN")   # a cluster may set the first three; training never needs a key
    env = {k: v for k, v in os.environ.items() if k not in drop}
    state(n, status="training", gpu=gpu)
    origin(n, gpu)
    with open(f"{RUNS}/{n}/train.log", "a") as f:
        f.write(f"\n+ {' '.join(command(n))}\n")
        f.flush()
        p = subprocess.Popen(command(n), cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                             env=dict(env, CUDA_VISIBLE_DEVICES=gpu, PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="4"))
        pids[n] = p.pid
        rc = p.wait()
        pids.pop(n, None)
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


def ram():
    """GiB of ordinary memory still free for this job. Slurm's own limit counts where there is one."""
    if os.environ.get("SLURM_MEM_PER_NODE", "").isdigit() and int(os.environ["SLURM_MEM_PER_NODE"]) > 65536:   # a Slurm that doesn't track memory says 0
        return int(os.environ["SLURM_MEM_PER_NODE"]) / 1024 - sum(JOBS[n].get("ram", 8) for n in running)
    try:
        free = [int(l.split()[1]) / 2**20 for l in open("/proc/meminfo") if l.startswith("MemAvailable")][0]
    except (OSError, IndexError):
        try:
            import psutil
            free = psutil.virtual_memory().available / 2**30
        except ImportError:
            return 0   # can't tell, so nothing is started beside another run
    return free - sum(JOBS[n].get("ram", 8) for n in running if time.time() - began.get(n, 0) < 600)   # those that are still filling theirs


def someone_else():
    """Is another person's Python program on the card? Only asked with --polite. Our own runs and what they started don't count."""
    try:
        import psutil
        p = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
    except (ImportError, OSError, subprocess.SubprocessError):
        return True   # can't tell, so wait
    for l in p.stdout.splitlines():
        pid, _, name = l.partition(",")
        try:
            q = psutil.Process(int(pid))
            if "python" in name.lower() and not {x.pid for x in [q, *q.parents()]} & {os.getpid(), *pids.values()}:
                return True
        except (ValueError, psutil.Error):
            pass
    return False


def take(names, gpu, gib, fails):
    """The first run that can start now on this GPU, with its lock held; None if there is none. Runs share a GPU as long as their memory fits."""
    if "--polite" in sys.argv and (os.path.exists(f"{RUNS}/PAUSE") or someone_else()):
        return None
    with mutex:
        here = [m for g, m in running.values() if g == gpu]
        first = any(not later(m) and m not in given_up and not done(m) and (m not in running or running[m][0] == gpu) for m in names)   # a first run waits, or runs on this GPU
        for n in names:
            if n in running or n in given_up or done(n) or later(n) and first or not later(n) and any(later(m) and g == gpu for m, (g, _) in running.items()) or waits(n, names):   # never a first run and a later one on one GPU, either way round
                continue
            need = JOBS[n].get("gib", 1e9) * 1.5 ** fails.get(n, 0)   # one that failed may have run out of memory: give it more room
            if here and sum(here) + need > gib - SPARE or running and JOBS[n].get("ram", 8) > ram() - 16:   # too much ordinary memory ends the whole job, so that counts on an empty GPU too
                continue
            try:
                os.makedirs(f"{RUNS}/{n}", exist_ok=True)
                f = open(f"{RUNS}/{n}/lock", "w")
            except OSError as e:   # a full disk: try again later
                say(f"{n}: can't start: {e}")
                return None
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB) if fcntl else msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            except (BlockingIOError, PermissionError):   # another run.py (a second allocation) has it
                f.close()
                continue
            except OSError:   # a file system without locks
                pass
            running[n], began[n] = (gpu, need), time.time()
            return n, f
    return None


def heartbeat():
    """For dash.py, which may run on another machine (the login machine)."""
    while True:
        with open(f"{RUNS}/alive.tmp", "w") as f:
            json.dump(dict(t=time.time(), host=platform.node()), f)
        os.replace(f"{RUNS}/alive.tmp", f"{RUNS}/alive.json")
        time.sleep(15)


def usage(ids, every=10):
    """Logs how busy each GPU is, its memory and what runs on it, in runs/gpu_usage.csv. summary() turns that into one line for each run."""
    f = f"{RUNS}/gpu_usage.csv"
    if not os.path.exists(f):
        open(f, "w").write("time,gpu,busy_percent,memory_mib,total_mib,runs\n")
    while True:
        try:
            p = subprocess.run(["nvidia-smi", "-i", ",".join(ids), "--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
            rows = [[x.strip() for x in l.split(",")] for l in p.stdout.splitlines() if l.count(",") == 4]
        except (OSError, subprocess.SubprocessError):
            rows = []
        with mutex:
            now = dict(running)
        with open(f, "a") as o:
            for i, uuid, busy, used, total in rows:
                g = next((g for g in ids if g in (i, uuid)), i)
                names = [n for n, x in now.items() if x[0] == g]
                o.write(f"{time.time():.0f},{g},{busy},{used},{total},{'+'.join(names)}\n")
                for n in names:
                    if busy.isdigit() and used.isdigit():
                        seen.setdefault(n, []).append((int(busy), int(used) / 1024, len(names)))
        time.sleep(every)


def summary(n):
    """Written beside the run's results: how well it used the card, over its whole time there."""
    s = seen.pop(n, [])
    if s:
        d = dict(samples=len(s), busy_percent=round(sum(x[0] for x in s) / len(s)), card_gib_most=round(max(x[1] for x in s), 1), runs_side_by_side=round(sum(x[2] for x in s) / len(s), 1))
        json.dump(d, open(f"{RUNS}/{n}/gpu.json", "w"))
        say(f"{n}: GPU {d['busy_percent']}% busy, at most {d['card_gib_most']} GiB on the card, {d['runs_side_by_side']} runs side by side")


def table():
    """Keeps runs/scores.txt up to date, for the page: every finished run with its scores on training and on new patients."""
    with mutex_table:
        p = subprocess.run([sys.executable, f"{ROOT}/compare.py"], capture_output=True, text=True, stdin=subprocess.DEVNULL)
        if p.returncode == 0:
            open(f"{RUNS}/scores.part", "w").write(p.stdout)
            os.replace(f"{RUNS}/scores.part", f"{RUNS}/scores.txt")


def upload(mode, limit=None):
    with open(f"{RUNS}/hf.log", "a") as f:
        try:
            return subprocess.run([sys.executable, f"{ROOT}/hf_upload.py", mode], stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=limit).returncode == 0
        except subprocess.TimeoutExpired:
            return False


def uploader():
    """hf_upload.py in its own process, so a slow or failed upload never touches the training."""
    while os.environ.get("HF_TOKEN") and os.path.exists(f"{RUNS}/.hf/config.json"):
        upload("due")
        time.sleep(60)


def deliver(most=3600):
    """At the end of a job: the GPUs are given back once everything is on Hugging Face and checked. If Hugging Face is down for an hour, the login machine goes on with it."""
    if not os.environ.get("HF_TOKEN") or not os.path.exists(f"{RUNS}/.hf/config.json"):
        return
    end = time.time() + most
    while time.time() < end:
        if upload("all", max(60, end - time.time())):
            return say("everything is uploaded and checked, giving back the GPUs")
        say("the upload is not complete yet, trying again in a minute")
        time.sleep(60)
    say("no complete upload within an hour. Everything is still on the disk, and the login machine goes on with it")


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


def grow(names):
    """Runs that were added while this job works, because their pictures are ready now, join it at once."""
    try:
        new = [n for n in chosen(open(f"{RUNS}/added.txt").read().split()) if n not in names and not unprepared(n)]
    except OSError:
        return
    with mutex:
        new = [n for n in new if n not in names]
        names += new
    if new:
        say(f"{len(new)} more runs joined: {', '.join(new)}")


def no_room(n):
    """Did this run end because nothing more could be written?"""
    try:
        with open(f"{RUNS}/{n}/train.log", errors="replace") as f:
            return shutil.disk_usage(ROOT).free < 1e9 or any(s in l for l in f.readlines()[-30:] for s in ("No space left on device", "Disk quota exceeded", "PytorchStreamWriter failed", "iostream_category error"))
    except OSError:
        return True


def worker(gpu, name, gib, names, fails):
    while True:
        t = take(names, gpu, gib, fails)
        if t is None:
            grow(names)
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
        full = not ok and no_room(n)
        try:
            with mutex:
                if full:
                    say(f"{n}: the disk or the quota is full. Not counted as a failure, it goes on from its last saved point when there is space")
                    state(n, status="retrying")
                elif ok:
                    good.add(n)
                    say(f"GPU {gpu}: {n} finished")
                    threading.Thread(target=table, daemon=True).start()
                    state(n, status="finished")
                    summary(n)
                else:
                    fails[n] = fails.get(n, 0) + 1
                    try:
                        tries(n, fails[n])
                    except OSError:
                        pass
                    say(f"{n} FAILED ({fails[n]} of {MAX_FAILS}), see: bash slurm.sh log {n}")
                    if fails[n] >= MAX_FAILS:
                        given_up.add(n)
                    state(n, status="failed" if n in given_up else "retrying")
                    if len({JOBS[m]["script"] for m in names if fails.get(m)}) >= 2 and sum(map(bool, fails.values())) >= 3 and not good and not any(os.path.exists(f"{RUNS}/{m}/log.jsonl") and os.path.getsize(f"{RUNS}/{m}/log.jsonl") for m in names):   # not one bad script, whose runs are given up one by one, but something wrong with all of them
                        why = f"The first {sum(map(bool, fails.values()))} runs all failed, so nothing more is started. Last lines of {n}:\n" + "".join(open(f"{RUNS}/{n}/train.log", errors="replace").readlines()[-15:])
                        open(f"{RUNS}/STOPPED", "w").write(why)
                        say(why)
                        given_up.update(names)
        except Exception as e:   # a full disk while writing any of this
            say(f"{n}: {type(e).__name__}: {e}")
        finally:   # always, or the other GPUs would wait for it forever
            with mutex:
                running.pop(n, None)
            lock.close()
        if full:
            time.sleep(300)


def on_hf(n, top={}):
    """Files of a run on Hugging Face; [] if none, None if it can't be checked. The list of runs is asked for once, not for every run: requests are limited."""
    try:
        repo = json.load(open(f"{RUNS}/.hf/config.json"))["repo"]
    except (OSError, ValueError, KeyError):
        repo = HF_RUNS
    key = os.environ.get("HF_TOKEN")   # the results repo is private
    if not key:   # limited keys: nothing was uploaded there by this folder
        return []

    def names(folder):
        try:
            q = urllib.request.Request(f"{HUB}/api/models/{repo}/tree/main{folder}", headers={"Authorization": f"Bearer {key}"})
            with urllib.request.urlopen(q, timeout=15) as r:
                return [os.path.basename(f["path"]) for f in json.load(r)]
        except urllib.error.HTTPError as e:
            return [] if e.code == 404 else None
        except (OSError, ValueError):
            return None
    if "runs" not in top:
        top["runs"] = names("")
    return names(f"/{n}") if top["runs"] and n in top["runs"] else top["runs"] and []


def plan(names):
    """For slurm.sh start: checks the names, leaves out what is finished here or on Hugging Face, prints the rest for the job."""
    note = lambda *a: print(*a, file=sys.stderr)
    groups = list(dict.fromkeys(e["group"] for e in EXP))
    wrong = [n for n in names if n not in [*JOBS, *groups, "all"]]
    if wrong or not names:
        sys.exit((f"No run called {', '.join(wrong)}. " if wrong else "Say which runs. ") + "Groups:\n  " + "\n  ".join(groups) + "\nNames:\n  " + "\n  ".join(JOBS))
    go, unchecked, can = [], False, {n for n in chosen(names) if ready(n)}   # asked once: data may arrive while this runs
    first = older_left(names)
    for n in chosen(names):
        if first and later(n) and not done(n):
            note(f"  LATER  {n:<36} waits until the {len(first)} first runs that are ready are finished")
            continue
        if not done(n) and n not in can:
            note(f"  LATER  {n:<36} waits for data: {', '.join(unprepared(n) or JOBS[n]['needs'])}")
            continue
        if dead(n):
            note(f"  FAILED {n:<36} {MAX_FAILS} times, or a run it needs. Why: bash slurm.sh log {n}")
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
    if sys.argv[1:2] == ["--ready"]:
        sys.exit(print(" ".join(n for n in chosen(sys.argv[2:]) if ready(n))))
    if sys.argv[1:2] == ["--failed"]:
        sys.exit(print(", ".join(n for n in chosen(sys.argv[2:]) if dead(n))))
    if sys.argv[1:2] == ["--left"]:
        sys.exit(print(" ".join(n for n in chosen(sys.argv[2:]) if not done(n) and not dead(n))))
    if sys.argv[1:2] == ["--todo"]:
        sys.exit(print(" ".join(n for n in chosen(sys.argv[2:]) if ready(n) and not done(n) and not dead(n))))
    if sys.argv[1:2] == ["--plan"]:
        plan(sys.argv[2:])
        sys.exit()
    names = wanted(sys.argv[1] if len(sys.argv) > 1 else "")
    if not names:
        sys.exit("nothing to run")
    if os.path.exists(f"{RUNS}/STOPPED"):
        sys.exit("Training was stopped for all runs (runs/STOPPED). Running go again lifts this.")
    g = gpus()
    os.makedirs(RUNS, exist_ok=True)
    given_up.update(n for n in JOBS if dead(n))
    say(f"{', '.join(names)}, {len(g)} GPU(s): " + ", ".join(f"{i} = {n}, {m:.0f} GiB" for i, n, m in g))
    threading.Thread(target=usage, args=([x[0] for x in g],), daemon=True).start()
    threading.Thread(target=heartbeat, daemon=True).start()
    threading.Thread(target=uploader, daemon=True).start()
    threading.Thread(target=page, daemon=True).start()
    fails, left = {n: tries(n) for n in JOBS}, lambda: [n for n in names if not done(n) and n not in given_up]
    while True:
        th = [threading.Thread(target=worker, args=(*x, names, fails)) for x in g for _ in range(SIDE)]
        [t.start() for t in th]
        [t.join() for t in th]
        say("QUEUE DONE" if all(map(done, names)) else "QUEUE ENDED" + (f", gave up on: {', '.join(sorted(given_up & set(names)))}" if given_up else ""))
        last = threading.Thread(target=deliver, daemon=True)
        last.start()
        while last.is_alive() and not left():   # runs whose data arrives during the last upload start at once
            grow(names)
            time.sleep(5)
        if not left():
            break
    sys.exit(bool(given_up & set(names)))
