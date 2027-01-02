"""Live dashboard in the terminal. Needs no GPU, no nvidia-smi and no packages (any python3 from 3.6).
    python3 dash.py           live; Ctrl+C closes only the dashboard, training goes on
    python3 dash.py --once    print once and exit
    python3 dash.py --list    every run: name, state, what it is

Is it running? Slurm is asked every 10 s. The machines' clocks can differ, so times written by the training machine are never compared with
this one's clock: what counts is that its heartbeat (runs/alive.json, every 15 s) keeps changing.
"""
import getpass, json, os, shutil, subprocess, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
RUNS = ROOT + "/runs"
NAME = os.environ.get("NAME", "pathology")   # the Slurm job name
with open(ROOT + "/experiments.json") as f:
    EXP = json.load(f)
COLOR = {"training": 32, "finished": 34, "waiting": 33, "retrying": 33, "failed": 31, "not started": 90, "stopped": 31, "checking": 90}
TTY = sys.stdout.isatty()
SPIN = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"


def c(s, code):
    return "\033[%dm%s\033[0m" % (code, s) if TTY else s


def load(p):
    try:
        os.listdir(os.path.dirname(p))   # a network disk shows other machines' new files sooner after this
        with open(p) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def logs(p):
    out = []
    try:
        with open(p) as f:
            for l in f:
                try:
                    out.append(json.loads(l))
                except ValueError:
                    pass
    except OSError:
        pass
    return [x for x in out if x.get("ep", -1) >= 0]


def stage(d):
    """(time, text) of the last thing a run said it is doing outside the training steps."""
    try:
        with open(d + "/train.log", "rb") as f:
            f.seek(max(0, os.path.getsize(d + "/train.log") - 20000))
            for l in reversed(f.read().decode(errors="replace").splitlines()):
                if l.startswith("STAGE "):
                    _, t, msg = l.split(" ", 2)
                    return float(t), msg
    except (OSError, ValueError):
        pass
    return 0.0, ""


def waiting_for(x):
    """The runs it still needs."""
    return [n for n in x["needs"] if not os.path.exists("%s/%s/DONE" % (RUNS, n))]


def total(x):
    """How many epochs, heads or parts a run has. None for reading tiles, whose log says it in slides."""
    f = x["flags"].split()
    return {"tune.py": 60 if "scratch" in f else 20, "outline.py": 40, "train_heads.py": 45, "tiles.py": 60, "crops.py": 5, "grade_tune.py": 6}.get(x["script"])


EPOCHS = ("tune.py", "outline.py", "tiles.py", "grade_tune.py")
UNIT = {"grade_compare.py": "tables", "tune.py": "epoch", "outline.py": "epoch", "tiles.py": "epoch", "crops.py": "fold", "train_heads.py": "head", "embed.py": "slides",
        "grade.py": "models", "grade_tune.py": "epoch", "grade_tumour.py": "slides", "grade_nuclei.py": "slides"}


def dur(s):
    s = int(max(0, s))
    return "%dh %02dm" % (s // 3600, s % 3600 // 60) if s >= 3600 else "%dm %02ds" % (s // 60, s % 60)


def bar(x, n=24):
    k = int(round(max(0.0, min(1.0, x)) * n))
    return "█" * k + "░" * (n - k)


def spark(v, n=24):
    v = v[-n:]
    if len(v) < 2:
        return ""
    lo, hi = min(v), max(v)
    return "".join("▁▂▃▄▅▆▇█"[int(7 * (x - lo) / (hi - lo + 1e-9))] for x in v)


class Queue:
    """What Slurm and the heartbeat say, polled."""

    def __init__(self):
        self.start, self.asked, self.jobs, self.beat, self.beat_at, self.offset = time.time(), 0, None, None, None, 0.0

    def poll(self):
        now = time.time()
        if now - self.asked >= 10:
            self.asked = now
            try:
                p = subprocess.run(["squeue", "-h", "-u", getpass.getuser(), "-n", NAME, "-o", "%T|%M|%R"], stdout=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL, timeout=8)
                self.jobs = [l.split("|") for l in p.stdout.decode().splitlines() if l.count("|") >= 2] if p.returncode == 0 else self.jobs
            except (OSError, subprocess.SubprocessError):   # no Slurm here, or it is slow: keep the last answer
                pass
        a = load(RUNS + "/alive.json")
        if a and a["t"] != self.beat:
            if self.beat is not None or abs(now - a["t"]) < 60:
                self.beat_at, self.offset = now, now - a["t"]   # this machine's clock minus the training machine's
            self.beat = a["t"]

    def state(self):
        """(running: True, False or None = not known yet, text)"""
        self.poll()
        now, jobs = time.time(), self.jobs or []
        up = [j for j in jobs if j[0] in ("RUNNING", "COMPLETING")]
        fresh = self.beat_at is not None and now - self.beat_at < 90
        if up:
            quiet = now - (self.beat_at or self.start)
            t = "running on %s for %s" % (up[0][2], up[0][1])
            return True, c(t, 32) + ("" if fresh else c("   starting: checking the GPUs, about a minute", 33) if quiet < 180 else
                                     c("   but silent for %s: bash slurm.sh log" % dur(quiet), 31))
        if fresh:
            return True, c("running", 32)
        if jobs:
            return False, c("waiting for GPUs, Slurm says %s" % jobs[0][2], 33)
        if self.jobs is None and now - self.start < 60:
            return None, c("checking, takes up to a minute", 90)
        return False, c("no job running", 90)


Q = Queue()


def scores(x, L):
    """(score on the held-out fold, score on the validation patients), as text."""
    d, out = "%s/%s/" % (RUNS, x["name"]), []
    if x["script"] == "tune.py":
        r = load(d + "result.json")
        best = max([l["score"] for l in L if "score" in l] or [None], key=lambda v: v if v is not None else -1)
        out.append(("", "%.3f" % best if best is not None else "", "%.3f" % r["validation"].get("auc", r["validation"].get("c_index", 0)) if r else "after the last epoch"))
    elif x["script"] == "train_heads.py":
        for p in ("attention", "max", "mean"):
            r = load(d + p + "/result.json")
            if r:
                out.append((p, "%.3f" % r["inner_folds"][0], "%.3f" % r["validation"].get("auc", r["validation"].get("c_index", 0))))
    elif x["script"] == "crops.py":
        r = load(d + "result.json")
        out.append(("", "%.3f" % r["balanced_accuracy"] if r else "", ""))
    elif x["script"] in EPOCHS and any("best" in l for l in L):   # judged on the validation patients after every epoch. Reading tiles has no score
        out.append(("", "", ("%.3f" if load(d + "result.json") else "%.3f so far") % max(l["best"] for l in L if "best" in l)))
    return out


def frame(tick=0):
    out, table, active, rest = [], [], [], []
    alive, text = Q.state()
    now = time.time() - Q.offset   # the training machine's clock
    spin = SPIN[tick % len(SPIN)] if alive and TTY else " "
    out.append(c(" Pathology training ", 7) + "  " + time.strftime("%d %b %H:%M:%S") + "  " + spin + " " + text)
    hf = load(RUNS + "/.hf/status.json")
    if hf:
        out.append(c("Hugging Face: last upload %s ago" % dur(now - hf["t"]), 32) if hf["ok"] else
                   c("Hugging Face: the last upload failed (%s); it is retried every minute. See runs/hf.log" % hf["host"], 31))
    out.append("")
    idle = {}
    for x in EXP:
        name, unit = x["name"], UNIT[x["script"]]
        d = RUNS + "/" + name
        fin, st, pr, L = os.path.exists(d + "/DONE"), load(d + "/state.json"), load(d + "/progress.json"), logs(d + "/log.jsonl")
        need = ", ".join(waiting_for(x))
        table += [(name, k, a, b) for k, a, b in (scores(x, L) if L else [])]
        if fin:
            u, m = load(d + "/gpu.json"), load(d + "/memory.json")
            rest.append("%-36s %s%s%s" % (name, c("finished", COLOR["finished"]), "   GPU %d%% busy" % u["busy_percent"] if u else "", "   %.1f GiB" % m["held_gib"] if m else ""))
            continue
        if not st:
            idle[x["group"]] = idle.get(x["group"], 0) + 1
            continue
        s = st["status"]
        if s == "training" and not alive:
            s = "checking" if alive is None else "waiting" if Q.jobs else "stopped"
        n, last = (L[-1]["ep"] + 1 if L else 0), total(x)
        if last is None:   # reading: slides done of all
            n, last = (pr["it"], pr["ipe"]) if pr else (0, 0)
        elif x["script"] in EPOCHS and pr and pr["ep"] >= n:
            n += pr["it"] / float(pr["ipe"])
        active.append("%-36s %s %s %d/%s %s   GPU %s" % (name, c("%-9s" % s, COLOR.get(s, 0)), bar(n / float(last or 1)), n, last or "?", unit, st.get("gpu", "-")))
        if s == "training":
            at, msg = stage(d)
            step = bool(pr) and pr["t"] >= max(at, st["t"])   # the training steps are the newest sign of life
            seen = pr["t"] if step else max(at, st["t"])
            secs = sorted(l["sec"] for l in L[-5:])
            if not step:
                line = "%s   %s so far" % (msg if at >= st["t"] else "starting", dur(now - seen))
            elif x["script"] in EPOCHS:
                line = "epoch %d, step %d of %d" % (pr["ep"] + 1, pr["it"], pr["ipe"])
                if secs:
                    line += "   %.0f s/epoch   at most %s left" % (secs[len(secs) // 2], dur((last - n) * secs[len(secs) // 2]))
                line += "   updated %s ago" % dur(now - seen)
            else:
                line = "updated %s ago" % dur(now - seen)
            active.append(" " * 37 + line)
            if now - seen > 900:
                active.append(" " * 37 + c("nothing new for 15 minutes: bash slurm.sh log %s" % name, 31))
        if need:
            active.append(" " * 37 + c("needs %s" % need, 33))
        elif s == "waiting" and not alive:
            active.append(" " * 37 + c("saved; goes on by itself when Slurm gives the GPUs", 33))
        if s == "stopped":
            active.append(" " * 37 + c("saved; continue with: bash slurm.sh start 1 %s" % name, 33))
        if L and x["script"] in EPOCHS:
            active.append(" " * 37 + "loss %.3f %s" % (L[-1]["loss"], spark([l["loss"] for l in L])))
        if s in ("failed", "retrying") and not need:
            active.append(" " * 37 + c("why: bash slurm.sh log %s" % name, 31))
    out += active + [""] * bool(active) + rest
    if idle:
        out.append(c("not started: " + ", ".join("%s (%d)" % g for g in idle.items()), 90))
    out += ["", c("SCORES", 1) + "  AUC, or c-index for relapse: 0.5 is a coin flip, 1 is perfect. Outline runs: Dice, 0 to 1. Small picture sets: balanced accuracy. All arms together: bash slurm.sh compare",
            "%-36s %-10s %-16s %s" % ("", "head", "held-out fold", "validation patients")]
    out += ["%-36s %-10s %-16s %s" % r for r in table] or ["none yet"]
    try:
        with open(RUNS + "/queue.log") as f:
            out += ["", c("QUEUE", 1)] + [l.rstrip() for l in f.readlines()[-5:]]
    except OSError:
        pass
    return out


if "--list" in sys.argv:
    for x in EXP:
        d = "%s/%s" % (RUNS, x["name"])
        s = "finished" if os.path.exists(d + "/DONE") else "started" if logs(d + "/log.jsonl") else "not started"
        print("%-36s %-12s %-13s %s" % (x["name"], x["group"], s, x["about"]))
elif "--once" in sys.argv or not TTY:
    print("\n".join(frame()))
else:
    tick = 0
    try:
        sys.stdout.write("\033[?1049h\033[?25l")
        while True:
            h = shutil.get_terminal_size().lines
            sys.stdout.write("\033[H" + "\n".join(l + "\033[K" for l in frame(tick)[: h - 1]) + "\033[J")
            sys.stdout.flush()
            tick += 1
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\033[?25h\033[?1049l")
