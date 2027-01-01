#!/usr/bin/env python3
"""The live status page on Hugging Face: our job, the wait, the cluster and every run. Needs no packages (any python3 from 3.6), so it works
before setup has installed anything. Started by `bash slurm.sh go` and `bash slurm.sh page`, on the login machine.
    python3 page.py check     can the key read the tiles and models, and write to the results repo and the page's repo? Makes the two repos
    python3 page.py once      one update
    python3 page.py loop      an update every 3 minutes until the work has ended
    python3 page.py wait      the same facts in the terminal, every 2 minutes until the training job runs
    python3 page.py check-limited   with limited keys: can the key in HF_READ_TOKEN read the tiles and models?
The key is HF_TOKEN, set by slurm.sh, or .hf_page_token with limited keys. The page's repo is <account>/pathology-runs and must be private. Other people's user and job names are never
read into the page. Tiles, tables of patients and trained weights are never uploaded here.
"""
import base64, contextlib, csv, datetime as dt, getpass, glob, io, json, os, re, subprocess, sys, time, urllib.error, urllib.request
import cluster_status as cs
from hf_upload import REPO as RESULTS
from run import EXP, JOBS, done, here

ROOT = os.path.dirname(os.path.abspath(__file__))
RUNS, HUB = ROOT + "/runs", os.environ.get("HF_ENDPOINT", "https://huggingface.co")
NAME, PART = os.environ.get("NAME", "pathology"), os.environ.get("PART", "gpu")
EVERY, RESULTS_EVERY, HISTORY_EVERY = 180, 900, 3600   # seconds; Hugging Face allows about 128 commits an hour
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
WHY = {"Resources": "it is next in line and waits for enough free GPUs on one machine", "Priority": "other jobs are ahead of it", "Dependency": "it is the follow-up job and starts after the first one",
       "ReqNodeNotAvail": "the machines it could use are not available, usually maintenance", "BeginTime": "it has a set start time", "None": "Slurm has not looked at it yet"}


def load(p, default=None):
    try:
        with open(p) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def save(p, x):
    with open(p + ".part", "w") as f:
        json.dump(x, f)
    os.replace(p + ".part", p)


def key():
    """With limited keys: the one in .hf_page_token, which can only write to the page's repo. Otherwise HF_TOKEN."""
    try:
        with open(ROOT + "/.hf_page_token") as f:
            return f.read().strip()
    except OSError:
        return os.environ.get("HF_TOKEN", "").strip()


def call(path, data=None, kind="application/json", k=None):
    q = urllib.request.Request(HUB + path, data=data, headers={"Authorization": "Bearer " + (k or key()), "Content-Type": kind})
    with urllib.request.urlopen(q, timeout=60) as r:
        return r.read()


def commit(repo, files, message):
    """files: {path: text}. Hugging Face's own commit call, small text files only."""
    user, home = getpass.getuser(), os.path.expanduser("~")
    rows = [dict(key="header", value=dict(summary=message, description=""))]
    for p, t in files.items():
        t = re.sub(r"\b%s\b" % re.escape(user), "user", t.replace(ROOT, ".").replace(home, "~"))
        rows.append(dict(key="file", value=dict(path=p, encoding="base64", content=base64.b64encode(t.encode()).decode())))
    call("/api/models/%s/commit/main" % repo, "\n".join(json.dumps(r) for r in rows).encode(), "application/x-ndjson")


def who(k=None):
    try:
        return json.loads(call("/api/whoami-v2", k=k).decode())["name"]
    except urllib.error.HTTPError as e:
        if e.code not in (401, 403):
            raise
        sys.exit("Hugging Face doesn't accept this key (%d)." % e.code)


def check_read(me, k=None):   # better to know now than after the install
    for what, p in tuple(("the private set " + s, "/api/datasets/%s/%s" % (me, s)) for s in ("pathology-slide-tiles", "pathology-outlines", "pathology-cells", "pathology-her2")) + (  ("H-optimus-0. Accept its terms and allow gated repos", "/bioptimus/H-optimus-0/resolve/main/config.json"),
                    ("Virchow. Accept its terms and allow gated repos", "/paige-ai/Virchow/resolve/main/config.json")):
        try:
            call(p, k=k)
        except urllib.error.HTTPError as e:
            if e.code not in (401, 403, 404):
                raise
            sys.exit("This key can't read %s." % what)


def open_repo(repo, name, public_ok=False):
    """Makes the private repo if it isn't there. Returns what to do if the key can't write to it."""
    fix = "Make a private model repo %s at https://huggingface.co/new, and let the key write to it." % repo
    try:
        if not json.loads(call("/api/models/" + repo).decode()).get("private") and not public_ok:
            sys.exit("%s is public. It must be private: change that in its settings, then try again." % repo)
    except urllib.error.HTTPError as e:
        if e.code not in (401, 403, 404):
            raise
        try:
            o, n = repo.split("/")
            call("/api/repos/create", json.dumps(dict(type="model", name=n, private=True, **({} if o == name else {"organization": o}))).encode())
        except urllib.error.HTTPError as e:
            if e.code == 429 or e.code >= 500:
                raise
            sys.exit("This key can't open or make %s. %s" % (repo, fix))
    return fix


def check_limited():
    """The read key, in HF_READ_TOKEN."""
    k = os.environ.get("HF_READ_TOKEN") or sys.exit("No key given.")
    check_read(who(k), k)


def check():
    name = who()
    if not os.path.exists(ROOT + "/.hf_page_token"):
        check_read(name)
        open_repo(os.environ.get("HF_REPO") or RESULTS, name, os.environ.get("ALLOW_PUBLIC") == "1")
    repo = os.environ.get("PAGE_REPO") or name + "/pathology-runs"
    fix = open_repo(repo, name)
    save(RUNS + "/page_repo.json", dict(repo=repo))
    try:
        update(True)
    except urllib.error.HTTPError as e:
        if e.code == 429 or e.code >= 500:
            raise
        sys.exit("This key can't write to %s (%d). %s" % (repo, e.code, fix))
    print(HUB + "/" + repo)


def when(start, now):
    """Slurm's start time as (hours from now, clock time in India). The cluster's clock may be wrong, so only the difference is used."""
    try:
        h = (dt.datetime.strptime(start, "%Y-%m-%dT%H:%M:%S") - dt.datetime.now()).total_seconds() / 3600
    except ValueError:
        return None, "unknown"
    return h, (now + dt.timedelta(hours=max(0, h))).astimezone(IST).strftime("%d %b, %I:%M %p")


def span(h):
    if h is None:
        return "unknown"
    m = int(round(max(0, h) * 60))
    return "%d min" % m if m < 60 else "%d h %02d min" % (m // 60, m % 60) if m < 2880 else "%d days %d h" % (m // 1440, m % 1440 // 60)


def table(head, rows, most=40):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows[:most]]
    return out + (["", "and %d more" % (len(rows) - most)] if len(rows) > most else [])


def cluster(now):
    """(facts, page lines)"""
    nodes = cs.ask("sinfo", "-h", "-N", "-p", PART, "-O", "NodeHost:30,StateLong:20,Gres:60,GresUsed:60")
    jobs = cs.ask("squeue", "-h", "-r", "-p", PART, "-t", "RUNNING,PENDING", "-o", "%i|%T|%b|%D|%L|%S|%N|%r|%Q|%l|%u|%j")
    me, M, run, wait = getpass.getuser(), [], [], []
    for l in nodes or []:
        x = l.split()
        if len(x) != 4:
            continue
        s, total, used = x[1].lower(), cs.gpus(x[2]), cs.gpus(x[3])
        kind = "up" if re.match(r"(idle|mixed|allocated|planned|completing)[-+]?$", s) else "maintenance" if re.match(r"(maint|reserved|resv)", s) or s.endswith("$") else "down"
        M.append(dict(name=x[0], state=s, kind=kind, gpus=total, used=used))
    for l in jobs or []:
        x = l.split("|", 11)
        if len(x) != 12:
            continue
        j = dict(state=x[1], each=cs.gpus(x[2]), gpus=cs.gpus(x[2]) * int(x[3] or 1), left=cs.hours(x[4]), start=x[5], node=x[6], why=x[7].strip("()"), prio=int(x[8]) if x[8].isdigit() else 0, limit=cs.hours(x[9]),
                 ours=x[10] == me and x[11] == NAME, test=x[10] == me and x[11] in (NAME + "-test", NAME + "-gpu"))
        (run if j["state"] == "RUNNING" else wait).append(j)
    for m in M:   # some clusters leave GresUsed at 0: count what the running jobs hold as well
        m["used"] = max(m["used"], min(m["gpus"], sum(j["gpus"] for j in run if j["node"] == m["name"])))
        m["free"] = m["gpus"] - m["used"] if m["kind"] == "up" else 0
    wait.sort(key=lambda j: -j["prio"])
    first = next((j for j in wait if (j["ours"] or j["test"]) and j["why"] != "Dependency"), None)
    going = [j for j in run if j["ours"] or j["test"]]
    ahead = [j for j in wait if first and j["prio"] > first["prio"] and not j["ours"] and j["why"] != "Dependency"]
    out = ["## Our job", ""]
    if jobs is None:
        out.append("Slurm did not answer just now, so the queue is unknown.")
    for j in going:
        out.append("- **Running%s** on `%s` with %d GPU%s. Time limit reached in %s, and the follow-up job continues after that." % (" the test" if j["test"] else "", j["node"], j["gpus"], "s" * (j["gpus"] != 1), span(j["left"])))
    if first:
        h, clock = when(first["start"], now)
        need = first["each"]
        out += ["- **Waiting%s** for %d GPU%s on one machine: %s (Slurm says `%s`)." % (" with the test" if first["test"] else "", need, "s" * (need != 1), WHY.get(first["why"], "see Slurm's reason"), first["why"]),
                "- **Expected start:** %s" % (clock + " India time, in about %s. This is Slurm's own guess and it moves." % span(h) if h is not None else "unknown. Slurm has not given a time yet."),
                "- **Ahead of us:** %d job%s wanting %d GPUs in all, by Slurm's priority." % (len(ahead), "s" * (len(ahead) != 1), sum(j["gpus"] for j in ahead)),
                "- **Machines with %d free GPU%s now:** %d" % (need, "s" * (need != 1), sum(m["free"] >= need for m in M))]
        best = []
        for m in M:   # by time limits: when would enough GPUs on one machine be free, if nobody ahead took them?
            free, end = m["free"], 0.
            for j in sorted((j for j in run if j["node"] == m["name"]), key=lambda j: 1e9 if j["left"] is None else j["left"]):
                if free >= need:
                    break
                free, end = free + j["each"], 1e9 if j["left"] is None else j["left"]
            if m["kind"] == "up" and free >= need and end < 1e9:
                best.append(end)
        if best and min(best) > 0:
            out.append("- **By time limits,** one machine has %d free in %s at the latest, unless a job ahead of us takes it." % (need, span(min(best))))
    if jobs is not None and not going and not first:
        out.append("No job of ours is in the queue right now.")
    out.append("")
    up, busy, free = [m for m in M if m["kind"] == "up"], sum(m["used"] for m in M if m["kind"] == "up"), sum(m["free"] for m in M)
    out += ["## The cluster", ""]
    if nodes is None:
        out.append("Slurm did not answer just now.")
    else:
        n = lambda k: sum(m["kind"] == k for m in M)
        out += ["**%d machines up, %d in maintenance or reserved, %d down.** %d GPUs busy and %d free on the machines that are up. Completely free machines: %d." % (n("up"), n("maintenance"), n("down"), busy, free, sum(m["used"] == 0 for m in up)), ""]
        out += table(["Machine", "State", "GPUs busy", "GPUs free", "Next job ends within"], [[m["name"], m["state"], "%d of %d" % (m["used"], m["gpus"]), m["free"], span(min([j["left"] for j in run if j["node"] == m["name"] and j["left"] is not None], default=None))] for m in M])
    res = [dict(re.findall(r"\b(StartTime|EndTime|Nodes|State)=(\S+)", l)) for l in cs.ask("scontrol", "show", "res", "-o") or [] if "StartTime=" in l]
    if res:
        out += ["", "Planned maintenance and reservations, on the cluster's own clock:", ""] + table(["Machines", "From", "To", "State"], [[r.get("Nodes", "?"), r["StartTime"], r.get("EndTime", "?"), r.get("State", "?")] for r in res], 10)
    out += ["", "## The queue", "", "%d jobs running, %d waiting for %d GPUs. Slurm only shows what this account may see. Names are left out." % (len(run), len(wait), sum(j["gpus"] for j in wait)), ""]
    if wait:
        out += table(["Place", "GPUs", "Time limit", "Reason", "Expected start (India)", ""], [[i, j["gpus"], span(j["limit"]), j["why"], when(j["start"], now)[1], "**ours**" if j["ours"] or j["test"] else ""] for i, j in enumerate(wait, 1)]) + [""]
    if run:
        out += ["Running now:", ""] + table(["GPUs", "Machine", "Ends within", ""], [[j["gpus"], j["node"], span(j["left"]), "**ours**" if j["ours"] or j["test"] else ""] for j in sorted(run, key=lambda j: 1e9 if j["left"] is None else j["left"])]) + [""]
    return out, bool(going or first or any(j["ours"] for j in wait)), jobs is not None


def run(cmd, limit):
    try:
        p = subprocess.run(cmd, shell=True, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=limit)
        return p.stdout.decode("utf-8", "replace").strip()
    except subprocess.TimeoutExpired:
        return "no answer in %d seconds" % limit
    except OSError as e:
        return str(e)


CHECKS = [("Free space in this folder", "df -h ."), ("Free file numbers (inodes)", "df -i ."), ("Quota", "quota -s"), ("Quota on Lustre, if this is one", "command -v lfs > /dev/null && lfs quota -h -u $(id -u) . || echo not Lustre"),
          ("Partitions: limit, machines, CPUs, MB, GPUs", "sinfo -o '%P %a %l %D %t %c %m %G'"), ("The GPU partition", "scontrol show partition " + PART), ("Limits of this account", "sacctmgr -nP show assoc user=$(id -un) format=account,partition,qos,maxjobs,maxsubmit,grptres,maxtres"),
          ("Limits by QOS", "sacctmgr -nP show qos format=name,maxwall,maxtrespu,maxjobspu,maxsubmitpu"), ("This machine", "uname -sr; ldd --version | head -1; python3 --version; nproc; free -g | head -2; uptime"), ("Does it kill what runs in the background?", "loginctl show-user $(id -u) -p Linger -p KillUserProcesses 2>&1; grep -hs '^KillUserProcesses' /etc/systemd/logind.conf || echo 'nothing set'")]


def diagnose(quick=False):
    """Facts about the disk, the limits and the login machine, collected by itself. All of it in runs/diagnostics.log, the disk also on the page. Every hour: counting a big folder takes time."""
    old = load(RUNS + "/diagnostics.json", {})
    if time.time() - old.get("t", 0) < (3600 if old.get("full") else 0) or quick and old:
        return
    found = [(what, cmd, run(cmd, 20)) for what, cmd in CHECKS]
    if not quick:
        found.append(("What this folder holds, in GB", "du", run("du -s --block-size=1G env bundle prepared features runs 2>/dev/null", 900)))
    with open(RUNS + "/diagnostics.log", "w") as f:
        f.write("".join("== %s\n$ %s\n%s\n\n" % x for x in found))
    d = {what: text for what, _, text in found}
    save(RUNS + "/diagnostics.json", dict(t=time.time(), full=not quick, disk=d["Free space in this folder"], quota=d["Quota"] or "no quota is set, or it isn't shown", lustre=d["Quota on Lustre, if this is one"], holds=d.get("What this folder holds, in GB", "being counted")))


def disk():
    d = load(RUNS + "/diagnostics.json", {})
    if not d:
        return []
    return ["## Disk space", "", "The main runs need about 110 GB, everything together up to 460 GB (an estimate). All checks, also the limits of this account: `diagnostics.log`.", "", "```", d["disk"], "",
            "Quota: " + d["quota"]] + ([d["lustre"]] if d["lustre"] != "not Lustre" else []) + ["", "This folder holds, in GB:", d["holds"], "```", ""]


def ended():
    """How our last jobs ended, and what the newest one printed if something went wrong."""
    rows = [l.split("|") for l in cs.ask("sacct", "-n", "-X", "-P", "-u", getpass.getuser(), "--name", NAME, "-S", "now-7days", "--format=JobID,State,ExitCode,Elapsed,NodeList") or []]
    rows = [r for r in rows if len(r) == 5 and not r[1].startswith(("PENDING", "RUNNING"))][-6:]
    out = ["## Jobs that ended", ""] + table(["Job", "How", "Exit code", "Ran for", "Machine"], rows) + [""] if rows else []
    logs = sorted(glob.glob(RUNS + "/slurm-*.log"), key=os.path.getmtime)
    text = tail(logs[-1], 30) if logs else ""
    if re.search(r"NOT READY|FAIL|rror|illed|CANCELLED|can't", text):
        out += ["The newest job printed:", "", "```", text, "```", ""]
    up = load(RUNS + "/.hf/status.json", {})
    if up and not up.get("ok"):
        out += ["**The last upload of results failed** and is tried again: %s" % up.get("error", ""), ""]
    return out


PARTS = {"lymph-node": "/data/pathology-slide-tiles/data/*/camelyon16/*.parquet", "breast-type": "/data/pathology-slide-tiles/data/*/tcga_brca/*.parquet", "dividing-cells": "/prepared/dividing-cells.part/done/*", "her2-full": "/prepared/her2-full.part/done/*"}


def data():
    """What has arrived, and how many unfinished runs need it."""
    need, slides, T = {}, {}, ROOT + "/bundle/pathology-slide-tiles/"
    for e in EXP:
        if not done(e["name"]):
            for x in {x for n in [e["name"]] + e["needs"] for k in ("datasets", "models", "sets") for x in JOBS[n].get(k, [])}:
                need[x] = need.get(x, 0) + 1
    try:
        with open(T + "slides.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                slides[r["dataset"]] = slides.get(r["dataset"], 0) + (r["status"] == "on Hugging Face")
    except OSError:
        pass
    rows = []
    for x in sorted(need, key=lambda x: -need[x]):
        ok = x in here() or os.path.exists(ROOT + "/prepared/%s/index.csv" % x)
        parts = glob.glob(ROOT + PARTS[x]) if x in PARTS and not ok else []
        rows.append([x, "ready" if ok else "%d parts so far" % len(parts) if parts else "%d of %d slides" % (len(glob.glob(T + "data/*/%s/*.parquet" % x)), slides[x]) if x in slides else "not yet", need[x]])
    return ["## The data", "", load(RUNS + "/data.json", {}).get("text", "the first part is on its way") + ".", ""] + table(["Data", "State", "Unfinished runs that need it"], rows) + [
        "", "The last lines of the download log, India time by the cluster's clock:", "", "```"] + [l[:200] for l in tail(RUNS + "/downloads.log", 12).splitlines()] + ["```", ""]


def tail(p, n=40):
    try:
        with open(p, errors="replace") as f:
            return "".join(f.readlines()[-n:]).rstrip()
    except OSError:
        return ""


def small_files():
    out = {}
    for p in glob.glob(RUNS + "/*.log") + glob.glob(RUNS + "/*.csv") + glob.glob(RUNS + "/*/log.jsonl") + glob.glob(RUNS + "/*/train.log") + glob.glob(RUNS + "/*/result.json") + glob.glob(RUNS + "/*/gpu.json") + glob.glob(RUNS + "/*/memory.json") + glob.glob(RUNS + "/*/*/result.json"):
        t = tail(p, 300)
        if t and not p.endswith("page.log"):
            out[os.path.relpath(p, RUNS)] = t + "\n"
    return out


def clock():
    real = cs.real_time()
    return dt.datetime.fromtimestamp(time.time(), dt.timezone.utc) if real is None else dt.datetime.strptime(real[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=dt.timezone.utc)


def update(first=False):
    """One update of the page. True while there is something to follow."""
    try:
        diagnose(quick=first)   # first: someone is waiting at the terminal
    except Exception as e:   # never in the way of the page
        print("checks not done:", type(e).__name__, e, file=sys.stderr, flush=True)
    repo, seen = load(RUNS + "/page_repo.json")["repo"], load(RUNS + "/page_state.json", {})
    now = clock()
    lines, queued, answered = cluster(now)
    st = load(RUNS + "/stage.json", {})
    page = ["# Pathology training, live", "", "**Updated %s India time.** It refreshes about every %d minutes. If this time is more than 15 minutes old, the updater has stopped: run `bash slurm.sh page` in the project folder on the login machine." % (now.astimezone(IST).strftime("%d %b %Y, %I:%M %p"), EVERY // 60), ""]
    if st:
        page += ["**Step:** %s" % st["text"], ""]
        if st.get("stopped"):
            page += ["```", tail(RUNS + "/go.log", 25), "```", ""]
    page += lines + disk() + ended() + data() + ["## Our runs", "", "```"]
    try:
        p = subprocess.run([sys.executable, ROOT + "/dash.py", "--once"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=60, env=dict(os.environ, PYTHONIOENCODING="utf-8", NAME=NAME))
        page.append("\n".join(p.stdout.decode("utf-8", "replace").rstrip().splitlines()[2:]))
    except (OSError, subprocess.SubprocessError):
        page.append("not available")
    page += ["```", "", "Validation patients only. No outside test has been opened.", ""]
    if tail(RUNS + "/STOPPED"):
        page += ["**Training stopped by itself.** " + tail(RUNS + "/STOPPED"), ""]
    if tail(RUNS + "/scores.txt"):
        page += ["<details><summary>Scores so far, and how far training and validation are apart</summary>", "", "```", tail(RUNS + "/scores.txt", 200), "```", "", "</details>", ""]
    files, t = {"README.md": "\n".join(page)}, time.time()
    if first or t - seen.get("results", 0) > RESULTS_EVERY:
        now_files = small_files()
        files.update({p: x for p, x in now_files.items() if seen.get("sizes", {}).get(p) != hash_of(x)})
        seen.update(results=t, sizes={p: hash_of(x) for p, x in now_files.items()})
    if t - seen.get("history", 0) > 600:
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                cs.main("status page")
        except Exception as e:
            print("history not saved:", type(e).__name__, flush=True)
        seen["history"] = t
    if t - seen.get("history_up", 0) > HISTORY_EVERY and tail(cs.OUT, 1):
        files["cluster_status.jsonl"] = tail(cs.OUT, 300) + "\n"
        seen["history_up"] = t
    commit(repo, files, "status")
    save(RUNS + "/page_state.json", dict(seen, ok=t))
    return queued or not answered or st.get("busy", False)


def hash_of(x):
    import hashlib
    return hashlib.sha1(x.encode()).hexdigest()


def loop():
    idle = 0
    while idle < 3:   # three quiet updates in a row: the work has ended
        try:
            idle = 0 if update() else idle + 1
        except Exception as e:   # no internet for a moment, Slurm restarting: try again
            print(time.strftime("%Y-%m-%d %H:%M:%S"), "update failed:", type(e).__name__, str(e)[:200], flush=True)
        time.sleep(EVERY)


def plain(lines):
    """The page's text for a terminal: no marks, tables in columns."""
    out, rows = [], []
    for l in lines + [""]:
        l = re.sub(r"[*`]|^#+ ", "", l)
        if l.startswith("|"):
            rows += [] if l.startswith("|---") else [[x.strip() for x in l.strip("|").split("|")]]
            continue
        w = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))] if rows else []
        out += ["  " + "  ".join(x.ljust(n) for x, n in zip(r, w)).rstrip() for r in rows] + [l]
        rows = []
    return out[:-1]


def wait():
    """For the terminal: every 2 minutes, until the training job runs."""
    mine = lambda *a: cs.ask("squeue", "-h", "-u", getpass.getuser(), "-n", NAME, "-o", "%i", *a)
    while True:
        now, st = clock(), load(RUNS + "/stage.json", {})
        head = ["Pathology training, " + now.astimezone(IST).strftime("%d %b, %I:%M %p") + " India time. Refreshes every 2 minutes until the training starts.",
                "Ctrl+C or closing this window stops only this view. Page: %s/%s" % (HUB, load(RUNS + "/page_repo.json", {}).get("repo", "")), "", "Step: " + st.get("text", "unknown"), ""]
        print(("\033[H\033[2J" if sys.stdout.isatty() else "") + "\n".join(head + plain(cluster(now)[0] + disk() + ended() + data())), flush=True)
        if mine("-t", "RUNNING"):
            return print("THE TRAINING IS RUNNING. Live view: bash slurm.sh watch", flush=True)
        if st and not st.get("busy") and mine() == []:   # nothing queued and nothing being prepared
            sys.exit(("\n" + tail(RUNS + "/go.log", 15) + "\n\nSTOPPED, see above." if st.get("stopped") else "\nNothing is waiting to start."))
        time.sleep(120)


if __name__ == "__main__":
    os.makedirs(RUNS, exist_ok=True)
    mode = sys.argv[1] if len(sys.argv) > 1 else "once"
    if mode == "loop":
        import fcntl
        lock = open(RUNS + "/page.lock", "w")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("already running")
        except OSError:
            pass
        loop()
    else:
        try:
            {"check": check, "check-limited": check_limited, "once": update, "wait": wait}[mode]()
        except (OSError, ValueError) as e:   # also what urllib raises: not the key's fault
            print("Hugging Face can't be reached right now (%s %s)" % (type(e).__name__, getattr(e, "code", "")), file=sys.stderr)
            sys.exit(75)
        except KeyboardInterrupt:
            sys.exit("\nThis view is closed, the work goes on. Open it again: bash slurm.sh wait")
