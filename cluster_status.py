"""Adds one line about the cluster to runs/cluster_status.jsonl: free machines and GPUs, how long jobs still have, what is waiting, maintenance.
Called by hf_upload.py whenever results are saved. By hand: python3 cluster_status.py
No user names or job names of others: the results repo may be public. It never fails, so it can't stop an upload."""
import datetime as dt, email.utils, getpass, json, os, re, subprocess, sys, time, urllib.request

OUT = os.path.dirname(os.path.abspath(__file__)) + "/runs/cluster_status.jsonl"


def ask(*cmd):
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=20)
        return p.stdout.decode().splitlines() if p.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def gpus(s):
    m = re.search(r"gpu(?::[^:,(\s]+)?[:=](\d+)", s)
    return int(m[1]) if m else 0


def hours(s):   # "1-02:03:04", "8:04:53", "5:12"; None for UNLIMITED, INVALID
    m = re.fullmatch(r"(?:(\d+)-)?(?:(\d+):)?(\d+):(\d+)", s.strip())
    return round(sum(int(x or 0) * f for x, f in zip(m.groups(), (24, 1, 1 / 60, 1 / 3600))), 2) if m else None


def starts_in(s):   # Slurm's own guess for a waiting job
    try:
        return round((dt.datetime.fromisoformat(s) - dt.datetime.now()).total_seconds() / 3600, 2)
    except ValueError:
        return None


def real_time():   # the machines' clocks can be wrong, a web server's isn't
    try:
        with urllib.request.urlopen(urllib.request.Request("https://huggingface.co", method="HEAD"), timeout=10) as r:
            return email.utils.parsedate_to_datetime(r.headers["Date"]).isoformat()
    except Exception:
        return None


def main(event):
    if event and os.path.exists(OUT) and time.time() - os.path.getmtime(OUT) < 300:
        return   # an upload that is being retried
    nodes = ask("sinfo", "-h", "-N", "-p", "gpu", "-O", "NodeHost:20,StateLong:20,Gres:40,GresUsed:60")
    queue = ask("squeue", "-h", "-r", "-p", "gpu,gpu_preempt", "-t", "RUNNING,PENDING", "-o", "%P|%T|%b|%D|%M|%L|%S|%N|%r|%u")
    res = ask("scontrol", "show", "res", "-o")
    machines = [dict(name=n, state=s, gpus=gpus(g), used=gpus(u), open=re.fullmatch(r"(idle|mixed|allocated|planned)-?", s) is not None)
                for n, s, g, u in (l.split() for l in nodes or [] if len(l.split()) == 4)]
    for m in machines:
        m["free"] = m["gpus"] - m["used"] if m["open"] else 0
    running, waiting = [], []
    for l in queue or []:
        part, state, g, n, ran, left, start, node, why, user = l.split("|")
        job = dict(partition=part, gpus=gpus(g) * int(n), ours=user == getpass.getuser())
        if state == "RUNNING":
            running.append(dict(job, machine=node, hours_run=hours(ran), hours_left=hours(left)))
        else:
            waiting.append(dict(job, reason=why, starts_in_hours=starts_in(start)))
    running.sort(key=lambda j: (j["hours_left"] is None, j["hours_left"]))
    row = dict(time_utc=real_time(), machine_clock=dt.datetime.now().astimezone().isoformat(timespec="seconds"), event=event,
               answered=dict(sinfo=nodes is not None, squeue=queue is not None, reservations=res is not None),
               summary=dict(machines=len(machines), machines_open=sum(m["open"] for m in machines),
                            machines_fully_free=sum(m["open"] and m["used"] == 0 for m in machines),
                            gpus=sum(m["gpus"] for m in machines), gpus_free=sum(m["free"] for m in machines),
                            most_free_on_one_machine=max([m["free"] for m in machines], default=0),
                            jobs_running=len(running), jobs_waiting=len(waiting), gpus_waited_for=sum(j["gpus"] for j in waiting),
                            next_job_ends_within_hours=running[0]["hours_left"] if running else None),
               machines=machines, running=running, waiting=waiting,
               reservations=[dict(re.findall(r"\b(StartTime|EndTime|Nodes|Flags|State)=(\S+)", l)) for l in res or [] if "StartTime=" in l])
    with open(OUT, "a") as f:
        f.write(json.dumps(row) + "\n")
    print("cluster:", json.dumps(row["summary"]))


if __name__ == "__main__":
    try:
        main(" ".join(sys.argv[1:]))
    except Exception as e:
        print("cluster status not saved:", type(e).__name__, e)
