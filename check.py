"""Preflight inside a job; --bench also times real training steps at full size. The GPU numbers come from PyTorch, never from nvidia-smi."""
import csv, json, os, re, shutil, subprocess, sys, tempfile, time
from run import EXP, JOBS, ROOT, command, done, here, unprepared, wanted

bad, bench = [], "--bench" in sys.argv


def ok(cond, msg, fix=""):
    print(("  ok    " if cond else "  FAIL  ") + msg + ("" if cond or not fix else "\n        -> " + fix), flush=True)
    if not cond:
        bad.append(msg)


TIMED = ("tuned-kidney-grade-fold1", "scratch-kidney-grade-fold1", "tuned-kidney-grade-tcga-fold1", "scratch-kidney-grade-tcga-fold1")
TIMED = [n for n in TIMED if not unprepared(n)]   # the rest of the data may still be on its way
todo = list(TIMED) if bench else [n for n in wanted(os.environ.get("DO", "")) if not done(n)]
need, models = {d for n in todo for d in JOBS[n]["datasets"]}, {m for n in todo for m in JOBS[n]["models"]}
T = f"{ROOT}/data/pathology-slide-tiles"
try:
    want = [r["file"] for r in csv.DictReader(open(f"{T}/slides.csv", encoding="utf-8")) if r["status"] == "on Hugging Face" and r["dataset"] in need]
    sizes = {f: n for part in json.load(open(f"{ROOT}/bundle/checked.json")).values() for f, n in part.items()}
    lost = [f for f in want if not os.path.exists(f"{T}/{f}") or os.path.getsize(f"{T}/{f}") != sizes.get(f"pathology-slide-tiles/{f}")]
    ok(not lost, f"tiles of {len(want)} slides ({', '.join(sorted(need)) or 'none needed'})" + (f", {len(lost)} missing" if lost else ""), "bash slurm.sh setup")
    lost = [m for m in models if not any(f.startswith(f"models/{m}/") for f in sizes) or any(not os.path.exists(f"{ROOT}/bundle/{f}") or os.path.getsize(f"{ROOT}/bundle/{f}") != n for f, n in sizes.items() if f.startswith(f"models/{m}/"))]
    ok(not lost, f"models: {', '.join(sorted(models)) or 'none needed'}" + (f", missing: {', '.join(lost)}" if lost else ""), "bash slurm.sh setup")
except (OSError, ValueError) as e:
    ok(False, f"downloads ({e})", "bash slurm.sh setup")
tables = {JOBS[n]["flags"].split("--task ")[1].split()[0] for n in todo if "--task" in JOBS[n]["flags"]}
ok(all(os.path.exists(f"{ROOT}/tasks/{t}.csv") for t in tables), "task tables", "bash slurm.sh setup")
lost = sorted({s for n in todo for s in unprepared(n)})
ok(not lost, "picture sets" + (f", missing: {', '.join(lost)}" if lost else ""), "bash slurm.sh setup more")
free = shutil.disk_usage(ROOT).free / 1e9
ok(free > 20, f"disk: {free:.0f} GB free, 20 needed: about 6 for the numbers of all tiles, a few for saved training, the rest spare")
import torch
print(f"        PyTorch {torch.__version__}, built for CUDA {torch.version.cuda}")
ok(torch.cuda.is_available() and torch.cuda.device_count() > 0, "PyTorch sees a GPU", "bash slurm.sh gpu says why")
for i in range(torch.cuda.device_count()):
    d = torch.device("cuda", i)
    fr, tot = (x / 2**30 for x in torch.cuda.mem_get_info(i))
    a = torch.randn(8192, 8192, device=d, dtype=torch.bfloat16)
    for k in range(12):   # the first two are warm-up
        if k == 2:
            torch.cuda.synchronize(i)
            t = time.time()
        a @ a
    torch.cuda.synchronize(i)
    tf = 10 * 2 * 8192**3 / (time.time() - t) / 1e12
    print(f"        GPU {i}: {torch.cuda.get_device_name(i)}, {tot:.0f} GiB, {fr:.0f} free, {tf:.0f} TFLOPS")
    ok(fr > .85 * tot, f"GPU {i}: free memory", "another process is using this GPU")
    ok(tf > 60, f"GPU {i}: speed", "far below an A100 (about 200-300); another job may be running on it")
    del a
if bad:
    sys.exit("\nNOT READY: " + "; ".join(bad))
print("\nREADY")

if bench:
    torch.cuda.empty_cache()
    print("\nTiming 30 real training steps of each kind on GPU 0, then real scoring.", flush=True)
    tmp, hours = tempfile.mkdtemp(prefix="pathology_bench"), {}
    for n in TIMED:
        p = subprocess.run([*command(n, f"{tmp}/{n}"), "--bench", "30"], cwd=ROOT, capture_output=True, text=True, env=dict(os.environ, HF_HUB_OFFLINE="1"))
        m = re.search(r"bench: (.*at most ([\d.]+) hours)", p.stdout)
        if not m:
            sys.exit(f"{n} FAILED:\n{(p.stdout + p.stderr)[-3000:]}")
        hours[JOBS[n]["group"]] = float(m[2])
        print(f"  {n:<36}{m[1]}", flush=True)
    print("\nTiming the reading of 12 slides with each model.", flush=True)
    slides, read = {}, 0.
    for r in csv.DictReader(open(f"{T}/slides.csv", encoding="utf-8")):
        slides[r["dataset"]] = slides.get(r["dataset"], 0) + (r["status"] == "on Hugging Face")
    rate = {}
    for e in EXP:
        m = e["models"][0] if e["group"] == "read" else None
        if not m or m not in here() or not here() & set(e["datasets"]):   # 12 slides of any of its datasets are enough
            continue
        if m not in rate:
            p = subprocess.run([*command(e["name"], f"{tmp}/{m}"), "--out", f"{tmp}/features", "--limit", "12"], cwd=ROOT, capture_output=True, text=True, env=dict(os.environ, HF_HUB_OFFLINE="1"))
            v = re.findall(r"(\d+) tiles a second", p.stdout)
            if p.returncode or not v:
                sys.exit(f"{e['name']} FAILED:\n{(p.stdout + p.stderr)[-3000:]}")
            rate[m] = int(v[-1])
            print(f"  {m:<36}{v[-1]} tiles a second", flush=True)
        read += sum(slides[d] for d in e["datasets"]) * 270 / rate[m] / 3600
    shutil.rmtree(tmp)
    print("\nEach run stops early when it no longer improves, so these are upper limits.")
    for g, h in hours.items():
        k = sum(e["group"] == g for e in EXP)
        print(f"  {g:<14}{k} runs, at most {h * k:.1f} GPU-hours; on {k} GPUs at most {h:.1f} hours")
    print(f"  read          about {read:.1f} GPU-hours with {', '.join(rate)}")
    print("\nTEST PASSED")
