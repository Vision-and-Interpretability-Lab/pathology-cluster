#!/bin/bash
# Called by `bash slurm.sh go GPUS NAME...`. Asks for the two keys, shows the link of the status page, and does the rest in the background:
# setup, GPU check, test, start. Safe to run again at any time: it never cancels or resubmits a job, and skips what is done.
cd "$(dirname "$0")"; mkdir -p runs
export NAME PART TIME
N="$1"; [[ "$N" =~ ^[1-8]$ ]] && [ $# -ge 2 ] || { echo "First the number of GPUs, 1 to 8, then the names: bash slurm.sh go 8 all"; exit 1; }; shift
stage() { python3 - "$@" <<'P'
import json, os, sys
with open("runs/stage.part", "w") as f: json.dump(dict(text=sys.argv[2], busy=sys.argv[1] == "busy", stopped=sys.argv[1] == "stopped"), f)
os.replace("runs/stage.part", "runs/stage.json")
P
}
queued() { squeue -h -u "$USER" -n "$1" -o "%i|%T|%R" 2>/dev/null; }
stop() { stage stopped "stopped at: $1. The last lines are below. Fix it, then run the same command again."; exit 1; }
earlier() {  # an earlier setup or start of this same folder, still running in another window
  local p; for p in $(pgrep -u "$(id -u)" -f 'setup\.sh|slurm\.sh (setup|gpu|test|start)'); do [ "$(readlink "/proc/$p/cwd")" = "$PWD" ] && return 0; done; return 1
}
if [ "$GO_STEP" = work ]; then
  exec 9> runs/go.lock; flock -n 9 || exit 0
  while earlier; do stage busy "an earlier command in this folder is still installing or starting something, waiting for it"; sleep 20; done
  if [ -z "$(queued "$NAME")" ]; then
    stage busy "installing and downloading, about 45 GB the first time"
    bash setup.sh 9>&- || stop "installing and downloading"
    if ! grep -q "TEST PASSED" runs/test.log 2>/dev/null; then
      ours=
      if [ -z "$(queued "$NAME-test")" ]; then
        stage busy "asking for one GPU for a quick check"
        bash slurm.sh gpu < /dev/null 9>&- || stop "the GPU check"
        stage busy "timing the real runs on one GPU"
        bash slurm.sh test 9>&- || stop "starting the test"; ours=1
      fi
      stage busy "timing the real runs on one GPU"
      while [ -n "$(queued "$NAME-test")" ]; do sleep 20; done; sleep 10
      cat runs/test.log; grep -q "TEST PASSED" runs/test.log || stop "the test"
      [ -n "$ours" ] || sleep 90   # an earlier command may be about to start the runs itself
    fi
    if [ -z "$(queued "$NAME")" ]; then 
      bash slurm.sh start "$N" "$@" > runs/start.txt 2>&1 9>&-; RC=$?; cat runs/start.txt
      if grep -q "Nothing to run" runs/start.txt; then :; else
      [ $RC = 0 ] || [ -n "$(queued "$NAME")" ] || stop "starting the runs"; fi
    fi
  fi
  # the rest comes after the first runs are in the queue, so they never wait for it
  stage busy "the first runs are in Slurm's hands. Downloading and preparing the pictures for the outline, cell, tumour map and HER2 runs, about 20 GB"
  bash setup.sh more > runs/more.txt 2>&1 9>&-; RC=$?; cat runs/more.txt
  unset HF_READ_TOKEN
  bash slurm.sh start "$N" "$@" > runs/start.txt 2>&1 9>&-; S=$?; cat runs/start.txt
  LEFT=
  if [ $RC != 0 ]; then echo; tail -20 runs/more.txt; LEFT="the pictures (runs/more.txt)"; fi
  [ $S = 0 ] || grep -q "Nothing to run" runs/start.txt || stop "starting the outline, cell, tumour map and HER2 runs"
  . ./env.sh
  NEED=" $("$PY" run.py --sets "$@") "
  for SET in dividing-cells prostate-crowd lymph-node breast-type; do
    [[ "$NEED" == *" $SET "* ]] || continue  # one set not working out must not hold up the other
    stage busy "the other runs are in Slurm's hands. Cutting the public slides for $SET into tiles, which takes hours. Its runs join the queue after that"
    bash setup.sh slides $SET > runs/slides-$SET.txt 2>&1 9>&- || { echo; tail -8 runs/slides-$SET.txt; LEFT="$LEFT $SET (runs/slides-$SET.txt)"; continue; }
    bash slurm.sh start "$N" "$@" > runs/start.txt 2>&1 9>&-; S=$?; cat runs/start.txt
    [ $S = 0 ] || grep -q "Nothing to run" runs/start.txt || stop "starting the $SET runs"
  done
  if [ -n "$LEFT" ]; then stage stopped "the runs are in Slurm's hands, but these are not ready yet: $LEFT. The last lines are below. Running the same command again tries them again."; exit 1; fi
  if grep -q "Nothing to run" runs/start.txt; then stage done "all of these runs are finished"; exit 0; fi
  stage done "the test has passed and all runs are in Slurm's hands"
  exit 0
fi
python3 -c 1 2>/dev/null || { echo "No python3 on this machine."; exit 1; }
if [ ! -f bundle/checked.json ] && [ "$(df -Pk . | awk 'NR==2 {print $4}')" -lt 110000000 ]; then df -h .; echo "STOPPED: less than 110 GB free here."; exit 1; fi
# Key 1 can only write to the status page's repo. It stays in this folder, because the page is updated for as long as the runs last.
LINK=
[ ! -f .hf_page_token ] || LINK="$(python3 page.py check 2> runs/check.txt)" || cat runs/check.txt
while [ -z "$LINK" ]; do
  read -rsp "Key that can write to pathology-runs (hidden, kept in this folder): " K || { echo; exit 1; }; echo
  (umask 077; printf %s "$K" > .hf_page_token); unset K
  LINK="$(python3 page.py check 2> runs/check.txt)" || { cat runs/check.txt; rm -f .hf_page_token; LINK=; }
done
# Key 2 can only read the tiles and the gated models. It is used for the download and never written to disk.
whole() { [ -f tasks/kidney_grade.csv ] && . ./env.sh && "$PY" src/get_data.py --more --check; }
while ! (whole) 2>/dev/null; do
  read -rsp "Read-only key for the tiles and models (hidden, not saved): " HF_READ_TOKEN || { echo; exit 1; }; echo; export HF_READ_TOKEN
  python3 page.py check-read 2> runs/check.txt && break; cat runs/check.txt
done
rm -f runs/check.txt
echo "=== $(date) go $N $*" >> runs/go.log
GO_STEP=work nohup setsid bash go.sh "$N" "$@" >> runs/go.log 2>&1 < /dev/null &
unset HF_READ_TOKEN
bash slurm.sh page quiet
echo "Follow it here, you can close this window: $LINK"
