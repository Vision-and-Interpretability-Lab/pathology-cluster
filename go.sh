#!/bin/bash
# Called by `bash slurm.sh go GPUS NAME...`. Asks for the Hugging Face key the first time, shows the link of the status page, and does the rest in the background:
# setup and start. No separate test: every job checks the machine first, and the queue stops itself if the first runs all fail. Safe to run again at any time: it never cancels or resubmits a job, and skips what is done.
cd -P "$(dirname "$0")"; mkdir -p runs
export NAME PART TIME; echo "$NAME" > runs/name
N="$1"; [[ "$N" =~ ^[1-8]$ ]] && [ $# -ge 2 ] || { echo "First the number of GPUs, 1 to 8, then the names: bash slurm.sh go 8 all"; exit 1; }; shift
stage() { python3 - "$@" <<'P'
import json, os, sys
p = "runs/%s.json" % os.environ.get("ABOUT", "stage")
with open(p + ".part", "w") as f: json.dump(dict(text=sys.argv[2], busy=sys.argv[1] == "busy", stopped=sys.argv[1] == "stopped"), f)
os.replace(p + ".part", p)
P
}
queued() { squeue -h -u "$USER" -n "$1" -o "%i|%T|%R" 2>/dev/null; }
stop() { stage stopped "stopped at: $1. The last lines are below. Fix it, then run the same command again."; exit 1; }
earlier() {  # an earlier setup or start of this same folder, still running in another window
  local p; for p in $(pgrep -u "$(id -u)" -f 'setup\.sh|slurm\.sh (setup|gpu|test|start)'); do [ "$(readlink "/proc/$p/cwd")" = "$PWD" ] && return 0; done; return 1
}
again() {  # what to show, how many tries, command: starts it again 5 minutes after it failed. What has been downloaded stays. Every line goes into runs/downloads.log with the time
  local what=$1 n=$2 k; shift 2
  for k in $(seq "$n"); do
    stage busy "$what$([ "$k" = 1 ] || echo " (try $k of $n)")"
    { echo "=== $what, try $k of $n"; "$@" 2>&1 && echo "=== done" || { echo "=== FAILED"; false; }; } > >(while IFS= read -r l; do echo "$(TZ=Asia/Kolkata date '+%d %b %H:%M:%S')  $l"; done >> runs/downloads.log) && return 0
    [ "$k" = "$n" ] || { stage busy "$what: it failed and starts again by itself in 5 minutes (after try $k of $n)"; sleep 300; }
  done; tail -n 12 runs/downloads.log; return 1
}
data() {  # everything else, part by part, while the first runs are tested and trained
  local SET NEED LEFT= ABOUT=data; export ABOUT; . ./env.sh
  if again "downloading the other slides and models, about 25 GB" 24 bash setup.sh data; then   # the tumour map is made from all slides, so the pictures come after them
    again "downloading and preparing the pictures for the outline, cell, tumour map and HER2 runs, about 20 GB" 3 bash setup.sh more || LEFT="some pictures"
  else LEFT="slides, models and pictures"; fi
  NEED=" $("$PY" run.py --sets "$@") "
  for SET in dividing-cells prostate-crowd lymph-node breast-type breast-grade her2-full; do
    [[ "$NEED" == *" $SET "* ]] || continue
    again "cutting the public slides for $SET into tiles, which takes hours" 3 bash setup.sh slides $SET || LEFT="$LEFT${LEFT:+, }$SET"
  done
  if [ -n "$LEFT" ]; then stage stopped "not ready: $LEFT. Why: bash slurm.sh downloads"; else stage done "everything is here"; fi
  echo "$LEFT" > runs/left.txt
}
if [ "$GO_STEP" = work ]; then
  exec 9> runs/go.lock; flock -n 9 || exit 0
  while earlier; do stage busy "an earlier command in this folder is still installing or starting something, waiting for it"; sleep 20; done
  if [ -z "$(queued "$NAME")" ]; then
    again "installing, and downloading what the first runs need: SORCE and H-optimus-0, 6 GB" 24 env DATA=first bash setup.sh 9>&- || stop "installing and downloading"
  fi
  rm -f runs/left.txt; data "$@" 9>&- & REST=$!
  unset HF_READ_TOKEN   # only the downloads need it, and Slurm would keep a copy
  . ./env.sh; READY= BAD=0
  while :; do   # runs join as their data arrives
    [ -z "$READY" ] || [ ! -s runs/STOPPED ] || stop "training: the first runs all failed"
    kill -0 $REST 2>/dev/null; GOING=$?
    NOW="$("$PY" run.py --ready "$@")"
    if [ "$NOW" != "$READY" ]; then
      bash slurm.sh start "$N" "$@" > runs/start.txt 2>&1 9>&-; RC=$?; cat runs/start.txt
      if [ $RC != 0 ] && ! grep -q "Nothing to run" runs/start.txt; then   # Slurm may be busy for a moment
        BAD=$((BAD + 1)); [ $BAD -lt 10 ] || stop "starting the runs"; sleep 60; continue
      fi
      BAD=0; READY="$NOW"; stage busy "$(wc -w <<< "$READY" | tr -d ' ') runs are in Slurm's hands or finished. The others join by themselves as their data arrives"
    fi
    [ $GOING = 0 ] || break; sleep 60
  done
  [ -n "$(queued "$NAME")" ] || bash slurm.sh start "$N" "$@" > runs/start.txt 2>&1 9>&-   # the last job may have ended just as the last data came
  LEFT="$(cat runs/left.txt 2>/dev/null || echo "the downloads stopped early")"
  if [ -n "$LEFT" ]; then stage stopped "the other runs are in Slurm's hands, but these are not ready yet: $LEFT. The last lines are below. Running the same command again tries them again."; exit 1; fi
  if grep -q "Nothing to run" runs/start.txt; then stage done "all of these runs are finished"; exit 0; fi
  stage done "all runs are in Slurm's hands"
  exit 0
fi
python3 -c 1 2>/dev/null || { echo "No python3 on this machine."; exit 1; }
if [ ! -f bundle/checked.json ] && [ $(( $(df -Pk . | awk 'NR==2 {print $4}') + $(du -sk bundle env 2>/dev/null | awk '{s += $1} END {print s + 0}') )) -lt 110000000 ]; then df -h .; echo "STOPPED: less than 110 GB free here."; exit 1; fi
# A folder that an older version of this code has used. Its downloads, packages and saved tile numbers are kept. Its work is stopped and its results are
# set aside, because they come from the old patient split. Only this folder's own processes and jobs are touched.
SPLIT=2
if [ "$(cat runs/split 2>/dev/null)" != $SPLIT ]; then
  for p in $(pgrep -u "$(id -u)" -f 'go\.sh|setup\.sh|get_data\.py|prep\.py|cut\.py|page\.py|hf_upload\.py|pip install'); do
    [ "$p" = $$ ] || [ "$p" = $PPID ] || [ "$(readlink "/proc/$p/cwd")" != "$PWD" ] || kill "$p" 2>/dev/null
  done
  sleep 2
  OLD="$(squeue -h -u "$USER" -n "$NAME,$NAME-test" -o "%i %Z" 2>/dev/null | awk -v d="$PWD" '$2 == d {print $1}')"
  [ -z "$OLD" ] || { echo "Stopping this folder's own older jobs: "$OLD; scancel $OLD; sleep 5; }
  if [ -e runs/queue.log ] || [ -d runs/read-hoptimus-kidney ]; then mv runs "runs-old-split-$(date +%Y%m%d-%H%M%S)"; mkdir -p runs; fi
  [ ! -e prepared/breast-type ] && [ ! -e prepared/breast-type.part ] || rm -rf data/pathology-slide-tiles/data/*/tcga_brca features/*/tcga_brca tasks/breast_type.csv
  rm -rf prepared/tumour-map prepared/prostate-glands prepared/prostate-tumour prepared/breast-type prepared/breast-type.part   # cut again with the new split
  rm -f runs/go.lock runs/stage.json runs/STOPPED runs/added.txt; echo "$NAME" > runs/name; echo $SPLIT > runs/split
fi
if [ "$KEYS" = limited ] || [ -f .hf_page_token ]; then
  # Key 1 can only write to the status page's repo. It stays in this folder, because the page is updated for as long as the runs last.
  unset HF_TOKEN; LINK=
  [ ! -f .hf_page_token ] || LINK="$(python3 page.py check 2> runs/check.txt)" || cat runs/check.txt
  while [ -z "$LINK" ]; do
    read -rsp "Key 1 of 2. The key that can WRITE to your pathology-runs repo on Hugging Face (stays hidden while you paste, kept in this folder): " K || { echo; exit 1; }; echo
    (umask 077; printf %s "$K" > .hf_page_token); unset K
    LINK="$(python3 page.py check 2> runs/check.txt)" || { cat runs/check.txt; rm -f .hf_page_token; LINK=; }
  done
  if [ -s .pathology_token ]; then   # the one key an older version saved here: used for this download, then gone from this folder
    HF_READ_TOKEN="$(cat .pathology_token)"; export HF_READ_TOKEN
    if python3 page.py check-limited 2> runs/check.txt; then rm -f .pathology_token; echo "Using the key that was saved here for the download. It is now deleted from this folder."; else cat runs/check.txt; unset HF_READ_TOKEN; fi
  fi
  # Key 2 can only read the tiles and the models. It is used for the download and never written to disk.
  whole() { [ -f tasks/kidney_grade.csv ] && . ./env.sh && "$PY" src/get_data.py --more --check; }
  while [ -z "$HF_READ_TOKEN" ] && ! (whole) 2>/dev/null; do
    read -rsp "Key 2 of 2. The READ-ONLY key that can open your pathology data sets and the models (stays hidden, not saved): " HF_READ_TOKEN || { echo; exit 1; }; echo; export HF_READ_TOKEN
    python3 page.py check-limited 2> runs/check.txt && break; cat runs/check.txt; unset HF_READ_TOKEN
  done
else
  # One key for the page, the downloads and the uploads. Saved in this folder once it has passed the check, and asked for again only if it stops working.
  K="$(cat .pathology_token 2>/dev/null)"
  while :; do
    [ -n "$K" ] || { read -rsp "Hugging Face key (hidden, saved in this folder): " K || { echo; exit 1; }; echo; }
    export HF_TOKEN="$K"; K=
    LINK="$(python3 page.py check 2> runs/check.txt)" && break; cat runs/check.txt
  done
  (umask 077; printf %s "$HF_TOKEN" > .pathology_token.part) && mv .pathology_token.part .pathology_token
  rm -f .hf_token   # names older versions used
fi
rm -f runs/check.txt
echo "=== $(date) go $N $*" >> runs/go.log
if [ -z "$(queued "$NAME")" ]; then   # before any training is queued, this go takes over from an earlier one. Downloads go on where they were
  for p in $(pgrep -u "$(id -u)" -f 'go\.sh'); do
    [ "$(readlink "/proc/$p/cwd")" = "$PWD" ] && tr '\0' '\n' < "/proc/$p/environ" 2>/dev/null | grep -qx GO_STEP=work && kill -- "-$(ps -o pgid= -p "$p" | tr -d ' ')" 2>/dev/null
  done; flock -w 20 runs/go.lock true
fi
( flock -n 9 && stage busy "starting" ) 9> runs/go.lock   # not if an earlier go is still at work
GO_STEP=work nohup setsid bash go.sh "$N" "$@" >> runs/go.log 2>&1 < /dev/null &
unset HF_READ_TOKEN
bash slurm.sh page quiet
echo "Follow it here, you can close this window: $LINK"
[ ! -t 1 ] || { sleep 5; exec bash slurm.sh wait; }
