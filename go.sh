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
idle() { local q; q="$(squeue -h -u "$USER" -n "$NAME" -o %i 2>/dev/null)" && [ -z "$q" ]; }   # false as well when Slurm doesn't answer
again() {  # what to show, how many tries (0: until it works), command. What has been downloaded stays. Every line goes into runs/downloads.log with the time
  local what=$1 n=$2 k=0 pause; shift 2
  while :; do
    k=$((k + 1)); stage busy "$what$([ "$k" = 1 ] || echo " (try $k)")"
    { echo "=== $what, try $k"; "$@" 2>&1 && echo "=== done" || { echo "=== FAILED"; false; }; } > >(while IFS= read -r l; do echo "$(TZ=Asia/Kolkata date '+%d %b %H:%M:%S')  $l"; done >> runs/downloads.log) && return 0
    [ "$k" != "$n" ] || return 1
    pause=$((k < 6 ? 5 : 30)); stage busy "$what: try $k failed, it starts again by itself in $pause minutes. Why: $(grep -v ' === ' runs/downloads.log | tail -n 1 | cut -c1-200)"; sleep $((pause * 60))
  done
}
data() {  # everything else, part by part, while the first runs are trained. Goes on until all of it is here
  local SET NEED LEFT ABOUT=data; export ABOUT; . ./env.sh
  again "downloading the other slides and models, about 25 GB" 0 bash setup.sh data   # the tumour map is made from all slides, so the pictures come after them
  while :; do
    LEFT=
    again "downloading and preparing the pictures for the outline, cell, tumour map and HER2 runs, about 20 GB" 1 bash setup.sh more || LEFT="some pictures"
    NEED=" $("$PY" run.py --sets "$@") "
    for SET in dividing-cells prostate-crowd lymph-node breast-type breast-grade her2-full; do   # one set not working out must not hold up the others
      [[ "$NEED" == *" $SET "* ]] || continue
      again "cutting the public slides for $SET into tiles, which takes hours" 1 bash setup.sh slides $SET || LEFT="$LEFT${LEFT:+, }$SET"
    done
    [ -n "$LEFT" ] || break
    stage busy "not ready yet: $LEFT. Tried again every 30 minutes. Why: bash slurm.sh downloads"; sleep 1800
  done
  stage done "everything is here"
}
if [ "$GO_STEP" = work ]; then
  exec 9> runs/go.lock; flock -n 9 || exit 0
  while earlier; do stage busy "an earlier command in this folder is still installing or starting something, waiting for it"; sleep 20; done
  [ -n "$(queued "$NAME")" ] || again "installing, and downloading what the first runs need: SORCE and H-optimus-0, 6 GB" 0 env DATA=first bash setup.sh 9>&-
  data "$@" 9>&- & REST=$!
  unset HF_READ_TOKEN   # only the downloads need it, and Slurm would keep a copy
  . ./env.sh; READY= BAD=0 SAME=0 MARK= SENT=
  while :; do   # stays until every run is finished: runs join as their data arrives, and new jobs follow when the first three are used up
    [ -z "$READY" ] || [ ! -s runs/STOPPED ] || stop "training: the first runs all failed"
    kill -0 $REST 2>/dev/null; GOING=$?
    NOW="$("$PY" run.py --ready "$@")"
    if [ "$NOW" != "$READY" ] || idle; then
      if [ "$NOW" = "$READY" ] && [ -n "$SENT" ]; then   # the jobs have ended. Did they get anywhere?
        WAS="$MARK"; MARK="$(cat runs/*/log.jsonl 2>/dev/null | wc -l) $(ls runs/*/DONE 2>/dev/null | wc -l)"; SENT=
        if [ "$MARK" = "$WAS" ]; then SAME=$((SAME + 1)); else SAME=0; fi
        [ $SAME -lt 2 ] || stop "training: the last two rounds of jobs got nothing done. See how they ended, on this page"
      fi
      JOBS=$([ $SAME = 0 ] || echo 1) bash slurm.sh start "$N" "$@" > runs/start.txt 2>&1 9>&-; RC=$?; cat runs/start.txt
      if grep -q "Nothing to run" runs/start.txt; then
        if [ $GOING != 0 ]; then
          [ ! -f runs/.hf/config.json ] || again "all training has ended, sending the last results to Hugging Face" 0 "$PY" hf_upload.py all
          FAILED="$("$PY" run.py --failed "$@")"
          [ -z "$FAILED" ] || stop "the end. Everything else is finished, but these runs failed 3 times or need one that did: $FAILED"
          stage done "all of these runs are finished"; exit 0
        fi
      elif [ $RC != 0 ]; then   # Slurm may be busy or down for a while
        BAD=$((BAD + 1)); stage busy "Slurm didn't take the job, tried again every few minutes (try $BAD): $(tail -n 1 runs/start.txt | cut -c1-200)"; sleep $((BAD < 5 ? 60 : 300)); continue
      else SENT=1; fi
      BAD=0; READY="$NOW"; stage busy "$(wc -w <<< "$READY" | tr -d ' ') runs are in Slurm's hands or finished. $([ $GOING = 0 ] && echo "The others join by themselves as their data arrives" || echo "New jobs follow by themselves until all are finished")"
    fi
    sleep 60
  done
fi
ask_hub() {  # page.py check or check-limited. A bad moment at Hugging Face (75) is not a bad key: it waits and asks again by itself
  local r; while :; do
    python3 page.py "$1" 2> runs/check.txt; r=$?; [ $r = 75 ] || return $r
    { cat runs/check.txt; echo "Trying again in 30 seconds. Nothing to do for you."; } >&2; sleep 30
  done
}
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
  [ ! -f .hf_page_token ] || LINK="$(ask_hub check)" || cat runs/check.txt
  while [ -z "$LINK" ]; do
    read -rsp "Key 1 of 2. The key that can WRITE to your pathology-runs repo on Hugging Face (stays hidden while you paste, kept in this folder): " K || { echo; exit 1; }; echo
    (umask 077; printf %s "$K" > .hf_page_token); unset K
    LINK="$(ask_hub check)" || { cat runs/check.txt; rm -f .hf_page_token; LINK=; }
  done
  if [ -s .pathology_token ]; then   # the one key an older version saved here: used for this download, then gone from this folder
    HF_READ_TOKEN="$(cat .pathology_token)"; export HF_READ_TOKEN
    if ask_hub check-limited; then rm -f .pathology_token; echo "Using the key that was saved here for the download. It is now deleted from this folder."; else cat runs/check.txt; unset HF_READ_TOKEN; fi
  fi
  # Key 2 can only read the tiles and the models. It is used for the download and never written to disk.
  whole() { [ -f tasks/kidney_grade.csv ] && . ./env.sh && "$PY" src/get_data.py --more --check; }
  while [ -z "$HF_READ_TOKEN" ] && ! (whole) 2>/dev/null; do
    read -rsp "Key 2 of 2. The READ-ONLY key that can open your pathology data sets and the models (stays hidden, not saved): " HF_READ_TOKEN || { echo; exit 1; }; echo; export HF_READ_TOKEN
    ask_hub check-limited && break; cat runs/check.txt; unset HF_READ_TOKEN
  done
else
  # One key for the page, the downloads and the uploads. Saved in this folder once it has passed the check, and asked for again only if it stops working.
  K="$(cat .pathology_token 2>/dev/null)"
  while :; do
    [ -n "$K" ] || { read -rsp "Hugging Face key (hidden, saved in this folder): " K || { echo; exit 1; }; echo; }
    export HF_TOKEN="$K"; K=
    LINK="$(ask_hub check)" && break; cat runs/check.txt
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
