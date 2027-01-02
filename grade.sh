#!/bin/bash
# A second worker, started by go.sh in the background beside the usual one. From its first minute it sees to it that the runs are trained: whenever nobody holds
# runs/go.lock and runs are ready and unfinished, it starts a usual worker, which submits through the same lock and job name as always, so there is only ever one
# that submits. It never stops or signals another worker. Beside that, each in its own background part: it fetches the sets of src/full.py that the runs need
# (the tiles that src/vm.py cuts on rented machines and src/push.py sends to a public Hugging Face set, named in full.repo), and cuts the public slide sets that are
# still missing, all at the same time, a set that an older worker may be cutting left to that one. full.runs may name more runs or groups for it to schedule, such as
# the extra groups: full-read full-heads full-tuned. Its own lock, so running `go` twice does no harm. Logs: runs/grade.log, runs/full-SET.log, runs/slides-SET.log.
# A separate file, and setup.sh is read in, not started: go.sh waits for anything called setup.sh that installs.
cd -P "$(dirname "$0")"; mkdir -p runs; N="$1"; shift
set -- "$@" $(cat full.runs 2>/dev/null)   # more runs or groups, if someone wants them
unset GO_STEP HF_READ_TOKEN
say() { echo "$(TZ=Asia/Kolkata date '+%d %b %H:%M:%S')  $*"; }
part() { ( . ./setup.sh "$@" ) 9>&-; }   # one part of setup.sh
again() {  # what, command: until it works, with longer and longer pauses
  local what=$1 k=0 pause; shift
  while :; do
    k=$((k + 1)); say "=== $what, try $k"; "$@" 9>&- && { say "=== done"; return 0; }
    pause=$((k < 6 ? 5 : 30)); say "=== not yet, again in $pause minutes"; sleep $((pause * 60)) 9>&-
  done
}
fetch() {  # a set of src/full.py, once it is whole on the Hugging Face set named in full.repo (public: no key). No name yet: it waits, and says so once, also on the page
  local was= R; exec 6> "runs/full-$1.lock"; flock -n 6 || { say "=== another fetch of $1 is at work"; return 0; }
  until [ -f "prepared/$1/index.csv" ]; do
    R="$(cat full.repo 2>/dev/null)"
    if [ -z "$R" ]; then
      [ -n "$was" ] || { say "=== $1 waits: no tiles repository is named. Write it into full.repo, one line: NAME/REPO"; echo "$(TZ=Asia/Kolkata date '+%d %b %H:%M:%S')  $1 waits: no tiles repository is named in full.repo" >> runs/downloads.log; }
      was=1; sleep 1800; continue
    fi
    "$PY" -u src/full.py get "$1" --repo "$R" && break
    say "=== $1 is not whole on $R yet, or the fetch failed; again in 30 minutes"; sleep 1800
  done
  say "=== $1 is here"
}
exec 9> runs/grade.lock; flock -n 9 || exit 0
until [ -n "$PATHOLOGY_PYTHON" ] || [ -f env/installed ]; do sleep 60 9>&-; done   # a new folder: the usual worker installs first
. ./env.sh
NEED= PARTS= WORKER= STARTED= ENDED= HELD=
alive() { local p; for p in $PARTS $WORKER; do kill -0 "$p" 2>/dev/null && return 0; done; return 1; }
while :; do   # only what run.py says when it answers counts; an error is "don't know", and asked again in a minute
  if [ -z "$NEED" ]; then   # the data parts, each in the background, once
    if S="$("$PY" run.py --sets "$@")"; then
      NEED=" $S "
      for SETS in prostate-crowd lymph-node "breast-type breast-grade" her2-full dividing-cells; do   # breast-grade is made from breast-type
        for SET in $SETS; do [[ "$NEED" != *" $SET "* ]] || again "cutting the public slides for $SET" part slides "$SET"; done 9>&- >> "runs/slides-${SETS%% *}.log" 2>&1 < /dev/null & PARTS="$PARTS $!"
      done
      for SET in $S; do [[ "$SET" != full-* ]] || { fetch "$SET" 9>&- >> "runs/$SET.log" 2>&1 < /dev/null & PARTS="$PARTS $!"; }; done
    else say "run.py did not answer, asked again in a minute"; fi
  fi
  if [ -n "$WORKER" ] && ! kill -0 "$WORKER" 2>/dev/null; then   # the worker this started has ended. 0: done; 3: done, but single runs were given up
    wait "$WORKER"; r=$?; WORKER=; [ $r = 4 ] || ENDED="$STARTED"   # 4: another worker was faster, and is at work
    [ $r = 0 ] || [ $r = 3 ] || [ $r = 4 ] || [ -s runs/STOPPED ] || echo "a worker ended with $r, see runs/go.log" > runs/STOPPED   # a stop of all training, kept for every worker
  fi
  if LEFT="$("$PY" run.py --left "$@")" && TODO="$("$PY" run.py --todo "$@")"; then
    [ -n "$LEFT" ] || alive || break
    if [ ! -s runs/STOPPED ] && [ -z "$(find runs -maxdepth 1 -name 'STOPPED.lifted-*' -newer runs/stage.json 2>/dev/null)" ] && grep -q '"stopped": true' runs/stage.json 2>/dev/null && grep -q '"text": "stopped at: training' runs/stage.json; then
      sed -n 's/.*"text": "\([^"]*\)".*/\1/p' runs/stage.json > runs/STOPPED   # an older worker stops all training only in its page: kept as a stop for every worker too
    fi
    if [ -s runs/STOPPED ]; then   # training was stopped for all runs, by whichever worker: none starts until someone runs go again, which lifts it
      [ -n "$HELD" ] || say "=== training is stopped for all runs: $(head -c 200 runs/STOPPED). No worker starts until go is run again"; HELD=1
    elif [ -n "$TODO" ] && [ "$TODO" != "$ENDED" ] && [ -z "$WORKER" ] && ( flock -n 8 ) 8> runs/go.lock; then   # nobody looks after the training, and there is something new to train
      HELD=
      say "=== no usual worker is at work and $(wc -w <<< "$TODO" | tr -d ' ') runs are ready and unfinished, so a new one starts"
      bash slurm.sh page quiet 9>&-
      GO_STEP=work bash go.sh "$N" "$@" >> runs/go.log 2>&1 < /dev/null 9>&- & WORKER=$! STARTED="$TODO"   # if another one was faster, this one ends at once. A worker that ended is not started again for the same list
    fi
  else say "run.py did not answer, asked again in a minute"; fi
  sleep 60 9>&-
done
say "=== all of these runs are finished or given up"
