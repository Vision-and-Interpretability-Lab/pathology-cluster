#!/bin/bash
# Everything goes through this script. Run it on the login node; it asks Slurm for the GPUs. You never call sbatch or srun yourself.
#   bash slurm.sh go GPUs NAME...     EVERYTHING quietly in the background: install, start, and a live page on Hugging Face.
#                                     Safe to repeat: never cancels or resubmits a job. E.g.: bash slurm.sh go 8 all
#   KEYS=limited bash slurm.sh go 8 all   the same with two small keys instead of one wide one, see README
#   bash slurm.sh wait                what is running and waiting, every 2 minutes, then the dashboard once training starts (go does this by itself)
#   bash slurm.sh downloads           follow the downloads line by line: what, how much, how fast, how long still, every failure and new try
#   bash slurm.sh page                keep the live page up to date (go does this by itself)
#   bash slurm.sh setup               download and install (login machine, needs internet, safe to repeat)
#   bash slurm.sh setup more          the pictures for the outline, cell, tumour map and HER2 runs
#   bash slurm.sh setup slides SET    dividing-cells, prostate-crowd, lymph-node, breast-type, breast-grade or her2-full: public sets, takes hours
#   bash slurm.sh gpu                 can a job use a GPU? (seconds)
#   bash slurm.sh test                job: real training steps on one GPU, prints memory and hours
#   bash slurm.sh list                every run: its name, whether it is finished, what it is
#   bash slurm.sh start GPUs NAME...  start these runs or groups, e.g.: bash slurm.sh start 8 all
#                                     Finished ones are skipped, half-finished ones continue. Always say which: nothing starts by default
#   bash slurm.sh watch               live dashboard, Ctrl+C closes only the dashboard
#   bash slurm.sh status              waiting or running?
#   bash slurm.sh log [NAME]          follow the newest log, or one run's log
#   bash slurm.sh stop                stop; start again to continue from the last saved epoch
#   bash slurm.sh compare             the scores of every finished arm on the same validation patients
#   bash slurm.sh upload              put everything so far on Hugging Face. Jobs started with a key do this by themselves
#   bash slurm.sh pack                scores and logs in one small file
# Extra Slurm options, e.g. an account:  SLURM_ARGS="-A myaccount" bash slurm.sh start 4 tuned
# A second job next to the first:        NAME=pathology2 bash slurm.sh start 2 scratch   (NAME=pathology2 also for status and stop)
# Partition and time limit:              PART=gpu TIME=12:00:00 (the defaults)
# This script only ever touches jobs called $NAME, $NAME-test and $NAME-gpu.
cd -P "$(dirname "$0")"
TIME="${TIME:-12:00:00}"; PART="${PART:-gpu}"; NAME="${NAME:-$(cat runs/name 2>/dev/null || echo pathology)}"
[[ "$NAME" == pathology* ]] || { echo "NAME must start with pathology: other names may belong to other work."; exit 1; }
mkdir -p runs
[ -f .hf_page_token ] || [ ! -f .pathology_token ] || export HF_TOKEN="$(cat .pathology_token)"   # saved by go. Slurm passes HF_TOKEN on to the training jobs
submit() {  # job name, GPUs, time, log, what slurm_job.sh should do, more sbatch options
  local n=$1 g=$2 t=$3 log=$4 do=$5 c m x; shift 5
  c=$((g * 16)); m=$((g * 64))   # never more than the partition's biggest machine has (memory: 90% of it)
  x="$(sinfo -h -N -p "$PART" -o %c 2>/dev/null | sort -n | tail -1)"; [[ "$x" =~ ^[0-9]+$ ]] && [ "$x" -lt "$c" ] && c=$x
  x="$(sinfo -h -N -p "$PART" -o %m 2>/dev/null | sort -n | tail -1)"; [[ "$x" =~ ^[0-9]+$ ]] && [ $((x * 9 / 10240)) -lt "$m" ] && m=$((x * 9 / 10240))
  sbatch -p "$PART" $SLURM_ARGS -J "$n" --nodes=1 --ntasks=1 --gres=gpu:"$g" --cpus-per-task="$c" --mem="${m}G" \
    --time="$t" --output="$PWD/runs/$log" --chdir="$PWD" --export=ALL,DO="$do" "$@" "${SCRIPT:-slurm_job.sh}"
}
ready() {
  . ./env.sh
  [ -f bundle/checked.json ] && [ -f tasks/kidney_grade.csv ] || { echo "Downloads are incomplete. Run: bash slurm.sh setup"; exit 1; }
}
ask_key() {  # only if go hasn't saved one
  [ ! -f .hf_page_token ] || [ -n "$HF_TOKEN" ] || { echo "Limited keys: scores and logs go to the page, trained weights stay in runs/ here."; return 1; }
  [ -n "$HF_TOKEN" ] || [ ! -t 0 ] || { read -rsp "Hugging Face key (hidden, not saved): " HF_TOKEN; echo; export HF_TOKEN; }
  [ -n "$HF_TOKEN" ] || { echo "No key given."; return 1; }
}
hf_setup() {  # uploads never use a login saved on the machine
  ask_key || return 1
  . ./env.sh
  [ -f runs/.hf/config.json ] && [ -z "$HF_REPO" ] || "$PY" hf_upload.py setup
}
uploads() {  # the jobs upload by themselves; this steps in from the login node when the GPU machine can't (no internet)
  export PY NAME
  nohup bash -c 'while [ -n "$(squeue -h -u "$USER" -n "$NAME")" ]; do "$PY" hf_upload.py backup; sleep 60; done; "$PY" hf_upload.py all' >> runs/hf.log 2>&1 < /dev/null 8>&- &
}
case "${1:-}" in
  go)    export NAME PART TIME; exec bash go.sh "${@:2}" ;;
  page)  [ -f runs/page_repo.json ] || { echo "No page yet. Start with: bash slurm.sh go 8 all"; exit 1; }
         [ -f .hf_page_token ] || ask_key || exit 1
         export NAME PART; nohup setsid python3 page.py loop >> runs/page.log 2>&1 < /dev/null &
         [ "${2:-}" = quiet ] || echo "The page is being kept up to date. Log: runs/page.log" ;;
  wait)  export NAME PART; python3 page.py wait || exit 1; sleep 3; exec python3 dash.py ;;
  downloads) exec tail -n 40 -F runs/downloads.log ;;
  setup) exec bash setup.sh "${@:2}" ;;
  gpu)   exec env -u HF_TOKEN srun -p "$PART" $SLURM_ARGS -J $NAME-gpu --gres=gpu:1 --cpus-per-task=2 --mem=8G --time=00:05:00 python3 gpu_test.py ;;
  test)
    ready; unset HF_TOKEN; : > runs/test.log
    submit $NAME-test 1 01:00:00 test.log bench || exit 1
    echo "Follow it: bash slurm.sh log    (Ctrl+C stops only the display)" ;;
  start)
    ready
    N="${2:-}"; [[ "$N" =~ ^[1-8]$ ]] || { echo "First the number of GPUs, 1 to 8, then the names: bash slurm.sh start 8 all"; exit 1; }
    JOBS="${JOBS:-$([ "$N" -ge 3 ] && echo 3 || echo 4)}"
    exec 8> runs/submit.lock; flock 8   # one start at a time, so none loses the runs another adds
    Q="$(squeue -h -u "$USER" -n $NAME)" || { echo "Slurm does not answer"; exit 1; }
    if [ -n "$Q" ]; then   # no second job: the running one, or the next one to start, takes these along
      PLAN="$("$PY" run.py --plan "${@:3}")" || exit 1
      { cat runs/added.txt 2>/dev/null; tr + '\n' <<< "$PLAN"; } | sort -u > runs/added.part && mv runs/added.part runs/added.txt
      echo "Already queued or running, so nothing new was submitted. A running job takes these runs along as soon as it has room."; exit 0
    fi
    hf_setup || echo "Training WITHOUT uploading weights to Hugging Face."
    [ ! -s runs/STOPPED ] || { echo "Training was stopped for all runs: $(head -c 300 runs/STOPPED). Fix it, then: bash slurm.sh go $N ${*:3} (or remove runs/STOPPED)"; exit 1; }   # never lifted without a person
    PLAN="$("$PY" run.py --plan "${@:3}")" || exit 1; rm -f runs/added.txt
    K=$(awk -F+ '{print NF}' <<< "$PLAN")   # one run per GPU
    [ "$N" -le "$K" ] || { echo "Taking $K GPU(s), not $N: one run uses one GPU."; N=$K; }
    for i in $(seq "$JOBS"); do   # singleton: one at a time, each continues where the last one was cut off
      submit $NAME "$N" "$TIME" "slurm-%j.log" "$PLAN" --dependency=singleton || exit 1
    done
    [ -z "$HF_TOKEN" ] || [ ! -f runs/.hf/config.json ] || uploads
    echo; echo "$JOBS jobs queued; they run one after another past the time limit. Watch: bash slurm.sh watch" ;;
  watch)  export NAME; exec python3 dash.py ;;
  compare) . ./env.sh; exec "$PY" compare.py ;;
  status) squeue -u "$USER" -n $NAME,$NAME-test -o "%.10i %.12j %.9P %.10T %.10M %.10l %R" ;;
  list)   exec python3 dash.py --list ;;
  log)    D="${2:-}"
          F="${D:+runs/$D/train.log}"; F="${F:-$(ls -t runs/*.log 2>/dev/null | head -1)}"
          [ -f "$F" ] || { echo "No log yet."; exit 1; }; echo "== $F"; exec tail -n 40 -f "$F" ;;
  stop)   scancel -u "$USER" -n $NAME,$NAME-test; echo "Stopped. Continue with: bash slurm.sh start and the same names" ;;
  upload)
    hf_setup || exit 1
    [ "${2:-}" = auto ] || exec "$PY" hf_upload.py all
    uploads; echo "Uploading in the background until the training jobs end. Log: runs/hf.log" ;;
  pack)   F="results_$(date +%Y%m%d_%H%M).tar.gz"; tar -czf "$F" --exclude='*.pt' --exclude='*.npy' --exclude='*.part' --exclude=lock --exclude=.hf runs && ls -lh "$F" ;;
  *) sed -n '2,27p' "$0" ;;
esac
