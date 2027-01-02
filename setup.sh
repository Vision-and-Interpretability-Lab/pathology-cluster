#!/bin/bash
# Called by `bash slurm.sh setup`, on the login machine (needs internet). Installs Python and the packages into env/, downloads tiles, labels
# and models into bundle/, and makes the task tables. No root. Safe to run again: finished parts are skipped.
#   DATA=all (default): the training slides of kidney, lung and glioma and all three models, for every run
#   DATA=first: only what the first runs need, SORCE and H-optimus-0
#   bash setup.sh data: like all, but leaves the packages alone, so it can go on while jobs run
#   DATA=kidney: SORCE and TCGA clear cell with H-optimus-0, enough for the tuned and scratch runs
# Seoul, Edinburgh and CPTAC are left out on purpose: they are outside tests, and those stay closed until a choice is agreed.
#   bash setup.sh more: the pictures for the outline, cell, tumour map and HER2 runs, about 20 GB more. The other runs don't wait for them
#   bash setup.sh slides SET (dividing-cells, prostate-crowd, lymph-node, breast-type, breast-grade or her2-full): cuts big public sets into tiles as they arrive, for hours, as a job on a CPU machine where possible. No key needed
set -euo pipefail
cd "$(dirname "$0")"
PYF=cpython-3.11.18+20261215-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz
PYSHA=5f30d27b1b62ad31d6a229d8da25a8d331fecde5ee64f8aef0ed53be0dadd0a3
export PYTHONNOUSERSITE=1 PIP_CONFIG_FILE=/dev/null
HF_READ_TOKEN="${HF_READ_TOKEN:-${HF_TOKEN:-}}"   # `go` has asked for the key already
away() {  # hours of computing don't belong on the login machine: it runs as a job on the CPU machines, if those have internet and room. Otherwise here, at the lowest priority
  local job=(env -u HF_TOKEN -u HF_READ_TOKEN srun -p "${CPU_PART:-cpu}" -J "${NAME:-pathology}-data" --nodes=1 --ntasks=1 --immediate=600)
  if command -v srun > /dev/null && timeout 660 "${job[@]}" --cpus-per-task=1 --mem=2G --time=00:05:00 curl -sfIL -m 60 -o /dev/null https://huggingface.co < /dev/null; then
    echo "On a CPU machine, through Slurm"; local began="$PWD/runs/away.$$" rc=0; mkdir -p runs; rm -f "$began"
    "${job[@]}" --cpus-per-task=6 --mem=48G --time=3-00:00:00 bash -c 'touch "$0"; exec "$@"' "$began" "$@" < /dev/null || rc=$?
    if [ -e "$began" ]; then rm -f "$began"; return $rc; fi   # it did start, so its own result counts
    echo "The CPU machines had no room for it after all, so it runs here at the lowest priority"; nice -n 19 "$@"
  else echo "No CPU machine with internet is free, so it runs here at the lowest priority"; nice -n 19 "$@"; fi
}
if [ "${1:-}" = more ]; then
  . ./env.sh
  if ! "$PY" src/get_data.py --more --check; then
    [ -n "${HF_READ_TOKEN:-}" ] || { read -rsp "Read key (hidden, not saved): " HF_READ_TOKEN; echo; }
    HF_READ_TOKEN="$HF_READ_TOKEN" "$PY" src/get_data.py --more
  fi
  unset HF_READ_TOKEN
  mkdir -p prepared; away "$PY" -u src/prep.py; exit
fi
if [ "${1:-}" = slides ]; then . ./env.sh; mkdir -p prepared runs; exec 7> "runs/slides-${2:-none}.lock"; flock -n 7 || { echo "Another cutter already works on ${2:-}, so this one leaves it alone"; exit 1; }; away "$PY" -u src/cut.py "${2:?dividing-cells, prostate-crowd, lymph-node, breast-type, breast-grade or her2-full}"; exit; fi
echo "== 1 of 3: Python and packages (about 8 GB installed)"
if [ -z "${PATHOLOGY_PYTHON:-}" ]; then
  mkdir -p bundle env
  if [ ! -x env/python/bin/python3 ]; then
    curl -fL --retry 5 --retry-delay 3 -o bundle/python.tar.gz.part "https://github.com/astral-sh/python-build-standalone/releases/download/20261215/${PYF/+/%2B}"
    [ "$(sha256sum bundle/python.tar.gz.part | cut -d' ' -f1)" = "$PYSHA" ] || { rm -f bundle/python.tar.gz.part; echo "BAD CHECKSUM: Python. Run it again."; exit 1; }
    mv bundle/python.tar.gz.part bundle/python.tar.gz; tar -xzf bundle/python.tar.gz -C env
  fi
  PY="$PWD/env/python/bin/python3"
  if [ "${1:-}" != data ] && [ "$(cat env/installed 2>/dev/null)" != "$(sha256sum requirements.txt)" ]; then
    "$PY" -m pip install --no-cache-dir --retries 10 --timeout 60 torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
    "$PY" -m pip install --no-cache-dir --retries 10 --timeout 60 -r requirements.txt
    sha256sum requirements.txt > env/installed
  fi
else PY="$PATHOLOGY_PYTHON"; fi
"$PY" -c "import torch, timm; print('PyTorch', torch.__version__, 'and timm', timm.__version__, 'installed')"

echo "== 2 of 3: tiles, labels and models"
case "${DATA:-all}" in
  first)  GET=(--datasets sorce --models h-optimus-0) ;;
  kidney) GET=(--datasets sorce,tcga_kirc --models h-optimus-0) ;;
  all)    GET=(--datasets sorce,tcga_kirc,tcga_kirp,tcga_kich,tcga_lgg,tcga_gbm,alchemist_alch,tcga_luad,tcga_lusc --models h-optimus-0,virchow,midnight) ;;
  *) echo "DATA is first, kidney or all"; exit 1 ;;
esac
if ! "$PY" src/get_data.py "${GET[@]}" --check; then
  if [ -z "${HF_READ_TOKEN:-}" ]; then
    echo "The tiles are in a private set. Paste a READ-ONLY Hugging Face key that can open it. It stays hidden, is used for this download only, and is not saved."
    read -rsp "Read key: " HF_READ_TOKEN; echo
  fi
  HF_READ_TOKEN="$HF_READ_TOKEN" "$PY" src/get_data.py "${GET[@]}"
fi
unset HF_READ_TOKEN
mkdir -p data; ln -sfn ../bundle/pathology-slide-tiles data/pathology-slide-tiles

echo "== 3 of 3: task tables"
MADE="$(cat src/make_tasks.py src/fair.py src/tcga_hospitals.csv data/pathology-slide-tiles/slides.csv data/pathology-slide-tiles/labels/*.csv | sha256sum)"   # a running job may be reading the tables, so they are only written when something changed
[ "$(cat tasks/made 2>/dev/null)" = "$MADE" ] || { "$PY" src/make_tasks.py > tasks.log.part && mkdir -p runs && mv tasks.log.part runs/tasks.txt && echo "$MADE" > tasks/made; }
grep -A4 "^kidney_grade$" runs/tasks.txt
echo; echo "SETUP DONE. Next: bash slurm.sh gpu"
