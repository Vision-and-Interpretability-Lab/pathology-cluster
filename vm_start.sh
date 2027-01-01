#!/bin/bash
# Start script of a rented computer: installs, then takes slides from the shared list until none is left, and switches itself off. What it needs comes from the
# machine's own settings (bucket, set, and how many slides arrive at once). Nobody has to sign in to it.
set -x; exec > >(tee -a /var/log/cut.log) 2>&1
m() { curl -sf -H "Metadata-Flavor: Google" "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$1"; }
B="$(m bucket)"; SETS="$(m sets)"; DOWN="$(m down || echo 4)"; PIECES="$(m pieces || echo 4)"; SLOW="$(m slow || echo 2)"; W="$(m workers || nproc)"
log() { gcloud storage cp /var/log/cut.log "$B/machines/$(hostname).log" --quiet; }
trap 'log; poweroff' EXIT
export DEBIAN_FRONTEND=noninteractive; for k in 1 2 3 4 5; do apt-get update -q && apt-get install -y -q aria2 python3-venv && break; sleep 15; done
mkdir -p /opt/c && cd /opt/c && gcloud storage cp "$B/code.tar.gz" . && tar -xzf code.tar.gz && python3 -m venv env && for k in 1 2 3; do env/bin/pip install -q -r requirements-vm.txt && break; sleep 15; done
(while sleep 120; do log; done) &
for S in $SETS; do env/bin/python -u src/vm.py --set "$S" --store "$B" --down "$DOWN" --pieces "$PIECES" --slow "$SLOW" --workers "$W" --work /opt/c/work; done
