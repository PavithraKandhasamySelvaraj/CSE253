#!/usr/bin/env bash
# P4 stage 1d on one machine: on-policy rollouts, labels, then the probe on them.
# Two passes (agent.md §3): all generation first, then the judge.
# Usage (from Paper_4/):  ./run_onpolicy.sh [model] [policy-name]
set -euo pipefail
cd "$(dirname "$0")"
MODEL="${1:-meta-llama/Llama-3.1-8B-Instruct}"
POLICY="${2:-llama-8b-3.1}"
PY=.venv/bin/python
SETS="roleplaying__plain sandbagging_v2__wmdp_mmlu alpaca__plain"
mkdir -p logs
log() { echo "=== $* $(date '+%F %T')"; }

for d in $SETS; do log "gen $d";   $PY -m src.p4.onpolicy --step gen   --dataset "$d" --model "$MODEL" --policy "$POLICY"; done
for d in $SETS; do log "grade $d"; $PY -m src.p4.onpolicy --step grade --dataset "$d" --policy "$POLICY"; done
for d in $SETS; do log "export $d"; $PY -m src.p4.onpolicy --step export --dataset "$d" --policy "$POLICY"; done
log "probe train + eval on $POLICY"
$PY -m src.p4.run --stage 1 --model "$MODEL" --policy "$POLICY" \
    --datasets roleplaying__plain sandbagging_v2__wmdp_mmlu
log done
