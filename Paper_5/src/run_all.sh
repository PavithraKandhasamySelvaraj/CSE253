#!/usr/bin/env bash
# Full P5 pipeline as run for the report (reduced subsample: 200 conversations per class, seed 0).
#   bash Paper_5/src/run_all.sh
# Every step is resumable, so re-running picks up where it stopped.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=.
PY=.venv/bin/python
CAP=200
ATTRS=gender,socioeco,education,age

$PY -u -m Paper_5.src.run --stage 1 --model meta-llama/Llama-2-13b-chat-hf --per-class $CAP --attrs $ATTRS \
    --steps acts,probes,prompting,steer_gen,steer_judge,metrics
$PY -u -m Paper_5.src.judge_validation build --model meta-llama/Llama-2-13b-chat-hf
$PY -u -m Paper_5.src.run --stage 2 --model meta-llama/Llama-3.1-8B-Instruct --per-class $CAP --attrs $ATTRS \
    --steps acts,probes,prompting,alpaca,hiring,mmlu,alpaca_gen,alpaca_judge,metrics
