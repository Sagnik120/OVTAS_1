#!/bin/bash
# Frozen OVTAS v4.6: fill every missing VLM / dataset / label-setting result.
# Results: results/<dataset>/11_ovtas_v4_6/metrics/frozen_results_<setting>[_<VLM>].json
# Usage: bash scripts/analysis/run_sweep_v4_6.sh [log file]
cd "$(dirname "$0")/../.."
LOG=${1:-results/sweep_v4_6.log}
run() { .venv/bin/python scripts/analysis/run_frozen_v4_3.py --version v4_6 "$@" 2>&1 | tr '\r' '\n' | grep -E "^v4_6 |Error|refusing|Traceback" | tail -1 >> "$LOG"; }
for s in task ordered; do run --dataset 50salads --label-set $s; done
for v in SigLIP-M1 OpenCLIP-M1 OpenCLIP-M2 OpenCLIP-M3 CLIP-M1; do
  for d in gtea 50salads; do
    for s in all task video ordered; do run --vlm $v --dataset $d --label-set $s; done
  done
done
for s in task ordered; do run --dataset breakfast --label-set $s; done
echo done >> "$LOG"
