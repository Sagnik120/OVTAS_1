#!/bin/bash
# Frozen OVTAS v4.6 and v4.7 over every locally available VLM, dataset and label setting.
# Results: results/<dataset>/{11_ovtas_v4_6,12_ovtas_v4_7}/metrics/frozen_results_<setting>[_<VLM>].json
# Usage: bash scripts/analysis/run_sweep_v4_6_v4_7.sh [log file]
cd "$(dirname "$0")/../.."
LOG=${1:-results/sweep_v4_6_v4_7.log}
run() { .venv/bin/python scripts/analysis/run_frozen_v4_3.py "$@" 2>&1 | tr '\r' '\n' | grep -E "^v4_[67] |Error|refusing|Traceback" | tail -1 >> "$LOG"; }
for ver in v4_6 v4_7; do
  for v in SigLIP-M2 SigLIP-M1 OpenCLIP-M1 OpenCLIP-M2 OpenCLIP-M3 CLIP-M1; do
    for d in gtea 50salads; do
      for s in all task video ordered; do run --version $ver --vlm $v --dataset $d --label-set $s; done
    done
  done
  for s in all task video ordered; do run --version $ver --dataset breakfast --label-set $s; done
done
echo done >> "$LOG"
