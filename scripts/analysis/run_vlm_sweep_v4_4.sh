#!/bin/bash
# Frozen OVTAS v4.4 over every locally available VLM, dataset and label setting.
# Results: results/<dataset>/09_ovtas_v4_4/metrics/frozen_results_<setting>[_<VLM>].json
# Usage: bash scripts/analysis/run_vlm_sweep_v4_4.sh [log file]
cd "$(dirname "$0")/../.."
LOG=${1:-results/vlm_sweep_v4_4.log}
run() { .venv/bin/python scripts/analysis/run_frozen_v4_3.py --version v4_4 "$@" 2>&1 | tr '\r' '\n' | grep -E "^v4_4 |Error|refusing" | tail -1 >> "$LOG"; }
for d in 50salads breakfast; do run --dataset $d --label-set ordered; done
for v in SigLIP-M1 OpenCLIP-M1 OpenCLIP-M2 OpenCLIP-M3 CLIP-M1; do
  for d in gtea 50salads; do
    for s in all video ordered; do run --vlm $v --dataset $d --label-set $s; done
  done
done
echo done >> "$LOG"
