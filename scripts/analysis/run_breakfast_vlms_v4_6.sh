#!/bin/bash
# Extract the OVTAS authors' Breakfast features for the locally available VLMs
# (they are in all_datasets_vlm_feats.zip), then run frozen OVTAS v4.6 on each.
# Usage: bash scripts/analysis/run_breakfast_vlms_v4_6.sh [log file]
cd "$(dirname "$0")/../.."
LOG=${1:-results/breakfast_vlms_v4_6.log}
ZIP=data/ovtas_release/all_datasets_vlm_feats.zip
declare -a PAIRS=("SigLIP-M1:10_google_siglip-so400m-patch16-256-i18n" "OpenCLIP-M1:1_laion_CLIP-ViT-B-32-laion2B-s34B-b79K"
                  "OpenCLIP-M2:2_laion_CLIP-ViT-B-16-laion2B-s34B-b88K" "OpenCLIP-M3:3_laion_CLIP-ViT-L-14-laion2B-s32B-b82K"
                  "CLIP-M1:6_openai_clip-vit-base-patch32")
for p in "${PAIRS[@]}"; do
  vlm=${p%%:*}; folder=${p#*:}
  if [ ! -d "data/ovtas_release/action_seg_vlm_feats/breakfast_dataset_vlm_feats/$folder" ]; then
    echo "extracting $vlm" >> "$LOG"
    unzip -q -n "$ZIP" "*breakfast_dataset_vlm_feats/$folder/*" -d data/ovtas_release
  fi
  for s in all task video ordered; do
    .venv/bin/python scripts/analysis/run_frozen_v4_3.py --version v4_6 --vlm "$vlm" --dataset breakfast --label-set $s 2>&1 \
      | tr '\r' '\n' | grep -E "^v4_6 |Error|refusing|Traceback|no .* features" | tail -1 >> "$LOG"
  done
done
echo done >> "$LOG"
