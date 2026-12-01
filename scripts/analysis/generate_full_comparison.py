"""
Generate all data needed to refresh the visual-analytics dashboard for
the four-way comparison: OVTAS paper (reported only), baseline OVTAS,
OVTAS+, OVTAS++.

Produces one JSON payload (embedded directly into the HTML dashboard,
since it is opened via file:// where fetch() cannot load local JSON)
containing:

  - per-frame predictions for a handful of representative videos
    (ribbons), for GT / v0 / v1 / v2
  - F1 vs. IoU-threshold curves (k = 0.05..0.75) averaged over all 28
    videos, for v0 / v1 / v2 (the paper reports only 3 fixed thresholds,
    not a curve, so it is omitted here)
  - normalized per-class recall confusion matrices for v0 and v2

Reuses the exact same per-video pipeline calls as
scripts/analysis/benchmark_architectures.py so the numbers are consistent with
the summary table already in the dashboard.
"""

from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from ovtas.config import load_config  # noqa: E402
from ovtas.data.datasets import _GTEA_VERB11_NAMES  # noqa: E402
from ovtas.metrics.segmentation_metrics import f1_at_k  # noqa: E402
from ovtas.runner import ArchitectureRunner, build_encoder  # noqa: E402

CONFIGS = {
    "v0": "configs/gtea/verb11_baseline.yaml",
    "v1": "configs/gtea/verb11_ovtas_plus.yaml",
    "v2": "configs/gtea/verb11_ovtas_plus_plus.yaml",
}
EMBEDDINGS_DIR = "outputs/gtea/embeddings_verb11"
OUT_PATH = "results/gtea/07_comparison/visualizations/dashboard/comparison_data.json"
RIBBON_VIDEOS = [
    "S1_Cheese_C1", "S1_CofHoney_C1", "S1_Coffee_C1",
    "S1_Hotdog_C1", "S1_Pealate_C1", "S1_Peanut_C1",
]
IOU_THRESHOLDS = [round(0.05 + 0.05 * i, 2) for i in range(15)]  # 0.05 .. 0.75


def main() -> None:
    files = sorted(glob.glob(os.path.join(EMBEDDINGS_DIR, "*.npz")))
    if not files:
        raise SystemExit(f"no cached embeddings in {EMBEDDINGS_DIR}")

    configs = {k: load_config(p) for k, p in CONFIGS.items()}
    encoder = build_encoder(configs["v2"])
    runners = {k: ArchitectureRunner(c, encoder, _GTEA_VERB11_NAMES) for k, c in configs.items()}
    for runner in runners.values():
        runner.reset(0)

    n = len(_GTEA_VERB11_NAMES)
    per_video = {}
    iou_curve = {"v0": {k: [] for k in IOU_THRESHOLDS}, "v1": {k: [] for k in IOU_THRESHOLDS},
                 "v2": {k: [] for k in IOU_THRESHOLDS}}
    all_gt, all_pred = {"v0": [], "v1": [], "v2": []}, {"v0": [], "v1": [], "v2": []}

    for path in files:
        video_id = os.path.splitext(os.path.basename(path))[0]
        z = np.load(path, allow_pickle=True)
        X, gt = z["frame_embeddings"], z["frame_labels"]

        pred0, pred1, pred2 = (runners[k].predict(X) for k in ("v0", "v1", "v2"))

        for key, pred in (("v0", pred0), ("v1", pred1), ("v2", pred2)):
            all_gt[key].append(gt)
            all_pred[key].append(pred)
            for k in IOU_THRESHOLDS:
                iou_curve[key][k].append(f1_at_k(pred, gt, k))

        if video_id in RIBBON_VIDEOS:
            entry = {"gt": gt.tolist()}
            for key, pred in (("v0", pred0), ("v1", pred1), ("v2", pred2)):
                entry[key] = pred.tolist()
                # Per-row stats so each ribbon can be judged on its own
                # terms rather than by eyeballing colour alone.
                entry[key + "_stats"] = {
                    "acc": float(np.mean(pred == gt) * 100.0),
                    "segments": int(1 + (pred[1:] != pred[:-1]).sum()),
                }
            entry["gt_stats"] = {
                "acc": 100.0,
                "segments": int(1 + (gt[1:] != gt[:-1]).sum()),
            }
            per_video[video_id] = entry

    curves = {
        key: {"thresholds": IOU_THRESHOLDS, "f1": [float(np.mean(iou_curve[key][k])) for k in IOU_THRESHOLDS]}
        for key in ("v0", "v1", "v2")
    }

    def confusion(key: str) -> list:
        gt_cat = np.concatenate(all_gt[key])
        pred_cat = np.concatenate(all_pred[key])
        cm = np.zeros((n, n), dtype=np.float64)
        for g, p in zip(gt_cat, pred_cat):
            cm[g, p] += 1
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0)
        return cm_norm.tolist()

    payload = {
        "label_names": list(_GTEA_VERB11_NAMES),
        "ribbons": per_video,
        "f1_vs_iou": curves,
        "confusion": {"v0": confusion("v0"), "v2": confusion("v2")},
    }

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as fh:
        json.dump(payload, fh)
    print(f"wrote {OUT_PATH} ({os.path.getsize(OUT_PATH) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
