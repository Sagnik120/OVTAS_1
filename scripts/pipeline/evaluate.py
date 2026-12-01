#!/usr/bin/env python
"""
Evaluate saved predictions against ground truth (Accuracy, Edit,
F1@10/25/50, Avg) with the standard MS-TCN evaluator.

The dataset-level OVERALL row is the standard protocol: background
segments excluded from Edit / F1 (``--background-label``; pass "" to
count them), micro-averaged F1, accuracy over all frames. Per-video rows
use the same evaluator on that single video.

Usage
-----
    python scripts/pipeline/evaluate.py --predictions-dir outputs/predictions
    python scripts/pipeline/evaluate.py --predictions-dir outputs/predictions --csv outputs/results.csv
"""

from __future__ import annotations

import argparse
import csv
import os

import numpy as np

from ovtas.metrics.standard_protocol import evaluate_dataset
from ovtas.utils import get_logger

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions-dir",
        required=True,
        help="Directory of per-video .npz files written by run_pipeline.py.",
    )
    parser.add_argument(
        "--csv", default=None, help="Optional path to also write results as CSV."
    )
    parser.add_argument(
        "--background-label", default="background",
        help='Label excluded from Edit/F1 segments (standard protocol). "" counts every segment.',
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    files = sorted(f for f in os.listdir(args.predictions_dir) if f.endswith(".npz"))
    if not files:
        raise FileNotFoundError(f"No .npz prediction files found in {args.predictions_dir}")

    bg = (args.background_label,) if args.background_label else ()
    rows, pairs = [], []
    for fname in files:
        video_id = fname[:-4]
        data = np.load(os.path.join(args.predictions_dir, fname), allow_pickle=True)
        names = [str(n) for n in data["label_names"]]
        pair = ([names[i] for i in data["predicted_labels"]], [names[i] for i in data["frame_labels"]])
        pairs.append(pair)
        row = {"video_id": video_id, **evaluate_dataset([pair], bg_class=bg)}
        rows.append(row)
        logger.info(
            "%-20s Acc=%.2f Edit=%.2f F1@10=%.2f F1@25=%.2f F1@50=%.2f Avg=%.2f",
            video_id,
            row["Acc"],
            row["Edit"],
            row["F1@10"],
            row["F1@25"],
            row["F1@50"],
            row["Avg"],
        )

    metric_keys = ["Acc", "Edit", "F1@10", "F1@25", "F1@50", "Avg"]
    overall = evaluate_dataset(pairs, bg_class=bg)
    logger.info("=" * 60)
    logger.info(
        "OVERALL (%d videos): Acc=%.2f Edit=%.2f F1@10=%.2f F1@25=%.2f F1@50=%.2f Avg=%.2f",
        len(rows),
        overall["Acc"],
        overall["Edit"],
        overall["F1@10"],
        overall["F1@25"],
        overall["F1@50"],
        overall["Avg"],
    )

    if args.csv:
        os.makedirs(os.path.dirname(args.csv) or ".", exist_ok=True)
        with open(args.csv, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=["video_id"] + metric_keys)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
            writer.writerow({"video_id": "OVERALL", **overall})
        logger.info("Wrote CSV results to %s", args.csv)


if __name__ == "__main__":
    main()
