"""
The standard TAS evaluation protocol (MS-TCN, Farha & Gall 2019, ``eval.py``),
used by most published GTEA / 50 Salads / Breakfast numbers.

It differs from :mod:`ovtas.metrics.segmentation_metrics` in three ways,
and the differences are not cosmetic:

1. **Background segments are excluded** from Edit and F1 (``bg_class``).
   Frame accuracy still counts every frame.
2. **F1 is micro-averaged**: true/false positives and misses are summed
   over all videos before computing F1, instead of averaging per-video F1.
   Accuracy is likewise correct frames / all frames.
3. **Matching**: each predicted segment takes its best-IoU same-label
   ground-truth segment; if that one is already matched it is a false
   positive (no fallback to the next-best unmatched segment).

On GTEA, including background segments inflates Edit: a vision-free
predictor that alternates background and "take" every 34 frames scores
Edit 51.3 with background counted and 26.1 without (OVTAS v4: 53.2 vs
39.3). Always state which protocol a number uses. ``evaluate_dataset(..., bg_class=())`` reproduces the
background-included variant.

The functions below follow the reference implementation line for line
(including its use of the last frame index as the final segment end),
so results are directly comparable with numbers computed by it.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

DEFAULT_BACKGROUND = ("background",)


def segments(
    frame_labels: Sequence, bg_class: Sequence = DEFAULT_BACKGROUND
) -> Tuple[List, List[int], List[int]]:
    """Labels, starts and ends of the non-background segments."""
    labels, starts, ends = [], [], []
    last = frame_labels[0]
    if last not in bg_class:
        labels.append(last)
        starts.append(0)
    i = 0
    for i in range(len(frame_labels)):
        if frame_labels[i] != last:
            if frame_labels[i] not in bg_class:
                labels.append(frame_labels[i])
                starts.append(i)
            if last not in bg_class:
                ends.append(i)
            last = frame_labels[i]
    if last not in bg_class:
        ends.append(i)
    return labels, starts, ends


def _levenshtein(p: Sequence, y: Sequence) -> float:
    D = np.zeros((len(p) + 1, len(y) + 1))
    D[:, 0] = np.arange(len(p) + 1)
    D[0, :] = np.arange(len(y) + 1)
    for j in range(1, len(y) + 1):
        for i in range(1, len(p) + 1):
            if y[j - 1] == p[i - 1]:
                D[i, j] = D[i - 1, j - 1]
            else:
                D[i, j] = min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1]) + 1
    return float(D[-1, -1])


def edit_score(pred: Sequence, gt: Sequence, bg_class: Sequence = DEFAULT_BACKGROUND) -> float:
    """Normalized segmental edit score (0-100) over non-background segments."""
    P, _, _ = segments(pred, bg_class)
    Y, _, _ = segments(gt, bg_class)
    longest = max(len(P), len(Y))
    if longest == 0:
        return 100.0
    return (1.0 - _levenshtein(P, Y) / longest) * 100.0


def f_counts(
    pred: Sequence, gt: Sequence, overlap: float, bg_class: Sequence = DEFAULT_BACKGROUND
) -> Tuple[float, float, float]:
    """True positives, false positives and misses at IoU ``overlap``."""
    p_label, p_start, p_end = segments(pred, bg_class)
    y_label, y_start, y_end = segments(gt, bg_class)
    y_start, y_end = np.asarray(y_start), np.asarray(y_end)
    tp = fp = 0.0
    hits = np.zeros(len(y_label))
    for j in range(len(p_label)):
        if not y_label:
            fp += 1
            continue
        inter = np.minimum(p_end[j], y_end) - np.maximum(p_start[j], y_start)
        union = np.maximum(p_end[j], y_end) - np.minimum(p_start[j], y_start)
        with np.errstate(invalid="ignore", divide="ignore"):  # 1-frame final segment: 0/0, as in the reference
            iou = (inter / union) * np.array([p_label[j] == y for y in y_label])
        idx = int(iou.argmax())
        if iou[idx] >= overlap and not hits[idx]:
            tp += 1
            hits[idx] = 1
        else:
            fp += 1
    return tp, fp, float(len(y_label) - hits.sum())


def evaluate_dataset(
    pairs: Iterable[Tuple[Sequence, Sequence]], bg_class: Sequence = DEFAULT_BACKGROUND
) -> Dict[str, float]:
    """Dataset-level Acc, Edit, F1@{10,25,50} and Avg.

    ``pairs`` yields ``(predicted, ground_truth)`` per video, as label
    *names* (so ``bg_class`` can name the background class).
    """
    thresholds = (0.10, 0.25, 0.50)
    tp, fp, fn = np.zeros(3), np.zeros(3), np.zeros(3)
    correct = total = 0
    edits = []
    for pred, gt in pairs:
        pred, gt = list(pred), list(gt)
        if len(pred) != len(gt):
            raise ValueError(f"length mismatch: {len(pred)} predicted vs {len(gt)} frames")
        correct += sum(a == b for a, b in zip(pred, gt))
        total += len(gt)
        edits.append(edit_score(pred, gt, bg_class))
        for s, thr in enumerate(thresholds):
            a, b, c = f_counts(pred, gt, thr, bg_class)
            tp[s] += a
            fp[s] += b
            fn[s] += c

    out = {"Acc": 100.0 * correct / total, "Edit": float(np.mean(edits))}
    for s, key in enumerate(("F1@10", "F1@25", "F1@50")):
        precision = tp[s] / (tp[s] + fp[s]) if tp[s] + fp[s] else 0.0
        recall = tp[s] / (tp[s] + fn[s]) if tp[s] + fn[s] else 0.0
        out[key] = 100.0 * (2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    out["Avg"] = float(np.mean([out[k] for k in ("F1@10", "F1@25", "F1@50", "Edit", "Acc")]))
    return out
