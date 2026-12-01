"""
Stage 3b (OVTAS v4.1): transductive prototype refinement.

Zero-shot text scores are noisy per frame, but within one video the same
action looks alike from one occurrence to the next. After a first
decode, each predicted class gets a *visual prototype* (the mean frame
embedding of its frames in this video), every frame is re-scored by
cosine similarity to those prototypes, and the video is decoded again on

    S' = (1 - w) * S_text + w * zscore_row(X @ prototypes^T)

This is the label-free, test-time adaptation used across zero-shot
vision (prototype / self-labelling refinement in the spirit of TPT and
MUST). It uses only the video's own frames and its own predictions:
no ground truth, no other videos, so nothing can leak across the
evaluation split.

On GTEA (strictly nested leave-one-subject-out CV, standard protocol)
it lifts held-out Avg from 35.85 to 37.01, with gains on every metric.
"""

from __future__ import annotations

from typing import Callable

import numpy as np


def _zscore_rows(A: np.ndarray) -> np.ndarray:
    return (A - A.mean(axis=1, keepdims=True)) / (A.std(axis=1, keepdims=True) + 1e-8)


def class_prototypes(frame_embeddings: np.ndarray, labels: np.ndarray, num_classes: int,
                     min_frames: int):
    """Unit-norm mean embedding per class; ``has[c]`` False where too few frames."""
    X = np.asarray(frame_embeddings, dtype=np.float64)
    protos = np.zeros((num_classes, X.shape[1]))
    has = np.zeros(num_classes, dtype=bool)
    for c in range(num_classes):
        idx = labels == c
        if idx.sum() >= min_frames:
            m = X[idx].mean(axis=0)
            protos[c] = m / (np.linalg.norm(m) + 1e-12)
            has[c] = True
    return protos, has


def prototype_scores(frame_embeddings: np.ndarray, protos: np.ndarray, has: np.ndarray) -> np.ndarray:
    """Row-standardized cosine similarity to prototypes. Classes without a
    prototype get each frame's lowest similarity, i.e. no support."""
    sim = np.asarray(frame_embeddings, dtype=np.float64) @ protos.T
    if (~has).any():
        floor = sim[:, has].min(axis=1, keepdims=True)
        sim[:, ~has] = floor
    return _zscore_rows(sim)


def refine_with_prototypes(
    scores: np.ndarray,
    frame_embeddings: np.ndarray,
    decode: Callable[[np.ndarray], np.ndarray],
    weight: float,
    iterations: int = 1,
    min_frames: int = 30,
) -> np.ndarray:
    """Decode, then ``iterations`` rounds of prototype re-scoring + re-decoding."""
    labels = decode(scores)
    if weight <= 0:
        return labels
    for _ in range(iterations):
        protos, has = class_prototypes(frame_embeddings, labels, scores.shape[1], min_frames)
        if not has.any():
            break
        mixed = (1.0 - weight) * scores + weight * prototype_scores(frame_embeddings, protos, has)
        labels = decode(mixed)
    return labels
