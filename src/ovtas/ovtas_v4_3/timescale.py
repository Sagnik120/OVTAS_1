"""
Label-free estimate of a video's own time scale (OVTAS v4.3).

Datasets differ enormously in how long an action lasts: about 2 s in GTEA,
about 20 s in 50 Salads. Any fixed duration (in frames or seconds) silently
encodes one dataset's pace. v4.3 instead measures each video's pace from
its frame embeddings and expresses every duration as a multiple of it.

The *autocorrelation length* tau is the lag at which the average cosine
similarity between frames ``lag`` apart has dropped halfway from its value
at lag 1 to its long-range floor (the median similarity of random, distant
frame pairs). Slowly changing videos have a long tau; fast ones a short tau.
No labels are used. On GTEA it correlates 0.71 with the true per-video mean
segment length.
"""

from __future__ import annotations

import numpy as np


def autocorrelation_length(frame_embeddings: np.ndarray, level: float = 0.5,
                           num_lags: int = 60, num_pairs: int = 4000, seed: int = 0) -> float:
    """Autocorrelation length in frames (>= 1) of L2-normalised frame embeddings."""
    X = np.asarray(frame_embeddings, dtype=np.float64)
    T = len(X)
    if T < 8:
        return 1.0
    max_lag = max(4, T // 4)
    lags = np.unique(np.round(np.geomspace(1, max_lag, num_lags)).astype(int))
    corr = np.array([np.mean(np.sum(X[:-lag] * X[lag:], axis=1)) for lag in lags])
    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, T, num_pairs), rng.integers(0, T, num_pairs)
    floor = float(np.median(np.sum(X[i] * X[j], axis=1)))
    target = corr[0] - level * (corr[0] - floor)
    below = np.nonzero(corr <= target)[0]
    if len(below) == 0:
        return float(lags[-1])
    k = int(below[0])
    if k == 0:
        return float(lags[0])
    l0, l1 = np.log(lags[k - 1]), np.log(lags[k])
    c0, c1 = corr[k - 1], corr[k]
    return float(max(1.0, np.exp(l0 + (target - c0) * (l1 - l0) / (c1 - c0 - 1e-12))))


def _moving_average(X: np.ndarray, width: float) -> np.ndarray:
    w = max(1, int(round(width)))
    c = np.cumsum(np.vstack([np.zeros((1, X.shape[1])), X]), axis=0)
    i = np.arange(len(X))
    lo, hi = np.clip(i - w // 2, 0, len(X)), np.clip(i + w // 2 + 1, 0, len(X))
    M = (c[hi] - c[lo]) / (hi - lo)[:, None]
    return M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)


def denoised_time_scale(frame_embeddings: np.ndarray, level: float = 0.5, steps: int = 1) -> float:
    """Autocorrelation length after removing frame-level noise (OVTAS v4.4).

    Frame noise (camera jitter, compression, a static scene) makes the raw
    autocorrelation drop at short lags, so tau measures the noise rather than
    the actions. Each step averages the embeddings over a window of the
    current tau and re-measures; ``steps=0`` is the raw estimate. Label-free.
    """
    X = np.asarray(frame_embeddings, dtype=np.float64)
    tau = autocorrelation_length(X, level=level)
    for _ in range(steps):
        tau = autocorrelation_length(_moving_average(X, tau), level=level)
    return tau
