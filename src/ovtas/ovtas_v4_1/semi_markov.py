"""
Optional explicit-duration (semi-Markov) decoder for OVTAS v4.1.

OVTAS v4's decoder only sets a *minimum* segment length, so nothing stops
long segments from swallowing short ones. The usual fix in action
segmentation is a hidden semi-Markov model (e.g. the length model in
NN-Viterbi, Richard et al. 2018): a segment of label ``l`` over frames
``[s, e)`` scores

    sum_t S[t, l]  +  w * log Gamma(e - s; shape, mean_l)  -  switch(prev, l)
                   +  start_bonus[s]

so both too-short and too-long segments are penalized. This module is an
exact Viterbi over segmentations, O(T * max_duration * N).

On GTEA it does what it was built for (segment count 28.8 vs v4's 26.9,
ground truth 32.8; best F1@50), but its nested-CV Avg is lower than the
plain minimum-duration decoder, so it is off by default.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

_NEG = -1e18


def gamma_log_duration(max_duration: int, mean: float, shape: float) -> np.ndarray:
    """log Gamma(d; shape, scale=mean/shape) for d = 1..max_duration, peak shifted to 0."""
    d = np.arange(1, max_duration + 1, dtype=np.float64)
    lp = (shape - 1.0) * np.log(d) - shape * d / mean
    return lp - lp.max()


def semi_markov_viterbi(
    scores: np.ndarray,
    switch_cost: np.ndarray,
    log_duration: np.ndarray,
    start_bonus: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Best labelling under segment scores; adjacent segments have different labels.

    scores (T, N); switch_cost (N, N); log_duration (D, N) for lengths 1..D;
    start_bonus (T,) added once per segment at its first frame.
    """
    E = np.asarray(scores, dtype=np.float64)
    T, N = E.shape
    if T == 0:
        return np.empty(0, dtype=np.int64)
    D = log_duration.shape[0]
    csum = np.vstack([np.zeros((1, N)), np.cumsum(E, axis=0)])
    bonus = np.zeros(T) if start_bonus is None else np.asarray(start_bonus, dtype=np.float64)
    cols = np.arange(N)
    best = np.full((T + 1, N), _NEG)
    seg_len = np.zeros((T + 1, N), dtype=np.int64)
    seg_prev = np.full((T + 1, N), -1, dtype=np.int64)
    enter = np.full((T + 1, N), _NEG)
    enter_prev = np.full((T + 1, N), -1, dtype=np.int64)
    enter[0] = 0.0
    same = np.eye(N, dtype=bool)
    for e in range(1, T + 1):
        d = np.arange(1, min(D, e) + 1)
        s = e - d
        cand = enter[s] + (csum[e] - csum[s]) + log_duration[d - 1] + bonus[s][:, None]
        i = cand.argmax(axis=0)
        best[e] = cand[i, cols]
        seg_len[e] = d[i]
        seg_prev[e] = enter_prev[s[i], cols]
        if e < T:
            M = best[e][:, None] - switch_cost
            M[same] = _NEG
            enter_prev[e] = M.argmax(axis=0)
            enter[e] = M.max(axis=0)
    labels = np.empty(T, dtype=np.int64)
    e, label = T, int(best[T].argmax())
    while e > 0:
        d = seg_len[e, label]
        prev = seg_prev[e, label]
        labels[e - d:e] = label
        e -= d
        label = int(prev)
    return labels
