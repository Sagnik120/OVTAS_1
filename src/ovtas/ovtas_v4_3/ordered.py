"""
Ordered action-list decoding (OVTAS v4.4, "ordered" setting).

When the actions of a video are known *in order* (a transcript; the setting
the OVTAS paper's optimal-transport prior effectively relies on), the
segmentation is the best monotonic alignment of the frames to that list:
every listed action gets exactly one contiguous segment, in the given order,
at least ``min_len`` frames long. Solved exactly by dynamic programming,
O(T * K) for T frames and K listed actions. Nothing dataset-specific.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def ordered_decode(scores: np.ndarray, order: Sequence[int], min_len: float = 1) -> np.ndarray:
    """Per-frame labels visiting ``order[0], order[1], ...`` once each, in order.

    ``scores`` is ``(T, num_labels)``; ``order`` lists label indices (repeats
    allowed). ``min_len`` shrinks automatically when the video is too short.
    """
    S = np.asarray(scores, dtype=np.float64)
    order = np.asarray(order, dtype=int)
    T, K = len(S), len(order)
    if K == 0:
        raise ValueError("order must list at least one label")
    if K > T:
        raise ValueError(f"cannot fit {K} segments into {T} frames")
    m = max(1, min(int(min_len), T // K))
    Sk = S[:, order]
    C = np.vstack([np.zeros(K), np.cumsum(Sk, axis=0)])
    D = np.full((K, T + 1), -np.inf)
    entered = np.zeros((K, T + 1), dtype=bool)
    D[0, m], entered[0, m] = C[m, 0], True
    first = (np.arange(K) + 1) * m              # earliest end frame of position k
    for t in range(m + 1, T + 1):              # all list positions at once per frame
        stay = D[:, t - 1] + Sk[t - 1]
        enter = np.full(K, -np.inf)
        enter[1:] = D[:-1, t - m] + C[t, 1:] - C[t - m, 1:]
        take = (enter >= stay) & (first <= t)
        take[0] = False
        D[:, t] = np.where(take, enter, stay)
        D[first > t, t] = -np.inf
        entered[:, t] = take
    labels = np.empty(T, dtype=int)
    k, t = K - 1, T
    while t > 0:
        if entered[k, t]:
            labels[t - m:t] = order[k]
            t, k = t - m, k - 1
        else:
            labels[t - 1] = order[k]
            t -= 1
    return labels
