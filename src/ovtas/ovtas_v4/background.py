"""
Stage 1b (OVTAS v4): background scoring.

OVTAS++ recovers only 16% of background frames, even though background
is 22% of GTEA frames and roughly half of all ground-truth *segments*
(82% of transitions go to or from background). Every missed background
segment is an edit error, which is what capped OVTAS++'s Edit at 33.7.

Two zero-shot cues, measured as per-frame background-vs-action AUC:

    "nothing happening" prompts (OVTAS++)         0.617
    table-overview prompts (this module)          0.697
    visual change over +/-15 frames               0.611

Background frames in egocentric GTEA are mostly the camera taking in
the whole table between actions, not an empty scene, so describing the
table beats describing an absence. Four differently worded table
prompt sets all scored 0.67-0.70, so the gain is not wording-specific.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ovtas.ovtas_v4.config import TABLE_BACKGROUND_PROMPTS
from ovtas.stage1_faes.similarity import l2_normalize



def background_embedding(encoder, prompts: Sequence[str] = TABLE_BACKGROUND_PROMPTS) -> np.ndarray:
    """Mean of the L2-normalized prompt embeddings, re-normalized."""
    emb = l2_normalize(np.asarray(encoder.encode_text(list(prompts))), axis=-1)
    return l2_normalize(emb.mean(axis=0), axis=-1)


def visual_change(frame_embeddings: np.ndarray, window: int = 15) -> np.ndarray:
    """Per-frame visual change, z-scored over the video.

    ``change[t]`` is the cosine distance between the mean embedding of
    the ``window`` frames before ``t`` and the ``window`` frames from
    ``t`` on. High values mark moments where the scene is changing,
    which is when the hands move between objects.
    """
    X = np.asarray(frame_embeddings, dtype=np.float64)
    T = len(X)
    if T < 2:
        return np.zeros(T)
    csum = np.vstack([np.zeros((1, X.shape[1])), np.cumsum(X, axis=0)])
    t = np.arange(1, T)
    before = csum[t] - csum[np.maximum(0, t - window)]
    after = csum[np.minimum(T, t + window)] - csum[t]
    cos = (before * after).sum(1) / (
        np.linalg.norm(before, axis=1) * np.linalg.norm(after, axis=1) + 1e-8
    )
    change = np.concatenate([[0.0], 1.0 - cos])
    return (change - change.mean()) / (change.std() + 1e-8)
