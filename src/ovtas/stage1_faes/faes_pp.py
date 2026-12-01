"""
Stage 2 (OVTAS++): FAES++ -- Calibrated Attention Fusion.

Supersedes :mod:`ovtas.stage1_faes.faes_plus` (FAES+). Two structural
defects in FAES+ are fixed here; both were measured, not assumed.

1. **Degenerate attention temperature.** FAES+ scores temporal
   affinity as ``(X X^T) / sqrt(D)``. That scaling is derived for
   *unnormalized* activations whose dot products grow like ``D``. Here
   ``X`` is L2-normalized, so ``X X^T`` already lies in ``[-1, 1]`` and
   dividing by ``sqrt(1024) = 32`` compresses every logit into
   ``[-0.031, 0.031]``. The resulting softmax is flat: an *identical*
   frame receives weight 0.5078 against 0.4922 for an *orthogonal* one.
   FAES+'s "temporal self-attention" is therefore a uniform box filter.
   FAES++ scores affinity at an explicit temperature instead, which
   restores selectivity.

2. **Unit-mismatched fusion.** FAES+ fuses ``S' = S + beta * A_cross``,
   adding a row-stochastic *probability* (scale ``1/K``) to a *cosine*
   (scale ~0.13 in practice). The two terms have no common unit, so
   ``beta`` has to silently absorb a factor that moves with ``K``, and
   the cross-attention branch ended up contributing almost nothing --
   it lifted per-frame argmax accuracy by 0.05 points (18.01% ->
   18.06%) while agreeing with the raw argmax 86.5% of the time.
   FAES++ instead fuses the smoothed-frame similarity with the
   raw-frame similarity, both of which are cosines against the same
   action embeddings, as a convex blend:

       X'  = attention-smoothed frames
       S'  = (1 - w) * (X A^T) + w * (X' A^T)

   One interpretable knob, no unit mismatch, and ``w = 0`` recovers
   plain FAES exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from ovtas.stage1_faes.similarity import FAESOutput, l2_normalize


@dataclass(frozen=True)
class FAESPlusPlusConfig:
    """Hyperparameters for FAES++ calibrated attention fusion.

    Attributes
    ----------
    enabled:
        If False, ``compute_faes_pp`` returns plain FAES (``S = X A^T``).
    tau_self:
        Temporal self-attention temperature. Because ``X`` is
        L2-normalized, this plays the role CLIP's learned logit scale
        plays: ``0.05`` gives a usefully peaked neighbourhood, whereas
        FAES+'s implicit ``1/sqrt(D)`` gives a flat one.
    fusion_weight:
        ``w`` in ``S' = (1-w) S_raw + w S_smooth``. ``0`` disables
        refinement; ``1`` uses the smoothed frames alone.
    temporal_window:
        Attention window radius in frames. Frames further than this are
        masked out, keeping smoothing local to a plausible action span.
    """

    enabled: bool = True
    tau_self: float = 0.05
    fusion_weight: float = 0.5
    temporal_window: Optional[int] = 15


@dataclass
class FAESPlusPlusOutput(FAESOutput):
    """Container for FAES++ outputs."""

    raw_similarity: Optional[np.ndarray] = None
    smoothed_similarity: Optional[np.ndarray] = None
    self_attention: Optional[np.ndarray] = None
    refined_frames: Optional[np.ndarray] = None


def temperature_self_attention(
    frame_embeddings: np.ndarray,
    tau_self: float = 0.05,
    temporal_window: Optional[int] = 15,
) -> Tuple[np.ndarray, np.ndarray]:
    """Windowed temporal self-attention at an explicit temperature.

    Returns the smoothed (re-normalized) frames ``X'`` and the
    attention matrix ``A_self``.
    """
    if tau_self <= 0:
        raise ValueError(f"tau_self must be > 0; got {tau_self}")

    X = np.asarray(frame_embeddings, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"Expected 2D frame embeddings (T, D); got shape {X.shape}.")

    T, D = X.shape
    if T == 0:
        return np.empty((0, D)), np.empty((0, 0))

    logits = (X @ X.T) / tau_self
    if temporal_window is not None and temporal_window >= 0:
        t = np.arange(T)
        logits = np.where(np.abs(t[:, None] - t[None, :]) > temporal_window, -np.inf, logits)

    logits -= logits.max(axis=1, keepdims=True)
    weights = np.exp(logits)
    A_self = weights / weights.sum(axis=1, keepdims=True)
    return l2_normalize(A_self @ X, axis=-1), A_self


def compute_faes_pp(
    frame_embeddings: np.ndarray,
    action_embeddings: np.ndarray,
    config: Optional[FAESPlusPlusConfig] = None,
    already_normalized: bool = False,
) -> FAESPlusPlusOutput:
    """Compute the FAES++ similarity ``S' = (1-w) X A^T + w X' A^T``."""
    config = config or FAESPlusPlusConfig()

    X = np.asarray(frame_embeddings, dtype=np.float64)
    A = np.asarray(action_embeddings, dtype=np.float64)
    if X.ndim != 2 or A.ndim != 2:
        raise ValueError(f"Expected 2D arrays; got {X.shape} and {A.shape}.")
    if X.shape[1] != A.shape[1]:
        raise ValueError(f"Embedding dim mismatch: frames {X.shape[1]} vs actions {A.shape[1]}.")

    if not already_normalized:
        X = l2_normalize(X, axis=-1)
        A = l2_normalize(A, axis=-1)

    raw_similarity = X @ A.T
    if not config.enabled or config.fusion_weight == 0.0:
        return FAESPlusPlusOutput(
            similarity=raw_similarity,
            probabilities=_softmax(raw_similarity),
            raw_similarity=raw_similarity,
            refined_frames=X,
        )

    X_prime, A_self = temperature_self_attention(
        X, tau_self=config.tau_self, temporal_window=config.temporal_window
    )
    smoothed_similarity = X_prime @ A.T
    w = config.fusion_weight
    refined = (1.0 - w) * raw_similarity + w * smoothed_similarity

    return FAESPlusPlusOutput(
        similarity=refined,
        probabilities=_softmax(refined),
        raw_similarity=raw_similarity,
        smoothed_similarity=smoothed_similarity,
        self_attention=A_self,
        refined_frames=X_prime,
    )


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - x.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)
