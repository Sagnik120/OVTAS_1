"""
Stage 3 (OVTAS++): TC-SMTS -- Temporally-Coherent SMTS.

Supersedes the balanced-ASOT decoder in
:mod:`ovtas.stage2_smts.asot_decoder`. Three structural changes.

1. **Relaxed action marginal.** Balanced ASOT pins the column marginal
   to ``1/N``, forcing every candidate action into every video at equal
   duration; GTEA videos actually contain 7.7 of 11 actions with a 17x
   spread in duration share. TC-SMTS uses
   :func:`~ovtas.stage2_smts.sinkhorn.unbalanced_log_sinkhorn`.

2. **Calibrated, row-standardized cost.** The cost is built from the
   encoder's calibrated logits and then z-scored per frame, so the
   visual term has a stable scale against the temporal prior. Under
   the old code the prior-to-visual ratio drifted with the fusion
   hyperparameters -- measured at 0.81 for the tuned OVTAS+ config
   against 2.63 for the paper's, which is what collapsed the Edit
   score to 16.5 while chasing accuracy.

3. **Temporal decoding instead of per-frame argmax.** ASOT read off
   ``argmax_j Pi_tj`` independently per frame, so nothing in the
   decoder resisted flicker; the only thing discouraging fragmentation
   was the diagonal prior, which buys contiguity by *imposing an
   action order* that action-set supervision says we do not know. That
   trade is visible in a rho sweep: raising rho raises Edit and lowers
   accuracy, monotonically. TC-SMTS decodes with a Viterbi pass under a
   flat label-switch penalty, which enforces contiguity **without**
   assuming any ordering, decoupling the two metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ovtas.stage2_smts.asot_decoder import temporal_prior
from ovtas.stage2_smts.sinkhorn import SinkhornResult, unbalanced_log_sinkhorn


@dataclass(frozen=True)
class TCSMTSConfig:
    """Hyperparameters for the TC-SMTS decoder.

    Defaults are the best-average configuration found by sweeping on
    GTEA (Avg 32.04 with background segments counted; see
    ``results/gtea/07_comparison/tables`` for both evaluation protocols).

    ``use_transport`` defaults to **False**, which is a result rather
    than an oversight. Once Stage 1 standardizes each compound column
    (see :func:`~ovtas.stage1_faes.grounding.column_normalize`), the
    optimal-transport step stops helping and starts hurting: its
    marginal constraints distort an already well-scaled score matrix.
    Measured on GTEA at matched segment counts, Avg 29.7 with transport
    against 32.1 without. The transport path is kept for ablation and
    for the un-normalized regime, where it *was* load-bearing --
    it was compensating for exactly the scaling defect Stage 1 now
    fixes at the source.
    """

    epsilon: float = 0.07
    rho: float = 0.0
    lambda_actions: float = 0.2
    switch_penalty: float = 3.0
    sinkhorn_iters: int = 150
    standardize_cost: bool = True
    use_transport: bool = False


@dataclass
class TCSMTSOutput:
    """Container for TC-SMTS outputs."""

    coupling: np.ndarray
    labels: np.ndarray
    cost: np.ndarray
    temporal_prior: np.ndarray
    sinkhorn: SinkhornResult


def viterbi_decode(log_probs: np.ndarray, switch_penalty: float) -> np.ndarray:
    """Maximize ``sum_t log p(y_t | t) - switch_penalty * #{y_t != y_{t-1}}``.

    The transition model is flat -- staying costs nothing, switching to
    *any* other label costs ``switch_penalty`` -- so the usual
    ``O(T N^2)`` recursion collapses to ``O(T N)``: at each step a label
    either continues its own path or restarts from the single best path
    so far. Being order-agnostic is the point: it suppresses
    over-segmentation without encoding a preferred action sequence.
    """
    log_probs = np.asarray(log_probs, dtype=np.float64)
    if log_probs.ndim != 2:
        raise ValueError(f"log_probs must be 2D (T, N); got {log_probs.shape}")
    if switch_penalty < 0:
        raise ValueError(f"switch_penalty must be >= 0; got {switch_penalty}")

    T, N = log_probs.shape
    if T == 0:
        return np.empty(0, dtype=np.int64)

    scores = log_probs[0].copy()
    backpointers = np.zeros((T, N), dtype=np.int32)
    labels = np.arange(N, dtype=np.int32)

    for t in range(1, T):
        best_index = int(scores.argmax())
        restart = scores[best_index] - switch_penalty
        switching = restart > scores
        backpointers[t] = np.where(switching, best_index, labels)
        scores = np.where(switching, restart, scores) + log_probs[t]

    path = np.empty(T, dtype=np.int64)
    path[-1] = int(scores.argmax())
    for t in range(T - 1, 0, -1):
        path[t - 1] = backpointers[t, path[t]]
    return path


def decode_tc_smts(
    similarity: np.ndarray,
    config: Optional[TCSMTSConfig] = None,
) -> TCSMTSOutput:
    """Run TC-SMTS: standardized cost -> unbalanced OT -> Viterbi.

    ``similarity`` should already be in the encoder's calibrated logit
    space (see :meth:`ovtas.encoders.base.BaseVLMEncoder.calibrate`).
    """
    config = config or TCSMTSConfig()
    S = np.asarray(similarity, dtype=np.float64)
    if S.ndim != 2:
        raise ValueError(f"similarity must be 2D (T, N); got {S.shape}")

    if config.standardize_cost:
        S = (S - S.mean(axis=1, keepdims=True)) / (S.std(axis=1, keepdims=True) + 1e-8)

    T, N = S.shape
    cost = -S
    prior = temporal_prior(T, N)

    if config.use_transport:
        result = unbalanced_log_sinkhorn(
            cost=cost + config.rho * prior,
            epsilon=config.epsilon,
            lambda_actions=config.lambda_actions,
            num_iters=config.sinkhorn_iters,
        )
        coupling = result.coupling
        row_normalized = coupling / np.clip(coupling.sum(axis=1, keepdims=True), 1e-300, None)
        emissions = np.log(np.clip(row_normalized, 1e-30, None))
    else:
        # Score the standardized similarity directly; Viterbi only needs
        # per-frame scores up to an additive per-frame constant.
        result = SinkhornResult(
            coupling=np.empty((0, 0)), num_iters=0, converged=True, final_marginal_error=0.0
        )
        coupling = _softmax_rows(S)
        emissions = S

    labels = viterbi_decode(emissions, config.switch_penalty)

    return TCSMTSOutput(
        coupling=coupling,
        labels=labels,
        cost=cost,
        temporal_prior=prior,
        sinkhorn=result,
    )


def _softmax_rows(x: np.ndarray) -> np.ndarray:
    shifted = x - x.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)
