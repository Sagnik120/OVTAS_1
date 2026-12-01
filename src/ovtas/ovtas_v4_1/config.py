"""Hyperparameters for OVTAS v4.1 (kept free of heavy imports).

Defaults are the configuration chosen by tuning on all 28 GTEA videos,
with the decoder and the prototype weight tuned jointly. The
*performance estimate* comes from strictly nested leave-one-subject-out
cross-validation of that same tuning procedure
(``scripts/analysis/cross_validate_ovtas_v4_1.py``), not from these
defaults. The top five configurations were within 0.25 Avg of each
other, so the optimum is flat.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PrototypeConfig:
    """Stage 3b: per-video, label-free prototype refinement."""

    #: Mix of text scores and prototype scores: (1 - weight) * S + weight * P.
    #: 0 disables refinement (plain OVTAS v4).
    weight: float = 0.2
    #: Decode -> build prototypes -> re-decode, this many times.
    iterations: int = 1
    #: A class needs at least this many predicted frames to get a prototype.
    min_frames: int = 30


@dataclass(frozen=True)
class SemiMarkovConfig:
    """Optional explicit-duration (semi-Markov) decoder, off by default.

    Tested as the over/under-segmentation fix: it matches the
    ground-truth segment count but scored lower in nested CV (see
    ``results/gtea/05_ovtas_v4_1/analysis.md``).
    """

    enabled: bool = False
    #: Weight of the log-duration term.
    duration_weight: float = 2.0
    #: Gamma mean length (frames) for action / background segments.
    mean_action: float = 70.0
    mean_background: float = 8.0
    #: Gamma shape; larger = more peaked around the mean.
    shape: float = 6.0
    #: Longest segment considered, in frames.
    max_duration: int = 600
