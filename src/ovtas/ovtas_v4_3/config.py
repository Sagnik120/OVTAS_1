"""
Configuration for OVTAS v4.3: one universal configuration for every dataset.

Every duration is a multiple of the video's own time scale tau (see
``timescale.py``), and switch costs are per unit of tau, so the model is
scale-invariant: stretching every action by a factor leaves its decisions
unchanged. All wording is neutral (inherited from ``ovtas_v4_2.config``).
Nothing in this file refers to a dataset.

Values were selected by strictly nested cross-validation on GTEA only
(``scripts/analysis/cross_validate_ovtas_v4_3.py``) and then frozen before
evaluating any other dataset.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

from ovtas.ovtas_v4_2.config import LabelSpaceConfig, StateChangeConfig

#: Labels that mean "no action" in common TAS datasets (GTEA "background",
#: Breakfast "SIL", 50 Salads "action_start"/"action_end"). Matched
#: case-insensitively; generic synonyms, not dataset tuning.
DEFAULT_NO_ACTION_LABELS: Tuple[str, ...] = (
    "background", "bg", "sil", "none", "action_start", "action_end", "no action", "idle",
)


@dataclass(frozen=True)
class RelativeTimingConfig:
    """All lengths are multiples of the per-video time scale tau (frames)."""

    smoothing_window: float = 0.85      # FAES++ attention window
    state_window: float = 2.85          # before/after window of the state-change cue
    min_action: float = 0.57            # minimum action segment length
    min_background: float = 0.28        # minimum background segment length
    prototype_min: float = 1.7          # minimum class size for a prototype
    #: Switch costs per unit of tau, so a segment's cost grows with the
    #: video's pace exactly like its accumulated score does.
    switch_background: float = 0.0
    switch_action: float = 0.46
    #: Time-scale estimator level (fraction of decay from lag 1 to the floor).
    tau_level: float = 0.5
    #: Noise-removal steps before measuring tau (0 = v4.3; 1 = v4.4).
    tau_denoise_steps: int = 0
    #: Minimum action segment is also at least this fraction of the video's
    #: average share per usable label, T / K (K = labels the model may use,
    #: no-action excluded). 0 disables it (v4.3-v4.5).
    share_min: float = 0.0


@dataclass(frozen=True)
class OVTASv43Config:
    labels: LabelSpaceConfig = field(default_factory=LabelSpaceConfig)
    state_change: StateChangeConfig = field(default_factory=StateChangeConfig)
    timing: RelativeTimingConfig = field(default_factory=RelativeTimingConfig)
    tau_self: float = 0.05              # FAES++ attention temperature (cosine scale)
    fusion_weight: float = 0.5          # FAES++ raw/smoothed blend
    prototype_weight: float = 0.2
    no_action_labels: Tuple[str, ...] = DEFAULT_NO_ACTION_LABELS
