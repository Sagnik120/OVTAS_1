"""Hyperparameters for OVTAS v4.

Kept free of heavy imports so :mod:`ovtas.config` can embed it.
Defaults come from leave-one-subject-out cross-validation on GTEA under
the standard evaluation protocol (background segments excluded from
Edit and F1; ``scripts/analysis/cross_validate_ovtas_v4.py``), each fold
tuned on the other three subjects. Votes over 4 folds: table prompts,
bias=0, switch_action=20 and min_background=5 unanimous;
switch_background=0.25, change_weight=0 and min_action=10 chosen 3/4.

Tuning against the background-included protocol instead picks a larger
background bias (0.5-1.0) and the visual-change cue, because counting
background segments rewards predicting more of them. Those settings are
not used: that protocol is inflated on GTEA (see
``ovtas.metrics.standard_protocol``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

#: Default background prompts. They describe GTEA's scene (egocentric
#: views of a table with food), so they are a per-dataset choice: override
#: ``background.prompts`` in the YAML config for any other dataset.
TABLE_BACKGROUND_PROMPTS: Tuple[str, ...] = (
    "a first-person view of a table with food items.",
    "an egocentric photo of a kitchen table with jars and bread.",
    "a top-down view of a cluttered table.",
    "a table with ingredients on it.",
)


@dataclass(frozen=True)
class BackgroundConfig:
    """Stage 1b: how the background column is scored."""

    #: Replace the "nothing happening" background prompts with ``prompts``
    #: (see :mod:`ovtas.ovtas_v4.background`).
    table_prompts: bool = True
    #: Background prompt ensemble used when ``table_prompts`` is true.
    prompts: Tuple[str, ...] = TABLE_BACKGROUND_PROMPTS
    #: Constant added to the (row-standardized) background score.
    bias: float = 0.0
    #: Weight of the visual-change cue added to the background score.
    change_weight: float = 0.0
    #: Half-window, in frames, of the visual-change cue.
    change_window: int = 15


@dataclass(frozen=True)
class DurationDecoderConfig:
    """Stage 3: background-grammar, minimum-duration Viterbi decoder."""

    #: Cost of switching between background and an action (either way).
    switch_background: float = 0.25
    #: Cost of switching directly from one action to another.
    switch_action: float = 20.0
    #: Minimum length, in frames, of a background segment.
    min_background: int = 5
    #: Minimum length, in frames, of an action segment.
    min_action: int = 10
