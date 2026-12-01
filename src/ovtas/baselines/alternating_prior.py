"""Vision-free sanity floor: alternate background and one action.

Ignores the video entirely. Every ``segment_length`` frames it switches
between the background label and a single fixed action. On GTEA,
alternating background and ``take`` every 34 frames scores Edit 51.3
when background segments are counted. That is the paper's Edit,
reached with no visual input, so a background-included Edit score must
always be read against this floor. Under the standard protocol
(background excluded) the same predictor scores Edit 26.1.

``segment_length`` and the action are priors taken from ground-truth
statistics, so this is a diagnostic floor, not a zero-shot method.
"""

from __future__ import annotations

import numpy as np

from ovtas.baselines.registry import BASELINES


@BASELINES.register("alternating_prior")
class AlternatingPriorBaseline:
    """Alternate ``background`` and ``action`` every ``segment_length`` frames."""

    def __init__(self, background: int = 0, action: int = 1, segment_length: int = 34):
        if segment_length < 1:
            raise ValueError("segment_length must be >= 1")
        self.background = background
        self.action = action
        self.segment_length = segment_length

    def predict(self, similarity: np.ndarray) -> np.ndarray:
        T = np.asarray(similarity).shape[0]
        phase = (np.arange(T) // self.segment_length) % 2
        return np.where(phase == 0, self.background, self.action).astype(np.int64)
