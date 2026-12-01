"""
OVTAS v4.1 = OVTAS v4 + transductive prototype refinement.

    Stages 1-2   CGE + table-overview background + FAES++   (OVTAS v4)
    Stage 3      background-grammar min-duration Viterbi     (OVTAS v4)
                 or, optionally, explicit-duration semi-Markov Viterbi
    Stage 3b     per-video prototypes from the first decode,
                 re-score, re-decode                         (new)
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ovtas.ovtas_v4 import OVTASv4Pipeline, OVTASv4Result
from ovtas.ovtas_v4.pipeline import mask_disallowed
from ovtas.ovtas_v4.duration_decoder import grammar_transitions, viterbi_min_duration
from ovtas.ovtas_v4_1.config import PrototypeConfig, SemiMarkovConfig
from ovtas.ovtas_v4_1.prototypes import refine_with_prototypes
from ovtas.ovtas_v4_1.semi_markov import gamma_log_duration, semi_markov_viterbi


class OVTASv41Pipeline:
    """OVTAS v4 scoring + decoding, followed by prototype refinement.

    ``v4`` supplies the scores and the decoder settings; ``prototype_config``
    and ``semi_markov_config`` add the v4.1 stages.
    """

    def __init__(
        self,
        v4: OVTASv4Pipeline,
        prototype_config: Optional[PrototypeConfig] = None,
        semi_markov_config: Optional[SemiMarkovConfig] = None,
    ):
        self.v4 = v4
        self.prototype_config = prototype_config or PrototypeConfig()
        self.semi_markov_config = semi_markov_config or SemiMarkovConfig()

    def _decoder(self, frame_embeddings: np.ndarray):
        dec = self.v4.decoder_config
        bg = self.v4.background

        def decode(S: np.ndarray) -> np.ndarray:
            N = S.shape[1]
            cost = grammar_transitions(N, bg, dec.switch_background, dec.switch_action)
            sm = self.semi_markov_config
            if sm.enabled:
                means = [sm.mean_action] * N
                means[bg] = sm.mean_background
                logdur = np.stack(
                    [gamma_log_duration(sm.max_duration, m, sm.shape) for m in means], axis=1
                ) * sm.duration_weight
                return semi_markov_viterbi(S, cost, logdur)
            durations = [dec.min_action] * N
            durations[bg] = dec.min_background
            return viterbi_min_duration(S, cost, durations)

        return decode

    def run(self, frames=(), video_id=None, frame_embeddings: Optional[np.ndarray] = None,
            allowed=None) -> OVTASv4Result:
        X = (
            np.asarray(frame_embeddings, dtype=np.float64)
            if frame_embeddings is not None
            else self.v4.encoder.encode_images(list(frames))
        )
        S = mask_disallowed(self.v4.scores(X), allowed)
        pc = self.prototype_config
        labels = refine_with_prototypes(S, X, self._decoder(X), pc.weight, pc.iterations, pc.min_frames)
        return OVTASv4Result(video_id, labels, S, list(self.v4.grounding.target_names))
