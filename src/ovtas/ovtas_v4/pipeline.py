"""
End-to-end OVTAS v4 pipeline.

    Stage 1   CGE      compound prompts, pooled to target labels (OVTAS++)
    Stage 1b  BG       table-overview background prompts + visual-change cue
    Stage 2   FAES++   calibrated attention fusion (OVTAS++)
    Stage 3   BG-HSMM  background-grammar, minimum-duration Viterbi

Stages 1 and 2 are reused unchanged from OVTAS++; v4 changes how the
background column is scored and how the score matrix is decoded.
Nothing is trained: the decoder is a closed-form dynamic program.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from ovtas.encoders import BaseVLMEncoder
from ovtas.ovtas_v4.background import background_embedding, visual_change
from ovtas.ovtas_v4.config import BackgroundConfig, DurationDecoderConfig
from ovtas.ovtas_v4.duration_decoder import grammar_transitions, viterbi_min_duration
from ovtas.stage1_faes import (
    CompoundGrounding,
    FAESPlusPlusConfig,
    compute_faes_pp,
    encode_label_ensemble,
)

_BACKGROUND_NAMES = ("background", "sil", "none")


def mask_disallowed(scores: np.ndarray, allowed: Optional[Sequence[int]]) -> np.ndarray:
    """Exclude labels outside ``allowed`` from decoding (action-set setting)."""
    if allowed is None:
        return scores
    keep = np.zeros(scores.shape[1], dtype=bool)
    keep[np.asarray(allowed, dtype=int)] = True
    out = scores.copy()
    out[:, ~keep] = -1e6
    return out


@dataclass
class OVTASv4Result:
    """One OVTAS v4 run on a single video."""

    video_id: Optional[str]
    predicted_labels: np.ndarray
    scores: np.ndarray          # (T, N) decoder input, background column included
    label_names: List[str]

    @property
    def predicted_label_names(self) -> List[str]:
        return [self.label_names[i] for i in self.predicted_labels]


class OVTASv4Pipeline:
    """Training-free, zero-shot OVTAS v4.

    Parameters
    ----------
    grounding:
        Compound label space and its mapping to target labels; must
        contain a background target (named "background").
    encoder:
        Frozen VLM; its text tower encodes the prompts once.
    """

    def __init__(
        self,
        grounding: CompoundGrounding,
        encoder: BaseVLMEncoder,
        faes_pp_config: Optional[FAESPlusPlusConfig] = None,
        background_config: Optional[BackgroundConfig] = None,
        decoder_config: Optional[DurationDecoderConfig] = None,
        pool_temperature: float = 0.01,
    ):
        self.grounding = grounding
        self.encoder = encoder
        self.faes_pp_config = faes_pp_config or FAESPlusPlusConfig()
        self.background_config = background_config or BackgroundConfig()
        self.decoder_config = decoder_config or DurationDecoderConfig()
        self.pool_temperature = pool_temperature

        names = [n.lower() for n in grounding.target_names]
        found = [i for i, n in enumerate(names) if n in _BACKGROUND_NAMES]
        if not found:
            raise ValueError("OVTAS v4 needs a background target label.")
        self.background = found[0]
        self._action_embeddings: Optional[np.ndarray] = None

    def action_embeddings(self) -> np.ndarray:
        """Compound ensemble, with background prompts swapped if enabled."""
        if self._action_embeddings is None:
            A = encode_label_ensemble(self.encoder, self.grounding.compound_labels)
            if self.background_config.table_prompts:
                bg_vec = background_embedding(self.encoder, self.background_config.prompts)
                for column in self.grounding.groups[self.background]:
                    A[column] = bg_vec
            self._action_embeddings = A
        return self._action_embeddings

    def scores(self, frame_embeddings: np.ndarray) -> np.ndarray:
        """Row-standardized ``(T, N)`` label scores fed to the decoder."""
        X = np.asarray(frame_embeddings, dtype=np.float64)
        S = compute_faes_pp(
            X, self.action_embeddings(), config=self.faes_pp_config, already_normalized=True
        ).similarity
        P = self.grounding.pool(S, temperature=self.pool_temperature)
        P = (P - P.mean(axis=1, keepdims=True)) / (P.std(axis=1, keepdims=True) + 1e-8)

        bg = self.background_config
        P[:, self.background] += bg.bias
        if bg.change_weight:
            P[:, self.background] += bg.change_weight * visual_change(X, bg.change_window)
        return P

    def run(
        self,
        frames: Sequence = (),
        video_id: Optional[str] = None,
        frame_embeddings: Optional[np.ndarray] = None,
        allowed: Optional[Sequence[int]] = None,
    ) -> OVTASv4Result:
        """Run OVTAS v4 on one video (pass ``frame_embeddings`` to reuse a cache)."""
        X = (
            np.asarray(frame_embeddings, dtype=np.float64)
            if frame_embeddings is not None
            else self.encoder.encode_images(list(frames))
        )
        P = mask_disallowed(self.scores(X), allowed)
        dec = self.decoder_config
        N = P.shape[1]
        cost = grammar_transitions(N, self.background, dec.switch_background, dec.switch_action)
        min_duration = [dec.min_action] * N
        min_duration[self.background] = dec.min_background
        labels = viterbi_min_duration(P, cost, min_duration)
        return OVTASv4Result(video_id, labels, P, list(self.grounding.target_names))
