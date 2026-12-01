"""
End-to-end OVTAS++ pipeline: CGE -> FAES++ -> TC-SMTS.

Kept separate from :mod:`ovtas.pipeline` (baseline OVTAS and OVTAS+)
so the two proposed architectures stay independently runnable and
directly comparable.

Stage layout, and what each stage changes relative to OVTAS+:

    Stage 1  CGE      compound (verb, noun) prompt ensemble, encoded
                      and *then* pooled to the target label space,
                      with the VLM's learned logit calibration applied
    Stage 2  FAES++   temperature-scaled windowed self-attention and
                      unit-matched convex fusion
    Stage 3  TC-SMTS  unbalanced optimal transport followed by
                      order-agnostic Viterbi decoding
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from ovtas.encoders import ENCODERS, BaseVLMEncoder
from ovtas.stage1_faes import (
    CompoundGrounding,
    FAESPlusPlusConfig,
    FAESPlusPlusOutput,
    compute_faes_pp,
    encode_label_ensemble,
)
from ovtas.stage2_smts import TCSMTSConfig, TCSMTSOutput, decode_tc_smts, shuffle_action_order


@dataclass
class OVTASPlusPlusResult:
    """Everything produced by one OVTAS++ run on a single video."""

    video_id: Optional[str]
    faes: FAESPlusPlusOutput
    smts: TCSMTSOutput
    label_names: List[str]
    action_order: np.ndarray
    pooled_similarity: np.ndarray

    @property
    def predicted_labels(self) -> np.ndarray:
        return self.action_order[self.smts.labels]

    @property
    def predicted_label_names(self) -> List[str]:
        return [self.label_names[i] for i in self.predicted_labels]


class OVTASPlusPlusPipeline:
    """Training-free, zero-shot OVTAS++ pipeline.

    Parameters
    ----------
    grounding:
        The compound label space and its mapping to the target labels
        (see :class:`~ovtas.stage1_faes.grounding.CompoundGrounding`).
        Text embeddings are built over ``grounding.compound_labels``
        and pooled into ``grounding.target_names``.
    encoder / encoder_name / encoder_kwargs:
        A prebuilt encoder, or a registry name to build one from.
    faes_pp_config / tc_smts_config:
        Stage 2 and Stage 3 hyperparameters.
    pool_temperature:
        Temperature of the log-sum-exp pool collapsing compound columns
        into target columns. Small values approach a hard max.
    shuffle_actions:
        Randomize action-column order before decoding, matching the
        action-set supervision setting (the true order is unknown).
    """

    def __init__(
        self,
        grounding: CompoundGrounding,
        encoder: Optional[BaseVLMEncoder] = None,
        encoder_name: str = "mock",
        encoder_kwargs: Optional[dict] = None,
        faes_pp_config: Optional[FAESPlusPlusConfig] = None,
        tc_smts_config: Optional[TCSMTSConfig] = None,
        pool_temperature: float = 0.01,
        shuffle_actions: bool = True,
        seed: int = 0,
    ):
        self.encoder = encoder or ENCODERS.build(encoder_name, **(encoder_kwargs or {}))
        self.grounding = grounding
        self.faes_pp_config = faes_pp_config or FAESPlusPlusConfig()
        self.tc_smts_config = tc_smts_config or TCSMTSConfig()
        self.pool_temperature = pool_temperature
        self.shuffle_actions = shuffle_actions
        self.rng = np.random.default_rng(seed)
        self._action_embeddings: Optional[np.ndarray] = None

    def action_embeddings(self) -> np.ndarray:
        """Prompt-ensembled compound embeddings, computed once and cached."""
        if self._action_embeddings is None:
            self._action_embeddings = encode_label_ensemble(
                self.encoder, self.grounding.compound_labels
            )
        return self._action_embeddings

    def run(
        self,
        frames: Sequence,
        video_id: Optional[str] = None,
        frame_embeddings: Optional[np.ndarray] = None,
        allowed: Optional[Sequence[int]] = None,
    ) -> OVTASPlusPlusResult:
        """Run OVTAS++ on one video.

        ``frame_embeddings`` may be supplied directly to reuse a cached
        encoding pass, in which case ``frames`` is ignored.
        """
        X = (
            np.asarray(frame_embeddings, dtype=np.float64)
            if frame_embeddings is not None
            else self.encoder.encode_images(list(frames))
        )
        A = self.action_embeddings()

        faes_out = compute_faes_pp(X, A, config=self.faes_pp_config, already_normalized=True)
        pooled = self.grounding.pool(faes_out.similarity, temperature=self.pool_temperature)
        calibrated = self.encoder.calibrate(pooled)

        # Action-set setting: keep only the allowed columns (paper protocol).
        cols = np.arange(calibrated.shape[1]) if allowed is None else np.sort(np.asarray(allowed))
        num_actions = len(cols)
        action_order = cols[(
            shuffle_action_order(num_actions, rng=self.rng)
            if self.shuffle_actions
            else np.arange(num_actions)
        )]
        smts_out = decode_tc_smts(calibrated[:, action_order], config=self.tc_smts_config)

        return OVTASPlusPlusResult(
            video_id=video_id,
            faes=faes_out,
            smts=smts_out,
            label_names=list(self.grounding.target_names),
            action_order=action_order,
            pooled_similarity=calibrated,
        )
