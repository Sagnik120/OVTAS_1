"""
Config-driven decoding of frame embeddings, for every architecture.

:class:`ArchitectureRunner` turns an :class:`~ovtas.config.OVTASConfig`
into a ``frame embeddings -> per-frame labels`` function, so scripts
(``run_pipeline.py``, the benchmark and figure scripts) select
OVTAS / OVTAS+ / OVTAS++ purely through YAML instead of each one
re-implementing, and re-hardcoding, the stage wiring.

    architecture="ovtas"            FAES (or FAES+ if faes_plus.enabled)
                                    -> balanced ASOT -> argmax
    architecture="ovtas_plus_plus"  CGE -> FAES++ -> TC-SMTS
    architecture="ovtas_v4"         CGE + background scoring -> FAES++
                                    -> background-grammar min-duration Viterbi
    architecture="ovtas_v4_1"       OVTAS v4 + per-video prototype refinement
    architecture="ovtas_v4_2"       v4.1 + object-state-change cue; any label list,
                                    durations in seconds (needs data.fps)
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from ovtas.config import OVTASConfig
from ovtas.data.datasets import compound_mapping
from ovtas.encoders import ENCODERS, BaseVLMEncoder
from ovtas.ovtas_v4 import OVTASv4Pipeline
from ovtas.ovtas_v4_1 import OVTASv41Pipeline
from ovtas.ovtas_v4_2 import OVTASv42Pipeline
from ovtas.data.datasets import COMPOUND_MAPPINGS
from ovtas.pipeline_pp import OVTASPlusPlusPipeline
from ovtas.stage1_faes import CompoundGrounding, build_prompts, compute_faes, compute_faes_plus
from ovtas.stage2_smts import decode_asot, shuffle_action_order


def build_encoder(config: OVTASConfig) -> BaseVLMEncoder:
    """Instantiate the encoder named in ``config.encoder``."""
    enc = config.encoder
    if enc.name == "mock":
        return ENCODERS.build("mock", embed_dim=enc.embed_dim)
    kwargs = {
        "model_name": enc.model_name,
        "pretrained": enc.pretrained,
        "device": enc.device,
        "batch_size": enc.batch_size,
    }
    return ENCODERS.build(enc.name, **{k: v for k, v in kwargs.items() if v is not None})


class ArchitectureRunner:
    """Decode frame embeddings with the architecture ``config`` describes.

    Parameters
    ----------
    config:
        Full run configuration; ``config.architecture`` picks the stages.
    encoder:
        Encoder used for the text tower. Frame embeddings are passed to
        :meth:`predict` directly, so cached embeddings can be reused.
    label_names:
        Target label set (used by ``"ovtas"`` to build its prompts).
    action_embeddings:
        Optional precomputed text embeddings for ``"ovtas"``, e.g. the
        ones stored next to cached frame embeddings. Ignored by
        ``"ovtas_plus_plus"`` and ``"ovtas_v4"``, whose text side is the
        compound ensemble.
    """

    def __init__(
        self,
        config: OVTASConfig,
        encoder: BaseVLMEncoder,
        label_names: Sequence[str],
        action_embeddings: Optional[np.ndarray] = None,
    ):
        self.config = config
        self.label_names = list(label_names)
        self._pp: Optional[OVTASPlusPlusPipeline] = None
        self._v4: Optional[OVTASv4Pipeline] = None

        self._v41: Optional[OVTASv41Pipeline] = None
        self._v42: Optional[OVTASv42Pipeline] = None
        self._fps: Optional[float] = None

        if config.architecture == "ovtas_v4_2":
            if not config.data.fps:
                raise ValueError("ovtas_v4_2 needs data.fps (the source video frame rate).")
            self._fps = config.data.fps / max(1, config.data.frame_stride)
            if config.data.name in COMPOUND_MAPPINGS:
                mapping, targets = COMPOUND_MAPPINGS[config.data.name]
            else:
                mapping, targets = None, list(label_names)
            self._v42 = OVTASv42Pipeline(encoder, targets, config.ovtas_v4_2, mapping)
            self.label_names = self._v42.label_names
        elif config.architecture in ("ovtas_v4", "ovtas_v4_1"):
            mapping, targets = compound_mapping(config.data.name)
            self._v4 = OVTASv4Pipeline(
                grounding=CompoundGrounding.from_mapping(mapping, targets),
                encoder=encoder,
                faes_pp_config=config.faes_pp,
                background_config=config.background,
                decoder_config=config.duration_decoder,
                pool_temperature=config.grounding.pool_temperature,
            )
            self._v4.action_embeddings()  # encode the prompt ensembles once
            self.label_names = list(targets)
            if config.architecture == "ovtas_v4_1":
                self._v41 = OVTASv41Pipeline(self._v4, config.prototypes, config.semi_markov)
        elif config.architecture == "ovtas_plus_plus":
            mapping, targets = compound_mapping(config.data.name)
            self._pp = OVTASPlusPlusPipeline(
                grounding=CompoundGrounding.from_mapping(mapping, targets),
                encoder=encoder,
                faes_pp_config=config.faes_pp,
                tc_smts_config=config.tc_smts,
                pool_temperature=config.grounding.pool_temperature,
                shuffle_actions=config.shuffle_actions,
            )
            self._pp.action_embeddings()  # encode the compound ensemble once
            self.label_names = list(targets)
        elif action_embeddings is not None:
            self._text = np.asarray(action_embeddings, dtype=np.float64)
        else:
            prompts = build_prompts(self.label_names, dataset=config.data.prompt_dataset)
            self._text = encoder.encode_text(prompts)

        self.reset(config.seed)

    def reset(self, seed: int) -> None:
        """Restart the action-order RNG, e.g. at the start of each seed."""
        self.rng = np.random.default_rng(seed)
        if self._pp is not None:
            self._pp.rng = self.rng

    def predict(self, frame_embeddings: np.ndarray, allowed=None) -> np.ndarray:
        """Per-frame label indices into :attr:`label_names`.

        ``allowed``: optional label indices known to occur in this video
        (the OVTAS paper's action-set setting); others are never predicted.
        """
        X = np.asarray(frame_embeddings, dtype=np.float64)
        if self._v42 is not None:
            return self._v42.run(X, self._fps, allowed=allowed).labels
        if self._v41 is not None:
            return self._v41.run(frame_embeddings=X, allowed=allowed).predicted_labels
        if self._v4 is not None:
            # Order-agnostic decoder: no action shuffle, no RNG.
            return self._v4.run(frame_embeddings=X, allowed=allowed).predicted_labels
        if self._pp is not None:
            return self._pp.run([], frame_embeddings=X, allowed=allowed).predicted_labels

        cfg = self.config
        if cfg.faes_plus.enabled:
            S = compute_faes_plus(X, self._text, config=cfg.faes_plus, already_normalized=True)
        else:
            S = compute_faes(X, self._text, already_normalized=True)
        # Action-set setting: the OT prior is built over the allowed actions only.
        cols = np.arange(S.num_actions) if allowed is None else np.sort(np.asarray(allowed))
        order = cols[
            shuffle_action_order(len(cols), rng=self.rng)
            if cfg.shuffle_actions
            else np.arange(len(cols))
        ]
        return order[decode_asot(S.similarity[:, order], config=cfg.asot).labels]
