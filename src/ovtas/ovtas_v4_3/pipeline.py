"""
OVTAS v4.3: OVTAS v4.2 with every time scale measured from the video itself.

    tau      = autocorrelation length of the frame embeddings (frames, no labels)
    windows  = multiples of tau  (FAES++ smoothing, state-change cue)
    durations= multiples of tau  (minimum action / background segment, prototype size)
    costs    = per unit of tau   (switch penalties of the Viterbi decoder)

Because every length and every cost scales with tau, the decoder's decisions
do not change when all actions in a video are uniformly slower or faster,
which is what lets one configuration serve datasets with very different
paces. The recognition stages (compound prompts, neutral background, object-
state change cue, prototype refinement) are those of v4.2.
"""

from __future__ import annotations

import dataclasses
from typing import Dict, List, Optional, Sequence

import numpy as np

from ovtas.encoders import BaseVLMEncoder
from ovtas.ovtas_v4.pipeline import mask_disallowed
from ovtas.ovtas_v4_1.prototypes import refine_with_prototypes
from ovtas.ovtas_v4_2.config import (
    DecoderConfig,
    OVTASv42Config,
    PrototypeRefinementConfig,
    SmoothingConfig,
    seconds_to_frames,
)
from ovtas.ovtas_v4_2.pipeline import OVTASv42Pipeline, SegmentationResult, make_decoder
from ovtas.ovtas_v4_3.config import OVTASv43Config
from ovtas.ovtas_v4_3.ordered import ordered_decode
from ovtas.ovtas_v4_3.timescale import denoised_time_scale


def _find_no_action(labels: Sequence[str], synonyms: Sequence[str]) -> Optional[str]:
    lowered = {s.lower() for s in synonyms}
    return next((lab for lab in labels if lab.lower().replace("_", " ") in lowered
                 or lab.lower() in lowered), None)


class OVTASv43Pipeline:
    """Scale-invariant OVTAS for any video and any label list.

    Parameters
    ----------
    encoder: frozen VLM.
    labels: target labels; one of them may be a "no action" label (any of
        ``config.no_action_labels``, e.g. "background" or "SIL").
    config: :class:`OVTASv43Config`.
    compound_mapping: optional {fine label: target label}.
    """

    def __init__(self, encoder: BaseVLMEncoder, labels: Sequence[str],
                 config: Optional[OVTASv43Config] = None,
                 compound_mapping: Optional[Dict[str, str]] = None):
        self.config = config or OVTASv43Config()
        c = self.config
        background = _find_no_action(labels, c.no_action_labels)
        t = c.timing
        # v4.2 is driven in "tau units": passing fps = tau to it turns every
        # "seconds" field below into a multiple of tau frames.
        self._v42_config = OVTASv42Config(
            labels=dataclasses.replace(c.labels, background_label=background),
            state_change=dataclasses.replace(c.state_change, window_seconds=t.state_window),
            smoothing=SmoothingConfig(tau_self=c.tau_self, fusion_weight=c.fusion_weight,
                                      window_seconds=t.smoothing_window),
            decoder=DecoderConfig(switch_background=t.switch_background, switch_action=t.switch_action,
                                  min_background_seconds=t.min_background, min_action_seconds=t.min_action),
            prototypes=PrototypeRefinementConfig(weight=c.prototype_weight, min_seconds=t.prototype_min),
        )
        self.v42 = OVTASv42Pipeline(encoder, labels, self._v42_config, compound_mapping)

    @property
    def label_names(self) -> List[str]:
        return self.v42.label_names

    @property
    def background(self) -> Optional[int]:
        return self.v42.background

    def time_scale(self, frame_embeddings: np.ndarray) -> float:
        t = self.config.timing
        return denoised_time_scale(frame_embeddings, level=t.tau_level, steps=t.tau_denoise_steps)

    def run(self, frame_embeddings: np.ndarray, fps: float,
            allowed: Optional[Sequence[int]] = None, tau: Optional[float] = None,
            order: Optional[Sequence[int]] = None, scores: Optional[np.ndarray] = None) -> SegmentationResult:
        """Segment one video; ``fps`` is only used for the output timestamps.

        ``allowed``: labels known to occur (unordered). ``order``: labels known
        to occur in this order, one segment each (ordered action list).
        ``scores``: precomputed (e.g. transductively adapted) frame scores.
        """
        X = np.asarray(frame_embeddings, dtype=np.float64)
        tau = float(tau) if tau is not None else self.time_scale(X)
        base = scores if scores is not None else self.v42.scores(X, fps=tau)
        if order is not None:
            S = base
            return SegmentationResult(ordered_decode(S, order, self.config.timing.min_action * tau),
                                      self.label_names, fps)
        S = mask_disallowed(base, allowed)
        t = self.config.timing
        usable = len(self.label_names) if allowed is None else len(set(allowed))
        usable -= int(self.background is not None and (allowed is None or self.background in set(allowed)))
        min_action = max(t.min_action, t.share_min * len(X) / max(usable, 1) / tau)
        dc = dataclasses.replace(self._v42_config.decoder,
                                 switch_background=t.switch_background * tau,
                                 switch_action=t.switch_action * tau,
                                 min_action_seconds=min_action)
        decode = make_decoder(dc, len(self.label_names), self.background, fps=tau)
        labels = refine_with_prototypes(S, X, decode, self.config.prototype_weight, 1,
                                        seconds_to_frames(t.prototype_min, tau))
        return SegmentationResult(labels, self.label_names, fps)
