"""
OVTAS v4.2: a general, training-free TAS model for any video and any
list of action labels.

    Stage 1   prompt-ensembled text embeddings of the labels (optionally a
              finer "compound" label space pooled into the targets, as in
              OVTAS++'s CGE)
    Stage 1c  object-state-change cue across frames (new in v4.2)
    Stage 2   FAES++ temporal self-attention smoothing
    Stage 3   background-grammar minimum-duration Viterbi (or a flat
              switch penalty when there is no background label)
    Stage 3b  per-video prototype refinement (from v4.1)

Inputs are frame embeddings, the label names and the frame rate. All
durations come from the config in seconds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from ovtas.encoders import BaseVLMEncoder
from ovtas.ovtas_v4.duration_decoder import grammar_transitions, viterbi_min_duration
from ovtas.ovtas_v4.pipeline import mask_disallowed
from ovtas.ovtas_v4_1.prototypes import refine_with_prototypes
from ovtas.ovtas_v4_2.config import DecoderConfig, OVTASv42Config, seconds_to_frames
from ovtas.ovtas_v4_2.state_change import state_change_cue, state_directions
from ovtas.stage1_faes import CompoundGrounding, FAESPlusPlusConfig, compute_faes_pp
from ovtas.stage1_faes.grounding import column_normalize, encode_label_ensemble, logsumexp_pool


def make_decoder(dc: DecoderConfig, num_labels: int, background: Optional[int], fps: float):
    """Minimum-duration Viterbi decoder for the given settings.

    With a background label: background <-> action switches cost
    ``switch_background`` and action -> action ``switch_action``; without
    one, every switch costs ``switch_action``.
    """
    N = num_labels
    if background is not None:
        cost = grammar_transitions(N, background, dc.switch_background, dc.switch_action)
    else:
        cost = np.full((N, N), float(dc.switch_action))
        np.fill_diagonal(cost, 0.0)
    durations = [seconds_to_frames(dc.min_action_seconds, fps)] * N
    if background is not None:
        durations[background] = seconds_to_frames(dc.min_background_seconds, fps)
    return lambda S: viterbi_min_duration(S, cost, durations)


@dataclass
class SegmentationResult:
    labels: np.ndarray            # (T,) indices into label_names
    label_names: List[str]
    fps: float

    def segments(self):
        """[(label, start_seconds, end_seconds)] for consecutive runs."""
        out, start = [], 0
        y = self.labels
        for t in range(1, len(y) + 1):
            if t == len(y) or y[t] != y[start]:
                out.append((self.label_names[y[start]], start / self.fps, t / self.fps))
                start = t
        return out


class OVTASv42Pipeline:
    """
    Parameters
    ----------
    encoder:
        Frozen VLM (text tower used here; frames arrive as embeddings).
    labels:
        Target action labels, e.g. ``["background", "take", "pour", ...]``.
    config:
        :class:`OVTASv42Config`.
    compound_mapping:
        Optional ``{fine label: target label}`` (e.g. "take cheese" ->
        "take"). If given, text and state cues are built on the fine labels
        and pooled into the targets; otherwise each label is its own group.
    """

    def __init__(self, encoder: BaseVLMEncoder, labels: Sequence[str],
                 config: Optional[OVTASv42Config] = None,
                 compound_mapping: Optional[Dict[str, str]] = None):
        self.encoder = encoder
        self.config = config or OVTASv42Config()
        targets = list(labels)
        mapping = compound_mapping or {lab: lab for lab in targets}
        missing = sorted(set(mapping.values()) - set(targets))
        if missing:
            raise ValueError(f"compound_mapping maps to labels not in `labels`: {missing}")
        self.grounding = CompoundGrounding.from_mapping(mapping, targets)
        bg = self.config.labels.background_label
        self.background: Optional[int] = targets.index(bg) if bg in targets else None

        lc = self.config.labels
        self.text = encode_label_ensemble(encoder, self.grounding.compound_labels,
                                          templates=list(lc.templates),
                                          background_templates=list(lc.background_prompts))
        sc = self.config.state_change
        self.directions = (state_directions(encoder, self.grounding.compound_labels, sc)
                           if sc.enabled and sc.weight else {})

    @property
    def label_names(self) -> List[str]:
        return list(self.grounding.target_names)

    # ------------------------------------------------------------------ scores
    def scores(self, frame_embeddings: np.ndarray, fps: float) -> np.ndarray:
        """Row-standardized ``(T, num_labels)`` scores fed to the decoder."""
        X = np.asarray(frame_embeddings, dtype=np.float64)
        sm = self.config.smoothing
        faes = FAESPlusPlusConfig(tau_self=sm.tau_self, fusion_weight=sm.fusion_weight,
                                  temporal_window=seconds_to_frames(sm.window_seconds, fps))
        S = compute_faes_pp(X, self.text, config=faes, already_normalized=True).similarity
        Z = column_normalize(S)
        sc = self.config.state_change
        if self.directions:
            Z = Z + sc.weight * state_change_cue(
                X, self.directions, seconds_to_frames(sc.window_seconds, fps), Z.shape[1])
        P = logsumexp_pool(Z, self.grounding.groups, self.config.labels.pool_temperature)
        P = (P - P.mean(axis=1, keepdims=True)) / (P.std(axis=1, keepdims=True) + 1e-8)
        if self.background is not None:
            P[:, self.background] += self.config.labels.background_bias
        return P

    # ----------------------------------------------------------------- decode
    def _decoder(self, fps: float):
        return make_decoder(self.config.decoder, len(self.grounding.target_names),
                            self.background, fps)

    def run(self, frame_embeddings: np.ndarray, fps: float,
            allowed: Optional[Sequence[int]] = None) -> SegmentationResult:
        """Segment one video. ``allowed`` restricts the output to these label
        indices (action-set setting: the actions present are known)."""
        X = np.asarray(frame_embeddings, dtype=np.float64)
        S = mask_disallowed(self.scores(X, fps), allowed)
        pc = self.config.prototypes
        labels = refine_with_prototypes(S, X, self._decoder(fps), pc.weight, pc.iterations,
                                        seconds_to_frames(pc.min_seconds, fps))
        return SegmentationResult(labels, self.label_names, fps)
