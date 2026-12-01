"""
Multi-frame object-state-change cue (OVTAS v4.2).

A single frame cannot tell "take cheese" from "put cheese": both show a
hand next to cheese. What differs is the *direction* of change: take
moves the object from resting to held, put the reverse; open and close
likewise flip a container's state. Following the object-state view of
manipulation actions (Alayrac et al., ICCV 2017; Soucek et al., "Look for
the Change", CVPR 2022), each frame is scored against the two state
descriptions of a verb, and the cue is the change of that score across
time:

    d_c(t)      = <x_t, e_after(c)> - <x_t, e_before(c)>
    change_c(t) = mean d_c over (t, t+w]  -  mean d_c over [t-w, t)

The cue is z-scored per video and added (with a weight) to compound c's
column-normalized similarity before pooling. It uses only frames and
text built from the label names: no ground truth, no other videos.

Measured on GTEA ground-truth segments (diagnostic, SigLIP-Large): the
sign of the change separates take from put with AUC 0.78 and open from
close with AUC 0.97. Control experiments (nested CV): reversing the
state direction collapses the score (Avg 25.7), while replacing the
object's name with a wrong or generic one does not hurt (47.4 / 48.3
vs 47.2), so the cue is about the direction of change, not the object.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from ovtas.ovtas_v4_2.config import StateChangeConfig
from ovtas.stage1_faes.similarity import l2_normalize


def _ensemble(encoder, prompts: Sequence[str]) -> np.ndarray:
    emb = l2_normalize(np.asarray(encoder.encode_text(list(prompts))), axis=-1)
    return l2_normalize(emb.mean(axis=0), axis=-1)


def label_verb_object(label: str) -> Tuple[str, Optional[str]]:
    """``"take cheese bread"`` -> ``("take", "cheese")``; ``"take"`` -> ``("take", None)``."""
    words = label.replace("_", " ").split()
    if not words:
        return "", None
    return words[0].lower(), (words[1] if len(words) > 1 else None)


def state_directions(encoder, labels: Sequence[str], config: StateChangeConfig
                     ) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """``{label index: (before-state embedding, after-state embedding)}`` for
    every label whose verb has a state transition in ``config.verbs``."""
    out = {}
    cache: Dict[Tuple[str, str], np.ndarray] = {}

    def state(name: str, obj: Optional[str]) -> np.ndarray:
        word = obj if (config.use_label_object and obj) else config.generic_objects[name]
        if (name, word) not in cache:
            cache[(name, word)] = _ensemble(encoder, [t.format(word) for t in config.states[name]])
        return cache[(name, word)]

    for i, label in enumerate(labels):
        verb, obj = label_verb_object(label)
        if verb in config.verbs:
            before, after = config.verbs[verb]
            out[i] = (state(before, obj), state(after, obj))
    return out


def windowed_change(signal: np.ndarray, window: int) -> np.ndarray:
    """Mean over the ``window`` frames after t minus the ``window`` frames before t."""
    d = np.asarray(signal, dtype=np.float64)
    T = len(d)
    csum = np.concatenate([[0.0], np.cumsum(d)])
    t = np.arange(T)
    hi = np.minimum(T, t + window)
    lo = np.maximum(0, t - window)
    after = (csum[hi] - csum[t]) / np.maximum(1, hi - t)
    before = (csum[t] - csum[lo]) / np.maximum(1, t - lo)
    return after - before


def state_change_cue(frame_embeddings: np.ndarray, directions, window: int,
                     num_labels: int) -> np.ndarray:
    """``(T, num_labels)`` z-scored cue; zero for labels without a state verb."""
    X = np.asarray(frame_embeddings, dtype=np.float64)
    cue = np.zeros((len(X), num_labels))
    for i, (before, after) in directions.items():
        c = windowed_change(X @ after - X @ before, window)
        cue[:, i] = (c - c.mean()) / (c.std() + 1e-8)
    return cue
