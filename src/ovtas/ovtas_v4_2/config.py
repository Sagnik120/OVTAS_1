"""
Configuration for OVTAS v4.2.

Every temporal setting is in **seconds** and converted to frames with the
video's actual frame rate, so the same config behaves the same on a
15 fps and a 30 fps video. Every piece of text (prompt templates,
background description, state descriptions) is configuration, so nothing
dataset-specific is baked into the code. The defaults here are neutral
(no egocentric or kitchen wording); dataset configs such as
``configs/gtea/verb11_ovtas_v4_2.yaml`` override them.

Numeric defaults are the values chosen by tuning on all 28 GTEA videos;
in strictly nested leave-one-subject-out CV the folds agreed on them
(state weight 0.25, state window 3.33 s, minimum action 0.67 s and
prototype weight 0.2 in 4/4 folds; background switch 0 in 3/4; action
switch split 2/2 between 8 and 20). They have not been validated on any
other dataset.

Kept free of heavy imports so :mod:`ovtas.config` can embed it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

#: Neutral prompt templates for an action phrase (``{}`` = "pouring water").
GENERIC_TEMPLATES: Tuple[str, ...] = (
    "a photo of a person {}.",
    "a video frame of someone {}.",
    "a person {}.",
    "{}.",
)

#: Neutral description of the background / no-action class.
GENERIC_BACKGROUND_PROMPTS: Tuple[str, ...] = (
    "a video frame where nothing is happening.",
    "a person not doing anything.",
    "an idle scene.",
)

#: Object-state descriptions used by the state-change cue. ``{}`` is the
#: object word: the generic word for that state (below) by default, or
#: the noun from the label when ``use_label_object`` is on.
DEFAULT_STATE_PROMPTS: Dict[str, Tuple[str, ...]] = {
    "held": ("a hand holding {}.", "{} held in a hand.", "a person holding {}."),
    "resting": ("{} on the table.", "{} lying on a surface.", "{} resting on a table."),
    "open": ("an open {}.", "a {} with the lid off.", "an opened {}."),
    "closed": ("a closed {}.", "a {} with the lid on.", "a sealed {}."),
}

#: Generic object phrase per state, used unless ``use_label_object`` is on
#: (held / resting templates take a full noun phrase, open / closed a bare noun).
DEFAULT_GENERIC_OBJECTS: Dict[str, str] = {
    "held": "an object", "resting": "an object", "open": "container", "closed": "container",
}

#: Verb -> (state before, state after). General English semantics of the
#: verbs, not dataset statistics; verbs not listed get no state cue.
DEFAULT_STATE_VERBS: Dict[str, Tuple[str, str]] = {
    "take": ("resting", "held"),
    "pick": ("resting", "held"),
    "grab": ("resting", "held"),
    "put": ("held", "resting"),
    "place": ("held", "resting"),
    "open": ("closed", "open"),
    "close": ("open", "closed"),
}


@dataclass(frozen=True)
class LabelSpaceConfig:
    """Prompts and the optional background class."""

    #: Name of the background / no-action label, or None if there is none
    #: (then the background grammar and background bias are not used).
    background_label: Optional[str] = "background"
    templates: Tuple[str, ...] = GENERIC_TEMPLATES
    background_prompts: Tuple[str, ...] = GENERIC_BACKGROUND_PROMPTS
    #: Log-sum-exp temperature when pooling compound labels into targets.
    pool_temperature: float = 0.01
    background_bias: float = 0.0


@dataclass(frozen=True)
class StateChangeConfig:
    """Multi-frame object-state-change cue (take vs put, open vs close)."""

    enabled: bool = True
    weight: float = 0.25
    #: Seconds compared before and after each frame.
    window_seconds: float = 3.33
    #: Use the label's noun ("take cheese" -> "a hand holding a cheese").
    #: Off by default: on GTEA the generic wording scored as well or better
    #: in nested CV (generic 48.27, label noun 47.24, wrong noun 47.39 Avg),
    #: so the cue needs no knowledge of the objects.
    use_label_object: bool = False
    generic_objects: Dict[str, str] = field(default_factory=lambda: dict(DEFAULT_GENERIC_OBJECTS))
    verbs: Dict[str, Tuple[str, str]] = field(default_factory=lambda: dict(DEFAULT_STATE_VERBS))
    states: Dict[str, Tuple[str, ...]] = field(default_factory=lambda: dict(DEFAULT_STATE_PROMPTS))


@dataclass(frozen=True)
class SmoothingConfig:
    """FAES++ temporal self-attention (from OVTAS++)."""

    tau_self: float = 0.05
    fusion_weight: float = 0.5
    window_seconds: float = 1.0


@dataclass(frozen=True)
class DecoderConfig:
    """Segment decoder; durations in seconds."""

    #: Switch costs. With a background label: background <-> action costs
    #: ``switch_background``, action -> action costs ``switch_action``.
    #: Without one, every switch costs ``switch_action``.
    switch_background: float = 0.0
    switch_action: float = 8.0
    min_background_seconds: float = 0.33
    min_action_seconds: float = 0.67


@dataclass(frozen=True)
class PrototypeRefinementConfig:
    """Per-video, label-free prototype refinement (from OVTAS v4.1)."""

    weight: float = 0.2
    iterations: int = 1
    min_seconds: float = 2.0


@dataclass(frozen=True)
class OVTASv42Config:
    labels: LabelSpaceConfig = field(default_factory=LabelSpaceConfig)
    state_change: StateChangeConfig = field(default_factory=StateChangeConfig)
    smoothing: SmoothingConfig = field(default_factory=SmoothingConfig)
    decoder: DecoderConfig = field(default_factory=DecoderConfig)
    prototypes: PrototypeRefinementConfig = field(default_factory=PrototypeRefinementConfig)


def seconds_to_frames(seconds: float, fps: float, minimum: int = 1) -> int:
    """Round a duration in seconds to a whole number of frames (>= ``minimum``)."""
    if fps <= 0:
        raise ValueError(f"fps must be positive; got {fps}")
    return max(minimum, int(round(seconds * fps)))


def as_list(x) -> List:
    return list(x) if x is not None else []
