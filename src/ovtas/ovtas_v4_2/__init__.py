"""
OVTAS v4.2 -- OVTAS v4.1 plus a multi-frame object-state-change cue,
rebuilt to run on any video and any label list (seconds-based timing,
optional background class, optional compound labels, all text in config).

See ``results/gtea/06_ovtas_v4_2/analysis.md``.
"""

from ovtas.ovtas_v4_2.config import (
    DecoderConfig,
    LabelSpaceConfig,
    OVTASv42Config,
    PrototypeRefinementConfig,
    SmoothingConfig,
    StateChangeConfig,
    seconds_to_frames,
)
from ovtas.ovtas_v4_2.pipeline import OVTASv42Pipeline, SegmentationResult
from ovtas.ovtas_v4_2.state_change import (
    label_verb_object,
    state_change_cue,
    state_directions,
    windowed_change,
)

__all__ = [
    "DecoderConfig",
    "LabelSpaceConfig",
    "OVTASv42Config",
    "OVTASv42Pipeline",
    "PrototypeRefinementConfig",
    "SegmentationResult",
    "SmoothingConfig",
    "StateChangeConfig",
    "label_verb_object",
    "seconds_to_frames",
    "state_change_cue",
    "state_directions",
    "windowed_change",
]
