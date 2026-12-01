"""
OVTAS v4 -- OVTAS++ with background-aware scoring and a
background-grammar, minimum-duration decoder.

Fixes OVTAS++'s two segment-level failures on GTEA: missed background
(16% recall, capping Edit at 33.7) and segment counts that a flat
switch penalty could only trade against accuracy. See
``results/gtea/04_ovtas_v4/analysis.md`` for the measurements.
"""

from ovtas.ovtas_v4.background import TABLE_BACKGROUND_PROMPTS, background_embedding, visual_change
from ovtas.ovtas_v4.config import BackgroundConfig, DurationDecoderConfig
from ovtas.ovtas_v4.duration_decoder import grammar_transitions, viterbi_min_duration
from ovtas.ovtas_v4.pipeline import OVTASv4Pipeline, OVTASv4Result

__all__ = [
    "TABLE_BACKGROUND_PROMPTS",
    "BackgroundConfig",
    "DurationDecoderConfig",
    "OVTASv4Pipeline",
    "OVTASv4Result",
    "background_embedding",
    "grammar_transitions",
    "viterbi_min_duration",
    "visual_change",
]
