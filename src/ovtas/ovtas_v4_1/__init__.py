"""
OVTAS v4.1 -- OVTAS v4 plus label-free, per-video prototype refinement,
with an optional explicit-duration (semi-Markov) decoder.

See ``results/gtea/05_ovtas_v4_1/analysis.md``.
"""

from ovtas.ovtas_v4_1.config import PrototypeConfig, SemiMarkovConfig
from ovtas.ovtas_v4_1.pipeline import OVTASv41Pipeline
from ovtas.ovtas_v4_1.prototypes import class_prototypes, prototype_scores, refine_with_prototypes
from ovtas.ovtas_v4_1.semi_markov import gamma_log_duration, semi_markov_viterbi

__all__ = [
    "OVTASv41Pipeline",
    "PrototypeConfig",
    "SemiMarkovConfig",
    "class_prototypes",
    "gamma_log_duration",
    "prototype_scores",
    "refine_with_prototypes",
    "semi_markov_viterbi",
]
