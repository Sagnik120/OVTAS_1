"""
OVTAS v4.3 -- scale-invariant OVTAS: one configuration for any dataset.

Every window, minimum duration and switch cost is a multiple of the video's
own time scale (autocorrelation length of its frame embeddings), estimated
without labels. Recognition stages are those of OVTAS v4.2.
"""

from ovtas.ovtas_v4_3.config import DEFAULT_NO_ACTION_LABELS, OVTASv43Config, RelativeTimingConfig
from ovtas.ovtas_v4_3.pipeline import OVTASv43Pipeline
from ovtas.ovtas_v4_3.timescale import autocorrelation_length

__all__ = ["DEFAULT_NO_ACTION_LABELS", "OVTASv43Config", "OVTASv43Pipeline",
           "RelativeTimingConfig", "autocorrelation_length"]
