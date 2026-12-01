"""Stage 2 - Similarity-Matrix driven Temporal Segmentation (SMTS)."""

from ovtas.stage2_smts.asot_decoder import (
    ASOTConfig,
    SMTSOutput,
    decode_asot,
    frame_argmax_labels,
    shuffle_action_order,
    temporal_prior,
    visual_cost,
)
from ovtas.stage2_smts.sinkhorn import (
    SinkhornResult,
    log_sinkhorn,
    unbalanced_log_sinkhorn,
)
from ovtas.stage2_smts.tc_smts import (
    TCSMTSConfig,
    TCSMTSOutput,
    decode_tc_smts,
    viterbi_decode,
)

__all__ = [
    "ASOTConfig",
    "SMTSOutput",
    "decode_asot",
    "frame_argmax_labels",
    "shuffle_action_order",
    "temporal_prior",
    "visual_cost",
    "SinkhornResult",
    "log_sinkhorn",
    "unbalanced_log_sinkhorn",
    "TCSMTSConfig",
    "TCSMTSOutput",
    "decode_tc_smts",
    "viterbi_decode",
]
