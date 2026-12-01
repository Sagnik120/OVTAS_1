"""
Coherence-weighted transductive prototypes (OVTAS v4.7).

Training-free test-time adaptation over a set of *unlabelled* videos (in the
spirit of TDA, Karmanov et al., CVPR 2024, and transductive zero-shot
learning). No label is ever read.

1. Evidence per video: for every label the model may use (including the
   no-action label), the frames whose text score for that label is highest
   (``confident_share`` of the label's average share T/K), centred on the video's mean frame to remove the
   shared scene.
2. Prototype per label: the mean of that evidence over all *other* videos
   (leave-one-video-out), so a video never adapts to itself.
3. Reliability per label: the coherence of that evidence, i.e. how much the
   confident frames from different videos point the same way (norm of their
   mean / average norm of a centred frame; 1 = identical, ~0 = random). A
   label whose confident frames are scattered gets almost no weight.
4. Scores: text scores + coherence x (row-standardised similarity of the
   video's centred frames to the prototypes); decoded by the unchanged
   v4.6 decoder.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np


def _zcol(A: np.ndarray) -> np.ndarray:
    return (A - A.mean(0)) / (A.std(0) + 1e-8)


def _zrow(A: np.ndarray) -> np.ndarray:
    return (A - A.mean(1, keepdims=True)) / (A.std(1, keepdims=True) + 1e-8)


@dataclass
class VideoEvidence:
    sums: np.ndarray        # (num_labels, D) sum of centred confident frames
    counts: np.ndarray      # (num_labels,)
    frame_norm: float       # mean norm of a centred frame of this video


def collect_evidence(frame_embeddings: np.ndarray, scores: np.ndarray, usable: Sequence[int],
                     confident_share: float = 0.2) -> VideoEvidence:
    """Centred, text-confident frames of every usable label (no labels read)."""
    X = np.asarray(frame_embeddings, dtype=np.float64)
    Xc = X - X.mean(0)
    usable = list(usable)
    n = max(1, int(confident_share * len(X) / max(len(usable), 1)))
    sums = np.zeros((scores.shape[1], X.shape[1]))
    counts = np.zeros(scores.shape[1])
    for j in usable:
        keep = np.argsort(-scores[:, j])[:n]
        sums[j] = Xc[keep].sum(0)
        counts[j] = len(keep)
    return VideoEvidence(sums, counts, float(np.linalg.norm(Xc, axis=1).mean()))


class TransductivePrototypes:
    """Dataset-level prototypes from the evidence of many unlabelled videos."""

    def __init__(self, evidence: Sequence[VideoEvidence]):
        self.evidence: List[VideoEvidence] = list(evidence)
        self.total_sums = sum(e.sums for e in self.evidence)
        self.total_counts = sum(e.counts for e in self.evidence)
        self.frame_norm = float(np.mean([e.frame_norm for e in self.evidence]))

    def adapt(self, frame_embeddings: np.ndarray, scores: np.ndarray,
              exclude: Optional[int] = None) -> np.ndarray:
        """Adapted scores for one video; ``exclude`` = its index (leave-one-out)."""
        sums, counts = self.total_sums, self.total_counts
        if exclude is not None:
            sums = sums - self.evidence[exclude].sums
            counts = counts - self.evidence[exclude].counts
        have = counts > 0
        if not np.any(have):
            return scores
        mean = sums[have] / counts[have, None]
        coherence = np.zeros(len(counts))
        coherence[have] = np.clip(np.linalg.norm(mean, axis=1) / max(self.frame_norm, 1e-12), 0.0, 1.0)
        proto = mean / np.maximum(np.linalg.norm(mean, axis=1, keepdims=True), 1e-12)
        X = np.asarray(frame_embeddings, dtype=np.float64)
        V = np.zeros_like(scores)
        V[:, have] = _zcol((X - X.mean(0)) @ proto.T)
        return scores + coherence[None, :] * _zrow(V)
