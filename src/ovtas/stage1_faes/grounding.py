"""
Stage 1 (OVTAS++): CGE -- Compound-Grounded Encoding.

Fixes the architectural flaw that caps baseline OVTAS/OVTAS+ on GTEA:
the evaluation protocol is an 11-way *verb* classification, and the
pipeline collapsed the dataset's 74 compound ``(verb, noun)`` labels
down to 11 bare verbs **before** the text encoder ever saw them. The
VLM was then asked to ground phrases like "close", "fold" or "put",
which have no visual referent on their own -- the noun carries nearly
all of the appearance signal that a contrastive image-text model can
actually match against.

CGE keeps the label collapse but moves it *after* the similarity
computation:

    prompts   : 74 compound phrases x M templates -> ensembled A in R^{74 x D}
    similarity: S_compound = X A^T                 in R^{T x 74}
    pooling   : S_verb[:, v] = lse_t( S_compound[:, g_v] )   in R^{T x 11}

where ``g_v`` are the compound columns belonging to verb ``v`` and
``lse_t`` is a temperature-smoothed log-sum-exp (a soft max-pool;
``t -> 0`` recovers a hard max). Pooling in similarity space means each
verb is scored by its best-matching concrete instantiation ("pour
coffee", "pour water", ...) rather than by an abstract verb token.

Measured on GTEA with SigLIP-Large, per-frame argmax with no optimal
transport at all:

    bare verbs (old)                18.01%
    + prompt ensembling             19.70%
    + compound grounding, max-pool  29.52%
    + compound grounding, lse-pool  31.18%

against a majority-class floor of 25.56%. The old label space sat
*below* the floor; the pooled compound space clears it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from ovtas.stage1_faes.similarity import l2_normalize

#: Prompt templates ensembled per label. Averaging L2-normalized text
#: embeddings over several phrasings is the standard zero-shot CLIP
#: recipe; it denoises the single-prompt estimate of a class direction.
DEFAULT_TEMPLATES: List[str] = [
    "a photo of a person {}.",
    "a video frame of someone {}.",
    "a first-person view of {}.",
    "an egocentric photo of a hand {}.",
    "{}.",
]

#: Templates for the "no action" class. "background" is a dataset
#: bookkeeping token, not a visual concept, so it gets described
#: rather than named.
DEFAULT_BACKGROUND_TEMPLATES: List[str] = [
    "a photo of a kitchen counter with no action.",
    "a video frame with no hand activity.",
    "an egocentric view of an idle scene.",
    "nothing happening.",
    "background.",
]

#: Verb -> present participle, so prompts read as natural phrases
#: ("a photo of a person pouring coffee") rather than bare infinitives.
GERUNDS: Dict[str, str] = {
    "close": "closing",
    "fold": "folding",
    "open": "opening",
    "pour": "pouring",
    "put": "putting",
    "scoop": "scooping",
    "shake": "shaking",
    "spread": "spreading",
    "stir": "stirring",
    "take": "taking",
}

_BACKGROUND_TOKENS = {"background", "sil", "none", "__background__"}


def gerund(verb: str) -> str:
    """Present participle of ``verb``, with a regular-verb fallback."""
    v = verb.strip().lower()
    if v in GERUNDS:
        return GERUNDS[v]
    if v.endswith("ie"):
        return v[:-2] + "ying"                       # tie -> tying
    if v.endswith("e") and not v.endswith(("ee", "ye", "oe")):
        return v[:-1] + "ing"                        # slice -> slicing
    vowels = "aeiou"
    if (len(v) >= 3 and v[-1] not in vowels + "wxy" and v[-2] in vowels
            and v[-3] not in vowels and len(v) <= 4):
        return v + v[-1] + "ing"                     # cut -> cutting, stir -> stirring
    return v + "ing"


def compound_prompts(
    compound_label: str,
    templates: Optional[Sequence[str]] = None,
    background_templates: Optional[Sequence[str]] = None,
) -> List[str]:
    """Expand one ``"<verb> <noun>"`` label into its prompt ensemble."""
    templates = list(templates or DEFAULT_TEMPLATES)
    if compound_label.strip().lower() in _BACKGROUND_TOKENS:
        return list(background_templates or DEFAULT_BACKGROUND_TEMPLATES)
    verb, *rest = compound_label.replace("_", " ").split()
    phrase = f"{gerund(verb)} {' '.join(rest)}".strip()
    return [t.format(phrase) for t in templates]


def encode_label_ensemble(
    encoder,
    labels: Sequence[str],
    templates: Optional[Sequence[str]] = None,
    background_templates: Optional[Sequence[str]] = None,
) -> np.ndarray:
    """Encode each label as the mean of its prompt-ensemble embeddings.

    Returns an L2-normalized ``(len(labels), D)`` array, so the result
    is a drop-in replacement for ``encoder.encode_text(labels)``.
    """
    vectors = []
    for label in labels:
        prompts = compound_prompts(label, templates, background_templates)
        vectors.append(l2_normalize(np.asarray(encoder.encode_text(prompts)), axis=-1).mean(axis=0))
    return l2_normalize(np.stack(vectors), axis=-1)


def column_normalize(compound_similarity: np.ndarray) -> np.ndarray:
    """Standardize each compound column across time (z-score per column).

    Pooling raw cosines is dominated by whichever prompts happen to sit
    at a globally high similarity against *every* frame. That offset
    carries no per-frame information but decides the pool outright. On
    GTEA the effect was severe enough to erase the largest class:
    background is 22.1% of all frames but was recovered at 0.5% recall,
    while ``stir`` was over-predicted to 94% recall, and predictions
    collapsed to ~16 segments against 33 in ground truth. The metrics
    still improved, which is why this went unnoticed until the
    segmentation ribbons were inspected directly.

    Centering and scaling each column over the time axis measures every
    compound against its *own* distribution over the video instead of
    an arbitrary absolute offset. Measured effect, all else equal:

        background recall   0.5%  -> 18.5%
        segments per video    16   ->  34   (ground truth: 33)
        Avg                  24.4  -> 27.7

    This removes per-column *offset and scale* bias. It does **not**
    remove *group-size* bias: a soft max over ``take``'s 16 compounds is
    still stochastically larger than one over ``background``'s single
    compound even when every column is standard normal (measured: the
    20-member group wins 95% of the time, before and after). Correcting
    that requires normalizing the pooled columns as well -- see
    ``normalize_pooled`` on :meth:`CompoundGrounding.pool`, which is a
    genuine trade-off rather than a free win.
    """
    S = np.asarray(compound_similarity, dtype=np.float64)
    return (S - S.mean(axis=0, keepdims=True)) / (S.std(axis=0, keepdims=True) + 1e-8)


def logsumexp_pool(
    compound_similarity: np.ndarray,
    groups: Sequence[Sequence[int]],
    temperature: float = 0.01,
) -> np.ndarray:
    """Soft max-pool compound columns into their parent-label columns.

    ``temperature -> 0`` approaches a hard max over each group; larger
    values blend the group's members. Computed with the usual
    max-shift so large ``1/temperature`` factors stay finite.

    Callers should pass similarities that have already been
    standardized by :func:`column_normalize`; pooling raw cosines is
    biased by group size and per-prompt offset.
    """
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0; got {temperature}")
    S = np.asarray(compound_similarity, dtype=np.float64)
    pooled = np.empty((S.shape[0], len(groups)), dtype=np.float64)
    for target, columns in enumerate(groups):
        if len(columns) == 0:
            pooled[:, target] = -np.inf
            continue
        scaled = S[:, list(columns)] / temperature
        shift = scaled.max(axis=1, keepdims=True)
        pooled[:, target] = temperature * (
            shift[:, 0] + np.log(np.exp(scaled - shift).sum(axis=1))
        )
    return pooled


@dataclass
class CompoundGrounding:
    """The compound label space and its mapping onto the target labels.

    Attributes
    ----------
    compound_labels:
        The fine-grained ``"<verb> <noun>"`` phrases handed to the text
        encoder.
    target_names:
        The coarse labels actually scored by the metrics.
    groups:
        ``groups[v]`` lists the indices in ``compound_labels`` that
        collapse to target label ``v``.
    """

    compound_labels: List[str]
    target_names: List[str]
    groups: List[List[int]] = field(default_factory=list)

    @classmethod
    def from_mapping(
        cls, compound_to_target: Dict[str, str], target_names: Sequence[str]
    ) -> "CompoundGrounding":
        compounds = sorted(compound_to_target)
        index_of = {name: i for i, name in enumerate(target_names)}
        groups: List[List[int]] = [[] for _ in target_names]
        for column, compound in enumerate(compounds):
            groups[index_of[compound_to_target[compound]]].append(column)
        return cls(list(compounds), list(target_names), groups)

    def pool(
        self,
        compound_similarity: np.ndarray,
        temperature: float = 0.01,
        column_normalize_first: bool = True,
        normalize_pooled: bool = False,
    ) -> np.ndarray:
        """Collapse ``(T, n_compounds)`` similarities to ``(T, n_targets)``.

        ``column_normalize_first`` applies :func:`column_normalize`
        before pooling, removing per-prompt offset bias. Disable it only
        to reproduce the un-normalized behaviour for ablation.

        ``normalize_pooled`` additionally standardizes each *pooled*
        column over time, which is what actually cancels group-size
        bias. It is off by default because it is a trade, not a win --
        on GTEA it improves class balance but costs aggregate score:

                              macro-recall  background recall   Avg
            off (default)         39.1%           16.7%        32.1
            on                    45.5%           26.0%        26.0

        Turning it on effectively asserts that every target label is
        equally likely, which over-corrects on a dataset whose class
        durations span 1.3%-22.1%. Prefer it when per-class balance
        matters more than the headline averages.
        """
        S = column_normalize(compound_similarity) if column_normalize_first else compound_similarity
        pooled = logsumexp_pool(S, self.groups, temperature)
        if normalize_pooled:
            pooled = (pooled - pooled.mean(axis=0, keepdims=True)) / (
                pooled.std(axis=0, keepdims=True) + 1e-8
            )
        return pooled
