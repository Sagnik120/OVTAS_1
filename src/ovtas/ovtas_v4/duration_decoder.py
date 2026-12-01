"""
Stage 3 (OVTAS v4): background-grammar, minimum-duration Viterbi.

OVTAS++ decodes with a flat switch penalty, which can only trade
segment *count* against accuracy: its Edit peaks near 33 whatever the
penalty. GTEA videos follow a grammar the flat penalty cannot express:
actions are separated by background (82% of transitions touch it).
This decoder encodes that with two switch costs:

    background <-> action   switch_background   (cheap)
    action     ->  action   switch_action       (expensive)

On its own, that grammar is exploitable: the cheapest way to change
action becomes a 1-frame "background" stub (a->bg->a' costs less than
a->a'), which mimics the ground-truth alternation and inflates Edit
without detecting any real background (measured: Edit 53.6 with 1-frame
stubs everywhere, F1@50 falling). A minimum segment duration closes
that loophole: background has to be held for ``min_background`` frames,
so it is only placed where the frame scores support it.

Implemented as an expanded-state Viterbi: label ``l`` is a chain of
``min_duration[l]`` sub-states that must be walked in order, and only
the last one may self-loop or exit. Exact; O(T * sum(min_duration))
time per video.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

_NEG = -1e18


def grammar_transitions(
    num_labels: int, background: int, switch_background: float, switch_action: float
) -> np.ndarray:
    """``cost[i, j]`` of switching from label ``i`` to label ``j``."""
    cost = np.full((num_labels, num_labels), float(switch_action))
    cost[background, :] = switch_background
    cost[:, background] = switch_background
    np.fill_diagonal(cost, 0.0)
    return cost


def viterbi_min_duration(
    scores: np.ndarray, switch_cost: np.ndarray, min_duration: Sequence[int]
) -> np.ndarray:
    """Maximize ``sum_t scores[t, y_t] - sum switch_cost[y_prev, y_next]``
    over label paths in which every segment of label ``l`` lasts at
    least ``min_duration[l]`` frames.
    """
    E = np.asarray(scores, dtype=np.float64)
    T, N = E.shape
    dur = np.asarray(min_duration, dtype=np.int64)
    if dur.shape != (N,) or (dur < 1).any():
        raise ValueError("min_duration needs one value >= 1 per label")
    if T == 0:
        return np.empty(0, dtype=np.int64)

    D = int(dur.max())
    last = dur - 1                    # index of each label's exit sub-state
    labels = np.arange(N)
    valid = np.arange(D)[None, :] <= last[:, None]

    # score[l, k]: best path ending at t in sub-state k of label l.
    score = np.full((N, D), _NEG)
    score[:, 0] = E[0]
    entered_from = np.zeros((T, N), dtype=np.int64)   # previous label on entry
    stayed = np.zeros((T, N), dtype=bool)             # exit sub-state reached by self-loop

    blocked = np.eye(N, dtype=bool)
    for t in range(1, T):
        exit_score = score[labels, last]
        cand = exit_score[:, None] - switch_cost
        cand[blocked] = _NEG
        entered_from[t] = cand.argmax(axis=0)
        enter = cand.max(axis=0)

        new = np.full((N, D), _NEG)
        new[:, 1:] = score[:, :-1]                         # walk the chain
        advance = np.where(last > 0, new[labels, last], _NEG)
        stay = exit_score
        stayed[t] = stay >= np.where(last > 0, advance, enter)
        new[labels, last] = np.where(last > 0, np.maximum(stay, advance), new[labels, last])
        # Sub-state 0 is only reachable by entering (or by staying, when
        # it is also the exit sub-state, i.e. min_duration == 1).
        new[:, 0] = np.where(last == 0, np.maximum(stay, enter), enter)
        new[~valid] = _NEG
        score = new + E[t][:, None]
        score[~valid] = _NEG

    path = np.empty(T, dtype=np.int64)
    label = int(score[labels, last].argmax())
    sub = int(last[label])
    for t in range(T - 1, -1, -1):
        path[t] = label
        if t == 0:
            break
        if sub == last[label] and stayed[t, label]:
            continue                                     # self-loop
        if sub == 0:
            label = int(entered_from[t, label])
            sub = int(last[label])
        else:
            sub -= 1
    return path
