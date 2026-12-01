"""The standard-protocol evaluator must agree with a literal MS-TCN eval.py port."""

from __future__ import annotations

import numpy as np
import pytest

from ovtas.metrics import compute_all_metrics
from ovtas.metrics.standard_protocol import edit_score, evaluate_dataset, f_counts


def _reference_segments(frame_wise_labels, bg_class):
    # Verbatim logic of MS-TCN eval.get_labels_start_end_time.
    labels, starts, ends = [], [], []
    last_label = frame_wise_labels[0]
    if frame_wise_labels[0] not in bg_class:
        labels.append(frame_wise_labels[0])
        starts.append(0)
    for i in range(len(frame_wise_labels)):
        if frame_wise_labels[i] != last_label:
            if frame_wise_labels[i] not in bg_class:
                labels.append(frame_wise_labels[i])
                starts.append(i)
            if last_label not in bg_class:
                ends.append(i)
            last_label = frame_wise_labels[i]
    if last_label not in bg_class:
        ends.append(i)
    return labels, starts, ends


def _reference_f(recognized, ground_truth, overlap, bg_class):
    p_label, p_start, p_end = _reference_segments(recognized, bg_class)
    y_label, y_start, y_end = _reference_segments(ground_truth, bg_class)
    tp, fp = 0, 0
    hits = np.zeros(len(y_label))
    for j in range(len(p_label)):
        intersection = np.minimum(p_end[j], y_end) - np.maximum(p_start[j], y_start)
        union = np.maximum(p_end[j], y_end) - np.minimum(p_start[j], y_start)
        IoU = (1.0 * intersection / union) * ([p_label[j] == y_label[x] for x in range(len(y_label))])
        idx = np.array(IoU).argmax()
        if IoU[idx] >= overlap and not hits[idx]:
            tp += 1
            hits[idx] = 1
        else:
            fp += 1
    return float(tp), float(fp), float(len(y_label) - sum(hits))


def _random_video(rng, T=120, n=4):
    seq, label = [], "background"
    while len(seq) < T:
        label = rng.choice(["background", "a", "b", "c"][:n])
        seq += [label] * int(rng.integers(1, 20))
    return seq[:T]


@pytest.mark.unit
def test_f_counts_match_reference():
    rng = np.random.default_rng(0)
    for _ in range(200):
        p, g = _random_video(rng), _random_video(rng)
        if not any(x != "background" for x in g):
            continue
        for thr in (0.1, 0.25, 0.5):
            assert f_counts(p, g, thr) == _reference_f(p, g, thr, ["background"])


@pytest.mark.unit
def test_background_included_edit_matches_package_metric():
    rng = np.random.default_rng(1)
    ids = {"background": 0, "a": 1, "b": 2, "c": 3}
    for _ in range(50):
        p, g = _random_video(rng), _random_video(rng)
        ours = compute_all_metrics([ids[x] for x in p], [ids[x] for x in g]).edit
        assert edit_score(p, g, bg_class=()) == pytest.approx(ours)


@pytest.mark.unit
def test_background_segments_do_not_count_when_excluded():
    gt = ["a"] * 10 + ["background"] * 10 + ["b"] * 10
    pred = ["a"] * 20 + ["b"] * 10              # misses the background segment
    assert edit_score(pred, gt) == 100.0       # standard protocol: no penalty
    assert edit_score(pred, gt, bg_class=()) < 100.0


@pytest.mark.unit
def test_evaluate_dataset_micro_averages_f1():
    perfect = (["a"] * 10, ["a"] * 10)
    wrong = (["b"] * 10, ["a"] * 10)
    out = evaluate_dataset([perfect, wrong])
    # pooled: tp=1, fp=1, fn=1 -> F1 = 50 (per-video mean would also be 50 here)
    assert out["F1@10"] == pytest.approx(50.0)
    assert out["Acc"] == pytest.approx(50.0)
