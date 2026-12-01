"""Unit tests for OVTAS v4 (background scoring + min-duration decoder)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from ovtas.config import DataConfig, OVTASConfig, load_config
from ovtas.data.datasets import _GTEA_COMPOUND_TO_VERB, _GTEA_VERB11_NAMES
from ovtas.encoders import MockEncoder
from ovtas.ovtas_v4 import (
    OVTASv4Pipeline,
    grammar_transitions,
    viterbi_min_duration,
    visual_change,
)
from ovtas.runner import ArchitectureRunner
from ovtas.stage1_faes import CompoundGrounding


def _runs(path):
    runs, start = [], 0
    for t in range(1, len(path) + 1):
        if t == len(path) or path[t] != path[start]:
            runs.append((int(path[start]), t - start))
            start = t
    return runs


def _objective(E, cost, path):
    runs = _runs(path)
    return E[np.arange(len(path)), path].sum() - sum(
        cost[a, b] for (a, _), (b, _) in zip(runs[:-1], runs[1:])
    )


def _brute_force(E, cost, min_duration):
    T, N = E.shape
    best, best_score = None, -np.inf
    for path in itertools.product(range(N), repeat=T):
        path = np.array(path)
        if any(length < min_duration[l] for l, length in _runs(path)):
            continue
        score = _objective(E, cost, path)
        if score > best_score:
            best, best_score = path, score
    return best, best_score


@pytest.mark.unit
def test_min_duration_viterbi_matches_brute_force():
    rng = np.random.default_rng(0)
    checked = 0
    for _ in range(200):
        T, N = int(rng.integers(2, 8)), int(rng.integers(2, 4))
        E = rng.normal(size=(T, N))
        cost = rng.uniform(0, 2, size=(N, N))
        dur = rng.integers(1, 4, size=N)
        ref, ref_score = _brute_force(E, cost, dur)
        if ref is None:
            continue
        path = viterbi_min_duration(E, cost, dur)
        assert all(length >= dur[l] for l, length in _runs(path))
        assert _objective(E, cost, path) == pytest.approx(ref_score)
        checked += 1
    assert checked > 100


@pytest.mark.unit
def test_min_duration_suppresses_one_frame_stubs():
    # A single frame favouring label 1 inside a long run of label 0.
    E = np.zeros((30, 2))
    E[:, 0] = 1.0
    E[15, 1] = 5.0
    cost = np.zeros((2, 2))
    assert (viterbi_min_duration(E, cost, [1, 1]) == 1).sum() == 1
    assert (viterbi_min_duration(E, cost, [1, 5]) == 1).sum() == 0


@pytest.mark.unit
def test_grammar_transitions_shape_and_costs():
    cost = grammar_transitions(4, background=0, switch_background=0.5, switch_action=9.0)
    assert np.allclose(np.diag(cost), 0)
    assert cost[0, 2] == cost[2, 0] == 0.5
    assert cost[1, 2] == 9.0


@pytest.mark.unit
def test_visual_change_peaks_at_scene_cut():
    X = np.zeros((60, 4))
    X[:30, 0] = 1.0
    X[30:, 1] = 1.0
    change = visual_change(X, window=5)
    assert int(change.argmax()) == 30


@pytest.mark.unit
def test_pipeline_runs_with_mock_encoder():
    grounding = CompoundGrounding.from_mapping(_GTEA_COMPOUND_TO_VERB, _GTEA_VERB11_NAMES)
    pipe = OVTASv4Pipeline(grounding, MockEncoder(embed_dim=16))
    X = np.random.default_rng(0).normal(size=(80, 16))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    result = pipe.run(frame_embeddings=X)
    assert result.predicted_labels.shape == (80,)
    assert result.scores.shape == (80, 11)
    # every segment honours its minimum duration (except where the video ends)
    runs = _runs(result.predicted_labels)
    for label, length in runs:
        need = pipe.decoder_config.min_background if label == 0 else pipe.decoder_config.min_action
        assert length >= need


@pytest.mark.unit
def test_runner_and_shipped_config():
    cfg = load_config("configs/gtea/verb11_ovtas_v4.yaml")
    assert cfg.architecture == "ovtas_v4"
    assert cfg.duration_decoder.min_background == 5
    assert cfg.background.bias == 0.0
    assert len(cfg.background.prompts) == 4
    runner = ArchitectureRunner(
        OVTASConfig(architecture="ovtas_v4", data=DataConfig(name="gtea_verb11")),
        MockEncoder(embed_dim=16),
        [],
    )
    X = np.random.default_rng(1).normal(size=(50, 16))
    assert runner.predict(X / np.linalg.norm(X, axis=1, keepdims=True)).shape == (50,)
