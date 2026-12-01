"""Unit tests for OVTAS v4.1 (prototype refinement, semi-Markov decoder)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from ovtas.config import DataConfig, OVTASConfig, load_config
from ovtas.encoders import MockEncoder
from ovtas.ovtas_v4_1 import (
    class_prototypes,
    gamma_log_duration,
    refine_with_prototypes,
    semi_markov_viterbi,
)
from ovtas.runner import ArchitectureRunner


def _runs(p):
    out, s = [], 0
    for t in range(1, len(p) + 1):
        if t == len(p) or p[t] != p[s]:
            out.append((int(p[s]), s, t))
            s = t
    return out


def _objective(E, cost, logdur, bonus, path):
    total, runs = 0.0, _runs(path)
    for i, (label, s, e) in enumerate(runs):
        if e - s > logdur.shape[0]:
            return -np.inf
        total += E[s:e, label].sum() + logdur[e - s - 1, label] + bonus[s]
        if i:
            total -= cost[runs[i - 1][0], label]
    return total


@pytest.mark.unit
def test_semi_markov_viterbi_matches_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(150):
        T, N = int(rng.integers(1, 7)), int(rng.integers(2, 4))
        E = rng.normal(size=(T, N))
        cost = rng.uniform(0, 2, size=(N, N))
        logdur = rng.normal(size=(int(rng.integers(2, 6)), N))
        bonus = rng.normal(size=T)
        best = max(_objective(E, cost, logdur, bonus, np.array(p))
                   for p in itertools.product(range(N), repeat=T))
        path = semi_markov_viterbi(E, cost, logdur, bonus)
        assert _objective(E, cost, logdur, bonus, path) == pytest.approx(best)


@pytest.mark.unit
def test_gamma_log_duration_peaks_near_mode():
    ld = gamma_log_duration(200, mean=50.0, shape=6.0)
    assert ld.max() == 0.0
    # mode of Gamma(k, mean/k) is (k-1) * mean / k
    assert abs(int(ld.argmax()) + 1 - round(5 * 50 / 6)) <= 1


@pytest.mark.unit
def test_refinement_uses_only_the_video_itself():
    # weight 0 must reproduce the plain decode exactly
    rng = np.random.default_rng(0)
    S = rng.normal(size=(60, 3))
    X = rng.normal(size=(60, 8))
    decode = lambda A: A.argmax(1)  # noqa: E731
    assert (refine_with_prototypes(S, X, decode, 0.0) == decode(S)).all()
    # the function never sees labels: its output depends only on S, X and the decoder
    a = refine_with_prototypes(S, X, decode, 0.3, min_frames=5)
    b = refine_with_prototypes(S.copy(), X.copy(), decode, 0.3, min_frames=5)
    assert (a == b).all()


@pytest.mark.unit
def test_prototypes_pull_frames_towards_consistent_classes():
    # Two visually distinct halves; text scores are noisy and favour class 0 everywhere.
    X = np.zeros((40, 2))
    X[:20, 0] = 1.0
    X[20:, 1] = 1.0
    S = np.zeros((40, 2))
    S[:, 0] = 0.1
    S[25:, 1] = 1.0  # only part of the second half is recognised as class 1
    decode = lambda A: A.argmax(1)  # noqa: E731
    before = decode(S)
    after = refine_with_prototypes(S, X, decode, 0.6, min_frames=3)
    assert (after[20:] == 1).sum() > (before[20:] == 1).sum()


@pytest.mark.unit
def test_class_prototypes_skip_rare_classes():
    X = np.eye(3)[[0, 0, 0, 1]]
    protos, has = class_prototypes(X, np.array([0, 0, 0, 1]), 3, min_frames=2)
    assert has.tolist() == [True, False, False]
    assert np.allclose(protos[0], [1, 0, 0])


@pytest.mark.unit
def test_shipped_config_and_runner():
    cfg = load_config("configs/gtea/verb11_ovtas_v4_1.yaml")
    assert cfg.architecture == "ovtas_v4_1"
    assert cfg.prototypes.weight == 0.2 and cfg.prototypes.min_frames == 30
    assert cfg.semi_markov.enabled is False
    runner = ArchitectureRunner(
        OVTASConfig(architecture="ovtas_v4_1", data=DataConfig(name="gtea_verb11")),
        MockEncoder(embed_dim=16), [])
    X = np.random.default_rng(2).normal(size=(90, 16))
    assert runner.predict(X / np.linalg.norm(X, axis=1, keepdims=True)).shape == (90,)
