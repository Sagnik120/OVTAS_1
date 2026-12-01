"""Unit tests for OVTAS v4.3 (label-free time scale, scale invariance)."""

from __future__ import annotations

import numpy as np
import pytest

from ovtas.encoders import MockEncoder
from ovtas.ovtas_v4_3 import OVTASv43Pipeline, autocorrelation_length


def _blocky_video(seed=0, blocks=12, length=20, dim=16):
    """Piecewise-constant 'video': each block is a noisy copy of a random direction."""
    rng = np.random.default_rng(seed)
    X = np.concatenate([rng.normal(size=dim) + 0.15 * rng.normal(size=(length, dim)) for _ in range(blocks)])
    return X / np.linalg.norm(X, axis=1, keepdims=True)


@pytest.mark.unit
def test_time_scale_doubles_when_video_is_slowed_down():
    X = _blocky_video()
    slow = np.repeat(X, 2, axis=0)            # every frame shown twice = actions twice as long
    t1, t2 = autocorrelation_length(X), autocorrelation_length(slow)
    assert 1.6 < t2 / t1 < 2.4


@pytest.mark.unit
def test_longer_actions_give_longer_time_scale():
    assert autocorrelation_length(_blocky_video(length=40)) > autocorrelation_length(_blocky_video(length=10))


@pytest.mark.unit
def test_segmentation_is_scale_invariant():
    labels = ["background", "take cup", "pour water", "stir spoon", "put cup"]
    pipe = OVTASv43Pipeline(MockEncoder(embed_dim=16), labels)
    X = _blocky_video(seed=3)
    fast = pipe.run(X, fps=15.0).labels
    slow = pipe.run(np.repeat(X, 3, axis=0), fps=15.0).labels
    # same label sequence (up to the stretching), measured on segment order
    seq = lambda y: [int(a) for i, a in enumerate(y) if i == 0 or y[i] != y[i - 1]]  # noqa: E731
    assert seq(fast) == seq(slow)


@pytest.mark.unit
@pytest.mark.parametrize("name", ["background", "SIL", "action_start", "Background"])
def test_no_action_label_is_found_without_dataset_knowledge(name):
    pipe = OVTASv43Pipeline(MockEncoder(embed_dim=8), [name, "take cup", "pour milk"])
    assert pipe.background == 0


@pytest.mark.unit
def test_works_without_any_no_action_label():
    pipe = OVTASv43Pipeline(MockEncoder(embed_dim=8), ["take cup", "pour milk", "stir milk"])
    assert pipe.background is None
    assert pipe.run(_blocky_video(dim=8), fps=30.0).labels.shape == (240,)
