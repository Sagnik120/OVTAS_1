import numpy as np
import pytest

from ovtas.ovtas_v4_3.ordered import ordered_decode


def test_recovers_clean_alignment():
    gt = np.array([2] * 10 + [0] * 5 + [1] * 8)
    S = np.eye(3)[gt] + 0.1 * np.random.default_rng(0).standard_normal((len(gt), 3))
    assert np.array_equal(ordered_decode(S, [2, 0, 1], min_len=2), gt)


def test_respects_order_and_min_length():
    S = np.zeros((20, 2)); S[:, 1] = 1.0           # label 1 everywhere
    lab = ordered_decode(S, [0, 1], min_len=4)
    assert lab[0] == 0 and lab[-1] == 1 and (lab == 0).sum() == 4
    assert np.all(np.diff(lab) >= 0)


def test_repeated_label_and_short_video():
    lab = ordered_decode(np.zeros((3, 2)), [0, 1, 0], min_len=10)
    assert list(lab) == [0, 1, 0]
    with pytest.raises(ValueError):
        ordered_decode(np.zeros((2, 2)), [0, 1, 0])
