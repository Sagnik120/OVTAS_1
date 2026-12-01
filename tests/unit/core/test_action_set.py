"""The action-set setting (paper protocol) must never predict labels outside `allowed`."""

from __future__ import annotations

import numpy as np
import pytest

from ovtas.config import DataConfig, OVTASConfig
from ovtas.data.datasets import _GTEA_VERB11_NAMES
from ovtas.encoders import MockEncoder
from ovtas.runner import ArchitectureRunner
from ovtas.stage1_faes import FAESPlusConfig


def _frames(T=120, D=16, seed=0):
    X = np.random.default_rng(seed).normal(size=(T, D))
    return X / np.linalg.norm(X, axis=1, keepdims=True)


CONFIGS = {
    "ovtas": OVTASConfig(data=DataConfig(name="gtea_verb11")),
    "ovtas_plus": OVTASConfig(data=DataConfig(name="gtea_verb11"), faes_plus=FAESPlusConfig(enabled=True)),
    "ovtas_plus_plus": OVTASConfig(architecture="ovtas_plus_plus", data=DataConfig(name="gtea_verb11")),
    "ovtas_v4": OVTASConfig(architecture="ovtas_v4", data=DataConfig(name="gtea_verb11")),
    "ovtas_v4_1": OVTASConfig(architecture="ovtas_v4_1", data=DataConfig(name="gtea_verb11")),
    "ovtas_v4_2": OVTASConfig(architecture="ovtas_v4_2", data=DataConfig(name="gtea_verb11", fps=15.0)),
}


@pytest.mark.unit
@pytest.mark.parametrize("name", list(CONFIGS))
def test_predictions_stay_inside_allowed_set(name):
    runner = ArchitectureRunner(CONFIGS[name], MockEncoder(embed_dim=16), list(_GTEA_VERB11_NAMES))
    allowed = [0, 3, 4, 10]
    pred = runner.predict(_frames(), allowed=allowed)
    assert set(np.unique(pred)) <= set(allowed)


@pytest.mark.unit
def test_no_allowed_set_means_unchanged_output():
    a = ArchitectureRunner(CONFIGS["ovtas_v4_2"], MockEncoder(embed_dim=16), list(_GTEA_VERB11_NAMES))
    X = _frames()
    np.testing.assert_array_equal(a.predict(X), a.predict(X, allowed=None))
