"""Unit tests for ovtas.runner (config-driven architecture selection)."""

from __future__ import annotations

import numpy as np
import pytest

from ovtas.config import OVTASConfig, DataConfig, load_config
from ovtas.data.datasets import _GTEA_VERB11_NAMES
from ovtas.encoders import MockEncoder
from ovtas.runner import ArchitectureRunner
from ovtas.stage1_faes import FAESPlusConfig


def _frames(T: int = 40, D: int = 16) -> np.ndarray:
    X = np.random.default_rng(0).normal(size=(T, D))
    return X / np.linalg.norm(X, axis=1, keepdims=True)


@pytest.mark.unit
@pytest.mark.parametrize("faes_plus", [False, True])
def test_ovtas_runner_predicts_valid_labels(faes_plus):
    cfg = OVTASConfig(faes_plus=FAESPlusConfig(enabled=faes_plus))
    labels = ["background", "pour coffee", "stir"]
    runner = ArchitectureRunner(cfg, MockEncoder(embed_dim=16), labels)
    pred = runner.predict(_frames())
    assert pred.shape == (40,)
    assert pred.min() >= 0 and pred.max() < len(labels)


@pytest.mark.unit
def test_ovtas_plus_plus_runner_uses_compound_targets():
    cfg = OVTASConfig(architecture="ovtas_plus_plus", data=DataConfig(name="gtea_verb11"))
    runner = ArchitectureRunner(cfg, MockEncoder(embed_dim=16), [])
    assert runner.label_names == list(_GTEA_VERB11_NAMES)
    pred = runner.predict(_frames())
    assert pred.shape == (40,)
    assert pred.max() < len(_GTEA_VERB11_NAMES)


@pytest.mark.unit
def test_reset_makes_predictions_reproducible():
    runner = ArchitectureRunner(OVTASConfig(), MockEncoder(embed_dim=16), ["a", "b", "c", "d"])
    X = _frames()
    first = [runner.predict(X) for _ in range(3)]
    runner.reset(0)
    second = [runner.predict(X) for _ in range(3)]
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a, b)


@pytest.mark.unit
def test_ovtas_plus_plus_needs_a_compound_mapping():
    cfg = OVTASConfig(architecture="ovtas_plus_plus", data=DataConfig(name="synthetic"))
    with pytest.raises(KeyError):
        ArchitectureRunner(cfg, MockEncoder(embed_dim=16), [])


@pytest.mark.unit
def test_shipped_ovtas_plus_plus_config_loads():
    cfg = load_config("configs/gtea/verb11_ovtas_plus_plus.yaml")
    assert cfg.architecture == "ovtas_plus_plus"
    assert cfg.tc_smts.switch_penalty == 3.0
    assert cfg.tc_smts.use_transport is False
    assert cfg.faes_pp.temporal_window == 15
    assert cfg.grounding.pool_temperature == 0.01


@pytest.mark.unit
def test_unknown_architecture_is_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("architecture: ovtas_v9\n")
    with pytest.raises(ValueError):
        load_config(str(path))
