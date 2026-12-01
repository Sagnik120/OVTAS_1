"""Unit tests for OVTAS v4.2 (state-change cue, seconds-based timing, any label list)."""

from __future__ import annotations

import numpy as np
import pytest

from ovtas.config import load_config
from ovtas.encoders import MockEncoder
from ovtas.ovtas_v4_2 import (
    OVTASv42Config,
    OVTASv42Pipeline,
    StateChangeConfig,
    label_verb_object,
    seconds_to_frames,
    state_change_cue,
    state_directions,
    windowed_change,
)
from ovtas.ovtas_v4_2.config import DecoderConfig, LabelSpaceConfig


def _unit(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True)


@pytest.mark.unit
def test_seconds_to_frames_scales_with_fps():
    assert seconds_to_frames(0.67, 15) == 10
    assert seconds_to_frames(0.67, 30) == 20
    assert seconds_to_frames(0.01, 30) == 1          # never below the minimum
    with pytest.raises(ValueError):
        seconds_to_frames(1.0, 0)


@pytest.mark.unit
def test_windowed_change_detects_a_rising_step():
    signal = np.r_[np.zeros(20), np.ones(20)]
    change = windowed_change(signal, 5)
    assert int(change.argmax()) == 20
    assert change[20] == pytest.approx(1.0)
    assert abs(change[5]) < 1e-12 and abs(change[35]) < 1e-12


@pytest.mark.unit
def test_label_verb_object():
    assert label_verb_object("take cheese bread") == ("take", "cheese")
    assert label_verb_object("pour_water") == ("pour", "water")
    assert label_verb_object("stir") == ("stir", None)


@pytest.mark.unit
def test_reversed_verbs_get_opposite_cues():
    enc = MockEncoder(embed_dim=16)
    dirs = state_directions(enc, ["take", "put", "stir"], StateChangeConfig())
    assert set(dirs) == {0, 1}                       # stir has no state transition
    X = _unit(np.random.default_rng(0).normal(size=(50, 16)))
    cue = state_change_cue(X, dirs, window=5, num_labels=3)
    np.testing.assert_allclose(cue[:, 0], -cue[:, 1], atol=1e-9)
    assert np.all(cue[:, 2] == 0)


@pytest.mark.unit
def test_label_object_option_changes_prompts():
    enc = MockEncoder(embed_dim=16)
    generic = state_directions(enc, ["take cheese"], StateChangeConfig(use_label_object=False))
    named = state_directions(enc, ["take cheese"], StateChangeConfig(use_label_object=True))
    assert not np.allclose(generic[0][0], named[0][0])


@pytest.mark.unit
@pytest.mark.parametrize("background", ["background", None])
def test_pipeline_runs_on_any_label_list(background):
    labels = ["background", "take cup", "pour water", "stir", "put cup"] if background \
        else ["take cup", "pour water", "stir", "put cup"]
    cfg = OVTASv42Config(labels=LabelSpaceConfig(background_label=background))
    pipe = OVTASv42Pipeline(MockEncoder(embed_dim=16), labels, cfg)
    assert pipe.background == (0 if background else None)
    X = _unit(np.random.default_rng(1).normal(size=(120, 16)))
    result = pipe.run(X, fps=30.0)
    assert result.labels.shape == (120,)
    segs = result.segments()
    assert segs[0][1] == 0.0 and segs[-1][2] == pytest.approx(120 / 30.0)
    # minimum action length (0.67 s at 30 fps = 20 frames) is respected
    for label, s, e in segs:
        if label != "background":
            assert round((e - s) * 30) >= 20


@pytest.mark.unit
def test_compound_mapping_must_target_known_labels():
    with pytest.raises(ValueError):
        OVTASv42Pipeline(MockEncoder(embed_dim=8), ["take"], compound_mapping={"take cup": "grab"})


@pytest.mark.unit
def test_decoder_durations_follow_fps():
    from ovtas.ovtas_v4_2.pipeline import make_decoder
    S = np.zeros((60, 2))
    S[:, 0] = 1.0
    S[28:33, 1] = 1.5            # a weak 5-frame burst of label 1
    dc = DecoderConfig(switch_action=0.0, min_action_seconds=0.2)
    assert (make_decoder(dc, 2, None, fps=15)(S) == 1).any()      # 0.2 s = 3 frames: kept
    assert not (make_decoder(dc, 2, None, fps=60)(S) == 1).any()  # 0.2 s = 12 frames: too short


@pytest.mark.unit
def test_shipped_configs_load():
    gtea = load_config("configs/gtea/verb11_ovtas_v4_2.yaml")
    assert gtea.architecture == "ovtas_v4_2" and gtea.data.fps == 15 and gtea.data.max_frames is None
    bg = " ".join(gtea.ovtas_v4_2.labels.background_prompts).lower()
    assert "table" not in bg and "kitchen" not in bg      # background uses no dataset knowledge
    generic = load_config("configs/generic/ovtas_v4_2.yaml")
    assert generic.ovtas_v4_2.labels.background_label is None
    joined = " ".join(generic.ovtas_v4_2.labels.templates).lower()
    assert "egocentric" not in joined and "kitchen" not in joined
