"""
Dataclass-based configuration for the OVTAS pipeline.

Using plain dataclasses (rather than a dict passed around everywhere)
gives IDE autocompletion, type checking, and a single place that
documents every knob. :func:`load_config` reads a YAML file (see
``configs/*.yaml``) into a :class:`OVTASConfig`; :func:`save_config`
writes one back out, useful for logging the exact config a run used.
"""

import dataclasses
import typing
from dataclasses import dataclass, field
from typing import Optional

import yaml

from ovtas.ovtas_v4.config import BackgroundConfig, DurationDecoderConfig
from ovtas.ovtas_v4_1.config import PrototypeConfig, SemiMarkovConfig
from ovtas.ovtas_v4_2.config import OVTASv42Config
from ovtas.stage1_faes.faes_plus import FAESPlusConfig
from ovtas.stage1_faes.faes_pp import FAESPlusPlusConfig
from ovtas.stage2_smts.asot_decoder import ASOTConfig
from ovtas.stage2_smts.tc_smts import TCSMTSConfig

#: Values accepted by :attr:`OVTASConfig.architecture`. ``"ovtas"`` covers
#: both the baseline and OVTAS+ (selected by ``faes_plus.enabled``).
ARCHITECTURES = ("ovtas", "ovtas_plus_plus", "ovtas_v4", "ovtas_v4_1", "ovtas_v4_2")


@dataclass
class EncoderConfig:
    """Which VLM backbone to use and how to run it."""

    #: One of the names registered in ``ovtas.encoders.ENCODERS``
    #: (e.g. "mock", "clip", "siglip").
    name: str = "mock"
    model_name: Optional[str] = None
    pretrained: Optional[str] = None
    device: Optional[str] = None
    batch_size: int = 32
    #: Extra dim only used by MockEncoder; ignored by real encoders.
    embed_dim: int = 32


@dataclass
class DataConfig:
    """Which dataset to use and how to sample frames from it."""

    #: One of the names registered in ``ovtas.data.DATASETS``
    #: (e.g. "synthetic", "gtea").
    name: str = "synthetic"
    root: Optional[str] = None
    #: Only every ``frame_stride``-th frame is encoded, trading
    #: temporal resolution for speed on constrained hardware.
    frame_stride: int = 1
    max_frames: Optional[int] = None
    #: Frame rate of the source videos (before ``frame_stride``). Needed by
    #: models whose durations are in seconds (OVTAS v4.2); None = unknown.
    fps: Optional[float] = None
    #: Prompt-builder key from ``ovtas.stage1_faes.PROMPT_BUILDERS``.
    prompt_dataset: str = "default"


@dataclass
class GroundingConfig:
    """OVTAS++ Stage 1 (CGE): how compound columns are pooled to targets."""

    #: Log-sum-exp pool temperature; -> 0 approaches a hard max.
    pool_temperature: float = 0.01


@dataclass
class OVTASConfig:
    """Top-level configuration bundling every stage's settings."""

    #: One of :data:`ARCHITECTURES`. ``"ovtas"`` reads ``faes_plus`` and
    #: ``asot``; ``"ovtas_plus_plus"`` reads ``grounding``, ``faes_pp``
    #: and ``tc_smts``; ``"ovtas_v4"`` reads ``grounding``, ``faes_pp``,
    #: ``background`` and ``duration_decoder``; ``"ovtas_v4_1"`` reads those
    #: plus ``prototypes`` and ``semi_markov``; ``"ovtas_v4_2"`` reads
    #: ``ovtas_v4_2`` and ``data.fps``.
    architecture: str = "ovtas"
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    data: DataConfig = field(default_factory=DataConfig)
    #: Stage 2 FAES+ attention refinement settings (OVTAS+).
    faes_plus: FAESPlusConfig = field(default_factory=lambda: FAESPlusConfig(enabled=False))
    #: Stage 3 SMTS Optimal Transport decoder settings.
    asot: ASOTConfig = field(default_factory=ASOTConfig)
    #: OVTAS++ Stage 1 / 2 / 3 settings (ignored when architecture="ovtas").
    grounding: GroundingConfig = field(default_factory=GroundingConfig)
    faes_pp: FAESPlusPlusConfig = field(default_factory=FAESPlusPlusConfig)
    tc_smts: TCSMTSConfig = field(default_factory=TCSMTSConfig)
    #: OVTAS v4 Stage 1b / Stage 3 settings (only read when architecture="ovtas_v4").
    background: BackgroundConfig = field(default_factory=BackgroundConfig)
    duration_decoder: DurationDecoderConfig = field(default_factory=DurationDecoderConfig)
    #: OVTAS v4.1 Stage 3b and optional decoder (only read when architecture="ovtas_v4_1").
    prototypes: PrototypeConfig = field(default_factory=PrototypeConfig)
    semi_markov: SemiMarkovConfig = field(default_factory=SemiMarkovConfig)
    #: OVTAS v4.2: general model, all durations in seconds.
    ovtas_v4_2: OVTASv42Config = field(default_factory=OVTASv42Config)
    #: Randomize the action-column order before decoding, per the
    #: paper's action-set (not action-*sequence*) supervision setting.
    shuffle_actions: bool = True
    seed: int = 0
    output_dir: str = "outputs"


def _dict_to_dataclass(cls, data: dict):
    """Recursively build a (possibly nested) dataclass from a dict,
    ignoring unknown keys so configs can be forward-compatible with
    older code and vice-versa.
    """
    if data is None:
        return cls()
    # get_type_hints resolves string annotations (modules using
    # ``from __future__ import annotations``) into real classes.
    hints = typing.get_type_hints(cls)
    field_types = {f.name: hints.get(f.name, f.type) for f in dataclasses.fields(cls)}
    kwargs = {}
    for key, value in data.items():
        if key not in field_types:
            continue
        field_type = field_types[key]
        if dataclasses.is_dataclass(field_type) and isinstance(value, dict):
            kwargs[key] = _dict_to_dataclass(field_type, value)
        else:
            kwargs[key] = value
    return cls(**kwargs)


def load_config(path: str) -> OVTASConfig:
    """Load an :class:`OVTASConfig` from a YAML file."""
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    config = _dict_to_dataclass(OVTASConfig, raw)
    if config.architecture not in ARCHITECTURES:
        raise ValueError(
            f"Unknown architecture {config.architecture!r} in {path}; "
            f"expected one of {ARCHITECTURES}."
        )
    return config


def save_config(config: OVTASConfig, path: str) -> None:
    """Write an :class:`OVTASConfig` back out to YAML."""
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(dataclasses.asdict(config), fh, sort_keys=False)
