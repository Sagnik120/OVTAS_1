"""
Safe loader for the OVTAS authors' released per-frame VLM features.

Release layout (``action_seg_vlm_feats.zip``)::

    <dataset>_vlm_feats/<N>_<model>/.../<video>.npy

Each ``.npy`` is a *pickled* object array holding a dict::

    {"feature_mat": float16 (num_frames, D),
     "successful_frame_indices": [...], "failed_frame_indices": [...]}

Unpickling downloaded files can execute arbitrary code, so this loader
never calls ``np.load(allow_pickle=True)``. It uses a restricted
unpickler that only resolves the three NumPy names needed to rebuild
arrays and raises on anything else.
"""

from __future__ import annotations

import os
import pickle
from typing import Dict, Optional

import numpy as np
from numpy.lib import format as npy_format

_ALLOWED = {
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
}


class _RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if (module, name) not in _ALLOWED:
            raise pickle.UnpicklingError(f"refusing to load {module}.{name} from a released feature file")
        return super().find_class(module, name)


def load_release_file(path: str) -> Dict[str, np.ndarray]:
    """Return the dict stored in one released ``.npy`` file, loaded safely."""
    with open(path, "rb") as fh:
        version = npy_format.read_magic(fh)
        reader = npy_format.read_array_header_1_0 if version == (1, 0) else npy_format.read_array_header_2_0
        shape, _, dtype = reader(fh)
        if dtype != np.dtype(object) or shape != ():
            # A plain numeric array: no pickle involved.
            fh.seek(0)
            return {"feature_mat": np.load(fh, allow_pickle=False)}
        obj = _RestrictedUnpickler(fh).load()
    if isinstance(obj, np.ndarray) and obj.dtype == object and obj.shape == ():
        obj = obj.item()
    if not isinstance(obj, dict) or "feature_mat" not in obj:
        raise ValueError(f"{path}: unexpected content {type(obj).__name__}")
    return obj


def release_frame_features(path: str, num_frames: Optional[int] = None) -> np.ndarray:
    """Per-frame features as float64, L2-normalised, aligned to ``num_frames``.

    Frames that failed to decode in the release are missing from
    ``feature_mat``; they are filled from the nearest successful frame so
    the result has one row per annotated frame.
    """
    d = load_release_file(path)
    feats = np.asarray(d["feature_mat"], dtype=np.float64)
    feats = feats.reshape(feats.shape[0], -1)
    ok = np.asarray(d.get("successful_frame_indices", np.arange(len(feats))), dtype=np.int64)
    total = int(num_frames) if num_frames is not None else int(ok.max()) + 1 if len(ok) else len(feats)
    if len(ok) == len(feats) and (len(ok) != total or not np.array_equal(ok, np.arange(total))):
        out = np.empty((total, feats.shape[1]))
        idx = np.searchsorted(ok, np.arange(total)).clip(0, len(ok) - 1)
        prev = (idx - 1).clip(0, len(ok) - 1)
        nearer_prev = np.abs(ok[prev] - np.arange(total)) < np.abs(ok[idx] - np.arange(total))
        out[:] = feats[np.where(nearer_prev, prev, idx)]
        feats = out
    elif num_frames is not None:
        feats = feats[:num_frames]
    norm = np.linalg.norm(feats, axis=1, keepdims=True)
    return feats / np.clip(norm, 1e-8, None)


def find_release_file(root: str, model_dir: str, video_id: str) -> str:
    """Locate ``<root>/<model_dir>/**/<video_id>.npy``."""
    base = os.path.join(root, model_dir)
    for dirpath, _, files in os.walk(base):
        if f"{video_id}.npy" in files:
            return os.path.join(dirpath, f"{video_id}.npy")
    raise FileNotFoundError(f"{video_id}.npy not found under {base}")
