"""
Generic loader for any TAS dataset in the standard MS-TCN layout
(``groundTruth/<video>.txt`` with one label per frame, ``mapping.txt``),
paired with per-frame features in the OVTAS authors' release layout
(``<model_dir>/**/<video>.npy``).

Nothing here is specific to one dataset. Feature files are matched to
label files by name: exactly when possible, otherwise by the closest name
that shares the same leading path parts (e.g. Breakfast's
``P03_cam01_P03_cereals`` label file and its ``P03/cam01/P03_cereal.npy``
features). Ambiguous or distant matches are rejected, never guessed.
"""

from __future__ import annotations

import difflib
import os
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

from ovtas.data.release_features import release_frame_features


def read_mapping(root: str) -> List[str]:
    with open(os.path.join(root, "mapping.txt")) as fh:
        return [line.split(maxsplit=1)[1].strip() for line in fh if line.strip()]


def read_ground_truth(root: str, video: str) -> List[str]:
    with open(os.path.join(root, "groundTruth", f"{video}.txt")) as fh:
        return [line.strip() for line in fh if line.strip()]


def list_videos(root: str) -> List[str]:
    return sorted(f[:-4] for f in os.listdir(os.path.join(root, "groundTruth")) if f.endswith(".txt"))


def index_feature_files(features_root: str) -> Dict[str, str]:
    """``{name key: path}`` where the key joins the relative path parts with '_'."""
    out = {}
    for dirpath, _, files in os.walk(features_root):
        rel = os.path.relpath(dirpath, features_root)
        parts = [] if rel == "." else rel.split(os.sep)
        for f in files:
            if f.endswith(".npy"):
                out["_".join(parts + [f[:-4]])] = os.path.join(dirpath, f)
                out.setdefault(f[:-4], os.path.join(dirpath, f))
    return out


def match_feature_file(video: str, index: Dict[str, str], min_ratio: float = 0.85) -> Optional[str]:
    """Exact key, else the unique closest key with the same prefix before the last '_'."""
    if video in index:
        return index[video]
    for key in (k for k in index if k.endswith("_" + video)):
        return index[key]
    prefix = video.rsplit("_", 1)[0]
    candidates = [k for k in index if k.rsplit("_", 1)[0] == prefix]
    scored = sorted(((difflib.SequenceMatcher(None, video, k).ratio(), k) for k in candidates), reverse=True)
    if not scored or scored[0][0] < min_ratio or (len(scored) > 1 and scored[1][0] == scored[0][0]):
        return None
    return index[scored[0][1]]


def iterate_dataset(label_root: str, features_root: str) -> Iterator[Tuple[str, np.ndarray, List[str]]]:
    """Yield ``(video, frame_features, ground_truth_labels)``; features are cut to the label length."""
    index = index_feature_files(features_root)
    for video in list_videos(label_root):
        path = match_feature_file(video, index)
        if path is None:
            raise FileNotFoundError(f"no feature file found for {video} under {features_root}")
        gt = read_ground_truth(label_root, video)
        yield video, release_frame_features(path, len(gt)), gt
