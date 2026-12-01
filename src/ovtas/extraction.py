"""
Frame / text embedding extraction, shared by the extraction scripts.

Embeddings are the only expensive step (a VLM forward pass per frame);
everything downstream re-uses the cached ``.npz`` files. Extraction is
resumable: a video whose output file already exists is skipped, and
files are written to a temporary name and renamed into place, so an
interrupted run never leaves a truncated file that would later be
mistaken for a finished one.
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
from tqdm import tqdm

from ovtas.config import OVTASConfig
from ovtas.data import DATASETS, load_frames
from ovtas.encoders import BaseVLMEncoder
from ovtas.runner import build_encoder
from ovtas.stage1_faes import build_prompts
from ovtas.utils import get_logger

logger = get_logger(__name__)


def extract_embeddings(
    config: OVTASConfig,
    out_dir: str,
    encoder: Optional[BaseVLMEncoder] = None,
    desc: str = "Extracting frame embeddings",
) -> dict:
    """Encode every video of ``config.data`` and cache one ``.npz`` per video.

    Each file holds ``frame_embeddings``, ``action_embeddings``,
    ``label_names``, ``frame_labels`` (strided like the frames) and
    ``frame_stride``. Returns ``{"written": n, "skipped": n}``.
    """
    os.makedirs(out_dir, exist_ok=True)
    encoder = encoder or build_encoder(config)

    dataset_kwargs = {"root": config.data.root} if config.data.root else {}
    dataset = DATASETS.build(config.data.name, **dataset_kwargs)
    video_ids = dataset.list_videos()
    label_names = dataset.label_names()
    action_embeddings = encoder.encode_text(build_prompts(label_names, dataset=config.data.prompt_dataset))

    written = skipped = 0
    for video_id in tqdm(video_ids, desc=desc):
        out_path = os.path.join(out_dir, f"{video_id}.npz")
        if os.path.exists(out_path):
            skipped += 1
            continue

        annotation = dataset.load_annotation(video_id)
        if hasattr(dataset, "get_frames"):
            frames = dataset.get_frames(video_id)[:: config.data.frame_stride]
            if config.data.max_frames is not None:
                frames = frames[: config.data.max_frames]
        else:
            frames = load_frames(
                annotation.frames_dir_or_video_path,
                stride=config.data.frame_stride,
                max_frames=config.data.max_frames,
            )
        frame_embeddings = encoder.encode_images(frames)

        # Ground truth is per raw frame; subsample it exactly like the
        # frames so labels[i] lines up with frame_embeddings[i].
        labels = annotation.frame_labels[:: config.data.frame_stride]
        if config.data.max_frames is not None:
            labels = labels[: config.data.max_frames]
        if len(labels) != len(frame_embeddings):
            logger.warning("%s: %d frames vs %d labels; truncating to the shorter.",
                           video_id, len(frame_embeddings), len(labels))
            n = min(len(labels), len(frame_embeddings))
            labels, frame_embeddings = labels[:n], frame_embeddings[:n]

        tmp_path = os.path.join(out_dir, f".{video_id}.partial.npz")
        np.savez_compressed(
            tmp_path,
            frame_embeddings=frame_embeddings,
            action_embeddings=action_embeddings,
            label_names=np.array(label_names, dtype=object),
            frame_labels=labels,
            frame_stride=config.data.frame_stride,
        )
        os.replace(tmp_path, out_path)
        written += 1

    return {"written": written, "skipped": skipped}
