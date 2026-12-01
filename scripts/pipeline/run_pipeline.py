#!/usr/bin/env python
"""
Run OVTAS / OVTAS+ / OVTAS++ and save per-frame predictions.

The architecture comes from the config's ``architecture`` key (see
``configs/gtea/verb11_*.yaml``).

Two modes:

1. **Fast mode** (recommended for iterating on Stage 2 hyperparameters):
   reuse embeddings already extracted by ``extract_embeddings.py`` and
   only re-run the similarity and decoding stages. The text tower is
   still loaded for OVTAS++, whose compound prompts are not cached.

       python scripts/pipeline/run_pipeline.py \\
           --config configs/gtea/verb11_ovtas_plus_plus.yaml \\
           --embeddings-dir outputs/gtea/embeddings_verb11 \\
           --out-dir outputs/gtea/predictions/ovtas_plus_plus

2. **Full mode**: run the encoder from scratch (slower, needed the
   first time or when nothing has been cached yet).

       python scripts/pipeline/run_pipeline.py \\
           --config configs/gtea/full74_siglip_base.yaml \\
           --out-dir outputs/predictions
"""

from __future__ import annotations

import argparse
import os

import numpy as np
from tqdm import tqdm

from ovtas.config import load_config
from ovtas.data import DATASETS, load_frames
from ovtas.encoders import ENCODERS
from ovtas.runner import ArchitectureRunner, build_encoder
from ovtas.utils import get_logger, set_global_seed

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to a YAML config file.")
    parser.add_argument(
        "--embeddings-dir",
        default=None,
        help="Directory of cached .npz embeddings from extract_embeddings.py. "
        "If omitted, the encoder is run from scratch on raw video frames.",
    )
    parser.add_argument(
        "--out-dir", required=True, help="Directory to write per-video prediction .npz files."
    )
    return parser.parse_args()


def _save(out_dir: str, video_id: str, runner: ArchitectureRunner, pred, gt) -> None:
    np.savez_compressed(
        os.path.join(out_dir, f"{video_id}.npz"),
        video_id=video_id,
        predicted_labels=pred,
        frame_labels=gt,
        label_names=np.array(runner.label_names, dtype=object),
    )


def _run_from_cache(embeddings_dir: str, out_dir: str, config) -> None:
    files = sorted(f for f in os.listdir(embeddings_dir) if f.endswith(".npz"))
    if not files:
        raise SystemExit(f"No cached embeddings in {embeddings_dir}")
    first = np.load(os.path.join(embeddings_dir, files[0]), allow_pickle=True)

    # Baseline / OVTAS+ reuse the cached text embeddings and need no
    # model; OVTAS++ encodes its compound prompts, so it loads one.
    if config.architecture == "ovtas":
        encoder = ENCODERS.build("mock")  # never called: text is cached
        action_embeddings = first["action_embeddings"]
    else:
        encoder = build_encoder(config)
        action_embeddings = None
    runner = ArchitectureRunner(
        config, encoder, list(first["label_names"]), action_embeddings=action_embeddings
    )

    for fname in tqdm(files, desc=f"Decoding ({config.architecture}) from cache"):
        data = np.load(os.path.join(embeddings_dir, fname), allow_pickle=True)
        pred = runner.predict(data["frame_embeddings"])
        _save(out_dir, fname[:-4], runner, pred, data["frame_labels"])


def _run_from_scratch(out_dir: str, config) -> None:
    dataset_kwargs = {"root": config.data.root} if config.data.root else {}
    dataset = DATASETS.build(config.data.name, **dataset_kwargs)
    encoder = build_encoder(config)
    runner = ArchitectureRunner(config, encoder, dataset.label_names())

    for video_id in tqdm(dataset.list_videos(), desc=f"Running {config.architecture}"):
        annotation = dataset.load_annotation(video_id)
        if hasattr(dataset, "get_frames"):
            # In-memory datasets (e.g. SyntheticTASDataset) have no
            # real file on disk to read frames from.
            frames = dataset.get_frames(video_id)
            frames = frames[:: config.data.frame_stride]
            if config.data.max_frames is not None:
                frames = frames[: config.data.max_frames]
        else:
            frames = load_frames(
                annotation.frames_dir_or_video_path,
                stride=config.data.frame_stride,
                max_frames=config.data.max_frames,
            )
        gt_labels = annotation.frame_labels[:: config.data.frame_stride][: len(frames)]
        pred = runner.predict(encoder.encode_images(list(frames)))
        _save(out_dir, video_id, runner, pred, gt_labels)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    set_global_seed(config.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    if args.embeddings_dir:
        logger.info("Running in fast mode from cached embeddings: %s", args.embeddings_dir)
        _run_from_cache(args.embeddings_dir, args.out_dir, config)
    else:
        logger.info("No --embeddings-dir given; running the encoder from scratch.")
        _run_from_scratch(args.out_dir, config)

    logger.info("Done. Predictions written to %s", args.out_dir)


if __name__ == "__main__":
    main()
