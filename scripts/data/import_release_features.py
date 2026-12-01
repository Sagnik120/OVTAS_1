#!/usr/bin/env python
"""
Import the OVTAS authors' released GTEA frame features for all encoders.

For each encoder in ``configs/gtea/release_encoders.yaml``:

1. Loads every video's released features with the restricted (safe)
   loader in ``ovtas.data.release_features``.
2. Checks the frame count matches the ground truth.
3. Verifies the features belong to the model we will use for text: it
   re-encodes ``--verify-frames`` frames of one video with our copy of the
   model and reports the cosine similarity to the released features
   (expected > 0.95; same model, slightly different decoding/resizing).
4. Writes ``outputs/gtea/release_embeddings/<tag>/<video>.npz`` in the same
   format as ``extract_embeddings.py`` (frame_embeddings, frame_labels,
   label_names, frame_stride).

Model weights are downloaded on first use unless --offline is given.

Usage:
    python scripts/data/import_release_features.py               # all 14
    python scripts/data/import_release_features.py --only clip_l14 pecore_b16
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import sys
import time

import numpy as np
import yaml


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", default="configs/gtea/release_encoders.yaml")
    ap.add_argument("--only", nargs="+", metavar="TAG")
    ap.add_argument("--out-root", default="outputs/gtea/release_embeddings")
    ap.add_argument("--verify-video", default="S1_Cheese_C1")
    ap.add_argument("--verify-frames", type=int, default=16)
    ap.add_argument("--offline", action="store_true", help="do not download model weights")
    args = ap.parse_args()
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
    from ovtas.config import EncoderConfig, load_config
    from ovtas.data import DATASETS, load_frames
    from ovtas.data.release_features import find_release_file, release_frame_features
    from ovtas.runner import build_encoder

    spec = yaml.safe_load(open(args.spec))
    base = load_config(spec["base_config"])
    dataset = DATASETS.build(base.data.name, root=base.data.root)
    videos = dataset.list_videos()
    names = dataset.label_names()
    annotations = {v: dataset.load_annotation(v) for v in videos}

    verify_frames = None
    if args.verify_frames:
        all_frames = load_frames(annotations[args.verify_video].frames_dir_or_video_path)
        step = max(1, len(all_frames) // args.verify_frames)
        verify_idx = list(range(0, len(all_frames), step))[: args.verify_frames]
        verify_frames = [all_frames[i] for i in verify_idx]

    summary = []
    for e in spec["encoders"]:
        if args.only and e["tag"] not in args.only:
            continue
        tag, out_dir = e["tag"], os.path.join(args.out_root, e["tag"])
        os.makedirs(out_dir, exist_ok=True)
        start = time.time()
        try:
            for v in videos:
                labels = annotations[v].frame_labels
                X = release_frame_features(find_release_file(spec["release_root"], e["release_dir"], v), len(labels))
                if len(X) != len(labels):
                    raise ValueError(f"{v}: {len(X)} feature rows vs {len(labels)} labels")
                tmp = os.path.join(out_dir, f".{v}.partial.npz")
                np.savez_compressed(tmp, frame_embeddings=X.astype(np.float32), frame_labels=labels,
                                    label_names=np.array(names, dtype=object), frame_stride=1)
                os.replace(tmp, os.path.join(out_dir, f"{v}.npz"))

            check = "skipped"
            if verify_frames is not None:
                cfg = dataclasses.replace(base, encoder=EncoderConfig(
                    **{**dataclasses.asdict(base.encoder), **e["encoder"]}))
                ours = build_encoder(cfg).encode_images(verify_frames)
                theirs = np.load(os.path.join(out_dir, f"{args.verify_video}.npz"))["frame_embeddings"][verify_idx]
                if ours.shape[1] != theirs.shape[1]:
                    raise ValueError(f"dimension mismatch: ours {ours.shape[1]} vs release {theirs.shape[1]}")
                cos = float(np.mean(np.sum(ours * theirs, axis=1)))
                check = f"cosine {cos:.3f}" + ("" if cos > 0.95 else "  <-- LOW: features may not match this model")
            status = f"ok, {len(videos)} videos, verify {check}"
        except Exception as exc:  # keep going with the other encoders
            status = f"FAILED: {type(exc).__name__}: {exc}"
        summary.append((tag, status, time.time() - start))
        print(f"{tag:20s} {status}", flush=True)

    print("\nSummary")
    for tag, status, sec in summary:
        print(f"  {tag:20s} {sec / 60:5.1f} min  {status}")


if __name__ == "__main__":
    main()
