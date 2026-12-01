#!/usr/bin/env python
"""
Segment any video into actions, zero-shot, with OVTAS v4.3 (one universal
configuration; durations adapt to each video's own pace).

Give it a video file and the list of action names that may occur; it
returns which action happens when. No training and no dataset files are
needed: the frame rate is read from the video (for timestamps), and every duration is
measured relative to the video's own time scale, so no tuning per dataset.

Usage
-----
    python scripts/pipeline/segment_video.py --video my_video.mp4 \\
        --labels "background, take cup, pour water, stir, put cup" \\
        --background-label background --out outputs/my_video

    # labels from a file, one per line:
    python scripts/pipeline/segment_video.py --video v.mp4 --labels-file labels.txt

Writes ``<out>/segments.csv`` (label, start_s, end_s), ``<out>/segments.json``
and ``<out>/frame_labels.npz`` (per-frame indices + label names), and prints
the segments.

Labels matter more than anything else: describe each action as
"<verb> <object>" ("take cup", "pour water"), not a bare verb. On GTEA,
object-level labels score ~45 Avg and bare verbs ~23 (neutral wording,
same model). If you want verb-level output, list object-level labels and
pass --group-by-verb: the model scores "take cup", "take spoon", ... and
reports them as "take".

Verbs with a known object-state change (take/put/pick/place/open/close/
grab) get the state-change cue automatically; others rely on appearance.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import os
import sys

import numpy as np


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, help="video file or a directory of frame images")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--labels", help="comma-separated action names")
    group.add_argument("--labels-file", help="text file, one action name per line")
    ap.add_argument("--group-by-verb", action="store_true",
                    help='report each label by its first word ("take cup" -> "take")')
    ap.add_argument("--background-label", default=None,
                    help="name of the no-action label in your list, if it has one")
    ap.add_argument("--config", default="configs/ovtas_v4_3.yaml",
                    help="universal OVTAS v4.3 configuration (same for every dataset)")
    ap.add_argument("--frame-stride", type=int, default=1, help="use every N-th frame (faster on long videos)")
    ap.add_argument("--fps", type=float, default=None,
                    help="override the frame rate (required for a directory of frames)")
    ap.add_argument("--out", default=None, help="output directory (default: outputs/segment_video/<name>)")
    ap.add_argument("--online", action="store_true", help="allow downloading model weights")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if not args.online:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
    import yaml
    from ovtas.config import EncoderConfig, OVTASConfig, _dict_to_dataclass
    from ovtas.data.video_utils import load_frames
    from ovtas.ovtas_v4_3 import OVTASv43Config, OVTASv43Pipeline
    from ovtas.runner import build_encoder

    if args.labels:
        labels = [x.strip() for x in args.labels.split(",") if x.strip()]
    else:
        with open(args.labels_file) as fh:
            labels = [line.strip() for line in fh if line.strip()]
    if len(set(labels)) != len(labels) or len(labels) < 2:
        raise SystemExit("need at least 2 distinct labels")
    if args.background_label and args.background_label not in labels:
        raise SystemExit(f"--background-label {args.background_label!r} is not in the label list")

    raw = yaml.safe_load(open(args.config))
    v43 = _dict_to_dataclass(OVTASv43Config, raw["ovtas_v4_3"])
    if args.background_label:   # make sure the user's no-action label is recognised
        v43 = dataclasses.replace(v43, no_action_labels=tuple(v43.no_action_labels) + (args.background_label.lower(),))
    encoder_cfg = OVTASConfig(encoder=_dict_to_dataclass(EncoderConfig, raw["encoder"]))

    fps = args.fps
    if fps is None:
        if os.path.isdir(args.video):
            raise SystemExit("--fps is required when --video is a directory of frames")
        import cv2
        cap = cv2.VideoCapture(args.video)
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        if not fps or fps <= 0:
            raise SystemExit("could not read the frame rate from the video; pass --fps")
    stride = max(1, args.frame_stride)
    effective_fps = fps / stride

    print(f"Loading frames from {args.video} ({fps:.2f} fps, stride {stride}) ...")
    frames = load_frames(args.video, stride=stride)
    if not frames:
        raise SystemExit("no frames could be read")
    encoder = build_encoder(encoder_cfg)
    print(f"Encoding {len(frames)} frames with {encoder_cfg.encoder.model_name} ...")
    X = encoder.encode_images(frames)

    mapping, targets = None, labels
    if args.group_by_verb:
        mapping = {lab: (lab if lab == args.background_label else lab.split()[0]) for lab in labels}
        targets = list(dict.fromkeys(mapping.values()))
        print(f"Grouping {len(labels)} labels into {len(targets)} verbs: {', '.join(targets)}")
    pipe = OVTASv43Pipeline(encoder, targets, v43, mapping)
    tau = pipe.time_scale(X)
    print(f"Video time scale: {tau:.1f} frames ({tau / effective_fps:.2f} s); all durations scale with it")
    result = pipe.run(X, effective_fps, tau=tau)
    segments = result.segments()

    out = args.out or os.path.join("outputs", "segment_video",
                                   os.path.splitext(os.path.basename(args.video.rstrip("/")))[0])
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "segments.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["label", "start_s", "end_s"])
        for label, s, e in segments:
            w.writerow([label, f"{s:.2f}", f"{e:.2f}"])
    with open(os.path.join(out, "segments.json"), "w") as fh:
        json.dump({"video": args.video, "fps": effective_fps, "labels": labels, "reported_as": targets,
                   "segments": [{"label": l, "start_s": round(s, 3), "end_s": round(e, 3)}
                                for l, s, e in segments]}, fh, indent=2)
    np.savez_compressed(os.path.join(out, "frame_labels.npz"), predicted_labels=result.labels,
                        label_names=np.array(result.label_names, dtype=object), fps=effective_fps)

    for label, s, e in segments:
        print(f"  {s:8.2f}s - {e:8.2f}s  {label}")
    print(f"{len(segments)} segments; written to {out}/")


if __name__ == "__main__":
    main()
