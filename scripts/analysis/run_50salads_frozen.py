"""
One frozen-settings run on 50 Salads (unseen dataset).

Refuses to run unless configs/50salads/FROZEN_ovtas_v4_2.yaml matches the
SHA-256 recorded in results/50salads/FROZEN_RECORD.md before any result
existed. Nothing is tuned here.

Systems (all on the OVTAS authors' released SigLIP-Large features):
    OVTAS v4.2                         frozen GTEA settings
    OVTAS v4.2 without state cue       same, cue weight 0 (ablation, not tuning)
    Paper method (OVTAS), all labels   FAES -> balanced ASOT
    Paper method, own-action setting   each video given only its own actions

Standard MS-TCN protocol for 50 Salads: action_start / action_end (and any
predicted "background") excluded from Edit/F1; accuracy over all frames.

Usage:
    python scripts/analysis/run_50salads_frozen.py
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np  # noqa: E402

from ovtas.config import load_config  # noqa: E402
from ovtas.data.release_features import find_release_file, release_frame_features  # noqa: E402
from ovtas.metrics.standard_protocol import evaluate_dataset  # noqa: E402
from ovtas.ovtas_v4_2 import OVTASv42Pipeline  # noqa: E402
from ovtas.runner import ArchitectureRunner, build_encoder  # noqa: E402

CONFIG = "configs/50salads/FROZEN_ovtas_v4_2.yaml"
RECORD = "results/50salads/FROZEN_RECORD.md"
FEATURES = "data/ovtas_release/action_seg_vlm_feats/50salads_vlm_feats"
MODEL_DIR = "11_google_siglip-large-patch16-384"
OUT = "results/50salads"
BOOKKEEPING = ("action_start", "action_end")
EXCLUDED = BOOKKEEPING + ("background",)
METRICS = ["Acc", "Edit", "F1@10", "F1@25", "F1@50", "Avg"]


def check_frozen() -> None:
    recorded = re.search(r"SHA-256 \| `([0-9a-f]{64})`", open(RECORD).read()).group(1)
    actual = hashlib.sha256(open(CONFIG, "rb").read()).hexdigest()
    if recorded != actual:
        raise SystemExit(f"{CONFIG} changed after it was frozen ({actual} != {recorded}); refusing to run.")


def to_bookkeeping(pred_names):
    """Predicted 'background' before the first action -> action_start, after the last -> action_end."""
    acts = [i for i, n in enumerate(pred_names) if n != "background"]
    if not acts:
        return ["action_start"] * len(pred_names)
    first, last = acts[0], acts[-1]
    out = list(pred_names)
    for i in range(first):
        out[i] = "action_start"
    for i in range(last + 1, len(out)):
        out[i] = "action_end"
    return out


def segments(names):
    return 1 + sum(a != b for a, b in zip(names[:-1], names[1:]))


def main() -> None:
    check_frozen()
    cfg = load_config(CONFIG)
    root = cfg.data.root
    all_labels = [line.split()[1] for line in open(os.path.join(root, "mapping.txt")) if line.strip()]
    actions = [n for n in all_labels if n not in BOOKKEEPING]
    videos = sorted(f[:-4] for f in os.listdir(os.path.join(root, "groundTruth")) if f.endswith(".txt"))

    data = {}
    for v in videos:
        gt = [l.strip() for l in open(os.path.join(root, "groundTruth", f"{v}.txt")) if l.strip()]
        X = release_frame_features(find_release_file(FEATURES, MODEL_DIR, v), len(gt))
        data[v] = (X, gt)
    print(f"50 Salads: {len(videos)} videos, {len(actions)} action classes, "
          f"{sum(len(g) for _, g in data.values())} frames")

    encoder = build_encoder(cfg)
    fps = cfg.data.fps / max(1, cfg.data.frame_stride)
    targets = actions + ["background"]
    v42 = OVTASv42Pipeline(encoder, targets, cfg.ovtas_v4_2)
    no_cue_cfg = dataclasses.replace(cfg.ovtas_v4_2, state_change=dataclasses.replace(cfg.ovtas_v4_2.state_change, weight=0.0))
    v42_no_cue = OVTASv42Pipeline(encoder, targets, no_cue_cfg)

    base_cfg = dataclasses.replace(load_config("configs/gtea/verb11_baseline.yaml"),
                                   data=dataclasses.replace(cfg.data, prompt_dataset="default"))
    paper = ArchitectureRunner(base_cfg, encoder, all_labels)

    systems = {}
    for name, fn in [
        ("OVTAS v4.2 (frozen)", lambda X, gt: to_bookkeeping([targets[i] for i in v42.run(X, fps).labels])),
        ("OVTAS v4.2 without state cue", lambda X, gt: to_bookkeeping([targets[i] for i in v42_no_cue.run(X, fps).labels])),
        ("Paper method, all labels", lambda X, gt: [all_labels[i] for i in paper.predict(X)]),
        ("Paper method, own-action setting", lambda X, gt: [all_labels[i] for i in paper.predict(
            X, allowed=sorted({all_labels.index(g) for g in gt}))]),
    ]:
        pairs = [(fn(X, gt), gt) for X, gt in data.values()]
        m = evaluate_dataset(pairs, bg_class=EXCLUDED)
        m_bg = evaluate_dataset(pairs, bg_class=())
        m["Segments"] = float(np.mean([segments(p) for p, _ in pairs]))
        m["background_included"] = {k: m_bg[k] for k in METRICS}
        systems[name] = m
        if name == "OVTAS v4.2 (frozen)":
            pred_dir = os.path.join(OUT, "06_ovtas_v4_2", "predictions")
            os.makedirs(pred_dir, exist_ok=True)
            idx = {n: i for i, n in enumerate(all_labels + ["background"])}
            for v, (p, gt) in zip(data, pairs):
                np.savez_compressed(os.path.join(pred_dir, f"{v}.npz"),
                                    predicted_labels=np.array([idx[n] for n in p]),
                                    frame_labels=np.array([idx[n] for n in gt]),
                                    label_names=np.array(all_labels + ["background"], dtype=object))
        print(f"{name:34s} " + "  ".join(f"{k}={m[k]:6.2f}" for k in METRICS + ["Segments"])
              + f"  | bg-incl Edit={m_bg['Edit']:.1f} Avg={m_bg['Avg']:.1f}", flush=True)

    gt_segs = float(np.mean([segments(gt) for _, gt in data.values()]))
    os.makedirs(os.path.join(OUT, "06_ovtas_v4_2", "metrics"), exist_ok=True)
    json.dump({"protocol": "MS-TCN; action_start/action_end/background excluded from Edit/F1",
               "frozen_config_sha256": hashlib.sha256(open(CONFIG, "rb").read()).hexdigest(),
               "ground_truth_segments": gt_segs, "systems": systems},
              open(os.path.join(OUT, "06_ovtas_v4_2", "metrics", "frozen_results.json"), "w"), indent=2)
    print(f"ground truth: {gt_segs:.1f} segments/video; wrote {OUT}/06_ovtas_v4_2/")


if __name__ == "__main__":
    main()
