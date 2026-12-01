"""
Every system x every encoder on GTEA, with settings FROZEN.

Each system runs with its config exactly as tuned on SigLIP-Large; only the
encoder is swapped (from ``configs/gtea/encoders.yaml``, using the cached
embeddings written by ``extract_all_embeddings.py``). Nothing is re-tuned
per encoder, so this measures how well each design transfers to a model it
was not tuned on. For per-encoder re-tuning of OVTAS v4.2, see
``cross_validate_ovtas_v4_2.py --encoder-tag``.

Scored with the MS-TCN evaluator, standard protocol (background excluded
from Edit/F1); the background-included variant is stored alongside.
Baseline and OVTAS+ use one action-order seed (0).

``--encoders configs/gtea/release_encoders.yaml`` runs on the OVTAS authors'
released features (14 VLMs); ``--action-set`` gives each video only the
actions present in it, which is the setting the paper reports.

Usage:
    python scripts/analysis/benchmark_encoders.py
    python scripts/analysis/benchmark_encoders.py --only clip_b32_openai siglip_base
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import glob
import json
import os
import sys

import numpy as np
import yaml

SYSTEMS = [
    ("OVTAS", "configs/gtea/verb11_baseline.yaml"),
    ("OVTAS+", "configs/gtea/verb11_ovtas_plus.yaml"),
    ("OVTAS++", "configs/gtea/verb11_ovtas_plus_plus.yaml"),
    ("OVTAS v4.1", "configs/gtea/verb11_ovtas_v4_1.yaml"),
    ("OVTAS v4.2", "configs/gtea/verb11_ovtas_v4_2.yaml"),
]
METRICS = ["Acc", "Edit", "F1@10", "F1@25", "F1@50", "Avg"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoders", default="configs/gtea/encoders.yaml",
                    help="encoder list; configs/gtea/release_encoders.yaml uses the authors' features")
    ap.add_argument("--embeddings-root", default=None,
                    help="where <tag>/ embedding folders live (default: outputs/gtea/embeddings, or "
                         "outputs/gtea/release_embeddings for the release spec)")
    ap.add_argument("--action-set", action="store_true",
                    help="paper setting: each video is only given the actions present in it")
    ap.add_argument("--name", default=None, help="output file stem (default derived from options)")
    ap.add_argument("--only", nargs="+", metavar="TAG")
    ap.add_argument("--out-dir", default="results/gtea/07_comparison/encoders")
    ap.add_argument("--online", action="store_true")
    args = ap.parse_args()
    if not args.online:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
    from ovtas.config import EncoderConfig, load_config
    from ovtas.metrics.standard_protocol import evaluate_dataset

    is_release = "release" in os.path.basename(args.encoders)
    emb_root = args.embeddings_root or os.path.join(
        "outputs", "gtea", "release_embeddings" if is_release else "embeddings")
    stem = args.name or ("release" if is_release else "frozen_settings") + ("_action_set" if args.action_set else "")
    from ovtas.runner import ArchitectureRunner, build_encoder

    spec = yaml.safe_load(open(args.encoders))
    entries = [e for e in spec["encoders"] if not args.only or e["tag"] in args.only]
    results = {}
    for e in entries:
        emb_dir = e.get("out_dir", os.path.join(emb_root, e["tag"]))
        files = sorted(glob.glob(os.path.join(emb_dir, "*.npz")))
        if not files:
            print(f"[{e['tag']}] no embeddings in {emb_dir}; skipping")
            continue
        videos = [np.load(f, allow_pickle=True) for f in files]
        names = [str(n) for n in videos[0]["label_names"]]
        print(f"\n[{e['tag']}] {len(files)} videos, dim {videos[0]['frame_embeddings'].shape[1]}")
        encoder = None
        results[e["tag"]] = {}
        for system, path in SYSTEMS:
            cfg = load_config(path)
            cfg = dataclasses.replace(cfg, encoder=EncoderConfig(**{**dataclasses.asdict(cfg.encoder), **e["encoder"]}))
            if encoder is None:
                encoder = build_encoder(cfg)        # one text tower per encoder, shared by systems
            cached_text = videos[0]["action_embeddings"] if "action_embeddings" in videos[0].files else None
            runner = ArchitectureRunner(cfg, encoder, names,
                                        action_embeddings=cached_text if cfg.architecture == "ovtas" else None)
            pairs = []
            for z in videos:
                gt = z["frame_labels"]
                allowed = None
                if args.action_set:
                    present = {names[i] for i in np.unique(gt)}
                    allowed = [j for j, n in enumerate(runner.label_names) if n in present]
                pred = runner.predict(z["frame_embeddings"], allowed=allowed)
                pairs.append(([runner.label_names[i] for i in pred], [names[i] for i in gt]))
            m = evaluate_dataset(pairs)
            m_bg = evaluate_dataset(pairs, bg_class=())
            m["Segments"] = float(np.mean([1 + sum(a != b for a, b in zip(p[:-1], p[1:])) for p, _ in pairs]))
            m["background_included"] = {k: m_bg[k] for k in METRICS}
            results[e["tag"]][system] = m
            print(f"  {system:11s} " + "  ".join(f"{k}={m[k]:6.2f}" for k in METRICS + ["Segments"])
                  + f"  | bg-incl Edit={m_bg['Edit']:.1f} Avg={m_bg['Avg']:.1f}", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, f"{stem}.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    with open(os.path.join(args.out_dir, f"{stem}.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["encoder", "system"] + METRICS + ["Segments"])
        for tag, by_system in results.items():
            for system, m in by_system.items():
                w.writerow([tag, system] + [f"{m[k]:.2f}" for k in METRICS + ["Segments"]])
    print(f"\nwrote {args.out_dir}/{stem}.{{csv,json}}")


if __name__ == "__main__":
    main()
