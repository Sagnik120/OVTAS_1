#!/usr/bin/env python
"""
Extract GTEA frame embeddings for every encoder in one run.

Reads the model list from ``configs/gtea/encoders.yaml`` and, for each
encoder, writes one ``.npz`` per video (same format as
``extract_embeddings.py``) to that encoder's ``out_dir``.

* Resumable: videos already extracted are skipped, so you can stop with
  Ctrl+C and simply run the same command again.
* Robust: if one encoder fails, the error is reported and the others
  still run.
* Offline by default: all models are expected in the local Hugging Face
  cache. Pass ``--online`` to allow downloading missing weights.

Usage
-----
    python scripts/pipeline/extract_all_embeddings.py               # everything
    python scripts/pipeline/extract_all_embeddings.py --list        # show plan only
    python scripts/pipeline/extract_all_embeddings.py --only clip_b32_openai siglip_base

Tip (macOS): prefix with ``caffeinate -i`` to stop the Mac sleeping
during a long run.
"""

from __future__ import annotations

import argparse
import dataclasses
import glob
import os
import sys
import time

import yaml


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoders", default="configs/gtea/encoders.yaml",
                    help="YAML listing the encoders to extract.")
    ap.add_argument("--only", nargs="+", metavar="TAG", help="extract only these tags")
    ap.add_argument("--list", action="store_true", help="print the plan and exit")
    ap.add_argument("--online", action="store_true",
                    help="allow downloading weights (default: use the local cache only)")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if not args.online:
        # Must be set before transformers / open_clip are imported.
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
    from ovtas.config import EncoderConfig, load_config
    from ovtas.data import DATASETS
    from ovtas.extraction import extract_embeddings
    from ovtas.utils import set_global_seed

    with open(args.encoders) as fh:
        spec = yaml.safe_load(fh)
    base = load_config(spec["base_config"])
    entries = spec["encoders"]
    if args.only:
        unknown = set(args.only) - {e["tag"] for e in entries}
        if unknown:
            raise SystemExit(f"unknown tag(s): {sorted(unknown)}")
        entries = [e for e in entries if e["tag"] in args.only]

    n_videos = len(DATASETS.build(base.data.name, root=base.data.root).list_videos())
    plan = []
    for e in entries:
        out_dir = e.get("out_dir", os.path.join("outputs", "gtea", "embeddings", e["tag"]))
        done = len(glob.glob(os.path.join(out_dir, "*.npz")))
        plan.append((e, out_dir, done))

    print(f"Dataset: {base.data.name} ({n_videos} videos)   base config: {spec['base_config']}")
    for e, out_dir, done in plan:
        state = "done" if done >= n_videos else f"{done}/{n_videos} done"
        print(f"  {e['tag']:24s} {e['encoder']['model_name']:42s} -> {out_dir}  [{state}]")
    if args.list:
        return

    summary = []
    for i, (e, out_dir, done) in enumerate(plan, 1):
        print(f"\n[{i}/{len(plan)}] {e['tag']}")
        if done >= n_videos:
            print("  already complete, skipping")
            summary.append((e["tag"], "skipped (complete)", 0.0))
            continue
        encoder_cfg = EncoderConfig(**{**dataclasses.asdict(base.encoder), **e["encoder"]})
        cfg = dataclasses.replace(base, encoder=encoder_cfg)
        set_global_seed(cfg.seed)
        start = time.time()
        try:
            result = extract_embeddings(cfg, out_dir, desc=e["tag"])
            status = f"ok ({result['written']} written, {result['skipped']} already present)"
        except KeyboardInterrupt:
            print("\nInterrupted. Run the same command again to resume.")
            raise SystemExit(130)
        except Exception as exc:  # keep going with the other encoders
            status = f"FAILED: {type(exc).__name__}: {exc}"
            print(f"  {status}")
        summary.append((e["tag"], status, time.time() - start))

    print("\nSummary")
    for tag, status, seconds in summary:
        print(f"  {tag:24s} {seconds / 60:6.1f} min  {status}")
    if any(s.startswith("FAILED") for _, s, _ in summary):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
