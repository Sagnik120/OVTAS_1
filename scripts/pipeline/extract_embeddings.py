#!/usr/bin/env python
"""
Extract and cache VLM embeddings for every video in a dataset.

Splitting embedding extraction from decoding (``run_pipeline.py``)
lets you re-run Stage 2 (SMTS) with different hyperparameters (epsilon,
rho, ...) many times without re-running the (comparatively expensive)
VLM forward passes each time -- useful for the hyperparameter sweep
described in the paper's Sec. IV-A.4.

Usage
-----
    python scripts/pipeline/extract_embeddings.py \\
        --config configs/gtea/full74_siglip_base.yaml \\
        --out-dir outputs/embeddings

Each video's frame embeddings, action embeddings, and label names are
saved to ``<out-dir>/<video_id>.npz``. Re-running skips videos already done.
For every encoder at once, use ``scripts/pipeline/extract_all_embeddings.py``.
"""

from __future__ import annotations

import argparse

from ovtas.config import load_config
from ovtas.extraction import extract_embeddings
from ovtas.utils import get_logger, set_global_seed

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to a YAML config file.")
    parser.add_argument(
        "--out-dir", required=True, help="Directory to write per-video .npz embedding files."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    set_global_seed(config.seed)
    result = extract_embeddings(config, args.out_dir)
    logger.info("Done: %d written, %d already present, in %s",
                result["written"], result["skipped"], args.out_dir)


if __name__ == "__main__":
    main()
