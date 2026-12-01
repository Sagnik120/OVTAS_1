"""
Architecture benchmark on GTEA (11-verb protocol).

Scores, through the real pipeline modules:

    v0  OVTAS      FAES   -> balanced ASOT -> argmax        (baseline)
    v1  OVTAS+     FAES+  -> balanced ASOT -> argmax        (improvement 1)
    v2  OVTAS++    CGE -> FAES++ -> TC-SMTS -> Viterbi      (improvement 2)
    v3  OVTAS v4   CGE+BG -> FAES++ -> BG-HSMM              (improvement 3)

(one system per ``--configs`` entry; the defaults are the four above)

and prints them against the OVTAS paper's reported GTEA row.

Scored with the MS-TCN evaluator (``ovtas.metrics.standard_protocol``):
background segments excluded from Edit/F1 unless --background-included.

Frame embeddings are read from a cache directory so the benchmark does
not re-encode video; build it with ``scripts/pipeline/extract_embeddings.py``.
Text embeddings need the VLM text tower, which is loaded once.

Usage:
    python scripts/analysis/benchmark_architectures.py \
        --embeddings outputs/gtea/embeddings_verb11 \
        --out results/gtea/07_comparison/tables/architectures.csv
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import Dict, List

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from ovtas.config import load_config  # noqa: E402
from ovtas.data.datasets import _GTEA_VERB11_NAMES  # noqa: E402
from ovtas.metrics.standard_protocol import evaluate_dataset  # noqa: E402
from ovtas.runner import ArchitectureRunner, build_encoder  # noqa: E402

#: One YAML per system; every stage hyperparameter lives there.
DEFAULT_CONFIGS = [
    "configs/gtea/verb11_baseline.yaml",
    "configs/gtea/verb11_ovtas_plus.yaml",
    "configs/gtea/verb11_ovtas_plus_plus.yaml",
    "configs/gtea/verb11_ovtas_v4.yaml",
]


def system_label(config) -> str:
    """Human-readable name of the system a config describes."""
    if config.architecture == "ovtas_v4":
        return "OVTAS v4 (CGE+BG -> FAES++ -> BG-HSMM)"
    if config.architecture == "ovtas_plus_plus":
        return "OVTAS++ (CGE -> FAES++ -> TC-SMTS)"
    if config.faes_plus.enabled:
        return "OVTAS+ (FAES+ -> ASOT)"
    return "OVTAS baseline (FAES -> ASOT)"

PAPER_REPORTED = "configs/gtea/paper_reported.yaml"


def paper_row(key: str = "siglip_m2") -> dict:
    """The paper's reported GTEA numbers for the given encoder."""
    with open(PAPER_REPORTED) as fh:
        return yaml.safe_load(fh)[key]


#: Background classes excluded from Edit / F1 (MS-TCN standard protocol);
#: pass --background-included to count background segments instead.
STANDARD_BG = ("background",)
_NAMES = list(_GTEA_VERB11_NAMES)


def score(pairs, bg_class) -> Dict[str, float]:
    """Dataset-level metrics (MS-TCN evaluator) for one system and seed."""
    m = evaluate_dataset([([_NAMES[i] for i in p], [_NAMES[i] for i in g]) for p, g in pairs],
                         bg_class=bg_class)
    m["Segments"] = float(np.mean([1 + int((p[1:] != p[:-1]).sum()) for p, _ in pairs]))
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings", default="outputs/gtea/embeddings_verb11")
    ap.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS,
                    help="one YAML config per system to benchmark")
    ap.add_argument("--out", default="results/gtea/07_comparison/tables/architectures.csv")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--background-included", action="store_true",
                    help="count background segments in Edit/F1 (inflates Edit on GTEA)")
    ap.add_argument("--paper-row", default="siglip_m2",
                    help="key in configs/gtea/paper_reported.yaml to print alongside")
    args = ap.parse_args()
    PAPER_GTEA = paper_row(args.paper_row)

    files = sorted(glob.glob(os.path.join(args.embeddings, "*.npz")))
    if not files:
        raise SystemExit(f"no cached embeddings in {args.embeddings}")

    configs = {f"v{i}": load_config(p) for i, p in enumerate(args.configs)}
    models = {c.encoder.model_name for c in configs.values()}
    if len(models) != 1:
        raise SystemExit(f"configs must share one encoder; got {sorted(models)}")
    encoder = build_encoder(next(iter(configs.values())))
    runners = {k: ArchitectureRunner(c, encoder, _GTEA_VERB11_NAMES) for k, c in configs.items()}

    # The action-order permutation is redrawn per video from a single
    # advancing RNG. Because the diagonal prior ties action *column*
    # index to a time region, which permutation is drawn materially
    # moves v0/v1 -- so every seed is run for every system and the
    # results are averaged over seeds.
    cols_all = ["Acc", "Edit", "F1@10", "F1@25", "F1@50", "Avg", "Segments"]
    per_seed: Dict[str, List[Dict[str, float]]] = {k: [] for k in runners}
    seeds = [args.seed, args.seed + 1, args.seed + 2]

    cache = []
    for p in files:
        z = np.load(p, allow_pickle=True)
        cache.append((z["frame_embeddings"], z["frame_labels"]))

    for seed in seeds:
        for runner in runners.values():
            runner.reset(seed)
        rows: Dict[str, list] = {k: [] for k in runners}
        for X, gt in cache:
            for key, runner in runners.items():
                rows[key].append((runner.predict(X), gt))

        for key in rows:
            per_seed[key].append(score(rows[key], () if args.background_included else STANDARD_BG))

    labels = {k: system_label(c) for k, c in configs.items()}
    cols = cols_all
    summary = {k: {c: float(np.mean([s[c] for s in v])) for c in cols} for k, v in per_seed.items()}
    spread = {k: {c: float(np.std([s[c] for s in v])) for c in cols} for k, v in per_seed.items()}

    header = f"{'system':<38}" + "".join(f"{c:>9}" for c in cols)
    print(header)
    print("-" * len(header))
    for key in configs:
        print(f"{labels[key]:<38}" + "".join(f"{summary[key][c]:>9.2f}" for c in cols))
        print(f"{'  +/- over ' + str(len(seeds)) + ' seeds':<38}"
              + "".join(f"{spread[key][c]:>9.2f}" for c in cols))
    print("-" * len(header))
    print(f"{PAPER_GTEA['name']:<38}" + "".join(
        f"{PAPER_GTEA.get(c, float('nan')):>9.2f}" for c in cols))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        fh.write("system," + ",".join(cols) + "\n")
        for key in configs:
            fh.write(labels[key] + "," + ",".join(f"{summary[key][c]:.2f}" for c in cols) + "\n")
        fh.write(PAPER_GTEA["name"] + "," + ",".join(
            ("" if c not in PAPER_GTEA else f"{PAPER_GTEA[c]:.2f}") for c in cols) + "\n")
    with open(args.out.replace(".csv", ".json"), "w") as fh:
        json.dump({"protocol": "background_included" if args.background_included else "standard",
                   "systems": summary, "spread_over_seeds": spread, "labels": labels,
                   "paper": PAPER_GTEA}, fh, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
