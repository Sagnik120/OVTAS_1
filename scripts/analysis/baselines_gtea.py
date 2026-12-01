"""
The paper's four training-free baselines on GTEA, scored like every other system.

    Random   uniform random label per frame (mean of 5 seeds)
    ES-Mean  / ES-Vote / ES-NRP: equal-length bins labelled from the
             bare-verb SigLIP-Large similarity (as in the paper)

MS-TCN evaluator, both protocols. Writes
results/gtea/07_comparison/tables/baselines.{csv,json}.

Usage:
    python scripts/analysis/baselines_gtea.py
"""

from __future__ import annotations

import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from ovtas.baselines import BASELINES  # noqa: E402
from ovtas.metrics.standard_protocol import evaluate_dataset  # noqa: E402
from ovtas.stage1_faes import compute_faes  # noqa: E402

METRICS = ["Acc", "Edit", "F1@10", "F1@25", "F1@50", "Avg"]
OUT = "results/gtea/07_comparison/tables"


def score(preds, videos, names, bg):
    pairs = [([names[i] for i in p], [names[i] for i in z["frame_labels"]]) for p, z in zip(preds, videos)]
    m = evaluate_dataset(pairs, bg_class=bg)
    m["Segments"] = float(np.mean([1 + (p[1:] != p[:-1]).sum() for p in preds]))
    return m


def main() -> None:
    videos = [np.load(f, allow_pickle=True) for f in sorted(glob.glob("outputs/gtea/embeddings_verb11/*.npz"))]
    names = [str(n) for n in videos[0]["label_names"]]
    sims = [compute_faes(z["frame_embeddings"], z["action_embeddings"], already_normalized=True).similarity
            for z in videos]

    runs = {
        "Random (5 seeds)": [[BASELINES.build("random_uniform", seed=s).predict(S) for S in sims] for s in range(5)],
        "ES-Mean": [[BASELINES.build("es_mean").predict(S) for S in sims]],
        "ES-Vote": [[BASELINES.build("es_vote").predict(S) for S in sims]],
        "ES-NRP": [[BASELINES.build("es_nrp").predict(S) for S in sims]],
    }
    results = {}
    for name, seeds in runs.items():
        results[name] = {}
        for proto, bg in (("standard", ("background",)), ("background_included", ())):
            per = [score(p, videos, names, bg) for p in seeds]
            results[name][proto] = {k: float(np.mean([m[k] for m in per])) for k in METRICS + ["Segments"]}
        m = results[name]["standard"]
        print(f"{name:17s} " + "  ".join(f"{k}={m[k]:6.2f}" for k in METRICS + ["Segments"]))

    os.makedirs(OUT, exist_ok=True)
    json.dump(results, open(os.path.join(OUT, "baselines.json"), "w"), indent=2)
    with open(os.path.join(OUT, "baselines.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["protocol", "baseline"] + METRICS + ["Segments"])
        for name, by in results.items():
            for proto, m in by.items():
                w.writerow([proto, name] + [f"{m[k]:.2f}" for k in METRICS + ["Segments"]])
    print(f"wrote {OUT}/baselines.{{csv,json}}")


if __name__ == "__main__":
    main()
