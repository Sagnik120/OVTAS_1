"""
Rebuild every metrics file and comparison table under results/gtea/.

Every number in the comparison tables is computed here, from saved
predictions, by one evaluator (:mod:`ovtas.metrics.standard_protocol`,
a line-for-line port of MS-TCN ``eval.py``) under two protocols:

    standard              background segments excluded from Edit / F1
                          (the usual GTEA / 50 Salads / Breakfast protocol)
    background_included   background segments counted as ordinary segments

The second inflates Edit on GTEA: a vision-free predictor that just
alternates background and "take" every 34 frames scores Edit 51.3 under
it, so that floor is reported in the same table.

Reads:
    results/gtea/0*_<system>/predictions/*.npz
    results/gtea/04_ovtas_v4/metrics/cross_validation_<protocol>.json
    configs/gtea/paper_reported.yaml

Writes:
    results/gtea/0*_<system>/metrics/{metrics.csv, summary.json}
    results/gtea/07_comparison/tables/summary_table.{csv,json,md}
    results/gtea/07_comparison/tables/per_video_comparison.csv
    results/gtea/07_comparison/tables/benchmark_report.md

Saved predictions are a single run; baseline and OVTAS+ also depend on
the action-order seed (see ``benchmark_architectures.py`` for 3 seeds).

Usage:
    python scripts/analysis/summarize_results.py
"""

from __future__ import annotations

import csv
import glob
import json
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from ovtas.baselines import BASELINES  # noqa: E402
from ovtas.metrics import compute_all_metrics  # noqa: E402
from ovtas.metrics.standard_protocol import evaluate_dataset  # noqa: E402

ROOT = "results/gtea"
TABLES = os.path.join(ROOT, "07_comparison", "tables")
SYSTEMS = {
    "01_ovtas": "OVTAS baseline",
    "02_ovtas_plus": "OVTAS+",
    "03_ovtas_plus_plus": "OVTAS++",
    "04_ovtas_v4": "OVTAS v4",
    "05_ovtas_v4_1": "OVTAS v4.1",
    "06_ovtas_v4_2": "OVTAS v4.2",
}
METRICS = ["Acc", "Edit", "F1@10", "F1@25", "F1@50", "Avg", "Segments"]
SCORES = ["Acc", "Edit", "F1@10", "F1@25", "F1@50", "Avg"]
PROTOCOLS = {"standard": ("background",), "background_included": ()}


def _segments(labels: np.ndarray) -> int:
    return int(1 + (labels[1:] != labels[:-1]).sum())


def score_system(folder: str) -> dict:
    """Per-video metrics from saved predictions; writes metrics/ files."""
    rows = {}
    for path in sorted(glob.glob(os.path.join(ROOT, folder, "predictions", "*.npz"))):
        z = np.load(path, allow_pickle=True)
        pred, gt = z["predicted_labels"], z["frame_labels"]
        m = compute_all_metrics(pred, gt).as_dict()
        m["Segments"] = _segments(pred)
        m["GT_Segments"] = _segments(gt)
        rows[os.path.basename(path)[:-4]] = m

    out_dir = os.path.join(ROOT, folder, "metrics")
    os.makedirs(out_dir, exist_ok=True)
    overall = {k: float(np.mean([r[k] for r in rows.values()])) for k in METRICS}
    with open(os.path.join(out_dir, "metrics.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["video_id"] + METRICS)
        for vid, m in rows.items():
            w.writerow([vid] + [f"{m[k]:.4f}" for k in METRICS])
        w.writerow(["OVERALL"] + [f"{overall[k]:.4f}" for k in METRICS])
    with open(os.path.join(out_dir, "summary.json"), "w") as fh:
        json.dump(overall, fh, indent=2)
    return rows


def load_pairs(folder: str):
    """(predicted names, ground-truth names) per video, from saved predictions."""
    pairs = []
    for path in sorted(glob.glob(os.path.join(ROOT, folder, "predictions", "*.npz"))):
        z = np.load(path, allow_pickle=True)
        names = [str(n) for n in z["label_names"]]
        pairs.append(([names[i] for i in z["predicted_labels"]], [names[i] for i in z["frame_labels"]]))
    return pairs


def blind_pairs(reference):
    """Vision-free floor: alternate background / "take" every 34 frames."""
    pairs = []
    for _, gt in reference:
        base = BASELINES.build("alternating_prior", background=0, action=1, segment_length=34)
        pred = base.predict(np.zeros((len(gt), 1)))
        pairs.append(([("background", "take")[i] for i in pred], gt))
    return pairs


def protocol_table(pairs_by_system, cv_rows, paper):
    """{protocol: [(name, metrics)]}"""
    tables = {}
    for proto, bg in PROTOCOLS.items():
        rows = []
        for name, pairs in pairs_by_system.items():
            m = evaluate_dataset(pairs, bg_class=bg)
            m["Segments"] = float(np.mean([1 + sum(a != b for a, b in zip(p[:-1], p[1:])) for p, _ in pairs]))
            rows.append((name, m))
        for name, by_proto in cv_rows.items():
            if proto in by_proto:
                rows.append((name, by_proto[proto]))
        rows.append((paper["name"] + " [protocol not stated]", {k: paper[k] for k in SCORES}))
        gt_pairs = next(iter(pairs_by_system.values()))
        rows.append(("Ground truth", {"Segments": float(np.mean(
            [1 + sum(a != b for a, b in zip(g[:-1], g[1:])) for _, g in gt_pairs]))}))
        tables[proto] = rows
    return tables


def main() -> None:
    per_system = {f: score_system(f) for f in SYSTEMS}
    pairs_by_system = {SYSTEMS[f]: load_pairs(f) for f in SYSTEMS}
    pairs_by_system["Vision-free floor (alternate bg/take, 34 fr)"] = blind_pairs(
        pairs_by_system["OVTAS v4"])

    # Held-out (leave-one-subject-out) rows, keyed by display name then protocol.
    cv_rows = {"OVTAS v4, held-out (leave-one-subject-out CV)": {}}
    for proto in PROTOCOLS:
        path = os.path.join(ROOT, "04_ovtas_v4", "metrics", f"cross_validation_{proto}.json")
        if os.path.exists(path):
            cv_rows["OVTAS v4, held-out (leave-one-subject-out CV)"][proto] = \
                json.load(open(path))["held_out"][proto]
    path = os.path.join(ROOT, "05_ovtas_v4_1", "metrics", "cross_validation.json")
    if os.path.exists(path):
        r = json.load(open(path))["decoders"]["min_duration"]["with_prototypes"]["held_out"]
        cv_rows["OVTAS v4.1, held-out (strictly nested CV)"] = {"standard": r}
    path = os.path.join(ROOT, "06_ovtas_v4_2", "metrics", "cross_validation.json")
    if os.path.exists(path):
        r = json.load(open(path))["variants"]["ovtas_v4_2"]["held_out"]
        cv_rows["OVTAS v4.2, held-out (strictly nested CV)"] = {"standard": r}
    paper = yaml.safe_load(open("configs/gtea/paper_reported.yaml"))["siglip_m2"]
    tables = protocol_table(pairs_by_system, cv_rows, paper)

    with open(os.path.join(TABLES, "summary_table.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["protocol", "system"] + METRICS)
        for proto, rows in tables.items():
            for name, m in rows:
                w.writerow([proto, name] + [f"{m[k]:.2f}" if k in m else "" for k in METRICS])
    with open(os.path.join(TABLES, "summary_table.json"), "w") as fh:
        json.dump({p: {n: m for n, m in rows} for p, rows in tables.items()}, fh, indent=2)

    videos = list(per_system["04_ovtas_v4"])
    with open(os.path.join(TABLES, "per_video_comparison.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["video_id", "GT_Segments"]
                   + [f"{k}_{s}" for s in SYSTEMS for k in ("Acc", "Edit", "Avg", "Segments")])
        for vid in videos:
            w.writerow([vid, per_system["04_ovtas_v4"][vid]["GT_Segments"]]
                       + [f"{per_system[s][vid][k]:.2f}" for s in SYSTEMS
                          for k in ("Acc", "Edit", "Avg", "Segments")])

    lines = [
        "# GTEA benchmark: OVTAS, OVTAS+, OVTAS++, OVTAS v4, v4.1, v4.2",
        "",
        "11-verb protocol, 28 videos, SigLIP-Large. Generated by",
        "`scripts/analysis/summarize_results.py` with the MS-TCN evaluator",
        "(micro-averaged F1, frame accuracy over all frames).",
        "",
        "The paper's row uses per-video action sets and a different ground-truth",
        "preparation (36.3 segments/video against our 32.8), and does not say",
        "whether background segments are counted, so it is context, not a",
        "like-for-like comparison.",
    ]
    for proto, rows in tables.items():
        title = {"standard": "Standard protocol (background excluded from Edit / F1)",
                 "background_included": "Background segments counted (inflates Edit on GTEA)"}[proto]
        lines += ["", f"## {title}", "",
                  "| System | " + " | ".join(METRICS) + " |",
                  "| :--- |" + " :---: |" * len(METRICS)]
        for name, m in rows:
            lines.append(f"| {name} | " + " | ".join(f"{m[k]:.2f}" if k in m else "" for k in METRICS) + " |")
    with open(os.path.join(TABLES, "summary_table.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    lines += [
        "",
        "## Per video (saved predictions, single run)",
        "",
        "Avg / Segments per system; ground-truth segment count for reference.",
        "",
        "| Video | GT seg | " + " | ".join(f"{SYSTEMS[s]} Avg | seg" for s in SYSTEMS) + " |",
        "| :--- | :---: |" + " :---: | :---: |" * len(SYSTEMS),
    ]
    for vid in videos:
        cells = [f"{per_system[s][vid]['Avg']:.1f} | {per_system[s][vid]['Segments']}" for s in SYSTEMS]
        lines.append(f"| {vid} | {per_system['04_ovtas_v4'][vid]['GT_Segments']} | " + " | ".join(cells) + " |")
    with open(os.path.join(TABLES, "benchmark_report.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")

    for proto, rows in tables.items():
        print(f"--- {proto}")
        for name, m in rows:
            print(f"{name:58s}" + " ".join(f"{k}={m[k]:6.2f}" for k in METRICS if k in m))
    print(f"wrote metrics/ for {len(SYSTEMS)} systems and tables in {TABLES}")


if __name__ == "__main__":
    main()
