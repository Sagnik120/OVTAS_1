"""
Leave-one-subject-out cross-validation of OVTAS v4 on GTEA.

OVTAS v4's background and decoder hyperparameters were tuned on GTEA,
so its headline score (all 28 videos, one fixed configuration) is
optimistic. This script measures the honest number: for each subject
S1..S4, pick the best configuration on the *other three* subjects and
score it on the held-out one. The 28 held-out predictions are then
scored together.

Metrics follow the standard MS-TCN protocol (micro F1; background
segments excluded from Edit and F1), and are also reported with
background included. ``--select-by`` picks which one tunes each fold.

Only the background scoring and the decoder are searched; Stages 1-2
are OVTAS++'s, unchanged. Frame embeddings come from the cache built by
``scripts/pipeline/extract_embeddings.py``.

Usage:
    python scripts/analysis/cross_validate_ovtas_v4.py \
        --embeddings outputs/gtea/embeddings_verb11 \
        --out-dir results/gtea/04_ovtas_v4/metrics
"""

from __future__ import annotations

import argparse
import glob
import itertools
import json
import os
import sys
from collections import Counter
from multiprocessing import Pool
from typing import Dict, List

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from ovtas.config import load_config  # noqa: E402
from ovtas.data.datasets import compound_mapping  # noqa: E402
from ovtas.metrics.standard_protocol import edit_score, f_counts  # noqa: E402
from ovtas.ovtas_v4 import (  # noqa: E402
    BackgroundConfig,
    OVTASv4Pipeline,
    grammar_transitions,
    viterbi_min_duration,
    visual_change,
)
from ovtas.runner import build_encoder  # noqa: E402
from ovtas.stage1_faes import CompoundGrounding  # noqa: E402

GRID = {
    "table_prompts": [False, True],
    "bias": [0.0, 0.5, 1.0, 1.5],
    "change_weight": [0.0, 0.3],
    "switch_background": [0.0, 0.25, 0.5, 1.0],
    "switch_action": [8.0, 12.0, 20.0],
    "min_background": [3, 5, 8],
    "min_action": [5, 10],
}
METRICS = ["Acc", "Edit", "F1@10", "F1@25", "F1@50", "Avg", "Segments"]
THRESHOLDS = (0.10, 0.25, 0.50)
#: protocol name -> background classes excluded from Edit / F1
PROTOCOLS = {"standard": ("background",), "background_included": ()}  # by label name

# Filled per worker by _init: {table_prompts: {video: base scores}}, change cues, labels.
_BASE: Dict[bool, Dict[str, np.ndarray]] = {}
_CHANGE: Dict[str, np.ndarray] = {}
_GT: Dict[str, np.ndarray] = {}
_NAMES: List[str] = []
_BG: List[int] = [0]


def _init(base, change, gt, names, background) -> None:
    _BG[0] = background
    _BASE.update(base)
    _CHANGE.update(change)
    _GT.update(gt)
    _NAMES[:] = names


def _video_stats(pred: np.ndarray, gt: np.ndarray, bg_class) -> dict:
    """Additive per-video counts for the standard (MS-TCN) evaluator."""
    p = [_NAMES[i] for i in pred]
    g = [_NAMES[i] for i in gt]
    counts = np.array([f_counts(p, g, thr, bg_class) for thr in THRESHOLDS])  # (3, tp/fp/fn)
    return {
        "correct": int((pred == gt).sum()),
        "frames": len(gt),
        "edit": edit_score(p, g, bg_class),
        "counts": counts,
        "segments": int(1 + (pred[1:] != pred[:-1]).sum()),
    }


def aggregate(stats: List[dict]) -> Dict[str, float]:
    """Dataset-level metrics over a set of videos (micro F1, frame accuracy)."""
    counts = sum(s["counts"] for s in stats)
    out = {
        "Acc": 100.0 * sum(s["correct"] for s in stats) / sum(s["frames"] for s in stats),
        "Edit": float(np.mean([s["edit"] for s in stats])),
    }
    for (tp, fp, fn), key in zip(counts, ("F1@10", "F1@25", "F1@50")):
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        out[key] = 100.0 * (2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    out["Avg"] = float(np.mean([out[k] for k in ("F1@10", "F1@25", "F1@50", "Edit", "Acc")]))
    out["Segments"] = float(np.mean([s["segments"] for s in stats]))
    return out


def _score_config(params: dict) -> Dict[str, Dict[str, dict]]:
    """Per-protocol, per-video counts for one configuration."""
    out = {name: {} for name in PROTOCOLS}
    for vid, gt in _GT.items():
        E = _BASE[params["table_prompts"]][vid].copy()
        E[:, _BG[0]] += params["bias"] + params["change_weight"] * _CHANGE[vid]
        N = E.shape[1]
        cost = grammar_transitions(N, _BG[0], params["switch_background"], params["switch_action"])
        dur = [params["min_action"]] * N
        dur[_BG[0]] = params["min_background"]
        pred = viterbi_min_duration(E, cost, dur)
        for name, bg_class in PROTOCOLS.items():
            out[name][vid] = _video_stats(pred, gt, bg_class)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embeddings", default="outputs/gtea/embeddings_verb11")
    ap.add_argument("--config", default="configs/gtea/verb11_ovtas_v4.yaml")
    ap.add_argument("--out-dir", default="results/gtea/04_ovtas_v4/metrics")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--select-by", choices=sorted(PROTOCOLS), default="standard",
                    help="protocol whose Avg picks each fold's configuration")
    args = ap.parse_args()

    cfg = load_config(args.config)
    encoder = build_encoder(cfg)
    mapping, targets = compound_mapping(cfg.data.name)
    grounding = CompoundGrounding.from_mapping(mapping, targets)
    if "background" not in targets:
        raise SystemExit("OVTAS v4 needs a 'background' target label")
    background = list(targets).index("background")

    files = sorted(glob.glob(os.path.join(args.embeddings, "*.npz")))
    if not files:
        raise SystemExit(f"no cached embeddings in {args.embeddings}")
    frames, gt = {}, {}
    for path in files:
        z = np.load(path, allow_pickle=True)
        vid = os.path.basename(path)[:-4]
        frames[vid], gt[vid] = z["frame_embeddings"], z["frame_labels"]

    # Background bias and change cue are added per configuration, so the
    # pipelines here compute scores with both switched off.
    base = {}
    for table in GRID["table_prompts"]:
        pipe = OVTASv4Pipeline(
            grounding,
            encoder,
            faes_pp_config=cfg.faes_pp,
            background_config=BackgroundConfig(table_prompts=table, bias=0.0, change_weight=0.0),
            pool_temperature=cfg.grounding.pool_temperature,
        )
        base[table] = {vid: pipe.scores(X) for vid, X in frames.items()}
    window = cfg.background.change_window
    change = {vid: visual_change(X, window) for vid, X in frames.items()}

    keys = list(GRID)
    configs = [dict(zip(keys, values)) for values in itertools.product(*GRID.values())]
    print(f"scoring {len(configs)} configurations x {len(gt)} videos ...")
    with Pool(args.workers, initializer=_init, initargs=(base, change, gt, list(targets), background)) as pool:
        results: List[Dict[str, Dict[str, dict]]] = pool.map(_score_config, configs, chunksize=16)

    def score(i, vids, protocol):
        return aggregate([results[i][protocol][v] for v in vids])

    folds = sorted({vid.split("_")[0] for vid in gt})
    held_out = {name: [] for name in PROTOCOLS}
    report = {"selected_by": args.select_by, "folds": {}}
    for subject in folds:
        test = [v for v in gt if v.startswith(subject + "_")]
        train = [v for v in gt if v not in test]
        best = max(range(len(configs)), key=lambda i: score(i, train, args.select_by)["Avg"])
        for name in PROTOCOLS:
            held_out[name] += [results[best][name][v] for v in test]
        report["folds"][subject] = {
            "chosen": configs[best],
            "train_Avg": score(best, train, args.select_by)["Avg"],
            "test": {name: score(best, test, name) for name in PROTOCOLS},
        }
        print(f"{subject}: train Avg {report['folds'][subject]['train_Avg']:.2f} -> held-out Avg "
              f"{report['folds'][subject]['test'][args.select_by]['Avg']:.2f}  {configs[best]}")

    # Held-out predictions from all four folds, scored as one 28-video set.
    report["held_out"] = {name: aggregate(stats) for name, stats in held_out.items()}
    # How many folds chose each value; ties are left visible, not broken.
    report["votes"] = {
        k: {str(v): n for v, n in Counter(f["chosen"][k] for f in report["folds"].values()).items()}
        for k in keys
    }
    for name, m in report["held_out"].items():
        print(f"held-out, {name:19s}:", "  ".join(f"{k}={m[k]:.2f}" for k in METRICS))
    print("votes per parameter:", report["votes"])

    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"cross_validation_{args.select_by}.json")
    with open(path, "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
