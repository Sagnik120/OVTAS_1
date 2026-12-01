"""
Strictly nested leave-one-subject-out cross-validation of OVTAS v4.1.

For each held-out subject, the decoder settings and the prototype
weight are tuned *together* on the other three subjects, and the chosen
configuration is scored on the held-out one. No setting is fixed in
advance from all 28 videos, so every reported number is genuinely
held out.

Two decoders are evaluated with and without prototype refinement:

    min_duration   OVTAS v4's background-grammar minimum-duration Viterbi
    semi_markov    explicit-duration (gamma) semi-Markov Viterbi

Scored with the MS-TCN evaluator under the standard protocol
(background segments excluded from Edit and F1).

Usage:
    python scripts/analysis/cross_validate_ovtas_v4_1.py \
        --out results/gtea/05_ovtas_v4_1/metrics/cross_validation.json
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
from ovtas.ovtas_v4 import OVTASv4Pipeline, grammar_transitions, viterbi_min_duration  # noqa: E402
from ovtas.ovtas_v4_1 import gamma_log_duration, refine_with_prototypes, semi_markov_viterbi  # noqa: E402
from ovtas.runner import build_encoder  # noqa: E402
from ovtas.stage1_faes import CompoundGrounding  # noqa: E402

WEIGHTS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
GRIDS = {
    "min_duration": dict(switch_background=[0.0, 0.25, 0.5], switch_action=[8.0, 20.0],
                         min_background=[5, 8], min_action=[5, 10], weight=WEIGHTS),
    "semi_markov": dict(duration_weight=[1.0, 2.0], mean_action=[50.0, 70.0, 100.0],
                        mean_background=[8.0], shape=[4.0, 6.0], switch_background=[0.25, 1.0],
                        weight=[0.0, 0.1, 0.2, 0.3]),
}
MAX_DURATION = 600
MIN_FRAMES = 30
THRESHOLDS = (0.10, 0.25, 0.50)

_DATA: Dict[str, tuple] = {}
_NAMES: List[str] = []
_BG: List[int] = [0]


def _init(data, names, background) -> None:
    _DATA.update(data)
    _NAMES[:] = names
    _BG[0] = background


def _decoder(name: str, c: dict):
    bg = _BG[0]

    def decode(S: np.ndarray) -> np.ndarray:
        N = S.shape[1]
        if name == "min_duration":
            cost = grammar_transitions(N, bg, c["switch_background"], c["switch_action"])
            dur = [c["min_action"]] * N
            dur[bg] = c["min_background"]
            return viterbi_min_duration(S, cost, dur)
        cost = grammar_transitions(N, bg, c["switch_background"], 20.0)
        means = [c["mean_action"]] * N
        means[bg] = c["mean_background"]
        logdur = np.stack([gamma_log_duration(MAX_DURATION, m, c["shape"]) for m in means], 1)
        return semi_markov_viterbi(S, cost, logdur * c["duration_weight"])

    return decode


def _stats(pred: np.ndarray, gt: np.ndarray) -> dict:
    p = [_NAMES[i] for i in pred]
    g = [_NAMES[i] for i in gt]
    return {
        "correct": int((pred == gt).sum()),
        "frames": len(gt),
        "edit": edit_score(p, g),
        "counts": np.array([f_counts(p, g, t) for t in THRESHOLDS]),
        "segments": int(1 + (pred[1:] != pred[:-1]).sum()),
    }


def _job(args) -> Dict[str, dict]:
    name, c = args
    decode = _decoder(name, c)
    out = {}
    for vid, (X, S, gt) in _DATA.items():
        pred = refine_with_prototypes(S, X, decode, c["weight"], 1, MIN_FRAMES)
        out[vid] = _stats(pred, gt)
    return out


def aggregate(stats: List[dict]) -> Dict[str, float]:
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


def nested(stats: List[dict], cfgs: List[dict], vids: List[str]) -> dict:
    folds = sorted({v.split("_")[0] for v in vids})
    held, chosen = [], {}
    for subject in folds:
        test = [v for v in vids if v.startswith(subject + "_")]
        train = [v for v in vids if v not in test]
        best = max(range(len(cfgs)), key=lambda i: aggregate([stats[i][v] for v in train])["Avg"])
        chosen[subject] = cfgs[best]
        held += [stats[best][v] for v in test]
    votes = {k: dict(Counter(str(c[k]) for c in chosen.values())) for k in cfgs[0]}
    full = max(range(len(cfgs)), key=lambda i: aggregate(list(stats[i].values()))["Avg"])
    return {"held_out": aggregate(held), "chosen_per_fold": chosen, "votes": votes,
            "tuned_on_all_videos": {"config": cfgs[full],
                                    "score_optimistic": aggregate(list(stats[full].values()))}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embeddings", default="outputs/gtea/embeddings_verb11")
    ap.add_argument("--config", default="configs/gtea/verb11_ovtas_v4_1.yaml")
    ap.add_argument("--out", default="results/gtea/05_ovtas_v4_1/metrics/cross_validation.json")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    cfg = load_config(args.config)
    mapping, targets = compound_mapping(cfg.data.name)
    if "background" not in targets:
        raise SystemExit("OVTAS v4.1 needs a 'background' target label")
    pipe = OVTASv4Pipeline(CompoundGrounding.from_mapping(mapping, targets), build_encoder(cfg),
                           faes_pp_config=cfg.faes_pp, background_config=cfg.background,
                           decoder_config=cfg.duration_decoder,
                           pool_temperature=cfg.grounding.pool_temperature)

    data = {}
    for path in sorted(glob.glob(os.path.join(args.embeddings, "*.npz"))):
        z = np.load(path, allow_pickle=True)
        X = z["frame_embeddings"].astype(np.float64)
        data[os.path.basename(path)[:-4]] = (X, pipe.scores(X), z["frame_labels"].astype(np.int64))
    if not data:
        raise SystemExit(f"no cached embeddings in {args.embeddings}")
    vids = sorted(data)

    report = {"protocol": "standard (background excluded from Edit/F1)", "decoders": {}}
    init = (data, list(targets), list(targets).index("background"))
    for name, grid in GRIDS.items():
        cfgs = [dict(zip(grid, vs)) for vs in itertools.product(*grid.values())]
        with Pool(args.workers, initializer=_init, initargs=init) as pool:
            stats = pool.map(_job, [(name, c) for c in cfgs], chunksize=2)
        with_proto = nested(stats, cfgs, vids)
        plain = [i for i, c in enumerate(cfgs) if c["weight"] == 0]
        without = nested([stats[i] for i in plain], [cfgs[i] for i in plain], vids)
        report["decoders"][name] = {"with_prototypes": with_proto, "without_prototypes": without}
        for label, r in (("with prototypes", with_proto), ("without prototypes", without)):
            m = r["held_out"]
            print(f"{name:13s} {label:19s} held-out: " + "  ".join(
                f"{k}={m[k]:.2f}" for k in ("Acc", "Edit", "F1@10", "F1@25", "F1@50", "Avg", "Segments")))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=2, default=float)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
