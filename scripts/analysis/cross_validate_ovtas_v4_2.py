"""
Strictly nested leave-one-subject-out cross-validation of OVTAS v4.2.

For each held-out subject, every tuned value (state-change weight and
window, decoder switch costs and minimum action length, prototype
weight) is chosen together on the other three subjects only, then
scored on the held-out subject. Runs through the package code
(``OVTASv42Pipeline``), scored with the MS-TCN evaluator under the
standard protocol (background excluded from Edit / F1).

Also reports two controls under the same nested procedure:

    no_state_change   weight 0 (= OVTAS v4.1 in the v4.2 code path)
    reversed          before/after states swapped for every verb; if the
                      cue is meaningful this must score clearly worse

Usage:
    python scripts/analysis/cross_validate_ovtas_v4_2.py \
        --out results/gtea/06_ovtas_v4_2/metrics/cross_validation.json
"""

from __future__ import annotations

import argparse
import dataclasses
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
from ovtas.data.datasets import COMPOUND_MAPPINGS  # noqa: E402
from ovtas.metrics.standard_protocol import edit_score, f_counts  # noqa: E402
from ovtas.ovtas_v4_1 import refine_with_prototypes  # noqa: E402
from ovtas.ovtas_v4_2 import OVTASv42Pipeline, seconds_to_frames  # noqa: E402
from ovtas.ovtas_v4_2.pipeline import make_decoder  # noqa: E402
from ovtas.runner import build_encoder  # noqa: E402

CUE_GRID = dict(weight=[0.0, 0.1, 0.15, 0.25, 0.35], window_seconds=[2.0, 2.67, 3.33, 4.0, 5.0])
DECODER_GRID = dict(switch_background=[0.0, 0.25], switch_action=[8.0, 20.0],
                    min_action_seconds=[0.33, 0.67], prototype_weight=[0.0, 0.2])
THRESHOLDS = (0.10, 0.25, 0.50)

_JOB: Dict = {}


def _init(job) -> None:
    _JOB.update(job)


def _stats(pred, gt, names) -> dict:
    p = [names[i] for i in pred]
    g = [names[i] for i in gt]
    return {"correct": int((pred == gt).sum()), "frames": len(gt), "edit": edit_score(p, g),
            "counts": np.array([f_counts(p, g, t) for t in THRESHOLDS]),
            "segments": int(1 + (pred[1:] != pred[:-1]).sum())}


def _decode_all(args):
    cue_key, dec = args
    fps, names = _JOB["fps"], _JOB["names"]
    decoder_cfg = dataclasses.replace(
        _JOB["decoder"], switch_background=dec["switch_background"],
        switch_action=dec["switch_action"], min_action_seconds=dec["min_action_seconds"])
    decode = make_decoder(decoder_cfg, len(names), _JOB["background"], fps)
    out = {}
    for vid, (X, gt) in _JOB["videos"].items():
        S = _JOB["scores"][cue_key][vid]
        pred = refine_with_prototypes(S, X, decode, dec["prototype_weight"], 1, _JOB["min_frames"])
        out[vid] = _stats(pred, gt, names)
    return out


def aggregate(stats: List[dict]) -> Dict[str, float]:
    counts = sum(s["counts"] for s in stats)
    out = {"Acc": 100.0 * sum(s["correct"] for s in stats) / sum(s["frames"] for s in stats),
           "Edit": float(np.mean([s["edit"] for s in stats]))}
    for (tp, fp, fn), key in zip(counts, ("F1@10", "F1@25", "F1@50")):
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        out[key] = 100.0 * (2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    out["Avg"] = float(np.mean([out[k] for k in ("F1@10", "F1@25", "F1@50", "Edit", "Acc")]))
    out["Segments"] = float(np.mean([s["segments"] for s in stats]))
    return out


def nested(stats, cfgs, vids) -> dict:
    held, chosen = [], {}
    for subject in sorted({v.split("_")[0] for v in vids}):
        test = [v for v in vids if v.startswith(subject + "_")]
        train = [v for v in vids if v not in test]
        best = max(range(len(cfgs)), key=lambda i: aggregate([stats[i][v] for v in train])["Avg"])
        chosen[subject] = cfgs[best]
        held += [stats[best][v] for v in test]
    full = max(range(len(cfgs)), key=lambda i: aggregate(list(stats[i].values()))["Avg"])
    return {"held_out": aggregate(held), "chosen_per_fold": chosen,
            "votes": {k: dict(Counter(str(c[k]) for c in chosen.values())) for k in cfgs[0]},
            "tuned_on_all_videos": {"config": cfgs[full],
                                    "score_optimistic": aggregate(list(stats[full].values()))}}


def run_variant(pipe, fps, videos, names, workers) -> tuple:
    cue_cfgs = [dict(zip(CUE_GRID, v)) for v in itertools.product(*CUE_GRID.values())]
    cue_cfgs = [c for c in cue_cfgs if c["weight"] or c["window_seconds"] == CUE_GRID["window_seconds"][0]]
    base = pipe.config
    scores = {}
    for i, c in enumerate(cue_cfgs):
        pipe.config = dataclasses.replace(base, state_change=dataclasses.replace(base.state_change, **c))
        scores[i] = {vid: pipe.scores(X, fps) for vid, (X, _) in videos.items()}
    pipe.config = base
    dec_cfgs = [dict(zip(DECODER_GRID, v)) for v in itertools.product(*DECODER_GRID.values())]
    jobs = [(i, d) for i in range(len(cue_cfgs)) for d in dec_cfgs]
    with Pool(workers, initializer=_init,
              initargs=({"decoder": base.decoder, "background": pipe.background, "fps": fps,
                         "min_frames": seconds_to_frames(base.prototypes.min_seconds, fps),
                         "names": names, "videos": videos, "scores": scores},)) as pool:
        stats = pool.map(_decode_all, jobs, chunksize=4)
    cfgs = [{**cue_cfgs[i], **d} for i, d in jobs]
    return stats, cfgs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embeddings", default="outputs/gtea/embeddings_verb11")
    ap.add_argument("--config", default="configs/gtea/verb11_ovtas_v4_2.yaml")
    ap.add_argument("--out", default="results/gtea/06_ovtas_v4_2/metrics/cross_validation.json")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--encoder-tag", default=None,
                    help="tag from configs/gtea/encoders.yaml: swap in that encoder and its embeddings")
    ap.add_argument("--no-controls", action="store_true", help="skip the reversed-states control")
    ap.add_argument("--spec", default="configs/gtea/encoders.yaml",
                    help="encoder list for --encoder-tag (configs/gtea/release_encoders.yaml = authors' features)")
    ap.add_argument("--embeddings-root", default=None,
                    help="folder holding <tag>/ embeddings (default depends on --spec)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.encoder_tag:
        import yaml
        from ovtas.config import EncoderConfig
        entry = {e["tag"]: e for e in yaml.safe_load(open(args.spec))["encoders"]}[args.encoder_tag]
        is_release = "release" in os.path.basename(args.spec)
        root = args.embeddings_root or os.path.join("outputs", "gtea",
                                                    "release_embeddings" if is_release else "embeddings")
        cfg = dataclasses.replace(cfg, encoder=EncoderConfig(**{**dataclasses.asdict(cfg.encoder), **entry["encoder"]}))
        args.embeddings = entry.get("out_dir", os.path.join(root, args.encoder_tag))
        if args.out == ap.get_default("out"):
            prefix = "release_" if is_release else ""
            args.out = args.out.replace(".json", f"_{prefix}{args.encoder_tag}.json")
    fps = cfg.data.fps / max(1, cfg.data.frame_stride)
    mapping, targets = COMPOUND_MAPPINGS.get(cfg.data.name, (None, None))
    encoder = build_encoder(cfg)

    videos = {}
    for path in sorted(glob.glob(os.path.join(args.embeddings, "*.npz"))):
        z = np.load(path, allow_pickle=True)
        names = targets or [str(n) for n in z["label_names"]]
        videos[os.path.basename(path)[:-4]] = (z["frame_embeddings"].astype(np.float64),
                                               z["frame_labels"].astype(np.int64))
    if not videos:
        raise SystemExit(f"no cached embeddings in {args.embeddings}")
    vids = sorted(videos)

    report = {"protocol": "standard (background excluded from Edit/F1)", "fps": fps, "variants": {}}
    pipe = OVTASv42Pipeline(encoder, names, cfg.ovtas_v4_2, mapping)
    stats, cfgs = run_variant(pipe, fps, videos, names, args.workers)
    report["variants"]["ovtas_v4_2"] = nested(stats, cfgs, vids)
    plain = [i for i, c in enumerate(cfgs) if c["weight"] == 0]
    report["variants"]["no_state_change"] = nested([stats[i] for i in plain], [cfgs[i] for i in plain], vids)

    # Control: every verb's before/after states swapped.
    if not args.no_controls:
        sc = cfg.ovtas_v4_2.state_change
        swapped = {v: (b, a) for v, (a, b) in sc.verbs.items()}
        rev_cfg = dataclasses.replace(cfg.ovtas_v4_2, state_change=dataclasses.replace(sc, verbs=swapped))
        rev_pipe = OVTASv42Pipeline(encoder, names, rev_cfg, mapping)
        stats_r, cfgs_r = run_variant(rev_pipe, fps, videos, names, args.workers)
        keep = [i for i, c in enumerate(cfgs_r) if c["weight"] > 0]
        report["variants"]["reversed_states_control"] = nested([stats_r[i] for i in keep],
                                                               [cfgs_r[i] for i in keep], vids)

    for name, r in report["variants"].items():
        m = r["held_out"]
        print(f"{name:24s} held-out: " + "  ".join(
            f"{k}={m[k]:.2f}" for k in ("Acc", "Edit", "F1@10", "F1@25", "F1@50", "Avg", "Segments")))
    print("votes (ovtas_v4_2):", report["variants"]["ovtas_v4_2"]["votes"])
    print("tuned on all videos:", report["variants"]["ovtas_v4_2"]["tuned_on_all_videos"]["config"])
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=2, default=float)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
