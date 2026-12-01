"""
Run the frozen, universal OVTAS v4.3 on any benchmark in configs/datasets.yaml.

One model configuration (configs/ovtas_v4_3.yaml) is used for every dataset;
the script refuses to run unless its SHA-256 matches FROZEN_RECORD in
results/v4_3_FROZEN_RECORD.md (written before any non-GTEA v4.3 result).

Evaluation: MS-TCN evaluator. All "no action" labels (any of
DEFAULT_NO_ACTION_LABELS, e.g. background / SIL / action_start / action_end)
are treated as one class and excluded from Edit/F1 (standard protocol);
accuracy is over all frames. The background-included variant is stored too.

Usage:
    python scripts/analysis/run_frozen_v4_3.py --dataset breakfast
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from ovtas.config import EncoderConfig, OVTASConfig, _dict_to_dataclass  # noqa: E402
from ovtas.data.datasets import COMPOUND_MAPPINGS  # noqa: E402
from ovtas.data.mstcn_layout import iterate_dataset, read_mapping  # noqa: E402
from ovtas.metrics.standard_protocol import evaluate_dataset  # noqa: E402
from ovtas.ovtas_v4_3 import DEFAULT_NO_ACTION_LABELS, OVTASv43Config, OVTASv43Pipeline  # noqa: E402
from ovtas.ovtas_v4_7 import TransductivePrototypes, collect_evidence  # noqa: E402
from ovtas.runner import build_encoder  # noqa: E402

VERSIONS = {  # version: (frozen config, frozen record, results folder)
    "v4_3": ("configs/ovtas_v4_3.yaml", "results/v4_3_FROZEN_RECORD.md", "08_ovtas_v4_3"),
    "v4_4": ("configs/ovtas_v4_4.yaml", "results/v4_4_FROZEN_RECORD.md", "09_ovtas_v4_4"),
    "v4_5": ("configs/ovtas_v4_5.yaml", "results/v4_5_FROZEN_RECORD.md", "10_ovtas_v4_5"),
    "v4_6": ("configs/ovtas_v4_6.yaml", "results/v4_6_FROZEN_RECORD.md", "11_ovtas_v4_6"),
    "v4_7": ("configs/ovtas_v4_7.yaml", "results/v4_7_FROZEN_RECORD.md", "12_ovtas_v4_7"),
}
CONFIG, RECORD, OUT = VERSIONS["v4_3"]
METRICS = ["Acc", "Edit", "F1@10", "F1@25", "F1@50", "Avg"]
NO_ACTION = "no_action"


def check_frozen() -> str:
    actual = hashlib.sha256(open(CONFIG, "rb").read()).hexdigest()
    found = re.search(r"SHA-256 \| `([0-9a-f]{64})`", open(RECORD).read())
    if not found or found.group(1) != actual:
        raise SystemExit(f"{CONFIG} does not match the frozen record; refusing to run.")
    return actual


def is_no_action(label: str) -> bool:
    return label.lower() in DEFAULT_NO_ACTION_LABELS or label.lower().replace("_", " ") in DEFAULT_NO_ACTION_LABELS


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--limit", type=int, default=None, help="only the first N videos (smoke test)")
    ap.add_argument("--label-set", choices=["all", "task", "video", "ordered"], default="all",
                    help="all: every dataset action (strict zero-shot); task: actions of the video's task, "
                         "built from the OTHER videos of that task (no leakage); video: the actions present "
                         "in this video's ground truth (action-set setting); ordered: those actions in their "
                         "order of first appearance, one segment each (what the paper's OT prior relies on)")
    ap.add_argument("--vlm", default="SigLIP-M2", help="a VLM from configs/vlms.yaml (frame features + text encoder)")
    ap.add_argument("--version", choices=sorted(VERSIONS), default="v4_3")
    args = ap.parse_args()
    global CONFIG, RECORD, OUT
    CONFIG, RECORD, OUT = VERSIONS[args.version]
    digest = check_frozen()

    spec = yaml.safe_load(open("configs/datasets.yaml"))[args.dataset]
    raw = yaml.safe_load(open(CONFIG))
    cfg = _dict_to_dataclass(OVTASv43Config, raw["ovtas_v4_3"])
    vlm = dict(yaml.safe_load(open("configs/vlms.yaml"))[args.vlm])
    spec["features"] = os.path.join(os.path.dirname(spec["features"]), vlm.pop("folder"))
    if not os.path.isdir(spec["features"]):
        raise SystemExit(f"no {args.vlm} features for {args.dataset}: {spec['features']}")
    enc = build_encoder(OVTASConfig(encoder=_dict_to_dataclass(EncoderConfig, {**raw["encoder"], "pretrained": None, **vlm})))

    labels = read_mapping(spec["labels"])
    mapping = None
    if spec.get("compound_mapping"):
        mapping, targets = COMPOUND_MAPPINGS[spec["compound_mapping"]]
        targets = list(targets)
    else:
        targets = [l for l in labels if not is_no_action(l)] + ["background"]
    pipe = OVTASv43Pipeline(enc, targets, cfg, mapping)

    def unify(names):
        return [NO_ACTION if is_no_action(n) else n for n in names]

    items = []
    for k, (video, X, gt) in enumerate(iterate_dataset(spec["labels"], spec["features"])):
        if args.limit and k >= args.limit:
            break
        if mapping and gt and gt[0] not in targets:            # GTEA compound labels -> verbs
            gt = [mapping.get(g, g) for g in gt]
        items.append((video, X, gt))

    def task_of(video: str) -> str:
        # Task = last '_'-separated name part, with digits/case removed:
        # GTEA "S1_Cheese_C1" -> "cheese", Breakfast "P03_cam01_P03_cereals" -> "cereals",
        # 50 Salads "rgb-01-1" -> "" (one task). Derived from file names only.
        parts = [p for p in re.split(r"[_\-]", video) if p and not re.fullmatch(r"[A-Za-z]?\d+|cam\d+|webcam\d+|stereo\d+|rgb", p, re.I)]
        return parts[-1].lower() if parts else ""

    present = {v: {targets.index(g) for g in set(gt) if g in targets} for v, _, gt in items}
    no_action = pipe.background

    def order_for(gt):
        if args.label_set != "ordered":
            return None
        to_target = lambda g: no_action if is_no_action(g) and no_action is not None else targets.index(g)
        return list(dict.fromkeys(to_target(g) for g in gt))

    def allowed_for(video):
        if args.label_set in ("all", "ordered"):
            return None
        if args.label_set == "video":
            ids = set(present[video])
        else:  # task vocabulary from the OTHER videos of the same task (leave-one-out)
            others = [present[v] for v, _, _ in items if v != video and task_of(v) == task_of(video)]
            ids = set().union(*others) if others else set(range(len(targets)))
        if no_action is not None:
            ids.add(no_action)
        return sorted(ids)

    # v4.7: transductive pass over all (unlabelled) videos; labels are never read here.
    trans = raw.get("transductive")
    cache = {}
    if trans:
        evidence = []
        for video, X, _ in items:
            tau = pipe.time_scale(X)
            S = pipe.v42.scores(X, fps=tau)
            allowed = allowed_for(video)
            usable = list(allowed if allowed is not None else range(len(targets)))   # incl. no-action, as in the pilot
            evidence.append(collect_evidence(X, S, usable, trans["confident_share"]))
            cache[video] = (tau, S)
        protos = TransductivePrototypes(evidence)

    pairs, taus, segs, gtsegs = [], [], [], []
    for k, (video, X, gt) in enumerate(items):
        if trans:
            tau, S = cache[video]
            S = protos.adapt(X, S, exclude=k)
        else:
            tau, S = pipe.time_scale(X), None
        pred = [targets[i] for i in pipe.run(X, fps=spec["fps"], tau=tau, allowed=allowed_for(video),
                                              order=order_for(gt), scores=S).labels]
        p, g = unify(pred), unify(gt)
        pairs.append((p, g)); taus.append(tau)
        segs.append(1 + sum(a != b for a, b in zip(p[:-1], p[1:])))
        gtsegs.append(1 + sum(a != b for a, b in zip(g[:-1], g[1:])))

    m = evaluate_dataset(pairs, bg_class=(NO_ACTION,))
    m_bg = evaluate_dataset(pairs, bg_class=())
    out = {"dataset": args.dataset, "vlm": args.vlm, "label_set": args.label_set, "videos": len(pairs), "frozen_config_sha256": digest,
           "tau_median_frames": float(np.median(taus)), "segments": float(np.mean(segs)),
           "ground_truth_segments": float(np.mean(gtsegs)), "standard": m, "background_included": m_bg}
    os.makedirs(f"results/{args.dataset}/{OUT}/metrics", exist_ok=True)
    if not args.limit:
        json.dump(out, open(f"results/{args.dataset}/{OUT}/metrics/frozen_results_{args.label_set}"
                              + ("" if args.vlm == "SigLIP-M2" else f"_{args.vlm}") + ".json", "w"), indent=2)
    print(f"{args.version} {args.vlm} {args.dataset} [{args.label_set}]: {len(pairs)} videos, tau median {np.median(taus):.0f} frames | "
          + "  ".join(f"{k}={m[k]:.2f}" for k in METRICS)
          + f" | segments {np.mean(segs):.1f} (GT {np.mean(gtsegs):.1f}) | bg-incl Avg {m_bg['Avg']:.2f}")


if __name__ == "__main__":
    main()
