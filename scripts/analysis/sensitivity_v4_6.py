"""
Sensitivity of frozen OVTAS v4.6 to its settings (own-action setting, SigLIP-M2):
each value scaled by 0.5x, 0.75x, 1.25x, 1.5x, 2x, one at a time; "all lengths"
scales every tau-relative length together (tests the time-scale design).
Breakfast uses every 4th video. Writes results/sensitivity_v4_6.json.

Usage: python scripts/analysis/sensitivity_v4_6.py
"""

import dataclasses as dc
import json
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import yaml  # noqa: E402

from ablate_modules_v4_6 import STEP  # noqa: E402
from ovtas.config import EncoderConfig, OVTASConfig, _dict_to_dataclass  # noqa: E402
from ovtas.data.datasets import COMPOUND_MAPPINGS  # noqa: E402
from ovtas.data.mstcn_layout import iterate_dataset, read_mapping  # noqa: E402
from ovtas.metrics.standard_protocol import evaluate_dataset  # noqa: E402
from ovtas.ovtas_v4_3 import OVTASv43Config, OVTASv43Pipeline  # noqa: E402
from ovtas.runner import build_encoder  # noqa: E402
from run_frozen_v4_3 import is_no_action  # noqa: E402

FACTORS = [0.5, 0.75, 1.25, 1.5, 2.0]
LENGTHS = ["smoothing_window", "state_window", "min_action", "min_background", "prototype_min"]


def scaled(c, knob, f):
    t = c.timing
    if knob == "all lengths":
        return dc.replace(c, timing=dc.replace(t, **{k: getattr(t, k) * f for k in LENGTHS}))
    if knob == "switch cost":
        return dc.replace(c, timing=dc.replace(t, switch_action=t.switch_action * f, switch_background=t.switch_background * f))
    if knob == "share rule":
        return dc.replace(c, timing=dc.replace(t, share_min=t.share_min * f))
    if knob == "state weight":
        return dc.replace(c, state_change=dc.replace(c.state_change, weight=c.state_change.weight * f))
    if knob == "prototype weight":
        return dc.replace(c, prototype_weight=c.prototype_weight * f)
    raise ValueError(knob)


def main():
    raw = yaml.safe_load(open("configs/ovtas_v4_6.yaml"))
    cfg = _dict_to_dataclass(OVTASv43Config, raw["ovtas_v4_3"])
    enc = build_encoder(OVTASConfig(encoder=_dict_to_dataclass(EncoderConfig, raw["encoder"])))
    spec = yaml.safe_load(open("configs/datasets.yaml"))
    out = {}
    for name in STEP:
        s = spec[name]
        mapping = None
        if s.get("compound_mapping"):
            mapping, targets = COMPOUND_MAPPINGS[s["compound_mapping"]]
            targets = list(targets)
        else:
            targets = [l for l in read_mapping(s["labels"]) if not is_no_action(l)] + ["background"]
        items = []
        for k, (_, X, gt) in enumerate(iterate_dataset(s["labels"], s["features"])):
            if k % STEP[name]:
                continue
            if mapping and gt[0] not in targets:
                gt = [mapping.get(x, x) for x in gt]
            items.append((X, ["background" if is_no_action(x) else x for x in gt]))
        base = OVTASv43Pipeline(enc, targets, cfg, mapping)
        taus = [base.time_scale(X) for X, _ in items]
        out[name] = {}
        for knob in ["all lengths", "switch cost", "share rule", "state weight", "prototype weight"]:
            out[name][knob] = {}
            for f in FACTORS:
                pipe = OVTASv43Pipeline(enc, targets, scaled(cfg, knob, f), mapping)
                pairs = []
                for (X, gt), tau in zip(items, taus):
                    ids = sorted({targets.index(x) for x in gt} | {pipe.background})
                    pairs.append(([targets[i] for i in pipe.run(X, fps=1, tau=tau, allowed=ids).labels], gt))
                out[name][knob][str(f)] = evaluate_dataset(pairs, bg_class=("background",))["Avg"]
                print(name, knob, f, round(out[name][knob][str(f)], 2), flush=True)
                json.dump(out, open("results/sensitivity_v4_6.json", "w"), indent=2)


if __name__ == "__main__":
    main()
