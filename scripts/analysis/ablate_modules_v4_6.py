"""
Ablation: frozen OVTAS v4.6 with one module removed at a time (own-action
setting, SigLIP-M2). Breakfast uses every 4th video. Paired bootstrap 95% CI
over videos. Writes results/module_ablation_v4_6.json.

Usage: python scripts/analysis/ablate_modules_v4_6.py
"""

import dataclasses as dc
import json
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from ovtas.config import EncoderConfig, OVTASConfig, _dict_to_dataclass  # noqa: E402
from ovtas.data.datasets import COMPOUND_MAPPINGS  # noqa: E402
from ovtas.data.mstcn_layout import iterate_dataset, read_mapping  # noqa: E402
from ovtas.metrics.standard_protocol import evaluate_dataset  # noqa: E402
from ovtas.ovtas_v4_3 import OVTASv43Config, OVTASv43Pipeline  # noqa: E402
from ovtas.runner import build_encoder  # noqa: E402
from run_frozen_v4_3 import is_no_action  # noqa: E402

KEYS = ["F1@10", "F1@25", "F1@50", "Edit", "Acc", "Avg"]
STEP = {"gtea": 1, "50salads": 1, "breakfast": 4}


def variants(c):
    t = c.timing
    return {
        "full v4.6": c,
        "no self-attention": dc.replace(c, fusion_weight=0.0),
        "no state cue": dc.replace(c, state_change=dc.replace(c.state_change, weight=0.0)),
        "no prototypes": dc.replace(c, prototype_weight=0.0),
        "no share rule": dc.replace(c, timing=dc.replace(t, share_min=0.0)),
        "raw tau (no denoise)": dc.replace(c, timing=dc.replace(t, tau_denoise_steps=0)),
        "untied background cost": dc.replace(c, timing=dc.replace(t, switch_background=0.0)),
        "no min lengths": dc.replace(c, timing=dc.replace(t, share_min=0.0, min_action=0.0, min_background=0.0)),
        "no decoder penalties": dc.replace(c, prototype_weight=0.0, timing=dc.replace(
            t, share_min=0.0, min_action=0.0, min_background=0.0, switch_action=0.0, switch_background=0.0)),
    }


def main():
    raw = yaml.safe_load(open("configs/ovtas_v4_6.yaml"))
    cfg = _dict_to_dataclass(OVTASv43Config, raw["ovtas_v4_3"])
    enc = build_encoder(OVTASConfig(encoder=_dict_to_dataclass(EncoderConfig, raw["encoder"])))
    spec = yaml.safe_load(open("configs/datasets.yaml"))
    rng = np.random.default_rng(0)
    ev = lambda p: evaluate_dataset(p, bg_class=("background",))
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
        out[name] = {"videos": len(items)}
        base = None
        for vname, c in variants(cfg).items():
            pipe = OVTASv43Pipeline(enc, targets, c, mapping)
            pairs = []
            for X, gt in items:
                ids = sorted({targets.index(x) for x in gt} | {pipe.background})
                pairs.append(([targets[i] for i in pipe.run(X, fps=1, allowed=ids).labels], gt))
            m = ev(pairs)
            row = {k: m[k] for k in KEYS}
            if base is None:
                base = pairs
            else:
                boots = []
                for _ in range(200):
                    idx = rng.integers(0, len(pairs), len(pairs))
                    boots.append(ev([base[i] for i in idx])["Avg"] - ev([pairs[i] for i in idx])["Avg"])
                row["module_gain"] = out[name]["full v4.6"]["Avg"] - m["Avg"]
                row["ci95"] = [float(x) for x in np.percentile(boots, [2.5, 97.5])]
            out[name][vname] = row
            print(name, vname, {k: round(v, 2) for k, v in row.items() if k in ("Avg", "module_gain")}, row.get("ci95"), flush=True)
            json.dump(out, open("results/module_ablation_v4_6.json", "w"), indent=2)


if __name__ == "__main__":
    main()
