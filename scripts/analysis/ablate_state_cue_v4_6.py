"""
Ablation: frozen OVTAS v4.6 with vs without the object-state change cue
(cue weight 0, everything else identical), own-action setting, every video.
Paired bootstrap 95% CI over videos. Writes results/state_cue_ablation_v4_6.json.

Usage: python scripts/analysis/ablate_state_cue_v4_6.py
"""

import dataclasses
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


def main():
    raw = yaml.safe_load(open("configs/ovtas_v4_6.yaml"))
    cfg = _dict_to_dataclass(OVTASv43Config, raw["ovtas_v4_3"])
    no_cue = dataclasses.replace(cfg, state_change=dataclasses.replace(cfg.state_change, weight=0.0))
    enc = build_encoder(OVTASConfig(encoder=_dict_to_dataclass(EncoderConfig, raw["encoder"])))
    spec = yaml.safe_load(open("configs/datasets.yaml"))
    rng = np.random.default_rng(0)
    out = {}
    for name in ["gtea", "50salads", "breakfast"]:
        s = spec[name]
        mapping = None
        if s.get("compound_mapping"):
            mapping, targets = COMPOUND_MAPPINGS[s["compound_mapping"]]
            targets = list(targets)
        else:
            targets = [l for l in read_mapping(s["labels"]) if not is_no_action(l)] + ["background"]
        with_cue = OVTASv43Pipeline(enc, targets, cfg, mapping)
        without = OVTASv43Pipeline(enc, targets, no_cue, mapping)
        bg = with_cue.background
        triggered = sorted(set(with_cue.v42.directions)) if hasattr(with_cue.v42, "directions") else []
        a, b = [], []
        for _, X, gt in iterate_dataset(s["labels"], s["features"]):
            if mapping and gt[0] not in targets:
                gt = [mapping.get(x, x) for x in gt]
            gt = ["background" if is_no_action(x) else x for x in gt]
            ids = sorted({targets.index(x) for x in gt} | {bg})
            tau = with_cue.time_scale(X)
            a.append(([targets[i] for i in with_cue.run(X, fps=1, tau=tau, allowed=ids).labels], gt))
            b.append(([targets[i] for i in without.run(X, fps=1, tau=tau, allowed=ids).labels], gt))
        ev = lambda p: evaluate_dataset(p, bg_class=("background",))
        ma, mb = ev(a), ev(b)
        n = len(a)
        boots = []
        for _ in range(300):
            idx = rng.integers(0, n, n)
            boots.append(ev([a[i] for i in idx])["Avg"] - ev([b[i] for i in idx])["Avg"])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out[name] = {"videos": n, "with_cue": {k: ma[k] for k in KEYS}, "without_cue": {k: mb[k] for k in KEYS},
                     "avg_gain": ma["Avg"] - mb["Avg"], "ci95": [float(lo), float(hi)],
                     "labels_with_state_prompts": len(triggered)}
        print(f"{name:9s} n={n} | with cue " + " ".join(f"{k}={ma[k]:.1f}" for k in KEYS)
              + f" | without " + " ".join(f"{k}={mb[k]:.1f}" for k in KEYS)
              + f" | gain {ma['Avg'] - mb['Avg']:+.2f} CI [{lo:+.2f}, {hi:+.2f}] | cue-bearing labels {len(triggered)}",
              flush=True)
    json.dump(out, open("results/state_cue_ablation_v4_6.json", "w"), indent=2)


if __name__ == "__main__":
    main()
