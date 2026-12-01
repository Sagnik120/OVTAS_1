"""
Component ablation for OVTAS v4 on GTEA (all 28 videos).

Starts from OVTAS++'s decoder input and adds OVTAS v4's components one
at a time, so each row isolates one contribution:

    OVTAS++                       flat-penalty Viterbi (penalty 3)
    + minimum duration            same flat penalty, minimum segment lengths
    + background grammar          action->action expensive, via background cheap
    + table-overview prompts      new background text prompts   (= OVTAS v4)

and two components that cross-validation switched *off*, to show what
they do:

    + background bias 1.0         more background predicted
    + visual-change cue 0.3

Each row is scored with the MS-TCN evaluator under both protocols
(``std_*``: background segments excluded from Edit/F1; ``bg_*``: counted),
plus ``Short`` (segments under 4 frames) and background recall, which
expose a decoder that games Edit with 1-frame background stubs.

Usage:
    python scripts/analysis/ablate_ovtas_v4.py --out results/gtea/04_ovtas_v4/metrics/ablation.csv
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import sys
from dataclasses import replace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from ovtas.config import load_config  # noqa: E402
from ovtas.data.datasets import compound_mapping  # noqa: E402
from ovtas.metrics import labels_to_segments  # noqa: E402
from ovtas.metrics.standard_protocol import evaluate_dataset  # noqa: E402
from ovtas.ovtas_v4 import OVTASv4Pipeline  # noqa: E402
from ovtas.runner import ArchitectureRunner, build_encoder  # noqa: E402
from ovtas.stage1_faes import CompoundGrounding  # noqa: E402

SCORES = ["Acc", "Edit", "F1@10", "F1@25", "F1@50", "Avg"]
COLUMNS = ([f"std_{k}" for k in SCORES] + [f"bg_{k}" for k in SCORES]
           + ["Segments", "Short", "BgRecall"])


def _row(preds, videos, names) -> dict:
    pairs = [([names[i] for i in p], [names[i] for i in z["frame_labels"]]) for p, z in zip(preds, videos)]
    out = {f"std_{k}": v for k, v in evaluate_dataset(pairs).items()}
    out.update({f"bg_{k}": v for k, v in evaluate_dataset(pairs, bg_class=()).items()})
    gts = [z["frame_labels"] for z in videos]
    bg = names.index("background")
    out["Segments"] = float(np.mean([1 + (p[1:] != p[:-1]).sum() for p in preds]))
    out["Short"] = float(np.mean([sum(s.length < 4 for s in labels_to_segments(p)) for p in preds]))
    allp, allg = np.concatenate(preds), np.concatenate(gts)
    out["BgRecall"] = float(100 * np.mean(allp[allg == bg] == bg))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embeddings", default="outputs/gtea/embeddings_verb11")
    ap.add_argument("--config", default="configs/gtea/verb11_ovtas_v4.yaml")
    ap.add_argument("--pp-config", default="configs/gtea/verb11_ovtas_plus_plus.yaml")
    ap.add_argument("--out", default="results/gtea/04_ovtas_v4/metrics/ablation.csv")
    args = ap.parse_args()

    cfg = load_config(args.config)
    encoder = build_encoder(cfg)
    mapping, targets = compound_mapping(cfg.data.name)
    grounding = CompoundGrounding.from_mapping(mapping, targets)

    final_bg, final_dec = cfg.background, cfg.duration_decoder
    no_bg = replace(final_bg, table_prompts=False)
    flat = replace(final_dec, switch_background=3.0, switch_action=3.0)
    steps = [
        ("+ minimum duration", no_bg, flat),
        ("+ background grammar", no_bg, final_dec),
        ("+ table-overview prompts (= OVTAS v4)", final_bg, final_dec),
        ("  (off in v4) + background bias 1.0", replace(final_bg, bias=1.0), final_dec),
        ("  (off in v4) + visual-change cue 0.3", replace(final_bg, change_weight=0.3), final_dec),
    ]

    files = sorted(glob.glob(os.path.join(args.embeddings, "*.npz")))
    if not files:
        raise SystemExit(f"no cached embeddings in {args.embeddings}")
    videos = [np.load(p, allow_pickle=True) for p in files]

    names = list(targets)
    rows = []
    pp = ArchitectureRunner(load_config(args.pp_config), encoder, targets)
    rows.append(("OVTAS++", _row([pp.predict(z["frame_embeddings"]) for z in videos], videos, names)))

    embeddings = {}
    for name, bg, dec in steps:
        pipe = OVTASv4Pipeline(grounding, encoder, faes_pp_config=cfg.faes_pp, background_config=bg,
                               decoder_config=dec, pool_temperature=cfg.grounding.pool_temperature)
        if bg.table_prompts in embeddings:  # text side depends only on the prompt choice
            pipe._action_embeddings = embeddings[bg.table_prompts]
        embeddings[bg.table_prompts] = pipe.action_embeddings()
        preds = [pipe.run(frame_embeddings=z["frame_embeddings"]).predicted_labels for z in videos]
        rows.append((name, _row(preds, videos, names)))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["step"] + COLUMNS)
        for name, m in rows:
            writer.writerow([name] + [f"{m[c]:.2f}" for c in COLUMNS])
            print(f"{name:40s}" + " ".join(f"{c}={m[c]:6.2f}" for c in
                  ("std_Edit", "std_Avg", "bg_Edit", "bg_Avg", "Segments", "Short", "BgRecall")))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
