"""
Strictly nested leave-one-subject-out cross-validation of OVTAS v4.3 on GTEA.

OVTAS v4.3 uses ONE universal configuration (neutral wording, every length a
multiple of the per-video time scale tau). Its multipliers are selected here,
on GTEA only; the chosen configuration is then frozen before any other dataset
is evaluated. Also reports the all-video optimum (the configuration to freeze)
and a "no state cue" variant.

Usage:
    python scripts/analysis/cross_validate_ovtas_v4_3.py                        # v4.3
    python scripts/analysis/cross_validate_ovtas_v4_3.py --tau-denoise-steps 1  # v4.4
"""

from __future__ import annotations

import argparse
import dataclasses
import glob
import itertools
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from cross_validate_ovtas_v4_2 import _stats, nested  # noqa: E402

CUE = dict(weight=[0.0, 0.25, 0.35, 0.5, 0.7], state_window=[0.7, 1.0, 1.5, 2.0, 2.85], smoothing_window=[0.3, 0.5, 0.85])
DECODER = dict(min_action=[0.35, 0.57, 1.0, 1.5], switch_action=[0.06, 0.12, 0.25, 0.46], switch_background=[0.0, 0.25])
_W = {}


def _init(w):
    _W.update(w)


def _job(args):
    from ovtas.ovtas_v4_1 import refine_with_prototypes
    from ovtas.ovtas_v4_2 import seconds_to_frames
    from ovtas.ovtas_v4_2.config import DecoderConfig
    from ovtas.ovtas_v4_2.pipeline import make_decoder
    cue_key, d = args
    t = _W["timing"]
    out = {}
    for v, (X, gt) in _W["videos"].items():
        tau = _W["tau"][v]
        min_action = max(d["min_action"], d.get("share_min", 0.0) * len(X) / (len(_W["names"]) - 1) / tau)
        dc = DecoderConfig(switch_background=d["switch_background"] * tau, switch_action=d["switch_action"] * tau,
                           min_background_seconds=t.min_background, min_action_seconds=min_action)
        dec = make_decoder(dc, len(_W["names"]), _W["bg"], fps=tau)
        pred = refine_with_prototypes(_W["scores"][cue_key][v], X, dec, 0.2, 1, seconds_to_frames(t.prototype_min, tau))
        out[v] = _stats(pred, gt, _W["names"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau-denoise-steps", type=int, default=0, help="0 = v4.3 time scale, 1 = v4.4")
    ap.add_argument("--share-min", action="store_true",
                    help="v4.6: also select the minimum-length fraction of the per-label share T/K")
    ap.add_argument("--tie-background", action="store_true",
                    help="v4.5: action<->no-action switches cost the same as action<->action")
    args = ap.parse_args()
    out_dir = ("results/gtea/11_ovtas_v4_6/metrics" if args.share_min else
               "results/gtea/10_ovtas_v4_5/metrics" if args.tie_background else
               "results/gtea/08_ovtas_v4_3/metrics" if args.tau_denoise_steps == 0 else "results/gtea/09_ovtas_v4_4/metrics")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from ovtas.config import load_config
    from ovtas.data.datasets import COMPOUND_MAPPINGS
    from ovtas.ovtas_v4_3 import OVTASv43Config, OVTASv43Pipeline
    from ovtas.runner import build_encoder

    enc = build_encoder(load_config("configs/gtea/verb11_ovtas_v4_2.yaml"))
    mapping, names = COMPOUND_MAPPINGS["gtea_verb11"]
    videos = {}
    for f in sorted(glob.glob("outputs/gtea/embeddings_verb11/*.npz")):
        z = np.load(f, allow_pickle=True)
        videos[os.path.basename(f)[:-4]] = (z["frame_embeddings"].astype(np.float64), z["frame_labels"].astype(np.int64))

    base = OVTASv43Config()
    base = dataclasses.replace(base, timing=dataclasses.replace(base.timing, tau_denoise_steps=args.tau_denoise_steps))
    probe = OVTASv43Pipeline(enc, names, base, mapping)
    tau = {v: probe.time_scale(X) for v, (X, _) in videos.items()}

    cue_cfgs = [dict(zip(CUE, x)) for x in itertools.product(*CUE.values())]
    cue_cfgs = [c for c in cue_cfgs if c["weight"] or c["state_window"] == CUE["state_window"][0]]
    scores = {}
    for i, c in enumerate(cue_cfgs):
        cfg = dataclasses.replace(base, state_change=dataclasses.replace(base.state_change, weight=c["weight"]),
                                  timing=dataclasses.replace(base.timing, state_window=c["state_window"],
                                                             smoothing_window=c["smoothing_window"]))
        p = OVTASv43Pipeline(enc, names, cfg, mapping)
        scores[i] = {v: p.v42.scores(X, fps=tau[v]) for v, (X, _) in videos.items()}

    dec_cfgs = [dict(zip(DECODER, x)) for x in itertools.product(*DECODER.values())]
    if args.tie_background:
        dec_cfgs = [{**d, "switch_background": d["switch_action"]} for d in dec_cfgs if d["switch_background"] == 0.0]
    dec_cfgs = [{**d, "share_min": c} for d in dec_cfgs for c in ((0.0, 0.1, 0.2, 0.3) if args.share_min else (0.0,))]
    jobs = [(i, d) for i in range(len(cue_cfgs)) for d in dec_cfgs]
    w = {"videos": videos, "tau": tau, "scores": scores, "names": list(names),
         "bg": probe.background, "timing": base.timing}
    with Pool(6, initializer=_init, initargs=(w,)) as pool:
        stats = pool.map(_job, jobs, chunksize=4)
    cfgs = [{**cue_cfgs[i], **d} for i, d in jobs]
    vids = sorted(videos)

    full = nested(stats, cfgs, vids)
    keep = [k for k, c in enumerate(cfgs) if c["weight"] == 0]
    no_cue = nested([stats[k] for k in keep], [cfgs[k] for k in keep], vids)
    report = {"tau_frames_median": float(np.median(list(tau.values()))),
              "ovtas_v4_3": full, "no_state_cue": no_cue}
    os.makedirs(out_dir, exist_ok=True)
    json.dump(report, open(os.path.join(out_dir, "cross_validation.json"), "w"), indent=2, default=float)
    for name, r in (("ovtas_v4_3", full), ("no_state_cue", no_cue)):
        m = r["held_out"]
        print(f"{name:13s} held-out: " + "  ".join(f"{k}={m[k]:.2f}" for k in
              ("Acc", "Edit", "F1@10", "F1@25", "F1@50", "Avg", "Segments")))
    print("votes:", full["votes"])
    print("tuned on all GTEA videos (to freeze):", full["tuned_on_all_videos"]["config"],
          "optimistic Avg %.2f" % full["tuned_on_all_videos"]["score_optimistic"]["Avg"])


if __name__ == "__main__":
    main()
