"""
Timelines: ground truth vs. the paper's method vs. OVTAS v4.2, for every GTEA video.

    Ground truth
    Paper method   OVTAS (FAES -> balanced ASOT) in the paper's own setting:
                   each video is given only the actions present in it
    OVTAS v4.2     our model, given all 11 labels (harder setting)

Both systems use the OVTAS authors' released SigLIP-Large features
(outputs/gtea/release_embeddings/siglip_large/, made by
scripts/data/import_release_features.py), so the input is identical.

Writes
    results/gtea/07_comparison/visualizations/temporal_ribbons/gt_paper_v42/<video>.png
    results/gtea/07_comparison/visualizations/temporal_ribbons/gt_paper_v42_overview.png

Usage:
    python scripts/figures/plot_gt_paper_v42.py
"""

from __future__ import annotations

import glob
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ovtas.config import load_config  # noqa: E402
from ovtas.metrics.standard_protocol import evaluate_dataset  # noqa: E402
from ovtas.runner import ArchitectureRunner, build_encoder  # noqa: E402

EMB = "outputs/gtea/release_embeddings/siglip_large"
OUT = "results/gtea/07_comparison/visualizations/temporal_ribbons"
OVERVIEW = ["S1_Cheese_C1", "S2_Coffee_C1", "S3_Tea_C1", "S4_Peanut_C1"]
FPS = 15.0
INK, INK_2, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
BACKGROUND_GRAY = "#d6d5d0"


def class_colors(n):
    tab = plt.get_cmap("tab20").colors
    return [BACKGROUND_GRAY] + [tab[i % 20] for i in range(1, n)]


def segments(y):
    return 1 + int((y[1:] != y[:-1]).sum())


def draw(ax_rows, rows, names, colors, title=None):
    for ax, (label, seq) in zip(ax_rows, rows):
        rgb = np.array([matplotlib.colors.to_rgb(colors[c]) for c in seq])[None]
        ax.imshow(rgb, aspect="auto", interpolation="nearest", extent=(0, len(seq) / FPS, 0, 1))
        ax.set_yticks([])
        ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=8.5, color=INK)
        for side in ax.spines.values():
            side.set_visible(False)
    for ax in ax_rows[:-1]:
        ax.tick_params(labelbottom=False, bottom=False)
    ax_rows[-1].tick_params(labelsize=8, colors=INK_2)
    if title:
        ax_rows[0].set_title(title, loc="left", fontsize=10, fontweight="bold", color=INK)


def main() -> None:
    files = sorted(glob.glob(os.path.join(EMB, "*.npz")))
    if not files:
        raise SystemExit(f"no features in {EMB}; run scripts/data/import_release_features.py first")
    videos = {os.path.basename(f)[:-4]: np.load(f, allow_pickle=True) for f in files}
    names = [str(n) for n in next(iter(videos.values()))["label_names"]]

    paper_cfg = load_config("configs/gtea/verb11_baseline.yaml")
    v42_cfg = load_config("configs/gtea/verb11_ovtas_v4_2.yaml")
    encoder = build_encoder(v42_cfg)
    paper = ArchitectureRunner(paper_cfg, encoder, names)
    v42 = ArchitectureRunner(v42_cfg, encoder, names)

    preds = {}
    for vid, z in videos.items():
        gt = z["frame_labels"]
        present = sorted(set(np.unique(gt).tolist()))
        preds[vid] = (gt, paper.predict(z["frame_embeddings"], allowed=present),
                      v42.predict(z["frame_embeddings"]))

    def row_label(name, gt, pred):
        m = evaluate_dataset([([names[i] for i in pred], [names[i] for i in gt])])
        return f"{name}\nacc {m['Acc']:.0f}%, Edit {m['Edit']:.0f}, {segments(pred)} seg"

    colors = class_colors(len(names))
    plt.rcParams.update({"font.family": "sans-serif", "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE})
    os.makedirs(os.path.join(OUT, "gt_paper_v42"), exist_ok=True)

    def rows_for(vid):
        gt, p, v = preds[vid]
        return [(f"Ground truth\n{segments(gt)} seg", gt),
                (row_label("Paper method\n(own-action setting)", gt, p), p),
                (row_label("OVTAS v4.2\n(all 11 labels)", gt, v), v)]

    def legend(fig, used):
        handles = [plt.Rectangle((0, 0), 1, 1, color=colors[c]) for c in used]
        fig.legend(handles, [names[c] for c in used], ncol=len(used), frameon=False,
                   loc="lower center", fontsize=8, bbox_to_anchor=(0.55, -0.01))

    for vid in videos:
        fig, axes = plt.subplots(3, 1, figsize=(13, 3.6), sharex=True, gridspec_kw={"hspace": 0.12})
        rows = rows_for(vid)
        draw(axes, rows, names, colors, f"{vid}: ground truth vs. paper method vs. OVTAS v4.2")
        axes[-1].set_xlabel("time (s)")
        legend(fig, sorted(set(np.concatenate([r[1] for r in rows]).tolist())))
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        fig.savefig(os.path.join(OUT, "gt_paper_v42", f"{vid}.png"), dpi=170)
        plt.close(fig)

    fig = plt.figure(figsize=(13, 2.5 * len(OVERVIEW) + 1.2))
    outer = fig.add_gridspec(len(OVERVIEW), 1, hspace=0.42, left=0.17, right=0.99, top=0.93, bottom=0.07)
    axes = []
    for k in range(len(OVERVIEW)):
        inner = outer[k].subgridspec(3, 1, hspace=0.08)
        axes += [fig.add_subplot(inner[r]) for r in range(3)]
    used = set()
    for k, vid in enumerate(OVERVIEW):
        rows = rows_for(vid)
        used |= set(np.concatenate([r[1] for r in rows]).tolist())
        draw(axes[3 * k:3 * k + 3], rows, names, colors, vid)
    for k in range(len(OVERVIEW)):
        axes[3 * k + 2].set_xlabel("time (s)", fontsize=8, color=INK_2)
    legend(fig, sorted(used))
    fig.suptitle("GTEA: ground truth vs. paper method vs. OVTAS v4.2 (authors' SigLIP-Large features)",
                 x=0.01, y=0.985, ha="left", fontweight="bold", color=INK)
    fig.savefig(os.path.join(OUT, "gt_paper_v42_overview.png"), dpi=170)
    plt.close(fig)

    allp = evaluate_dataset([([names[i] for i in p], [names[i] for i in g]) for g, p, _ in preds.values()])
    allv = evaluate_dataset([([names[i] for i in v], [names[i] for i in g]) for g, _, v in preds.values()])
    print("all 28 videos, standard protocol:")
    print("  paper method (own-action setting):", {k: round(allp[k], 1) for k in ("Acc", "Edit", "F1@50", "Avg")})
    print("  OVTAS v4.2 (all labels):          ", {k: round(allv[k], 1) for k in ("Acc", "Edit", "F1@50", "Avg")})
    print(f"wrote {OUT}/gt_paper_v42/ (28 videos) and gt_paper_v42_overview.png")


if __name__ == "__main__":
    main()
