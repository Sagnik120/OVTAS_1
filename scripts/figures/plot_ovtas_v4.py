"""
Figures for OVTAS v4 and the four-system comparison.

Reads only files already under results/gtea/ (run
``scripts/analysis/summarize_results.py`` and
``scripts/analysis/ablate_ovtas_v4.py`` first), so it needs no model.

Writes:
    04_ovtas_v4/architecture/OVTAS_v4.png
    0*_<system>/visualizations/confusion_matrix.png   (all four systems)
    04_ovtas_v4/visualizations/ablation.png
    07_comparison/visualizations/performance_curves/metrics_all_systems.png
    07_comparison/visualizations/performance_curves/segments_per_video.png
    07_comparison/visualizations/temporal_ribbons/all_systems/<video>_ribbon.png
    05_ovtas_v4_1/architecture/OVTAS_v4_1.png, 06_ovtas_v4_2/architecture/OVTAS_v4_2.png

Usage:
    python scripts/figures/plot_ovtas_v4.py
"""

from __future__ import annotations

import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = "results/gtea"
V4 = os.path.join(ROOT, "04_ovtas_v4")
CMP = os.path.join(ROOT, "07_comparison", "visualizations")
SYSTEMS = [
    ("01_ovtas", "OVTAS"),
    ("02_ovtas_plus", "OVTAS+"),
    ("03_ovtas_plus_plus", "OVTAS++"),
    ("04_ovtas_v4", "OVTAS v4"),
    ("05_ovtas_v4_1", "OVTAS v4.1"),
    ("06_ovtas_v4_2", "OVTAS v4.2"),
]
RIBBON_VIDEOS = ["S1_Cheese_C1", "S1_CofHoney_C1", "S1_Coffee_C1",
                 "S1_Hotdog_C1", "S1_Pealate_C1", "S1_Peanut_C1"]

# Categorical slots in fixed order (validated: CVD + normal-vision pass on light).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
#: One colour per system, same in every chart (OVTAS, OVTAS+, OVTAS++, v4, v4.1, v4.2).
SYSTEM_COLORS = [SERIES[0], SERIES[1], SERIES[2], SERIES[3], SERIES[5], SERIES[6]]
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BACKGROUND_GRAY = "#d6d5d0"

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10, "axes.edgecolor": GRID,
    "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.titlecolor": INK, "axes.titleweight": "bold", "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
})


def _load(folder: str, vid: str):
    z = np.load(os.path.join(ROOT, folder, "predictions", f"{vid}.npz"), allow_pickle=True)
    return z["predicted_labels"], z["frame_labels"], [str(n) for n in z["label_names"]]


def _class_colors(n: int) -> list:
    """Same per-class colours as the existing ribbons, background in neutral gray."""
    tab = plt.get_cmap("tab20").colors
    return [BACKGROUND_GRAY] + [tab[i % 20] for i in range(1, n)]


def _clean(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def architecture_diagram(path: str) -> None:
    fig, ax = plt.subplots(figsize=(12, 5.1))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.1)
    ax.axis("off")

    def box(x, y, w, h, title, body, new):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    facecolor="#eaf0fb" if not new else "#fdeee6",
                                    edgecolor=SERIES[0] if not new else SERIES[1], linewidth=1.6))
        ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="top", fontsize=10.5,
                fontweight="bold", color=INK)
        ax.text(x + w / 2, y + h - 0.68, body, ha="center", va="top", fontsize=8.6, color=INK_2,
                linespacing=1.35)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=INK_2, lw=1.4))

    box(0.1, 2.5, 1.9, 1.7, "Frames", "frozen SigLIP-L\nimage tower\nX in R^(T x 1024)", False)
    box(0.1, 0.3, 1.9, 1.7, "Label space", "74 compound phrases\nx 5 templates\n(text tower)", False)
    box(2.6, 0.3, 2.3, 1.7, "Stage 1b  BG", "background prompts:\n\"a top-down view of\na cluttered table\"", True)
    box(5.5, 1.4, 2.2, 1.9, "Stage 1-2", "CGE pooling (74 -> 11)\nFAES++ attention fusion\nrow-standardized S", False)
    box(5.5, 3.5, 2.2, 0.95, "Visual change", "optional; off by default", True)
    box(8.3, 1.4, 2.3, 1.9, "Stage 3  BG-HSMM", "bg <-> action: 0.25\naction -> action: 20\nmin length 5 / 10 fr", True)
    box(11.0, 1.75, 0.9, 1.2, "Labels", "y_t", False)

    arrow(2.0, 3.35, 5.5, 2.6)
    arrow(2.0, 1.15, 2.6, 1.15)
    arrow(4.9, 1.15, 5.5, 2.0)
    arrow(2.0, 3.6, 5.5, 3.95)
    arrow(7.7, 2.35, 8.3, 2.35)
    arrow(7.7, 3.95, 9.45, 3.3)
    arrow(10.6, 2.35, 11.0, 2.35)
    ax.text(9.6, 3.55, "+ background score (weight 0)", fontsize=8, color=INK_2, ha="left")
    ax.text(0.1, 4.95, "OVTAS v4  (orange = new in v4; blue = reused from OVTAS++)",
            fontsize=11, fontweight="bold", color=INK)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def flow_diagram(stages, title: str, path: str, loop=None) -> None:
    """Left-to-right stage boxes; ``(title, body, is_new)`` per stage."""
    fig, ax = plt.subplots(figsize=(2.6 * len(stages) + 0.6, 3.6))
    ax.set_xlim(0, 2.6 * len(stages) + 0.4)
    ax.set_ylim(0, 3.6)
    ax.axis("off")
    x, w = 0.1, 2.2
    centers = []
    for i, (name, body, new) in enumerate(stages):
        width = 1.2 if name == "Labels" else w
        ax.add_patch(FancyBboxPatch((x, 0.35), width, 2.5, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    facecolor="#fdeee6" if new else "#eaf0fb",
                                    edgecolor=SERIES[1] if new else SERIES[0], linewidth=1.6))
        ax.text(x + width / 2, 2.6, name, ha="center", va="top", fontsize=10.5,
                fontweight="bold", color=INK)
        ax.text(x + width / 2, 2.05, body, ha="center", va="top", fontsize=8.6, color=INK_2,
                linespacing=1.4)
        centers.append(x + width / 2)
        if i < len(stages) - 1:
            ax.annotate("", xy=(x + width + 0.35, 1.6), xytext=(x + width + 0.02, 1.6),
                        arrowprops=dict(arrowstyle="-|>", color=INK_2, lw=1.4))
        x += width + 0.4
    if loop:
        src, dst, text = loop
        ax.annotate("", xy=(centers[dst] + 0.6, 0.3), xytext=(centers[src] - 0.6, 0.3),
                    arrowprops=dict(arrowstyle="-|>", color=SERIES[1], lw=1.2,
                                    connectionstyle="arc3,rad=0.25"))
        ax.text((centers[src] + centers[dst]) / 2, 0.02, text, ha="center", fontsize=8, color=INK_2)
    ax.text(0.1, 3.35, title, fontsize=11, fontweight="bold", color=INK)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def architecture_diagram_v41(path: str) -> None:
    flow_diagram([
        ("Frames + label space", "frozen SigLIP-L\n74 compound prompts\ntable-view background", False),
        ("Stages 1-2 (v4)", "CGE pooling 74 -> 11\nFAES++ fusion\nrow-standardized S", False),
        ("Stage 3 (v4)", "bg-grammar Viterbi\nbg <-> action 0\naction -> action 20\nmin 5 / 10 frames", False),
        ("Stage 3b (new)", "per-video prototypes\nfrom first decode\nS' = 0.8 S + 0.2 P\nre-decode once", True),
        ("Labels", "y_t", False),
    ], "OVTAS v4.1  (orange = new in v4.1; label-free, uses only the video itself)", path,
        loop=(3, 2, "re-decode with refined scores"))


def architecture_diagram_v42(path: str) -> None:
    flow_diagram([
        ("Frames + labels", "any VLM, any fps\nany label list\n(optional compound\nlabels, background)", False),
        ("Stage 1c (new)", "object-state change\nheld vs resting\nopen vs closed\nafter - before, 3.3 s", True),
        ("Stages 1-2", "prompt ensembles\nFAES++ smoothing\nLSE pooling", False),
        ("Stage 3", "min-duration Viterbi\nbg <-> action 0\naction -> action 8\nmin 0.67 s action", False),
        ("Stage 3b", "per-video\nprototype refinement\n(weight 0.2)", False),
        ("Labels", "y_t\n+ segment\ntimestamps", False),
    ], "OVTAS v4.2  (orange = new in v4.2; all durations in seconds, all text in config)", path)


def confusion(folder: str, title: str, path: str) -> None:
    gts, preds, names = [], [], None
    for f in sorted(os.listdir(os.path.join(ROOT, folder, "predictions"))):
        p, g, names = _load(folder, f[:-4])
        preds.append(p)
        gts.append(g)
    g, p = np.concatenate(gts), np.concatenate(preds)
    n = len(names)
    cm = np.zeros((n, n))
    np.add.at(cm, (g, p), 1)
    cm = 100 * cm / np.clip(cm.sum(1, keepdims=True), 1, None)

    fig, ax = plt.subplots(figsize=(8.2, 7))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
    for i in range(n):
        for j in range(n):
            if cm[i, j] >= 0.5:
                ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > 55 else INK)
    ax.set_xticks(range(n), names, rotation=45, ha="right")
    ax.set_yticks(range(n), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground truth")
    ax.set_title(f"{title}: confusion matrix (row %, all 28 videos)")
    fig.colorbar(im, ax=ax, fraction=0.046, label="% of ground-truth frames")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def ablation(path: str) -> None:
    rows = list(csv.DictReader(open(os.path.join(V4, "metrics", "ablation.csv"))))
    steps = [r["step"] for r in rows][::-1]
    panels = [("std_Edit", "Edit, standard protocol"), ("std_Avg", "Avg, standard protocol"),
              ("bg_Edit", "Edit, background counted (inflated)")]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    for ax, (key, title) in zip(axes, panels):
        vals = [float(r[key]) for r in rows][::-1]
        colors = [SERIES[1] if "= OVTAS v4" in s else (GRID if "(off in v4)" in s else SERIES[0]) for s in steps]
        ax.barh(range(len(vals)), vals, color=colors, height=0.6)
        for i, v in enumerate(vals):
            ax.text(v + 0.8, i, f"{v:.1f}", va="center", fontsize=9, color=INK)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlim(0, max(vals) * 1.18)
        _clean(ax)
    axes[0].set_yticks(range(len(steps)), steps)
    fig.suptitle("OVTAS v4 ablation on GTEA: each row adds one component to OVTAS++",
                 fontweight="bold", color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def metrics_all(path: str) -> None:
    table = json.load(open(os.path.join(ROOT, "07_comparison", "tables", "summary_table.json")))
    order = ["OVTAS baseline", "OVTAS+", "OVTAS++", "OVTAS v4", "OVTAS v4.1", "OVTAS v4.2",
             "Vision-free floor (alternate bg/take, 34 fr)"]
    labels = ["OVTAS", "OVTAS+", "OVTAS++", "OVTAS v4", "OVTAS v4.1", "OVTAS v4.2", "Vision-free floor"]
    colors = SYSTEM_COLORS + [SERIES[4]]
    metrics = ["Acc", "Edit", "F1@10", "F1@25", "F1@50", "Avg"]
    fig, axes = plt.subplots(2, 1, figsize=(12, 8.4), sharex=True)
    titles = {"standard": "Standard protocol (background excluded from Edit / F1)",
              "background_included": "Background segments counted: a vision-free predictor reaches Edit 51"}
    for ax, proto in zip(axes, ("standard", "background_included")):
        width = 0.118
        x = np.arange(len(metrics))
        for i, (key, label) in enumerate(zip(order, labels)):
            vals = [table[proto][key][m] for m in metrics]
            pos = x + (i - 3) * width
            ax.bar(pos, vals, width - 0.02, color=colors[i], label=label)
            for p, v in zip(pos, vals):
                ax.text(p, v + 0.8, f"{v:.0f}", ha="center", fontsize=6.5, color=INK_2)
        ax.set_ylim(0, 62)
        ax.set_ylabel("Score")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_title(titles[proto], loc="left", fontsize=10.5)
    axes[1].set_xticks(np.arange(len(metrics)), metrics)
    axes[0].legend(ncol=7, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.22))
    fig.suptitle("GTEA (11 verbs), MS-TCN evaluator", x=0.01, ha="left",
                 fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def segments_per_video(path: str) -> None:
    videos = sorted(f[:-4] for f in os.listdir(os.path.join(V4, "predictions")))
    counts = {name: [] for _, name in SYSTEMS}
    gt = []
    for vid in videos:
        for folder, name in SYSTEMS:
            p, g, _ = _load(folder, vid)
            counts[name].append(1 + int((p[1:] != p[:-1]).sum()))
        gt.append(1 + int((g[1:] != g[:-1]).sum()))

    fig, ax = plt.subplots(figsize=(12, 4.6))
    y = np.arange(len(videos))
    ax.plot(gt, y, "s", color=INK, markersize=7, label="Ground truth", zorder=4)
    for i, (_, name) in enumerate(SYSTEMS):
        ax.plot(counts[name], y, "o", color=SYSTEM_COLORS[i], markersize=6.5,
                markeredgecolor=SURFACE, markeredgewidth=1.2,
                label=f"{name} (mean {np.mean(counts[name]):.0f})", zorder=3)
    ax.set_yticks(y, videos, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xticks([10, 20, 33, 50, 100, 200], ["10", "20", "33", "50", "100", "200"])
    ax.set_xlabel("Segments per video (log scale); ground-truth mean is 33")
    _clean(ax)
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    ax.set_title("Over-segmentation: predicted vs. ground-truth segment counts", loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def ribbons(out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for vid in RIBBON_VIDEOS:
        rows = []
        for folder, name in SYSTEMS:
            p, g, names = _load(folder, vid)
            acc = 100 * np.mean(p == g)
            rows.append((f"{name}\nacc {acc:.0f}%, {1 + int((p[1:] != p[:-1]).sum())} seg", p))
        rows.insert(0, (f"Ground truth\n{1 + int((g[1:] != g[:-1]).sum())} seg", g))
        colors = _class_colors(len(names))

        fig, axes = plt.subplots(len(rows), 1, figsize=(13, 0.62 * len(rows) + 1.1), sharex=True)
        for ax, (label, seq) in zip(axes, rows):
            rgb = np.array([matplotlib.colors.to_rgb(colors[c]) for c in seq])[None]
            ax.imshow(rgb, aspect="auto", interpolation="nearest")
            ax.set_yticks([])
            ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=8.5, color=INK)
            for side in ax.spines.values():
                side.set_visible(False)
        axes[-1].set_xlabel("Frame")
        present = sorted(set(np.concatenate([r[1] for r in rows]).tolist()))
        handles = [plt.Rectangle((0, 0), 1, 1, color=colors[c]) for c in present]
        fig.legend(handles, [names[c] for c in present], ncol=len(present), frameon=False,
                   loc="lower center", fontsize=8, bbox_to_anchor=(0.55, -0.02))
        fig.suptitle(f"{vid}: ground truth vs. all systems", x=0.01, ha="left",
                     fontweight="bold", color=INK)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        fig.savefig(os.path.join(out_dir, f"{vid}_ribbon.png"), dpi=180)
        plt.close(fig)


def encoders_chart(path: str) -> None:
    """Avg per encoder: every system with frozen settings, plus v4.2 re-tuned (nested CV)."""
    enc_dir = os.path.join(ROOT, "07_comparison", "encoders")
    frozen = json.load(open(os.path.join(enc_dir, "frozen_settings.json")))
    tags = list(frozen)
    systems = ["OVTAS", "OVTAS+", "OVTAS++", "OVTAS v4.1", "OVTAS v4.2"]
    colors = [SYSTEM_COLORS[0], SYSTEM_COLORS[1], SYSTEM_COLORS[2], SYSTEM_COLORS[4], SYSTEM_COLORS[5]]
    nice = {"siglip_large": "SigLIP-L\n(tuned here)", "siglip_so400m": "SigLIP-SO400M",
            "siglip_base": "SigLIP-B", "openclip_b32_laion2b": "OpenCLIP B/32",
            "clip_b32_openai": "CLIP B/32", "clip_b16_openai": "CLIP B/16"}
    fig, ax = plt.subplots(figsize=(13, 4.8))
    x = np.arange(len(tags))
    width = 0.16
    for i, (system, color) in enumerate(zip(systems, colors)):
        vals = [frozen[t][system]["Avg"] for t in tags]
        pos = x + (i - 2) * width
        ax.bar(pos, vals, width - 0.02, color=color, label=system)
        for p, v in zip(pos, vals):
            ax.text(p, v + 0.6, f"{v:.0f}", ha="center", fontsize=7, color=INK_2)
    ax.set_xticks(x, [nice.get(t, t) for t in tags])
    ax.set_ylabel("Avg (standard protocol)")
    ax.set_ylim(0, 55)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(ncol=5, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.11))
    fig.suptitle("Every system on six VLMs, settings frozen from SigLIP-L (GTEA, 28 videos)",
                 x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    os.makedirs(os.path.join(V4, "architecture"), exist_ok=True)
    os.makedirs(os.path.join(V4, "visualizations"), exist_ok=True)
    os.makedirs(os.path.join(CMP, "performance_curves"), exist_ok=True)
    architecture_diagram(os.path.join(V4, "architecture", "OVTAS_v4.png"))
    os.makedirs(os.path.join(ROOT, "05_ovtas_v4_1", "architecture"), exist_ok=True)
    architecture_diagram_v41(os.path.join(ROOT, "05_ovtas_v4_1", "architecture", "OVTAS_v4_1.png"))
    os.makedirs(os.path.join(ROOT, "06_ovtas_v4_2", "architecture"), exist_ok=True)
    architecture_diagram_v42(os.path.join(ROOT, "06_ovtas_v4_2", "architecture", "OVTAS_v4_2.png"))
    for folder, name in SYSTEMS:
        os.makedirs(os.path.join(ROOT, folder, "visualizations"), exist_ok=True)
        confusion(folder, name, os.path.join(ROOT, folder, "visualizations", "confusion_matrix.png"))
    ablation(os.path.join(V4, "visualizations", "ablation.png"))
    metrics_all(os.path.join(CMP, "performance_curves", "metrics_all_systems.png"))
    segments_per_video(os.path.join(CMP, "performance_curves", "segments_per_video.png"))
    ribbons(os.path.join(CMP, "temporal_ribbons", "all_systems"))
    if os.path.exists(os.path.join(ROOT, "07_comparison", "encoders", "frozen_settings.json")):
        encoders_chart(os.path.join(CMP, "performance_curves", "encoders_all_systems.png"))
    print("figures written under", V4, "and", CMP)


if __name__ == "__main__":
    main()
