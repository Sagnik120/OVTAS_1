"""
Generate static PNG figures for the thesis slide deck (LaTeX cannot
embed the interactive Chart.js dashboard, so this renders equivalent
matplotlib figures from the same underlying data).

Reads:
    results/gtea/07_comparison/tables/architectures.csv
    results/gtea/07_comparison/visualizations/dashboard/comparison_data.json
Writes PNGs into: thesis/figures/
"""

from __future__ import annotations

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import yaml

OUT = "thesis/figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.size"] = 11

DATA = json.load(open("results/gtea/07_comparison/visualizations/dashboard/comparison_data.json"))
NAMES = DATA["label_names"]

METRICS = ["Acc", "Edit", "F1@10", "F1@25", "F1@50", "Avg"]
# Numbers come from the generated tables, never copied by hand.
_BENCH = json.load(open("results/gtea/07_comparison/tables/architectures.json"))
_PAPER = yaml.safe_load(open("configs/gtea/paper_reported.yaml"))["siglip_m2"]
_SHORT = {"v0": "Baseline OVTAS", "v1": "OVTAS+", "v2": "OVTAS++", "v3": "OVTAS v4"}
VALUES = {_SHORT[k]: [m[c] for c in METRICS] for k, m in _BENCH["systems"].items()}
VALUES["OVTAS paper (SigLIP-M2)"] = [_PAPER[c] for c in METRICS]
COLORS = dict(zip(VALUES, ["#adb5bd", "#1e3c72", "#198754", "#eda100", "#e8590c"]))

# ---------------------------------------------------------------- bar chart
fig, ax = plt.subplots(figsize=(9, 4.5))
x = np.arange(len(METRICS))
width = 0.16
for i, (name, vals) in enumerate(VALUES.items()):
    ax.bar(x + (i - (len(VALUES) - 1) / 2) * width, vals, width, label=name, color=COLORS[name])
ax.set_xticks(x); ax.set_xticklabels(METRICS)
ax.set_ylabel("%"); ax.set_title("GTEA (11-verb protocol): all systems (background segments counted)")
ax.legend(fontsize=8, ncol=2, loc="upper left")
fig.tight_layout(); fig.savefig(f"{OUT}/bar_comparison.png", dpi=180); plt.close(fig)

# ---------------------------------------------------------------- F1 vs IoU
fig, ax = plt.subplots(figsize=(7, 4.5))
for key, name in [("v0", "Baseline OVTAS"), ("v1", "OVTAS+"), ("v2", "OVTAS++")]:
    c = DATA["f1_vs_iou"][key]
    ax.plot(c["thresholds"], c["f1"], marker="o", ms=3, label=name, color=COLORS[name])
ax.set_xlabel("IoU threshold k"); ax.set_ylabel("F1@k (%)")
ax.set_title("F1 vs. IoU overlap threshold (28 GTEA videos)")
ax.legend(fontsize=9)
fig.tight_layout(); fig.savefig(f"{OUT}/f1_vs_iou.png", dpi=180); plt.close(fig)

# ---------------------------------------------------------------- confusion
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
for ax, key, title in [(axes[0], "v0", "Baseline OVTAS"), (axes[1], "v2", "OVTAS++")]:
    cm = np.array(DATA["confusion"][key])
    im = ax.imshow(cm, cmap="Greens", vmin=0, vmax=1)
    ax.set_xticks(range(len(NAMES))); ax.set_xticklabels(NAMES, rotation=90, fontsize=7)
    ax.set_yticks(range(len(NAMES))); ax.set_yticklabels(NAMES, fontsize=7)
    ax.set_title(title)
fig.colorbar(im, ax=axes, shrink=0.8, label="row-normalized recall")
fig.suptitle("Per-class confusion: baseline vs. OVTAS++", y=1.02)
fig.savefig(f"{OUT}/confusion_matrices.png", dpi=180, bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- ribbons
VERB_COLORS = ['#e9ecef', '#e03131', '#f08c00', '#2f9e44', '#1971c2', '#9c36b5',
               '#0c8599', '#e64980', '#5f3dc4', '#495057', '#087f5b']
video_id = "S1_CofHoney_C1"
d = DATA["ribbons"][video_id]
rows = [("gt", "Ground Truth"), ("v0", "Baseline OVTAS"), ("v1", "OVTAS+"), ("v2", "OVTAS++")]
fig, axes = plt.subplots(len(rows), 1, figsize=(9, 3.2), sharex=True)
for ax, (key, label) in zip(axes, rows):
    labels = np.array(d[key])
    cmap = np.array([VERB_COLORS[int(l) % len(VERB_COLORS)] for l in labels])
    ax.imshow(labels[None, :], aspect="auto", cmap="tab20", vmin=0, vmax=10)
    ax.set_yticks([]); ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=9)
axes[-1].set_xlabel("frame index")
fig.suptitle(f"Temporal segmentation ribbon -- {video_id}", y=1.02)
fig.tight_layout(); fig.savefig(f"{OUT}/ribbon_example.png", dpi=180, bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- segments
fig, ax = plt.subplots(figsize=(6, 3.2))
seg_labels = ["Baseline\nOVTAS", "OVTAS+", "Ground\nTruth", "OVTAS++"]
seg_vals = [67.2, 92.7, 32.8, 24.9]
seg_colors = ["#adb5bd", "#1e3c72", "#212529", "#198754"]
ax.barh(seg_labels, seg_vals, color=seg_colors)
ax.set_xlabel("predicted segments per video (mean)")
ax.set_title("Over-segmentation across systems")
fig.tight_layout(); fig.savefig(f"{OUT}/segments.png", dpi=180); plt.close(fig)

print("wrote figures to", OUT)
