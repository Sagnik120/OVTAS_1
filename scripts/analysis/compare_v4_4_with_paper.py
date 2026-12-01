"""
VLM-by-VLM, dataset-by-dataset comparison of frozen OVTAS v4.4 with the OVTAS
paper (Table VI). Reads results/<dataset>/09_ovtas_v4_4/metrics/*.json and
writes results/comparison_<version>_vs_paper.md.

Usage: python scripts/analysis/compare_v4_4_with_paper.py [--version v4_6]
"""

import argparse
import json
import os

# Paper Table VI: F1@10, F1@25, F1@50, Edit, Acc, Avg.
PAPER = {
    "50salads": {"SigLIP-M1": (42.6, 31.4, 14.1, 88.7, 31.5, 41.7), "SigLIP-M2": (42.4, 31.3, 14.2, 87.9, 31.4, 41.4),
                 "SigLIP-M3": (42.7, 30.5, 14.3, 87.3, 31.3, 41.2), "OpenCLIP-M1": (40.8, 30.0, 13.2, 78.0, 30.7, 38.5),
                 "OpenCLIP-M2": (41.1, 31.1, 13.8, 79.2, 31.4, 39.3), "OpenCLIP-M3": (39.2, 29.2, 12.4, 76.0, 30.4, 37.4),
                 "CLIP-M1": (41.8, 31.2, 13.8, 88.6, 31.3, 41.4)},
    "gtea": {"SigLIP-M1": (21.1, 13.0, 4.9, 51.2, 28.3, 23.7), "SigLIP-M2": (21.3, 13.8, 5.4, 51.1, 28.1, 23.9),
             "SigLIP-M3": (20.8, 13.0, 4.9, 50.7, 27.9, 23.5), "OpenCLIP-M1": (15.2, 9.6, 3.6, 34.0, 20.4, 16.6),
             "OpenCLIP-M2": (15.9, 10.0, 3.8, 35.3, 21.0, 17.2), "OpenCLIP-M3": (14.5, 9.3, 3.4, 32.7, 20.4, 16.1),
             "CLIP-M1": (19.7, 13.0, 4.9, 44.7, 25.6, 21.6)},
    "breakfast": {"SigLIP-M1": (54.0, 39.5, 15.0, 92.7, 30.9, 46.4),
                  "SigLIP-M2": (54.0, 39.5, 15.2, 92.7, 30.9, 46.5),
                  "OpenCLIP-M1": (52.6, 38.2, 14.8, 90.3, 30.4, 45.3),
                  "OpenCLIP-M2": (53.5, 38.9, 15.4, 91.2, 30.7, 45.9),
                  "OpenCLIP-M3": (52.8, 38.1, 14.9, 90.5, 30.2, 45.3),
                  "CLIP-M1": (54.0, 39.5, 15.2, 92.6, 30.9, 46.4)},
}
SETTINGS = [("all", "all labels"), ("task", "task labels"), ("video", "own actions"), ("ordered", "ordered list")]
VLMS = ["SigLIP-M1", "SigLIP-M2", "OpenCLIP-M1", "OpenCLIP-M2", "OpenCLIP-M3", "CLIP-M1"]
KEYS = ["F1@10", "F1@25", "F1@50", "Edit", "Acc", "Avg"]


FOLDERS = {"v4_4": "09_ovtas_v4_4", "v4_5": "10_ovtas_v4_5", "v4_6": "11_ovtas_v4_6", "v4_7": "12_ovtas_v4_7"}
VERSION = "v4_4"


def ours(dataset, setting, vlm):
    suffix = "" if vlm == "SigLIP-M2" else f"_{vlm}"
    path = f"results/{dataset}/{FOLDERS[VERSION]}/metrics/frozen_results_{setting}{suffix}.json"
    if not os.path.exists(path):
        return None
    r = json.load(open(path))
    return [r["standard"][k] for k in KEYS], r["segments"], r["ground_truth_segments"]


def main():
    global VERSION
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", choices=sorted(FOLDERS), default="v4_4")
    VERSION = ap.parse_args().version
    name = VERSION.replace("_", ".")
    out = [f"# Frozen OVTAS {name} vs the OVTAS paper, VLM by VLM\n",
           f"Same released frame features as the paper. One configuration (`configs/ovtas_{VERSION}.yaml`), "
           "chosen on GTEA only and frozen before any other dataset or VLM. MS-TCN protocol, no-action "
           "labels excluded from Edit/F1. Paper numbers: Table VI. **Bold** = better than the paper.\n",
           "Settings: *all labels* = strict zero-shot; *own actions* = the actions present (unordered); "
           "*ordered list* = those actions in order of first appearance, one segment each. Evidence that "
           "the paper's numbers correspond to the ordered setting: `results/paper_order_analysis.md`.\n"]
    summary = ["\n## Summary (Avg)\n", "| Dataset | VLM | Paper | " + " | ".join(n for _, n in SETTINGS) + " |",
               "|---|---|---:|" + "---:|" * len(SETTINGS)]
    for dataset in ["gtea", "50salads", "breakfast"]:
        out += [f"\n## {dataset}\n", "| VLM | System | " + " | ".join(KEYS) + " | Segments (GT) |",
                "|---|---|" + "---:|" * (len(KEYS) + 1)]
        for vlm in VLMS:
            p = PAPER[dataset].get(vlm)
            if p is None and ours(dataset, "all", vlm) is None:
                continue
            if p:
                out.append(f"| {vlm} | paper | " + " | ".join(f"{x:.1f}" for x in p) + " | – |")
            row = [dataset, vlm, f"{p[-1]:.1f}" if p else "–"]
            for s, name in SETTINGS:
                r = ours(dataset, s, vlm)
                if r is None:
                    row.append("–")
                    continue
                m, seg, gt = r
                cells = [f"**{v:.1f}**" if p and v > p[i] else f"{v:.1f}" for i, v in enumerate(m)]
                out.append(f"| {vlm} | ours, {name} | " + " | ".join(cells) + f" | {seg:.1f} ({gt:.1f}) |")
                row.append(f"**{m[-1]:.1f}**" if p and m[-1] > p[-1] else f"{m[-1]:.1f}")
            summary.append("| " + " | ".join(row) + " |")
    open(f"results/comparison_{VERSION}_vs_paper.md", "w").write("\n".join(out[:3] + summary + out[3:]) + "\n")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
