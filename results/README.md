# Results

Architecture diagrams, metrics, predictions and plots for **Baseline OVTAS**, **OVTAS+**, **OVTAS++**, **OVTAS v4**, **OVTAS v4.1** and **OVTAS v4.2**.
Everything is on GTEA (11-verb protocol, 28 videos) unless it sits under `synthetic/`.

Each architecture has its own folder with the same four subfolders.
Anything that compares systems lives in the `*_comparison` folder.

```
results/
├── gtea/
│   ├── 01_ovtas/                        Baseline OVTAS   (FAES -> ASOT)
│   │   ├── architecture/                OVTAS_baseline.png
│   │   ├── metrics/                     metrics.csv (per video), summary.json (mean)
│   │   ├── predictions/                 <video>.npz x 28
│   │   └── visualizations/              confusion_matrix.png
│   ├── 02_ovtas_plus/                   OVTAS+           (FAES+ -> ASOT)
│   │   └── architecture/ metrics/ predictions/ visualizations/
│   ├── 03_ovtas_plus_plus/              OVTAS++          (CGE -> FAES++ -> TC-SMTS)
│   │   └── architecture/ metrics/ predictions/ visualizations/
│   ├── 04_ovtas_v4/                     OVTAS v4         (CGE+BG -> FAES++ -> BG-HSMM)
│   │   ├── analysis.md                  what changed, ablation, limitations  <- start here
│   │   ├── architecture/                OVTAS_v4.png
│   │   ├── metrics/                     metrics.csv, summary.json, ablation.csv, cross_validation_*.json
│   │   ├── predictions/
│   │   └── visualizations/              confusion_matrix.png, ablation.png
│   ├── 05_ovtas_v4_1/                   OVTAS v4.1       (v4 + per-video prototype refinement)
│   │   ├── analysis.md                  diagnosis, what was tried, overfitting check  <- start here
│   │   ├── architecture/                OVTAS_v4_1.png
│   │   ├── metrics/                     metrics.csv, summary.json, cross_validation.json
│   │   ├── predictions/
│   │   └── visualizations/              confusion_matrix.png
│   ├── 06_ovtas_v4_2/                   OVTAS v4.2       (v4.1 + object-state-change cue; any video)
│   │   ├── analysis.md                  put/take fix, segmentation, generality, controls  <- start here
│   │   ├── architecture/                OVTAS_v4_2.png
│   │   ├── metrics/                     metrics.csv, summary.json, cross_validation.json
│   │   ├── predictions/
│   │   └── visualizations/              confusion_matrix.png
│   └── 07_comparison/
│       ├── encoders/                    every system x 6 VLMs: frozen_settings.{csv,json}, analysis.md
│       ├── tables/
│       │   ├── summary_table.{csv,json,md}  both protocols: systems, held-out v4, vision-free floor, paper
│       │   ├── per_video_comparison.csv     per-video metrics, all systems
│       │   ├── benchmark_report.md          full per-video report
│       │   ├── architectures.{csv,json}     3-seed benchmark (standard protocol)
│       │   └── comparison.{csv,md}          baseline vs OVTAS+ (scripts/analysis/compare_results.py)
│       └── visualizations/
│           ├── dashboard/                   index.html (self-contained) + comparison_data.json
│           ├── temporal_ribbons/2way/       GT vs baseline vs OVTAS+
│           ├── temporal_ribbons/4way/       GT vs baseline vs OVTAS+ vs OVTAS++
│           ├── temporal_ribbons/all_systems/  GT vs every system
│           ├── confusion_matrices/          comparison_heatmap.png
│           ├── performance_curves/          all-systems bars, per-video segment counts, F1-vs-IoU
│           └── metrics_overview/            radar + bar charts
└── synthetic/                           mock-encoder smoke runs
    ├── 01_ovtas/        metrics/ predictions/
    ├── 02_ovtas_plus/   metrics/ predictions/
    └── 03_comparison/   tables/
```

The hyperparameters behind each system are in `configs/gtea/verb11_*.yaml`.

## Headline numbers (GTEA, 11 verbs)

Standard protocol (MS-TCN evaluator; background segments excluded from Edit/F1):

| System | Acc | Edit | F1@10 | F1@25 | F1@50 | Avg | Segments (GT 32.8) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline OVTAS | 11.70 | 13.64 | 5.90 | 4.09 | 1.73 | 7.41 | 65.4 |
| OVTAS+ | 23.89 | 13.01 | 9.10 | 6.56 | 3.60 | 11.23 | 92.6 |
| OVTAS++ | 39.36 | 36.83 | 37.37 | 33.86 | 21.75 | 33.83 | 24.9 |
| OVTAS v4 | 41.66 | 39.34 | 39.91 | 35.45 | 23.63 | 36.00 | 26.9 |
| OVTAS v4, held-out | 40.90 | 38.77 | 38.65 | 34.50 | 22.05 | 34.97 | 28.3 |
| OVTAS v4.1 | 42.61 | 40.79 | 41.29 | 37.50 | 25.89 | 37.62 | 26.8 |
| OVTAS v4.1, strictly nested held-out | 42.54 | 40.61 | 40.80 | 36.79 | 24.30 | 37.01 | 26.9 |
| OVTAS v4.2 | 47.61 | 50.16 | 55.64 | 50.26 | 34.54 | 47.64 | 25.1 |
| **OVTAS v4.2, strictly nested held-out** | **46.83** | **47.03** | **55.01** | **48.74** | **33.16** | **46.15** | 29.8 |
| Vision-free floor | 20.47 | 26.05 | 23.15 | 19.70 | 9.54 | 19.78 | 33.3 |

* **Held-out** tunes on three subjects and scores the fourth; v4.1's row tunes decoder and
  prototype weight jointly inside each fold. Cite the v4.2 held-out row.
* With background segments *counted*, Edit is inflated on GTEA: the vision-free
  floor (alternate background / "take" every 34 frames) reaches Edit 51.3.
  Both protocols are in `gtea/07_comparison/tables/summary_table.md`.
* The OVTAS paper's numbers (`configs/gtea/paper_reported.yaml`) are not
  comparable: it uses per-video action sets, different ground-truth files, and
  an unstated protocol. See `gtea/04_ovtas_v4/analysis.md`.

## Loading predictions

```python
import numpy as np
d = np.load("results/gtea/03_ovtas_plus_plus/predictions/S1_Cheese_C1.npz", allow_pickle=True)
d["predicted_labels"], d["frame_labels"], d["label_names"]
```
