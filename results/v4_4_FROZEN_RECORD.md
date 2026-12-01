# OVTAS v4.4: frozen-configuration record

Written **before** any v4.4 result on a dataset other than GTEA was computed.

| | |
|---|---|
| Date | 2026-10-24 IST |
| Config | `configs/ovtas_v4_4.yaml` (one configuration for all datasets) |
| SHA-256 | `441be697a412cd3670863bac8f421172107ab186d0f266c9b80754f413ed8519` |
| Tuned on | GTEA only (nested leave-one-subject-out CV, held-out Avg 48.97) |
| Then evaluated once on | 50 Salads and Breakfast. Not fully unseen: the denoised time scale was motivated by their v4.3 over-segmentation and checked against their label statistics (no setting was fitted to them). |

`scripts/analysis/run_frozen_v4_3.py --version v4_4` refuses to run if the config hash differs.
