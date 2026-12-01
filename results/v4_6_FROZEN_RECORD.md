# OVTAS v4.6: frozen-configuration record

Written **before** any v4.5 result on a dataset other than GTEA was computed.

| | |
|---|---|
| Date | 2026-10-25 IST |
| Config | `configs/ovtas_v4_6.yaml` (one configuration for all datasets) |
| SHA-256 | `f6acc6720cb3f44f7e0bcc09cfa426bbc78cf07cf83533aea9239311575b07ff` |
| Change from v4.5 | minimum action length is also at least share_min x (frames / usable labels); share_min chosen by GTEA CV |
| Tuned on | GTEA only (nested leave-one-subject-out CV, held-out Avg 48.65; share_min 0.2 in 3 of 4 folds) |
| Then evaluated once on | 50 Salads and Breakfast. Not fully unseen: the change was motivated by a diagnostic on all three datasets (action fragmentation on Breakfast). |

`scripts/analysis/run_frozen_v4_3.py --version v4_6` refuses to run if the config hash differs.
