# OVTAS v4.5: frozen-configuration record

Written **before** any v4.5 result on a dataset other than GTEA was computed.

| | |
|---|---|
| Date | 2026-10-25 IST |
| Config | `configs/ovtas_v4_5.yaml` (one configuration for all datasets) |
| SHA-256 | `7ba01b62622c6fcdf5e47c168bf1c04af63c0745943f948c3547802ee0821c38` |
| Change from v4.4 | action <-> no-action switches cost the same as action <-> action (one special case removed, no new number) |
| Tuned on | GTEA only (nested leave-one-subject-out CV, held-out Avg 48.70; all four folds chose the same values) |
| Then evaluated once on | 50 Salads and Breakfast. Not fully unseen: the change was motivated by a diagnostic on all three datasets (background flicker on Breakfast). |

`scripts/analysis/run_frozen_v4_3.py --version v4_5` refuses to run if the config hash differs.
