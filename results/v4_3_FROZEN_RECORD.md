# OVTAS v4.3: frozen-configuration record

Written **before** any v4.3 result on a dataset other than GTEA was computed.

| | |
|---|---|
| Date | 2026-10-23 21:45 IST |
| Config | `configs/ovtas_v4_3.yaml` (one configuration for all datasets) |
| SHA-256 | `b68d2cc1d9543be28ba5d5d68aa992ebc16e79db25a38f51460937b91cc46002` |
| Tuned on | GTEA only (nested leave-one-subject-out CV, held-out Avg 47.22) |
| Then evaluated once on | 50 Salads (seen failure of v4.2; not fully unseen for v4.3), Breakfast (unseen) |

`scripts/analysis/run_frozen_v4_3.py` refuses to run if the config hash differs.
