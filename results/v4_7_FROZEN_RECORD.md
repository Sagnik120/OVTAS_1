# OVTAS v4.7: frozen-configuration record

Written **before** any full-dataset v4.7 result was computed.

| | |
|---|---|
| Date | 2026-10-25 IST |
| Config | `configs/ovtas_v4_7.yaml` (one configuration for all datasets) |
| SHA-256 | `afaa51a9f594dac96a64344478e5c9662446acfc68b01427566f93a902e8fffd` |
| Change from v4.6 | coherence-weighted transductive prototypes over all other unlabelled videos of the run (`src/ovtas/ovtas_v4_7`); confident_share 0.2 fixed in advance; per-label weight measured, not tuned |
| Decoder settings | identical to v4.6 (GTEA nested CV, held-out Avg 48.65) |
| Setting note | transductive: each video is segmented using unlabelled evidence from the other test videos (leave-one-video-out). Report separately from per-video results. |
| Honesty note | the approach was developed with pilot runs on GTEA, 50 Salads and every 4th Breakfast video (variants A-E); none of its values were fitted to them. |

`scripts/analysis/run_frozen_v4_3.py --version v4_7` refuses to run if the config hash differs.

**Correction (2026-10-25, after the first full run):** the runner had excluded
the no-action label from the evidence, unlike the pilot (variant E), which used
every listed label. Restored to the pilot's design; nothing else changed; the
config file (and its hash) is unchanged. First full-run numbers (no-action
excluded), own actions: GTEA 54.63, 50 Salads 28.88, Breakfast 33.48.
