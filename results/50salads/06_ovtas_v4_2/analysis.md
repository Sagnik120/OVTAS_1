# OVTAS v4.2 on 50 Salads: frozen, unseen-dataset test

Settings were frozen from GTEA before any 50 Salads result existed
(`configs/50salads/FROZEN_ovtas_v4_2.yaml`; hash in `../FROZEN_RECORD.md`; the run
script refuses to start if the hash differs). One run, reported as-is.

Features: OVTAS authors' released SigLIP-Large features. Labels: MS-TCN release (50
videos, 17 actions + `action_start` / `action_end`, 30 fps). Protocol: MS-TCN;
`action_start`, `action_end` and predicted background excluded from Edit/F1.

| System | Acc | Edit | F1@10 | F1@25 | F1@50 | Avg | Segments (GT 20.0) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Paper: OVTAS, SigLIP-M2 (reported) | 31.4 | 87.9 | 42.4 | 31.3 | 14.2 | 41.4 | — |
| **OVTAS v4.2 (frozen GTEA settings)** | **33.6** | 18.2 | 20.1 | 14.4 | 6.8 | 18.6 | 97.4 |
| OVTAS v4.2 without state cue | 33.6 | 18.7 | 20.0 | 14.5 | 7.2 | 18.8 | 95.2 |
| Paper method, our reproduction (all labels) | 7.8 | 0.9 | 0.3 | 0.2 | 0.1 | 1.9 | 1010 |
| Paper method, our reproduction (own-action setting) | 7.9 | 1.0 | 0.3 | 0.2 | 0.1 | 1.9 | 982 |

## Findings

1. **Recognition transfers:** frame accuracy 33.6%, slightly above the paper's 31.4%.
2. **The decoder's time scale does not.** v4.2 over-segments (97 segments per video
   against 20). Its durations are absolute (0.67 s minimum action, 3.3 s cue window,
   1 s smoothing), set on GTEA where an action lasts about 2 s; 50 Salads actions
   last about 20 s. Fixed seconds encode a dataset's time scale.
3. **The state-change cue is neutral here** (18.6 vs 18.8): 50 Salads' verbs (cut,
   peel, mix, add, serve) are not state-transfer verbs, so the cue is almost never
   active. It neither helps nor hurts.
4. **The paper's 50 Salads numbers cannot be reproduced** from its method on its own
   features (our reproduction: Avg 1.9, about 1000 segments per video). The paper's
   setup must differ (frame sampling, background handling or per-video information),
   so its row is context, not a like-for-like comparison.

This result motivated OVTAS v4.3 (time scales estimated from each video instead of
fixed seconds). Because v4.3 was designed after seeing this result, 50 Salads is
not a fully unseen test for v4.3; Breakfast is.

Reproduce: `python scripts/analysis/run_50salads_frozen.py`
