# OVTAS v4.1: analysis

GTEA, 11-verb protocol, 28 videos, SigLIP-Large, no training.
Code: `src/ovtas/ovtas_v4_1/`. Config: `configs/gtea/verb11_ovtas_v4_1.yaml`.

All scores use the MS-TCN evaluator under the **standard protocol**
(background segments excluded from Edit and F1).

## Result

| System | Acc | Edit | F1@10 | F1@25 | F1@50 | Avg | Segments (GT 32.8) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OVTAS++ | 39.36 | 36.83 | 37.37 | 33.86 | 21.75 | 33.83 | 24.9 |
| OVTAS v4, strictly nested held-out | 41.47 | 39.45 | 39.91 | 35.50 | 22.93 | 35.85 | 27.6 |
| **OVTAS v4.1, strictly nested held-out** | **42.54** | **40.61** | **40.80** | **36.79** | **24.30** | **37.01** | 26.9 |
| OVTAS v4.1, shipped config on all 28 videos (optimistic) | 42.61 | 40.79 | 41.29 | 37.50 | 25.89 | 37.62 | 26.8 |
| Vision-free floor | 20.47 | 26.05 | 23.15 | 19.70 | 9.54 | 19.78 | 33.3 |

**Cite the strictly nested row.** For each held-out subject, the decoder
settings *and* the prototype weight are tuned together on the other three
subjects only (`scripts/analysis/cross_validate_ovtas_v4_1.py`,
`metrics/cross_validation.json`). v4.1 improves on v4, evaluated under exactly
the same nested procedure, by +1.16 Avg, and it improves every metric.

## What was wrong with v4

Diagnosed on v4's predictions, with no change to the method at that point:

| Symptom | Measurement |
| :--- | :--- |
| Long segments swallow short ones | 78% of true `take` segments and 60% of `put` segments contain a label change inside them; v4 predicts 99 `take` segments against 140 true ones |
| Short background gaps | median background segment is 13 frames |
| Imprecise boundaries | 40% of true boundaries have a predicted boundary within 5 frames (median distance 10 frames) |
| Segment count | 26.9 per video against 32.8 in the ground truth: mild *under*-segmentation |

v4 does not over-segment; OVTAS and OVTAS+ do (65 and 93 segments). For v4,
the problem is getting the right boundaries and the right labels.

## What was tried

### 1. Explicit-duration decoder (semi-Markov / HSMM): not adopted

v4's decoder sets only a *minimum* segment length, so nothing discourages
very long segments. A hidden semi-Markov model scores each whole segment by
its frames plus a gamma log-duration term, which penalizes both too-short and
too-long segments. This is the standard length model in segmentation decoders
(e.g. NN-Viterbi, Richard et al. 2018). The duration means and shapes are
hyperparameters chosen in CV, not estimated from ground truth.

| Nested held-out | Avg | F1@50 | Segments |
| :--- | ---: | ---: | ---: |
| min-duration decoder (v4) | 35.85 | 22.93 | 27.6 |
| semi-Markov decoder | 35.20 | 22.25 | 29.6 |
| semi-Markov + visual-change start bonus (exploration only) | 34.41 | 22.34 | 28.6 |

It moves the segment count towards the ground truth, as intended, but the
extra segments are mostly mislabelled, so the score drops. **Matching the
segment count is not the bottleneck. Per-frame recognition is.** The decoder
is kept in the code (`semi_markov.py`, `semi_markov.enabled`) so this
negative result can be reproduced.

### 2. Visual-change boundary cue: not adopted

Peaks of the frame-embedding change score find 45% of true boundaries within
5 frames, against 28% for random cuts and 40% for v4. That is complementary
but weak, and as a segment-start bonus it did not improve held-out Avg.

### 3. Transductive prototype refinement: adopted (= v4.1)

Text-only zero-shot scores are noisy per frame, but within one video the same
action looks alike each time it occurs. v4.1 decodes once, builds a visual
prototype per predicted class (the mean embedding of its frames, if it has at
least 30), re-scores every frame as
`S' = 0.8 * S_text + 0.2 * zscore(X @ prototypes^T)`, and decodes again. This
is the label-free test-time adaptation used in zero-shot vision (prototype /
self-labelling refinement in the spirit of TPT and MUST).

| Nested held-out | Acc | Edit | F1@10 | F1@25 | F1@50 | Avg |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| v4 decoder | 41.47 | 39.45 | 39.91 | 35.50 | 22.93 | 35.85 |
| v4 decoder + prototypes | 42.54 | 40.61 | 40.80 | 36.79 | 24.30 | 37.01 |
| semi-Markov + prototypes | 40.98 | 38.65 | 39.18 | 34.42 | 24.24 | 35.49 |

## Overfitting and hardcoding check

| Check | Result |
| :--- | :--- |
| Every tuned value held out? | Yes. Decoder (4 values) and prototype weight are tuned jointly inside each fold; nothing is fixed from all 28 videos before the CV. |
| Stability across folds | Prototype weight 0.2 or 0.3 in every fold (0.4 and 0.5 offered, never chosen). Decoder: action-to-action switch cost 20 and background minimum 5 frames in 4/4 folds; the other two values split 2/2. |
| Optimistic vs held-out gap | 37.62 against 37.01. The top 5 configurations on all videos are within 0.25 Avg of each other: a flat optimum. |
| Can the prototype step see labels? | No. It takes only the video's frames, its scores and the decoder (`refine_with_prototypes`); unit tests check that weight 0 reproduces v4 exactly and that output depends only on those inputs. |
| Uses other videos? | No. Prototypes are built per video, so no information crosses the CV split. |
| Hardcoded values | Prototype weight, iterations, min_frames and the semi-Markov settings are in `PrototypeConfig` / `SemiMarkovConfig` and the YAML. The background index is looked up by name. |
| Shipped config | Tuned on all 28 videos by the same procedure the CV evaluates (standard practice): the reported performance is the nested estimate, not this config's own score. |

Carried over from v4 and **still true**: the background prompt wording and the
"background between actions" grammar were designed after looking at these same
videos (see `../04_ovtas_v4/analysis.md`). OVTAS++'s own settings were never
cross-validated. Only one dataset has been tested.

## Remaining weaknesses

* Still slightly under-segments (26.9 against 32.8). Forcing more segments
  with a duration model lowered the score, because recognition, not decoding,
  is the limit.
* `put` vs `take` confusion persists. They look alike in single frames and
  differ mainly in the direction of motion, which a frame-level image-text
  model does not capture.
* The paper's GTEA numbers are not comparable (per-video action sets,
  different ground truth). See `configs/gtea/paper_reported.yaml`.

## Reproduce

```bash
python scripts/pipeline/run_pipeline.py --config configs/gtea/verb11_ovtas_v4_1.yaml \
    --embeddings-dir outputs/gtea/embeddings_verb11 --out-dir results/gtea/05_ovtas_v4_1/predictions
python scripts/analysis/cross_validate_ovtas_v4_1.py     # nested CV, both decoders (~5 min)
python scripts/analysis/summarize_results.py
python scripts/figures/plot_ovtas_v4.py
```
