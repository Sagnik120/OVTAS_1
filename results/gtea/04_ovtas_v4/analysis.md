# OVTAS v4: analysis (audited)

GTEA, 11-verb protocol, 28 videos, SigLIP-Large (`google/siglip-large-patch16-384`),
no training. Code: `src/ovtas/ovtas_v4/`. Config: `configs/gtea/verb11_ovtas_v4.yaml`.

Every number below comes from `scripts/analysis/summarize_results.py`, which scores
saved predictions with `ovtas.metrics.standard_protocol`. That module is a
line-for-line port of the MS-TCN `eval.py` evaluator and is tested against it.

## Headline (standard protocol: background segments excluded from Edit / F1)

| System | Acc | Edit | F1@10 | F1@25 | F1@50 | Avg | Segments |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OVTAS baseline | 11.70 | 13.64 | 5.90 | 4.09 | 1.73 | 7.41 | 65.4 |
| OVTAS+ | 23.89 | 13.01 | 9.10 | 6.56 | 3.60 | 11.23 | 92.6 |
| OVTAS++ | 39.36 | 36.83 | 37.37 | 33.86 | 21.75 | 33.83 | 24.9 |
| OVTAS v4 (shipped config) | 41.66 | 39.34 | 39.91 | 35.45 | 23.63 | 36.00 | 26.9 |
| **OVTAS v4, held-out** (leave-one-subject-out) | **40.90** | **38.77** | **38.65** | **34.50** | **22.05** | **34.97** | 28.3 |
| Vision-free floor (alternate bg / take every 34 frames) | 20.47 | 26.05 | 23.15 | 19.70 | 9.54 | 19.78 | 33.3 |
| Ground truth | | | | | | | 32.8 |

**Cite the held-out row.** Each subject is scored with settings tuned only on
the other three subjects. v4 improves on OVTAS++ by about +1.1 Avg held-out
(+2.2 with the shipped config). It is a real gain, but a modest one.

## Why this differs from the earlier "Edit 54" claim

Earlier versions of this file reported Edit 54 and Avg 39, which beat the
paper. That claim does not hold up:

1. **Those numbers counted background segments in Edit and F1.** The
   standard protocol excludes them. On GTEA, where background separates almost
   every pair of actions, counting background rewards predicting the
   *rhythm* of the videos rather than recognizing actions.
2. **A predictor that never looks at the video gets Edit 51.3 under that
   protocol.** It alternates background and "take" every 34 frames, and
   that is the paper's Edit. Under the standard protocol it gets 26.1.
3. **The decoder setting that produced Edit 54 was chosen *because* it
   scored well on the inflated metric.** Re-tuned under the standard
   protocol, cross-validation turned off the background bias and the
   visual-change cue (see below).

With background counted, v4 scores Edit 53.2 and Avg 38.3, and the held-out
score is 53.7 / 38.9. Both are in `07_comparison/tables/summary_table.md`,
next to the 51.3 vision-free floor.

## Comparison with the paper: not like-for-like

`configs/gtea/paper_reported.yaml` holds the paper's SigLIP-M2 row, which is
the same encoder we use: Acc 28.1, Edit 51.1, F1 21.3/13.8/5.4, Avg 23.9. We
cannot claim to beat it:

* **Different information.** The paper gives each video *the actions present
  in it* ("we know only the set of actions present in the video"). We give
  every video all 11 labels. Our re-implementation of the paper's own method
  scores Avg 7.4, against the paper's 23.9, which is consistent with a large
  setup difference.
* **Different ground truth.** The paper's GTEA has 36.3 segments/video (min
  24, max 49). Ours, built from the raw annotations, has 32.8 (min 21, max 44).
* **Unknown protocol.** The paper does not say whether background segments
  count. Its Edit of 51 is reachable with no visual input if they do.

So the paper's numbers are context only. A fair comparison needs the same
ground-truth files, per-video action sets, and a stated protocol.

## What v4 changes (and what cross-validation kept)

Stages 1-2 (compound grounding, FAES++) are OVTAS++'s, unchanged.

| Component | Kept? | Standard-protocol effect (ablation) |
| :--- | :--- | :--- |
| Minimum segment duration (5 bg / 10 action frames) | yes | Avg 33.83 → 34.23, Edit 36.8 → 38.1 |
| Background grammar (bg↔action 0.25, action→action 20) | yes | Avg 34.23 → 33.15 on its own |
| Table-overview background prompts | yes | Avg 33.15 → **36.00** |
| Background bias +1.0 | **no** (CV: 0 in 4/4 folds) | Avg 36.00 → 34.03 |
| Visual-change cue 0.3 | **no** (CV: 0 in 3/4 folds) | Avg 36.00 → 35.74 |

(`metrics/ablation.csv`, `visualizations/ablation.png`.)

* **The genuine gain is the background prompts.** Describing background as "a
  top-down view of a cluttered table" instead of "nothing happening" raises
  per-frame background-vs-action AUC from 0.617 to 0.697.
* **The grammar alone lowers the standard score**, while lifting the
  background-counted Edit from 33.9 to 52.0. It helps only together with the
  better background prompts.
* **Minimum duration prevents the 1-frame-stub exploit.** Without it, the
  grammar inserts 1-frame "background" segments between actions to copy the
  ground truth's alternation. `Short` (segments under 4 frames) is 0 in every
  v4 row.

Cross-validation votes under the standard protocol
(`metrics/cross_validation_standard.json`): table prompts, bias 0,
switch_action 20 and min_background 5 were chosen by 4/4 folds;
switch_background 0.25, change_weight 0 and min_action 10 by 3/4.

## Overfitting audit

| Risk | Status |
| :--- | :--- |
| Decoder and background parameters tuned on the test videos | Measured. The held-out score (34.97) is 1.0 below the shipped config (36.00). |
| Choosing the background prompt wording | **Partly leaked.** The 4 candidate prompt sets were written after looking at per-frame AUC on all 28 videos. Cross-validation only chooses between "table prompts" and OVTAS++'s prompts. All 4 table sets scored 0.67-0.70, so the result is not down to one wording, but the *idea* came from test data. |
| Grammar idea (background between actions) | **Leaked.** It came from ground-truth statistics of these same 28 videos (82% of transitions touch background). It is a dataset prior, and it must be re-checked on any other dataset. |
| OVTAS++ hyperparameters (pool temperature, attention, switch penalty) | **Not cross-validated.** They were tuned earlier on all 28 videos, so OVTAS++'s 33.83 is itself optimistic. That makes v4's held-out gain over it conservative. |
| Variance across subjects | High. Held-out Avg per subject: S1 36.7, S2 37.6, **S3 29.3**, S4 35.9. |
| Metric correctness | Ported MS-TCN evaluator, tested against the reference on 200 random cases. The package's background-included Edit matches it exactly. |
| Dataset count | One dataset (GTEA). Not run on 50 Salads or Breakfast. |

## What was hardcoded, and what was fixed

* **Background prompts** contain GTEA-specific words ("jars and bread").
  They are now `background.prompts` in the YAML config rather than buried in
  code; change them per dataset.
* **The paper's numbers** were hardcoded as the SigLIP-M1 row. They now live
  in `configs/gtea/paper_reported.yaml`, and scripts use the M2 row (same
  encoder).
* The cross-validation script assumed background was label 0. It now looks it
  up by name.
* `scripts/figures/generate_thesis_figures.py` had our own results typed in
  by hand. It now reads the generated tables.
* The committed OVTAS+ predictions came from an older, untuned config (Acc
  12 against 24 for the current config). All four systems were regenerated
  from their current YAMLs. Figures drawn from the old predictions are in
  `07_comparison/visualizations/archive_pre_audit/`.
* The GTEA compound-to-verb mapping (`data/datasets.py`) stays hardcoded on
  purpose. It *is* the 11-verb evaluation protocol and is validated against
  `mapping.txt` at load time.

## Remaining weaknesses

* Per-class recognition is not better: "take" is often labelled background
  (a quick reach looks like an idle view of the table).
* v4 still under-segments (26.9 against 32.8), and F1@50 rose only from 21.8
  to 23.6.

## Reproduce

```bash
python scripts/pipeline/run_pipeline.py --config configs/gtea/verb11_ovtas_v4.yaml \
    --embeddings-dir outputs/gtea/embeddings_verb11 --out-dir results/gtea/04_ovtas_v4/predictions
python scripts/analysis/cross_validate_ovtas_v4.py --select-by standard   # ~3 min
python scripts/analysis/ablate_ovtas_v4.py
python scripts/analysis/benchmark_architectures.py                        # 3 seeds, standard protocol
python scripts/analysis/summarize_results.py
python scripts/figures/plot_ovtas_v4.py
```
