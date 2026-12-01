# OVTAS v4.2: analysis

GTEA, 11-verb protocol, 28 videos, SigLIP-Large, no training.
Code: `src/ovtas/ovtas_v4_2/`. Configs: `configs/gtea/verb11_ovtas_v4_2.yaml` (GTEA),
`configs/generic/ovtas_v4_2.yaml` (any video). All scores use the MS-TCN evaluator
under the standard protocol (background segments excluded from Edit and F1).

## Result

| System | Acc | Edit | F1@10 | F1@25 | F1@50 | Avg |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| OVTAS++ | 39.36 | 36.83 | 37.37 | 33.86 | 21.75 | 33.83 |
| OVTAS v4.1, strictly nested held-out | 42.54 | 40.61 | 40.80 | 36.79 | 24.30 | 37.01 |
| **OVTAS v4.2, strictly nested held-out** | **46.83** | **47.03** | **55.01** | **48.74** | **33.16** | **46.15** |
| OVTAS v4.2, shipped config on all 28 videos (optimistic) | 47.61 | 50.16 | 55.64 | 50.26 | 34.54 | 47.64 |
| Control: state directions reversed (nested) | 37.74 | 36.23 | 30.50 | 25.49 | 15.90 | 29.17 |
| Vision-free floor | 20.47 | 26.05 | 23.15 | 19.70 | 9.54 | 19.78 |

**Cite the nested row.** Every tuned value (state-cue weight and window, decoder
switch costs and minimum action length, prototype weight) is chosen together on the
other three subjects for each held-out subject
(`scripts/analysis/cross_validate_ovtas_v4_2.py`, `metrics/cross_validation.json`).

## Problem 1: put vs take (and open vs close)

**Diagnosis.** Within one frame "take cheese" and "put cheese" look the same; they
differ in the *direction* of change. Following the object-state view of
manipulation actions (Alayrac et al., ICCV 2017; Souček et al., *Look for the
Change*, CVPR 2022), v4.2 scores each frame against two state descriptions ("a hand
holding an object" / "an object on the table"; "an open container" / "a closed
container") and uses the **change** of that score across time:

    change(t) = mean[state_after - state_before] over (t, t+w]  -  the same over [t-w, t)

Take/pick/grab expect resting → held, put/place the reverse, and open/close flip
container states. This is general verb meaning, kept in config
(`state_change.verbs`); verbs not listed get no cue. The cue uses only frames and
text, never labels.

**Diagnostic before building it** (on ground-truth segments): the sign of the change
separates take from put with AUC 0.78, and open from close with AUC 0.97.

**Effect** (per-frame, shipped configs, all 28 videos):

| | v4.1 | v4.2 |
| :--- | ---: | ---: |
| take recall | 36.7% | **41.5%** |
| put recall | 15.7% | **25.7%** |
| take labelled as put | 14.2% | **9.8%** |
| put labelled as take | 18.5% | **9.2%** |
| open recall | 46.4% | **77.3%** |
| close recall | 38.2% | **73.6%** |
| open ↔ close confusion | 23–27% | **4–5%** |
| macro recall (11 classes) | 40.2% | **45.8%** |

**Controls (all strictly nested).** These show the gain comes from what the cue
means, not from a side effect:

| Variant | Held-out Avg |
| :--- | ---: |
| no state cue (= v4.1) | 35.10 |
| **states reversed** (take↔put, open↔close) | **29.17**, worse than no cue |
| object noun in the prompts ("a hand holding cheese") | 47.24 |
| wrong noun in the prompts | 47.39 |
| generic object ("a hand holding an object"), **adopted** | 48.27 (sandbox) / 46.15 (repo) |

Reversing the direction destroys the gain, while the object's name does not
matter. So the cue is about the direction of change and needs no knowledge of the
objects. That is why the default uses generic wording, which also matters for
arbitrary videos.

## Problem 2: under-segmentation

| Predicted segments per video | Action segments (GT 18.8) | Background segments (GT 14.0) | Total (GT 32.8) |
| :--- | ---: | ---: | ---: |
| OVTAS baseline | 59.9 | 5.5 | 65.4 |
| OVTAS++ | 21.9 | 3.0 | 24.9 |
| v4.1 | 13.2 (70% of GT) | 13.6 | 26.8 |
| **v4.2** | **15.8 (84% of GT)** | 9.4 | 25.1 |

Under the standard protocol only action segments are scored. v4.2 recovers 2.6 more
action segments per video than v4.1. The cue lets the decoder split a take from the
put that follows it, so cross-validation chooses a cheaper action-to-action switch
(8 instead of 20 in 2/4 folds; the all-video optimum is 8). The total falls slightly
(25.1) because v4.2 also predicts fewer background gaps.

**Not fully solved.** Action segments are still 3.0 per video short of the ground
truth. The explicit-duration decoder tried in v4.1 forces the count up but lowers
every score (see `../05_ovtas_v4_1/analysis.md`), so the remaining gap is a
recognition limit, not a decoding one.

## Problem 3: "should work on any video"

Fixed in v4.2 (the earlier versions remain as they were):

| Issue found | Fix |
| :--- | :--- |
| All durations in frames, tuned at GTEA's 15 fps | Every duration is in **seconds** and converted with the video's frame rate (`data.fps`; `segment_video.py` reads it from the file). Unit test: the minimum segment length scales with fps. |
| `max_frames: 2200` silently cut videos longer than ~2.4 min | v4.2 configs use `max_frames: null`; frame loading now **warns** whenever a cap cuts a video. |
| v4/v4.1 required a GTEA-only compound mapping and a "background" label | v4.2 accepts **any label list**. Compound labels and a background label are optional; without a background label every switch costs the same. |
| Egocentric/kitchen wording in shared code | v4.2's code defaults are **neutral**; GTEA's wording lives in the GTEA YAML. |
| `evaluate.py` used a non-standard metric | Now uses the MS-TCN evaluator (standard protocol by default). |
| No way to segment a new video | `scripts/pipeline/segment_video.py --video X --labels "..."` writes segments with timestamps. |
| Regular-verb phrasing broke on new verbs ("cuting") | Fixed ("cutting", "stirring", "tying"). |

**Background without dataset knowledge.** The shipped config now describes
background neutrally ("a video frame where nothing is happening", "a person not
doing anything", "an idle scene") instead of the earlier GTEA-specific table
description. All alternatives were compared with strictly nested CV (held-out Avg):

| Background strategy | Needs knowledge of the dataset? | SigLIP-L | Mean over 6 encoders |
| :--- | :--- | ---: | ---: |
| GTEA table description (previous default) | yes | 46.80 | 33.48 |
| **Neutral description (current default)** | **no** | **46.15** | **32.69** |
| Rejection: background = weakness of the best action match | no | 44.88 | — |
| Fixed threshold on the action scores | no | 42.86 | — |

Neutral wording costs about 0.8 Avg on average (better on OpenCLIP, worse on the other
five) and removes the last piece of GTEA-specific background knowledge, so it was
adopted. Rejection is a principled alternative and gives the segment count closest to
the ground truth, but scored lower. (The rejection and threshold rows used a smaller
search grid.)

**How much does the label wording matter?** (fixed tuned settings, all 28 videos,
measured before the background change)

| Wording | Labels | Avg |
| :--- | :--- | ---: |
| GTEA wording | object-level ("take cheese", pooled to verbs) | 47.68 |
| neutral wording | object-level | 45.40 |
| GTEA wording | bare verbs ("take") | 25.10 |
| neutral wording | bare verbs | 22.89 |

The model barely depends on the GTEA wording (−2.3 Avg), but it depends heavily on
**descriptive labels**: a text-image model needs a visible object to match. For any
new video, give "verb object" labels; `--group-by-verb` reports them as verbs.

## Overfitting and hardcoding check

| Check | Result |
| :--- | :--- |
| Every tuned value held out | Yes; 6 values chosen jointly inside each fold. |
| Stability | Min action 0.67 s, prototype weight 0.2 and background switch 0: **4/4 folds**. State weight 0.35 in 4/4 folds and window 2.0 s in 3/4, while tuning on all 28 videos picks 0.25 / 3.33 s (shipped); both settings are within the flat optimum. Action switch: 2/2 (8 vs 20). |
| Optimistic vs held-out | 47.64 against 46.15. |
| Cue can see labels? | No: it takes only frame embeddings and text built from label names. |
| Semantic or accidental? | The reversed-state control drops to 29.17, below having no cue (35.10). |
| Hardcoded values | Prompts, state descriptions, verb→state table and all durations are config (`OVTASv42Config`); no dataset names in `src/ovtas/ovtas_v4_2/`. |

**Still true, not fixed by this work:** the background-grammar idea, the
egocentric label templates and OVTAS++'s settings came from looking at GTEA (the
background wording no longer does). The state-cue
*diagnostic* (AUC 0.78 / 0.97) also used GTEA ground truth to decide the idea was
worth building. Its effect was then measured by nested CV, but only another dataset
can fully confirm it. Everything here uses one dataset and one encoder (SigLIP-Large).

## Remaining issues to address next

1. **Second dataset (most important).** Run v4.2 with its settings frozen on
   50 Salads to test whether the GTEA-derived design choices transfer.
2. **Other encoders.** Embeddings for 5 more VLMs are being extracted
   (`scripts/pipeline/extract_all_embeddings.py`); rerun the nested CV per encoder.
3. **Under-segmentation residue:** 2.6 action segments per video short.
4. **Verbs without a state change** (pour, stir, scoop, spread) get no temporal cue.
   A motion cue (e.g. optical flow or a video-text model) would be the next step.
5. **Label wording dependence:** bare verb labels lose ~20 Avg. Automatic label
   expansion (verb → likely objects) would help users who only have verbs.

## Reproduce

```bash
python scripts/pipeline/run_pipeline.py --config configs/gtea/verb11_ovtas_v4_2.yaml \
    --embeddings-dir outputs/gtea/embeddings_verb11 --out-dir results/gtea/06_ovtas_v4_2/predictions
python scripts/analysis/cross_validate_ovtas_v4_2.py      # nested CV + controls (~6 min)
python scripts/analysis/summarize_results.py
python scripts/figures/plot_ovtas_v4.py

# any video:
python scripts/pipeline/segment_video.py --video my.mp4 \
    --labels "background, take cup, pour water, stir spoon, put cup" \
    --background-label background --group-by-verb
```
