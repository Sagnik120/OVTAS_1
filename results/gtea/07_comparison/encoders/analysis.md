# Encoder study: do the results hold beyond SigLIP-Large?

GTEA (11 verbs, 28 videos), standard protocol (MS-TCN evaluator, background
excluded from Edit and F1). Six frozen VLMs. v4.2 uses the neutral background description (no dataset knowledge). Embeddings come from
`scripts/pipeline/extract_all_embeddings.py` (models listed in
`configs/gtea/encoders.yaml`).

## 1. Frozen settings: every system, every encoder

Every system runs with its settings exactly as tuned on SigLIP-Large; only the
encoder changes (`scripts/analysis/benchmark_encoders.py` → `frozen_settings.csv`).
This is the strictest test: nothing is tuned for the new model. Avg:

| Encoder | Paper name | OVTAS | OVTAS+ | OVTAS++ | v4.1 | **v4.2** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| SigLIP-Large (tuned on this) | SigLIP-M2 | 7.4 | 11.2 | 33.8 | 37.6 | **47.6** |
| SigLIP-SO400M | SigLIP-M1 | 7.7 | 9.1 | 29.9 | 33.9 | **36.1** |
| SigLIP-Base | — | 7.0 | 8.3 | 26.6 | 30.7 | **33.8** |
| OpenCLIP ViT-B/32 (LAION-2B) | OpenCLIP-M1 | 6.6 | 6.6 | 22.5 | 21.3 | **29.5** |
| CLIP ViT-B/32 (OpenAI) | CLIP-M1 | 8.6 | 8.0 | 19.6 | 18.7 | **24.2** |
| CLIP ViT-B/16 (OpenAI) | CLIP-M2 | 8.0 | 8.6 | 22.4 | 20.4 | **26.7** |

## 2. v4.2 re-tuned per encoder (strictly nested CV)

`scripts/analysis/cross_validate_ovtas_v4_2.py --encoder-tag <tag>`, results in
`../../06_ovtas_v4_2/metrics/cross_validation_<tag>.json`. Held-out Avg:

| Encoder | No state cue | **v4.2** | Gain from cue | Reversed-state control | Frozen SigLIP-L settings (§1) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| SigLIP-Large | 35.10 | **46.15** | +11.1 | 29.17 | — |
| SigLIP-SO400M | 31.76 | **37.36** | +5.6 | 25.90 | 36.13 |
| SigLIP-Base | 26.46 | **33.58** | +7.1 | 24.82 | 33.83 |
| OpenCLIP B/32 | 23.06 | **28.59** | +5.5 | 20.48 | 29.49 |
| CLIP B/32 | 18.20 | **22.77** | +4.6 | 15.59 | 24.21 |
| CLIP B/16 | 22.42 | **27.68** | +5.3 | 17.08 | 26.65 |

## Findings

1. **v4.2 is the best system on all six encoders**, with frozen settings and with
   re-tuning.
2. **The state-change cue helps on every encoder** (+4.6 to +11.1 held-out), and
   **reversing its direction is worse than having no cue on every encoder**. The
   effect is semantic across model families, not an artefact of one model.
3. **The settings are not fitted to SigLIP-Large.** Re-tuning per encoder lands
   within ±1.4 Avg of the frozen settings for all five other encoders. Minimum
   action length (0.67 s) and prototype weight (0.2) are chosen in every fold for
   every encoder.
4. **But the size of the gain is partly SigLIP-L-specific.** The cue adds +11.1
   there and +4.6 to +7.1 elsewhere; v4.2's lead over OVTAS++ (frozen settings)
   shrinks from +13.8 to +4–7 on the other encoders.
5. **v4.1's prototype refinement does not transfer to CLIP-family models.** With
   frozen settings it is slightly below OVTAS++ on all three. v4.2 keeps the
   prototype step and still wins, because the state cue carries the gain.
6. **The SigLIP family is far stronger for this task** (34–48 Avg against 23–30 for
   CLIP/OpenCLIP). Contrary to the paper's ranking, SO400M (the paper's best,
   "M1") is clearly below SigLIP-Large here, even after re-tuning (37.4 vs 46.2).
   The paper's own GTEA difference between M1 and M2 is tiny (23.7 vs 23.9), so
   this gap comes from the parts of our pipeline (compound grounding, state cue)
   that SigLIP-Large happens to suit better.

## Caveats

* Still one dataset. The background grammar and GTEA wording came from looking at
  GTEA, and SigLIP-Large was the development model, which favours it in §1.
* Baseline and OVTAS+ use a single action-order seed here; their numbers move by
  about ±0.4 across seeds (see `../tables/architectures.json` for SigLIP-L).
* Two newer models in the paper (OpenCLIP B/16 "M2", PE-Core) are not included;
  they were not downloaded.

## Reproduce

```bash
python scripts/pipeline/extract_all_embeddings.py                     # ~2 h total
python scripts/analysis/benchmark_encoders.py                         # §1, ~5 min
for t in siglip_so400m siglip_base openclip_b32_laion2b clip_b32_openai clip_b16_openai; do
  python scripts/analysis/cross_validate_ovtas_v4_2.py --encoder-tag $t   # §2, ~6 min each
done
python scripts/figures/plot_ovtas_v4.py     # performance_curves/encoders_all_systems.png
```
