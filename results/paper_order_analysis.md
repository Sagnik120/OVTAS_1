# What setting do the OVTAS paper's numbers correspond to?

The paper states that it uses only the *action set* of each video, with the
optimal-transport prior's action order randomised. Its own tables argue
otherwise:

* Breakfast Avg is almost the same for all 14 VLMs (44.4-46.6, Edit 88.7-92.8),
  although the VLMs differ strongly in recognition (GTEA Avg 15.0-23.9).
* Its Stage-1 ablation (frame features randomly permuted) still reaches 28.5%
  accuracy on 50 Salads (full model: 31.3%).

Test with the paper's method on its released SigLIP-Large features
(`scripts/analysis/paper_order_analysis.py`; Breakfast: every 8th video):

| Dataset | Action set order | Edit | Acc | Avg |
|---|---|---:|---:|---:|
| 50 Salads | random (as stated) | 0.9 | 7.0 | 1.7 |
| 50 Salads | ground-truth order | 2.4 | **34.0** | 7.8 |
| 50 Salads | ground-truth order + permuted features | 0.6 | **29.2** | 6.0 |
| Breakfast | random (as stated) | 22.1 | 18.5 | 10.5 |
| Breakfast | ground-truth order | 28.9 | **31.5** | 16.3 |
| Breakfast | ground-truth order + permuted features | 8.8 | **30.8** | 8.9 |
| GTEA | random (as stated) | 23.7 | 15.8 | 11.3 |
| GTEA | ground-truth order | 32.3 | 21.9 | 15.1 |

The paper's accuracies (50 Salads 31.4, Breakfast 30.9) and its Stage-1
ablation (28.5) are reproduced only when the prior knows the order of the
actions. Their Edit (88-93) is not reproduced by their decoder (argmax of the
coupling); it is reproduced by a one-segment-per-listed-action decoder, which
also explains why their Edit barely changes across VLMs: with an ordered list,
the segment sequence comes from the list, not from the VLM. OVTAS v4.4's
ordered decoder gives Edit 91.8 (50 Salads) and 92.6 (Breakfast) for every VLM.

Conclusion: the paper's 50 Salads and Breakfast numbers are compared with
OVTAS v4.4's **ordered list** setting; its GTEA numbers with all settings.
