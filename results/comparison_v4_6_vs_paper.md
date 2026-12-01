# Frozen OVTAS v4.6 vs the OVTAS paper, VLM by VLM

Same released frame features as the paper. One configuration (`configs/ovtas_v4_6.yaml`), chosen on GTEA only and frozen before any other dataset or VLM. MS-TCN protocol, no-action labels excluded from Edit/F1. Paper numbers: Table VI. **Bold** = better than the paper.

Settings: *all labels* = strict zero-shot; *own actions* = the actions present (unordered); *ordered list* = those actions in order of first appearance, one segment each. Evidence that the paper's numbers correspond to the ordered setting: `results/paper_order_analysis.md`.


## Summary (Avg)

| Dataset | VLM | Paper | all labels | task labels | own actions | ordered list |
|---|---|---:|---:|---:|---:|---:|
| gtea | SigLIP-M1 | 23.7 | **37.3** | **37.6** | **37.6** | **24.4** |
| gtea | SigLIP-M2 | 23.9 | **48.6** | **47.9** | **47.9** | **27.6** |
| gtea | OpenCLIP-M1 | 16.6 | **27.9** | **29.0** | **29.0** | **17.1** |
| gtea | OpenCLIP-M2 | 17.2 | **31.2** | **31.3** | **31.3** | **18.0** |
| gtea | OpenCLIP-M3 | 16.1 | **30.6** | **31.5** | **31.5** | **17.2** |
| gtea | CLIP-M1 | 21.6 | **26.5** | **26.9** | **26.9** | 17.4 |
| 50salads | SigLIP-M1 | 41.7 | 22.3 | 22.3 | 22.8 | **50.0** |
| 50salads | SigLIP-M2 | 41.4 | 28.8 | 28.8 | 29.2 | **55.5** |
| 50salads | OpenCLIP-M1 | 38.5 | 12.8 | 12.8 | 12.9 | 34.1 |
| 50salads | OpenCLIP-M2 | 39.3 | 14.5 | 14.5 | 14.6 | **39.5** |
| 50salads | OpenCLIP-M3 | 37.4 | 21.4 | 21.4 | 21.6 | **48.6** |
| 50salads | CLIP-M1 | 41.4 | 11.8 | 11.8 | 12.2 | 32.6 |
| breakfast | SigLIP-M1 | 46.4 | 4.2 | 16.1 | 28.9 | **47.1** |
| breakfast | SigLIP-M2 | 46.5 | 5.2 | 18.5 | 33.0 | **51.7** |
| breakfast | OpenCLIP-M1 | 45.3 | 2.5 | 11.7 | 22.1 | 40.9 |
| breakfast | OpenCLIP-M2 | 45.9 | 2.9 | 12.6 | 24.0 | 42.9 |
| breakfast | OpenCLIP-M3 | 45.3 | 3.1 | 13.7 | 25.2 | 43.9 |
| breakfast | CLIP-M1 | 46.4 | 2.6 | 11.8 | 22.8 | 43.1 |

## gtea

| VLM | System | F1@10 | F1@25 | F1@50 | Edit | Acc | Avg | Segments (GT) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SigLIP-M1 | paper | 21.1 | 13.0 | 4.9 | 51.2 | 28.3 | 23.7 | – |
| SigLIP-M1 | ours, all labels | **45.5** | **38.6** | **25.4** | 43.4 | **33.8** | **37.3** | 21.2 (32.9) |
| SigLIP-M1 | ours, task labels | **46.7** | **39.2** | **22.7** | 45.0 | **34.4** | **37.6** | 18.9 (32.9) |
| SigLIP-M1 | ours, own actions | **46.7** | **39.2** | **22.7** | 45.0 | **34.4** | **37.6** | 18.9 (32.9) |
| SigLIP-M1 | ours, ordered list | **29.4** | **19.0** | **8.7** | 36.4 | **28.6** | **24.4** | 7.7 (32.9) |
| SigLIP-M2 | paper | 21.3 | 13.8 | 5.4 | 51.1 | 28.1 | 23.9 | – |
| SigLIP-M2 | ours, all labels | **58.9** | **52.3** | **33.8** | 50.9 | **47.1** | **48.6** | 21.0 (32.9) |
| SigLIP-M2 | ours, task labels | **57.8** | **52.6** | **32.6** | 49.7 | **46.5** | **47.9** | 18.8 (32.9) |
| SigLIP-M2 | ours, own actions | **57.8** | **52.6** | **32.6** | 49.7 | **46.5** | **47.9** | 18.8 (32.9) |
| SigLIP-M2 | ours, ordered list | **32.5** | **24.6** | **11.5** | 36.4 | **32.9** | **27.6** | 7.7 (32.9) |
| OpenCLIP-M1 | paper | 15.2 | 9.6 | 3.6 | 34.0 | 20.4 | 16.6 | – |
| OpenCLIP-M1 | ours, all labels | **34.3** | **27.4** | **16.3** | **39.6** | **21.8** | **27.9** | 26.8 (32.9) |
| OpenCLIP-M1 | ours, task labels | **35.7** | **29.1** | **16.1** | **41.6** | **22.7** | **29.0** | 22.3 (32.9) |
| OpenCLIP-M1 | ours, own actions | **35.7** | **29.1** | **16.1** | **41.6** | **22.7** | **29.0** | 22.3 (32.9) |
| OpenCLIP-M1 | ours, ordered list | **15.7** | **10.1** | 1.7 | **36.4** | **21.7** | **17.1** | 7.7 (32.9) |
| OpenCLIP-M2 | paper | 15.9 | 10.0 | 3.8 | 35.3 | 21.0 | 17.2 | – |
| OpenCLIP-M2 | ours, all labels | **41.1** | **32.1** | **15.5** | **43.1** | **24.2** | **31.2** | 22.8 (32.9) |
| OpenCLIP-M2 | ours, task labels | **41.5** | **31.7** | **15.2** | **43.7** | **24.5** | **31.3** | 19.9 (32.9) |
| OpenCLIP-M2 | ours, own actions | **41.5** | **31.7** | **15.2** | **43.7** | **24.5** | **31.3** | 19.9 (32.9) |
| OpenCLIP-M2 | ours, ordered list | **18.2** | 9.8 | **3.9** | **36.4** | **21.5** | **18.0** | 7.7 (32.9) |
| OpenCLIP-M3 | paper | 14.5 | 9.3 | 3.4 | 32.7 | 20.4 | 16.1 | – |
| OpenCLIP-M3 | ours, all labels | **37.9** | **31.4** | **17.2** | **40.5** | **26.2** | **30.6** | 23.1 (32.9) |
| OpenCLIP-M3 | ours, task labels | **40.2** | **32.2** | **16.3** | **42.5** | **26.3** | **31.5** | 20.6 (32.9) |
| OpenCLIP-M3 | ours, own actions | **40.2** | **32.2** | **16.3** | **42.5** | **26.3** | **31.5** | 20.6 (32.9) |
| OpenCLIP-M3 | ours, ordered list | **17.1** | 8.4 | 1.4 | **36.4** | **22.6** | **17.2** | 7.7 (32.9) |
| CLIP-M1 | paper | 19.7 | 13.0 | 4.9 | 44.7 | 25.6 | 21.6 | – |
| CLIP-M1 | ours, all labels | **32.8** | **26.4** | **13.9** | 38.2 | 21.4 | **26.5** | 27.4 (32.9) |
| CLIP-M1 | ours, task labels | **33.9** | **27.3** | **15.0** | 37.7 | 20.5 | **26.9** | 22.2 (32.9) |
| CLIP-M1 | ours, own actions | **33.9** | **27.3** | **15.0** | 37.7 | 20.5 | **26.9** | 22.2 (32.9) |
| CLIP-M1 | ours, ordered list | 18.2 | 9.0 | 1.7 | 36.4 | 21.9 | 17.4 | 7.7 (32.9) |

## 50salads

| VLM | System | F1@10 | F1@25 | F1@50 | Edit | Acc | Avg | Segments (GT) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SigLIP-M1 | paper | 42.6 | 31.4 | 14.1 | 88.7 | 31.5 | 41.7 | – |
| SigLIP-M1 | ours, all labels | 26.9 | 20.0 | 9.8 | 25.9 | 28.7 | 22.3 | 15.1 (20.0) |
| SigLIP-M1 | ours, task labels | 26.9 | 20.0 | 9.8 | 25.9 | 28.7 | 22.3 | 15.1 (20.0) |
| SigLIP-M1 | ours, own actions | 27.8 | 20.7 | 10.0 | 26.5 | 29.1 | 22.8 | 14.9 (20.0) |
| SigLIP-M1 | ours, ordered list | **53.1** | **41.2** | **21.7** | **91.8** | **42.2** | **50.0** | 17.3 (20.0) |
| SigLIP-M2 | paper | 42.4 | 31.3 | 14.2 | 87.9 | 31.4 | 41.4 | – |
| SigLIP-M2 | ours, all labels | 33.5 | 29.2 | **15.6** | 28.8 | **37.1** | 28.8 | 13.5 (20.0) |
| SigLIP-M2 | ours, task labels | 33.5 | 29.2 | **15.6** | 28.8 | **37.1** | 28.8 | 13.5 (20.0) |
| SigLIP-M2 | ours, own actions | 33.8 | 29.8 | **16.0** | 29.2 | **37.3** | 29.2 | 13.4 (20.0) |
| SigLIP-M2 | ours, ordered list | **58.9** | **49.2** | **29.5** | **91.8** | **47.9** | **55.5** | 17.3 (20.0) |
| OpenCLIP-M1 | paper | 40.8 | 30.0 | 13.2 | 78.0 | 30.7 | 38.5 | – |
| OpenCLIP-M1 | ours, all labels | 15.4 | 9.1 | 3.9 | 19.4 | 16.1 | 12.8 | 17.5 (20.0) |
| OpenCLIP-M1 | ours, task labels | 15.4 | 9.1 | 3.9 | 19.4 | 16.1 | 12.8 | 17.5 (20.0) |
| OpenCLIP-M1 | ours, own actions | 15.4 | 9.1 | 3.9 | 20.1 | 16.2 | 12.9 | 17.5 (20.0) |
| OpenCLIP-M1 | ours, ordered list | 29.5 | 18.3 | 8.2 | **91.8** | 22.9 | 34.1 | 17.3 (20.0) |
| OpenCLIP-M2 | paper | 41.1 | 31.1 | 13.8 | 79.2 | 31.4 | 39.3 | – |
| OpenCLIP-M2 | ours, all labels | 16.8 | 11.4 | 5.0 | 19.6 | 19.5 | 14.5 | 16.8 (20.0) |
| OpenCLIP-M2 | ours, task labels | 16.8 | 11.4 | 5.0 | 19.6 | 19.5 | 14.5 | 16.8 (20.0) |
| OpenCLIP-M2 | ours, own actions | 17.2 | 11.4 | 4.9 | 20.0 | 19.6 | 14.6 | 16.7 (20.0) |
| OpenCLIP-M2 | ours, ordered list | 38.8 | 27.8 | 10.0 | **91.8** | 29.2 | **39.5** | 17.3 (20.0) |
| OpenCLIP-M3 | paper | 39.2 | 29.2 | 12.4 | 76.0 | 30.4 | 37.4 | – |
| OpenCLIP-M3 | ours, all labels | 24.5 | 19.4 | 9.9 | 25.0 | 28.3 | 21.4 | 19.8 (20.0) |
| OpenCLIP-M3 | ours, task labels | 24.5 | 19.4 | 9.9 | 25.0 | 28.3 | 21.4 | 19.8 (20.0) |
| OpenCLIP-M3 | ours, own actions | 24.4 | 19.6 | 10.2 | 25.3 | 28.4 | 21.6 | 19.7 (20.0) |
| OpenCLIP-M3 | ours, ordered list | **51.0** | **39.3** | **19.0** | **91.8** | **41.8** | **48.6** | 17.3 (20.0) |
| CLIP-M1 | paper | 41.8 | 31.2 | 13.8 | 88.6 | 31.3 | 41.4 | – |
| CLIP-M1 | ours, all labels | 13.1 | 9.3 | 3.3 | 19.1 | 14.1 | 11.8 | 18.8 (20.0) |
| CLIP-M1 | ours, task labels | 13.1 | 9.3 | 3.3 | 19.1 | 14.1 | 11.8 | 18.8 (20.0) |
| CLIP-M1 | ours, own actions | 13.7 | 9.5 | 3.3 | 19.8 | 14.5 | 12.2 | 18.6 (20.0) |
| CLIP-M1 | ours, ordered list | 27.3 | 16.1 | 5.4 | **91.8** | 22.2 | 32.6 | 17.3 (20.0) |

## breakfast

| VLM | System | F1@10 | F1@25 | F1@50 | Edit | Acc | Avg | Segments (GT) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SigLIP-M1 | paper | 54.0 | 39.5 | 15.0 | 92.7 | 30.9 | 46.4 | – |
| SigLIP-M1 | ours, all labels | 3.9 | 2.0 | 0.7 | 6.3 | 8.3 | 4.2 | 37.9 (6.8) |
| SigLIP-M1 | ours, task labels | 20.0 | 12.5 | 5.4 | 23.7 | 19.1 | 16.1 | 19.7 (6.8) |
| SigLIP-M1 | ours, own actions | 35.5 | 25.4 | 12.5 | 42.8 | 28.3 | 28.9 | 13.4 (6.8) |
| SigLIP-M1 | ours, ordered list | 49.1 | 36.8 | **20.9** | 92.6 | **36.3** | **47.1** | 5.2 (6.8) |
| SigLIP-M2 | paper | 54.0 | 39.5 | 15.2 | 92.7 | 30.9 | 46.5 | – |
| SigLIP-M2 | ours, all labels | 5.2 | 2.9 | 1.3 | 7.0 | 9.7 | 5.2 | 31.9 (6.8) |
| SigLIP-M2 | ours, task labels | 22.8 | 15.3 | 7.2 | 24.7 | 22.5 | 18.5 | 18.1 (6.8) |
| SigLIP-M2 | ours, own actions | 40.4 | 30.2 | **16.3** | 45.3 | **33.0** | 33.0 | 12.6 (6.8) |
| SigLIP-M2 | ours, ordered list | **54.5** | **42.8** | **26.3** | 92.6 | **42.2** | **51.7** | 5.2 (6.8) |
| OpenCLIP-M1 | paper | 52.6 | 38.2 | 14.8 | 90.3 | 30.4 | 45.3 | – |
| OpenCLIP-M1 | ours, all labels | 1.9 | 0.9 | 0.2 | 4.6 | 4.8 | 2.5 | 36.7 (6.8) |
| OpenCLIP-M1 | ours, task labels | 14.0 | 7.7 | 2.9 | 21.1 | 12.8 | 11.7 | 19.5 (6.8) |
| OpenCLIP-M1 | ours, own actions | 26.5 | 17.6 | 7.5 | 38.7 | 20.3 | 22.1 | 13.4 (6.8) |
| OpenCLIP-M1 | ours, ordered list | 40.7 | 28.7 | 13.8 | **92.6** | 28.7 | 40.9 | 5.2 (6.8) |
| OpenCLIP-M2 | paper | 53.5 | 38.9 | 15.4 | 91.2 | 30.7 | 45.9 | – |
| OpenCLIP-M2 | ours, all labels | 2.2 | 1.0 | 0.3 | 4.8 | 6.0 | 2.9 | 35.2 (6.8) |
| OpenCLIP-M2 | ours, task labels | 15.1 | 8.4 | 3.2 | 21.4 | 14.8 | 12.6 | 19.1 (6.8) |
| OpenCLIP-M2 | ours, own actions | 28.9 | 19.5 | 8.7 | 39.6 | 23.3 | 24.0 | 13.3 (6.8) |
| OpenCLIP-M2 | ours, ordered list | 43.6 | 30.9 | **16.1** | **92.6** | **31.5** | 42.9 | 5.2 (6.8) |
| OpenCLIP-M3 | paper | 52.8 | 38.1 | 14.9 | 90.5 | 30.2 | 45.3 | – |
| OpenCLIP-M3 | ours, all labels | 2.5 | 1.1 | 0.4 | 5.3 | 6.2 | 3.1 | 34.5 (6.8) |
| OpenCLIP-M3 | ours, task labels | 16.5 | 10.0 | 4.0 | 22.5 | 15.3 | 13.7 | 18.9 (6.8) |
| OpenCLIP-M3 | ours, own actions | 30.5 | 21.1 | 10.0 | 40.8 | 23.9 | 25.2 | 13.1 (6.8) |
| OpenCLIP-M3 | ours, ordered list | 44.8 | 32.1 | **17.6** | **92.6** | **32.5** | 43.9 | 5.2 (6.8) |
| CLIP-M1 | paper | 54.0 | 39.5 | 15.2 | 92.6 | 30.9 | 46.4 | – |
| CLIP-M1 | ours, all labels | 1.9 | 0.8 | 0.3 | 4.6 | 5.2 | 2.6 | 38.3 (6.8) |
| CLIP-M1 | ours, task labels | 14.2 | 7.6 | 2.8 | 20.7 | 13.9 | 11.8 | 20.3 (6.8) |
| CLIP-M1 | ours, own actions | 27.3 | 18.2 | 7.9 | 38.5 | 22.2 | 22.8 | 13.6 (6.8) |
| CLIP-M1 | ours, ordered list | 43.6 | 31.2 | **16.6** | 92.6 | **31.5** | 43.1 | 5.2 (6.8) |
