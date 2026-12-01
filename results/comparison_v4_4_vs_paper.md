# Frozen OVTAS v4.4 vs the OVTAS paper, VLM by VLM

Same released frame features as the paper. One configuration (`configs/ovtas_v4_4.yaml`), chosen on GTEA only and frozen before any other dataset or VLM. MS-TCN protocol, no-action labels excluded from Edit/F1. Paper numbers: Table VI. **Bold** = better than the paper.

Settings: *all labels* = strict zero-shot; *own actions* = the actions present (unordered); *ordered list* = those actions in order of first appearance, one segment each. Evidence that the paper's numbers correspond to the ordered setting: `results/paper_order_analysis.md`.


## Summary (Avg)

| Dataset | VLM | Paper | all labels | task labels | own actions | ordered list |
|---|---|---:|---:|---:|---:|---:|
| gtea | SigLIP-M1 | 23.7 | **36.2** | – | **37.8** | **24.4** |
| gtea | SigLIP-M2 | 23.9 | **48.4** | **48.8** | **48.8** | **27.6** |
| gtea | OpenCLIP-M1 | 16.6 | **26.7** | – | **28.0** | **17.1** |
| gtea | OpenCLIP-M2 | 17.2 | **30.2** | – | **31.5** | **18.0** |
| gtea | OpenCLIP-M3 | 16.1 | **30.4** | – | **31.7** | **17.2** |
| gtea | CLIP-M1 | 21.6 | **26.5** | – | **27.3** | 17.4 |
| 50salads | SigLIP-M1 | 41.7 | 22.7 | – | 23.3 | **50.0** |
| 50salads | SigLIP-M2 | 41.4 | 28.1 | 28.1 | 28.5 | **55.5** |
| 50salads | OpenCLIP-M1 | 38.5 | 12.6 | – | 12.6 | 34.1 |
| 50salads | OpenCLIP-M2 | 39.3 | 13.9 | – | 14.1 | **39.5** |
| 50salads | OpenCLIP-M3 | 37.4 | 21.1 | – | 21.3 | **48.6** |
| 50salads | CLIP-M1 | 41.4 | 11.5 | – | 11.8 | 32.6 |
| breakfast | SigLIP-M2 | 46.5 | 5.2 | 14.5 | 22.6 | **51.7** |

## gtea

| VLM | System | F1@10 | F1@25 | F1@50 | Edit | Acc | Avg | Segments (GT) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SigLIP-M1 | paper | 21.1 | 13.0 | 4.9 | 51.2 | 28.3 | 23.7 | – |
| SigLIP-M1 | ours, all labels | **44.2** | **37.1** | **23.5** | 42.7 | **33.4** | **36.2** | 26.4 (32.9) |
| SigLIP-M1 | ours, own actions | **45.8** | **38.6** | **24.9** | 44.4 | **35.3** | **37.8** | 26.1 (32.9) |
| SigLIP-M1 | ours, ordered list | **29.4** | **19.0** | **8.7** | 36.4 | **28.6** | **24.4** | 7.7 (32.9) |
| SigLIP-M2 | paper | 21.3 | 13.8 | 5.4 | 51.1 | 28.1 | 23.9 | – |
| SigLIP-M2 | ours, all labels | **57.2** | **51.9** | **35.3** | 50.3 | **47.4** | **48.4** | 23.8 (32.9) |
| SigLIP-M2 | ours, task labels | **57.5** | **52.5** | **35.1** | 50.7 | **48.0** | **48.8** | 23.8 (32.9) |
| SigLIP-M2 | ours, own actions | **57.5** | **52.5** | **35.1** | 50.7 | **48.0** | **48.8** | 23.8 (32.9) |
| SigLIP-M2 | ours, ordered list | **32.5** | **24.6** | **11.5** | 36.4 | **32.9** | **27.6** | 7.7 (32.9) |
| OpenCLIP-M1 | paper | 15.2 | 9.6 | 3.6 | 34.0 | 20.4 | 16.6 | – |
| OpenCLIP-M1 | ours, all labels | **32.2** | **26.3** | **14.0** | **38.0** | **23.0** | **26.7** | 34.2 (32.9) |
| OpenCLIP-M1 | ours, own actions | **33.7** | **27.5** | **15.6** | **39.4** | **24.0** | **28.0** | 33.8 (32.9) |
| OpenCLIP-M1 | ours, ordered list | **15.7** | **10.1** | 1.7 | **36.4** | **21.7** | **17.1** | 7.7 (32.9) |
| OpenCLIP-M2 | paper | 15.9 | 10.0 | 3.8 | 35.3 | 21.0 | 17.2 | – |
| OpenCLIP-M2 | ours, all labels | **38.9** | **30.4** | **15.4** | **42.6** | **23.8** | **30.2** | 28.1 (32.9) |
| OpenCLIP-M2 | ours, own actions | **40.5** | **32.1** | **16.0** | **43.9** | **25.2** | **31.5** | 27.4 (32.9) |
| OpenCLIP-M2 | ours, ordered list | **18.2** | 9.8 | **3.9** | **36.4** | **21.5** | **18.0** | 7.7 (32.9) |
| OpenCLIP-M3 | paper | 14.5 | 9.3 | 3.4 | 32.7 | 20.4 | 16.1 | – |
| OpenCLIP-M3 | ours, all labels | **37.7** | **29.9** | **17.0** | **40.4** | **26.9** | **30.4** | 27.7 (32.9) |
| OpenCLIP-M3 | ours, own actions | **39.4** | **31.5** | **18.2** | **41.3** | **28.0** | **31.7** | 27.8 (32.9) |
| OpenCLIP-M3 | ours, ordered list | **17.1** | 8.4 | 1.4 | **36.4** | **22.6** | **17.2** | 7.7 (32.9) |
| CLIP-M1 | paper | 19.7 | 13.0 | 4.9 | 44.7 | 25.6 | 21.6 | – |
| CLIP-M1 | ours, all labels | **32.1** | **26.0** | **14.1** | 38.5 | 22.1 | **26.5** | 34.1 (32.9) |
| CLIP-M1 | ours, own actions | **32.7** | **26.4** | **14.3** | 40.0 | 23.0 | **27.3** | 33.9 (32.9) |
| CLIP-M1 | ours, ordered list | 18.2 | 9.0 | 1.7 | 36.4 | 21.9 | 17.4 | 7.7 (32.9) |

## 50salads

| VLM | System | F1@10 | F1@25 | F1@50 | Edit | Acc | Avg | Segments (GT) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SigLIP-M1 | paper | 42.6 | 31.4 | 14.1 | 88.7 | 31.5 | 41.7 | – |
| SigLIP-M1 | ours, all labels | 27.2 | 20.1 | 10.7 | 26.6 | 28.9 | 22.7 | 18.0 (20.0) |
| SigLIP-M1 | ours, own actions | 28.3 | 20.9 | 10.8 | 27.3 | 29.4 | 23.3 | 17.8 (20.0) |
| SigLIP-M1 | ours, ordered list | **53.1** | **41.2** | **21.7** | **91.8** | **42.2** | **50.0** | 17.3 (20.0) |
| SigLIP-M2 | paper | 42.4 | 31.3 | 14.2 | 87.9 | 31.4 | 41.4 | – |
| SigLIP-M2 | ours, all labels | 32.2 | 28.1 | **15.6** | 28.0 | **36.6** | 28.1 | 15.9 (20.0) |
| SigLIP-M2 | ours, task labels | 32.2 | 28.1 | **15.6** | 28.0 | **36.6** | 28.1 | 15.9 (20.0) |
| SigLIP-M2 | ours, own actions | 32.8 | 28.7 | **16.0** | 28.3 | **36.8** | 28.5 | 16.0 (20.0) |
| SigLIP-M2 | ours, ordered list | **58.9** | **49.2** | **29.5** | **91.8** | **47.9** | **55.5** | 17.3 (20.0) |
| OpenCLIP-M1 | paper | 40.8 | 30.0 | 13.2 | 78.0 | 30.7 | 38.5 | – |
| OpenCLIP-M1 | ours, all labels | 14.4 | 8.9 | 3.7 | 19.5 | 16.7 | 12.6 | 22.2 (20.0) |
| OpenCLIP-M1 | ours, own actions | 14.4 | 8.8 | 3.5 | 19.7 | 16.6 | 12.6 | 22.1 (20.0) |
| OpenCLIP-M1 | ours, ordered list | 29.5 | 18.3 | 8.2 | **91.8** | 22.9 | 34.1 | 17.3 (20.0) |
| OpenCLIP-M2 | paper | 41.1 | 31.1 | 13.8 | 79.2 | 31.4 | 39.3 | – |
| OpenCLIP-M2 | ours, all labels | 15.8 | 10.6 | 4.9 | 19.2 | 19.1 | 13.9 | 20.5 (20.0) |
| OpenCLIP-M2 | ours, own actions | 16.3 | 10.7 | 4.9 | 19.4 | 19.3 | 14.1 | 20.5 (20.0) |
| OpenCLIP-M2 | ours, ordered list | 38.8 | 27.8 | 10.0 | **91.8** | 29.2 | **39.5** | 17.3 (20.0) |
| OpenCLIP-M3 | paper | 39.2 | 29.2 | 12.4 | 76.0 | 30.4 | 37.4 | – |
| OpenCLIP-M3 | ours, all labels | 23.5 | 18.5 | 10.0 | 25.0 | 28.4 | 21.1 | 23.7 (20.0) |
| OpenCLIP-M3 | ours, own actions | 23.7 | 18.7 | 10.3 | 25.0 | 28.6 | 21.3 | 24.0 (20.0) |
| OpenCLIP-M3 | ours, ordered list | **51.0** | **39.3** | **19.0** | **91.8** | **41.8** | **48.6** | 17.3 (20.0) |
| CLIP-M1 | paper | 41.8 | 31.2 | 13.8 | 88.6 | 31.3 | 41.4 | – |
| CLIP-M1 | ours, all labels | 13.0 | 8.6 | 3.2 | 18.4 | 14.4 | 11.5 | 23.5 (20.0) |
| CLIP-M1 | ours, own actions | 13.3 | 8.7 | 3.3 | 19.1 | 14.8 | 11.8 | 23.3 (20.0) |
| CLIP-M1 | ours, ordered list | 27.3 | 16.1 | 5.4 | **91.8** | 22.2 | 32.6 | 17.3 (20.0) |

## breakfast

| VLM | System | F1@10 | F1@25 | F1@50 | Edit | Acc | Avg | Segments (GT) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SigLIP-M2 | paper | 54.0 | 39.5 | 15.2 | 92.7 | 30.9 | 46.5 | – |
| SigLIP-M2 | ours, all labels | 5.1 | 2.8 | 1.2 | 6.9 | 10.0 | 5.2 | 35.7 (6.8) |
| SigLIP-M2 | ours, task labels | 16.2 | 9.9 | 4.4 | 20.0 | 22.1 | 14.5 | 30.4 (6.8) |
| SigLIP-M2 | ours, own actions | 25.5 | 16.6 | 8.1 | 30.9 | **31.9** | 22.6 | 26.5 (6.8) |
| SigLIP-M2 | ours, ordered list | **54.5** | **42.8** | **26.3** | 92.6 | **42.2** | **51.7** | 5.2 (6.8) |
