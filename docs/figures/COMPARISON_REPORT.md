# SST-ReID experimental comparison tables

All values below are archived experimental results, not new training runs.
Standard **image Re-ID**, official **video Re-ID**, and custom **temporal reappearance** protocols are separate; do not compare scores directly between protocols.
All performance columns are Rank-1 and **mAP**, not pair-level classification accuracy.

## Image Re-ID: three seeds, mean ± sample SD (%)

| Model | Market Rank-1 | Market mAP | CUHK03-NP Rank-1 | CUHK03-NP mAP |
|---|---:|---:|---:|---:|
| EfficientNet-B0 AvgPool | 91.87 ± 0.17 | 80.96 ± 0.01 | 56.71 ± 0.77 | 55.34 ± 0.18 |
| EfficientNet-B0 GeM | 91.03 ± 0.19 | 79.04 ± 0.06 | 56.21 ± 0.33 | 54.23 ± 0.18 |
| OSNet-x0.25 | 73.86 ± 0.24 | 51.74 ± 0.15 | 16.10 ± 0.30 | 17.43 ± 0.03 |
| OSNet-x0.5 | 87.18 ± 0.16 | 71.16 ± 0.19 | 35.43 ± 0.33 | 34.82 ± 0.16 |
| SST-ReID, full | 92.04 ± 0.21 | 81.33 ± 0.09 | 57.29 ± 0.07 | 55.39 ± 0.21 |
| SST-ReID, no Transformer | 92.27 ± 0.10 | 81.54 ± 0.10 | 57.60 ± 0.95 | 55.87 ± 0.22 |

Notes: CUHK03-NP uses the detected official protocol. OSNet source code and pretrained weights are not bundled. Some baseline training implementations differ; consult the provenance notes.

## iLIDS-VID: official 10 splits, three seeds per split

| Model | Rank-1, mean ± SD | mAP, mean ± SD |
|---|---:|---:|
| eff_gem | 43.40 ± 2.60 | 56.41 ± 1.95 |
| no_transformer | 46.64 ± 2.73 | 59.69 ± 1.85 |
| sst_full | 47.60 ± 2.73 | 60.26 ± 1.89 |

SD for iLIDS is computed across equal-weight split means, **not across all 30 runs**.

## MOT20-derived custom temporal reappearance protocol

| Model | Rank-1, mean ± SD | mAP, mean ± SD |
|---|---:|---:|
| sst_full | 62.69 ± 0.79 | 34.35 ± 0.54 |
| no_transformer | 62.96 ± 0.52 | 34.59 ± 0.58 |
| eff_avg | 62.61 ± 0.35 | 33.73 ± 0.45 |

Custom MOT20 temporal reappearance is **not** the official cross-camera person Re-ID protocol and **not** an MOT tracking metric.

## Computational profiling

Profiling was on GTX 1080, FP32, batch size 1, 256x128 input; approximate GFLOPs use 2 × THOP-counted MACs (unsupported ops can be omitted).
Do not generalize hardware-dependent latency/FPS comparisons to other devices.

## Data provenance

Image table: `results/official_summaries/CUHK03_OFFICIAL_SIX_MODELS.csv`.
Video: `results/official_summaries/ilids_overall.csv`; custom MOT20: `results/official_summaries/mot20_aggregate.csv`.
Profiles: `results/official_summaries/unified_profile.csv`.
The generated figures use the CSV inputs at runtime; no interpolated CMC curves are fabricated.
