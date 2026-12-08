# Market-1501 seed-2026 checkpoint evaluation

This report records the five uploaded JSON reports and does not claim a separate independent training run.

## Evaluation protocol

- Protocol recorded by evaluator: Market-1501 single-query, same-PID-same-camera excluded, -1 junk excluded, PID0 negative
- Query count: 3,368.
- Gallery after junk removal: 15,913 (test folder: 19,732 images).
- Seed: 2026.
- Checkpoint SHA-256: all four recorded hashes matched during preflight.

## Standard retrieval metrics

| Model | Rank-1 (%) | Rank-5 (%) | Rank-10 (%) | mAP (%) |
|---|---:|---:|---:|---:|
| EfficientNet-B0 AvgPool | 91.75 | 97.42 | 98.46 | 80.95 |
| EfficientNet-B0 GeM | 90.88 | 96.94 | 98.16 | 79.11 |
| SST-ReID full | 91.81 | 97.33 | 98.57 | 81.32 |
| SST-ReID without Transformer | 92.31 | 97.33 | 98.46 | 81.52 |

## Interpretation

- Full SST-ReID improves mAP over AvgPool by 0.37 percentage points for this seed.
- The no-Transformer variant performs better than full SST-ReID on Rank-1 and mAP for this seed.
- These results are not three-seed means; retain the three-seed results in primary paper tables.

## Reproduction boundaries

- The uploaded preflight confirms file presence and SHA-256 agreement for all four checkpoints.
- Exact strict model-loading logs, package/environment snapshots, and fresh third-party reproduction are not included.
- The release must not include original Market-1501 images or raw pretrained/checkpoint binaries without verifying their redistribution rights.
- Include these results under `results/market1501/seed2026/` if the local repository passes the remaining code/licensing checks.
