# SST-ReID — Sparse Spatial-Semantic Token Refinement for Person Re-Identification

<!-- PYPI-SYNC -->
[![PyPI](https://img.shields.io/pypi/v/sstreid-research)](https://pypi.org/project/sstreid-research/) [![Python](https://img.shields.io/pypi/pyversions/sstreid-research)](https://pypi.org/project/sstreid-research/) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Install from PyPI

The published release is [0.1.0rc2](https://pypi.org/project/sstreid-research/0.1.0rc2/), a pre-release.

```bash
python -m pip install "sstreid-research[models]==0.1.0rc2"
```

The wheel contains Python code, not pretrained weights. Clone this repository to obtain the four model files and example scripts:

```bash
git clone https://github.com/bekShohruh/SST-ReID.git
cd SST-ReID
python -m pip install ultralytics opencv-python
python examples/hello_world.py person.jpg
python examples/webcam.py 0
python examples/webcam.py video.mp4
python tools/diagnostic_gui.py --source 0
```

For an installed wheel used from another directory, pass the absolute path to the cloned `models/pretrained` directory:

```python
from sstreid_research.pretrained import load_pretrained
from sstreid_research.models import embed_image
model, device = load_pretrained("market1501", model_dir="/path/to/SST-ReID/models/pretrained")
features = embed_image(model, "person.jpg", device=device)
print(features.shape)  # (1280,)
```

Automatic downloading is not provided by this release. Use authorized imagery; session-local identity predictions are auxiliary demonstrations, not benchmark accuracy.


[Status: MIT-licensed release candidate — public release still requires rights approval](NOTICE.md)

Reproducible research source for efficient person re-identification, containing the **checkpoint-compatible H13 architecture**, Market-1501 training/evaluation code, ablations, archived experiments, and multi-dataset comparison plots.

**Pretrained research models:** four seed-2026 SST-ReID checkpoints are provided under `models/pretrained/`. These are research models, not a guarantee of performance in new environments. Download datasets only from the original owners under their terms. See `NOTICE.md` and `docs/THIRD_PARTY_RIGHTS.md`.

<!-- SST-FINAL-QUICKSTART -->
## Pretrained quick start

```bash
python -m pip install -e ".[models]"
python -m pip install ultralytics opencv-python
python examples/hello_world.py person.jpg
python examples/webcam.py 0
python tools/diagnostic_gui.py --source 0
```

Use consenting participants or authorized recordings. The GUI's temporary IDs are predictions, not benchmark accuracy. See [pretrained models](docs/PRETRAINED.md) and [diagnostics](docs/DIAGNOSTICS.md).

## Quick start (Python 3.10+)

```bash
python -m pip install -e ".[plots]"
python -m sstreid_research model-info
python -m sstreid_research metrics-demo
python -m sstreid_research compare --output docs/figures
```

The default install only needs NumPy; the plotting extra adds matplotlib. To run models or evaluate checkpoints, install PyTorch + torchvision appropriate for your CPU/CUDA, and Pillow. Training scripts require additional experiment dependencies; see `requirements.txt`.

### Model inference with a retained trained checkpoint

```python
from sstreid_research.models import load_checkpoint, embed_image
net, metadata = load_checkpoint("CHECKPOINT.pt", "sst_full", device="cpu")
embedding = embed_image(net, "PERSON_CROP.jpg")
assert embedding.shape == (1280,)
```

### Real Market-1501 evaluation (no re-ranking)

```bash
python -m sstreid_research eval-market --dataset /path/to/Market-1501-v15.09.15 --checkpoint /path/to/reported_epoch.pt --model sst_full --output local_results/market.json
```

The evaluation uses full query-to-gallery retrieval, excludes same-identity/same-camera matches, removes PID=-1 junk, retains PID=0 distractors, and returns Rank-1/5/10, mAP, and the full CMC array. **Pair-level classification accuracy is not used as the main Re-ID metric.**

## Main image Re-ID comparisons

3 training seeds, mean ± sample standard deviation, percent. Results are archived experiments—not retrained by this package.

| Model | Market Rank-1 | Market mAP | CUHK03-NP Rank-1 | CUHK03-NP mAP |
|---|---:|---:|---:|---:|
| EfficientNet-B0 AvgPool | 91.87 ± 0.17 | 80.96 ± 0.01 | 56.71 ± 0.77 | 55.34 ± 0.18 |
| EfficientNet-B0 GeM | 91.03 ± 0.19 | 79.04 ± 0.06 | 56.21 ± 0.33 | 54.23 ± 0.18 |
| OSNet-x0.25 | 73.86 ± 0.24 | 51.74 ± 0.15 | 16.10 ± 0.30 | 17.43 ± 0.03 |
| OSNet-x0.5 | 87.18 ± 0.16 | 71.16 ± 0.19 | 35.43 ± 0.33 | 34.82 ± 0.16 |
| SST-ReID full | 92.04 ± 0.21 | 81.33 ± 0.09 | 57.29 ± 0.07 | 55.39 ± 0.21 |
| **SST-ReID no Transformer** | **92.27 ± 0.10** | **81.54 ± 0.10** | **57.60 ± 0.95** | **55.87 ± 0.22** |

Source: `results/official_summaries/CUHK03_OFFICIAL_SIX_MODELS.csv`. CUHK03 is the **official non-picked detected** split. OSNet requires its own upstream implementation; published baselines are not necessarily equal-backbone or equal-training-budget to the proposed method. Do not imply a statistically significant advantage from these small mean differences.

## Visual comparisons

The following figures are generated directly from CSV source data with `python -m sstreid_research compare --output docs/figures`:

- `docs/figures/image_market_rank1_3seeds.png` / `image_market_map_3seeds.png`
- `docs/figures/image_cuhk03np_rank1_3seeds.png` / `image_cuhk03np_map_3seeds.png`
- `docs/figures/ilids_vid_rank1_map.png` — **video retrieval**, 10 official splits × 3 seeds
- `docs/figures/mot20_custom_rank1_map.png` — **custom** temporal reappearance, 3 seeds
- `docs/figures/complexity_gflops_params.png` — approximated 2×THOP MACs vs parameter count

Preview of Market-1501 Rank-1 and mAP (the files are directly rendered from three-seed data):

![Market-1501 Rank-1 comparison](docs/figures/image_market_rank1_3seeds.png)

![Market-1501 mAP comparison](docs/figures/image_market_map_3seeds.png)

For a separate benchmark and protocol, see the CUHK03 detected comparison:

![CUHK03-NP mAP comparison](docs/figures/image_cuhk03np_map_3seeds.png)

Video and custom temporal protocols remain separate:

![iLIDS-VID video retrieval comparison](docs/figures/ilids_vid_rank1_map.png)

![MOT20 custom temporal reappearance comparison](docs/figures/mot20_custom_rank1_map.png)

See `docs/figures/COMPARISON_REPORT.md` for the full tabular comparisons and protocol qualifications. iLIDS and MOT20 values must **not** be ranked alongside image Re-ID scores as if their protocols were interchangeable.

## Original training scripts and reproducibility evidence

- `models/head_zoo.py`, `models/reviewer_models.py`: unaltered canonical H13 and ablation model structure used for recorded checkpoints.
- `models/market_reviewer_train.py`, `models/cuhk_train.py`: archival training entry points.
- `scripts/` and `reproduction/experiment_sources/`: Windows training scripts and archived additional experiments; historic paths/dependencies may need configuration.
- `results/official_summaries/`: provenance CSV files for the published numerical comparisons.
- `results/market1501/seed2026/`: **four locally rerun** Model/Rank/mAP comparisons using SHA-256-validated retained checkpoints. Other datasets have only archived evidence until rerun.
- `docs/INSTALLATION_AND_EXAMPLES.md`: installation, evaluator usage, limitations.

## PyPI

Published package: [sstreid-research 0.1.0rc2](https://pypi.org/project/sstreid-research/0.1.0rc2/). See the installation section above.

## Method and limitations

EfficientNet-B0 backbone; learnable GeM global anchor; 6×2=12 spatial tokens and one semantic token, 128-dimensional tokens, 2-layer/4-head transformer, residual global fusion, 1280-dimensional L2-normalized descriptor (256×128 input). Earlier 384D/320K-parameter model was a separate predecessor. The no-Transformer variant is competitive and sometimes stronger; **do not claim a universal attention benefit**.

## License and permitted redistribution

Original SST-ReID research code is provided under the **MIT License**; see [`LICENSE`](LICENSE). The software distribution identifies the license with SPDX identifier `MIT`. This grant does not cover dataset images, external checkpoints, upstream third-party code, or other materials outside the contributors' rights. Public release still requires confirmation by all rights holders. See [`NOTICE.md`](NOTICE.md) and [`docs/THIRD_PARTY_RIGHTS.md`](docs/THIRD_PARTY_RIGHTS.md).

## Webcam or video: YOLO + SST-ReID

Install the optional dependencies (install a compatible PyTorch/torchvision pair first):

```bash
python -m pip install -e ".[models,video-yolo]"
python examples/04_webcam_video_demo.py --source 0 --checkpoint reported_epoch.pt --detector yolo --yolo-weights person_detector.pt
python examples/04_webcam_video_demo.py --source video.mp4 --checkpoint reported_epoch.pt --detector yolo --yolo-weights person_detector.pt
```

Use locally obtained, authorized checkpoints. The example detects persons and extracts 1280-D normalized features in memory; temporary session labels are not ground-truth identities. Press Q or Esc to stop. See [video demo documentation](docs/WEBCAM_VIDEO_DEMO.md) for details and license limitations. This is not a benchmark.

<!-- SST-PRETRAINED-START -->
## Pretrained model quick start

See [pretrained models and YOLO examples](docs/PRETRAINED.md).
<!-- SST-PRETRAINED-END -->

<!-- SST-DIAGNOSTICS -->
## Minimal examples and diagnostics

See [quick examples and diagnostic controls](docs/DIAGNOSTICS.md).
