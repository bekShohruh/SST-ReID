# Installation and usage

## Install from local clone (recommended first)

Windows PowerShell or Command Prompt:

```bat
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -e ".[plots]"
.venv\Scripts\python.exe -m sstreid_research model-info
.venv\Scripts\python.exe -m sstreid_research metrics-demo
.venv\Scripts\python.exe -m sstreid_research compare --output docs/figures
```

Install compatible PyTorch and torchvision using the installation guide for your CPU/CUDA configuration before running the model or the benchmark evaluator. PyTorch is not required to generate comparison tables.

**PyPI status**: Not published yet. After review, upload as distribution `sstreid-research` (name availability must be verified); only then would `pip install sstreid-research` work.

## Build and embed a local image (trained weights required)

```python
from sstreid_research.models import load_checkpoint, embed_image
model, info = load_checkpoint("CHECKPOINT.pt", model="sst_full", device="cpu")
vector = embed_image(model, "PERSON_CROP.jpg")
print(vector.shape)  # (1280,)
```

## Market-1501 genuine benchmark

```bat
.venv\Scripts\python.exe -m sstreid_research eval-market --dataset C:\path\to\Market-1501-v15.09.15 --checkpoint CHECKPOINT.pt --model sst_full --output local_results\market.json
```

`--expected-sha256` can check the checkpoint against its documented digest. The scoring removes same-PID/same-camera examples and identity -1 junk and retains PID 0 distractors. It does not reuse same-image matches.

## Regenerate figures, no datasets/weights required

```bat
.venv\Scripts\python.exe -m sstreid_research compare --output docs/figures
```

This regenerates CSV and Markdown tables plus PNG/PDF figures from the archived results. There are no interpolated CMC curves or pair-threshold classification charts. To generate a full CMC curve, use real embeddings and the evaluator.

## Academic reporting precautions

- Results for Market and CUHK03 are independent per-dataset training/evaluation. **Do not claim zero-shot transfer**.
- iLIDS-VID uses video-sequence data and its own aggregation scheme.
- MOT20 temporal-reappearance is custom, not the official cross-camera Re-ID test.
- Means and standard deviations from three training seeds are not a substitute for independent validation on future data.
- Parameter and computational-profiling sources have their own training/retrieval model definition; see table notes.
