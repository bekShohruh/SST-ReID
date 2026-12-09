# Pretrained SST-ReID models (repository checkout)

Use only authorized data and comply with the separate detector and dataset/model terms. The MIT code license does not automatically establish redistribution rights for trained weights. Model registry records seed, source hash, exported hash and validation scope. The four checkpoint exports have not been independently benchmark-reproduced by the export smoke test. Three-seed aggregate results are not individual checkpoint scores.

Install in a compatible Python/PyTorch environment:

```sh
python -m pip install -e ".[models]"
python -m pip install ultralytics opencv-python
```

Ultralytics is optional and separately licensed. The default YOLO11n COCO detector may download its weights on first use.

```sh
python examples/yolo_video.py --source 0
python examples/yolo_video.py --source video.mp4 --model market1501_no_transformer
python examples/extract_pretrained.py person.jpg --model cuhk03
```

```python
from sstreid_research.pretrained import load_pretrained
from sstreid_research.models import embed_image
model, device = load_pretrained('market1501')
feature = embed_image(model, 'person.jpg', device=device)
print(feature.shape)  # (1280,)
```

Models resolve relative to the editable repository checkout; alternatively pass `model_dir` explicitly. This is not a bundled PyPI model distribution. The video example extracts descriptors for detected people in memory, does not identify names or maintain identities, and does not save frames or descriptors. Press Q or Esc to quit. `--verify` requires five frames with valid normalized descriptors; it is not a retrieval benchmark.
