# Quick examples and local diagnostics

Install the package in editable mode (`python -m pip install -e ".[models]"`) and install optional `ultralytics opencv-python`. The pretrained registry and authorized weights must be present under `models/pretrained`. YOLO11n weights may download on first run; Ultralytics has separate licensing terms.

```sh
python examples/hello_world.py person.jpg
python examples/compare_images.py person1.jpg person2.jpg
python examples/webcam.py 0
python examples/webcam.py video.mp4
python tools/diagnostic_gui.py --source 0
python tools/diagnostic_gui.py --source video.mp4 --compare market1501_no_transformer
```

Use already cropped pedestrian images for the first two examples. The webcam example prints confidence, descriptor size and first four values. Q or Esc quits. The separate diagnostic GUI supports confidence and cosine-threshold sliders, P pause/resume, R reset, Q quit. Changing either slider resets the anonymous session gallery. Use controlled recordings or consenting participants only. Matching uses fixed first-observation descriptors and greedy one-to-one assignment; a return means a predicted ID was absent for at least one frame, not verified identity. No motion or IoU assistance. Threshold .75 is illustrative, not validated. Comparison uses identical detections and crops, with independent galleries. The optional `--report-dir` saves scalar diagnostics locally; no images or vectors are saved. Reports are not ground truth, retrieval accuracy, or controlled latency benchmarks. Use manual labels and held-out data for scientific evaluation. Do not publish participant logs. The session gallery is discarded on exit. Use short sessions; the gallery and diagnostic rows grow in memory.
