# SST-ReID in a webcam or recorded video

This is an **optional, minimal same-camera demonstration**, not a new paper experiment. It combines (1) a separate person detector, (2) SST-ReID **appearance descriptors** computed from full-body crops, and (3) a simple appearance/overlap matcher that displays **temporary session IDs**. It is not proof of real-world identification accuracy, not a replacement for a dedicated multi-object tracker, and not the Market-1501 query/gallery protocol.

## Architecture

`webcam / MP4 → person bounding boxes → BGR→RGB full-body crops → SST-ReID normalization (256×128) → 1280-D descriptor → cosine + IoU greedy matching → temporary on-screen session IDs`

The default matcher threshold of 0.70 is **illustrative and uncalibrated**; it is not a Re-ID accuracy metric. Occlusion, closely dressed pedestrians, camera movement and weak detections can all cause identity switches. This standalone example does not demonstrate cross-camera transfer or measured MOT performance.

## Install

From a clone of `https://github.com/bekShohruh/SST-ReID`:

```bat
python -m pip install -e ".[models,video]"
python -m sstreid_research.video_demo --self-test
```

Install the CPU/CUDA version of PyTorch appropriate for your machine first. The `video` extra installs `opencv-python`; the `models` extra installs the core model dependencies. This project **does not** distribute pretrained SST-ReID checkpoints, surveillance datasets, or detector models.

## Webcam — no downloaded detector weights

```bat
python -m sstreid_research.video_demo --source 0 --checkpoint "C:\path\to\reported_epoch.pt" --model sst_full --detector hog --device auto
```

For a second webcam, use `--source 1`. Press **Q** or **Esc** to exit. The built-in OpenCV HOG detector may miss small, partially occluded, nonupright, or crowded people and is relatively slow. For a more practical detection front end, use the optional YOLO mode below.

## Recorded video

```bat
python -m sstreid_research.video_demo --source "C:\videos\people.mp4" --checkpoint "C:\path\to\reported_epoch.pt" --model sst_full --detector hog --output "local_results\annotated.mp4"
```

A video is **not** saved unless `--output` is specified. The example does not store embeddings to disk. For servers without a display, add `--no-display --max-frames 300`.

## Optional YOLO person detector (separate license)

Install and obtain your own detector weights separately:

```bat
python -m pip install ultralytics
python -m sstreid_research.video_demo --source 0 --checkpoint "C:\path\to\reported_epoch.pt" --detector yolo --yolo-weights "C:\models\person_detector.pt"
```

The Ultralytics package and its pretrained models have their **own license and usage terms**, including AGPL/enterprise licensing considerations. SST-ReID's MIT license does not override those terms. The sample does not bundle YOLO, its weights, or any third-party model. The YOLO backend only selects class 0 (person) from models trained on COCO-compatible classes.

## Live integration check

Use the YOLO command above with `--verify-live`. It returns a nonzero exit code unless at least five frames contain finite, unit-normalized 1280-D descriptors. This verifies integration, not retrieval accuracy. No frames or embeddings are saved by default.

## Ethical and evaluation limitations

- Use a camera/video that you have permission to process; follow local privacy and data-protection rules.
- `Session ID 1` is an anonymous short-lived label, **not a known person's identity** and not validated across videos or cameras.
- A numerical cosine threshold is useful for interactive association but **must not be reported as Rank-1 or mAP**, or generalized from an unlabelled webcam clip.
- FPS displayed here includes camera capture/detection/ReID/drawing and depends on hardware, video, detector and frame content; it is **not** comparable to the paper's model-only benchmarking.
- Dataset-trained checkpoints may have additional restrictions; confirm their usage rights, particularly for nonresearch deployments.
