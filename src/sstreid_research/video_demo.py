"""Optional same-camera webcam/video demonstration using the SST-ReID descriptor.

This is *not* a benchmark, an identity-recognition service, or an official
multi-object tracker. Displayed track IDs are temporary session identifiers.
No recording, face recognition, or persistent identity store is enabled.

Run `python -m sstreid_research.video_demo --help` for usage.
"""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Sequence

import numpy as np


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = float(np.linalg.norm(x))
    return x / n if n > 1.0e-12 else np.zeros_like(x)


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return inter / max(1, area_a + area_b - inter)


@dataclass
class _Track:
    track_id: int
    bbox: tuple[int, int, int, int]
    embedding: np.ndarray
    last_seen: int
    observations: int = 1


class SessionAppearanceMatcher:
    """Greedy appearance+IoU association; not an evaluated MOT algorithm.

    A cosine threshold is used only to demonstrate online matching. It is NOT
    the Market-1501 query-to-gallery protocol and is not a published accuracy.
    Adjust its value using properly held-out data for the deployment camera.
    """

    def __init__(self, *, cosine_threshold: float = 0.70, max_missing_frames: int = 35,
                 appearance_weight: float = 0.85, momentum: float = 0.75):
        if not -1.0 <= cosine_threshold <= 1.0:
            raise ValueError("cosine_threshold must be between -1 and 1")
        if max_missing_frames < 0:
            raise ValueError("max_missing_frames cannot be negative")
        if not 0 <= appearance_weight <= 1 or not 0 <= momentum < 1:
            raise ValueError("invalid appearance_weight/momentum")
        self.cosine_threshold = cosine_threshold
        self.max_missing_frames = max_missing_frames
        self.appearance_weight = appearance_weight
        self.momentum = momentum
        self.tracks: dict[int, _Track] = {}
        self.next_id = 1

    def update(self, boxes: Sequence[tuple[int, int, int, int]],
               embeddings: np.ndarray, frame_index: int) -> list[int]:
        """Return temporary IDs in the same order as the detector's boxes."""
        emb = np.asarray(embeddings, dtype=np.float32)
        if emb.ndim != 2 or emb.shape[0] != len(boxes):
            raise ValueError("embeddings must have shape [num_boxes, embedding_dim]")
        if frame_index < 0:
            raise ValueError("frame_index cannot be negative")
        # Expire stale IDs; only keep appearances for a limited time in RAM.
        self.tracks = {k: t for k, t in self.tracks.items()
                       if 0 <= frame_index - t.last_seen <= self.max_missing_frames}
        normalized = np.stack([_unit(row) for row in emb]) if len(emb) else emb
        candidates = []
        for tid, tr in self.tracks.items():
            for i, box in enumerate(boxes):
                sim = float(np.dot(tr.embedding, normalized[i]))
                if np.linalg.norm(normalized[i]) < 1.0e-10 or sim < self.cosine_threshold:
                    continue
                score = self.appearance_weight * sim + (1 - self.appearance_weight) * _iou(tr.bbox, box)
                candidates.append((score, tid, i))
        candidates.sort(reverse=True)
        assignments: list[int | None] = [None] * len(boxes)
        used_ids: set[int] = set()
        for _, tid, i in candidates:
            if assignments[i] is not None or tid in used_ids:
                continue
            assignments[i] = tid
            used_ids.add(tid)
            tr = self.tracks[tid]
            tr.embedding = _unit(self.momentum * tr.embedding + (1 - self.momentum) * normalized[i])
            tr.bbox = tuple(map(int, boxes[i]))
            tr.last_seen = frame_index
            tr.observations += 1
        for i, box in enumerate(boxes):
            if assignments[i] is not None:
                continue
            tid = self.next_id
            self.next_id += 1
            self.tracks[tid] = _Track(tid, tuple(map(int, box)), normalized[i].copy(), frame_index)
            assignments[i] = tid
        return [int(v) for v in assignments]


def _nms(boxes: list[tuple[int, int, int, int]], scores: list[float],
         threshold: float = 0.4) -> list[int]:
    order = sorted(range(len(boxes)), key=lambda i: scores[i], reverse=True)
    keep: list[int] = []
    while order:
        first = order.pop(0)
        keep.append(first)
        order = [j for j in order if _iou(boxes[first], boxes[j]) < threshold]
    return keep


class _HogDetector:
    """OpenCV built-in HOG/SVM: no downloaded model, limited detection quality."""

    def __init__(self, min_score: float, max_width: int):
        import cv2
        self.cv2 = cv2
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self.min_score = min_score
        self.max_width = max_width

    def detect(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        h, w = frame.shape[:2]
        ratio = min(1.0, self.max_width / max(1, w))
        img = self.cv2.resize(frame, (round(w * ratio), round(h * ratio))) if ratio < 1 else frame
        rects, weights = self.hog.detectMultiScale(img, winStride=(8, 8), padding=(8, 8), scale=1.05)
        boxes: list[tuple[int, int, int, int]] = []
        confs: list[float] = []
        for (x, y, bw, bh), raw_score in zip(rects, weights):
            score = float(raw_score)
            if score < self.min_score:
                continue
            box = (int(x / ratio), int(y / ratio), int((x + bw) / ratio), int((y + bh) / ratio))
            boxes.append(box)
            confs.append(score)
        return [boxes[i] for i in _nms(boxes, confs)]


class _YoloDetector:
    """Optional Ultralytics detector; its separate license and model terms apply."""

    def __init__(self, weights: str, confidence: float, device: str):
        if not weights:
            raise ValueError("--yolo-weights is required for --detector yolo")
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise RuntimeError("Install the optional detector: python -m pip install ultralytics") from e
        self.net = YOLO(weights)
        self.confidence = confidence
        self.device = device.split(":", 1)[1] if device.startswith("cuda:") else ("0" if device == "cuda" else "cpu")
        if str(self.net.names.get(0, "") if isinstance(self.net.names, dict) else self.net.names[0]).lower() != "person":
            raise ValueError("YOLO weights must have person as class 0")

    def detect(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        r = self.net.predict(frame, classes=[0], conf=self.confidence,
                             device=self.device, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return []
        boxes = r.boxes.xyxy.int().cpu().numpy()
        return [tuple(map(int, row)) for row in boxes]


def _extract_embeddings(model, frame: np.ndarray, boxes: Sequence[tuple[int, int, int, int]],
                        device: str, batch_size: int = 16) -> tuple[list[tuple[int, int, int, int]], np.ndarray]:
    import cv2
    import torch
    from PIL import Image
    from sstreid_research.models import preprocessing
    h, w = frame.shape[:2]
    transform = preprocessing()
    valid_boxes: list[tuple[int, int, int, int]] = []
    crops = []
    for x1, y1, x2, y2 in boxes:
        x1 = max(0, min(w, int(x1))); x2 = max(0, min(w, int(x2)))
        y1 = max(0, min(h, int(y1))); y2 = max(0, min(h, int(y2)))
        if x2 - x1 < 20 or y2 - y1 < 40:
            continue
        rgb = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
        crops.append(transform(Image.fromarray(rgb)))
        valid_boxes.append((x1, y1, x2, y2))
    if not crops:
        return [], np.zeros((0, 1280), dtype=np.float32)
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(crops), batch_size):
            x = torch.stack(crops[start:start + batch_size]).to(device)
            output = model(x)["descriptor"]
            vectors.append(output.detach().float().cpu().numpy())
    return valid_boxes, np.concatenate(vectors, axis=0)


def _source(value: str) -> int | str:
    # Numeric input selects a webcam, while any other string denotes a video file.
    return int(value) if value.isdecimal() else value


def _arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--source", default="0", help="Webcam index (0,1,...) or input video filename")
    p.add_argument("--checkpoint", help="Locally trusted SST-ReID checkpoint .pt")
    p.add_argument("--model", choices=["sst_full", "no_transformer", "eff_avg", "eff_gem"], default="sst_full")
    p.add_argument("--device", default="auto", help="auto, cpu, or cuda:0")
    p.add_argument("--expected-sha256", help="Optional checkpoint hash to verify before loading")
    p.add_argument("--detector", choices=["hog", "yolo"], default="hog")
    p.add_argument("--yolo-weights", help="Local YOLO person detector weights (optional backend)")
    p.add_argument("--min-confidence", type=float, default=0.30, help="YOLO confidence or HOG score")
    p.add_argument("--max-detector-width", type=int, default=800, help="Resize width for HOG detection")
    p.add_argument("--cosine-threshold", type=float, default=0.70, help="Uncalibrated demo threshold; not a benchmark metric")
    p.add_argument("--max-missing-frames", type=int, default=35, help="Forget short-lived IDs after this many frames")
    p.add_argument("--max-frames", type=int, default=0, help="0 means entire video/until user quits")
    p.add_argument("--output", help="Optional annotated output MP4; none is saved by default")
    p.add_argument("--no-display", action="store_true", help="Process without a graphical window")
    p.add_argument("--verify-live", action="store_true", help="Require at least 5 frames with valid person descriptors")
    p.add_argument("--self-test", action="store_true", help="Test matching logic without model, camera or detector")
    return p.parse_args(argv)


def self_test():
    m = SessionAppearanceMatcher(cosine_threshold=0.7, max_missing_frames=2)
    b = [(10, 10, 50, 120), (200, 10, 240, 120)]
    v = np.array([[1., 0.], [0., 1.]], np.float32)
    assert m.update(b, v, 0) == [1, 2]
    assert m.update([b[1], b[0]], v[[1, 0]], 1) == [2, 1]
    assert m.update([], np.zeros((0, 2), np.float32), 2) == []
    assert m.update([b[0]], v[[0]], 4) == [3]
    print("PASS: temporary ID association, swapped detection order, missing frames, expiry")


def main(argv=None) -> int:
    args = _arguments(argv)
    if args.self_test:
        self_test()
        return 0
    if not args.checkpoint:
        raise SystemExit("ERROR: --checkpoint is required; trained weights are not distributed with the repository")
    try:
        import cv2
        import torch
    except ImportError as exc:
        raise SystemExit("Install required demo extras: opencv-python, torch, torchvision, Pillow") from exc
    from sstreid_research.models import load_checkpoint
    if args.device == "auto":
        args.device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print("Loading SST-ReID checkpoint (no training)...")
    model, metadata = load_checkpoint(args.checkpoint, model=args.model,
                                      device=args.device, expected_sha256=args.expected_sha256)
    print("Checkpoint SHA-256:", metadata["checkpoint_sha256"])
    detector = (_HogDetector(args.min_confidence, max(160, args.max_detector_width))
                if args.detector == "hog" else _YoloDetector(args.yolo_weights, args.min_confidence, args.device))
    cap = cv2.VideoCapture(_source(args.source), cv2.CAP_DSHOW) if args.source.isdecimal() and os.name == "nt" else cv2.VideoCapture(_source(args.source))
    if not cap.isOpened() and args.source.isdecimal() and os.name == "nt":
        cap.release()
        cap = cv2.VideoCapture(_source(args.source))
    if not cap.isOpened():
        cap.release()
        raise SystemExit(f"Could not open camera/video: {args.source}")
    matcher = SessionAppearanceMatcher(cosine_threshold=args.cosine_threshold,
                                        max_missing_frames=args.max_missing_frames)
    writer = None
    frame_idx = 0
    fps_ema = 0.0
    person_frames = 0
    descriptor_count = 0
    try:
        while True:
            start = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                break
            boxes = detector.detect(frame)
            boxes, features = _extract_embeddings(model, frame, boxes, args.device)
            if features.shape != (len(boxes), 1280) or not np.isfinite(features).all():
                raise RuntimeError("Invalid descriptor shape or nonfinite values")
            if len(features):
                if not np.allclose(np.linalg.norm(features, axis=1), 1.0, atol=1e-3):
                    raise RuntimeError("Descriptors are not L2-normalized")
                person_frames += 1
                descriptor_count += len(features)
            ids = matcher.update(boxes, features, frame_idx)
            for (x1, y1, x2, y2), tid in zip(boxes, ids):
                cv2.rectangle(frame, (x1, y1), (x2, y2), (60, 220, 60), 2)
                cv2.putText(frame, f"Session ID {tid}", (x1, max(18, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 220, 60), 2)
            elapsed = time.perf_counter() - start
            inst_fps = 1 / max(1e-9, elapsed)
            fps_ema = inst_fps if frame_idx == 0 else 0.9 * fps_ema + 0.1 * inst_fps
            cv2.putText(frame, f"Demonstration only | frame {frame_idx + 1} | {fps_ema:.1f} FPS",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 2)
            if args.output:
                if writer is None:
                    output = Path(args.output).expanduser()
                    output.parent.mkdir(parents=True, exist_ok=True)
                    h, w = frame.shape[:2]
                    src_fps = cap.get(cv2.CAP_PROP_FPS)
                    if not np.isfinite(src_fps) or src_fps < 1 or src_fps > 240:
                        src_fps = 25.0
                    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), float(src_fps), (w, h))
                    if not writer.isOpened():
                        raise RuntimeError(f"Could not create output video: {output}")
                writer.write(frame)
            frame_idx += 1
            if not args.no_display:
                cv2.imshow("SST-ReID webcam/video demo (Q to quit)", frame)
                if (cv2.waitKey(1) & 0xFF) in (ord('q'), 27):
                    break
            if args.max_frames > 0 and frame_idx >= args.max_frames:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()
    print(f"Processed {frame_idx} frames. Unique temporary IDs created: {matcher.next_id - 1}.")
    print(f"Frames with valid person descriptors: {person_frames}; descriptors: {descriptor_count}")
    if args.verify_live:
        if args.detector != "yolo" or person_frames < 5:
            print("FAIL: verification requires YOLO and at least five frames with valid pedestrian descriptors.")
            return 2
        print("PASS: real YOLO/SST-ReID integration (shape, finiteness, L2 norm).")
    print("Session IDs are not ground-truth identities. No benchmark accuracy was measured.")
    if args.output:
        print(f"Annotated video saved at: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
