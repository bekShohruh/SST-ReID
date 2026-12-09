"""Minimal example: extract person features from camera or video."""
import sys
import cv2
from sstreid_research.video_features import VideoFeatures

extractor = VideoFeatures()
source = sys.argv[1] if len(sys.argv) > 1 else '0'
cap = cv2.VideoCapture(int(source) if source.isdecimal() else source)
if not cap.isOpened():
    raise RuntimeError('Cannot open input')
try:
    while True:
        ok, frame = cap.read()
        if not ok: break
        boxes, features = extractor.extract(frame)
        for (x1,y1,x2,y2,conf), feature in zip(boxes,features):
            print(f'confidence={conf:.2f}, shape={feature.shape}, first 4={feature[:4]}')
            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)
        cv2.imshow('SST-ReID | Q to quit',frame)
        if cv2.waitKey(1)&255 in (ord('q'),27): break
finally:
    cap.release()
    cv2.destroyAllWindows()
