"""Extract 1280-D person appearance descriptors from webcam or video using YOLO."""
import argparse
import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO
from sstreid_research.pretrained import load_pretrained
from sstreid_research.models import preprocessing


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', default='0')
    p.add_argument('--model', default='market1501', choices=['market1501','market1501_no_transformer','cuhk03','cuhk03_no_transformer'])
    p.add_argument('--yolo-weights', default='yolo11n.pt')
    p.add_argument('--device', default='auto', choices=['auto','cpu','cuda:0'])
    p.add_argument('--verify', action='store_true', help='Require at least five frames with valid descriptors')
    p.add_argument('--max-frames', type=int, default=0)
    args = p.parse_args()
    model, device = load_pretrained(args.model, args.device)
    detector = YOLO(args.yolo_weights)
    transform = preprocessing()
    cap = cv2.VideoCapture(int(args.source) if args.source.isdecimal() else args.source)
    frames = valid_frames = total = 0
    try:
        if not cap.isOpened():
            raise RuntimeError('Cannot open camera/video')
        while True:
            ok, frame = cap.read()
            if not ok: break
            frames += 1
            h, w = frame.shape[:2]
            result = detector.predict(frame, classes=[0], conf=0.30, device=0 if device.startswith('cuda') else 'cpu', verbose=False)[0]
            crops, boxes = [], []
            for x1,y1,x2,y2 in result.boxes.xyxy.cpu().numpy().astype(int) if result.boxes is not None else []:
                x1,x2 = max(0,x1),min(w,x2)
                y1,y2 = max(0,y1),min(h,y2)
                if x2-x1 < 20 or y2-y1 < 40: continue
                crops.append(transform(Image.fromarray(cv2.cvtColor(frame[y1:y2,x1:x2],cv2.COLOR_BGR2RGB))))
                boxes.append((x1,y1,x2,y2))
            if crops:
                with torch.inference_mode():
                    features = torch.cat([model(torch.stack(crops[i:i+16]).to(device))['descriptor'].float().cpu() for i in range(0,len(crops),16)]).numpy()
                if features.shape != (len(boxes),1280) or not np.isfinite(features).all() or not np.allclose(np.linalg.norm(features,axis=1),1,atol=1e-3):
                    raise RuntimeError('Invalid descriptors')
                valid_frames += 1
                total += len(features)
                # features[i] is the appearance vector corresponding to boxes[i].
                # No persistent identity matching or feature storage is performed.
                if valid_frames == 1:
                    print('First descriptor shape:', features[0].shape, 'first 8 values:', features[0,:8])
                for (x1,y1,x2,y2), vector in zip(boxes,features):
                    cv2.rectangle(frame,(x1,y1),(x2,y2),(0,220,0),2)
                    cv2.putText(frame,f'Person | {len(vector)}-D',(x1,max(18,y1-6)),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,220,0),2)
            cv2.putText(frame,f'Frames: {frames} | descriptors: {total}',(10,25),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,220,255),2)
            cv2.imshow('SST-ReID feature extraction (Q to quit)',frame)
            if cv2.waitKey(1)&255 in (ord('q'),27): break
            if args.max_frames and frames >= args.max_frames: break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    print(f'Frames={frames}, valid_frames={valid_frames}, descriptors={total}')
    if args.verify and valid_frames < 5:
        raise SystemExit('FAIL: need at least five frames with valid person descriptors')
    if args.verify: print('PASS: real YOLO/SST-ReID descriptor test')

if __name__ == '__main__': main()
