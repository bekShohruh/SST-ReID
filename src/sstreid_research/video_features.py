"""Small reusable YOLO + SST-ReID feature extraction helper."""
import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO
from .pretrained import load_pretrained
from .models import preprocessing

class VideoFeatures:
    def __init__(self, model='market1501', device='auto', weights='yolo11n.pt'):
        self.model, self.device = load_pretrained(model, device)
        self.detector = YOLO(weights)
        self.transform = preprocessing()

    def detect(self, frame, confidence=.30):
        h,w = frame.shape[:2]
        result = self.detector.predict(frame, classes=[0], conf=confidence,
            device=self.device if self.device != 'cuda:0' else 0, verbose=False)[0]
        boxes=[]
        for row in result.boxes.data.cpu().numpy() if result.boxes is not None else []:
            x1,y1,x2,y2 = map(int,row[:4]); x1,x2=max(0,x1),min(w,x2); y1,y2=max(0,y1),min(h,y2)
            if x2-x1>=20 and y2-y1>=40: boxes.append((x1,y1,x2,y2,float(row[-2])))
        return boxes

    def embed(self, frame, boxes, model=None, device=None):
        model = self.model if model is None else model
        device = self.device if device is None else device
        crops=[self.transform(Image.fromarray(cv2.cvtColor(frame[y1:y2,x1:x2],cv2.COLOR_BGR2RGB))) for x1,y1,x2,y2,_ in boxes]
        if not crops: return np.empty((0,1280),np.float32)
        with torch.inference_mode():
            f=torch.cat([model(torch.stack(crops[i:i+16]).to(device))['descriptor'].float().cpu() for i in range(0,len(crops),16)]).numpy()
        if f.shape!=(len(boxes),1280) or not np.isfinite(f).all() or not np.allclose(np.linalg.norm(f,axis=1),1,atol=.001):
            raise RuntimeError('Invalid SST-ReID descriptor')
        return f

    def extract(self, frame, confidence=.30):
        boxes=self.detect(frame,confidence)
        return boxes,self.embed(frame,boxes)
