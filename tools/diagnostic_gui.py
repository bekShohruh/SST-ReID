"""Controlled, consent-based local demo; no persistent appearance vectors or video recording."""
import argparse, csv, json, time
from pathlib import Path
from datetime import datetime
import cv2
import numpy as np
from sstreid_research.video_features import VideoFeatures
from sstreid_research.pretrained import load_pretrained

class Session:
    def __init__(self): self.reset()
    def reset(self): self.gallery={}; self.next_id=1; self.last={}
    def assign(self, features, threshold, frame):
        ids=list(self.gallery); scores=features @ np.stack([self.gallery[i] for i in ids]).T if ids else np.empty((len(features),0))
        assigned={}; used=set()
        for k in np.argsort(-scores.ravel(),kind='stable'):
            i,j=divmod(int(k),len(ids))
            if scores[i,j]<threshold: break
            if i not in assigned and j not in used: assigned[i]=j; used.add(j)
        out=[]
        for i,f in enumerate(features):
            best=float(scores[i].max()) if ids else None
            if i in assigned:
                ident=ids[assigned[i]]; score=float(scores[i,assigned[i]])
                gap=frame-self.last[ident]; event='return' if gap>1 else 'match'
                # Fixed enrollment template avoids self-reinforcing drift.
            else:
                ident=self.next_id; self.next_id+=1; self.gallery[ident]=f.copy(); score=None; event='new'; gap=None
            self.last[ident]=frame
            out.append((ident,event,score,best,gap))
        return out

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--source',default='0'); p.add_argument('--model',default='market1501'); p.add_argument('--compare',default=None); p.add_argument('--device',default='auto'); p.add_argument('--weights',default='yolo11n.pt'); p.add_argument('--report-dir',default=None); a=p.parse_args()
    extractor=VideoFeatures(a.model,a.device,a.weights)
    other=load_pretrained(a.compare,a.device) if a.compare else None
    sessions=[Session() for _ in range(1+bool(other))]; counts=[0]*len(sessions); valid_frames=0; frame_no=0; paused=False; reset_no=0; rows=[]; previous=None
    win='SST-ReID diagnostics'; cv2.namedWindow(win,cv2.WINDOW_NORMAL)
    cv2.createTrackbar('YOLO confidence %',win,30,100,lambda _:None)
    cv2.createTrackbar('Cosine threshold %',win,75,100,lambda _:None)
    cap=cv2.VideoCapture(int(a.source) if a.source.isdecimal() else a.source)
    try:
        if not cap.isOpened(): raise RuntimeError('Cannot open input')
        while True:
            key=cv2.waitKey(1 if not paused else 50)&255
            if key in (ord('q'),27): break
            if key==ord('p'): paused=not paused
            if key==ord('r'):
                for s in sessions:s.reset()
                reset_no+=1
            if paused: continue
            ok,frame=cap.read()
            if not ok: break
            frame_no+=1; conf=max(.01,cv2.getTrackbarPos('YOLO confidence %',win)/100); threshold=cv2.getTrackbarPos('Cosine threshold %',win)/100
            # Reset matching state whenever decision thresholds change.
            if previous is not None and previous!=(conf,threshold):
                for s in sessions:s.reset()
                reset_no+=1
            previous=(conf,threshold)
            t=time.perf_counter(); boxes=extractor.detect(frame,conf); det_ms=(time.perf_counter()-t)*1000
            outputs=[]; times=[]
            for model,device in [(extractor.model,extractor.device)]+([other] if other else []):
                t=time.perf_counter(); outputs.append(extractor.embed(frame,boxes,model,device)); times.append((time.perf_counter()-t)*1000)
            if boxes: valid_frames+=1
            for k,(s,features) in enumerate(zip(sessions,outputs)):
                decisions=s.assign(features,threshold,frame_no); counts[k]+=len(features)
                for i,((ident,event,score,best,gap),f) in enumerate(zip(decisions,features)):
                    rows.append([reset_no,frame_no,i,k,ident,event,score,best,gap,float(np.linalg.norm(f)),boxes[i][-1],conf,threshold,det_ms,times[k]])
                    x1,y1,x2,y2,_=boxes[i]; color=(0,220,0) if k==0 else (255,180,0)
                    if k==0:cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
                    label=f'{"A" if k==0 else "B"} ID {ident} {event} '+(f'{score:.2f}' if score is not None else '--')
                    cv2.putText(frame,label,(x1,max(18,y1-8+20*k)),cv2.FONT_HERSHEY_SIMPLEX,.5,color,2)
            cv2.putText(frame,f'Frame {frame_no} | people {len(boxes)} | descriptors {counts[0]} | P pause R reset Q quit',(8,24),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,255,255),2)
            cv2.imshow(win,frame)
    finally:
        cap.release(); cv2.destroyAllWindows()
    summary={'models':[a.model]+([a.compare] if a.compare else []),'frames':frame_no,'valid_frames':valid_frames,'descriptor_counts':counts,'resets':reset_no,'interpretation':'Predicted IDs and events only; not accuracy or ground truth. Timing includes preprocessing and CPU transfer, not controlled benchmark.'}
    print(json.dumps(summary,indent=2))
    if a.report_dir:
        dest=Path(a.report_dir)/datetime.now().strftime('run_%Y%m%d_%H%M%S_%f'); dest.mkdir(parents=True)
        (dest/'summary.json').write_text(json.dumps(summary,indent=2))
        with (dest/'diagnostics.csv').open('w',newline='') as f:
            w=csv.writer(f); w.writerow(['segment','frame','detection','model_index','predicted_id','event','assigned_similarity','best_similarity','frame_gap','l2_norm','detection_confidence','confidence_threshold','similarity_threshold','detector_ms','batch_embedding_ms']); w.writerows(rows)
        print('Private report:',dest)
    if valid_frames<5: raise SystemExit('FAIL: fewer than five frames with valid descriptors')

if __name__=='__main__': main()
