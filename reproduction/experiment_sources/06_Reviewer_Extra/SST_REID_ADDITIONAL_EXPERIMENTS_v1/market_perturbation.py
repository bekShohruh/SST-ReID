"""Predeclared query-only stress test, fixed trained Market checkpoints/gallery.
NOT a test-set architecture-selection procedure. Same-camera positives excluded.
"""
from __future__ import annotations
import argparse,csv,json,math,os,hashlib,statistics
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader,Dataset
from torchvision import transforms
from PIL import Image, ImageDraw
from market_reviewer_train import find_market_root,parse_market_folder,evaluate_market
from experiment_helpers import locate_market_results,load_market_checkpoint,savejson,digest

CONDITIONS=('clean','shift_horizontal_05','shift_vertical_05','shift_horizontal_10','shift_vertical_10','occlude_middle_20','occlude_middle_35','occlude_bottom_25')
FILL=(124,116,104)
class PerturbQuery(Dataset):
 def __init__(self,records,condition):
  self.records=records;self.condition=condition
  self.norm=transforms.Compose([transforms.ToTensor(),transforms.Normalize((.485,.456,.406),(.229,.224,.225))])
 def __len__(self):return len(self.records)
 def __getitem__(self,i):
  p,pid,cam=self.records[i]
  with Image.open(p) as src:
   im=src.convert('RGB').resize((128,256),resample=Image.Resampling.BILINEAR)
  c=self.condition
  if c.startswith('shift_'):
   direction=c.split('_')[1]; fraction=int(c.split('_')[2])/100
   dx=round(128*fraction) if direction=='horizontal' else 0
   dy=round(256*fraction) if direction=='vertical' else 0
   # Shift content within a fixed-size crop, exposing mean-colored borders.
   im=im.transform((128,256),Image.Transform.AFFINE,(1,0,-dx,0,1,-dy),resample=Image.Resampling.BILINEAR,fillcolor=FILL)
  elif c.startswith('occlude_'):
   mode=c.split('_')[1];fraction=int(c.split('_')[2])/100
   h=max(1,round(256*fraction));y=round((256-h)/2) if mode=='middle' else 256-h
   ImageDraw.Draw(im).rectangle((0,y,127,min(255,y+h-1)),fill=FILL)
  return self.norm(im),int(pid),int(cam)

def load_local_emb(path):
 # NumPy arrays inside original researcher-created embedding checkpoints require
 # unrestricted loading on some PyTorch versions. Never use this for downloaded/untrusted files.
 blob=torch.load(path,map_location='cpu',weights_only=False)
 return blob['emb'].float(),np.asarray(blob['pid']),np.asarray(blob['cam'])

def write_csv(file, rows):
 if not rows:return
 with Path(file).open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
 p=argparse.ArgumentParser();p.add_argument('--data-root');p.add_argument('--market-results');p.add_argument('--out-root',default='remaining_results/market_perturbation');p.add_argument('--seeds',nargs='+',type=int,default=[2026,4203,8841]);p.add_argument('--models',nargs='+',default=['sst_full','no_transformer','eff_avg']);p.add_argument('--batch',type=int,default=64);p.add_argument('--workers',type=int,default=2);p.add_argument('--conditions',nargs='+',default=list(CONDITIONS));a=p.parse_args()
 root=find_market_root(a.data_root);mr=locate_market_results(a.market_results)
 out=Path(a.out_root);out.mkdir(parents=True,exist_ok=True)
 query=parse_market_folder(root/'query');assert len(query)==3368
 device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');rows=[]
 for name in a.models:
  for seed in a.seeds:
   model,info=load_market_checkpoint(name,seed,mr,device)
   gd=mr/name/f'seed_{seed}'/'gallery_embeddings.pt'
   if not gd.is_file():raise FileNotFoundError(f'Frozen gallery embeddings missing: {gd}')
   gf,gpid,gcam=load_local_emb(gd)
   assert len(gpid)==15913,'Expected 15,913 evaluable gallery images'
   for condition in a.conditions:
    fp=out/f'{name}_seed{seed}_{condition}.json'
    if fp.exists():
     r=json.loads(fp.read_text(encoding='utf-8'));rows.append(r);print('REUSE',fp,flush=True);continue
    loader=DataLoader(PerturbQuery(query,condition),batch_size=a.batch,num_workers=a.workers,shuffle=False,pin_memory=device.type=='cuda')
    feats=[];qp=[];qc=[]
    with torch.inference_mode():
     for x,pid,cam in loader:
      x=x.to(device,non_blocking=True)
      with torch.autocast(device_type=device.type,enabled=device.type=='cuda',dtype=torch.float16):
       z=model(x)['descriptor']
      feats.append(z.float().cpu());qp.extend(pid.tolist());qc.extend(cam.tolist())
    result=evaluate_market(torch.cat(feats),np.array(qp),np.array(qc),gf,gpid,gcam)
    row=dict(model=name,seed=seed,condition=condition,**result,query_count=len(qp),gallery_count=len(gpid),checkpoint_sha256=info['checkpoint_sha256'],gallery_embeddings_sha256=digest(gd),perturbation='query only; mean-colored padding or occlusion; gallery frozen; same-camera positive excluded')
    savejson(fp,row);rows.append(row)
    print(f'{name:16} seed={seed} condition={condition:24} R1={result["rank1"]:.3f} mAP={result["mAP"]:.3f}',flush=True)
   del model
   if device.type=='cuda':torch.cuda.empty_cache()
 rows=sorted(rows,key=lambda r:(r['model'],r['seed'],r['condition']))
 write_csv(out/'perturbation_per_seed.csv',rows)
 clean={(r['model'],r['seed']):r for r in rows if r['condition']=='clean'}
 dif=[]
 for r in rows:
  baseline=clean.get((r['model'],r['seed']))
  if baseline is None:continue
  d={'model':r['model'],'seed':r['seed'],'condition':r['condition']}
  for m in ('rank1','rank5','rank10','mAP'):d['delta_'+m]=r[m]-baseline[m]
  dif.append(d)
 write_csv(out/'perturbation_paired_deltas.csv',dif)
 summary=[]
 for model,condition in sorted({(r['model'],r['condition']) for r in rows}):
  items=[r for r in rows if r['model']==model and r['condition']==condition]
  x={'model':model,'condition':condition,'n_seeds':len(items)}
  for m in ('rank1','rank5','rank10','mAP'):
   vals=[r[m] for r in items];x[m+'_mean']=statistics.mean(vals);x[m+'_sd']=statistics.stdev(vals) if len(vals)>1 else None
   vals=[d['delta_'+m] for d in dif if d['model']==model and d['condition']==condition]
   x['delta_'+m+'_mean']=statistics.mean(vals) if vals else None
  summary.append(x)
 write_csv(out/'perturbation_summary.csv',summary)
 savejson(out/'protocol.json',{'protocol':'Market-1501 query-only synthetic perturbations; no training; fixed gallery','conditions':CONDITIONS,'gallery_source':'locally saved trained Market model gallery_embeddings.pt','market_root':str(root),'market_results':str(mr),'n_rows':len(rows),'prohibited_inference':'Do not claim natural occlusion or robust bounding-box detection proved by synthetic perturbations'})
 print('DONE',out.resolve())
if __name__=='__main__':main()
