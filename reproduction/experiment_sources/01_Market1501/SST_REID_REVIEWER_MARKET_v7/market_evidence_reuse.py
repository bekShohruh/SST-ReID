"""SST-ReID Market-1501 reviewer evidence from FROZEN saved embeddings.
Does NOT retrain, retune, perform re-ranking or alter any checkpoint.
"""
from __future__ import annotations
import argparse,csv,json,hashlib,os,sys,pickle
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageOps,ImageDraw

def parse():
 a=argparse.ArgumentParser()
 a.add_argument('--results-root',default='results',help='v8 results folder with model/seed_x directories')
 a.add_argument('--output',default='reviewer_evidence')
 a.add_argument('--seed',type=int,default=2026)
 a.add_argument('--models',nargs='+',default=['sst_full','no_transformer','eff_avg','eff_gem'])
 a.add_argument('--topk',type=int,default=10)
 a.add_argument('--examples',type=int,default=12)
 a.add_argument('--quick',action='store_true',help='smoke: first 20 queries only; NOT paper metrics')
 return a.parse_args()

def load_embedding(path):
 # V8 embeddings contain locally saved NumPy arrays (pid and cam), which
 # PyTorch 2.6+ rejects in the restricted weights_only=True unpickler.
 # Only fall back for files created by your own trusted experiment scripts.
 try:
  o=torch.load(path,map_location='cpu',weights_only=True)
 except (pickle.UnpicklingError,TypeError,RuntimeError,ValueError) as exc:
  print(f'  NumPy-based saved embeddings detected; loading trusted local file: {path.name}',flush=True)
  # SECURITY: weights_only=False can execute pickled code. Never load downloaded,
  # shared or otherwise untrusted .pt files this way.
  o=torch.load(path,map_location='cpu',weights_only=False)
 for k in ('emb','pid','cam','paths'):
  if k not in o:raise ValueError(f'{path}: missing {k}')
 emb=torch.as_tensor(o['emb']).float().cpu().numpy()
 pid=np.asarray(o['pid'],dtype=np.int64)
 cam=np.asarray(o['cam'],dtype=np.int64)
 paths=[str(t) for t in o['paths']]
 if emb.ndim!=2 or len(pid)!=len(emb) or len(cam)!=len(emb) or len(paths)!=len(emb):raise ValueError(f'bad embedding shape: {path}')
 emb=emb/(np.linalg.norm(emb,axis=1,keepdims=True)+1.e-12)
 return emb,pid,cam,paths

def savecsv(path,rows,fields):
 with path.open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def resolve_image(original,root):
 p=Path(original)
 if p.is_file():return p
 # If results were moved to another machine, use MARKET1501_ROOT.
 base=os.environ.get('MARKET1501_ROOT','')
 if base:
  for folder in ('query','bounding_box_test','bounding_box_train'):
   q=Path(base)/folder/p.name
   if q.is_file():return q
 return None

def thumbnail(path,label,sz=(128,256)):
 tile=Image.new('RGB',(sz[0],sz[1]+27),'#eeeeee')
 if path:
  try:
   with Image.open(path) as im:
    im=ImageOps.fit(im.convert('RGB'),sz,method=Image.Resampling.BILINEAR)
    tile.paste(im,(0,27))
  except OSError:pass
 d=ImageDraw.Draw(tile);d.text((4,5),label,fill='#111111')
 return tile

def make_contact(path,qpath,qpid,paths,gpids,selected,root,topk):
 tw,th=132,290
 canvas=Image.new('RGB',(tw*(topk+1),th),'#fff')
 qs=thumbnail(resolve_image(qpath,root),f'QUERY ID {qpid}')
 canvas.paste(qs,(0,0))
 for j,idx in enumerate(selected[:topk]):
  correct=int(gpids[idx])==int(qpid)
  tile=thumbnail(resolve_image(paths[idx],root),f'{j+1}: '+('MATCH' if correct else 'OTHER'))
  draw=ImageDraw.Draw(tile)
  draw.rectangle((0,26,127,282),outline='#117733' if correct else '#bb2222',width=4)
  canvas.paste(tile,((j+1)*tw,0))
 canvas.save(path)

def main():
 args=parse();root=Path(args.results_root);out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
 all_summary=[];audit=[]
 for model in args.models:
  run=root/model/f'seed_{args.seed}'
  qp=run/'query_embeddings.pt';gp=run/'gallery_embeddings.pt';sp=run/'summary.json'
  if not (qp.is_file() and gp.is_file() and sp.is_file()):
   print(f'SKIP {model}: missing one of {qp}, {gp}, {sp}');continue
  print(f'PROCESS {model} seed {args.seed}',flush=True)
  qf,qpid,qcam,qpaths=load_embedding(qp)
  gf,gpid,gcam,gpaths=load_embedding(gp)
  assert len(gf)==15913 and len(qf)==3368, 'Unexpected Market query/gallery sizes: check official protocol'
  assert int((gpid==-1).sum())==0,'Junk -1 must be excluded'
  assert len(set(qpaths))==len(qpaths), 'Duplicate query paths'
  assert len(set(gpaths))==len(gpaths), 'Duplicate gallery paths'
  shared=set(qpaths)&set(gpaths)
  if shared:raise RuntimeError(f'QUERY/GALLERY EXACT PATH OVERLAP: {len(shared)}')
  summary=json.loads(sp.read_text(encoding='utf-8'))
  if summary.get('model')!=model or int(summary.get('seed',-1))!=args.seed:
   raise RuntimeError(f'Summary model/seed mismatch in {sp}')
  md=out/model;md.mkdir(exist_ok=True)
  maxrank=100;total=20 if args.quick else len(qf)
  cmcs=[];aps=[];records=[];orders={};excluded=[];n_no_match=0
  # CPU scoring in small batches prevents GPU memory pressure and avoids retraining.
  for i in range(total):
   sim=gf@qf[i]
   order=np.argsort(-sim,kind='stable')
   same=(gpid[order]==qpid[i])&(gcam[order]==qcam[i])
   excluded.append(int(same.sum()))
   order=order[~same]
   match=(gpid[order]==qpid[i])
   if not match.any():
    n_no_match+=1
    continue
   ranks=np.flatnonzero(match)+1
   ap=float(np.mean(np.arange(1,len(ranks)+1)/ranks))
   rr=int(ranks[0]);aps.append(ap)
   cmcs.append((np.arange(1,maxrank+1)>=rr).astype(float))
   records.append({'query_index':i,'query_pid':int(qpid[i]),'query_camera':int(qcam[i]),'first_match_rank':rr,'ap_pct':ap*100,'excluded_same_pid_cam':int(same.sum()),'query_path':qpaths[i]})
   # Predeclared sample indices (not performance-ranked).
   if i<args.examples:orders[i]=order[:args.topk]
  if not cmcs:raise RuntimeError(f'{model}: no valid queries')
  cmc=np.stack(cmcs).mean(axis=0)*100
  mAP=float(np.mean(aps)*100)
  metrics={'model':model,'seed':args.seed,'rank1':float(cmc[0]),'rank5':float(cmc[4]),'rank10':float(cmc[9]),'mAP':mAP,'valid_queries':len(cmcs),'invalid_queries':n_no_match,'mode':'QUICK NOT FOR PAPER' if args.quick else 'FULL OFFICIAL MARKET QUERY/GALLERY'}
  # Verify independently computed values against frozen v8 summary.
  if not args.quick:
   for k in ('rank1','rank5','rank10','mAP'):
    reported=summary.get(k)
    if reported is None or abs(float(reported)-metrics[k])>0.03:
     raise RuntimeError(f'{model} {k}: independently recomputed {metrics[k]:.6f} vs saved {reported}. Do not publish before fixing discrepancy.')
  rows=[{'rank':j+1,'cmc_pct':float(val)} for j,val in enumerate(cmc)]
  savecsv(md/'cmc.csv',rows,['rank','cmc_pct'])
  savecsv(md/'query_ranking_audit.csv',records,list(records[0]))
  (md/'metrics_verified.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
  # Matplotlib is needed for the paper-ready CMC image, CSV is always written.
  try:
   import matplotlib
   matplotlib.use('Agg')
   import matplotlib.pyplot as plt
   fig,ax=plt.subplots(figsize=(7,4.5))
   ax.plot(np.arange(1,maxrank+1),cmc,linewidth=2)
   ax.set(xlabel='Rank',ylabel='CMC (%)',title=f'{model}: Market-1501 (seed {args.seed})')
   ax.set_xlim(1,100);ax.set_ylim(min(85,cmc[0]-2),100)
   ax.grid(alpha=.25);fig.tight_layout();fig.savefig(md/'cmc.png',dpi=200);plt.close(fig)
  except ImportError:print('matplotlib not installed: wrote cmc.csv only')
  for qi,oi in orders.items():
   make_contact(md/f'topk_query_{qi:04d}.jpg',qpaths[qi],qpid[qi],gpaths,gpid,oi,root,args.topk)
  evidence={'model':model,'query':len(qf),'gallery':len(gf),'gallery_pid0':int((gpid==0).sum()),'gallery_pid_minus1':int((gpid==-1).sum()),'query_gallery_identical_paths':len(shared),'same_camera_excluded_total':int(sum(excluded)),'verified_against_saved_summary':not args.quick,'checkpoint_sha256':summary.get('checkpoint_sha256'),'reported_epoch':summary.get('reported_epoch')}
  (md/'protocol_audit.json').write_text(json.dumps(evidence,indent=2),encoding='utf-8')
  all_summary.append(metrics);audit.append(evidence)
  print(f'  R1={metrics["rank1"]:.4f} mAP={metrics["mAP"]:.4f} saved {md}',flush=True)
 if not all_summary:raise SystemExit('No completed embedding results were found. Use --results-root to point to your ORIGINAL v8 results folder. Do not retrain.')
 savecsv(out/'model_comparison.csv',all_summary,list(all_summary[0]))
 (out/'run_summary.json').write_text(json.dumps({'models':all_summary,'audits':audit},indent=2),encoding='utf-8')
 print('\nDONE. Please upload reviewer_evidence/run_summary.json and model_comparison.csv and selected Top-k JPG files.')

if __name__=='__main__':main()
