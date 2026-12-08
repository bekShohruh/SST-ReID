"""Optional independent official Market-pretrained OSNet checkpoint reproduction.
Put trusted model-zoo files into external_checkpoints; refuses partial/random loads.
These are SOURCE-MODEL trained weights and NOT matched-recipe controls.
"""
import argparse,csv,json,sys
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import osnet_official_adapter as official
from market_reviewer_train import find_market_root,parse_market_folder,MarketDataset,make_transforms,evaluate_market
from experiment_helpers import digest,savejson

def extract(model,loader,device):
 feats=[];pids=[];cams=[]
 model.eval()
 with torch.inference_mode():
  for x,pid,cam,_ in loader:
   y=model(x.to(device))
   if isinstance(y,(tuple,list)):y=y[-1]
   if isinstance(y,dict):y=y['descriptor']
   feats.append(y.float().cpu())
   pids.extend(pid.tolist());cams.extend(cam.tolist())
 return torch.cat(feats),pids,cams

def eval_euclidean(qf,qpid,qcam,gf,gpid,gcam):
 import numpy as np
 qf=qf.float();gf=gf.float()
 distmat=(qf.square().sum(1,keepdim=True)+gf.square().sum(1).unsqueeze(0)-2*(qf@gf.T)).clamp_min(0).numpy()
 gp=np.asarray(gpid);gc=np.asarray(gcam)
 per_ap=[];per_rank=[]
 for i in range(len(qpid)):
  order=np.argsort(distmat[i],kind='stable')
  matches=(gp[order]==qpid[i]);keep=~(matches & (gc[order]==qcam[i]));matches=matches[keep]
  if matches.sum()==0:continue
  ranks=np.flatnonzero(matches)
  per_rank.append(ranks[0]+1)
  per_ap.append(np.sum(np.cumsum(matches)[matches]/(ranks+1))/len(ranks))
 if not per_rank:raise RuntimeError('No positive cross-camera queries')
 return {'rank1':100*np.mean(np.asarray(per_rank)<=1),'rank5':100*np.mean(np.asarray(per_rank)<=5),
         'rank10':100*np.mean(np.asarray(per_rank)<=10),'mAP':100*np.mean(per_ap),'valid_queries':len(per_rank)}

def main():
 p=argparse.ArgumentParser();p.add_argument('--data-root');p.add_argument('--checkpoint-dir',default='external_checkpoints');p.add_argument('--out-root',default='remaining_results/osnet_reference');p.add_argument('--batch',type=int,default=64);p.add_argument('--workers',type=int,default=2);a=p.parse_args()
 root=find_market_root(a.data_root);out=Path(a.out_root);out.mkdir(parents=True,exist_ok=True)
 paths=[(m,Path(a.checkpoint_dir)/(m+'_market.pth')) for m in ('osnet_x0_25','osnet_x0_5')]
 have=[(m,f) for m,f in paths if f.is_file()]
 if not have:
  print('NO OFFICIAL Market-trained OSNet checkpoints supplied. Skipping safely.\nExpected external_checkpoints/osnet_x0_25_market.pth and osnet_x0_5_market.pth\nObtain weights only from the author model-zoo documentation: https://github.com/KaiyangZhou/deep-person-reid/blob/master/docs/MODEL_ZOO.md\nDo NOT substitute ImageNet-only files, self-trained files, or unrelated model architectures.')
  savejson(out/'STATUS.json',{'status':'not_run','reason':'author pretrained Market model zoo weights not provided'})
  return
 device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 _,tf=make_transforms()
 q=parse_market_folder(root/'query');g=parse_market_folder(root/'bounding_box_test')
 if len(q)!=3368 or len(g)!=15913:raise RuntimeError(f'Official Market count mismatch query={len(q)} gallery={len(g)}')
 ql=DataLoader(MarketDataset(q,tf),batch_size=a.batch,num_workers=a.workers,pin_memory=device.type=='cuda')
 gl=DataLoader(MarketDataset(g,tf),batch_size=a.batch,num_workers=a.workers,pin_memory=device.type=='cuda')
 rows=[]
 for model_name,ckpt_file in have:
  model=getattr(official.upstream(),model_name)(num_classes=751,pretrained=False,loss='triplet')
  obj=torch.load(ckpt_file,map_location='cpu',weights_only=True)
  if not isinstance(obj,dict):raise RuntimeError('Invalid checkpoint contents')
  for key in ('state_dict','model','model_state_dict'):
   if key in obj and isinstance(obj[key],dict):obj=obj[key];break
  state=model.state_dict();matched={}
  for name,tensor in obj.items():
   k=name.removeprefix('module.').removeprefix('model.').removeprefix('backbone.')
   if k in state and k.startswith('classifier.'):continue
   if k in state and hasattr(tensor,'shape') and tensor.shape==state[k].shape:matched[k]=tensor
  eligible=[k for k in state if not k.startswith('classifier.')]
  coverage=len(matched)/len(eligible)
  if coverage<.95:raise RuntimeError(f'{model_name}: Only {coverage:.2%} layer-key coverage; refusing partial model-zoo load. Check correct file and source version.')
  state.update(matched);model.load_state_dict(state,strict=True);model.to(device).eval()
  qf,qpid,qcam=extract(model,ql,device);gf,gpid,gcam=extract(model,gl,device)
  import numpy as np
  result=eval_euclidean(qf,qpid,qcam,gf,gpid,gcam)
  rows.append({'model':model_name,**result,'checkpoint_sha256':digest(ckpt_file),'source':'user-supplied official Market-trained checkpoint; training recipe differs from controlled local runs','distance':'Euclidean on raw descriptors, as in Torchreid same-domain model zoo','matched_layer_coverage':coverage})
  print(model_name,result,flush=True)
 if rows:
  with (out/'osnet_reference_eval.csv').open('w',newline='',encoding='utf-8') as f:
   writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
  savejson(out/'osnet_reference_eval.json',rows)
if __name__=='__main__':main()
