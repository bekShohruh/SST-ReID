#!/usr/bin/env python3
"""Strictly rebuild canonical SST-ReID architecture and restore a trusted checkpoint.

Requires torch and torchvision installed. No network downloads. Defaults to weights_only=True.
"""
import argparse,hashlib,sys
from pathlib import Path

def sha256(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--checkpoint',type=Path,required=True)
 p.add_argument('--model',default='sst_full',choices=['sst_full','no_transformer','eff_avg','eff_gem'])
 p.add_argument('--test',action='store_true',help='forward random dummy image, no dataset required')
 p.add_argument('--trusted-unsafe-load',action='store_true',help='ONLY for a checkpoint you produced yourself; enables unsafe pickle loading')
 p.add_argument('--expect-sha256',help='Optional expected file hash from CHECKPOINT_INDEX.csv')
 a=p.parse_args()
 ck=a.checkpoint.expanduser().resolve()
 if not ck.is_file():raise SystemExit('Checkpoint not found: '+str(ck))
 digest=sha256(ck)
 print('Checkpoint:',ck,'\nSHA256:',digest,flush=True)
 if a.expect_sha256 and digest.lower()!=a.expect_sha256.lower():
  raise SystemExit('CHECKPOINT HASH MISMATCH. Do not load it.')
 try:
  import torch
  from torchvision import models
 except ImportError as ex:raise SystemExit('Install PyTorch and TorchVision in the original reid_env: '+str(ex))
 scriptdir=Path(__file__).resolve().parent
 src=None
 for base in (scriptdir, scriptdir.parent, scriptdir.parent.parent):
  for folder in ('.','canonical_source','reference_architecture','02_METHOD_AND_ARCHITECTURE','02_Latest_H13_Model_Architecture'):
   candidate=base/folder
   if (candidate/'head_zoo.py').is_file():src=candidate;break
  if src is not None:break
 if src is None:raise SystemExit('Model architecture source folder not found')
 sys.path.insert(0,str(src))
 import head_zoo
 # Avoid network dependencies: the trained checkpoint contains pretrained/fine-tuned backbone.
 head_zoo.effb0=lambda:models.efficientnet_b0(weights=None).features
 from reviewer_models import build_reviewer_model
 try:
  obj=torch.load(ck,map_location='cpu',weights_only=not a.trusted_unsafe_load)
 except Exception as exc:
  raise SystemExit('Safe checkpoint loading failed: '+str(exc)+'\nNever use --trusted-unsafe-load for a checkpoint from an untrusted source.')
 if not isinstance(obj,dict):raise SystemExit('Unexpected checkpoint type, expected dict')
 state=obj.get('model',obj.get('state_dict',None))
 if not isinstance(state,dict):
  if 'classifier.weight' in obj:state=obj
  else:raise SystemExit('No model/state_dict key in checkpoint')
 if all(isinstance(k,str) and k.startswith('module.') for k in state):
  state={k.removeprefix('module.'):v for k,v in state.items()}
 if all(isinstance(k,str) and k.startswith('_orig_mod.') for k in state):
  state={k.removeprefix('_orig_mod.'):v for k,v in state.items()}
 if 'classifier.weight' not in state:raise SystemExit('Cannot infer training identity classifier dimension')
 ncls=state['classifier.weight'].shape[0]
 model=build_reviewer_model(a.model,int(ncls))
 model.load_state_dict(state,strict=True)
 print('Strict load PASS: model=',a.model,'trained class count=',ncls)
 for k in ('epoch','seed','model_name'):
  if k in obj:print(k,':',obj[k])
 model.eval()
 if a.test:
  with torch.no_grad():
   z=model(torch.zeros(1,3,256,128))['descriptor']
  print('Forward PASS. Embedding shape:',tuple(z.shape),'L2 norm:',z.norm(dim=1).tolist())
 print('For real Re-ID use the archived original dataset protocol and cosine similarity. Random test input is NOT a retrieval result.')

if __name__=='__main__':main()
