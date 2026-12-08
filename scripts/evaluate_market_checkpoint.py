#!/usr/bin/env python3
"""Evaluate an actual, locally owned SST-ReID checkpoint on the official Market-1501 test split.
Never downloads checkpoints; never trains or alters weights. Excludes same PID+camera.
"""
import argparse,hashlib,json,sys
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',type=Path,required=True,help='Market-1501 root containing query/ and bounding_box_test/')
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--model',choices=('sst_full','no_transformer','eff_avg','eff_gem'),required=True)
    p.add_argument('--expected-sha256',default='',help='Optional trusted checkpoint hash')
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--out',type=Path,default=Path('local_results')/'market_evaluation.json')
    a=p.parse_args()
    if not a.checkpoint.is_file():p.error('Checkpoint not found')
    if not a.dataset.is_dir():p.error('Dataset not found')
    if a.expected_sha256:
        h=hashlib.sha256()
        with a.checkpoint.open('rb') as f:
            for c in iter(lambda:f.read(4<<20),b''):h.update(c)
        if h.hexdigest().lower()!=a.expected_sha256.lower():p.error('SHA-256 mismatch')
    base=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(base/'models'))
    sys.path.insert(0,str(base))
    import torch
    from torchvision import models
    from torch.utils.data import DataLoader
    import head_zoo
    import market_reviewer_train as m
    from reviewer_models import build_reviewer_model
    from evaluation.market_metrics import evaluate
    q=m.parse_market_folder(a.dataset/'query')
    g=m.parse_market_folder(a.dataset/'bounding_box_test')
    if len(q)!=3368 or len(g)!=15913:
        p.error(f'Unexpected Market split counts q={len(q)}, gallery excluding junk={len(g)}. Expected 3368,15913')
    # Prevent torchvision from downloading ImageNet weights at evaluation time.
    head_zoo.effb0=lambda:models.efficientnet_b0(weights=None).features
    obj=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    if not isinstance(obj,dict):p.error('Invalid checkpoint dictionary')
    state=obj.get('model',obj.get('state_dict',obj))
    if not isinstance(state,dict):p.error('Checkpoint has no state dict')
    if all(k.startswith('module.') for k in state):state={k[7:]:v for k,v in state.items()}
    if all(k.startswith('_orig_mod.') for k in state):state={k[10:]:v for k,v in state.items()}
    if 'classifier.weight' not in state:p.error('Missing classifier.weight')
    model=build_reviewer_model(a.model,int(state['classifier.weight'].shape[0]))
    model.load_state_dict(state,strict=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device).eval()
    _,tf=m.make_transforms()
    qq=DataLoader(m.MarketDataset(q,tf),batch_size=a.batch_size,num_workers=a.workers,shuffle=False)
    gg=DataLoader(m.MarketDataset(g,tf),batch_size=a.batch_size,num_workers=a.workers,shuffle=False)
    qe,qpid,qcam,qpaths=m.extract(model,qq,device)
    ge,gpid,gcam,gpaths=m.extract(model,gg,device)
    import numpy as np
    z=evaluate(qe.numpy(),qpid,qcam,ge.numpy(),gpid,gcam)
    z.update(model=a.model,checkpoint_name=a.checkpoint.name,seed=obj.get('seed'),
             protocol='Market-1501 single-query, same-PID-same-camera excluded, -1 junk excluded, PID0 negative',
             dataset_query_count=len(q),gallery_count=len(g))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(z,indent=2,default=str),encoding='utf-8')
    print(json.dumps(z,indent=2,default=str))
    print('Saved:',a.out)

if __name__=='__main__':main()
