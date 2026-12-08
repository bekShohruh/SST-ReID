"""Standardized FP32 batch=1 GPU timing for 5 reviewer models.
No accuracy claims; randomly constructed ImageNet initialized models are timed.
The five models are timed in the SAME process, warmup, dtype, and device.
"""
import argparse,csv,json,sys,hashlib,time
from pathlib import Path
import numpy as np
import torch
from reviewer_models import build_reviewer_model

NAMES=['eff_avg','sst_full','no_transformer','osnet_x0_25','osnet_x0_5']

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--out',default='unified_profile_results')
 p.add_argument('--warmup',type=int,default=100)
 p.add_argument('--iterations',type=int,default=300)
 p.add_argument('--trials',type=int,default=5)
 args=p.parse_args()
 if not torch.cuda.is_available(): raise RuntimeError('CUDA required for the GTX 1080 unified profile')
 out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
 device=torch.device('cuda');torch.backends.cudnn.benchmark=False
 torch.manual_seed(2026);torch.cuda.manual_seed_all(2026)
 x=torch.randn((1,3,256,128),device=device,dtype=torch.float32)
 records=[]
 for name in NAMES:
  print(f'[{name}] constructing model... ',flush=True)
  model=build_reviewer_model(name,751).eval().to(device).float()
  total=sum(p.numel() for p in model.parameters())
  retrieval=sum(p.numel() for n,p in model.named_parameters() if 'classifier' not in n)
  with torch.inference_mode():
   for _ in range(args.warmup): model(x)['descriptor']
   torch.cuda.synchronize()
   times=[]
   for trial in range(args.trials):
    torch.cuda.synchronize();start=time.perf_counter()
    for _ in range(args.iterations): model(x)['descriptor']
    torch.cuda.synchronize()
    times.append((time.perf_counter()-start)*1000/args.iterations)
  mean=float(np.mean(times));sd=float(np.std(times,ddof=1)) if len(times)>1 else 0.0
  flops=None;flops_note='THOP not installed; GFLOPs intentionally unavailable'
  try:
   from thop import profile
   class DesOnly(torch.nn.Module):
    def __init__(self,m):super().__init__();self.m=m
    def forward(self,v):return self.m(v)['descriptor']
   with torch.inference_mode():
    macs,_=profile(DesOnly(model),inputs=(x,),verbose=False)
   flops=2*macs/1e9
   flops_note='Approximate 2 * THOP counted MACs; unsupported ops may be omitted; not necessarily end-to-end FLOPs'
  except ImportError: pass
  except Exception as ex: flops_note='THOP unsuccessful: '+repr(ex)
  record=dict(model=name,gpu=torch.cuda.get_device_name(0),dtype='FP32',batch=1,input='3x256x128',
    params_training=total,params_retrieval=retrieval,
    latency_ms_mean=mean,latency_ms_sd=sd,fps=1000/mean,
    gflops_thop_2mac=flops,flops_note=flops_note,
    warmup=args.warmup,iterations_per_trial=args.iterations,trials=args.trials,
    weights='Architecture-level timing; pretrained backbone initialization, not necessarily a final trained benchmark checkpoint')
  records.append(record)
  (out/'unified_profile_partial.json').write_text(json.dumps(records,indent=2))
  print(json.dumps(record,indent=2),flush=True)
  del model
  torch.cuda.empty_cache()
 with (out/'unified_profile.csv').open('w',newline='',encoding='utf-8') as f:
  writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
 (out/'unified_profile.json').write_text(json.dumps(records,indent=2))
 print('FINISHED:',out/'unified_profile.csv')
if __name__=='__main__': main()
