from __future__ import annotations
import argparse
import json
from pathlib import Path

def main(argv=None):
    p=argparse.ArgumentParser(prog="sstreid-research",description="SST-ReID research package: evaluation and evidence-based comparisons")
    sub=p.add_subparsers(dest="command",required=True)
    sub.add_parser("model-info",help="Print model and evaluation details (no GPU needed)")
    demo=sub.add_parser("metrics-demo",help="Show synthetic cross-camera retrieval metrics; NOT paper results")
    comp=sub.add_parser("compare",help="Regenerate genuine tables and charts from bundled research CSV files")
    comp.add_argument("--output",default="results/generated_comparisons")
    comp.add_argument("--results-root",help="Override location of official summary CSV files")
    comp.add_argument("--no-plots",action="store_true",help="Generate CSV and Markdown only (no matplotlib)")
    ev=sub.add_parser("eval-market",help="Evaluate an actual Market-1501 checkpoint, no training")
    ev.add_argument("--dataset",required=True,help="Root with query/ and bounding_box_test/")
    ev.add_argument("--checkpoint",required=True)
    ev.add_argument("--model",default="sst_full",choices=["sst_full","no_transformer","eff_avg","eff_gem"])
    ev.add_argument("--expected-sha256")
    ev.add_argument("--batch-size",type=int,default=64)
    ev.add_argument("--workers",type=int,default=2)
    ev.add_argument("--device")
    ev.add_argument("--output",default="local_results/market_evaluation.json")
    args=p.parse_args(argv)
    if args.command=="model-info":
        print("SST-ReID H13: EfficientNet-B0 + learnable GeM + 12 region tokens (6x2) + semantic token + PE + 2-layer 4-head Transformer; 1280-D retrieval descriptor.")
        print("Ablation 'no_transformer' excludes attention; not universally worse than full.")
        print("Real inference requires a locally obtained trained checkpoint. No weights/datasets are bundled.")
    elif args.command=="metrics-demo":
        import numpy as np
        from .metrics import evaluate_retrieval
        q=np.asarray([[1.,0.],[0.,1.]],dtype="float32")
        g=np.asarray([[1.,0.],[0.7,0.7141428],[0.,1.]],dtype="float32")
        g/=np.linalg.norm(g,axis=1,keepdims=True)
        result=evaluate_retrieval(q,[1,2],[0,0],g,[1,5,2],[1,1,1])
        print("SYNTHETIC demonstration only — not evidence of Re-ID performance:")
        print(json.dumps({k:v for k,v in result.items() if k not in ("cmc_percent","cmc_rank")},indent=2))
    elif args.command=="compare":
        from .compare import generate
        print("Written:")
        for name in generate(Path(args.output),results_root=args.results_root,draw=not args.no_plots):
            print(" ",Path(args.output)/name)
    elif args.command=="eval-market":
        from .market import evaluate_market_checkpoint
        r=evaluate_market_checkpoint(args.dataset,args.checkpoint,args.model,batch_size=args.batch_size,
                                     workers=args.workers,device=args.device,expected_sha256=args.expected_sha256,
                                     output=args.output)
        print(json.dumps({k:v for k,v in r.items() if k not in ("cmc_percent","cmc_rank")},indent=2))
        print("Full CMC array saved to:",args.output)
    return 0

if __name__=="__main__":raise SystemExit(main())
