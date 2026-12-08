"""Unit smoke. Runs without datasets and never downloads pretrained weights."""
from pathlib import Path
import sys,ast, numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from evaluation.market_metrics import evaluate

def run():
    # q1 has same-cam positive; that one is excluded; different-cam correct must count.
    q=np.array([[1.,0.],[0.,1.]],dtype='float32')
    g=np.array([[1.,0.],[1.,0.],[0.,1.],[-1.,0.]],dtype='float32')
    # q1 PID1 cam1, valid positive PID1 cam2; q2 PID2 cam1 positive PID2 cam2
    result=evaluate(q,[1,2],[1,1],g,[1,1,2,0],[1,2,2,2])
    assert result['valid_queries']==2 and result['rank1']==100 and result['mAP']==100, result
    py=list(root.rglob('*.py'))
    for f in py:ast.parse(f.read_text(encoding='utf-8-sig'),filename=str(f))
    print('PASS NumPy retrieval protocol + Python source syntax:',len(py),'files')
    try:
        import torch
        from torchvision import models
        sys.path.insert(0,str(root/'models'))
        import head_zoo
        head_zoo.effb0=lambda:models.efficientnet_b0(weights=None).features
        from reviewer_models import build_reviewer_model
        with torch.inference_mode():
            for name in ('sst_full','no_transformer','eff_avg','eff_gem'):
                m=build_reviewer_model(name,751).eval()
                out=m(torch.randn(1,3,256,128))['descriptor']
                assert tuple(out.shape)==(1,1280), (name,out.shape)
                assert torch.isfinite(out).all() and 0 <= out.norm(dim=1).item() <= 1.001
                print('PASS model forward',name,tuple(out.shape))
                del m
    except ImportError as e:print('Model forward SKIPPED: torch/vision not installed:',e)
if __name__=='__main__':run()
