"""Inference-only metrics for official OSNet models; no training data needed.
THOP is optional; GFLOPs left blank if thop unavailable.
"""
import argparse, csv, json, statistics, time
from pathlib import Path
import torch
from osnet_official_adapter import OSNetReviewerWrapper


def profile_one(name, device):
    model = OSNetReviewerWrapper(name, 751).to(device).eval()
    x = torch.randn(1, 3, 256, 128, device=device)
    with torch.inference_mode():
        for _ in range(40):
            model(x)
    if device.type == 'cuda': torch.cuda.synchronize()
    vals=[]
    with torch.inference_mode():
        for _ in range(5):
            if device.type == 'cuda': torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(100): model(x)
            if device.type == 'cuda': torch.cuda.synchronize()
            vals.append((time.perf_counter() - start)*10)
    gflops = None
    try:
        from thop import profile as thop_profile
        # Count the original torchreid inference pathway (classifier excluded).
        macs, _ = thop_profile(model.backbone, inputs=(x,), verbose=False)
        gflops = 2*float(macs)/1e9
    except ImportError:
        print('thop not installed: GFLOPs unavailable. Install with: python -m pip install thop')
    except Exception as ex:
        print(f'WARNING: Could not calculate THOP GFLOPs: {ex}')
    return {
        'model':name, 'device':str(device), 'gpu':torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU',
        'params_training':sum(p.numel() for p in model.parameters()),
        'params_retrieval':sum(p.numel() for n,p in model.named_parameters() if 'classifier.' not in n),
        'state_dict_size_mb':sum(p.numel()*p.element_size() for p in model.state_dict().values())/1e6,
        'latency_ms_mean':statistics.mean(vals), 'latency_ms_sd':statistics.stdev(vals),
        'fps':1000/statistics.mean(vals), 'gflops_thop_estimate':gflops,
        'warmup':40, 'iterations_per_trial':100, 'trials':5, 'batch_size':1,
        'note':'Full FP32 inference. THOP GFLOPs, when available, is twice MACs and may omit unsupported ops.'
    }

if __name__=='__main__':
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    root=Path('osnet_results');root.mkdir(exist_ok=True)
    rows=[profile_one(name,dev) for name in ('osnet_x0_25','osnet_x0_5')]
    with (root/'osnet_profile.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (root/'osnet_profile.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    for x in rows: print(f"{x['model']}: {x['latency_ms_mean']:.3f}ms; {x['fps']:.1f}FPS; {x['params_retrieval']} retrieval params")
