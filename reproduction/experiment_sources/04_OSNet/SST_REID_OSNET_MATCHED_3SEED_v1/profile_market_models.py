from pathlib import Path
import argparse, csv, json, statistics, time
import torch
from reviewer_models import build_reviewer_model, MODEL_DESCRIPTIONS

MODELS=["eff_avg","eff_gem","sst_full","no_transformer","no_semantic","no_pe","grid_4x2","grid_6x2","grid_8x2"]

def profile(name, device, warmup, iters, trials):
    m=build_reviewer_model(name,751).eval().to(device)
    x=torch.randn(1,3,256,128,device=device)
    params=sum(p.numel() for p in m.parameters())
    with torch.inference_mode():
        for _ in range(warmup):m(x)
        if device.type=="cuda":torch.cuda.synchronize()
        ms=[]
        for _ in range(trials):
            t0=time.perf_counter()
            for _ in range(iters):m(x)
            if device.type=="cuda":torch.cuda.synchronize()
            ms.append((time.perf_counter()-t0)*1000.0/iters)
    return {"model":name,"description":MODEL_DESCRIPTIONS[name],"params":params,
            "latency_ms_mean":statistics.mean(ms),"latency_ms_sd":statistics.stdev(ms) if len(ms)>1 else 0.0,
            "fps":1000.0/statistics.mean(ms),"warmup":warmup,"iterations_per_trial":iters,"trials":trials,
            "device":torch.cuda.get_device_name(0) if device.type=="cuda" else "CPU"}

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--warmup",type=int,default=100);ap.add_argument("--iters",type=int,default=300);ap.add_argument("--trials",type=int,default=5)
    a=ap.parse_args();device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows=[]
    for n in MODELS:
        print("PROFILE",n);rows.append(profile(n,device,a.warmup,a.iters,a.trials));print(rows[-1])
    root=Path(__file__).resolve().parent
    with (root/"latency_profile.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (root/"latency_profile.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
if __name__=="__main__":main()
