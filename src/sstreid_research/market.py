"""Real Market-1501 checkpoint evaluator, no dataset redistribution."""
from __future__ import annotations
from pathlib import Path
import re
import json
import numpy as np
from .models import load_checkpoint, preprocessing
from .metrics import evaluate_retrieval

_NAME_RE = re.compile(r"([\-\d]+)_c(\d)")

def read_split(path):
    out=[]
    for f in sorted(Path(path).glob("*.jpg")):
        match=_NAME_RE.search(f.name)
        if not match:continue
        pid,cam=int(match.group(1)),int(match.group(2))-1
        if pid==-1:continue
        out.append((f,pid,cam))
    return out

def evaluate_market_checkpoint(dataset, checkpoint, model="sst_full", *, batch_size=64,
                               workers=2, device=None, expected_sha256=None,
                               require_official_sizes=True, output=None):
    import torch
    from torch.utils.data import Dataset,DataLoader
    from PIL import Image
    ds=Path(dataset)
    if not (ds/"query").is_dir() or not (ds/"bounding_box_test").is_dir():
        raise FileNotFoundError("Expected Market-1501 query/ and bounding_box_test/")
    qs=read_split(ds/"query");gs=read_split(ds/"bounding_box_test")
    if require_official_sizes and (len(qs)!=3368 or len(gs)!=15913):
        raise ValueError(f"Unexpected parsed Market counts: query={len(qs)}, gallery={len(gs)}; expected 3368/15913 after -1 junk filtering")
    device=device or ("cuda" if torch.cuda.is_available() else "cpu")
    net,meta=load_checkpoint(checkpoint,model,device=device,expected_sha256=expected_sha256)
    transform=preprocessing()
    class Crops(Dataset):
        def __init__(self, samples):self.samples=samples
        def __len__(self):return len(self.samples)
        def __getitem__(self,i):
            f,p,c=self.samples[i]
            with Image.open(f) as im: x=transform(im.convert("RGB"))
            return x,p,c
    def extract(samples):
        loader=DataLoader(Crops(samples),batch_size=batch_size,shuffle=False,
                          num_workers=workers)
        embs=[];ids=[];cams=[]
        net.eval()
        with torch.inference_mode():
            for x,p,c in loader:
                x=x.to(device)
                with torch.autocast(device_type="cuda",enabled=(str(device).startswith("cuda")),dtype=torch.float16):
                    d=net(x)["descriptor"]
                embs.append(d.float().cpu().numpy());ids.extend(p.numpy());cams.extend(c.numpy())
        return np.concatenate(embs,axis=0),np.asarray(ids),np.asarray(cams)
    qe,qi,qc=extract(qs);ge,gi,gc=extract(gs)
    result=evaluate_retrieval(qe,qi,qc,ge,gi,gc)
    result.update({"dataset":"Market-1501","model":model,"checkpoint_name":Path(checkpoint).name,
                   "checkpoint_sha256":meta["checkpoint_sha256"],"seed":meta.get("seed"),
                   "query_count":len(qs),"gallery_after_junk_filter":len(gs)})
    if output:
        p=Path(output);p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result
