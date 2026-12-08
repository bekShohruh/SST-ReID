"""iLIDS-VID reviewer experiment runner: official splits, matched training, frame sampling.
Run on Windows with 00_CHECK, 01_SMOKE, 02_CORE, 03_EXPAND, 04_AGGREGATE BAT files.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import statistics
import time
from pathlib import Path
from collections import defaultdict

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import transforms

from ilids_data import Tracklet, audit, find_root, load_split, read_official_splits, manifest_signature, sha256
from reviewer_models import build_reviewer_model, MODEL_DESCRIPTIONS

MODELS = ('sst_full','no_transformer','eff_gem')
SEEDS = (2026,4203,8841)


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(temp, path)


def save_checkpoint_atomic(path: Path, obj):
    tmp = path.with_name(path.name + '.tmp')
    torch.save(obj, tmp)
    os.replace(tmp, path)


def seed_all(seed):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed)
    np.random.seed(seed & 0xFFFFFFFF)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def init_worker(_):
    s = torch.initial_seed() % (2**32)
    random.seed(s)
    np.random.seed(s)


def train_transform():
    return transforms.Compose([
        transforms.Resize((256,128)), transforms.Pad(10),
        transforms.RandomCrop((256,128)), transforms.RandomHorizontalFlip(0.5),
        transforms.ToTensor(),
        transforms.Normalize((.485,.456,.406),(.229,.224,.225)),
        transforms.RandomErasing(p=.5,value='random'),
    ])


def eval_transform():
    return transforms.Compose([
        transforms.Resize((256,128)), transforms.ToTensor(),
        transforms.Normalize((.485,.456,.406),(.229,.224,.225)),
    ])


class TrainTrackletDataset(Dataset):
    """Four frames per camera tracklet; fixed or stochastic indices with matched
    number of frames and exactly the same optimization steps per epoch.
    Each access returns FOUR images, with independent spatial augmentation.
    """
    def __init__(self,tracklets,policy='fixed_four',seed=2026):
        self.items=tracklets;self.tf=train_transform();self.policy=policy;self.seed=seed;self.epoch=0
    def set_epoch(self,epoch):self.epoch=int(epoch)
    def __len__(self):return len(self.items)
    def __getitem__(self,idx):
        t=self.items[idx]
        if self.policy=='fixed_four':
            inds=np.linspace(0,len(t.frames)-1,4).round().astype(int).tolist()
        elif self.policy=='random_four':
            rng=random.Random(self.seed+1000003*self.epoch+7919*idx)
            inds=sorted(rng.sample(range(len(t.frames)),4)) if len(t.frames)>=4 else [rng.randrange(len(t.frames)) for _ in range(4)]
        else: raise ValueError(self.policy)
        tensors=[]
        for i in inds:
            with Image.open(t.frames[i]) as im: tensors.append(self.tf(im.convert('RGB')))
        return torch.stack(tensors,0),t.pid,t.cam

class PKSampler(Sampler):
    def __init__(self, tracklets, batch_size=32, instances=2, seed=2026):
        if batch_size % instances:
            raise ValueError('batch size must be a multiple of instances')
        self.bs, self.k, self.seed = batch_size, instances, seed
        self.epoch = 0
        self.pool = defaultdict(list)
        for idx, x in enumerate(tracklets):
            self.pool[x.pid].append(idx)
        if len(self.pool) < batch_size // instances:
            raise ValueError('Insufficient IDs for P-K batch')
        if any(len(a) < instances for a in self.pool.values()):
            raise ValueError('Each training identity must have at least K camera tracklets')
    def set_epoch(self, epoch): self.epoch = epoch
    def __len__(self):
        return (len(self.pool) // (self.bs//self.k)) * self.bs
    def __iter__(self):
        rng = random.Random(self.seed + self.epoch*100003)
        ids = list(self.pool)
        rng.shuffle(ids)
        out = []
        p = self.bs // self.k
        for i in range(0, len(ids) - p + 1, p):
            for pid in ids[i:i+p]:
                # iLIDS-VID gives one tracklet per camera. Keep one from each.
                candidates = self.pool[pid]
                out.extend(rng.sample(candidates, self.k))
        return iter(out)


def triplet_loss(desc, labels, margin=.3):
    # FP32 hard mining also disables autocast for internal matrix multiplication.
    with torch.autocast(device_type=desc.device.type, enabled=False):
        d = F.normalize(desc.float(),dim=1)
        dist = 1.0 - d @ d.T
        assert dist.dtype == torch.float32
        same = labels.view(-1,1).eq(labels.view(1,-1))
        eye = torch.eye(len(labels), dtype=torch.bool,device=labels.device)
        pos = same & ~eye
        neg = ~same
        valid = pos.any(1) & neg.any(1)
        if not bool(valid.any()): return d.sum()*0
        hp = dist.masked_fill(~pos, -float('inf')).max(1).values
        hn = dist.masked_fill(~neg, float('inf')).min(1).values
        return F.relu(hp[valid]-hn[valid]+margin).mean()


def lr_scale(epoch_idx, total):
    e = epoch_idx + 1
    if e <= min(total,5): return e/float(min(total,5))
    frac = (e-5)/float(max(total-5,1))
    return .5*(1+math.cos(math.pi*min(max(frac,0),1)))


def frame_indices(n: int, count: int, scheme: str, seed: int, t: Tracklet, repeat: int):
    if n <= 0: raise ValueError('Empty tracklet')
    if scheme == 'fixed':
        return [int(round(float(x))) for x in np.linspace(0,n-1,count)]
    ident = f'{seed}|{t.name}|{t.cam}|{repeat}'.encode()
    local_seed = int.from_bytes(hashlib.sha256(ident).digest()[:8], 'big')
    rng = random.Random(local_seed)
    if n >= count:
        return sorted(rng.sample(range(n),count))
    return sorted(rng.randrange(n) for _ in range(count))


def make_selections(tracklets, scheme, seed, count=4, repeat=0):
    return [[t.frames[k] for k in frame_indices(len(t.frames), count, scheme, seed,t,repeat)] for t in tracklets]


class FrameDataset(Dataset):
    def __init__(self, paths):
        self.paths=paths
        self.tf=eval_transform()
    def __len__(self):return len(self.paths)
    def __getitem__(self,i):
        with Image.open(self.paths[i]) as img:
            return self.tf(img.convert('RGB')), i


def extract_unique_frame_features(model, device, selections, batch=64, workers=2):
    paths = sorted({p for selection in selections for group in selection for p in group},key=str)
    loader=DataLoader(FrameDataset(paths),batch_size=batch,shuffle=False,num_workers=workers,
                      pin_memory=(device.type=='cuda'),worker_init_fn=init_worker)
    cache={}
    model.eval()
    with torch.inference_mode():
        for x, ids in loader:
            x=x.to(device,non_blocking=True)
            with torch.autocast(device_type=device.type,enabled=(device.type=='cuda'),dtype=torch.float16):
                feats=model(x)['descriptor']
            feats=feats.float().cpu()
            for row, i in enumerate(ids.tolist()):
                cache[paths[i]]=feats[row]
    return cache


def pool_tracklets(tracklets, selections, cache):
    out=[]
    for t, chosen in zip(tracklets,selections):
        vectors=torch.stack([cache[p] for p in chosen],0)
        d=F.normalize(vectors.mean(0),dim=0)
        out.append(d)
    return torch.stack(out,0)


def score_tracklets(query, gallery, qf, gf):
    # One genuine tracklet in the opposite camera for every test identity.
    qp=np.asarray([x.name for x in query]); gp=np.asarray([x.name for x in gallery])
    assert len(query)==150 and len(gallery)==150
    assert len(set(qp))==len(qp) and len(set(gp))==len(gp)
    assert set(qp)==set(gp)
    sims=(qf.float() @ gf.float().T).numpy()
    order=np.argsort(-sims,axis=1,kind='stable')
    matches=(gp[order]==qp[:,None])
    assert np.all(matches.sum(1)==1), 'Every iLIDS-VID query must have precisely one correct gallery tracklet'
    hits=(np.cumsum(matches,axis=1)>0).mean(axis=0)*100.0
    rank=np.argmax(matches,axis=1)+1
    return {
        'rank1':float(hits[0]),'rank5':float(hits[4]),'rank10':float(hits[9]),
        'mAP':float(np.mean(1.0/rank)*100.0),
        'valid_queries':len(query),
        'cmc':hits.tolist(),
        'mean_true_match_rank':float(np.mean(rank)),
    }


def evaluate_video(model, query, gallery, seed, device, random_repeats=3, frames=4, batch=64, workers=2):
    both=query+gallery
    selection_sets=[('fixed',0,make_selections(both,'fixed',seed,frames,0))]
    for rep in range(random_repeats):
        selection_sets.append(('random',rep,make_selections(both,'random',seed,frames,rep)))
    cache=extract_unique_frame_features(model,device,[s for _,_,s in selection_sets],batch,workers)
    report=[]
    for typ, rep, selection in selection_sets:
        feats=pool_tracklets(both,selection,cache)
        scores=score_tracklets(query,gallery,feats[:len(query)],feats[len(query):])
        scores.update({'scheme':typ,'repeat':rep,'number_unique_frames':len(cache),'frames_per_tracklet':frames})
        report.append(scores)
    return report


def train_one(args, root, manifests, provenance, split_source_hash):
    model_name, seed, split = args.model, args.seed, args.split
    seed_all(seed)
    train,query,gallery=load_split(root, split, manifests)
    workdir=Path(args.out_root) / ('smoke' if args.smoke else 'runs') / args.train_policy / model_name / f'split_{split:02d}' / f'seed_{seed}'
    workdir.mkdir(parents=True, exist_ok=True)
    marker=workdir/'COMPLETE.ok'
    if marker.exists() and not args.smoke and not args.re_evaluate:
        print('SKIP COMPLETED',workdir)
        return
    epochs=1 if args.smoke else args.epochs
    config={
        'dataset':'iLIDS-VID', 'dataset_root':str(root),'split_id':split, 'split_sha256':manifest_signature(manifests[split]),
        'split_source_hash':split_source_hash,'split_provenance':provenance,'train_ids':150,
        'train_tracklets':len(train),'query_tracklets':len(query),'gallery_tracklets':len(gallery),
        'model_name':model_name,'description':MODEL_DESCRIPTIONS[model_name], 'seed':seed,
        'epochs':epochs,'batch_size':args.batch_size,'instances':args.instances,'frames_train':4,'train_policy':args.train_policy,
        'frames_eval':args.frames,'random_repeats':args.random_repeats,'lr':args.lr,
        'backbone_lr_factor':0.1,'weight_decay':args.weight_decay,'optimizer':'Adam',
        'loss':'label-smoothed CE (0.1) + FP32 batch-hard cosine triplet (0.3)',
        'scheduler':'5-epoch warmup + cosine, fixed 120 epoch last checkpoint',
        'evaluation':'cam1 query -> cam2 gallery, cosine, L2 normalized mean of four frame descriptors',
        'evaluation_fixed':'4 uniformly spaced sampled indices, predeclared primary metric',
        'training_protocol':'4 selected frames per camera tracklet pooled before triplet; frame-wise cross entropy; same 8 tracklets/32 images per optimization step',
        'evaluation_random':'3 independent random 4-frame selections for sensitivity only; never select best on test',
        'video_temporal_model':'None. Spatial image descriptors averaged across frames (not attention-based temporal modeling).',
        'official_test_for_model_selection':False,
    }
    config_path=workdir/'config.json'
    if config_path.exists():
        previous=json.loads(config_path.read_text(encoding='utf-8'))
        # Allow changing evaluation sampling without retraining via --re-evaluate.
        training_critical=['split_sha256','model_name','seed','epochs','batch_size','instances','lr','weight_decay','train_policy','frames_train']
        for key in training_critical:
            if previous.get(key)!=config.get(key):
                raise ValueError(f'Existing run config differs on {key}: {previous.get(key)} vs {config.get(key)}. Use a new out root for different training configurations.')
    else:
        write_json(config_path,config)

    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'RUN {model_name} split {split}/9 seed={seed} device={device} epochs={epochs} root={root}',flush=True)
    model=build_reviewer_model(model_name, 150).to(device)
    backbone=[p for p in model.backbone.parameters() if p.requires_grad]
    b_ids={id(p) for p in backbone}
    head=[p for p in model.parameters() if p.requires_grad and id(p) not in b_ids]
    opt=torch.optim.Adam([{'params':backbone,'lr':args.lr*.1},{'params':head,'lr':args.lr}],weight_decay=args.weight_decay)
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lr_lambda=lambda e:lr_scale(e,epochs))
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
    ckpt_path=workdir/'latest_epoch.pt'
    start_epoch=1
    if ckpt_path.is_file():
        # Trusted, locally generated checkpoint only. Never load arbitrary internet .pt files with weights_only=False.
        checkpoint=torch.load(ckpt_path,map_location='cpu',weights_only=False)
        ckmeta=checkpoint['config']
        for key in ('split_sha256','model_name','seed','epochs'):
            if ckmeta[key]!=config[key]: raise RuntimeError(f'Checkpoint mismatch: {key}')
        model.load_state_dict(checkpoint['model'],strict=True)
        opt.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        scaler.load_state_dict(checkpoint['scaler'])
        start_epoch=int(checkpoint['epoch'])+1
        print('RESUMED from completed epoch',checkpoint['epoch'],flush=True)
    elif args.re_evaluate:
        raise FileNotFoundError(f'No saved model checkpoint for evaluation-only: {ckpt_path}')

    sampler=PKSampler(train,args.batch_size,args.instances,seed)
    train_ds=TrainTrackletDataset(train,args.train_policy,seed)
    for epoch in range(start_epoch,epochs+1):
        seed_all(seed+epoch*10009)
        sampler.set_epoch(epoch)
        train_ds.set_epoch(epoch)
        gen=torch.Generator();gen.manual_seed(seed+epoch*10009)
        loader=DataLoader(train_ds,batch_size=args.batch_size,sampler=sampler,
                          num_workers=args.workers,pin_memory=(device.type=='cuda'),
                          worker_init_fn=init_worker,generator=gen,drop_last=True)
        model.train()
        total=ce_total=trip_total=seen=0.0
        t0=time.perf_counter()
        for x,y,_ in loader:
            x=x.to(device,non_blocking=True);y=y.to(device,non_blocking=True)
            # 8 tracklets x 4 frames = 32 images on the GPU (GTX 1080 friendly).
            b,t,c,h,w=x.shape
            assert t==4
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=device.type=='cuda',dtype=torch.float16):
                out=model(x.reshape(b*t,c,h,w))
            ce=F.cross_entropy(out['logits'].float(),y.repeat_interleave(t),label_smoothing=.1)
            track_desc=F.normalize(out['descriptor'].float().reshape(b,t,-1).mean(1),dim=1)
            tri=triplet_loss(track_desc,y)
            loss=ce+tri
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError('Nonfinite training loss; no checkpoint was written for this epoch')
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(),5.0)
            scaler.step(opt);scaler.update()
            k=len(y);seen+=k;total+=loss.detach().item()*k;ce_total+=ce.detach().item()*k;trip_total+=tri.detach().item()*k
        scheduler.step()
        row={'epoch':epoch,'loss':total/max(seen,1),'cross_entropy':ce_total/max(seen,1),
             'triplet':trip_total/max(seen,1),'lr_head':opt.param_groups[1]['lr'],'epoch_seconds':time.perf_counter()-t0}
        hfile=workdir/'history.csv'
        if not hfile.exists():
            with hfile.open('w',encoding='utf-8',newline='') as f:csv.DictWriter(f,fieldnames=list(row)).writeheader()
        with hfile.open('a',encoding='utf-8',newline='') as f: csv.DictWriter(f,fieldnames=list(row)).writerow(row)
        save_checkpoint_atomic(ckpt_path,{'model':model.state_dict(),'optimizer':opt.state_dict(),
                              'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict(),
                              'config':config,'epoch':epoch})
        print(f'  {model_name} split={split:02d} seed={seed} epoch={epoch:03d}/{epochs} loss={row["loss"]:.4f} ce={row["cross_entropy"]:.4f} triplet={row["triplet"]:.4f}',flush=True)

    if args.smoke:
        (workdir/'SMOKE.ok').write_text('SMOKE only; NOT PAPER RESULT\n')
        print('SMOKE SUCCESS: No official test data evaluated.',flush=True)
        return

    print(f'EVALUATING frozen epoch {epochs}; official iLIDS queries not used during training',flush=True)
    evals=evaluate_video(model,query,gallery,seed,device,args.random_repeats,args.frames,args.eval_batch,args.workers)
    write_json(workdir/'evaluation.json',evals)
    fixed=next(s for s in evals if s['scheme']=='fixed')
    row={'model':model_name,'train_policy':args.train_policy,'split':split,'seed':seed,'rank1':fixed['rank1'], 'rank5':fixed['rank5'],
         'rank10':fixed['rank10'],'mAP':fixed['mAP'], 'valid_queries':fixed['valid_queries'],
         'epochs':epochs,'frames':args.frames,'random_repeats':args.random_repeats,
         'checkpoint_sha256':sha256(ckpt_path),'split_sha256':manifest_signature(manifests[split])}
    write_json(workdir/'metrics.json',row)
    marker.write_text('complete; fixed-epoch official evaluation\n',encoding='utf-8')
    print('COMPLETE',json.dumps(row),flush=True)


def cmd_check(args):
    root=find_root(args.data_root)
    manifests,provenance,source_hash=read_official_splits(root)
    obj=audit(root,manifests,provenance,source_hash)
    write_json(Path(args.out_root)/'dataset_protocol_audit.json',obj)
    write_json(Path(args.out_root)/'official_splits_snapshot.json',manifests)
    print('iLIDS-VID PROTOCOL AUDIT PASSED',flush=True)
    print('Dataset root:',root,'\nSplit provenance:',provenance,'\nOfficial split hash:',source_hash,flush=True)
    for x in obj['splits']:
        print('split',x['split_id'],'train tracklets',x['train_tracklets'],
              'query',x['query_tracklets'],'gallery',x['gallery_tracklets'],
              'frames',x['train_frames'],x['query_frames'],x['gallery_frames'],flush=True)
    print('AUDIT OUTPUT:',Path(args.out_root)/'dataset_protocol_audit.json')


def cmd_run(args):
    if args.model not in MODELS:raise ValueError(f'Invalid model {args.model}')
    if args.batch_size%args.instances:raise ValueError('batch_size must be divisible by instances')
    if args.instances!=2:raise ValueError('This iLIDS-VID study uses K=2, exactly one tracklet per camera per training identity')
    root=find_root(args.data_root)
    manifests,provenance,source_hash=read_official_splits(root)
    train_one(args,root,manifests,provenance,source_hash)


def _mean_sd(vals):
    if not vals:return (None,None)
    return (statistics.mean(vals), statistics.stdev(vals) if len(vals)>=2 else None)


def cmd_aggregate(args):
    root=Path(args.out_root)
    runs_dir=root/'runs'
    records=[];sampling=[];cmc_rows=[]
    for fp in sorted(runs_dir.glob('*/*/split_*/seed_*/metrics.json')):
        data=json.loads(fp.read_text(encoding='utf-8'))
        eval_fp=fp.with_name('evaluation.json')
        if not eval_fp.is_file() or not fp.with_name('COMPLETE.ok').exists():continue
        records.append(data)
        evs=json.loads(eval_fp.read_text(encoding='utf-8'))
        for e in evs:
            sampling.append({'model':data['model'],'train_policy':data.get('train_policy','unknown'),'split':data['split'],'seed':data['seed'],
                             'scheme':e['scheme'],'repeat':e['repeat'], 'rank1':e['rank1'],
                             'rank5':e['rank5'],'rank10':e['rank10'],'mAP':e['mAP']})
            if e['scheme']=='fixed':
                for rank,val in enumerate(e['cmc'],1):
                    cmc_rows.append({'model':data['model'],'train_policy':data.get('train_policy','unknown'),'split':data['split'],
                                     'seed':data['seed'],'rank':rank,'cmc':val})
    if not records:
        print('No completed iLIDS runs yet. Run 02_CORE_ILIDS.bat first.')
        return
    def write_csv(name,rows):
        if not rows:return
        with (root/name).open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

    write_csv('ilids_per_run.csv',records)
    write_csv('ilids_sampling_repeats.csv',sampling)
    # Within each split, report mean +- sample SD across available training seeds.
    by_split=defaultdict(list)
    for x in records:by_split[(x['model'],x['split'])].append(x)
    split_rows=[]
    for (model,split),rr in sorted(by_split.items()):
        d={'model':model,'split':split,'n_seeds':len(rr),
           'seeds':';'.join(str(r['seed']) for r in sorted(rr,key=lambda r:r['seed']))}
        for metric in ('rank1','rank5','rank10','mAP'):
            d[metric+'_mean'],d[metric+'_sample_sd']=_mean_sd([r[metric] for r in rr])
        split_rows.append(d)
    write_csv('ilids_per_split_seed_stats.csv',split_rows)
    by_model=defaultdict(list)
    for x in split_rows:by_model[x['model']].append(x)
    overview=[]
    for model,ss in sorted(by_model.items()):
        row={'model':model,'n_splits':len(ss),'n_runs':sum(x['n_seeds'] for x in ss),
             'min_seeds_per_split':min(x['n_seeds'] for x in ss),
             'aggregation':'equal weight to each official split; sample SD across split means'}
        for metric in ('rank1','rank5','rank10','mAP'):
            row[metric+'_mean'],row[metric+'_sd_across_splits']=_mean_sd([x[metric+'_mean'] for x in ss])
        overview.append(row)
    write_csv('ilids_overall.csv',overview)
    write_csv('ilids_cmc_per_run.csv',cmc_rows)

    # Pair each random evaluation with its SAME checkpoint fixed evaluation.
    fix={(r['model'],r['split'],r['seed']):r for r in sampling if r['scheme']=='fixed'}
    differences=[]
    for r in sampling:
        if r['scheme']!='random':continue
        k=(r['model'],r['split'],r['seed'])
        if k not in fix:continue
        f=fix[k]
        dif={'model':r['model'],'split':r['split'],'seed':r['seed'],'repeat':r['repeat']}
        for m in ('rank1','rank5','rank10','mAP'):
            dif[m+'_random_minus_fixed']=r[m]-f[m]
        differences.append(dif)
    write_csv('ilids_sampling_paired_differences.csv',differences)
    analysis=[]
    for model in sorted(set(x['model'] for x in differences)):
        row={'model':model,'n_random_repeats':sum(x['model']==model for x in differences),
             'analysis':'random minus fixed; same checkpoint, same query/gallery tracklets'}
        for metric in ('rank1','rank5','rank10','mAP'):
            row[metric+'_diff_mean'],row[metric+'_diff_sample_sd']=_mean_sd([
                x[metric+'_random_minus_fixed'] for x in differences if x['model']==model])
        analysis.append(row)
    write_csv('ilids_sampling_effect.csv',analysis)
    write_json(root/'ilids_summary.json',{'overall':overview,'split_stats':split_rows,'sampling_effect':analysis})
    print('AGGREGATION COMPLETE: ',root.resolve())
    for row in overview:
        print(row['model'],'splits=',row['n_splits'],'runs=',row['n_runs'],
              'Rank1=',round(row['rank1_mean'],2),'mAP=',round(row['mAP_mean'],2))
    if any(x['n_splits']!=10 or x['min_seeds_per_split']!=3 for x in overview):
        print('WARNING: Not all model/split combinations have three seeds. Report available n and rerun 03_EXPAND_ILIDS_3SEEDS.bat.')


def parse():
    p=argparse.ArgumentParser(description='Matched iLIDS-VID spatial-video ReID reviewer experiments')
    p.add_argument('command',choices=['check','run','aggregate'])
    p.add_argument('--data-root',default=None)
    p.add_argument('--out-root',default='ilids_results')
    p.add_argument('--model',choices=MODELS,default='sst_full')
    p.add_argument('--train-policy',choices=['fixed_four','random_four'],default='fixed_four')
    p.add_argument('--split',type=int,default=0)
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--epochs',type=int,default=120)
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--instances',type=int,default=2)
    p.add_argument('--lr',type=float,default=5e-4)
    p.add_argument('--weight-decay',type=float,default=5e-4)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--eval-batch',type=int,default=64)
    p.add_argument('--frames',type=int,default=4)
    p.add_argument('--random-repeats',type=int,default=0)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--re-evaluate',action='store_true')
    return p.parse_args()


if __name__=='__main__':
    args=parse()
    if args.command=='check':cmd_check(args)
    elif args.command=='run':cmd_run(args)
    else:cmd_aggregate(args)
