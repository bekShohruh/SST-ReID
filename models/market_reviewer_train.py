from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import Dataset, DataLoader, Sampler
from torchvision import transforms

from reviewer_models import build_reviewer_model, MODEL_DESCRIPTIONS


DEFAULT_MARKET_CANDIDATES = [
    Path("data/Market-1501-v15.09.15"),
    Path("data/Market-1501"),
]
IMG_RE = re.compile(r"([\-\d]+)_c(\d)")


def find_market_root(cli_value: str | None) -> Path:
    candidates = []
    if cli_value:
        candidates.append(Path(cli_value))
    env = os.environ.get("MARKET1501_ROOT", "").strip()
    if env:
        candidates.append(Path(env))
    candidates += DEFAULT_MARKET_CANDIDATES
    for p in candidates:
        if (p / "bounding_box_train").is_dir() and (p / "query").is_dir() and (p / "bounding_box_test").is_dir():
            return p.resolve()

    # Dataset parent is configured through REID_DATA_ROOT. Search one/two levels below it so the
    # exact Market-1501 folder name does not need to be hard-coded.
    parent = Path(os.environ.get("REID_DATA_ROOT", "data"))
    if parent.is_dir():
        for pat in ("*", "*/*"):
            for p in sorted(parent.glob(pat)):
                if p.is_dir() and (p / "bounding_box_train").is_dir() and (p / "query").is_dir() and (p / "bounding_box_test").is_dir():
                    return p.resolve()

    raise FileNotFoundError(
        "Market-1501 root not found under REID_DATA_ROOT or specified data root. "
        "Set MARKET1501_ROOT or pass --data-root. Expected bounding_box_train/, query/, bounding_box_test/."
    )


def parse_market_folder(folder: Path, relabel: bool = False):
    raw = []
    for p in sorted(folder.glob("*.jpg")):
        m = IMG_RE.search(p.name)
        if not m:
            continue
        pid, cam = int(m.group(1)), int(m.group(2)) - 1
        if pid == -1:
            continue
        raw.append((p, pid, cam))
    if relabel:
        pids = sorted({x[1] for x in raw})
        mapper = {pid: i for i, pid in enumerate(pids)}
        raw = [(p, mapper[pid], cam) for p, pid, cam in raw]
    return raw


class MarketDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        path, pid, cam = self.samples[idx]
        with Image.open(path) as im:
            im = im.convert("RGB")
            x = self.transform(im)
        return x, pid, cam, str(path)


class RandomIdentitySampler(Sampler[int]):
    def __init__(self, samples, num_instances=4, batch_size=64, seed=0):
        if batch_size % num_instances != 0:
            raise ValueError("batch_size must be divisible by num_instances")
        self.samples = samples
        self.num_instances = num_instances
        self.num_pids_per_batch = batch_size // num_instances
        self.seed = seed
        self.epoch = 0
        self.index_dic = defaultdict(list)
        for idx, (_, pid, _) in enumerate(samples):
            self.index_dic[pid].append(idx)
        self.pids = sorted(self.index_dic)
        self.length = 0
        for pid in self.pids:
            n = len(self.index_dic[pid])
            n = max(n, self.num_instances)
            self.length += n - n % self.num_instances

    def set_epoch(self, epoch): self.epoch = int(epoch)
    def __len__(self): return self.length

    def __iter__(self):
        rng = random.Random(self.seed + 1000003 * self.epoch)
        batch_idxs_dict = {}
        for pid in self.pids:
            idxs = list(self.index_dic[pid])
            if len(idxs) < self.num_instances:
                idxs += rng.choices(idxs, k=self.num_instances - len(idxs))
            rng.shuffle(idxs)
            chunks = [idxs[i:i+self.num_instances] for i in range(0, len(idxs), self.num_instances)]
            chunks = [c for c in chunks if len(c) == self.num_instances]
            batch_idxs_dict[pid] = chunks

        avai = [pid for pid in self.pids if batch_idxs_dict[pid]]
        final = []
        while len(avai) >= self.num_pids_per_batch:
            selected = rng.sample(avai, self.num_pids_per_batch)
            for pid in selected:
                final.extend(batch_idxs_dict[pid].pop(0))
                if not batch_idxs_dict[pid]:
                    avai.remove(pid)
        return iter(final)


def seed_everything(seed: int):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def worker_init_fn(worker_id):
    ws = torch.initial_seed() % (2**32)
    np.random.seed(ws)
    random.seed(ws)


def batch_hard_cosine_triplet(desc, labels, margin=0.3):
    """Batch-hard cosine triplet loss with AMP-safe FP32 mining.

    IMPORTANT: `.float()` alone is insufficient inside CUDA autocast because
    `z @ z.T` can be autocast back to FP16. Disable autocast for this entire
    loss, including its matrix multiplication and masking operations.
    Gradients still propagate back into the AMP-computed descriptor.
    """
    with torch.autocast(device_type=desc.device.type, enabled=False):
        z = F.normalize(desc.float(), p=2, dim=1)
        dist = 1.0 - (z @ z.t())
        assert dist.dtype == torch.float32, (
            f"Triplet distance must be float32 but is {dist.dtype}; "
            "autocast must be disabled inside metric loss"
        )
        labels = labels.view(-1)
        same = labels[:, None].eq(labels[None, :])
        eye = torch.eye(labels.numel(), dtype=torch.bool, device=labels.device)
        pos_mask = same & ~eye
        neg_mask = ~same
        if not bool(pos_mask.any()) or not bool(neg_mask.any()):
            return z.sum() * 0.0
        # Distances are in [0,2]; +inf/-inf safe in FP32.
        hardest_pos = dist.masked_fill(~pos_mask, float('-inf')).max(dim=1).values
        hardest_neg = dist.masked_fill(~neg_mask, float('inf')).min(dim=1).values
        valid = pos_mask.any(dim=1) & neg_mask.any(dim=1)
        if not bool(valid.any()):
            return z.sum() * 0.0
        return F.relu(hardest_pos[valid] - hardest_neg[valid] + margin).mean()


def make_transforms():
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    train_tf = transforms.Compose([
        transforms.Resize((256, 128), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.Pad(10),
        transforms.RandomCrop((256, 128)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        norm,
        transforms.RandomErasing(p=0.5, value="random"),
    ])
    test_tf = transforms.Compose([
        transforms.Resize((256, 128), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        norm,
    ])
    return train_tf, test_tf


def extract(model, loader, device):
    model.eval()
    embs, pids, cams, paths = [], [], [], []
    with torch.inference_mode():
        for x, pid, cam, path in loader:
            x = x.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                d = model(x)["descriptor"]
            embs.append(d.float().cpu())
            pids.extend(pid.tolist())
            cams.extend(cam.tolist())
            paths.extend(path)
    return torch.cat(embs, 0), np.asarray(pids), np.asarray(cams), paths


def evaluate_market(qf, qpid, qcam, gf, gpid, gcam):
    # descriptors already L2 normalized; cosine similarity is dot product
    sims = qf @ gf.t()
    all_cmc = []
    all_ap = []
    valid_q = 0
    for i in range(qf.size(0)):
        order = torch.argsort(sims[i], descending=True).cpu().numpy()
        remove = (gpid[order] == qpid[i]) & (gcam[order] == qcam[i])
        keep = ~remove
        matches = (gpid[order] == qpid[i]).astype(np.int32)[keep]
        if matches.sum() == 0:
            continue
        valid_q += 1
        cmc = matches.cumsum()
        cmc[cmc > 1] = 1
        all_cmc.append(cmc)
        rel = matches.sum()
        precision = matches.cumsum() / (np.arange(len(matches)) + 1.0)
        ap = float((precision * matches).sum() / rel)
        all_ap.append(ap)
    if valid_q == 0:
        raise RuntimeError("No valid Market queries")
    maxlen = min(len(c) for c in all_cmc)
    cmc = np.mean(np.stack([c[:maxlen] for c in all_cmc]), axis=0)
    return {
        "valid_queries": int(valid_q),
        "rank1": float(cmc[0] * 100.0),
        "rank5": float(cmc[4] * 100.0) if len(cmc) > 4 else None,
        "rank10": float(cmc[9] * 100.0) if len(cmc) > 9 else None,
        "mAP": float(np.mean(all_ap) * 100.0),
    }


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def lr_lambda(epoch_idx: int, total=120, warmup=5):
    # epoch_idx is scheduler index starting at 0. Linear warm-up to full LR,
    # then cosine decay. The same function is used for every reviewer run.
    e = epoch_idx + 1
    if e <= warmup:
        return e / float(warmup)
    progress = (e - warmup) / float(max(1, total - warmup))
    return 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))


def save_csv_row(path: Path, fieldnames, row):
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            w.writeheader()
        w.writerow(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODEL_DESCRIPTIONS))
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out-root", default="results")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--instances", type=int, default=4)
    ap.add_argument("--base-lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval-batch", type=int, default=128)
    ap.add_argument("--smoke", action="store_true", help="1 epoch + small loaders; does not produce paper metrics")
    args = ap.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = find_market_root(args.data_root)
    train = parse_market_folder(root / "bounding_box_train", relabel=True)
    query = parse_market_folder(root / "query", relabel=False)
    gallery_dir = root / "bounding_box_test"
    gallery_raw_count = len(list(gallery_dir.glob("*.jpg")))
    gallery = parse_market_folder(gallery_dir, relabel=False)
    gallery_junk_minus1 = gallery_raw_count - len(gallery)
    gallery_pid0 = sum(1 for _, pid, _ in gallery if pid == 0)
    ncls = len({pid for _, pid, _ in train})
    # Market-1501 protocol accounting:
    #   raw bounding_box_test JPEGs = 19,732
    #   PID -1 junk discarded      = 3,819
    #   evaluable loaded gallery   = 15,913
    #   PID 0 distractors are retained as negatives.
    if (len(train) != 12936 or ncls != 751 or len(query) != 3368 or
            gallery_raw_count != 19732 or len(gallery) != 15913 or
            gallery_junk_minus1 != 3819):
        raise RuntimeError(
            "Unexpected Market counts "
            f"train={len(train)} ids={ncls} query={len(query)} "
            f"gallery_raw={gallery_raw_count} gallery_loaded={len(gallery)} "
            f"junk_pid_minus1={gallery_junk_minus1} pid0={gallery_pid0}"
        )

    # Keep one-epoch smoke artifacts out of manuscript-facing full-run logs.
    run_dir = Path("smoke_results" if args.smoke else args.out_root) / args.model / f"seed_{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "COMPLETE.ok").exists() and not args.smoke:
        print(f"SKIP COMPLETE: {run_dir}")
        return

    train_tf, test_tf = make_transforms()
    sampler = RandomIdentitySampler(train, num_instances=args.instances, batch_size=args.batch_size, seed=args.seed)
    g = torch.Generator(); g.manual_seed(args.seed)
    train_loader = DataLoader(
        MarketDataset(train, train_tf), batch_size=args.batch_size, sampler=sampler,
        num_workers=args.workers, pin_memory=True, drop_last=True,
        worker_init_fn=worker_init_fn, generator=g, persistent_workers=(args.workers > 0),
    )
    query_loader = DataLoader(MarketDataset(query, test_tf), batch_size=args.eval_batch, shuffle=False,
                              num_workers=args.workers, pin_memory=True, worker_init_fn=worker_init_fn,
                              persistent_workers=(args.workers > 0))
    gallery_loader = DataLoader(MarketDataset(gallery, test_tf), batch_size=args.eval_batch, shuffle=False,
                                num_workers=args.workers, pin_memory=True, worker_init_fn=worker_init_fn,
                                persistent_workers=(args.workers > 0))

    model = build_reviewer_model(args.model, ncls).to(device)
    params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    backbone_params = list(model.backbone.parameters())
    backbone_ids = {id(p) for p in backbone_params}
    other_params = [p for p in model.parameters() if p.requires_grad and id(p) not in backbone_ids]
    optimizer = torch.optim.Adam([
        {"params": [p for p in backbone_params if p.requires_grad], "lr": args.base_lr * 0.1},
        {"params": other_params, "lr": args.base_lr},
    ], weight_decay=args.weight_decay)
    epochs = 1 if args.smoke else args.epochs
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda e: lr_lambda(e, total=epochs, warmup=min(5, epochs))
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    meta = {
        "experiment": "SST-ReID reviewer-response Market-1501 controlled rerun",
        "model": args.model,
        "description": MODEL_DESCRIPTIONS[args.model],
        "seed": args.seed,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "input": [3,256,128],
        "params": params,
        "trainable_params": trainable,
        "embedding_dim": 1280,
        "dataset_root": str(root),
        "train_images": len(train), "train_ids": ncls,
        "query_images": len(query),
        "gallery_images_raw": gallery_raw_count,
        "gallery_images_evaluable": len(gallery),
        "gallery_junk_pid_minus1": gallery_junk_minus1,
        "gallery_background_pid0": gallery_pid0,
        "optimizer": "Adam", "base_lr": args.base_lr, "backbone_lr_multiplier": 0.1,
        "weight_decay": args.weight_decay, "epochs": epochs, "warmup_epochs": min(5, epochs),
        "scheduler": "linear warm-up + cosine decay", "P": args.batch_size // args.instances,
        "K": args.instances, "batch_size": args.batch_size,
        "label_smoothing": 0.1, "triplet": "batch-hard cosine", "triplet_margin": 0.3,
        "random_erasing_p": 0.5, "amp": device.type == "cuda", "gradient_clip_norm": 5.0,
        "official_market_test_used_for_selection": False,
        "evaluation_rule": "Market-1501: discard PID -1 junk; retain PID 0 distractors; evaluate official query against 15,913 loaded gallery entries; exclude same-PID/same-camera matches per query; cosine; no reranking",
    }
    (run_dir / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("="*78)
    print("SST-REID REVIEWER CONTROLLED MARKET RUN")
    for k,v in meta.items(): print(f"{k}: {v}")
    print("IMPORTANT: official Market query/gallery is NOT evaluated during training.")
    print("="*78)

    history = []
    total_start = time.perf_counter()
    peak_mem = 0
    for epoch in range(1, epochs + 1):
        sampler.set_epoch(epoch)
        model.train()
        if device.type == "cuda": torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        n = 0; sum_total = 0.0; sum_ce = 0.0; sum_tri = 0.0
        for x, pid, _, _ in train_loader:
            x = x.to(device, non_blocking=True)
            pid = pid.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                out = model(x)
                # Run both loss functions outside AMP; network forward keeps AMP.
            with torch.autocast(device_type=device.type, enabled=False):
                ce = F.cross_entropy(out["logits"].float(), pid, label_smoothing=0.1)
                tri = batch_hard_cosine_triplet(out["descriptor"], pid, margin=0.3)
                loss = ce + tri
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            bs = x.size(0); n += bs
            sum_total += float(loss.detach()) * bs
            sum_ce += float(ce.detach()) * bs
            sum_tri += float(tri.detach()) * bs
        scheduler.step()
        epoch_s = time.perf_counter() - t0
        if device.type == "cuda":
            peak_mem = max(peak_mem, int(torch.cuda.max_memory_allocated()))
        row = {
            "epoch": epoch,
            "lr_backbone": optimizer.param_groups[0]["lr"],
            "lr_head": optimizer.param_groups[1]["lr"],
            "loss": sum_total/max(n,1), "ce": sum_ce/max(n,1), "triplet": sum_tri/max(n,1),
            "epoch_seconds": epoch_s,
        }
        history.append(row)
        save_csv_row(run_dir / "history.csv", list(row), row)
        (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"[{args.model} seed={args.seed}] epoch {epoch:03d}/{epochs} "
              f"loss={row['loss']:.5f} ce={row['ce']:.5f} tri={row['triplet']:.5f} "
              f"lr={row['lr_head']:.3e} time={epoch_s:.1f}s")

    # Fixed final-epoch checkpoint BEFORE official evaluation.
    ckpt = {
        "epoch": epochs, "seed": args.seed, "model_name": args.model,
        "model": model.state_dict(), "optimizer": optimizer.state_dict(), "meta": meta,
    }
    ckpt_path = run_dir / "reported_epoch.pt"
    torch.save(ckpt, ckpt_path)

    if args.smoke:
        print("SMOKE COMPLETE. Official Market evaluation intentionally skipped.")
        (run_dir / "SMOKE.ok").write_text("ok\n")
        return

    print("TRAINING COMPLETE AT PREDETERMINED EPOCH. NOW RUNNING OFFICIAL MARKET TEST ONCE.")
    qf, qpid, qcam, qpaths = extract(model, query_loader, device)
    gf, gpid, gcam, gpaths = extract(model, gallery_loader, device)
    metrics = evaluate_market(qf, qpid, qcam, gf, gpid, gcam)
    total_s = time.perf_counter() - total_start

    # Save descriptors and identity/camera metadata for audit/top-k work.
    torch.save({"emb": qf, "pid": qpid, "cam": qcam, "paths": qpaths}, run_dir / "query_embeddings.pt")
    torch.save({"emb": gf, "pid": gpid, "cam": gcam, "paths": gpaths}, run_dir / "gallery_embeddings.pt")

    summary = dict(meta)
    summary.update(metrics)
    summary.update({
        "training_seconds": total_s,
        "peak_gpu_memory_bytes": peak_mem,
        "checkpoint": str(ckpt_path.resolve()),
        "checkpoint_sha256": sha256(ckpt_path),
        "reported_epoch": epochs,
    })
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (run_dir / "COMPLETE.ok").write_text("ok\n")

    print("="*78)
    print(f"FINAL {args.model} seed={args.seed}: "
          f"R1={metrics['rank1']:.6f} R5={metrics['rank5']:.6f} "
          f"R10={metrics['rank10']:.6f} mAP={metrics['mAP']:.6f}")
    print(f"checkpoint sha256: {summary['checkpoint_sha256']}")
    print("="*78)


if __name__ == "__main__":
    main()
