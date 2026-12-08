"""Adapter to the upstream Torchreid OSNet implementation (not an approximation).

Upstream architecture: https://github.com/KaiyangZhou/deep-person-reid/blob/master/torchreid/models/osnet.py
Upstream weights: https://huggingface.co/kaiyangzhou/osnet
The source and weights are retrieved and cached locally at first run. Both must
be accessible and genuinely pretrained; fail closed rather than run random init.
"""
from __future__ import annotations
import hashlib
import importlib.util
import os
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen, Request

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / 'osnet_upstream'
SOURCE_URL = 'https://raw.githubusercontent.com/KaiyangZhou/deep-person-reid/master/torchreid/models/osnet.py'
WEIGHT_REPO = 'https://huggingface.co/kaiyangzhou/osnet/resolve/main/'
VALID = {'osnet_x0_25', 'osnet_x0_5'}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(2**20), b''):
            h.update(part)
    return h.hexdigest()


def download(url: str, target: Path, minimum_bytes=10000):
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=target.name+'.', suffix='.part', dir=target.parent)
    os.close(fd)
    tmp = Path(temp_name)
    try:
        req = Request(url, headers={'User-Agent': 'SST-ReID-reviewer-baseline/1.0'})
        with urlopen(req, timeout=90) as response, tmp.open('wb') as output:
            shutil.copyfileobj(response, output)
        if tmp.stat().st_size < minimum_bytes:
            raise RuntimeError(f'Download too small ({tmp.stat().st_size} B): {url}')
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


def ensure_source():
    p = CACHE / 'osnet.py'
    if not p.exists():
        print('[SETUP] Downloading official OSNet Python architecture from GitHub...')
        try:
            download(SOURCE_URL, p, minimum_bytes=10000)
        except Exception as e:
            raise RuntimeError('Could not download official osnet.py. Download it manually from\n'
                f'{SOURCE_URL}\nand save as {p}\nOriginal error: {e}') from e
    contents = p.read_text(encoding='utf-8')
    if 'class OSNet(' not in contents or 'def osnet_x0_25(' not in contents:
        raise RuntimeError(f'{p} does not look like the official Torchreid OSNet source')
    return p


def ensure_weights(model_name):
    if model_name not in VALID:
        raise ValueError(model_name)
    path = CACHE / f'{model_name}_imagenet.pth'
    if path.is_file() and path.stat().st_size > 100000:
        return path
    print(f'[SETUP] Downloading original ImageNet weights: {model_name}')
    url = WEIGHT_REPO + path.name + '?download=true'
    try:
        download(url, path, minimum_bytes=100000)
    except Exception as ex:
        raise RuntimeError('ImageNet-pretrained OSNet weights unavailable. '
            'Random initialization is intentionally forbidden for this matched baseline.\n'
            f'Download https://huggingface.co/kaiyangzhou/osnet/tree/main/{path.name}\n'
            f'Save as: {path}\nDownload problem: {ex}') from ex
    return path


def upstream():
    src = ensure_source()
    spec = importlib.util.spec_from_file_location('official_torchreid_osnet_local', str(src))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_imagenet(net, model_name):
    weights = ensure_weights(model_name)
    # These are model-only state dictionaries from the named official publisher.
    # Restricted mode is required, and we do not silently use unsafe pickle.
    obj = torch.load(weights, map_location='cpu', weights_only=True)
    if isinstance(obj, dict) and 'state_dict' in obj:
        obj = obj['state_dict']
    if isinstance(obj, dict) and 'model' in obj and isinstance(obj['model'], dict):
        obj = obj['model']
    if not isinstance(obj, dict):
        raise RuntimeError(f'Unexpected pretrained checkpoint format: {weights}')
    state = net.state_dict()
    matched = {}
    for k, v in obj.items():
        clean = k.removeprefix('module.')
        if not clean.startswith('classifier.') and clean in state and hasattr(v, 'shape') and v.shape == state[clean].shape:
            matched[clean] = v
    candidates = [k for k in state if not k.startswith('classifier.')]
    coverage = len(matched) / max(1, len(candidates))
    if coverage < .90:
        raise RuntimeError(f'Pretrained OSNet layer coverage only {coverage:.1%} ({len(matched)}/{len(candidates)}); '
                           f'refusing partial/random initialization of backbone: {weights}')
    state.update(matched)
    net.load_state_dict(state, strict=True)
    print(f'[PRETRAIN] {model_name}: matched {len(matched)}/{len(candidates)} tensors ({coverage:.1%}); '
          f'weights SHA256={digest(weights)}')
    net.pretrain_meta = dict(source=WEIGHT_REPO + weights.name, local=str(weights), sha256=digest(weights),
                             matched_layers=len(matched), eligible_layers=len(candidates), match_ratio=coverage)


class OSNetReviewerWrapper(nn.Module):
    def __init__(self, model_name: str, num_classes: int, pretrained: bool = True):
        super().__init__()
        mod = upstream()
        self.backbone = getattr(mod, model_name)(num_classes=num_classes, pretrained=False, loss='triplet')
        self.out_dim = 512
        self.model_name = model_name
        if pretrained:
            load_imagenet(self.backbone, model_name)

    def forward(self, x):
        data = self.backbone(x)
        if self.training:
            logits, raw = data
        else:
            raw = data
            logits = None
        return {'descriptor': F.normalize(raw.float(), p=2, dim=1),
                'pre_norm': raw,
                'logits': logits}
