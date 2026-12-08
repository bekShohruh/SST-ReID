from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from head_zoo import BackBone, Trans, pe2d, grid, build_head
from osnet_official_adapter import OSNetReviewerWrapper
from torchvision_light_models import TorchvisionLightReid


class GlobalGeM(nn.Module):
    """EfficientNet-B0 + learnable GeM only; same 1280-D retrieval/classifier interface."""
    def __init__(self, ncls: int):
        super().__init__()
        self.backbone = BackBone(False)
        self.p = nn.Parameter(torch.tensor(3.0))
        self.bn = nn.BatchNorm1d(1280)
        self.bn.bias.requires_grad_(False)
        self.classifier = nn.Linear(1280, ncls, bias=False)
        nn.init.normal_(self.classifier.weight, std=.001)
        self.out_dim = 1280

    def global_pool(self, f):
        p = self.p.clamp(1.0, 6.0)
        return F.adaptive_avg_pool2d(f.clamp_min(1e-6).pow(p), 1).flatten(1).pow(1.0 / p)

    def forward(self, x):
        f = self.backbone(x)
        d = self.global_pool(f)
        return {
            "pre_norm": d,
            "descriptor": F.normalize(d, p=2, dim=1),
            "logits": self.classifier(self.bn(d)),
        }


class SparseResidualAblation(nn.Module):
    """
    Reviewer ablation family.

    The global branch is always EfficientNet-B0 + learnable GeM.
    The residual branch can independently remove Transformer interaction,
    the semantic token, or positional encoding, and can change the spatial grid.
    """
    def __init__(
        self,
        ncls: int,
        rows: int = 6,
        cols: int = 2,
        use_transformer: bool = True,
        use_semantic: bool = True,
        use_pe: bool = True,
        d: int = 128,
        depth: int = 2,
        heads: int = 4,
    ):
        super().__init__()
        if d % 4 != 0:
            raise ValueError("Token dimension must be divisible by 4 for the 2-D sinusoidal PE.")
        self.rows = int(rows)
        self.cols = int(cols)
        self.use_transformer = bool(use_transformer)
        self.use_semantic = bool(use_semantic)
        self.use_pe = bool(use_pe)
        self.d = int(d)

        self.backbone = BackBone(False)
        self.p = nn.Parameter(torch.tensor(3.0))
        self.proj = nn.Conv2d(1280, d, 1, bias=False)
        self.sem = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(1280, d),
            nn.SiLU(),
        )
        self.tr = Trans(d=d, depth=depth, heads=heads) if use_transformer else nn.Identity()
        self.to_global = nn.Linear(d, 1280, bias=False)
        self.alpha = nn.Parameter(torch.tensor(0.1))
        self.bn = nn.BatchNorm1d(1280)
        self.bn.bias.requires_grad_(False)
        self.classifier = nn.Linear(1280, ncls, bias=False)
        nn.init.normal_(self.classifier.weight, std=.001)
        self.out_dim = 1280

    def global_pool(self, f):
        p = self.p.clamp(1.0, 6.0)
        return F.adaptive_avg_pool2d(f.clamp_min(1e-6).pow(p), 1).flatten(1).pow(1.0 / p)

    def forward(self, x):
        f = self.backbone(x)
        g = self.global_pool(f)

        z = self.proj(f)
        t = grid(z, self.rows, self.cols)
        n_spatial = t.shape[1]

        if self.use_pe:
            p = pe2d(self.rows, self.cols, self.d, t.device, t.dtype)
            t = t + p[None]

        if self.use_semantic:
            s = self.sem(f)[:, None, :]
            t = torch.cat([t, s], dim=1)

        t = self.tr(t)
        v = t.mean(dim=1)
        r = self.to_global(v)
        d = g + self.alpha * r
        return {
            "pre_norm": d,
            "descriptor": F.normalize(d, p=2, dim=1),
            "logits": self.classifier(self.bn(d)),
            "num_spatial_tokens": n_spatial,
        }


def build_reviewer_model(name: str, ncls: int):
    """Names are paper-facing reviewer experiment names, not historical H13 IDs."""
    if name in ("osnet_x0_25", "osnet_x0_5"):
        return OSNetReviewerWrapper(name, ncls, pretrained=True)
    if name in ("mobilenet_v2", "shufflenet_v2_x1_0"):
        return TorchvisionLightReid(name, ncls)
    if name == "sst_full":
        # Exact frozen final architecture from head_zoo.py.
        return build_head("H13_gem_residual", ncls)
    if name == "eff_avg":
        return build_head("H00_plain_avg", ncls)
    if name == "eff_gem":
        return GlobalGeM(ncls)
    if name == "no_transformer":
        return SparseResidualAblation(ncls, 6, 2, False, True, True)
    if name == "no_semantic":
        return SparseResidualAblation(ncls, 6, 2, True, False, True)
    if name == "no_pe":
        return SparseResidualAblation(ncls, 6, 2, True, True, False)
    if name == "grid_4x2":
        return SparseResidualAblation(ncls, 4, 2, True, True, True)
    if name == "grid_6x2":
        # Deliberately use exact full SST implementation for the reference grid.
        return build_head("H13_gem_residual", ncls)
    if name == "grid_8x2":
        return SparseResidualAblation(ncls, 8, 2, True, True, True)
    raise KeyError(f"Unknown reviewer model: {name}")


MODEL_DESCRIPTIONS = {
    "mobilenet_v2": "Official torchvision MobileNetV2 ImageNet1K initialized; same CUHK03 three-seed Re-ID recipe",
    "shufflenet_v2_x1_0": "Official torchvision ShuffleNetV2 x1.0 ImageNet1K initialized; same CUHK03 three-seed Re-ID recipe",
    "osnet_x0_25": "Original Torchreid OSNet x0.25; official ImageNet initialization; same Market training/evaluation recipe",
    "osnet_x0_5": "Original Torchreid OSNet x0.5; official ImageNet initialization; same Market training/evaluation recipe",
    "sst_full": "Full SST-ReID: EfficientNet-B0 + GeM + 6x2 spatial tokens + semantic token + PE + 2-layer Transformer residual",
    "eff_avg": "EfficientNet-B0 with global average pooling",
    "eff_gem": "EfficientNet-B0 with learnable GeM pooling",
    "no_transformer": "SST-ReID residual branch with token construction retained but Transformer interaction removed",
    "no_semantic": "SST-ReID without the global semantic token",
    "no_pe": "SST-ReID without 2-D positional encoding",
    "grid_4x2": "SST-ReID-style residual refinement with 4x2=8 spatial tokens + 1 semantic token",
    "grid_6x2": "Full SST-ReID reference grid: 6x2=12 spatial tokens + 1 semantic token",
    "grid_8x2": "SST-ReID-style residual refinement with 8x2=16 spatial tokens + 1 semantic token",
}
