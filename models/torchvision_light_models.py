"""ImageNet-1K pretrained torchvision MobileNetV2 and ShuffleNetV2-x1.0
with the SAME Re-ID loss/head interface as the controlled CUHK03-NP recipe.
These are new controlled CUHK03 measurements, NOT reused historical V2 runs.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models

class TorchvisionLightReid(nn.Module):
    def __init__(self, name: str, ncls: int):
        super().__init__()
        if name == 'mobilenet_v2':
            base = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
            self.backbone = base.features
            self.out_dim = 1280
        elif name == 'shufflenet_v2_x1_0':
            base = models.shufflenet_v2_x1_0(weights=models.ShuffleNet_V2_X1_0_Weights.DEFAULT)
            self.backbone = nn.Sequential(base.conv1, base.maxpool, base.stage2, base.stage3, base.stage4, base.conv5)
            self.out_dim = 1024
        else:
            raise KeyError(name)
        self.bn = nn.BatchNorm1d(self.out_dim)
        self.bn.bias.requires_grad_(False)
        self.classifier = nn.Linear(self.out_dim, int(ncls), bias=False)
        nn.init.normal_(self.classifier.weight, std=.001)
    def forward(self,x):
        f = self.backbone(x)
        d = F.adaptive_avg_pool2d(f,1).flatten(1)
        return {
            'pre_norm': d,
            'descriptor': F.normalize(d, dim=1, p=2),
            'logits': self.classifier(self.bn(d)),
        }
