"""New non-attention and attention-pooling comparison controls.
These are newly designed INTERNAL controls, NOT published architectures.
Share EfficientNet-B0 backbone and final 1280D cosine metric with SST.
"""
import torch
from torch import nn
from torch.nn import functional as F
from head_zoo import BackBone,grid,pe2d,Trans

class MatchedCNN(nn.Module):
 def __init__(self,ncls,width=216):
  super().__init__();d=width
  self.backbone=BackBone(False);self.p=nn.Parameter(torch.tensor(3.0))
  self.project=nn.Conv2d(1280,d,1,bias=False)
  self.spatial=nn.Sequential(nn.Conv2d(d,d,3,padding=1,groups=d,bias=False),nn.BatchNorm2d(d),nn.SiLU(),nn.Conv2d(d,d,1,bias=False),nn.SiLU())
  self.semantic=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(1280,d),nn.SiLU())
  self.to_global=nn.Linear(d,1280,bias=False)
  self.alpha=nn.Parameter(torch.tensor(.1))
  self.bn=nn.BatchNorm1d(1280);self.bn.bias.requires_grad_(False)
  self.classifier=nn.Linear(1280,ncls,bias=False);nn.init.normal_(self.classifier.weight,std=.001)
 def forward(self,x):
  f=self.backbone(x);p=self.p.clamp(1,6)
  g=F.adaptive_avg_pool2d(f.clamp_min(1e-6).pow(p),1).flatten(1).pow(1/p)
  z=self.spatial(self.project(f));t=grid(z,6,2);v=torch.cat([t,self.semantic(f)[:,None,:]],1).mean(1)
  d=g+self.alpha*self.to_global(v)
  return {'descriptor':F.normalize(d,dim=1),'pre_norm':d,'logits':self.classifier(self.bn(d))}

class MatchedAttentionPool(nn.Module):
 """One-block patch-attention token-pooling control; distinct from SST 2-layer residual.
 Not a stand-alone pretrained ViT; report as a token attention control.
 """
 def __init__(self,ncls,width=192):
  super().__init__();d=width
  self.backbone=BackBone(False);self.p=nn.Parameter(torch.tensor(3.0))
  self.project=nn.Conv2d(1280,d,1,bias=False)
  self.cls=nn.Parameter(torch.zeros(1,1,d));self.enc=Trans(d,1,4)
  self.to_global=nn.Linear(d,1280,bias=False)
  self.alpha=nn.Parameter(torch.tensor(.1))
  self.bn=nn.BatchNorm1d(1280);self.bn.bias.requires_grad_(False)
  self.classifier=nn.Linear(1280,ncls,bias=False);nn.init.normal_(self.classifier.weight,std=.001)
 def forward(self,x):
  f=self.backbone(x);p=self.p.clamp(1,6)
  g=F.adaptive_avg_pool2d(f.clamp_min(1e-6).pow(p),1).flatten(1).pow(1/p)
  z=grid(self.project(f),6,2)+pe2d(6,2,self.cls.size(-1),f.device,f.dtype)[None]
  t=self.enc(torch.cat([self.cls.expand(len(x),-1,-1),z],dim=1))
  d=g+self.alpha*self.to_global(t[:,0]);return {'descriptor':F.normalize(d,dim=1),'pre_norm':d,'logits':self.classifier(self.bn(d))}
