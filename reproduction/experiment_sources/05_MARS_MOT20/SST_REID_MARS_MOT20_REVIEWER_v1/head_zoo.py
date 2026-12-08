from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

def effb0():
    return models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT).features

class BackBone(nn.Module):
    def __init__(self,need_mid=False):
        super().__init__()
        self.features=effb0()
        self.need_mid=need_mid
    def forward(self,x):
        mid=None
        for i,m in enumerate(self.features):
            x=m(x)
            if i==6: mid=x
        return (x,mid) if self.need_mid else x

class Trans(nn.Module):
    def __init__(self,d=128,depth=2,heads=4,ff=4):
        super().__init__()
        l=nn.TransformerEncoderLayer(d,heads,d*ff,.1,"gelu",batch_first=True,norm_first=True)
        self.e=nn.TransformerEncoder(l,depth)
        self.n=nn.LayerNorm(d)
    def forward(self,x):return self.n(self.e(x))

def pe2d(rows,cols,d,dev,dt):
    assert d%4==0
    q=d//4;om=torch.exp(-math.log(10000.)*torch.arange(q,device=dev,dtype=dt)/max(1,q))
    y=torch.arange(rows,device=dev,dtype=dt)[:,None];x=torch.arange(cols,device=dev,dtype=dt)[:,None]
    p=torch.zeros(rows,cols,d,device=dev,dtype=dt)
    p[:,:,0:q]=torch.sin(y*om)[:,None,:];p[:,:,q:2*q]=torch.cos(y*om)[:,None,:]
    p[:,:,2*q:3*q]=torch.sin(x*om)[None,:,:];p[:,:,3*q:4*q]=torch.cos(x*om)[None,:,:]
    return p.reshape(rows*cols,d)

def grid(feat,r=6,c=2):
    return F.adaptive_avg_pool2d(feat,(r,c)).flatten(2).transpose(1,2)

class HeadBase(nn.Module):
    def __init__(self,ncls,need_mid=False):
        super().__init__();self.backbone=BackBone(need_mid);self.need_mid=need_mid
        self.classifier=None;self.out_dim=None
    def classify(self,d):
        return {"pre_norm":d,"descriptor":F.normalize(d,p=2,dim=1),"logits":self.classifier(self.bn(d))}
    def bb(self,x):
        return self.backbone(x)

class Plain(HeadBase):
    def __init__(self,ncls):
        super().__init__(ncls);self.out_dim=1280;self.bn=nn.BatchNorm1d(1280);self.bn.bias.requires_grad_(False)
        self.classifier=nn.Linear(1280,ncls,bias=False);nn.init.normal_(self.classifier.weight,std=.001)
    def forward(self,x):
        f=self.bb(x);g=F.adaptive_avg_pool2d(f,1).flatten(1);return self.classify(g)

class TokenCore(nn.Module):
    def __init__(self,d=128,depth=2,heads=4,multiscale=False,rows=False,se=False,attnpool=False):
        super().__init__();self.d=d;self.multiscale=multiscale;self.rows=rows;self.attnpool=attnpool
        self.se=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Conv2d(1280,160,1),nn.SiLU(),nn.Conv2d(160,1280,1),nn.Sigmoid()) if se else None
        self.proj=nn.Conv2d(1280,d,1,bias=False)
        self.sem=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(1280,d),nn.SiLU())
        self.tr=Trans(d,depth,heads)
        if attnpool:self.score=nn.Linear(d,1)
    def forward(self,f):
        if self.se is not None:f=f*self.se(f)
        z=self.proj(f)
        if self.rows:
            t=grid(z,6,1)
        else:
            t=grid(z,6,2)
        ngrid=t.shape[1]
        if self.multiscale:t=torch.cat([t,grid(z,3,2)],1)
        s=self.sem(f)[:,None,:]
        t=torch.cat([t,s],1)
        if ngrid==12:
            p=pe2d(6,2,self.d,t.device,t.dtype);t=t.clone();t[:,:12]+=p[None]
        t=self.tr(t)
        if self.attnpool:
            a=torch.softmax(self.score(t),1);v=(a*t).sum(1)
        else:v=t.mean(1)
        return v,t

class A13Control(HeadBase):
    def __init__(self,ncls):
        super().__init__(ncls);d=64
        self.proj=nn.Conv2d(1280,d,1,bias=False)
        self.sem=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(1280,d),nn.SiLU())
        self.tr=Trans(d,2,4);self.gate=nn.Sequential(nn.Linear(d,d),nn.Sigmoid());self.bias=nn.Linear(d,d)
        self.emb=nn.Sequential(nn.LayerNorm(13*d),nn.Linear(13*d,768,bias=False),nn.BatchNorm1d(768))
        self.out_dim=768;self.bn=nn.Identity();self.classifier=nn.Linear(768,ncls,bias=False);nn.init.normal_(self.classifier.weight,std=.001)
    def forward(self,x):
        f=self.bb(x);z=self.proj(f);t=grid(z,6,2);s=self.sem(f)
        t=t*(1+self.gate(s)[:,None,:])+self.bias(s)[:,None,:];t=torch.cat([t,s[:,None,:]],1)
        p=pe2d(6,2,64,t.device,t.dtype);t=t.clone();t[:,:12]+=p[None];t=self.tr(t)
        d=self.emb(t.flatten(1))
        return {"pre_norm":d,"descriptor":F.normalize(d,p=2,dim=1),"logits":self.classifier(d)}

class Residual(HeadBase):
    def __init__(self,ncls,alpha=.1,learn=True,gate=False,d=128,depth=2,multiscale=False,rows=False,se=False,attnpool=False,gem=False):
        super().__init__(ncls);self.core=TokenCore(d,depth,4,multiscale,rows,se,attnpool)
        self.to_global=nn.Linear(d,1280,bias=False);nn.init.zeros_(self.to_global.weight) if alpha==0 else None
        self.alpha=nn.Parameter(torch.tensor(float(alpha))) if learn else float(alpha)
        self.gate=nn.Sequential(nn.Linear(1280,1280),nn.Sigmoid()) if gate else None
        self.gem=gem;self.p=nn.Parameter(torch.tensor(3.0)) if gem else None
        self.out_dim=1280;self.bn=nn.BatchNorm1d(1280);self.bn.bias.requires_grad_(False)
        self.classifier=nn.Linear(1280,ncls,bias=False);nn.init.normal_(self.classifier.weight,std=.001)
    def global_pool(self,f):
        if not self.gem:return F.adaptive_avg_pool2d(f,1).flatten(1)
        p=self.p.clamp(1.,6.);return F.adaptive_avg_pool2d(f.clamp_min(1e-6).pow(p),1).flatten(1).pow(1./p)
    def forward(self,x):
        f=self.bb(x);g=self.global_pool(f);v,_=self.core(f);r=self.to_global(v)
        if self.gate is not None:r=r*self.gate(g)
        a=self.alpha if torch.is_tensor(self.alpha) else self.alpha
        return self.classify(g+a*r)

class GlobalQuery(HeadBase):
    def __init__(self,ncls):
        super().__init__(ncls);d=160;self.p=nn.Conv2d(1280,d,1,bias=False);self.g=nn.Linear(1280,d)
        self.tr=Trans(d,3,5);self.out=nn.Linear(d,1280,bias=False);nn.init.zeros_(self.out.weight)
        self.alpha=nn.Parameter(torch.tensor(.1));self.out_dim=1280;self.bn=nn.BatchNorm1d(1280);self.bn.bias.requires_grad_(False)
        self.classifier=nn.Linear(1280,ncls,bias=False);nn.init.normal_(self.classifier.weight,std=.001)
    def forward(self,x):
        f=self.bb(x);raw=F.adaptive_avg_pool2d(f,1).flatten(1);t=grid(self.p(f),6,2);q=self.g(raw)[:,None,:]
        p=pe2d(6,2,160,t.device,t.dtype);t=t+p[None];z=self.tr(torch.cat([q,t],1));d=raw+self.alpha*self.out(z[:,0])
        return self.classify(d)

class DualConcat(HeadBase):
    def __init__(self,ncls):
        super().__init__(ncls);self.core=TokenCore(128,2,4);self.lp=nn.Linear(128,256,bias=False)
        self.scale=nn.Parameter(torch.tensor(.25));self.out_dim=1536;self.bn=nn.BatchNorm1d(1536);self.bn.bias.requires_grad_(False)
        self.classifier=nn.Linear(1536,ncls,bias=False);nn.init.normal_(self.classifier.weight,std=.001)
    def forward(self,x):
        f=self.bb(x);g=F.adaptive_avg_pool2d(f,1).flatten(1);v,_=self.core(f);d=torch.cat([g,self.scale*self.lp(v)],1);return self.classify(d)

class MidLate(HeadBase):
    def __init__(self,ncls):
        super().__init__(ncls,True)
        # EfficientNet-B0 feature index 6 has 192 channels in torchvision.
        self.midp=nn.Conv2d(192,128,1,bias=False);self.latep=nn.Conv2d(1280,128,1,bias=False)
        self.sem=nn.Linear(1280,128);self.tr=Trans(128,2,4);self.out=nn.Linear(128,1280,bias=False)
        self.alpha=nn.Parameter(torch.tensor(.1));self.out_dim=1280;self.bn=nn.BatchNorm1d(1280);self.bn.bias.requires_grad_(False)
        self.classifier=nn.Linear(1280,ncls,bias=False);nn.init.normal_(self.classifier.weight,std=.001)
    def forward(self,x):
        f,m=self.bb(x);g=F.adaptive_avg_pool2d(f,1).flatten(1)
        a=grid(self.latep(f),6,2);b=grid(self.midp(m),6,2);t=a+b
        t=t+pe2d(6,2,128,t.device,t.dtype)[None];s=self.sem(g)[:,None,:];z=self.tr(torch.cat([s,t],1))
        return self.classify(g+self.alpha*self.out(z.mean(1)))

class GridStrip(HeadBase):
    def __init__(self,ncls):
        super().__init__(ncls);self.p=nn.Conv2d(1280,128,1,bias=False);self.sem=nn.Linear(1280,128);self.tr=Trans(128,2,4)
        self.out=nn.Linear(128,1280,bias=False);self.alpha=nn.Parameter(torch.tensor(.1))
        self.out_dim=1280;self.bn=nn.BatchNorm1d(1280);self.bn.bias.requires_grad_(False);self.classifier=nn.Linear(1280,ncls,bias=False)
    def forward(self,x):
        f=self.bb(x);g=F.adaptive_avg_pool2d(f,1).flatten(1);z=self.p(f)
        a=grid(z,6,2)+pe2d(6,2,128,z.device,z.dtype)[None];b=grid(z,6,1);s=self.sem(g)[:,None,:]
        t=self.tr(torch.cat([s,a,b],1));return self.classify(g+self.alpha*self.out(t.mean(1)))

class WideResidual(Residual):
    def __init__(self,ncls):super().__init__(ncls,.1,True,False,256,3,True,False,False,True,False)

CANDIDATES={
"H00_plain_avg":lambda n:Plain(n),
"H01_A13_token_only_control":lambda n:A13Control(n),
"H02_residual_alpha01":lambda n:Residual(n,.1,True),
"H03_residual_rezero":lambda n:Residual(n,0.,True),
"H04_gated_residual":lambda n:Residual(n,.1,True,True),
"H05_global_query_transformer":lambda n:GlobalQuery(n),
"H06_dual_concat":lambda n:DualConcat(n),
"H07_rowpart_residual":lambda n:Residual(n,.1,True,False,128,2,False,True),
"H08_multiscale_residual":lambda n:Residual(n,.1,True,False,128,2,True),
"H09_midlate_residual":lambda n:MidLate(n),
"H10_grid_strip_residual":lambda n:GridStrip(n),
"H11_se_residual":lambda n:Residual(n,.1,True,False,128,2,False,False,True),
"H12_attnpool_residual":lambda n:Residual(n,.1,True,False,128,2,False,False,False,True),
"H13_gem_residual":lambda n:Residual(n,.1,True,False,128,2,False,False,False,False,True),
"H14_wide_residual":lambda n:WideResidual(n),
}
def build_head(name,ncls):return CANDIDATES[name](ncls)
