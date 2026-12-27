# SPDX-License-Identifier: AGPL-3.0-only
"""R8 G11 original PyTorch modules and numeric weight loader. CPU by default."""
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

L,H,W=18,40,64

def block(a,b,k=3,s=1):
 return nn.Sequential(nn.Conv2d(a,b,k,s,k//2,bias=False),nn.BatchNorm2d(b),nn.SiLU())

class Res(nn.Module):
 def __init__(self,n):
  super().__init__();self.net=nn.Sequential(block(n,n),nn.Conv2d(n,n,3,1,1,bias=False),nn.BatchNorm2d(n))
 def forward(self,x):return F.silu(self.net(x)+x)

class GlyphNet(nn.Module):
 def __init__(self):
  super().__init__()
  self.cnn=nn.Sequential(block(3,16,5,2),block(16,24,3,2),Res(24),block(24,48,3,2),Res(48),block(48,64,3,2),nn.Flatten(),nn.Linear(64*3*4,96),nn.LayerNorm(96),nn.SiLU())
  self.read=nn.Linear(96,6)
  self.temporal=nn.Sequential(nn.Conv1d(96+9,96,3,padding=1,bias=False),nn.BatchNorm1d(96),nn.SiLU(),nn.Dropout(.12),nn.Conv1d(96,80,3,padding=1,bias=False),nn.BatchNorm1d(80),nn.SiLU())
  self.match=nn.Sequential(nn.Linear(80,48),nn.SiLU(),nn.Linear(48,1))
  self.vote=nn.Sequential(nn.Dropout(.13),nn.Linear(176,96),nn.LayerNorm(96),nn.SiLU(),nn.Dropout(.12),nn.Linear(96,6))
 def forward(self,seq,ctx):
  x=seq.reshape(-1,H,W,3).permute(0,3,1,2)
  z=self.cnn((x-.5)*2.).reshape(-1,L,96)
  glyph=self.read(z);h=self.temporal(torch.cat([z,ctx],2).transpose(1,2)).transpose(1,2)
  raw=self.match(h).squeeze(2)-14*(1-ctx[:,:,1])
  w=raw.float().softmax(1).unsqueeze(2)
  vote=self.vote((torch.cat([h,z],2)*w).sum(1))
  return vote,glyph,raw

class Assign(GlyphNet):
 def __init__(self,v):
  super().__init__()
  self.variant=v
  self.adjust=nn.Sequential(nn.Conv1d(30,40,3,padding=1),nn.SiLU(),nn.Conv1d(40,24,3,padding=1),nn.SiLU(),nn.Conv1d(24,1,1))
  nn.init.zeros_(self.adjust[-1].weight);nn.init.zeros_(self.adjust[-1].bias)
 def forward(self,seq,ctx):
  x=seq.reshape(-1,H,W,3).permute(0,3,1,2)
  z=self.cnn((x-.5)*2.).reshape(-1,L,96)
  glyph=self.read(z);h=self.temporal(torch.cat([z,ctx],2).transpose(1,2)).transpose(1,2)
  s=glyph.float().softmax(-1)
  t=ctx[:,:,0];prev=ctx[:,:,3];nxt=ctx[:,:,4];tail=ctx[:,:,5];touch=ctx[:,:,6];hold=ctx[:,:,7]
  early=t-.078;late=t-.177;miss=t-(.232+.154*touch-.115*hold)
  valid=ctx[:,:,1]
  # Treat lead-in and departure as competing signals at the same screen position.
  pre=torch.cat([s[:,:1],s[:,:1],s[:,:-2]],1)
  post=torch.cat([s[:,2:],s[:,-1:],s[:,-1:]],1)
  dt=torch.stack([early/.10,late/.14,miss/.12,prev*4,nxt*4,(t+prev)*5,(nxt-t)*5,tail,touch,hold,ctx[:,:,8],valid],2).clamp(-5,5)
  inputs=torch.cat([s,s-pre,post-s,dt],2)
  corr=self.adjust(inputs.transpose(1,2)).squeeze(1)
  # Bounded timing priors affect attention, not a posterior override.
  prev_ok=torch.sigmoid(24*(t+prev-.164));next_ok=torch.sigmoid(28*(nxt-t+.010))
  weight=(1.-tail)*(.63+.37*(1.-touch))
  center=(s[:,:,0]+s[:,:,1])*(early/.094)**2+(s[:,:,2]+s[:,:,3])*((t-.095)/.127)**2+s[:,:,4]*(miss/.093)**2
  pri=-center.clamp(0,6)*(.19+.06*self.variant)+.58*(prev_ok+next_ok-2.)
  raw=self.match(h).squeeze(2).float()+weight*pri+corr.float()-14*(1.-valid)
  w=raw.softmax(1).unsqueeze(2)
  vote=self.vote((torch.cat([h,z],2)*w).sum(1))
  return vote,glyph,raw

class Contour(Assign):
 def __init__(self,v):
  super().__init__(v)
  # Explicit horizontal layout for the difference between a short and long word.
  self.strip=nn.Sequential(block(6,16,3,2),block(16,24,3,2),Res(24),block(24,32,3,2),nn.Flatten(),nn.Linear(32*3*7,64),nn.LayerNorm(64),nn.SiLU(),nn.Dropout(.12))
  self.letters=nn.Linear(64,6)
  self.shape=nn.Sequential(nn.Linear(64+6,48),nn.SiLU(),nn.Linear(48,6))
  for head in [self.letters,self.shape[-1]]:
   nn.init.zeros_(head.weight);nn.init.zeros_(head.bias)
 def forward(self,seq,ctx):
  v,g,s=super().forward(seq,ctx)
  band=seq[:,:,7:31,4:60].reshape(-1,24,56,3)
  lum=band.mean(3)
  # Local features tolerate bright reflections, colored timing and thin white outlines.
  edge=lum-F.avg_pool2d(lum[:,None],5,1,2,count_include_pad=False).squeeze(1)
  center=band-lum[:,:,:,None]
  chrom=band.amax(3)-band.amin(3)
  mid=(lum-.42)
  z=self.strip(torch.cat([center*3.,torch.stack([chrom*1.6,edge*5.,mid*2.],3)],3).permute(0,3,1,2)).reshape(-1,L,64)
  delta=self.letters(z).float()
  g=g.float()+delta
  alph=s.float().softmax(1).unsqueeze(-1)
  q=self.shape(torch.cat([z,g.detach().softmax(-1)],2)).float()
  return v.float()+(q*alph).sum(1),g,s


def load(name):
    if name not in {stage+'-'+str(i) for stage in ('anchors','field','lesson','passage','relay') for i in range(2)}:
        raise ValueError('Unknown R8 model')
    net=Contour(int(name[-1]))
    with np.load(Path(__file__).resolve().parent/'parameters'/(name+'.npz'),allow_pickle=False) as tensors:
        net.load_state_dict({k:torch.from_numpy(v) for k,v in tensors.items()},strict=True)
    return net.eval()
