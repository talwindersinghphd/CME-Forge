"""RIFE motion blocks with source-brightness transport and no synthesis UNet."""
import torch
from .model import SignedRIFE,GAIN
from .normalization import physical,normalize
from .rife_signed.operators import warp,sampled_support
from .geometry import warp_radiance

class TransportRIFE(SignedRIFE):
 def __init__(self,pretrained=True):
  super().__init__(pretrained)
  for name,p in self.named_parameters():p.requires_grad_(name.startswith(('net.block0.','net.block1.','net.block2.')))
 def motion(self,left,right,alpha):
  a=.5+GAIN*left;b=.5+GAIN*right;img0=a.repeat(1,3,1,1);img1=b.repeat(1,3,1,1);time=torch.ones_like(left)*alpha.reshape(-1,1,1,1);w0,w1=img0,img1;flow=None;mask=None
  for block,scale in zip([self.net.block0,self.net.block1,self.net.block2],[4,2,1]):
   if flow is None:flow,mask=block(torch.cat([img0,img1,time],1),None,scale)
   else:
    df,dm=block(torch.cat([img0,img1,time,w0,w1,mask],1),flow,scale);flow=flow+df;mask=mask+dm
   w0=warp(img0,flow[:,:2]);w1=warp(img1,flow[:,2:])
  return flow,torch.sigmoid(mask)
 def forward(self,t):
  # No target, target mask, catalogue PA, width or heights are accessed here.
  l,r,a=t['left'],t['right'],t['alpha'];assert bool(((a>0)&(a<1)).all());flow,blend=self.motion(l,r,a);ml=sampled_support(t['left_valid'],flow[:,:2]);mr=sampled_support(t['right_valid'],flow[:,2:]);den=blend*ml+(1-blend)*mr
  # Input brightness is already zero where invalid. Do not multiply warped
  # brightness by support again: that would count a partial mask twice.
  value=(blend*warp_radiance(physical(t,l),flow[:,:2])+(1-blend)*warp_radiance(physical(t,r),flow[:,2:]))/den.clamp_min(1e-6);fallback=(1-a[:,None,None,None])*physical(t,l)+a[:,None,None,None]*physical(t,r);value=torch.where(den>.01,value,fallback)
  return {'image':normalize(t,value),'flow':flow,'blend':blend,'support':den,'physical_msb':value}
