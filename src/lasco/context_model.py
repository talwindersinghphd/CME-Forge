"""Optional outside-gap context refines flow and blend, never image pixels."""
import torch
from torch import nn
from torch.nn import functional as F
from .rife_signed.operators import Conv2d,interpolate,sampled_support
from .transport import TransportRIFE
from .geometry import warp_radiance
from .normalization import physical,normalize

def render(t,flow,blend):
 l,r=t['left'],t['right'];a=t['alpha'][:,None,None,None];ml=sampled_support(t['left_valid'],flow[:,:2]);mr=sampled_support(t['right_valid'],flow[:,2:]);den=blend*ml+(1-blend)*mr;value=(blend*warp_radiance(physical(t,l),flow[:,:2])+(1-blend)*warp_radiance(physical(t,r),flow[:,2:]))/den.clamp_min(1e-6);value=torch.where(den>.01,value,(1-a)*physical(t,l)+a*physical(t,r));return {'image':normalize(t,value),'physical_msb':value,'flow':flow,'blend':blend,'support':den}

class ContextTransport(TransportRIFE):
 def __init__(self,pretrained=False):
  super().__init__(pretrained)
  for p in self.parameters():p.requires_grad_(False)
  def conv(a,b,stride=1):return nn.Sequential(Conv2d(a,b,3,stride,1),nn.LeakyReLU(.1))
  self.refiner=nn.Sequential(conv(19,32),conv(32,48,2),conv(48,64),conv(64,64,2),conv(64,64),conv(64,32),Conv2d(32,5,3,1,1));nn.init.zeros_(self.refiner[-1].weight);nn.init.zeros_(self.refiner[-1].bias)
 def configure_joint_training(self):
  for name,p in self.named_parameters():p.requires_grad_(name.startswith(('net.block0.','net.block1.','net.block2.','refiner.')))
 def contextual_motion(self,t,disable_context=False):
  flow,b=self.motion(t['left'],t['right'],t['alpha'])
  l,r=t['left'],t['right'];ct=t['context_time'];p,n,pm,nm=t['previous'],t['following'],t['previous_valid'],t['following_valid']
  if disable_context:p,n=l,r;pm,nm=torch.zeros_like(l),torch.zeros_like(r);ct=ct.clone();ct[:,1:]=0
  # Train-time context dropout leaves only the two bounding observations.
  elif self.training:
   keep=(torch.rand(1,1,1,1,device=l.device)>.2).to(l.dtype).expand(l.shape[0],-1,-1,-1);p=keep*p+(1-keep)*l;n=keep*n+(1-keep)*r;pm=pm*keep;nm=nm*keep;ct=torch.cat([ct[:,:1],ct[:,1:]*keep[:,0,0,0,None]],1)
  scalars=torch.cat([t['alpha'][:,None],ct],1)[:,:,None,None].expand(-1,-1,*l.shape[-2:]);features=torch.cat([p,l,r,n,pm,t['left_valid'],t['right_valid'],nm,flow/32,b,scalars],1)
  low=F.avg_pool2d(features,4);delta=interpolate(self.refiner(low),size=l.shape[-2:]);gate=4*t['alpha'][:,None,None,None]*(1-t['alpha'][:,None,None,None]);scale=l.new_tensor([16.,64.,16.,64.])[None,:,None,None];flow=flow+gate*torch.tanh(delta[:,:4])*scale;logit=torch.logit(b.clamp(1e-5,1-1e-5));b=torch.sigmoid(logit+gate*2*torch.tanh(delta[:,4:]));return flow,b
 def forward(self,t,disable_context=False):
  flow,b=self.contextual_motion(t,disable_context);return render(t,flow,b)

def average_cylindrical_flows(a,b):
 # Angle displacements separated by a whole revolution name the same donor.
 # Align those branches before averaging; radius is always ordinary linear.
 mean=.5*(a+b);w=a.shape[-1];x=a[:,[0,2]];y=b[:,[0,2]];delta=torch.remainder(y-x+w/2,w)-w/2;wrapped=torch.remainder(x+.5*delta+w/2,w)-w/2;angular=torch.where((y-x).abs()>w/2,wrapped,.5*(x+y));return torch.cat([angular[:,:1],mean[:,1:2],angular[:,1:2],mean[:,3:4]],1)

def source_safe_prediction(net,t,symmetric=False,disable_context=False):
 # Only source fields enter motion; hidden targets/masks are never consulted.
 if isinstance(net,ContextTransport):flow,b=net.contextual_motion(t,disable_context)
 else:flow,b=net.motion(t['left'],t['right'],t['alpha'])
 if symmetric:
  reverse={**t,'left':t['right'],'right':t['left'],'left_valid':t['right_valid'],'right_valid':t['left_valid'],'alpha':1-t['alpha']}
  if 'previous' in t:
   reverse.update(previous=t['following'],following=t['previous'],previous_valid=t['following_valid'],following_valid=t['previous_valid']);ct=t['context_time'];reverse['context_time']=ct[:,[0,2,1,4,3]]
  if isinstance(net,ContextTransport):rf,rb=net.contextual_motion(reverse,disable_context)
  else:rf,rb=net.motion(reverse['left'],reverse['right'],reverse['alpha'])
  flow=average_cylindrical_flows(flow,rf[:,[2,3,0,1]]);b=.5*(b+1-rb)
 assert bool(((t['alpha']>=0)&(t['alpha']<=1)).all())
 out=render(t,flow,b);start=(t['alpha']==0)[:,None,None,None];end=(t['alpha']==1)[:,None,None,None];out['image']=torch.where(start,t['left'],torch.where(end,t['right'],out['image']));out['physical_msb']=torch.where(start,physical(t,t['left']),torch.where(end,physical(t,t['right']),out['physical_msb']));out['support']=torch.where(start,t['left_valid'],torch.where(end,t['right_valid'],out['support']));out['flow']=torch.where(start|end,torch.zeros_like(flow),flow);out['blend']=torch.where(start,torch.ones_like(b),torch.where(end,torch.zeros_like(b),b));return out
