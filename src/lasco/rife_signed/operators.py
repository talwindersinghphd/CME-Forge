"""Periodic angular columns; ordinary nonperiodic radial rows."""
import math
import torch
from torch import nn as original_nn
from torch.nn import functional as original_F


def wrap_pad(x,padding):
    return torch.cat((x[...,-padding:],x,x[...,:padding]),dim=-1) if padding else x


class Conv2d(original_nn.Conv2d):
    def forward(self,x):
        py,px=self.padding
        if self.padding_mode!='zeros':raise ValueError('Only explicit radial-zero/angular-circular padding supported')
        return original_F.conv2d(wrap_pad(x,px),self.weight,self.bias,self.stride,(py,0),self.dilation,self.groups)


class ConvTranspose2d(original_nn.ConvTranspose2d):
    def forward(self,x,output_size=None):
        if output_size is not None:raise ValueError('Explicit output_size is outside this copied architecture')
        q=math.ceil((self.kernel_size[1]-1-self.padding[1])/self.stride[1])
        result=original_F.conv_transpose2d(wrap_pad(x,q),self.weight,self.bias,self.stride,self.padding,self.output_padding,self.groups,self.dilation)
        crop=q*self.stride[1]
        return result[...,crop:-crop] if crop else result


def bilinear(value,ix,iy,fx,fy,radial_padding):
    """Pixel-space interpolation avoids normalized-grid roundoff at the seam."""
    b,c,h,w=value.shape;oh,ow=ix.shape[-2:];flat=value.reshape(b,c,h*w)
    def donor(dx,dy):
        x=torch.remainder(ix+dx,w);y=iy+dy
        index=(y.clamp(0,h-1)*w+x).reshape(b,1,-1).expand(-1,c,-1)
        result=torch.gather(flat,2,index).reshape(b,c,oh,ow)
        if radial_padding=='zeros':result=result*((y>=0)&(y<h))[:,None]
        return result
    fx=fx[:,None];fy=fy[:,None]
    return (donor(0,0)*(1-fx)+donor(1,0)*fx)*(1-fy)+(donor(0,1)*(1-fx)+donor(1,1)*fx)*fy


def sample_cylinder(value,x,y,radial_padding='border'):
    ix=x.floor();iy=y.floor()
    return bilinear(value,ix.long(),iy.long(),x-ix,y-iy,radial_padding)


def warp(value,flow):
    h,w=value.shape[-2:]
    yy,xx=torch.meshgrid(torch.arange(h,device=flow.device),torch.arange(w,device=flow.device),indexing='ij')
    dx,dy=flow[:,0].floor(),flow[:,1].floor()
    return bilinear(value,xx[None]+dx.long(),yy[None]+dy.long(),flow[:,0]-dx,flow[:,1]-dy,'border')


def sampled_support(mask,flow):
    h,w=mask.shape[-2:]
    yy,xx=torch.meshgrid(torch.arange(h,device=flow.device),torch.arange(w,device=flow.device),indexing='ij')
    dx,dy=flow[:,0].floor(),flow[:,1].floor()
    return bilinear(mask.float(),xx[None]+dx.long(),yy[None]+dy.long(),flow[:,0]-dx,flow[:,1]-dy,'zeros')


def interpolate(value,size=None,scale_factor=None,mode='bilinear',align_corners=False,recompute_scale_factor=None,**kwargs):
    if mode!='bilinear' or align_corners not in (False,None) or kwargs:raise ValueError('This RIFE copy requires half-pixel bilinear cylindrical resizing')
    h,w=value.shape[-2:]
    if size is None:
        sy,sx=scale_factor if isinstance(scale_factor,(tuple,list)) else (scale_factor,scale_factor)
        oh,ow=int(h*sy),int(w*sx)
    else:oh,ow=size if isinstance(size,(tuple,list)) else (size,size)
    yy=(torch.arange(oh,device=value.device,dtype=value.dtype)+.5)*h/oh-.5
    xx=(torch.arange(ow,device=value.device,dtype=value.dtype)+.5)*w/ow-.5
    y,x=torch.meshgrid(yy,xx,indexing='ij')
    return sample_cylinder(value,x[None].expand(value.shape[0],-1,-1),y[None].expand(value.shape[0],-1,-1),'border')


class NeuralProxy:
    Conv2d=Conv2d
    ConvTranspose2d=ConvTranspose2d
    def __getattr__(self,name):return getattr(original_nn,name)


class FunctionalProxy:
    interpolate=staticmethod(interpolate)
    def __getattr__(self,name):return getattr(original_F,name)


neural=NeuralProxy()
functional=FunctionalProxy()
