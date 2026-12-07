"""Periodic-angle, zero-supported radial sampling for physical brightness."""
import torch
from .rife_signed.operators import sample_cylinder

def warp_radiance(value,flow):
 h,w=value.shape[-2:];yy,xx=torch.meshgrid(torch.arange(h,device=flow.device,dtype=flow.dtype),torch.arange(w,device=flow.device,dtype=flow.dtype),indexing='ij');return sample_cylinder(value,xx[None]+flow[:,0],yy[None]+flow[:,1],radial_padding='zeros')
