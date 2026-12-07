"""Reference-only normalization; no study database or hidden targets."""
import math,warnings
import numpy as np
from scipy.ndimage import median_filter

def reference_profiles(base,valid):
 a=np.where(valid,base,np.nan);good=valid&np.roll(valid,1,1)&np.roll(valid,-1,1);second=base-.5*(np.roll(base,1,1)+np.roll(base,-1,1))
 with warnings.catch_warnings():
  warnings.simplefilter('ignore',RuntimeWarning);rad=np.nanmedian(a,axis=1);d=np.where(good,second,np.nan);center=np.nanmedian(d,axis=1);noise=1.4826*np.nanmedian(np.abs(d-center[:,None]),axis=1)/math.sqrt(1.5)
 ix=np.arange(base.shape[0]);okay=np.isfinite(rad)&np.isfinite(noise)
 if okay.sum()<base.shape[0]*.8:raise ValueError('reference_has_insufficient_radial_support')
 rad=np.interp(ix,ix[okay],rad[okay]);noise=np.interp(ix,ix[okay],noise[okay]);floor=max(float(np.median(np.abs(rad)))*1e-6,np.finfo(np.float32).tiny)
 scale=np.maximum.reduce([noise,.003*np.abs(rad),np.full_like(noise,floor)]);scale=median_filter(scale,size=11,mode='nearest')
 return {'scale_msb':scale.astype(np.float32),'reference_radial_median_msb':rad.astype(np.float32),'reference_noise_msb':noise.astype(np.float32)}

C=float(np.arcsinh(10))

def physical(t,z):
    import torch
    return torch.sinh(z*C)*torch.as_tensor(t['profile'],device=z.device,dtype=z.dtype)[None,None,:,None]

def normalize(t,p):
    import torch
    return torch.asinh(p/torch.as_tensor(t['profile'],device=p.device,dtype=p.dtype)[None,None,:,None])/C
