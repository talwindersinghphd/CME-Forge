"""Training-matched radiometry, clock correction, support and polar registration.
Only inference preparation is included; there is no training database access.
"""
from pathlib import Path
from datetime import datetime,date,timedelta,timezone
from functools import lru_cache
import contextlib,gzip,json,math,re,warnings
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS,FITSFixedWarning
from scipy.ndimage import map_coordinates,binary_erosion,binary_dilation
from .reference_math.imagery import observation_time
from .reference_math.lasco_calibration import calibrate_photometry,parse_exposure_table,native_geometry
from .reference_math.lasco_astrometry import LascoClock,LascoPointing,corrected_parameters
from .reference_math.lasco_spatial import occulter_center,warp_lasco
from .reference_math.lasco_wcs import corrected_header
from .native import nominal_solar_radius,source_nominal_rectification,control_exposure_replay
from .assets import calibration_assets as assets
from . import provisional

def table(camera,day):
    raise ValueError('Exposure table provider has not been configured')

POLICY={'version':'clean_base_difference_v1','units':'MSB (mean solar brightness)','grid':'polar_tangent_plane_Rsun','shape':[512,1024],'radius_edges_Rsun':{'C2':[2.2,6.0],'C3':[4.2,30.0]},'PA_degrees':'0=north; increases eastwards; [0,360) periodic, no duplicated endpoint','radial_grid':'bin centers; nonperiodic','interpolation':'one bilinear native-to-common-grid resampling after source optical calibration','native_invalid_edge_erosion_pixels':2,'minimum_polar_valid_fraction':.65,'storage':'FITS GZIP_2 float32 with quantize_level=0; bit-exact round-trip checked','originals_retained':True,'hard_thresholds_on_CME_signal':False,'raw_scope':'full native 1024, post-2005 qualified clock, in-date stellar pointing, daily exposure factor; no guessed calibration','archive_scope':'published MSB with exposure/calibration/optics/pointing lineage and zero missing telemetry','fuzzy_gap_fill':False,'minimum_free_bytes':100_000_000_000,'normalization':'reference_only_radial_profile_asinh_v1; no hidden targets or sequence percentiles','base':'up to three observed pre-event references, robust median with explicit identities','absolute_independent_photometry_validation':False}

def exposure_provenance(h):
 hist='\n'.join(str(v) for v in h.get('HISTORY',[]));m=re.search(r'(?:get_exp_factor\.pro[^\n]*?|%H%[^\n]*?),\s*([\d.eE+\-]+),\s*Nreg=\s*(\d+),\s*Sig=\s*([\d.eE+\-]+)',hist)
 if not m:
  m=re.search(r'([\d.eE+\-]+),\s*Nreg=\s*(\d+),\s*Sig=\s*([\d.eE+\-]+)',hist)
 if not m:raise ValueError('archive_exposure_correction_lineage_unavailable')
 factor,nreg,sigma=float(m[1]),int(m[2]),float(m[3])
 if not .5<factor<2 or nreg in [0,97] or not math.isfinite(sigma) or 'NO EXPOSURE CORRECTION' in hist:raise ValueError('archive_exposure_fallback_unqualified')
 return {'factor':factor,'nregion':nreg,'sigma':sigma,'source':'literal archived HISTORY; no second exposure correction'},hist

def gate(row,h):
 cam=row['camera'];level=float(h.get('LEVEL',0));shape=(int(h.get('NAXIS2',0)),int(h.get('NAXIS1',0)))
 if h.get('INSTRUME')!='LASCO' or h.get('DETECTOR')!=cam:raise ValueError('instrument_detector_mismatch')
 if (str(h.get('FILTER','')).strip(),str(h.get('POLAR','')).strip())!=(('Orange' if cam=='C2' else 'Clear'),'Clear'):raise ValueError('unsupported_filter_or_polarizer')
 if shape not in [(1024,1024),(512,512)] or tuple(int(h.get(k,-1)) for k in ['R1COL','R2COL','R1ROW','R2ROW'])!=(20,1043,1,1024):raise ValueError('subfield_or_unsupported_sampling')
 if not math.isfinite(float(h.get('EXPTIME',0))) or float(h['EXPTIME'])<=0:raise ValueError('invalid_exposure')
 if level>=1:
  if level!=1 or str(h.get('BUNIT','')).upper()!='MSB':raise ValueError('archive_not_Level1_MSB')
  if int(h.get('NMISSING',-1))!=0 or str(h.get('MISSLIST','')).strip().lower() not in ['none','']:raise ValueError('archive_missing_or_filled_telemetry')
  exp,hist=exposure_provenance(h)
  if not re.search(r'Bias\s*\(',hist) or not (re.search(r'c[23]_calfactor',hist,re.I) or (re.search(r'%H%:\s*[\d.eE+\-]+',hist) and 'c3vig_' in hist and 'C3ramp.fts' in hist)) or not re.search(r'distort|warp',hist,re.I) or not re.search(r'adj.*xyr|xyr.*med',hist,re.I):raise ValueError('archive_calibration_or_stellar_lineage_incomplete')
  if str(h.get('CTYPE1','')).strip() not in ['HPLN-TAN','ARCSEC'] or str(h.get('CTYPE2','')).strip() not in ['HPLT-TAN','ARCSEC']:raise ValueError('unsupported_archive_WCS')
  for k in ['CRPIX1','CRPIX2','CDELT1','CDELT2','CROTA2','RSUN']:
   if not math.isfinite(float(h.get(k,float('nan')))):raise ValueError('missing_nonfinite_geometry_'+k)
  fac=1024/shape[0];expected=(11.9 if cam=='C2' else 56)*fac
  if any(abs(abs(float(h[k]))/expected-1)>.01 for k in ['CDELT1','CDELT2']) or not 900<float(h['RSUN'])<1050:raise ValueError('unsupported_plate_scale_or_Rsun')
  if any(abs(float(h.get(k,0)))>1e-8 for k in ['CRVAL1','CRVAL2']):raise ValueError('nonzero_WCS_reference_requires_adapter')
  if int(h.get('DATASAT',-1))<0 or int(h.get('NSATMIN',-1))<0:raise ValueError('archive_saturation_metadata_unavailable')
  for count,limit in [('DATASAT','DSATVAL'),('NSATMIN','DSATMIN')]:
   if int(h.get(count,0))>0 and not math.isfinite(float(h.get(limit,float('nan')))):raise ValueError('archive_clipping_limit_unavailable')
 else:
  native_geometry(h,shape)
  if shape!=(1024,1024):raise ValueError('raw_summed_mode_not_overlap_qualified')
  instant=observation_time(h)
  if instant<datetime(2005,12,2,tzinfo=timezone.utc):raise ValueError('raw_early_clock_not_qualified_in_this_recipe')
  # Exposures after the published pointing/clock tables use provisional estimates (see provisional).
  sat=float(h.get('DATASAT',-1))
  if not math.isfinite(sat) or not 0<=sat<.01:raise ValueError('raw_unknown_or_excessive_fractional_saturation')
 return 'archive_Level1' if level>=1 else 'local_level05'

def read_image(path):
 with contextlib.ExitStack() as stack:
  s=stack.enter_context(Path(path).open('rb'))
  for _ in range(4):
   magic=s.read(2);s.seek(0)
   if magic!=b'\x1f\x8b':break
   s=stack.enter_context(gzip.GzipFile(fileobj=s,mode='rb'))
  with fits.open(s,memmap=False) as f:
   h=f[0].header.copy();a=f[0].data.copy() # BSCALE/BZERO applied exactly once by Astropy
 return a,h

def native_calibration(raw,h,override=None):
 a=assets();cam=h['DETECTOR'];t,ts,exposure_note=provisional.exposure_table(h,table)
 if override:t=control_exposure_replay(t,str(h['FILENAME']).strip(),override)
 kwargs={} if cam=='C2' else {'ramp':a['maps']['C3_ramp'],'mask':a['maps']['C3_mask'],'apply_mask':False}
 v,m,photo=calibrate_photometry(raw,h,t,a['maps']['C2_inverse_vignetting' if cam=='C2' else 'C3_vignette'],**kwargs)
 sat=float(h.get('DATASAT',-1));satmask=np.zeros(raw.shape,bool)
 if not math.isfinite(sat) or not 0<=sat<.01:raise ValueError('raw_saturation_unqualified')
 if sat>0:
  count=max(1,math.ceil(sat*raw.size));threshold=np.partition(raw.ravel(),raw.size-count)[raw.size-count];satmask=binary_dilation(raw>=threshold,iterations=1);m &=~satmask
 center,cm=occulter_center(h,a['occulter_c2'],a['occulter_c3']);v,m,opt=warp_lasco(v,h,m,center,output_mask=None if cam=='C2' else a['maps']['C3_mask']>=1)
 if cam=='C3':v=np.where(m,v*a['maps']['C3_mask'],np.nan).astype(np.float32)
 return v,m,{'photometry':photo,'optics':opt,'occulter_center':cm,'exposure_table':ts,'raw_fractional_DATASAT':sat,'raw_saturation_pixels_masked':int(satmask.sum()),'archive_parameter_control':override}

def calibrate_raw(raw,h,override=None):
 h,time_note=provisional.definitive_times(h) # quicklook stream: definitive clock origin
 v,m,cal=native_calibration(raw,h,override);a=assets();cam=h['DETECTOR']
 p,notes=provisional.corrected_parameters(h,a['clock'],a['pointings'][cam])
 notes=[n for n in [time_note,cal['photometry']['exposure_correction'].get('provisional')] if n]+notes
 if not p['pointing_parameters_usable_for_next_stage']:raise ValueError('unqualified_stellar_pointing')
 v,m,rh,rp,rect=source_nominal_rectification(v,m,h,p);oh,wmeta=corrected_header(rh,raw.shape,rp);start=observation_time(oh);oh['RSUN']=nominal_solar_radius(start);oh['EXPTIME']=cal['photometry']['corrected_exposure_seconds']
 return v,m,oh,{**cal,'astrometry':p,'rectification':rect,'WCS':wmeta,'provisional':notes,'provisional_version':provisional.VERSION if notes else None}

def archive_native(values,h):
 m=np.isfinite(values)&(values!=0)
 if 'BLANK' in h:m &=values!=float(h['BLANK'])*float(h.get('BSCALE',1))+float(h.get('BZERO',0))
 if int(h.get('DATASAT',0))>0:m &=values<float(h['DSATVAL'])*(1-1e-6)
 if int(h.get('NSATMIN',0))>0:m &=values>float(h['DSATMIN'])*(1+1e-6)
 # Published arrays already include their exposure, optical and nominal roll processing.
 exp,hist=exposure_provenance(h);out=h.copy()
 legacy=str(h['CTYPE1']).strip()=='ARCSEC'
 if legacy:
  out['CTYPE1']='HPLN-TAN';out['CTYPE2']='HPLT-TAN';out['CUNIT1']='arcsec';out['CUNIT2']='arcsec'
 return values.astype(np.float32),m,out,{'calibration':'published_archive_MSB; photometry and distortion not applied twice','exposure_provenance':exp,'legacy_ARCSEC_geometry_adapter':legacy,'nominal_180_pixel_rotation_applied_locally':False,'native_saturation_semantics':'DATASAT/NSATMIN are counts; masks use calibrated DSATVAL/DSATMIN','original_clock_and_pointing_preserved':True}

@lru_cache(maxsize=2)
def grid(cam):
 lo,hi=POLICY['radius_edges_Rsun'][cam];r=lo+(np.arange(512)+.5)*(hi-lo)/512;pa=np.arange(1024)*2*np.pi/1024
 x=-r[:,None]*np.sin(pa)[None,:];y=r[:,None]*np.cos(pa)[None,:]
 return r,pa,x,y

def register(v,m,h,cam):
 m=binary_erosion(m,iterations=POLICY['native_invalid_edge_erosion_pixels'],border_value=0)
 r,pa,x,y=grid(cam)
 with warnings.catch_warnings():
  warnings.simplefilter('ignore',FITSFixedWarning);w=WCS(h,naxis=2);cd=np.asarray(w.pixel_scale_matrix,dtype=float)
 # Astropy normalizes celestial WCS to degrees. This also resolves CROTA/PC/CD conventions.
 if any(str(u).lower() not in ['deg','degree'] for u in w.wcs.cunit):raise ValueError('unqualified_WCS_angular_unit')
 scale=math.tan(float(h['RSUN'])*math.pi/648000)*180/math.pi
 inv=np.linalg.inv(cd);sx=inv[0,0]*x*scale+inv[0,1]*y*scale+float(h['CRPIX1'])-1;sy=inv[1,0]*x*scale+inv[1,1]*y*scale+float(h['CRPIX2'])-1
 x0=np.floor(sx).astype(int);y0=np.floor(sy).astype(int);inside=(x0>=0)&(y0>=0)&(x0<v.shape[1]-1)&(y0<v.shape[0]-1);known=np.zeros(x.shape,bool);idx=np.where(inside)
 known[idx]=m[y0[idx],x0[idx]]&m[y0[idx]+1,x0[idx]]&m[y0[idx],x0[idx]+1]&m[y0[idx]+1,x0[idx]+1]
 image=map_coordinates(np.where(m,v,0),[sy,sx],order=1,mode='constant',cval=0,prefilter=False).astype(np.float32);known &=np.isfinite(image);image[~known]=0
 if known.mean()<POLICY['minimum_polar_valid_fraction']:raise ValueError('insufficient_valid_instrument_support')
 return image,known,{'native_to_polar_resamplings':1,'geometry':'Sun-centered tangent plane; r in apparent solar radii; north-up/east-left; PA periodic','matrix_deg_per_pixel':cd.tolist(),'RSUN_arcsec':float(h['RSUN']),'solar_center_zero_based':[float(h['CRPIX1'])-1,float(h['CRPIX2'])-1],'remaining_roll_degrees':float(h['CROTA2']),'surface_brightness_area_multiplier':False,'native_invalid_edge_erosion_pixels':2,'valid_fraction':float(known.mean())}
