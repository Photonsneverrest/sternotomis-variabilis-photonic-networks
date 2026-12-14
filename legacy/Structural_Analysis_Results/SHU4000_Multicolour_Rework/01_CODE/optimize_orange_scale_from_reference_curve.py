#!/usr/bin/env python3
"""Optimize physical scale of the existing Orange SHU4000 indicator curve without re-running FFT.
Exact rescaling law for the same dimensionless binary indicator:
  k_new = k_old * a_old / a_new
  chi_new(k_new) = chi_old(k_old) * (a_new/a_old)^3
Writes a traceable scale scan and comparison. No TIFF, manifest, or FDTD modification.
"""
from pathlib import Path
import argparse, hashlib, json, sys
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize_scalar
from scipy.signal import find_peaks, peak_widths
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def peak(x,y,lo,hi):
 m=(x>=lo)&(x<=hi);xx=x[m];yy=y[m];idx=np.argmax(yy);pk=float(xx[idx]);amp=float(yy[idx]);fwhm=np.nan
 if 0<idx<len(yy)-1:
  w=peak_widths(yy,[idx],rel_height=.5);left=np.interp(w[2][0],np.arange(len(xx)),xx);right=np.interp(w[3][0],np.arange(len(xx)),xx);fwhm=float(right-left)
 return pk,amp,fwhm
def main():
 p=argparse.ArgumentParser();p.add_argument('--curves',type=Path,required=True);p.add_argument('--reference-manifest',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--scale-min',type=float,default=.31);p.add_argument('--scale-max',type=float,default=.39);p.add_argument('--fit-min',type=float,default=10);p.add_argument('--fit-max',type=float,default=45);p.add_argument('--peak-weight',type=float,default=.35);p.add_argument('--shape-weight',type=float,default=.35);p.add_argument('--integral-weight',type=float,default=.20);p.add_argument('--fwhm-weight',type=float,default=.10);a=p.parse_args()
 for f in (a.curves,a.reference_manifest):
  if not f.is_file():raise FileNotFoundError(f)
 if a.output_dir.exists():raise FileExistsError(a.output_dir)
 a.output_dir.mkdir(parents=True)
 d=pd.read_csv(a.curves);meta=json.loads(a.reference_manifest.read_text(encoding='utf-8-sig'));old=float(meta['scale_um_per_source_unit']);k=d.k_rad_per_um.to_numpy();yv=d.voxel_spectral_density_um3.to_numpy();yt=d.tomography_spectral_density_um3.to_numpy();target_peak=float(meta['tomography_fitted_peak_rad_per_um']);grid=np.linspace(a.fit_min,a.fit_max,1200);tomo=PchipInterpolator(k,yt,extrapolate=False)(grid);tp,ta,tf=peak(grid,tomo,a.fit_min,a.fit_max);eps=np.finfo(float).tiny
 def evaluate(scale):
  ratio=scale/old;knew=k/ratio;chinew=yv*ratio**3;model=PchipInterpolator(knew,chinew,extrapolate=False)(grid)
  if np.any(~np.isfinite(model)):return None
  mp,ma,mf=peak(grid,model,a.fit_min,a.fit_max);shape=float(np.sqrt(np.mean((model/model.max()-tomo/tomo.max())**2)));integ=float(np.trapezoid(model,grid)/np.trapezoid(tomo,grid)-1);pe=abs(mp/target_peak-1);fw=abs(mf/tf-1) if np.isfinite(mf) and np.isfinite(tf) else 1
  score=a.peak_weight*pe+a.shape_weight*shape+a.integral_weight*abs(integ)+a.fwhm_weight*fw
  return {'scale_um_per_source_unit':scale,'score':score,'peak_k':mp,'peak_deviation_percent':100*(mp/target_peak-1),'fwhm':mf,'fwhm_deviation_percent':100*(mf/tf-1),'shape_nrmse':shape,'integral_difference':integ,'model_peak_amplitude':ma}
 def objective(s):
  r=evaluate(float(s));return 1e9 if r is None else r['score']
 opt=minimize_scalar(objective,bounds=(a.scale_min,a.scale_max),method='bounded',options={'xatol':1e-6});best=evaluate(float(opt.x));scales=np.linspace(a.scale_min,a.scale_max,161);rows=[evaluate(float(s)) for s in scales];pd.DataFrame(rows).to_csv(a.output_dir/'orange_scale_scan.csv',index=False)
 candidates=sorted(set([old,float(opt.x),old*(float(meta['voxel_discrete_peak_rad_per_um'])/target_peak)]));fig,axs=plt.subplots(1,2,figsize=(15,6),constrained_layout=True)
 axs[0].plot(grid,tomo,'k',lw=3,label='DB tomography')
 axs[1].plot(grid,tomo/tomo.max(),'k',lw=3,label='DB tomography')
 curveout={'k_rad_per_um':grid,'tomography':tomo}
 for s in candidates:
  ratio=s/old;model=PchipInterpolator(k/ratio,yv*ratio**3,extrapolate=False)(grid);label=f'a={s:.6f}'
  axs[0].plot(grid,model,lw=2,label=label);axs[1].plot(grid,model/model.max(),lw=2,label=label);curveout[f'model_a_{s:.6f}']=model
 for ax in axs: ax.axvline(target_peak,color='k',ls='--',alpha=.7);ax.set_xlabel(r'$k$ (rad/$\mu$m)');ax.grid(alpha=.2);ax.legend(fontsize=9)
 axs[0].set_yscale('log');axs[0].set_ylabel(r'$\widetilde\chi_V$ ($\mu$m$^3$)');axs[0].set_title('Absolute spectral density under exact geometric rescaling');axs[1].set_ylabel('peak-normalized value');axs[1].set_title('Shape comparison')
 fig.savefig(a.output_dir/'orange_scale_optimization.pdf');fig.savefig(a.output_dir/'orange_scale_optimization.png',dpi=350);plt.close(fig);pd.DataFrame(curveout).to_csv(a.output_dir/'orange_scale_optimization_curves.csv',index=False)
 manifest={'created_utc':datetime.now(timezone.utc).isoformat(),'method':'exact reciprocal/volume scaling of the existing dimensionless TIFF indicator spectrum; no repeated FFT','old_scale':old,'scale_bounds':[a.scale_min,a.scale_max],'fit_interval':[a.fit_min,a.fit_max],'objective_weights':{'peak':a.peak_weight,'shape_nrmse':a.shape_weight,'integral':a.integral_weight,'fwhm':a.fwhm_weight},'best':best,'peak_alignment_only_scale':old*(float(meta['voxel_discrete_peak_rad_per_um'])/target_peak),'inputs':[{'path':str(f.resolve()),'sha256':sha(f)} for f in (a.curves,a.reference_manifest)],'phase_note':'Spectral density is invariant under binary phase inversion for nonzero k. Phase assignment must be selected independently for FDTD.'}
 (a.output_dir/'orange_scale_optimization_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');print(json.dumps(manifest,indent=2))
if __name__=='__main__':
 try:main()
 except Exception as e:print(f'ERROR: {e}',file=sys.stderr);sys.exit(1)
