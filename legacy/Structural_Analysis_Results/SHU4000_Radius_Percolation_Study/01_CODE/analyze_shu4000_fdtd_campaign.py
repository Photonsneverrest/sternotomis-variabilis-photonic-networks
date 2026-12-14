#!/usr/bin/env python3
"""Traceable post-analysis for one or more SHU4000 FDTD campaign directories."""
from pathlib import Path
import argparse,csv,hashlib,json,sys
from datetime import datetime,timezone
import numpy as np,pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter,find_peaks

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def ensure_new(p):
 p=Path(p)
 if p.exists():raise FileExistsError(f'Refusing existing output: {p}')
 p.mkdir(parents=True);return p
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--campaign',type=Path,nargs='+',required=True);ap.add_argument('--experimental-xlsx',type=Path,required=True);ap.add_argument('--output-dir',type=Path,required=True);a=ap.parse_args()
 out=ensure_new(a.output_dir); inputs=[]; rows=[]; spectra=[]
 exp=pd.read_excel(a.experimental_xlsx,sheet_name='Experimental spectrum',engine='openpyxl')
 required={'wavelength_nm','mean_reflectance','std_reflectance'}
 if not required.issubset(exp.columns):raise ValueError(f'Missing experimental columns: {required-set(exp.columns)}')
 # Conservative usable interval only. Do not infer absolute units.
 exp=exp.replace([np.inf,-np.inf],np.nan).dropna(subset=list(required)); exp=exp[(exp.wavelength_nm>=365)&(exp.wavelength_nm<=950)]
 for root in a.campaign:
  if not root.is_dir():raise FileNotFoundError(root)
  for p in root.rglob('spectra.csv'):
   d=pd.read_csv(p); req={'wavelength_nm','R_unpolarized','valid_final'}
   if not req.issubset(d.columns):continue
   meta=p.parent.parent/'metadata.json';m=json.loads(meta.read_text(encoding='utf-8-sig')) if meta.exists() else {}
   name=p.parent.parent.name; lam=None
   import re
   z=re.search(r'lambda([0-9.]+)_yp',name)
   if z:lam=float(z.group(1))
   valid=d['valid_final'].astype(str).str.lower().isin(['true','1']) & d.R_unpolarized.notna();g=d[valid].sort_values('wavelength_nm')
   if len(g)<20:raise ValueError(f'Too few valid points in {p}')
   w=g.wavelength_nm.to_numpy();r=g.R_unpolarized.to_numpy(); win=min(31,(len(r)//8)*2+1);smooth=savgol_filter(r,win,3);res=r-smooth
   # Shape-only experimental comparison: scale percent-like signal to 0..1 after trimming, clearly labeled.
   ei=np.interp(w,exp.wavelength_nm,exp.mean_reflectance); en=(ei-np.nanmin(ei))/(np.nanmax(ei)-np.nanmin(ei)); rn=(r-r.min())/(r.max()-r.min())
   rows.append({'lambda':lam,'sample':name,'grid_dl_nm':m.get('numerics',{}).get('grid_dl_nm'),'solid_fraction':m.get('input',{}).get('solid_fraction'),
    'R_mean_400_700':np.trapz(r[(w>=400)&(w<=700)],w[(w>=400)&(w<=700)])/(w[(w>=400)&(w<=700)][-1]-w[(w>=400)&(w<=700)][0]),
    'R_max':r.max(),'R_peak_nm':w[np.argmax(r)],'residual_rms':np.sqrt(np.mean(res**2)),'shape_rmse_to_experiment':np.sqrt(np.mean((rn-en)**2)),
    'spectra_csv':str(p.resolve()),'spectra_sha256':sha(p),'metadata_json':str(meta.resolve()) if meta.exists() else '','metadata_sha256':sha(meta) if meta.exists() else ''})
   spectra.append((lam,name,w,r))
 summary=pd.DataFrame(rows).sort_values(['grid_dl_nm','lambda']);summary.to_csv(out/'fdtd_radius_summary.csv',index=False)
 fig,ax=plt.subplots(figsize=(11,7),constrained_layout=True)
 for lam,name,w,r in spectra:ax.plot(w,r,lw=1.8,label=f'{lam:g}' if lam is not None else name)
 ax.set(xlabel='Wavelength (nm)',ylabel='Unpolarized reflectance',title='SHU4000 radius sweep');ax.grid(alpha=.2);ax.legend(title='Radius scale')
 fig.savefig(out/'reflectance_radius_sweep.png',dpi=300);plt.close(fig)
 fig,axs=plt.subplots(2,2,figsize=(12,9),constrained_layout=True)
 for ax,c in zip(axs.flat,['R_mean_400_700','R_max','R_peak_nm','residual_rms']):
  for gd,g in summary.groupby('grid_dl_nm'):ax.plot(g['lambda'],g[c],'-o',label=f'{gd:g} nm')
  ax.axvline(1.0000003022781514,color='.5',ls='--');ax.set(xlabel='Radius scale lambda',ylabel=c);ax.grid(alpha=.2);ax.legend()
 fig.savefig(out/'derived_optical_metrics.png',dpi=300);plt.close(fig)
 manifest={'created_utc':datetime.now(timezone.utc).isoformat(),'analysis_script':str(Path(__file__).resolve()),'analysis_script_sha256':sha(__file__),
 'experimental_xlsx':str(a.experimental_xlsx.resolve()),'experimental_xlsx_sha256':sha(a.experimental_xlsx),'campaign_roots':[str(x.resolve()) for x in a.campaign],
 'source_files':summary[['spectra_csv','spectra_sha256','metadata_json','metadata_sha256']].to_dict('records'),
 'scientific_note':'Experimental comparison is shape-only. No assumption of absolute reflectance, percentage calibration, or compatible collection NA is made.'}
 (out/'analysis_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
 print(summary.to_string(index=False));print(f'Wrote {out}')
if __name__=='__main__':
 try:main()
 except Exception as e:print(f'ERROR: {e}',file=sys.stderr);sys.exit(1)
