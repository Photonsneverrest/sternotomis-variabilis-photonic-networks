#!/usr/bin/env python3
"""Average Orange sphere-air configs 0000-0005 and compare with DB tomography FDTD reference."""
from pathlib import Path
import argparse,hashlib,json,sys
from datetime import datetime,timezone
import numpy as np,pandas as pd
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def read(p,ref=False):
 d=pd.read_csv(p);c='r_na_unpolarized' if ref and 'r_na_unpolarized' in d.columns else 'R_unpolarized'
 if 'wavelength_nm' not in d or c not in d:raise ValueError(f'{p}: missing required columns')
 return d[['wavelength_nm',c]].apply(pd.to_numeric,errors='coerce').dropna().sort_values('wavelength_nm').rename(columns={c:'R'})
def main():
 p=argparse.ArgumentParser();p.add_argument('--spectra',type=Path,nargs='+',required=True);p.add_argument('--reference',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
 if len(a.spectra)!=6:raise ValueError(f'Expected exactly 6 Orange spectra, got {len(a.spectra)}')
 for f in a.spectra+[a.reference]:
  if not f.is_file():raise FileNotFoundError(f)
 if a.output_dir.exists():raise FileExistsError(a.output_dir)
 a.output_dir.mkdir(parents=True);series=[];x=None
 for f in a.spectra:
  d=read(f);xx=d.wavelength_nm.to_numpy();
  if x is None:x=xx
  elif len(xx)!=len(x) or not np.allclose(xx,x,atol=1e-8,rtol=0):raise ValueError(f'Wavelength grid mismatch: {f}')
  series.append(d.R.to_numpy())
 arr=np.stack(series);mean=arr.mean(0);std=arr.std(0,ddof=1);sem=std/np.sqrt(len(arr));out=pd.DataFrame({'wavelength_nm':x,'R_mean':mean,'R_std':std,'R_sem':sem})
 for i,y in enumerate(arr):out[f'R_cfg{i:04d}']=y
 out.to_csv(a.output_dir/'Orange_sphere_air_cfg0000_0005_ensemble.csv',index=False);ref=read(a.reference,True)
 fig,axs=plt.subplots(2,1,figsize=(12,11),constrained_layout=True)
 for y in arr:axs[0].plot(x,y,color='#D83B01',alpha=.25,lw=1);axs[0].plot(x,mean,color='#C43E00',lw=3,label='SHU mean, n=6');axs[0].fill_between(x,mean-std,mean+std,color='#FF8C00',alpha=.25,label='±1 SD');axs[0].plot(ref.wavelength_nm,ref.R,'k',lw=3,label='DB tomography FDTD')
 axs[1].plot(x,mean/mean.max(),color='#C43E00',lw=3,label='SHU ensemble mean');axs[1].fill_between(x,(mean-std)/mean.max(),(mean+std)/mean.max(),color='#FF8C00',alpha=.25,label='±1 SD / mean max');axs[1].plot(ref.wavelength_nm,ref.R/ref.R.max(),'k',lw=3,label='DB tomography FDTD')
 axs[0].set(ylabel='Reflectance',title='Orange sphere-air configurations 0000-0005');axs[1].set(xlabel='Wavelength (nm)',ylabel='Peak-normalized reflectance',title='Normalized ensemble comparison')
 for ax in axs:ax.grid(alpha=.2);ax.legend()
 fig.savefig(a.output_dir/'Orange_sphere_air_ensemble_vs_DB.pdf');fig.savefig(a.output_dir/'Orange_sphere_air_ensemble_vs_DB.png',dpi=350);plt.close(fig)
 conv=[]
 for n in range(1,7):
  m=arr[:n].mean(0);conv.append({'n':n,'rmse_to_n6':float(np.sqrt(np.mean((m-mean)**2))),'max_abs_to_n6':float(np.max(np.abs(m-mean)))})
 pd.DataFrame(conv).to_csv(a.output_dir/'progressive_convergence.csv',index=False);manifest={'created_utc':datetime.now(timezone.utc).isoformat(),'normalization':'normalized panel divides SHU mean by its maximum and reference by its own maximum','inputs':[{'path':str(f.resolve()),'sha256':sha(f)} for f in a.spectra+[a.reference]],'n':6};(a.output_dir/'analysis_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');print(json.dumps({'status':'success','output':str(a.output_dir)},indent=2))
if __name__=='__main__':
 try:main()
 except Exception as e:print(f'ERROR: {e}',file=sys.stderr);sys.exit(1)
