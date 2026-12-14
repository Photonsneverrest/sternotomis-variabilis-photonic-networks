#!/usr/bin/env python3
"""Fit tomography radial spectral-density main peaks with Gaussian, Lorentzian and Voigt models.
Peak candidate search is restricted to 10-100 rad/um. Fit intervals are derived from local shoulders/minima
around the candidate and then varied by +/-20% for sensitivity. Weighted fits use mode count when available.
"""
from pathlib import Path
import argparse,hashlib,json,sys
from datetime import datetime,timezone
import numpy as np,pandas as pd
from scipy.optimize import curve_fit
from scipy.signal import find_peaks,peak_widths
from scipy.special import voigt_profile
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
SAMPLES=['DarkGreen','Turquoise','Yellow','DB']
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def gauss(x,b0,b1,A,mu,sig):return b0+b1*(x-mu)+A*np.exp(-.5*((x-mu)/sig)**2)
def lorentz(x,b0,b1,A,mu,gam):return b0+b1*(x-mu)+A/(1+((x-mu)/gam)**2)
def voigt(x,b0,b1,A,mu,sig,gam):return b0+b1*(x-mu)+A*voigt_profile(x-mu,sig,gam)
MODELS={'gaussian':(gauss,5),'lorentzian':(lorentz,5),'voigt':(voigt,6)}
def fit_one(d,name,lo,hi):
 z=d[(d.k_rad_per_um>=lo)&(d.k_rad_per_um<=hi)].copy();x=z.k_rad_per_um.to_numpy();y=z.spectral_density_um3.to_numpy();mu0=x[np.argmax(y)];base=np.percentile(y,15);A=max(y.max()-base,1e-12);width=max((hi-lo)/8,np.median(np.diff(x))*2)
 count=z['symmetry_weighted_mode_count'].to_numpy(float) if 'symmetry_weighted_mode_count' in z else np.ones(len(z));sigma_y=np.divide(1,np.sqrt(np.maximum(count,1)))
 fun,n=MODELS[name];p0=[base,0,A,mu0,width] if n==5 else [base,0,A*width,mu0,width,width]
 lower=[-np.inf,-np.inf,0,lo,np.median(np.diff(x))*.25] if n==5 else [-np.inf,-np.inf,0,lo,np.median(np.diff(x))*.25,np.median(np.diff(x))*.25]
 upper=[np.inf,np.inf,np.inf,hi,hi-lo] if n==5 else [np.inf,np.inf,np.inf,hi,hi-lo,hi-lo]
 popt,pcov=curve_fit(fun,x,y,p0=p0,bounds=(lower,upper),sigma=sigma_y,absolute_sigma=False,maxfev=100000)
 pred=fun(x,*popt);res=y-pred;rss=float(np.sum(res**2));nobs=len(y);k=len(popt);aic=nobs*np.log(rss/nobs)+2*k;bic=nobs*np.log(rss/nobs)+k*np.log(nobs);r2=1-rss/np.sum((y-y.mean())**2);se=np.sqrt(np.diag(pcov));mu=popt[3]
 if name=='gaussian':fwhm=2*np.sqrt(2*np.log(2))*popt[4]
 elif name=='lorentzian':fwhm=2*popt[4]
 else:fwhm=.5346*(2*popt[5])+np.sqrt(.2166*(2*popt[5])**2+(2.35482*popt[4])**2)
 return {'model':name,'fit_lo':lo,'fit_hi':hi,'n_points':nobs,'mu':mu,'mu_se':se[3],'fwhm':fwhm,'amplitude_parameter':popt[2],'r2':r2,'rmse':np.sqrt(rss/nobs),'aic':aic,'bic':bic,'parameters':popt.tolist(),'parameter_se':se.tolist()},x,y,pred
def main():
 p=argparse.ArgumentParser();p.add_argument('--spectral-density-root',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
 if a.output_dir.exists():raise FileExistsError(a.output_dir);a.output_dir.mkdir(parents=True)
 a.output_dir.mkdir(parents=True)
 allrows=[];best=[]
 fig,axs=plt.subplots(2,2,figsize=(14,10),constrained_layout=True)
 for ax,sample in zip(axs.flat,SAMPLES):
  path=a.spectral_density_root/sample/'spectral_density_radial.csv';d=pd.read_csv(path);req={'k_rad_per_um','spectral_density_um3'}
  if not req.issubset(d.columns):raise ValueError(f'{path}: missing {req-set(d.columns)}')
  d=d.replace([np.inf,-np.inf],np.nan).dropna(subset=list(req)).sort_values('k_rad_per_um');z=d[(d.k_rad_per_um>=10)&(d.k_rad_per_um<=100)];imax=z.spectral_density_um3.idxmax();k0=float(d.loc[imax,'k_rad_per_um']);y=z.spectral_density_um3.to_numpy();x=z.k_rad_per_um.to_numpy();i=int(np.argmax(y));pw=peak_widths(y,[i],rel_height=.75);l=np.interp(pw[2][0],np.arange(len(x)),x);r=np.interp(pw[3][0],np.arange(len(x)),x);span=max(k0-l,r-k0,3*np.median(np.diff(x)));base_lo=max(10,k0-1.6*span);base_hi=min(100,k0+1.6*span)
  fits=[]
  for factor in [.8,1,1.2]:
   lo=max(10,k0-(k0-base_lo)*factor);hi=min(100,k0+(base_hi-k0)*factor)
   for name in MODELS:
    try:
     rec,xx,yy,pred=fit_one(d,name,lo,hi);rec.update(sample=sample,discrete_peak_k=k0,source=str(path.resolve()),source_sha256=sha(path),interval_factor=factor);allrows.append(rec);fits.append((rec,xx,pred))
    except Exception as e:allrows.append({'sample':sample,'model':name,'interval_factor':factor,'discrete_peak_k':k0,'error':str(e)})
  usable=[x for x in fits if x[0]['interval_factor']==1];winner=min(usable,key=lambda x:x[0]['aic']);best.append(winner[0]);ax.plot(d.k_rad_per_um,d.spectral_density_um3,'k-',lw=2,label='tomography');ax.axvspan(10,100,color='#FFD335',alpha=.1);ax.plot(winner[1],winner[2],lw=2.5,label=f"{winner[0]['model']} fit");ax.axvline(k0,color='.5',ls=':',label='discrete max');ax.axvline(winner[0]['mu'],color='C3',ls='--',label='fitted center');ax.set(xlim=(0,110),xlabel=r'$k$ (rad $\mu$m$^{-1}$)',ylabel=r'$\widetilde\chi_V$ ($\mu$m$^3$)',title=sample);ax.grid(alpha=.2);ax.legend(fontsize=8)
 pd.DataFrame(allrows).to_csv(a.output_dir/'tomography_peak_fit_all_methods.csv',index=False);pd.DataFrame(best).to_csv(a.output_dir/'tomography_peak_fit_recommendations.csv',index=False);fig.savefig(a.output_dir/'tomography_peak_fits.pdf');fig.savefig(a.output_dir/'tomography_peak_fits.png',dpi=350);plt.close(fig)
 (a.output_dir/'fit_manifest.json').write_text(json.dumps({'created_utc':datetime.now(timezone.utc).isoformat(),'search_interval':[10,100],'weighting':'1/sqrt(symmetry_weighted_mode_count) used as relative sigma when available','models':list(MODELS),'selection':'minimum AIC at data-derived central interval; interval factors 0.8,1.0,1.2 reported'},indent=2),encoding='utf-8')
 print(pd.DataFrame(best)[['sample','model','discrete_peak_k','mu','mu_se','fwhm','r2','aic']].to_string(index=False))
if __name__=='__main__':
 try:main()
 except Exception as e:print(f'ERROR: {e}',file=sys.stderr);sys.exit(1)
