#!/usr/bin/env python3
"""Prepare selected SHU4000 cases by fitted spectral-density peak matching.
Config-0000 of each target is iteratively peak matched. Additional Orange configs use
one shared DB scale supplied with --orange-shared-scale to keep ensemble members at
one physical scale. Writes both complementary phase assignments where requested.
"""
from pathlib import Path
import argparse, csv, hashlib, importlib.util, json, sys
from datetime import datetime, timezone
import numpy as np, pandas as pd, tifffile
from scipy.optimize import curve_fit
from scipy.special import voigt_profile
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

TARGETS={
 'Blue':{'sample':'DarkGreen','ri':'RI_DG.txt'},
 'Green':{'sample':'Turquoise','ri':'RI_T.txt'},
 'Yellow':{'sample':'Yellow','ri':'RI_Y.txt'},
 'Orange':{'sample':'DB','ri':'RI_DB.txt'},
}
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def load_base(path):
 spec=importlib.util.spec_from_file_location('orange_base',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def g(x,b0,b1,A,mu,s):return b0+b1*(x-mu)+A*np.exp(-.5*((x-mu)/s)**2)
def l(x,b0,b1,A,mu,gam):return b0+b1*(x-mu)+A/(1+((x-mu)/gam)**2)
def v(x,b0,b1,A,mu,s,gam):return b0+b1*(x-mu)+A*voigt_profile(x-mu,s,gam)
def fitpeak(d,target):
 lo=max(10,target-6);hi=min(100,target+6);z=d[(d.k_rad_per_um>=lo)&(d.k_rad_per_um<=hi)].dropna();x=z.k_rad_per_um.to_numpy();y=z.spectral_density_um3.to_numpy();mu0=x[np.argmax(y)];base=np.percentile(y,10);amp=y.max()-base;step=np.median(np.diff(x));out=[]
 for name,fun,p0,lb,ub in [('gaussian',g,[base,0,amp,mu0,1.8],[-np.inf,-np.inf,0,lo,step/4],[np.inf,np.inf,np.inf,hi,hi-lo]),('lorentzian',l,[base,0,amp,mu0,1.8],[-np.inf,-np.inf,0,lo,step/4],[np.inf,np.inf,np.inf,hi,hi-lo]),('voigt',v,[base,0,amp*2,mu0,1,1],[-np.inf,-np.inf,0,lo,step/4,step/4],[np.inf,np.inf,np.inf,hi,hi-lo,hi-lo])]:
  try:
   p,cov=curve_fit(fun,x,y,p0=p0,bounds=(lb,ub),maxfev=100000);pred=fun(x,*p);rss=float(np.sum((y-pred)**2));n=len(y);k=len(p);aic=n*np.log(rss/n)+2*k
   fwhm=2.35482*p[4] if name=='gaussian' else 2*p[4] if name=='lorentzian' else .5346*(2*p[5])+np.sqrt(.2166*(2*p[5])**2+(2.35482*p[4])**2)
   out.append({'model':name,'mu':float(p[3]),'mu_se':float(np.sqrt(np.diag(cov))[3]),'fwhm':float(fwhm),'aic':float(aic),'rmse':float(np.sqrt(rss/n))})
  except Exception as e:out.append({'model':name,'error':str(e),'aic':float('inf')})
 good=[r for r in out if np.isfinite(r['aic'])]
 if not good:raise RuntimeError('No stable peak fit')
 return min(good,key=lambda r:r['aic']),out

def main():
 p=argparse.ArgumentParser();p.add_argument('--selection-csv',type=Path,required=True);p.add_argument('--coordinates-dir',type=Path,required=True);p.add_argument('--tomography-root',type=Path,required=True);p.add_argument('--peak-fits',type=Path,required=True);p.add_argument('--ri-root',type=Path,required=True);p.add_argument('--base-script',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--orange-shared-scale',type=float,required=True);p.add_argument('--voxel-nm',type=float,default=20);p.add_argument('--tolerance-percent',type=float,default=.25);p.add_argument('--max-iterations',type=int,default=4);a=p.parse_args()
 for f in (a.selection_csv,a.peak_fits,a.base_script):
  if not f.is_file():raise FileNotFoundError(f)
 if a.output_dir.exists():raise FileExistsError(a.output_dir)
 a.output_dir.mkdir(parents=True);base=load_base(a.base_script);sel=pd.read_csv(a.selection_csv);req={'display_colour','config','phase_mode','enabled'}
 if not req.issubset(sel.columns):raise ValueError(f'Selection missing columns {req-set(sel.columns)}')
 sel=sel[sel.enabled.astype(str).str.lower().isin(['true','1','yes'])];fits=pd.read_csv(a.peak_fits);cases=[];summary=[]
 cache={}
 for _,s in sel.iterrows():
  display=str(s.display_colour);cfg=int(s.config);mode=str(s.phase_mode)
  if display not in TARGETS:raise ValueError(f'Unknown display_colour {display}')
  if mode not in ('sphere_material','sphere_air'):raise ValueError(f'Unknown phase_mode {mode}')
  key=(display,cfg)
  if key not in cache:
   info=TARGETS[display];sample=info['sample'];coord=a.coordinates_dir/f'3D_SHU_0.002_0.63_4000_Success__{cfg:04d}.txt';tomo=a.tomography_root/sample/'spectral_density_radial.csv';ri=a.ri_root/info['ri']
   for f in (coord,tomo,ri):
    if not f.is_file():raise FileNotFoundError(f)
   row=fits[fits['sample'].astype(str)==sample]
   if len(row)!=1:raise ValueError(f'Expected one fit row for {sample}')
   target=float(row.iloc[0]['mu']);B,pts,frac=base.read_centres(coord);R=base.radius(.63,abs(np.linalg.det(B)),len(pts));history=[]
   # Shared Orange scale for ensemble configs 1-5; cfg0/other targets iterate from q*=6.92677775 / target.
   fixed=(display=='Orange' and cfg>0);scale=a.orange_shared_scale if fixed else 6.9267777502/target
   final=None
   for it in range(1, 2 if fixed else a.max_iterations + 1):
    box=np.diag(B)*scale;mask,shape,pitch=base.stamp(frac,box,R*scale,a.voxel_nm);curve,phi=base.sd(mask,pitch);best,allfits=fitpeak(curve,target);dev=100*(best['mu']/target-1);history.append({'iteration':it,'scale':scale,'selected_fit':best,'all_fits':allfits,'peak_deviation_percent':dev,'shape_xyz':shape.tolist(),'voxel_nm_xyz':(pitch*1000).tolist()});final=(mask,curve,box,shape,pitch,phi,best)
    if fixed or abs(dev)<=a.tolerance_percent:break
    scale*=best['mu']/target
   mask,curve,box,shape,pitch,phi,best=final
   if not fixed and abs(100*(best['mu']/target-1))>a.tolerance_percent:raise RuntimeError(f'{display} cfg{cfg:04d} failed peak tolerance')
   casebase=a.output_dir/f'{display}_cfg{cfg:04d}';casebase.mkdir(parents=True);curve.to_csv(casebase/'voxel_spectral_density.csv',index=False)
   td=pd.read_csv(tomo);fig,ax=plt.subplots(figsize=(10,7),constrained_layout=True);ax.plot(td.k_rad_per_um,td.spectral_density_um3,'k',lw=3,label=f'{sample} tomography');ax.plot(curve.k_rad_per_um,curve.spectral_density_um3,lw=2,label='exact candidate TIFF');ax.axvline(target,color='k',ls='--',label=f'tomography fit {target:.3f}');ax.axvline(best['mu'],color='C1',ls='--',label=f'candidate fit {best["mu"]:.3f}');ax.set(xlim=(10,45),yscale='log',xlabel=r'$k$ (rad/$\mu$m)',ylabel=r'$\widetilde\chi_V$ ($\mu$m$^3$)',title=f'{display} cfg{cfg:04d} | scale {scale:.8f}');ax.grid(alpha=.2);ax.legend();fig.savefig(casebase/'spectral_density_vs_tomography.pdf');fig.savefig(casebase/'spectral_density_vs_tomography.png',dpi=350);plt.close(fig)
   cache[key]={'info':info,'sample':sample,'coord':coord,'tomo':tomo,'ri':ri,'target':target,'B':B,'R':R,'mask':mask,'curve':curve,'box':box,'shape':shape,'pitch':pitch,'phi':phi,'best':best,'scale':scale,'history':history,'fixed':fixed,'casebase':casebase}
  c=cache[key];array=c['mask'] if mode=='sphere_material' else ~c['mask'];d=c['casebase']/mode;d.mkdir();tif=d/'unit_cell.tif';tifffile.imwrite(tif,(array.astype(np.uint8)*255),compression='zlib',photometric='minisblack')
  meta={'created_utc':datetime.now(timezone.utc).isoformat(),'display_colour':display,'target_sample':c['sample'],'config':cfg,'phase_mode':mode,'label_255':'beetle material spheres' if mode=='sphere_material' else 'continuous beetle material matrix','label_0':'surrounding air' if mode=='sphere_material' else 'spherical air voids','solid_value_for_pipeline':255,'solid_material':'tabulated','fluid_material':'fixed air','environment':'air','scale_um_per_source_unit':c['scale'],'scale_policy':'shared Orange cfg0000 scale' if c['fixed'] else 'iterative fitted voxel peak matching','tomography_peak_fit_mu_rad_per_um':c['target'],'candidate_peak_fit':c['best'],'peak_deviation_percent':100*(c['best']['mu']/c['target']-1),'source_radius':c['R'],'physical_radius_nm':c['R']*c['scale']*1000,'sphere_union_fraction':c['phi'],'label_255_fraction':float(array.mean()),'shape_zyx':list(map(int,array.shape)),'voxel_nm_xyz':(c['pitch']*1000).tolist(),'cell_um_xyz':c['box'].tolist(),'coordinates':str(c['coord'].resolve()),'coordinates_sha256':sha(c['coord']),'tomography':str(c['tomo'].resolve()),'tomography_sha256':sha(c['tomo']),'ri_file':str(c['ri'].resolve()),'ri_sha256':sha(c['ri']),'unit_cell_sha256':sha(tif),'iteration_history':c['history']}
  (d/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8');cases.append({'display_colour':display,'target_sample':c['sample'],'config':cfg,'phase_mode':mode,'sample_name':f'{display}_cfg{cfg:04d}_{mode}','unit_cell':str(tif.resolve()),'metadata':str((d/'metadata.json').resolve()),'ri_file':str(c['ri'].resolve()),'voxel_nm_x':c['pitch'][0]*1000,'voxel_nm_y':c['pitch'][1]*1000,'voxel_nm_z':c['pitch'][2]*1000,'scale_um_per_source_unit':c['scale']})
 pd.DataFrame(cases).to_csv(a.output_dir/'case_manifest.csv',index=False);manifest={'created_utc':datetime.now(timezone.utc).isoformat(),'selection_csv':str(a.selection_csv.resolve()),'selection_sha256':sha(a.selection_csv),'peak_fit_source':str(a.peak_fits.resolve()),'peak_fit_sha256':sha(a.peak_fits),'orange_shared_scale':a.orange_shared_scale,'voxel_nm_target':a.voxel_nm,'case_count':len(cases),'cases':cases};(a.output_dir/'preparation_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');print(json.dumps({'status':'success','output':str(a.output_dir),'cases':len(cases)},indent=2))
if __name__=='__main__':
 try:main()
 except Exception as e:print(f'ERROR: {e}',file=sys.stderr);sys.exit(1)

