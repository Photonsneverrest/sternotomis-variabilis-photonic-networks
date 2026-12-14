#!/usr/bin/env python3
"""Prepare Orange/DB config-0000 peak-matched SHU4000 geometries in both phase assignments.
The final scale is iterated against a Gaussian/Lorentzian/Voigt fit to the ACTUAL rasterized TIFF spectral density.
No FDTD operation is performed. Existing outputs are never overwritten.
"""
from pathlib import Path
import argparse,hashlib,json,sys
from datetime import datetime,timezone
import numpy as np,pandas as pd,tifffile
from scipy.fft import rfftn,fftfreq,rfftfreq
from scipy.optimize import curve_fit
from scipy.special import voigt_profile
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def read_centres(p):
 l=[x.strip() for x in p.read_text(encoding='utf-8-sig').splitlines() if x.strip()];B=np.array([[float(v) for v in l[i].split()[:3]] for i in range(1,4)]);pts=np.array([[float(v) for v in x.split()[:3]] for x in l[4:]])
 if pts.shape!=(4000,3) or not np.allclose(B,np.diag(np.diag(B))):raise ValueError('Expected orthogonal 4000-point source cell')
 L=np.diag(B);return B,pts,(pts/L)%1

def radius(phi,V,N):return (3*phi*V/(4*np.pi*N))**(1/3)
def stamp(frac,box,r,target_nm):
 shape=np.maximum(32,np.rint(box*1000/target_nm).astype(int));pitch=box/shape;out=np.zeros((shape[2],shape[1],shape[0]),bool);rv=np.ceil(r/pitch).astype(int)
 for c in frac:
  ctr=c*shape-.5;ix,iy,iz=np.floor(ctr).astype(int);xs=np.arange(ix-rv[0],ix+rv[0]+1);ys=np.arange(iy-rv[1],iy+rv[1]+1);zs=np.arange(iz-rv[2],iz+rv[2]+1)
  dx=((xs+.5)/shape[0]-c[0]+.5)%1-.5;dy=((ys+.5)/shape[1]-c[1]+.5)%1-.5;dz=((zs+.5)/shape[2]-c[2]+.5)%1-.5
  local=(dx[None,None,:]*box[0])**2+(dy[None,:,None]*box[1])**2+(dz[:,None,None]*box[2])**2<=r*r;zz,yy,xx=np.nonzero(local);out[zs[zz]%shape[2],ys[yy]%shape[1],xs[xx]%shape[0]]=True
 return out,shape,pitch

def sd(mask,pitch,nbins=300):
 field=mask.astype(np.float32);phi=float(field.mean());field-=phi;nz,ny,nx=field.shape;vv=float(np.prod(pitch));N=field.size;ft=rfftn(field,workers=-1,overwrite_x=True);power=vv/N*(ft.real*ft.real+ft.imag*ft.imag);del field,ft
 kz=2*np.pi*fftfreq(nz,pitch[2]);ky=2*np.pi*fftfreq(ny,pitch[1]);kx=2*np.pi*rfftfreq(nx,pitch[0]);km=float(np.sqrt(np.max(abs(kz))**2+np.max(abs(ky))**2+kx.max()**2));e=np.linspace(0,km,nbins+1);s=np.zeros(nbins);c=np.zeros(nbins);wx=np.ones(len(kx));wx[1:-1]=2
 for iz,z in enumerate(kz):
  kr=np.sqrt(z*z+ky[:,None]**2+kx[None,:]**2);w=np.broadcast_to(wx[None,:],kr.shape);s+=np.histogram(kr,e,weights=power[iz]*w)[0];c+=np.histogram(kr,e,weights=w)[0]
 q=.5*(e[:-1]+e[1:]);y=np.divide(s,c,out=np.full_like(s,np.nan),where=c>0);m=(c>0)&(q>0);return pd.DataFrame({'k_rad_per_um':q[m],'spectral_density_um3':y[m],'mode_count':c[m]}),phi

def g(x,b0,b1,A,mu,s):return b0+b1*(x-mu)+A*np.exp(-.5*((x-mu)/s)**2)
def l(x,b0,b1,A,mu,gam):return b0+b1*(x-mu)+A/(1+((x-mu)/gam)**2)
def v(x,b0,b1,A,mu,s,gam):return b0+b1*(x-mu)+A*voigt_profile(x-mu,s,gam)
def fitpeak(d,lo=14,hi=25):
 z=d[(d.k_rad_per_um>=lo)&(d.k_rad_per_um<=hi)].dropna();x=z.k_rad_per_um.to_numpy();y=z.spectral_density_um3.to_numpy();mu0=x[np.argmax(y)];base=np.percentile(y,10);amp=y.max()-base;step=np.median(np.diff(x));out=[]
 for name,fun,p0,lb,ub in [('gaussian',g,[base,0,amp,mu0,1.8],[-np.inf,-np.inf,0,lo,step/4],[np.inf,np.inf,np.inf,hi,hi-lo]),('lorentzian',l,[base,0,amp,mu0,1.8],[-np.inf,-np.inf,0,lo,step/4],[np.inf,np.inf,np.inf,hi,hi-lo]),('voigt',v,[base,0,amp*2,mu0,1,1],[-np.inf,-np.inf,0,lo,step/4,step/4],[np.inf,np.inf,np.inf,hi,hi-lo,hi-lo])]:
  try:
   p,cov=curve_fit(fun,x,y,p0=p0,bounds=(lb,ub),maxfev=100000);pred=fun(x,*p);rss=float(np.sum((y-pred)**2));k=len(p);n=len(y);aic=n*np.log(rss/n)+2*k
   fwhm=2.35482*p[4] if name=='gaussian' else 2*p[4] if name=='lorentzian' else .5346*(2*p[5])+np.sqrt(.2166*(2*p[5])**2+(2.35482*p[4])**2)
   out.append({'model':name,'mu':float(p[3]),'mu_se':float(np.sqrt(np.diag(cov))[3]),'fwhm':float(fwhm),'aic':aic,'rmse':float(np.sqrt(rss/n))})
  except Exception as e:out.append({'model':name,'error':str(e),'aic':np.inf})
 good=[r for r in out if np.isfinite(r['aic'])];return min(good,key=lambda r:r['aic']),out

def main():
 p=argparse.ArgumentParser();p.add_argument('--coordinates',type=Path,required=True);p.add_argument('--tomography',type=Path,required=True);p.add_argument('--peak-fits',type=Path,required=True);p.add_argument('--ri-file',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--initial-scale',type=float,default=.3572821656779678);p.add_argument('--voxel-nm',type=float,default=20);p.add_argument('--tolerance-percent',type=float,default=.25);p.add_argument('--max-iterations',type=int,default=4);a=p.parse_args()
 for f in (a.coordinates,a.tomography,a.peak_fits,a.ri_file):
  if not f.is_file():raise FileNotFoundError(f)
 if a.output_dir.exists():raise FileExistsError(a.output_dir)
 a.output_dir.mkdir(parents=True);B,pts,frac=read_centres(a.coordinates);R=radius(.63,abs(np.linalg.det(B)),len(pts));fit=pd.read_csv(a.peak_fits);row=fit[fit['sample'].astype(str)=='DB'];
 if len(row)!=1:raise ValueError('Expected exactly one DB fit row')
 target=float(row.iloc[0]['mu']);scale=a.initial_scale;history=[];final=None
 for iteration in range(1,a.max_iterations+1):
  box=np.diag(B)*scale;mask,shape,pitch=stamp(frac,box,R*scale,a.voxel_nm);curve,phi=sd(mask,pitch);best,allfits=fitpeak(curve);dev=100*(best['mu']/target-1);history.append({'iteration':iteration,'scale':scale,'shape_xyz':shape.tolist(),'voxel_nm_xyz':(pitch*1000).tolist(),'sphere_union_fraction':phi,'selected_fit':best,'all_fits':allfits,'peak_deviation_percent':dev})
  final=(mask,curve,box,shape,pitch,phi,best,allfits)
  if abs(dev)<=a.tolerance_percent:break
  scale*=best['mu']/target
 mask,curve,box,shape,pitch,phi,best,allfits=final
 if abs(100*(best['mu']/target-1))>a.tolerance_percent:raise RuntimeError('Peak-matching iteration did not converge')
 # Write complementary phase cases.
 cases=[]
 for mode,array,label255,label0 in [('sphere_material',mask,'beetle material spheres','surrounding air'),('sphere_air',~mask,'continuous beetle material matrix','spherical air voids')]:
  d=a.output_dir/mode;d.mkdir();tif=d/'unit_cell.tif';tifffile.imwrite(tif,(array.astype(np.uint8)*255),compression='zlib',photometric='minisblack');meta={'created_utc':datetime.now(timezone.utc).isoformat(),'display_colour':'Orange','target_sample':'DB','config':0,'phase_mode':mode,'label_255':label255,'label_0':label0,'solid_value_for_pipeline':255,'solid_material':'tabulated','fluid_material':'fixed air','environment':'air','scale_um_per_source_unit':scale,'tomography_peak_fit':{'model':str(row.iloc[0]['model']),'mu_rad_per_um':target,'source':str(a.peak_fits.resolve()),'sha256':sha(a.peak_fits)},'candidate_peak_fit':best,'source_radius':R,'physical_radius_nm':R*scale*1000,'sphere_union_fraction':phi,'label_255_fraction':float(array.mean()),'shape_zyx':list(map(int,array.shape)),'voxel_nm_xyz':(pitch*1000).tolist(),'cell_um_xyz':box.tolist(),'coordinates':str(a.coordinates.resolve()),'coordinates_sha256':sha(a.coordinates),'ri_file':str(a.ri_file.resolve()),'ri_sha256':sha(a.ri_file),'unit_cell_sha256':sha(tif),'iteration_history':history}
  (d/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8');cases.append({'display_colour':'Orange','target_sample':'DB','config':0,'phase_mode':mode,'unit_cell':str(tif.resolve()),'metadata':str((d/'metadata.json').resolve()),'ri_file':str(a.ri_file.resolve()),'voxel_nm_x':pitch[0]*1000,'voxel_nm_y':pitch[1]*1000,'voxel_nm_z':pitch[2]*1000,'scale_um_per_source_unit':scale})
 curve.to_csv(a.output_dir/'candidate_voxel_spectral_density.csv',index=False);tomo=pd.read_csv(a.tomography);fig,ax=plt.subplots(figsize=(10,7),constrained_layout=True);ax.plot(tomo.k_rad_per_um,tomo.spectral_density_um3,'k',lw=3,label='DB tomography');ax.plot(curve.k_rad_per_um,curve.spectral_density_um3,lw=2,label='exact candidate TIFF');ax.axvline(target,color='k',ls='--',label=f'tomography fit {target:.3f}');ax.axvline(best['mu'],color='C1',ls='--',label=f'candidate fit {best["mu"]:.3f}');ax.set(xlim=(10,45),yscale='log',xlabel=r'$k$ (rad/$\mu$m)',ylabel=r'$\widetilde\chi_V$ ($\mu$m$^3$)',title=f'Orange config 0000 | peak-matched scale {scale:.8f}');ax.grid(alpha=.2);ax.legend();fig.savefig(a.output_dir/'exact_candidate_vs_DB_tomography.pdf');fig.savefig(a.output_dir/'exact_candidate_vs_DB_tomography.png',dpi=350);plt.close(fig)
 pd.DataFrame(cases).to_csv(a.output_dir/'case_manifest_orange_cfg0_two_phase_modes.csv',index=False);summary={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'PASS','optimization_objective':'fitted peak centre only','final_scale_um_per_source_unit':scale,'target_fit':target,'candidate_fit':best,'peak_deviation_percent':100*(best['mu']/target-1),'voxel_nm_target':a.voxel_nm,'phase_cases':['sphere_material','sphere_air'],'iteration_history':history,'outputs':['sphere_material/unit_cell.tif','sphere_air/unit_cell.tif','candidate_voxel_spectral_density.csv','exact_candidate_vs_DB_tomography.png','exact_candidate_vs_DB_tomography.pdf','case_manifest_orange_cfg0_two_phase_modes.csv']};(a.output_dir/'preparation_manifest.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(summary,indent=2))
if __name__=='__main__':
 try:main()
 except Exception as e:print(f'ERROR: {e}',file=sys.stderr);sys.exit(1)
