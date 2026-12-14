#!/usr/bin/env python
"""Normal-incidence periodic-slab FDTD for a binary UD-SHU unit cell.

Periodic boundaries are used in transverse x and z. The y direction is finite
with PML, because reflection/transmission require interfaces normal to y.
A PlaneWave and infinite transverse FluxMonitors provide area-normalized total
R and T of the infinite x-z periodic slab. Empty-cell references remove source
and monitor normalization errors. Target: Tidy3D 2.12.x, Python 3.11.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,platform,sys
from io import BytesIO
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,tifffile
import tidy3d as td
from tidy3d import web

PROJECT=Path(r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton")
DEFAULT_COLOUR_SCRIPT = Path(r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\Other\Scripts_and_HowTo\Spectrum_ColorProps.py")
DEFAULT_ROSCH_MACADAM_CSV = Path(r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P1_BraggSpericalPigments\Simulation\Rosch_MacAdam_OptimalColours\rosch_macadam_max_chroma_per_hue_1deg.csv")

def cli():
 p=argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
 p.add_argument('action',choices=('inspect','geometry-check','material-check','preview','estimate','run','postprocess','colour'))
 p.add_argument('--input-tif',type=Path); p.add_argument('--metadata-json',type=Path)
 p.add_argument('--sample-name',default='periodic_cell'); p.add_argument('--solid-value',default='255')
 p.add_argument('--voxel-x-nm',type=float,default=10.0); p.add_argument('--voxel-y-nm',type=float,default=10.0); p.add_argument('--voxel-z-nm',type=float,default=10.0)
 p.add_argument('--y-periods',type=int,default=6); p.add_argument('--polarizations',choices=('Ex','Ez','both'),default='both')
 p.add_argument('--solid-material',choices=('fixed','tabulated'),default='fixed'); p.add_argument('--fluid-material',choices=('fixed','tabulated'),default='fixed')
 p.add_argument('--n-solid',type=float,default=1.56); p.add_argument('--n-fluid',type=float,default=1.0); p.add_argument('--n-environment',type=float,default=1.0)
 p.add_argument('--solid-nk-file',type=Path); p.add_argument('--fluid-nk-file',type=Path); p.add_argument('--nk-wavelength-unit',choices=('auto','nm','um'),default='auto'); p.add_argument('--nk-delimiter',default=None); p.add_argument('--nk-skiprows',type=int,default=0); p.add_argument('--fit-min-poles',type=int,default=1); p.add_argument('--fit-max-poles',type=int,default=6); p.add_argument('--fit-tolerance',type=float,default=1e-3); p.add_argument('--fit-range',choices=('monitor','source','data'),default='monitor',help='monitor reproduces the proven reciprocal-NA fitter procedure'); p.add_argument('--fit-max-accepted-rms',type=float,default=1e-2); p.add_argument('--fit-min-points',type=int,default=5); p.add_argument('--fit-samples',type=int,default=2001); p.add_argument('--passivity-tolerance',type=float,default=1e-7); p.add_argument('--allow-unsafe-material-fit',action='store_true')
 p.add_argument('--grid-dl-nm',type=float,default=20); p.add_argument('--run-time-ps',type=float,default=20); p.add_argument('--shutoff',type=float,default=0.0,help='0 disables premature decay shutoff; recommended for validation.')
 p.add_argument('--wavelength-min-nm',type=float,default=365); p.add_argument('--wavelength-max-nm',type=float,default=950); p.add_argument('--source-min-nm',type=float,default=319); p.add_argument('--source-max-nm',type=float,default=1000); p.add_argument('--n-wavelengths',type=int,default=150)
 p.add_argument('--air-buffer-um',type=float,default=1.0); p.add_argument('--source-gap-um',type=float,default=0.50); p.add_argument('--monitor-gap-um',type=float,default=0.25); p.add_argument('--absorbing-boundary',choices=('pml','stable_pml','absorber'),default='absorber'); p.add_argument('--pml-layers',type=int,default=12); p.add_argument('--absorber-layers',type=int,default=40); p.add_argument('--physical-tolerance',type=float,default=0.05); p.add_argument('--fail-on-qc',action=argparse.BooleanOptionalAction,default=True)
 p.add_argument('--output-root',type=Path,default=PROJECT/'FDTD_Periodic_UnitCells'); p.add_argument('--folder-name',default='Periodic_UnitCells'); p.add_argument('--yes-run',action='store_true')
 p.add_argument('--calculated-spectrum',type=Path,help='Processed spectra.csv for colour analysis')
 p.add_argument('--colour-column',default='R_unpolarized',help='Reflectance column used for colour analysis')
 p.add_argument('--colour-script',type=Path,default=DEFAULT_COLOUR_SCRIPT)
 p.add_argument('--rosch-macadam-csv',type=Path,default=DEFAULT_ROSCH_MACADAM_CSV)
 p.add_argument('--optimal-hue-step-deg',type=float,default=15.0)
 p.add_argument('--colour-figure-dpi',type=int,default=250)
 p.add_argument('--no-cielab-colour-background',action='store_true',help='Disable the constant-L* CIELAB a*b* colour background.')
 p.add_argument('--cielab-background-opacity',type=float,default=0.55,help='Opacity of the CIELAB a*b* colour background.')
 p.add_argument('--cielab-background-lightness',type=float,default=None,help='Constant L* for the background; default is calculated L*.')
 p.add_argument('--cielab-background-resolution',type=int,default=600,help='Raster resolution per axis for the CIELAB background.')
 p.add_argument('--disable-colour-performance',action='store_true')
 return p

def sha(path):
 h=hashlib.sha256();
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()

def read_mask(a):
 raw=np.asarray(tifffile.imread(a.input_tif)); val=float(a.solid_value); mask=np.isclose(raw,val).astype(np.uint8)
 if raw.ndim!=3 or not mask.any() or mask.all(): raise ValueError(f'Invalid binary volume {raw.shape}, values={np.unique(raw)[:10]}')
 return mask

def numeric_nk(path,a):
 """Read wavelength,n,k exactly as in the proven reciprocal-NA pipeline.

 The default fit interval is the monitor interval, not the broader Gaussian
 source support. This was the decisive difference behind the good previous fit.
 """
 path=Path(path).resolve()
 try:
  raw=np.loadtxt(path,skiprows=a.nk_skiprows,delimiter=a.nk_delimiter)
 except ValueError:
  raw=np.genfromtxt(path,skip_header=a.nk_skiprows,delimiter=a.nk_delimiter,comments='#',invalid_raise=False)
  if raw.ndim==1: raw=raw[None,:]
  raw=raw[np.all(np.isfinite(raw),axis=1)]
 raw=np.atleast_2d(raw)
 if raw.shape[1]<2: raise ValueError(f'Need wavelength,n[,k] in {path}')
 wl=raw[:,0].astype(float)
 if a.nk_wavelength_unit=='nm' or (a.nk_wavelength_unit=='auto' and np.nanmedian(wl)>10): wl=wl/1000
 n=raw[:,1].astype(float); k=raw[:,2].astype(float) if raw.shape[1]>=3 else np.zeros_like(n)
 finite=np.isfinite(wl+n+k); wl,n,k=wl[finite],n[finite],k[finite]
 order=np.argsort(wl); wl,n,k=wl[order],n[order],k[order]
 unique,idx=np.unique(wl,return_index=True); wl,n,k=unique,n[idx],k[idx]
 if np.any(n<=0): raise ValueError(f'Non-positive n in {path}')
 if np.any(k < -1e-12): raise ValueError(f'Negative k in passive material table {path}')
 k=np.maximum(k,0.0)
 if a.fit_range=='monitor': lo,hi=a.wavelength_min_nm/1000,a.wavelength_max_nm/1000
 elif a.fit_range=='source': lo,hi=a.source_min_nm/1000,a.source_max_nm/1000
 else: lo,hi=float(wl.min()),float(wl.max())
 use=(wl>=lo)&(wl<=hi); wl,n,k=wl[use],n[use],k[use]
 if len(wl)<a.fit_min_points: raise ValueError(f'Too few n,k rows ({len(wl)}) in fit interval {1000*lo:g}-{1000*hi:g} nm')
 return path,wl,n,k,(lo,hi)

def fitted_nk(medium,wl_um):
 eps=np.asarray(medium.eps_model(td.C_0/np.asarray(wl_um,float)),complex)
 nk=np.sqrt(eps); nk=np.where(np.real(nk)<0,-nk,nk)
 return nk,eps

def save_fit_diagnostics(medium,rms,path,wl,n,k,fit_interval,label,a,out):
 d=out/f'{label}_fit'; d.mkdir(parents=True,exist_ok=True)
 dense=np.linspace(fit_interval[0],fit_interval[1],a.fit_samples)
 nk_data,_=fitted_nk(medium,wl); nk_dense,eps_dense=fitted_nk(medium,dense)
 metrics={
  'method':'proven reciprocal-NA FastDispersionFitter procedure',
  'fit_range_mode':a.fit_range,'fit_interval_nm':[1000*fit_interval[0],1000*fit_interval[1]],
  'weighted_rms':rms,'pole_count':len(getattr(medium,'poles',())),
  'n_rmse':float(np.sqrt(np.mean((nk_data.real-n)**2))),
  'k_rmse':float(np.sqrt(np.mean((nk_data.imag-k)**2))),
  'n_max_abs_error':float(np.max(np.abs(nk_data.real-n))),
  'k_max_abs_error':float(np.max(np.abs(nk_data.imag-k))),
  'minimum_imaginary_permittivity':float(np.min(eps_dense.imag)),
  'passive_over_fit_band':bool(np.all(np.isfinite(eps_dense)) and np.min(eps_dense.imag)>=-a.passivity_tolerance),
 }
 medium.to_file(d/'medium.json')
 with (d/'fit.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.writer(f); w.writerow(['wavelength_nm','n_data','k_data','n_fit','k_fit','delta_n','delta_k'])
  w.writerows(zip(1000*wl,n,k,nk_data.real,nk_data.imag,nk_data.real-n,nk_data.imag-k))
 fig,ax=plt.subplots(2,1,figsize=(7,7),sharex=True)
 ax[0].plot(1000*wl,n,'k.',ms=3,label='measured'); ax[0].plot(1000*dense,nk_dense.real,lw=2,label='fit')
 ax[1].plot(1000*wl,k,'k.',ms=3,label='measured'); ax[1].plot(1000*dense,nk_dense.imag,lw=2,label='fit')
 ax[0].set_ylabel('n'); ax[1].set_ylabel('k'); ax[1].set_xlabel('Wavelength (nm)')
 for q in ax: q.grid(alpha=.25); q.legend()
 fig.tight_layout(); fig.savefig(d/'fit.png',dpi=220,bbox_inches='tight'); plt.close(fig)
 (d/'fit_metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
 return metrics,d

def medium(kind,n,path,label,a,out):
 if kind=='fixed':
  if n<=0: raise ValueError(f'{label}: fixed n must be positive')
  return td.Medium(permittivity=n*n,name=f'{label}_n{n:g}'),{'mode':'fixed','n':n,'lossless':True}
 if path is None: raise ValueError(f'--{label}-material tabulated requires --{label}-nk-file')
 from tidy3d.plugins.dispersion import FastDispersionFitter
 path,wl,nn,kk,interval=numeric_nk(path,a)
 # Deliberately no wvl_range here: the data have already been truncated to the
 # desired interval, exactly matching the fitter path that produced fit.png.
 fitter=FastDispersionFitter(wvl_um=wl,n_data=nn,k_data=kk)
 result=fitter.fit(min_num_poles=a.fit_min_poles,max_num_poles=a.fit_max_poles,tolerance_rms=a.fit_tolerance)
 med,rms=(result[0],float(result[1])) if isinstance(result,tuple) else (result,None)
 metrics,d=save_fit_diagnostics(med,rms,path,wl,nn,kk,interval,label,a,out)
 failures=[]
 if rms is None: failures.append('fitter returned no weighted RMS')
 elif rms>a.fit_max_accepted_rms: failures.append(f'weighted RMS {rms:.6g} exceeds {a.fit_max_accepted_rms:.6g}')
 if not metrics['passive_over_fit_band']: failures.append(f"non-passive fitted epsilon: minimum Im(eps)={metrics['minimum_imaginary_permittivity']:.6g}")
 if failures and not a.allow_unsafe_material_fit:
  raise RuntimeError('Material validation failed; no cloud job will be submitted: '+'; '.join(failures)+f'. Inspect {d}')
 if failures: print('WARNING: unsafe material-fit override: '+'; '.join(failures),file=sys.stderr)
 return med,{'mode':'tabulated','file':str(path),'fit':metrics,'max_poles':a.fit_max_poles,'lossless':bool(np.max(kk)<1e-12)}

def eps0(m): return float(m.eps_inf if hasattr(m,'eps_inf') else m.permittivity)
def coords(n,d): return (np.arange(n)-(n-1)/2)*d

def custom(mask_xyz,vox,solid,fluid):
 c={'x':coords(mask_xyz.shape[0],vox[0]),'y':coords(mask_xyz.shape[1],vox[1]),'z':coords(mask_xyz.shape[2],vox[2])}; m=mask_xyz.astype(np.float32); e=eps0(fluid)+(eps0(solid)-eps0(fluid))*m; poles=[]
 for med,phase in ((fluid,1-m),(solid,m)):
  for aa,cc in getattr(med,'poles',()): poles.append((td.SpatialDataArray(np.full(m.shape,aa,np.complex64),coords=c),td.SpatialDataArray((phase*cc).astype(np.complex64),coords=c)))
 da=td.SpatialDataArray(e.astype(np.float32),coords=c)
 return td.CustomPoleResidue(eps_inf=da,poles=tuple(poles),interp_method='nearest',subpixel=False) if poles else td.CustomMedium(permittivity=da,interp_method='nearest',subpixel=False)

def selected_polarizations(a):
 return ('x','z') if a.polarizations=='both' else (('x',) if a.polarizations=='Ex' else ('z',))

def absorbing_boundary(a):
 if a.absorbing_boundary=='pml': spec=td.PML(num_layers=a.pml_layers)
 elif a.absorbing_boundary=='stable_pml':
  cls=getattr(td,'StablePML',None)
  if cls is None: raise RuntimeError('This Tidy3D version does not expose td.StablePML; use --absorbing-boundary absorber')
  spec=cls(num_layers=a.pml_layers)
 else: spec=td.Absorber(num_layers=a.absorber_layers)
 return td.Boundary(minus=spec,plus=spec)

def geometry_report(a,mask,root):
 vox=np.array([a.voxel_x_nm,a.voxel_y_nm,a.voxel_z_nm],float)
 shape_xyz=np.array(mask.shape[::-1],int); dims=shape_xyz*vox
 # Opposing-face phase fractions and direct mismatch are diagnostics, not strict periodicity proofs.
 faces={
  'x_minus':float(mask[:,:,0].mean()),'x_plus':float(mask[:,:,-1].mean()),
  'y_minus':float(mask[:,0,:].mean()),'y_plus':float(mask[:,-1,:].mean()),
  'z_minus':float(mask[0,:,:].mean()),'z_plus':float(mask[-1,:,:].mean())}
 mismatch={'x':float(np.mean(mask[:,:,0]!=mask[:,:,-1])),'y':float(np.mean(mask[:,0,:]!=mask[:,-1,:])),'z':float(np.mean(mask[0,:,:]!=mask[-1,:,:]))}
 report={'shape_zyx':list(map(int,mask.shape)),'unique_labels':[0,1],'solid_fraction':float(mask.mean()),'voxel_nm_xyz':vox.tolist(),'cell_nm_xyz':dims.tolist(),'cell_um_xyz':(dims/1000).tolist(),'repeated_slab_thickness_um':float(dims[1]*a.y_periods/1000),'boundary_solid_fractions':faces,'opposite_plane_mismatch_fraction':mismatch,'note':'Opposite voxel-center planes need not match exactly; mismatch is a warning metric, not a periodicity proof.'}
 d=root/'geometry_check';d.mkdir(parents=True,exist_ok=True);(d/'geometry_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
 fig,axs=plt.subplots(3,5,figsize=(14,8),constrained_layout=True)
 positions=(.1,.3,.5,.7,.9)
 for row,(axis,name) in enumerate(((0,'z'),(1,'y'),(2,'x'))):
  n=mask.shape[axis]
  for col,f in enumerate(positions):
   i=min(n-1,int(round(f*(n-1))))
   sl=np.take(mask,i,axis=axis)
   axs[row,col].imshow(sl,cmap='gray_r',origin='lower',interpolation='nearest');axs[row,col].set_title(f'{name} index {i}');axs[row,col].axis('off')
 fig.suptitle(f'{a.sample_name}: unit-cell label slices (black=solid)');fig.savefig(d/'unit_cell_contact_sheet.png',dpi=180);plt.close(fig)
 return report

def build(a,mask,solid,fluid,env,pol,reference=False):
 # Repeat only in y. x/z periodicity is supplied by boundary conditions.
 slab=np.tile(mask,(1,a.y_periods,1)); xyz=np.transpose(slab,(2,1,0)); vox=np.array([a.voxel_x_nm,a.voxel_y_nm,a.voxel_z_nm])/1000; cell=np.array(xyz.shape)*vox; ly=cell[1]
 structure=None if reference else td.Structure(geometry=td.Box(size=tuple(cell),center=(0,0,0)),medium=custom(xyz,vox,solid,fluid),name='periodic_slab')
 sim_y=ly+2*a.air_buffer_um; src_y=ly/2+a.source_gap_um; r_y=ly/2+a.monitor_gap_um; t_y=-ly/2-a.monitor_gap_um
 if not (ly/2<r_y<src_y<sim_y/2): raise ValueError('Upper monitor/source ordering invalid; increase air buffer')
 if not (-sim_y/2<t_y<-ly/2): raise ValueError('Transmission monitor outside simulation')
 wl=np.linspace(a.wavelength_min_nm/1000,a.wavelength_max_nm/1000,a.n_wavelengths); freqs=np.sort(td.C_0/wl); f0=.5*(td.C_0/(a.source_max_nm/1000)+td.C_0/(a.source_min_nm/1000)); fw=td.C_0/(a.source_min_nm/1000)-td.C_0/(a.source_max_nm/1000)
 source=td.PlaneWave(center=(0,src_y,0),size=(td.inf,0,td.inf),source_time=td.GaussianPulse(freq0=f0,fwidth=fw),direction='-',pol_angle=0 if pol=='x' else np.pi/2,name=f'plane_wave_E{pol}')
 monitors=[td.FluxMonitor(center=(0,r_y,0),size=(td.inf,0,td.inf),freqs=freqs,normal_dir='+',name='reflection_plane'),td.FluxMonitor(center=(0,t_y,0),size=(td.inf,0,td.inf),freqs=freqs,normal_dir='-',name='transmission_plane')]
 bx=td.Boundary(minus=td.Periodic(),plus=td.Periodic()); by=absorbing_boundary(a); bz=td.Boundary(minus=td.Periodic(),plus=td.Periodic())
 sim=td.Simulation(size=(cell[0],sim_y,cell[2]),center=(0,0,0),medium=env,structures=[] if reference else [structure],sources=[source],monitors=monitors,boundary_spec=td.BoundarySpec(x=bx,y=by,z=bz),grid_spec=td.GridSpec.uniform(dl=a.grid_dl_nm/1000),run_time=a.run_time_ps*1e-12,shutoff=a.shutoff,normalize_index=None)
 return sim,{'cell_um_xyz':cell.tolist(),'slab_y_periods':a.y_periods,'slab_thickness_um':ly,'source_y_um':src_y,'reflection_monitor_y_um':r_y,'transmission_monitor_y_um':t_y,'boundary_x':'periodic','boundary_y':a.absorbing_boundary,'boundary_z':'periodic'}

def paths(a):
 root=a.output_root/f'{a.sample_name}_yp{a.y_periods}_d{a.grid_dl_nm:g}_t{a.run_time_ps:g}'; return root,root/'hdf5',root/'processed'
def flux(data,name): return np.asarray(data[name].flux,float)

import numpy as np

def finite_min(values):
  values = np.asarray(values, dtype=float)
  finite_values = values[np.isfinite(values)]
  return float(np.min(finite_values)) if finite_values.size else None


def finite_max(values):
  values = np.asarray(values, dtype=float)
  finite_values = values[np.isfinite(values)]
  return float(np.max(finite_values)) if finite_values.size else None

def process(a):
 root,h5,out=paths(a); out.mkdir(parents=True,exist_ok=True); pols={};raw=[]
 tol=a.physical_tolerance
 for pol in selected_polarizations(a):
  ref=td.SimulationData.from_file(h5/f'reference_E{pol}.hdf5');dat=td.SimulationData.from_file(h5/f'sample_E{pol}.hdf5')
  ru=flux(ref,'reflection_plane');rd=flux(ref,'transmission_plane');su=flux(dat,'reflection_plane');sd=flux(dat,'transmission_plane')
  inc=-ru;refl=su-ru;scale=float(np.nanmax(np.abs(inc)));floor=scale*1e-8
  balance=np.abs(inc-rd)/np.maximum(np.abs(inc),floor)
  ref_valid=np.isfinite(inc+rd+balance)&(inc>floor)&(rd>floor)&(balance<.01)
  R=np.full_like(inc,np.nan);T=np.full_like(inc,np.nan);R[ref_valid]=refl[ref_valid]/inc[ref_valid];T[ref_valid]=sd[ref_valid]/rd[ref_valid];A=1-R-T
  physical=np.isfinite(R+T+A)&(R>=-tol)&(R<=1+tol)&(T>=-tol)&(T<=1+tol)&(A>=-tol)&(A<=1+tol)
  valid=ref_valid&physical
  f=np.asarray(dat['reflection_plane'].flux.f);wl=1000*td.C_0/f;o=np.argsort(wl)
  pols[pol]={'wl':wl[o],'R':R[o],'T':T[o],'A':A[o],'ref':ref_valid[o],'physical':physical[o],'valid':valid[o]}
  for row in zip(wl[o],ru[o],rd[o],su[o],sd[o],inc[o],refl[o],balance[o],R[o],T[o],A[o],ref_valid[o],physical[o],valid[o]):raw.append((pol,*row))
 with (out/'raw_flux_diagnostics.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.writer(f);w.writerow(['polarization','wavelength_nm','reference_upper','reference_lower','sample_upper','sample_lower','incident','reflected','reference_balance_error','R','T','A','valid_reference','valid_physical','valid_final']);w.writerows(raw)
 names=list(pols);wl=pols[names[0]]['wl']
 if len(names)==2:
  avg={q:.5*(pols[names[0]][q]+pols[names[1]][q]) for q in ('R','T','A')};ref=pols[names[0]]['ref']&pols[names[1]]['ref'];valid=pols[names[0]]['valid']&pols[names[1]]['valid']
  header=['wavelength_nm','R_Ex','R_Ez','R_unpolarized','T_Ex','T_Ez','T_unpolarized','A_Ex','A_Ez','A_unpolarized','valid_reference','valid_final']
  rows=zip(wl,pols['x']['R'],pols['z']['R'],avg['R'],pols['x']['T'],pols['z']['T'],avg['T'],pols['x']['A'],pols['z']['A'],avg['A'],ref,valid)
  pol_rms=float(np.sqrt(np.nanmean((pols['x']['R']-pols['z']['R'])**2)))
 else:
  avg={q:pols[names[0]][q] for q in ('R','T','A')};ref=pols[names[0]]['ref'];valid=pols[names[0]]['valid'];header=['wavelength_nm','R','T','A','valid_reference','valid_final'];rows=zip(wl,avg['R'],avg['T'],avg['A'],ref,valid);pol_rms=None
 with (out/'spectra.csv').open('w',newline='',encoding='utf-8') as f:w=csv.writer(f);w.writerow(header);w.writerows(rows)
 finite=np.isfinite(avg['R']+avg['T']+avg['A']);accepted=bool(np.mean(ref)>.99 and np.mean(valid)>.99)
 qc={'boundary':a.absorbing_boundary,'polarizations':a.polarizations,'valid_reference_fraction':float(np.mean(ref)),'physical_fraction':float(np.mean(valid)),'minimum_R':finite_min(avg['R']),'maximum_R':finite_max(avg['R']),'minimum_T':finite_min(avg['T']),'maximum_T':finite_max(avg['T']),'minimum_A':finite_min(avg['A']),'maximum_A':finite_max(avg['A']),'polarization_R_rms_difference':pol_rms,'accepted':accepted}
 (out/'qc.json').write_text(json.dumps(qc,indent=2),encoding='utf-8');print(json.dumps(qc,indent=2))
 fig,ax=plt.subplots(figsize=(8.5,5));
 for q in ('R','T','A'):ax.plot(wl,avg[q],label=q)
 ax.axhline(0,color='k',lw=.7);ax.axhline(1,color='k',lw=.7,ls=':');ax.set(xlabel='Wavelength (nm)',ylabel='Fraction',title=a.sample_name);ax.grid(alpha=.25);ax.legend()
 if accepted:ax.set_ylim(-.1,1.1)
 else:
  ax.text(.5,.5,'FAILED QC',transform=ax.transAxes,ha='center',va='center',fontsize=30,color='red',alpha=.45,weight='bold')
 fig.tight_layout();fig.savefig(out/'spectra.png',dpi=240);plt.close(fig)
 if not accepted:
  fig,ax=plt.subplots(figsize=(8.5,5));
  for q in ('R','T','A'):ax.semilogy(wl,np.maximum(np.abs(avg[q]),1e-30),label=f'|{q}|')
  ax.set(xlabel='Wavelength (nm)',ylabel='Absolute magnitude (log scale)',title=a.sample_name+' FAILED QC');ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(out/'failed_qc_log_magnitude.png',dpi=240);plt.close(fig)
  print('ERROR: QC failed. Results are invalid.',file=sys.stderr)
  if a.fail_on_qc:raise SystemExit(2)
 return accepted

def load_csv(path):
 d=np.genfromtxt(path,delimiter=',',names=True,encoding='utf-8-sig')
 return {name:np.atleast_1d(np.asarray(d[name],float)) for name in d.dtype.names}

def save_figure(fig,path,dpi=220):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 b=BytesIO();fig.savefig(b,format='png',dpi=dpi,bbox_inches='tight');path.write_bytes(b.getvalue());b.close()

def display_rgb_from_colour_result(
    colour_result,
):
    """
    Extract calculated sRGB and make it safe for display.

    The colour-science conversion can return values slightly
    below zero or above one for out-of-gamut colours. Clipping
    is needed for an on-screen colour patch, but the original
    unclipped values remain preserved in the JSON output.
    """

    if "sRGB" not in colour_result:
        raise KeyError(
            "Colour result does not contain an 'sRGB' section."
        )

    rgb_data = colour_result["sRGB"]

    required = (
        "r",
        "g",
        "b",
    )

    missing = [
        key
        for key in required
        if key not in rgb_data
    ]

    if missing:
        raise KeyError(
            "Missing sRGB value(s): "
            f"{missing}"
        )

    rgb_unclipped = np.array(
        [
            float(rgb_data["r"]),
            float(rgb_data["g"]),
            float(rgb_data["b"]),
        ],
        dtype=float,
    )

    if np.any(
        ~np.isfinite(rgb_unclipped)
    ):
        raise ValueError(
            "Calculated sRGB contains non-finite values: "
            f"{rgb_unclipped}"
        )

    rgb_display = np.clip(
        rgb_unclipped,
        0.0,
        1.0,
    )

    return (
        rgb_unclipped,
        rgb_display,
    )


def save_calculated_colour_patch(
    colour_result,
    output_directory,
    column,
    dpi=250,
):
    """
    Save a plain rectangle showing the calculated display colour.
    """

    (
        rgb_unclipped,
        rgb_display,
    ) = display_rgb_from_colour_result(
        colour_result
    )

    hex_value = (
        colour_result
        .get("Hex", {})
        .get("hex", None)
    )

    fig, axis = plt.subplots(
        figsize=(5.0, 3.5),
    )

    axis.set_facecolor(
        rgb_display
    )

    axis.set_xticks([])
    axis.set_yticks([])

    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(1.2)

    title = (
        f"Calculated colour: {column}"
    )

    if hex_value is not None:
        title += f"\n{hex_value}"

    axis.set_title(
        title,
        fontsize=11,
        pad=10,
    )

    fig.tight_layout()

    output_path = (
        Path(output_directory)
        / f"colour_patch_{column}.png"
    )

    save_figure(
        fig,
        output_path,
        dpi=dpi,
    )

    plt.close(fig)

    return {
        "figure": str(output_path),
        "sRGB_unclipped": {
            "r": float(
                rgb_unclipped[0]
            ),
            "g": float(
                rgb_unclipped[1]
            ),
            "b": float(
                rgb_unclipped[2]
            ),
        },
        "sRGB_display_clipped": {
            "r": float(
                rgb_display[0]
            ),
            "g": float(
                rgb_display[1]
            ),
            "b": float(
                rgb_display[2]
            ),
        },
        "hex": hex_value,
    }


def load_rosch_macadam_optimal_colours(
    path,
):
    """
    Load smoothed Rösch-MacAdam optimal-colour coordinates.

    Required CSV columns:
        hue_deg
        a_smooth
        b_smooth
        L_smooth
        hex_smooth
    """

    path = Path(path).resolve()

    if not path.exists():
        raise FileNotFoundError(
            path
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(
            file
        )

        if reader.fieldnames is None:
            raise ValueError(
                "The Rösch-MacAdam CSV has no header."
            )

        required = {
            "hue_deg",
            "a_smooth",
            "b_smooth",
            "L_smooth",
            "hex_smooth",
        }

        missing = (
            required
            - set(reader.fieldnames)
        )

        if missing:
            raise ValueError(
                "Missing Rösch-MacAdam column(s): "
                f"{sorted(missing)}. "
                f"Available columns: "
                f"{reader.fieldnames}"
            )

        for row in reader:
            try:
                hue = float(
                    row["hue_deg"]
                )

                a_value = float(
                    row["a_smooth"]
                )

                b_value = float(
                    row["b_smooth"]
                )

                lightness = float(
                    row["L_smooth"]
                )

                hex_value = (
                    row["hex_smooth"]
                    .strip()
                )

            except (
                TypeError,
                ValueError,
            ):
                continue

            if not np.all(
                np.isfinite(
                    [
                        hue,
                        a_value,
                        b_value,
                        lightness,
                    ]
                )
            ):
                continue

            if not hex_value.startswith(
                "#"
            ):
                continue

            rows.append(
                {
                    "hue_deg": hue % 360.0,
                    "a_smooth": a_value,
                    "b_smooth": b_value,
                    "L_smooth": lightness,
                    "hex_smooth": hex_value,
                }
            )

    if len(rows) < 3:
        raise ValueError(
            "Too few valid Rösch-MacAdam rows "
            f"were read from {path}."
        )

    rows.sort(
        key=lambda row: (
            row["hue_deg"]
        )
    )

    return rows


def circular_hue_distance(
    hue_a,
    hue_b,
):
    """
    Return shortest angular distance in degrees.
    """

    difference = np.abs(
        hue_a
        - hue_b
    )

    return np.minimum(
        difference,
        360.0 - difference,
    )


def select_optimal_hue_markers(
    rows,
    hue_step_deg,
):
    """
    Select the CSV entry closest to each requested hue.

    This is preferable to simply taking every Nth row because
    the stored hue values are close to, but not exactly, integer
    degrees.
    """

    if not (
        0.0
        < hue_step_deg
        <= 180.0
    ):
        raise ValueError(
            "--optimal-hue-step-deg must "
            "be greater than 0 and no larger than 180."
        )

    stored_hues = np.array(
        [
            row["hue_deg"]
            for row in rows
        ],
        dtype=float,
    )

    target_hues = np.arange(
        0.0,
        360.0,
        hue_step_deg,
        dtype=float,
    )

    selected = []
    used_indices = set()

    for target_hue in target_hues:
        distances = (
            circular_hue_distance(
                stored_hues,
                target_hue,
            )
        )

        index = int(
            np.argmin(
                distances
            )
        )

        if index in used_indices:
            continue

        used_indices.add(index)

        selected.append(
            rows[index]
        )

    return selected


def cielab_ab_background(a_min,a_max,b_min,b_max,lightness=60.0,resolution=600):
    """Constant-L* CIELAB a*b* plane converted to D65 sRGB for display."""
    resolution=int(np.clip(resolution,64,1600))
    aa=np.linspace(float(a_min),float(a_max),resolution);bb=np.linspace(float(b_min),float(b_max),resolution)
    A,B=np.meshgrid(aa,bb);L=np.full_like(A,float(np.clip(lightness,0.0,100.0)))
    fy=(L+16.0)/116.0;fx=fy+A/500.0;fz=fy-B/200.0;delta=6.0/29.0
    def finv(t): return np.where(t>delta,t**3,3.0*delta**2*(t-4.0/29.0))
    X=0.95047*finv(fx);Y=finv(fy);Z=1.08883*finv(fz)
    linear=np.stack((3.2404542*X-1.5371385*Y-0.4985314*Z,-0.9692660*X+1.8760108*Y+0.0415560*Z,0.0556434*X-0.2040259*Y+1.0572252*Z),axis=-1)
    rgb=np.where(linear<=0.0031308,12.92*linear,1.055*np.maximum(linear,0.0)**(1.0/2.4)-0.055)
    return np.clip(rgb,0.0,1.0)

def add_cielab_colour_background(axis,lightness,opacity=0.55,resolution=600):
    """Draw the constant-L* colour plane without changing existing limits."""
    opacity=float(np.clip(opacity,0.0,1.0))
    if opacity<=0.0: return None
    x0,x1=axis.get_xlim();y0,y1=axis.get_ylim()
    image=cielab_ab_background(x0,x1,y0,y1,lightness,resolution)
    artist=axis.imshow(image,extent=(x0,x1,y0,y1),origin='lower',interpolation='bilinear',alpha=opacity,aspect='auto',zorder=-20)
    axis.set_xlim(x0,x1);axis.set_ylim(y0,y1)
    return artist

def save_cielab_ab_figure(
    colour_result,
    rosch_macadam_csv,
    output_directory,
    column,
    hue_step_deg=15.0,
    dpi=250,
    colour_background=True,
    background_opacity=0.55,
    background_lightness=None,
    background_resolution=600,
):
    """
    Plot the Rösch-MacAdam optimal-colour boundary and the
    calculated colour in the CIELAB a*b* plane.
    """

    if "CIELAB" not in colour_result:
        raise KeyError(
            "Colour result does not contain "
            "a 'CIELAB' section."
        )

    lab = colour_result[
        "CIELAB"
    ]

    required = (
        "L",
        "a",
        "b",
    )

    missing = [
        key
        for key in required
        if key not in lab
    ]

    if missing:
        raise KeyError(
            "Missing calculated CIELAB value(s): "
            f"{missing}"
        )

    calculated_L = float(
        lab["L"]
    )

    calculated_a = float(
        lab["a"]
    )

    calculated_b = float(
        lab["b"]
    )

    (
        rgb_unclipped,
        rgb_display,
    ) = display_rgb_from_colour_result(
        colour_result
    )

    rows = (
        load_rosch_macadam_optimal_colours(
            rosch_macadam_csv
        )
    )

    selected = (
        select_optimal_hue_markers(
            rows,
            hue_step_deg,
        )
    )

    optimal_a = np.array(
        [
            row["a_smooth"]
            for row in selected
        ],
        dtype=float,
    )

    optimal_b = np.array(
        [
            row["b_smooth"]
            for row in selected
        ],
        dtype=float,
    )

    optimal_colours = [
        row["hex_smooth"]
        for row in selected
    ]

    # Full smoothed boundary as a light guide line.
    full_a = np.array(
        [
            row["a_smooth"]
            for row in rows
        ],
        dtype=float,
    )

    full_b = np.array(
        [
            row["b_smooth"]
            for row in rows
        ],
        dtype=float,
    )

    # Close the boundary visually.
    full_a_closed = np.append(
        full_a,
        full_a[0],
    )

    full_b_closed = np.append(
        full_b,
        full_b[0],
    )

    fig, axis = plt.subplots(
        figsize=(8.5, 8.0),
    )

    axis.plot(
        full_a_closed,
        full_b_closed,
        color="0.65",
        linewidth=1.0,
        alpha=0.8,
        label=(
            "Smoothed Rösch-MacAdam "
            "maximum-chroma boundary"
        ),
        zorder=1,
    )

    axis.scatter(
        optimal_a,
        optimal_b,
        c=optimal_colours,
        marker="o",
        s=72,
        edgecolors="black",
        linewidths=0.45,
        label=(
            "Optimal colours "
            f"at approximately {hue_step_deg:g}° spacing"
        ),
        zorder=2,
    )

    axis.scatter(
        [calculated_a],
        [calculated_b],
        c=[
            rgb_display
        ],
        marker="s",
        s=190,
        edgecolors="black",
        linewidths=1.6,
        label="Calculated colour",
        zorder=5,
    )

    annotation = (
        f"Calculated colour\n"
        f"$L^*$ = {calculated_L:.2f}\n"
        f"$a^*$ = {calculated_a:.2f}\n"
        f"$b^*$ = {calculated_b:.2f}"
    )

    axis.annotate(
        annotation,
        xy=(
            calculated_a,
            calculated_b,
        ),
        xytext=(
            12,
            12,
        ),
        textcoords="offset points",
        fontsize=10,
        color="black",
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "white",
            "edgecolor": "0.35",
            "alpha": 0.92,
        },
        arrowprops={
            "arrowstyle": "-",
            "color": "0.3",
            "linewidth": 0.8,
        },
        zorder=6,
    )

    axis.axhline(
        0.0,
        color="0.75",
        linewidth=0.8,
        zorder=0,
    )

    axis.axvline(
        0.0,
        color="0.75",
        linewidth=0.8,
        zorder=0,
    )

    all_a = np.concatenate(
        [
            full_a,
            np.array(
                [
                    calculated_a
                ]
            ),
        ]
    )

    all_b = np.concatenate(
        [
            full_b,
            np.array(
                [
                    calculated_b
                ]
            ),
        ]
    )

    margin = 12.0

    axis.set_xlim(
        float(
            np.min(all_a)
            - margin
        ),
        float(
            np.max(all_a)
            + margin
        ),
    )

    axis.set_ylim(
        float(
            np.min(all_b)
            - margin
        ),
        float(
            np.max(all_b)
            + margin
        ),
    )

    axis.set_aspect(
        "equal",
        adjustable="box",
    )

    background_L = calculated_L if background_lightness is None else float(background_lightness)
    if colour_background:
        add_cielab_colour_background(axis,background_L,background_opacity,background_resolution)

    axis.set_xlabel(
        r"CIELAB $a^*$"
    )

    axis.set_ylabel(
        r"CIELAB $b^*$"
    )

    axis.set_title(
        "Calculated colour and "
        "Rösch-MacAdam optimal colours"
    )

    axis.grid(
        True,
        alpha=0.20,
    )

    axis.legend(
        loc="best",
        framealpha=0.95,
    )

    fig.tight_layout()

    output_path = (
        Path(output_directory)
        / f"colour_CIELAB_ab_{column}.png"
    )

    save_figure(
        fig,
        output_path,
        dpi=dpi,
    )

    plt.close(fig)

    return {
        "figure": str(
            output_path
        ),
        "rosch_macadam_csv": str(
            Path(
                rosch_macadam_csv
            ).resolve()
        ),
        "optimal_hue_spacing_deg": float(
            hue_step_deg
        ),
        "number_of_optimal_markers": int(
            len(selected)
        ),
        "CIELAB_background": {
            "enabled": bool(colour_background),
            "opacity": float(background_opacity),
            "lightness_Lstar": float(background_L),
            "resolution": int(np.clip(background_resolution,64,1600)),
            "whitepoint": "D65",
            "display_space": "sRGB",
            "out_of_gamut_handling": "channel clipping for display only",
        },
        "calculated_colour": {
            "L": calculated_L,
            "a": calculated_a,
            "b": calculated_b,
            "sRGB_unclipped": {
                "r": float(
                    rgb_unclipped[0]
                ),
                "g": float(
                    rgb_unclipped[1]
                ),
                "b": float(
                    rgb_unclipped[2]
                ),
            },
            "sRGB_display_clipped": {
                "r": float(
                    rgb_display[0]
                ),
                "g": float(
                    rgb_display[1]
                ),
                "b": float(
                    rgb_display[2]
                ),
            },
        },
    }

def colour_action(a):
    """
    Calculate colour properties from a simulated spectrum.

    The calculated spectrum is interpolated onto an exact 1 nm
    wavelength grid before it is passed to colour-science. This
    satisfies the ASTM E308 spectral-interval requirements.

    Spectral values are expected to be fractional reflectance in
    the range 0 to 1, not percentages.
    """

    if not a.calculated_spectrum:
        raise ValueError(
            "colour requires --calculated-spectrum"
        )

    calculated_path = (
        a.calculated_spectrum.resolve()
    )

    if not calculated_path.exists():
        raise FileNotFoundError(
            calculated_path
        )

    data = load_csv(
        calculated_path
    )

    column = a.colour_column

    if column not in data:
        raise KeyError(
            f"Colour column '{column}' is absent. "
            f"Available columns: {list(data)}"
        )

    if "wavelength_nm" not in data:
        raise KeyError(
            "The calculated spectrum does not contain "
            "a 'wavelength_nm' column."
        )

    wavelength_nm = np.asarray(
        data["wavelength_nm"],
        dtype=float,
    )

    reflectance = np.asarray(
        data[column],
        dtype=float,
    )

    # Remove non-finite rows.
    finite = (
        np.isfinite(wavelength_nm)
        & np.isfinite(reflectance)
    )

    wavelength_nm = wavelength_nm[finite]
    reflectance = reflectance[finite]

    if wavelength_nm.size < 3:
        raise ValueError(
            "Fewer than three finite spectral points "
            "are available for colour calculation."
        )

    # Sort by wavelength.
    order = np.argsort(
        wavelength_nm
    )

    wavelength_nm = wavelength_nm[order]
    reflectance = reflectance[order]

    # Remove duplicate wavelengths. np.interp requires a
    # monotonically increasing wavelength coordinate.
    wavelength_nm, unique_indices = np.unique(
        wavelength_nm,
        return_index=True,
    )

    reflectance = reflectance[
        unique_indices
    ]

    # Reflectance must be a fraction between 0 and 1.
    # Do not multiply by 100.
    reflectance = np.clip(
        reflectance,
        0.0,
        1.0,
    )

    # Requested colour-science interval.
    requested_min_nm = 360
    requested_max_nm = 830

    available_min_nm = float(
        np.min(wavelength_nm)
    )

    available_max_nm = float(
        np.max(wavelength_nm)
    )

    # Do not extrapolate beyond the calculated spectrum.
    interpolation_min_nm = int(
        np.ceil(
            max(
                requested_min_nm,
                available_min_nm,
            )
        )
    )

    interpolation_max_nm = int(
        np.floor(
            min(
                requested_max_nm,
                available_max_nm,
            )
        )
    )

    if (
        interpolation_max_nm
        - interpolation_min_nm
        < 20
    ):
        raise ValueError(
            "The calculated spectrum does not cover "
            "a sufficiently broad visible interval. "
            f"Available interval: "
            f"{available_min_nm:.1f} to "
            f"{available_max_nm:.1f} nm. "
            f"Usable colour interval: "
            f"{interpolation_min_nm} to "
            f"{interpolation_max_nm} nm."
        )

    # Exact integer 1 nm wavelength grid.
    wavelength_1nm = np.arange(
        interpolation_min_nm,
        interpolation_max_nm + 1,
        1.0,
        dtype=float,
    )

    reflectance_1nm = np.interp(
        wavelength_1nm,
        wavelength_nm,
        reflectance,
    )

    # Protect against tiny interpolation roundoff.
    reflectance_1nm = np.clip(
        reflectance_1nm,
        0.0,
        1.0,
    )

    # Import the user's colour conversion script.
    import importlib.util

    colour_script = (
        a.colour_script.resolve()
    )

    if not colour_script.exists():
        raise FileNotFoundError(
            colour_script
        )

    module_spec = (
        importlib.util.spec_from_file_location(
            "user_colour_props",
            colour_script,
        )
    )

    if (
        module_spec is None
        or module_spec.loader is None
    ):
        raise ImportError(
            "Could not construct an import specification "
            f"for {colour_script}"
        )

    colour_module = (
        importlib.util.module_from_spec(
            module_spec
        )
    )

    module_spec.loader.exec_module(
        colour_module
    )

    if not hasattr(
        colour_module,
        "compute_color_properties",
    ):
        raise AttributeError(
            f"{colour_script} does not define "
            "'compute_color_properties'."
        )

    result = (
        colour_module.compute_color_properties(
            wavelength_1nm,
            reflectance_1nm,
            calculate_performance=(
                not a.disable_colour_performance
            ),
        )
    )

    output_directory = (
        calculated_path.parent
    )

    colour_patch_info = (
        save_calculated_colour_patch(
            colour_result=result,
            output_directory=output_directory,
            column=column,
            dpi=a.colour_figure_dpi,
        )
    )

    cielab_figure_info = (
        save_cielab_ab_figure(
            colour_result=result,
            rosch_macadam_csv=(
                a.rosch_macadam_csv
            ),
            output_directory=output_directory,
            column=column,
            hue_step_deg=(
                a.optimal_hue_step_deg
            ),
            dpi=a.colour_figure_dpi,
            colour_background=(not a.no_cielab_colour_background),
            background_opacity=a.cielab_background_opacity,
            background_lightness=a.cielab_background_lightness,
            background_resolution=a.cielab_background_resolution,
        )
    )

    # Save the exact interpolated spectrum used for colour.
    interpolated_path = (
        output_directory
        / f"colour_input_1nm_{column}.csv"
    )

    with interpolated_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(file)

        writer.writerow(
            [
                "wavelength_nm",
                column,
            ]
        )

        writer.writerows(
            zip(
                wavelength_1nm,
                reflectance_1nm,
            )
        )

    output = (
        output_directory
        / f"colour_{column}.json"
    )

    output_payload = {
        "source_spectrum": str(
            calculated_path
        ),
        "source_column": column,
        "input_value_convention": (
            "fractional reflectance, clipped to 0..1"
        ),
        "interpolation": {
            "wavelength_min_nm": float(
                wavelength_1nm[0]
            ),
            "wavelength_max_nm": float(
                wavelength_1nm[-1]
            ),
            "wavelength_step_nm": 1.0,
            "number_of_points": int(
                wavelength_1nm.size
            ),
            "method": "linear interpolation",
            "extrapolation": False,
            "interpolated_csv": str(
                interpolated_path
            ),
        },
        "colour_properties": result,
        "generated_figures": {
            "colour_patch": (
                colour_patch_info
            ),
            "CIELAB_ab_plot": (
                cielab_figure_info
            ),
        },
    }

    output.write_text(
        json.dumps(
            output_payload,
            indent=2,
            default=float,
        ),
        encoding="utf-8",
    )

    # Create a QC plot showing original and interpolated spectra.
    fig, axis = plt.subplots(
        figsize=(9, 5.2)
    )

    axis.plot(
        wavelength_nm,
        reflectance,
        "o",
        markersize=3,
        alpha=0.55,
        label="Original calculated points",
    )

    axis.plot(
        wavelength_1nm,
        reflectance_1nm,
        color="black",
        linewidth=1.8,
        label="1 nm interpolated spectrum",
    )

    axis.set(
        xlabel="Wavelength (nm)",
        ylabel="Fractional reflectance",
        title=(
            f"Colour calculation input: "
            f"{column}"
        ),
    )

    axis.set_xlim(
        wavelength_1nm[0],
        wavelength_1nm[-1],
    )

    axis.set_ylim(
        bottom=0,
    )

    axis.grid(
        True,
        alpha=0.25,
    )

    axis.legend()

    fig.tight_layout()

    save_figure(
        fig,
        output_directory
        / f"colour_input_1nm_{column}.png",
    )

    plt.close(fig)

    print(
        json.dumps(
            output_payload,
            indent=2,
            default=float,
        )
    )


def main():
 a=cli().parse_args()
 if a.action=='colour': colour_action(a); return
 if a.input_tif is None: raise ValueError(f'{a.action} requires --input-tif')
 if a.y_periods < 1: raise ValueError('--y-periods must be at least 1')
 mask=read_mask(a); root,h5,out=paths(a); root.mkdir(parents=True,exist_ok=True)
 if a.action=='inspect': print(json.dumps({'path':str(a.input_tif.resolve()),'sha256':sha(a.input_tif),'shape_zyx':list(mask.shape),'solid_fraction':float(mask.mean()),'voxel_nm_xyz':[a.voxel_x_nm,a.voxel_y_nm,a.voxel_z_nm],'cell_um_xyz':(np.array(mask.shape[::-1])*np.array([a.voxel_x_nm,a.voxel_y_nm,a.voxel_z_nm])/1000).tolist(),'y_periods':a.y_periods},indent=2)); return
 if a.action=='geometry-check': print(json.dumps(geometry_report(a,mask,root),indent=2)); return
 solid,sinfo=medium(a.solid_material,a.n_solid,a.solid_nk_file,'solid',a,root); fluid,finfo=medium(a.fluid_material,a.n_fluid,a.fluid_nk_file,'fluid',a,root); env=td.Medium(permittivity=a.n_environment**2,name='environment')
 if a.action=='material-check': print(json.dumps({'solid':sinfo,'fluid':finfo,'status':'material fit accepted; no cloud task submitted'},indent=2)); return
 sims={}; geom=None
 for pol in selected_polarizations(a):
  for kind in ('reference','sample'): sims[(pol,kind)],geom=build(a,mask,solid,fluid,env,pol,kind=='reference')
 meta={'input':{'path':str(a.input_tif.resolve()),'sha256':sha(a.input_tif),'shape_zyx':list(mask.shape),'solid_fraction':float(mask.mean())},'source_metadata':json.loads(a.metadata_json.read_text()) if a.metadata_json and a.metadata_json.exists() else None,'geometry':geom,'solid_material':sinfo,'fluid_material':finfo,'environment_n':a.n_environment,'numerics':{'grid_dl_nm':a.grid_dl_nm,'run_time_ps':a.run_time_ps,'shutoff':a.shutoff,'absorbing_boundary':a.absorbing_boundary,'pml_layers':a.pml_layers,'absorber_layers':a.absorber_layers,'air_buffer_um':a.air_buffer_um,'polarizations':a.polarizations},'physics':{'illumination':'normal incidence -y infinite plane wave','periodic_axes':['x','z'],'finite_axis':'y','R':'reference-subtracted net flux above slab / incident reference flux','T':'sample flux below slab / reference flux below slab','A':'1-R-T','NA_limitation':'none; total power per periodic cell'},'python':platform.python_version(),'tidy3d':td.__version__}; (root/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
 if a.action=='postprocess': process(a); return
 if a.action=='preview':
  d=root/'previews'; d.mkdir(exist_ok=True)
  for pol in selected_polarizations(a):
   sim=sims[(pol,'sample')]; sim.to_file(d/f'E{pol}.hdf5')
   for plane,kw in (('xy',{'z':0}),('yz',{'x':0}),('xz',{'y':0})):
    fig,ax=plt.subplots(figsize=(8,5)); sim.plot_eps(ax=ax,freq=td.C_0/0.55,**kw); ax.set_title(f'{a.sample_name}, E{pol}, {plane}'); fig.tight_layout(); fig.savefig(d/f'E{pol}_{plane}.png',dpi=180); plt.close(fig)
  print(json.dumps(meta,indent=2)); return
 # v2resume: (1) existing, readable HDF5 files are kept and not resubmitted;
 # (2) a failed client-side cost estimate is reported instead of aborting;
 # (3) every task id is printed for provenance. Physics and numerics unchanged.
 import h5py
 def _h5(key): return h5/f'{key[1]}_E{key[0]}.hdf5'
 def _done(key):
  p=_h5(key)
  if not (p.is_file() and p.stat().st_size>0): return False
  try:
   with h5py.File(p,'r'): return True
  except Exception as e:
   print(f'{p.name}: present but unreadable ({type(e).__name__}); will be resubmitted', flush=True); return False
 jobs={}; total=0; failed=[]
 for key,sim in sims.items():
  pol,kind=key
  if a.action=='run' and _done(key): print(f'E{pol} {kind}: existing {_h5(key).name} kept; not resubmitted', flush=True); continue
  job=web.Job(simulation=sim,task_name=f'{a.sample_name}_yp{a.y_periods}_E{pol}_{kind}',folder_name=a.folder_name,verbose=False); jobs[key]=job
  try:
   c=job.estimate_cost(); total+=c; print(f'E{pol} {kind}: {c:.4f} FlexCredits; task_id={job.task_id}', flush=True)
  except Exception as e:
   failed.append(f'E{pol} {kind}'); print(f'E{pol} {kind}: cost estimate FAILED ({type(e).__name__}: {e})', flush=True)
 print(f'Combined maximum estimated cost: {total:.4f} FlexCredits'+(f' (INCOMPLETE: estimate failed for {failed})' if failed else ''), flush=True)
 if a.action=='estimate':
  if failed: raise SystemExit(2)
  return
 if not a.yes_run: raise SystemExit('Run blocked: preview and estimate first, then add --yes-run')
 h5.mkdir(parents=True,exist_ok=True)
 for pol in selected_polarizations(a):
  for kind in ('reference','sample'):
   key=(pol,kind)
   if key in jobs:
    print(f'Running E{pol} {kind}: task_id={jobs[key].task_id}', flush=True); jobs[key].run(path=_h5(key)); print(f'Finished E{pol} {kind}: {_h5(key).name}', flush=True)
 process(a)
if __name__=='__main__': main()
