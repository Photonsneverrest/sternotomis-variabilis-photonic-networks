#!/usr/bin/env python3
"""Audit SHU4000 multicolour scaling, voxel spectral density, optical agreement, and DB ensemble convergence.

Reads original files in place and writes only to a new output directory.
Peak searches are restricted to 10-100 rad/um, as requested.
"""
from __future__ import annotations
import argparse, hashlib, json, math, re, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import tifffile
from scipy.fft import rfftn, fftfreq, rfftfreq
from scipy.interpolate import interp1d
from scipy.signal import find_peaks, peak_widths, savgol_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

COLOUR_MAP={'Blue':'DarkGreen','Green':'Turquoise','Yellow':'Yellow','Orange':'DB'}
TOMO_NAMES={'DB':'DB_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6','DarkGreen':'DG_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6','Turquoise':'T_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6','Yellow':'Y_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6'}
COLORS={'Blue':'#005A9C','Green':'#107C10','Yellow':'#D8A800','Orange':'#C43E00'}

def sha256(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def ensure_new(p):
 p=Path(p)
 if p.exists(): raise FileExistsError(f'Refusing existing output directory: {p}')
 p.mkdir(parents=True); return p
def json_load(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def infer_shape_and_cell(meta, tif):
    m = json_load(meta)

    # Read compressed TIFF page by page; do not use memory mapping.
    total_sum = 0.0
    total_count = 0
    max_value = 0

    with tifffile.TiffFile(tif) as tf:
        if not tf.series:
            raise ValueError(f"{tif}: no TIFF image series found")

        series = tf.series[0]
        shape = np.array(series.shape, dtype=int)

        for page in series.pages:
            plane = page.asarray()

            if plane.size == 0:
                continue

            max_value = max(max_value, int(plane.max()))
            total_sum += float(np.sum(plane, dtype=np.float64))
            total_count += int(plane.size)

    if total_count == 0:
        raise ValueError(f"{tif}: empty TIFF volume")

    mean_value = total_sum / total_count
    occupancy = mean_value / 255.0 if max_value > 1 else mean_value

    pc = m.get("periodic_cell", m)
    vox = np.array(
        pc.get("voxel_nm_xyz", m.get("voxel_nm_xyz", [])),
        dtype=float
    )
    cell = np.array(
        pc.get("cell_um_xyz", m.get("cell_um_xyz", [])),
        dtype=float
    )

    if vox.size != 3:
        raise ValueError(f"{meta}: missing voxel_nm_xyz")

    if cell.size != 3:
        cell = vox * np.array(shape[::-1]) / 1000

    reconstructed = vox * np.array(shape[::-1]) / 1000

    return shape, vox, cell, reconstructed, float(occupancy)

def radial_spectral_density(tif,voxel_nm_xyz):
 raw=tifffile.imread(tif)
 mask=(raw>0).astype(np.float32); phi=float(mask.mean()); delta=mask-phi
 voxel_um=np.array(voxel_nm_xyz,float)/1000
 nz,ny,nx=mask.shape; nvox=mask.size; voxel_volume=float(np.prod(voxel_um))
 ft=rfftn(delta,workers=-1)
 power=(voxel_volume/nvox)*(ft.real*ft.real+ft.imag*ft.imag)
 kz=2*np.pi*fftfreq(nz,d=voxel_um[2]);ky=2*np.pi*fftfreq(ny,d=voxel_um[1]);kx=2*np.pi*rfftfreq(nx,d=voxel_um[0])
 dk=min(2*np.pi/(nx*voxel_um[0]),2*np.pi/(ny*voxel_um[1]),2*np.pi/(nz*voxel_um[2]))
 kmax=float(np.sqrt(kx.max()**2+np.max(np.abs(ky))**2+np.max(np.abs(kz))**2));edges=np.arange(0,kmax+dk,dk)
 sums=np.zeros(len(edges)-1,float);counts=np.zeros(len(edges)-1,float)
 wx=np.ones(len(kx));wx[1:-1]=2
 for iz,z in enumerate(kz):
  kr=np.sqrt(z*z+ky[:,None]**2+kx[None,:]**2); val=power[iz]*wx[None,:]
  sums+=np.histogram(kr,bins=edges,weights=val)[0];counts+=np.histogram(kr,bins=edges,weights=np.broadcast_to(wx[None,:],kr.shape))[0]
 centers=.5*(edges[:-1]+edges[1:]);sd=np.divide(sums,counts,out=np.full_like(sums,np.nan),where=counts>0)
 valid=(counts>0)&(centers>0)
 return pd.DataFrame({'k_rad_per_um':centers[valid],'spectral_density_um3':sd[valid],'mode_count_weighted':counts[valid]}),phi

def peak_10_100(d):
 z=d[(d.k_rad_per_um>=10)&(d.k_rad_per_um<=100)].dropna(subset=['spectral_density_um3'])
 if z.empty: return np.nan,np.nan,False
 i=z.spectral_density_um3.idxmax();row=z.loc[i]
 edge=bool(abs(row.k_rad_per_um-z.k_rad_per_um.min())<1e-10 or abs(row.k_rad_per_um-z.k_rad_per_um.max())<1e-10)
 return float(row.k_rad_per_um),float(row.spectral_density_um3),edge

def spectral_compare(model,tomo):
 km,am,edge=peak_10_100(model);kt,at,tedge=peak_10_100(tomo)
 lo=max(10,model.k_rad_per_um.min(),tomo.k_rad_per_um.min());hi=min(100,model.k_rad_per_um.max(),tomo.k_rad_per_um.max())
 grid=np.linspace(lo,hi,1000);ym=np.interp(grid,model.k_rad_per_um,model.spectral_density_um3);yt=np.interp(grid,tomo.k_rad_per_um,tomo.spectral_density_um3)
 abs_nrmse=float(np.sqrt(np.mean((ym-yt)**2))/(np.ptp(yt) if np.ptp(yt)>0 else 1))
 ymn=ym/(ym.max() or 1);ytn=yt/(yt.max() or 1);shape_nrmse=float(np.sqrt(np.mean((ymn-ytn)**2)))
 int_rel=float(np.trapz(ym,grid)/np.trapz(yt,grid)-1) if np.trapz(yt,grid)!=0 else np.nan
 return {'model_peak_k_rad_per_um':km,'tomography_peak_k_rad_per_um':kt,'peak_deviation_percent':100*(km/kt-1),'model_peak_amplitude_um3':am,'tomography_peak_amplitude_um3':at,'absolute_nrmse':abs_nrmse,'shape_nrmse':shape_nrmse,'integral_relative_difference':int_rel,'model_peak_at_search_edge':edge,'tomography_peak_at_search_edge':tedge}

def read_spectrum(p):
 d=pd.read_csv(p); w='wavelength_nm';r='R_unpolarized' if 'R_unpolarized' in d.columns else None
 if not r or w not in d.columns:raise ValueError(f'{p}: missing wavelength_nm/R_unpolarized')
 if 'valid_final' in d.columns:d=d[d.valid_final.astype(str).str.lower().isin(['true','1'])]
 d=d[[w,r]].apply(pd.to_numeric,errors='coerce').dropna().sort_values(w);return d

def reflectance_metrics(model,tomo):
 lo=max(model.wavelength_nm.min(),tomo.wavelength_nm.min());hi=min(model.wavelength_nm.max(),tomo.wavelength_nm.max());grid=np.linspace(lo,hi,1200)
 m=np.interp(grid,model.wavelength_nm,model.R_unpolarized);t=np.interp(grid,tomo.wavelength_nm,tomo.R_unpolarized)
 def one(y):
  prom=max(.005,.08*np.ptp(y));pk,_=find_peaks(y,prominence=prom,distance=30);i=pk[np.argmax(y[pk])] if len(pk) else int(np.argmax(y));half=peak_widths(y,[i],rel_height=.5)[0][0]*(grid[1]-grid[0]) if 0<i<len(y)-1 else np.nan
  return grid[i],y[i],half,float(np.trapz(y,grid))
 mp,mr,mb,mi=one(m);tp,tr,tb,ti=one(t);mn=m/(m.max() or 1);tn=t/(t.max() or 1)
 return {'model_peak_nm':mp,'tomo_peak_nm':tp,'peak_shift_nm':mp-tp,'model_peak_R':mr,'tomo_peak_R':tr,'model_fwhm_nm':mb,'tomo_fwhm_nm':tb,'model_integrated_R_nm':mi,'tomo_integrated_R_nm':ti,'absolute_rmse':float(np.sqrt(np.mean((m-t)**2))),'normalized_shape_rmse':float(np.sqrt(np.mean((mn-tn)**2))),'spectral_correlation':float(np.corrcoef(mn,tn)[0,1])}

def main():
 p=argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
 p.add_argument('--project-root',type=Path,required=True);p.add_argument('--campaign-root',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--validate-only',action='store_true')
 a=p.parse_args();root=a.project_root.resolve();camp=a.campaign_root.resolve();manifest=camp/'00_MANIFESTS'/'case_manifest.csv'
 if not manifest.is_file():raise FileNotFoundError(manifest)
 cases=pd.read_csv(manifest);required={'display_colour','target_sample','config','scale_um_per_source_unit','target_kpeak_rad_per_um','voxel_nm_x','voxel_nm_y','voxel_nm_z','unit_cell','metadata'}
 if not required.issubset(cases.columns):raise ValueError(f'Missing manifest columns: {required-set(cases.columns)}')
 # Restrict to actual completed spectra and first config per non-Orange colour.
 analysis_manifest=sorted((camp/'04_ANALYSIS').glob('analysis_*/analysis_manifest.json'))[-1];am=json_load(analysis_manifest);spectra_map={(r['display_colour'],int(r['config'])):Path(r['path']) for r in am['source_spectra']}
 selected=[]
 for _,r in cases.iterrows():
  key=(r.display_colour,int(r.config))
  if key in spectra_map:selected.append((r,key,spectra_map[key]))
 missing=[]
 for r,key,sp in selected:
  for f in (Path(r.unit_cell),Path(r.metadata),sp):
   if not f.is_file():missing.append(str(f))
 if missing:raise FileNotFoundError('Missing source files:\n'+'\n'.join(missing))
 if a.validate_only:
  print(json.dumps({'status':'valid','selected_cases':len(selected),'analysis_manifest':str(analysis_manifest),'missing':missing},indent=2));return
 out=ensure_new(a.output_dir);(out/'01_SCALING_AUDIT').mkdir();(out/'02_SPECTRAL_DENSITY').mkdir();(out/'03_REFLECTANCE').mkdir();(out/'04_ENSEMBLE').mkdir();(out/'05_REPORT').mkdir();(out/'06_MANIFESTS').mkdir()
 audit=[];sd_metrics=[];refl_metrics=[];sd_cache={}
 for r,key,sp in selected:
  display,cfg=key;tif=Path(r.unit_cell);meta=Path(r.metadata);shape,vox,cell,recon,phi=infer_shape_and_cell(meta,tif)
  scale=float(r.scale_um_per_source_unit);source_box=15.87401052;expected_cell=source_box*scale
  audit.append({'display_colour':display,'target_sample':r.target_sample,'config':cfg,'scale_um_per_source_unit':scale,'target_kpeak_rad_per_um':r.target_kpeak_rad_per_um,'shape_z':shape[0],'shape_y':shape[1],'shape_x':shape[2],'voxel_nm_x':vox[0],'voxel_nm_y':vox[1],'voxel_nm_z':vox[2],'metadata_cell_um_x':cell[0],'reconstructed_cell_um_x':recon[0],'expected_cell_um_from_scale':expected_cell,'cell_error_percent':100*(recon[0]/expected_cell-1),'solid_fraction_recomputed':phi,'solid_fraction_manifest':r.solid_fraction,'tif':str(tif.resolve()),'tif_sha256':sha256(tif),'metadata':str(meta.resolve()),'metadata_sha256':sha256(meta),'spectra':str(sp.resolve()),'spectra_sha256':sha256(sp)})
  # one SD per unique geometry colour/config
  sd,phi2=radial_spectral_density(tif,vox);sd['display_colour']=display;sd['config']=cfg;sd.to_csv(out/'02_SPECTRAL_DENSITY'/f'{display}_cfg{cfg:04d}_voxel_sd.csv',index=False);sd_cache[key]=sd
  sample=COLOUR_MAP[display];tomo_path=root/f'SternotominisVaribailis/SpectralDensity_Results/Voxel126A/{sample}/spectral_density_radial.csv';tomo=pd.read_csv(tomo_path)
  sm={'display_colour':display,'target_sample':sample,'config':cfg,**spectral_compare(sd,tomo)};sd_metrics.append(sm)
  # Reflectance reference
  tr=root/'FDTD_Reciprocal_NA/SVariabilis_gscale_126/TabulatedSolid_air_126scaled'/TOMO_NAMES[sample]/'processed/spectra.csv';rm={'display_colour':display,'target_sample':sample,'config':cfg,**reflectance_metrics(read_spectrum(sp),read_spectrum(tr))};refl_metrics.append(rm)
 pd.DataFrame(audit).to_csv(out/'01_SCALING_AUDIT'/'scaling_audit.csv',index=False);pd.DataFrame(sd_metrics).to_csv(out/'02_SPECTRAL_DENSITY'/'spectral_density_metrics.csv',index=False);pd.DataFrame(refl_metrics).to_csv(out/'03_REFLECTANCE'/'reflectance_metrics.csv',index=False)
 # SD plots first config for each colour
 fig,axs=plt.subplots(2,2,figsize=(14,10),constrained_layout=True)
 for ax,display in zip(axs.flat,['Blue','Green','Yellow','Orange']):
  key=next(k for k in sd_cache if k[0]==display);model=sd_cache[key];sample=COLOUR_MAP[display];tomo=pd.read_csv(root/f'SternotominisVaribailis/SpectralDensity_Results/Voxel126A/{sample}/spectral_density_radial.csv');mm=next(x for x in sd_metrics if x['display_colour']==display and x['config']==key[1])
  ax.plot(tomo.k_rad_per_um,tomo.spectral_density_um3,lw=2.7,label='tomography');ax.plot(model.k_rad_per_um,model.spectral_density_um3,lw=2.1,label='scaled voxel model');ax.axvspan(10,100,color='#FFD335',alpha=.12);ax.axvline(mm['tomography_peak_k_rad_per_um'],color='C0',ls='--');ax.axvline(mm['model_peak_k_rad_per_um'],color='C1',ls='--');ax.set(xlim=(0,110),xlabel=r'$k$ (rad $\mu$m$^{-1}$)',ylabel=r'$\widetilde\chi_V$ ($\mu$m$^3$)',title=f'{display} / {sample}');ax.grid(alpha=.2);ax.legend(fontsize=9)
 fig.savefig(out/'02_SPECTRAL_DENSITY'/'spectral_density_comparison.pdf');fig.savefig(out/'02_SPECTRAL_DENSITY'/'spectral_density_comparison.png',dpi=350);plt.close(fig)
 # Reflectance 4x2
 fig,axs=plt.subplots(4,2,figsize=(14,18),constrained_layout=True)
 for row,display in enumerate(['Blue','Green','Yellow','Orange']):
  key=next(k for k in spectra_map if k[0]==display);model=read_spectrum(spectra_map[key]);sample=COLOUR_MAP[display];tomo=read_spectrum(root/'FDTD_Reciprocal_NA/SVariabilis_gscale_126/TabulatedSolid_air_126scaled'/TOMO_NAMES[sample]/'processed/spectra.csv')
  for ax,norm in [(axs[row,0],False),(axs[row,1],True)]:
   ym=model.R_unpolarized/(model.R_unpolarized.max() if norm else 1);yt=tomo.R_unpolarized/(tomo.R_unpolarized.max() if norm else 1);ax.plot(model.wavelength_nm,ym,lw=2,label='scaled SHU4000');ax.plot(tomo.wavelength_nm,yt,lw=2,label='tomography FDTD');ax.set(xlabel='Wavelength (nm)',ylabel='Normalized R' if norm else 'Reflectance',title=f'{display}: '+('peak-normalized' if norm else 'absolute'));ax.grid(alpha=.2);ax.legend(fontsize=9)
 fig.savefig(out/'03_REFLECTANCE'/'reflectance_comparison.pdf');fig.savefig(out/'03_REFLECTANCE'/'reflectance_comparison.png',dpi=350);plt.close(fig)
 # Orange ensemble progressive means
 orange=sorted((k,spectra_map[k]) for k in spectra_map if k[0]=='Orange');series=[];w=None
 for k,pth in orange:
  d=read_spectrum(pth);w=d.wavelength_nm.to_numpy();series.append(d.R_unpolarized.to_numpy())
 arr=np.stack(series);final=arr.mean(0);conv=[]
 for n in range(1,len(arr)+1):
  avg=arr[:n].mean(0);conv.append({'n_configurations':n,'rmse_to_final_mean':float(np.sqrt(np.mean((avg-final)**2))),'max_abs_difference_to_final_mean':float(np.max(np.abs(avg-final)))})
 pd.DataFrame(conv).to_csv(out/'04_ENSEMBLE'/'progressive_ensemble_convergence.csv',index=False)
 fig,ax=plt.subplots(figsize=(11,7),constrained_layout=True)
 for n in range(1,len(arr)+1):ax.plot(w,arr[:n].mean(0),lw=1.5,alpha=.35+.1*n,label=f'n={n}')
 ax.set(xlabel='Wavelength (nm)',ylabel='Mean reflectance',title='Orange progressive ensemble mean');ax.grid(alpha=.2);ax.legend();fig.savefig(out/'04_ENSEMBLE'/'progressive_ensemble_mean.pdf');fig.savefig(out/'04_ENSEMBLE'/'progressive_ensemble_mean.png',dpi=350);plt.close(fig)
 # Report
 ad=pd.DataFrame(audit);sdm=pd.DataFrame(sd_metrics);rm=pd.DataFrame(refl_metrics);cv=pd.DataFrame(conv)
 report=f'''# SHU4000 multicolour scaling and ensemble audit\n\nGenerated: {datetime.now(timezone.utc).isoformat()}\n\n## Executive findings\n\n- Completed cases found: {len(selected)}. Orange ensemble members: {len(orange)}.\n- The final TIFFs reconstruct physical cell dimensions from `shape x voxel pitch`; see `01_SCALING_AUDIT/scaling_audit.csv`.\n- Peak searches are restricted to **10-100 rad/um**. Edge-hit flags are reported and must be treated as unresolved peaks.\n- The earliest logs contain failed oversized Blue/Yellow geometries from unrestricted low-k peak selection; later corrected geometries were used for successful simulations.\n- Spectral-density amplitude comparison uses the discrete periodic indicator convention `voxel_volume / Nvox * |FFT(I-phi)|^2` in um^3. Exact normalization equivalence to the tomography pipeline should be confirmed against its original analysis script.\n\n## Scaling audit\n\n{ad[['display_colour','config','scale_um_per_source_unit','shape_x','voxel_nm_x','reconstructed_cell_um_x','expected_cell_um_from_scale','cell_error_percent','solid_fraction_recomputed']].to_markdown(index=False)}\n\n## Structural comparison\n\n{sdm.to_markdown(index=False)}\n\n## Reflectance comparison\n\nNormalization for shape comparison is independent division by each spectrum's maximum over the common wavelength grid. Absolute RMSE uses unnormalized reflectance.\n\n{rm.to_markdown(index=False)}\n\n## Orange ensemble convergence\n\n{cv.to_markdown(index=False)}\n\n## Remaining limitations\n\n1. TIFF files and tomography/FDTD references are read from the project tree and are not present in the three consolidated attachments.\n2. Only Orange configurations 0-5 have completed spectra; Blue, Green, and Yellow have configuration 0 only.\n3. Geometry spectral-density normalization should be cross-checked against the original tomography spectral-density script before interpreting absolute amplitudes.\n4. A smoother ensemble mean is not evidence of greater physical accuracy without improved agreement to tomography FDTD and stable broad-band features.\n'''
 (out/'05_REPORT'/'SCIENTIFIC_REPORT.md').write_text(report,encoding='utf-8')
 provenance={'created_utc':datetime.now(timezone.utc).isoformat(),'script':str(Path(__file__).resolve()),'script_sha256':sha256(__file__),'project_root':str(root),'campaign_root':str(camp),'case_manifest':str(manifest),'case_manifest_sha256':sha256(manifest),'analysis_manifest':str(analysis_manifest),'analysis_manifest_sha256':sha256(analysis_manifest),'peak_search_interval_rad_per_um':[10,100],'spectral_density_formula':'voxel_volume / Nvox * |FFT(I-phi)|^2','selected_source_files':audit}
 (out/'06_MANIFESTS'/'analysis_provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
 print(json.dumps({'status':'success','output':str(out),'cases':len(selected),'orange_configs':len(orange)},indent=2))
if __name__=='__main__':
 try:main()
 except Exception as e:print(f'ERROR: {e}',file=sys.stderr);sys.exit(1)
