#!/usr/bin/env python3
"""Analyze exact geometry metrics and completed FDTD spectra for one UDSHU radius campaign."""
from pathlib import Path
import argparse,json
import numpy as np,pandas as pd
import matplotlib.pyplot as plt

def main():
 p=argparse.ArgumentParser();p.add_argument('--campaign-root',type=Path,required=True);p.add_argument('--output-dir',type=Path);a=p.parse_args();root=a.campaign_root.resolve();out=(a.output_dir or root/'analysis').resolve();out.mkdir(parents=True,exist_ok=True)
 rows=[];curves=[]
 for meta in sorted(root.glob('lambda_*/metadata.json')):
  d=json.loads(meta.read_text(encoding='utf-8'));m=d['radius_case'];case=meta.parent
  candidates=list((case/'FDTD_results').glob('*/processed/spectra.csv'))
  row={**m,'case_dir':str(case),'spectra_path':str(candidates[0]) if candidates else ''}
  if candidates:
   df=pd.read_csv(candidates[0]);w=df['wavelength_nm'].to_numpy(float);rc='R_unpolarized' if 'R_unpolarized' in df else 'R';R=df[rc].to_numpy(float);order=np.argsort(w);w,R=w[order],R[order];vis=(w>=400)&(w<=700)
   row.update(R_peak=float(np.nanmax(R[vis])),R_peak_wavelength_nm=float(w[vis][np.nanargmax(R[vis])]),R_mean_400_700=float(np.trapz(R[vis],w[vis])/(w[vis][-1]-w[vis][0])))
   curves.append((m['lambda'],w,R))
  rows.append(row)
 tab=pd.DataFrame(rows).sort_values('lambda');tab.to_csv(out/'radius_case_summary.csv',index=False)
 if curves:
  fig,ax=plt.subplots(figsize=(12,8),constrained_layout=True)
  for lam,w,R in curves:ax.plot(w,R,lw=3,label=fr'$\lambda={lam:g}$')
  ax.set(xlabel='Wavelength (nm)',ylabel='Reflectance',title='UDSHU radius sweep: direct-sphere reflectance');ax.grid(alpha=.2);ax.legend(frameon=False,fontsize=13);ax.tick_params(labelsize=13)
  fig.savefig(out/'radius_sweep_reflectance.png',dpi=400,transparent=True,bbox_inches='tight');fig.savefig(out/'radius_sweep_reflectance.pdf',transparent=True,bbox_inches='tight');plt.close(fig)
 fig,axes=plt.subplots(2,2,figsize=(12,10),constrained_layout=True);x=tab['lambda']
 for ax,col,title in zip(axes.flat,['phi_union_exact','n_overlap_pairs','nearest_surface_gap_over_current_diameter','voxel_fraction_error_vs_exact'],['Exact union fraction','Overlapping pairs','Nearest surface gap / diameter','Voxel minus exact volume fraction']):
  ax.plot(x,tab[col],'-o',lw=3,ms=8);ax.axvline(1,color='0.4',ls='--');ax.set(xlabel=r'Radius scale $\lambda$',ylabel=title);ax.grid(alpha=.2)
 fig.savefig(out/'radius_sweep_geometry_metrics.png',dpi=400,transparent=True,bbox_inches='tight');fig.savefig(out/'radius_sweep_geometry_metrics.pdf',transparent=True,bbox_inches='tight');plt.close(fig)
 print(f'Wrote analysis to {out}')
if __name__=='__main__':main()
