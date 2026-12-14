#!/usr/bin/env python3
"""Prepare one periodic N=4000 UDSHU radius-sweep cell for FDTD.

The centre pattern is physically scaled by matching its stealth cutoff K to a
selected tomography spectral-density peak. Sphere diameter is lambda*sigma.
Exact overlap/percolation data are copied from radius_sweep.csv; rasterized
volume fraction is reported separately because voxel connectivity is not an
exact representation of near contact.
"""
from pathlib import Path
import argparse, hashlib, json, math, re
import numpy as np
import pandas as pd
import tifffile

ROOT=Path(r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton")
DATA=ROOT/r"SternotominisVaribailis\SamDawley_ReferenceStructures\USHU_N4000_radius_sweep_2026-11-09\ushu_n4000_radius_sweep"
METRICS=ROOT/r"SternotominisVaribailis\SpectralDensity_Results\Voxel126A\comparison_metrics.csv"

def cli():
 p=argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
 p.add_argument('--data-root',type=Path,default=DATA);p.add_argument('--metrics-csv',type=Path,default=METRICS)
 p.add_argument('--chi',type=float,default=0.1);p.add_argument('--phi',type=float,default=0.61);p.add_argument('--config',type=int,default=0);p.add_argument('--lambda-scale',type=float,required=True)
 p.add_argument('--target-sample',choices=('DB','DarkGreen','Turquoise','Yellow'),default='DB')
 p.add_argument('--target-voxel-nm',type=float,default=20.0);p.add_argument('--output-dir',type=Path,required=True)
 return p.parse_args()

def close(a,b,tol=5e-10):return np.isclose(a,b,rtol=0,atol=tol)
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for x in iter(lambda:f.read(1<<20),b''):h.update(x)
 return h.hexdigest()

def periodic_stamp(xyz,L_source,box_um,radius_um,target_voxel_nm):
 shape=np.maximum(32,np.rint(box_um*1000/target_voxel_nm).astype(int));pitch=box_um/shape
 frac=(xyz/L_source)%1.0;out=np.zeros((shape[2],shape[1],shape[0]),bool);rv=np.ceil(radius_um/pitch).astype(int)
 for c in frac:
  center=c*shape-.5; ix,iy,iz=np.floor(center).astype(int)
  xs=np.arange(ix-rv[0],ix+rv[0]+1);ys=np.arange(iy-rv[1],iy+rv[1]+1);zs=np.arange(iz-rv[2],iz+rv[2]+1)
  dx=((xs+.5)/shape[0]-c[0]+.5)%1-.5;dy=((ys+.5)/shape[1]-c[1]+.5)%1-.5;dz=((zs+.5)/shape[2]-c[2]+.5)%1-.5
  local=(dx[None,None,:]*box_um[0])**2+(dy[None,:,None]*box_um[1])**2+(dz[:,None,None]*box_um[2])**2<=radius_um**2
  zz,yy,xx=np.nonzero(local);out[zs[zz]%shape[2],ys[yy]%shape[1],xs[xx]%shape[0]]=True
 return out,shape,pitch

def main():
 a=cli();data=a.data_root.resolve();table=data/'radius_sweep.csv'
 if not table.is_file():raise FileNotFoundError(table)
 pos=data/'positions'/f'chi={a.chi:g}_phi={a.phi:.2f}_config={a.config:04d}.txt'
 if not pos.is_file():raise FileNotFoundError(pos)
 rows=pd.read_csv(table);sel=rows[close(rows.chi,a.chi)&close(rows.phi,a.phi)&(rows.config==a.config)&close(rows['lambda'],a.lambda_scale)]
 if len(sel)!=1:raise ValueError(f'Expected one radius-sweep row; found {len(sel)}')
 r=sel.iloc[0];xyz=np.loadtxt(pos,comments='#',usecols=(0,1,2));
 if len(xyz)!=int(r.n_particles):raise ValueError(f'Expected {int(r.n_particles)} positions, found {len(xyz)}')
 metrics=pd.read_csv(a.metrics_csv);mr=metrics[(metrics['sample']==a.target_sample)&(metrics['section']=='full')]
 if len(mr)!=1:raise ValueError(f'Expected one full comparison metric for {a.target_sample}')
 k_target=float(mr.iloc[0].peak_k_rad_per_um);K_source=(36*np.pi**2*a.chi)**(1/3);scale_um=K_source/k_target
 L=float(r.box_length);box_um=np.array([L,L,L])*scale_um;radius_um=float(r.radius)*scale_um
 solid,shape,pitch=periodic_stamp(xyz,L,box_um,radius_um,a.target_voxel_nm)
 out=a.output_dir.resolve();out.mkdir(parents=True,exist_ok=True);tif=out/'unit_cell.tif';tifffile.imwrite(tif,(solid*255).astype(np.uint8),photometric='minisblack',compression='zlib')
 # Dimensionless centre-surface metric: positive gap, zero contact, negative overlap.
 nearest_surface_gap_over_diameter=float(r.rmin_over_sigma/a.lambda_scale-1.0)
 overlap_depth_over_diameter=max(0.0,-nearest_surface_gap_over_diameter)
 metrics_out={
  'chi':float(a.chi),'phi_base':float(a.phi),'config':int(a.config),'lambda':float(a.lambda_scale),'sigma':float(r.sigma),'radius_source_units':float(r.radius),
  'phi_union_exact':float(r.phi_lambda),'specific_surface_exact_source_inv_length':float(r.s_lambda),'euler_density_exact_source_inv_volume':float(r.euler_density),
  'n_overlap_pairs':int(r.n_overlap_pairs),'overlap_pairs_per_particle':float(r.n_overlap_pairs/r.n_particles),'lambda_c':float(r.lambda_c),'lambda_over_lambda_c':float(a.lambda_scale/r.lambda_c),'solid_wraps_exact':bool(r.solid_wraps),
  'rmin_over_sigma':float(r.rmin_over_sigma),'rmin_over_current_diameter':float(r.rmin_over_sigma/a.lambda_scale),'nearest_surface_gap_over_current_diameter':nearest_surface_gap_over_diameter,'maximum_pair_overlap_depth_over_current_diameter':overlap_depth_over_diameter,
  'voxel_solid_fraction':float(solid.mean()),'voxel_fraction_error_vs_exact':float(solid.mean()-r.phi_lambda)
 }
 meta={'source':{'positions':str(pos),'positions_sha256':sha(pos),'radius_sweep_csv':str(table),'n_particles':len(xyz),'box_length_source':L},'target_scaling':{'sample':a.target_sample,'stealth_cutoff_K_source':K_source,'target_peak_k_rad_per_um':k_target,'um_per_source_unit':scale_um},'radius_case':metrics_out,'periodic_cell':{'shape_zyx':list(map(int,solid.shape)),'voxel_nm_xyz':(pitch*1000).tolist(),'cell_um_xyz':box_um.tolist(),'solid_fraction':float(solid.mean()),'solid_value':255,'fdtd_periodic_axes':['x','z'],'finite_slab_axis':'y','rasterization':'periodic sphere union at voxel centres'},'warning':'Use exact radius_case connectivity/overlap metrics, not voxel connectivity, near lambda=1.'}
 (out/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8');pd.DataFrame([metrics_out]).to_csv(out/'case_metrics.csv',index=False)
 print(json.dumps({'tif':str(tif),'metadata':str(out/'metadata.json'),**metrics_out,'shape_zyx':solid.shape,'voxel_nm_xyz':(pitch*1000).tolist()},indent=2))
if __name__=='__main__':main()
