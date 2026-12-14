#!/usr/bin/env python3
"""Prepare one economical periodic inverse-MRJ cell for Tidy3D.

The NPZ phase convention is g=True inside spheres. For an inverse photonic
glass, sphere regions become air and the former void phase becomes material:
solid_mask = ~g.
"""
from pathlib import Path
import argparse, json, hashlib
import numpy as np
import pandas as pd
import tifffile

PROJECT=Path(r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton")
DEFAULT_NPZ=PROJECT/r"SternotominisVaribailis\SamDawley_ReferenceStructures\mrj_jammed_microstructures\data\MRJ3D_l=512_phi2=jammed_idx=0000.npz"
DEFAULT_AUDIT=PROJECT/"mrj_audit.csv"
DEFAULT_METRICS=PROJECT/r"SternotominisVaribailis\SpectralDensity_Results\Voxel126A\comparison_metrics.csv"

def sha(path):
 h=hashlib.sha256();
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def block_majority(mask,factor):
 n=np.array(mask.shape)
 if np.any(n%factor):raise ValueError(f'Shape {mask.shape} not divisible by factor {factor}')
 z,y,x=(n//factor).astype(int)
 return mask.reshape(z,factor,y,factor,x,factor).mean(axis=(1,3,5))>=0.5

def main():
 p=argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
 p.add_argument('--input-npz',type=Path,default=DEFAULT_NPZ);p.add_argument('--audit-csv',type=Path,default=DEFAULT_AUDIT);p.add_argument('--metrics-csv',type=Path,default=DEFAULT_METRICS)
 p.add_argument('--target-sample',choices=('DB','DarkGreen','Turquoise','Yellow'),default='DB');p.add_argument('--downsample-factor',type=int,default=2)
 p.add_argument('--output-dir',type=Path,default=PROJECT/'MRJ_inverse_DB_jammed_idx0000');a=p.parse_args()
 npz=a.input_npz.resolve();side=npz.with_suffix('.json');out=a.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
 audit=pd.read_csv(a.audit_csv);row=audit[audit['file']==npz.name]
 if len(row)<1:raise ValueError(f'{npz.name} absent from audit CSV')
 ar=row.iloc[0];metrics=pd.read_csv(a.metrics_csv);mr=metrics[(metrics['sample']==a.target_sample)&(metrics['section']=='full')]
 if len(mr)!=1:raise ValueError('Target metric row not unique')
 k_target=float(mr.iloc[0].peak_k_rad_per_um);length_nm=float(mr.iloc[0].peak_structural_length_nm)
 with np.load(npz) as z:g=np.asarray(z['g'],bool)
 inverse_solid=~g
 solid=block_majority(inverse_solid,a.downsample_factor)
 q_source=float(ar.approx_peak_rad_per_source_voxel);q_output=q_source*a.downsample_factor
 voxel_um=q_output/k_target;voxel_nm=1000*voxel_um;cell_um=np.array(solid.shape[::-1])*voxel_um
 tif=out/'unit_cell.tif';tifffile.imwrite(tif,(solid*255).astype(np.uint8),photometric='minisblack',compression='zlib')
 source_meta=json.loads(side.read_text(encoding='utf-8')) if side.exists() else None
 meta={'source':{'npz':str(npz),'sha256':sha(npz),'json':str(side),'source_metadata':source_meta,'phase_convention':'g=True original spheres; inverse optical material is g=False'},
 'target':{'sample':a.target_sample,'peak_k_rad_per_um':k_target,'peak_structural_length_nm':length_nm},
 'scaling':{'audit_peak_rad_per_source_voxel':q_source,'downsample_factor':a.downsample_factor,'peak_rad_per_output_voxel':q_output,'voxel_nm_xyz':[voxel_nm]*3,'cell_um_xyz':cell_um.tolist()},
 'periodic_cell':{'shape_zyx':list(map(int,solid.shape)),'voxel_nm_xyz':[voxel_nm]*3,'cell_um_xyz':cell_um.tolist(),'solid_fraction':float(solid.mean()),'source_inverse_solid_fraction':float(inverse_solid.mean()),'downsampling':'periodic 2x2x2 block majority' if a.downsample_factor==2 else f'periodic block majority factor {a.downsample_factor}','fdtd_periodic_axes':['x','z'],'finite_slab_axis':'y'},
 'recommended_fdtd':{'y_periods':1,'reason':'one MRJ supercell is already about 6 um thick after DB peak matching; begin economically before any thickness extension'}}
 (out/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
 print(json.dumps({'tif':str(tif),'metadata':str(out/'metadata.json'),'shape_zyx':solid.shape,'solid_fraction':float(solid.mean()),'voxel_nm':voxel_nm,'cell_um_xyz':cell_um.tolist()},indent=2))
if __name__=='__main__':main()
