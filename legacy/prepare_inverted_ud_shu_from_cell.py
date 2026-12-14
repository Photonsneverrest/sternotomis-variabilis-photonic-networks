#!/usr/bin/env python3
"""Invert a periodic UD-SHU cell and adjust pore size to a target material fraction."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
import tifffile
from scipy.ndimage import distance_transform_edt

def periodic_distance_to_phase(mask):
 tiled=np.tile(mask,(3,3,3)); d=distance_transform_edt(~tiled); n=np.array(mask.shape); z,y,x=n
 return d[z:2*z,y:2*y,x:2*x]
def main():
 p=argparse.ArgumentParser();p.add_argument('--input-tif',type=Path,required=True);p.add_argument('--input-metadata',type=Path,required=True);p.add_argument('--target-solid-fraction',type=float,required=True);p.add_argument('--sample-name',required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
 source=tifffile.imread(a.input_tif)>0;target_pore=1-a.target_solid_fraction
 d=periodic_distance_to_phase(source);lo,hi=0.,float(d.max())
 for _ in range(45):
  mid=(lo+hi)/2;pore=d<=mid
  if pore.mean()<target_pore:lo=mid
  else:hi=mid
 pore=d<=hi;solid=~pore;out=a.output_dir;out.mkdir(parents=True,exist_ok=True);tif=out/'unit_cell.tif';tifffile.imwrite(tif,(solid*255).astype(np.uint8),compression='zlib',photometric='minisblack')
 src=json.loads(a.input_metadata.read_text(encoding='utf-8'));vox=src.get('input',{}).get('voxel_nm_xyz') or src.get('geometry',{}).get('voxel_nm_xyz') or src.get('source_metadata',{}).get('periodic_cell',{}).get('voxel_nm_xyz')
 if not vox: vox=src.get('periodic_cell',{}).get('voxel_nm_xyz')
 if not vox: raise ValueError('Could not locate voxel_nm_xyz in source metadata')
 meta={'input':{'path':str(tif.resolve()),'shape_zyx':list(map(int,solid.shape)),'solid_fraction':float(solid.mean()),'voxel_nm_xyz':vox,'phase':'inverse UD-SHU: former spheres enlarged to target air-pore fraction'},'source':{'tif':str(a.input_tif.resolve()),'metadata':str(a.input_metadata.resolve()),'source_sphere_fraction':float(source.mean()),'target_solid_fraction':a.target_solid_fraction,'target_pore_fraction':target_pore,'achieved_pore_fraction':float(pore.mean()),'periodic_dilation_radius_voxels':hi},'source_metadata':src,'periodic_cell':{'shape_zyx':list(map(int,solid.shape)),'voxel_nm_xyz':vox,'solid_fraction':float(solid.mean()),'fdtd_periodic_axes':['x','z'],'finite_slab_axis':'y'}}
 (out/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8');print(json.dumps({'sample':a.sample_name,'solid_fraction':solid.mean(),'pore_fraction':pore.mean(),'dilation_voxels':hi,'voxel_nm_xyz':vox},indent=2))
if __name__=='__main__':main()
