#!/usr/bin/env python3
"""Audit MRJ NPZ/JSON pairs before inverse-photonic-glass FDTD preparation."""
from pathlib import Path
import argparse, json, re
import numpy as np
import pandas as pd

DEFAULT_ROOTS = [
 Path(r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton\SternotominisVaribailis\SamDawley_ReferenceStructures\mrj_jammed_microstructures\data"),
 Path(r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton\SternotominisVaribailis\SamDawley_ReferenceStructures\mrj"),
]

def radial_peak(g, stride=4):
    x=g[::stride,::stride,::stride].astype(np.float32); x-=x.mean(); n=np.array(x.shape)
    P=np.abs(np.fft.fftn(x))**2/x.size
    kz,ky,kx=np.meshgrid(*(2*np.pi*np.fft.fftfreq(int(v)) for v in n),indexing='ij'); q=np.sqrt(kx*kx+ky*ky+kz*kz)
    dq=2*np.pi/max(n); b=np.floor(q/dq).astype(int); sums=np.bincount(b.ravel(),weights=P.ravel()); counts=np.bincount(b.ravel())
    y=sums/np.maximum(counts,1); y[:2]=np.nan; i=int(np.nanargmax(y)); return float((i+.5)*dq/stride),float(y[i])

def main():
    p=argparse.ArgumentParser();p.add_argument('--roots',type=Path,nargs='*',default=DEFAULT_ROOTS);p.add_argument('--stride',type=int,default=4);p.add_argument('--output',type=Path,default=Path('mrj_audit.csv'));a=p.parse_args()
    rows=[]
    for root in a.roots:
      for npz in sorted(root.glob('*.npz')):
        side=npz.with_suffix('.json'); meta=json.loads(side.read_text(encoding='utf-8')) if side.exists() else {}
        with np.load(npz) as z:
          if 'g' not in z: raise KeyError(f'{npz}: missing g; keys={z.files}')
          g=z['g']; peak,amp=radial_peak(g,a.stride)
        rows.append({'root':str(root),'file':npz.name,'shape':str(tuple(g.shape)),'dtype':str(g.dtype),'particle_fraction_g_true':float(g.mean()),'inverse_glass_solid_fraction_if_material_is_void':float((~g).mean()),'json_phi1':meta.get('phi1'),'json_phi2_void':meta.get('phi2_void'),'json_phi2_realized':meta.get('phi2_realized'),'radius_voxels':meta.get('radius_voxels'),'map_strain':meta.get('map_strain'),'approx_peak_rad_per_source_voxel':peak,'approx_peak_power':amp,'recommended_phase':'material where g is False; air voids where g is True'})
    pd.DataFrame(rows).to_csv(a.output,index=False);print(f'Wrote {len(rows)} rows to {a.output.resolve()}')
if __name__=='__main__':main()
