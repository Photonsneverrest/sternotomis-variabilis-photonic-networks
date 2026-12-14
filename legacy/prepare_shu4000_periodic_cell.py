#!/usr/bin/env python3
"""Convert a Sam-Dawley periodic sphere-centre table into a binary TIFF cell.

The source file format is:
  line 1: dimension (3)
  lines 2-4: periodic lattice vectors
  remaining lines: x y z [unused]

The binary sphere phase is scaled so its S(q)|F(qR)|^2 radial peak matches a
selected beetle-scale target from comparison_metrics.csv. Rasterization uses
periodic sphere stamping, avoiding a full-volume distance calculation for each
of the 4000 particles.
"""
from __future__ import annotations
import argparse, hashlib, json, math, re
from pathlib import Path
import numpy as np
import pandas as pd
import tifffile

ROOT = Path(r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton")
DEFAULT_INPUT = ROOT / r"SternotominisVaribailis\SamDawley_ReferenceStructures\N_4000\3D_SHU_0.002_0.63_4000_Success__0000.txt"
DEFAULT_METRICS = ROOT / r"SternotominisVaribailis\SpectralDensity_Results\Voxel126A\comparison_metrics.csv"
DEFAULT_OUTPUT = ROOT / r"FDTD_Periodic_UnitCells\SHU_chi0.002_phi0.63_N4000_idx0000"


def cli():
    p=argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--input-txt',type=Path,default=DEFAULT_INPUT)
    p.add_argument('--metrics-csv',type=Path,default=DEFAULT_METRICS)
    p.add_argument('--target-sample',choices=('DB','DarkGreen','Turquoise','Yellow'),default='DB',help='Physical structure-factor peak used to set the cell scale.')
    p.add_argument('--phi',type=float,default=0.63,help='Direct solid-sphere volume fraction.')
    p.add_argument('--target-voxel-nm',type=float,default=20.0)
    p.add_argument('--peak-nmax',type=int,default=12)
    p.add_argument('--peak-min-multiplicity',type=int,default=12)
    p.add_argument('--chunk-size',type=int,default=512)
    p.add_argument('--output-dir',type=Path,default=DEFAULT_OUTPUT)
    return p.parse_args()


def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def parse_table(path):
    lines=[x.strip() for x in path.read_text(encoding='utf-8',errors='strict').splitlines() if x.strip()]
    if int(lines[0].split()[0]) != 3: raise ValueError('Expected spatial dimension 3 on line 1')
    basis=np.array([[float(v) for v in lines[i].split()[:3]] for i in range(1,4)],float)
    centres=np.array([[float(v) for v in line.split()[:3]] for line in lines[4:]],float)
    if basis.shape!=(3,3) or centres.ndim!=2 or centres.shape[1]!=3: raise ValueError('Malformed basis or centre table')
    inv=np.linalg.inv(basis)
    frac=(centres@inv)%1.0
    return basis,centres,frac


def radius(phi,volume,n): return (3.0*phi*volume/(4.0*np.pi*n))**(1.0/3.0)


def form_factor_sq(x):
    x=np.asarray(x,float);out=np.ones_like(x);ok=np.abs(x)>1e-12
    z=x[ok];out[ok]=(3.0*(np.sin(z)-z*np.cos(z))/z**3)**2
    return out


def radial_peak(basis,centres,radius_source,nmax,min_mult,chunk):
    reciprocal=2*np.pi*np.linalg.inv(basis).T
    h=np.array([(i,j,k) for i in range(-nmax,nmax+1) for j in range(-nmax,nmax+1) for k in range(-nmax,nmax+1) if (i,j,k)!=(0,0,0)],int)
    kv=h@reciprocal.T;q=np.linalg.norm(kv,axis=1);S=np.empty(len(q),float)
    for start in range(0,len(q),chunk):
        stop=min(start+chunk,len(q));phase=centres@kv[start:stop].T
        rho=np.exp(-1j*phase).sum(axis=0);S[start:stop]=np.abs(rho)**2/len(centres)
    dq=np.linalg.norm(reciprocal,axis=0).min();edges=np.arange(0,q.max()+dq,dq);bin_id=np.digitize(q,edges)-1
    qc=.5*(edges[:-1]+edges[1:]);means=np.full(len(qc),np.nan);mult=np.zeros(len(qc),int)
    for i in range(len(qc)):
        values=S[bin_id==i];mult[i]=len(values)
        if len(values):means[i]=values.mean()
    spectral=means*form_factor_sq(qc*radius_source)
    valid=np.isfinite(spectral)&(mult>=min_mult)&(qc>0)
    ids=np.flatnonzero(valid)
    if len(ids)<4: raise ValueError('Too few valid reciprocal shells; increase --peak-nmax')
    ids=ids[2:] # suppress the first two finite-box shells
    best=ids[int(np.nanargmax(spectral[ids]))]
    return float(qc[best]),qc,means,spectral,mult


def periodic_stamp(frac,box_um,radius_um,target_voxel_nm):
    shape=np.maximum(16,np.rint(box_um*1000/target_voxel_nm).astype(int));pitch=box_um/shape
    out=np.zeros((shape[2],shape[1],shape[0]),bool)
    rv=np.ceil(radius_um/pitch).astype(int)
    for c in frac:
        center=c*shape-.5
        ix0=int(np.floor(center[0]));iy0=int(np.floor(center[1]));iz0=int(np.floor(center[2]))
        xs=np.arange(ix0-rv[0],ix0+rv[0]+1);ys=np.arange(iy0-rv[1],iy0+rv[1]+1);zs=np.arange(iz0-rv[2],iz0+rv[2]+1)
        dx=((xs+.5)/shape[0]-c[0]+.5)%1-.5;dy=((ys+.5)/shape[1]-c[1]+.5)%1-.5;dz=((zs+.5)/shape[2]-c[2]+.5)%1-.5
        local=(dx[None,None,:]*box_um[0])**2+(dy[None,:,None]*box_um[1])**2+(dz[:,None,None]*box_um[2])**2<=radius_um**2
        zz,yy,xx=np.nonzero(local);out[zs[zz]%shape[2],ys[yy]%shape[1],xs[xx]%shape[0]]=True
    return out,shape,pitch


def main():
    a=cli();source=a.input_txt.resolve();metrics=a.metrics_csv.resolve();out=a.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    basis,centres,frac=parse_table(source);volume=abs(np.linalg.det(basis));n=len(centres)
    rows=pd.read_csv(metrics);m=rows[(rows['sample']==a.target_sample)&(rows['section']=='full')]
    if len(m)!=1:raise ValueError(f'Expected one full metric row for {a.target_sample}; found {len(m)}')
    target_k=float(m.iloc[0].peak_k_rad_per_um);target_length=float(m.iloc[0].peak_structural_length_nm)
    r0=radius(a.phi,volume,n);qpeak,q,S,proxy,mult=radial_peak(basis,centres,r0,a.peak_nmax,a.peak_min_multiplicity,a.chunk_size)
    scale=qpeak/target_k
    # This source is expected to be an orthogonal periodic box. Reject sheared input rather than distort it silently.
    gram=basis@basis.T
    if not np.allclose(gram,np.diag(np.diag(gram)),rtol=1e-8,atol=1e-10):raise ValueError('Source basis is not orthogonal; affine rasterization is intentionally not performed')
    lengths=np.linalg.norm(basis,axis=1);box_um=lengths*scale;r_um=r0*scale
    solid,shape,pitch=periodic_stamp(frac,box_um,r_um,a.target_voxel_nm)
    tif=out/'unit_cell.tif';tifffile.imwrite(tif,(solid.astype(np.uint8)*255),photometric='minisblack',compression='zlib')
    pd.DataFrame({'q_source_rad_per_unit':q,'S_radial':S,'sphere_spectral_proxy':proxy,'multiplicity':mult}).to_csv(out/'source_peak_analysis.csv',index=False)
    meta={'source':{'path':str(source),'sha256':sha256(source),'n_particles':n,'basis_rows':basis.tolist(),'source_volume':volume,'source_phi_requested':a.phi,'source_radius':r0},'target':{'sample':a.target_sample,'peak_k_rad_per_um':target_k,'peak_structural_length_nm':target_length},'peak_matching':{'method':'radial S(q)*|F(qR)|^2 on reciprocal lattice shells','peak_nmax':a.peak_nmax,'minimum_shell_multiplicity':a.peak_min_multiplicity,'q_peak_source_rad_per_unit':qpeak,'scale_um_per_source_unit':scale,'physical_peak_k_rad_per_um':qpeak/scale},'periodic_cell':{'shape_zyx':list(map(int,solid.shape)),'voxel_nm_xyz':(pitch*1000).tolist(),'cell_um_xyz':box_um.tolist(),'solid_fraction':float(solid.mean()),'target_solid_fraction':a.phi,'sphere_radius_nm_analytic':float(r_um*1000),'periodic_axes_original':['x','y','z'],'fdtd_periodic_axes':['x','z'],'finite_slab_axis':'y','solid_value':255,'rasterization':'periodic local sphere stamping at voxel centres'},'recommended_fdtd':{'y_periods':1,'reason':'one N=4000 supercell already contains strong configurational statistics and is several micrometres thick'}}
    (out/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(json.dumps({'unit_cell':str(tif),'metadata':str(out/'metadata.json'),'n_particles':n,'shape_zyx':solid.shape,'voxel_nm_xyz':(pitch*1000).tolist(),'cell_um_xyz':box_um.tolist(),'solid_fraction':float(solid.mean()),'q_peak_source':qpeak,'target_k_rad_per_um':target_k},indent=2))

if __name__=='__main__':main()
