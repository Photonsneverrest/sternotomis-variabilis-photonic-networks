#!/usr/bin/env python3
"""Geometry preparation and local analysis for the SHU4000 sphere-radius study.
No cloud job is submitted by this program. Outputs are always written to a new directory.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import tifffile


def sha256(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def parse_points(path):
    lines=[x.strip() for x in Path(path).read_text(encoding='utf-8-sig',errors='strict').splitlines() if x.strip()]
    if int(lines[0].split()[0]) != 3: raise ValueError('Line 1 must specify dimension 3.')
    basis=np.array([[float(v) for v in lines[i].split()[:3]] for i in range(1,4)])
    pts=np.array([[float(v) for v in x.split()[:3]] for x in lines[4:]])
    if pts.shape != (4000,3): raise ValueError(f'Expected 4000 centers, found {pts.shape}.')
    if not np.allclose(basis, np.diag(np.diag(basis)), rtol=1e-10, atol=1e-12):
        raise ValueError('This study intentionally rejects a non-orthogonal basis.')
    L=np.diag(basis); frac=(pts/L)%1.0
    return basis,pts,frac

def radius_for_phi(phi,volume,n): return (3*phi*volume/(4*np.pi*n))**(1/3)

def shell_spectrum(basis,pts,R,nmax=14,min_mult=12):
    recip=2*np.pi*np.linalg.inv(basis).T
    hh=np.array([(i,j,k) for i in range(-nmax,nmax+1) for j in range(-nmax,nmax+1) for k in range(-nmax,nmax+1) if (i,j,k)!=(0,0,0)],int)
    kv=hh@recip.T; q=np.linalg.norm(kv,axis=1); S=np.empty(len(q))
    for i in range(0,len(q),256):
        phase=pts@kv[i:i+256].T; rho=np.exp(-1j*phase).sum(axis=0); S[i:i+256]=abs(rho)**2/len(pts)
    dq=np.min(np.linalg.norm(recip,axis=0)); edges=np.arange(0,q.max()+dq,dq); b=np.digitize(q,edges)-1; qc=.5*(edges[:-1]+edges[1:])
    mean=np.full(len(qc),np.nan); count=np.zeros(len(qc),int)
    for i in range(len(qc)):
        z=S[b==i];count[i]=len(z)
        if len(z):mean[i]=z.mean()
    x=qc*R; F=np.ones_like(x); nz=abs(x)>1e-12; F[nz]=(3*(np.sin(x[nz])-x[nz]*np.cos(x[nz]))/x[nz]**3)**2
    proxy=mean*F; valid=np.isfinite(proxy)&(count>=min_mult)&(qc>0); ids=np.flatnonzero(valid)[2:]
    if len(ids)<4: raise ValueError('Too few valid reciprocal shells.')
    return pd.DataFrame({'q_source_rad_per_unit':qc,'S_center_radial':mean,'sphere_form_factor_sq':F,'decorated_proxy':proxy,'multiplicity':count}), float(qc[ids[np.argmax(proxy[ids])]])

def target_density(xlsx):
    d=pd.read_excel(xlsx,sheet_name='Radial spectral density',engine='openpyxl')
    req={'k_rad_per_um','spectral_density_um3','symmetry_weighted_mode_count'}
    if not req.issubset(d.columns): raise ValueError(f'Missing target columns: {sorted(req-set(d.columns))}')
    d=d.replace([np.inf,-np.inf],np.nan).dropna(subset=['k_rad_per_um','spectral_density_um3'])
    if (d.k_rad_per_um<=0).any() or (d.spectral_density_um3<0).any(): raise ValueError('Invalid target spectral-density range.')
    return d

def fit_scale(curve,target,scale_min=.15,scale_max=.60,n=901):
    q=curve.q_source_rad_per_unit.to_numpy(); y=curve.decorated_proxy.to_numpy(); good=np.isfinite(q)&np.isfinite(y)&(y>0)
    q,y=q[good],y[good]; kt=target.k_rad_per_um.to_numpy(); yt=target.spectral_density_um3.to_numpy()
    use=(kt>=10)&(kt<=35)&(yt>0); kt,yt=kt[use],yt[use]
    best=None
    for a in np.linspace(scale_min,scale_max,n):
        ym=np.interp(kt*a,q,y,left=np.nan,right=np.nan); ok=np.isfinite(ym)&(ym>0)
        if ok.sum()<8: continue
        logm=np.log(ym[ok]); logt=np.log(yt[ok]); offset=float(np.mean(logt-logm)); rmse=float(np.sqrt(np.mean((logt-(logm+offset))**2)))
        cand=(rmse,a,math.exp(offset),int(ok.sum()))
        if best is None or cand<best: best=cand
    if best is None: raise ValueError('No valid physical-scale fit.')
    return {'log_rmse':best[0],'scale_um_per_source_unit':best[1],'amplitude_factor':best[2],'fit_points':best[3],'fit_k_range_rad_per_um':[10,35]}

def nearest_contact(frac,L,R0):
    xyz=frac*L; tree=cKDTree(xyz,boxsize=L); d,idx=tree.query(xyz,k=2)
    dmin=float(d[:,1].min()); return {'minimum_center_distance_source':dmin,'base_radius_source':R0,'lambda_contact':dmin/(2*R0)}

def stamp(frac,box_um,r_um,target_nm):
    shape=np.maximum(32,np.rint(box_um*1000/target_nm).astype(int)); pitch=box_um/shape
    out=np.zeros((shape[2],shape[1],shape[0]),bool); rv=np.ceil(r_um/pitch).astype(int)
    for c in frac:
        center=c*shape-.5; ix,iy,iz=np.floor(center).astype(int)
        xs=np.arange(ix-rv[0],ix+rv[0]+1);ys=np.arange(iy-rv[1],iy+rv[1]+1);zs=np.arange(iz-rv[2],iz+rv[2]+1)
        dx=((xs+.5)/shape[0]-c[0]+.5)%1-.5;dy=((ys+.5)/shape[1]-c[1]+.5)%1-.5;dz=((zs+.5)/shape[2]-c[2]+.5)%1-.5
        local=(dx[None,None,:]*box_um[0])**2+(dy[None,:,None]*box_um[1])**2+(dz[:,None,None]*box_um[2])**2 <= r_um*r_um
        zz,yy,xx=np.nonzero(local);out[zs[zz]%shape[2],ys[yy]%shape[1],xs[xx]%shape[0]]=True
    return out,shape,pitch

def ensure_new(d):
    d=Path(d)
    if d.exists(): raise FileExistsError(f'Refusing existing output directory: {d}')
    d.mkdir(parents=True); return d

def main():
    p=argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--coordinates',type=Path,required=True);p.add_argument('--data-xlsx',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--phi-base',type=float,default=.63);p.add_argument('--voxel-nm',type=float,default=10.0)
    p.add_argument('--lambdas',type=float,nargs='+',default=[.90,.95,.98,1.0,1.02,1.05,1.10]);p.add_argument('--validate-only',action='store_true')
    a=p.parse_args()
    for f in (a.coordinates,a.data_xlsx):
        if not f.is_file(): raise FileNotFoundError(f)
    if not 0<a.phi_base<1 or a.voxel_nm<=0 or any(x<=0 for x in a.lambdas): raise ValueError('Invalid phi, voxel size, or lambda.')
    basis,pts,frac=parse_points(a.coordinates); vol=abs(np.linalg.det(basis));R0=radius_for_phi(a.phi_base,vol,len(pts))
    curve,qpeak=shell_spectrum(basis,pts,R0); target=target_density(a.data_xlsx); fit=fit_scale(curve,target); contact=nearest_contact(frac,np.diag(basis),R0)
    validation={'coordinates':str(a.coordinates.resolve()),'coordinates_sha256':sha256(a.coordinates),'xlsx':str(a.data_xlsx.resolve()),'xlsx_sha256':sha256(a.data_xlsx),'n_particles':len(pts),'basis':basis.tolist(),'source_volume':vol,'base_radius_source':R0,'proxy_peak_q':qpeak,'legacy_peak_scale_um_per_source_unit':qpeak/float(target.loc[target.spectral_density_um3.idxmax(),'k_rad_per_um']),'full_curve_scale_fit':fit,**contact,'requested_lambdas':a.lambdas,'voxel_nm_target':a.voxel_nm}
    if a.validate_only: print(json.dumps(validation,indent=2));return
    out=ensure_new(a.output_dir); (out/'00_MANIFESTS').mkdir();(out/'01_STRUCTURE_ANALYSIS').mkdir();(out/'02_GEOMETRIES').mkdir();(out/'03_FDTD_COMMANDS').mkdir();(out/'04_RESULTS').mkdir();(out/'05_LOGS').mkdir()
    curve.to_csv(out/'01_STRUCTURE_ANALYSIS'/'center_Sk_and_decorated_proxy.csv',index=False);target.to_csv(out/'01_STRUCTURE_ANALYSIS'/'target_radial_spectral_density.csv',index=False)
    (out/'01_STRUCTURE_ANALYSIS'/'scale_and_contact.json').write_text(json.dumps(validation,indent=2),encoding='utf-8')
    scale=fit['scale_um_per_source_unit']; box=np.diag(basis)*scale
    rows=[]
    for lam in a.lambdas:
        case=out/'02_GEOMETRIES'/f'lambda_{lam:.5f}';case.mkdir(); r=R0*lam*scale; mask,shape,pitch=stamp(frac,box,r,a.voxel_nm)
        tif=case/'unit_cell.tif';tifffile.imwrite(tif,(mask.astype(np.uint8)*255),compression='zlib',photometric='minisblack')
        meta={'lambda':lam,'base_phi_nonoverlap':a.phi_base,'source_radius':R0*lam,'physical_radius_nm':r*1000,'shape_zyx':list(map(int,shape[::-1])),'voxel_nm_xyz':(pitch*1000).tolist(),'cell_um_xyz':box.tolist(),'solid_fraction_voxel':float(mask.mean()),'physical_scale':fit,'coordinates_sha256':sha256(a.coordinates),'unit_cell_sha256':sha256(tif),'warning':'Voxel connectivity is not exact continuous-sphere connectivity.'}
        (case/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8');rows.append({'lambda':lam,'physical_radius_nm':r*1000,'solid_fraction_voxel':mask.mean(),'tif':str(tif),'metadata':str(case/'metadata.json')})
    pd.DataFrame(rows).to_csv(out/'02_GEOMETRIES'/'case_manifest.csv',index=False)
    manifest={'created_by':Path(__file__).name,'inputs':[{'path':str(x.resolve()),'bytes':x.stat().st_size,'sha256':sha256(x)} for x in (a.coordinates,a.data_xlsx)],'parameters':vars(a)|{'coordinates':str(a.coordinates),'data_xlsx':str(a.data_xlsx),'output_dir':str(a.output_dir)},'status':'GEOMETRIES_ONLY_NO_CLOUD_SUBMISSION'}
    (out/'00_MANIFESTS'/'study_manifest.json').write_text(json.dumps(manifest,indent=2,default=str),encoding='utf-8')
    print(json.dumps({'study':str(out),'cases':len(rows),'scale_um_per_source_unit':scale,'lambda_contact':contact['lambda_contact']},indent=2))
if __name__=='__main__':
    try: main()
    except Exception as e: print(f'ERROR: {e}',file=sys.stderr);sys.exit(1)
