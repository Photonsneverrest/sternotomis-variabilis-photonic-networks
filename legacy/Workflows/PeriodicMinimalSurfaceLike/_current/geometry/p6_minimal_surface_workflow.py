#!/usr/bin/env python3
"""Periodic point-pattern -> minimal-surface-like geometry workflow.
Never calls Tidy3D cloud. Creates immutable case folders with provenance.
Constructions: center_gaussian, radius_convolution, signed_distance, power_distance,
fourier, binary_smooth, optional mass-conserving Cahn-Hilliard relaxation.
Array convention throughout: (z,y,x); Cartesian point columns remain (x,y,z).
"""
from __future__ import annotations
import argparse, csv, hashlib, json, logging, os, platform, re, subprocess, sys, time, uuid
from pathlib import Path
import numpy as np
from scipy import ndimage
import tifffile

def sha256(p, chunk=1<<20):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(chunk),b''): h.update(b)
 return h.hexdigest()
def jwrite(p,o): p.write_text(json.dumps(o,indent=2,sort_keys=True),encoding='utf-8')
def parse_center_file(p):
 lines=p.read_text(encoding='utf-8-sig',errors='replace').splitlines(); box=None; rows=[]
 for line in lines:
  if line.lstrip().startswith('#'):
   m=re.search(r'box_length\s*=\s*([0-9.eE+-]+)',line)
   if m: box=float(m.group(1))
   continue
  s=line.replace(',',' ').split()
  if not s: continue
  try: vals=[float(x) for x in s]
  except ValueError: continue
  rows.append(vals)
 # Princeton dossier may mix a one-column dimension row and four-column data rows.
 if len(rows)>=4 and len(rows[0])==1 and int(rows[0][0])==3:
  M=np.asarray([r[:3] for r in rows[1:4]],float); pts=np.asarray([r[:3] for r in rows[4:] if len(r)>=3],float); box_matrix=M
 elif rows and min(map(len,rows))>=3:
  pts=np.asarray([r[:3] for r in rows],float); box_matrix=np.eye(3)*(box if box else np.max(pts,axis=0).max())
 else: raise ValueError('No xyz data found')
 if box is None and np.allclose(box_matrix,np.diag(np.diag(box_matrix))): box=float(np.diag(box_matrix).mean())
 return pts,box_matrix

def radius_from_csv(p,chi,phi,config,lam):
 with open(p,encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
 cand=[r for r in rows if abs(float(r['chi'])-chi)<1e-12 and abs(float(r['phi'])-phi)<1e-12 and int(float(r['config']))==config]
 if not cand: raise ValueError('No radius_sweep row matches chi/phi/config')
 r=min(cand,key=lambda q:abs(float(q['lambda'])-lam))
 return float(r['radius']), {k:(float(v) if re.fullmatch(r'[-+0-9.eE]+',v or '') else v) for k,v in r.items()}

def deposit_points(pts,shape,box):
 nz,ny,nx=shape; L=np.diag(box); q=(pts%L)/L
 ix=np.floor(q[:,0]*nx).astype(int)%nx; iy=np.floor(q[:,1]*ny).astype(int)%ny; iz=np.floor(q[:,2]*nz).astype(int)%nz
 a=np.zeros(shape,np.float32); np.add.at(a,(iz,iy,ix),1.0); return a

def sphere_indicator(pts,radii,shape,box):
 nz,ny,nx=shape; L=np.diag(box); out=np.zeros(shape,bool)
 # local periodic stamping, supports individual radii
 dx=L[0]/nx; dy=L[1]/ny; dz=L[2]/nz
 for c,r in zip(pts,radii):
  rx=int(np.ceil(r/dx)); ry=int(np.ceil(r/dy)); rz=int(np.ceil(r/dz))
  ix=int(np.floor((c[0]%L[0])/dx)); iy=int(np.floor((c[1]%L[1])/dy)); iz=int(np.floor((c[2]%L[2])/dz))
  ox=np.arange(-rx,rx+1); oy=np.arange(-ry,ry+1); oz=np.arange(-rz,rz+1)
  zz,yy,xx=np.meshgrid(oz,oy,ox,indexing='ij')
  keep=(xx*dx)**2+(yy*dy)**2+(zz*dz)**2 <= r*r
  zi=(iz+zz[keep])%nz; yi=(iy+yy[keep])%ny; xi=(ix+xx[keep])%nx; out[zi,yi,xi]=True
 return out

def periodic_signed_distance(g,spacing):
 t=np.tile(g,(3,3,3)); inside=ndimage.distance_transform_edt(t,sampling=spacing); outside=ndimage.distance_transform_edt(~t,sampling=spacing)
 z,y,x=g.shape; sl=(slice(z,2*z),slice(y,2*y),slice(x,2*x)); return (outside-inside)[sl].astype(np.float32) # negative inside

def build_scalar(args,pts,box,radii,binary):
 shape=tuple(args.grid); L=np.diag(box); spacing=(L[2]/shape[0],L[1]/shape[1],L[0]/shape[2])
 if args.method=='center_gaussian':
  a=deposit_points(pts,shape,box); sig=(args.sigma/spacing[0],args.sigma/spacing[1],args.sigma/spacing[2]); return ndimage.gaussian_filter(a,sig,mode='wrap'),{'scalar_semantics':'center density; sigma independently chosen; no particle radius/form factor'}
 if args.method in ('radius_convolution','signed_distance','power_distance'):
  if radii is None: raise ValueError('radius-aware method requires radii')
  g=sphere_indicator(pts,radii,shape,box)
  if args.method=='radius_convolution': return ndimage.gaussian_filter(g.astype(np.float32),args.smooth/np.mean(spacing),mode='wrap'),{'scalar_semantics':'Gaussian convolution of sphere-indicator; retains radius/form-factor before smoothing'}
  sd=periodic_signed_distance(g,spacing)
  if args.method=='signed_distance': return -sd,{'scalar_semantics':'negative signed distance to decorated sphere union (larger inside)'}
  # nearest-center power score max_i(R_i^2-d_i^2), evaluated by periodic local stamping
  out=np.full(shape,-np.inf,np.float32); nz,ny,nx=shape; dx=L[0]/nx;dy=L[1]/ny;dz=L[2]/nz
  rcut=max(args.power_cutoff,float(np.max(radii))*2)
  for c,r in zip(pts,radii):
   rx=int(np.ceil(rcut/dx));ry=int(np.ceil(rcut/dy));rz=int(np.ceil(rcut/dz)); ix=int(c[0]%L[0]/dx);iy=int(c[1]%L[1]/dy);iz=int(c[2]%L[2]/dz)
   ox=np.arange(-rx,rx+1);oy=np.arange(-ry,ry+1);oz=np.arange(-rz,rz+1);zz,yy,xx=np.meshgrid(oz,oy,ox,indexing='ij')
   v=(r*r-(xx*dx)**2-(yy*dy)**2-(zz*dz)**2).astype(np.float32); zi=(iz+zz)%nz;yi=(iy+yy)%ny;xi=(ix+xx)%nx; np.maximum.at(out,(zi,yi,xi),v)
  return out,{'scalar_semantics':'power-distance score max_i(R_i^2-d_periodic^2); retains individual radii'}
 if args.method=='fourier':
  a=deposit_points(pts,shape,box); F=np.fft.fftn(a); kz=np.fft.fftfreq(shape[0],d=spacing[0])*2*np.pi;ky=np.fft.fftfreq(shape[1],d=spacing[1])*2*np.pi;kx=np.fft.fftfreq(shape[2],d=spacing[2])*2*np.pi
  KZ,KY,KX=np.meshgrid(kz,ky,kx,indexing='ij'); K=np.sqrt(KX*KX+KY*KY+KZ*KZ); filt=np.exp(-.5*((K-args.k0)/args.dk)**2); filt[0,0,0]=0
  return np.fft.ifftn(F*filt).real.astype(np.float32),{'scalar_semantics':'band-pass Fourier-filtered center density; filter chooses length scale independently'}
 if args.method in ('gyroid','diamond','primitive'):
  nz,ny,nx=shape; z=(np.arange(nz)+0.5)*2*np.pi/nz; y=(np.arange(ny)+0.5)*2*np.pi/ny; x=(np.arange(nx)+0.5)*2*np.pi/nx
  Z,Y,X=np.meshgrid(z,y,x,indexing='ij')
  if args.method=='gyroid': v=np.sin(X)*np.cos(Y)+np.sin(Y)*np.cos(Z)+np.sin(Z)*np.cos(X)
  elif args.method=='diamond': v=np.sin(X)*np.sin(Y)*np.sin(Z)+np.sin(X)*np.cos(Y)*np.cos(Z)+np.cos(X)*np.sin(Y)*np.cos(Z)+np.cos(X)*np.cos(Y)*np.sin(Z)
  else: v=np.cos(X)+np.cos(Y)+np.cos(Z)
  return v.astype(np.float32),{'scalar_semantics':args.method+' analytic TPMS nodal approximation; zero level is the minimal benchmark and gives two equal-volume labyrinths; a nonzero threshold gives the requested unequal fraction but is not itself a true minimal surface'}
 if args.method=='binary_smooth':
  if binary is None: raise ValueError('binary_smooth requires --input-npz or --input-tif')
  if binary.shape!=shape: binary=ndimage.zoom(binary,np.array(shape)/np.array(binary.shape),order=0,mode='grid-wrap')>0.5
  return ndimage.gaussian_filter(binary.astype(np.float32),args.smooth/np.mean(spacing),mode='wrap'),{'scalar_semantics':'Gaussian convolution of supplied binary indicator; phase convention explicitly selected'}
 raise ValueError(args.method)

def threshold_fraction(s,phi,direct):
 # exact order-statistic threshold; ties may cause <= 1 voxel discrepancy except repeated scalar values
 n=s.size; k=int(round(phi*n)); idx=max(0,min(n-1,n-k)); t=float(np.partition(s.ravel(),idx)[idx]); g=s>=t
 if g.sum()!=k:
  order=np.argpartition(s.ravel(),n-k)[n-k:]; g=np.zeros(n,bool);g[order]=True;g=g.reshape(s.shape)
 return (g if direct else ~g),t

def cahn_hilliard(g,steps,dt,kappa):
 u=g.astype(np.float32)*2-1; target=u.mean(); shape=u.shape
 kz=np.fft.fftfreq(shape[0])*2*np.pi;ky=np.fft.fftfreq(shape[1])*2*np.pi;kx=np.fft.fftfreq(shape[2])*2*np.pi;KZ,KY,KX=np.meshgrid(kz,ky,kx,indexing='ij'); k2=KX*KX+KY*KY+KZ*KZ
 for _ in range(steps):
  mu=u*u*u-u- kappa*ndimage.laplace(u,mode='wrap'); u += dt*ndimage.laplace(mu,mode='wrap'); u += target-u.mean()
 return u

def periodic_components(g):
 st=ndimage.generate_binary_structure(3,1); lab,n=ndimage.label(g,st); parent=np.arange(n+1)
 def find(a):
  while parent[a]!=a: parent[a]=parent[parent[a]];a=parent[a]
  return a
 def union(a,b):
  a=find(a);b=find(b)
  if a and b and a!=b: parent[b]=a
 wraps=[]
 for ax in range(3):
  A=np.take(lab,0,axis=ax);B=np.take(lab,-1,axis=ax); m=(A>0)&(B>0)
  for a,b in zip(A[m].ravel(),B[m].ravel()): union(int(a),int(b))
  wraps.append(bool(m.any()))
 roots={find(i) for i in range(1,n+1)}
 return len(roots),wraps

def curvature_metrics(s,t,spacing):
 f=s-t; gz,gy,gx=np.gradient(f,*spacing,edge_order=2); q=np.sqrt(gx*gx+gy*gy+gz*gz)+1e-12; nx,ny,nz=gx/q,gy/q,gz/q
 H=.5*(np.gradient(nx,spacing[2],axis=2)+np.gradient(ny,spacing[1],axis=1)+np.gradient(nz,spacing[0],axis=0))
 band=np.abs(f)<=max(np.std(f)*.03,1e-6); vals=H[band];
 return {'mean_curvature_mean':float(np.mean(vals)) if vals.size else None,'mean_curvature_rms':float(np.sqrt(np.mean(vals*vals))) if vals.size else None,'mean_curvature_p05_p50_p95':np.percentile(vals,[5,50,95]).tolist() if vals.size else []}

def analyze(g,s,t,box):
 L=np.diag(box); sp=(L[2]/g.shape[0],L[1]/g.shape[1],L[0]/g.shape[2]); c1,w1=periodic_components(g);c0,w0=periodic_components(~g)
 # grid-face specific area, periodic
 area=sum(np.count_nonzero(g!=np.roll(g,1,axis=a))*[sp[1]*sp[2],sp[0]*sp[2],sp[0]*sp[1]][a] for a in range(3))/2
 vol=np.prod(L); out={'achieved_fraction':float(g.mean()),'components_phase_true':c1,'components_phase_false':c0,'wrap_true_zyx':w1,'wrap_false_zyx':w0,'bicontinuous':all(w1) and all(w0),'specific_surface_grid_face_per_length':float(area/vol),'specific_surface_warning':'grid-face estimator is resolution/orientation dependent'}
 out.update(curvature_metrics(s,t,sp)); return out

def main():
 p=argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
 p.add_argument('--input-centers',type=Path);p.add_argument('--input-npz',type=Path);p.add_argument('--input-tif',type=Path);p.add_argument('--npz-key',default='g');p.add_argument('--npz-phase',choices=['true_original_spheres','false_inverse_material'],default='true_original_spheres')
 p.add_argument('--radius',type=float);p.add_argument('--radius-csv',type=Path);p.add_argument('--chi',type=float);p.add_argument('--source-phi',type=float);p.add_argument('--config',type=int,default=0);p.add_argument('--lambda-radius',type=float,default=1.0)
 p.add_argument('--method',choices=['center_gaussian','radius_convolution','signed_distance','power_distance','fourier','binary_smooth','gyroid','diamond','primitive'],required=True);p.add_argument('--sigma',type=float,default=.5);p.add_argument('--smooth',type=float,default=.25);p.add_argument('--power-cutoff',type=float,default=2.0);p.add_argument('--k0',type=float,default=6.0);p.add_argument('--dk',type=float,default=2.0)
 p.add_argument('--fraction',type=float,required=True);p.add_argument('--phase',choices=['direct','inverse'],default='direct');p.add_argument('--grid',type=int,nargs=3,default=[128,128,128],metavar=('NZ','NY','NX'));p.add_argument('--box-length',type=float);p.add_argument('--physical-box-um',type=float)
 p.add_argument('--relax',choices=['none','cahn_hilliard'],default='none');p.add_argument('--relax-steps',type=int,default=0);p.add_argument('--relax-dt',type=float,default=.02);p.add_argument('--relax-kappa',type=float,default=.5)
 p.add_argument('--output-root',type=Path,required=True);p.add_argument('--case-name',default='periodic_msl');p.add_argument('--parent-case-id');p.add_argument('--seed',type=int,default=0);p.add_argument('--save-scalar',action='store_true');p.add_argument('--validate-only',action='store_true');p.add_argument('--what-if',action='store_true')
 a=p.parse_args();
 if not 0<a.fraction<1: p.error('--fraction must be in (0,1)')
 inputs=[x for x in (a.input_centers,a.input_npz,a.input_tif) if x]
 analytic=a.method in ('gyroid','diamond','primitive')
 if (analytic and len(inputs)!=0) or ((not analytic) and len(inputs)!=1): p.error('select no input for analytic TPMS, otherwise exactly one primary input')
 for x in inputs+([a.radius_csv] if a.radius_csv else []):
  if x and not x.is_file(): p.error(f'missing file: {x}')
 if a.validate_only or a.what_if:
  print(json.dumps({'valid':True,'would_create_under':str(a.output_root),'method':a.method,'input':(str(inputs[0]) if inputs else None),'cloud_submission':False},indent=2));return
 stamp=time.strftime('%Y%m%d_%H%M%S'); case_id=f'{stamp}_{a.case_name}_{uuid.uuid4().hex[:8]}'; out=a.output_root/case_id
 if out.exists(): raise FileExistsError('case path already exists')
 out.mkdir(parents=True,exist_ok=False); (out/'previews').mkdir(); logging.basicConfig(filename=out/'workflow.log',level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s'); logging.info('command=%r',sys.argv)
 pts=None;radii=None;binary=None;box=None;radius_meta=None
 if analytic:
  box=np.eye(3)*(a.box_length or 1.0)
 elif a.input_centers:
  pts,box=parse_center_file(a.input_centers)
  if a.box_length: box=np.eye(3)*a.box_length
  if not np.allclose(box,np.diag(np.diag(box))): raise NotImplementedError('scalar generators currently require orthorhombic boxes; box matrix preserved in metadata')
  if a.radius is not None: radii=np.full(len(pts),a.radius)
  elif a.radius_csv:
   r,radius_meta=radius_from_csv(a.radius_csv,a.chi,a.source_phi,a.config,a.lambda_radius);radii=np.full(len(pts),r)
 else:
  if a.input_npz:
   raw=np.load(a.input_npz,allow_pickle=False)[a.npz_key].astype(bool); binary=raw if a.npz_phase=='true_original_spheres' else ~raw
  else: binary=tifffile.imread(a.input_tif)>0
  L=a.box_length or 1.0; box=np.eye(3)*L
 s,sem=build_scalar(a,pts,box,radii,binary)
 g,t=threshold_fraction(s,a.fraction,a.phase=='direct')
 classification=('known_tpms_benchmark_zero_level' if analytic and abs(t)<1e-6 and abs(a.fraction-0.5)<2/s.size else ('analytic_tpms_nodal_level_set_not_minimal_at_unequal_fraction' if analytic else 'isosurface_of_point_derived_scalar_field'))
 if a.relax=='cahn_hilliard' and a.relax_steps>0:
  s=cahn_hilliard(g,a.relax_steps,a.relax_dt,a.relax_kappa);g,t=threshold_fraction(s,a.fraction,True);classification='surface_area_relaxed_at_fixed_volume_approximately'
 metrics=analyze(g,s,t,box); metrics['minimality_classification']=classification; metrics['known_tpms_benchmark']=bool(classification=='known_tpms_benchmark_zero_level')
 tifffile.imwrite(out/'geometry_binary_zyx.tif',(g.astype(np.uint8)*255),photometric='minisblack',compression=None)
 if a.save_scalar: np.savez_compressed(out/'scalar_field_zyx.npz',scalar=s.astype(np.float32),threshold=t)
 for ax,name in enumerate('zyx'): tifffile.imwrite(out/'previews'/f'mid_{name}.tif',(np.take(g,g.shape[ax]//2,axis=ax).astype(np.uint8)*255))
 manifest=[]
 for x in inputs+([a.radius_csv] if a.radius_csv else []): manifest.append({'path':str(x.resolve()),'sha256':sha256(x),'bytes':x.stat().st_size})
 cfg=vars(a).copy(); cfg={k:(str(v) if isinstance(v,Path) else v) for k,v in cfg.items()}
 meta={'schema':'p6-periodic-msl-v1','case_id':case_id,'parent_case_id':a.parent_case_id,'created_local':stamp,'array_axis_order':'zyx','point_column_order':'xyz','periodic_axes':['x','y','z'],'box_matrix':box.tolist(),'physical_box_um':a.physical_box_um,'input_kind':('analytic_tpms' if analytic else ('centers_only' if a.input_centers and radii is None else ('radius_decorated_centers' if a.input_centers else 'existing_binary_field'))),'phase_convention':{'output_true_255':'selected material phase','npz_observed':'g=True fraction matches filename phi2; existing audit script states g=True original spheres/air voids for inverse material'},'threshold':t,'construction':sem,'radius_metadata':radius_meta,'metrics':metrics,'software':{'python':sys.version,'numpy':np.__version__,'platform':platform.platform()},'command':subprocess.list2cmdline(sys.argv),'seed':a.seed}
 jwrite(out/'configuration.json',cfg);jwrite(out/'metadata.json',meta);jwrite(out/'input_manifest_sha256.json',manifest)
 outputs=[]
 for f in out.rglob('*'):
  if f.is_file() and f.name!='output_manifest_sha256.json': outputs.append({'path':str(f.relative_to(out)),'sha256':sha256(f),'bytes':f.stat().st_size})
 jwrite(out/'output_manifest_sha256.json',outputs); jwrite(out/'CASE_COMPLETE.json',{'case_id':case_id,'complete':True}); print(out)
if __name__=='__main__': main()
