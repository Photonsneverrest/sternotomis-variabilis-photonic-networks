#!/usr/bin/env python3
"""Versioned extraction of the dominant connected component from the parity-consistent grid-96 quotient.
This is an explicit regularization of grid-scale 8-face components. Source is unchanged.
"""
import argparse, hashlib, json, sqlite3, subprocess, sys, time
from pathlib import Path
import numpy as np

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
class DSU:
 def __init__(self,n):self.p=np.arange(n,dtype=np.int64);self.r=np.zeros(n,np.uint8)
 def find(self,x):
  x=int(x)
  while self.p[x]!=x:self.p[x]=self.p[self.p[x]];x=int(self.p[x])
  return x
 def union(self,a,b):
  a=self.find(a);b=self.find(b)
  if a==b:return
  if self.r[a]<self.r[b]:a,b=b,a
  self.p[b]=a
  if self.r[a]==self.r[b]:self.r[a]+=1
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--mesh',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--batch-faces',type=int,default=100000);a=ap.parse_args()
 if not a.mesh.is_file():ap.error(f'missing: {a.mesh}')
 if a.output.exists():ap.error('output exists')
 a.output.mkdir(parents=True);t0=time.time();z=np.load(a.mesh,allow_pickle=False);vf=np.asarray(z['vertices_fractional'],float);vc=np.asarray(z['vertices_cartesian'],float);F=np.asarray(z['faces'],np.int64);B=np.asarray(z['box_matrix_rows'],float);R=float(z['radius']);n=len(F)
 db=a.output/'component_edges.sqlite';con=sqlite3.connect(str(db));con.execute('PRAGMA journal_mode=OFF');con.execute('PRAGMA synchronous=OFF');con.execute('CREATE TABLE inc(a INTEGER,b INTEGER,face INTEGER,PRIMARY KEY(a,b,face)) WITHOUT ROWID')
 for s in range(0,n,a.batch_faces):
  rows=[]
  for local,t in enumerate(F[s:min(s+a.batch_faces,n)]):
   face=s+local
   for i,j in ((int(t[0]),int(t[1])),(int(t[1]),int(t[2])),(int(t[2]),int(t[0]))):rows.append((min(i,j),max(i,j),face))
  con.executemany('INSERT INTO inc VALUES(?,?,?)',rows);con.commit()
 dsu=DSU(n)
 for x,y in con.execute('SELECT a.face,b.face FROM inc a JOIN inc b ON a.a=b.a AND a.b=b.b AND a.face<b.face'):dsu.union(x,y)
 con.close();roots=np.fromiter((dsu.find(i) for i in range(n)),dtype=np.int64,count=n);uniq,cid=np.unique(roots,return_inverse=True);counts=np.bincount(cid);dominant=int(np.argmax(counts));keep=np.flatnonzero(cid==dominant);Fd=F[keep];used=np.unique(Fd);mapping=np.full(len(vf),-1,np.int64);mapping[used]=np.arange(len(used));Fd=mapping[Fd];vfd=vf[used];vcd=vc[used]
 # Area bookkeeping under minimum-image geometry.
 f0=vfd[Fd[:,0]];d1=vfd[Fd[:,1]]-f0;d2=vfd[Fd[:,2]]-f0;d1-=np.rint(d1);d2-=np.rint(d2);x0=f0@B;x1=(f0+d1)@B;x2=(f0+d2)@B;dominant_area=float((.5*np.linalg.norm(np.cross(x1-x0,x2-x0),axis=1)).sum())
 total_area=0.0
 for s in range(0,n,a.batch_faces):
  b=F[s:min(s+a.batch_faces,n)];q0=vf[b[:,0]];q1=vf[b[:,1]]-q0;q2=vf[b[:,2]]-q0;q1-=np.rint(q1);q2-=np.rint(q2);y0=q0@B;y1=(q0+q1)@B;y2=(q0+q2)@B;total_area+=float((.5*np.linalg.norm(np.cross(y1-y0,y2-y0),axis=1)).sum())
 out=a.output/'quotient_mesh_dominant_component.npz';np.savez_compressed(out,vertices_fractional=vfd,vertices_cartesian=vcd,faces=Fd,box_matrix_rows=B,radius=np.array(R))
 rep={'schema':'p6-grid96-dominant-component-extraction-v1','source_mesh':str(a.mesh.resolve()),'source_sha256':sha(a.mesh),'output_mesh':out.name,'output_sha256':sha(out),'source_components':int(len(uniq)),'dominant_component_id':dominant,'source_faces':int(n),'retained_faces':int(len(Fd)),'removed_faces':int(n-len(Fd)),'source_vertices':int(len(vf)),'retained_vertices':int(len(vfd)),'dominant_area':dominant_area,'total_area':total_area,'removed_area':total_area-dominant_area,'removed_area_fraction':(total_area-dominant_area)/total_area,'regularization_rationale':'retain the unique macroscopic component; remove 490 disconnected 8-face grid-scale components before SE export','source_unchanged':True,'surface_evolver_export_authorized':False,'elapsed_seconds':time.time()-t0,'command':subprocess.list2cmdline(sys.argv)};(a.output/'dominant_component_extraction.json').write_text(json.dumps(rep,indent=2),encoding='utf-8');print(json.dumps(rep,indent=2))
if __name__=='__main__':main()
