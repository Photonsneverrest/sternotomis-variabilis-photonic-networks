#!/usr/bin/env python3
import argparse,hashlib,json,subprocess,sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
import trimesh

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--grid',type=int,default=128);ap.add_argument('--radius-scale',type=float,default=1);a=ap.parse_args()
 if a.output.exists():
  ap.error('output exists')
 a.output.mkdir(parents=True)
 z=np.load(a.input,allow_pickle=False);f=z['centers_fractional'];B=z['box_matrix_rows'];R=float(z['radius'])*a.radius_scale;sh=np.array(np.meshgrid([-1,0,1],[-1,0,1],[-1,0,1],indexing='ij')).reshape(3,-1).T;tree=cKDTree(np.vstack([(f+s)@B for s in sh]));g=a.grid;u=(np.arange(g)+.5)/g;field=np.empty((g,g,g),np.float32)
 for k,w in enumerate(u):
  F=np.stack(np.meshgrid(u,u,[w],indexing='ij'),-1).reshape(-1,3);d,_=tree.query(F@B,k=1,workers=-1);field[k]=d.reshape(g,g)-R
 tiled=np.tile(field,(3,3,3));verts,faces,_,_=marching_cubes(tiled,level=0,spacing=(1/g,1/g,1/g));verts-=1
 m=trimesh.Trimesh(vertices=verts[:,[1,2,0]]@B,faces=faces,process=False);m.export(a.output/'sphere_union_unfolded_3x3x3.ply')
 rep={'schema':'p6-periodic-sphere-union-mesh-v1','input':str(a.input.resolve()),'input_sha256':sha(a.input),'grid':g,'radius':R,'vertices':int(len(verts)),'faces':int(len(faces)),'representation':'unfolded 3x3x3 periodic image mesh; validation and visualization only; not torus-quotiented and not yet an SE input','watertight_unfolded':bool(m.is_watertight),'euler_unfolded':int(m.euler_number),'command':subprocess.list2cmdline(sys.argv)};(a.output/'mesh.json').write_text(json.dumps(rep,indent=2),encoding='utf-8');print(json.dumps(rep,indent=2))
if __name__=='__main__':main()
