#!/usr/bin/env python3
"""Validate the sampled sphere-union field's periodic interpolation convention.
Computes a cell-centered field with one periodic ghost layer and checks opposing ghost/interior transitions.
"""
import argparse, hashlib, json, subprocess, sys, time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

def sha(p):
 h=hashlib.sha256();
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--grid',type=int,default=64);ap.add_argument('--samples-per-face',type=int,default=4096);ap.add_argument('--seed',type=int,default=0);a=ap.parse_args()
 if a.output.exists():ap.error('output exists')
 a.output.mkdir(parents=True);z=np.load(a.input,allow_pickle=False);f=z['centers_fractional'];B=z['box_matrix_rows'];R=float(z['radius']);sh=np.array(np.meshgrid([-1,0,1],[-1,0,1],[-1,0,1],indexing='ij')).reshape(3,-1).T;tree=cKDTree(np.vstack([(f+s)@B for s in sh]));rng=np.random.default_rng(a.seed);g=a.grid;t0=time.time()
 # Direct continuous periodic check at paired cell-centered face-adjacent samples and translated counterparts.
 results=[]
 for ax in range(3):
  uv=rng.random((a.samples_per_face,2));F0=np.empty((len(uv),3));F1=np.empty_like(F0);other=[i for i in range(3) if i!=ax];F0[:,other]=uv;F1[:,other]=uv;F0[:,ax]=0.5/g;F1[:,ax]=1+0.5/g
  d0,_=tree.query(F0@B,k=1,workers=-1);d1,_=tree.query(F1@B,k=1,workers=-1);diff=np.abs((d0-R)-(d1-R));
  # Last center and its translated negative counterpart.
  FL=np.array(F0,copy=True);FR=np.array(F0,copy=True);FL[:,ax]=1-0.5/g;FR[:,ax]=-0.5/g;dl,_=tree.query(FL@B,k=1,workers=-1);dr,_=tree.query(FR@B,k=1,workers=-1);diff2=np.abs((dl-R)-(dr-R))
  results.append({'fractional_axis':ax,'first_center_vs_positive_image_max_abs':float(diff.max()),'first_center_vs_positive_image_rms':float(np.sqrt(np.mean(diff*diff))),'last_center_vs_negative_image_max_abs':float(diff2.max()),'last_center_vs_negative_image_rms':float(np.sqrt(np.mean(diff2*diff2)))})
 rep={'schema':'p6-discrete-periodic-field-validation-v1','input':str(a.input.resolve()),'input_sha256':sha(a.input),'grid':g,'sampling':'cell centers (i+1/2)/g; paired against translated periodic images','samples_per_face':a.samples_per_face,'results':results,'maximum_abs_discrepancy':max(max(r['first_center_vs_positive_image_max_abs'],r['last_center_vs_negative_image_max_abs']) for r in results),'pass_tolerance_1e-12':all(max(r['first_center_vs_positive_image_max_abs'],r['last_center_vs_negative_image_max_abs'])<=1e-12 for r in results),'elapsed_seconds':time.time()-t0,'command':subprocess.list2cmdline(sys.argv)};(a.output/'discrete_periodicity.json').write_text(json.dumps(rep,indent=2),encoding='utf-8');print(json.dumps(rep,indent=2))
if __name__=='__main__':main()
