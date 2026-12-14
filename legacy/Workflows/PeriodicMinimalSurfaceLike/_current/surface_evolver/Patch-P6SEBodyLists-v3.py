#!/usr/bin/env python3
"""Create a versioned FE file with explicit BODIES facet lists from a v2 FE file.
Removes ignored BACKBODY/FRONTBODY tokens and writes wrapped physical lines.
"""
import argparse,hashlib,json,re,sys
from pathlib import Path

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def wrapped_body(stream,body,sign,count,target,chunk=200):
 ids=[str(sign*i) for i in range(1,count+1)]
 stream.write(f'{body} ')
 for start in range(0,count,chunk):
  stream.write(' '.join(ids[start:start+chunk]))
  if start+chunk<count:stream.write(' \\\r\n  ')
 stream.write(f' VOLUME {target:.17g}\r\n')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--source-fe',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--faces',type=int,required=True);ap.add_argument('--solid-target',type=float,required=True);ap.add_argument('--void-target',type=float,required=True);a=ap.parse_args()
 if a.output.exists():
  ap.error('output exists')
 a.output.mkdir(parents=True)
 out=a.output/'mrj_idx0000_grid096_dominant_bodies_v3.fe';state='copy'
 with a.source_fe.open('r',encoding='ascii',errors='strict') as src,out.open('w',encoding='ascii',newline='') as dst:
  for raw in src:
   line=raw.rstrip('\r\n')
   upper=line.strip().upper()
   if upper=='BODIES':
    dst.write('BODIES\r\n');wrapped_body(dst,1,1,a.faces,a.solid_target);wrapped_body(dst,2,-1,a.faces,a.void_target);state='skip_bodies';continue
   if state=='skip_bodies':
    if upper=='READ':dst.write('\r\nREAD\r\n');state='copy'
    continue
   if state=='copy':
    if re.match(r'^\s*\d+\s+[-\d]',line) and (' BACKBODY 1 FRONTBODY 2' in line):line=line.replace(' BACKBODY 1 FRONTBODY 2','')
    dst.write(line+'\r\n')
 rep={'schema':'p6-se-body-list-patch-v3','source':str(a.source_fe.resolve()),'source_sha256':sha(a.source_fe),'output':str(out.resolve()),'output_sha256':sha(out),'bytes':out.stat().st_size,'faces':a.faces,'body_assignment':'explicit signed facet lists in BODIES section using physical line splicing','warning_tokens_removed':True}
 (a.output/'body_list_patch.json').write_text(json.dumps(rep,indent=2),encoding='utf-8');print(json.dumps(rep,indent=2))
if __name__=='__main__':main()
