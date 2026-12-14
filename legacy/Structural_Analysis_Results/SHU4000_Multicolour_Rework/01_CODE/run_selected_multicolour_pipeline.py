#!/usr/bin/env python3
"""Run selected prepared cases through inspect -> geometry -> material -> preview -> estimate -> run -> postprocess -> colour."""
from pathlib import Path
import argparse,json,subprocess,sys
import pandas as pd

def run(cmd,log,cwd):
 log.parent.mkdir(parents=True,exist_ok=True)
 with log.open('w',encoding='utf-8') as f:
  f.write('COMMAND:\n'+repr(cmd)+'\n')
  p=subprocess.Popen(cmd,cwd=str(cwd),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
  for line in p.stdout:print(line,end='');f.write(line)
  rc=p.wait();f.write(f'RETURN_CODE={rc}\n')
 if rc:raise RuntimeError(f'Command failed ({rc}): {log}')
def main():
 p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--pipeline',type=Path,required=True);p.add_argument('--output-root',type=Path,required=True);p.add_argument('--log-dir',type=Path,required=True);p.add_argument('--actions',nargs='+',default=['inspect','geometry-check','material-check','preview','estimate','run','postprocess','colour']);p.add_argument('--yes-run',action='store_true');a=p.parse_args()
 for f in (a.manifest,a.pipeline):
  if not f.is_file():raise FileNotFoundError(f)
 if 'run' in a.actions and not a.yes_run:raise ValueError('Including run requires --yes-run')
 d=pd.read_csv(a.manifest);a.output_root.mkdir(parents=True,exist_ok=True);a.log_dir.mkdir(parents=True,exist_ok=True)
 for _,r in d.iterrows():
  tif=Path(r.unit_cell);meta=Path(r.metadata);ri=Path(r.ri_file)
  for f in (tif,meta,ri):
   if not f.is_file():raise FileNotFoundError(f)
  name=str(r.sample_name)
  common=['--input-tif',str(tif),'--metadata-json',str(meta),'--sample-name',name,'--voxel-x-nm',str(r.voxel_nm_x),'--voxel-y-nm',str(r.voxel_nm_y),'--voxel-z-nm',str(r.voxel_nm_z),'--solid-value','255','--y-periods','1','--polarizations','both','--solid-material','tabulated','--solid-nk-file',str(ri),'--fluid-material','fixed','--n-fluid','1','--n-environment','1','--nk-wavelength-unit','nm','--nk-skiprows','1','--fit-range','monitor','--fit-min-poles','1','--fit-max-poles','6','--fit-tolerance','1e-3','--fit-max-accepted-rms','1e-2','--grid-dl-nm','20','--run-time-ps','20','--shutoff','0','--wavelength-min-nm','365','--wavelength-max-nm','950','--source-min-nm','365','--source-max-nm','950','--n-wavelengths','251','--air-buffer-um','1','--source-gap-um','.5','--monitor-gap-um','.25','--absorbing-boundary','absorber','--absorber-layers','40','--physical-tolerance','.05','--fail-on-qc','--output-root',str(a.output_root),'--folder-name','SHU4000_Multicolour_Corrected_Selected']
  for action in a.actions:
   extra=[]
   if action=='run':extra=['--yes-run']
   if action=='colour':
    spectrum=a.output_root/f'{name}_yp1_d20_t20'/'processed'/'spectra.csv'
    if not spectrum.is_file():raise FileNotFoundError(f'Missing calculated spectrum before colour: {spectrum}')
    extra=['--calculated-spectrum',str(spectrum)]
   print(f'\n[{name}] {action}')
   run([sys.executable,str(a.pipeline),action]+common+extra,a.log_dir/f'{name}_{action}.log',a.pipeline.parent)
 print(json.dumps({'status':'success','cases':len(d),'output_root':str(a.output_root)},indent=2))
if __name__=='__main__':
 try:main()
 except Exception as e:print(f'ERROR: {e}',file=sys.stderr);sys.exit(1)
