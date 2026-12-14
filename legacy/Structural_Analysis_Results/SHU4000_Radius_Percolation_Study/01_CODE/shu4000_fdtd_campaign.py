#!/usr/bin/env python3
"""Orchestrate the SHU4000 radius FDTD campaign through the existing validated pipeline.
This wrapper never imports Tidy3D. It validates inputs, records provenance, and invokes the
user's fdtd_periodic_unitcell_pipeline.py as a subprocess with explicit arguments.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, platform, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

ACTIONS=('inspect','geometry-check','material-check','preview','estimate','run','postprocess','colour')

def sha256(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def load_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def run_logged(cmd, log, cwd):
    start=time.time()
    with log.open('a',encoding='utf-8',newline='\n') as f:
        f.write('\n$ '+' '.join('"'+x+'"' if ' ' in x else x for x in cmd)+'\n')
        f.flush()
        proc=subprocess.Popen(cmd,cwd=str(cwd),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line,end='');f.write(line)
        code=proc.wait();f.write(f'EXIT_CODE={code}; ELAPSED_SECONDS={time.time()-start:.3f}\n')
    if code:
        raise RuntimeError(f'Command failed with exit code {code}. See {log}')

def main():
    p=argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('action',choices=ACTIONS)
    p.add_argument('--study-run',type=Path,required=True,help='study_YYYYMMDD_HHMMSS produced by shu4000_radius_study.py')
    p.add_argument('--pipeline',type=Path,required=True)
    p.add_argument('--solid-nk-file',type=Path,required=True)
    p.add_argument('--output-root',type=Path,required=True)
    p.add_argument('--folder-name',default='SHU4000_Radius_Percolation')
    p.add_argument('--lambdas',type=float,nargs='+',default=[.90,.95,.98,1.0,1.02,1.05,1.10])
    p.add_argument('--grid-dl-nm',type=float,default=20.0)
    p.add_argument('--run-time-ps',type=float,default=20.0)
    p.add_argument('--n-wavelengths',type=int,default=251)
    p.add_argument('--yes-run',action='store_true')
    p.add_argument('--validate-only',action='store_true')
    a=p.parse_args()
    for f in (a.pipeline,a.solid_nk_file,a.study_run/'02_GEOMETRIES'/'case_manifest.csv'):
        if not f.is_file(): raise FileNotFoundError(f)
    if a.action=='run' and not a.yes_run: raise ValueError('Cloud execution blocked: action run requires --yes-run.')
    a.output_root.mkdir(parents=True,exist_ok=True)
    campaign=a.output_root/f'campaign_d{a.grid_dl_nm:g}_t{a.run_time_ps:g}'
    campaign.mkdir(parents=True,exist_ok=True)
    logs=campaign/'logs';logs.mkdir(exist_ok=True)
    records=[]
    for lam in a.lambdas:
        case=a.study_run/'02_GEOMETRIES'/f'lambda_{lam:.5f}'
        tif=case/'unit_cell.tif';meta=case/'metadata.json'
        if not tif.is_file() or not meta.is_file(): raise FileNotFoundError(f'Incomplete geometry case: {case}')
        m=load_json(meta); vox=m.get('voxel_nm_xyz')
        if not isinstance(vox,list) or len(vox)!=3 or any(float(x)<=0 for x in vox): raise ValueError(f'Invalid voxel_nm_xyz in {meta}')
        sample=f'SHU4000_chi0002_lambda{lam:.5f}'
        cmd=[sys.executable,str(a.pipeline),a.action,'--input-tif',str(tif),'--metadata-json',str(meta),'--sample-name',sample,
             '--solid-value','255','--voxel-x-nm',str(vox[0]),'--voxel-y-nm',str(vox[1]),'--voxel-z-nm',str(vox[2]),
             '--y-periods','1','--polarizations','both','--solid-material','tabulated','--solid-nk-file',str(a.solid_nk_file),'--nk-skiprows','1',
             '--fluid-material','fixed','--n-fluid','1.0','--n-environment','1.0','--fit-range','monitor','--grid-dl-nm',str(a.grid_dl_nm),
             '--run-time-ps',str(a.run_time_ps),'--shutoff','0','--wavelength-min-nm','365','--wavelength-max-nm','950',
             '--source-min-nm','319','--source-max-nm','1000','--n-wavelengths',str(a.n_wavelengths),'--air-buffer-um','1.0',
             '--source-gap-um','0.50','--monitor-gap-um','0.25','--absorbing-boundary','absorber','--absorber-layers','40',
             '--physical-tolerance','0.05','--fail-on-qc','--output-root',str(campaign/'fdtd_outputs'),'--folder-name',a.folder_name]
        if a.action=='run':cmd.append('--yes-run')
        records.append({'lambda':lam,'sample_name':sample,'input_tif':str(tif.resolve()),'input_tif_sha256':sha256(tif),'metadata_json':str(meta.resolve()),
                        'metadata_sha256':sha256(meta),'voxel_nm_xyz':vox,'action':a.action,'grid_dl_nm':a.grid_dl_nm,'command':cmd})
    manifest={'created_utc':datetime.now(timezone.utc).isoformat(),'wrapper':str(Path(__file__).resolve()),'wrapper_sha256':sha256(__file__),
              'pipeline':str(a.pipeline.resolve()),'pipeline_sha256':sha256(a.pipeline),'solid_nk_file':str(a.solid_nk_file.resolve()),
              'solid_nk_sha256':sha256(a.solid_nk_file),'study_run':str(a.study_run.resolve()),'python':sys.version,'platform':platform.platform(),
              'action':a.action,'parameters':{'grid_dl_nm':a.grid_dl_nm,'run_time_ps':a.run_time_ps,'n_wavelengths':a.n_wavelengths,
              'lambdas':a.lambdas,'y_periods':1,'polarizations':'both','wavelength_nm':[365,950],'absorber_layers':40,'shutoff':0},'cases':records}
    mp=campaign/f'manifest_{a.action}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
    mp.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    if a.validate_only:
        print(json.dumps({'status':'valid','manifest':str(mp),'cases':len(records),'action':a.action},indent=2));return
    for i,r in enumerate(records,1):
        print(f'\n[{i}/{len(records)}] {r["sample_name"]}: {a.action}')
        run_logged(r['command'],logs/f'{r["sample_name"]}_{a.action}.log',a.pipeline.parent)
    print(json.dumps({'status':'completed','action':a.action,'campaign':str(campaign),'manifest':str(mp),'cases':len(records)},indent=2))
if __name__=='__main__':
    try:main()
    except Exception as e:print(f'ERROR: {e}',file=sys.stderr);sys.exit(1)
