#!/usr/bin/env python3
"""Generate publication-quality vector figures for the SHU4000 advisor report."""
from pathlib import Path
import argparse, hashlib, json, sys
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

COLORS={0.90:'#005A9C',0.95:'#2B88D8',0.98:'#00A6A6',1.00:'#107C10',1.02:'#7FBA00',1.05:'#D83B01',1.10:'#5C2D91'}

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''): h.update(block)
    return h.hexdigest()

def spectrum(path):
    d=pd.read_csv(path)
    required={'wavelength_nm','R_unpolarized'}
    if not required.issubset(d.columns): raise ValueError(f'{path}: missing {sorted(required-set(d.columns))}')
    if 'valid_final' in d.columns:
        d=d[d.valid_final.astype(str).str.lower().isin(['true','1'])]
    d=d[['wavelength_nm','R_unpolarized']].apply(pd.to_numeric,errors='coerce').dropna().sort_values('wavelength_nm')
    if len(d)<20: raise ValueError(f'{path}: fewer than 20 valid rows')
    return d

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--summary-csv',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--dpi',type=int,default=420)
    a=p.parse_args()
    if not a.summary_csv.is_file(): raise FileNotFoundError(a.summary_csv)
    if a.output_dir.exists() and any(a.output_dir.iterdir()): raise FileExistsError(f'Refusing non-empty output: {a.output_dir}')
    a.output_dir.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(a.summary_csv)
    req={'lambda','spectra_csv','grid_dl_nm','solid_fraction','R_mean_400_700','R_max','R_peak_nm','residual_rms'}
    if not req.issubset(d.columns): raise ValueError(f'Missing columns: {sorted(req-set(d.columns))}')
    for c in req-{'spectra_csv'}: d[c]=pd.to_numeric(d[c],errors='coerce')
    if d[list(req-{'spectra_csv'})].isna().any().any(): raise ValueError('Missing/non-numeric values')
    if d['lambda'].duplicated().any(): raise ValueError('Duplicate lambda rows')
    d=d.sort_values('lambda').reset_index(drop=True)

    plt.rcParams.update({'font.size':15,'axes.labelsize':17,'xtick.labelsize':14,'ytick.labelsize':14,'legend.fontsize':12,'axes.linewidth':1.3,'lines.linewidth':3.0,'pdf.fonttype':42,'ps.fonttype':42})
    sources=[]
    fig,ax=plt.subplots(figsize=(12.8,6.6),constrained_layout=True)
    for _,row in d.iterrows():
        path=Path(str(row.spectra_csv))
        if not path.is_file(): raise FileNotFoundError(path)
        s=spectrum(path); lam=float(row['lambda'])
        ax.plot(s.wavelength_nm,s.R_unpolarized,color=COLORS.get(round(lam,2)),label=fr'$\lambda={lam:g}$')
        sources.append({'lambda':lam,'path':str(path.resolve()),'sha256':sha256(path),'rows':len(s)})
    ax.axvspan(400,700,color='#F3F2F1',alpha=.38,zorder=-10,label='visible range')
    ax.set_xlabel('Wavelength (nm)');ax.set_ylabel('Unpolarized reflectance')
    ax.set_xlim(365,950);ax.set_ylim(0,0.44);ax.grid(alpha=.22)
    ax.legend(title='Radius scale',ncol=2,loc='upper right',framealpha=.96)
    ax.text(.015,.965,r'$\lambda<1$: separated   $\lambda\approx1$: contact   $\lambda>1$: overlap',transform=ax.transAxes,va='top',fontsize=13,bbox=dict(facecolor='white',edgecolor='.72',alpha=.94,pad=4))
    fig.savefig(a.output_dir/'reflectance_radius_sweep_report.pdf',bbox_inches='tight');fig.savefig(a.output_dir/'reflectance_radius_sweep_report.png',dpi=a.dpi,bbox_inches='tight');plt.close(fig)

    ref=d.iloc[(d['lambda']-1).abs().argmin()]
    metrics={'Mean visible reflectance':('R_mean_400_700','#005A9C','o'),'Maximum reflectance':('R_max','#D83B01','s'),'Peak wavelength':('R_peak_nm','#107C10','^'),'Oscillation amplitude':('residual_rms','#5C2D91','D')}
    fig,ax=plt.subplots(figsize=(12.8,6.6),constrained_layout=True)
    for label,(col,color,marker) in metrics.items(): ax.plot(d['lambda'],d[col]/float(ref[col]),color=color,marker=marker,ms=8,label=label)
    ax.axvspan(.995,1.005,color='#FFD335',alpha=.23,zorder=-5)
    ax.axvline(1,color='black',ls='--',lw=2,label=r'contact reference, $\lambda=1$')
    ax.set_xlabel(r'Radius scale $\lambda=R/R_0$');ax.set_ylabel(r'Metric / metric at $\lambda=1$')
    ax.set_xlim(.895,1.105);ax.set_ylim(.45,1.55);ax.grid(alpha=.22);ax.legend(loc='upper right',framealpha=.96)
    ax.annotate('contact / onset of overlap',xy=(1,1.01),xytext=(.962,.56),arrowprops=dict(arrowstyle='->',lw=1.6),fontsize=13)
    fig.savefig(a.output_dir/'percolation_metrics_report.pdf',bbox_inches='tight');fig.savefig(a.output_dir/'percolation_metrics_report.png',dpi=a.dpi,bbox_inches='tight');plt.close(fig)

    manifest={'generator':str(Path(__file__).resolve()),'generator_sha256':sha256(__file__),'summary_csv':str(a.summary_csv.resolve()),'summary_sha256':sha256(a.summary_csv),'summary_rows':len(d),'source_spectra':sources,'normalization_reference_lambda':float(ref['lambda']),'grid_dl_nm':sorted(d.grid_dl_nm.unique().tolist()),'outputs':['reflectance_radius_sweep_report.pdf','reflectance_radius_sweep_report.png','percolation_metrics_report.pdf','percolation_metrics_report.png']}
    (a.output_dir/'advisor_figure_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps({'status':'success','output_dir':str(a.output_dir)},indent=2))
if __name__=='__main__':
    try: main()
    except Exception as exc: print(f'ERROR: {exc}',file=sys.stderr);sys.exit(1)
