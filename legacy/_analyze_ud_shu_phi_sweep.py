#!/usr/bin/env python3
"""Widescreen comparison of the chi=0.35 DB fill-fraction sweep."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

ROOT=Path(r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton")
BASE=ROOT/r"UD_SHU_DB_phi_screen_chi035\FDTD_results"
OUT=ROOT/r"UD_SHU_DB_phi_screen_chi035\comparative_summary"
CASES={
 .05:"periodic_chi0.35_phi0.05_idx00606_DB_yp6_d20_t20",
 .15:"periodic_chi0.35_phi0.15_idx01081_DB_yp6_d20_t20",
 .25:"periodic_chi0.35_phi0.25_idx01245_DB_yp6_d20_t20",
 .35:"periodic_chi0.35_phi0.35_idx00511_DB_yp6_d20_t20",
 .45:"periodic_chi0.35_phi0.45_idx00462_DB_yp6_d20_t20",
}

def cols(d):
 return {q:next(c for c in (f'{q}_unpolarized',q) if c in d.columns) for q in 'RTA'}
def color(path):
 x=json.loads(path.read_text(encoding='utf-8'))['colour_properties']; lab=x['CIELAB']; rgb=x['sRGB']
 return dict(L=float(lab['L']),a=float(lab['a']),b=float(lab['b']),C=float(lab.get('C',np.hypot(lab['a'],lab['b']))),h=float(lab.get('hue_deg',np.degrees(np.arctan2(lab['b'],lab['a']))%360)),r=float(rgb['r']),g=float(rgb['g']),blue=float(rgb['b']),hex=x.get('Hex',{}).get('hex',''))
def mean(x,y,lo,hi):
 m=(x>=lo)&(x<=hi)&np.isfinite(y);return float(np.trapz(y[m],x[m])/(x[m][-1]-x[m][0]))
def save(fig,name):
 fig.savefig(OUT/f'{name}.png',dpi=300,transparent=True,bbox_inches='tight');fig.savefig(OUT/f'{name}.pdf',transparent=True,bbox_inches='tight')

def main():
 OUT.mkdir(parents=True,exist_ok=True);spec={};colour={};metrics=[];metadata=[]
 for phi,folder in CASES.items():
  p=BASE/folder;d=pd.read_csv(p/'processed'/'spectra.csv');c=cols(d);o=np.argsort(d.wavelength_nm);w=d.wavelength_nm.to_numpy()[o]
  spec[phi]={'w':w,**{q:d[c[q]].to_numpy()[o] for q in 'RTA'}};colour[phi]=color(p/'processed'/'colour_R_unpolarized.json')
  m=json.loads((p/'metadata.json').read_text(encoding='utf-8'));g=m.get('geometry',{});inp=m.get('input',{})
  metadata.append({'phi':phi,'realized_solid_fraction':inp.get('solid_fraction'),'slab_thickness_um':g.get('slab_thickness_um'),'cell_um_xyz':g.get('cell_um_xyz')})
  row={'phi':phi,**{f'{q}_mean_400_700':mean(w,spec[phi][q],400,700) for q in 'RTA'}}
  for q in 'RTA':i=int(np.nanargmax(spec[phi][q]));row[f'{q}_max']=spec[phi][q][i];row[f'{q}_max_nm']=w[i]
  metrics.append(row)
 phis=sorted(CASES);cm=plt.get_cmap('viridis');norm=Normalize(min(phis),max(phis));cc={p:cm(norm(p)) for p in phis}
 fig=plt.figure(figsize=(16,9),constrained_layout=True);gs=fig.add_gridspec(3,2,width_ratios=(2.25,1))
 axes=[fig.add_subplot(gs[i,0]) for i in range(3)];labax=fig.add_subplot(gs[:2,1]);trend=fig.add_subplot(gs[2,1])
 for ax,q,title in zip(axes,'RAT',('Reflectance','Absorptance','Transmittance')):
  for p in phis:ax.plot(spec[p]['w'],spec[p][q],lw=2.5,color=cc[p],label=fr'$\phi={p:.2f}$')
  ax.set_ylabel(q);ax.set_ylim(-.03,1.03);ax.set_title(title);ax.grid(alpha=.22)
 axes[-1].set_xlabel('Wavelength (nm)');axes[0].legend(ncol=5,fontsize=9,loc='upper center')
 for p in phis:
  c=colour[p];face=np.clip([c['r'],c['g'],c['blue']],0,1);labax.scatter(c['a'],c['b'],s=190,c=[face],edgecolors='k',linewidths=1.2);labax.annotate(fr'$\phi={p:.2f}$',(c['a'],c['b']),xytext=(5,5),textcoords='offset points',fontsize=9)
 labax.axhline(0,c='.5',lw=.8);labax.axvline(0,c='.5',lw=.8);labax.set(xlabel='$a^*$',ylabel='$b^*$',title='Calculated CIELAB colours');labax.grid(alpha=.22);labax.set_aspect('equal',adjustable='datalim')
 md=pd.DataFrame(metrics)
 for q,mk in zip('RAT','os^'):trend.plot(md.phi,md[f'{q}_mean_400_700'],marker=mk,lw=2.2,label=f'Mean {q}')
 trend.set(xlabel='Nominal fill fraction $\phi$',ylabel='400–700 nm mean',title='Visible-band spectral means',ylim=(-.02,1.02));trend.grid(alpha=.22);trend.legend(fontsize=8,ncol=3)
 fig.suptitle('UD-SHU DB: fixed $\chi=0.35$, six periods, varying fill fraction',fontsize=16);save(fig,'UD_SHU_DB_phi_sweep_dashboard');plt.close(fig)
 pd.DataFrame(metrics).to_csv(OUT/'phi_sweep_spectral_summary.csv',index=False);pd.DataFrame([{'phi':p,**colour[p]} for p in phis]).to_csv(OUT/'phi_sweep_colour_summary.csv',index=False);pd.DataFrame(metadata).to_csv(OUT/'phi_sweep_metadata_summary.csv',index=False)
 print(f'Wrote dashboard and summaries to {OUT}')
if __name__=='__main__':main()
