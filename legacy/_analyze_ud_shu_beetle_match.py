#!/usr/bin/env python3
"""Widescreen comparison of chi=0.35, six-period UD-SHU matches to four beetles."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
ROOT=Path(r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton")
OUT=ROOT/'UD_SHU_other_beetles_chi035_yp6'/'comparative_summary'
CASES={
 'DB':ROOT/r'UD_SHU_DB_chi_screen\FDTD_results_yp6_absorber\periodic_chi0.35_phiFolder0.35_idx00511_DB_yp6_d20_t20_full_absorber_yp6_d20_t20',
 'Dark Green':ROOT/r'UD_SHU_other_beetles_chi035_yp6\DarkGreen_chi035_yp6_d20_t20_full_absorber_yp6_d20_t20',
 'Turquoise':ROOT/r'UD_SHU_other_beetles_chi035_yp6\Turquoise_chi035_yp6_d20_t20_full_absorber_yp6_d20_t20',
 'Yellow':ROOT/r'UD_SHU_other_beetles_chi035_yp6\Yellow_chi035_yp6_d20_t20_full_absorber_yp6_d20_t20'}
COL={'DB':'#C47429','Dark Green':'#36808A','Turquoise':'#9BD4B0','Yellow':'#FADE8C'}
def getcols(d):return {q:next(c for c in (f'{q}_unpolarized',q) if c in d.columns) for q in 'RTA'}
def colour(p):
 x=json.loads(p.read_text(encoding='utf-8'))['colour_properties'];l=x['CIELAB'];r=x['sRGB'];return {'L':float(l['L']),'a':float(l['a']),'b':float(l['b']),'C':float(l.get('C',np.hypot(l['a'],l['b']))),'r':float(r['r']),'g':float(r['g']),'blue':float(r['b']),'hex':x.get('Hex',{}).get('hex','')}
def avg(x,y):m=(x>=400)&(x<=700);return float(np.trapz(y[m],x[m])/(x[m][-1]-x[m][0]))
def save(f,n):f.savefig(OUT/f'{n}.png',dpi=300,transparent=True,bbox_inches='tight');f.savefig(OUT/f'{n}.pdf',transparent=True,bbox_inches='tight')
def main():
 OUT.mkdir(parents=True,exist_ok=True);s={};c={};rows=[];met=[]
 for name,p in CASES.items():
  d=pd.read_csv(p/'processed'/'spectra.csv');co=getcols(d);o=np.argsort(d.wavelength_nm);w=d.wavelength_nm.to_numpy()[o];s[name]={'w':w,**{q:d[co[q]].to_numpy()[o] for q in 'RTA'}};c[name]=colour(p/'processed'/'colour_R_unpolarized.json')
  j=json.loads((p/'metadata.json').read_text(encoding='utf-8'));met.append({'sample':name,'solid_fraction':j.get('input',{}).get('solid_fraction'),'cell_um_xyz':j.get('geometry',{}).get('cell_um_xyz'),'slab_thickness_um':j.get('geometry',{}).get('slab_thickness_um'),'material':j.get('solid_material',{}).get('source_file')})
  row={'sample':name};
  for q in 'RTA':row[f'{q}_mean_400_700']=avg(w,s[name][q]);i=int(np.nanargmax(s[name][q]));row[f'{q}_max']=s[name][q][i];row[f'{q}_max_nm']=w[i]
  rows.append(row)
 fig=plt.figure(figsize=(16,9),constrained_layout=True);gs=fig.add_gridspec(3,2,width_ratios=(2.25,1));axes=[fig.add_subplot(gs[i,0]) for i in range(3)];lab=fig.add_subplot(gs[:2,1]);bar=fig.add_subplot(gs[2,1])
 for ax,q,title in zip(axes,'RAT',('Reflectance','Absorptance','Transmittance')):
  for n in CASES:ax.plot(s[n]['w'],s[n][q],lw=2.6,c=COL[n],label=n)
  ax.set_ylabel(q);ax.set_ylim(-.03,1.03);ax.set_title(title);ax.grid(alpha=.22)
 axes[-1].set_xlabel('Wavelength (nm)');axes[0].legend(ncol=4,fontsize=9,loc='upper center')
 for n in CASES:
  x=c[n];face=np.clip([x['r'],x['g'],x['blue']],0,1);lab.scatter(x['a'],x['b'],s=210,c=[face],edgecolors='k');lab.annotate(n,(x['a'],x['b']),xytext=(5,5),textcoords='offset points',fontsize=9)
 lab.axhline(0,c='.5',lw=.8);lab.axvline(0,c='.5',lw=.8);lab.set(xlabel='$a^*$',ylabel='$b^*$',title='Calculated CIELAB colours');lab.grid(alpha=.22);lab.set_aspect('equal',adjustable='datalim')
 df=pd.DataFrame(rows).set_index('sample');x=np.arange(len(df));width=.24
 for i,q in enumerate('RAT'):bar.bar(x+(i-1)*width,df[f'{q}_mean_400_700'],width,label=q)
 bar.set_xticks(x,df.index,rotation=20,ha='right');bar.set_ylim(0,1);bar.set_ylabel('400–700 nm mean');bar.set_title('Visible-band spectral means');bar.legend(ncol=3);bar.grid(axis='y',alpha=.22)
 fig.suptitle('UD-SHU matches: fixed $\chi=0.35$, six periods, sample-specific scale/fill/material',fontsize=15);save(fig,'UD_SHU_four_beetle_dashboard');plt.close(fig)
 df.reset_index().to_csv(OUT/'four_beetle_spectral_summary.csv',index=False);pd.DataFrame([{'sample':n,**c[n]} for n in CASES]).to_csv(OUT/'four_beetle_colour_summary.csv',index=False);pd.DataFrame(met).to_csv(OUT/'four_beetle_metadata_summary.csv',index=False)
 print(f'Wrote outputs to {OUT}')
if __name__=='__main__':main()
