#!/usr/bin/env python3
"""CIELAB and Rösch-MacAdam analysis for measured, tomography-FDTD, and SHU4000 phase spectra.

Outputs an interactive Plotly colour-solid HTML, two static CIELAB a*b* plots,
all derived colour coordinates, spectrum provenance, and a JSON manifest.
No FDTD data are modified.
"""
from pathlib import Path
import argparse, hashlib, json, sys, traceback
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import colour

SAMPLES=['DarkGreen','Turquoise','Yellow','DB']
DISPLAY={'DB':'Orange','DarkGreen':'Blue','Turquoise':'Green','Yellow':'Yellow'}
BASE_COLORS={'DB':'#C47429','DarkGreen':'#36808A','Turquoise':'#2E9F66','Yellow':'#D8A800'}
TOMO_DIR={'DB':'DB_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6','DarkGreen':'DG_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6','Turquoise':'T_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6','Yellow':'Y_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6'}
MEASURED_REL={'DB':r'SternotominisVaribailis\ViolaB_Measurements\Lightmicroscope\processed_spectra\average_csv\orange_100x_average_std.csv','DarkGreen':r'SternotominisVaribailis\ViolaB_Measurements\Lightmicroscope\processed_spectra\average_csv\darkgreen_100x_average_std.csv','Turquoise':r'SternotominisVaribailis\ViolaB_Measurements\Lightmicroscope\processed_spectra\average_csv\turquoise_100x_average_std.csv','Yellow':r'SternotominisVaribailis\ViolaB_Measurements\Lightmicroscope\processed_spectra\average_csv\yellow_100x_average_std.csv'}

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def choose_col(cols,candidates,contains=()):
 low={str(c).lower():c for c in cols}
 for c in candidates:
  if c.lower() in low:return low[c.lower()]
 for c in cols:
  s=str(c).lower()
  if contains and all(x in s for x in contains):return c
 return None

def read_spectrum(path,kind):
 d=pd.read_csv(path)
 w=choose_col(d.columns,['wavelength_nm','wavelength','lambda_nm','lambda'],('wave',))
 if kind=='tomography':r=choose_col(d.columns,['r_na_unpolarized','R_unpolarized','reflectance'],('unpolar',))
 elif kind=='shu':r=choose_col(d.columns,['R_unpolarized','r_na_unpolarized','reflectance'],('unpolar',))
 else:r=choose_col(d.columns,['mean_reflectance','average','mean','reflectance','R','intensity'],('reflectance',))
 if w is None or r is None:raise ValueError(f'{path}: cannot identify wavelength/reflectance columns. Columns={list(d.columns)}')
 q=d[[w,r]].apply(pd.to_numeric,errors='coerce').dropna().sort_values(w).drop_duplicates(w);q.columns=['wavelength_nm','R']
 if q.R.max()>2.0:q.R/=100.0
 q.R=np.clip(q.R,0,None)
 if len(q)<10:raise ValueError(f'{path}: only {len(q)} valid rows')
 return q,str(w),str(r)

def spectrum_to_colour(d):
 shape=colour.SpectralShape(360,780,1)
 x=np.arange(360.,781.,1.);interp=PchipInterpolator(d.wavelength_nm,d.R,extrapolate=False);y=interp(x)
 # Constant edge extension only outside measured range; record count in metadata.
 y=np.where(np.isnan(y)&(x<d.wavelength_nm.min()),d.R.iloc[0],y);y=np.where(np.isnan(y)&(x>d.wavelength_nm.max()),d.R.iloc[-1],y);y=np.clip(y,0,1.5)
 sd=colour.SpectralDistribution(dict(zip(x,y)),name='reflectance').align(shape)
 cmfs=colour.MSDS_CMFS['CIE 1931 2 Degree Standard Observer'].copy().align(shape);ill=colour.SDS_ILLUMINANTS['D65'].copy().align(shape)
 white=colour.SpectralDistribution(dict(zip(x,np.ones_like(x))),name='white').align(shape)
 colour.set_domain_range_scale('1');XYZ=colour.sd_to_XYZ(sd,cmfs=cmfs,illuminant=ill);XYZw=colour.sd_to_XYZ(white,cmfs=cmfs,illuminant=ill);XYZ_rel=XYZ/XYZw[1]
 D65=colour.CCS_ILLUMINANTS['CIE 1931 2 Degree Standard Observer']['D65']
 with colour.domain_range_scale('reference'):Lab=colour.XYZ_to_Lab(XYZ_rel,illuminant=D65)
 rgb=np.clip(colour.XYZ_to_sRGB(XYZ_rel,illuminant=D65),0,1);return XYZ_rel,np.asarray(Lab,float),rgb,x,y

def build_solid():
 colour.set_domain_range_scale('1');shape=colour.volume.spectrum.SPECTRAL_SHAPE_OUTER_SURFACE_XYZ;cmfs=colour.MSDS_CMFS['CIE 1931 2 Degree Standard Observer'].copy().align(shape);ill=colour.SDS_ILLUMINANTS['D65'].copy().align(shape)
 try:XYZ=colour.volume.solid_RoschMacAdam(cmfs=cmfs,illuminant=ill,point_order='Pulse Wave Width',filter_jagged_points=False,bins=cmfs.shape.wavelengths.size)
 except TypeError:XYZ=colour.volume.solid_RoschMacAdam(cmfs=cmfs,illuminant=ill,point_order='Pulse Wave Width',filter_jagged_points=False)
 white=colour.SpectralDistribution(dict(zip(ill.wavelengths,np.ones_like(ill.values))));Yw=colour.sd_to_XYZ(white,cmfs=cmfs,illuminant=ill)[1];XYZr=(XYZ*100.0)/Yw;D65=colour.CCS_ILLUMINANTS['CIE 1931 2 Degree Standard Observer']['D65']
 with colour.domain_range_scale('reference'):Lab=colour.XYZ_to_Lab(XYZr,illuminant=D65)
 rgb=np.clip(colour.XYZ_to_sRGB(XYZr,illuminant=D65),0,1);return XYZr,np.asarray(Lab,float),rgb

def hexrgb(rgb):return '#%02X%02X%02X'%tuple((np.clip(rgb,0,1)*255+.5).astype(int))

def main():
 p=argparse.ArgumentParser();p.add_argument('--project-root',type=Path,required=True);p.add_argument('--fdtd-root',type=Path,required=True);p.add_argument('--orange-root',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--include-plotlyjs',choices=['embed','cdn'],default='embed');a=p.parse_args()
 root=a.project_root.resolve();fdtd=a.fdtd_root.resolve();orange_fdtd=a.orange_root.resolve()
 if a.output_dir.exists():raise FileExistsError(a.output_dir)
 a.output_dir.mkdir(parents=True)
 rows=[];provenance=[]
 for sample in SAMPLES:
  display=DISPLAY[sample]
  paths=[('Measured',root/MEASURED_REL[sample],'measured'),('Tomography FDTD',root/'FDTD_Reciprocal_NA/SVariabilis_gscale_126/TabulatedSolid_air_126scaled'/TOMO_DIR[sample]/'processed/spectra.csv','tomography'),('SHU sphere-air',(orange_fdtd if display == 'Orange' else fdtd)/f'{display}_cfg0000_sphere_air_yp1_d20_t20/processed/spectra.csv','shu'),('SHU sphere-material',(orange_fdtd if display == 'Orange' else fdtd)/f'{display}_cfg0000_sphere_material_yp1_d20_t20/processed/spectra.csv','shu')]
  for source,path,kind in paths:
   if not path.is_file():raise FileNotFoundError(path)
   d,wcol,rcol=read_spectrum(path,kind);XYZ,Lab,rgb,x,y=spectrum_to_colour(d);L,aa,bb=Lab;C=float(np.hypot(aa,bb));h=float(np.degrees(np.arctan2(bb,aa))%360)
   rows.append({'sample':sample,'display_colour':display,'source':source,'L_star':L,'a_star':aa,'b_star':bb,'C_star_ab':C,'h_ab_deg':h,'X_rel':XYZ[0],'Y_rel':XYZ[1],'Z_rel':XYZ[2],'sRGB_hex':hexrgb(rgb),'path':str(path.resolve()),'sha256':sha(path),'wavelength_column':wcol,'reflectance_column':rcol,'input_wavelength_min_nm':d.wavelength_nm.min(),'input_wavelength_max_nm':d.wavelength_nm.max()})
 result=pd.DataFrame(rows);result.to_csv(a.output_dir/'CIELAB_coordinates_all_spectra.csv',index=False)
 XYZs,Labs,rgbs=build_solid()
 solid_hex=[hexrgb(r) for r in rgbs]
 fig=go.Figure()
 fig.add_trace(go.Scatter3d(
  x=Labs[:,1],y=Labs[:,2],z=Labs[:,0],
  mode='markers',
  marker=dict(size=2.5,color=solid_hex,opacity=0.48),
  name='Rösch-MacAdam solid surface (sRGB-coloured points)',
  customdata=np.column_stack([Labs[:,0],Labs[:,1],Labs[:,2]]),
  hovertemplate='Rösch-MacAdam surface<br>L*: %{customdata[0]:.2f}<br>a*: %{customdata[1]:.2f}<br>b*: %{customdata[2]:.2f}<extra></extra>'
 ))
 symbols={'Measured':'circle','Tomography FDTD':'diamond','SHU sphere-air':'square','SHU sphere-material':'x'}
 for source in symbols:
  z=result[result.source==source]
  fig.add_trace(go.Scatter3d(
   x=z.a_star,y=z.b_star,z=z.L_star,mode='markers',
   marker=dict(size=8,symbol=symbols[source],color=z.sRGB_hex,line=dict(color='black',width=1.5)),
   name=source,
   text=z.display_colour,
   customdata=np.column_stack([z.C_star_ab,z.h_ab_deg]),
   hovertemplate='%{text} — %{fullData.name}<br>L*: %{z:.2f}<br>a*: %{x:.2f}<br>b*: %{y:.2f}<br>C*: %{customdata[0]:.2f}<br>h: %{customdata[1]:.1f}°<extra></extra>'
  ))
 fig.update_layout(title='Measured, tomography-FDTD, and SHU4000 colours in the Rösch-MacAdam solid',template='plotly_white',scene=dict(xaxis_title='a*',yaxis_title='b*',zaxis_title='L*',aspectmode='data'),margin=dict(l=0,r=0,t=55,b=0))
 fig.write_html(a.output_dir/'Rosch_MacAdam_colour_solid_with_spectra.html',include_plotlyjs=True if a.include_plotlyjs=='embed' else 'cdn')
 try:fig.write_image(a.output_dir/'Rosch_MacAdam_colour_solid_with_spectra.png',width=1500,height=1100,scale=2)
 except Exception as e:(a.output_dir/'PLOTLY_STATIC_EXPORT_WARNING.txt').write_text(str(e),encoding='utf-8')
 # Plane background from solid points collapsed by chroma/hue; use all solid Lab as authentic D65 colours.
 outer=pd.DataFrame({'L':Labs[:,0],'a':Labs[:,1],'b':Labs[:,2],'C':np.hypot(Labs[:,1],Labs[:,2]),'rgb':[hexrgb(r) for r in rgbs]})
 def plane(include_outer,name,margin):
  maxc=max(float(np.max(np.abs(result[['a_star','b_star']].to_numpy())))+margin,35);maxc=max(maxc,145 if include_outer else maxc);lim=float(np.ceil(maxc/10)*10)
  fig2,ax=plt.subplots(figsize=(12,12),constrained_layout=True)
  # authentic hue gradient: highest-chroma outer point in angular sectors, plus translucent scatter cloud.
  if include_outer:ax.scatter(outer.a,outer.b,c=outer.rgb,s=8,alpha=.20,linewidths=0,label='Rösch-MacAdam surface points')
  else:
   vis=outer[(outer.a.abs()<=lim)&(outer.b.abs()<=lim)];ax.scatter(vis.a,vis.b,c=vis.rgb,s=10,alpha=.13,linewidths=0)
  for rad in np.arange(20,lim+1,20):ax.add_patch(plt.Circle((0,0),rad,fill=False,color='0.45',lw=.8,alpha=.35));ax.text(rad/np.sqrt(2),rad/np.sqrt(2),f'C*={rad:g}',fontsize=8,color='.35')
  markers={'Measured':'o','Tomography FDTD':'D','SHU sphere-air':'s','SHU sphere-material':'X'}
  for source,m in markers.items():
   z=result[result.source==source];ax.scatter(z.a_star,z.b_star,c=z.sRGB_hex,s=120,marker=m,edgecolors='black',linewidths=1.3,label=source,zorder=5)
   for r in z.itertuples():ax.annotate(f'{r.display_colour} {source}\nL*={r.L_star:.1f}',(r.a_star,r.b_star),xytext=(6,6),textcoords='offset points',fontsize=8,zorder=6)
  ax.axhline(0,color='k',lw=.8,alpha=.45);ax.axvline(0,color='k',lw=.8,alpha=.45);ax.set(xlim=(-lim,lim),ylim=(-lim,lim),aspect='equal',xlabel='a*',ylabel='b*',title='CIELAB a*b* plane, D65');ax.grid(alpha=.12);ax.legend(loc='upper left',fontsize=9)
  fig2.savefig(a.output_dir/f'{name}.png',dpi=350);fig2.savefig(a.output_dir/f'{name}.pdf');plt.close(fig2)
 plane(True,'CIELAB_ab_plane_with_Rosch_MacAdam_outer_colours',10);plane(False,'CIELAB_ab_plane_spectra_narrow',12)
 manifest={'created_utc':datetime.now(timezone.utc).isoformat(),'observer':'CIE 1931 2 Degree Standard Observer','illuminant':'D65','Lab_reference_white':'D65 perfect diffuser','spectral_resampling':'PCHIP to 360-780 nm at 1 nm; constant edge extension only outside source range','spectrum_count':len(result),'source_counts':result.source.value_counts().to_dict(),'project_root':str(root),'fdtd_root':str(fdtd),'outputs':['CIELAB_coordinates_all_spectra.csv','Rosch_MacAdam_colour_solid_with_spectra.html','CIELAB_ab_plane_with_Rosch_MacAdam_outer_colours.png/.pdf','CIELAB_ab_plane_spectra_narrow.png/.pdf'],'inputs':result[['sample','source','path','sha256','wavelength_column','reflectance_column']].to_dict('records')}
 (a.output_dir/'analysis_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');print(json.dumps({'status':'success','output':str(a.output_dir),'points':len(result)},indent=2))
if __name__=='__main__':
 try:main()
 except Exception:traceback.print_exc();sys.exit(1)
