#!/usr/bin/env python3
"""Audited CIELAB a*b* comparison for tomography, inverse MRJ, and N=4000 SHU."""
from pathlib import Path
import argparse, json, os, shutil, sys, tempfile
from datetime import datetime, timezone
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT=Path(r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton")
OUT=ROOT/r"SternotominisVaribailis\SpectraPlots"
ORDER=("Blue","Green","Yellow","Orange")
TARGET_COLOR={"Blue":"#36808A","Green":"#9BD4B0","Yellow":"#E5B700","Orange":"#C47429"}
MARKER={"Tomography":"o","Inverse MRJ":"s","N=4000 SHU":"^"}
SPECTRA={
"Blue":{"Tomography":ROOT/r"FDTD_Reciprocal_NA\SVariabilis_gscale_126\TabulatedSolid_air_126scaled\DG_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6\processed\spectra.csv","Inverse MRJ":ROOT/r"MRJ_inverse_other_beetles_idx0000\DarkGreen\FDTD_results\MRJ_inverse_jammed_idx0000_DarkGreen_yp1_d25_t20\processed\spectra.csv","N=4000 SHU":ROOT/r"FDTD_Periodic_UnitCells\SHU_chi0.002_phi0.63_N4000_idx0000\FDTD_results\SHU4000_chi0002_phi063_Blue_yp1_d20_t20\processed\spectra.csv"},
"Green":{"Tomography":ROOT/r"FDTD_Reciprocal_NA\SVariabilis_gscale_126\TabulatedSolid_air_126scaled\T_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6\processed\spectra.csv","Inverse MRJ":ROOT/r"MRJ_inverse_other_beetles_idx0000\Turquoise\FDTD_results\MRJ_inverse_jammed_idx0000_Turquoise_yp1_d25_t20\processed\spectra.csv","N=4000 SHU":ROOT/r"FDTD_Periodic_UnitCells\SHU_chi0.002_phi0.63_N4000_idx0000\FDTD_results\SHU4000_chi0002_phi063_Green_yp1_d20_t20\processed\spectra.csv"},
"Yellow":{"Tomography":ROOT/r"FDTD_Reciprocal_NA\SVariabilis_gscale_126\TabulatedSolid_air_126scaled\Y_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6\processed\spectra.csv","Inverse MRJ":ROOT/r"MRJ_inverse_other_beetles_idx0000\Yellow\FDTD_results\MRJ_inverse_jammed_idx0000_Yellow_yp1_d25_t20\processed\spectra.csv","N=4000 SHU":ROOT/r"FDTD_Periodic_UnitCells\SHU_chi0.002_phi0.63_N4000_idx0000\FDTD_results\SHU4000_chi0002_phi063_Yellow_yp1_d20_t20\processed\spectra.csv"},
"Orange":{"Tomography":ROOT/r"FDTD_Reciprocal_NA\SVariabilis_gscale_126\TabulatedSolid_air_126scaled\DB_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6\processed\spectra.csv","Inverse MRJ":ROOT/r"MRJ_inverse_DB_jammed_idx0000\FDTD_results\MRJ_inverse_jammed_idx0000_DB_yp1_d25_t20\processed\spectra.csv","N=4000 SHU":ROOT/r"FDTD_Periodic_UnitCells\SHU_chi0.002_phi0.63_N4000_idx0000\FDTD_results\SHU4000_chi0002_phi063_Orange_yp1_d20_t20\processed\spectra.csv"}}

def find_colour_json(spectrum,family):
    folder=spectrum.parent
    preferred=("colour_r_na_unpolarized.json","colour_R_unpolarized.json") if family=="Tomography" else ("colour_R_unpolarized.json","colour_r_na_unpolarized.json")
    found=[folder/n for n in preferred if (folder/n).is_file()]
    if found:return found[0]
    candidates=sorted(folder.glob("colour*.json"))
    candidates=[p for p in candidates if "fp_corrected" not in p.name.lower()]
    return candidates[0] if len(candidates)==1 else None

def read_colour(path):
    raw=json.loads(path.read_text(encoding="utf-8-sig"));d=raw["colour_properties"];lab=d["CIELAB"];rgb=d["sRGB"]
    vals={"L":float(lab["L"]),"a":float(lab["a"]),"b":float(lab["b"]),"C":float(lab.get("C",np.hypot(lab["a"],lab["b"]))),"hue_deg":float(lab.get("hue_deg",np.degrees(np.arctan2(lab["b"],lab["a"]))%360)),"r":float(rgb["r"]),"g":float(rgb["g"]),"blue":float(rgb["b"]),"hex":d.get("Hex",{}).get("hex","")}
    if not all(np.isfinite(vals[k]) for k in ("L","a","b","r","g","blue")):raise ValueError(f"Non-finite colour value in {path}")
    return vals

def cielab_ab_background(a_min, a_max, b_min, b_max, lightness=60.0, resolution=600):
    resolution=int(np.clip(resolution,64,1600));aa=np.linspace(a_min,a_max,resolution);bb=np.linspace(b_min,b_max,resolution);A,B=np.meshgrid(aa,bb);L=np.full_like(A,float(np.clip(lightness,0,100)))
    fy=(L+16)/116;fx=fy+A/500;fz=fy-B/200;delta=6/29
    def finv(t):return np.where(t>delta,t**3,3*delta**2*(t-4/29))
    X=.95047*finv(fx);Y=finv(fy);Z=1.08883*finv(fz)
    linear=np.stack([3.2404542*X-1.5371385*Y-.4985314*Z,-.9692660*X+1.8760108*Y+.0415560*Z,.0556434*X-.2040259*Y+1.0572252*Z],axis=-1)
    rgb=np.where(linear<=.0031308,12.92*linear,1.055*np.maximum(linear,0)**(1/2.4)-.055)
    return np.clip(rgb,0,1)

def add_cielab_background(ax,lightness,opacity=.55,resolution=600):
    opacity=float(np.clip(opacity,0,1))
    if opacity<=0:return
    x0,x1=ax.get_xlim();y0,y1=ax.get_ylim();img=cielab_ab_background(x0,x1,y0,y1,lightness,resolution)
    ax.imshow(img,extent=(x0,x1,y0,y1),origin="lower",interpolation="bilinear",alpha=opacity,aspect="auto",zorder=-20)

def copy_to_unicode_directory(source, target):
    """Copy using an ASCII destination basename while cwd is the Unicode folder.

    This avoids Errno 22 from some Windows/Python builds when an absolute path
    containing accented characters is passed to open() or shutil.copyfile().
    """
    source, target = Path(source), Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    previous = Path.cwd()
    try:
        os.chdir(target.parent)
        shutil.copyfile(str(source), target.name)
    finally:
        os.chdir(previous)
    if not target.exists() or target.stat().st_size == 0:
        raise OSError(f"Output was not written correctly: {target}")


def save(fig,target,dpi=None):
    target=Path(target)
    with tempfile.TemporaryDirectory(prefix="cielab_") as td:
        tmp=Path(td)/("figure"+target.suffix)
        fig.savefig(tmp,format=target.suffix[1:],dpi=dpi,transparent=True,bbox_inches="tight")
        copy_to_unicode_directory(tmp,target)

def write_csv_unicode_safe(frame, target):
    target=Path(target)
    with tempfile.TemporaryDirectory(prefix="cielab_csv_") as td:
        tmp=Path(td)/"data.csv";frame.to_csv(tmp,index=False);copy_to_unicode_directory(tmp,target)

def write_json_unicode_safe(data, target):
    target=Path(target)
    with tempfile.TemporaryDirectory(prefix="cielab_json_") as td:
        tmp=Path(td)/"metadata.json";tmp.write_text(json.dumps(data,indent=2),encoding="utf-8");copy_to_unicode_directory(tmp,target)

def main():
    p=argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--output-dir",type=Path,default=OUT);p.add_argument("--strict-missing",action="store_true");p.add_argument("--font-size",type=float,default=18);p.add_argument("--marker-size",type=float,default=300);p.add_argument("--dpi",type=int,default=400);p.add_argument("--x-min",type=float);p.add_argument("--x-max",type=float);p.add_argument("--y-min",type=float);p.add_argument("--y-max",type=float);p.add_argument("--no-labels",action="store_true");p.add_argument("--no-colour-background",action="store_true");p.add_argument("--background-opacity",type=float,default=0.55);p.add_argument("--background-lightness",type=float,default=None);p.add_argument("--background-resolution",type=int,default=600);p.add_argument("--marker-opacity",type=float,default=0.18);a=p.parse_args()
    plt.rcParams.update({"font.size":a.font_size,"axes.labelsize":a.font_size+1,"axes.titlesize":a.font_size+2,"legend.fontsize":a.font_size-2,"axes.linewidth":1.4})
    rows=[];audit=[]
    for target in ORDER:
        for family,spectrum in SPECTRA[target].items():
            item={"target":target,"family":family,"spectra_path":str(spectrum),"spectra_exists":spectrum.is_file()}
            colour_path=find_colour_json(spectrum,family) if spectrum.parent.is_dir() else None
            item["colour_json_path"]=None if colour_path is None else str(colour_path);item["status"]="missing"
            if not spectrum.is_file():item["reason"]="spectra.csv missing"
            elif colour_path is None:item["reason"]="no unique adjacent colour JSON found"
            else:
                values=read_colour(colour_path);row={"target":target,"family":family,"spectra_path":str(spectrum.resolve()),"colour_json_path":str(colour_path.resolve()),**values};rows.append(row);item.update({"status":"loaded","a":values["a"],"b":values["b"],"L":values["L"],"hex":values["hex"]})
            audit.append(item)
    missing=[x for x in audit if x["status"]!="loaded"]
    if a.strict_missing and missing:raise FileNotFoundError("Missing inputs:\n"+"\n".join(f"{x['target']} {x['family']}: {x.get('reason')}" for x in missing))
    if not rows:raise RuntimeError("No valid colour points found")
    fig,ax=plt.subplots(figsize=(13,10),constrained_layout=True)
    offsets={"Tomography":(10,10),"Inverse MRJ":(10,-20),"N=4000 SHU":(-10,10)}
    for row in rows:
        face=np.clip([row["r"],row["g"],row["blue"],np.clip(a.marker_opacity,0,1)],0,1)
        ax.scatter(row["a"],row["b"],s=a.marker_size,marker=MARKER[row["family"]],facecolor=[face],edgecolor=TARGET_COLOR[row["target"]],linewidth=2.8,zorder=3)
        if not a.no_labels:
            dx,dy=offsets[row["family"]];ax.annotate(f"{row['target']} ({row['family']})",(row["a"],row["b"]),xytext=(dx,dy),textcoords="offset points",ha="right" if dx<0 else "left",fontsize=a.font_size-5)
    ax.axhline(0,color="0.4",lw=1.3);ax.axvline(0,color="0.4",lw=1.3);ax.grid(alpha=.24)
    ax.set_xlabel(r"CIELAB $a^*$");ax.set_ylabel(r"CIELAB $b^*$");ax.set_title("Calculated colours from adjacent spectrum colour analyses");ax.set_aspect("equal",adjustable="box")
    if a.x_min is not None or a.x_max is not None:ax.set_xlim(a.x_min,a.x_max)
    if a.y_min is not None or a.y_max is not None:ax.set_ylim(a.y_min,a.y_max)
    background_L=float(np.median([row["L"] for row in rows])) if a.background_lightness is None else float(a.background_lightness)
    if not a.no_colour_background:add_cielab_background(ax,background_L,a.background_opacity,a.background_resolution)
    handles=[Line2D([0],[0],marker=MARKER[f],ls="none",markerfacecolor="0.8",markeredgecolor="black",markeredgewidth=1.8,markersize=13,label=f) for f in MARKER]
    ax.legend(handles=handles,loc="center left",bbox_to_anchor=(1.02,.5),frameon=False,title="Model family")
    out=a.output_dir.resolve();out.mkdir(parents=True,exist_ok=True);stem="tomography_mrj_shu_CIELAB_ab_audited"
    for ext in ("png","pdf","svg"):save(fig,out/f"{stem}.{ext}",a.dpi if ext=="png" else None)
    plt.close(fig);write_csv_unicode_safe(pd.DataFrame(rows),out/f"{stem}_points.csv");write_csv_unicode_safe(pd.DataFrame(audit),out/f"{stem}_path_audit.csv")
    meta={"created_utc":datetime.now(timezone.utc).isoformat(),"python":sys.executable,"loaded_points":len(rows),"expected_points":12,"missing":missing,"rule":"Colour JSON is resolved adjacent to each declared spectra.csv; tomography prefers colour_r_na_unpolarized.json, MRJ/SHU prefer colour_R_unpolarized.json.","marker_mapping":MARKER,"marker_fill":"sRGB stored in selected JSON with configurable transparency","marker_edge":"target colour","marker_opacity":float(a.marker_opacity),"cielab_background":{"enabled":not a.no_colour_background,"opacity":float(a.background_opacity),"lightness_Lstar":background_L,"resolution":int(a.background_resolution),"whitepoint":"D65","display_space":"sRGB","out_of_gamut_handling":"channel clipping"}}
    write_json_unicode_safe(meta,out/f"{stem}_metadata.json")
    print(f"Loaded {len(rows)}/12 points. Path audit: {out/f'{stem}_path_audit.csv'}")
if __name__=="__main__":main()
