#!/usr/bin/env python3
from pathlib import Path
import argparse, warnings
import hdf5plugin
import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.interpolate import interp1d
from scipy.signal import find_peaks, savgol_filter

BASE = Path(r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton")
SAXS_DIR = BASE / r"SternotominisVaribailis\ViolaB_Measurements\SAXS"
COLORS={"DB":"#C47429","DarkGreen":"#36808A","Turquoise":"#9BD4B0","Yellow":"#E5B700"}
DISPLAY_NAMES={"DB":"Orange","DarkGreen":"Blue","Turquoise":"Green","Yellow":"Yellow"}
PLOT_ORDER = ["DarkGreen", "Turquoise", "Yellow", "DB"]
IDS = {
    "DB": ("00400", "norm_cavehv", "00021"),
    "DarkGreen": ("00394", "norm_cavehv", "00010"),
    "Turquoise": ("00404", "norm_cavehv", "00009"),
    "Yellow": ("00406", "norm_cavehv", "00001"),
}
NEFF_REL={
"DB":r"FDTD_Reciprocal_NA\SVariabilis_gscale_126\TabulatedSolid_air_126scaled\DB_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6\processed\fabry_perot_analysis\spectra_FP_corrected.csv",
"DarkGreen":r"FDTD_Reciprocal_NA\SVariabilis_gscale_126\TabulatedSolid_air_126scaled\DG_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6\processed\fabry_perot_analysis\spectra_FP_corrected.csv",
"Turquoise":r"FDTD_Reciprocal_NA\SVariabilis_gscale_126\TabulatedSolid_air_126scaled\T_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6\processed\fabry_perot_analysis\spectra_FP_corrected.csv",
"Yellow":r"FDTD_Reciprocal_NA\SVariabilis_gscale_126\TabulatedSolid_air_126scaled\Y_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6\processed\fabry_perot_analysis\spectra_FP_corrected.csv"}
MEASURED={"DB":BASE/r"SternotominisVaribailis\ViolaB_Measurements\Lightmicroscope\processed_spectra\average_csv\orange_100x_average_std.csv",
          "DarkGreen":BASE/r"SternotominisVaribailis\ViolaB_Measurements\Lightmicroscope\processed_spectra\average_csv\darkgreen_100x_average_std.csv",
          "Turquoise":BASE/r"SternotominisVaribailis\ViolaB_Measurements\Lightmicroscope\processed_spectra\average_csv\turquoise_100x_average_std.csv",
          "Yellow":BASE/r"SternotominisVaribailis\ViolaB_Measurements\Lightmicroscope\processed_spectra\average_csv\yellow_100x_average_std.csv"}
SIMULATED={
    "DB":BASE/r"FDTD_Reciprocal_NA\SVariabilis_gscale_126\TabulatedSolid_air_126scaled\DB_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6\processed\spectra.csv",
    "DarkGreen":BASE/r"FDTD_Reciprocal_NA\SVariabilis_gscale_126\TabulatedSolid_air_126scaled\DG_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6\processed\spectra.csv",
    "Turquoise":BASE/r"FDTD_Reciprocal_NA\SVariabilis_gscale_126\TabulatedSolid_air_126scaled\T_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6\processed\spectra.csv",
    "Yellow":BASE/r"FDTD_Reciprocal_NA\SVariabilis_gscale_126\TabulatedSolid_air_126scaled\Y_air_gscale126_snk_fn1_e1_R0.9_T0.8_g1.26_d20_t6\processed\spectra.csv",
}
SPECTRAL_DENSITY={
    sample:BASE/rf"SternotominisVaribailis\SpectralDensity_Results\Voxel126A\{sample}\spectral_density_radial.csv"
    for sample in IDS
}

# Select exactly which entities and samples are plotted.
ENTITY_SAMPLES={
    "saxs": set(PLOT_ORDER),
    "measured": set(PLOT_ORDER),
    "simulated": set(PLOT_ORDER),
    "spectral_density": set(PLOT_ORDER),
}
PLOT_SEPARATE_RADIAL=True       # 2x2 sample-specific radial figure
PLOT_COMBINED_RADIAL=True       # all selected samples/entities in one axes
COMBINED_FIG_SIZE_CM=(17.0, 10.0)
# Entity line styles; sample identity is always encoded by color.
ENTITY_LINESTYLES={"saxs":"-","measured":"--","simulated":"-.","spectral_density":":"}
ENTITY_LINEWIDTHS={"saxs":2,"measured":2,"simulated":2,"spectral_density":2}
SIMULATED_WAVELENGTH_COLUMN="wavelength_nm"
SIMULATED_VALUE_COLUMN="r_na_unpolarized"
SPECTRAL_DENSITY_Q_COLUMN="k_rad_per_um"
SPECTRAL_DENSITY_VALUE_COLUMN="spectral_density_um3"
# k_rad_per_um is numerically 0.001 nm^-1, because 1 um^-1 = 0.001 nm^-1.
SPECTRAL_DENSITY_Q_SCALE=1e-3
# The simulated r_na_unpolarized already includes NA integration. Do not remap it
# over illumination angles again unless there is a specific physical reason.
SIMULATED_APPLY_NA_REMAP=False

# ----- Publication and 2D-pattern settings -----
H5_FRAME_SELECTION="mean"       # mean, median, sum, middle, or integer 0..20
DETECTOR_X_SLICE=(500, 1300)     # Python slice: 500 <= x < 1300
DETECTOR_Y_SLICE=(600, 1400)     # Python slice: 600 <= y < 1400
CMAP_MODE="sample"               # "magma" or "sample"
# High-intensity endpoints. Yellow ends in red-orange instead of white, so the
# highest intensities remain distinguishable from the yellow midrange.
SAMPLE_CMAP_HIGH={"DB":"#FFF3E6","DarkGreen":"#E8FAFF",
                  "Turquoise":"#F0FFF5","Yellow":"#FDF9C3"}
COLOR_LIMIT_MODE="shared"       # "shared" or "individual"
COLOR_PERCENTILES=(1.0, 99.8)    # limits applied to log10 intensity
MANUAL_SHARED_CLIM=None          # e.g. (-2.0, 1.0); overrides percentiles
MANUAL_INDIVIDUAL_CLIM={sample:None for sample in IDS}  # e.g. "DB": (-2, 1)
SHOW_EACH_COLORBAR=False         # shared mode always has one shared colorbar
PATTERN_FIG_SIZE_CM=(18.0, 5.5) # width, height
RADIAL_FIG_SIZE_CM=(17.0, 14.0)
SAVE_DPI=600
FONT_SIZE=8.0

# Optional calibration overrides. Leave None to read HDF5 metadata.
# Values: center pixels, pixel sizes in metres, distance in metres, wavelength in metres.
CALIBRATION_OVERRIDES={sample:None for sample in IDS}
# Example:
# CALIBRATION_OVERRIDES["DB"]={"center_x":950.0,"center_y":1000.0,
#     "pixel_x_m":75e-6,"pixel_y_m":75e-6,"distance_m":2.5,"wavelength_m":1e-10}

NORMALIZE_WITHIN_PLOT_RANGE = True
# Independent from plot limits: every curve is normalized to its maximum in this interval.
NORMALIZATION_Q_MIN = 0.015
NORMALIZATION_Q_MAX = 0.042
# FWHM is evaluated around the normalized peak within this interval.
FWHM_Q_MIN = NORMALIZATION_Q_MIN
FWHM_Q_MAX = NORMALIZATION_Q_MAX
FWHM_SMOOTH = False
FWHM_SAVGOL_WINDOW = 11
FWHM_SAVGOL_POLYORDER = 2
FWHM_OUTPUT_BASENAME = "curve_peak_fwhm"
# Shorter physical colorbar while retaining the same numerical color scale.
COLORBAR_SHRINK = 0.78
COMBINED_X_MIN = 0.010
COMBINED_X_MAX = 0.042

COMBINED_SHOW_STD = False

COMBINED_Y_MAX_WITH_STD = 1.35
COMBINED_Y_MAX_WITHOUT_STD = 1.04

SAXS_Q_MIN=0.010
SAXS_Q_MAX=0.050
RADIAL_Y_MAX=1.35
DAT_Q_SCALE=1.0
Q_UNIT=r"nm$^{-1}$"
ILLUMINATION_NA=0.9
ANGLE_STEP_DEG=1.0
OUTPUT=Path(__file__).resolve().parent/"saxs_reflectance_output"

def paths(sample):
    num,kind,az=IDS[sample]
    h5=SAXS_DIR/f"Beetle_eiger2_{num}_{kind}.h5"
    dat=SAXS_DIR/f"Beetle_eiger2_{num}_norm_cavehv_azim_{az}_c.dat"
    return h5,dat,BASE/NEFF_REL[sample]

def numeric_table(path):
    rows=[]
    for line in Path(path).read_text(encoding="utf-8",errors="ignore").splitlines():
        vals=[]
        for token in line.replace(","," ").replace(";"," ").split():
            try: vals.append(float(token))
            except ValueError: pass
        if len(vals)>=2: rows.append(vals)
    if not rows: raise ValueError(f"No numeric columns in {path}")
    n=min(map(len,rows)); return np.asarray([r[:n] for r in rows])

def datasets(h):
    out={}
    h.visititems(lambda n,o: out.__setitem__("/"+n,o) if isinstance(o,h5py.Dataset) else None)
    return out

def h5_inventory(path):
    with h5py.File(path,"r") as h:
        for n,d in datasets(h).items(): print(f"{n}: shape={d.shape}, dtype={d.dtype}")

def reduce_stack(ds):
    if ds.ndim==2: return np.asarray(ds,float)
    if ds.ndim!=3: raise ValueError(f"Unsupported detector dataset shape {ds.shape}")
    sel=H5_FRAME_SELECTION
    if isinstance(sel,int): return np.asarray(ds[sel],float)
    if sel=="middle": return np.asarray(ds[ds.shape[0]//2],float)
    if sel=="median": return np.nanmedian(np.asarray(ds,float),axis=0)
    if sel not in ("mean","sum"): raise ValueError("Invalid H5_FRAME_SELECTION")
    total=np.zeros(ds.shape[1:],float); count=np.zeros(ds.shape[1:],np.uint16)
    for i in range(ds.shape[0]):
        frame=np.asarray(ds[i],float); ok=np.isfinite(frame)
        total[ok]+=frame[ok]; count[ok]+=1
    if sel=="sum": return total
    return np.divide(total,count,out=np.full_like(total,np.nan),where=count>0)

def _number(value):
    """Extract the first finite float from numeric/byte/string HDF5 metadata."""
    a=np.asarray(value)
    if a.size==0: return None
    value=a.ravel()[0]
    if isinstance(value,bytes): value=value.decode(errors="ignore")
    try: return float(value)
    except (TypeError,ValueError):
        import re
        m=re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?",str(value))
        return float(m.group()) if m else None


def _find_meta(ds, endings):
    endings=tuple(e.lower() for e in endings)
    for name,data in ds.items():
        if name.lower().endswith(endings) and data.size:
            try:
                value=_number(data[()])
                if value is not None and np.isfinite(value): return value,name
            except Exception: pass
    return None,None


def _pixel_to_m(v):
    if v is None:return None
    if v>1:return v*1e-6       # micrometres
    if v>1e-3:return v*1e-3    # millimetres
    return v                   # metres


def _distance_to_m(v):
    if v is None:return None
    return v*1e-3 if v>20 else v


def _wavelength_to_m(v):
    if v is None:return None
    return v*1e-10 if v>1e-6 else v  # Angstrom or metre


def _read_calibration(ds,sample):
    override=CALIBRATION_OVERRIDES.get(sample)
    if override is not None:return override
    cx,_=_find_meta(ds,("/center_1","/center1"))
    cy,_=_find_meta(ds,("/center_2","/center2"))
    px,_=_find_meta(ds,("/psize_1","/pixel_size/xsize"))
    py,_=_find_meta(ds,("/psize_2","/pixel_size/ysize"))
    distance,_=_find_meta(ds,("/sampledistance","/sample_distance"))
    wavelength,_=_find_meta(ds,("/wavelength",))
    cal={"center_x":cx,"center_y":cy,"pixel_x_m":_pixel_to_m(px),
         "pixel_y_m":_pixel_to_m(py),"distance_m":_distance_to_m(distance),
         "wavelength_m":_wavelength_to_m(wavelength)}
    missing=[k for k,v in cal.items() if v is None]
    if missing:
        raise ValueError(f"Missing HDF5 calibration for {sample}: {missing}. "
                         "Fill CALIBRATION_OVERRIDES for this sample.")
    return cal


def _signed_q(offset_px,pixel_m,distance_m,wavelength_m):
    alpha=np.arctan(offset_px*pixel_m/distance_m)
    return np.sign(alpha)*4*np.pi/(wavelength_m*1e9)*np.sin(np.abs(alpha)/2)


def load_h5(path,sample):
    with h5py.File(path,"r") as h:
        ds=datasets(h)
        preferred=["/entry_0000/PyFAI/result_norm/data","/entry_0000/saxsutilities/data/array"]
        name=next((n for n in preferred if n in ds),None)
        if name is None:
            candidates=[(n,d) for n,d in ds.items() if d.ndim in (2,3)
                        and np.issubdtype(d.dtype,np.number) and "error" not in n.lower()
                        and min(d.shape[-2:])>=64]
            if not candidates: raise ValueError(f"No detector image stack in {path}")
            name=max(candidates,key=lambda item:np.prod(item[1].shape[-2:]))[0]
        image=reduce_stack(ds[name])
        cal=_read_calibration(ds,sample)
    x0,x1=DETECTOR_X_SLICE; y0,y1=DETECTOR_Y_SLICE
    crop=image[y0:y1,x0:x1]
    if crop.shape!=(y1-y0,x1-x0):
        raise ValueError(f"Requested crop {(x0,x1,y0,y1)} exceeds image shape {image.shape}")
    qx0=_signed_q(x0-cal["center_x"],cal["pixel_x_m"],cal["distance_m"],cal["wavelength_m"])
    qx1=_signed_q(x1-cal["center_x"],cal["pixel_x_m"],cal["distance_m"],cal["wavelength_m"])
    qy0=_signed_q(y0-cal["center_y"],cal["pixel_y_m"],cal["distance_m"],cal["wavelength_m"])
    qy1=_signed_q(y1-cal["center_y"],cal["pixel_y_m"],cal["distance_m"],cal["wavelength_m"])
    print(f"{path.name}: {name}, selection={H5_FRAME_SELECTION!r}, crop={crop.shape}, "
          f"center=({cal['center_x']:.2f},{cal['center_y']:.2f}), "
          f"qx=[{qx0:.4g},{qx1:.4g}], qy=[{qy0:.4g},{qy1:.4g}] nm^-1")
    return crop,(qx0,qx1,qy0,qy1)

def clean(x,y,e=None):
    x=np.asarray(x,float); y=np.asarray(y,float); ok=np.isfinite(x)&np.isfinite(y)
    x,y=x[ok],y[ok]; e=None if e is None else np.asarray(e,float)[ok]
    k=np.argsort(x); return x[k],y[k],None if e is None else e[k]

def norm(y):
    y=np.asarray(y,float); m=np.nanmax(y); return y/m if np.isfinite(m) and m!=0 else y

def peak(q, y, q_min=SAXS_Q_MIN, q_max=SAXS_Q_MAX):
    q, y, _ = clean(q, y)

    search = (
        np.isfinite(q)
        & np.isfinite(y)
        & (q >= q_min)
        & (q <= q_max)
    )

    if np.count_nonzero(search) < 5:
        raise ValueError(
            f"Not enough SAXS points between q={q_min} and q={q_max} nm^-1."
        )

    q_search = q[search]
    y_search = y[search]

    window = min(
        31,
        len(y_search) if len(y_search) % 2 == 1 else len(y_search) - 1,
    )

    if window >= 5:
        y_smooth = savgol_filter(y_search, window, 2)
    else:
        y_smooth = y_search.copy()

    peaks, properties = find_peaks(
        y_smooth,
        prominence=0.02 * np.nanmax(y_smooth),
    )

    if len(peaks) > 0:
        # Select the most prominent peak within the structural-q interval.
        peak_index = peaks[np.argmax(properties["prominences"])]
    else:
        peak_index = int(np.nanargmax(y_smooth))

    return q_search[peak_index], y_search[peak_index]

def convert_reflectance(spec,neff,weighted,value_col="mean_reflectance",std_col="std_reflectance"):
    d=pd.read_csv(spec); n=pd.read_csv(neff)
    wl=d["wavelength_nm"].to_numpy(float); R=d[value_col].to_numpy(float)
    E=d[std_col].to_numpy(float) if std_col and std_col in d else None
    ni=interp1d(n["wavelength_nm"],n["n_eff_bruggeman"],bounds_error=False,fill_value=np.nan)(wl)
    ok=np.isfinite(wl)&np.isfinite(R)&np.isfinite(ni)&(wl>0); wl,R,ni=wl[ok],R[ok],ni[ok]
    if E is not None:E=E[ok]
    qfun=lambda theta:4*np.pi*ni/wl*np.cos(np.deg2rad(theta)/2)
    if not weighted:return clean(qfun(0),R,E)
    tmax=np.degrees(np.arcsin(ILLUMINATION_NA))
    theta=np.arange(0.5*ANGLE_STEP_DEG,tmax,ANGLE_STEP_DEG)
    weights=np.sin(np.deg2rad(theta)); qcurves=[qfun(t) for t in theta]
    grid=np.linspace(max(np.nanmin(q) for q in qcurves),min(np.nanmax(q) for q in qcurves),len(wl))
    values=[]; errors=[]
    for q in qcurves:
        order=np.argsort(q); values.append(np.interp(grid,q[order],R[order]))
        if E is not None:errors.append(np.interp(grid,q[order],E[order]))
    mean=np.average(np.asarray(values),axis=0,weights=weights)
    err=None if E is None else np.sqrt(np.sum((weights[:,None]*np.asarray(errors))**2,axis=0))/weights.sum()
    return grid,mean,err


def normalize_in_range(q, y, q_min, q_max):
    q = np.asarray(q, dtype=float)
    y = np.asarray(y, dtype=float)

    mask = (
        np.isfinite(q)
        & np.isfinite(y)
        & (q >= q_min)
        & (q <= q_max)
    )

    if not np.any(mask):
        raise ValueError(
            f"No finite data points in normalization interval "
            f"[{q_min}, {q_max}] nm^-1."
        )

    scale = np.nanmax(y[mask])

    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(
            f"Invalid normalization maximum {scale} in "
            f"[{q_min}, {q_max}] nm^-1."
        )

    return y / scale, scale

def load_spectral_density(path):
    d = pd.read_csv(path)
    q = (
        d[SPECTRAL_DENSITY_Q_COLUMN].to_numpy(float)
        * SPECTRAL_DENSITY_Q_SCALE
    )
    value = d[SPECTRAL_DENSITY_VALUE_COLUMN].to_numpy(float)
    q, value, _ = clean(q, value)
    return q, value


def radial_curves(sample,weighted):
    """Return selected normalized curves as {entity: (q, y, yerr)}."""
    curves={}; _,dat,neff=paths(sample)
    if sample in ENTITY_SAMPLES.get("saxs", set()):
        table=numeric_table(dat); q,I,_=clean(table[:,0]*DAT_Q_SCALE,table[:,1])
        qp,Ip=peak(q,I); curves["saxs"]=(q,I/Ip,None)
    if sample in ENTITY_SAMPLES.get("measured", set()) and MEASURED.get(sample):
        q,R,E=convert_reflectance(MEASURED[sample],neff,weighted)
        scale=np.nanmax(R); curves["measured"]=(q,R/scale,None if E is None else E/scale)
    if sample in ENTITY_SAMPLES.get("simulated", set()) and SIMULATED.get(sample):
        q,R,_=convert_reflectance(SIMULATED[sample],neff,
                                  weighted and SIMULATED_APPLY_NA_REMAP,
                                  SIMULATED_VALUE_COLUMN,None)
        curves["simulated"]=(q,norm(R),None)
    if sample in ENTITY_SAMPLES.get("spectral_density", set()) and SPECTRAL_DENSITY.get(sample):
        q,S=load_spectral_density(SPECTRAL_DENSITY[sample])
        curves["spectral_density"]=(q,S,None)
    if NORMALIZE_WITHIN_PLOT_RANGE:
        normalized_curves = {}

        for entity, (q, y, yerr) in curves.items():
            y_normalized, scale = normalize_in_range(
                q,
                y,
                NORMALIZATION_Q_MIN,
                NORMALIZATION_Q_MAX,
            )

            if yerr is not None:
                yerr_normalized = np.asarray(yerr, dtype=float) / scale
            else:
                yerr_normalized = None

            normalized_curves[entity] = (
                q,
                y_normalized,
                yerr_normalized,
            )

        curves = normalized_curves

    return curves

def calculate_fwhm(q, y, q_min=FWHM_Q_MIN, q_max=FWHM_Q_MAX):
    """Return peak and FWHM using linear interpolation at the half-maximum crossings."""
    q=np.asarray(q,float); y=np.asarray(y,float)
    mask=np.isfinite(q)&np.isfinite(y)&(q>=q_min)&(q<=q_max)
    q=q[mask]; y=y[mask]
    if q.size<3:
        return {"peak_q_nm-1":np.nan,"peak_value":np.nan,"half_max":np.nan,
                "left_half_q_nm-1":np.nan,"right_half_q_nm-1":np.nan,
                "fwhm_nm-1":np.nan,"status":"insufficient_points"}
    order=np.argsort(q); q=q[order]; y=y[order]
    y_eval=y.copy()
    if FWHM_SMOOTH and len(y_eval)>=5:
        window=min(FWHM_SAVGOL_WINDOW,len(y_eval) if len(y_eval)%2 else len(y_eval)-1)
        if window>FWHM_SAVGOL_POLYORDER:
            y_eval=savgol_filter(y_eval,window,FWHM_SAVGOL_POLYORDER)
    peak_index=int(np.nanargmax(y_eval)); peak_q=float(q[peak_index]); peak_value=float(y_eval[peak_index])
    half=0.5*peak_value
    left_candidates=np.where(y_eval[:peak_index]<half)[0]
    right_candidates=np.where(y_eval[peak_index+1:]<half)[0]
    if left_candidates.size==0 or right_candidates.size==0:
        return {"peak_q_nm-1":peak_q,"peak_value":peak_value,"half_max":half,
                "left_half_q_nm-1":np.nan,"right_half_q_nm-1":np.nan,
                "fwhm_nm-1":np.nan,"status":"half_max_crossing_outside_range"}
    il=int(left_candidates[-1]); ir=int(peak_index+1+right_candidates[0])
    def crossing(x1,y1,x2,y2):
        if y2==y1:return 0.5*(x1+x2)
        return x1+(half-y1)*(x2-x1)/(y2-y1)
    left=float(crossing(q[il],y_eval[il],q[il+1],y_eval[il+1]))
    right=float(crossing(q[ir-1],y_eval[ir-1],q[ir],y_eval[ir]))
    return {"peak_q_nm-1":peak_q,"peak_value":peak_value,"half_max":half,
            "left_half_q_nm-1":left,"right_half_q_nm-1":right,
            "fwhm_nm-1":right-left,"status":"ok"}


def save_fwhm_results(curves, suffix):
    rows=[]
    for sample in PLOT_ORDER:
        for entity,(q,y,_err) in curves[sample].items():
            result=calculate_fwhm(q,y)
            rows.append({"sample_key":sample,"sample_name":DISPLAY_NAMES[sample],
                         "entity":entity,"normalization_q_min_nm-1":NORMALIZATION_Q_MIN,
                         "normalization_q_max_nm-1":NORMALIZATION_Q_MAX,
                         "fwhm_q_min_nm-1":FWHM_Q_MIN,"fwhm_q_max_nm-1":FWHM_Q_MAX,
                         **result})
    result_df=pd.DataFrame(rows)
    csv_path=OUTPUT/f"{FWHM_OUTPUT_BASENAME}_{suffix}.csv"
    txt_path=OUTPUT/f"{FWHM_OUTPUT_BASENAME}_{suffix}.txt"
    result_df.to_csv(csv_path,index=False)
    with txt_path.open("w",encoding="utf-8") as handle:
        handle.write(result_df.to_string(index=False,float_format=lambda x:f"{x:.7g}"))
        handle.write("\n")
    print("\nPeak and FWHM results:")
    print(result_df[["sample_name","entity","peak_q_nm-1","fwhm_nm-1","status"]]
          .to_string(index=False,float_format=lambda x:f"{x:.6g}"))
    print(f"Saved FWHM results to {csv_path} and {txt_path}")
    return result_df


def _cmaps():
    if CMAP_MODE=="magma": return {sample:"magma" for sample in IDS}
    if CMAP_MODE=="sample":
        return {sample:LinearSegmentedColormap.from_list(
            f"{sample}_map",["#050505",COLORS[sample],SAMPLE_CMAP_HIGH[sample]])
            for sample in IDS}
    raise ValueError('CMAP_MODE must be "magma" or "sample"')


def _clim(values,sample=None):
    if sample is not None and MANUAL_INDIVIDUAL_CLIM.get(sample) is not None:
        return MANUAL_INDIVIDUAL_CLIM[sample]
    finite=np.asarray(values)[np.isfinite(values)]
    return tuple(np.nanpercentile(finite,COLOR_PERCENTILES))


def _plot_curve(ax,sample,entity,curve,combined=False,show_std=True,x_min=None,x_max=None):
    q,y,err=curve
    q_min = SAXS_Q_MIN if x_min is None else x_min
    q_max = SAXS_Q_MAX if x_max is None else x_max
    mask = (np.isfinite(q) & np.isfinite(y) & (q >= q_min) & (q <= q_max))
    label=(f"{DISPLAY_NAMES[sample]} - {entity.replace('_',' ')}" if combined
           else entity.replace("_"," ").capitalize())
    ax.plot(q[mask],y[mask],color=COLORS[sample],ls=ENTITY_LINESTYLES[entity],
            lw=ENTITY_LINEWIDTHS[entity],label=label)
    if show_std and err is not None:
        ax.fill_between(q[mask],(y-err)[mask],(y+err)[mask],color=COLORS[sample],alpha=.10,lw=0)


def _format_radial_ax(ax,title=None,title_color="black"):
    if title:ax.set_title(title,color=title_color,fontweight="bold",pad=3)
    ax.set(xlim=(SAXS_Q_MIN,SAXS_Q_MAX),ylim=(0,RADIAL_Y_MAX),
           xlabel=f"q / {Q_UNIT}",ylabel="I(q) / I$q_{max}$")
    ax.grid(alpha=.18,lw=.5)


def run(weighted=False,show=True):
    OUTPUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":FONT_SIZE,"axes.linewidth":0.8,
                         "xtick.direction":"in","ytick.direction":"in",
                         "xtick.top":True,"ytick.right":True,"savefig.bbox":"tight",
                         "pdf.fonttype":42,"ps.fonttype":42})
    cm=1/2.54
    figures=[]
    f2,a2=plt.subplots(1,4,figsize=(PATTERN_FIG_SIZE_CM[0]*cm,PATTERN_FIG_SIZE_CM[1]*cm),
                       constrained_layout=True)
    pattern_data={}
    for sample in PLOT_ORDER:
        h5,_,_=paths(sample); crop,extent=load_h5(h5,sample)
        positive=crop[np.isfinite(crop)&(crop>0)]
        floor=np.nanpercentile(positive,0.5) if positive.size else 1e-30
        pattern_data[sample]=(np.log10(np.clip(crop,floor,None)),extent)
    if COLOR_LIMIT_MODE=="shared":
        all_values=np.concatenate([x[0][np.isfinite(x[0])] for x in pattern_data.values()])
        shared_clim=MANUAL_SHARED_CLIM if MANUAL_SHARED_CLIM is not None else _clim(all_values)
    elif COLOR_LIMIT_MODE=="individual":shared_clim=None
    else:raise ValueError('COLOR_LIMIT_MODE must be "shared" or "individual"')
    cmap_by_sample=_cmaps(); images=[]
    for ai,sample in zip(a2,PLOT_ORDER):
        shown,extent=pattern_data[sample]
        clim=shared_clim if shared_clim is not None else _clim(shown,sample)
        im=ai.imshow(shown,origin="lower",extent=extent,cmap=cmap_by_sample[sample],
                     vmin=clim[0],vmax=clim[1],aspect="equal",interpolation="nearest")
        images.append(im); ai.set_title(DISPLAY_NAMES[sample],color=COLORS[sample],fontweight="bold",pad=3)
        ai.set_xlabel(r"$q_x$ 10$^3$ / nm$^{-1}$"); ai.set_box_aspect(1)
        if ai is a2[0]:ai.set_ylabel(r"$q_y$ 10$^3$ / nm$^{-1}$")
        else:ai.tick_params(labelleft=False)
        if COLOR_LIMIT_MODE=="individual" and SHOW_EACH_COLORBAR:
            cb=f2.colorbar(im,ax=ai,fraction=.046,pad=.03,shrink=COLORBAR_SHRINK); cb.set_label(r"$\log_{10}(I)$")
    if COLOR_LIMIT_MODE=="shared":
        cb=f2.colorbar(images[0],ax=a2,location="right",fraction=.025,pad=.02,shrink=COLORBAR_SHRINK)
        cb.set_label(r"$\log_{10}(I)$")
    figures.append((f2,"SAXS_2D_patterns"))

    curves={sample:radial_curves(sample,weighted) for sample in PLOT_ORDER}
    suffix="NAweighted" if weighted else "theta0"
    save_fwhm_results(curves,suffix)
    if PLOT_SEPARATE_RADIAL:
        fr,ar=plt.subplots(2,2,figsize=(RADIAL_FIG_SIZE_CM[0]*cm,RADIAL_FIG_SIZE_CM[1]*cm),
                           sharex=True,sharey=True,constrained_layout=True)
        for ax,sample in zip(ar.flat,PLOT_ORDER):
            for entity,curve in curves[sample].items():_plot_curve(ax,sample,entity,curve)
            _format_radial_ax(ax,DISPLAY_NAMES[sample],COLORS[sample]); ax.legend(frameon=False,fontsize=FONT_SIZE-1)
        figures.append((fr,f"SAXS_comparison_{suffix}"))
    if PLOT_COMBINED_RADIAL:
        fc,ax=plt.subplots(figsize=(COMBINED_FIG_SIZE_CM[0]*cm,COMBINED_FIG_SIZE_CM[1]*cm),
                           constrained_layout=True)
        for sample in PLOT_ORDER:
            for entity,curve in curves[sample].items():_plot_curve(ax,sample,entity,curve,combined=True, show_std=COMBINED_SHOW_STD, x_min=COMBINED_X_MIN, x_max=COMBINED_X_MAX)
        _format_radial_ax(ax)
        combined_y_max = (
            COMBINED_Y_MAX_WITH_STD
            if COMBINED_SHOW_STD
            else COMBINED_Y_MAX_WITHOUT_STD
        )
        ax.set_xlim(COMBINED_X_MIN, COMBINED_X_MAX)
        ax.set_ylim(0.0, combined_y_max)
        ax.legend(frameon=True,fontsize=FONT_SIZE-1,ncol=2, loc="lower left")
        figures.append((fc,f"SAXS_comparison_all_samples_{suffix}"))
    for fig,name in figures:
        fig.savefig(OUTPUT/f"{name}.png",dpi=SAVE_DPI)
        fig.savefig(OUTPUT/f"{name}.pdf")
        fig.savefig(OUTPUT/f"{name}.svg")
    print(f"Saved publication figures to {OUTPUT}")
    if show:plt.show()
    else:plt.close("all")

def main():
    p=argparse.ArgumentParser(); p.add_argument("--na-weighted",action="store_true"); p.add_argument("--both",action="store_true")
    p.add_argument("--list-h5",action="store_true"); p.add_argument("--no-show",action="store_true"); a=p.parse_args()
    if a.list_h5:
        for s in PLOT_ORDER:print(f"\n=== {s} ===");h5_inventory(paths(s)[0])
    elif a.both:run(False,False);run(True,not a.no_show)
    else:run(a.na_weighted,not a.no_show)
if __name__=="__main__":main()
