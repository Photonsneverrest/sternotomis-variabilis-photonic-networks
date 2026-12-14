#!/usr/bin/env python
"""Professional 3D structural analysis of a binary tomography volume.

The default input is the Shirasu TIFF specified by the user. Results are placed
under P6_Princeton/Structural_Analysis_Results/<sample>_<timestamp>.

Phase-field quantities (volume fraction, specific surface, autocovariance and
spectral density) are always computed. Particle-center quantities from freud
(RDF and S(k)) are optional and only scientifically meaningful when connected
components represent discrete objects rather than a bicontinuous phase.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import platform
import sys
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy import fft, ndimage, signal
import tifffile

PROJECT_ROOT = Path(r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton")
DEFAULT_INPUT = PROJECT_ROOT / "Shirasu" / "Nikas_ShirasuTube" / "T1.binary.closing.opening.tif"
DEFAULT_OUTPUT = PROJECT_ROOT / "Structural_Analysis_Results"

@dataclass
class Settings:
    voxel_um_zyx: tuple[float, float, float] = (0.01, 0.01, 0.01)
    solid_value: float | None = None
    threshold: float | None = None
    bins: int = 240
    cone_half_angle_deg: float = 30.0
    peak_relative_window: float = 0.20
    window: str = "none"
    tukey_alpha: float = 0.20
    workers: int = -1
    max_lag_fraction: float = 0.45
    connectivity: int = 1
    component_min_voxels: int = 8
    freud_centers: bool = False
    overwrite: bool = False


def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--voxel-nm", nargs=3, type=float, metavar=("DZ", "DY", "DX"), default=(10, 10, 10))
    p.add_argument("--solid-value", type=float)
    p.add_argument("--threshold", type=float, help="Threshold for a nonbinary image; values above it are solid.")
    p.add_argument("--bins", type=int, default=240)
    p.add_argument("--cone-angle", type=float, default=30.0)
    p.add_argument("--peak-window", type=float, default=0.20, help="Relative half-width around radial k_peak for angular CV.")
    p.add_argument("--window", choices=("none", "hann", "tukey"), default="none")
    p.add_argument("--tukey-alpha", type=float, default=0.20)
    p.add_argument("--workers", type=int, default=-1)
    p.add_argument("--freud-centers", action="store_true", help="Compute center RDF/S(k) from connected components.")
    p.add_argument("--component-min-voxels", type=int, default=8)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def load_indicator(path: Path, solid_value, threshold):
    try:
        a = tifffile.memmap(path); mode = "tifffile.memmap"
    except Exception:
        a = tifffile.imread(path); mode = "tifffile.imread"
    if a.ndim != 3:
        raise ValueError(f"Expected a 3D TIFF in (z,y,x) order, got {a.shape}.")
    vals = np.unique(a)
    if len(vals) == 2 and threshold is None:
        chosen = float(vals[-1]) if solid_value is None else solid_value
        if not np.any(vals == chosen):
            raise ValueError(f"solid value {chosen} not among {vals.tolist()}")
        indicator = np.equal(a, chosen)
        method = f"exact binary value {chosen:g}"
    else:
        if threshold is None:
            raise ValueError(f"Image has {len(vals)} unique values. Supply --threshold.")
        indicator = np.asarray(a > threshold)
        chosen = None
        method = f"> threshold {threshold:g}"
    return indicator, vals[:32].tolist(), mode, method, chosen


def surface_area_faces(binary, spacing):
    """Grid-face estimator, transparent and robust for voxelized interfaces."""
    dz, dy, dx = spacing
    area = 0.0
    area += np.count_nonzero(binary[1:] != binary[:-1]) * dy * dx
    area += np.count_nonzero(binary[:, 1:] != binary[:, :-1]) * dz * dx
    area += np.count_nonzero(binary[:, :, 1:] != binary[:, :, :-1]) * dz * dy
    return float(area)


def topology_metrics(binary, spacing, connectivity):
    structure = ndimage.generate_binary_structure(3, connectivity)
    labels_s, ns = ndimage.label(binary, structure)
    labels_p, npore = ndimage.label(~binary, structure)
    sizes_s = np.bincount(labels_s.ravel())[1:]
    sizes_p = np.bincount(labels_p.ravel())[1:]
    nvox = binary.size
    def phase(labels, sizes, n):
        if n == 0: return {"components": 0, "largest_fraction_of_phase": np.nan, "percolates_zyx": [False]*3}
        per = []
        for ax in range(3):
            lo = np.take(labels, 0, axis=ax); hi = np.take(labels, -1, axis=ax)
            per.append(bool(np.intersect1d(np.unique(lo[lo>0]), np.unique(hi[hi>0])).size))
        return {"components": int(n), "largest_fraction_of_phase": float(sizes.max()/sizes.sum()), "percolates_zyx": per}
    result = {"solid": phase(labels_s, sizes_s, ns), "pore": phase(labels_p, sizes_p, npore)}
    try:
        from skimage.measure import euler_number
        result["euler_characteristic_solid"] = int(euler_number(binary, connectivity=connectivity))
        result["euler_density_per_um3"] = result["euler_characteristic_solid"]/(nvox*np.prod(spacing))
    except Exception as exc:
        result["euler_error"] = repr(exc)
    return result, labels_s, sizes_s


def run_lengths_1d(v):
    if v.size == 0: return np.empty(0, int), np.empty(0, bool)
    edges = np.r_[0, np.flatnonzero(v[1:] != v[:-1])+1, v.size]
    lengths = np.diff(edges)
    states = v[edges[:-1]]
    return lengths, states


def chord_statistics(binary, spacing):
    rows = []
    summary = {}
    rng = np.random.default_rng(1729)
    for ax, (name, d) in enumerate(zip("zyx", spacing)):
        moved = np.moveaxis(binary, ax, -1)
        lines = moved.reshape(-1, moved.shape[-1])
        # At most 20,000 lines per axis for scalable descriptive statistics.
        ids = np.arange(lines.shape[0])
        if len(ids) > 20000: ids = rng.choice(ids, 20000, replace=False)
        phase_lengths = {0: [], 1: []}
        for i in ids:
            lengths, states = run_lengths_1d(lines[i])
            for phase in (0, 1): phase_lengths[phase].extend((lengths[states == phase]*d).tolist())
        for phase, label in ((0, "pore"), (1, "solid")):
            x = np.asarray(phase_lengths[phase], float)
            if x.size:
                q = np.quantile(x, [0.1, 0.5, 0.9])
                item = {"axis": name, "phase": label, "n": int(x.size), "mean_um": float(x.mean()),
                        "std_um": float(x.std()), "cv": float(x.std()/x.mean()), "p10_um": float(q[0]),
                        "median_um": float(q[1]), "p90_um": float(q[2])}
                rows.append(item); summary[f"{label}_{name}"] = item
    return rows, summary


def make_window(shape, kind, alpha):
    ws = []
    for n in shape:
        if kind == "hann": w = np.hanning(n)
        elif kind == "tukey": w = signal.windows.tukey(n, alpha)
        else: w = np.ones(n)
        ws.append(w.astype(np.float32))
    return ws, float(np.prod([np.mean(w*w) for w in ws]))


def spectral_analysis(binary, spacing, settings):
    shape = binary.shape; nvox = binary.size; voxel_v = float(np.prod(spacing))
    phi = float(binary.mean())
    field = binary.astype(np.float32); field -= np.float32(phi)
    ws, wp = make_window(shape, settings.window, settings.tukey_alpha)
    field *= ws[0][:,None,None]; field *= ws[1][None,:,None]; field *= ws[2][None,None,:]
    F = fft.rfftn(field, workers=settings.workers)
    power = (F.real.astype(np.float64)**2 + F.imag.astype(np.float64)**2) * voxel_v/(nvox*wp)
    kz = 2*np.pi*np.fft.fftfreq(shape[0], spacing[0])
    ky = 2*np.pi*np.fft.fftfreq(shape[1], spacing[1])
    kx = 2*np.pi*np.fft.rfftfreq(shape[2], spacing[2])
    mult = np.full(kx.size, 2.0); mult[0] = 1.0
    if shape[2] % 2 == 0: mult[-1] = 1.0
    fundamental = min(2*np.pi/(shape[i]*spacing[i]) for i in range(3))
    kmax_inscribed = min(np.pi/d for d in spacing)  # complete spherical shells only
    nb = min(settings.bins, max(20, int(kmax_inscribed/fundamental)))
    edges = np.linspace(0, kmax_inscribed, nb+1); k = (edges[:-1]+edges[1:])/2
    names = ("radial", "x", "y", "z")
    sums = {q: np.zeros(nb) for q in names}; sums2 = {q: np.zeros(nb) for q in names}; counts = {q: np.zeros(nb) for q in names}
    cosc = math.cos(math.radians(settings.cone_half_angle_deg))
    KY, KX = np.meshgrid(ky, kx, indexing="ij")
    for iz, KZ in enumerate(kz):
        km = np.sqrt(KX*KX+KY*KY+KZ*KZ); idx = np.searchsorted(edges, km, side="right")-1
        valid = (idx>=0)&(idx<nb)&(km>0); weights = np.broadcast_to(mult, km.shape)
        dirs = {"radial": valid, "x": valid&(np.abs(KX)/np.where(km>0,km,1)>=cosc),
                "y": valid&(np.abs(KY)/np.where(km>0,km,1)>=cosc),
                "z": valid&(abs(KZ)/np.where(km>0,km,1)>=cosc)}
        for name, mask in dirs.items():
            j=idx[mask]; w=weights[mask]; p=power[iz][mask]
            sums[name] += np.bincount(j, p*w, minlength=nb)
            sums2[name] += np.bincount(j, p*p*w, minlength=nb)
            counts[name] += np.bincount(j, w, minlength=nb)
    spectra = {}
    for name in names:
        mean=np.divide(sums[name],counts[name],out=np.full(nb,np.nan),where=counts[name]>0)
        var=np.maximum(np.divide(sums2[name],counts[name],out=np.full(nb,np.nan),where=counts[name]>0)-mean*mean,0)
        spectra[name]={"mean":mean,"mode_std":np.sqrt(var),"count":counts[name]}
    valid=np.isfinite(spectra["radial"]["mean"])&(spectra["radial"]["count"]>=20)
    ip=int(np.nanargmax(np.where(valid,spectra["radial"]["mean"],np.nan)))
    kp=float(k[ip]); peak_lo=kp*(1-settings.peak_relative_window); peak_hi=kp*(1+settings.peak_relative_window)
    shell=(k>=peak_lo)&(k<=peak_hi)
    axis_peak={}
    for a in "xyz":
        v=(spectra[a]["count"]>=8)&np.isfinite(spectra[a]["mean"])
        ia=int(np.nanargmax(np.where(v,spectra[a]["mean"],np.nan)))
        axis_peak[a]={"k_rad_per_um":float(k[ia]),"length_um":float(2*np.pi/k[ia]),"density_um3":float(spectra[a]["mean"][ia])}
    axis_matrix=np.vstack([spectra[a]["mean"] for a in "xyz"])
    axis_cv=np.nanstd(axis_matrix,axis=0)/np.nanmean(axis_matrix,axis=0)
    # CV of spectral intensity over all Fourier directions/modes in a shell around the main peak.
    shell_values=[]; shell_weights=[]
    for iz,KZ in enumerate(kz):
        km=np.sqrt(KX*KX+KY*KY+KZ*KZ); m=(km>=peak_lo)&(km<=peak_hi)
        shell_values.append(power[iz][m]); shell_weights.append(np.broadcast_to(mult,km.shape)[m])
    sv=np.concatenate(shell_values); sw=np.concatenate(shell_weights)
    shell_mean=float(np.average(sv,weights=sw)); shell_var=float(np.average((sv-shell_mean)**2,weights=sw))
    angular_peak_cv=float(np.sqrt(shell_var)/shell_mean) if shell_mean>0 else np.nan
    # Wiener-Khinchin autocovariance. Windowed runs are labelled sensitivity analyses.
    ac=fft.irfftn((F.real*F.real+F.imag*F.imag),s=shape,workers=settings.workers).real/nvox
    ac=np.fft.fftshift(ac)/wp
    del F, power, field; gc.collect()
    return k, spectra, axis_cv, kp, axis_peak, angular_peak_cv, (peak_lo,peak_hi), ac


def radial_realspace(ac, spacing, bins, max_lag_fraction):
    shape=ac.shape; center=np.array(shape)//2
    maxr=min(shape[i]*spacing[i] for i in range(3))*max_lag_fraction
    edges=np.linspace(0,maxr,bins+1); sums=np.zeros(bins); counts=np.zeros(bins)
    yy,xx=np.indices((shape[1],shape[2])); ry=(yy-center[1])*spacing[1]; rx=(xx-center[2])*spacing[2]
    for z in range(shape[0]):
        rz=(z-center[0])*spacing[0]; r=np.sqrt(rz*rz+ry*ry+rx*rx); j=np.searchsorted(edges,r,side="right")-1
        m=(j>=0)&(j<bins); sums+=np.bincount(j[m],ac[z][m],minlength=bins); counts+=np.bincount(j[m],minlength=bins)
    return (edges[:-1]+edges[1:])/2, np.divide(sums,counts,out=np.full(bins,np.nan),where=counts>0), counts


def freud_center_analysis(labels, sizes, spacing, min_voxels, out):
    try: import freud
    except ImportError as exc: return {"status": "unavailable", "error": repr(exc)}
    ids=np.flatnonzero(sizes>=min_voxels)+1
    if ids.size<4: return {"status":"skipped", "reason":"fewer than four qualifying components"}
    com=np.asarray(ndimage.center_of_mass(np.ones_like(labels),labels,ids))
    points=com[:,[2,1,0]]*np.asarray(spacing)[[2,1,0]]
    L=np.asarray(labels.shape)[[2,1,0]]*np.asarray(spacing)[[2,1,0]]
    points-=L/2; box=freud.box.Box(Lx=L[0],Ly=L[1],Lz=L[2]); points=box.wrap(points.astype(np.float32))
    rmax=0.49*float(L.min()); rdf=freud.density.RDF(bins=160,r_max=rmax); rdf.compute((box,points))
    kmin=2*np.pi/float(L.max()); kmax=min(np.pi/min(spacing),80*kmin)
    sf=freud.diffraction.StaticStructureFactorDirect(bins=160,k_max=kmax,k_min=kmin); sf.compute((box,points))
    write_csv(out/"freud_component_center_rdf.csv",{"r_um":rdf.bin_centers,"g_r":rdf.rdf})
    write_csv(out/"freud_component_center_structure_factor.csv",{"k_rad_per_um":sf.bin_centers,"S_k":sf.S_k})
    return {"status":"completed","freud_version":freud.__version__,"n_centers":int(ids.size),"representation_warning":"Connected-component centers are not a valid particle representation for a percolating/bicontinuous phase."}


def write_csv(path, columns):
    keys=list(columns); n=len(columns[keys[0]])
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(keys)
        for i in range(n): w.writerow([columns[q][i] for q in keys])


def save_rows(path, rows):
    if not rows:return
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def plot_results(out, stem, phi, s, k, spectra, axis_cv, kp, axis_peaks, angular_cv, peak_band, r, ac, chords):
    colors={"x":"#D55E00","y":"#009E73","z":"#0072B2"}
    fig,ax=plt.subplots(2,2,figsize=(12.4,9.0),constrained_layout=True)
    v=(k>0)&(spectra["radial"]["mean"]>0)
    ax[0,0].loglog(k[v],spectra["radial"]["mean"][v],color="black",lw=2.2,label="spherical average")
    for a in "xyz":
        v=(k>0)&(spectra[a]["mean"]>0)&(spectra[a]["count"]>=8)
        ax[0,0].loglog(k[v],spectra[a]["mean"][v],lw=1.8,color=colors[a],label=f"{a}-cone")
    ax[0,0].axvspan(*peak_band,color="0.8",alpha=.35,label="peak CV band"); ax[0,0].legend(fontsize=8)
    ax[0,0].set(xlabel=r"$k$ (rad µm$^{-1}$)",ylabel=r"$\tilde{\chi}_V(k)$ (µm$^3$)",title="Spectral density"); ax[0,0].grid(True,which="both",alpha=.2)
    ax[0,1].plot(k,axis_cv,color="#7A3E9D",lw=2); ax[0,1].axvline(kp,color="0.3",ls="--")
    ax[0,1].set(xlabel=r"$k$ (rad µm$^{-1}$)",ylabel="CV across x/y/z cone means",title=f"Directional anisotropy; peak-shell mode CV = {angular_cv:.3g}"); ax[0,1].grid(True,alpha=.2)
    ax[1,0].plot(r,ac,lw=2,color="#0072B2"); ax[1,0].axhline(0,color="0.4",ls="--",lw=1)
    ax[1,0].set(xlabel=r"$r$ (µm)",ylabel=r"$\chi_V(r)$",title="Radially averaged autocovariance"); ax[1,0].grid(True,alpha=.2)
    vals=[]; labels=[]
    for a in "xyz": vals.append(1000*axis_peaks[a]["length_um"]); labels.append(a.upper())
    ax[1,1].bar(labels,vals,color=[colors[a] for a in "xyz"]); ax[1,1].set(ylabel=r"$2\pi/k_{peak}$ (nm)",title="Directional peak lengths"); ax[1,1].grid(True,axis="y",alpha=.2)
    fig.suptitle(f"{stem}: phase-field structural analysis",fontweight="bold")
    fig.savefig(out/"structural_analysis_overview.png",dpi=260); plt.close(fig)
    if np.isfinite(s) and s>0:
        fig,ax=plt.subplots(figsize=(7.2,5.2),constrained_layout=True)
        q=k/s; y=spectra["radial"]["mean"]*s**3; v=(q>0)&(y>0)
        ax.loglog(q[v],y[v],color="black",lw=2.2); ax.set(xlabel=r"$k/s$",ylabel=r"$s^3\tilde{\chi}_V(k)$",title="Specific-surface-scaled spectral density")
        ax.grid(True,which="both",alpha=.2); fig.savefig(out/"spectral_density_dimensionless.png",dpi=260); plt.close(fig)


def main():
    a=parse_args(); settings=Settings(voxel_um_zyx=tuple(v/1000 for v in a.voxel_nm),solid_value=a.solid_value,threshold=a.threshold,bins=a.bins,cone_half_angle_deg=a.cone_angle,peak_relative_window=a.peak_window,window=a.window,tukey_alpha=a.tukey_alpha,workers=a.workers,component_min_voxels=a.component_min_voxels,freud_centers=a.freud_centers,overwrite=a.overwrite)
    if any(v<=0 for v in settings.voxel_um_zyx): raise ValueError("Voxel sizes must be positive.")
    if not a.input.exists(): raise FileNotFoundError(a.input)
    stamp=datetime.now().strftime("%Y%m%d_%H%M%S"); out=a.output_root/(a.input.stem if a.overwrite else f"{a.input.stem}_{stamp}"); out.mkdir(parents=True,exist_ok=a.overwrite)
    binary,vals,read_mode,binarization,chosen=load_indicator(a.input,settings.solid_value,settings.threshold)
    phi=float(binary.mean()); volume=binary.size*np.prod(settings.voxel_um_zyx); area=surface_area_faces(binary,settings.voxel_um_zyx); s=area/volume
    topo,labels,sizes=topology_metrics(binary,settings.voxel_um_zyx,settings.connectivity)
    chord_rows,chords=chord_statistics(binary,settings.voxel_um_zyx); save_rows(out/"chord_statistics.csv",chord_rows)
    k,spectra,axis_cv,kp,axis_peaks,angular_cv,peak_band,ac3=spectral_analysis(binary,settings.voxel_um_zyx,settings)
    r,ac,ac_counts=radial_realspace(ac3,settings.voxel_um_zyx,min(240,settings.bins),settings.max_lag_fraction); del ac3; gc.collect()
    write_csv(out/"spectral_density.csv",{"k_rad_per_um":k,"length_um_2pi_over_k":2*np.pi/k,"spectral_density_um3":spectra["radial"]["mean"],"mode_std_um3":spectra["radial"]["mode_std"],"mode_count":spectra["radial"]["count"],"x_um3":spectra["x"]["mean"],"y_um3":spectra["y"]["mean"],"z_um3":spectra["z"]["mean"],"axis_cv":axis_cv,"k_over_specific_surface":k/s,"scaled_spectral_density":spectra["radial"]["mean"]*s**3})
    write_csv(out/"autocovariance.csv",{"r_um":r,"autocovariance":ac,"voxel_pair_count":ac_counts,"r_times_specific_surface":r*s})
    freud_meta=freud_center_analysis(labels,sizes,settings.voxel_um_zyx,settings.component_min_voxels,out) if settings.freud_centers else {"status":"not requested"}
    plot_results(out,a.input.stem,phi,s,k,spectra,axis_cv,kp,axis_peaks,angular_cv,peak_band,r,ac,chords)
    metrics={"input_file":str(a.input),"output_directory":str(out),"array_order":"z,y,x","shape_zyx":list(binary.shape),"voxel_um_zyx":settings.voxel_um_zyx,"physical_size_um_zyx":[binary.shape[i]*settings.voxel_um_zyx[i] for i in range(3)],"read_mode":read_mode,"observed_values_preview":vals,"binarization":binarization,"solid_value":chosen,"solid_volume_fraction":phi,"pore_volume_fraction":1-phi,"sample_volume_um3":volume,"interface_area_grid_faces_um2":area,"specific_surface_grid_faces_per_um":s,"spectral_peak":{"k_rad_per_um":kp,"length_um":2*np.pi/kp,"relative_band":peak_band,"angular_mode_cv_in_band":angular_cv},"principal_axis_peaks":axis_peaks,"topology":topo,"chord_statistics":chords,"freud_component_center_analysis":freud_meta,"settings":asdict(settings),"software":{"python":sys.version,"numpy":np.__version__,"scipy":scipy.__version__,"tifffile":tifffile.__version__,"platform":platform.platform()},"scientific_notes":["The spectral density is computed from the phase-indicator fluctuation field I-phi and is the appropriate two-phase analogue of a point-pattern structure factor.","Only complete spherical shells up to the smallest directional Nyquist wavenumber are reported.","The peak-shell angular CV is a descriptor of mode-to-mode directional heterogeneity, not an uncertainty estimate; finite-volume Fourier noise contributes.","The specific surface is a grid-face estimator and is resolution/orientation dependent. Keep segmentation and voxel size consistent for comparisons.","Windowing changes the estimator and broadens peaks; use it as a boundary-sensitivity check, not the default primary result.","Freud RDF and S(k) use connected-component centers and are disabled by default because this representation is not valid for a percolating bicontinuous phase.","Dimensionless curves use k/s and s^3 chi-tilde(k), where s is specific surface per volume."]}
    (out/"summary.json").write_text(json.dumps(metrics,indent=2,ensure_ascii=False),encoding="utf-8")
    (out/"README.txt").write_text("Structural analysis outputs\n===========================\nsummary.json: definitions, settings, software and scalar metrics\nspectral_density.csv: radial and directional two-phase spectra\nautocovariance.csv: radial two-point autocovariance\nchord_statistics.csv: axis-resolved phase chord descriptors\nPNG files: publication-style overview and dimensionless spectrum\n\nIMPORTANT: verify --voxel-nm and which binary value is the solid phase before interpretation.\n",encoding="utf-8")
    print(f"Completed. Results: {out}")
    print(f"phi={phi:.6g}; s={s:.6g} um^-1; k_peak={kp:.6g} rad/um; length={2*np.pi/kp:.6g} um")

if __name__ == "__main__": main()
