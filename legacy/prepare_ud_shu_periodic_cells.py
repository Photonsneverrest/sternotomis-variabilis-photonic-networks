#!/usr/bin/env python3
"""Prepare exact periodic UD-SHU voxel cells and modern Tidy3D batch files.

Designed for controlled chi or fill-fraction studies. For a fill-fraction study,
`--fill-mode source-folder` uses the nominal phi encoded by each source folder.
The point pattern is scaled so the sphere-phase spectral-density proxy peak
matches the target beetle-scale peak from comparison_metrics.csv.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, re
from pathlib import Path
import numpy as np
import pandas as pd
import tifffile

PROJECT = Path(r"C:\Users\SchwarzN\OneDrive - Université de Fribourg\Institution\P6_Princeton")
REFERENCE_ROOT = PROJECT / r"SternotominisVaribailis\SamDawley_ReferenceStructures\ud_shu_configurations"
METRICS = PROJECT / r"SternotominisVaribailis\SpectralDensity_Results\Voxel126A\comparison_metrics.csv"
PIPELINE = PROJECT / "fdtd_periodic_unitcell_pipeline.py"
RI = {
    "DB": PROJECT / r"SternotominisVaribailis\OpticalComputations\RI_DB.txt",
    "DarkGreen": PROJECT / r"SternotominisVaribailis\OpticalComputations\RI_DG.txt",
    "Turquoise": PROJECT / r"SternotominisVaribailis\OpticalComputations\RI_T.txt",
    "Yellow": PROJECT / r"SternotominisVaribailis\OpticalComputations\RI_Y.txt",
}


def cli():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--reference-root", type=Path, default=REFERENCE_ROOT)
    p.add_argument("--metrics-csv", type=Path, default=METRICS)
    p.add_argument("--target-sample", choices=tuple(RI), default="DB")
    p.add_argument("--chi", type=float, nargs="+", default=[0.35])
    p.add_argument("--phi", type=float, nargs="+", default=[0.05, 0.15, 0.25, 0.35, 0.45])
    p.add_argument("--fill-mode", choices=("source-folder", "target-sample"), default="source-folder")
    p.add_argument("--selection", choices=("first", "middle", "spread"), default="first")
    p.add_argument("--configs-per-condition", type=int, default=1)
    p.add_argument("--target-voxel-nm", type=float, default=12.6)
    p.add_argument("--peak-nmax", type=int, default=16)
    p.add_argument("--y-periods", type=int, default=6)
    p.add_argument("--grid-dl-nm", type=float, default=20)
    p.add_argument("--run-time-ps", type=float, default=20)
    p.add_argument("--wavelength-min-nm", type=float, default=365)
    p.add_argument("--wavelength-max-nm", type=float, default=950)
    p.add_argument("--source-min-nm", type=float, default=365)
    p.add_argument("--source-max-nm", type=float, default=950)
    p.add_argument("--n-wavelengths", type=int, default=251)
    p.add_argument("--output-dir", type=Path, default=PROJECT / "UD_SHU_DB_phi_screen_chi035")
    return p.parse_args()


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def target_metric(path, sample):
    d = pd.read_csv(path)
    row = d[(d["sample"] == sample) & (d["section"] == "full")]
    if len(row) != 1:
        raise ValueError(f"Expected one full-row metric for {sample}; found {len(row)}")
    r = row.iloc[0]
    return {"sample": sample, "solid_volume_fraction": float(r.solid_volume_fraction),
            "peak_k_rad_per_um": float(r.peak_k_rad_per_um),
            "peak_structural_length_nm": float(r.peak_structural_length_nm)}


def available_folders(root):
    out = []
    pat = re.compile(r"ud_shu_chi([0-9.]+)_phi([0-9.]+)$")
    for folder in root.iterdir():
        if folder.is_dir() and (m := pat.match(folder.name)):
            out.append((float(m.group(1)), float(m.group(2)), folder))
    return sorted(out)


def parse_centres(path, chi, phi):
    lines = [x.strip() for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    dim = int(lines[0]); basis = np.array([[float(v) for v in lines[i].split()[:3]] for i in range(1, 4)])
    centres = np.array([[float(v) for v in line.split()[:3]] for line in lines[4:]], float)
    if dim != 3 or basis.shape != (3, 3) or centres.shape[1] != 3:
        raise ValueError(f"Invalid centre table: {path}")
    idx = int(re.search(r"idx(\d+)", path.name).group(1))
    return {"path": path, "chi": chi, "phi_folder": phi, "index": idx,
            "basis": basis, "centres": centres, "volume": abs(np.linalg.det(basis))}


def choose(files, n, mode):
    files = sorted(files)
    if not files or n < 1:
        raise ValueError("No files or invalid configuration count")
    if mode == "first": return files[:n]
    if mode == "middle" and n == 1: return [files[len(files)//2]]
    ids = sorted(set(np.rint(np.linspace(0, len(files)-1, n)).astype(int)))
    return [files[i] for i in ids]


def radius(phi, volume, n):
    return (3 * phi * volume / (4 * np.pi * n)) ** (1/3)


def sphere_form_factor_sq(qr):
    qr = np.asarray(qr, float); out = np.ones_like(qr); nz = np.abs(qr) > 1e-12
    x = qr[nz]; out[nz] = (3 * (np.sin(x) - x*np.cos(x)) / x**3) ** 2
    return out


def radial_structure_factor(cfg, nmax):
    B = 2*np.pi*np.linalg.inv(cfg["basis"]).T
    hs = np.array([(i,j,k) for i in range(-nmax,nmax+1) for j in range(-nmax,nmax+1)
                   for k in range(-nmax,nmax+1) if (i,j,k)!=(0,0,0)], int)
    kv = hs @ B.T; q = np.linalg.norm(kv, axis=1)
    phase = cfg["centres"] @ kv.T
    S = np.abs(np.exp(-1j*phase).sum(axis=0))**2 / len(cfg["centres"])
    dq = np.linalg.norm(B, axis=0).min(); bins = np.arange(0, q.max()+dq, dq)
    b = np.digitize(q, bins)-1; centers = .5*(bins[:-1]+bins[1:]); means=[]; mult=[]
    for i in range(len(centers)):
        v=S[b==i]; means.append(float(v.mean()) if len(v) else np.nan); mult.append(int(len(v)))
    return centers, np.array(means), np.array(mult)


def voxelize_periodic(cfg, scale_um_per_unit, radius_um, target_voxel_nm, phi_target):
    L = np.diag(cfg["basis"]) * scale_um_per_unit
    shape = np.maximum(16, np.rint(L * 1000 / target_voxel_nm).astype(int))
    pitch = L / shape
    frac = cfg["centres"] / np.diag(cfg["basis"])
    zyx = np.zeros((shape[2], shape[1], shape[0]), bool)
    zz, yy, xx = np.indices(zyx.shape, dtype=float)
    fx=(xx+.5)/shape[0]; fy=(yy+.5)/shape[1]; fz=(zz+.5)/shape[2]
    for c in frac:
        dx=(fx-c[0]+.5)%1-.5; dy=(fy-c[1]+.5)%1-.5; dz=(fz-c[2]+.5)%1-.5
        zyx |= (dx*L[0])**2+(dy*L[1])**2+(dz*L[2])**2 <= radius_um**2
    return zyx, L, pitch


def command(action, tif, meta, name, ri, out, args):
    m=json.loads(meta.read_text(encoding="utf-8")); vox=m["periodic_cell"]["voxel_nm_xyz"]
    parts=["python", f'"{PIPELINE}"', action, "--input-tif", f'"{tif}"', "--metadata-json", f'"{meta}"',
           "--sample-name", name, "--solid-value", "255",
           "--voxel-x-nm", f"{vox[0]:.12g}", "--voxel-y-nm", f"{vox[1]:.12g}", "--voxel-z-nm", f"{vox[2]:.12g}",
           "--y-periods", str(args.y_periods), "--polarizations", "both",
           "--solid-material", "tabulated", "--solid-nk-file", f'"{ri}"', "--fluid-material", "fixed", "--n-fluid", "1.0", "--n-environment", "1.0",
           "--nk-wavelength-unit", "nm", "--nk-skiprows", "1", "--fit-range", "monitor", "--fit-min-poles", "1", "--fit-max-poles", "6", "--fit-tolerance", "1e-3", "--fit-max-accepted-rms", "1e-2",
           "--grid-dl-nm", f"{args.grid_dl_nm:g}", "--run-time-ps", f"{args.run_time_ps:g}", "--shutoff", "0",
           "--wavelength-min-nm", f"{args.wavelength_min_nm:g}", "--wavelength-max-nm", f"{args.wavelength_max_nm:g}",
           "--source-min-nm", f"{args.source_min_nm:g}", "--source-max-nm", f"{args.source_max_nm:g}", "--n-wavelengths", str(args.n_wavelengths),
           "--air-buffer-um", "1.0", "--source-gap-um", "0.50", "--monitor-gap-um", "0.25", "--absorbing-boundary", "absorber", "--absorber-layers", "40",
           "--physical-tolerance", "0.05", "--fail-on-qc", "--output-root", f'"{out}"', "--folder-name", "UD_SHU_phi_screen"]
    if action == "run": parts.append("--yes-run")
    return " ".join(parts)


def write_bat(path, lines):
    head=["@chcp 65001 >nul","@echo off","setlocal EnableExtensions","set PYTHONNOUSERSITE=1","set PYTHONUTF8=1","set PYTHONIOENCODING=utf-8","set NO_COLOR=1",""]
    path.write_bytes(("\r\n".join(head + [" && ^\r\n".join(lines), ""])).encode("utf-8"))


def main():
    a=cli(); target=target_metric(a.metrics_csv.resolve(), a.target_sample); available=available_folders(a.reference_root.resolve())
    chis=sorted({x[0] for x in available}); phis=sorted({x[1] for x in available})
    selected_chis=sorted({min(chis,key=lambda x:abs(x-v)) for v in a.chi}); selected_phis=sorted({min(phis,key=lambda x:abs(x-v)) for v in a.phi})
    out=a.output_dir.resolve(); out.mkdir(parents=True,exist_ok=True); fdtd=out/"FDTD_results"; fdtd.mkdir(exist_ok=True)
    rows=[]; run_lines=[]; preview_lines=[]
    for chi in selected_chis:
        for phi_folder in selected_phis:
            folder=next(f for c,p,f in available if math.isclose(c,chi) and math.isclose(p,phi_folder))
            for path in choose(folder.glob("harvest-*.txt"), a.configs_per_condition, a.selection):
                cfg=parse_centres(path,chi,phi_folder)
                phi_target=phi_folder if a.fill_mode=="source-folder" else target["solid_volume_fraction"]
                q,S,mult=radial_structure_factor(cfg,a.peak_nmax); R0=radius(phi_target,cfg["volume"],len(cfg["centres"]))
                proxy=S*sphere_form_factor_sq(q*R0); valid=np.isfinite(proxy)&(mult>=6)&(q>0)
                # Ignore the first shell to reduce finite-box dominance.
                qvalid=q[valid]; pvalid=proxy[valid]; keep=qvalid>np.partition(qvalid, min(2,len(qvalid)-1))[min(2,len(qvalid)-1)]
                iq=np.argmax(pvalid[keep]); qpk=float(qvalid[keep][iq]); scale=qpk/target["peak_k_rad_per_um"]
                R_um=R0*scale; solid,L,pitch=voxelize_periodic(cfg,scale,R_um,a.target_voxel_nm,phi_target)
                name=f"periodic_chi{chi:.2f}_phi{phi_target:.2f}_idx{cfg['index']:05d}_{a.target_sample}"
                d=out/name; d.mkdir(exist_ok=True); tif=d/"unit_cell.tif"; tifffile.imwrite(tif,(solid*255).astype(np.uint8),photometric="minisblack",compression="zlib")
                meta={"source":{"center_file":str(path.resolve()),"sha256":sha256(path),"chi":chi,"phi_folder":phi_folder,"index":cfg["index"],"N":len(cfg["centres"])},
                      "target":{"sample":a.target_sample,"target_solid_fraction":phi_target,"target_peak_k_rad_per_um":target["peak_k_rad_per_um"],"target_peak_length_nm":target["peak_structural_length_nm"]},
                      "peak_matching":{"basis":"spectral-density proxy S(q)|F(qR)|^2","q_peak_dimensionless":qpk,"scale_um_per_unit":scale,"physical_peak_k_rad_per_um":qpk/scale},
                      "periodic_cell":{"periodic_axes_original":["x","y","z"],"fdtd_periodic_axes":["x","z"],"finite_slab_axis":"y","cell_um_xyz":L.tolist(),"shape_zyx":list(map(int,solid.shape)),"voxel_nm_xyz":(pitch*1000).tolist(),"target_voxel_nm":a.target_voxel_nm,"solid_fraction":float(solid.mean()),"target_solid_fraction":phi_target,"sphere_radius_nm_analytic":1000*R_um,"boundary_wrapping":"minimum-image periodic distance"},
                      "fdtd":{"y_periods":a.y_periods,"slab_thickness_um":float(a.y_periods*L[1])}}
                mp=d/"metadata.json"; mp.write_text(json.dumps(meta,indent=2),encoding="utf-8")
                run=command("run",tif,mp,name,RI[a.target_sample],fdtd,a); preview=command("preview",tif,mp,name,RI[a.target_sample],fdtd,a)
                result=fdtd/f"{name}_yp{a.y_periods}_d{a.grid_dl_nm:g}_t{a.run_time_ps:g}"/"processed"/"spectra.csv"
                colour=f'python "{PIPELINE}" colour --calculated-spectrum "{result}" --colour-column R_unpolarized'
                run_lines.extend([run,colour]); preview_lines.append(preview)
                rows.append({"name":name,"chi":chi,"phi_folder":phi_folder,"target_phi":phi_target,"index":cfg["index"],"realized_fill":solid.mean(),"q_peak_dimensionless":qpk,"scale_um_per_unit":scale,"cell_um":L[0],"voxel_nm":pitch[0]*1000,"tif":str(tif)})
                print(f"Prepared {name}: realized phi={solid.mean():.6f}, cell={L[0]:.4f} um")
    pd.DataFrame(rows).to_csv(out/"periodic_cell_manifest.csv",index=False)
    write_bat(out/"periodic_preview_all.bat",preview_lines); write_bat(out/"periodic_run_and_colour_all.bat",run_lines)
    (out/"batch_metadata.json").write_text(json.dumps({"target":target,"selected_chi":selected_chis,"selected_phi":selected_phis,"fill_mode":a.fill_mode,"generated":len(rows)},indent=2),encoding="utf-8")
    print(f"Generated {len(rows)} cells and batches in {out}")

if __name__=="__main__": main()
