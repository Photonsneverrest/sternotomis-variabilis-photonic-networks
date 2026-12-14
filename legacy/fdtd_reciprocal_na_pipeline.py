#!/usr/bin/env python
"""Reciprocal finite-NA FDTD workflow for binary 3D networks.

Physics convention
------------------
* Input volumes are converted internally to TIFF-style (z, y, x), then to
  Tidy3D (x, y, z).
* Illumination is one normally incident TFSF mode propagating along -y.
* Ex and Ez are simulated separately and averaged for unpolarized spectra.
* A closed FieldProjectionAngleMonitor outside the TFSF box projects only the
  scattered field. Its +y cone yields reciprocal NA-limited reflectance.
* A closed FieldProjectionAngleMonitor inside the TFSF box and outside the
  sample projects total fields. Its -y cone yields reciprocal NA-limited
  transmittance.
* The angular grid covers the full sphere. Cone masks are defined geometrically
  from global spherical directions, so no assumption about theta being measured
  from y is made. Tidy3D theta is measured from global +z.

Inputs
------
* Direct binary TIFF: 0/1, 0/255, boolean, or any two-valued numeric array.
* Binary NPZ: automatic unique 3D array selection or explicit --npz-key.
* Composite: stretch an existing upper-half TIFF along y and concatenate it
  with an unscaled lower-half TIFF.
* Isotropic physical scaling: --geometry-scale multiplies the x, y, and z
  voxel spacings without resampling the binary array. This preserves topology
  and solid fraction while scaling every physical structural length.

Materials
---------
* fixed: constant real n for solid and fluid/background.
* tabulated: wavelength,n,k tables fitted to passive pole-residue models.
  Both solid and fluid may be tabulated independently.

Actions
-------
inspect, compose, preview, estimate, run, postprocess, compare, colour

Target: Tidy3D 2.12.x, Python 3.11.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
import tidy3d as td
from tidy3d import web

DEFAULT_ROOT = Path(
    r"C:\Users\SchwarzN\OneDrive - Université de Fribourg"
    r"\Institution\P6_Princeton"
)
DEFAULT_OUTPUT = DEFAULT_ROOT / "FDTD_Reciprocal_NA"
DEFAULT_COLOUR_SCRIPT = Path(
    r"C:\Users\SchwarzN\OneDrive - Université de Fribourg"
    r"\Institution\Other\Scripts_and_HowTo\Spectrum_ColorProps.py"
)
DEFAULT_ROSCH_MACADAM_CSV = Path(
    r"C:\Users\SchwarzN\OneDrive - Université de Fribourg"
    r"\Institution\P1_BraggSpericalPigments\Simulation"
    r"\Rosch_MacAdam_OptimalColours"
    r"\rosch_macadam_max_chroma_per_hue_1deg.csv"
)
POLARIZATIONS = ("x", "z")
FACE_NAMES = tuple(f"scatter_{axis}_{sign}" for axis in "xyz" for sign in ("plus", "minus"))
SPECTRAL_KEYS = (
    "r_na", "r_na_reference",
    "t_na", "t_na_absolute", "t_na_reference",
    "r_hemisphere", "r_hemisphere_reference",
    "t_hemisphere_total", "t_hemisphere_absolute", "t_hemisphere_reference",
    "q_back", "q_forward_scattered", "q_lateral", "q_total_scattered",
    "capture_fraction_r", "capture_fraction_t", "forward_aperture_ratio",
    "reference_leakage_fraction", "six_face_relative_difference",
)


@dataclass
class Config:
    voxel_x_um: float = 0.01
    voxel_y_um: float = 0.01
    voxel_z_um: float = 0.01
    grid_dl_um: float = 0.02
    run_time_s: float = 2e-12
    shutoff: float = 1e-6
    wavelength_min_um: float = 0.30
    wavelength_max_um: float = 0.90
    source_min_um: float = 0.25
    source_max_um: float = 1.00
    n_wavelengths: int = 241
    report_min_nm: float = 400.0
    report_max_nm: float = 800.0
    n_solid: float = 1.56
    n_fluid: float = 1.0
    n_environment: float = 1.0
    lateral_air_um: float = 0.85
    normal_air_um: float = 1.00
    tfsf_lateral_margin_um: float = 0.16
    tfsf_normal_margin_um: float = 0.42
    total_projection_margin_um: float = 0.08
    external_projection_margin_um: float = 0.20
    scattering_box_margin_um: float = 0.30
    incident_gap_um: float = 0.16
    transmission_gap_um: float = 0.16
    reflection_na: float = 0.90
    transmission_na: float = 0.80
    theta_step_deg: float = 2.0
    phi_step_deg: float = 4.0
    projection_distance_um: float = 10000.0
    projection_interval: int = 2


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("inspect", "compose", "preview", "estimate", "run", "postprocess", "compare", "colour"))

    inp = p.add_argument_group("geometry input")
    inp.add_argument("--input-tif", type=Path)
    inp.add_argument("--input-npz", type=Path)
    inp.add_argument("--npz-key")
    inp.add_argument("--npz-axis-order", choices=("xyz", "zyx"), default="xyz")
    inp.add_argument("--solid-value", default="auto", help="auto, nonzero, or explicit numeric value")
    inp.add_argument("--invert-phase", action="store_true")
    inp.add_argument("--upper-tif", type=Path)
    inp.add_argument("--lower-tif", type=Path)
    inp.add_argument("--scale-upper-y", type=float, default=1.0)
    inp.add_argument(
        "--geometry-scale",
        type=float,
        default=1.0,
        help=(
            "Isotropic physical scale factor applied to x, y, and z. "
            "The binary voxel array is not resampled; instead, all three "
            "physical voxel spacings are multiplied by this factor. For "
            "example, --geometry-scale 1.26 changes 10 nm voxels to 12.6 nm "
            "and enlarges every structural length and the full sample size "
            "by exactly 1.26 while preserving topology and solid fraction."
        ),
    )
    inp.add_argument("--upper-at", choices=("plus-y", "minus-y"), default="plus-y")
    inp.add_argument("--composite-name", default="upper_scaled_plus_lower.tif")

    mat = p.add_argument_group("materials")
    mat.add_argument("--solid-material", choices=("fixed", "tabulated"), default="fixed")
    mat.add_argument("--fluid-material", choices=("fixed", "tabulated"), default="fixed")
    mat.add_argument("--n-solid", type=float, default=1.56)
    mat.add_argument("--n-fluid", type=float, default=1.0)
    mat.add_argument("--n-environment", type=float, default=1.0, help=(
            "Real refractive index of the homogeneous external "
            "environment. Default is air, n=1.0. This is distinct "
            "from the fluid filling void voxels inside the structure."
        ),
    )
    mat.add_argument("--solid-nk-file", type=Path)
    mat.add_argument("--fluid-nk-file", type=Path)
    mat.add_argument("--nk-wavelength-unit", choices=("auto", "nm", "um"), default="auto")
    mat.add_argument("--nk-delimiter", default=None)
    mat.add_argument("--nk-skiprows", type=int, default=0)
    mat.add_argument("--fit-max-poles", type=int, default=6)
    mat.add_argument("--fit-tolerance", type=float, default=1e-3)

    sim = p.add_argument_group("simulation and projection")
    sim.add_argument("--sample-name", default="sample")
    sim.add_argument("--voxel-x-nm", type=float, default=10.0)
    sim.add_argument("--voxel-y-nm", type=float, default=10.0)
    sim.add_argument("--voxel-z-nm", type=float, default=10.0)
    sim.add_argument("--grid-dl-nm", type=float, default=20.0)
    sim.add_argument("--run-time-ps", type=float, default=2.0)
    sim.add_argument("--shutoff", type=float, default=1e-6)
    sim.add_argument("--wavelength-min-nm", type=float, default=300.0)
    sim.add_argument("--wavelength-max-nm", type=float, default=900.0)
    sim.add_argument("--source-min-nm", type=float, default=250.0)
    sim.add_argument("--source-max-nm", type=float, default=1000.0)
    sim.add_argument("--n-wavelengths", type=int, default=241)
    sim.add_argument("--report-min-nm", type=float, default=400.0)
    sim.add_argument("--report-max-nm", type=float, default=800.0)
    sim.add_argument("--reflection-na", type=float, default=0.90)
    sim.add_argument("--transmission-na", type=float, default=0.80)
    sim.add_argument("--theta-step-deg", type=float, default=2.0)
    sim.add_argument("--phi-step-deg", type=float, default=4.0)
    sim.add_argument("--projection-distance-um", type=float, default=10000.0)
    sim.add_argument("--projection-interval", type=int, default=2)
    sim.add_argument("--lateral-air-um", type=float, default=0.85)
    sim.add_argument("--normal-air-um", type=float, default=1.00)
    sim.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    sim.add_argument("--folder-name", default="Reciprocal_NA_FDTD")
    sim.add_argument("--yes-run", action="store_true")

    cmpg = p.add_argument_group("comparison and colour")
    cmpg.add_argument("--calculated-spectrum", type=Path)
    cmpg.add_argument("--calculated-column", default="r_na_unpolarized")
    cmpg.add_argument("--measured-spectrum", type=Path)
    cmpg.add_argument("--measured-wavelength-column", default="wavelength_nm")
    cmpg.add_argument("--measured-value-column", default="mean_reflectance")
    cmpg.add_argument("--measured-std-column", default="std_reflectance")
    cmpg.add_argument("--measured-percent", action="store_true")
    cmpg.add_argument("--comparison-min-nm", type=float)
    cmpg.add_argument("--comparison-max-nm", type=float)
    cmpg.add_argument("--colour-script", type=Path, default=DEFAULT_COLOUR_SCRIPT)
    cmpg.add_argument(
        "--rosch-macadam-csv",
        type=Path,
        default=DEFAULT_ROSCH_MACADAM_CSV,
        help=(
            "CSV containing hue_deg, a_smooth, b_smooth, "
            "L_smooth, and hex_smooth."
        ),
    )

    cmpg.add_argument(
        "--optimal-hue-step-deg",
        type=float,
        default=15.0,
        help=(
            "Hue spacing in degrees between plotted "
            "Rösch-MacAdam optimal colours."
        ),
    )

    cmpg.add_argument(
        "--colour-figure-dpi",
        type=int,
        default=250,
        help="Resolution of generated colour figures.",
    )
    cmpg.add_argument("--colour-column", default="r_na_unpolarized")
    cmpg.add_argument("--disable-colour-performance", action="store_true")
    return p


def validate(a):
    for name in ("voxel_x_nm", "voxel_y_nm", "voxel_z_nm", "grid_dl_nm", "run_time_ps", "scale_upper_y", "geometry_scale", "theta_step_deg", "phi_step_deg"):
        if getattr(a, name) <= 0:
            raise ValueError(f"--{name.replace('_','-')} must be positive")
    if not 0 < a.reflection_na <= 1:
        raise ValueError("--reflection-na must be in (0,1] for the present reciprocal air-side reflection model")
    if not 0 < a.transmission_na:
        raise ValueError("--transmission-na must be positive")
    if not a.wavelength_min_nm < a.wavelength_max_nm:
        raise ValueError("Invalid wavelength interval")
    if not a.source_min_nm < a.source_max_nm:
        raise ValueError("Invalid source interval")
    if not a.wavelength_min_nm <= a.report_min_nm < a.report_max_nm <= a.wavelength_max_nm:
        raise ValueError("Reporting interval must lie inside monitor interval")
    if a.solid_material == "tabulated" and not a.solid_nk_file:
        raise ValueError("--solid-material tabulated requires --solid-nk-file")
    if a.fluid_material == "tabulated" and not a.fluid_nk_file:
        raise ValueError("--fluid-material tabulated requires --fluid-nk-file")


def save_figure(fig, path, dpi=220):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    b = BytesIO(); fig.savefig(b, format="png", dpi=dpi, bbox_inches="tight")
    path.write_bytes(b.getvalue()); b.close()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def json_scalar(v):
    if isinstance(v, (np.bool_, bool)): return bool(v)
    if isinstance(v, (np.integer, int)): return int(v)
    if isinstance(v, (np.floating, float)): return float(v)
    return str(v)


def normalize_binary(array, solid_value):
    if array.ndim != 3:
        raise ValueError(f"Expected a 3D array, got {array.shape}")
    if np.issubdtype(array.dtype, np.floating) and np.any(~np.isfinite(array)):
        raise ValueError("Volume contains NaN or infinity")
    values = np.unique(array)
    if solid_value == "auto":
        if values.size != 2:
            raise ValueError(f"Auto binarization requires exactly two values, found {values[:20]}")
        chosen = values[-1]; mask = array == chosen
    elif solid_value == "nonzero":
        chosen = "nonzero"; mask = array != 0
    else:
        chosen = float(solid_value); mask = np.isclose(array, chosen)
        if not np.any(mask): raise ValueError(f"Solid value {chosen} is absent")
    return np.ascontiguousarray(mask, dtype=np.uint8), {
        "unique_values": [json_scalar(x) for x in values[:20]],
        "number_of_unique_values": int(values.size), "chosen_solid_value": json_scalar(chosen)
    }


def read_tif(path, solid_value, invert=False):
    path = Path(path).resolve()
    if not path.exists(): raise FileNotFoundError(path)
    raw = np.asarray(tifffile.imread(path))
    mask, info = normalize_binary(raw, solid_value)
    if invert: mask = 1 - mask
    return mask, {**info, "path": str(path), "sha256": sha256(path), "input_order": "zyx", "shape_zyx": list(mask.shape), "solid_fraction": float(mask.mean()), "invert_phase": invert}


def inspect_npz(path):
    path = Path(path).resolve(); output = {"path": str(path), "sha256": sha256(path), "arrays": {}}
    with np.load(path, allow_pickle=False) as arc:
        for key in arc.files:
            x = np.asarray(arc[key]); entry = {"shape": list(x.shape), "ndim": x.ndim, "dtype": str(x.dtype)}
            if x.size and (np.issubdtype(x.dtype, np.number) or x.dtype == np.bool_):
                u = np.unique(x); entry.update(minimum=json_scalar(np.min(x)), maximum=json_scalar(np.max(x)), number_of_unique_values=int(u.size))
                if u.size <= 16: entry["unique_values"] = [json_scalar(v) for v in u]
            output["arrays"][key] = entry
    return output


def read_npz(path, key, axis_order, solid_value, invert=False):
    path = Path(path).resolve()
    with np.load(path, allow_pickle=False) as arc:
        if key is None:
            candidates = [k for k in arc.files if np.asarray(arc[k]).ndim == 3]
            binary = [k for k in candidates if np.asarray(arc[k]).dtype == np.bool_ or np.unique(arc[k]).size == 2]
            pool = binary or candidates
            if len(pool) != 1: raise ValueError(f"Cannot select NPZ array uniquely: {pool}; use --npz-key")
            key = pool[0]
        if key not in arc.files: raise KeyError(f"{key} not in {arc.files}")
        raw = np.asarray(arc[key])
    mask, info = normalize_binary(raw, solid_value)
    if invert: mask = 1 - mask
    zyx = np.transpose(mask, (2,1,0)) if axis_order == "xyz" else mask
    return np.ascontiguousarray(zyx), {**info, "path": str(path), "sha256": sha256(path), "npz_key": key, "input_order": axis_order, "shape_zyx": list(zyx.shape), "solid_fraction": float(zyx.mean()), "invert_phase": invert}


def scale_y_nearest(zyx, factor):
    old = zyx.shape[1]; new = max(1, int(round(old * factor)))
    idx = np.clip(np.round(np.linspace(0, old - 1, new)).astype(int), 0, old - 1)
    return np.take(zyx, idx, axis=1)


def compose(a):
    if not a.upper_tif or not a.lower_tif: raise ValueError("compose requires --upper-tif and --lower-tif")
    upper, ui = read_tif(a.upper_tif, a.solid_value); lower, li = read_tif(a.lower_tif, a.solid_value)
    if upper.shape[0] != lower.shape[0] or upper.shape[2] != lower.shape[2]:
        raise ValueError(f"Upper/lower z and x must match: {upper.shape}, {lower.shape}")
    scaled = scale_y_nearest(upper, a.scale_upper_y)
    combined = np.concatenate((scaled, lower) if a.upper_at == "plus-y" else (lower, scaled), axis=1) # ?order of concatenation is y-axis correct?
    folder = a.output_root / "composites"; folder.mkdir(parents=True, exist_ok=True)
    name = Path(a.composite_name); name = name if name.suffix.lower() in (".tif", ".tiff") else name.with_suffix(".tif")
    dest = folder / name.name; tifffile.imwrite(dest, (combined * 255).astype(np.uint8), photometric="minisblack")
    meta = {"upper": ui, "lower": li, "scale_upper_y": a.scale_upper_y, "upper_at": a.upper_at, "scaled_upper_shape_zyx": list(scaled.shape), "combined_shape_zyx": list(combined.shape), "output": str(dest)}
    dest.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2)); return dest


def resolve_geometry(a):
    if a.input_tif: return (*read_tif(a.input_tif, a.solid_value, a.invert_phase), a.input_tif.resolve())
    if a.input_npz: return (*read_npz(a.input_npz, a.npz_key, a.npz_axis_order, a.solid_value, a.invert_phase), a.input_npz.resolve())
    if a.upper_tif and a.lower_tif:
        path = compose(a); return (*read_tif(path, "auto", a.invert_phase), path)
    raise ValueError("Provide --input-tif, --input-npz, or upper/lower TIFFs")


def numeric_nk(path, a):
    path = Path(path).resolve()
    try: raw = np.loadtxt(path, skiprows=a.nk_skiprows, delimiter=a.nk_delimiter)
    except ValueError:
        raw = np.genfromtxt(path, skip_header=a.nk_skiprows, delimiter=a.nk_delimiter, comments="#", invalid_raise=False)
        if raw.ndim == 1: raw = raw[None,:]
        raw = raw[np.all(np.isfinite(raw), axis=1)]
    if raw.ndim == 1: raw = raw[None,:]
    if raw.shape[1] < 2: raise ValueError(f"Need wavelength,n[,k] in {path}")
    wl = raw[:,0].astype(float); wl = wl/1000 if a.nk_wavelength_unit == "nm" or (a.nk_wavelength_unit == "auto" and np.nanmedian(wl)>10) else wl
    n = raw[:,1].astype(float); k = raw[:,2].astype(float) if raw.shape[1] >= 3 else np.zeros_like(n)
    valid = np.isfinite(wl+n+k) & (wl >= a.wavelength_min_nm/1000) & (wl <= a.wavelength_max_nm/1000)
    wl,n,k = wl[valid],n[valid],k[valid]; order=np.argsort(wl); wl,n,k=wl[order],n[order],k[order]
    if len(wl)<5: raise ValueError(f"Too few n,k rows in monitor range for {path}")
    if np.any(k < -1e-12): raise ValueError(f"Negative k in passive material table {path}")
    return path,wl,n,k


def make_material(kind, n_fixed, nk_path, label, a, fit_dir):
    if kind == "fixed": return td.Medium(permittivity=n_fixed**2, name=f"{label}_n_{n_fixed:.4f}"), {"mode":"fixed","n":n_fixed}
    from tidy3d.plugins.dispersion import FastDispersionFitter
    path,wl,n,k = numeric_nk(nk_path,a); fitter=FastDispersionFitter(wvl_um=wl,n_data=n,k_data=k)
    result=fitter.fit(max_num_poles=a.fit_max_poles,tolerance_rms=a.fit_tolerance)
    medium,rms=(result[0],float(result[1])) if isinstance(result,tuple) else (result,None)
    dest=fit_dir/label; dest.mkdir(parents=True,exist_ok=True); medium.to_file(dest/"medium.json")
    nkfit=np.sqrt(np.asarray(medium.eps_model(td.C_0/wl)))
    with (dest/"fit.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(["wavelength_nm","n_data","k_data","n_fit","k_fit"]); w.writerows(zip(1000*wl,n,k,np.real(nkfit),np.imag(nkfit)))
    fig,ax=plt.subplots(2,1,figsize=(7,7),sharex=True); ax[0].plot(1000*wl,n,"k."); ax[0].plot(1000*wl,np.real(nkfit)); ax[1].plot(1000*wl,k,"k."); ax[1].plot(1000*wl,np.imag(nkfit)); ax[0].set_ylabel("n"); ax[1].set_ylabel("k"); ax[1].set_xlabel("Wavelength (nm)"); fig.tight_layout(); save_figure(fig,dest/"fit.png"); plt.close(fig)
    return medium,{"mode":"tabulated","file":str(path),"rms":rms,"max_poles":a.fit_max_poles}


def coords(n,dl): return (np.arange(n)-(n-1)/2)*dl


def base_eps_inf(medium):
    """Return nondispersive epsilon or PoleResidue epsilon-infinity safely."""
    if hasattr(medium, "eps_inf"):
        return float(medium.eps_inf)
    if hasattr(medium, "permittivity"):
        return float(medium.permittivity)
    raise TypeError(f"Unsupported isotropic medium type: {type(medium).__name__}")


def custom_two_phase(mask_xyz,cfg,solid,fluid):
    c={"x":coords(mask_xyz.shape[0],cfg.voxel_x_um),"y":coords(mask_xyz.shape[1],cfg.voxel_y_um),"z":coords(mask_xyz.shape[2],cfg.voxel_z_um)}
    m=mask_xyz.astype(np.float32); eps_s=base_eps_inf(solid); eps_f=base_eps_inf(fluid)
    eps=eps_f+(eps_s-eps_f)*m; poles=[]
    for medium,phase in ((fluid,1-m),(solid,m)):
        for pa,pc in getattr(medium,"poles",()):
            poles.append((td.SpatialDataArray(np.full(m.shape,pa,dtype=np.complex64),coords=c),td.SpatialDataArray((phase*pc).astype(np.complex64),coords=c)))
    eps_da=td.SpatialDataArray(eps.astype(np.float32),coords=c)
    if poles: return td.CustomPoleResidue(eps_inf=eps_da,poles=tuple(poles),interp_method="nearest",subpixel=False,name="two_phase_dispersive")
    return td.CustomMedium(permittivity=eps_da,interp_method="nearest",subpixel=False,name="two_phase_fixed")


def structure_from_mask(mask_zyx,cfg,solid,fluid):
    xyz=np.ascontiguousarray(np.transpose(mask_zyx,(2,1,0))); size=(xyz.shape[0]*cfg.voxel_x_um,xyz.shape[1]*cfg.voxel_y_um,xyz.shape[2]*cfg.voxel_z_um)
    return td.Structure(geometry=td.Box(center=(0,0,0),size=size),medium=custom_two_phase(xyz,cfg,solid,fluid),name="two_phase_network"),size


def angle_grid(cfg):
    theta=np.deg2rad(np.arange(0,180+0.5*cfg.theta_step_deg,cfg.theta_step_deg)); phi=np.deg2rad(np.arange(0,360,cfg.phi_step_deg)); return theta,phi


def make_sim(structure, size, cfg, pol, environment):
    """Build reciprocal normal-incidence simulation with air outside.

    The pore fluid exists only inside the finite voxel structure. Reflection is
    projected from a closed scattered-field box outside TFSF. Transmission is
    projected from an open x-z total-field plane below the sample, inside TFSF.
    """
    lx, ly, lz = size
    sim_size = (lx + 2*cfg.lateral_air_um, ly + 2*cfg.normal_air_um, lz + 2*cfg.lateral_air_um)
    tfsf_size = (lx + 2*cfg.tfsf_lateral_margin_um, ly + 2*cfg.tfsf_normal_margin_um, lz + 2*cfg.tfsf_lateral_margin_um)
    external_box = tuple(v + 2*cfg.external_projection_margin_um for v in tfsf_size)
    flux_box = tuple(v + 2*cfg.scattering_box_margin_um for v in tfsf_size)
    if not all(size[i] < tfsf_size[i] < external_box[i] < flux_box[i] < sim_size[i] for i in range(3)):
        raise ValueError(
            "Required nesting sample < TFSF < external projection < flux box < simulation failed. "
            f"sample={size}, TFSF={tfsf_size}, projection={external_box}, flux={flux_box}, simulation={sim_size}"
        )

    wl = np.linspace(cfg.wavelength_min_um, cfg.wavelength_max_um, cfg.n_wavelengths)
    freqs = np.sort(td.C_0 / wl)
    fmin = td.C_0 / cfg.source_max_um
    fmax = td.C_0 / cfg.source_min_um
    source = td.TFSF(
        center=(0,0,0), size=tfsf_size,
        source_time=td.GaussianPulse(freq0=.5*(fmin+fmax), fwidth=fmax-fmin),
        injection_axis=1, direction="-", pol_angle=0.0 if pol=="x" else np.pi/2,
        angle_theta=0.0, angle_phi=0.0, name=f"tfsf_E{pol}_minus_y",
    )

    incident_y = ly/2 + cfg.incident_gap_um
    forward_y = -ly/2 - cfg.transmission_gap_um
    if not (-tfsf_size[1]/2 < forward_y < -ly/2):
        raise ValueError("Transmission plane must be below the sample and inside TFSF.")
    if not (ly/2 < incident_y < tfsf_size[1]/2):
        raise ValueError("Incident aperture must be above the sample and inside TFSF.")

    theta_full, phi_full = angle_grid(cfg)
    # For an open plane with normal_dir='-', every observation point must lie
    # strictly on the -y side. Half-step offsets exclude the y=0 boundaries
    # and spherical poles that triggered Tidy3D's backward-projection warning.
    theta_transmission = np.deg2rad(np.arange(
        0.5*cfg.theta_step_deg, 180.0, cfg.theta_step_deg, dtype=float
    ))
    phi_transmission = np.deg2rad(np.arange(
        180.0 + 0.5*cfg.phi_step_deg, 360.0, cfg.phi_step_deg, dtype=float
    ))
    interval = (cfg.projection_interval,)*3
    reflection_projection = dict(
        freqs=freqs, theta=theta_full, phi=phi_full,
        proj_distance=cfg.projection_distance_um, far_field_approx=True,
        custom_origin=(0,0,0), interval_space=interval, medium=environment,
    )
    transmission_projection = dict(
        freqs=freqs, theta=theta_transmission, phi=phi_transmission,
        proj_distance=cfg.projection_distance_um, far_field_approx=True,
        custom_origin=(0,forward_y,0), interval_space=interval, medium=environment,
    )
    monitors = [
        td.FieldProjectionAngleMonitor(
            center=(0,0,0), size=external_box,
            name="angular_scattered_external", **reflection_projection,
        ),
        td.FieldProjectionAngleMonitor(
            center=(0,forward_y,0), size=(tfsf_size[0],0.0,tfsf_size[2]),
            normal_dir="-", window_size=(0.05,0.05),
            name="angular_total_transmission_plane", **transmission_projection,
        ),
        td.FluxMonitor(center=(0,incident_y,0), size=(tfsf_size[0],0,tfsf_size[2]), freqs=freqs, normal_dir="+", name="incident_aperture"),
        td.FluxMonitor(center=(0,forward_y,0), size=(tfsf_size[0],0,tfsf_size[2]), freqs=freqs, normal_dir="-", name="forward_aperture"),
    ]
    bx, by, bz = (v/2 for v in flux_box)
    face_specs = (
        ((bx,0,0),(0,flux_box[1],flux_box[2]),"+","scatter_x_plus"),
        ((-bx,0,0),(0,flux_box[1],flux_box[2]),"-","scatter_x_minus"),
        ((0,by,0),(flux_box[0],0,flux_box[2]),"+","scatter_y_plus"),
        ((0,-by,0),(flux_box[0],0,flux_box[2]),"-","scatter_y_minus"),
        ((0,0,bz),(flux_box[0],flux_box[1],0),"+","scatter_z_plus"),
        ((0,0,-bz),(flux_box[0],flux_box[1],0),"-","scatter_z_minus"),
    )
    for center, monitor_size, normal, name in face_specs:
        monitors.append(td.FluxMonitor(center=center,size=monitor_size,freqs=freqs,normal_dir=normal,name=name))
    monitors.append(td.FluxMonitor(center=(0,0,0),size=flux_box,freqs=freqs,name="scatter_box_3d"))
    return td.Simulation(
        center=(0,0,0), size=sim_size, medium=environment,
        grid_spec=td.GridSpec.uniform(dl=cfg.grid_dl_um),
        structures=[] if structure is None else [structure], sources=[source], monitors=monitors,
        boundary_spec=td.BoundarySpec.all_sides(td.PML(num_layers=12)),
        run_time=cfg.run_time_s, shutoff=cfg.shutoff,
    )


def flux(data,name): return np.asarray(data[name].flux,float)


def angular_power(data):
    """Return theta, phi, frequency and outward dP/dOmega using projected fields."""
    theta=np.asarray(data.theta,float); phi=np.asarray(data.phi,float); freq=np.asarray(data.f,float); r=float(np.atleast_1d(data.r)[0])
    et=np.asarray(data.Etheta.isel(r=0)); ep=np.asarray(data.Ephi.isel(r=0)); ht=np.asarray(data.Htheta.isel(r=0)); hp=np.asarray(data.Hphi.isel(r=0))
    # Expected dimensions after r selection: theta, phi, f.
    dp=.5*np.real(et*np.conj(hp)-ep*np.conj(ht))*r*r
    return theta,phi,freq,dp


def integrate_cone(theta, phi, dp, axis_sign, na, n_medium):
    if np.any(n_medium < na):
        raise ValueError(f"NA={na} exceeds projection-medium refractive index at one or more wavelengths")
    th = theta[:,None,None]
    ph = phi[None,:,None]
    uy = np.sin(th)*np.sin(ph)
    if axis_sign == "+y":
        axis_cos = uy
    elif axis_sign == "-y":
        axis_cos = -uy
    else:
        raise ValueError("axis_sign must be '+y' or '-y'")
    cos_limit = np.sqrt(1-(na/n_medium)**2)[None,None,:]
    mask = axis_cos >= cos_limit
    integrand = np.where(mask,dp,0.0)*np.sin(th)
    dth = float(np.median(np.diff(theta)))
    dph = float(np.median(np.diff(phi)))
    return np.sum(integrand,axis=(0,1))*dth*dph


def hemisphere(theta, phi, dp, axis_sign):
    th = theta[:,None,None]
    ph = phi[None,:,None]
    uy = np.sin(th)*np.sin(ph)
    if axis_sign == "+y":
        mask = uy >= 0.0
    elif axis_sign == "-y":
        mask = uy <= 0.0
    else:
        raise ValueError("axis_sign must be '+y' or '-y'")
    integrand = np.where(mask,dp,0.0)*np.sin(th)
    dth = float(np.median(np.diff(theta)))
    dph = float(np.median(np.diff(phi)))
    return np.sum(integrand,axis=(0,1))*dth*dph


def medium_n(medium,freq): return np.maximum(np.real(np.sqrt(np.asarray(medium.eps_model(freq)))),1e-9)


def process_pol(
    ref_path,
    sample_path,
    out,
    label,
    pol,
    cfg,
):
    """
    Process one linear polarization.

    Primary definitions
    -------------------
    Reflection:
        Sample scattered angular power minus empty-reference
        scattered angular power, normalized by incident power.

    Transmission:
        Sample total-field angular power divided by the
        corresponding empty-air reference angular power.

    The simulation environment is assumed to be air. The fluid
    material is assigned only to void voxels inside the finite
    structure box.
    """

    ref = td.SimulationData.from_file(
        ref_path
    )

    dat = td.SimulationData.from_file(
        sample_path
    )

    # ----------------------------------------------------------
    # Frequency grids and incident normalization
    # ----------------------------------------------------------

    freq = np.asarray(
        dat["incident_aperture"].flux.f,
        dtype=float,
    )

    ref_freq = np.asarray(
        ref["incident_aperture"].flux.f,
        dtype=float,
    )

    if not np.allclose(
        freq,
        ref_freq,
        rtol=1e-12,
        atol=0.0,
    ):
        raise RuntimeError(
            "Reference/sample frequency grids differ."
        )

    incident = np.abs(
        flux(
            ref,
            "incident_aperture",
        )
    )

    if np.any(
        ~np.isfinite(incident)
    ):
        raise RuntimeError(
            "Incident reference power contains "
            "non-finite values."
        )

    if np.nanmin(incident) <= 1e-20:
        raise RuntimeError(
            "Incident reference power is zero or too small."
        )

    # The surrounding simulation medium must be air or the
    # explicitly selected external environment, not the pore fluid.
    environment = dat.simulation.medium

    nmed = medium_n(
        environment,
        freq,
    )

    # ----------------------------------------------------------
    # Angular projections
    # ----------------------------------------------------------

    (
        theta_r,
        phi_r,
        freq_r,
        dpr_sample,
    ) = angular_power(
        dat[
            "angular_scattered_external"
        ]
    )

    (
        theta_r_ref,
        phi_r_ref,
        freq_r_ref,
        dpr_ref,
    ) = angular_power(
        ref[
            "angular_scattered_external"
        ]
    )

    (
        theta_t,
        phi_t,
        freq_t,
        dpt_sample,
    ) = angular_power(
        dat[
            "angular_total_transmission_plane"
        ]
    )

    (
        theta_t_ref,
        phi_t_ref,
        freq_t_ref,
        dpt_ref,
    ) = angular_power(
        ref[
            "angular_total_transmission_plane"
        ]
    )

    for name, angular_freq in (
        (
            "sample reflection",
            freq_r,
        ),
        (
            "reference reflection",
            freq_r_ref,
        ),
        (
            "sample transmission",
            freq_t,
        ),
        (
            "reference transmission",
            freq_t_ref,
        ),
    ):
        if not np.allclose(
            freq,
            angular_freq,
            rtol=1e-12,
            atol=0.0,
        ):
            raise RuntimeError(
                f"{name} frequency grid differs "
                "from the flux-monitor grid."
            )

    if not np.allclose(
        theta_r,
        theta_r_ref,
    ):
        raise RuntimeError(
            "Sample/reference reflection theta grids differ."
        )

    if not np.allclose(
        phi_r,
        phi_r_ref,
    ):
        raise RuntimeError(
            "Sample/reference reflection phi grids differ."
        )

    if not np.allclose(
        theta_t,
        theta_t_ref,
    ):
        raise RuntimeError(
            "Sample/reference transmission theta grids differ."
        )

    if not np.allclose(
        phi_t,
        phi_t_ref,
    ):
        raise RuntimeError(
            "Sample/reference transmission phi grids differ."
        )

    # ----------------------------------------------------------
    # Reflection
    # ----------------------------------------------------------

    # Diagnostic power subtraction. The empty-reference scattered
    # signal should be nearly zero. If it is not, investigate TFSF
    # leakage rather than relying on this correction.
    dpr_corrected = (
        dpr_sample
        - dpr_ref
    )

    sample_r_cone_power = (
        integrate_cone(
            theta_r,
            phi_r,
            dpr_corrected,
            "+y",
            cfg.reflection_na,
            nmed,
        )
    )

    reference_r_cone_power = (
        integrate_cone(
            theta_r_ref,
            phi_r_ref,
            dpr_ref,
            "+y",
            cfg.reflection_na,
            nmed,
        )
    )

    sample_r_hemisphere_power = (
        hemisphere(
            theta_r,
            phi_r,
            dpr_corrected,
            "+y",
        )
    )

    reference_r_hemisphere_power = (
        hemisphere(
            theta_r_ref,
            phi_r_ref,
            dpr_ref,
            "+y",
        )
    )

    rna = (
        sample_r_cone_power
        / incident
    )

    rna_reference = (
        reference_r_cone_power
        / incident
    )

    rhem = (
        sample_r_hemisphere_power
        / incident
    )

    rhem_reference = (
        reference_r_hemisphere_power
        / incident
    )

    capture_fraction_r = (
        sample_r_cone_power
        / np.maximum(
            sample_r_hemisphere_power,
            1e-30,
        )
    )

    # ----------------------------------------------------------
    # Transmission
    # ----------------------------------------------------------

    sample_t_cone_power = (
        integrate_cone(
            theta_t,
            phi_t,
            dpt_sample,
            "-y",
            cfg.transmission_na,
            nmed,
        )
    )

    reference_t_cone_power = (
        integrate_cone(
            theta_t_ref,
            phi_t_ref,
            dpt_ref,
            "-y",
            cfg.transmission_na,
            nmed,
        )
    )

    reference_t_cone_over_incident = reference_t_cone_power / incident
    if np.any(~np.isfinite(reference_t_cone_over_incident)):
        raise RuntimeError("Angular transmission reference contains non-finite values.")
    if np.nanmin(reference_t_cone_over_incident) < 1e-4:
        raise RuntimeError(
            "Angular transmission reference is too small. Check the open-plane "
            "normal direction, position, size, and source spectral support. "
            f"Minimum reference cone / incident = {np.nanmin(reference_t_cone_over_incident):.3e}."
        )
    print(
        f"E{pol} transmission reference / incident: "
        f"min={np.nanmin(reference_t_cone_over_incident):.6g}, "
        f"median={np.nanmedian(reference_t_cone_over_incident):.6g}, "
        f"max={np.nanmax(reference_t_cone_over_incident):.6g}"
    )

    sample_t_hemisphere_power = (
        hemisphere(
            theta_t,
            phi_t,
            dpt_sample,
            "-y",
        )
    )

    reference_t_hemisphere_power = (
        hemisphere(
            theta_t_ref,
            phi_t_ref,
            dpt_ref,
            "-y",
        )
    )

    # Absolute projected quantities, retained as diagnostics.
    tna_absolute = (
        sample_t_cone_power
        / incident
    )

    tna_reference = (
        reference_t_cone_power
        / incident
    )

    them_absolute = (
        sample_t_hemisphere_power
        / incident
    )

    them_reference = (
        reference_t_hemisphere_power
        / incident
    )

    # Primary sample transmission relative to the matching
    # empty-air optical setup.
    tna = (
        sample_t_cone_power
        / np.maximum(
            reference_t_cone_power,
            1e-30,
        )
    )

    them = (
        sample_t_hemisphere_power
        / np.maximum(
            reference_t_hemisphere_power,
            1e-30,
        )
    )

    capture_fraction_t = (
        sample_t_cone_power
        / np.maximum(
            sample_t_hemisphere_power,
            1e-30,
        )
    )

    # ----------------------------------------------------------
    # Original flux-box diagnostics
    # ----------------------------------------------------------

    ref_faces = {
        name: flux(
            ref,
            name,
        )
        for name in FACE_NAMES
    }

    source = dat.simulation.sources[0]

    source_area = float(
        source.size[0]
        * source.size[2]
    )

    intensity = (
        incident
        / source_area
    )

    vals = {
        name: (
            flux(
                dat,
                name,
            )
            - ref_faces[name]
        )
        / intensity
        for name in FACE_NAMES
    }

    sigma_back = (
        vals[
            "scatter_y_plus"
        ]
    )

    sigma_forward = (
        vals[
            "scatter_y_minus"
        ]
    )

    sigma_lateral = (
        vals[
            "scatter_x_plus"
        ]
        + vals[
            "scatter_x_minus"
        ]
        + vals[
            "scatter_z_plus"
        ]
        + vals[
            "scatter_z_minus"
        ]
    )

    sigma_total = (
        flux(
            dat,
            "scatter_box_3d",
        )
        - flux(
            ref,
            "scatter_box_3d",
        )
    ) / intensity

    sample_structure = (
        dat.simulation.structures[0]
    )

    object_size = (
        sample_structure.geometry.size
    )

    projected_area = float(
        object_size[0]
        * object_size[2]
    )

    sigma_six = (
        sigma_back
        + sigma_forward
        + sigma_lateral
    )

    six_difference = (
        np.abs(
            sigma_six
            - sigma_total
        )
        / np.maximum(
            np.abs(
                sigma_total
            ),
            1e-12,
        )
    )

    reference_leakage = (
        sum(
            np.abs(value)
            for value
            in ref_faces.values()
        )
        / incident
    )

    forward_aperture = (
        np.abs(
            flux(
                dat,
                "forward_aperture",
            )
        )
        / incident
    )

    arrays = {
        "r_na": rna,
        "r_na_reference": (
            rna_reference
        ),
        "t_na": tna,
        "t_na_absolute": (
            tna_absolute
        ),
        "t_na_reference": (
            tna_reference
        ),
        "r_hemisphere": rhem,
        "r_hemisphere_reference": (
            rhem_reference
        ),
        "t_hemisphere_total": them,
        "t_hemisphere_absolute": (
            them_absolute
        ),
        "t_hemisphere_reference": (
            them_reference
        ),
        "q_back": (
            sigma_back
            / projected_area
        ),
        "q_forward_scattered": (
            sigma_forward
            / projected_area
        ),
        "q_lateral": (
            sigma_lateral
            / projected_area
        ),
        "q_total_scattered": (
            sigma_total
            / projected_area
        ),
        "capture_fraction_r": (
            capture_fraction_r
        ),
        "capture_fraction_t": (
            capture_fraction_t
        ),
        "forward_aperture_ratio": (
            forward_aperture
        ),
        "reference_leakage_fraction": (
            reference_leakage
        ),
        "six_face_relative_difference": (
            six_difference
        ),
    }

    # ----------------------------------------------------------
    # Sort by increasing wavelength and export
    # ----------------------------------------------------------

    wavelength_nm = (
        1000
        * td.C_0
        / freq
    )

    order = np.argsort(
        wavelength_nm
    )

    wavelength_nm = (
        wavelength_nm[order]
    )

    arrays = {
        key: np.asarray(
            value,
            dtype=float,
        )[order]
        for key, value
        in arrays.items()
    }

    out = Path(out)

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = (
        out
        / f"E{pol}.csv"
    )

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(
            file
        )

        writer.writerow(
            [
                "wavelength_nm",
                *SPECTRAL_KEYS,
            ]
        )

        writer.writerows(
            zip(
                wavelength_nm,
                *[
                    arrays[key]
                    for key
                    in SPECTRAL_KEYS
                ],
            )
        )

    return (
        path,
        wavelength_nm,
        arrays,
    )


def load_csv(path):
    d=np.genfromtxt(path,delimiter=",",names=True,encoding="utf-8-sig"); return {n:np.atleast_1d(np.asarray(d[n],float)) for n in d.dtype.names}


def average_pols(pa,pb,out,label,cfg):
    a=load_csv(pa); b=load_csv(pb); wl=a["wavelength_nm"]; avg={k:.5*(a[k]+b[k]) for k in SPECTRAL_KEYS}; diff={k:a[k]-b[k] for k in SPECTRAL_KEYS}; path=out/"spectra.csv"
    header=["wavelength_nm"]
    for k in SPECTRAL_KEYS: header += [f"{k}_Ex",f"{k}_Ez",f"{k}_unpolarized",f"{k}_Ex_minus_Ez"]
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(header)
        for i in range(len(wl)):
            row=[wl[i]]
            for k in SPECTRAL_KEYS: row += [a[k][i],b[k][i],avg[k][i],diff[k][i]]
            w.writerow(row)
    fig,ax=plt.subplots(2,1,figsize=(9,8),sharex=True); ax[0].plot(wl,a["r_na"],label="R NA, Ex"); ax[0].plot(wl,b["r_na"],label="R NA, Ez"); ax[0].plot(wl,avg["r_na"],"k",lw=2.3,label="R NA, unpolarized"); ax[0].set_ylabel("Reciprocal NA reflectance"); ax[0].legend(); ax[0].grid(alpha=.25); ax[1].plot(wl,avg["t_na"],label="T NA"); ax[1].plot(wl,avg["r_hemisphere"],"--",label="R hemisphere"); ax[1].plot(wl,avg["t_hemisphere_total"],":",label="T hemisphere"); ax[1].set(xlabel="Wavelength (nm)",ylabel="Efficiency"); ax[1].legend(); ax[1].grid(alpha=.25); fig.suptitle(label); fig.tight_layout(); save_figure(fig,out/"spectra.png"); plt.close(fig)
    return path,wl,avg


def compare(a):
    if not a.calculated_spectrum or not a.measured_spectrum: raise ValueError("compare requires --calculated-spectrum and --measured-spectrum")
    c=load_csv(a.calculated_spectrum); m=load_csv(a.measured_spectrum); cc=a.calculated_column
    if cc not in c: raise KeyError(f"Calculated column {cc} absent; choices={list(c)}")
    for name in (a.measured_wavelength_column,a.measured_value_column):
        if name not in m: raise KeyError(f"Measured column {name} absent; choices={list(m)}")
    wl=c["wavelength_nm"]; sim=c[cc]; mw=m[a.measured_wavelength_column]; meas=m[a.measured_value_column]/(100 if a.measured_percent else 1); sd=m.get(a.measured_std_column); sd=None if sd is None else sd/(100 if a.measured_percent else 1)
    valid=np.isfinite(mw)&np.isfinite(meas); mw,meas=mw[valid],meas[valid]; sd=None if sd is None else sd[valid]; order=np.argsort(mw); mw,meas=mw[order],meas[order]; sd=None if sd is None else sd[order]
    lo=max(wl.min(),mw.min(),a.comparison_min_nm if a.comparison_min_nm is not None else wl.min()); hi=min(wl.max(),mw.max(),a.comparison_max_nm if a.comparison_max_nm is not None else wl.max()); mask=(wl>=lo)&(wl<=hi)&np.isfinite(sim); interp=np.interp(wl[mask],mw,meas); s=sim[mask]; scale=np.dot(s,interp)/np.dot(s,s); rmse=float(np.sqrt(np.mean((s-interp)**2))); srmse=float(np.sqrt(np.mean((scale*s-interp)**2))); corr=float(np.corrcoef(s,interp)[0,1]); out=a.calculated_spectrum.resolve().parent
    fig,ax=plt.subplots(figsize=(9,5.5));
    if sd is not None: ax.fill_between(mw,meas-sd,meas+sd,color=".8",alpha=.5,label="measured ± SD")
    ax.plot(mw,meas,"k",lw=2,label="measured"); ax.plot(wl,sim,lw=2,label=cc); ax.plot(wl,scale*sim,"--",lw=2,label=f"scaled simulation ({scale:.3g}×)"); ax.axvspan(lo,hi,alpha=.06); ax.set(xlabel="Wavelength (nm)",ylabel="Signal",title=f"Measured vs {cc}"); ax.set_xlim((lo,hi)); ax.set_ylim((-0.05,interp[np.argmax(interp)]+sd[np.argmax(interp)]if sd is not None else interp[np.argmax(interp)])); ax.legend(); ax.grid(alpha=.25); fig.tight_layout(); save_figure(fig,out/f"comparison_{cc}.png"); plt.close(fig)
    metrics={"calculated_column":cc,"interval_nm":[float(lo),float(hi)],"raw_rmse":rmse,"best_zero_intercept_scale":float(scale),"scaled_rmse":srmse,"pearson_correlation":corr,"simulated_peak_nm":float(wl[mask][np.argmax(s)]),"measured_peak_nm":float(wl[mask][np.argmax(interp)])}; (out/f"comparison_{cc}.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8"); print(json.dumps(metrics,indent=2))

def display_rgb_from_colour_result(
    colour_result,
):
    """
    Extract calculated sRGB and make it safe for display.

    The colour-science conversion can return values slightly
    below zero or above one for out-of-gamut colours. Clipping
    is needed for an on-screen colour patch, but the original
    unclipped values remain preserved in the JSON output.
    """

    if "sRGB" not in colour_result:
        raise KeyError(
            "Colour result does not contain an 'sRGB' section."
        )

    rgb_data = colour_result["sRGB"]

    required = (
        "r",
        "g",
        "b",
    )

    missing = [
        key
        for key in required
        if key not in rgb_data
    ]

    if missing:
        raise KeyError(
            "Missing sRGB value(s): "
            f"{missing}"
        )

    rgb_unclipped = np.array(
        [
            float(rgb_data["r"]),
            float(rgb_data["g"]),
            float(rgb_data["b"]),
        ],
        dtype=float,
    )

    if np.any(
        ~np.isfinite(rgb_unclipped)
    ):
        raise ValueError(
            "Calculated sRGB contains non-finite values: "
            f"{rgb_unclipped}"
        )

    rgb_display = np.clip(
        rgb_unclipped,
        0.0,
        1.0,
    )

    return (
        rgb_unclipped,
        rgb_display,
    )


def save_calculated_colour_patch(
    colour_result,
    output_directory,
    column,
    dpi=250,
):
    """
    Save a plain rectangle showing the calculated display colour.
    """

    (
        rgb_unclipped,
        rgb_display,
    ) = display_rgb_from_colour_result(
        colour_result
    )

    hex_value = (
        colour_result
        .get("Hex", {})
        .get("hex", None)
    )

    fig, axis = plt.subplots(
        figsize=(5.0, 3.5),
    )

    axis.set_facecolor(
        rgb_display
    )

    axis.set_xticks([])
    axis.set_yticks([])

    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(1.2)

    title = (
        f"Calculated colour: {column}"
    )

    if hex_value is not None:
        title += f"\n{hex_value}"

    axis.set_title(
        title,
        fontsize=11,
        pad=10,
    )

    fig.tight_layout()

    output_path = (
        Path(output_directory)
        / f"colour_patch_{column}.png"
    )

    save_figure(
        fig,
        output_path,
        dpi=dpi,
    )

    plt.close(fig)

    return {
        "figure": str(output_path),
        "sRGB_unclipped": {
            "r": float(
                rgb_unclipped[0]
            ),
            "g": float(
                rgb_unclipped[1]
            ),
            "b": float(
                rgb_unclipped[2]
            ),
        },
        "sRGB_display_clipped": {
            "r": float(
                rgb_display[0]
            ),
            "g": float(
                rgb_display[1]
            ),
            "b": float(
                rgb_display[2]
            ),
        },
        "hex": hex_value,
    }


def load_rosch_macadam_optimal_colours(
    path,
):
    """
    Load smoothed Rösch-MacAdam optimal-colour coordinates.

    Required CSV columns:
        hue_deg
        a_smooth
        b_smooth
        L_smooth
        hex_smooth
    """

    path = Path(path).resolve()

    if not path.exists():
        raise FileNotFoundError(
            path
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(
            file
        )

        if reader.fieldnames is None:
            raise ValueError(
                "The Rösch-MacAdam CSV has no header."
            )

        required = {
            "hue_deg",
            "a_smooth",
            "b_smooth",
            "L_smooth",
            "hex_smooth",
        }

        missing = (
            required
            - set(reader.fieldnames)
        )

        if missing:
            raise ValueError(
                "Missing Rösch-MacAdam column(s): "
                f"{sorted(missing)}. "
                f"Available columns: "
                f"{reader.fieldnames}"
            )

        for row in reader:
            try:
                hue = float(
                    row["hue_deg"]
                )

                a_value = float(
                    row["a_smooth"]
                )

                b_value = float(
                    row["b_smooth"]
                )

                lightness = float(
                    row["L_smooth"]
                )

                hex_value = (
                    row["hex_smooth"]
                    .strip()
                )

            except (
                TypeError,
                ValueError,
            ):
                continue

            if not np.all(
                np.isfinite(
                    [
                        hue,
                        a_value,
                        b_value,
                        lightness,
                    ]
                )
            ):
                continue

            if not hex_value.startswith(
                "#"
            ):
                continue

            rows.append(
                {
                    "hue_deg": hue % 360.0,
                    "a_smooth": a_value,
                    "b_smooth": b_value,
                    "L_smooth": lightness,
                    "hex_smooth": hex_value,
                }
            )

    if len(rows) < 3:
        raise ValueError(
            "Too few valid Rösch-MacAdam rows "
            f"were read from {path}."
        )

    rows.sort(
        key=lambda row: (
            row["hue_deg"]
        )
    )

    return rows


def circular_hue_distance(
    hue_a,
    hue_b,
):
    """
    Return shortest angular distance in degrees.
    """

    difference = np.abs(
        hue_a
        - hue_b
    )

    return np.minimum(
        difference,
        360.0 - difference,
    )


def select_optimal_hue_markers(
    rows,
    hue_step_deg,
):
    """
    Select the CSV entry closest to each requested hue.

    This is preferable to simply taking every Nth row because
    the stored hue values are close to, but not exactly, integer
    degrees.
    """

    if not (
        0.0
        < hue_step_deg
        <= 180.0
    ):
        raise ValueError(
            "--optimal-hue-step-deg must "
            "be greater than 0 and no larger than 180."
        )

    stored_hues = np.array(
        [
            row["hue_deg"]
            for row in rows
        ],
        dtype=float,
    )

    target_hues = np.arange(
        0.0,
        360.0,
        hue_step_deg,
        dtype=float,
    )

    selected = []
    used_indices = set()

    for target_hue in target_hues:
        distances = (
            circular_hue_distance(
                stored_hues,
                target_hue,
            )
        )

        index = int(
            np.argmin(
                distances
            )
        )

        if index in used_indices:
            continue

        used_indices.add(index)

        selected.append(
            rows[index]
        )

    return selected


def save_cielab_ab_figure(
    colour_result,
    rosch_macadam_csv,
    output_directory,
    column,
    hue_step_deg=15.0,
    dpi=250,
):
    """
    Plot the Rösch-MacAdam optimal-colour boundary and the
    calculated colour in the CIELAB a*b* plane.
    """

    if "CIELAB" not in colour_result:
        raise KeyError(
            "Colour result does not contain "
            "a 'CIELAB' section."
        )

    lab = colour_result[
        "CIELAB"
    ]

    required = (
        "L",
        "a",
        "b",
    )

    missing = [
        key
        for key in required
        if key not in lab
    ]

    if missing:
        raise KeyError(
            "Missing calculated CIELAB value(s): "
            f"{missing}"
        )

    calculated_L = float(
        lab["L"]
    )

    calculated_a = float(
        lab["a"]
    )

    calculated_b = float(
        lab["b"]
    )

    (
        rgb_unclipped,
        rgb_display,
    ) = display_rgb_from_colour_result(
        colour_result
    )

    rows = (
        load_rosch_macadam_optimal_colours(
            rosch_macadam_csv
        )
    )

    selected = (
        select_optimal_hue_markers(
            rows,
            hue_step_deg,
        )
    )

    optimal_a = np.array(
        [
            row["a_smooth"]
            for row in selected
        ],
        dtype=float,
    )

    optimal_b = np.array(
        [
            row["b_smooth"]
            for row in selected
        ],
        dtype=float,
    )

    optimal_colours = [
        row["hex_smooth"]
        for row in selected
    ]

    # Full smoothed boundary as a light guide line.
    full_a = np.array(
        [
            row["a_smooth"]
            for row in rows
        ],
        dtype=float,
    )

    full_b = np.array(
        [
            row["b_smooth"]
            for row in rows
        ],
        dtype=float,
    )

    # Close the boundary visually.
    full_a_closed = np.append(
        full_a,
        full_a[0],
    )

    full_b_closed = np.append(
        full_b,
        full_b[0],
    )

    fig, axis = plt.subplots(
        figsize=(8.5, 8.0),
    )

    axis.plot(
        full_a_closed,
        full_b_closed,
        color="0.65",
        linewidth=1.0,
        alpha=0.8,
        label=(
            "Smoothed Rösch-MacAdam "
            "maximum-chroma boundary"
        ),
        zorder=1,
    )

    axis.scatter(
        optimal_a,
        optimal_b,
        c=optimal_colours,
        marker="o",
        s=72,
        edgecolors="black",
        linewidths=0.45,
        label=(
            "Optimal colours "
            f"at approximately {hue_step_deg:g}° spacing"
        ),
        zorder=2,
    )

    axis.scatter(
        [calculated_a],
        [calculated_b],
        c=[
            rgb_display
        ],
        marker="s",
        s=190,
        edgecolors="black",
        linewidths=1.6,
        label="Calculated colour",
        zorder=5,
    )

    annotation = (
        f"Calculated colour\n"
        f"$L^*$ = {calculated_L:.2f}\n"
        f"$a^*$ = {calculated_a:.2f}\n"
        f"$b^*$ = {calculated_b:.2f}"
    )

    axis.annotate(
        annotation,
        xy=(
            calculated_a,
            calculated_b,
        ),
        xytext=(
            12,
            12,
        ),
        textcoords="offset points",
        fontsize=10,
        color="black",
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "white",
            "edgecolor": "0.35",
            "alpha": 0.92,
        },
        arrowprops={
            "arrowstyle": "-",
            "color": "0.3",
            "linewidth": 0.8,
        },
        zorder=6,
    )

    axis.axhline(
        0.0,
        color="0.75",
        linewidth=0.8,
        zorder=0,
    )

    axis.axvline(
        0.0,
        color="0.75",
        linewidth=0.8,
        zorder=0,
    )

    all_a = np.concatenate(
        [
            full_a,
            np.array(
                [
                    calculated_a
                ]
            ),
        ]
    )

    all_b = np.concatenate(
        [
            full_b,
            np.array(
                [
                    calculated_b
                ]
            ),
        ]
    )

    margin = 12.0

    axis.set_xlim(
        float(
            np.min(all_a)
            - margin
        ),
        float(
            np.max(all_a)
            + margin
        ),
    )

    axis.set_ylim(
        float(
            np.min(all_b)
            - margin
        ),
        float(
            np.max(all_b)
            + margin
        ),
    )

    axis.set_aspect(
        "equal",
        adjustable="box",
    )

    axis.set_xlabel(
        r"CIELAB $a^*$"
    )

    axis.set_ylabel(
        r"CIELAB $b^*$"
    )

    axis.set_title(
        "Calculated colour and "
        "Rösch-MacAdam optimal colours"
    )

    axis.grid(
        True,
        alpha=0.20,
    )

    axis.legend(
        loc="best",
        framealpha=0.95,
    )

    fig.tight_layout()

    output_path = (
        Path(output_directory)
        / f"colour_CIELAB_ab_{column}.png"
    )

    save_figure(
        fig,
        output_path,
        dpi=dpi,
    )

    plt.close(fig)

    return {
        "figure": str(
            output_path
        ),
        "rosch_macadam_csv": str(
            Path(
                rosch_macadam_csv
            ).resolve()
        ),
        "optimal_hue_spacing_deg": float(
            hue_step_deg
        ),
        "number_of_optimal_markers": int(
            len(selected)
        ),
        "calculated_colour": {
            "L": calculated_L,
            "a": calculated_a,
            "b": calculated_b,
            "sRGB_unclipped": {
                "r": float(
                    rgb_unclipped[0]
                ),
                "g": float(
                    rgb_unclipped[1]
                ),
                "b": float(
                    rgb_unclipped[2]
                ),
            },
            "sRGB_display_clipped": {
                "r": float(
                    rgb_display[0]
                ),
                "g": float(
                    rgb_display[1]
                ),
                "b": float(
                    rgb_display[2]
                ),
            },
        },
    }

def colour_action(a):
    """
    Calculate colour properties from a simulated spectrum.

    The calculated spectrum is interpolated onto an exact 1 nm
    wavelength grid before it is passed to colour-science. This
    satisfies the ASTM E308 spectral-interval requirements.

    Spectral values are expected to be fractional reflectance in
    the range 0 to 1, not percentages.
    """

    if not a.calculated_spectrum:
        raise ValueError(
            "colour requires --calculated-spectrum"
        )

    calculated_path = (
        a.calculated_spectrum.resolve()
    )

    if not calculated_path.exists():
        raise FileNotFoundError(
            calculated_path
        )

    data = load_csv(
        calculated_path
    )

    column = a.colour_column

    if column not in data:
        raise KeyError(
            f"Colour column '{column}' is absent. "
            f"Available columns: {list(data)}"
        )

    if "wavelength_nm" not in data:
        raise KeyError(
            "The calculated spectrum does not contain "
            "a 'wavelength_nm' column."
        )

    wavelength_nm = np.asarray(
        data["wavelength_nm"],
        dtype=float,
    )

    reflectance = np.asarray(
        data[column],
        dtype=float,
    )

    # Remove non-finite rows.
    finite = (
        np.isfinite(wavelength_nm)
        & np.isfinite(reflectance)
    )

    wavelength_nm = wavelength_nm[finite]
    reflectance = reflectance[finite]

    if wavelength_nm.size < 3:
        raise ValueError(
            "Fewer than three finite spectral points "
            "are available for colour calculation."
        )

    # Sort by wavelength.
    order = np.argsort(
        wavelength_nm
    )

    wavelength_nm = wavelength_nm[order]
    reflectance = reflectance[order]

    # Remove duplicate wavelengths. np.interp requires a
    # monotonically increasing wavelength coordinate.
    wavelength_nm, unique_indices = np.unique(
        wavelength_nm,
        return_index=True,
    )

    reflectance = reflectance[
        unique_indices
    ]

    # Reflectance must be a fraction between 0 and 1.
    # Do not multiply by 100.
    reflectance = np.clip(
        reflectance,
        0.0,
        1.0,
    )

    # Requested colour-science interval.
    requested_min_nm = 360
    requested_max_nm = 830

    available_min_nm = float(
        np.min(wavelength_nm)
    )

    available_max_nm = float(
        np.max(wavelength_nm)
    )

    # Do not extrapolate beyond the calculated spectrum.
    interpolation_min_nm = int(
        np.ceil(
            max(
                requested_min_nm,
                available_min_nm,
            )
        )
    )

    interpolation_max_nm = int(
        np.floor(
            min(
                requested_max_nm,
                available_max_nm,
            )
        )
    )

    if (
        interpolation_max_nm
        - interpolation_min_nm
        < 20
    ):
        raise ValueError(
            "The calculated spectrum does not cover "
            "a sufficiently broad visible interval. "
            f"Available interval: "
            f"{available_min_nm:.1f} to "
            f"{available_max_nm:.1f} nm. "
            f"Usable colour interval: "
            f"{interpolation_min_nm} to "
            f"{interpolation_max_nm} nm."
        )

    # Exact integer 1 nm wavelength grid.
    wavelength_1nm = np.arange(
        interpolation_min_nm,
        interpolation_max_nm + 1,
        1.0,
        dtype=float,
    )

    reflectance_1nm = np.interp(
        wavelength_1nm,
        wavelength_nm,
        reflectance,
    )

    # Protect against tiny interpolation roundoff.
    reflectance_1nm = np.clip(
        reflectance_1nm,
        0.0,
        1.0,
    )

    # Import the user's colour conversion script.
    import importlib.util

    colour_script = (
        a.colour_script.resolve()
    )

    if not colour_script.exists():
        raise FileNotFoundError(
            colour_script
        )

    module_spec = (
        importlib.util.spec_from_file_location(
            "user_colour_props",
            colour_script,
        )
    )

    if (
        module_spec is None
        or module_spec.loader is None
    ):
        raise ImportError(
            "Could not construct an import specification "
            f"for {colour_script}"
        )

    colour_module = (
        importlib.util.module_from_spec(
            module_spec
        )
    )

    module_spec.loader.exec_module(
        colour_module
    )

    if not hasattr(
        colour_module,
        "compute_color_properties",
    ):
        raise AttributeError(
            f"{colour_script} does not define "
            "'compute_color_properties'."
        )

    result = (
        colour_module.compute_color_properties(
            wavelength_1nm,
            reflectance_1nm,
            calculate_performance=(
                not a.disable_colour_performance
            ),
        )
    )

    output_directory = (
        calculated_path.parent
    )

    colour_patch_info = (
        save_calculated_colour_patch(
            colour_result=result,
            output_directory=output_directory,
            column=column,
            dpi=a.colour_figure_dpi,
        )
    )

    cielab_figure_info = (
        save_cielab_ab_figure(
            colour_result=result,
            rosch_macadam_csv=(
                a.rosch_macadam_csv
            ),
            output_directory=output_directory,
            column=column,
            hue_step_deg=(
                a.optimal_hue_step_deg
            ),
            dpi=a.colour_figure_dpi,
        )
    )

    # Save the exact interpolated spectrum used for colour.
    interpolated_path = (
        output_directory
        / f"colour_input_1nm_{column}.csv"
    )

    with interpolated_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(file)

        writer.writerow(
            [
                "wavelength_nm",
                column,
            ]
        )

        writer.writerows(
            zip(
                wavelength_1nm,
                reflectance_1nm,
            )
        )

    output = (
        output_directory
        / f"colour_{column}.json"
    )

    output_payload = {
        "source_spectrum": str(
            calculated_path
        ),
        "source_column": column,
        "input_value_convention": (
            "fractional reflectance, clipped to 0..1"
        ),
        "interpolation": {
            "wavelength_min_nm": float(
                wavelength_1nm[0]
            ),
            "wavelength_max_nm": float(
                wavelength_1nm[-1]
            ),
            "wavelength_step_nm": 1.0,
            "number_of_points": int(
                wavelength_1nm.size
            ),
            "method": "linear interpolation",
            "extrapolation": False,
            "interpolated_csv": str(
                interpolated_path
            ),
        },
        "colour_properties": result,
        "generated_figures": {
            "colour_patch": (
                colour_patch_info
            ),
            "CIELAB_ab_plot": (
                cielab_figure_info
            ),
        },
    }

    output.write_text(
        json.dumps(
            output_payload,
            indent=2,
            default=float,
        ),
        encoding="utf-8",
    )

    # Create a QC plot showing original and interpolated spectra.
    fig, axis = plt.subplots(
        figsize=(9, 5.2)
    )

    axis.plot(
        wavelength_nm,
        reflectance,
        "o",
        markersize=3,
        alpha=0.55,
        label="Original calculated points",
    )

    axis.plot(
        wavelength_1nm,
        reflectance_1nm,
        color="black",
        linewidth=1.8,
        label="1 nm interpolated spectrum",
    )

    axis.set(
        xlabel="Wavelength (nm)",
        ylabel="Fractional reflectance",
        title=(
            f"Colour calculation input: "
            f"{column}"
        ),
    )

    axis.set_xlim(
        wavelength_1nm[0],
        wavelength_1nm[-1],
    )

    axis.set_ylim(
        bottom=0,
    )

    axis.grid(
        True,
        alpha=0.25,
    )

    axis.legend()

    fig.tight_layout()

    save_figure(
        fig,
        output_directory
        / f"colour_input_1nm_{column}.png",
    )

    plt.close(fig)

    print(
        json.dumps(
            output_payload,
            indent=2,
            default=float,
        )
    )


def config(a):
    return Config(
        # Isotropic geometry scaling is implemented by scaling the physical
        # voxel pitch in all three directions. This preserves the binary mask,
        # topology, voxel count, and solid fraction while multiplying every
        # physical structural length by exactly geometry_scale.
        voxel_x_um=(a.voxel_x_nm * a.geometry_scale) / 1000,
        voxel_y_um=(a.voxel_y_nm * a.geometry_scale) / 1000,
        voxel_z_um=(a.voxel_z_nm * a.geometry_scale) / 1000,
        grid_dl_um=a.grid_dl_nm / 1000,
        run_time_s=a.run_time_ps * 1e-12,
        shutoff=a.shutoff,
        wavelength_min_um=(
            a.wavelength_min_nm / 1000
        ),
        wavelength_max_um=(
            a.wavelength_max_nm / 1000
        ),
        source_min_um=(
            a.source_min_nm / 1000
        ),
        source_max_um=(
            a.source_max_nm / 1000
        ),
        n_wavelengths=a.n_wavelengths,
        report_min_nm=a.report_min_nm,
        report_max_nm=a.report_max_nm,
        n_solid=a.n_solid,
        n_fluid=a.n_fluid,
        n_environment=a.n_environment,
        lateral_air_um=a.lateral_air_um,
        normal_air_um=a.normal_air_um,
        reflection_na=a.reflection_na,
        transmission_na=(
            a.transmission_na
        ),
        theta_step_deg=a.theta_step_deg,
        phi_step_deg=a.phi_step_deg,
        projection_distance_um=(
            a.projection_distance_um
        ),
        projection_interval=(
            a.projection_interval
        ),
    )

def tag(a, path):
    """
    Construct a concise but reproducible run-directory name.

    Detailed paths, optical constants, geometry hashes, and all numerical
    settings remain stored in metadata.json, so they do not need to be
    repeated in every folder and filename.
    """

    solid_tag = (
        "snk"
        if a.solid_material == "tabulated"
        else f"sn{a.n_solid:g}"
    )

    fluid_tag = (
        "fnk"
        if a.fluid_material == "tabulated"
        else f"fn{a.n_fluid:g}"
    )

    invert_tag = (
        "_inv"
        if a.invert_phase
        else ""
    )

    scale_tag = (
        ""
        if np.isclose(
            a.geometry_scale,
            1.0,
        )
        else f"_g{a.geometry_scale:g}"
    )

    return (
        f"{a.sample_name}"
        f"{invert_tag}"
        f"_{solid_tag}"
        f"_{fluid_tag}"
        f"_e{a.n_environment:g}"
        f"_R{a.reflection_na:g}"
        f"_T{a.transmission_na:g}"
        f"{scale_tag}"
        f"_d{a.grid_dl_nm:g}"
        f"_t{a.run_time_ps:g}"
    )


def main():
    a=parser().parse_args(); validate(a)
    if a.action=="inspect":
        if a.input_npz: print(json.dumps(inspect_npz(a.input_npz),indent=2))
        elif a.input_tif:
            x,info=read_tif(a.input_tif,a.solid_value,a.invert_phase); print(json.dumps(info,indent=2))
        else: raise ValueError("inspect requires --input-npz or --input-tif")
        return
    if a.action=="compose": compose(a); return
    if a.action=="compare": compare(a); return
    if a.action=="colour": colour_action(a); return
    mask,info,input_path=resolve_geometry(a); cfg=config(a); run_tag=tag(a,input_path); root=a.output_root/run_tag; h5=root/"hdf5"; processed=root/"processed"; root.mkdir(parents=True,exist_ok=True)
    solid,sinfo=make_material(a.solid_material,a.n_solid,a.solid_nk_file,"solid",a,root/"material_fits"); fluid,finfo=make_material(a.fluid_material,a.n_fluid,a.fluid_nk_file,"fluid",a,root/"material_fits"); structure,size=structure_from_mask(mask,cfg,solid,fluid)
    environment = td.Medium(
        permittivity=(
            cfg.n_environment ** 2
        ),
        name=(
            f"external_environment_"
            f"n_{cfg.n_environment:.4f}"
        ),
    )
    metadata={"input":info,"geometry_scaling":{"mode":"isotropic_physical_voxel_pitch","factor":float(a.geometry_scale),"original_voxel_size_nm_xyz":[float(a.voxel_x_nm),float(a.voxel_y_nm),float(a.voxel_z_nm)],"scaled_voxel_size_nm_xyz":[float(1000*cfg.voxel_x_um),float(1000*cfg.voxel_y_um),float(1000*cfg.voxel_z_um)],"array_shape_zyx":list(map(int,mask.shape)),"solid_fraction_unchanged":float(mask.mean()),"description":"All physical lengths are multiplied by the factor through the x/y/z voxel pitch; the binary array is not resampled."},"physical_size_um_xyz":list(map(float,size)),"solid_material":sinfo,"fluid_material": {**finfo,"description": ("Material assigned only to void voxels inside the finite tomography box"),},"environment_material": {"mode": "fixed","n": cfg.n_environment,"description": ("External homogeneous environment surrounding the finite tomography box"),},"configuration":asdict(cfg),"reciprocal_interpretation":{"source":"normal incidence -y","reflection":"external scattered projection, +y cone","transmission":"internal total-field projection, -y cone"},"python":platform.python_version(),"tidy3d":td.__version__}; (root/"metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    if a.action=="postprocess":
        paths={}
        for pol in POLARIZATIONS: paths[pol],_,_=process_pol(h5/f"reference_E{pol}.hdf5",h5/f"sample_E{pol}.hdf5",processed,run_tag,pol,cfg)
        average_pols(paths["x"],paths["z"],processed,run_tag,cfg); return
    sims={(pol,kind):make_sim(None if kind=="reference" else structure,size,cfg,pol,environment) for pol in POLARIZATIONS for kind in ("reference","sample")}
    if a.action=="preview":
        prev=root/"previews"; prev.mkdir(exist_ok=True)
        for pol in POLARIZATIONS:
            sim=sims[(pol,"sample")]; sim.to_file(prev/f"E{pol}.hdf5")
            for plane,kw in (("xy",{"z":0}),("xz",{"y":0}),("yz",{"x":0})):
                fig,ax=plt.subplots(figsize=(8,5)); sim.plot(ax=ax,**kw); ax.set_title(f"{run_tag}, E{pol}, {plane}"); fig.tight_layout(); save_figure(fig,prev/f"E{pol}_{plane}.png",180); plt.close(fig)
        print(json.dumps(metadata,indent=2)); return
    jobs={}; total=0
    for pol in POLARIZATIONS:
        for kind in ("reference","sample"):
            job=web.Job(simulation=sims[(pol,kind)],task_name=f"{a.sample_name}_E{pol}_{kind}_d{a.grid_dl_nm:g}",folder_name=a.folder_name,verbose=True); jobs[(pol,kind)]=job; cost=job.estimate_cost(); total+=cost; print(f"E{pol} {kind}: {cost:.4f} FlexCredits")
    print(f"Combined maximum estimated cost: {total:.4f} FlexCredits")
    if a.action=="estimate": return
    if not a.yes_run: raise SystemExit("Cloud run blocked. Preview and estimate first, then repeat with --yes-run")
    h5.mkdir(parents=True,exist_ok=True)
    for pol in POLARIZATIONS:
        jobs[(pol,"reference")].run(path=h5/f"reference_E{pol}.hdf5"); jobs[(pol,"sample")].run(path=h5/f"sample_E{pol}.hdf5")
    paths={}
    for pol in POLARIZATIONS: paths[pol],_,_=process_pol(h5/f"reference_E{pol}.hdf5",h5/f"sample_E{pol}.hdf5",processed,run_tag,pol,cfg)
    average_pols(paths["x"],paths["z"],processed,run_tag,cfg)


if __name__=="__main__": main()
