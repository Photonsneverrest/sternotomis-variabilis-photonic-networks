#!/usr/bin/env python
"""Professional Blender renderer for the four skeleton meshes.

Run with Blender, not regular Python:
  blender --background --python render_skeletons_blender.py -- --mesh-dir PATH

Designed for Blender 4.2+ and Blender 5.x. The script creates individual PNGs,
a four-object overview PNG, and a reusable .blend scene.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

SAMPLE_ORDER = ["DarkGreen", "Turquoise", "Yellow", "DB"]
DISPLAY_NAMES = {"DarkGreen": "Blue", "Turquoise": "Green", "Yellow": "Yellow", "DB": "Orange"}
COLORS = {"DB": "#C47429", "DarkGreen": "#36808A", "Turquoise": "#9BD4B0", "Yellow": "#E5B700"}


def args_after_double_dash():
    argv = sys.argv
    return argv[argv.index("--") + 1:] if "--" in argv else []


def parser():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--mesh-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--engine", choices=("cycles", "eevee"), default="cycles")
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--resolution", type=int, default=1800)
    p.add_argument("--transparent", action="store_true")
    p.add_argument("--decimate-ratio", type=float, default=1.0)
    p.add_argument("--camera-elevation-deg", type=float, default=28.0)
    p.add_argument("--camera-azimuth-deg", type=float, default=42.0)
    p.add_argument("--roughness", type=float, default=0.30)
    p.add_argument("--metallic", type=float, default=0.03)
    p.add_argument("--individual-only", action="store_true")
    p.add_argument("--overview-only", action="store_true")
    # Added 16 Dec 2026 (tomogram renders for Fig. 2b): the individual renders place lights and camera at distances
    # proportional to the object's extent but keep the light power fixed, so larger objects (e.g. the 6.5 um yellow
    # tomogram) were lit ~4x more weakly and looked dark orange. --normalize-extent scales every object to the same
    # size in scene units before lighting; --overview-lighting uses the lights of the overview (skeleton figure).
    # The orthographic frame stays 1.55 x the object's extent, so 1 px = 1.55 * extent_um / resolution in either case.
    p.add_argument("--normalize-extent", type=float, default=0.0,
                   help="scale each object to this extent (scene units) before rendering; 0 = keep physical units")
    p.add_argument("--overview-lighting", action="store_true",
                   help="individual renders with the key/fill/rim lights of the overview scene (same look as the skeleton figure)")
    return p


def hex_rgba(value):
    value = value.lstrip("#")
    rgb = [int(value[i:i+2], 16) / 255.0 for i in (0, 2, 4)]
    # Convert sRGB to approximately linear values for Blender materials.
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return (*linear, 1.0)


def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for datablocks in (bpy.data.meshes, bpy.data.curves, bpy.data.materials, bpy.data.cameras, bpy.data.lights):
        for block in list(datablocks):
            if block.users == 0:
                datablocks.remove(block)


def import_ply(path):
    before = set(bpy.context.scene.objects)
    try:
        bpy.ops.wm.ply_import(filepath=str(path))
    except Exception:
        bpy.ops.import_mesh.ply(filepath=str(path))
    created = [obj for obj in bpy.context.scene.objects if obj not in before]
    meshes = [obj for obj in created if obj.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"No mesh object imported from {path}")
    return meshes[0]


def material_for(sample, roughness, metallic):
    mat = bpy.data.materials.new(f"{sample}_material")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = hex_rgba(COLORS[sample])
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.18
        bsdf.inputs["Coat Roughness"].default_value = 0.18
    return mat


def object_bounds_world(obj):
    corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    lower = Vector((min(v.x for v in corners), min(v.y for v in corners), min(v.z for v in corners)))
    upper = Vector((max(v.x for v in corners), max(v.y for v in corners), max(v.z for v in corners)))
    return lower, upper


def aim_at(obj, target):
    direction = Vector(target) - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def add_area_light(name, location, energy, size, target=(0, 0, 0), color=(1, 1, 1)):
    data = bpy.data.lights.new(name, type="AREA")
    data.energy = energy
    data.shape = "DISK"
    data.size = size
    data.color = color
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    obj.location = location
    aim_at(obj, target)
    return obj


def configure_scene(args, output):
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE_NEXT" if args.engine == "eevee" else "CYCLES"
    if args.engine == "cycles":
        scene.cycles.samples = args.samples
        scene.cycles.use_denoising = True
        scene.cycles.preview_samples = min(64, args.samples)
    scene.render.resolution_x = args.resolution
    scene.render.resolution_y = args.resolution
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA" if args.transparent else "RGB"
    scene.render.film_transparent = args.transparent
    scene.render.filepath = str(output)
    scene.render.image_settings.color_depth = "16"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = 0.15

    world = scene.world or bpy.data.worlds.new("World")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.025, 0.03, 0.04, 1)
    bg.inputs["Strength"].default_value = 0.28
    return scene


def add_camera(target, extent, elevation_deg, azimuth_deg):
    camera_data = bpy.data.cameras.new("Camera")
    camera = bpy.data.objects.new("Camera", camera_data)
    bpy.context.collection.objects.link(camera)
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    distance = 4.0 * extent
    camera.location = Vector((
        distance * math.cos(el) * math.cos(az),
        -distance * math.cos(el) * math.sin(az),
        distance * math.sin(el),
    )) + Vector(target)
    aim_at(camera, target)
    camera_data.type = "ORTHO"
    camera_data.ortho_scale = 1.55 * extent
    camera_data.lens = 55
    bpy.context.scene.camera = camera
    return camera


def add_floor(z, extent, transparent):
    if transparent:
        return None
    bpy.ops.mesh.primitive_plane_add(size=8 * extent, location=(0, 0, z))
    floor = bpy.context.object
    floor.name = "Matte floor"
    mat = bpy.data.materials.new("Floor material")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.018, 0.022, 0.028, 1)
    bsdf.inputs["Roughness"].default_value = 0.72
    floor.data.materials.append(mat)
    return floor


def prepare_object(obj, sample, args):
    obj.name = sample
    obj.data.materials.clear()
    obj.data.materials.append(material_for(sample, args.roughness, args.metallic))
    for polygon in obj.data.polygons:
        polygon.use_smooth = True
    if args.decimate_ratio < 0.999:
        modifier = obj.modifiers.new("Render decimation", "DECIMATE")
        modifier.ratio = args.decimate_ratio
        modifier.use_collapse_triangulate = True
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.modifier_apply(modifier=modifier.name)
    return obj


def render_individual(sample, mesh_path, output_dir, args):
    clear_scene()
    obj = prepare_object(import_ply(mesh_path), sample, args)
    lower, upper = object_bounds_world(obj)
    center = 0.5 * (lower + upper)
    obj.location -= center
    lower, upper = object_bounds_world(obj)
    size = upper - lower
    extent = max(size.x, size.y, size.z)
    if args.normalize_extent > 0:
        obj.scale *= args.normalize_extent / extent
        bpy.context.view_layer.update()
        lower, upper = object_bounds_world(obj)
        obj.location -= 0.5 * (lower + upper)      # re-centre (scaling acts about the object origin)
        bpy.context.view_layer.update()
        lower, upper = object_bounds_world(obj)
        size = upper - lower
        extent = max(size.x, size.y, size.z)

    scene = configure_scene(args, output_dir / f"{sample}_network_render.png")
    floor_z = lower.z - 0.065 * extent
    add_floor(floor_z, extent, args.transparent)
    add_camera((0, 0, 0.02 * extent), extent, args.camera_elevation_deg, args.camera_azimuth_deg)

    if args.overview_lighting:
        # same lights as render_overview (absolute positions; use with --normalize-extent 1.55)
        add_area_light("Key", (6, -7, 8), 1350, 5.5, color=(1.0, 0.88, 0.76))
        add_area_light("Fill", (-6, -2, 4), 700, 5.5, color=(0.70, 0.82, 1.0))
        add_area_light("Rim", (1, 7, 9), 1050, 4.5, color=(0.88, 0.94, 1.0))
    else:
        # Three-point studio setup: broad key, softer fill, elevated rim.
        add_area_light("Key", (1.7*extent, -1.8*extent, 2.2*extent), 900, 1.3*extent,
                       color=(1.0, 0.88, 0.76))
        add_area_light("Fill", (-1.8*extent, -0.4*extent, 1.0*extent), 430, 1.5*extent,
                       color=(0.70, 0.82, 1.0))
        add_area_light("Rim", (0.3*extent, 1.9*extent, 2.4*extent), 720, 1.0*extent,
                       color=(0.88, 0.94, 1.0))
        add_area_light("Top softbox", (0, 0, 3.2*extent), 260, 1.8*extent)

    bpy.ops.wm.save_as_mainfile(filepath=str(output_dir / f"{sample}_network_scene.blend"))
    bpy.ops.render.render(write_still=True)
    print(f"Rendered {sample}: {scene.render.filepath}")


def render_overview(mesh_dir, output_dir, args):
    clear_scene()
    positions = {
        "DarkGreen": (-1.15, 1.05, 0),
        "Turquoise": (1.15, 1.05, 0),
        "Yellow": (-1.15, -1.05, 0),
        "DB": (1.15, -1.05, 0),
    }
    objects = []
    target_extent = 1.55
    for sample in SAMPLE_ORDER:
        obj = prepare_object(import_ply(mesh_dir / f"{sample}.ply"), sample, args)
        lower, upper = object_bounds_world(obj)
        center = 0.5 * (lower + upper)
        extent = max((upper - lower)[:])
        obj.location -= center
        scale = target_extent / extent
        obj.scale *= scale
        pos = positions[sample]
        obj.location += Vector(pos)
        objects.append(obj)

    scene = configure_scene(args, output_dir / "all_networks_overview.png")
    overall_extent = 5.4
    add_floor(-0.95, overall_extent, args.transparent)
    add_camera((0, 0, 0), overall_extent, 46, 36)
    add_area_light("Key", (6, -7, 8), 1350, 5.5, color=(1.0, 0.88, 0.76))
    add_area_light("Fill", (-6, -2, 4), 700, 5.5, color=(0.70, 0.82, 1.0))
    add_area_light("Rim", (1, 7, 9), 1050, 4.5, color=(0.88, 0.94, 1.0))
    bpy.ops.wm.save_as_mainfile(filepath=str(output_dir / "all_networks_overview_scene.blend"))
    bpy.ops.render.render(write_still=True)
    print(f"Rendered overview: {scene.render.filepath}")


def main():
    args = parser().parse_args(args_after_double_dash())
    if not (0 < args.decimate_ratio <= 1):
        raise ValueError("--decimate-ratio must be in (0, 1]")
    mesh_dir = args.mesh_dir.expanduser().resolve()
    output_dir = (args.output_dir or mesh_dir / "renders").expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    for sample in SAMPLE_ORDER:
        path = mesh_dir / f"{sample}.ply"
        if not path.is_file():
            raise FileNotFoundError(path)
    if not args.overview_only:
        for sample in SAMPLE_ORDER:
            render_individual(sample, mesh_dir / f"{sample}.ply", output_dir, args)
    if not args.individual_only:
        render_overview(mesh_dir, output_dir, args)
    settings = vars(args).copy()
    settings["mesh_dir"] = str(mesh_dir)
    settings["output_dir"] = str(output_dir)
    (output_dir / "render_settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
