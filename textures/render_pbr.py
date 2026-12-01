"""Apply the procedural PBR library to zones and render lit views from capture poses (overcast sky).

    blender -b <scene>/textures/work/<scene_name>_uv.blend --python textures/render_pbr.py -- \
        --scene <scene> --zones B1 --frames 00884.jpg,00597.jpg --out <dir> [--res 1000] [--samples 64] [--sky 1.5]
Writes <dir>/<frame>_render.png (side_by_side.py pairs them with the photos). Zones not listed keep their old materials.
Roof seam axis comes from room_inventory.json (roof_seam_axis, default y).
"""
import argparse
import json
import os
import sys

import bpy
from mathutils import Matrix

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "sync"))
import scene_layout  # noqa: E402
import pbr_materials as pm  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--zones", required=True); ap.add_argument("--frames", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--res", type=int, default=1000); ap.add_argument("--samples", type=int, default=64); ap.add_argument("--sky", type=float, default=1.5)
a = ap.parse_args(scene_layout.cli_args()); a.out = os.path.abspath(a.out)
pm.configure(a.scene)
zones = scene_layout.load_zones(a.scene)

report = {}
for z in a.zones.split(","):
    if z not in zones:
        raise SystemExit(f"unknown zone {z}")
    cols, k = pm.calibrate(z)
    lib = pm.Library(cols, zones[z]["roof_seam_axis"])
    report[z] = {"slots": pm.assign_zone(z, zones[z]["collection"], lib), "scale_k": k, "albedo": {t: [round(x, 3) for x in c] for t, c in cols.items()}}
print("PBR", json.dumps(report), flush=True)

sc = bpy.context.scene
sc.render.engine = "CYCLES"
try:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "HIP"; prefs.get_devices()
    gpus = [d for d in prefs.devices if d.type == "HIP"]
    for d in prefs.devices:
        d.use = d.type == "HIP"
    sc.cycles.device = "GPU" if gpus else "CPU"
except Exception as e:  # noqa: BLE001
    sc.cycles.device = "CPU"
print("DEVICE", sc.cycles.device, flush=True)
sc.cycles.samples = a.samples; sc.cycles.use_denoising = True
sc.view_settings.view_transform = "Standard"; sc.view_settings.look = "None"
sc.world = bpy.data.worlds.new("overcast"); sc.world.use_nodes = True
bg = next(n for n in sc.world.node_tree.nodes if n.type == "BACKGROUND")
bg.inputs["Color"].default_value = (0.80, 0.84, 0.90, 1.0); bg.inputs["Strength"].default_value = a.sky
sc.render.resolution_x = sc.render.resolution_y = a.res; sc.render.resolution_percentage = 100
sc.render.image_settings.file_format = "PNG"
tj = json.load(open(os.path.join(os.path.abspath(a.scene), "data", "transforms.json"), encoding="utf-8"))
fr = {os.path.basename(f["file_path"]): f for f in tj["frames"]}
cd = bpy.data.cameras.new("c"); cam = bpy.data.objects.new("c", cd); sc.collection.objects.link(cam); sc.camera = cam
cd.sensor_fit = "HORIZONTAL"; cd.sensor_width = 36.0; cd.lens = tj["fl_x"] / tj["w"] * 36.0
cd.shift_x = (tj["w"] / 2 - tj["cx"]) / tj["w"]; cd.shift_y = (tj["cy"] - tj["h"] / 2) / tj["w"]; cd.clip_start, cd.clip_end = 0.05, 2000
os.makedirs(a.out, exist_ok=True)
for nm in a.frames.split(","):
    cam.matrix_world = Matrix(fr[nm]["transform_matrix"])
    sc.render.filepath = os.path.join(a.out, nm.replace(".jpg", "_render.png"))
    bpy.ops.render.render(write_still=True)
print("RENDER_DONE", flush=True)
