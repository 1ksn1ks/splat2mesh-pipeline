"""Render a GLB from capture poses (unlit, Standard view transform) for photo side-by-sides.

    blender -b --python textures/check_views.py -- --scene <scene> --glb <file.glb> --frames 00804.jpg,... --out <dir> [--res 1000]
Then: python textures/side_by_side.py <scene> <dir> <frames...>
"""
import argparse
import json
import os
import sys

import bpy
from mathutils import Matrix

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "sync"))
import scene_layout  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--scene", required=True)
ap.add_argument("--glb", required=True); ap.add_argument("--frames", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--res", type=int, default=1000)
a = ap.parse_args(scene_layout.cli_args()); a.out = os.path.abspath(a.out)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=a.glb)
tj = json.load(open(os.path.join(os.path.abspath(a.scene), "data", "transforms.json"), encoding="utf-8"))
fr = {os.path.basename(f["file_path"]): f for f in tj["frames"]}
sc = bpy.context.scene
sc.render.engine = "CYCLES"; sc.cycles.samples = 16; sc.cycles.use_denoising = False; sc.cycles.max_bounces = 0
sc.view_settings.view_transform = "Standard"; sc.view_settings.look = "None"
sc.world = bpy.data.worlds.new("w"); sc.world.color = (0.5, 0.5, 0.5)
sc.render.resolution_x = sc.render.resolution_y = a.res; sc.render.resolution_percentage = 100
sc.render.image_settings.file_format = "PNG"
cd = bpy.data.cameras.new("c"); cam = bpy.data.objects.new("c", cd); sc.collection.objects.link(cam); sc.camera = cam
cd.sensor_fit = "HORIZONTAL"; cd.sensor_width = 36.0; cd.lens = tj["fl_x"] / tj["w"] * 36.0
cd.shift_x = (tj["w"] / 2 - tj["cx"]) / tj["w"]; cd.shift_y = (tj["cy"] - tj["h"] / 2) / tj["w"]; cd.clip_start, cd.clip_end = 0.05, 2000
os.makedirs(a.out, exist_ok=True)
for nm in a.frames.split(","):
    cam.matrix_world = Matrix(fr[nm]["transform_matrix"])
    sc.render.filepath = os.path.join(a.out, nm.replace(".jpg", "_render.png"))
    bpy.ops.render.render(write_still=True)
print("CHECK_DONE", flush=True)
