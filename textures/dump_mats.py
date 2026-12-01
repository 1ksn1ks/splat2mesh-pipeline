"""Per-triangle object + material labels for each zone, in the same triangle order as uv_prep.dump_zone.

    blender -b <scene>/textures/work/<scene_name>_uv.blend --python textures/dump_mats.py -- --scene <scene> B1 [B2 ...]
Writes <scene>/textures/work/<zone>_trimat.json: {"objects": [...], "materials": [...], "tri_obj": [...], "tri_mat": [...]}.
With no zone ids, every zone in room_inventory.json is dumped.
"""
import json
import os
import sys

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "sync"))
import scene_layout  # noqa: E402

argv = scene_layout.cli_args()
if "--scene" not in argv:
    raise SystemExit("usage: blender -b <uv.blend> --python textures/dump_mats.py -- --scene <scene> [B1 B2 ...]")
scene_i = argv.index("--scene")
scene_arg = argv[scene_i + 1]
scene = os.path.abspath(scene_arg)
zones = scene_layout.load_zones(scene)
_, WORK, _, _ = scene_layout.texture_dirs(scene)
wanted = [a for i, a in enumerate(argv) if i not in (scene_i, scene_i + 1) and not a.startswith("--")]
if not wanted:
    wanted = list(zones)
for z in wanted:
    if z not in zones:
        raise SystemExit(f"unknown zone {z}")
    objs = [o for o in bpy.data.collections[zones[z]["collection"]].all_objects if o.type == "MESH"]
    mats, objn, to, tm = [], [], [], []
    for oi, o in enumerate(objs):
        me = o.data; me.calc_loop_triangles()
        objn.append(o.name)
        mi = np.empty(len(me.loop_triangles), np.int64); me.loop_triangles.foreach_get("material_index", mi)
        names = [(me.materials[i].name if i < len(me.materials) and me.materials[i] else "none") for i in range(max(1, len(me.materials)))]
        for nm in names:
            if nm not in mats:
                mats.append(nm)
        to += [oi] * len(mi); tm += [mats.index(names[i] if i < len(names) else "none") for i in mi]
    json.dump({"objects": objn, "materials": mats, "tri_obj": to, "tri_mat": tm}, open(os.path.join(WORK, f"{z}_trimat.json"), "w"))
    print("TRIMAT", z, len(objn), "objects", len(to), "tris", mats, flush=True)
