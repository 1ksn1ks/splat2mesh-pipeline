"""Step 1 (Blender, background): assemble the scene from <scene>/parts/, record a geometry hash,
UV-unwrap each zone into ONE shared atlas (Smart UV Project + pack), dump per-zone triangles for the baker,
then render a distance map from every capture pose (occlusion test for the photo bake).

    blender -b --python textures/uv_prep.py -- --scene <scene> [--skip-depth]
    blender -b --python textures/uv_prep.py -- --scene <scene> --depth-only 1000

Outputs in <scene>/textures/work/, including <scene_name>_uv.blend.
Zones and atlas sizes come from <scene>/room_inventory.json.
Geometry is never edited: only a UV layer ("atlas") is added.
Part modules can import scene_helpers (sync/ is on sys.path).
"""
import hashlib
import importlib.util
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "sync"))
import scene_helpers  # noqa: E402
import scene_layout  # noqa: E402

SCENE = None
WORK = None


def bind(scene):
    global SCENE, WORK
    SCENE, WORK, _, _ = scene_layout.texture_dirs(scene)


def geom_hash(objs):
    h = hashlib.sha256()
    for o in sorted(objs, key=lambda o: o.name):
        me = o.data
        co = np.empty(len(me.vertices) * 3, np.float64); me.vertices.foreach_get("co", co)
        mw = np.array(o.matrix_world, np.float64)
        pv = np.empty(len(me.loops), np.int64); me.loops.foreach_get("vertex_index", pv)
        h.update(o.name.encode()); h.update(np.round(co, 6).tobytes()); h.update(np.round(mw, 6).tobytes()); h.update(pv.tobytes())
    return h.hexdigest()


def assemble():
    cfg = scene_helpers.load_scene_config(os.path.join(SCENE, "scene_config.json"))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    root = bpy.data.objects.new("SCENE_ROOT", None)
    bpy.context.scene.collection.objects.link(root)
    parts = os.path.join(SCENE, "parts")
    for fname in sorted(os.listdir(parts)):
        if not fname.endswith(".py") or fname.startswith("_"):
            continue
        spec = importlib.util.spec_from_file_location(fname[:-3], os.path.join(parts, fname))
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        if hasattr(mod, "build"):
            mod.build(root, cfg)
    return cfg


def unwrap(zone, col_name, margin):
    objs = [o for o in bpy.data.collections[col_name].all_objects if o.type == "MESH"]
    for o in objs:
        me = o.data
        while me.uv_layers:
            me.uv_layers.remove(me.uv_layers[0])
        me.uv_layers.new(name="atlas")
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.0, area_weight=0.0,
                             correct_aspect=True, scale_to_bounds=False)
    bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.average_islands_scale()
    bpy.ops.uv.pack_islands(rotate=True, margin_method="FRACTION", margin=margin, shape_method="CONCAVE")
    bpy.ops.object.mode_set(mode="OBJECT")
    return objs


def dump_zone(zone, objs, res):
    P, UV, N = [], [], []
    for o in objs:
        me = o.data
        me.calc_loop_triangles()
        mw = np.array(o.matrix_world, np.float64)
        nm = np.array(o.matrix_world.to_3x3().inverted_safe().transposed(), np.float64)
        co = np.empty(len(me.vertices) * 3, np.float64); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
        co = co @ mw[:3, :3].T + mw[:3, 3]
        uv = np.empty(len(me.loops) * 2, np.float64); me.uv_layers["atlas"].data.foreach_get("uv", uv); uv = uv.reshape(-1, 2)
        nt = len(me.loop_triangles)
        tv = np.empty(nt * 3, np.int64); me.loop_triangles.foreach_get("vertices", tv)
        tl = np.empty(nt * 3, np.int64); me.loop_triangles.foreach_get("loops", tl)
        tn = np.empty(nt * 3, np.float64); me.loop_triangles.foreach_get("normal", tn)
        tn = tn.reshape(-1, 3) @ nm.T
        tn /= np.linalg.norm(tn, axis=1, keepdims=True) + 1e-12
        P.append(co[tv].reshape(-1, 3, 3)); UV.append(uv[tl].reshape(-1, 3, 2)); N.append(tn)
    P, UV, N = np.concatenate(P), np.concatenate(UV), np.concatenate(N)
    area3 = 0.5 * np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1).sum()
    d = UV[:, 1] - UV[:, 0]; e = UV[:, 2] - UV[:, 0]
    area_uv = 0.5 * np.abs(d[:, 0] * e[:, 1] - d[:, 1] * e[:, 0]).sum()
    np.savez(os.path.join(WORK, f"{zone}_tris.npz"), pos=P.astype(np.float32), uv=UV.astype(np.float32),
             nrm=N.astype(np.float32), res=res)
    cm_per_texel = 100.0 * math.sqrt(area3 / (area_uv * res * res)) if area_uv > 0 else -1
    return {"objects": len(objs), "tris": int(len(P)), "area_m2": round(float(area3), 1),
            "uv_fill": round(float(area_uv), 3), "res": res, "cm_per_texel": round(cm_per_texel, 2)}


def depth_maps(tj, res=500, dtype=np.float16):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = 1
    sc.cycles.use_denoising = False
    sc.cycles.max_bounces = 0
    sc.cycles.filter_width = 0.01
    sc.cycles.use_adaptive_sampling = False
    sc.render.use_persistent_data = True
    sc.render.resolution_x = sc.render.resolution_y = res
    sc.render.resolution_percentage = 100
    sc.view_settings.view_transform = "Raw"
    sc.render.image_settings.file_format = "OPEN_EXR"
    sc.render.image_settings.color_depth = "32"
    sc.render.image_settings.color_mode = "RGB"
    if sc.world is None:
        sc.world = bpy.data.worlds.new("depth_world")
    sc.world.use_nodes = True
    bg = next(n for n in sc.world.node_tree.nodes if n.type == "BACKGROUND")
    bg.inputs["Color"].default_value = (0, 0, 0, 1)
    mat = bpy.data.materials.new("depth_override"); mat.use_nodes = True
    nt = mat.node_tree; nt.nodes.clear()
    cdn = nt.nodes.new("ShaderNodeCameraData"); em = nt.nodes.new("ShaderNodeEmission"); out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(cdn.outputs["View Distance"], em.inputs["Color"]); nt.links.new(em.outputs[0], out.inputs["Surface"])
    em.inputs["Strength"].default_value = 1.0
    bpy.context.view_layer.material_override = mat
    cd = bpy.data.cameras.new("depth_cam"); cam = bpy.data.objects.new("depth_cam", cd)
    sc.collection.objects.link(cam); sc.camera = cam
    cd.sensor_fit = "HORIZONTAL"; cd.sensor_width = 36.0
    cd.lens = tj["fl_x"] / tj["w"] * 36.0
    cd.shift_x = (tj["w"] / 2 - tj["cx"]) / tj["w"]; cd.shift_y = (tj["cy"] - tj["h"] / 2) / tj["w"]
    cd.clip_start, cd.clip_end = 0.05, 2000.0
    frames = tj["frames"]
    mm = np.lib.format.open_memmap(os.path.join(WORK, f"depth_{res}.npy"), mode="w+", dtype=dtype, shape=(len(frames), res, res))
    tmp = os.path.join(WORK, "_depth_tmp.exr")
    for i, f in enumerate(frames):
        cam.matrix_world = Matrix(f["transform_matrix"])
        sc.render.filepath = tmp
        bpy.ops.render.render(write_still=True)
        img = bpy.data.images.load(tmp, check_existing=False)
        a = np.empty(res * res * 4, np.float32); img.pixels.foreach_get(a)
        mm[i] = np.flipud(a.reshape(res, res, 4)[:, :, 0]).astype(dtype)
        bpy.data.images.remove(img)
        if i % 100 == 0:
            print(f"DEPTH {i}/{len(frames)}", flush=True)
    mm.flush()
    json.dump([os.path.basename(f["file_path"]) for f in frames], open(os.path.join(WORK, "depth_frames.json"), "w"))
    bpy.context.view_layer.material_override = None
    bpy.data.objects.remove(cam)


def main():
    argv = scene_layout.cli_args()
    if "--scene" not in argv:
        raise SystemExit("usage: blender -b --python textures/uv_prep.py -- --scene <scene> [--skip-depth]")
    bind(argv[argv.index("--scene") + 1])
    if "--depth-only" in argv:   # re-render depth maps only (same assembled geometry), e.g. --depth-only 1000 -> float32
        res = int(argv[argv.index("--depth-only") + 1])
        assemble()
        assert geom_hash([o for o in bpy.data.objects if o.type == "MESH"]) == json.load(open(os.path.join(WORK, "uv_report.json")))["geom_hash_pre"]
        depth_maps(json.load(open(os.path.join(SCENE, "data", "transforms.json"))), res, np.float32)
        print("DEPTH_DONE", flush=True)
        return
    assemble()
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    nonid = sum(1 for o in meshes if not np.allclose(np.array(o.matrix_world), np.eye(4)))
    pre = geom_hash(meshes)
    report = {"geom_hash_pre": pre, "mesh_objects": len(meshes), "non_identity_matrix": nonid, "zones": {}}
    for z, spec in scene_layout.load_zones(SCENE).items():
        objs = unwrap(z, spec["collection"], spec["margin"])
        report["zones"][z] = dump_zone(z, objs, spec["res"])
        print("UV", z, report["zones"][z], flush=True)
    report["geom_hash_post_uv"] = geom_hash(meshes)
    assert report["geom_hash_post_uv"] == pre, "geometry changed during UV unwrap"
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(WORK, scene_layout.scene_name(SCENE) + "_uv.blend"))
    json.dump(report, open(os.path.join(WORK, "uv_report.json"), "w"), indent=1)
    print("UV_DONE", json.dumps({k: v for k, v in report.items() if k != "zones"}), flush=True)
    if "--skip-depth" not in argv:
        tj = json.load(open(os.path.join(SCENE, "data", "transforms.json")))
        depth_maps(tj)
        print("DEPTH_DONE", flush=True)


main()
