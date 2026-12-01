"""Step 3 (Blender, background): one atlas material per zone -> one GLB per tier.

    blender -b <scene>/textures/work/<scene_name>_uv.blend --python export/export_tiers.py -- --scene <scene> [--tiers ultra,high,medium,low]

Zones without baked atlases keep their original materials (pilot runs). Geometry hash is re-checked against
textures/work/uv_report.json before export. After export each GLB is patched: atlas materials get KHR_materials_unlit.
Output: <scene>/export/<scene_name>_<tier>.glb
Zone collections come from <scene>/room_inventory.json.
"""
import argparse
import hashlib
import json
import os
import struct
import sys

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "sync"))
import scene_layout  # noqa: E402

SCENE = WORK = ATLAS = OUT = None


def geom_hash(objs):  # identical to uv_prep.geom_hash
    h = hashlib.sha256()
    for o in sorted(objs, key=lambda o: o.name):
        me = o.data
        co = np.empty(len(me.vertices) * 3, np.float64); me.vertices.foreach_get("co", co)
        mw = np.array(o.matrix_world, np.float64)
        pv = np.empty(len(me.loops), np.int64); me.loops.foreach_get("vertex_index", pv)
        h.update(o.name.encode()); h.update(np.round(co, 6).tobytes()); h.update(np.round(mw, 6).tobytes()); h.update(pv.tobytes())
    return h.hexdigest()


def atlas_material(zone):
    mat = bpy.data.materials.new(f"{zone}_atlas"); mat.use_nodes = True
    nt = mat.node_tree; nt.nodes.clear()
    tex = nt.nodes.new("ShaderNodeTexImage"); uvn = nt.nodes.new("ShaderNodeUVMap"); uvn.uv_map = "atlas"
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled"); out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf.inputs["Roughness"].default_value = 1.0; bsdf.inputs["Metallic"].default_value = 0.0
    nt.links.new(uvn.outputs["UV"], tex.inputs["Vector"]); nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    tex.interpolation = "Linear"; tex.extension = "EXTEND"
    return mat, tex


def patch_unlit(path):
    data = open(path, "rb").read()
    magic, ver, _ = struct.unpack_from("<III", data, 0)
    jlen, jtype = struct.unpack_from("<II", data, 12)
    js = json.loads(data[20:20 + jlen].decode("utf-8")); rest = data[20 + jlen:]
    n = 0
    for m in js.get("materials", []):
        if m.get("name", "").endswith("_atlas"):
            m.setdefault("extensions", {})["KHR_materials_unlit"] = {}
            pbr = m.setdefault("pbrMetallicRoughness", {}); pbr["metallicFactor"] = 0.0; pbr["roughnessFactor"] = 1.0
            n += 1
    if n:
        used = js.setdefault("extensionsUsed", [])
        if "KHR_materials_unlit" not in used:
            used.append("KHR_materials_unlit")
    jb = json.dumps(js, separators=(",", ":")).encode("utf-8"); jb += b" " * ((4 - len(jb) % 4) % 4)
    total = 12 + 8 + len(jb) + len(rest)
    open(path, "wb").write(struct.pack("<III", magic, ver, total) + struct.pack("<II", len(jb), jtype) + jb + rest)
    return n


def main():
    global SCENE, WORK, ATLAS, OUT
    ap = argparse.ArgumentParser(description="Export one GLB per texture tier.")
    ap.add_argument("--scene", required=True)
    ap.add_argument("--tiers", default="ultra,high,medium,low")
    a = ap.parse_args(scene_layout.cli_args())
    SCENE, WORK, ATLAS, OUT = scene_layout.texture_dirs(a.scene)
    tiers = [t for t in a.tiers.split(",") if t]
    zones = scene_layout.load_zones(SCENE)
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    ref = json.load(open(os.path.join(WORK, "uv_report.json")))["geom_hash_pre"]
    assert geom_hash(meshes) == ref, "geometry hash differs from the assembled scene"
    texnodes = {}
    for z, spec in zones.items():
        col = spec["collection"]
        if not os.path.exists(os.path.join(ATLAS, f"{z}_{tiers[0]}.jpg")):
            print("NO_ATLAS", z, "(keeps original materials)"); continue
        mat, tex = atlas_material(z); texnodes[z] = tex
        for o in bpy.data.collections[col].all_objects:
            if o.type != "MESH":
                continue
            o.data.materials.clear(); o.data.materials.append(mat)
    report = {"geom_hash": ref, "zones_textured": sorted(texnodes), "tiers": {}}
    for tier in tiers:
        for z, tex in texnodes.items():
            old = tex.image
            tex.image = bpy.data.images.load(os.path.join(ATLAS, f"{z}_{tier}.jpg"), check_existing=False)
            tex.image.name = f"{z}_atlas_{tier}"
            if old is not None:
                bpy.data.images.remove(old)
        path = os.path.join(OUT, f"{scene_layout.scene_name(SCENE)}_{tier}.glb")
        kw = dict(filepath=path, export_format="GLB", export_image_format="JPEG", export_texcoords=True, export_normals=True,
                  export_materials="EXPORT", export_cameras=False, export_lights=False, export_yup=True, export_apply=False)
        try:
            bpy.ops.export_scene.gltf(export_image_quality=90, **kw)
        except TypeError:
            bpy.ops.export_scene.gltf(export_jpeg_quality=90, **kw)
        n = patch_unlit(path)
        report["tiers"][tier] = {"path": path, "mb": round(os.path.getsize(path) / 1e6, 2), "unlit_materials": n}
        print("GLB", tier, report["tiers"][tier], flush=True)
    assert geom_hash(meshes) == ref
    json.dump(report, open(os.path.join(WORK, "export_report.json"), "w"), indent=1)
    print("EXPORT_DONE", flush=True)


main()
