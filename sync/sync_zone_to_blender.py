"""Rebuild a zone's geometry in the running Blender session (MCP for Blender socket, 127.0.0.1:9876).

Triggered after a zone geometry file changes:  <scene>/parts/<zone>_geom.py  (or <zone>_params.json).
The scene folder is the parent of parts/. The zone's primitives (geom.load_params() + geom.primitives())
are rebuilt in the collection named from <scene>/room_inventory.json, replacing that collection's previous
objects, with one semi-transparent preview material. The Gaussian splat object stays visible
(scene_config.json "splat_object", default export_30000).

  python sync/sync_zone_to_blender.py <path-to-geom-or-params-file>
  python sync/sync_zone_to_blender.py --hook        (PostToolUse hook: hook JSON on stdin)
Never blocks the tool call: problems are reported as a message, exit code is always 0.
"""
import json
import os
import re
import socket
import sys

import scene_layout

PREVIEW_RGBA = (0.00, 0.70, 1.00, 0.40)

BLENDER_CODE = r'''
import sys, importlib, json, time
import bpy, bmesh
from mathutils import Matrix
PARTS, MOD, COLL, RGBA, SPLAT = {parts!r}, {mod!r}, {coll!r}, {rgba!r}, {splat!r}
if PARTS not in sys.path:
    sys.path.insert(0, PARTS)
geom = importlib.import_module(MOD)
importlib.reload(geom)
P = geom.load_params()
prims = geom.primitives(P)
# preview material: semi-transparent in Solid (viewport colour alpha) and in EEVEE (blended alpha)
mname = COLL + "_preview"
mat = bpy.data.materials.get(mname) or bpy.data.materials.new(mname)
mat.diffuse_color = RGBA
mat.use_nodes = True
bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
if bsdf is not None:
    bsdf.inputs["Base Color"].default_value = (RGBA[0], RGBA[1], RGBA[2], 1.0)
    bsdf.inputs["Alpha"].default_value = RGBA[3]
    bsdf.inputs["Roughness"].default_value = 0.6
    # self-lit so the overlay reads in any scene lighting
    if "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = (RGBA[0], RGBA[1], RGBA[2], 1.0)
        bsdf.inputs["Emission Strength"].default_value = 0.8
if hasattr(mat, "surface_render_method"):
    mat.surface_render_method = "BLENDED"
elif hasattr(mat, "blend_method"):
    mat.blend_method = "BLEND"
mat.use_backface_culling = False
# collection: reuse, empty it (objects + their meshes), make sure it is linked and visible
coll = bpy.data.collections.get(COLL)
if coll is None:
    coll = bpy.data.collections.new(COLL)
if coll.name not in [c.name for c in bpy.context.scene.collection.children_recursive]:
    bpy.context.scene.collection.children.link(coll)
removed = 0
for ob in list(coll.objects):
    me = ob.data
    bpy.data.objects.remove(ob, do_unlink=True); removed += 1
    if me is not None and me.users == 0 and isinstance(me, bpy.types.Mesh):
        bpy.data.meshes.remove(me)
def _find_lc(lc):
    if lc.collection == coll: return lc
    for ch in lc.children:
        r = _find_lc(ch)
        if r: return r
lc = _find_lc(bpy.context.view_layer.layer_collection)
if lc is not None:
    lc.exclude = False; lc.hide_viewport = False
coll.hide_viewport = False
def link(name, bm):
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free(); me.materials.append(mat)
    ob = bpy.data.objects.new(name, me); coll.objects.link(ob); ob.show_transparent = True
for pr in prims:
    bm = bmesh.new()
    if pr["t"] == "prism":
        zb = pr["zb"] if callable(pr["zb"]) else (lambda x, y, c=pr["zb"]: c)
        zt = pr["zt"] if callable(pr["zt"]) else (lambda x, y, c=pr["zt"]: c)
        lo = [bm.verts.new((x, y, zb(x, y))) for x, y in pr["fp"]]
        hi = [bm.verts.new((x, y, zt(x, y))) for x, y in pr["fp"]]
        bm.faces.new(list(reversed(lo))); bm.faces.new(hi)
        n = len(lo)
        for i in range(n):
            j = (i + 1) % n
            bm.faces.new((lo[i], lo[j], hi[j], hi[i]))
    elif pr["t"] == "mesh":
        vs = [bm.verts.new(tuple(v)) for v in pr["verts"]]
        for f in pr["faces"]:
            bm.faces.new([vs[i] for i in f])
    else:
        c, s, ax = pr["c"], pr["s"], pr["ax"]
        bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.transform(bm, matrix=Matrix(((ax[0][0]*s[0], ax[1][0]*s[1], ax[2][0]*s[2], c[0]),
                                                (ax[0][1]*s[0], ax[1][1]*s[1], ax[2][1]*s[2], c[1]),
                                                (ax[0][2]*s[0], ax[1][2]*s[1], ax[2][2]*s[2], c[2]), (0, 0, 0, 1))), verts=bm.verts)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    link(pr["name"], bm)
coll["synced_from"] = MOD; coll["synced_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
sp = bpy.data.objects.get(SPLAT)
if sp is not None:
    sp.hide_set(False); sp.hide_viewport = False
print("SYNC_RESULT " + json.dumps({{"collection": COLL, "objects": len(coll.objects), "removed": removed,
                                   "splat_visible": bool(sp is not None and sp.visible_get()), "at": coll["synced_at"]}}))
'''


def zone_info(path):
    """(parts_dir, module_name, collection_name, splat_object) for a zone geom/params file, else None.

    The scene folder is the parent of parts/. It does not have to live under a directory named scenes/.
    """
    p = os.path.abspath(path)
    m = re.match(r"^(.*[\\/]parts)[\\/]([A-Za-z0-9]+)_(geom\.py|params\.json)$", p, re.IGNORECASE)
    if not m:
        return None
    parts, zone = m.group(1), m.group(2).lower()
    if not os.path.exists(os.path.join(parts, f"{zone}_geom.py")):
        return None
    scene = os.path.dirname(parts)
    name = zone.upper()
    inv = os.path.join(scene, "room_inventory.json")
    try:
        for z in json.load(open(inv, encoding="utf-8")).get("zones", []):
            if z.get("id", "").upper() == zone.upper():
                name = z.get("collection") or scene_layout.collection_name(zone, z.get("name", ""))
                break
    except Exception:
        pass
    return parts, f"{zone}_geom", name, scene_layout.splat_object(scene)


def send(code, timeout=60.0):
    s = socket.create_connection(("127.0.0.1", 9876), timeout=5.0)
    s.settimeout(timeout)
    s.sendall(json.dumps({"type": "execute_code", "params": {"code": code}}).encode("utf-8"))
    buf = b""
    while True:
        chunk = s.recv(65536)
        if not chunk:
            break
        buf += chunk
        try:
            reply = json.loads(buf.decode("utf-8"))
            break
        except ValueError:
            continue
    s.close()
    return reply


def main():
    hook = "--hook" in sys.argv
    if hook:
        try:
            data = json.load(sys.stdin)
        except Exception:
            return
        ti = data.get("tool_input", {}) or {}
        tr = data.get("tool_response", {}) or {}
        path = ti.get("file_path") or (tr.get("filePath") if isinstance(tr, dict) else None) or ""
    else:
        path = sys.argv[1] if len(sys.argv) > 1 else ""
    info = zone_info(path) if path else None
    if info is None:
        return                                   # not a zone geometry file: do nothing, say nothing
    parts, mod, coll, splat = info
    code = BLENDER_CODE.format(parts=parts, mod=mod, coll=coll, rgba=PREVIEW_RGBA, splat=splat)
    try:
        reply = send(code)
        if reply.get("status") != "success":
            msg = f"Blender sync of {coll} failed: {str(reply.get('message'))[:300]}"
        else:
            out = str(reply.get("result", {}).get("result", ""))
            res = json.loads(out.split("SYNC_RESULT ", 1)[1].strip()) if "SYNC_RESULT " in out else {}
            msg = (f"Blender: rebuilt {res.get('objects')} objects in collection {coll} (replaced {res.get('removed')}), "
                   f"splat visible={res.get('splat_visible')}")
    except OSError as e:
        msg = f"Blender sync of {coll} skipped: Blender MCP add-on not reachable on 127.0.0.1:9876 ({e})"
    if hook:
        print(json.dumps({"systemMessage": msg, "hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": msg}}))
    else:
        print(msg)


if __name__ == "__main__":
    main()
