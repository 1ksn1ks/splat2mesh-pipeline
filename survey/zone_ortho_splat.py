# blender -b <scene>/splat.blend --factory-startup --python survey/zone_ortho_splat.py -- <spec.json>
# True-orthographic splat views of a zone (+ camera-clipped sections). Spec:
#  {"out": "<dir>", "ppm": 50, "splat_object": "export_30000",
#   "views": {name: {"centre": [x,y,z], "look": [dx,dy,dz], "w": m, "h": m, "clip": [cs, ce]}}}
import bpy, json, math, os, sys
from mathutils import Vector
spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
OUT = spec["out"]; os.makedirs(OUT, exist_ok=True); PPM = spec.get("ppm", 50)
SPLAT = spec.get("splat_object", "export_30000")
sc = bpy.context.scene
for o in sc.objects:
    if o.name != SPLAT: o.hide_render = True
sc.render.engine = "BLENDER_EEVEE"; sc.eevee.taa_render_samples = 48
sc.render.image_settings.file_format = "PNG"; sc.render.resolution_percentage = 100
if sc.world is None: sc.world = bpy.data.worlds.new("w")
sc.world.color = (0.02, 0.02, 0.02); sc.view_settings.view_transform = "Standard"
cd = bpy.data.cameras.new("c"); cam = bpy.data.objects.new("c", cd); sc.collection.objects.link(cam); sc.camera = cam
cd.type = "ORTHO"
log = {}
for name, v in spec["views"].items():
    look = Vector(v["look"]).normalized()
    cam.location = Vector(v["centre"]) - look * 40.0
    cam.rotation_euler = look.to_track_quat("-Z", "Y").to_euler() if abs(look.z) < 0.99 else (0, 0, 0)
    cd.ortho_scale = max(v["w"], v["h"]); cd.sensor_fit = "HORIZONTAL" if v["w"] >= v["h"] else "VERTICAL"
    cs, ce = v.get("clip", [0.1, 120.0]); cd.clip_start, cd.clip_end = cs, ce
    sc.render.resolution_x, sc.render.resolution_y = int(v["w"] * PPM), int(v["h"] * PPM)
    sc.render.filepath = os.path.join(OUT, f"splat_{name}.png")
    bpy.ops.render.render(write_still=True)
    m3 = cam.matrix_world.to_3x3()
    log[name] = {"centre": list(cam.location + look * 40.0), "right_axis": [round(c, 5) for c in m3 @ Vector((1, 0, 0))],
                 "up_axis": [round(c, 5) for c in m3 @ Vector((0, 1, 0))], "px_per_m": PPM, "res": [int(v["w"] * PPM), int(v["h"] * PPM)]}
json.dump(log, open(os.path.join(OUT, "splat_ortho_log.json"), "w"), indent=1)
print("ZONE_ORTHO_DONE")
