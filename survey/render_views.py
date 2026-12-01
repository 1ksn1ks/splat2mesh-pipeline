"""Render selected objects of a .blend from transforms.json capture poses (matched cameras).

Usage (never saves the .blend):
  blender -b <scene>/scene.blend --factory-startup --python survey/render_views.py -- \
      --transforms <scene>/data/transforms.json --frames 00808.jpg,00751.jpg \
      --out <scene>/renders/x --res 1000 [--only export_30000] [--hide CROP_BOX] \
      [--engine EEVEE|CYCLES] [--samples 32] [--suffix _splat] [--film-transparent] [--world 0.0]
Camera: OpenGL c2w from transforms.json, lens from fl_x / w, principal point via shift_x / shift_y.
"""
import argparse, json, os, sys
import bpy
from mathutils import Matrix

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
ap = argparse.ArgumentParser()
ap.add_argument("--transforms", required=True)
ap.add_argument("--frames", required=True, help="comma-separated image names (as in file_path basenames)")
ap.add_argument("--out", required=True)
ap.add_argument("--res", type=int, default=1000)
ap.add_argument("--only", default="", help="comma-separated object names or collection names to render; others hidden")
ap.add_argument("--hide", default="", help="comma-separated object names to hide")
ap.add_argument("--engine", default="EEVEE", choices=["EEVEE", "CYCLES"])
ap.add_argument("--samples", type=int, default=32)
ap.add_argument("--suffix", default="")
ap.add_argument("--film-transparent", action="store_true")
ap.add_argument("--world", type=float, default=None, help="uniform world colour (e.g. 0 for black)")
ap.add_argument("--sun", default="", help="soft sun 'azimuth_deg,elevation_deg,strength' (azimuth from +X towards +Y)")
ap.add_argument("--id-pass", action="store_true", help="Workbench flat render with a unique colour per object (+ <out>/id_map.json)")
args = ap.parse_args(argv)

tj = json.load(open(args.transforms))
frames = {os.path.basename(f["file_path"]): f for f in tj["frames"]}
os.makedirs(args.out, exist_ok=True)
sc = bpy.context.scene
only = [s for s in args.only.split(",") if s]
hide = [s for s in args.hide.split(",") if s]
if only:
    keep = set()
    for nm in only:
        if nm in bpy.data.objects:
            keep.add(nm)
        if nm in bpy.data.collections:
            keep.update(o.name for o in bpy.data.collections[nm].all_objects)
    for o in sc.objects:
        if o.name not in keep and o.type != "LIGHT":
            o.hide_render = True
for nm in hide:
    if nm in bpy.data.objects:
        bpy.data.objects[nm].hide_render = True
sc.render.engine = "BLENDER_EEVEE" if args.engine == "EEVEE" else "CYCLES"
if args.id_pass:
    pass
elif args.engine == "EEVEE":
    sc.eevee.taa_render_samples = args.samples
else:
    sc.cycles.samples = args.samples
    sc.cycles.use_denoising = True
if args.id_pass:
    sc.render.engine = "BLENDER_WORKBENCH"
    sc.display.shading.light = "FLAT"; sc.display.shading.color_type = "OBJECT"
    sc.display.render_aa = "OFF"
    sc.view_settings.view_transform = "Raw"; sc.view_settings.look = "None"
    sc.view_settings.exposure = 0.0; sc.view_settings.gamma = 1.0
    sc.render.dither_intensity = 0.0
    idmap = {}
    vis = [o for o in sc.objects if o.type == "MESH" and not o.hide_render]
    for i, o in enumerate(vis, 1):
        r, g, b = (i % 32) * 8 + 4, ((i // 32) % 32) * 8 + 4, ((i // 1024) % 32) * 8 + 4
        o.color = (r / 255.0, g / 255.0, b / 255.0, 1.0)
        idmap[f"{r},{g},{b}"] = o.name
    os.makedirs(args.out, exist_ok=True)
    json.dump(idmap, open(os.path.join(args.out, "id_map.json"), "w"), indent=0)
sc.render.film_transparent = args.film_transparent
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGBA" if args.film_transparent else "RGB"
sc.render.resolution_x = sc.render.resolution_y = args.res
sc.render.resolution_percentage = 100
if args.world is not None:
    if sc.world is None:
        sc.world = bpy.data.worlds.new("render_views_world")
    sc.world.color = (args.world, args.world, args.world)
    nt = sc.world.node_tree
    if nt is not None:
        bgn = next((n for n in nt.nodes if n.type == "BACKGROUND"), None)
        if bgn is None:
            bgn = nt.nodes.new("ShaderNodeBackground")
            out_n = next((n for n in nt.nodes if n.type == "OUTPUT_WORLD"), None) or nt.nodes.new("ShaderNodeOutputWorld")
            nt.links.new(bgn.outputs["Background"], out_n.inputs["Surface"])
        bgn.inputs["Color"].default_value = (args.world, args.world, args.world, 1.0)
        bgn.inputs["Strength"].default_value = 1.0
if args.sun:
    import math
    az, el, st = (float(v) for v in args.sun.split(","))
    ld = bpy.data.lights.new("rv_sun", "SUN"); ld.energy = st; ld.angle = math.radians(90.0)   # overcast: very soft
    lo = bpy.data.objects.new("rv_sun", ld); sc.collection.objects.link(lo)
    # light travels opposite to the direction it comes from
    from mathutils import Vector
    frm = Vector((math.cos(math.radians(el)) * math.cos(math.radians(az)), math.cos(math.radians(el)) * math.sin(math.radians(az)), math.sin(math.radians(el))))
    lo.rotation_euler = (-frm).to_track_quat("-Z", "Y").to_euler()
cd = bpy.data.cameras.new("rv_cam"); cam = bpy.data.objects.new("rv_cam", cd)
sc.collection.objects.link(cam); sc.camera = cam
cd.sensor_fit = "HORIZONTAL"; cd.sensor_width = 36.0
cd.lens = tj["fl_x"] / tj["w"] * 36.0
cd.shift_x = (tj["w"] / 2 - tj["cx"]) / tj["w"]
cd.shift_y = (tj["cy"] - tj["h"] / 2) / tj["w"]
cd.clip_start, cd.clip_end = 0.05, 2000.0
done = []
for name in [s for s in args.frames.split(",") if s]:
    f = frames[name]
    cam.matrix_world = Matrix(f["transform_matrix"])
    sc.render.filepath = os.path.join(args.out, name.replace(".jpg", "") + args.suffix + ".png")
    bpy.ops.render.render(write_still=True)
    done.append(sc.render.filepath)
print("RENDER_VIEWS_DONE", json.dumps(done))
