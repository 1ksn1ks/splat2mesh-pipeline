"""Scene-agnostic Blender 5.3+ helpers for modular splat-to-3D reconstruction.

Reads coordinate frames, render settings, and paths from a JSON scene config
so part modules stay portable across scans.
Vendored from hinderling/splat-to-model (template/scene_helpers.py).
"""
import json
import math
import os
import bpy
import bmesh
from mathutils import Matrix, Vector


def load_scene_config(config_path):
    with open(config_path, "r") as f:
        cfg = json.load(f)
    cfg["_config_dir"] = os.path.dirname(os.path.abspath(config_path))
    return cfg


def get_or_create_collection(name, parent=None):
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        if parent is None:
            bpy.context.scene.collection.children.link(col)
        else:
            parent.children.link(col)
    return col


def link_to_collection(obj, col):
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)


def get_zone_matrix(cfg, frame_name="room"):
    """Return the 4x4 local transform for a named zone frame from scene_config.json."""
    frames = cfg.get("coordinate_system", {}).get("zone_frames", {})
    spec = frames.get(frame_name, {})
    origin = Vector(spec.get("origin", [0.0, 0.0, 0.0]))
    yaw = math.radians(spec.get("yaw_deg", 0.0))
    roll = math.radians(spec.get("roll_deg", 0.0))
    pitch = math.radians(spec.get("pitch_deg", 0.0))
    rot = Matrix.Rotation(yaw, 4, "Z") @ Matrix.Rotation(-roll, 4, "Y") @ Matrix.Rotation(pitch, 4, "X")
    return Matrix.Translation(origin) @ rot @ Matrix.Translation(-origin)


def make_zone_root(name, col, cfg, frame_name="room", parent=None):
    """Create a part root Empty aligned to a shared physical frame (e.g. a desk or rack)."""
    root = bpy.data.objects.new(name, None)
    root.matrix_basis = get_zone_matrix(cfg, frame_name)
    link_to_collection(root, col)
    if parent is not None:
        root.parent = parent
    return root


def make_pbr_material(name, color, roughness=0.45, metallic=0.0, specular=0.5, coat=0.0, sheen=0.0):
    """Create a clean Principled BSDF material tuned for AgX rendering."""
    mat = bpy.data.materials.get(name)
    if mat is not None:
        return mat
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color[:3], 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = specular
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = sheen
    return mat


def make_clear_slab_material(name, ior=1.49, roughness=0.03, edge_tint=(0.94, 0.95, 0.96)):
    """Shadow-bypass Fresnel clear glass/acrylic shader (keeps interiors bright, no cyan cast)."""
    mat = bpy.data.materials.get(name)
    if mat is not None:
        return mat
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    lp = nt.nodes.new("ShaderNodeLightPath")
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp.inputs["Color"].default_value = (*edge_tint, 1.0)

    glossy = nt.nodes.new("ShaderNodeBsdfGlossy")
    glossy.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    glossy.inputs["Roughness"].default_value = roughness

    fresnel = nt.nodes.new("ShaderNodeFresnel")
    fresnel.inputs["IOR"].default_value = ior

    mix_fres = nt.nodes.new("ShaderNodeMixShader")
    mix_shad = nt.nodes.new("ShaderNodeMixShader")

    nt.links.new(fresnel.outputs["Fac"], mix_fres.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix_fres.inputs[1])
    nt.links.new(glossy.outputs["BSDF"], mix_fres.inputs[2])

    nt.links.new(lp.outputs["Is Shadow Ray"], mix_shad.inputs["Fac"])
    nt.links.new(mix_fres.outputs["Shader"], mix_shad.inputs[1])
    nt.links.new(transp.outputs["BSDF"], mix_shad.inputs[2])
    nt.links.new(mix_shad.outputs["Shader"], out.inputs["Surface"])
    return mat


def add_micro_imperfection(mat, noise_scale=35.0, bump_strength=0.015, rough_delta=0.05):
    """Layer subtle procedural micro-roughness and grain bump onto an existing Principled material."""
    if not mat or not mat.use_nodes:
        return mat
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if not bsdf:
        return mat
    tc = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = noise_scale
    noise.inputs["Detail"].default_value = 6.0
    noise.inputs["Roughness"].default_value = 0.6
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])

    if bump_strength > 0.0 and not bsdf.inputs["Normal"].is_linked:
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = bump_strength
        bump.inputs["Distance"].default_value = 0.002
        nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    if rough_delta > 0.0 and not bsdf.inputs["Roughness"].is_linked:
        base_r = bsdf.inputs["Roughness"].default_value
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value = 0.25
        mr.inputs["From Max"].default_value = 0.75
        mr.inputs["To Min"].default_value = max(0.02, base_r - rough_delta)
        mr.inputs["To Max"].default_value = min(0.98, base_r + rough_delta)
        nt.links.new(noise.outputs["Fac"], mr.inputs["Value"])
        nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])
    return mat


def configure_cycles(scene, cfg, samples=None):
    """Configure Cycles with automatic GPU backend detection (Metal / OptiX / CUDA / HIP -> CPU)."""
    rcfg = cfg.get("render", {})
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences

    chosen = "CPU"
    for backend in ("METAL", "OPTIX", "CUDA", "HIP"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            gpu_devs = [d for d in prefs.devices if d.type == backend]
            if gpu_devs:
                for d in prefs.devices:
                    d.use = (d.type == backend)
                chosen = "GPU"
                break
        except Exception:
            continue

    scene.cycles.device = chosen
    scene.cycles.samples = samples or rcfg.get("samples_preview", 16)
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.03
    scene.cycles.use_denoising = True
    if hasattr(scene.cycles, "denoiser"):
        scene.cycles.denoiser = "OPENIMAGEDENOISE"

    b = rcfg.get("bounces", {})
    scene.cycles.max_bounces = b.get("max", 6)
    scene.cycles.diffuse_bounces = b.get("diffuse", 4)
    scene.cycles.glossy_bounces = b.get("glossy", 3)
    scene.cycles.transmission_bounces = b.get("transmission", 6)
    scene.cycles.transparent_max_bounces = b.get("transparent_max", 16)
    scene.cycles.sample_clamp_indirect = 10.0

    res = rcfg.get("resolution", [1080, 1080])
    scene.render.resolution_x, scene.render.resolution_y = int(res[0]), int(res[1])
    scene.render.resolution_percentage = 100

    cm = rcfg.get("color_management", {})
    if hasattr(scene, "view_settings"):
        scene.view_settings.view_transform = cm.get("view_transform", "AgX")
        scene.view_settings.exposure = cm.get("exposure", 0.0)
        try:
            scene.view_settings.look = cm.get("look", "AgX - Medium High Contrast")
        except Exception:
            scene.view_settings.look = "None"
    return chosen
