"""Blender helpers imported by part modules and by assemble_scene / uv_prep.

Part scripts call get_or_create_collection, make_zone_root, and make_pbr_material.
"""
import json
import math
import os

import bpy
from mathutils import Euler, Matrix, Vector


def load_scene_config(config_path):
    path = os.path.abspath(config_path)
    with open(path, encoding="utf-8") as handle:
        cfg = json.load(handle)
    cfg["_config_dir"] = os.path.dirname(path)
    return cfg


def get_or_create_collection(name, parent=None):
    col = bpy.data.collections.get(name)
    if col is not None:
        return col
    col = bpy.data.collections.new(name)
    host = bpy.context.scene.collection if parent is None else parent
    host.children.link(col)
    return col


def link_to_collection(obj, col):
    for holder in list(obj.users_collection):
        holder.objects.unlink(obj)
    col.objects.link(obj)


def get_zone_matrix(cfg, frame_name="room"):
    """4x4 that spins geometry around a frame origin. Euler order is XYZ: pitch, roll, yaw."""
    frames = cfg.get("coordinate_system", {}).get("zone_frames", {})
    spec = frames.get(frame_name, {})
    origin = Vector(spec.get("origin", (0.0, 0.0, 0.0)))
    angles = Euler((
        math.radians(float(spec.get("pitch_deg", 0.0))),
        math.radians(float(spec.get("roll_deg", 0.0))),
        math.radians(float(spec.get("yaw_deg", 0.0))),
    ), "XYZ")
    return Matrix.Translation(origin) @ angles.to_matrix().to_4x4() @ Matrix.Translation(-origin)


def make_zone_root(name, col, cfg, frame_name="room", parent=None):
    empty = bpy.data.objects.new(name, None)
    empty.matrix_basis = get_zone_matrix(cfg, frame_name)
    link_to_collection(empty, col)
    if parent is not None:
        empty.parent = parent
    return empty


def _principled(mat):
    mat.use_nodes = True
    for node in mat.node_tree.nodes:
        if node.type == "BSDF_PRINCIPLED":
            return node
    return mat.node_tree.nodes.new("ShaderNodeBsdfPrincipled")


def _put(node, socket_name, value):
    socket = node.inputs.get(socket_name)
    if socket is not None:
        socket.default_value = value


def make_pbr_material(name, color, roughness=0.45, metallic=0.0, specular=0.5, coat=0.0, sheen=0.0):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    bsdf = _principled(mat)
    _put(bsdf, "Base Color", (float(color[0]), float(color[1]), float(color[2]), 1.0))
    _put(bsdf, "Roughness", float(roughness))
    _put(bsdf, "Metallic", float(metallic))
    _put(bsdf, "Specular IOR Level", float(specular))
    _put(bsdf, "Coat Weight", float(coat))
    _put(bsdf, "Sheen Weight", float(sheen))
    return mat


def configure_cycles(scene, cfg, samples=None):
    """Turn on Cycles. Uses the first GPU backend Blender accepts, otherwise CPU."""
    prefs = bpy.context.preferences.addons["cycles"].preferences
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    label = "CPU"
    for backend in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
        except (TypeError, AttributeError, RuntimeError):
            continue
        gpus = [device for device in prefs.devices if device.type == backend]
        if not gpus:
            continue
        for device in prefs.devices:
            device.use = device.type == backend
        scene.cycles.device = "GPU"
        label = "GPU"
        break
    render_cfg = cfg.get("render", {})
    scene.cycles.samples = int(samples if samples is not None else render_cfg.get("samples_preview", 16))
    width, height = render_cfg.get("resolution", (1080, 1080))
    scene.render.resolution_x = int(width)
    scene.render.resolution_y = int(height)
    scene.render.resolution_percentage = 100
    return label
