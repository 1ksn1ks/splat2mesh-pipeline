"""Assemble part modules into one Blender file.

    blender -b --python sync/assemble_scene.py -- --config <scene>/scene_config.json

Each parts/*.py that defines build(root, cfg) is called. Names starting with _ are skipped.
Relative paths in the config are resolved from the working directory.
"""
import argparse
import importlib.util
import math
import os
import sys

import bpy

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import scene_helpers  # noqa: E402
import scene_layout  # noqa: E402


def _run_parts(parts_dir, root, cfg):
    built = 0
    if not os.path.isdir(parts_dir):
        return built
    for fname in sorted(os.listdir(parts_dir)):
        if fname.startswith("_") or not fname.endswith(".py"):
            continue
        path = os.path.join(parts_dir, fname)
        spec = importlib.util.spec_from_file_location(fname[:-3], path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        build = getattr(module, "build", None)
        if build is None:
            continue
        print(f"part {fname}")
        build(root, cfg)
        built += 1
    return built


def main():
    parser = argparse.ArgumentParser(description="Assemble part modules into a Blender file.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args(scene_layout.cli_args())
    cfg = scene_helpers.load_scene_config(args.config)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    root = bpy.data.objects.new("SCENE_ROOT", None)
    bpy.context.scene.collection.objects.link(root)
    yaw = float(cfg.get("coordinate_system", {}).get("room_yaw_deg", 0.0))
    root.rotation_euler[2] = math.radians(yaw)
    parts_dir = cfg["paths"]["parts_dir"]
    if not os.path.isabs(parts_dir):
        parts_dir = os.path.abspath(parts_dir)
    built = _run_parts(parts_dir, root, cfg)
    device = scene_helpers.configure_cycles(bpy.context.scene, cfg)
    bpy.ops.file.pack_all()
    out_blend = cfg["paths"]["output_blend"]
    if not os.path.isabs(out_blend):
        out_blend = os.path.abspath(out_blend)
    folder = os.path.dirname(out_blend)
    if folder:
        os.makedirs(folder, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=out_blend)
    print(f"Assembled {built} parts on {device} -> {out_blend}")


if __name__ == "__main__":
    main()
