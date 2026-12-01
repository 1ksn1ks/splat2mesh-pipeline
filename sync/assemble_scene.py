"""Generic modular scene assembler driven by scene_config.json.

Discovers every Python part module in `paths.parts_dir` (sorted alphabetically) that
exposes a `build(root, cfg)` function, links all geometry under a unified ROOM_ROOT,
configures Cycles + AgX, packs textures, and saves `paths.output_blend`.

Usage (run with the working directory set to <scene> when config paths are relative):
    blender -b --python sync/assemble_scene.py -- --config <scene>/scene_config.json
Vendored from hinderling/splat-to-model (template/assemble_scene.py).
"""
import argparse
import importlib.util
import math
import os
import sys
import bpy

TEMPLATE_DIR = os.path.dirname(os.path.abspath(__file__))
if TEMPLATE_DIR not in sys.path:
    sys.path.insert(0, TEMPLATE_DIR)

import scene_helpers


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser(description="Assemble modular 3D part scripts into a Blender scene.")
    p.add_argument("--config", required=True, help="Path to scene_config.json")
    args = p.parse_args(argv)

    cfg = scene_helpers.load_scene_config(args.config)
    bpy.ops.wm.read_factory_settings(use_empty=True)

    root = bpy.data.objects.new("SCENE_ROOT", None)
    bpy.context.scene.collection.objects.link(root)
    yaw_deg = cfg.get("coordinate_system", {}).get("room_yaw_deg", 0.0)
    root.rotation_euler = (0.0, 0.0, math.radians(yaw_deg))

    parts_dir = cfg["paths"]["parts_dir"]
    if not os.path.isabs(parts_dir):
        parts_dir = os.path.abspath(parts_dir)

    built = 0
    if os.path.isdir(parts_dir):
        for fname in sorted(os.listdir(parts_dir)):
            if not fname.endswith(".py") or fname.startswith("_"):
                continue
            mod_path = os.path.join(parts_dir, fname)
            spec = importlib.util.spec_from_file_location(fname[:-3], mod_path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            if hasattr(mod, "build"):
                print(f"Building {fname}...")
                mod.build(root, cfg)
                built += 1

    device = scene_helpers.configure_cycles(bpy.context.scene, cfg)
    bpy.ops.file.pack_all()

    out_blend = cfg["paths"]["output_blend"]
    os.makedirs(os.path.dirname(os.path.abspath(out_blend)), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out_blend))
    print(f"Assembled {built} modules (Cycles {device}) -> {out_blend} ({len(bpy.data.objects)} objects)")


if __name__ == "__main__":
    main()
