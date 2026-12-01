"""Scene-folder layout shared by the pipeline scripts.

A scan lives in its own folder, outside this repo:

    <scene>/
      scene_config.json
      room_inventory.json
      data/          transforms.json, points.ply, splat.ply, images/, sparse/0/, world_align.json
      parts/         agent-written geometry
      survey/        measurement JSON the agent writes
      textures/work, textures/atlas
      renders/
      export/<scene_name>_<tier>.glb

Zone collections are ``{ID}_{slug}`` from room_inventory.json (``B1`` + ``West wing``
-> ``B1_west_wing``), unless a zone sets ``collection``.
"""
import json
import os
import re
import sys


def cli_args():
    """Arguments after ``--`` when Blender launched the script, otherwise argv[1:]."""
    if "--" in sys.argv:
        return sys.argv[sys.argv.index("--") + 1:]
    return sys.argv[1:]


def scene_name(scene):
    cfg_path = os.path.join(scene, "scene_config.json")
    if os.path.isfile(cfg_path):
        try:
            name = json.load(open(cfg_path, encoding="utf-8")).get("scene_name")
            if name:
                return str(name)
        except (OSError, json.JSONDecodeError, TypeError, AttributeError):
            pass
    return os.path.basename(os.path.abspath(scene))


def splat_object(scene, default="export_30000"):
    cfg_path = os.path.join(scene, "scene_config.json")
    if os.path.isfile(cfg_path):
        try:
            name = json.load(open(cfg_path, encoding="utf-8")).get("splat_object")
            if name:
                return str(name)
        except (OSError, json.JSONDecodeError, TypeError, AttributeError):
            pass
    return default


def collection_name(zone_id, name=""):
    zid = str(zone_id).upper()
    slug = re.sub(r"[^a-z0-9]+", "_", (name or "").lower()).strip("_")
    return zid + "_" + slug if slug else zid


def load_zones(scene):
    """zone id -> {collection, res, margin, roof_seam_axis} from room_inventory.json."""
    path = os.path.join(scene, "room_inventory.json")
    if not os.path.isfile(path):
        raise SystemExit(f"missing {path} (the zone inventory for this scan)")
    inv = json.load(open(path, encoding="utf-8"))
    zones = {}
    for z in inv.get("zones", []):
        zid = str(z.get("id", "")).upper()
        if not zid:
            continue
        res = int(z.get("atlas_px", 4096))
        margin = float(z.get("atlas_margin", 0.004 if res >= 2048 else 0.008))
        zones[zid] = {
            "collection": z.get("collection") or collection_name(zid, z.get("name", "")),
            "res": res,
            "margin": margin,
            "roof_seam_axis": z.get("roof_seam_axis", "y"),
        }
    if not zones:
        raise SystemExit(f"no zones in {path}")
    return zones


def texture_dirs(scene):
    scene = os.path.abspath(scene)
    work = os.path.join(scene, "textures", "work")
    atlas = os.path.join(scene, "textures", "atlas")
    out = os.path.join(scene, "export")
    for folder in (work, atlas, out):
        os.makedirs(folder, exist_ok=True)
    return scene, work, atlas, out
