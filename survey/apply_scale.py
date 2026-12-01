"""Add the measured metric scale to <scene>/data/world_align.json (similarity: p_world = s * R p + t).

Reads measurements the agent wrote under <scene>/survey/:

  scale_door_rows.json
    {
      "assumed_door_m": 2.05,
      "px_per_unit": 400,
      "exclude": [],
      "<door id>": {"<photo>": {"floor": <row>, "top": <row>}}
    }
    ``top`` is the opening's top row in the rectified image. ``frame_top`` or ``transom_bar``
    is accepted when only one of them is present. When both are present, set ``"use": "frame"``
    or ``"use": "leaf"`` on that photo (leaf uses transom_bar).

  scale_crosswalk_period.json
    {"assumed_period_m": 1.0, "<crossing id>": [{"period_units": 0.57}]}
    Omit this file when the scan has no painted crossing. Door heights alone still set the scale.

Usage: python survey/apply_scale.py <scene>
"""
import datetime
import json
import os
import sys

import numpy as np


def _top_row(rec):
    if "top" in rec:
        return rec["top"]
    has_frame = "frame_top" in rec
    has_leaf = "transom_bar" in rec
    use = rec.get("use")
    if use == "leaf" or (has_leaf and not has_frame):
        return rec["transom_bar"]
    if use == "frame" or (has_frame and not has_leaf):
        return rec["frame_top"]
    if has_frame and has_leaf:
        raise SystemExit('photo has frame_top and transom_bar; set "use" to "frame" or "leaf"')
    raise SystemExit("photo needs top, frame_top, or transom_bar")


def door_measurements(survey):
    path = os.path.join(survey, "scale_door_rows.json")
    if not os.path.isfile(path):
        return []
    data = json.load(open(path, encoding="utf-8"))
    assumed = float(data.get("assumed_door_m", 2.05))
    px = float(data.get("px_per_unit", 400))
    exclude = set(data.get("exclude", []))
    reserved = {"assumed_door_m", "px_per_unit", "exclude"}
    meas = []
    for did, photos in data.items():
        if did in reserved or str(did).startswith("_") or did in exclude or not isinstance(photos, dict):
            continue
        hs = []
        for rec in photos.values():
            if not isinstance(rec, dict) or "floor" not in rec:
                continue
            ppu = float(rec.get("px_per_unit", px))
            hs.append((float(rec["floor"]) - float(_top_row(rec))) / ppu)
        if not hs:
            continue
        h = float(np.mean(hs))
        meas.append({
            "ref": did, "what": "door height", "assumed_m": assumed,
            "measured_units_per_photo": [round(v, 4) for v in hs],
            "measured_units": round(h, 5), "m_per_unit": round(assumed / h, 5),
        })
    return meas


def crossing_measurements(survey):
    path = os.path.join(survey, "scale_crosswalk_period.json")
    if not os.path.isfile(path):
        return []
    data = json.load(open(path, encoding="utf-8"))
    assumed = float(data.get("assumed_period_m", 1.0))
    exclude = set(data.get("exclude", []))
    reserved = {"assumed_period_m", "exclude"}
    meas = []
    for cid, rows in data.items():
        if cid in reserved or str(cid).startswith("_") or cid in exclude or not isinstance(rows, list):
            continue
        per = [float(c["period_units"]) for c in rows if isinstance(c, dict) and "period_units" in c]
        if not per:
            continue
        mean = float(np.mean(per))
        meas.append({
            "ref": cid, "what": "stripe period", "assumed_m": assumed,
            "measured_units_per_photo": [round(v, 4) for v in per],
            "measured_units": round(mean, 5), "m_per_unit": round(assumed / mean, 5),
        })
    return meas


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python survey/apply_scale.py <scene>")
    scene = os.path.abspath(sys.argv[1])
    path = os.path.join(scene, "data", "world_align.json")
    wa = json.load(open(path, encoding="utf-8"))
    if "scale" in wa and not wa.get("rigid", True):
        raise SystemExit("world_align already scaled")
    meas = door_measurements(os.path.join(scene, "survey"))
    meas += crossing_measurements(os.path.join(scene, "survey"))
    if not meas:
        raise SystemExit("no measurements in <scene>/survey (scale_door_rows.json and/or scale_crosswalk_period.json)")
    s = round(float(np.median([m["m_per_unit"] for m in meas])), 4)
    M = np.array(wa["matrix"], dtype=np.float64)
    Mn = np.diag([s, s, s, 1.0]) @ M
    name = os.path.basename(scene)
    wa_new = {
        "description": (
            f"Similarity transform from COLMAP training coordinates (splat.ply, sparse/0) to the leveled "
            f"metric world of {name}: p_world = scale * R p + t. Units are metres."
        ),
        "matrix": Mn.tolist(),
        "matrix_layout": "row-major 4x4, column vectors: p_world = matrix @ [x, y, z, 1]",
        "scale": s,
        "rigid": False,
        "rigid_matrix": M.tolist(),
        "rigid_matrix_note": "leveling before the metric rescale; matrix = diag(scale, scale, scale, 1) @ rigid_matrix",
        "applies_to": wa.get("applies_to"),
        "camera_usage": (
            "COLMAP world-to-camera (R, t) -> c2w = [[R^T, -R^T t], [0, 0, 0, 1]]; "
            "leveled c2w: rotation = rigid_matrix[:3,:3] @ c2w[:3,:3], "
            "position = matrix @ [c2w[:3,3], 1] (keeps the camera rotation orthonormal)"
        ),
        "ground_plane_colmap": wa.get("ground_plane_colmap"),
        "ransac": wa.get("ransac"),
        "scale_measurement": {
            "rule": "median of door heights and painted-stripe periods in survey/",
            "measurements": meas,
            "method": "agent-measured rows in rectified photos; see PIPELINE.md",
        },
        "source": wa.get("source"),
        "created": wa.get("created"),
        "rescaled": datetime.date.today().isoformat(),
    }
    with open(path + ".partial", "w", encoding="utf-8") as f:
        json.dump(wa_new, f, indent=2)
        f.write("\n")
    os.replace(path + ".partial", path)
    print(json.dumps({"scale_m_per_unit": s, "factors": [(m["ref"], m["m_per_unit"]) for m in meas]}, indent=1))


if __name__ == "__main__":
    main()
