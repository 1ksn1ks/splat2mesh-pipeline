"""Grid-annotate zone_ortho_splat renders.

Usage: python survey/zone_annotate.py <dir> [--road-yaw-deg DEG]

Horizontal axis label is the world axis (x/y/z) the image right-axis follows.
Pass the road yaw in degrees (from +X toward +Y) to also label road-aligned views as u/v.
1 m lines, labels every 1 m.
"""
import argparse, json, math, os
import numpy as np
from PIL import Image, ImageDraw
ap = argparse.ArgumentParser()
ap.add_argument("directory")
ap.add_argument("--road-yaw-deg", type=float, default=None, help="road direction, degrees from +X toward +Y")
a = ap.parse_args()
D = a.directory
log = json.load(open(os.path.join(D, "splat_ortho_log.json")))
AX = {"x": np.array([1.0, 0, 0]), "y": np.array([0, 1.0, 0]), "z": np.array([0, 0, 1.0])}
if a.road_yaw_deg is not None:
    t = math.radians(a.road_yaw_deg)
    AX["u"] = np.array([math.cos(t), math.sin(t), 0.0])
    AX["v"] = np.array([-math.sin(t), math.cos(t), 0.0])
for name, L in log.items():
    r = np.array(L["right_axis"]); up = np.array(L["up_axis"]); c = np.array(L["centre"])
    def pick(vec):
        best = max(AX.items(), key=lambda kv: abs(kv[1] @ vec)); return best[0]
    hl, vl = pick(r), pick(up)
    im = Image.open(os.path.join(D, f"splat_{name}.png")).convert("RGB"); W, H = im.size; ppm = L["px_per_m"]
    cv = Image.new("RGB", (W + 50, H + 26), (25, 25, 25)); cv.paste(im, (50, 0)); d = ImageDraw.Draw(cv, "RGBA")
    world = lambda i, j: c + r * (i - W / 2) / ppm + up * (H / 2 - j) / ppm
    hv = np.array([world(i, H / 2) @ AX[hl] for i in range(W)]); vv = np.array([world(W / 2, j) @ AX[vl] for j in range(H)])
    for k in range(int(np.floor(hv.min())), int(np.ceil(hv.max())) + 1):
        i = int(np.argmin(np.abs(hv - k)))
        if abs(hv[i] - k) > 1.0 / ppm: continue
        d.line([(50 + i, 0), (50 + i, H)], fill=(255, 255, 255, 60 if k % 5 == 0 else 25)); d.text((50 + i - 8, H + 8), f"{hl}{k}", fill=(255, 255, 0))
    for k in range(int(np.floor(vv.min())), int(np.ceil(vv.max())) + 1):
        j = int(np.argmin(np.abs(vv - k)))
        if abs(vv[j] - k) > 1.0 / ppm: continue
        d.line([(50, j), (50 + W, j)], fill=(255, 255, 255, 60 if k % 5 == 0 else 25)); d.text((2, j - 6), f"{vl}{k}", fill=(0, 255, 255))
    d.text((56, 4), name, fill=(255, 255, 255))
    cv.save(os.path.join(D, f"grid_{name}.png"))
print("ok")
