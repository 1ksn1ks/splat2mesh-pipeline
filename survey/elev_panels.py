"""Ruler overlays on orthographic elevation renders.

Usage: python survey/elev_panels.py <scene>
Reads <scene>/renders/scale/elev_log.json and elev_<name>.png.
"""
import json, os, sys
from PIL import Image, ImageDraw

if len(sys.argv) != 2:
    raise SystemExit("usage: python survey/elev_panels.py <scene>")
S = os.path.abspath(sys.argv[1])
D = os.path.join(S, "renders", "scale")
log = json.load(open(os.path.join(D, "elev_log.json")))
for name, info in log.items():
    im = Image.open(os.path.join(D, f"elev_{name}.png")).convert("RGB")
    W, H = im.size
    ppu = info["px_per_unit"]
    zc = info["cam_loc"][2]
    for half in range(2):
        crop = im.crop((half * W // 2, 0, (half + 1) * W // 2, H))
        canvas = Image.new("RGB", (crop.width, crop.height + 30), (30, 30, 30))
        canvas.paste(crop, (0, 0))
        d = ImageDraw.Draw(canvas)
        for k in range(0, crop.width, ppu // 2):
            s_units = (half * W // 2 + k) / ppu
            tall = (round(s_units * 2) % 2 == 0)
            d.line([(k, crop.height), (k, crop.height + (12 if tall else 6))], fill=(255, 255, 0))
            if tall:
                d.text((k + 2, crop.height + 13), f"{s_units:.0f}", fill=(255, 255, 0))
        for zz in range(-2, 3):
            py = H / 2 - (zz - zc) * ppu
            if 0 <= py < H:
                d.line([(0, py), (25, py)], fill=(0, 255, 255)); d.text((28, py - 6), f"z={zz}", fill=(0, 255, 255))
        canvas = canvas.resize((canvas.width * 2 // 3, canvas.height * 2 // 3), Image.LANCZOS)
        canvas.save(os.path.join(D, f"elev_{name}_{half + 1}.jpg"), quality=90)
print("ok")
