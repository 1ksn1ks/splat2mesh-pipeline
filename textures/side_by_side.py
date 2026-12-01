"""photo | render side-by-sides.

Usage: python textures/side_by_side.py <scene> <render_dir> 00804.jpg 00912.jpg ...
Writes <render_dir>/<frame>_sbs.jpg. Photos are read from <scene>/data/images.
"""
import os
import sys

from PIL import Image

if len(sys.argv) < 4:
    raise SystemExit("usage: python textures/side_by_side.py <scene> <render_dir> <frame.jpg> ...")
IMAGES = os.path.join(os.path.abspath(sys.argv[1]), "data", "images")
d = sys.argv[2]
for nm in sys.argv[3:]:
    r = Image.open(os.path.join(d, nm.replace(".jpg", "_render.png"))).convert("RGB")
    p = Image.open(os.path.join(IMAGES, nm)).convert("RGB").resize(r.size, Image.LANCZOS)
    s = Image.new("RGB", (r.width * 2 + 8, r.height), (255, 255, 255)); s.paste(p, (0, 0)); s.paste(r, (r.width + 8, 0))
    s.save(os.path.join(d, nm.replace(".jpg", "_sbs.jpg")), quality=88)
    print(os.path.join(d, nm.replace(".jpg", "_sbs.jpg")))
