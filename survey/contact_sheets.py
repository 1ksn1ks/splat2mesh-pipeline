"""Contact sheets of capture photos (labels: frame name + camera position).

Usage: python survey/contact_sheets.py <scene>
Writes <scene>/renders/survey/photos_contact_1.jpg and photos_contact_2.jpg.
"""
import json, os, sys
from PIL import Image, ImageDraw

if len(sys.argv) != 2:
    raise SystemExit("usage: python survey/contact_sheets.py <scene>")
S = os.path.abspath(sys.argv[1])
R = os.path.join(S, "renders", "survey")
os.makedirs(R, exist_ok=True)
tj = json.load(open(os.path.join(S, "data", "transforms.json")))
frames = tj["frames"]
idx = [round(i * (len(frames) - 1) / 47) for i in range(48)]
T, COLS = 330, 6
for sheet in range(2):
    chunk = idx[sheet * 24:(sheet + 1) * 24]
    img = Image.new("RGB", (COLS * T, 4 * (T + 16)), (15, 15, 15))
    d = ImageDraw.Draw(img)
    for k, i in enumerate(chunk):
        f = frames[i]
        th = Image.open(os.path.join(S, "data", f["file_path"])).convert("RGB")
        th.thumbnail((T, T), Image.LANCZOS)
        cx, cy = (k % COLS) * T, (k // COLS) * (T + 16)
        img.paste(th, (cx, cy + 16))
        p = [round(v, 1) for v in (f["transform_matrix"][0][3], f["transform_matrix"][1][3], f["transform_matrix"][2][3])]
        d.text((cx + 4, cy + 2), f"{os.path.basename(f['file_path'])}  cam x{p[0]} y{p[1]} z{p[2]}", fill=(255, 230, 120))
    out = os.path.join(R, f"photos_contact_{sheet + 1}.jpg")
    img.save(out, quality=85)
    print(out)
