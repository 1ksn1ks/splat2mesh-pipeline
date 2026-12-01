"""Pick evaluation views for a zone.

Usage: python survey/zone_views.py <scene> '<json targets>' [per_target] [exclude,comma,list]
targets: [[x, y, z, nx, ny, nz], ...] (point on the face + outward normal). Prints a comma-separated frame list.
"""
import json, os, sys
import numpy as np
if len(sys.argv) < 3:
    raise SystemExit("usage: python survey/zone_views.py <scene> '<json targets>' [per_target] [exclude]")
S = os.path.abspath(sys.argv[1])
tj = json.load(open(os.path.join(S, "data", "transforms.json")))
C = np.array([f["transform_matrix"] for f in tj["frames"]]); names = [os.path.basename(f["file_path"]) for f in tj["frames"]]
w2c = np.linalg.inv(C); pos = C[:, :3, 3]; fx, cx, W = tj["fl_x"], tj["cx"], tj["w"]
targets = json.loads(sys.argv[2]); per = int(sys.argv[3]) if len(sys.argv) > 3 else 2
excl = set(sys.argv[4].split(",")) if len(sys.argv) > 4 and sys.argv[4] else set()
picked = []
for t in targets:
    p = np.array(t[:3]); n = np.array(t[3:], float); n /= np.linalg.norm(n)
    pc = np.einsum("nij,j->ni", w2c[:, :3, :3], p) + w2c[:, :3, 3]
    u = fx * pc[:, 0] / np.maximum(-pc[:, 2], 1e-6) + cx; v = fx * -pc[:, 1] / np.maximum(-pc[:, 2], 1e-6) + cx
    d = np.linalg.norm(pos - p, axis=1); facing = ((pos - p) @ n) / d
    ok = (pc[:, 2] < -1) & (np.abs(u - cx) < 0.25 * W) & (np.abs(v - cx) < 0.25 * W) & (d > 6) & (d < 25) & (facing > 0.5)
    k = 0
    for i in np.flatnonzero(ok)[np.argsort(-(facing / np.sqrt(d))[ok])]:
        if names[i] in excl or names[i] in picked: continue
        if all(np.linalg.norm(pos[i] - pos[names.index(q)]) > 3.0 for q in picked):
            picked.append(names[i]); k += 1
        if k == per: break
print(",".join(picked))
