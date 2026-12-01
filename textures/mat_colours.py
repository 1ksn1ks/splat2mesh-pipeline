"""Sample real photo colour per material (and per object x material) for a zone.

    python textures/mat_colours.py --scene <scene> B1 [B2 ...]

Texel subset of the zone's UV raster -> every camera that sees the texel within 45 deg with the model depth along the
ray matching within 5 cm (work/depth_1000.npy) -> per-camera RGB exposure gains (vs per-texel median, 3 rounds)
-> exposure-corrected per-texel median -> median per material, per object x material and per triangle.
Writes work/<zone>_matcolours.json (sRGB 0..255) and work/<zone>_tricolours.npy (per-triangle median, NaN if unseen).
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "sync"))
import scene_layout  # noqa: E402
import bake_zone as bz  # noqa: E402  (raster_uv, read_ply_points; main() is guarded)

WORK = SCENE = None
MAX_TEXELS = 400_000
COS_MIN = math.cos(math.radians(45.0))
DEPTH_TOL = 0.05


def group_median(keys, vals, nkeys):
    """Per-key median of vals (M,3) -> (nkeys,3), NaN where a key has no samples."""
    out = np.full((nkeys, 3), np.nan, np.float32)
    if len(keys) == 0:
        return out
    for ch in range(3):
        order = np.lexsort((vals[:, ch], keys)); ks = keys[order]; vs = vals[order, ch]
        st = np.r_[0, np.flatnonzero(np.diff(ks)) + 1]; cnt = np.diff(np.r_[st, len(ks)])
        out[ks[st], ch] = vs[st + cnt // 2]
    return out


def sample(zone, cams, depth, tj):
    d = np.load(os.path.join(WORK, f"{zone}_tris.npz")); R = int(d["res"])
    tm = json.load(open(os.path.join(WORK, f"{zone}_trimat.json")))
    nrm = d["nrm"]
    if zone.startswith("T") and (nrm[:, 2] < -0.3).mean() > 0.5:
        nrm = -nrm
    rows, cols, P, N, TI = bz.raster_uv(d["pos"], d["uv"], nrm, R)
    stride = max(1, len(P) // MAX_TEXELS)
    P, N, TI = P[::stride], N[::stride], TI[::stride]
    Pt, Nt = torch.from_numpy(P), torch.from_numpy(N)
    f, cx, cy, w_img, h_img = tj["fl_x"], tj["cx"], tj["cy"], tj["w"], tj["h"]
    DR = depth.shape[1]; s = DR / w_img
    oc, ot, ov = [], [], []
    for ci, (c2w, img_path) in enumerate(cams):
        Rm = torch.tensor(c2w[:3, :3], dtype=torch.float32); t = torch.tensor(c2w[:3, 3], dtype=torch.float32)
        dv = Pt - t; dist = dv.norm(dim=1); cosv = -(Nt * dv).sum(1) / dist
        xc = dv @ Rm; zf = -xc[:, 2]
        ok = (cosv >= COS_MIN) & (zf > 0.1)
        idx = ok.nonzero().squeeze(1)
        if len(idx) < 20:
            continue
        u = cx + f * xc[idx, 0] / zf[idx]; v = cy - f * xc[idx, 1] / zf[idx]
        ok = (u > 1) & (u < w_img - 2) & (v > 1) & (v < h_img - 2)
        idx, u, v = idx[ok], u[ok], v[ok]
        if len(idx) < 20:
            continue
        Dm = torch.from_numpy(np.ascontiguousarray(depth[ci]))
        x = (u + 0.5) * s - 0.5; y = (v + 0.5) * s - 0.5
        x0 = x.floor().long().clamp(0, DR - 2); y0 = y.floor().long().clamp(0, DR - 2)
        fx = (x - x0).clamp(0, 1); fy = (y - y0).clamp(0, 1)
        d00, d01, d10, d11 = Dm[y0, x0], Dm[y0, x0 + 1], Dm[y0 + 1, x0], Dm[y0 + 1, x0 + 1]
        D = (d00 * (1 - fx) + d01 * fx) * (1 - fy) + (d10 * (1 - fx) + d11 * fx) * fy
        bg = torch.minimum(torch.minimum(d00, d01), torch.minimum(d10, d11)) <= 0
        ok = ~bg & ((dist[idx] - D).abs() <= DEPTH_TOL)
        idx, u, v = idx[ok], u[ok], v[ok]
        if len(idx) < 20:
            continue
        im = torch.from_numpy(np.array(Image.open(img_path).convert("RGB"))).permute(2, 0, 1)[None].float()
        g = torch.stack([u / (w_img - 1) * 2 - 1, v / (h_img - 1) * 2 - 1], 1)[None, None]
        col = F.grid_sample(im, g, mode="bilinear", align_corners=True)[0, :, 0].T
        oc.append(np.full(len(idx), ci)); ot.append(idx.numpy()); ov.append(col.numpy())
    oc, ot, ov = np.concatenate(oc), np.concatenate(ot), np.concatenate(ov).astype(np.float32)
    gain = np.ones((len(cams), 3), np.float32)
    good = (ov > 8).all(1) & (ov < 250).all(1)
    for _ in range(3):
        cons = group_median(ot[good], ov[good] * gain[oc[good]], len(P))
        ratio = cons[ot] / np.maximum(ov, 1)
        m = good & np.isfinite(ratio).all(1)
        gm = group_median(oc[m], ratio[m], len(cams))
        gain = np.where(np.isfinite(gm), np.clip(gm, 0.5, 2.0), 1.0).astype(np.float32)
        used = np.unique(oc)
        gain[used] /= np.median(gain[used], 0)
    texcol = group_median(ot, np.clip(ov * gain[oc], 0, 255), len(P))   # exposure-corrected per-texel median
    seen = np.isfinite(texcol).all(1)
    tri_obj = np.array(tm["tri_obj"]); tri_mat = np.array(tm["tri_mat"])
    tcol = group_median(TI[seen], texcol[seen], len(d["pos"]))
    np.save(os.path.join(WORK, f"{zone}_tricolours.npy"), tcol)
    tex_mat = tri_mat[TI]; tex_obj = tri_obj[TI]
    rep = {"zone": zone, "texels_sampled": int(len(P)), "texels_seen": int(seen.sum()), "cams": int(len(np.unique(oc))),
           "materials": {}, "objects": {}}
    mc = group_median(tex_mat[seen], texcol[seen], len(tm["materials"]))
    for i, nm in enumerate(tm["materials"]):
        n = int((tex_mat[seen] == i).sum())
        rep["materials"][nm] = {"srgb": None if n == 0 else [round(float(x), 1) for x in mc[i]], "texels": n}
    key = tex_obj * len(tm["materials"]) + tex_mat
    oc_ = group_median(key[seen], texcol[seen], len(tm["objects"]) * len(tm["materials"]))
    cnt = np.bincount(key[seen], minlength=len(oc_))
    for k in np.flatnonzero(cnt >= 30):
        rep["objects"][f'{tm["objects"][k // len(tm["materials"])]}|{tm["materials"][k % len(tm["materials"])]}'] = \
            {"srgb": [round(float(x), 1) for x in oc_[k]], "texels": int(cnt[k])}
    json.dump(rep, open(os.path.join(WORK, f"{zone}_matcolours.json"), "w"), indent=1)
    print("COLOURS", zone, json.dumps(rep["materials"]), flush=True)


def main():
    global WORK, SCENE
    ap = argparse.ArgumentParser(description="Photo median colour per material slot.")
    ap.add_argument("--scene", required=True)
    ap.add_argument("zones", nargs="+")
    a = ap.parse_args(scene_layout.cli_args())
    SCENE, WORK, _, _ = scene_layout.texture_dirs(a.scene)
    tj = json.load(open(os.path.join(SCENE, "data", "transforms.json")))
    names = json.load(open(os.path.join(WORK, "depth_frames.json")))
    fr = {os.path.basename(f["file_path"]): f for f in tj["frames"]}
    cams = [(np.array(fr[nm]["transform_matrix"], np.float64), os.path.join(SCENE, "data", "images", nm)) for nm in names]
    depth = np.load(os.path.join(WORK, "depth_1000.npy"), mmap_mode="r")
    for z in a.zones:
        sample(z, cams, depth, tj)


if __name__ == "__main__":
    main()
