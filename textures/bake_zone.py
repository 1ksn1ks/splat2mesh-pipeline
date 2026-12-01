"""Bake photo colour into a zone's UV atlas (CPU torch).

    python textures/bake_zone.py --scene <scene> B1 [B2 ...]

Single best camera per texel, no multi-view blending:
  * a camera is valid for a texel if the surface faces it, the texel projects inside the photo and the rendered
    model depth along the photo ray (work/depth_1000.npy, bilinear) matches within 5 cm;
  * pass 1 scores cameras (cos/dist = most frontal + closest) per texel and per UV island, using only views
    within 45 deg of the normal;
  * pass 2 gives each texel the highest-ranked camera of its island that sees it -> large same-camera patches;
    else the texel's own best camera; texels with no camera within 45 deg use the best within 70 deg (reported);
  * per-camera RGB exposure gains, then a +-2 px blend band only where the camera changes.
Texels no photo sees take COLMAP point colours (data/points.ply). Islands are dilated into the padding.
Writes <scene>/textures/atlas/<zone>_<tier>.jpg (ultra/high/medium/low) + master PNG and textures/work/<zone>_bake.json.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "sync"))
import scene_layout  # noqa: E402

SCENE = WORK = ATLAS = None
DEV = torch.device("cpu")  # ROCm torch on this machine segfaults on the first kernel launch; CPU is fast enough
torch.set_num_threads(max(1, (os.cpu_count() or 8)))
K_RANK = 6                                   # cameras ranked per UV island
COS_PRIMARY = math.cos(math.radians(45.0))   # best camera must be within 45 deg of the surface normal
COS_FALLBACK = COS_PRIMARY                  # no grazing fallback: >45 deg views stretch; unseen texels are filled instead
DEPTH_TOL = 0.05                             # |model depth - photo ray| in metres
SEAM_BAND = 2                                # px blend band either side of a camera change
GAIN_TEXELS = 200_000
TIERS = ("ultra", "high", "medium", "low")  # each tier halves the previous one


def raster_uv(pos, uv, nrm, R):
    """Texel centres inside each UV triangle -> (rows, cols, world pos, normal)."""
    px = np.stack([uv[..., 0] * R - 0.5, (1.0 - uv[..., 1]) * R - 0.5], -1).astype(np.float64)  # (T,3,2) col,row
    rows, cols, P, N, T = [], [], [], [], []
    for t in range(len(px)):
        a, b, c = px[t]
        x0, x1 = int(max(np.floor(min(a[0], b[0], c[0])), 0)), int(min(np.ceil(max(a[0], b[0], c[0])), R - 1))
        y0, y1 = int(max(np.floor(min(a[1], b[1], c[1])), 0)), int(min(np.ceil(max(a[1], b[1], c[1])), R - 1))
        if x1 < x0 or y1 < y0:
            continue
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(den) < 1e-12:
            continue
        yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        xx = xx.ravel().astype(np.float64); yy = yy.ravel().astype(np.float64)
        w0 = ((b[1] - c[1]) * (xx - c[0]) + (c[0] - b[0]) * (yy - c[1])) / den
        w1 = ((c[1] - a[1]) * (xx - c[0]) + (a[0] - c[0]) * (yy - c[1])) / den
        w2 = 1.0 - w0 - w1
        m = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not m.any():
            continue
        w = np.stack([w0[m], w1[m], w2[m]], 1)
        rows.append(yy[m].astype(np.int32)); cols.append(xx[m].astype(np.int32))
        P.append((w @ pos[t].astype(np.float64)).astype(np.float32))
        N.append(np.repeat(nrm[t][None], m.sum(), 0)); T.append(np.full(m.sum(), t, np.int64))
    rows, cols, P, N, T = map(np.concatenate, (rows, cols, P, N, T))
    key = rows.astype(np.int64) * R + cols   # shared edges: keep one sample per texel
    _, first = np.unique(key, return_index=True)
    return rows[first], cols[first], P[first], N[first], T[first]


def read_ply_points(path):
    with open(path, "rb") as fh:
        hdr = []
        while True:
            line = fh.readline().decode("ascii").strip(); hdr.append(line)
            if line == "end_header":
                break
        off = fh.tell()
    tmap = {"float": "<f4", "float32": "<f4", "double": "<f8", "uchar": "u1", "uint8": "u1", "int": "<i4", "short": "<i2", "ushort": "<u2"}
    n = int(next(l for l in hdr if l.startswith("element vertex")).split()[-1])
    props = [(l.split()[2], tmap[l.split()[1]]) for l in hdr if l.startswith("property")]
    a = np.fromfile(path, dtype=np.dtype(props), count=n, offset=off)
    return np.stack([a["x"], a["y"], a["z"]], 1).astype(np.float32), np.stack([a["red"], a["green"], a["blue"]], 1).astype(np.float32)


def point_fallback(q, pts, col):
    """Mean colour of COLMAP points in the texel's voxel, 0.15 then 0.4 m voxels; misses stay empty and are filled by dilation."""
    out = torch.full((len(q), 3), -1.0, device=DEV)
    todo = torch.arange(len(q), device=DEV)
    for vs in (0.15, 0.4):   # coarser voxels pull in unrelated colour (lawn on loggia walls); the rest is filled from neighbours
        if len(todo) == 0:
            break
        def keyf(p):
            i = torch.floor(p / vs).long() + (1 << 20)
            return (i[:, 0] << 42) | (i[:, 1] << 21) | i[:, 2]
        kp = keyf(pts); uk, inv = torch.unique(kp, return_inverse=True)
        s = torch.zeros((len(uk), 3), device=DEV).index_add_(0, inv, col)
        c = torch.zeros(len(uk), device=DEV).index_add_(0, inv, torch.ones(len(inv), device=DEV))
        mean = s / c[:, None]
        kq = keyf(q[todo]); j = torch.searchsorted(uk, kq).clamp(max=len(uk) - 1)
        hit = uk[j] == kq
        out[todo[hit]] = mean[j[hit]]
        todo = todo[~hit]
    return out


def pushpull(img, mask):
    """img (3,H,W) float, mask (H,W) bool: smooth hole fill (pull: masked averages down a pyramid,
    push: bilinear upsampling back into the holes). Fills unseen faces and the island padding without blocky cells."""
    H, W = mask.shape
    if not mask.any():
        return img
    if min(H, W) <= 2:
        mean = (img * mask).sum((1, 2)) / mask.sum()
        return torch.where(mask[None], img, mean[:, None, None])
    acc = F.avg_pool2d((img * mask)[None], 2)[0]
    w = F.avg_pool2d(mask.float()[None, None], 2)[0, 0]
    coarse = pushpull(acc / w.clamp(min=1e-8), w > 0)
    up = F.interpolate(coarse[None], size=(H, W), mode="bilinear", align_corners=False)[0]
    return torch.where(mask[None], img, up)


def uv_islands(uv):
    """Triangle -> UV island id (triangles sharing an exact UV corner are connected)."""
    T = len(uv)
    q = np.round(uv.reshape(-1, 2).astype(np.float64) * (1 << 20)).astype(np.int64)
    _, kid = np.unique(q[:, 0] * (1 << 22) + q[:, 1], return_inverse=True)
    kid = kid.reshape(T, 3); nk = int(kid.max()) + 1
    lab = np.arange(T)
    while True:
        lk = np.full(nk, T, np.int64); np.minimum.at(lk, kid.ravel(), np.repeat(lab, 3))
        new = np.minimum(lab, lk[kid].min(1))
        new = new[new]                                    # pointer jumping
        if (new == lab).all():
            break
        lab = new
    return np.unique(lab, return_inverse=True)[1]


def bake(zone, cams, depth, frames_tj, pts, pcol):
    t0 = time.time()
    d = np.load(os.path.join(WORK, f"{zone}_tris.npz"))
    R = int(d["res"])
    nrm = d["nrm"]
    if zone.startswith("T") and (nrm[:, 2] < -0.3).mean() > 0.5:
        nrm = -nrm   # T4/T5 grids are wound downward; flip only the normals used for the view test (mesh untouched)
    rows, cols, P, N, TI = raster_uv(d["pos"], d["uv"], nrm, R)
    TV = torch.from_numpy(d["pos"]); TN = torch.from_numpy(nrm); TIt = torch.from_numpy(TI)
    ISL = torch.from_numpy(uv_islands(d["uv"])[TI]); n_isl = int(ISL.max()) + 1
    n = len(P); ncam = len(cams)
    Pt = torch.from_numpy(P); Nt = torch.from_numpy(N)
    f, cx, cy, w_img, h_img = frames_tj["fl_x"], frames_tj["cx"], frames_tj["cy"], frames_tj["w"], frames_tj["h"]
    DR = depth.shape[1]; s = DR / w_img
    lo, hi = Pt.min(0).values, Pt.max(0).values
    corners = torch.stack([torch.stack([x, y, z]) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    Rs = [torch.tensor(c[:3, :3], dtype=torch.float32) for c, _ in cams]
    Ts = [torch.tensor(c[:3, 3], dtype=torch.float32) for c, _ in cams]

    def valid(ci):
        """Texels camera ci sees: facing within the fallback angle, inside the photo, |model depth - ray| <= DEPTH_TOL."""
        Rm, t = Rs[ci], Ts[ci]
        if ((corners - t) @ Rm)[:, 2].gt(-0.1).all():
            return None
        tv = TV - t; tc = tv @ Rm; tz = -tc[..., 2]
        face = (-(TN * tv.mean(1)).sum(1)) > 0
        front = tz > 0.1; zs = tz.clamp(min=0.1)
        tu = cx + f * tc[..., 0] / zs; tvv = cy - f * tc[..., 1] / zs
        out = front.all(1) & ((tu < 0).all(1) | (tu > w_img).all(1) | (tvv < 0).all(1) | (tvv > h_img).all(1))
        tri_ok = face & front.any(1) & ~out
        if not tri_ok.any():
            return None
        idx = tri_ok[TIt].nonzero().squeeze(1)
        dv = Pt[idx] - t; dist = dv.norm(dim=1)
        cosv = -(Nt[idx] * dv).sum(1) / dist
        xc = dv @ Rm; zf = -xc[:, 2]
        ok = (cosv >= COS_FALLBACK) & (zf > 0.1)
        idx, xc, zf, dist, cosv = idx[ok], xc[ok], zf[ok], dist[ok], cosv[ok]
        u = cx + f * xc[:, 0] / zf; v = cy - f * xc[:, 1] / zf
        ok = (u > 1) & (u < w_img - 2) & (v > 1) & (v < h_img - 2)
        idx, u, v, dist, cosv = idx[ok], u[ok], v[ok], dist[ok], cosv[ok]
        if len(idx) == 0:
            return None
        Dm = torch.from_numpy(np.ascontiguousarray(depth[ci]))
        x = (u + 0.5) * s - 0.5; y = (v + 0.5) * s - 0.5
        x0 = x.floor().long().clamp(0, DR - 2); y0 = y.floor().long().clamp(0, DR - 2)
        fx = (x - x0).clamp(0, 1); fy = (y - y0).clamp(0, 1)
        d00, d01, d10, d11 = Dm[y0, x0], Dm[y0, x0 + 1], Dm[y0 + 1, x0], Dm[y0 + 1, x0 + 1]
        D = (d00 * (1 - fx) + d01 * fx) * (1 - fy) + (d10 * (1 - fx) + d11 * fx) * fy
        bg = torch.minimum(torch.minimum(d00, d01), torch.minimum(d10, d11)) <= 0
        ok = ~bg & ((dist - D).abs() <= DEPTH_TOL)
        idx, u, v, dist, cosv = idx[ok], u[ok], v[ok], dist[ok], cosv[ok]
        if len(idx) < 20:
            return None
        return idx, u, v, cosv / dist, cosv            # score: most frontal + closest = finest photo footprint

    # pass 1: best camera per texel (primary <=45 deg, fallback <=70 deg) and per-island camera scores
    best_p = torch.zeros(n); cam_p = torch.full((n,), -1, dtype=torch.long)
    best_f = torch.zeros(n); cam_f = torch.full((n,), -1, dtype=torch.long)
    isl_score = torch.zeros((n_isl, ncam))
    for ci in range(ncam):
        r = valid(ci)
        if r is None:
            continue
        idx, u, v, sc, cosv = r
        prim = cosv >= COS_PRIMARY
        ip, sp = idx[prim], sc[prim]
        up = sp > best_p[ip]; best_p[ip[up]] = sp[up]; cam_p[ip[up]] = ci
        uf = sc > best_f[idx]; best_f[idx[uf]] = sc[uf]; cam_f[idx[uf]] = ci
        if len(ip):
            isl_score[:, ci] = torch.bincount(ISL[ip], weights=sp, minlength=n_isl).float()
    topv, topc = torch.topk(isl_score, min(K_RANK, ncam), dim=1)
    topc[topv <= 0] = -1                                    # per island: cameras ranked by total primary score

    # pass 2: each texel takes the highest-ranked island camera that sees it (big same-camera patches);
    # else its own best primary camera; else (no camera within 45 deg) its best camera within 70 deg
    rank = torch.full((n,), 99, dtype=torch.long); colour = torch.zeros((n, 3)); label = torch.full((n,), -1, dtype=torch.long)
    gmask = torch.zeros(n, dtype=torch.bool); gmask[::max(1, n // GAIN_TEXELS)] = True
    gain_obs = []
    needed = set(topc[topc >= 0].tolist()) | set(cam_p[cam_p >= 0].tolist()) | set(cam_f[cam_f >= 0].tolist())
    for ci in sorted(needed):
        r = valid(ci)
        if r is None:
            continue
        idx, u, v, sc, cosv = r
        prim = cosv >= COS_PRIMARY
        hit = topc[ISL[idx]] == ci
        has = hit.any(1)
        rk = torch.full((len(idx),), 99, dtype=torch.long)
        rk = torch.where(prim & has, hit.float().argmax(1), rk)
        rk = torch.where(prim & ~has & (cam_p[idx] == ci), torch.full_like(rk, 10), rk)
        rk = torch.where((cam_p[idx] < 0) & (cam_f[idx] == ci), torch.full_like(rk, 20), rk)
        upd = rk < rank[idx]
        gs = gmask[idx] & prim
        take = upd | gs
        if not take.any():
            continue
        im = torch.from_numpy(np.array(Image.open(cams[ci][1]).convert("RGB"))).permute(2, 0, 1)[None].float()
        g = torch.stack([u[take] / (w_img - 1) * 2 - 1, v[take] / (h_img - 1) * 2 - 1], 1)[None, None]
        col = torch.zeros((len(idx), 3)); col[take] = F.grid_sample(im, g, mode="bilinear", align_corners=True)[0, :, 0].T
        iu = idx[upd]; rank[iu] = rk[upd]; colour[iu] = col[upd]; label[iu] = ci
        if gs.any():
            gain_obs.append((ci, idx[gs], col[gs]))

    # exposure: per-camera RGB gain vs the per-texel median over all cameras that see the gain texels (3 rounds)
    gain = torch.ones((ncam, 3))
    if gain_obs:
        oc = torch.cat([torch.full((len(t),), c, dtype=torch.long) for c, t, _ in gain_obs])
        ot = torch.cat([t for _, t, _ in gain_obs]); ov = torch.cat([v for _, _, v in gain_obs])
        good = (ov > 12).all(1) & (ov < 245).all(1)
        oc, ot, ov = oc[good], ot[good], ov[good]
        _, ot = torch.unique(ot, return_inverse=True)
        otn = ot.numpy()
        for _ in range(3):
            corr = ov * gain[oc]
            cons = torch.zeros((int(ot.max()) + 1, 3))
            for ch in range(3):
                vals = corr[:, ch].numpy()
                order = np.lexsort((vals, otn))
                ts = otn[order]; vs = vals[order]
                starts = np.r_[0, np.flatnonzero(np.diff(ts)) + 1]; cnt = np.diff(np.r_[starts, len(ts)])
                cons[ts[starts], ch] = torch.from_numpy(vs[starts + cnt // 2]).float()
            ratio = cons[ot] / ov
            for c in torch.unique(oc).tolist():
                m = oc == c
                if m.sum() >= 30:
                    gain[c] = ratio[m].median(0).values.clamp(0.5, 2.0)
            used_c = torch.unique(oc)
            gain[used_c] /= gain[used_c].median(0).values
    seen = label >= 0
    colour[seen] = (colour[seen] * gain[label[seen]]).clamp(0, 255)

    fb = ~seen
    if fb.any():
        colour[fb] = point_fallback(Pt[fb], pts, pcol)
    still = (colour < 0).any(1) | torch.isnan(colour).any(1)
    colour[still] = 0
    img = torch.zeros((3, R, R)); mask = torch.zeros((R, R), dtype=torch.bool); lab = torch.full((R, R), -1, dtype=torch.long)
    rr = torch.from_numpy(rows).long(); cc = torch.from_numpy(cols).long()
    img[:, rr, cc] = colour.T; mask[rr, cc] = ~still; lab[rr, cc] = label

    # narrow seam band: where neighbouring texels come from different cameras, blend over +-SEAM_BAND px
    diff = torch.zeros((R, R), dtype=torch.bool)
    dv_ = (lab[1:, :] != lab[:-1, :]) & (lab[1:, :] >= 0) & (lab[:-1, :] >= 0)
    diff[1:, :] |= dv_; diff[:-1, :] |= dv_
    dh_ = (lab[:, 1:] != lab[:, :-1]) & (lab[:, 1:] >= 0) & (lab[:, :-1] >= 0)
    diff[:, 1:] |= dh_; diff[:, :-1] |= dh_
    band = (F.max_pool2d(diff.float()[None, None], 2 * SEAM_BAND + 1, 1, SEAM_BAND)[0, 0] > 0) & mask
    kb = torch.ones((1, 1, 2 * SEAM_BAND + 1, 2 * SEAM_BAND + 1))
    num = F.conv2d((img * mask.float())[:, None], kb, padding=SEAM_BAND)[:, 0]
    den = F.conv2d(mask.float()[None, None], kb, padding=SEAM_BAND)[0, 0].clamp(min=1)
    img = torch.where(band[None], num / den, img)

    img = pushpull(img, mask)
    out = img.round().clamp(0, 255).byte().permute(1, 2, 0).numpy()
    master = Image.fromarray(out)
    master.save(os.path.join(ATLAS, f"{zone}_master.png"))
    for k, tier in enumerate(TIERS):
        r_ = R >> k
        im_t = master if r_ == R else master.resize((r_, r_), Image.LANCZOS)
        im_t.save(os.path.join(ATLAS, f"{zone}_{tier}.jpg"), quality=90, subsampling=0)
    used = torch.unique(label[seen])
    rep = {"zone": zone, "res": R, "texels": n, "islands": n_isl,
           "island_cam_frac": round(float((rank < 10).float().mean()), 4),
           "own_best_45_frac": round(float((rank == 10).float().mean()), 4),
           "fallback_70_frac": round(float((rank == 20).float().mean()), 4),
           "points_fallback_frac": round(float((fb & ~still).float().mean()), 4),
           "cams_used": int(len(used)), "mean_texels_per_cam": int(seen.sum()) // max(1, len(used)),
           "seam_band_frac": round(float(band.sum() / mask.sum()), 4),
           "gain_p5_p95": [round(float(x), 3) for x in torch.quantile(gain[used].mean(1), torch.tensor([0.05, 0.95]))] if len(used) else None,
           "seconds": round(time.time() - t0, 1)}
    json.dump(rep, open(os.path.join(WORK, f"{zone}_bake.json"), "w"), indent=1)
    print("BAKED", json.dumps(rep), flush=True)


def main():
    global SCENE, WORK, ATLAS
    ap = argparse.ArgumentParser(description="Bake photo colour into zone UV atlases.")
    ap.add_argument("--scene", required=True)
    ap.add_argument("zones", nargs="+")
    a = ap.parse_args(scene_layout.cli_args())
    SCENE, WORK, ATLAS, _ = scene_layout.texture_dirs(a.scene)
    zones = a.zones
    tj = json.load(open(os.path.join(SCENE, "data", "transforms.json")))
    names = json.load(open(os.path.join(WORK, "depth_frames.json")))
    fr = {os.path.basename(f["file_path"]): f for f in tj["frames"]}
    cams = [(np.array(fr[nm]["transform_matrix"], np.float64), os.path.join(SCENE, "data", "images", nm)) for nm in names]
    depth = np.load(os.path.join(WORK, "depth_1000.npy"), mmap_mode="r")
    p, c = read_ply_points(os.path.join(SCENE, "data", "points.ply"))
    pts, pcol = torch.from_numpy(p).to(DEV), torch.from_numpy(c).to(DEV)
    print("DEVICE", DEV, torch.get_num_threads(), "threads", flush=True)
    for z in zones:
        try:
            bake(z, cams, depth, tj, pts, pcol)
        except Exception as e:  # unattended batch: report and continue with the next zone
            import traceback; traceback.print_exc()
            print("BAKE_FAILED", z, repr(e), flush=True)


if __name__ == "__main__":
    main()
