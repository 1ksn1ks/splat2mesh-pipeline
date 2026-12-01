"""Convert a COLMAP text model into nerfstudio-style transforms.json + points.ply.

Reads cameras.txt / images.txt / points3D.txt, converts each COLMAP world-to-camera pose
(OpenCV camera axes) into a camera-to-world matrix with OpenGL camera axes (x right, y up,
z back, the transforms.json / Blender convention), and applies a 4x4 world alignment (rotation +
translation + optional uniform scale) so cameras and sparse points share one frame. Camera rotations
stay orthonormal; positions and points get the full transform. Recorded like nerfstudio as
`applied_transform` (rigid 3x4) + `applied_scale`: p_out = applied_scale * (applied_transform @ [p, 1]).

Usage:
    python colmap/colmap_to_transforms.py <scene>/data/sparse/0 \
        --world-align <scene>/data/world_align.json \
        --images-rel images --out-dir <scene>/data
"""
import argparse
import json
import math
import os

import numpy as np


def qvec2rotmat(q):
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def read_cameras(path):
    cams = {}
    with open(path, "r") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            t = line.split()
            cams[int(t[0])] = {"model": t[1], "w": int(t[2]), "h": int(t[3]), "params": [float(v) for v in t[4:]]}
    return cams


def intrinsics(cam):
    m, p = cam["model"], cam["params"]
    out = {"w": cam["w"], "h": cam["h"], "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0}
    if m == "SIMPLE_PINHOLE":
        out.update(fl_x=p[0], fl_y=p[0], cx=p[1], cy=p[2])
    elif m == "PINHOLE":
        out.update(fl_x=p[0], fl_y=p[1], cx=p[2], cy=p[3])
    elif m == "SIMPLE_RADIAL":
        out.update(fl_x=p[0], fl_y=p[0], cx=p[1], cy=p[2], k1=p[3])
    elif m == "RADIAL":
        out.update(fl_x=p[0], fl_y=p[0], cx=p[1], cy=p[2], k1=p[3], k2=p[4])
    elif m == "OPENCV":
        out.update(fl_x=p[0], fl_y=p[1], cx=p[2], cy=p[3], k1=p[4], k2=p[5], p1=p[6], p2=p[7])
    else:
        raise ValueError(f"Unsupported COLMAP camera model {m}")
    return out


def iter_images(path):
    """Yield (image_id, qvec, tvec, camera_id, name); skips the POINTS2D lines."""
    with open(path, "r") as f:
        expect_image = True
        for line in f:
            if line.startswith("#"):
                continue
            if expect_image:
                if not line.strip():
                    continue
                t = line.split()
                yield int(t[0]), [float(v) for v in t[1:5]], [float(v) for v in t[5:8]], int(t[8]), " ".join(t[9:])
                expect_image = False
            else:
                expect_image = True


def read_points3d(path):
    xyz, rgb, ids = [], [], []
    with open(path, "r") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            t = line.split(maxsplit=8)
            ids.append(int(t[0]))
            xyz.append((float(t[1]), float(t[2]), float(t[3])))
            rgb.append((int(t[4]), int(t[5]), int(t[6])))
    return np.array(ids, dtype=np.int64), np.array(xyz, dtype=np.float64), np.array(rgb, dtype=np.uint8)


def write_points_ply(path, xyz, rgb):
    data = np.empty(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    data["x"], data["y"], data["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    data["red"], data["green"], data["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(xyz)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    tmp = path + ".partial"
    with open(tmp, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(data.tobytes())
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sparse_dir", help="COLMAP text model folder (cameras.txt, images.txt, points3D.txt)")
    ap.add_argument("--world-align", help="JSON with a 4x4 'matrix' (COLMAP world -> output world); identity if omitted")
    ap.add_argument("--images-rel", default="images", help="Image folder, relative to the output transforms.json")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--points-name", default="points.ply")
    args = ap.parse_args()

    W = np.eye(4)
    if args.world_align:
        W = np.array(json.load(open(args.world_align))["matrix"], dtype=np.float64)
        assert W.shape == (4, 4) and np.allclose(W[3], [0, 0, 0, 1])
    # W may be a similarity (uniform scale): split into scale s and rotation R so camera rotations stay orthonormal
    A = W[:3, :3]
    s = float(np.cbrt(np.linalg.det(A)))
    Rw = A / s
    assert np.allclose(Rw @ Rw.T, np.eye(3), atol=1e-5), "world alignment must be rotation * uniform scale"

    cams = read_cameras(os.path.join(args.sparse_dir, "cameras.txt"))
    frames, intr_per_frame = [], []
    for image_id, q, t, cam_id, name in iter_images(os.path.join(args.sparse_dir, "images.txt")):
        w2c = np.eye(4)
        w2c[:3, :3] = qvec2rotmat(q)
        w2c[:3, 3] = t
        c2w = np.linalg.inv(w2c)
        c2w[:3, 1:3] *= -1          # OpenCV camera axes -> OpenGL camera axes
        out_c2w = np.eye(4)         # COLMAP world -> aligned world (rotation only on the axes, full W on the position)
        out_c2w[:3, :3] = Rw @ c2w[:3, :3]
        out_c2w[:3, 3] = A @ c2w[:3, 3] + W[:3, 3]
        c2w = out_c2w
        frames.append({"file_path": f"{args.images_rel}/{name}", "transform_matrix": c2w.tolist(), "colmap_im_id": image_id})
        intr_per_frame.append(intrinsics(cams[cam_id]))
    frames_intr = sorted(zip(frames, intr_per_frame), key=lambda fi: fi[0]["file_path"])
    frames = [f for f, _ in frames_intr]
    intr_per_frame = [i for _, i in frames_intr]

    out = {"camera_model": "OPENCV"}
    shared = all(i == intr_per_frame[0] for i in intr_per_frame)
    if shared:
        out.update(intr_per_frame[0])
        out["camera_angle_x"] = 2 * math.atan(out["w"] / (2 * out["fl_x"]))
    else:
        for f, i in zip(frames, intr_per_frame):
            f.update(i)
    # nerfstudio convention: p_out = applied_scale * (applied_transform @ [p, 1])
    rigid = np.eye(4); rigid[:3, :3] = Rw; rigid[:3, 3] = W[:3, 3] / s
    out["applied_transform"] = rigid[:3].tolist()
    out["applied_scale"] = s
    out["ply_file_path"] = args.points_name
    out["frames"] = frames

    os.makedirs(args.out_dir, exist_ok=True)
    tpath = os.path.join(args.out_dir, "transforms.json")
    with open(tpath + ".partial", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    os.replace(tpath + ".partial", tpath)

    ids, xyz, rgb = read_points3d(os.path.join(args.sparse_dir, "points3D.txt"))
    xyz_al = xyz @ W[:3, :3].T + W[:3, 3]
    write_points_ply(os.path.join(args.out_dir, args.points_name), xyz_al, rgb)
    print(json.dumps({"frames": len(frames), "shared_intrinsics": shared, "points": int(len(xyz)), "world_scale": s,
                      "transforms_json": tpath, "points_ply": os.path.join(args.out_dir, args.points_name)}))


if __name__ == "__main__":
    main()
