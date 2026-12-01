"""Crisp 3-panel 1-px outer + internal edge alignment helper (CLI + library).

Compares a reference image (e.g. Gaussian splat render or capture photo) against a
matched-camera 3D render without muddy 50/50 alpha blending:
  - Left   : Reference + thinned 1-px Magenta edges
  - Middle : 3D Render + thinned 1-px Cyan edges
  - Right  : Overlaid Magenta vs. Cyan edges (Yellow = exact match within 1 px)

Usage:
    python survey/edge_compare.py ref.jpg render.jpg out_compare.jpg --title "Front View"
Vendored from hinderling/splat-to-model (template/edge_compare.py).
"""
import argparse
import numpy as np
from scipy import ndimage
from PIL import Image, ImageDraw

MAGENTA = np.array([255, 45, 165], dtype=np.uint8)
CYAN = np.array([0, 235, 255], dtype=np.uint8)
YELLOW = np.array([255, 245, 90], dtype=np.uint8)


def extract_thinned_edges(rgb, thresh=32.0):
    """Extract 1-px non-maximum-suppressed silhouette and internal feature edges."""
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    gray = ndimage.gaussian_filter(gray, sigma=1.0)
    gx = ndimage.sobel(gray, axis=1)
    gy = ndimage.sobel(gray, axis=0)
    mag = np.hypot(gx, gy)
    ang = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0
    m_pad = np.pad(mag, 1, mode="edge")
    c = m_pad[1:-1, 1:-1]
    nms = (
        (((ang < 22.5) | (ang >= 157.5)) & (c >= m_pad[1:-1, :-2]) & (c >= m_pad[1:-1, 2:]))
        | (((ang >= 67.5) & (ang < 112.5)) & (c >= m_pad[:-2, 1:-1]) & (c >= m_pad[2:, 1:-1]))
        | (((ang >= 22.5) & (ang < 67.5)) & (c >= m_pad[:-2, :-2]) & (c >= m_pad[2:, 2:]))
        | (((ang >= 112.5) & (ang < 157.5)) & (c >= m_pad[:-2, 2:]) & (c >= m_pad[2:, :-2]))
    )
    edges = nms & (mag > thresh)
    nbrs = ndimage.convolve(edges.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), mode="constant")
    return edges & (nbrs >= 3)


def make_3panel_edge_compare(ref_im, model_im, title="View", edge_thresh=32.0):
    """Build a 3-panel edge-comparison PIL Image and return (image, match_pct, median_px_err)."""
    ref_rgb = np.asarray(ref_im.convert("RGB"))
    md_rgb = np.asarray(model_im.convert("RGB"))
    if ref_rgb.shape != md_rgb.shape:
        md_rgb = np.asarray(
            model_im.convert("RGB").resize((ref_rgb.shape[1], ref_rgb.shape[0]), Image.Resampling.LANCZOS)
        )
    H, W = ref_rgb.shape[:2]

    sp_e = extract_thinned_edges(ref_rgb, thresh=edge_thresh)
    md_e = extract_thinned_edges(md_rgb, thresh=edge_thresh)

    sp_dil = ndimage.binary_dilation(sp_e, iterations=1)
    md_dil = ndimage.binary_dilation(md_e, iterations=1)
    match = (sp_e & md_dil) | (md_e & sp_dil)

    if sp_e.any() and md_e.any():
        d_md = ndimage.distance_transform_edt(~sp_e)[md_e]
        d_sp = ndimage.distance_transform_edt(~md_e)[sp_e]
        med_px = float(np.median(np.concatenate([d_md, d_sp])))
        match_pct = 100.0 * float((md_e & sp_dil).sum()) / float(md_e.sum() + 1e-6)
    else:
        med_px, match_pct = 0.0, 0.0

    p1 = ref_rgb.copy()
    p1[sp_e] = (p1[sp_e].astype(np.float32) * 0.25 + MAGENTA * 0.75).astype(np.uint8)

    p2 = md_rgb.copy()
    p2[md_e] = (p2[md_e].astype(np.float32) * 0.25 + CYAN * 0.75).astype(np.uint8)

    p3 = np.clip(md_rgb.astype(np.float32) * 0.70, 0, 255).astype(np.uint8)
    p3[sp_e] = (p3[sp_e].astype(np.float32) * 0.15 + MAGENTA * 0.85).astype(np.uint8)
    p3[md_e] = (p3[md_e].astype(np.float32) * 0.15 + CYAN * 0.85).astype(np.uint8)
    p3[match] = YELLOW

    out = Image.new("RGB", (W * 3 + 8, H + 26), (12, 13, 16))
    for i, (arr, lbl) in enumerate([
        (p1, f"REFERENCE + EDGES (Magenta) - {title}"),
        (p2, f"3D MODEL + EDGES (Cyan) - {title}"),
        (p3, f"EDGE OVERLAY: med={med_px:.1f}px | match={match_pct:.0f}% (Yellow=Match)"),
    ]):
        im = Image.fromarray(arr)
        d = ImageDraw.Draw(im)
        d.rectangle([4, 4, W - 4, 26], fill=(0, 0, 0))
        d.text((10, 9), lbl, fill=(255, 255, 255))
        out.paste(im, (i * (W + 4), 0))

    df = ImageDraw.Draw(out)
    y0 = H + 5
    x_cur = 12
    for col, txt in [
        ((255, 45, 165), "Reference Edges"),
        ((0, 235, 255), "3D Model Edges"),
        ((255, 245, 90), "Exact Match (<=1px)"),
    ]:
        df.rectangle([x_cur, y0 + 2, x_cur + 12, y0 + 14], fill=col)
        df.text((x_cur + 17, y0 + 2), txt, fill=(225, 225, 225))
        x_cur += 17 + len(txt) * 6 + 22
    return out, match_pct, med_px


def main():
    p = argparse.ArgumentParser(description="Generate a 3-panel 1-px edge alignment comparison.")
    p.add_argument("reference", help="Path to reference image (splat render or photo)")
    p.add_argument("render", help="Path to 3D model render")
    p.add_argument("output", help="Path to output comparison image")
    p.add_argument("--title", default="Matched View")
    p.add_argument("--thresh", type=float, default=32.0)
    args = p.parse_args()

    out, match_pct, med_px = make_3panel_edge_compare(
        Image.open(args.reference),
        Image.open(args.render),
        title=args.title,
        edge_thresh=args.thresh,
    )
    out.save(args.output, quality=94)
    print(f"Saved {args.output} | match={match_pct:.1f}% | median_edge_err={med_px:.2f} px")


if __name__ == "__main__":
    main()
