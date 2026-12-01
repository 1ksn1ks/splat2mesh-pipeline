"""Three-panel edge check between a photo (or splat render) and a matched model render.

    python survey/edge_compare.py ref.jpg render.jpg out.jpg --title "Front"

extract_thinned_edges and make_3panel_edge_compare are what edge_compare_masked calls.
"""
import argparse

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

_REF_EDGE = np.array([255, 140, 0], dtype=np.float64)
_MODEL_EDGE = np.array([40, 120, 255], dtype=np.float64)


def extract_thinned_edges(rgb, thresh=32.0):
    """Boolean HxW map. A pixel is an edge when its central difference is a ridge above thresh."""
    arr = np.asarray(rgb, dtype=np.float64)
    gray = arr[..., :3].mean(axis=2) if arr.ndim == 3 else arr
    dx = np.zeros_like(gray)
    dy = np.zeros_like(gray)
    dx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    dy[1:-1, :] = gray[2:, :] - gray[:-2, :]
    strength = np.hypot(dx, dy)
    along_x = np.abs(dx) >= np.abs(dy)
    ridge = np.zeros(gray.shape, dtype=bool)
    mid = strength[:, 1:-1]
    ridge[:, 1:-1] = along_x[:, 1:-1] & (mid >= strength[:, :-2]) & (mid >= strength[:, 2:])
    mid_y = strength[1:-1, :]
    ridge[1:-1, :] |= (~along_x[1:-1, :]) & (mid_y >= strength[:-2, :]) & (mid_y >= strength[2:, :])
    return ridge & (strength > float(thresh))


def make_3panel_edge_compare(ref_im, model_im, title="View", edge_thresh=32.0):
    """Return (PIL image, match percent, median model-edge distance in pixels).

    The canvas is taller than the photos so a caption fits under the row.
    """
    ref = ref_im.convert("RGB")
    model = model_im.convert("RGB")
    if model.size != ref.size:
        model = model.resize(ref.size, Image.Resampling.LANCZOS)
    ref_rgb = np.asarray(ref, dtype=np.float64)
    model_rgb = np.asarray(model, dtype=np.float64)
    ref_e = extract_thinned_edges(ref_rgb, edge_thresh)
    model_e = extract_thinned_edges(model_rgb, edge_thresh)
    if model_e.any() and ref_e.any():
        near_ref = ndimage.binary_dilation(ref_e, iterations=1)
        distance = ndimage.distance_transform_edt(~ref_e)
        match_pct = 100.0 * float(np.count_nonzero(model_e & near_ref)) / float(np.count_nonzero(model_e))
        median_px = float(np.median(distance[model_e]))
    else:
        match_pct, median_px = 0.0, 0.0

    def marked(base, edges, colour):
        painted = base.copy()
        painted[edges] = colour
        return painted

    overlay = model_rgb * 0.55
    overlay[ref_e] = _REF_EDGE
    overlay[model_e] = _MODEL_EDGE
    overlay[ref_e & model_e] = (255.0, 255.0, 255.0)
    panels = (
        marked(ref_rgb, ref_e, _REF_EDGE),
        marked(model_rgb, model_e, _MODEL_EDGE),
        overlay,
    )
    height, width = ref_rgb.shape[:2]
    gap = 6
    canvas = Image.new("RGB", (width * 3 + gap * 2, height + 32), (16, 16, 18))
    for index, panel in enumerate(panels):
        chip = Image.fromarray(np.clip(panel, 0, 255).astype(np.uint8))
        canvas.paste(chip, (index * (width + gap), 0))
    ImageDraw.Draw(canvas).text(
        (8, height + 8),
        f"{title}   match {match_pct:.0f}%   median {median_px:.1f}px",
        fill=(230, 230, 230),
    )
    return canvas, match_pct, median_px


def main():
    parser = argparse.ArgumentParser(description="Write a three-panel edge comparison image.")
    parser.add_argument("reference")
    parser.add_argument("render")
    parser.add_argument("output")
    parser.add_argument("--title", default="Matched view")
    parser.add_argument("--thresh", type=float, default=32.0)
    args = parser.parse_args()
    image, match_pct, median_px = make_3panel_edge_compare(
        Image.open(args.reference),
        Image.open(args.render),
        title=args.title,
        edge_thresh=args.thresh,
    )
    image.save(args.output, quality=90)
    print(f"Saved {args.output} | match={match_pct:.1f}% | median={median_px:.2f}px")


if __name__ == "__main__":
    main()
