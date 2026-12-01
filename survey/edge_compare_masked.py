"""Masked variant of survey/edge_compare.py: same 1-px edge extraction, statistics restricted to a part's mask.

  python survey/edge_compare_masked.py PHOTO MODEL_RGBA.png OUT.jpg [--splat SPLAT.png] [--dilate 12] [--title T] [--json OUT.json]

Mask = model alpha (> 0.5) dilated by --dilate px. Inside the mask:
  match_pct      share of model edge pixels within 1 px of a photo edge (template definition)
  med_model_px   median distance from model edges to the nearest photo edge
  med_photo_px   median distance from photo edges to the nearest model edge (completeness)
The same numbers for the splat render vs the photo (--splat) serve as the baseline for that view.
"""
import argparse, json, os, sys
import numpy as np
from scipy import ndimage
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from edge_compare import extract_thinned_edges, make_3panel_edge_compare  # noqa: E402


def stats(ref_e, cand_e, mask):
    r = ref_e & mask; c = cand_e & mask
    if not r.any() or not c.any():
        return {"match_pct": 0.0, "med_model_px": float("nan"), "med_photo_px": float("nan"), "n_model_edges": int(c.sum())}
    r_dil = ndimage.binary_dilation(r, iterations=1)
    d_c = ndimage.distance_transform_edt(~r)[c]
    d_r = ndimage.distance_transform_edt(~c)[r]
    return {"match_pct": round(100.0 * float((c & r_dil).sum()) / float(c.sum()), 1), "med_model_px": round(float(np.median(d_c)), 2),
            "med_photo_px": round(float(np.median(d_r)), 2), "n_model_edges": int(c.sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photo"); ap.add_argument("model"); ap.add_argument("out")
    ap.add_argument("--splat"); ap.add_argument("--dilate", type=int, default=12)
    ap.add_argument("--title", default="view"); ap.add_argument("--thresh", type=float, default=32.0)
    ap.add_argument("--json")
    ap.add_argument("--mask", help="RGBA render of the part alone; its alpha defines the mask (MODEL may then include neighbours as occluders)")
    a = ap.parse_args()
    model = Image.open(a.model).convert("RGBA")
    W, H = model.size
    photo = Image.open(a.photo).convert("RGB").resize((W, H), Image.Resampling.LANCZOS)
    alpha = np.asarray(Image.open(a.mask).convert("RGBA") if a.mask else model)[..., 3] > 127
    if a.mask:
        # only the part's visible pixels count: where a neighbour (present only in MODEL) is in front, the colours of the
        # MODEL render and the part-alone render (same lighting) differ
        part = np.asarray(Image.open(a.mask).convert("RGBA")).astype(np.int16)[..., :3]
        full = np.asarray(model).astype(np.int16)[..., :3]
        alpha &= np.abs(full - part).max(-1) <= 10
    mask = ndimage.binary_dilation(alpha, iterations=a.dilate)
    bg = Image.new("RGB", (W, H), (128, 128, 128)); bg.paste(model, (0, 0), model)
    model_rgb = bg
    pe = extract_thinned_edges(np.asarray(photo).astype(np.float64), a.thresh)
    me = extract_thinned_edges(np.asarray(model_rgb).astype(np.float64), a.thresh)
    res = {"view": a.title, "model": stats(pe, me, mask), "mask_px": int(mask.sum())}
    if a.splat:
        sp = Image.open(a.splat).convert("RGB").resize((W, H), Image.Resampling.LANCZOS)
        se = extract_thinned_edges(np.asarray(sp).astype(np.float64), a.thresh)
        res["splat_baseline"] = stats(pe, se, mask)
    # visual: template 3-panel on the masked area (outside mask dimmed)
    def dim(im):
        arr = np.asarray(im.convert("RGB")).astype(np.float32); arr[~mask] *= 0.35
        return Image.fromarray(arr.astype(np.uint8))
    panel, _, _ = make_3panel_edge_compare(dim(photo), dim(model_rgb), title=a.title, edge_thresh=a.thresh)
    d = ImageDraw.Draw(panel)
    m = res["model"]; txt = f"MASKED: model match={m['match_pct']}% med(model->photo)={m['med_model_px']}px med(photo->model)={m['med_photo_px']}px"
    if a.splat:
        s = res["splat_baseline"]; txt += f" | splat baseline match={s['match_pct']}% med={s['med_model_px']}px"
    d.rectangle([0, H + 0, panel.width, H + 26], fill=(0, 0, 0)); d.text((10, H + 8), txt, fill=(255, 255, 120))
    panel.save(a.out, quality=92)
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
