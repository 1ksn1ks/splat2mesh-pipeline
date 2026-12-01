# Pipeline

One scene folder per site. Scripts in this repo take that folder as an argument (or take a file inside `parts/` and find the folder from it). Nothing in the scene folder is committed here.

```text
<scene>/
  scene_config.json
  room_inventory.json
  splat.blend                 # splat opened in Blender
  scene.blend                 # assembled mesh (assemble_scene writes this)
  data/
    images/                   # drone frames
    sparse/0/                 # COLMAP text model (cameras.txt, images.txt, points3D.txt)
    world_align.json          # rigid level, then the metric scale
    transforms.json           # nerfstudio / Blender camera poses
    points.ply
    splat.ply
  parts/                      # agent-written mesh modules
  survey/                     # agent-written measurement JSON
  textures/work/              # UV dump, depth, <scene_name>_uv.blend
  textures/atlas/             # baked <zone>_<tier>.jpg
  renders/
  export/<scene_name>_<tier>.glb
```

`scene_config.json` paths are relative to the scene folder. `survey/zone_check.ps1` runs Blender with that folder as the working directory, so `parts` and `scene.blend` resolve. Set `"splat_object"` when the splat is not named `export_30000`.

```json
{
  "scene_name": "site_a",
  "splat_object": "export_30000",
  "paths": {
    "splat_ply": "data/splat.ply",
    "sparse_points_ply": "data/points.ply",
    "transforms_json": "data/transforms.json",
    "parts_dir": "parts",
    "textures_dir": "textures",
    "output_blend": "scene.blend",
    "renders_dir": "renders"
  },
  "coordinate_system": {
    "ply_up_axis": "Y",
    "room_yaw_deg": 0.0,
    "zone_frames": {"room": {"origin": [0, 0, 0], "yaw_deg": 0, "roll_deg": 0, "pitch_deg": 0}}
  },
  "render": {"engine": "CYCLES", "samples_preview": 16, "resolution": [1080, 1080]}
}
```

`room_inventory.json` is the zone list. A zone id `B1` and name `West wing` become the Blender collection `B1_west_wing`, unless the zone sets `collection`. `atlas_px` is the ultra atlas (default 4096; use 1024 on a large flat zone). `atlas_margin` defaults to 0.004 at 2048 px and above, otherwise 0.008. `roof_seam_axis` is `x` or `y` (default `y`) for the standing-seam shader.

```json
{
  "scene": "site_a",
  "units": "metres",
  "zones": [
    {"id": "B1", "name": "West wing", "atlas_px": 4096, "roof_seam_axis": "y"}
  ]
}
```

Part modules call `import scene_helpers`. `uv_prep.py` and `assemble_scene.py` put `sync/` on `sys.path` before loading parts.

---

## 1. Frames

The agent extracts the drone 360 (or a slow orbit) into `<scene>/data/images`. Lock exposure and white balance. Keep overlap, and revisit the same walls so bundle adjustment can close the loop. This repo has no capture script.

## 2. COLMAP → poses

The agent runs COLMAP and writes a text model to `<scene>/data/sparse/0`. The agent also writes a rigid `data/world_align.json`: a 4×4 matrix (ground plane on Z = 0, Z up, uniform scale still 1) under the key `matrix`. Then:

```text
python colmap/colmap_to_transforms.py <scene>/data/sparse/0 ^
    --world-align <scene>/data/world_align.json ^
    --images-rel images --out-dir <scene>/data
```

That writes `data/transforms.json` and `data/points.ply` in one frame. Camera axes are OpenGL (the transforms.json / Blender convention). Run this again after the metric scale in step 4 so poses and points pick up metres.

## 3. Gaussian splat

Train with Brush or nerfstudio from the COLMAP model. Export `data/splat.ply`. Open it in Blender 5.3 or newer and save `<scene>/splat.blend`. Leave the splat object named `export_30000`, or set `splat_object` in `scene_config.json`. Do not apply the object transform on a Gaussian-splat object.

The agent inspects the splat through MCP for Blender (`execute_blender_code`, `look`, `get_scene_info`) in the already-open Blender. Novel viewpoints in a splat are soft. Capture poses in `transforms.json` are the sharp reference.

## 4. Survey and scale

| When | Script | What the agent does |
| --- | --- | --- |
| Overview of the flight | `python survey/contact_sheets.py <scene>` | Reads the contact sheets in `<scene>/renders/survey/` and lists buildings, ground, and clutter. |
| Orthographic splat views | `blender -b <scene>/splat.blend --python survey/zone_ortho_splat.py -- <spec.json>` | Writes the spec: centre, look direction, width, height, clip, ppm. Optional `splat_object`. |
| Metre grid on those renders | `python survey/zone_annotate.py <render_dir> [--road-yaw-deg DEG]` | Pass the road yaw only when a facade follows the road rather than world X/Y. |
| Zone list | no script | Splits the site into zones that share a floor, wall, or roof. Writes `room_inventory.json` with footprints that cover the site once. Names each zone. |
| Sharp photos of one face | `python survey/zone_views.py <scene> "<json targets>" [per_target] [exclude.csv]` | Targets are `[x, y, z, nx, ny, nz]` (point on the face and its outward normal). Uses the printed frame list for checks. |
| Door and crossing scale | `python survey/apply_scale.py <scene>` | Measures real lengths and writes the JSON below. Does not hard-code a building. |

`apply_scale.py` reads `<scene>/survey/scale_door_rows.json` and, if the site has a painted crossing, `scale_crosswalk_period.json`. The scale is the median metres-per-unit. Assumed door height is 2.05 m (`assumed_door_m`). Assumed stripe period is 1.0 m (`assumed_period_m`: one stripe plus one gap). `px_per_unit` defaults to 400. Each photo needs `floor` and `top` (row of the opening). If both `frame_top` and `transom_bar` are present, set `"use": "frame"` or `"use": "leaf"`. Drop a bad measurement with `exclude`, or leave it out of the file.

```json
{
  "assumed_door_m": 2.05,
  "px_per_unit": 400,
  "exclude": [],
  "front_door": {"01003.jpg": {"floor": 587, "top": 149}}
}
```

```json
{
  "assumed_period_m": 1.0,
  "north_crossing": [{"period_units": 0.57}]
}
```

`python survey/elev_panels.py <scene>` draws rulers on elevation renders the agent already saved under `<scene>/renders/scale/` (`elev_log.json`, `elev_<name>.png`). A facade that needs its own plane sweep is a script the agent writes into the scene folder. It is part of that scan, not of this repo.

After `apply_scale.py`, run `colmap_to_transforms.py` again with the updated `world_align.json`.

## 5. Clean mesh, one zone at a time

The agent rebuilds each zone as quad-friendly primitives, not as a decimated splat mesh. For each zone it:

1. Reads the sharp capture views and the orthos. Lists the real parts. Marks splat floaters, shadows, and glass reflections so they are not modeled.
2. Writes `<scene>/parts/<zone>_geom.py` with `load_params()` and `primitives(P)`, and a `build(root, cfg)` module that uses `scene_helpers` (collections, frames, materials). The Blender collection name matches `room_inventory.json`.
3. Fits planes and levels from `points.ply` / the splat and stores them in `<zone>_params.json` next to the geom module.
4. Pushes a preview into the open Blender:

```text
python sync/sync_zone_to_blender.py <scene>/parts/<zone>_params.json
```

The scene folder is the parent of `parts/`. The script talks to MCP for Blender on `127.0.0.1:9876`. If Blender is closed, it says so and exits 0.

5. Assembles, renders the zone and the splat from the evaluation frames, and scores 1 px edges:

```text
powershell -File survey/zone_check.ps1 -Scene <scene> -Collection B1_west_wing ^
    -Views 00884.jpg,00762.jpg,00473.jpg,00405.jpg,00597.jpg,00926.jpg ^
    -Out <scene>/renders/b1_check -ParamsFile <scene>/parts/b1_params.json ^
    -SplatBlend <scene>/splat.blend
```

`-Context` is a comma-separated list of neighbour collections rendered as occluders and not scored. `-SkipSplat` skips the splat baseline. `-SplatObject` overrides `export_30000`.

The bar is printed by the script: median model→photo edge distance ≤ 2 px in at least 5 views. The agent changes that zone's geom until the line says `MET`. A second agent reviews the compare images. The agent that built the zone does not grade it.

Matched cameras and the edge images are `survey/render_views.py` and `survey/edge_compare_masked.py` (mask from the model alpha, or from `--mask` when neighbours occlude the zone). `survey/edge_compare.py` is the unmasked 3-panel view.

`sync/assemble_scene.py` loads every `parts/*.py` that defines `build(root, cfg)`, except names that start with `_`:

```text
blender -b --python sync/assemble_scene.py -- --config <scene>/scene_config.json
```

Run that with the working directory set to `<scene>` when the config paths are relative.

## 6. Textures

Slot names on the mesh are `{zoneId}_{suffix}`. `textures/pbr_materials.py` maps the suffix:

`render_white`, `fascia_soffit_white`, `render_ochre`, `timber_screen`, `roof_seam_metal`, `anthracite`, `door_dark`, `glass_dark`, `concrete`, `carport_back_wall`, `carport_floor`, `asphalt`, `terrace_grass`, `grass`, `canopy_fabric`, `paving`, `hedge`, `roof_hatch_red`, `soil`, `gravel`.

| Order | Script | Agent |
| --- | --- | --- |
| 1 | `blender -b --python textures/uv_prep.py -- --scene <scene>` | Waits for `UV_DONE` and `DEPTH_DONE`. One atlas UV per zone, then a depth map from every capture pose. `--skip-depth` unwraps only. `--depth-only 1000` rerenders depth at 1000 px. Saves `<scene>/textures/work/<scene_name>_uv.blend`. |
| 2 | `blender -b <scene>/textures/work/<scene_name>_uv.blend --python textures/dump_mats.py -- --scene <scene> B1` | Confirms material names use the suffixes above. Omit the zone ids to dump every zone. |
| 3 | `python textures/mat_colours.py --scene <scene> B1` | Checks the photo medians in `textures/work/<zone>_matcolours.json` before trusting a procedural colour. |
| 4 | `python textures/bake_zone.py --scene <scene> B1` | Reads the bake report (cameras used, seam band, point-colour fallback). Rebakes a zone that stretched or missed a facade. |
| 5, optional | `blender -b <uv.blend> --python textures/render_pbr.py -- --scene <scene> --zones B1 --frames 00884.jpg --out <scene>/renders/pbr` | Lit overcast check of the procedural library. Cycles tries HIP, then CPU. |
| 6 | `blender -b <uv.blend> --python export/export_tiers.py -- --scene <scene>` | Confirms four GLBs and that the geometry hash still matches the UV step. |

`export/export_tiers.py` writes `<scene>/export/<scene_name>_ultra.glb`, `_high`, `_medium`, and `_low`. Each tier halves the atlas. Atlas materials are patched to `KHR_materials_unlit`. A zone with no baked jpg keeps the materials already on the mesh. `--tiers ultra,high` exports a subset.

## 7. Check the GLB against the photos

```text
blender -b --python textures/check_views.py -- --scene <scene> ^
    --glb <scene>/export/<scene_name>_high.glb --frames 00884.jpg,00597.jpg ^
    --out <scene>/renders/glb_check
python textures/side_by_side.py <scene> <scene>/renders/glb_check 00884.jpg 00597.jpg
```

The agent looks at each side-by-side. Photo on the left, GLB on the right. A miss here goes back to the zone geom or to that zone's bake, not to a new global script.

## What the agent does not put in this repo

Per-site footprints, fitted parameters, photos, splats, `.blend` files, atlases, and GLBs stay in the scene folder. A measurement trick that only exists because of one building is a file in that scene folder. This repo changes only when the same step should work on the next site.
