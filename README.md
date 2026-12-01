# splat2mesh-pipeline

Drone 360 photos become a Gaussian splat, then an AI-rebuilt clean mesh, then PBR textures, then GLB tiers.

The scan itself (photos, COLMAP, splat, Blender files, atlases, GLBs) stays in a scene folder you pass to every script. This repository is only the tools.

```text
drone 360  →  COLMAP poses  →  Gaussian splat  →  AI-rebuilt mesh  →  PBR textures  →  GLB tiers
```

| Tier | Atlas |
| --- | --- |
| ultra | full resolution from `room_inventory.json` (`atlas_px`, default 4096) |
| high | half |
| medium | quarter |
| low | eighth |

## Credits

The rebuild loop (splat as the reference, zones, 1 px edge checks, Blender assembly) follows [hinderling/splat-to-model](https://github.com/hinderling/splat-to-model). `sync/scene_helpers.py`, `sync/assemble_scene.py`, and `survey/edge_compare.py` are taken from that template.

The live Blender session is driven through [MCP for Blender](https://github.com/ahujasid/mcp-for-blender) (`ahujasid/mcp-for-blender`): the agent looks at the splat and the mesh in the running app, and `sync/sync_zone_to_blender.py` pushes a zone preview over the add-on socket at `127.0.0.1:9876`.

## Layout

```text
colmap/     COLMAP text model → transforms.json + points.ply
survey/     contact sheets, orthos, scale, matched-camera renders, edge check
sync/       assemble parts, push one zone into the live Blender session
textures/   UV atlas, photo bake, procedural PBR, side-by-side checks
export/     one GLB per tier
```

Step-by-step, including what the agent writes for each new scan: [PIPELINE.md](PIPELINE.md).

## Requirements

- Python 3.10+ and `pip install -r requirements.txt` (numpy, scipy, pillow, torch). The photo bake runs on CPU.
- [Blender 5.3+](https://www.blender.org/) for native Gaussian-splat import and for every `blender -b --python` step.
- [COLMAP](https://colmap.github.io/) for the sparse model. A trainer such as [Brush](https://github.com/ArthurBrussee/brush) or [nerfstudio](https://docs.nerf.studio/) for the splat.
- MCP for Blender, connected to that Blender, while the agent is modeling.

Scene folders, images, `.blend`, `.ply`, `.glb`, and virtualenvs are gitignored. Do not commit them here.
