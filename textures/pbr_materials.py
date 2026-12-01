"""Procedural PBR material library (Blender). Patterns are in world metres (objects have identity transforms),
3D noise needs no projection and oriented patterns use a box projection picked from the surface normal, so nothing
stretches. Every material: base colour (photo-matched, calibrated) x subtle variation x AO/grime dirt, roughness, normal.

    import pbr_materials as pm
    pm.configure(scene_dir)
    lib = pm.Library(colours)              # colours: type -> linear RGB (from calibrate())
    mat = lib.get("plaster_white", zone="B1")
"""
import json
import os

import bpy

WORK = None


def configure(scene):
    """Point the library at <scene>/textures/work (photo medians live there)."""
    global WORK
    WORK = os.path.join(os.path.abspath(scene), "textures", "work")

# material-slot name suffix -> material type
TYPE_OF = {
    "render_white": "plaster_white", "fascia_soffit_white": "plaster_white", "render_ochre": "plaster_ochre",
    "timber_screen": "corten_screen", "roof_seam_metal": "roof_sheet", "anthracite": "anthracite", "door_dark": "anthracite",
    "glass_dark": "glass", "concrete": "concrete", "carport_back_wall": "concrete", "carport_floor": "asphalt",
    "asphalt": "asphalt", "terrace_grass": "grass", "grass": "grass", "canopy_fabric": "canopy", "paving": "paving",
    "hedge": "hedge", "roof_hatch_red": "red_metal", "soil": "soil", "gravel": "gravel",
}
# fallback linear albedos (used when a zone has no photo sample for a type)
DEFAULT_LIN = {
    "plaster_white": (0.80, 0.79, 0.74), "plaster_ochre": (0.72, 0.38, 0.09), "corten_screen": (0.30, 0.17, 0.08),
    "roof_sheet": (0.22, 0.28, 0.34), "anthracite": (0.05, 0.055, 0.06), "glass": (0.02, 0.022, 0.025),
    "concrete": (0.33, 0.31, 0.27), "asphalt": (0.10, 0.10, 0.10), "grass": (0.08, 0.13, 0.03), "canopy": (0.80, 0.78, 0.70),
    "paving": (0.40, 0.38, 0.34), "hedge": (0.03, 0.07, 0.02), "red_metal": (0.40, 0.05, 0.03), "soil": (0.15, 0.09, 0.05),
    "gravel": (0.35, 0.33, 0.30),
}
# types whose photo median is dominated by shading/reflection: use the default albedo, not the sample
SAMPLE_UNRELIABLE = {"glass", "anthracite"}
SHADED_SLOTS = {"fascia_soffit_white", "carport_back_wall"}   # sample is shadowed; take the type colour from other slots


def srgb_to_lin(c):
    c = c / 255.0
    return [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]


def calibrate(zone, white_albedo=0.80):
    """Photo medians (work/<zone>_matcolours.json) -> linear albedo per type. One scale factor for the zone, set so the
    white render's median luminance maps to white_albedo (photo = albedo x overcast irradiance)."""
    import numpy as np
    if WORK is None:
        raise RuntimeError("call pbr_materials.configure(scene) before calibrate()")
    r = json.load(open(os.path.join(WORK, f"{zone}_matcolours.json")))
    samples = {}
    for nm, v in r["materials"].items():
        suf = nm.split("_", 1)[1]
        if v["srgb"] is None or suf in SHADED_SLOTS or suf not in TYPE_OF:
            continue
        samples.setdefault(TYPE_OF[suf], []).append((v["texels"], np.array(srgb_to_lin(np.array(v["srgb"])))))
    out = dict(DEFAULT_LIN)
    if "plaster_white" not in samples:
        return out, None
    wl = max(samples["plaster_white"], key=lambda t: t[0])[1]
    k = white_albedo / float(0.2126 * wl[0] + 0.7152 * wl[1] + 0.0722 * wl[2])
    for t, lst in samples.items():
        if t in SAMPLE_UNRELIABLE:
            continue
        c = max(lst, key=lambda t_: t_[0])[1] * k
        out[t] = tuple(float(min(0.85, max(0.01, x))) for x in c)
    return out, k


class _NB:
    """Tiny node-building helper."""
    def __init__(self, mat):
        self.nt = mat.node_tree; self.nt.nodes.clear(); self.x = 0

    def n(self, typ, **props):
        node = self.nt.nodes.new(typ); node.location = (self.x, 0); self.x += 40
        for k, v in props.items():
            setattr(node, k, v)
        return node

    def link(self, a, b):
        self.nt.links.new(a, b)

    def math(self, op, a, b=None, clamp=False):
        m = self.n("ShaderNodeMath", operation=op, use_clamp=clamp)
        for i, v in enumerate((a, b)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                m.inputs[i].default_value = v
            else:
                self.link(v, m.inputs[i])
        return m.outputs[0]

    def mix_col(self, fac, a, b, blend="MIX"):
        m = self.n("ShaderNodeMix", data_type="RGBA", blend_type=blend)
        sock = {s.identifier: s for s in m.inputs}
        for key, v in (("Factor_Float", fac), ("A_Color", a), ("B_Color", b)):
            if isinstance(v, (int, float)):
                sock[key].default_value = v
            elif isinstance(v, tuple):
                sock[key].default_value = (*v[:3], 1.0)
            else:
                self.link(v, sock[key])
        return next(s for s in m.outputs if s.identifier == "Result_Color")

    def noise(self, vec, scale, detail=2.0, rough=0.5):
        t = self.n("ShaderNodeTexNoise")
        t.inputs["Scale"].default_value = scale; t.inputs["Detail"].default_value = detail; t.inputs["Roughness"].default_value = rough
        self.link(vec, t.inputs["Vector"])
        return t.outputs["Fac"]

    def scale_vec(self, vec, sx, sy, sz):
        m = self.n("ShaderNodeVectorMath", operation="MULTIPLY"); m.inputs[1].default_value = (sx, sy, sz)
        self.link(vec, m.inputs[0]); return m.outputs[0]


class Library:
    def __init__(self, colours, roof_seam_axis="y"):
        self.colours = colours; self.cache = {}; self._variant = None

    def get(self, typ, zone, variant=None):
        """variant: roof_sheet -> seam-line direction in degrees (from +X, horizontal)."""
        key = f"{zone}_{typ}" + ("" if variant is None else f"_{int(variant)}")
        if key not in self.cache:
            mat = bpy.data.materials.get(key) or bpy.data.materials.new(key)
            mat.use_nodes = True
            self._variant = variant
            getattr(self, "_" + typ)(mat, self.colours.get(typ, DEFAULT_LIN[typ]))
            self.cache[key] = mat
        return self.cache[key]

    # ---------------------------------------------------------------- shared pieces
    def _base(self, mat):
        b = _NB(mat)
        tc = b.n("ShaderNodeTexCoord"); geo = b.n("ShaderNodeNewGeometry")
        out = b.n("ShaderNodeOutputMaterial"); bsdf = b.n("ShaderNodeBsdfPrincipled")
        b.link(bsdf.outputs["BSDF"], out.inputs["Surface"])
        return b, tc.outputs["Object"], geo.outputs["Normal"], bsdf

    def _plane2d(self, b, p, n):
        """Box projection: walls facing X -> (y, z); facing Y -> (x, z); horizontal -> (x, y). Returns a vector (u, v, 0)."""
        sp = b.n("ShaderNodeSeparateXYZ"); b.link(p, sp.inputs[0])
        sn = b.n("ShaderNodeSeparateXYZ"); b.link(n, sn.inputs[0])
        ax = b.math("ABSOLUTE", sn.outputs[0]); ay = b.math("ABSOLUTE", sn.outputs[1]); az = b.math("ABSOLUTE", sn.outputs[2])
        fx = b.math("GREATER_THAN", ax, ay)                      # 1: wall faces X
        h = b.math("ADD", b.math("MULTIPLY", sp.outputs[1], fx), b.math("MULTIPLY", sp.outputs[0], b.math("SUBTRACT", 1.0, fx)))
        horiz = b.math("GREATER_THAN", az, 0.7)
        u = b.math("ADD", b.math("MULTIPLY", sp.outputs[0], horiz), b.math("MULTIPLY", h, b.math("SUBTRACT", 1.0, horiz)))
        v = b.math("ADD", b.math("MULTIPLY", sp.outputs[1], horiz), b.math("MULTIPLY", sp.outputs[2], b.math("SUBTRACT", 1.0, horiz)))
        cv = b.n("ShaderNodeCombineXYZ"); b.link(u, cv.inputs[0]); b.link(v, cv.inputs[1])
        return cv.outputs[0]

    def _dirt(self, b, p, colour, ao_amt=0.18, grime=0.05, streaks=0.0):
        """colour x AO darkening x large grime noise x vertical rain streaks."""
        ao = b.n("ShaderNodeAmbientOcclusion"); ao.inputs["Distance"].default_value = 0.6; ao.samples = 16
        aof = b.math("ADD", b.math("MULTIPLY", ao.outputs["AO"], ao_amt), 1.0 - ao_amt)
        g = b.math("ADD", b.math("MULTIPLY", b.noise(p, 0.35, 3.0), 2 * grime), 1.0 - grime)
        f = b.math("MULTIPLY", aof, g)
        if streaks:
            st = b.noise(b.scale_vec(p, 6.0, 6.0, 0.35), 1.0, 2.0)
            f = b.math("MULTIPLY", f, b.math("ADD", b.math("MULTIPLY", st, 2 * streaks), 1.0 - streaks))
        return b.mix_col(1.0, colour, self._grey(b, f), "MULTIPLY")

    def _grey(self, b, fac):
        c = b.n("ShaderNodeCombineColor")
        for i in range(3):
            b.link(fac, c.inputs[i])
        return c.outputs[0]

    def _vary(self, b, p, rgb, amp, scale):
        f = b.math("ADD", b.math("MULTIPLY", b.noise(p, scale, 3.0), 2 * amp), 1.0 - amp)
        return b.mix_col(1.0, rgb, self._grey(b, f), "MULTIPLY")

    def _bump(self, b, bsdf, height, strength, distance):
        bm = b.n("ShaderNodeBump"); bm.inputs["Strength"].default_value = strength; bm.inputs["Distance"].default_value = distance
        b.link(height, bm.inputs["Height"]); b.link(bm.outputs["Normal"], bsdf.inputs["Normal"])

    def _finish(self, b, bsdf, colour, rough, metal=0.0):
        if isinstance(colour, tuple):
            bsdf.inputs["Base Color"].default_value = (*colour, 1.0)
        else:
            b.link(colour, bsdf.inputs["Base Color"])
        if isinstance(rough, (int, float)):
            bsdf.inputs["Roughness"].default_value = rough
        else:
            b.link(rough, bsdf.inputs["Roughness"])
        bsdf.inputs["Metallic"].default_value = metal

    # ---------------------------------------------------------------- material types
    def _plaster(self, mat, rgb):
        b, p, n, bsdf = self._base(mat)
        c = self._vary(b, p, rgb, 0.03, 1.5)
        c = self._dirt(b, p, c, ao_amt=0.20, grime=0.04, streaks=0.035)
        self._bump(b, bsdf, b.noise(p, 70.0, 6.0, 0.6), 0.10, 0.003)          # fine stucco
        self._finish(b, bsdf, c, 0.9)

    _plaster_white = _plaster
    _plaster_ochre = _plaster

    def _concrete(self, mat, rgb):
        b, p, n, bsdf = self._base(mat)
        c = self._vary(b, p, rgb, 0.08, 2.5)
        c = self._vary(b, p, c, 0.04, 25.0)
        c = self._dirt(b, p, c, ao_amt=0.25, grime=0.06, streaks=0.04)
        self._bump(b, bsdf, b.noise(p, 90.0, 4.0, 0.7), 0.12, 0.003)
        self._finish(b, bsdf, c, 0.88)

    def _asphalt(self, mat, rgb):
        b, p, n, bsdf = self._base(mat)
        c = self._vary(b, p, rgb, 0.15, 160.0)
        c = self._vary(b, p, c, 0.06, 1.2)
        c = self._dirt(b, p, c, ao_amt=0.2, grime=0.05)
        self._bump(b, bsdf, b.noise(p, 220.0, 2.0), 0.25, 0.002)
        self._finish(b, bsdf, c, 0.95)

    def _anthracite(self, mat, rgb):
        b, p, n, bsdf = self._base(mat)
        c = self._dirt(b, p, self._vary(b, p, rgb, 0.05, 8.0), ao_amt=0.15, grime=0.03)
        self._finish(b, bsdf, c, 0.45, 0.5)

    def _red_metal(self, mat, rgb):
        self._anthracite(mat, rgb)

    def _glass(self, mat, rgb):
        """Dark glass with the roller-shutter slats seen behind it in the photos (5 cm period)."""
        b, p, n, bsdf = self._base(mat)
        sp = b.n("ShaderNodeSeparateXYZ"); b.link(p, sp.inputs[0])
        slat = b.math("SINE", b.math("MULTIPLY", sp.outputs[2], 6.2832 / 0.05))
        f = b.math("ADD", b.math("MULTIPLY", slat, 0.12), 1.0)
        c = b.mix_col(1.0, rgb, self._grey(b, f), "MULTIPLY")
        self._finish(b, bsdf, c, 0.06)
        bsdf.inputs["Specular IOR Level"].default_value = 0.6

    def _roof_sheet(self, mat, rgb):
        """Standing-seam sheet: raised seams every 0.50 m running down the fall line. The seam direction comes from the
        variant (degrees from +X); the stripe coordinate is the horizontal distance across the seams."""
        import math as _m
        b, p, n, bsdf = self._base(mat)
        sp = b.n("ShaderNodeSeparateXYZ"); b.link(p, sp.inputs[0])
        ang = _m.radians((self._variant if self._variant is not None else 0.0) + 90.0)   # across the seams
        coord = b.math("ADD", b.math("MULTIPLY", sp.outputs[0], _m.cos(ang)), b.math("MULTIPLY", sp.outputs[1], _m.sin(ang)))
        fr = b.math("FRACT", b.math("DIVIDE", coord, 0.50))
        dist = b.math("MULTIPLY", b.math("ABSOLUTE", b.math("SUBTRACT", fr, 0.5)), 0.50)   # metres from the seam line
        ridge = b.math("SUBTRACT", 1.0, b.math("DIVIDE", b.math("MINIMUM", dist, 0.02), 0.02))
        c = b.mix_col(b.math("MULTIPLY", ridge, 0.35), rgb, tuple(min(0.85, x * 1.35) for x in rgb))
        c = self._vary(b, p, c, 0.05, 0.8)
        c = self._dirt(b, p, c, ao_amt=0.15, grime=0.05)
        self._bump(b, bsdf, ridge, 0.6, 0.02)
        self._finish(b, bsdf, c, 0.42, 0.6)

    def _corten_screen(self, mat, rgb):
        """Laser-cut weathering-steel screen, cut through (alpha 0). Slots in two sizes (0.24 x 0.085 m and 0.15 x 0.06 m),
        horizontal or vertical, chosen per irregular patch; each patch also shifts its rows, so the pattern doesn't line up.
        Scale from renders/b1/fac_north.png (panels ~1.5 m, slots 0.15-0.25 m); ~40 % open."""
        b, p, n, bsdf = self._base(mat)
        uv = self._plane2d(b, p, n)

        def slots(vec, w, h, mortar, thr, offset):
            br = b.n("ShaderNodeTexBrick")
            br.inputs["Color1"].default_value = (0, 0, 0, 1); br.inputs["Color2"].default_value = (1, 1, 1, 1)
            br.inputs["Mortar"].default_value = (1, 1, 1, 1); br.inputs["Scale"].default_value = 1.0
            br.inputs["Mortar Size"].default_value = mortar; br.inputs["Bias"].default_value = 0.0
            br.inputs["Brick Width"].default_value = w; br.inputs["Row Height"].default_value = h
            br.offset = offset; br.offset_frequency = 1
            b.link(vec, br.inputs["Vector"])
            sep = b.n("ShaderNodeSeparateColor"); b.link(br.outputs["Color"], sep.inputs[0])
            return b.math("MULTIPLY", b.math("SUBTRACT", 1.0, br.outputs["Fac"]), b.math("GREATER_THAN", sep.outputs[0], thr))

        def shifted(vec, k):   # per-patch row shift so neighbouring patches don't align
            sh = b.math("MULTIPLY", b.math("FLOOR", b.math("MULTIPLY", b.noise(vec, 1.1 + k, 1.0), 6.0)), 0.113)
            sw = b.n("ShaderNodeSeparateXYZ"); b.link(vec, sw.inputs[0])
            cv = b.n("ShaderNodeCombineXYZ"); b.link(b.math("ADD", sw.outputs[0], sh), cv.inputs[0])
            b.link(b.math("ADD", sw.outputs[1], b.math("MULTIPLY", sh, 0.31)), cv.inputs[1])
            return cv.outputs[0]
        sw = b.n("ShaderNodeSeparateXYZ"); b.link(uv, sw.inputs[0])
        rot = b.n("ShaderNodeCombineXYZ"); b.link(sw.outputs[1], rot.inputs[0]); b.link(sw.outputs[0], rot.inputs[1])
        horiz = b.math("GREATER_THAN", b.noise(uv, 1.6, 1.5), 0.5)
        big = b.math("GREATER_THAN", b.noise(uv, 2.3, 1.5), 0.47)

        def layer(vec, k):
            s_big = slots(shifted(vec, k), 0.24, 0.085, 0.028, 0.48, 0.41)
            s_small = slots(shifted(vec, k + 0.5), 0.15, 0.06, 0.022, 0.44, 0.29)
            return b.math("ADD", b.math("MULTIPLY", s_big, big), b.math("MULTIPLY", s_small, b.math("SUBTRACT", 1.0, big)))
        hole = b.math("ADD", b.math("MULTIPLY", layer(uv, 0.0), horiz), b.math("MULTIPLY", layer(rot.outputs[0], 0.25), b.math("SUBTRACT", 1.0, horiz)))
        c = self._vary(b, p, rgb, 0.12, 6.0)                                       # rust mottling
        c = self._dirt(b, p, c, ao_amt=0.12, grime=0.05)
        b.link(b.math("SUBTRACT", 1.0, hole, clamp=True), bsdf.inputs["Alpha"])
        self._bump(b, bsdf, b.noise(p, 120.0, 3.0), 0.08, 0.002)
        self._finish(b, bsdf, c, 0.7, 0.25)

    def _canopy(self, mat, rgb):
        b, p, n, bsdf = self._base(mat)
        c = self._dirt(b, p, self._vary(b, p, rgb, 0.04, 3.0), ao_amt=0.15, grime=0.06)
        self._bump(b, bsdf, b.noise(p, 400.0, 1.0), 0.05, 0.001)
        self._finish(b, bsdf, c, 0.8)

    def _paving(self, mat, rgb):
        """Concrete pavers 0.40 x 0.20 m, stretcher bond, per-paver tone, grooved joints."""
        b, p, n, bsdf = self._base(mat)
        uv = self._plane2d(b, p, n)
        br = b.n("ShaderNodeTexBrick")
        br.inputs["Color1"].default_value = (*[x * 0.92 for x in rgb], 1); br.inputs["Color2"].default_value = (*[min(0.85, x * 1.08) for x in rgb], 1)
        br.inputs["Mortar"].default_value = (*[x * 0.6 for x in rgb], 1); br.inputs["Scale"].default_value = 1.0
        br.inputs["Mortar Size"].default_value = 0.006; br.inputs["Brick Width"].default_value = 0.40; br.inputs["Row Height"].default_value = 0.20
        b.link(uv, br.inputs["Vector"])
        c = self._dirt(b, p, self._vary(b, p, br.outputs["Color"], 0.06, 30.0), ao_amt=0.2, grime=0.08)
        self._bump(b, bsdf, b.math("SUBTRACT", 1.0, br.outputs["Fac"]), 0.4, 0.004)
        self._finish(b, bsdf, c, 0.85)

    def _grass(self, mat, rgb):
        b, p, n, bsdf = self._base(mat)
        c = b.mix_col(b.noise(p, 0.8, 3.0), tuple(x * 0.75 for x in rgb), (rgb[0] * 1.5, rgb[1] * 1.2, rgb[2] * 0.9))
        c = self._vary(b, p, c, 0.18, 45.0)
        c = self._dirt(b, p, c, ao_amt=0.15, grime=0.05)
        self._bump(b, bsdf, b.noise(p, 120.0, 4.0, 0.7), 0.35, 0.01)
        self._finish(b, bsdf, c, 0.98)

    def _hedge(self, mat, rgb):
        b, p, n, bsdf = self._base(mat)
        c = self._vary(b, p, rgb, 0.3, 18.0)
        self._bump(b, bsdf, b.noise(p, 25.0, 5.0, 0.7), 0.6, 0.03)
        self._finish(b, bsdf, c, 0.9)

    def _soil(self, mat, rgb):
        b, p, n, bsdf = self._base(mat)
        c = self._vary(b, p, self._vary(b, p, rgb, 0.12, 1.0), 0.1, 40.0)
        self._bump(b, bsdf, b.noise(p, 30.0, 4.0, 0.7), 0.4, 0.02)
        self._finish(b, bsdf, c, 0.97)

    def _gravel(self, mat, rgb):
        b, p, n, bsdf = self._base(mat)
        vo = b.n("ShaderNodeTexVoronoi"); vo.inputs["Scale"].default_value = 60.0; b.link(p, vo.inputs["Vector"])
        sep = b.n("ShaderNodeSeparateColor"); b.link(vo.outputs["Color"], sep.inputs[0])
        f = b.math("ADD", b.math("MULTIPLY", sep.outputs[0], 0.35), 0.82)
        c = b.mix_col(1.0, rgb, self._grey(b, f), "MULTIPLY")
        self._bump(b, bsdf, vo.outputs["Distance"], 0.5, 0.01)
        self._finish(b, bsdf, c, 0.9)


def assign_zone(zone, collection, lib):
    """Replace every material slot of the zone's objects with the library material of its type (geometry untouched)."""
    n = 0
    for o in bpy.data.collections[collection].all_objects:
        if o.type != "MESH":
            continue
        for slot in o.material_slots:
            if slot.material is None:
                continue
            suf = slot.material.name.split("_", 1)[1].split(".")[0]
            typ = TYPE_OF.get(suf)
            if typ:
                slot.material = lib.get(typ, zone); n += 1
    return n
