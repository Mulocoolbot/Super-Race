"""Headless Blender CLI generator 01: Monza track mesh split into 200 m sectors.

Reads assets/tracks/monza.json directly (single source of truth) and mirrors
sim-core's closed centripetal Catmull-Rom spline + arc-length LUT.
Outputs assets/models/3d/track_monza.glb.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from common.blender_utils import (
    MODELS_3D_DIR,
    TRACK_MONZA_PATH,
    clear_scene,
    compute_world_aabb_yup,
    create_empty,
    create_mesh_object,
    create_pbr_material,
    ensure_output_dirs,
    ensure_uv_layer,
    load_json,
    set_gltf_extras,
)
from common.gltf_export import export_glb

ROAD_DS_M = 4.0
SECTOR_LEN_M = 200.0
U_LAT_SAMPLES = [-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0]
DENSE_PER_SEG = 32
BARRIER_HEIGHT_M = 1.15
CAM_SPACING_TARGET_M = 300.0


def _catmull_rom_centripetal_2d(p0, p1, p2, p3, u: float):
    def knot(ti: float, a, b) -> float:
        d = math.hypot(b[0] - a[0], b[1] - a[1])
        return ti + math.sqrt(max(d, 1e-4))

    t0 = 0.0
    t1 = knot(t0, p0, p1)
    t2 = knot(t1, p1, p2)
    t3 = knot(t2, p2, p3)
    t = t1 + u * (t2 - t1)

    def lerp_pt(a, b, ta: float, tb: float):
        denom = tb - ta
        if abs(denom) < 1e-6:
            return a
        w0 = (tb - t) / denom
        w1 = (t - ta) / denom
        return (w0 * a[0] + w1 * b[0], w0 * a[1] + w1 * b[1])

    a1 = lerp_pt(p0, p1, t0, t1)
    a2 = lerp_pt(p1, p2, t1, t2)
    a3 = lerp_pt(p2, p3, t2, t3)
    b1 = lerp_pt(a1, a2, t0, t2)
    b2 = lerp_pt(a2, a3, t1, t3)
    return lerp_pt(b1, b2, t1, t2)


def _catmull_rom_scalar(v0: float, v1: float, v2: float, v3: float, u: float) -> float:
    u2 = u * u
    u3 = u2 * u
    return 0.5 * (
        2.0 * v1
        + (-v0 + v2) * u
        + (2.0 * v0 - 5.0 * v1 + 4.0 * v2 - v3) * u2
        + (-v0 + 3.0 * v1 - 3.0 * v2 + v3) * u3
    )


def build_spline_samples(cps: list[dict], ds: float = ROAD_DS_M):
    n = len(cps)
    dense = []
    for i in range(n):
        p0 = cps[(i + n - 1) % n]
        p1 = cps[i]
        p2 = cps[(i + 1) % n]
        p3 = cps[(i + 2) % n]
        for k in range(DENSE_PER_SEG):
            u = k / DENSE_PER_SEG
            x, y = _catmull_rom_centripetal_2d(
                (p0["x"], p0["y"]),
                (p1["x"], p1["y"]),
                (p2["x"], p2["y"]),
                (p3["x"], p3["y"]),
                u,
            )
            elev = _catmull_rom_scalar(
                p0["elevation"], p1["elevation"], p2["elevation"], p3["elevation"], u
            )
            dense.append(
                {
                    "x": x,
                    "y": y,
                    "z": elev,
                    "wl": p1["width_left"] + (p2["width_left"] - p1["width_left"]) * u,
                    "wr": p1["width_right"] + (p2["width_right"] - p1["width_right"]) * u,
                    "bl": p1["barrier_offset_left"]
                    + (p2["barrier_offset_left"] - p1["barrier_offset_left"]) * u,
                    "br": p1["barrier_offset_right"]
                    + (p2["barrier_offset_right"] - p1["barrier_offset_right"]) * u,
                    "s": 0.0,
                }
            )

    total_len = 0.0
    m = len(dense)
    for i in range(1, m):
        a, b = dense[i - 1], dense[i]
        total_len += math.hypot(b["x"] - a["x"], b["y"] - a["y"])
        b["s"] = total_len
    total_len += math.hypot(dense[0]["x"] - dense[-1]["x"], dense[0]["y"] - dense[-1]["y"])

    count = max(16, int(round(total_len / ds)))
    step = total_len / count
    samples = []
    cur = 0
    for i in range(count):
        target_s = i * step
        while cur + 1 < m and dense[cur + 1]["s"] < target_s:
            cur += 1
        nxt = (cur + 1) % m
        s0 = dense[cur]["s"]
        s1 = total_len if nxt == 0 else dense[nxt]["s"]
        t = max(0.0, min(1.0, (target_s - s0) / max(s1 - s0, 1e-6)))
        a, b = dense[cur], dense[nxt]
        samples.append(
            {
                "s": target_s,
                "x": a["x"] + (b["x"] - a["x"]) * t,
                "y": a["y"] + (b["y"] - a["y"]) * t,
                "z": a["z"] + (b["z"] - a["z"]) * t,
                "wl": a["wl"] + (b["wl"] - a["wl"]) * t,
                "wr": a["wr"] + (b["wr"] - a["wr"]) * t,
                "bl": a["bl"] + (b["bl"] - a["bl"]) * t,
                "br": a["br"] + (b["br"] - a["br"]) * t,
            }
        )

    for i in range(count):
        prv = samples[(i - 1) % count]
        nxt = samples[(i + 1) % count]
        dx = nxt["x"] - prv["x"]
        dy = nxt["y"] - prv["y"]
        ln = max(math.hypot(dx, dy), 1e-6)
        tx, ty = dx / ln, dy / ln
        # Right normal matches sim-core: normal = [tangent.y, -tangent.x]
        samples[i]["tx"] = tx
        samples[i]["ty"] = ty
        samples[i]["nx"] = ty
        samples[i]["ny"] = -tx

    return samples, total_len, step


def _asphalt_rgba(s: float, u_lat: float, curvature_hint: float) -> tuple[float, float, float, float]:
    # R: Gaussian racing/drying line biased toward inner corner side.
    line_center = max(-0.45, min(0.45, curvature_hint * 12.0))
    racing_line = math.exp(-((u_lat - line_center) / 0.34) ** 2)
    # G: deterministic puddle basins stronger near track edges and low frequency pockets.
    wave = 0.5 + 0.5 * math.sin(s * 0.017 + u_lat * 2.4) * math.cos(s * 0.043 - u_lat * 1.9)
    edge_basin = 0.35 + 0.65 * (abs(u_lat) ** 1.4)
    puddle_basin = max(0.0, min(1.0, wave * edge_basin))
    # B: edge wear rising near white lines.
    edge_wear = max(0.0, min(1.0, (abs(u_lat) ** 2.2) * 0.92))
    # A: macro asphalt aggregate variation.
    macro = 0.5 + 0.35 * math.sin(s * 0.011 + 0.7) * math.cos(s * 0.029 - u_lat * 0.8)
    macro = max(0.0, min(1.0, macro))
    return (
        max(0.0, min(1.0, racing_line)),
        puddle_basin,
        edge_wear,
        macro,
    )


def _curvature_at(samples: list[dict], idx: int) -> float:
    n = len(samples)
    a = samples[(idx - 2) % n]
    b = samples[(idx + 2) % n]
    dot = max(-1.0, min(1.0, a["tx"] * b["tx"] + a["ty"] * b["ty"]))
    cross = a["tx"] * b["ty"] - a["ty"] * b["tx"]
    ang = math.atan2(cross, dot)
    return ang / max(4.0 * ROAD_DS_M, 1.0)


def _build_sector_mesh(
    sector_id: int,
    samples: list[dict],
    ring_indices: list[int],
    asphalt_mat: bpy.types.Material,
    total_len: float,
) -> bpy.types.Object:
    bm = bmesh.new()
    uv_layer = ensure_uv_layer(bm, "UVMap")
    color_layer = bm.loops.layers.color.new("Color")

    cols = len(U_LAT_SAMPLES)
    rings_verts = []
    ring_meta = []

    for ri in ring_indices:
        smp = samples[ri]
        curv = _curvature_at(samples, ri)
        verts = []
        meta = []
        for u_lat in U_LAT_SAMPLES:
            lat_m = u_lat * smp["wl"] if u_lat < 0.0 else u_lat * smp["wr"]
            vx = smp["x"] + smp["nx"] * lat_m
            vy = smp["y"] + smp["ny"] * lat_m
            vz = smp["z"]
            verts.append(bm.verts.new((vx, vy, vz)))
            meta.append((smp["s"], lat_m, _asphalt_rgba(smp["s"], u_lat, curv)))
        rings_verts.append(verts)
        ring_meta.append(meta)

    for r in range(len(rings_verts) - 1):
        v0_row = rings_verts[r]
        v1_row = rings_verts[r + 1]
        m0_row = ring_meta[r]
        m1_row = ring_meta[r + 1]
        for c in range(cols - 1):
            f = bm.faces.new((v0_row[c], v0_row[c + 1], v1_row[c + 1], v1_row[c]))
            f.smooth = True
            corners = [
                (m0_row[c],),
                (m0_row[c + 1],),
                (m1_row[c + 1],),
                (m1_row[c],),
            ]
            for loop, (meta,) in zip(f.loops, corners):
                s_val, lat_m, rgba = meta
                # Wrap v cleanly across start/finish seam
                if r == len(rings_verts) - 2 and s_val < 10.0 and m0_row[c][0] > total_len * 0.5:
                    s_val += total_len
                loop[uv_layer].uv = (lat_m / 4.0, s_val / 4.0)
                loop[color_layer] = rgba

    s_start = round(samples[ring_indices[0]]["s"], 3)
    s_end = round(samples[ring_indices[-1]]["s"], 3)
    obj = create_mesh_object(f"SECTOR_{sector_id:03d}", bm, material=asphalt_mat, smooth=True)
    # Ensure Color attribute is marked active for glTF export.
    mesh: bpy.types.Mesh = obj.data
    if "Color" in mesh.color_attributes:
        mesh.color_attributes.active_color = mesh.color_attributes["Color"]
        mesh.color_attributes.render_color_index = list(mesh.color_attributes).index(
            mesh.color_attributes["Color"]
        )
    aabb_min, aabb_max = compute_world_aabb_yup(obj)
    set_gltf_extras(
        obj,
        {
            "sector_id": sector_id,
            "s_start": s_start,
            "s_end": s_end,
            "aabb_min": aabb_min,
            "aabb_max": aabb_max,
            "cull_category": "CarsAsphaltLandmarks",
        },
    )
    return obj


def _build_barriers(samples: list[dict], barrier_mat: bpy.types.Material) -> None:
    n = len(samples)
    bm_all = bmesh.new()
    for side_name, key, sign in (
        ("COLLIDER_Barrier_Left", "bl", -1.0),
        ("COLLIDER_Barrier_Right", "br", 1.0),
    ):
        bm = bmesh.new()
        uv_layer = ensure_uv_layer(bm, "UVMap")
        rows = []
        for smp in samples:
            offset = sign * smp[key]
            bx = smp["x"] + smp["nx"] * offset
            by = smp["y"] + smp["ny"] * offset
            bz = smp["z"]
            v_bot = bm.verts.new((bx, by, bz))
            v_top = bm.verts.new((bx, by, bz + BARRIER_HEIGHT_M))
            rows.append((v_bot, v_top, smp["s"]))

            # Combined collider geometry for canonical COLLIDER_Barrier node.
            ab = bm_all.verts.new((bx, by, bz))
            at = bm_all.verts.new((bx, by, bz + BARRIER_HEIGHT_M))
            rows[-1] = (v_bot, v_top, smp["s"], ab, at)

        for i in range(n):
            j = (i + 1) % n
            a0, a1, s0, ab0, at0 = rows[i]
            b0, b1, s1, ab1, at1 = rows[j]
            if sign < 0:
                f = bm.faces.new((a0, b0, b1, a1))
                bm_all.faces.new((ab0, ab1, at1, at0))
            else:
                f = bm.faces.new((b0, a0, a1, b1))
                bm_all.faces.new((ab1, ab0, at0, at1))
            for loop, uv in zip(
                f.loops,
                [(s0 / 4.0, 0.0), (s1 / 4.0, 0.0), (s1 / 4.0, 0.3), (s0 / 4.0, 0.3)],
            ):
                loop[uv_layer].uv = uv

        create_mesh_object(
            side_name,
            bm,
            material=barrier_mat,
            smooth=False,
            extras={"cull_category": "Environment", "side": side_name},
        )

    create_mesh_object(
        "COLLIDER_Barrier",
        bm_all,
        material=barrier_mat,
        smooth=False,
        extras={"cull_category": "Environment", "is_collider": True},
    )


def _build_apron_and_kerbs(
    samples: list[dict],
    kerbs: list[dict],
    gravel_traps: list[dict],
    grass_mat: bpy.types.Material,
    kerb_mat: bpy.types.Material,
    gravel_mat: bpy.types.Material,
) -> None:
    n = len(samples)
    # Grass runoff apron between white line and barrier.
    bm_grass = bmesh.new()
    uv_g = ensure_uv_layer(bm_grass, "UVMap")
    for side_w, side_b, sign in (("wl", "bl", -1.0), ("wr", "br", 1.0)):
        strips = []
        for smp in samples:
            p_in = (
                smp["x"] + smp["nx"] * (sign * smp[side_w]),
                smp["y"] + smp["ny"] * (sign * smp[side_w]),
                smp["z"] - 0.02,
            )
            p_out = (
                smp["x"] + smp["nx"] * (sign * (smp[side_b] + 10.0)),
                smp["y"] + smp["ny"] * (sign * (smp[side_b] + 10.0)),
                smp["z"] - 0.05,
            )
            strips.append((bm_grass.verts.new(p_in), bm_grass.verts.new(p_out), smp["s"]))
        for i in range(n):
            j = (i + 1) % n
            a0, a1, s0 = strips[i]
            b0, b1, s1 = strips[j]
            f = (
                bm_grass.faces.new((a1, a0, b0, b1))
                if sign < 0
                else bm_grass.faces.new((a0, a1, b1, b0))
            )
            for loop, uv in zip(
                f.loops,
                [(0.0, s0 / 12.0), (1.0, s0 / 12.0), (1.0, s1 / 12.0), (0.0, s1 / 12.0)],
            ):
                loop[uv_g].uv = uv
    create_mesh_object(
        "TRACK_Grass_Apron",
        bm_grass,
        material=grass_mat,
        smooth=False,
        extras={"cull_category": "Environment"},
    )

    # Raised painted kerbs from monza.json.
    bm_kerb = bmesh.new()
    uv_k = ensure_uv_layer(bm_kerb, "UVMap")
    for seg in kerbs:
        s0, s1 = seg["start_s_m"], seg["end_s_m"]
        width = seg["width_m"]
        sides = [-1.0, 1.0] if seg["side"] == "Both" else ([-1.0] if seg["side"] == "Left" else [1.0])
        seg_samples = [smp for smp in samples if s0 <= smp["s"] <= s1]
        if len(seg_samples) < 2:
            continue
        for sign in sides:
            rows = []
            for smp in seg_samples:
                base_off = smp["wl"] if sign < 0 else smp["wr"]
                v_in = bm_kerb.verts.new(
                    (
                        smp["x"] + smp["nx"] * (sign * (base_off - 0.35)),
                        smp["y"] + smp["ny"] * (sign * (base_off - 0.35)),
                        smp["z"] + 0.03,
                    )
                )
                v_out = bm_kerb.verts.new(
                    (
                        smp["x"] + smp["nx"] * (sign * (base_off + width)),
                        smp["y"] + smp["ny"] * (sign * (base_off + width)),
                        smp["z"] + 0.075,
                    )
                )
                rows.append((v_in, v_out, smp["s"]))
            for i in range(len(rows) - 1):
                a0, a1, sa = rows[i]
                b0, b1, sb = rows[i + 1]
                f = (
                    bm_kerb.faces.new((a1, a0, b0, b1))
                    if sign < 0
                    else bm_kerb.faces.new((a0, a1, b1, b0))
                )
                for loop, uv in zip(
                    f.loops,
                    [(0.0, sa / 2.0), (1.0, sa / 2.0), (1.0, sb / 2.0), (0.0, sb / 2.0)],
                ):
                    loop[uv_k].uv = uv
    create_mesh_object(
        "TRACK_Kerbs",
        bm_kerb,
        material=kerb_mat,
        smooth=False,
        extras={"cull_category": "PropsDebrisCrowd"},
    )

    # Gravel trap strips from monza.json.
    bm_grav = bmesh.new()
    uv_gr = ensure_uv_layer(bm_grav, "UVMap")
    for seg in gravel_traps:
        s0, s1 = seg["start_s_m"], seg["end_s_m"]
        inner, outer = seg["inner_offset_m"], seg["outer_offset_m"]
        sides = [-1.0, 1.0] if seg["side"] == "Both" else ([-1.0] if seg["side"] == "Left" else [1.0])
        seg_samples = [smp for smp in samples if s0 <= smp["s"] <= s1]
        if len(seg_samples) < 2:
            continue
        for sign in sides:
            rows = []
            for smp in seg_samples:
                v_in = bm_grav.verts.new(
                    (
                        smp["x"] + smp["nx"] * (sign * inner),
                        smp["y"] + smp["ny"] * (sign * inner),
                        smp["z"] - 0.005,
                    )
                )
                v_out = bm_grav.verts.new(
                    (
                        smp["x"] + smp["nx"] * (sign * outer),
                        smp["y"] + smp["ny"] * (sign * outer),
                        smp["z"] - 0.005,
                    )
                )
                rows.append((v_in, v_out, smp["s"]))
            for i in range(len(rows) - 1):
                a0, a1, sa = rows[i]
                b0, b1, sb = rows[i + 1]
                f = (
                    bm_grav.faces.new((a1, a0, b0, b1))
                    if sign < 0
                    else bm_grav.faces.new((a0, a1, b1, b0))
                )
                for loop, uv in zip(
                    f.loops,
                    [(0.0, sa / 6.0), (1.0, sa / 6.0), (1.0, sb / 6.0), (0.0, sb / 6.0)],
                ):
                    loop[uv_gr].uv = uv
    create_mesh_object(
        "TRACK_Gravel_Traps",
        bm_grav,
        material=gravel_mat,
        smooth=False,
        extras={"cull_category": "Environment"},
    )


def _build_trackside_cameras(samples: list[dict], total_len: float) -> None:
    cam_count = max(8, int(round(total_len / CAM_SPACING_TARGET_M)))
    span = total_len / cam_count
    # Ensure spacing stays cleanly inside 280-350 m for Monza.
    for idx in range(cam_count):
        s_start = idx * span
        s_end = min(total_len, (idx + 1) * span)
        s_mid = 0.5 * (s_start + s_end)
        smp = min(samples, key=lambda x: abs(x["s"] - s_mid))
        side = 1.0 if idx % 2 == 0 else -1.0
        offset = (smp["br"] if side > 0 else smp["bl"]) + 4.5
        loc = (
            smp["x"] + smp["nx"] * (side * offset),
            smp["y"] + smp["ny"] * (side * offset),
            smp["z"] + 8.5 + (idx % 3) * 1.5,
        )
        create_empty(
            f"CAM_Trackside_{idx + 1:02d}",
            location=loc,
            extras={
                "s_start": round(s_start, 2),
                "s_end": round(s_end, 2),
                "default_fov": 28.0 if idx % 2 == 0 else 32.0,
            },
        )


def build_track_monza() -> Path:
    ensure_output_dirs()
    clear_scene()
    data = load_json(TRACK_MONZA_PATH)
    samples, total_len, _step = build_spline_samples(data["control_points"], ds=ROAD_DS_M)

    asphalt_mat = create_pbr_material(
        "MAT_DynamicAsphalt",
        base_color=(0.11, 0.115, 0.125, 1.0),
        metallic=0.0,
        roughness=0.84,
        use_vertex_color=True,
    )
    barrier_mat = create_pbr_material(
        "MAT_Barrier",
        base_color=(0.55, 0.57, 0.60, 1.0),
        metallic=0.35,
        roughness=0.45,
    )
    grass_mat = create_pbr_material(
        "MAT_MonzaGrass",
        base_color=(0.12, 0.24, 0.08, 1.0),
        metallic=0.0,
        roughness=0.92,
    )
    kerb_mat = create_pbr_material(
        "MAT_KerbRedWhite",
        base_color=(0.76, 0.08, 0.08, 1.0),
        metallic=0.0,
        roughness=0.68,
    )
    gravel_mat = create_pbr_material(
        "MAT_GravelTrap",
        base_color=(0.58, 0.52, 0.42, 1.0),
        metallic=0.0,
        roughness=0.95,
    )

    n = len(samples)
    num_sectors = int(math.ceil(total_len / SECTOR_LEN_M))
    for sid in range(num_sectors):
        s_lo = sid * SECTOR_LEN_M
        s_hi = (sid + 1) * SECTOR_LEN_M
        indices = [i for i, smp in enumerate(samples) if s_lo <= smp["s"] < s_hi]
        if not indices:
            continue
        # Overlap by 1 ring so adjacent 200 m sectors seal seamlessly.
        last_nxt = (indices[-1] + 1) % n
        indices.append(last_nxt)
        _build_sector_mesh(sid, samples, indices, asphalt_mat, total_len)

    _build_barriers(samples, barrier_mat)
    _build_apron_and_kerbs(
        samples,
        data.get("kerbs", []),
        data.get("gravel_traps", []),
        grass_mat,
        kerb_mat,
        gravel_mat,
    )
    _build_trackside_cameras(samples, total_len)

    out_path = MODELS_3D_DIR / "track_monza.glb"
    export_glb(out_path, export_animations=False, export_morph=False)
    print(f"[gen_01_track] Exported {out_path} ({num_sectors} sectors, {total_len:.1f} m)")
    return out_path


if __name__ == "__main__":
    build_track_monza()
