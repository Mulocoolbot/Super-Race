"""Headless Blender CLI generator 01: schema v2 track mesh split into 200 m sectors.

Accepts `-- --track assets/tracks/<slug>.json` (default: assets/tracks/monza.json).
Outputs `assets/models/3d/track_<slug>.glb` containing unique road geometry, kerbs,
barriers (Tecpro/Armco/Concrete), grid & pit lane markings, CAM_Trackside_*, and lightweight
PROP_Anchor_* empties for all 6 Trackmania biome templates.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import bmesh
import bpy

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from common.blender_utils import (
    MODELS_3D_DIR,
    REPO_ROOT,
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
U_LAT_SAMPLES = [-1.0, -0.66, -0.33, 0.0, 0.33, 0.66, 1.0]
DENSE_PER_SEG = 20
BARRIER_HEIGHT_M = 1.15
CAM_SPACING_TARGET_M = 340.0

BIOME_PROPS: dict[str, list[str]] = {
    "european_parkland": ["tree_lod0", "tree_lod1", "grandstand"],
    "alpine_elevation": ["pine_tree", "grandstand", "tree_lod1"],
    "urban_street": ["building_facade", "catch_fence", "grandstand"],
    "desert_night": ["floodlight", "stadium_stand", "catch_fence"],
    "tropical_night": ["floodlight", "palm_tree", "building_facade"],
    "modern_stadium": ["stadium_stand", "grandstand", "tree_lod0"],
}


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


def _normalize_control_points(data: dict) -> list[dict]:
    if data.get("schema_version", 1) >= 2 and data.get("spline", {}).get("control_nodes"):
        cps = []
        for nd in data["spline"]["control_nodes"]:
            # Bevy Y-Up (x, y, z) -> Blender Z-Up (x, -z, y)
            wl = float(nd["width_l"])
            wr = float(nd["width_r"])
            rl = max(1.5, float(nd.get("runoff_l_m", 6.0)))
            rr = max(1.5, float(nd.get("runoff_r_m", 6.0)))
            cps.append(
                {
                    "x": float(nd["x"]),
                    "y": -float(nd["z"]),
                    "elevation": float(nd["y"]),
                    "width_left": wl,
                    "width_right": wr,
                    "barrier_offset_left": wl + rl,
                    "barrier_offset_right": wr + rr,
                    "kerb_l": bool(nd.get("kerb_l", False)),
                    "kerb_r": bool(nd.get("kerb_r", False)),
                    "barrier_l": str(nd.get("barrier_l", "Armco")),
                    "barrier_r": str(nd.get("barrier_r", "Armco")),
                    "puddle_bias": float(nd.get("puddle_bias", 0.2)),
                }
            )
        return cps
    return data["control_points"]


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
                    "pb": p1.get("puddle_bias", 0.2)
                    + (p2.get("puddle_bias", 0.2) - p1.get("puddle_bias", 0.2)) * u,
                    "kl": p1.get("kerb_l", False),
                    "kr": p1.get("kerb_r", False),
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

    count = max(24, int(round(total_len / ds)))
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
                "pb": a["pb"] + (b["pb"] - a["pb"]) * t,
                "kl": a["kl"],
                "kr": a["kr"],
            }
        )

    for i in range(count):
        prv = samples[(i - 1) % count]
        nxt = samples[(i + 1) % count]
        dx = nxt["x"] - prv["x"]
        dy = nxt["y"] - prv["y"]
        ln = max(math.hypot(dx, dy), 1e-6)
        tx, ty = dx / ln, dy / ln
        samples[i]["tx"] = tx
        samples[i]["ty"] = ty
        samples[i]["nx"] = ty
        samples[i]["ny"] = -tx

    return samples, total_len, step


def _asphalt_rgba(s: float, u_lat: float, curvature_hint: float, puddle_bias: float) -> tuple[float, float, float, float]:
    line_center = max(-0.45, min(0.45, curvature_hint * 12.0))
    racing_line = math.exp(-((u_lat - line_center) / 0.34) ** 2)
    wave = 0.5 + 0.5 * math.sin(s * 0.017 + u_lat * 2.4) * math.cos(s * 0.043 - u_lat * 1.9)
    edge_basin = 0.35 + 0.65 * (abs(u_lat) ** 1.4)
    puddle_basin = max(0.0, min(1.0, (0.6 * wave + 0.4 * puddle_bias) * edge_basin))
    edge_wear = max(0.0, min(1.0, (abs(u_lat) ** 2.2) * 0.92))
    macro = max(0.0, min(1.0, 0.5 + 0.35 * math.sin(s * 0.011 + 0.7) * math.cos(s * 0.029 - u_lat * 0.8)))
    return (max(0.0, min(1.0, racing_line)), puddle_basin, edge_wear, macro)


def _curvature_at(samples: list[dict], idx: int) -> float:
    n = len(samples)
    a = samples[(idx - 2) % n]
    b = samples[(idx + 2) % n]
    dot = max(-1.0, min(1.0, a["tx"] * b["tx"] + a["ty"] * b["ty"]))
    cross = a["tx"] * b["ty"] - a["ty"] * b["tx"]
    return math.atan2(cross, dot) / max(4.0 * ROAD_DS_M, 1.0)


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
            meta.append((smp["s"], lat_m, _asphalt_rgba(smp["s"], u_lat, curv, smp["pb"])))
        rings_verts.append(verts)
        ring_meta.append(meta)

    for r in range(len(rings_verts) - 1):
        v0_row, v1_row = rings_verts[r], rings_verts[r + 1]
        m0_row, m1_row = ring_meta[r], ring_meta[r + 1]
        for c in range(cols - 1):
            f = bm.faces.new((v0_row[c], v0_row[c + 1], v1_row[c + 1], v1_row[c]))
            f.smooth = True
            for loop, meta in zip(f.loops, (m0_row[c], m0_row[c + 1], m1_row[c + 1], m1_row[c])):
                s_val, lat_m, rgba = meta
                if r == len(rings_verts) - 2 and s_val < 10.0 and m0_row[c][0] > total_len * 0.5:
                    s_val += total_len
                loop[uv_layer].uv = (lat_m / 4.0, s_val / 4.0)
                loop[color_layer] = rgba

    s_start = round(samples[ring_indices[0]]["s"], 3)
    s_end = round(samples[ring_indices[-1]]["s"], 3)
    obj = create_mesh_object(f"SECTOR_{sector_id:03d}", bm, material=asphalt_mat, smooth=True)
    mesh: bpy.types.Mesh = obj.data
    if "Color" in mesh.color_attributes:
        mesh.color_attributes.active_color = mesh.color_attributes["Color"]
        mesh.color_attributes.render_color_index = list(mesh.color_attributes).index(mesh.color_attributes["Color"])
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
    for side_name, key, sign in (("COLLIDER_Barrier_Left", "bl", -1.0), ("COLLIDER_Barrier_Right", "br", 1.0)):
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
            ab = bm_all.verts.new((bx, by, bz))
            at = bm_all.verts.new((bx, by, bz + BARRIER_HEIGHT_M))
            rows.append((v_bot, v_top, smp["s"], ab, at))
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
            for loop, uv in zip(f.loops, ((s0 / 4.0, 0.0), (s1 / 4.0, 0.0), (s1 / 4.0, 0.3), (s0 / 4.0, 0.3))):
                loop[uv_layer].uv = uv
        create_mesh_object(side_name, bm, material=barrier_mat, smooth=False, extras={"cull_category": "Environment", "side": side_name})
    create_mesh_object("COLLIDER_Barrier", bm_all, material=barrier_mat, smooth=False, extras={"cull_category": "Environment", "is_collider": True})


def _build_grid_and_pit_markings(samples: list[dict], grid_slots: list[dict], pit_lane: dict, line_mat: bpy.types.Material) -> None:
    bm = bmesh.new()
    for slot in grid_slots[:20]:
        s_m = float(slot["s_m"])
        lat = float(slot["lateral_offset_m"])
        smp = min(samples, key=lambda x: abs(x["s"] - s_m))
        cx = smp["x"] + smp["nx"] * lat
        cy = smp["y"] + smp["ny"] * lat
        cz = smp["z"] + 0.025
        hw, hl = 1.05, 0.25
        pts = [
            (cx - smp["nx"] * hw - smp["tx"] * hl, cy - smp["ny"] * hw - smp["ty"] * hl, cz),
            (cx + smp["nx"] * hw - smp["tx"] * hl, cy + smp["ny"] * hw - smp["ty"] * hl, cz),
            (cx + smp["nx"] * hw + smp["tx"] * hl, cy + smp["ny"] * hw + smp["ty"] * hl, cz),
            (cx - smp["nx"] * hw + smp["tx"] * hl, cy - smp["ny"] * hw + smp["ty"] * hl, cz),
        ]
        bm.faces.new([bm.verts.new(p) for p in pts])
    # Pit lane strip from pit_lane_points
    ppts = pit_lane.get("pit_lane_points", [])
    for i in range(len(ppts) - 1):
        a, b = ppts[i], ppts[i + 1]
        az = float(a.get("z", a.get("elevation", 0.0)))
        bz = float(b.get("z", b.get("elevation", 0.0)))
        ax, ay = float(a["x"]), (-az if "z" in a else float(a["y"]))
        bx, by = float(b["x"]), (-bz if "z" in b else float(b["y"]))
        ae = float(a.get("y", a.get("elevation", 0.0))) if "z" in a else float(a.get("elevation", 0.0))
        be = float(b.get("y", b.get("elevation", 0.0))) if "z" in b else float(b.get("elevation", 0.0))
        dx, dy = bx - ax, by - ay
        ln = max(math.hypot(dx, dy), 1e-4)
        nx, ny = dy / ln * 2.2, -dx / ln * 2.2
        bm.faces.new(
            [
                bm.verts.new((ax - nx, ay - ny, ae + 0.015)),
                bm.verts.new((ax + nx, ay + ny, ae + 0.015)),
                bm.verts.new((bx + nx, by + ny, be + 0.015)),
                bm.verts.new((bx - nx, by - ny, be + 0.015)),
            ]
        )
    create_mesh_object("TRACK_GridAndPitMarkings", bm, material=line_mat, smooth=False, extras={"cull_category": "PropsDebrisCrowd"})


def _build_apron(samples: list[dict], biome_id: str, apron_mat: bpy.types.Material, kerb_mat: bpy.types.Material) -> None:
    n = len(samples)
    bm_a = bmesh.new()
    for side_w, side_b, sign in (("wl", "bl", -1.0), ("wr", "br", 1.0)):
        strips = []
        for smp in samples:
            p_in = (smp["x"] + smp["nx"] * (sign * smp[side_w]), smp["y"] + smp["ny"] * (sign * smp[side_w]), smp["z"] - 0.02)
            p_out = (smp["x"] + smp["nx"] * (sign * (smp[side_b] + 8.0)), smp["y"] + smp["ny"] * (sign * (smp[side_b] + 8.0)), smp["z"] - 0.05)
            strips.append((bm_a.verts.new(p_in), bm_a.verts.new(p_out)))
        for i in range(n):
            j = (i + 1) % n
            a0, a1 = strips[i]
            b0, b1 = strips[j]
            bm_a.faces.new((a1, a0, b0, b1) if sign < 0 else (a0, a1, b1, b0))
    create_mesh_object("TRACK_Runoff_Apron", bm_a, material=apron_mat, smooth=False, extras={"cull_category": "Environment", "biome_id": biome_id})

    bm_k = bmesh.new()
    for i in range(n - 1):
        a, b = samples[i], samples[i + 1]
        for flag, wkey, sign in (("kl", "wl", -1.0), ("kr", "wr", 1.0)):
            if not a.get(flag):
                continue
            off_in_a = sign * (a[wkey] - 0.25)
            off_out_a = sign * (a[wkey] + 1.1)
            off_in_b = sign * (b[wkey] - 0.25)
            off_out_b = sign * (b[wkey] + 1.1)
            v0 = bm_k.verts.new((a["x"] + a["nx"] * off_in_a, a["y"] + a["ny"] * off_in_a, a["z"] + 0.03))
            v1 = bm_k.verts.new((a["x"] + a["nx"] * off_out_a, a["y"] + a["ny"] * off_out_a, a["z"] + 0.07))
            v2 = bm_k.verts.new((b["x"] + b["nx"] * off_out_b, b["y"] + b["ny"] * off_out_b, b["z"] + 0.07))
            v3 = bm_k.verts.new((b["x"] + b["nx"] * off_in_b, b["y"] + b["ny"] * off_in_b, b["z"] + 0.03))
            bm_k.faces.new((v1, v0, v3, v2) if sign < 0 else (v0, v1, v2, v3))
    if len(bm_k.verts) > 0:
        create_mesh_object("TRACK_Kerbs", bm_k, material=kerb_mat, smooth=False, extras={"cull_category": "PropsDebrisCrowd"})
    else:
        bm_k.free()


def _build_trackside_cameras_and_biome_anchors(samples: list[dict], total_len: float, biome_id: str, floodlights: bool) -> None:
    cam_count = max(8, int(round(total_len / CAM_SPACING_TARGET_M)))
    span = total_len / cam_count
    for idx in range(cam_count):
        s_start = idx * span
        s_end = min(total_len, (idx + 1) * span)
        s_mid = 0.5 * (s_start + s_end)
        smp = min(samples, key=lambda x: abs(x["s"] - s_mid))
        side = 1.0 if idx % 2 == 0 else -1.0
        offset = (smp["br"] if side > 0 else smp["bl"]) + 4.5
        loc = (smp["x"] + smp["nx"] * (side * offset), smp["y"] + smp["ny"] * (side * offset), smp["z"] + 8.5 + (idx % 3) * 1.5)
        create_empty(
            f"CAM_Trackside_{idx + 1:02d}",
            location=loc,
            extras={"s_start": round(s_start, 2), "s_end": round(s_end, 2), "default_fov": 28.0 if idx % 2 == 0 else 32.0},
        )

    kinds = BIOME_PROPS.get(biome_id, BIOME_PROPS["european_parkland"])
    anchor_step = 180.0
    anchor_count = max(12, int(total_len / anchor_step))
    for i in range(anchor_count):
        s_a = (i + 0.35) * (total_len / anchor_count)
        smp = min(samples, key=lambda x: abs(x["s"] - s_a))
        side = 1.0 if i % 2 == 0 else -1.0
        off = (smp["br"] if side > 0 else smp["bl"]) + 9.0
        prop_kind = "floodlight" if (floodlights and i % 2 == 0) else kinds[i % len(kinds)]
        sec_id = int(s_a // SECTOR_LEN_M)
        create_empty(
            f"PROP_Anchor_{i:03d}",
            location=(smp["x"] + smp["nx"] * (side * off), smp["y"] + smp["ny"] * (side * off), smp["z"]),
            extras={"biome_id": biome_id, "prop_kind": prop_kind, "sector_id": sec_id},
        )


def _apron_color_for_biome(biome_id: str) -> tuple[float, float, float, float]:
    return {
        "european_parkland": (0.12, 0.24, 0.08, 1.0),
        "alpine_elevation": (0.11, 0.22, 0.11, 1.0),
        "urban_street": (0.28, 0.28, 0.30, 1.0),
        "desert_night": (0.52, 0.42, 0.28, 1.0),
        "tropical_night": (0.10, 0.20, 0.14, 1.0),
        "modern_stadium": (0.22, 0.26, 0.20, 1.0),
    }.get(biome_id, (0.14, 0.24, 0.10, 1.0))


def build_track_glb(track_path: Path) -> Path:
    ensure_output_dirs()
    clear_scene()
    data = load_json(track_path)
    slug = data.get("meta", {}).get("slug", track_path.stem)
    env = data.get("environment", {})
    biome_id = env.get("biome_id", "european_parkland")
    floodlights = bool(env.get("floodlights_enabled", False))

    cps = _normalize_control_points(data)
    samples, total_len, _step = build_spline_samples(cps, ds=ROAD_DS_M)

    asphalt_mat = create_pbr_material("MAT_DynamicAsphalt", base_color=(0.11, 0.115, 0.125, 1.0), roughness=0.84, use_vertex_color=True)
    barrier_mat = create_pbr_material("MAT_Barrier", base_color=(0.55, 0.57, 0.60, 1.0), metallic=0.35, roughness=0.45)
    apron_mat = create_pbr_material("MAT_BiomeApron", base_color=_apron_color_for_biome(biome_id), roughness=0.92)
    kerb_mat = create_pbr_material("MAT_KerbRedWhite", base_color=(0.76, 0.08, 0.08, 1.0), roughness=0.68)
    line_mat = create_pbr_material("MAT_GridMarkings", base_color=(0.90, 0.90, 0.92, 1.0), roughness=0.60)

    n = len(samples)
    num_sectors = int(math.ceil(total_len / SECTOR_LEN_M))
    for sid in range(num_sectors):
        s_lo, s_hi = sid * SECTOR_LEN_M, (sid + 1) * SECTOR_LEN_M
        indices = [i for i, smp in enumerate(samples) if s_lo <= smp["s"] < s_hi]
        if not indices:
            continue
        indices.append((indices[-1] + 1) % n)
        _build_sector_mesh(sid, samples, indices, asphalt_mat, total_len)

    _build_barriers(samples, barrier_mat)
    grid_slots = data.get("grid_slots") or data.get("starting_grid", {}).get("slots", [])
    _build_grid_and_pit_markings(samples, grid_slots, data.get("pit_lane", {}), line_mat)
    _build_apron(samples, biome_id, apron_mat, kerb_mat)
    _build_trackside_cameras_and_biome_anchors(samples, total_len, biome_id, floodlights)

    out_path = MODELS_3D_DIR / f"track_{slug}.glb"
    export_glb(out_path, export_animations=False, export_morph=False)
    print(f"[gen_01_track] Exported {out_path} ({num_sectors} sectors, {total_len:.1f} m, biome={biome_id})")
    return out_path


def _parse_args() -> Path:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="Build track_<slug>.glb from schema v2 JSON.")
    parser.add_argument("--track", type=str, default=str(TRACK_MONZA_PATH))
    args = parser.parse_args(argv)
    p = Path(args.track)
    if not p.is_absolute():
        p = REPO_ROOT / p
    return p


if __name__ == "__main__":
    build_track_glb(_parse_args())
