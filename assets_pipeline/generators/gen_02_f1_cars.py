"""Headless Blender CLI generator 02: modular F1 car + 10 team livery textures.

Reads assets/roster.json for team livery hex colors.
Outputs assets/models/3d/car_f1_modular.glb and assets/textures/liveries/team_{0..9}_albedo.png.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from common.blender_utils import (
    LIVERIES_DIR,
    MODELS_3D_DIR,
    ROSTER_PATH,
    add_box_part,
    add_cylinder_part,
    assign_planar_uv,
    clear_scene,
    create_empty,
    create_mesh_object,
    create_pbr_material,
    ensure_output_dirs,
    hex_to_srgb_rgb_u8,
    load_json,
    triangulate_bmesh,
    write_png_rgba,
)
from common.gltf_export import export_glb


def generate_livery_textures() -> list[Path]:
    roster = load_json(ROSTER_PATH)
    paths: list[Path] = []
    size = 512
    for team in roster["teams"]:
        tid = int(team["team_id"])
        liv = team["livery"]
        c_pri = hex_to_srgb_rgb_u8(liv["primary_hex"])
        c_sec = hex_to_srgb_rgb_u8(liv["secondary_hex"])
        c_acc = hex_to_srgb_rgb_u8(liv["accent_hex"])
        weave = (min(255, c_sec[0] + 12), min(255, c_sec[1] + 12), min(255, c_sec[2] + 12))

        buf = bytearray(size * size * 4)
        band_top = int(size * 0.09)
        acc_y0 = int(size * 0.69)
        carbon_y0 = int(size * 0.73)
        for y in range(size):
            row_off = y * size * 4
            for x in range(size):
                if y < band_top:
                    rgb = c_sec
                elif y >= carbon_y0:
                    rgb = weave if (x % 16 == 0 or y % 16 == 0) else c_sec
                elif y >= acc_y0:
                    rgb = c_acc
                else:
                    # Dual diagonal racing chevrons across primary body zone.
                    t = (y - band_top) / max(acc_y0 - band_top, 1)
                    d1 = abs((x / size) - (0.36 - 0.28 * t))
                    d2 = abs((x / size) - (0.84 - 0.28 * t))
                    rgb = c_acc if (d1 < 0.04 or d2 < 0.032) else c_pri
                idx = row_off + x * 4
                buf[idx] = rgb[0]
                buf[idx + 1] = rgb[1]
                buf[idx + 2] = rgb[2]
                buf[idx + 3] = 255

        out_p = LIVERIES_DIR / f"team_{tid}_albedo.png"
        write_png_rgba(out_p, size, size, buf)
        paths.append(out_p)
    return paths


def _build_monocoque_bmesh(detail: int = 16) -> bmesh.types.BMesh:
    bm = bmesh.new()
    # Profile slices along Y forward (-2.1 rear engine cover -> +2.45 nose tip).
    sections = [
        (-2.05, 0.16, 0.22, 0.42, 0.48),
        (-1.45, 0.24, 0.18, 0.58, 0.62),
        (-0.85, 0.34, 0.14, 0.72, 0.78),
        (-0.25, 0.38, 0.12, 0.80, 0.68),
        (0.35, 0.35, 0.12, 0.64, 0.58),
        (0.95, 0.28, 0.13, 0.48, 0.52),
        (1.55, 0.19, 0.14, 0.34, 0.38),
        (2.15, 0.13, 0.15, 0.24, 0.26),
        (2.50, 0.08, 0.17, 0.17, 0.20),
    ]
    rings = []
    for y, half_w, z_bot, z_mid, z_top in sections:
        ring = []
        for k in range(detail):
            ang = (k / detail) * math.tau
            x = math.sin(ang) * half_w
            ct = math.cos(ang)
            if ct >= 0.0:
                z = z_mid + (z_top - z_mid) * (ct ** 0.85)
            else:
                z = z_mid + (z_bot - z_mid) * ((-ct) ** 0.9)
            ring.append(bm.verts.new((x, y, z)))
        rings.append(ring)

    for r in range(len(rings) - 1):
        ra, rb = rings[r], rings[r + 1]
        for k in range(detail):
            kn = (k + 1) % detail
            bm.faces.new((ra[k], ra[kn], rb[kn], rb[k]))

    bm.faces.new(rings[0][::-1])
    bm.faces.new(rings[-1])

    # Shark fin / engine airbox intake
    add_box_part(bm, (0.0, -0.55, 0.86), (0.20, 0.65, 0.24))
    add_box_part(bm, (0.0, -1.25, 0.72), (0.04, 1.05, 0.34))
    # Undertray floor plank
    add_box_part(bm, (0.0, -0.15, 0.09), (1.36, 2.95, 0.05))
    assign_planar_uv(bm, scale=2.6, u_axis=1, v_axis=0)
    triangulate_bmesh(bm)
    return bm


def _add_damage_shape_keys(obj: bpy.types.Object) -> None:
    mesh: bpy.types.Mesh = obj.data
    obj.shape_key_add(name="Basis", from_mix=False)
    specs = [
        ("NoseCrush", lambda v: (v.x * 0.92, v.y - 0.38 * max(0.0, (v.y - 1.5) / 1.0), v.z + 0.05 * max(0.0, (v.y - 1.7)))),
        ("SidepodCaveInL", lambda v: (v.x + 0.16 * max(0.0, (-v.x - 0.10)) * math.exp(-((v.y - 0.0) / 0.85) ** 2), v.y, v.z)),
        ("SidepodCaveInR", lambda v: (v.x - 0.16 * max(0.0, (v.x - 0.10)) * math.exp(-((v.y - 0.0) / 0.85) ** 2), v.y, v.z)),
        ("RearWingCrack", lambda v: (v.x, v.y - 0.10 * max(0.0, (-v.y - 1.2)), v.z - 0.12 * max(0.0, (-v.y - 1.3)) * (1.0 if v.x >= 0 else 0.4))),
    ]
    for name, fn in specs:
        sk = obj.shape_key_add(name=name, from_mix=False)
        for i, vert in enumerate(mesh.vertices):
            nx, ny, nz = fn(vert.co)
            sk.data[i].co = Vector((nx, ny, nz))


def _build_wheel_assembly(
    label: str,
    loc: tuple[float, float, float],
    width: float,
    radius: float,
    tyre_mat: bpy.types.Material,
    stripe_mat: bpy.types.Material,
    disc_mat: bpy.types.Material,
    parent: bpy.types.Object,
) -> bpy.types.Object:
    rot_x = Matrix.Rotation(math.pi * 0.5, 4, "Y")

    bm_t = bmesh.new()
    add_cylinder_part(bm_t, (0.0, 0.0, 0.0), radius, width, segments=22, rot_matrix=rot_x)
    assign_planar_uv(bm_t, scale=0.8)
    triangulate_bmesh(bm_t)
    wheel = create_mesh_object(f"WHEEL_{label}", bm_t, material=tyre_mat, location=loc, parent=parent)

    # Rim sidewall stripe ring (tinted by compound in Bevy).
    side_sign = -1.0 if label.endswith("L") else 1.0
    bm_s = bmesh.new()
    add_cylinder_part(
        bm_s,
        (side_sign * (width * 0.502), 0.0, 0.0),
        radius * 0.80,
        0.012,
        segments=20,
        rot_matrix=rot_x,
    )
    triangulate_bmesh(bm_s)
    create_mesh_object(f"TYRE_Stripe_{label}", bm_s, material=stripe_mat, parent=wheel)

    # Inner glowing brake disc sharing MAT_BrakeDisc.
    bm_d = bmesh.new()
    add_cylinder_part(
        bm_d,
        (-side_sign * (width * 0.34), 0.0, 0.0),
        radius * 0.52,
        0.036,
        segments=18,
        rot_matrix=rot_x,
    )
    triangulate_bmesh(bm_d)
    create_mesh_object(f"BRAKE_DISC_{label}", bm_d, material=disc_mat, parent=wheel)
    return wheel


def _build_low_lod_car(name: str, loc_x: float, body_mat, carbon_mat, tyre_mat, segments: int, parent):
    lod_root = create_empty(name, location=(loc_x, 0.0, 0.0), parent=parent)
    bm = _build_monocoque_bmesh(detail=segments)
    add_box_part(bm, (0.0, 2.38, 0.14), (1.92, 0.42, 0.08))
    add_box_part(bm, (0.0, -2.02, 0.78), (1.02, 0.36, 0.16))
    add_box_part(bm, (-0.58, -0.05, 0.34), (0.34, 1.45, 0.32))
    add_box_part(bm, (0.58, -0.05, 0.34), (0.34, 1.45, 0.32))
    triangulate_bmesh(bm)
    create_mesh_object(f"{name}_Chassis", bm, material=body_mat, parent=lod_root)

    rot_x = Matrix.Rotation(math.pi * 0.5, 4, "Y")
    bm_w = bmesh.new()
    for wx, wy, ww in ((-0.86, 1.56, 0.32), (0.86, 1.56, 0.32), (-0.88, -1.62, 0.40), (0.88, -1.62, 0.40)):
        add_cylinder_part(bm_w, (wx, wy, 0.36), 0.36, ww, segments=max(8, segments), rot_matrix=rot_x)
    triangulate_bmesh(bm_w)
    create_mesh_object(f"{name}_Wheels", bm_w, material=tyre_mat, parent=lod_root)
    return lod_root


def build_f1_cars() -> Path:
    ensure_output_dirs()
    livery_paths = generate_livery_textures()
    clear_scene()

    body_mat = create_pbr_material(
        "MAT_CarBody",
        base_color=(0.82, 0.08, 0.08, 1.0),
        metallic=0.25,
        roughness=0.22,
        coat_weight=0.85,
        coat_roughness=0.08,
        image_path=livery_paths[0],
    )
    carbon_mat = create_pbr_material(
        "MAT_CarbonMatte",
        base_color=(0.05, 0.052, 0.058, 1.0),
        metallic=0.10,
        roughness=0.55,
    )
    tyre_mat = create_pbr_material(
        "MAT_TyreRubber",
        base_color=(0.04, 0.04, 0.044, 1.0),
        metallic=0.0,
        roughness=0.78,
    )
    stripe_mat = create_pbr_material(
        "MAT_TyreStripe",
        base_color=(0.92, 0.80, 0.10, 1.0),
        metallic=0.0,
        roughness=0.42,
    )
    disc_mat = create_pbr_material(
        "MAT_BrakeDisc",
        base_color=(0.24, 0.24, 0.26, 1.0),
        metallic=0.88,
        roughness=0.35,
    )
    tcam_mat = create_pbr_material(
        "MAT_TCam",
        base_color=(0.05, 0.05, 0.05, 1.0),
        metallic=0.15,
        roughness=0.40,
    )
    rain_mat = create_pbr_material(
        "MAT_RainLight",
        base_color=(0.90, 0.04, 0.02, 1.0),
        metallic=0.0,
        roughness=0.20,
        emission_color=(1.0, 0.06, 0.02),
        emission_strength=3.5,
    )
    shadow_mat = create_pbr_material(
        "MAT_ContactShadow",
        base_color=(0.0, 0.0, 0.0, 0.62),
        metallic=0.0,
        roughness=1.0,
        alpha=0.62,
    )

    lod0 = create_empty("LOD0_Root")

    # Monocoque with 4 required deformation shape keys.
    chassis = create_mesh_object(
        "CHASSIS_Monocoque",
        _build_monocoque_bmesh(detail=18),
        material=body_mat,
        parent=lod0,
    )
    _add_damage_shape_keys(chassis)

    # Contact shadow quad (avoids real-time SSAO overhead).
    bm_cs = bmesh.new()
    v0 = bm_cs.verts.new((-1.15, -2.55, 0.015))
    v1 = bm_cs.verts.new((1.15, -2.55, 0.015))
    v2 = bm_cs.verts.new((1.15, 2.65, 0.015))
    v3 = bm_cs.verts.new((-1.15, 2.65, 0.015))
    bm_cs.faces.new((v0, v1, v2, v3))
    triangulate_bmesh(bm_cs)
    create_mesh_object("CONTACT_SHADOW_Quad", bm_cs, material=shadow_mat, parent=lod0)

    # Front wing modular parts (pivot at nose hinge).
    bm_fw = bmesh.new()
    add_box_part(bm_fw, (0.0, 0.14, -0.02), (1.92, 0.36, 0.045))
    add_box_part(bm_fw, (0.0, 0.05, 0.04), (1.88, 0.18, 0.03))
    assign_planar_uv(bm_fw, scale=1.5)
    triangulate_bmesh(bm_fw)
    fw_main = create_mesh_object(
        "PART_FrontWing_Main", bm_fw, material=body_mat, location=(0.0, 2.34, 0.14), parent=lod0
    )
    create_empty("BREAKABLE_Wing_Front", parent=fw_main)

    for suffix, sign in (("L", -1.0), ("R", 1.0)):
        bm_ep = bmesh.new()
        add_box_part(bm_ep, (0.0, 0.04, 0.08), (0.035, 0.44, 0.24))
        triangulate_bmesh(bm_ep)
        create_mesh_object(
            f"PART_FrontWing_Endplate_{suffix}",
            bm_ep,
            material=carbon_mat,
            location=(sign * 0.96, 0.10, -0.02),
            parent=fw_main,
        )

    # Rear wing modular assembly + DRS flap (pivot at rear beam hinge).
    bm_rw = bmesh.new()
    add_box_part(bm_rw, (0.0, 0.0, -0.08), (0.98, 0.28, 0.04))
    add_box_part(bm_rw, (-0.50, 0.0, -0.14), (0.035, 0.46, 0.48))
    add_box_part(bm_rw, (0.50, 0.0, -0.14), (0.035, 0.46, 0.48))
    add_box_part(bm_rw, (0.0, 0.10, -0.34), (0.14, 0.14, 0.34))
    assign_planar_uv(bm_rw, scale=1.2)
    triangulate_bmesh(bm_rw)
    rw_asm = create_mesh_object(
        "PART_RearWing_Assembly", bm_rw, material=carbon_mat, location=(0.0, -1.98, 0.88), parent=lod0
    )
    create_empty("BREAKABLE_Wing_Rear", parent=rw_asm)

    bm_drs = bmesh.new()
    add_box_part(bm_drs, (0.0, 0.08, 0.05), (0.96, 0.18, 0.035))
    triangulate_bmesh(bm_drs)
    drs_flap = create_mesh_object(
        "PART_RearWing_DRSFlap", bm_drs, material=body_mat, location=(0.0, -0.06, 0.08), parent=rw_asm
    )
    create_empty("DRS_Flap", parent=drs_flap)

    # Sidepods L/R (pivot at monocoque inner flange).
    for suffix, sign in (("L", -1.0), ("R", 1.0)):
        bm_sp = bmesh.new()
        add_box_part(bm_sp, (sign * 0.22, -0.05, 0.04), (0.42, 1.55, 0.34))
        add_box_part(bm_sp, (sign * 0.18, 0.65, 0.12), (0.36, 0.22, 0.18))
        assign_planar_uv(bm_sp, scale=1.6, u_axis=1, v_axis=2)
        triangulate_bmesh(bm_sp)
        create_mesh_object(
            f"PART_Sidepod_{suffix}", bm_sp, material=body_mat, location=(sign * 0.36, -0.05, 0.28), parent=lod0
        )

    # Floor edges L/R.
    for suffix, sign in (("L", -1.0), ("R", 1.0)):
        bm_fl = bmesh.new()
        add_box_part(bm_fl, (sign * 0.12, 0.0, 0.0), (0.26, 2.55, 0.035))
        triangulate_bmesh(bm_fl)
        create_mesh_object(
            f"PART_FloorEdge_{suffix}", bm_fl, material=carbon_mat, location=(sign * 0.66, -0.18, 0.10), parent=lod0
        )

    # Wheels + stripes + brake discs.
    _build_wheel_assembly("FL", (-0.86, 1.56, 0.36), 0.32, 0.36, tyre_mat, stripe_mat, disc_mat, lod0)
    _build_wheel_assembly("FR", (0.86, 1.56, 0.36), 0.32, 0.36, tyre_mat, stripe_mat, disc_mat, lod0)
    _build_wheel_assembly("RL", (-0.88, -1.62, 0.36), 0.40, 0.36, tyre_mat, stripe_mat, disc_mat, lod0)
    _build_wheel_assembly("RR", (0.88, -1.62, 0.36), 0.40, 0.36, tyre_mat, stripe_mat, disc_mat, lod0)

    # Halo center pillar & T-Cam housing + rear rain light.
    bm_halo = bmesh.new()
    add_box_part(bm_halo, (0.0, 0.48, 0.72), (0.045, 0.07, 0.26))
    add_box_part(bm_halo, (0.0, 0.18, 0.84), (0.58, 0.62, 0.045))
    triangulate_bmesh(bm_halo)
    create_mesh_object("HALO_CenterPillar", bm_halo, material=carbon_mat, parent=lod0)

    bm_tc = bmesh.new()
    add_box_part(bm_tc, (0.0, -0.34, 1.06), (0.28, 0.12, 0.07))
    triangulate_bmesh(bm_tc)
    create_mesh_object("TCAM_Housing", bm_tc, material=tcam_mat, parent=lod0)

    bm_rl = bmesh.new()
    add_box_part(bm_rl, (0.0, -2.08, 0.36), (0.08, 0.04, 0.14))
    triangulate_bmesh(bm_rl)
    create_mesh_object("RAIN_LIGHT_Rear", bm_rl, material=rain_mat, parent=lod0)

    # Camera anchors (Blender +Y forward, +Z up).
    create_empty("ANCHOR_Helmet", location=(0.0, -0.02, 0.78), parent=lod0)
    create_empty("ANCHOR_TCam", location=(0.0, -0.34, 1.12), parent=lod0)
    create_empty("ANCHOR_Nose", location=(0.0, 2.38, 0.32), parent=lod0)

    # LOD1 & LOD2 siblings stored cleanly for distance switching.
    _build_low_lod_car("LOD1_Root", 0.0, body_mat, carbon_mat, tyre_mat, segments=10, parent=None)
    _build_low_lod_car("LOD2_Root", 0.0, body_mat, carbon_mat, tyre_mat, segments=6, parent=None)

    out_path = MODELS_3D_DIR / "car_f1_modular.glb"
    export_glb(out_path, export_animations=False, export_morph=True)
    print(f"[gen_02_f1_cars] Exported {out_path} + {len(livery_paths)} liveries")
    return out_path


if __name__ == "__main__":
    build_f1_cars()
