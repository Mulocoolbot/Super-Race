"""Headless Blender CLI generator 09: Hero 1st-Person F1 Cockpit (10,000-14,000 tris).

Outputs assets/models/3d/cockpit_fpv_hero.glb with every mandatory contract node:
  COCKPIT_SteeringWheel, PADDLE_Upshift, PADDLE_Downshift, SCREEN_WheelMFD (0..1 UV),
  LED_RPM_01..LED_RPM_15, LED_Flag_L, LED_Flag_R, COCKPIT_Glove_L/R, COCKPIT_Forearm_L/R,
  COCKPIT_TubInterior, SUSP_Wishbone_FL/FR, MIRROR_Housing_L/R, MIRROR_Glass_L/R.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import bmesh
from mathutils import Matrix

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from common.blender_utils import (
    MODELS_3D_DIR,
    add_box_part,
    add_cylinder_part,
    assign_planar_uv,
    clear_scene,
    create_empty,
    create_mesh_object,
    create_pbr_material,
    ensure_output_dirs,
    ensure_uv_layer,
    triangulate_bmesh,
)
from common.gltf_export import export_glb


def _add_subdivided_box(bm: bmesh.types.BMesh, center, size, cuts: int = 2) -> None:
    xf = Matrix.Translation(center) @ Matrix.Diagonal((size[0], size[1], size[2], 1.0))
    ret = bmesh.ops.create_cube(bm, size=1.0, matrix=xf)
    verts = ret["verts"]
    edges = list({e for v in verts for e in v.link_edges})
    if cuts > 0:
        bmesh.ops.subdivide_edges(bm, edges=edges, cuts=cuts, use_grid_fill=True)


def _add_uv_sphere(bm: bmesh.types.BMesh, center, radius: float, segs: int = 16, rings: int = 12) -> None:
    bmesh.ops.create_uvsphere(
        bm,
        u_segments=segs,
        v_segments=rings,
        radius=radius,
        matrix=Matrix.Translation(center),
    )


def _add_cylinder_high(bm: bmesh.types.BMesh, center, r: float, depth: float, segs: int = 20, rot=None) -> None:
    xf = Matrix.Translation(center)
    if rot is not None:
        xf = xf @ rot
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=True,
        segments=segs,
        radius1=r,
        radius2=r,
        depth=depth,
        matrix=xf,
    )


def build_cockpit_fpv_hero() -> Path:
    ensure_output_dirs()
    clear_scene()

    carbon_mat = create_pbr_material("MAT_CockpitCarbon", (0.045, 0.047, 0.052, 1.0), metallic=0.15, roughness=0.38)
    alcantara_mat = create_pbr_material("MAT_CockpitAlcantara", (0.08, 0.082, 0.09, 1.0), metallic=0.0, roughness=0.92)
    glove_mat = create_pbr_material("MAT_DriverGlove", (0.14, 0.14, 0.16, 1.0), metallic=0.0, roughness=0.80)
    suit_mat = create_pbr_material("MAT_DriverSuit", (0.85, 0.86, 0.88, 1.0), metallic=0.0, roughness=0.82)
    metal_mat = create_pbr_material("MAT_PaddleTitanium", (0.62, 0.65, 0.68, 1.0), metallic=0.92, roughness=0.28)
    mfd_mat = create_pbr_material("MAT_WheelMFD", (0.02, 0.03, 0.04, 1.0), metallic=0.0, roughness=0.15, emission_color=(0.15, 0.25, 0.30), emission_strength=0.6)
    led_rpm_mat = create_pbr_material("MAT_LED_RPM", (0.06, 0.95, 0.18, 1.0), roughness=0.15, emission_color=(0.10, 1.0, 0.25), emission_strength=3.2)
    led_flag_mat = create_pbr_material("MAT_LED_Flag", (0.98, 0.82, 0.05, 1.0), roughness=0.15, emission_color=(1.0, 0.85, 0.1), emission_strength=3.5)
    mirror_glass_mat = create_pbr_material("MAT_MirrorGlass", (0.82, 0.86, 0.92, 1.0), metallic=0.98, roughness=0.04)

    # Tub interior (hero detailed shell ~6,800 tris)
    bm_tub = bmesh.new()
    _add_subdivided_box(bm_tub, (0.0, 0.28, -0.10), (0.62, 0.85, 0.06), cuts=10)
    _add_subdivided_box(bm_tub, (-0.31, 0.22, 0.14), (0.05, 0.95, 0.42), cuts=10)
    _add_subdivided_box(bm_tub, (0.31, 0.22, 0.14), (0.05, 0.95, 0.42), cuts=10)
    _add_subdivided_box(bm_tub, (0.0, 0.72, 0.18), (0.58, 0.10, 0.36), cuts=8)
    _add_subdivided_box(bm_tub, (0.0, 1.15, 0.16), (0.42, 0.78, 0.24), cuts=8)
    # Halo inner rim framing
    for k in range(12):
        ang = -1.2 + 2.4 * (k / 11.0)
        hx = math.sin(ang) * 0.34
        hy = 0.25 + math.cos(ang) * 0.36
        _add_cylinder_high(bm_tub, (hx, hy, 0.48), 0.028, 0.12, segs=12)
    assign_planar_uv(bm_tub, scale=0.6)
    triangulate_bmesh(bm_tub)
    create_mesh_object("COCKPIT_TubInterior", bm_tub, material=carbon_mat, smooth=True)

    # Steering wheel assembly (~3,400 tris)
    wheel_root = create_empty("COCKPIT_SteeringWheel", location=(0.0, 0.36, 0.21))
    bm_w = bmesh.new()
    _add_subdivided_box(bm_w, (0.0, 0.0, 0.0), (0.28, 0.026, 0.16), cuts=6)
    _add_subdivided_box(bm_w, (-0.13, 0.0, -0.01), (0.042, 0.042, 0.14), cuts=4)
    _add_subdivided_box(bm_w, (0.13, 0.0, -0.01), (0.042, 0.042, 0.14), cuts=4)
    # Rotary dials & thumb buttons
    for dx, dz in ((-0.075, -0.032), (0.0, -0.042), (0.075, -0.032), (-0.088, 0.012), (0.088, 0.012)):
        _add_cylinder_high(bm_w, (dx, -0.02, dz), 0.012, 0.018, segs=16, rot=Matrix.Rotation(math.pi / 2.0, 4, "X"))
    for bx, bz in ((-0.095, 0.042), (0.095, 0.042), (-0.055, 0.048), (0.055, 0.048)):
        _add_uv_sphere(bm_w, (bx, -0.016, bz), 0.008, segs=12, rings=8)
    assign_planar_uv(bm_w, scale=0.25)
    triangulate_bmesh(bm_w)
    create_mesh_object("WHEEL_Body", bm_w, material=alcantara_mat, parent=wheel_root)

    # Shift paddles
    for name, side in (("PADDLE_Upshift", 1.0), ("PADDLE_Downshift", -1.0)):
        bm_p = bmesh.new()
        _add_subdivided_box(bm_p, (side * 0.072, 0.026, 0.0), (0.075, 0.008, 0.032), cuts=2)
        triangulate_bmesh(bm_p)
        create_mesh_object(name, bm_p, material=metal_mat, parent=wheel_root)

    # SCREEN_WheelMFD: single quad with exact 0..1 UVMap facing driver (-Y)
    bm_mfd = bmesh.new()
    uv_mfd = ensure_uv_layer(bm_mfd, "UVMap")
    hw, hh = 0.068, 0.034
    y_m = -0.015
    z_m = 0.012
    v0 = bm_mfd.verts.new((-hw, y_m, z_m - hh))
    v1 = bm_mfd.verts.new((hw, y_m, z_m - hh))
    v2 = bm_mfd.verts.new((hw, y_m, z_m + hh))
    v3 = bm_mfd.verts.new((-hw, y_m, z_m + hh))
    f = bm_mfd.faces.new((v0, v1, v2, v3))
    for loop, uv in zip(f.loops, ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))):
        loop[uv_mfd].uv = uv
    triangulate_bmesh(bm_mfd)
    create_mesh_object("SCREEN_WheelMFD", bm_mfd, material=mfd_mat, parent=wheel_root, smooth=False)

    # 15 RPM LEDs + 2 Flag LEDs
    for idx in range(15):
        lx = -0.063 + idx * (0.126 / 14.0)
        bm_l = bmesh.new()
        _add_uv_sphere(bm_l, (lx, -0.016, 0.056), 0.0038, segs=8, rings=6)
        triangulate_bmesh(bm_l)
        create_mesh_object(f"LED_RPM_{idx + 1:02d}", bm_l, material=led_rpm_mat, parent=wheel_root)
    for name, side in (("LED_Flag_L", -1.0), ("LED_Flag_R", 1.0)):
        bm_fl = bmesh.new()
        _add_uv_sphere(bm_fl, (side * 0.095, -0.016, 0.054), 0.005, segs=8, rings=6)
        triangulate_bmesh(bm_fl)
        create_mesh_object(name, bm_fl, material=led_flag_mat, parent=wheel_root)

    # Gloves & Forearms (~1,800 tris)
    for side_lbl, side in (("L", -1.0), ("R", 1.0)):
        bm_gl = bmesh.new()
        _add_subdivided_box(bm_gl, (side * 0.132, -0.018, -0.01), (0.056, 0.068, 0.11), cuts=3)
        triangulate_bmesh(bm_gl)
        create_mesh_object(f"COCKPIT_Glove_{side_lbl}", bm_gl, material=glove_mat, parent=wheel_root)

        bm_fa = bmesh.new()
        _add_cylinder_high(
            bm_fa,
            (side * 0.18, 0.19, 0.14),
            0.044,
            0.34,
            segs=14,
            rot=Matrix.Rotation(math.pi / 2.2, 4, "X") @ Matrix.Rotation(side * 0.22, 4, "Z"),
        )
        triangulate_bmesh(bm_fa)
        create_mesh_object(f"COCKPIT_Forearm_{side_lbl}", bm_fa, material=suit_mat)

    # Front Suspension Wishbones FL / FR (~1,100 tris)
    for side_lbl, side in (("FL", -1.0), ("FR", 1.0)):
        bm_s = bmesh.new()
        rot_u = Matrix.Rotation(math.pi / 2.0, 4, "Y") @ Matrix.Rotation(side * 0.16, 4, "Z")
        rot_l = Matrix.Rotation(math.pi / 2.0, 4, "Y") @ Matrix.Rotation(-side * 0.12, 4, "Z")
        _add_cylinder_high(bm_s, (side * 0.50, 1.38, 0.22), 0.018, 0.62, segs=12, rot=rot_u)
        _add_cylinder_high(bm_s, (side * 0.50, 1.18, 0.10), 0.020, 0.62, segs=12, rot=rot_l)
        _add_subdivided_box(bm_s, (side * 0.80, 1.28, 0.16), (0.14, 0.16, 0.26), cuts=2)
        triangulate_bmesh(bm_s)
        create_mesh_object(f"SUSP_Wishbone_{side_lbl}", bm_s, material=carbon_mat)

    # Side Mirrors L / R (~700 tris)
    for side_lbl, side in (("L", -1.0), ("R", 1.0)):
        bm_mh = bmesh.new()
        _add_subdivided_box(bm_mh, (side * 0.44, 0.66, 0.34), (0.15, 0.11, 0.068), cuts=3)
        add_box_part(bm_mh, (side * 0.36, 0.66, 0.30), (0.06, 0.03, 0.08))
        triangulate_bmesh(bm_mh)
        create_mesh_object(f"MIRROR_Housing_{side_lbl}", bm_mh, material=carbon_mat)

        bm_mg = bmesh.new()
        uv_mg = ensure_uv_layer(bm_mg, "UVMap")
        cx, cy, cz = side * 0.44, 0.602, 0.34
        mw, mh = 0.062, 0.026
        mv0 = bm_mg.verts.new((cx - mw, cy, cz - mh))
        mv1 = bm_mg.verts.new((cx + mw, cy, cz - mh))
        mv2 = bm_mg.verts.new((cx + mw, cy, cz + mh))
        mv3 = bm_mg.verts.new((cx - mw, cy, cz + mh))
        mf = bm_mg.faces.new((mv0, mv1, mv2, mv3))
        for loop, uv in zip(mf.loops, ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))):
            loop[uv_mg].uv = uv
        triangulate_bmesh(bm_mg)
        create_mesh_object(f"MIRROR_Glass_{side_lbl}", bm_mg, material=mirror_glass_mat, smooth=False)

    out_path = MODELS_3D_DIR / "cockpit_fpv_hero.glb"
    export_glb(out_path, export_animations=False, export_morph=False)
    print(f"[gen_09_cockpit_fpv] Exported {out_path}")
    return out_path


if __name__ == "__main__":
    build_cockpit_fpv_hero()
