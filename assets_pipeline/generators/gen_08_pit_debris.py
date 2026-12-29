"""Headless Blender CLI generator 08: 10 pit gantries/box floors, 5 carbon shards (30-60 tris), and wheel tether."""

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
    ROSTER_PATH,
    add_box_part,
    add_cylinder_part,
    assign_planar_uv,
    clear_scene,
    create_mesh_object,
    create_pbr_material,
    ensure_output_dirs,
    hex_to_linear_rgba,
    load_json,
    triangulate_bmesh,
)
from common.gltf_export import export_glb


def build_pit_and_debris() -> Path:
    ensure_output_dirs()
    clear_scene()
    roster = load_json(ROSTER_PATH)

    carbon_mat = create_pbr_material("MAT_CarbonDebris", (0.045, 0.048, 0.055, 1.0), metallic=0.12, roughness=0.52)
    tether_mat = create_pbr_material("MAT_WheelTether", (0.90, 0.86, 0.14, 1.0), metallic=0.05, roughness=0.45)

    for team in roster["teams"]:
        tid = int(team["team_id"])
        pri = hex_to_linear_rgba(team["livery"]["primary_hex"])
        mat_team = create_pbr_material(f"MAT_PitTeam_{tid}", pri, metallic=0.25, roughness=0.32)
        y_off = tid * 11.0

        bm_g = bmesh.new()
        add_box_part(bm_g, (2.6, 0.0, 2.2), (0.28, 0.28, 4.4))
        add_box_part(bm_g, (0.0, 0.0, 4.25), (5.4, 0.48, 0.40))
        add_box_part(bm_g, (-2.6, 0.0, 2.2), (0.28, 0.28, 4.4))
        assign_planar_uv(bm_g, scale=3.0)
        triangulate_bmesh(bm_g)
        create_mesh_object(f"PIT_Gantry_{tid}", bm_g, material=mat_team, location=(0.0, y_off, 0.0), extras={"team_id": tid, "cull_category": "Environment"})

        bm_f = bmesh.new()
        add_box_part(bm_f, (0.0, 0.0, 0.02), (3.8, 7.2, 0.04))
        assign_planar_uv(bm_f, scale=3.0)
        triangulate_bmesh(bm_f)
        create_mesh_object(f"PIT_Box_Floor_{tid}", bm_f, material=mat_team, location=(0.0, y_off, 0.0), extras={"team_id": tid, "cull_category": "Environment"})

    # 5 irregular sharp carbon shards, strictly 30..=60 tris each.
    for idx in range(1, 6):
        bm_s = bmesh.new()
        # 3 intersecting/skewed thin plates: 3 * 12 = 36 tris (strictly within 30..=60!).
        ang = idx * 0.42
        m1 = Matrix.Rotation(ang, 4, "Z") @ Matrix.Diagonal((0.30 + idx * 0.03, 0.14, 0.022, 1.0))
        m2 = Matrix.Translation((0.08, 0.04, 0.01)) @ Matrix.Rotation(-ang * 1.2, 4, "Z") @ Matrix.Diagonal((0.20, 0.11, 0.018, 1.0))
        m3 = Matrix.Translation((-0.07, -0.02, -0.008)) @ Matrix.Rotation(ang * 0.7, 4, "Y") @ Matrix.Diagonal((0.18, 0.09, 0.016, 1.0))
        bmesh.ops.create_cube(bm_s, size=1.0, matrix=m1)
        bmesh.ops.create_cube(bm_s, size=1.0, matrix=m2)
        bmesh.ops.create_cube(bm_s, size=1.0, matrix=m3)
        assign_planar_uv(bm_s, scale=0.4)
        triangulate_bmesh(bm_s)
        create_mesh_object(
            f"DEBRIS_Shard_{idx:02d}",
            bm_s,
            material=carbon_mat,
            location=(-8.0, idx * 1.0, 0.0),
            extras={"no_shadow_caster": True, "cull_category": "PropsDebrisCrowd"},
        )

    # FIA Zylon wheel tether cable (unit length 1.0 m along Y so Bevy scales by actual distance).
    bm_th = bmesh.new()
    add_cylinder_part(
        bm_th,
        (0.0, 0.5, 0.0),
        0.018,
        1.0,
        segments=10,
        rot_matrix=Matrix.Rotation(math.pi * 0.5, 4, "X"),
    )
    triangulate_bmesh(bm_th)
    create_mesh_object(
        "DEBRIS_WheelTether",
        bm_th,
        material=tether_mat,
        location=(-10.0, 0.0, 0.0),
        extras={"cull_category": "PropsDebrisCrowd"},
    )

    out_path = MODELS_3D_DIR / "pit_and_debris.glb"
    export_glb(out_path, export_animations=False, export_morph=False)
    print(f"[gen_08_pit_debris] Exported {out_path}")
    return out_path


if __name__ == "__main__":
    build_pit_and_debris()
