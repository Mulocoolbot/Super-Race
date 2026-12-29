"""Headless Blender CLI generator 04: 3-tier GP podium stage (<= 6,000 tris)."""

from __future__ import annotations

import sys
from pathlib import Path

import bmesh

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from common.blender_utils import (
    MODELS_3D_DIR,
    add_box_part,
    assign_planar_uv,
    clear_scene,
    create_empty,
    create_mesh_object,
    create_pbr_material,
    ensure_output_dirs,
    triangulate_bmesh,
)
from common.gltf_export import export_glb


def build_podium() -> Path:
    ensure_output_dirs()
    clear_scene()

    stage_mat = create_pbr_material("MAT_PodiumStage", (0.10, 0.105, 0.12, 1.0), metallic=0.25, roughness=0.35)
    trim_mat = create_pbr_material("MAT_PodiumTrim", (0.85, 0.04, 0.04, 1.0), metallic=0.2, roughness=0.28)
    screen_mat = create_pbr_material("MAT_PodiumScreen", (0.04, 0.05, 0.08, 1.0), metallic=0.1, roughness=0.18, emission_color=(0.15, 0.18, 0.25), emission_strength=0.6)

    bm = bmesh.new()
    # Base plinth + 3 steps (P1 center highest, P2 left, P3 right).
    add_box_part(bm, (0.0, 0.0, 0.18), (6.4, 3.2, 0.36))
    add_box_part(bm, (0.0, 0.0, 0.78), (1.7, 1.5, 0.84))      # P1
    add_box_part(bm, (-1.85, 0.0, 0.62), (1.55, 1.4, 0.52))  # P2
    add_box_part(bm, (1.85, 0.0, 0.52), (1.55, 1.4, 0.32))   # P3
    add_box_part(bm, (0.0, -1.45, 1.85), (6.6, 0.35, 3.3))   # Back wall
    add_box_part(bm, (0.0, -0.45, 3.55), (6.8, 2.5, 0.22))   # Canopy
    assign_planar_uv(bm, scale=2.0)
    triangulate_bmesh(bm)
    create_mesh_object("PODIUM_Stage_Main", bm, material=stage_mat, smooth=False)

    bm_trim = bmesh.new()
    add_box_part(bm_trim, (0.0, 0.77, 1.18), (1.74, 0.04, 0.05))
    add_box_part(bm_trim, (-1.85, 0.72, 0.86), (1.59, 0.04, 0.05))
    add_box_part(bm_trim, (1.85, 0.72, 0.66), (1.59, 0.04, 0.05))
    triangulate_bmesh(bm_trim)
    create_mesh_object("PODIUM_Accent_Trim", bm_trim, material=trim_mat, smooth=False)

    bm_wf = bmesh.new()
    add_box_part(bm_wf, (0.0, -1.24, 2.35), (2.2, 0.04, 1.25))
    assign_planar_uv(bm_wf, scale=2.2)
    triangulate_bmesh(bm_wf)
    create_mesh_object("SCREEN_WinnerFlag", bm_wf, material=screen_mat, smooth=False)

    bm_tl = bmesh.new()
    add_box_part(bm_tl, (0.0, -1.24, 1.38), (1.6, 0.04, 0.55))
    assign_planar_uv(bm_tl, scale=1.6)
    triangulate_bmesh(bm_tl)
    create_mesh_object("SCREEN_TeamLogo", bm_tl, material=screen_mat, smooth=False)

    create_empty("ANCHOR_Podium_P1", location=(0.0, 0.0, 1.20))
    create_empty("ANCHOR_Podium_P2", location=(-1.85, 0.0, 0.88))
    create_empty("ANCHOR_Podium_P3", location=(1.85, 0.0, 0.68))
    create_empty("ANCHOR_Confetti_L", location=(-2.9, 0.4, 3.2))
    create_empty("ANCHOR_Confetti_R", location=(2.9, 0.4, 3.2))

    out_path = MODELS_3D_DIR / "podium_gp.glb"
    export_glb(out_path, export_animations=False, export_morph=False)
    print(f"[gen_04_podium] Exported {out_path}")
    return out_path


if __name__ == "__main__":
    build_podium()
