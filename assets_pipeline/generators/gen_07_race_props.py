"""Headless Blender CLI generator 07: trackside props, start gantry, LED marshal, trees & grandstand."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import bmesh

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from common.blender_utils import (
    ATLASES_DIR,
    MODELS_3D_DIR,
    add_box_part,
    add_cylinder_part,
    assign_planar_uv,
    clear_scene,
    create_empty,
    create_mesh_object,
    create_pbr_material,
    ensure_output_dirs,
    triangulate_bmesh,
    write_png_rgba,
)
from common.gltf_export import export_glb


def _generate_props_atlas() -> Path:
    size = 256
    half = size // 2
    buf = bytearray(size * size * 4)
    for y in range(size):
        row_off = y * size * 4
        for x in range(size):
            if x < half and y < half:
                rgb = (208, 22, 22) if ((x // 8) % 2 == 0) else (238, 238, 240)
            elif x >= half and y < half:
                rgb = (24, 92, 200) if y < half // 2 else (232, 236, 240)
            elif x < half and y >= half:
                rgb = (42, 92, 34)
            else:
                rgb = (142, 146, 152)
            idx = row_off + x * 4
            buf[idx] = rgb[0]
            buf[idx + 1] = rgb[1]
            buf[idx + 2] = rgb[2]
            buf[idx + 3] = 255
    out = ATLASES_DIR / "props_atlas.png"
    write_png_rgba(out, size, size, buf)
    return out


def build_props_pack() -> Path:
    ensure_output_dirs()
    atlas = _generate_props_atlas()
    clear_scene()
    atlas_mat = create_pbr_material("MAT_PropsAtlas", (1.0, 1.0, 1.0, 1.0), roughness=0.72, image_path=atlas)
    metal_mat = create_pbr_material("MAT_PropsMetal", (0.58, 0.60, 0.64, 1.0), metallic=0.82, roughness=0.38)
    light_off_mat = create_pbr_material("MAT_StartLightOff", (0.14, 0.02, 0.02, 1.0), metallic=0.1, roughness=0.2, emission_color=(1.0, 0.05, 0.02), emission_strength=0.0)
    led_mat = create_pbr_material("MAT_MarshalLED", (0.04, 0.85, 0.16, 1.0), metallic=0.0, roughness=0.25, emission_color=(0.05, 1.0, 0.2), emission_strength=1.5)

    # Kerb modular piece
    bm = bmesh.new()
    add_box_part(bm, (0.0, 0.0, 0.06), (1.3, 4.0, 0.12))
    assign_planar_uv(bm, scale=4.0)
    triangulate_bmesh(bm)
    create_mesh_object("PROP_Kerb_RedWhite", bm, material=atlas_mat, location=(0.0, 0.0, 0.0), extras={"cull_category": "PropsDebrisCrowd"})

    # Tecpro safety barrier block
    bm = bmesh.new()
    add_box_part(bm, (0.0, 0.0, 0.55), (0.85, 2.2, 1.10))
    assign_planar_uv(bm, scale=2.2)
    triangulate_bmesh(bm)
    create_mesh_object("PROP_Tecpro", bm, material=atlas_mat, location=(4.0, 0.0, 0.0), extras={"cull_category": "PropsDebrisCrowd"})

    # Armco guardrail
    bm = bmesh.new()
    add_box_part(bm, (0.0, 0.0, 0.65), (0.16, 4.0, 0.42))
    add_box_part(bm, (0.0, -1.5, 0.35), (0.14, 0.14, 0.70))
    add_box_part(bm, (0.0, 1.5, 0.35), (0.14, 0.14, 0.70))
    assign_planar_uv(bm, scale=4.0)
    triangulate_bmesh(bm)
    create_mesh_object("PROP_Armco", bm, material=metal_mat, location=(8.0, 0.0, 0.0), extras={"cull_category": "Environment"})

    # Start gantry with 5 lights (both LIGHT_Start_1..5 and canonical LIGHT_Start_01..05).
    gantry = create_empty("GANTRY_Start", location=(0.0, 10.0, 0.0), extras={"cull_category": "CarsAsphaltLandmarks"})
    bm_g = bmesh.new()
    add_box_part(bm_g, (-8.5, 0.0, 3.6), (0.65, 0.65, 7.2))
    add_box_part(bm_g, (8.5, 0.0, 3.6), (0.65, 0.65, 7.2))
    add_box_part(bm_g, (0.0, 0.0, 6.8), (17.8, 0.95, 1.1))
    triangulate_bmesh(bm_g)
    create_mesh_object("GANTRY_Frame", bm_g, material=metal_mat, parent=gantry)
    for i in range(1, 6):
        lx = (i - 3) * 1.15
        bm_l = bmesh.new()
        add_box_part(bm_l, (0.0, 0.0, 0.0), (0.48, 0.30, 0.92))
        triangulate_bmesh(bm_l)
        lo = create_mesh_object(f"LIGHT_Start_{i}", bm_l, material=light_off_mat, location=(lx, 0.45, 6.0), parent=gantry)
        create_empty(f"LIGHT_Start_{i:02d}", parent=lo)

    # LED marshal panels (base + Sector 1..3 canonical names).
    for label, x_off in (("LED_Marshal", 14.0), ("LED_Marshal_Sector1", 16.0), ("LED_Marshal_Sector2", 18.0), ("LED_Marshal_Sector3", 20.0)):
        bm_led = bmesh.new()
        add_box_part(bm_led, (0.0, 0.0, 1.9), (0.14, 0.14, 3.8))
        add_box_part(bm_led, (0.0, 0.0, 3.8), (1.4, 0.18, 0.95))
        triangulate_bmesh(bm_led)
        create_mesh_object(label, bm_led, material=led_mat, location=(x_off, 0.0, 0.0), extras={"cull_category": "PropsDebrisCrowd"})

    # Trees LOD0 & LOD1
    bm_t0 = bmesh.new()
    add_cylinder_part(bm_t0, (0.0, 0.0, 2.2), 0.35, 4.4, segments=8)
    bmesh.ops.create_icosphere(bm_t0, subdivisions=2, radius=2.6, matrix=bmesh.ops.create_cone.__self__ if False else __import__("mathutils").Matrix.Translation((0.0, 0.0, 5.4)))
    assign_planar_uv(bm_t0, scale=4.0)
    triangulate_bmesh(bm_t0)
    create_mesh_object("PROP_Tree_LOD0", bm_t0, material=atlas_mat, location=(-12.0, 0.0, 0.0), extras={"cull_category": "Environment"})

    bm_t1 = bmesh.new()
    add_cylinder_part(bm_t1, (0.0, 0.0, 2.2), 0.32, 4.4, segments=6)
    bmesh.ops.create_icosphere(bm_t1, subdivisions=1, radius=2.6, matrix=__import__("mathutils").Matrix.Translation((0.0, 0.0, 5.4)))
    assign_planar_uv(bm_t1, scale=4.0)
    triangulate_bmesh(bm_t1)
    create_mesh_object("PROP_Tree_LOD1", bm_t1, material=atlas_mat, location=(-18.0, 0.0, 0.0), extras={"cull_category": "Environment"})

    # Grandstand
    bm_gs = bmesh.new()
    for step in range(6):
        add_box_part(bm_gs, (step * 1.4, 0.0, step * 0.75 + 0.4), (1.5, 28.0, 0.8 + step * 1.5 * 0.5))
    add_box_part(bm_gs, (3.6, 0.0, 8.8), (10.2, 28.8, 0.45))
    assign_planar_uv(bm_gs, scale=8.0)
    triangulate_bmesh(bm_gs)
    create_mesh_object("PROP_Grandstand", bm_gs, material=atlas_mat, location=(28.0, 0.0, 0.0), extras={"cull_category": "Environment"})

    out_path = MODELS_3D_DIR / "props_race_pack.glb"
    export_glb(out_path, export_animations=False, export_morph=False)
    print(f"[gen_07_race_props] Exported {out_path}")
    return out_path


if __name__ == "__main__":
    build_props_pack()
