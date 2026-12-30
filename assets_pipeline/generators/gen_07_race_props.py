"""Headless Blender CLI generator 07: trackside props, start gantry, LED marshal, trees, grandstand & 6-biome props."""

from __future__ import annotations

import sys
from pathlib import Path

import bmesh
from mathutils import Matrix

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
    flood_mat = create_pbr_material("MAT_FloodlightHead", (0.95, 0.96, 1.0, 1.0), metallic=0.1, roughness=0.15, emission_color=(1.0, 0.98, 0.92), emission_strength=3.5)
    pine_mat = create_pbr_material("MAT_AlpinePine", (0.10, 0.22, 0.12, 1.0), roughness=0.88)
    palm_mat = create_pbr_material("MAT_TropicalPalm", (0.18, 0.38, 0.14, 1.0), roughness=0.78)
    building_mat = create_pbr_material("MAT_UrbanFacade", (0.36, 0.38, 0.44, 1.0), metallic=0.25, roughness=0.52)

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

    # Start gantry with 5 lights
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

    # LED marshal panels
    for label, x_off in (("LED_Marshal", 14.0), ("LED_Marshal_Sector1", 16.0), ("LED_Marshal_Sector2", 18.0), ("LED_Marshal_Sector3", 20.0)):
        bm_led = bmesh.new()
        add_box_part(bm_led, (0.0, 0.0, 1.9), (0.14, 0.14, 3.8))
        add_box_part(bm_led, (0.0, 0.0, 3.8), (1.4, 0.18, 0.95))
        triangulate_bmesh(bm_led)
        create_mesh_object(label, bm_led, material=led_mat, location=(x_off, 0.0, 0.0), extras={"cull_category": "PropsDebrisCrowd"})

    # Trees LOD0 & LOD1
    bm_t0 = bmesh.new()
    add_cylinder_part(bm_t0, (0.0, 0.0, 2.2), 0.35, 4.4, segments=8)
    bmesh.ops.create_icosphere(bm_t0, subdivisions=2, radius=2.6, matrix=Matrix.Translation((0.0, 0.0, 5.4)))
    assign_planar_uv(bm_t0, scale=4.0)
    triangulate_bmesh(bm_t0)
    create_mesh_object("PROP_Tree_LOD0", bm_t0, material=atlas_mat, location=(-12.0, 0.0, 0.0), extras={"cull_category": "Environment"})

    bm_t1 = bmesh.new()
    add_cylinder_part(bm_t1, (0.0, 0.0, 2.2), 0.32, 4.4, segments=6)
    bmesh.ops.create_icosphere(bm_t1, subdivisions=1, radius=2.6, matrix=Matrix.Translation((0.0, 0.0, 5.4)))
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

    # --- Sprint 4 Biome Template Props ---
    bm_fl = bmesh.new()
    add_cylinder_part(bm_fl, (0.0, 0.0, 7.5), 0.28, 15.0, segments=8)
    add_box_part(bm_fl, (-1.6, 0.0, 15.0), (3.4, 0.45, 0.45))
    add_box_part(bm_fl, (-2.8, 0.0, 14.5), (1.8, 1.4, 0.75))
    triangulate_bmesh(bm_fl)
    create_mesh_object("PROP_Floodlight", bm_fl, material=flood_mat, location=(-26.0, 0.0, 0.0), extras={"cull_category": "Environment", "biome_prop": True})

    bm_pine = bmesh.new()
    add_cylinder_part(bm_pine, (0.0, 0.0, 1.8), 0.26, 3.6, segments=6)
    bmesh.ops.create_cone(bm_pine, cap_ends=True, cap_tris=True, segments=8, radius1=2.4, radius2=0.1, depth=6.2, matrix=Matrix.Translation((0.0, 0.0, 5.2)))
    bmesh.ops.create_cone(bm_pine, cap_ends=True, cap_tris=True, segments=8, radius1=1.8, radius2=0.08, depth=5.0, matrix=Matrix.Translation((0.0, 0.0, 7.8)))
    triangulate_bmesh(bm_pine)
    create_mesh_object("PROP_PineTree", bm_pine, material=pine_mat, location=(-32.0, 0.0, 0.0), extras={"cull_category": "Environment", "biome_prop": True})

    bm_palm = bmesh.new()
    add_cylinder_part(bm_palm, (0.0, 0.0, 4.0), 0.24, 8.0, segments=7)
    for k in range(5):
        ang = k * (2.0 * 3.14159265 / 5.0)
        rot = Matrix.Rotation(ang, 4, "Z") @ Matrix.Rotation(0.35, 4, "X")
        add_box_part(bm_palm, (0.0, 1.4, 8.1), (0.55, 3.0, 0.12), rot_matrix=rot)
    triangulate_bmesh(bm_palm)
    create_mesh_object("PROP_PalmTree", bm_palm, material=palm_mat, location=(-38.0, 0.0, 0.0), extras={"cull_category": "Environment", "biome_prop": True})

    bm_bld = bmesh.new()
    add_box_part(bm_bld, (0.0, 0.0, 9.0), (10.0, 16.0, 18.0))
    assign_planar_uv(bm_bld, scale=8.0)
    triangulate_bmesh(bm_bld)
    create_mesh_object("PROP_BuildingFacade", bm_bld, material=building_mat, location=(44.0, 0.0, 0.0), extras={"cull_category": "Environment", "biome_prop": True})

    bm_cf = bmesh.new()
    for px in (-2.0, 0.0, 2.0):
        add_box_part(bm_cf, (0.0, px, 1.8), (0.12, 0.12, 3.6))
    add_box_part(bm_cf, (0.0, 0.0, 2.4), (0.06, 4.2, 2.0))
    triangulate_bmesh(bm_cf)
    create_mesh_object("PROP_CatchFence", bm_cf, material=metal_mat, location=(52.0, 0.0, 0.0), extras={"cull_category": "PropsDebrisCrowd", "biome_prop": True})

    bm_st = bmesh.new()
    for step in range(4):
        add_box_part(bm_st, (step * 1.6, 0.0, step * 0.9 + 0.5), (1.7, 22.0, 1.0 + step * 0.8))
    add_box_part(bm_st, (2.6, 0.0, 6.2), (8.2, 22.6, 0.35))
    assign_planar_uv(bm_st, scale=8.0)
    triangulate_bmesh(bm_st)
    create_mesh_object("PROP_StadiumStand", bm_st, material=building_mat, location=(64.0, 0.0, 0.0), extras={"cull_category": "Environment", "biome_prop": True})

    out_path = MODELS_3D_DIR / "props_race_pack.glb"
    export_glb(out_path, export_animations=False, export_morph=False)
    print(f"[gen_07_race_props] Exported {out_path}")
    return out_path


if __name__ == "__main__":
    build_props_pack()
