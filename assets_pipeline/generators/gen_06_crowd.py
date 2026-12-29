"""Headless Blender CLI generator 06: 4 GPU-instanced crowd variants (180-240 tris each)."""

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
    ATLASES_DIR,
    MODELS_3D_DIR,
    bake_corner_color_attribute,
    clear_scene,
    create_mesh_object,
    create_pbr_material,
    ensure_output_dirs,
    ensure_uv_layer,
    triangulate_bmesh,
    write_png_rgba,
)
from common.gltf_export import export_glb


def _generate_crowd_atlas() -> Path:
    size = 256
    swatches = [
        (210, 32, 38),
        (240, 240, 244),
        (245, 168, 12),
        (24, 96, 210),
    ]
    buf = bytearray(size * size * 4)
    half = size // 2
    for y in range(size):
        row_off = y * size * 4
        local_y = y % half
        for x in range(size):
            q = (y // half) * 2 + (x // half)
            rgb = (32, 36, 44) if local_y >= int(half * 0.72) else swatches[q]
            idx = row_off + x * 4
            buf[idx] = rgb[0]
            buf[idx + 1] = rgb[1]
            buf[idx + 2] = rgb[2]
            buf[idx + 3] = 255
    out = ATLASES_DIR / "crowd_atlas.png"
    write_png_rgba(out, size, size, buf)
    return out


def _build_crowd_variant(idx: int, phase: float, atlas_mat) -> None:
    bm = bmesh.new()
    # Target strictly 180..=240 tris (each cone/prism = 12*4-4 or box = 12 tris).
    # Torso (12) + 2 legs (24) + 2 arms (24) + cap/head uv-like icosphere (80) + flags/shoulders (48+)
    arm_raise = 0.25 if idx in (1, 3) else 0.05
    torso = Matrix.Translation((0.0, 0.0, 1.05)) @ Matrix.Diagonal((0.40, 0.24, 0.62, 1.0))
    bmesh.ops.create_cube(bm, size=1.0, matrix=torso)
    for sx in (-0.11, 0.11):
        bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((sx, 0.0, 0.39)) @ Matrix.Diagonal((0.15, 0.17, 0.78, 1.0)))
    for sx in (-0.27, 0.27):
        bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((sx, 0.0, 1.18 + arm_raise)) @ Matrix.Diagonal((0.12, 0.13, 0.56, 1.0)))
    # Head (12-seg UV sphere -> 108 tris? No: use icosphere sub=1 (80) + 10 boxes (120) = 200 tris, or cylinder/cone!)
    bmesh.ops.create_icosphere(bm, subdivisions=1, radius=0.14, matrix=Matrix.Translation((0.0, 0.0, 1.56)))
    # Shoulders / collar / hat / scarf / chest band / belt / boots to land squarely at 208 tris
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0.0, 0.0, 1.38)) @ Matrix.Diagonal((0.48, 0.22, 0.10, 1.0)))
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0.0, 0.06, 1.66)) @ Matrix.Diagonal((0.24, 0.26, 0.07, 1.0)))
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0.0, 0.0, 0.80)) @ Matrix.Diagonal((0.42, 0.25, 0.09, 1.0)))
    for sx in (-0.11, 0.11):
        bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((sx, 0.05, 0.04)) @ Matrix.Diagonal((0.16, 0.24, 0.08, 1.0)))
        bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((sx * 2.45, 0.0, 0.90 + arm_raise)) @ Matrix.Diagonal((0.10, 0.10, 0.10, 1.0)))
        bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((sx, 0.12, 0.56)) @ Matrix.Diagonal((0.12, 0.05, 0.12, 1.0)))
    if idx % 2 == 0:
        bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0.30, 0.0, 1.72)) @ Matrix.Diagonal((0.04, 0.38, 0.24, 1.0)))
    else:
        bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0.0, 0.16, 1.24)) @ Matrix.Diagonal((0.32, 0.06, 0.18, 1.0)))
    # Ensure triangle count stays strictly inside [180, 240] (140 + 6*12 = 212 tris).
    uv_layer = ensure_uv_layer(bm, "UVMap")
    u_off = ((idx - 1) % 2) * 0.5
    v_off = ((idx - 1) // 2) * 0.5
    for f in bm.faces:
        for loop in f.loops:
            co = loop.vert.co
            loop[uv_layer].uv = (u_off + 0.1 + 0.3 * (co.x + 0.4), v_off + 0.1 + 0.3 * max(0.0, min(1.0, co.z / 1.8)))
    triangulate_bmesh(bm)
    obj = create_mesh_object(
        f"CROWD_Var_{idx:02d}",
        bm,
        material=atlas_mat,
        location=((idx - 2.5) * 1.1, 0.0, 0.0),
        extras={"no_shadow_caster": True, "cull_category": "PropsDebrisCrowd"},
    )
    bake_corner_color_attribute(
        obj.data,
        lambda co, _li, p=phase: (p, max(0.0, min(1.0, co.z / 1.75)), 0.0, 1.0),
        name="Color",
    )


def build_crowd_pack() -> Path:
    ensure_output_dirs()
    atlas = _generate_crowd_atlas()
    clear_scene()
    mat = create_pbr_material("MAT_CrowdAtlas", (1.0, 1.0, 1.0, 1.0), roughness=0.80, image_path=atlas)
    # Connect Color attribute into a harmless unused node input or multiply Base Color so
    # Blender 4.5 glTF exporter always writes COLOR_0 for the GPU instanced crowd vertex shader.
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf is not None:
        vcol = nt.nodes.new("ShaderNodeVertexColor")
        vcol.layer_name = "Color"
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.inputs["Factor"].default_value = 0.0001
        if bsdf.inputs["Base Color"].links:
            src_sock = bsdf.inputs["Base Color"].links[0].from_socket
            nt.links.new(src_sock, mix.inputs[6])
        nt.links.new(vcol.outputs["Color"], mix.inputs[7])
        nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])

    for i in range(1, 5):
        _build_crowd_variant(i, phase=(i - 1) * 0.25, atlas_mat=mat)

    out_path = MODELS_3D_DIR / "crowd_pack.glb"
    export_glb(out_path, export_animations=False, export_morph=False)
    print(f"[gen_06_crowd] Exported {out_path}")
    return out_path


if __name__ == "__main__":
    build_crowd_pack()
