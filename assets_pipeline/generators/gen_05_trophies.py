"""Headless Blender CLI generator 05: GP trophies (<= 2,500 tris each)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import bmesh
from mathutils import Vector

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from common.blender_utils import (
    MODELS_3D_DIR,
    add_box_part,
    clear_scene,
    create_mesh_object,
    create_pbr_material,
    ensure_output_dirs,
    triangulate_bmesh,
)
from common.gltf_export import export_glb


def _build_lathed_cup(scale: float, profile: list[tuple[float, float]], segs: int = 24) -> bmesh.types.BMesh:
    bm = bmesh.new()
    rings = []
    for r, z in profile:
        ring = []
        for i in range(segs):
            ang = (i / segs) * math.tau
            ring.append(bm.verts.new((math.cos(ang) * r * scale, math.sin(ang) * r * scale, z * scale)))
        rings.append(ring)
    for k in range(len(rings) - 1):
        ra, rb = rings[k], rings[k + 1]
        for i in range(segs):
            inext = (i + 1) % segs
            bm.faces.new((ra[i], ra[inext], rb[inext], rb[i]))
    bm.faces.new(rings[0][::-1])
    bm.faces.new(rings[-1])
    # Sculpted twin side handles
    add_box_part(bm, (-0.18 * scale, 0.0, 0.42 * scale), (0.04 * scale, 0.03 * scale, 0.22 * scale))
    add_box_part(bm, (0.18 * scale, 0.0, 0.42 * scale), (0.04 * scale, 0.03 * scale, 0.22 * scale))
    triangulate_bmesh(bm)
    return bm


def build_trophies() -> Path:
    ensure_output_dirs()
    clear_scene()

    profile = [
        (0.11, 0.00),
        (0.11, 0.08),
        (0.06, 0.14),
        (0.045, 0.24),
        (0.10, 0.30),
        (0.16, 0.46),
        (0.14, 0.56),
        (0.11, 0.58),
    ]
    specs = [
        ("TROPHY_P1_Gold", (0.98, 0.78, 0.22, 1.0), 1.05, (-0.75, 0.0, 0.0)),
        ("TROPHY_P2_Silver", (0.86, 0.88, 0.92, 1.0), 0.95, (-0.25, 0.0, 0.0)),
        ("TROPHY_P3_Bronze", (0.80, 0.50, 0.26, 1.0), 0.88, (0.25, 0.0, 0.0)),
        ("TROPHY_Constructor", (0.92, 0.84, 0.48, 1.0), 1.15, (0.80, 0.0, 0.0)),
    ]
    for name, color, sc, loc in specs:
        mat = create_pbr_material(f"MAT_{name}", color, metallic=0.95, roughness=0.12)
        bm = _build_lathed_cup(sc, profile, segs=24)
        create_mesh_object(name, bm, material=mat, location=loc)

    out_path = MODELS_3D_DIR / "trophy_gp.glb"
    export_glb(out_path, export_animations=False, export_morph=False)
    print(f"[gen_05_trophies] Exported {out_path}")
    return out_path


if __name__ == "__main__":
    build_trophies()
