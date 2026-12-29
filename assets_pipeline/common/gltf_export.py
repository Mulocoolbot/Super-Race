"""Standardized glTF 2.0 binary (.glb) exporter for Super Race."""

from __future__ import annotations

from pathlib import Path

import bpy


def export_glb(output_path: Path, export_animations: bool = False, export_morph: bool = False) -> Path:
    """Exports the current Blender scene to a .glb using the mandatory project flags.

    Convention: Blender +Y forward, +X right, +Z up -> glTF/Bevy Y-up (export_yup=True).
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    kwargs = dict(
        filepath=str(output_path),
        export_format="GLB",
        export_yup=True,
        export_apply=True,
        export_tangents=True,
        export_attributes=True,
        export_vertex_color="NAME",
        export_vertex_color_name="Color",
        export_all_vertex_colors=True,
        export_extras=True,
        export_materials="EXPORT",
        export_morph=export_morph,
        export_morph_normal=export_morph,
        export_animations=export_animations,
        export_animation_mode="NLA_TRACKS" if export_animations else "ACTIONS",
        export_skins=export_animations,
        export_all_influences=False,
    )
    bpy.ops.export_scene.gltf(**kwargs)
    return output_path
