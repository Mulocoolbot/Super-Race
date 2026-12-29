"""Shared headless Blender 4.5 helpers for Super Race asset generation."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Callable, Iterable, Sequence

import bpy
import bmesh
from mathutils import Matrix, Vector

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = REPO_ROOT / "assets"
MODELS_3D_DIR = ASSETS_DIR / "models" / "3d"
LIVERIES_DIR = ASSETS_DIR / "textures" / "liveries"
ATLASES_DIR = ASSETS_DIR / "textures" / "atlases"
TRACK_MONZA_PATH = ASSETS_DIR / "tracks" / "monza.json"
ROSTER_PATH = ASSETS_DIR / "roster.json"


def ensure_output_dirs() -> None:
    MODELS_3D_DIR.mkdir(parents=True, exist_ok=True)
    LIVERIES_DIR.mkdir(parents=True, exist_ok=True)
    ATLASES_DIR.mkdir(parents=True, exist_ok=True)


def clear_scene() -> None:
    """Removes every object and orphan datablock for deterministic builds."""
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for col in list(bpy.data.collections):
        bpy.data.collections.remove(col, do_unlink=True)
    for block_store in (
        bpy.data.meshes,
        bpy.data.materials,
        bpy.data.images,
        bpy.data.armatures,
        bpy.data.actions,
        bpy.data.cameras,
        bpy.data.lights,
    ):
        for datablock in list(block_store):
            block_store.remove(datablock, do_unlink=True)


def link_to_scene(obj: bpy.types.Object, parent: bpy.types.Object | None = None) -> bpy.types.Object:
    scene_col = bpy.context.scene.collection
    if obj.name not in scene_col.objects:
        scene_col.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    return obj


def create_empty(
    name: str,
    location: Sequence[float] = (0.0, 0.0, 0.0),
    rotation_euler: Sequence[float] = (0.0, 0.0, 0.0),
    parent: bpy.types.Object | None = None,
    extras: dict | None = None,
) -> bpy.types.Object:
    obj = bpy.data.objects.new(name, None)
    obj.empty_display_type = "PLAIN_AXES"
    obj.empty_display_size = 0.25
    obj.location = Vector(location)
    obj.rotation_euler = rotation_euler
    obj.scale = Vector((1.0, 1.0, 1.0))
    link_to_scene(obj, parent=parent)
    if extras:
        set_gltf_extras(obj, extras)
    return obj


def create_mesh_object(
    name: str,
    bm: bmesh.types.BMesh,
    material: bpy.types.Material | None = None,
    location: Sequence[float] = (0.0, 0.0, 0.0),
    parent: bpy.types.Object | None = None,
    smooth: bool = True,
    extras: dict | None = None,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()

    if smooth:
        for poly in mesh.polygons:
            poly.use_smooth = True

    obj = bpy.data.objects.new(name, mesh)
    obj.location = Vector(location)
    obj.scale = Vector((1.0, 1.0, 1.0))
    if material is not None:
        mesh.materials.append(material)
    link_to_scene(obj, parent=parent)
    if extras:
        set_gltf_extras(obj, extras)
    return obj


def apply_scale_only(obj: bpy.types.Object) -> None:
    """Bakes object scale into vertex coordinates so glTF exports scale == (1,1,1)."""
    if obj.type != "MESH" or obj.data is None:
        obj.scale = Vector((1.0, 1.0, 1.0))
        return
    sx, sy, sz = obj.scale
    if (
        abs(sx - 1.0) < 1e-6
        and abs(sy - 1.0) < 1e-6
        and abs(sz - 1.0) < 1e-6
    ):
        return
    scale_mat = Matrix.Diagonal((sx, sy, sz, 1.0))
    mesh: bpy.types.Mesh = obj.data
    if mesh.shape_keys and mesh.shape_keys.key_blocks:
        for kb in mesh.shape_keys.key_blocks:
            for item in kb.data:
                item.co = scale_mat @ item.co
    else:
        mesh.transform(scale_mat)
    mesh.update()
    obj.scale = Vector((1.0, 1.0, 1.0))


def set_gltf_extras(obj: bpy.types.Object, extras: dict) -> None:
    for key, val in extras.items():
        if isinstance(val, (str, int, float, bool)):
            obj[key] = val
        elif isinstance(val, (list, tuple)) and all(isinstance(v, (int, float)) for v in val):
            obj[key] = [float(v) if isinstance(v, float) else int(v) for v in val]
        else:
            obj[key] = json.dumps(val)


def hex_to_linear_rgba(hex_color: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    h = hex_color.strip().lstrip("#")
    if len(h) != 6:
        return (0.5, 0.5, 0.5, alpha)
    sr = int(h[0:2], 16) / 255.0
    sg = int(h[2:4], 16) / 255.0
    sb = int(h[4:6], 16) / 255.0

    def srgb_to_lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return (srgb_to_lin(sr), srgb_to_lin(sg), srgb_to_lin(sb), alpha)


def hex_to_srgb_rgb_u8(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.strip().lstrip("#")
    if len(h) != 6:
        return (128, 128, 128)
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def create_pbr_material(
    name: str,
    base_color: Sequence[float] = (0.5, 0.5, 0.5, 1.0),
    metallic: float = 0.0,
    roughness: float = 0.5,
    coat_weight: float = 0.0,
    coat_roughness: float = 0.08,
    emission_color: Sequence[float] | None = None,
    emission_strength: float = 0.0,
    image_path: Path | str | None = None,
    alpha: float = 1.0,
    use_vertex_color: bool = False,
) -> bpy.types.Material:
    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf is None:
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    rgba = (
        float(base_color[0]),
        float(base_color[1]),
        float(base_color[2]),
        float(base_color[3]) if len(base_color) > 3 else float(alpha),
    )
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Metallic"].default_value = float(metallic)
    bsdf.inputs["Roughness"].default_value = float(roughness)
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = float(coat_weight)
    if "Coat Roughness" in bsdf.inputs:
        bsdf.inputs["Coat Roughness"].default_value = float(coat_roughness)
    if "Alpha" in bsdf.inputs:
        bsdf.inputs["Alpha"].default_value = float(alpha)

    if emission_color is not None and emission_strength > 0.0:
        em = (
            float(emission_color[0]),
            float(emission_color[1]),
            float(emission_color[2]),
            1.0,
        )
        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = em
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = float(emission_strength)

    if image_path is not None:
        img_p = str(image_path)
        if os.path.exists(img_p):
            img = bpy.data.images.load(img_p, check_existing=True)
            img.colorspace_settings.name = "sRGB"
            tex = nt.nodes.new("ShaderNodeTexImage")
            tex.image = img
            nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    elif use_vertex_color:
        vcol = nt.nodes.new("ShaderNodeVertexColor")
        vcol.layer_name = "Color"
        nt.links.new(vcol.outputs["Color"], bsdf.inputs["Base Color"])

    if alpha < 0.999:
        mat.blend_method = "BLEND" if hasattr(mat, "blend_method") else None
    return mat


def bake_corner_color_attribute(
    mesh: bpy.types.Mesh,
    color_fn: Callable[[Vector, int], tuple[float, float, float, float]],
    name: str = "Color",
) -> None:
    """Bakes non-NaN RGBA vertex colors in the CORNER domain as required by QA."""
    if name in mesh.color_attributes:
        mesh.color_attributes.remove(mesh.color_attributes[name])
    attr = mesh.color_attributes.new(name=name, type="FLOAT_COLOR", domain="CORNER")
    verts = mesh.vertices
    for loop_idx, loop in enumerate(mesh.loops):
        co = verts[loop.vertex_index].co
        r, g, b, a = color_fn(co, loop_idx)
        attr.data[loop_idx].color = (
            _safe_unit(r),
            _safe_unit(g),
            _safe_unit(b),
            _safe_unit(a),
        )
    mesh.color_attributes.active_color = attr
    mesh.color_attributes.render_color_index = list(mesh.color_attributes).index(attr)
    mesh.update()


def _safe_unit(v: float) -> float:
    if not math.isfinite(v):
        return 0.0
    return max(0.0, min(1.0, float(v)))


def blender_to_gltf_yup(p: Sequence[float]) -> list[float]:
    """Converts Blender Z-up (x, y, z) to glTF/Bevy Y-up (x, z, -y)."""
    return [float(p[0]), float(p[2]), float(-p[1])]


def compute_world_aabb_yup(obj: bpy.types.Object) -> tuple[list[float], list[float]]:
    if obj.type != "MESH" or obj.data is None or len(obj.data.vertices) == 0:
        p = blender_to_gltf_yup(obj.matrix_world.translation)
        return (p, p)
    mw = obj.matrix_world
    xs, ys, zs = [], [], []
    for v in obj.data.vertices:
        w = mw @ v.co
        # glTF Y-up mapping: (x, z, -y)
        xs.append(w.x)
        ys.append(w.z)
        zs.append(-w.y)
    return (
        [round(min(xs), 3), round(min(ys), 3), round(min(zs), 3)],
        [round(max(xs), 3), round(max(ys), 3), round(max(zs), 3)],
    )


def ensure_uv_layer(bm: bmesh.types.BMesh, name: str = "UVMap") -> bmesh.types.BMLayerItem:
    uv_layer = bm.loops.layers.uv.get(name)
    if uv_layer is None:
        uv_layer = bm.loops.layers.uv.new(name)
    return uv_layer


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def add_cylinder_part(
    bm: bmesh.types.BMesh,
    center: Sequence[float],
    radius: float,
    depth: float,
    segments: int = 16,
    rot_matrix: Matrix | None = None,
) -> None:
    xf = Matrix.Translation(Vector(center))
    if rot_matrix is not None:
        xf = xf @ rot_matrix
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=True,
        segments=segments,
        radius1=radius,
        radius2=radius,
        depth=depth,
        matrix=xf,
    )


def add_box_part(
    bm: bmesh.types.BMesh,
    center: Sequence[float],
    size: Sequence[float],
    rot_matrix: Matrix | None = None,
) -> None:
    xf = Matrix.Translation(Vector(center))
    if rot_matrix is not None:
        xf = xf @ rot_matrix
    xf = xf @ Matrix.Diagonal((size[0], size[1], size[2], 1.0))
    bmesh.ops.create_cube(bm, size=1.0, matrix=xf)


def triangulate_bmesh(bm: bmesh.types.BMesh) -> None:
    bmesh.ops.triangulate(bm, faces=bm.faces[:], quad_method="BEAUTY", ngon_method="BEAUTY")


def assign_planar_uv(bm: bmesh.types.BMesh, scale: float = 1.0, u_axis: int = 0, v_axis: int = 1) -> None:
    uv_layer = ensure_uv_layer(bm)
    inv = 1.0 / max(scale, 1e-6)
    for f in bm.faces:
        for loop in f.loops:
            co = loop.vert.co
            loop[uv_layer].uv = (co[u_axis] * inv, co[v_axis] * inv)


def write_png_rgba(path: Path, width: int, height: int, rgba_bytes: bytes) -> Path:
    """Writes a standard RGB/RGBA PNG using only stdlib zlib/struct (works inside Blender Python)."""
    import struct
    import zlib

    path.parent.mkdir(parents=True, exist_ok=True)
    stride = width * 4
    raw = bytearray((stride + 1) * height)
    for y in range(height):
        dst = y * (stride + 1)
        src = y * stride
        raw[dst] = 0  # Filter type: None
        raw[dst + 1 : dst + 1 + stride] = rgba_bytes[src : src + stride]

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    compressed = zlib.compress(bytes(raw), level=6)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", compressed) + chunk(b"IEND", b"")
    path.write_bytes(png)
    return path
