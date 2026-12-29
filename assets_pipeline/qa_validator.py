"""Headless Blender CLI QA validator for all 8 Super Race .glb assets.

Reloads each .glb into an empty Blender scene, validates required contract nodes,
scale == (1, 1, 1), CORNER-domain vertex color attributes without NaNs, GltfExtras,
shape keys, NLA clips, triangle budgets, and writes assets/models/3d/asset_manifest.json.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import bpy

PIPELINE_ROOT = Path(__file__).resolve().parent
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from common.blender_utils import (
    LIVERIES_DIR,
    MODELS_3D_DIR,
    clear_scene,
    compute_world_aabb_yup,
)

SCALE_EPS = 1e-4

REQUIRED_NODES: dict[str, list[str]] = {
    "track_monza.glb": [
        "SECTOR_000",
        "COLLIDER_Barrier",
        "COLLIDER_Barrier_Left",
        "COLLIDER_Barrier_Right",
        "CAM_Trackside_01",
    ],
    "car_f1_modular.glb": [
        "LOD0_Root",
        "LOD1_Root",
        "LOD2_Root",
        "CHASSIS_Monocoque",
        "CONTACT_SHADOW_Quad",
        "PART_FrontWing_Main",
        "PART_FrontWing_Endplate_L",
        "PART_FrontWing_Endplate_R",
        "PART_RearWing_DRSFlap",
        "PART_RearWing_Assembly",
        "PART_Sidepod_L",
        "PART_Sidepod_R",
        "PART_FloorEdge_L",
        "PART_FloorEdge_R",
        "BREAKABLE_Wing_Front",
        "BREAKABLE_Wing_Rear",
        "DRS_Flap",
        "WHEEL_FL",
        "WHEEL_FR",
        "WHEEL_RL",
        "WHEEL_RR",
        "TYRE_Stripe_FL",
        "TYRE_Stripe_FR",
        "TYRE_Stripe_RL",
        "TYRE_Stripe_RR",
        "BRAKE_DISC_FL",
        "BRAKE_DISC_FR",
        "BRAKE_DISC_RL",
        "BRAKE_DISC_RR",
        "ANCHOR_Helmet",
        "ANCHOR_TCam",
        "ANCHOR_Nose",
        "TCAM_Housing",
        "HALO_CenterPillar",
        "RAIN_LIGHT_Rear",
    ],
    "driver_f1.glb": [
        "DRIVER_Head",
        "DRIVER_Torso_Cockpit",
        "DRIVER_Arms_IK",
        "Armature_Podium",
        "MARSHAL_Rig",
    ],
    "podium_gp.glb": [
        "ANCHOR_Podium_P1",
        "ANCHOR_Podium_P2",
        "ANCHOR_Podium_P3",
        "SCREEN_WinnerFlag",
        "SCREEN_TeamLogo",
        "ANCHOR_Confetti_L",
        "ANCHOR_Confetti_R",
    ],
    "trophy_gp.glb": [
        "TROPHY_P1_Gold",
        "TROPHY_P2_Silver",
        "TROPHY_P3_Bronze",
        "TROPHY_Constructor",
    ],
    "crowd_pack.glb": [
        "CROWD_Var_01",
        "CROWD_Var_02",
        "CROWD_Var_03",
        "CROWD_Var_04",
    ],
    "props_race_pack.glb": [
        "PROP_Kerb_RedWhite",
        "PROP_Tecpro",
        "PROP_Armco",
        "GANTRY_Start",
        "LIGHT_Start_1",
        "LIGHT_Start_2",
        "LIGHT_Start_3",
        "LIGHT_Start_4",
        "LIGHT_Start_5",
        "LIGHT_Start_01",
        "LIGHT_Start_02",
        "LIGHT_Start_03",
        "LIGHT_Start_04",
        "LIGHT_Start_05",
        "LED_Marshal",
        "LED_Marshal_Sector1",
        "LED_Marshal_Sector2",
        "LED_Marshal_Sector3",
        "PROP_Tree_LOD0",
        "PROP_Tree_LOD1",
        "PROP_Grandstand",
    ],
    "pit_and_debris.glb": (
        [f"PIT_Gantry_{i}" for i in range(10)]
        + [f"PIT_Box_Floor_{i}" for i in range(10)]
        + [f"DEBRIS_Shard_{i:02d}" for i in range(1, 6)]
        + ["DEBRIS_WheelTether"]
    ),
}

REQUIRED_SHAPE_KEYS = ["NoseCrush", "SidepodCaveInL", "SidepodCaveInR", "RearWingCrack"]
REQUIRED_ACTIONS = [
    "idle_podium",
    "lift_trophy",
    "spray_champagne",
    "wave_flag",
    "sprint",
    "pickup_debris",
    "sweep",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _mesh_tri_count(obj: bpy.types.Object) -> int:
    if obj.type != "MESH" or obj.data is None:
        return 0
    mesh: bpy.types.Mesh = obj.data
    mesh.calc_loop_triangles()
    return len(mesh.loop_triangles)


def _descendant_tris(root: bpy.types.Object) -> int:
    total = _mesh_tri_count(root)
    for child in root.children_recursive:
        total += _mesh_tri_count(child)
    return total


def _validate_glb(filename: str) -> tuple[dict, list[str]]:
    errors: list[str] = []
    glb_path = MODELS_3D_DIR / filename
    if not glb_path.is_file():
        return {}, [f"Missing file: {glb_path}"]

    clear_scene()
    bpy.ops.import_scene.gltf(filepath=str(glb_path))

    objects_by_name = {obj.name: obj for obj in bpy.data.objects}
    node_names = sorted(objects_by_name.keys())

    for req in REQUIRED_NODES[filename]:
        if req not in objects_by_name:
            errors.append(f"[{filename}] Missing required node: {req}")

    total_tris = 0
    sectors_meta = []
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        sx, sy, sz = obj.scale
        if (
            abs(sx - 1.0) > SCALE_EPS
            or abs(sy - 1.0) > SCALE_EPS
            or abs(sz - 1.0) > SCALE_EPS
        ):
            errors.append(f"[{filename}] Non-unit scale on {obj.name}: ({sx:.5f}, {sy:.5f}, {sz:.5f})")

        mesh: bpy.types.Mesh = obj.data
        tri_c = _mesh_tri_count(obj)
        total_tris += tri_c

        for attr in mesh.color_attributes:
            if attr.domain != "CORNER":
                errors.append(
                    f"[{filename}] Color attr '{attr.name}' on {obj.name} has domain {attr.domain}, expected CORNER"
                )
            for item in attr.data:
                for ch in item.color:
                    if not math.isfinite(ch):
                        errors.append(f"[{filename}] NaN/Inf in Color attr '{attr.name}' on {obj.name}")
                        break

        if obj.name.startswith("SECTOR_"):
            for k in ("sector_id", "s_start", "s_end"):
                if k not in obj.keys():
                    errors.append(f"[{filename}] {obj.name} missing GltfExtras key '{k}'")
            aabb_min, aabb_max = compute_world_aabb_yup(obj)
            sectors_meta.append(
                {
                    "name": obj.name,
                    "sector_id": int(obj.get("sector_id", -1)),
                    "s_start": float(obj.get("s_start", 0.0)),
                    "s_end": float(obj.get("s_end", 0.0)),
                    "aabb_min": aabb_min,
                    "aabb_max": aabb_max,
                    "triangles": tri_c,
                }
            )

    # Category-specific QA budgets & contract checks.
    if filename == "track_monza.glb":
        cams = [o for o in bpy.data.objects if o.name.startswith("CAM_Trackside_")]
        if len(cams) < 8:
            errors.append(f"[{filename}] Expected >= 8 CAM_Trackside_* empties, got {len(cams)}")
        for c in cams:
            for k in ("s_start", "s_end", "default_fov"):
                if k not in c.keys():
                    errors.append(f"[{filename}] {c.name} missing GltfExtras '{k}'")
        if "SECTOR_000" in objects_by_name:
            sec0: bpy.types.Mesh = objects_by_name["SECTOR_000"].data
            if "Color" not in sec0.color_attributes:
                errors.append(f"[{filename}] SECTOR_000 missing 'Color' attribute")

    elif filename == "car_f1_modular.glb":
        chassis = objects_by_name.get("CHASSIS_Monocoque")
        if chassis and chassis.type == "MESH":
            sk_names = (
                [kb.name for kb in chassis.data.shape_keys.key_blocks]
                if chassis.data.shape_keys
                else []
            )
            for req_sk in REQUIRED_SHAPE_KEYS:
                if req_sk not in sk_names:
                    errors.append(f"[{filename}] CHASSIS_Monocoque missing shape key: {req_sk}")
        for lod, limit in (("LOD0_Root", 25000), ("LOD1_Root", 8000), ("LOD2_Root", 2500)):
            if lod in objects_by_name:
                t = _descendant_tris(objects_by_name[lod])
                if t > limit:
                    errors.append(f"[{filename}] {lod} tris {t} exceeds budget {limit}")

    elif filename == "driver_f1.glb":
        # Check exported action names (Blender 4.5 glTF importer restores NLA/action names).
        found_actions = {a.name for a in bpy.data.actions}
        for obj in bpy.data.objects:
            if obj.animation_data and obj.animation_data.nla_tracks:
                for tr in obj.animation_data.nla_tracks:
                    found_actions.add(tr.name)
        for req_a in REQUIRED_ACTIONS:
            if not any(req_a in fa for fa in found_actions):
                errors.append(f"[{filename}] Missing animation clip matching '{req_a}' (found: {sorted(found_actions)})")

    elif filename == "podium_gp.glb":
        if total_tris > 6000:
            errors.append(f"[{filename}] Total tris {total_tris} exceeds 6000")

    elif filename == "trophy_gp.glb":
        for name in REQUIRED_NODES[filename]:
            obj = objects_by_name.get(name)
            if obj:
                t = _mesh_tri_count(obj)
                if t > 2500:
                    errors.append(f"[{filename}] {name} tris {t} exceeds 2500")

    elif filename == "crowd_pack.glb":
        for name in REQUIRED_NODES[filename]:
            obj = objects_by_name.get(name)
            if obj:
                t = _mesh_tri_count(obj)
                if not (180 <= t <= 240):
                    errors.append(f"[{filename}] {name} tris {t} outside [180, 240]")
                if "Color" not in obj.data.color_attributes:
                    errors.append(f"[{filename}] {name} missing 'Color' attribute")
                if not obj.get("no_shadow_caster", False):
                    errors.append(f"[{filename}] {name} missing GltfExtras no_shadow_caster=True")

    elif filename == "props_race_pack.glb":
        for name in ("PROP_Kerb_RedWhite", "PROP_Tecpro", "PROP_Armco", "PROP_Tree_LOD0", "PROP_Tree_LOD1", "PROP_Grandstand"):
            obj = objects_by_name.get(name)
            if obj and "cull_category" not in obj.keys():
                errors.append(f"[{filename}] {name} missing GltfExtras 'cull_category'")

    elif filename == "pit_and_debris.glb":
        for i in range(1, 6):
            name = f"DEBRIS_Shard_{i:02d}"
            obj = objects_by_name.get(name)
            if obj:
                t = _mesh_tri_count(obj)
                if not (30 <= t <= 60):
                    errors.append(f"[{filename}] {name} tris {t} outside [30, 60]")

    sectors_meta.sort(key=lambda s: s["sector_id"])
    entry = {
        "file": f"models/3d/{filename}",
        "bytes": glb_path.stat().st_size,
        "sha256": _sha256_file(glb_path),
        "triangles": total_tris,
        "node_count": len(node_names),
        "nodes": node_names,
    }
    if sectors_meta:
        entry["sectors"] = sectors_meta
    return entry, errors


def main() -> None:
    all_errors: list[str] = []
    files_manifest = {}

    for filename in REQUIRED_NODES:
        entry, errs = _validate_glb(filename)
        all_errors.extend(errs)
        if entry:
            files_manifest[filename] = entry

    liveries_manifest = {}
    for tid in range(10):
        lp = LIVERIES_DIR / f"team_{tid}_albedo.png"
        if not lp.is_file():
            all_errors.append(f"Missing livery texture: {lp}")
        else:
            liveries_manifest[lp.name] = {
                "file": f"textures/liveries/{lp.name}",
                "bytes": lp.stat().st_size,
                "sha256": _sha256_file(lp),
            }

    if all_errors:
        print("[qa_validator] FAILED with errors:", file=sys.stderr)
        for err in all_errors:
            print(f"  - {err}", file=sys.stderr)
        sys.exit(1)

    manifest = {
        "schema_version": 1,
        "blender_version": ".".join(str(x) for x in bpy.app.version),
        "models": files_manifest,
        "liveries": liveries_manifest,
    }
    manifest_path = MODELS_3D_DIR / "asset_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[qa_validator] PASSED all {len(files_manifest)} models & {len(liveries_manifest)} liveries -> {manifest_path}")


if __name__ == "__main__":
    main()
