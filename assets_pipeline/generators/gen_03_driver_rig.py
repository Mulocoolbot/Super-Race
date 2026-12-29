"""Headless Blender CLI generator 03: hybrid F1 driver rig + 3D track marshal rig.

Outputs assets/models/3d/driver_f1.glb with NLA animation tracks:
- Armature_Podium: idle_podium, lift_trophy, spray_champagne
- MARSHAL_Rig: wave_flag, sprint, pickup_debris, sweep
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from common.blender_utils import (
    MODELS_3D_DIR,
    add_box_part,
    add_cylinder_part,
    clear_scene,
    create_empty,
    create_mesh_object,
    create_pbr_material,
    ensure_output_dirs,
    link_to_scene,
    triangulate_bmesh,
)
from common.gltf_export import export_glb


def _build_armature(name: str, bones_spec: list[tuple[str, tuple, tuple, str | None]]) -> bpy.types.Object:
    arm_data = bpy.data.armatures.new(name)
    arm_obj = bpy.data.objects.new(name, arm_data)
    link_to_scene(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones
    created = {}
    for bname, head, tail, parent_name in bones_spec:
        bone = eb.new(bname)
        bone.head = Vector(head)
        bone.tail = Vector(tail)
        if parent_name and parent_name in created:
            bone.parent = created[parent_name]
        created[bname] = bone
    bpy.ops.object.mode_set(mode="OBJECT")
    return arm_obj


def _make_nla_clip(
    arm_obj: bpy.types.Object,
    clip_name: str,
    bone_keyframes: dict[str, list[tuple[int, tuple[float, float, float]]]],
    start_frame: int,
) -> None:
    action = bpy.data.actions.new(name=clip_name)
    arm_obj.animation_data_create()
    arm_obj.animation_data.action = action
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "XYZ"

    for bname, kfs in bone_keyframes.items():
        pb = arm_obj.pose.bones.get(bname)
        if pb is None:
            continue
        for fnum, rot in kfs:
            pb.rotation_euler = rot
            pb.keyframe_insert(data_path="rotation_euler", frame=fnum)

    track = arm_obj.animation_data.nla_tracks.new()
    track.name = clip_name
    strip = track.strips.new(clip_name, start_frame, action)
    strip.name = clip_name
    arm_obj.animation_data.action = None


def _attach_mesh_to_bone(mesh_obj: bpy.types.Object, arm_obj: bpy.types.Object, bone_name: str) -> None:
    mesh_obj.parent = arm_obj
    vg = mesh_obj.vertex_groups.new(name=bone_name)
    vg.add(list(range(len(mesh_obj.data.vertices))), 1.0, "REPLACE")
    mod = mesh_obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm_obj


def build_driver_and_marshal() -> Path:
    ensure_output_dirs()
    clear_scene()

    suit_mat = create_pbr_material("MAT_DriverSuit", (0.14, 0.16, 0.20, 1.0), metallic=0.05, roughness=0.62)
    helmet_mat = create_pbr_material("MAT_DriverHelmet", (0.90, 0.90, 0.92, 1.0), metallic=0.30, roughness=0.14, coat_weight=0.90)
    vest_mat = create_pbr_material("MAT_MarshalVest", (0.98, 0.28, 0.02, 1.0), metallic=0.0, roughness=0.58)
    flag_mat = create_pbr_material("MAT_YellowFlag", (0.98, 0.85, 0.02, 1.0), metallic=0.0, roughness=0.65)
    broom_mat = create_pbr_material("MAT_TrackBroom", (0.30, 0.22, 0.14, 1.0), metallic=0.0, roughness=0.80)

    # Cockpit driver head (separate node for 1st-person hysteresis toggle).
    bm_head = bmesh.new()
    bmesh.ops.create_uvsphere(bm_head, u_segments=14, v_segments=10, radius=0.145)
    triangulate_bmesh(bm_head)
    driver_head = create_mesh_object("DRIVER_Head", bm_head, material=helmet_mat, location=(0.0, 0.0, 0.78))

    bm_torso = bmesh.new()
    add_box_part(bm_torso, (0.0, 0.0, 0.0), (0.38, 0.24, 0.44))
    triangulate_bmesh(bm_torso)
    create_mesh_object("DRIVER_Torso_Cockpit", bm_torso, material=suit_mat, location=(0.0, -0.04, 0.46))

    bm_arms = bmesh.new()
    add_box_part(bm_arms, (-0.22, 0.22, 0.0), (0.09, 0.48, 0.09))
    add_box_part(bm_arms, (0.22, 0.22, 0.0), (0.09, 0.48, 0.09))
    triangulate_bmesh(bm_arms)
    create_mesh_object("DRIVER_Arms_IK", bm_arms, material=suit_mat, location=(0.0, 0.0, 0.56))

    # Podium humanoid armature with 3 NLA tracks.
    podium_arm = _build_armature(
        "Armature_Podium",
        [
            ("Root", (0.0, 0.0, 0.0), (0.0, 0.0, 0.85), None),
            ("Spine", (0.0, 0.0, 0.85), (0.0, 0.0, 1.42), "Root"),
            ("Arm_L", (-0.24, 0.0, 1.38), (-0.42, 0.0, 0.96), "Spine"),
            ("Arm_R", (0.24, 0.0, 1.38), (0.42, 0.0, 0.96), "Spine"),
        ],
    )
    bm_pb = bmesh.new()
    add_box_part(bm_pb, (0.0, 0.0, 1.12), (0.42, 0.24, 0.58))
    add_box_part(bm_pb, (-0.11, 0.0, 0.44), (0.15, 0.16, 0.84))
    add_box_part(bm_pb, (0.11, 0.0, 0.44), (0.15, 0.16, 0.84))
    triangulate_bmesh(bm_pb)
    podium_mesh = create_mesh_object("DRIVER_Podium_Body", bm_pb, material=suit_mat)
    _attach_mesh_to_bone(podium_mesh, podium_arm, "Spine")
    driver_head.parent = podium_arm

    _make_nla_clip(
        podium_arm,
        "idle_podium",
        {
            "Spine": [(1, (0.0, 0.0, 0.0)), (30, (0.03, 0.0, 0.0)), (60, (0.0, 0.0, 0.0))],
            "Arm_R": [(1, (0.0, 0.0, 0.0)), (60, (0.0, 0.0, 0.0))],
        },
        start_frame=1,
    )
    _make_nla_clip(
        podium_arm,
        "lift_trophy",
        {
            "Arm_L": [(1, (0.0, 0.0, 0.0)), (20, (-2.3, 0.0, 0.0)), (45, (-2.3, 0.0, 0.0)), (60, (0.0, 0.0, 0.0))],
            "Arm_R": [(1, (0.0, 0.0, 0.0)), (20, (-2.3, 0.0, 0.0)), (45, (-2.3, 0.0, 0.0)), (60, (0.0, 0.0, 0.0))],
        },
        start_frame=70,
    )
    _make_nla_clip(
        podium_arm,
        "spray_champagne",
        {
            "Arm_R": [(1, (-0.8, 0.0, 0.0)), (15, (-1.1, 0.25, 0.0)), (30, (-0.9, -0.25, 0.0)), (45, (-1.1, 0.2, 0.0))],
            "Spine": [(1, (0.0, 0.0, 0.0)), (22, (-0.12, 0.0, 0.15)), (45, (0.0, 0.0, -0.1))],
        },
        start_frame=140,
    )

    # 3D Track Marshal rig with vest, yellow flag, track broom, and 4 NLA tracks.
    marshal_arm = _build_armature(
        "MARSHAL_Rig",
        [
            ("M_Root", (2.0, 0.0, 0.0), (2.0, 0.0, 0.88), None),
            ("M_Spine", (2.0, 0.0, 0.88), (2.0, 0.0, 1.48), "M_Root"),
            ("M_Arm_L", (1.76, 0.0, 1.42), (1.58, 0.0, 1.00), "M_Spine"),
            ("M_Arm_R", (2.24, 0.0, 1.42), (2.42, 0.0, 1.00), "M_Spine"),
            ("M_Leg_L", (1.89, 0.0, 0.88), (1.89, 0.0, 0.05), "M_Root"),
            ("M_Leg_R", (2.11, 0.0, 0.88), (2.11, 0.0, 0.05), "M_Root"),
        ],
    )
    bm_m = bmesh.new()
    add_box_part(bm_m, (2.0, 0.0, 1.18), (0.44, 0.26, 0.56))
    add_box_part(bm_m, (1.89, 0.0, 0.44), (0.16, 0.16, 0.84))
    add_box_part(bm_m, (2.11, 0.0, 0.44), (0.16, 0.16, 0.84))
    bmesh.ops.create_uvsphere(bm_m, u_segments=10, v_segments=8, radius=0.14, matrix=Matrix.Translation((2.0, 0.0, 1.62)))
    triangulate_bmesh(bm_m)
    m_body = create_mesh_object("MARSHAL_Body", bm_m, material=vest_mat)
    _attach_mesh_to_bone(m_body, marshal_arm, "M_Spine")

    bm_flag = bmesh.new()
    add_cylinder_part(bm_flag, (2.42, 0.0, 1.32), 0.018, 0.90, segments=8)
    add_box_part(bm_flag, (2.42, 0.24, 1.56), (0.02, 0.46, 0.36))
    triangulate_bmesh(bm_flag)
    m_flag = create_mesh_object("MARSHAL_YellowFlag", bm_flag, material=flag_mat)
    _attach_mesh_to_bone(m_flag, marshal_arm, "M_Arm_R")

    bm_broom = bmesh.new()
    add_cylinder_part(bm_broom, (1.58, 0.12, 0.72), 0.016, 1.25, segments=8)
    add_box_part(bm_broom, (1.58, 0.12, 0.08), (0.42, 0.10, 0.12))
    triangulate_bmesh(bm_broom)
    m_broom = create_mesh_object("MARSHAL_Broom", bm_broom, material=broom_mat)
    _attach_mesh_to_bone(m_broom, marshal_arm, "M_Arm_L")

    create_empty("MARSHAL_HandSocket", location=(2.24, 0.28, 1.05), parent=marshal_arm)

    _make_nla_clip(
        marshal_arm,
        "wave_flag",
        {
            "M_Arm_R": [(1, (-1.4, -0.3, 0.0)), (12, (-1.4, 0.55, 0.0)), (24, (-1.4, -0.3, 0.0))],
        },
        start_frame=1,
    )
    _make_nla_clip(
        marshal_arm,
        "sprint",
        {
            "M_Leg_L": [(1, (-0.55, 0.0, 0.0)), (10, (0.55, 0.0, 0.0)), (20, (-0.55, 0.0, 0.0))],
            "M_Leg_R": [(1, (0.55, 0.0, 0.0)), (10, (-0.55, 0.0, 0.0)), (20, (0.55, 0.0, 0.0))],
            "M_Arm_L": [(1, (0.5, 0.0, 0.0)), (10, (-0.5, 0.0, 0.0)), (20, (0.5, 0.0, 0.0))],
            "M_Arm_R": [(1, (-0.5, 0.0, 0.0)), (10, (0.5, 0.0, 0.0)), (20, (-0.5, 0.0, 0.0))],
        },
        start_frame=30,
    )
    _make_nla_clip(
        marshal_arm,
        "pickup_debris",
        {
            "M_Spine": [(1, (0.0, 0.0, 0.0)), (15, (0.95, 0.0, 0.0)), (30, (0.0, 0.0, 0.0))],
            "M_Arm_R": [(1, (0.0, 0.0, 0.0)), (15, (-0.8, 0.0, 0.0)), (30, (-0.35, 0.0, 0.0))],
        },
        start_frame=60,
    )
    _make_nla_clip(
        marshal_arm,
        "sweep",
        {
            "M_Spine": [(1, (0.25, 0.0, -0.25)), (15, (0.25, 0.0, 0.25)), (30, (0.25, 0.0, -0.25))],
            "M_Arm_L": [(1, (-0.4, 0.0, -0.2)), (15, (-0.4, 0.0, 0.2)), (30, (-0.4, 0.0, -0.2))],
        },
        start_frame=100,
    )

    out_path = MODELS_3D_DIR / "driver_f1.glb"
    export_glb(out_path, export_animations=True, export_morph=False)
    print(f"[gen_03_driver_rig] Exported {out_path}")
    return out_path


if __name__ == "__main__":
    build_driver_and_marshal()
