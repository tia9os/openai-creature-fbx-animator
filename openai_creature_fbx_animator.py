#!/usr/bin/env python3
"""
Create a non-humanoid creature animation for an FBX using the OpenAI API.

Run with Blender's Python:

    export OPENAI_API_KEY="sk-..."
    blender --background --python openai_creature_fbx_animator.py -- creature.fbx

Non-interactive example:

    blender --background --python openai_creature_fbx_animator.py -- creature.fbx \
        --description "a tense spider-like crawl, then a sudden strike" \
        --output creature_animated.fbx

What this does:
  1. Imports the FBX in Blender.
  2. Reads the armature bone names, hierarchy, and inferred creature parts.
  3. Sends that rig summary and the user's animation description to OpenAI.
  4. Receives a strict JSON animation plan.
  5. Applies the plan as Blender keyframes and exports a baked animated FBX.

This is not humanoid retargeting. It works from the creature rig it sees:
body/core, head, tail, wings, fins, limbs, tentacles, and unknown appendages.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import socket
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

try:
    import bpy
    from mathutils import Euler, Quaternion, Vector
except ImportError:
    bpy = None
    Euler = None
    Quaternion = None
    Vector = None

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

DEFAULT_FRAME_START = 1
DEFAULT_MODEL = "gpt-5.5"
DEFAULT_ENDPOINT = "https://api.openai.com/v1/responses"
DEFAULT_MAX_OUTPUT_TOKENS = 20000
DEFAULT_TIMEOUT = 300
MAX_ROTATION_RADIANS = 1.35
MAX_ROOT_EXTENTS = 2.5
FALLBACK_FORWARD_AXIS = "Y"
CURRENT_PLAN_VERSION = 2
CREATURE_ROTATION_SPACE = "creature"
LEGACY_ROTATION_SPACE = "bone_local"


@dataclass
class RigGroups:
    root: str | None = None
    core: list[str] = field(default_factory=list)
    head: list[str] = field(default_factory=list)
    tail: list[str] = field(default_factory=list)
    wings: list[str] = field(default_factory=list)
    fins: list[str] = field(default_factory=list)
    limbs: list[str] = field(default_factory=list)
    tentacles: list[str] = field(default_factory=list)
    misc: list[str] = field(default_factory=list)

    def known_names(self) -> set[str]:
        names: set[str] = set()
        for group in (
            self.core,
            self.head,
            self.tail,
            self.wings,
            self.fins,
            self.limbs,
            self.tentacles,
            self.misc,
        ):
            names.update(group)
        if self.root:
            names.add(self.root)
        return names


@dataclass(frozen=True)
class BoneTarget:
    name: str
    chain_root: str
    chain_index: int
    chain_count: int
    side: str


def normalized_words(description: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", description.lower()))


def has_any(words: set[str], candidates: Iterable[str]) -> bool:
    return any(candidate in words for candidate in candidates)


def smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def clear_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()


def import_fbx(input_path: Path) -> list:
    before = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=str(input_path))
    imported = [obj for obj in bpy.data.objects if obj not in before]
    return imported or list(bpy.context.scene.objects)


def clear_existing_animation(objects: list) -> None:
    for obj in objects:
        obj.animation_data_clear()
        data = getattr(obj, "data", None)
        if data and hasattr(data, "animation_data_clear"):
            data.animation_data_clear()
        shape_keys = getattr(data, "shape_keys", None) if data else None
        if shape_keys and hasattr(shape_keys, "animation_data_clear"):
            shape_keys.animation_data_clear()


def primary_armature(objects: list):
    armatures = [obj for obj in objects if obj.type == "ARMATURE"]
    if not armatures:
        armatures = [obj for obj in bpy.data.objects if obj.type == "ARMATURE"]
    if not armatures:
        return None
    return max(armatures, key=lambda obj: len(obj.pose.bones))


def simplify_name(name: str) -> str:
    value = name.lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    value = re.sub(r"(^|_)(l|r|left|right)(_|$)", "_", value)
    value = re.sub(r"_(l|r|left|right)$", "", value)
    return value.strip("_")


def name_has(name: str, terms: Iterable[str]) -> bool:
    value = simplify_name(name)
    return any(term in value for term in terms)


def is_root_name(name: str) -> bool:
    return name_has(name, ("root", "master", "origin", "base", "global"))


def is_core_name(name: str) -> bool:
    return name_has(
        name,
        (
            "body",
            "spine",
            "torso",
            "chest",
            "belly",
            "abdomen",
            "pelvis",
            "hip",
            "hips",
            "back",
            "neck",
        ),
    )


def is_head_name(name: str) -> bool:
    return name_has(name, ("head", "skull", "jaw", "snout", "muzzle", "beak", "neck"))


def is_tail_name(name: str) -> bool:
    return name_has(name, ("tail", "caudal"))


def is_wing_name(name: str) -> bool:
    return name_has(name, ("wing", "feather", "pinion"))


def is_fin_name(name: str) -> bool:
    return name_has(name, ("fin", "flipper", "paddle"))


def is_tentacle_name(name: str) -> bool:
    return name_has(
        name,
        ("tentacle", "antenna", "tendril", "feel", "whisker", "barbel", "horn"),
    )


def is_limb_name(name: str) -> bool:
    return name_has(
        name,
        (
            "leg",
            "limb",
            "arm",
            "thigh",
            "shin",
            "calf",
            "fore",
            "hind",
            "rear",
            "front",
            "foot",
            "feet",
            "paw",
            "hoof",
            "claw",
            "talon",
            "toe",
        ),
    )


def is_terminal_helper_bone(pose_bone) -> bool:
    if pose_bone.children:
        return False
    value = pose_bone.name.lower()
    return bool(re.search(r"(?:[._\- ]end|end_end)$", value))


def bone_depth(pose_bone) -> int:
    depth = 0
    current = pose_bone.parent
    while current is not None:
        depth += 1
        current = current.parent
    return depth


def sort_bones_by_hierarchy(names: Iterable[str], armature) -> list[str]:
    return sorted(
        set(names),
        key=lambda name: (
            bone_depth(armature.pose.bones[name]),
            armature.pose.bones.find(name),
        ),
    )


def infer_core_chain(armature, groups: RigGroups) -> list[str]:
    if not groups.root:
        return []
    root_bone = armature.pose.bones.get(groups.root)
    if not root_bone:
        return []

    chain: list[str] = []
    current = root_bone
    while current.children:
        children = sorted(current.children, key=lambda bone: bone.length, reverse=True)
        next_bone = children[0]
        if next_bone.name in groups.known_names():
            break
        chain.append(next_bone.name)
        current = next_bone
        if len(chain) >= 5:
            break
    return chain


def infer_appendage_chains(armature, groups: RigGroups) -> list[str]:
    known = groups.known_names()
    leaves = [bone for bone in armature.pose.bones if not bone.children]
    chains: list[list[str]] = []

    for leaf in leaves:
        chain: list[str] = []
        current = leaf
        while current is not None and current.name not in known:
            chain.append(current.name)
            parent = current.parent
            if parent is None or parent.name == groups.root or len(parent.children) > 1:
                break
            current = parent
        if chain:
            chains.append(list(reversed(chain)))

    chains.sort(key=lambda chain: (-len(chain), chain[0]))
    inferred: list[str] = []
    for chain in chains[:10]:
        inferred.extend(chain[:4])
    return sort_bones_by_hierarchy(inferred, armature)


def classify_rig(armature) -> RigGroups:
    groups = RigGroups()
    pose_bones = list(armature.pose.bones)
    parentless = [bone for bone in pose_bones if bone.parent is None]

    root_candidates = [bone.name for bone in pose_bones if is_root_name(bone.name)]
    if root_candidates:
        groups.root = sort_bones_by_hierarchy(root_candidates, armature)[0]
    elif parentless:
        groups.root = parentless[0].name

    if groups.root and is_core_name(groups.root) and not is_root_name(groups.root):
        groups.core.append(groups.root)

    for bone in pose_bones:
        name = bone.name
        if name == groups.root:
            continue
        if is_terminal_helper_bone(bone):
            continue
        if is_tail_name(name):
            groups.tail.append(name)
        elif is_wing_name(name):
            groups.wings.append(name)
        elif is_fin_name(name):
            groups.fins.append(name)
        elif is_tentacle_name(name):
            groups.tentacles.append(name)
        elif is_head_name(name):
            groups.head.append(name)
        elif is_limb_name(name):
            groups.limbs.append(name)
        elif is_core_name(name):
            groups.core.append(name)
        else:
            groups.misc.append(name)

    if not groups.core:
        groups.core = infer_core_chain(armature, groups)
    if not groups.limbs:
        groups.limbs = infer_appendage_chains(armature, groups)

    groups.core = sort_bones_by_hierarchy(groups.core, armature)
    groups.head = sort_bones_by_hierarchy(groups.head, armature)
    groups.tail = sort_bones_by_hierarchy(groups.tail, armature)
    groups.wings = sort_bones_by_hierarchy(groups.wings, armature)
    groups.fins = sort_bones_by_hierarchy(groups.fins, armature)
    groups.limbs = sort_bones_by_hierarchy(groups.limbs, armature)
    groups.tentacles = sort_bones_by_hierarchy(groups.tentacles, armature)
    groups.misc = sort_bones_by_hierarchy(groups.misc, armature)
    return groups


def group_bone_chains(names: Iterable[str], armature) -> list[list[str]]:
    valid_names = {
        name
        for name in names
        if armature.pose.bones.get(name) is not None
        and not is_terminal_helper_bone(armature.pose.bones[name])
    }
    if not valid_names:
        return []

    roots = [
        armature.pose.bones[name]
        for name in valid_names
        if armature.pose.bones[name].parent is None
        or armature.pose.bones[name].parent.name not in valid_names
    ]
    roots.sort(key=lambda bone: (bone_depth(bone), armature.pose.bones.find(bone.name)))
    chains: list[list[str]] = []

    def collect(pose_bone, path: list[str]) -> None:
        children = [child for child in pose_bone.children if child.name in valid_names]
        children.sort(key=lambda bone: armature.pose.bones.find(bone.name))
        next_path = [*path, pose_bone.name]
        if not children:
            chains.append(next_path)
            return
        for child in children:
            collect(child, next_path)

    for root in roots:
        collect(root, [])
    return chains


def group_chain_context(names: Iterable[str], armature) -> dict[str, tuple[str, int, int]]:
    contexts: dict[str, tuple[str, int, int]] = {}
    for chain in group_bone_chains(names, armature):
        count = len(chain)
        root = chain[0]
        for index, name in enumerate(chain):
            previous = contexts.get(name)
            if previous is None or count > previous[2]:
                contexts[name] = (root, index, count)
    return contexts


def limb_end_bones(armature, groups: RigGroups) -> list[str]:
    return sorted(
        {chain[-1] for chain in group_bone_chains(groups.limbs, armature) if chain},
        key=lambda name: armature.pose.bones.find(name),
    )


def scene_world_corners(objects: Iterable) -> list[Vector]:
    objects = list(objects)
    measured = [obj for obj in objects if getattr(obj, "type", None) == "MESH"]
    if not measured:
        measured = [
            obj
            for obj in objects
            if getattr(obj, "type", None) not in {"CAMERA", "LIGHT", "EMPTY"}
        ]

    coords: list[Vector] = []
    for obj in measured:
        if not hasattr(obj, "bound_box"):
            continue
        try:
            for corner in obj.bound_box:
                coords.append(obj.matrix_world @ Vector(corner))
        except Exception:
            continue
    return coords


def scene_extent(objects: Iterable) -> float:
    coords = scene_world_corners(objects)

    if not coords:
        return 1.0

    min_v = Vector((min(v.x for v in coords), min(v.y for v in coords), min(v.z for v in coords)))
    max_v = Vector((max(v.x for v in coords), max(v.y for v in coords), max(v.z for v in coords)))
    extent = max(
        (max_v - min_v).length,
        max_v.x - min_v.x,
        max_v.y - min_v.y,
        max_v.z - min_v.z,
    )
    return max(0.000001, extent)


def axis_vector(axis: str) -> Vector:
    sign = -1.0 if axis.startswith("-") else 1.0
    name = axis[-1]
    if name == "X":
        return Vector((sign, 0.0, 0.0))
    if name == "Y":
        return Vector((0.0, sign, 0.0))
    if name == "Z":
        return Vector((0.0, 0.0, sign))
    return Vector((0.0, 1.0, 0.0))


def creature_world_axes(args: argparse.Namespace) -> tuple[Vector, Vector, Vector]:
    forward = axis_vector(active_forward_axis(args))
    up = Vector((0.0, 0.0, 1.0))
    if abs(forward.dot(up)) > 0.999:
        up = Vector((0.0, 1.0, 0.0))
    right = forward.cross(up)
    right.normalize()
    up = right.cross(forward)
    up.normalize()
    return right, forward, up


def scene_axis_dimensions(objects: Iterable, args: argparse.Namespace) -> Vector:
    coords = scene_world_corners(objects)
    if not coords:
        return Vector((1.0, 1.0, 1.0))

    dimensions = []
    for axis in creature_world_axes(args):
        projected = [coordinate.dot(axis) for coordinate in coords]
        dimensions.append(max(projected) - min(projected))
    largest = max(max(dimensions), 0.000001)
    floor = largest * 0.01
    return Vector(tuple(max(floor, value) for value in dimensions))


def dominant_axis(vector: Vector) -> str | None:
    horizontal = Vector((vector.x, vector.y, 0.0))
    if horizontal.length > 0.000001:
        if abs(horizontal.x) >= abs(horizontal.y):
            return "X" if horizontal.x >= 0.0 else "-X"
        return "Y" if horizontal.y >= 0.0 else "-Y"

    if abs(vector.z) > 0.000001:
        return "Z" if vector.z >= 0.0 else "-Z"
    return None


def average_bone_world_position(armature, names: Iterable[str]) -> Vector | None:
    positions: list[Vector] = []
    for name in names:
        pose_bone = armature.pose.bones.get(name)
        if pose_bone is None:
            continue
        center = pose_bone.head.lerp(pose_bone.tail, 0.5)
        positions.append(armature.matrix_world @ center)

    if not positions:
        return None
    total = Vector((0.0, 0.0, 0.0))
    for position in positions:
        total += position
    return total / len(positions)


def infer_forward_axis(armature, groups: RigGroups | None) -> str | None:
    if armature is None or groups is None:
        return None

    reference_names = groups.core[:]
    if groups.root and groups.root not in reference_names:
        reference_names.append(groups.root)

    head_position = average_bone_world_position(armature, groups.head)
    tail_position = average_bone_world_position(armature, groups.tail)
    reference_position = average_bone_world_position(armature, reference_names)

    candidate_vectors: list[Vector] = []
    if head_position is not None and tail_position is not None:
        candidate_vectors.append(head_position - tail_position)
    if head_position is not None and reference_position is not None:
        candidate_vectors.append(head_position - reference_position)
    if tail_position is not None and reference_position is not None:
        candidate_vectors.append(reference_position - tail_position)

    limb_names = groups.limbs + groups.misc
    front_names = [name for name in limb_names if name_has(name, ("front", "fore"))]
    back_names = [
        name
        for name in limb_names
        if name_has(name, ("back", "hind", "rear"))
    ]
    front_position = average_bone_world_position(armature, front_names)
    back_position = average_bone_world_position(armature, back_names)
    if front_position is not None and back_position is not None:
        candidate_vectors.append(front_position - back_position)

    for vector in candidate_vectors:
        axis = dominant_axis(vector)
        if axis is not None:
            return axis
    return None


def resolve_forward_axis(args: argparse.Namespace, armature=None, groups=None) -> str:
    requested = getattr(args, "forward_axis", "auto")
    if requested != "auto":
        return requested
    return infer_forward_axis(armature, groups) or FALLBACK_FORWARD_AXIS


def active_forward_axis(args: argparse.Namespace) -> str:
    return getattr(args, "resolved_forward_axis", None) or resolve_forward_axis(args)


def root_location_to_world(location: Vector, args: argparse.Namespace) -> Vector:
    right, forward, up = creature_world_axes(args)
    return (right * location.x) + (forward * location.y) + (up * location.z)


def world_vector_to_creature(vector: Vector, args: argparse.Namespace) -> Vector:
    right, forward, up = creature_world_axes(args)
    return Vector((vector.dot(right), vector.dot(forward), vector.dot(up)))


def geometric_bone_side(
    armature,
    bone_name: str,
    groups: RigGroups,
    args: argparse.Namespace,
) -> str:
    named_side = side_name(bone_name)
    if named_side != "center":
        return named_side

    pose_bone = armature.pose.bones.get(bone_name)
    root_bone = armature.pose.bones.get(groups.root) if groups.root else None
    if pose_bone is None or root_bone is None:
        return "center"

    center = armature.matrix_world @ pose_bone.head.lerp(pose_bone.tail, 0.5)
    root_center = armature.matrix_world @ root_bone.head.lerp(root_bone.tail, 0.5)
    creature_offset = world_vector_to_creature(center - root_center, args)
    if abs(creature_offset.x) <= max(0.00000001, (center - root_center).length * 0.1):
        return "center"
    return "right" if creature_offset.x > 0.0 else "left"


def reset_pose(armature) -> None:
    for pose_bone in armature.pose.bones:
        pose_bone.rotation_mode = "XYZ"
        pose_bone.location = (0.0, 0.0, 0.0)
        pose_bone.scale = (1.0, 1.0, 1.0)
        pose_bone.rotation_euler = (0.0, 0.0, 0.0)


def top_level_imported_objects(objects: list) -> list:
    imported_set = set(objects)
    top_level = [obj for obj in objects if obj.parent not in imported_set]
    return top_level or objects


def print_rig_summary(armature, groups: RigGroups) -> None:
    print(f"Armature: {armature.name}")
    print(
        "Rig groups: "
        f"core={len(groups.core)}, "
        f"head={len(groups.head)}, "
        f"tail={len(groups.tail)}, "
        f"wings={len(groups.wings)}, "
        f"fins={len(groups.fins)}, "
        f"limbs={len(groups.limbs)}, "
        f"tentacles={len(groups.tentacles)}, "
        f"misc={len(groups.misc)}"
    )


def export_fbx(output_path: Path, objects: Iterable | None = None) -> None:
    use_selection = objects is not None
    if use_selection:
        bpy.ops.object.select_all(action="DESELECT")
        selected = [obj for obj in objects if obj and obj.name in bpy.data.objects]
        for obj in selected:
            obj.hide_set(False)
            obj.hide_select = False
            obj.select_set(True)
        if selected:
            bpy.context.view_layer.objects.active = selected[0]
    else:
        bpy.ops.object.select_all(action="SELECT")
    bpy.ops.export_scene.fbx(
        filepath=str(output_path),
        use_selection=use_selection,
        object_types={"EMPTY", "ARMATURE", "MESH", "OTHER"},
        add_leaf_bones=False,
        bake_anim=True,
        bake_anim_step=1.0,
        bake_anim_simplify_factor=0.0,
        bake_anim_use_all_bones=True,
        bake_anim_use_nla_strips=False,
        bake_anim_use_all_actions=False,
        bake_anim_force_startend_keying=True,
        use_custom_props=True,
        path_mode="AUTO",
    )


rigtools = SimpleNamespace(
    DEFAULT_FRAME_START=DEFAULT_FRAME_START,
    RigGroups=RigGroups,
    normalized_words=normalized_words,
    has_any=has_any,
    smoothstep=smoothstep,
    clear_scene=clear_scene,
    import_fbx=import_fbx,
    primary_armature=primary_armature,
    classify_rig=classify_rig,
    reset_pose=reset_pose,
    scene_extent=scene_extent,
    scene_axis_dimensions=scene_axis_dimensions,
    top_level_imported_objects=top_level_imported_objects,
    print_rig_summary=print_rig_summary,
    export_fbx=export_fbx,
    clear_existing_animation=clear_existing_animation,
)


PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "plan_version",
        "rotation_space",
        "summary",
        "style",
        "duration_seconds",
        "fps",
        "loop",
        "root",
        "bone_channels",
        "gait",
    ],
    "properties": {
        "plan_version": {
            "type": "integer",
            "enum": [CURRENT_PLAN_VERSION],
            "description": "Animation plan contract version.",
        },
        "rotation_space": {
            "type": "string",
            "enum": [CREATURE_ROTATION_SPACE],
            "description": (
                "Rotations use the creature-space semantic basis supplied in the prompt."
            ),
        },
        "summary": {
            "type": "string",
            "description": "One concise sentence describing the generated motion.",
        },
        "style": {
            "type": "string",
            "enum": [
                "idle",
                "walk",
                "run",
                "crawl",
                "fly",
                "swim",
                "jump",
                "attack",
                "expressive",
            ],
        },
        "duration_seconds": {
            "type": "number",
            "minimum": 0.3,
            "maximum": 12.0,
        },
        "fps": {
            "type": "integer",
            "minimum": 12,
            "maximum": 120,
        },
        "loop": {"type": "boolean"},
        "root": {
            "type": "object",
            "additionalProperties": False,
            "required": ["keyframes"],
            "properties": {
                "keyframes": {
                    "type": "array",
                    "minItems": 2,
                    "maxItems": 16,
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["time", "location", "rotation"],
                        "properties": {
                            "time": {
                                "type": "number",
                                "minimum": 0.0,
                                "maximum": 1.0,
                                "description": "Normalized time from 0 to 1.",
                            },
                            "location": {
                                "type": "array",
                                "minItems": 3,
                                "maxItems": 3,
                                "items": {
                                    "type": "number",
                                    "minimum": -2.5,
                                    "maximum": 2.5,
                                },
                                "description": (
                                    "Root location offset in creature extents, not Blender units. "
                                    "This is creature-local [right, forward, up], not raw Blender axes. "
                                    "Example: [0, 0.5, 0] moves half a creature length forward."
                                ),
                            },
                            "rotation": {
                                "type": "array",
                                "minItems": 3,
                                "maxItems": 3,
                                "items": {
                                    "type": "number",
                                    "minimum": -1.35,
                                    "maximum": 1.35,
                                },
                                "description": (
                                    "Creature-space [pitch, roll, yaw] in radians: rotations "
                                    "about the creature's right, forward, and up axes."
                                ),
                            },
                        },
                    },
                }
            },
        },
        "bone_channels": {
            "type": "array",
            "minItems": 1,
            "maxItems": 48,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "target_type",
                    "target",
                    "influence",
                    "falloff",
                    "index_phase_offset",
                    "right_side_phase_offset",
                    "mirror_right_side",
                    "keyframes",
                ],
                "properties": {
                    "target_type": {
                        "type": "string",
                        "enum": ["group", "bone"],
                    },
                    "target": {
                        "type": "string",
                        "description": (
                            "A group name such as core/head/tail/wings/fins/limbs/tentacles/misc, "
                            "or an exact bone name when target_type is bone."
                        ),
                    },
                    "influence": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 2.0,
                    },
                    "falloff": {
                        "type": "string",
                        "enum": ["none", "toward_tip", "toward_root"],
                    },
                    "index_phase_offset": {
                        "type": "number",
                        "minimum": -1.0,
                        "maximum": 1.0,
                        "description": (
                            "Normalized time offset added per bone index for wave-like chains. "
                            "Use 0 for non-cyclic one-shot motions."
                        ),
                    },
                    "right_side_phase_offset": {
                        "type": "number",
                        "minimum": -1.0,
                        "maximum": 1.0,
                        "description": (
                            "Normalized time offset added to right-side bones. "
                            "Use about 0.5 for alternating gaits."
                        ),
                    },
                    "mirror_right_side": {
                        "type": "boolean",
                        "description": (
                            "Mirror roll/yaw signs on right-side paired bones. Pitch keeps its "
                            "sign so paired limbs flex in the same sagittal direction."
                        ),
                    },
                    "keyframes": {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": 16,
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["time", "rotation"],
                            "properties": {
                                "time": {
                                    "type": "number",
                                    "minimum": 0.0,
                                    "maximum": 1.0,
                                },
                                "rotation": {
                                    "type": "array",
                                    "minItems": 3,
                                    "maxItems": 3,
                                    "items": {
                                        "type": "number",
                                        "minimum": -1.35,
                                        "maximum": 1.35,
                                    },
                                    "description": (
                                        "Creature-space [pitch, roll, yaw] in radians. Pitch "
                                        "bends in the forward/up plane, roll twists around the "
                                        "forward axis, and yaw swings laterally about up."
                                    ),
                                },
                            },
                        },
                    },
                },
            },
        },
        "gait": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "enabled",
                "cycle_count",
                "stance_fraction",
                "stride_extent",
                "step_height_extent",
                "feet",
            ],
            "properties": {
                "enabled": {
                    "type": "boolean",
                    "description": (
                        "Enable deterministic IK foot trajectories for grounded locomotion."
                    ),
                },
                "cycle_count": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 8,
                },
                "stance_fraction": {
                    "type": "number",
                    "minimum": 0.3,
                    "maximum": 0.85,
                },
                "stride_extent": {
                    "type": "number",
                    "minimum": 0.01,
                    "maximum": 0.8,
                    "description": "Stride length as a fraction of creature length.",
                },
                "step_height_extent": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 0.3,
                    "description": "Swing-foot lift as a fraction of creature height.",
                },
                "feet": {
                    "type": "array",
                    "minItems": 0,
                    "maxItems": 24,
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": [
                            "target",
                            "phase",
                            "stride_scale",
                            "lift_scale",
                        ],
                        "properties": {
                            "target": {
                                "type": "string",
                                "description": (
                                    "Exact effector from rig.limb_chains[].effector."
                                ),
                            },
                            "phase": {
                                "type": "number",
                                "minimum": 0.0,
                                "maximum": 1.0,
                            },
                            "stride_scale": {
                                "type": "number",
                                "minimum": 0.25,
                                "maximum": 2.0,
                            },
                            "lift_scale": {
                                "type": "number",
                                "minimum": 0.25,
                                "maximum": 2.0,
                            },
                        },
                    },
                },
            },
        },
    },
}


@dataclass
class ApiConfig:
    endpoint: str
    model: str
    api_key: str
    timeout: int
    max_output_tokens: int
    temperature: float | None


def script_args(argv: list[str]) -> list[str]:
    if "--" in argv:
        return argv[argv.index("--") + 1 :]
    script_name = os.path.basename(__file__)
    for index, value in enumerate(argv):
        if os.path.basename(value) == script_name:
            return argv[index + 1 :]
    return argv[1:]


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Use OpenAI to generate a non-humanoid creature animation plan, "
            "apply it to an FBX armature in Blender, and export an animated FBX."
        )
    )
    parser.add_argument("fbx", help="Input .fbx file.")
    parser.add_argument(
        "-o",
        "--output",
        help="Output .fbx path. Defaults to '<input>_openai_animated.fbx'.",
    )
    parser.add_argument(
        "-d",
        "--description",
        help="Animation description. If omitted, the script prompts for it.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        help="Target animation duration in seconds. Defaults to model choice.",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Frames per second for the exported animation. Default: 30.",
    )
    parser.add_argument(
        "--root-motion",
        action="store_true",
        help="Allow forward/lateral root motion when the prompt calls for it.",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Force in-place animation by removing horizontal root motion.",
    )
    parser.add_argument(
        "--reverse-gait-cycle",
        action="store_true",
        help=(
            "Reverse bone-channel timing while keeping root travel direction unchanged. "
            "Use this for saved plans whose in-place walk/run/crawl reads backwards."
        ),
    )
    parser.add_argument(
        "--lock-root-height",
        dest="lock_root_height",
        action="store_true",
        default=True,
        help="Keep root/object height fixed. This is the default.",
    )
    parser.add_argument(
        "--allow-root-height",
        dest="lock_root_height",
        action="store_false",
        help="Allow vertical root/object translation for jumps, takeoffs, or flying.",
    )
    parser.add_argument(
        "--forward-axis",
        choices=("auto", "X", "Y", "Z", "-X", "-Y", "-Z"),
        default="auto",
        help=(
            "Creature forward axis. Default: auto, inferred from head/tail/front/back bones. "
            "Use -Y for rigs that face Blender -Y."
        ),
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("OPENAI_MODEL", DEFAULT_MODEL),
        help=f"OpenAI model. Default: OPENAI_MODEL or {DEFAULT_MODEL}.",
    )
    parser.add_argument(
        "--api-key-env",
        default="OPENAI_API_KEY",
        help="Environment variable containing the OpenAI API key. Default: OPENAI_API_KEY.",
    )
    parser.add_argument(
        "--endpoint",
        default=DEFAULT_ENDPOINT,
        help=f"Responses API endpoint. Default: {DEFAULT_ENDPOINT}",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT,
        help=f"API timeout in seconds. Default: {DEFAULT_TIMEOUT}.",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=DEFAULT_MAX_OUTPUT_TOKENS,
        help=f"Maximum output tokens for the JSON plan. Default: {DEFAULT_MAX_OUTPUT_TOKENS}.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help=(
            "Optional sampling temperature for models that support it. "
            "By default this is omitted because current reasoning models reject it."
        ),
    )
    parser.add_argument(
        "--save-plan",
        help="Write the OpenAI JSON animation plan to this file.",
    )
    parser.add_argument(
        "--plan-input",
        help="Skip the API call and apply a previously saved JSON plan.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting the output file.",
    )
    return parser.parse_args(argv)


def require_blender() -> None:
    if bpy is None:
        raise SystemExit(
            "Run this script with Blender, for example:\n"
            "  blender --background --python openai_creature_fbx_animator.py -- creature.fbx"
        )


def default_output_path(input_path: Path) -> Path:
    return input_path.with_name(f"{input_path.stem}_openai_animated{input_path.suffix}")


def validate_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    input_path = Path(args.fbx).expanduser().resolve()
    if not input_path.exists():
        raise SystemExit(f"Input FBX does not exist: {input_path}")
    if input_path.suffix.lower() != ".fbx":
        raise SystemExit(f"Input file must be an .fbx file: {input_path}")

    output_path = (
        Path(args.output).expanduser().resolve()
        if args.output
        else default_output_path(input_path)
    )
    if output_path.suffix.lower() != ".fbx":
        raise SystemExit(f"Output file must be an .fbx file: {output_path}")
    if output_path.exists() and not args.overwrite:
        raise SystemExit(
            f"Output file already exists: {output_path}\n"
            "Use --overwrite or choose a different --output."
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return input_path, output_path


def prompt_description(args: argparse.Namespace) -> str:
    if args.description:
        return args.description.strip()
    if args.plan_input:
        return "Apply saved OpenAI animation plan."
    if not sys.stdin.isatty():
        raise SystemExit(
            "No animation description was provided and stdin is not interactive. "
            "Use --description \"...\"."
        )
    description = input("Enter animation description: ").strip()
    if not description:
        raise SystemExit("Animation description cannot be empty.")
    return description


def api_config(args: argparse.Namespace) -> ApiConfig:
    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key and not args.plan_input:
        raise SystemExit(
            f"{args.api_key_env} is not set. Export your OpenAI API key first, "
            "or use --plan-input to apply a saved plan."
        )
    if args.timeout <= 0:
        raise SystemExit("--timeout must be greater than zero.")
    if args.max_output_tokens <= 0:
        raise SystemExit("--max-output-tokens must be greater than zero.")
    if args.temperature is not None and not 0 <= args.temperature <= 2:
        raise SystemExit("--temperature must be between 0 and 2.")
    return ApiConfig(
        endpoint=args.endpoint,
        model=args.model,
        api_key=api_key,
        timeout=args.timeout,
        max_output_tokens=args.max_output_tokens,
        temperature=args.temperature,
    )


def group_map(groups: rigtools.RigGroups) -> dict[str, list[str]]:
    return {
        "core": groups.core,
        "head": groups.head,
        "tail": groups.tail,
        "wings": groups.wings,
        "fins": groups.fins,
        "limbs": groups.limbs,
        "tentacles": groups.tentacles,
        "misc": groups.misc,
    }


def bone_group_name(name: str, groups: rigtools.RigGroups) -> str:
    for group_name, bones in group_map(groups).items():
        if name in bones:
            return group_name
    if groups.root == name:
        return "root"
    return "unknown"


def rounded_vector_values(vector: Vector) -> list[float]:
    return [round(float(vector.x), 4), round(float(vector.y), 4), round(float(vector.z), 4)]


def armature_summary(
    armature,
    groups: rigtools.RigGroups,
    args: argparse.Namespace,
    imported_objects: list,
) -> dict[str, Any]:
    forward_axis = active_forward_axis(args)
    dimensions = rigtools.scene_axis_dimensions(imported_objects, args)
    root_bone = armature.pose.bones.get(groups.root) if groups.root else None
    origin_world = (
        armature.matrix_world @ root_bone.head
        if root_bone is not None
        else armature.matrix_world.translation
    )
    chain_contexts: dict[str, tuple[str, int, int]] = {}
    for names in group_map(groups).values():
        chain_contexts.update(group_chain_context(names, armature))

    def normalized_creature_position(position: Vector) -> list[float]:
        local = world_vector_to_creature(position - origin_world, args)
        return [
            round(float(local[index] / dimensions[index]), 4)
            for index in range(3)
        ]

    bones = []
    for pose_bone in armature.pose.bones:
        head_world = armature.matrix_world @ pose_bone.head
        tail_world = armature.matrix_world @ pose_bone.tail
        direction = world_vector_to_creature(tail_world - head_world, args)
        if direction.length > 0.000001:
            direction.normalize()
        chain = chain_contexts.get(pose_bone.name)
        bones.append(
            {
                "name": pose_bone.name,
                "parent": pose_bone.parent.name if pose_bone.parent else None,
                "children": [child.name for child in pose_bone.children],
                "length": round(float(pose_bone.length), 4),
                "group": bone_group_name(pose_bone.name, groups),
                "side": geometric_bone_side(armature, pose_bone.name, groups, args),
                "chain_root": chain[0] if chain else None,
                "chain_index": chain[1] if chain else None,
                "chain_count": chain[2] if chain else None,
                "is_chain_tip": bool(chain and chain[1] == chain[2] - 1),
                "is_terminal_helper": is_terminal_helper_bone(pose_bone),
                "use_deform": bool(pose_bone.bone.use_deform),
                "head_creature": normalized_creature_position(head_world),
                "tail_creature": normalized_creature_position(tail_world),
                "direction_creature": rounded_vector_values(direction),
            }
        )

    limb_chains_summary = []
    for index, chain in enumerate(group_bone_chains(groups.limbs, armature), start=1):
        if len(chain) < 2:
            continue
        root = armature.pose.bones[chain[0]]
        effector = armature.pose.bones[chain[-1]]
        root_world = armature.matrix_world @ root.head
        effector_world = armature.matrix_world @ effector.tail
        length_world = sum(
            (armature.matrix_world @ armature.pose.bones[name].tail
             - armature.matrix_world @ armature.pose.bones[name].head).length
            for name in chain
        )
        limb_chains_summary.append(
            {
                "id": f"limb_{index}",
                "bones": chain,
                "effector": chain[-1],
                "side": geometric_bone_side(armature, chain[0], groups, args),
                "root_creature": normalized_creature_position(root_world),
                "contact_creature": normalized_creature_position(effector_world),
                "chain_length_world": round(float(length_world), 6),
            }
        )

    return {
        "armature_name": armature.name,
        "bone_count": len(armature.pose.bones),
        "root_bone": groups.root,
        "resolved_forward_axis": forward_axis,
        "creature_dimensions_world": rounded_vector_values(dimensions),
        "groups": group_map(groups),
        "limb_end_bone_candidates": limb_end_bones(armature, groups),
        "limb_chains": limb_chains_summary,
        "bones": bones[:160],
        "truncated_bones": max(0, len(bones) - 160),
    }


def object_summary(objects: list) -> dict[str, Any]:
    return {
        "objects": [
            {
                "name": obj.name,
                "type": obj.type,
                "parent": obj.parent.name if obj.parent else None,
            }
            for obj in objects[:80]
        ],
        "truncated_objects": max(0, len(objects) - 80),
    }


def infer_root_motion(description: str, args: argparse.Namespace) -> bool:
    resolved = getattr(args, "resolved_root_motion", None)
    if resolved is not None:
        return bool(resolved)
    if args.in_place:
        return False
    if args.root_motion:
        return True
    words = rigtools.normalized_words(description)
    return rigtools.has_any(
        words,
        (
            "advance",
            "advancing",
            "charge",
            "charging",
            "forward",
            "leap",
            "leaping",
            "lunge",
            "lunging",
            "pounce",
            "pouncing",
            "takeoff",
        ),
    )


def plan_has_horizontal_root_motion(plan: Any) -> bool:
    if not isinstance(plan, dict):
        return False
    root = plan.get("root")
    if not isinstance(root, dict):
        return False
    keyframes = root.get("keyframes")
    if not isinstance(keyframes, list):
        return False
    for keyframe in keyframes:
        if not isinstance(keyframe, dict):
            continue
        location = keyframe.get("location")
        if not isinstance(location, (list, tuple)) or len(location) < 2:
            continue
        if abs(finite_float(location[0])) > 0.000001:
            return True
        if abs(finite_float(location[1])) > 0.000001:
            return True
    return False


def build_api_input(
    description: str,
    args: argparse.Namespace,
    imported_objects: list,
    armature,
    groups: rigtools.RigGroups | None,
) -> dict[str, Any]:
    forward_axis = getattr(args, "resolved_forward_axis", None) or resolve_forward_axis(
        args,
        armature,
        groups,
    )
    context: dict[str, Any] = {
        "task": "Generate a usable non-humanoid creature animation plan for Blender.",
        "animation_description": description,
        "target_duration_seconds": args.duration,
        "fps": args.fps,
        "root_motion_allowed": infer_root_motion(description, args),
        "force_in_place": args.in_place,
        "lock_root_height": args.lock_root_height,
        "root_height_allowed": not args.lock_root_height,
        "requested_forward_axis": args.forward_axis,
        "resolved_forward_axis": forward_axis,
        "coordinate_contract": {
            "bone_rotation": (
                "Every rotation is creature-space [pitch, roll, yaw] in radians. Pitch rotates "
                "about creature-right and bends in the forward/up plane; roll rotates about "
                "creature-forward; yaw rotates about creature-up. The script converts this "
                "semantic rotation through each bone's rest basis and applies a quaternion."
            ),
            "root_location": (
                "Expressed as creature-local [right, forward, up] and scaled separately by "
                "creature width, length, and height. [0, 1, 0] means one creature length "
                f"forward along Blender {forward_axis}, not raw Blender +Y unless that is the "
                "resolved axis. "
                "The up component must be 0 unless root_height_allowed is true."
            ),
            "time": "Normalized 0..1. Include keys at 0 and 1.",
        },
        "available_group_targets": [
            "core",
            "head",
            "tail",
            "wings",
            "fins",
            "limbs",
            "tentacles",
            "misc",
        ],
        "guidance": [
            "Do not assume a humanoid skeleton.",
            (
                "Use group channels for core/head/tail/wing/fin overlap. For a grounded gait, "
                "use exact bone channels for every meaningful joint in each participating limb; "
                "do not drive the entire limbs or misc group with one curve."
            ),
            "Use tail/tentacle/fish/wing waves when those groups exist.",
            (
                "Build locomotion from readable contact, down, passing, and lift poses. Keep a "
                "foot low through stance and lift it clearly through recovery by coordinating "
                "the full chain, not by rotating every joint in the same direction."
            ),
            (
                "For a grounded walk/run/crawl with usable rig.limb_chains, enable gait and add "
                "one gait.feet entry per participating effector. Choose phases that express the "
                "requested gait (four-beat walk, diagonal trot, paired bound, etc.). The script "
                "will generate planted stance paths, lifted swing arcs, and IK."
            ),
            (
                "When gait is enabled, do not add limb-group or exact limb-bone rotation "
                "channels; IK owns those chains. Still animate core, head, tail, and secondary "
                "parts for weight and overlap. Disable gait with an empty feet list for flying, "
                "swimming, idle, attacks without steps, or rigs without usable limb chains."
            ),
            (
                "Use conservative gait values: stride_extent around 0.08-0.25, "
                "step_height_extent around 0.02-0.10, and stance_fraction around 0.55-0.75."
            ),
            (
                "For walk/run/crawl cycles, make planted feet push backward relative to "
                "resolved_forward_axis and recovery/swing feet move forward. Do not generate "
                "a reverse gait unless the description explicitly asks for backward movement."
            ),
            "Keep rotations plausible. Most bone rotations should be under 0.7 radians.",
            (
                "For looped motion, the first and last rotation of every channel must match "
                "exactly. Use enough intermediate keys to preserve contacts without jitter."
            ),
            "If a group has no bones, do not target it.",
            "Never target a bone marked is_terminal_helper.",
            (
                "mirror_right_side operates in creature space: pitch is preserved while roll "
                "and yaw change sign. Prefer explicit paired-bone channels for locomotion."
            ),
            "If force_in_place is true, root horizontal location keys must stay at 0.",
            "Root vertical translation is locked by default for grounded creatures.",
            "If lock_root_height is true, every root location key must have Z exactly 0.",
        ],
        "scene": object_summary(imported_objects),
    }
    if armature and groups:
        context["rig"] = armature_summary(armature, groups, args, imported_objects)
    else:
        context["rig"] = None
        context["guidance"].append(
            "No armature was found; return root object motion only and one misc channel."
        )
    return context


def system_instructions() -> str:
    return (
        "You are a senior technical animator producing procedural animation data "
        "for non-humanoid creature rigs in Blender. Return only the requested JSON. "
        "The JSON must be directly usable as animation keyframes. Use the provided "
        "bone groups and exact bone names; never invent unavailable bones. The result "
        "should have strong silhouette changes, weight, contacts, anticipation, follow-through, "
        "overlap, and plausible creature anatomy. Rotations are semantic creature-space "
        "[pitch, roll, yaw], never bone-local Euler axes. Treat locomotion as coordinated "
        "kinematic chains with explicit stance and recovery poses. Do not create humanoid "
        "walk cycles unless the rig clearly supports that."
    )


def create_openai_plan(config: ApiConfig, api_input: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "model": config.model,
        "instructions": system_instructions(),
        "input": json.dumps(api_input, indent=2),
        "text": {
            "format": {
                "type": "json_schema",
                "name": "creature_animation_plan",
                "strict": True,
                "schema": PLAN_SCHEMA,
            },
            "verbosity": "low",
        },
        "max_output_tokens": config.max_output_tokens,
        "store": False,
    }
    if config.temperature is not None:
        payload["temperature"] = config.temperature

    request = urllib.request.Request(
        config.endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {config.api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=config.timeout) as response:
            response_data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise SystemExit(f"OpenAI API request failed ({exc.code}): {body}") from exc
    except (TimeoutError, socket.timeout) as exc:
        raise SystemExit(
            "OpenAI API request timed out after "
            f"{config.timeout} seconds. Re-run with a larger value, for example "
            "--timeout 600, or reduce --max-output-tokens if the plan can be smaller."
        ) from exc
    except urllib.error.URLError as exc:
        raise SystemExit(f"OpenAI API request failed: {exc}") from exc

    if response_data.get("status") == "failed":
        raise SystemExit(f"OpenAI response failed: {response_data.get('error')}")
    if response_data.get("status") == "incomplete":
        details = response_data.get("incomplete_details") or {}
        reason = details.get("reason") if isinstance(details, dict) else None
        if reason == "max_output_tokens":
            raise SystemExit(
                "OpenAI response was cut off by max_output_tokens. "
                f"This run allowed {config.max_output_tokens} output tokens. "
                "Re-run with a larger value, for example --max-output-tokens 40000, "
                "or use a shorter animation description/duration."
            )
        raise SystemExit(
            f"OpenAI response was incomplete: {response_data.get('incomplete_details')}"
        )

    text = extract_response_text(response_data)
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"OpenAI returned non-JSON output: {text[:1000]}") from exc


def extract_response_text(response_data: dict[str, Any]) -> str:
    if isinstance(response_data.get("output_text"), str):
        return response_data["output_text"]

    parts: list[str] = []
    for item in response_data.get("output", []):
        if item.get("type") != "message":
            continue
        for content in item.get("content", []):
            if content.get("type") == "output_text" and isinstance(content.get("text"), str):
                parts.append(content["text"])

    text = "\n".join(parts).strip()
    if not text:
        raise SystemExit(f"Could not find text output in OpenAI response: {response_data}")
    return strip_json_fence(text)


def strip_json_fence(text: str) -> str:
    text = text.strip()
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    return match.group(1).strip() if match else text


def load_plan(path: str) -> dict[str, Any]:
    with Path(path).expanduser().open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_plan(path: str, plan: dict[str, Any]) -> None:
    output_path = Path(path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(plan, handle, indent=2)
        handle.write("\n")


def apply_root_motion_policy_to_raw_plan(
    plan: dict[str, Any],
    description: str,
    args: argparse.Namespace,
) -> None:
    if not isinstance(plan, dict):
        return

    root = plan.get("root")
    if not isinstance(root, dict):
        return

    keyframes = root.get("keyframes")
    if not isinstance(keyframes, list):
        return

    lock_horizontal = args.in_place or not infer_root_motion(description, args)
    for keyframe in keyframes:
        if not isinstance(keyframe, dict):
            continue
        location = keyframe.get("location")
        if not isinstance(location, list) or len(location) < 3:
            continue
        if lock_horizontal:
            location[0] = 0.0
            location[1] = 0.0
        if args.lock_root_height:
            location[2] = 0.0


def reverse_bone_channel_timing(plan: dict[str, Any]) -> None:
    if not isinstance(plan, dict):
        return

    channels = plan.get("bone_channels")
    if not isinstance(channels, list):
        return

    for channel in channels:
        if not isinstance(channel, dict):
            continue
        keyframes = channel.get("keyframes")
        if not isinstance(keyframes, list):
            continue
        for keyframe in keyframes:
            if not isinstance(keyframe, dict):
                continue
            keyframe["time"] = clamp(1.0 - float(keyframe.get("time", 0.0)), 0.0, 1.0)
        keyframes.sort(
            key=lambda keyframe: (
                float(keyframe.get("time", 0.0))
                if isinstance(keyframe, dict)
                else 0.0
            )
        )
        channel["index_phase_offset"] = -float(
            channel.get("index_phase_offset", 0.0)
        )
        channel["right_side_phase_offset"] = -float(
            channel.get("right_side_phase_offset", 0.0)
        )


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def finite_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def vector3(values: Any, limit: float) -> Vector:
    if not isinstance(values, list | tuple) or len(values) != 3:
        return Vector((0.0, 0.0, 0.0))
    return Vector(
        (
            clamp(finite_float(values[0]), -limit, limit),
            clamp(finite_float(values[1]), -limit, limit),
            clamp(finite_float(values[2]), -limit, limit),
        )
    )


def normalize_keyframes(
    keyframes: Any,
    field: str,
    limit: float,
    include_location: bool = False,
) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    if not isinstance(keyframes, list):
        return cleaned
    for key in keyframes:
        if not isinstance(key, dict):
            continue
        time = clamp(finite_float(key.get("time", 0.0)), 0.0, 1.0)
        item: dict[str, Any] = {"time": time}
        if include_location:
            item["location"] = vector3(key.get("location"), MAX_ROOT_EXTENTS)
        item[field] = vector3(key.get(field), limit)
        cleaned.append(item)

    deduplicated: dict[float, dict[str, Any]] = {}
    for item in cleaned:
        deduplicated[round(item["time"], 8)] = item
    cleaned = sorted(deduplicated.values(), key=lambda item: item["time"])
    if not cleaned:
        cleaned = [{"time": 0.0, field: Vector((0, 0, 0))}]
        if include_location:
            cleaned[0]["location"] = Vector((0, 0, 0))

    if cleaned[0]["time"] > 0.001:
        first = dict(cleaned[0])
        first["time"] = 0.0
        cleaned.insert(0, first)
    if cleaned[-1]["time"] < 0.999:
        last = dict(cleaned[-1])
        last["time"] = 1.0
        cleaned.append(last)
    return cleaned


def close_loop_rotations(keyframes: list[dict[str, Any]]) -> None:
    if len(keyframes) < 2:
        return
    keyframes[-1]["rotation"] = keyframes[0]["rotation"].copy()


def normalize_gait(gait: Any) -> dict[str, Any]:
    if not isinstance(gait, dict):
        gait = {}

    feet_by_target: dict[str, dict[str, Any]] = {}
    feet = gait.get("feet", [])
    if isinstance(feet, list):
        for foot in feet:
            if not isinstance(foot, dict):
                continue
            target = str(foot.get("target", "")).strip()
            if not target:
                continue
            feet_by_target[target] = {
                "target": target,
                "phase": clamp(finite_float(foot.get("phase", 0.0)), 0.0, 1.0)
                % 1.0,
                "stride_scale": clamp(
                    finite_float(foot.get("stride_scale", 1.0), 1.0), 0.25, 2.0
                ),
                "lift_scale": clamp(
                    finite_float(foot.get("lift_scale", 1.0), 1.0), 0.25, 2.0
                ),
            }

    normalized_feet = list(feet_by_target.values())
    return {
        "enabled": bool(gait.get("enabled", False)) and bool(normalized_feet),
        "cycle_count": int(
            clamp(finite_float(gait.get("cycle_count", 1), 1.0), 1.0, 8.0)
        ),
        "stance_fraction": clamp(
            finite_float(gait.get("stance_fraction", 0.6), 0.6), 0.3, 0.85
        ),
        "stride_extent": clamp(
            finite_float(gait.get("stride_extent", 0.15), 0.15), 0.01, 0.8
        ),
        "step_height_extent": clamp(
            finite_float(gait.get("step_height_extent", 0.05), 0.05), 0.0, 0.3
        ),
        "feet": normalized_feet,
    }


def validate_plan(plan: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    if not isinstance(plan, dict):
        raise SystemExit("Animation plan must be a JSON object.")

    rotation_space = str(plan.get("rotation_space", LEGACY_ROTATION_SPACE))
    if rotation_space not in {CREATURE_ROTATION_SPACE, LEGACY_ROTATION_SPACE}:
        raise SystemExit(
            "Animation plan rotation_space must be 'creature' or 'bone_local'."
        )
    plan_version = int(finite_float(plan.get("plan_version", 1), 1.0))

    duration = (
        finite_float(args.duration)
        if args.duration is not None
        else finite_float(plan.get("duration_seconds", 2.0), 2.0)
    )
    fps = args.fps if args.fps else int(finite_float(plan.get("fps", 30), 30.0))
    if duration <= 0:
        raise SystemExit("Animation duration must be greater than zero.")
    if fps <= 0:
        raise SystemExit("Animation fps must be greater than zero.")

    root = plan.get("root", {})
    if not isinstance(root, dict):
        root = {}
    root_keyframes = normalize_keyframes(
        root.get("keyframes"),
        "rotation",
        MAX_ROTATION_RADIANS,
        include_location=True,
    )

    channels = []
    for channel in plan.get("bone_channels", []):
        if not isinstance(channel, dict):
            continue
        target_type = channel.get("target_type")
        target = str(channel.get("target", "")).strip()
        if target_type not in {"group", "bone"} or not target:
            continue
        keyframes = normalize_keyframes(
            channel.get("keyframes"),
            "rotation",
            MAX_ROTATION_RADIANS,
        )
        channels.append(
            {
                "target_type": target_type,
                "target": target,
                "influence": clamp(
                    finite_float(channel.get("influence", 1.0), 1.0), 0.0, 2.0
                ),
                "falloff": channel.get("falloff")
                if channel.get("falloff") in {"none", "toward_tip", "toward_root"}
                else "none",
                "index_phase_offset": clamp(
                    finite_float(channel.get("index_phase_offset", 0.0)),
                    -1.0,
                    1.0,
                ),
                "right_side_phase_offset": clamp(
                    finite_float(channel.get("right_side_phase_offset", 0.0)),
                    -1.0,
                    1.0,
                ),
                "mirror_right_side": bool(channel.get("mirror_right_side", False)),
                "keyframes": keyframes,
            }
        )

    if not channels:
        channels = [
            {
                "target_type": "group",
                "target": "core",
                "influence": 1.0,
                "falloff": "none",
                "index_phase_offset": 0.0,
                "right_side_phase_offset": 0.0,
                "mirror_right_side": False,
                "keyframes": [
                    {"time": 0.0, "rotation": Vector((0.0, 0.0, 0.0))},
                    {"time": 0.5, "rotation": Vector((0.08, 0.0, 0.0))},
                    {"time": 1.0, "rotation": Vector((0.0, 0.0, 0.0))},
                ],
            }
        ]

    loop = bool(plan.get("loop", False))
    if loop:
        close_loop_rotations(root_keyframes)
        for channel in channels:
            close_loop_rotations(channel["keyframes"])

    return {
        "plan_version": plan_version,
        "rotation_space": rotation_space,
        "summary": str(plan.get("summary", "")).strip(),
        "style": str(plan.get("style", "expressive")),
        "duration_seconds": duration,
        "fps": fps,
        "loop": loop,
        "root": {"keyframes": root_keyframes},
        "bone_channels": channels,
        "gait": normalize_gait(plan.get("gait")),
    }


def animation_frame_end(duration: float, fps: int) -> int:
    return rigtools.DEFAULT_FRAME_START + max(2, int(round(duration * fps)))


def set_timeline(duration: float, fps: int) -> int:
    frame_end = animation_frame_end(duration, fps)
    scene = bpy.context.scene
    scene.frame_start = rigtools.DEFAULT_FRAME_START
    scene.frame_end = frame_end
    scene.render.fps = fps
    scene.frame_set(rigtools.DEFAULT_FRAME_START)
    return frame_end


def sample_frames(duration: float, fps: int) -> list[int]:
    frame_end = animation_frame_end(duration, fps)
    return list(range(rigtools.DEFAULT_FRAME_START, frame_end + 1))


def interpolate_keyframes(keyframes: list[dict[str, Any]], t: float, field: str) -> Vector:
    if not keyframes:
        return Vector((0.0, 0.0, 0.0))
    if t <= keyframes[0]["time"]:
        return keyframes[0][field].copy()
    if t >= keyframes[-1]["time"]:
        return keyframes[-1][field].copy()

    for left, right in zip(keyframes, keyframes[1:]):
        if left["time"] <= t <= right["time"]:
            span = max(0.0001, right["time"] - left["time"])
            amount = rigtools.smoothstep((t - left["time"]) / span)
            return left[field].lerp(right[field], amount)

    return keyframes[-1][field].copy()


def side_name(name: str) -> str:
    value = name.lower()
    if re.search(r"(^|[._\- ])(r|right)([._\- ]|$)", value) or "right" in value:
        return "right"
    if re.search(r"(^|[._\- ])(l|left)([._\- ]|$)", value) or "left" in value:
        return "left"
    return "center"


def is_right_side(name: str) -> bool:
    return side_name(name) == "right"


def target_bones(channel: dict[str, Any], armature, groups: rigtools.RigGroups) -> list[str]:
    if channel["target_type"] == "bone":
        return [channel["target"]] if armature.pose.bones.get(channel["target"]) else []

    groups_by_name = group_map(groups)
    names = groups_by_name.get(channel["target"], [])
    return [name for name in names if armature.pose.bones.get(name)]


def target_contexts(
    channel: dict[str, Any],
    armature,
    groups: rigtools.RigGroups,
    args: argparse.Namespace,
) -> list[BoneTarget]:
    names = target_bones(channel, armature, groups)
    if channel["target_type"] == "bone":
        return [
            BoneTarget(
                name=name,
                chain_root=name,
                chain_index=0,
                chain_count=1,
                side=geometric_bone_side(armature, name, groups, args),
            )
            for name in names
        ]

    contexts = group_chain_context(names, armature)
    targets = []
    for name in names:
        chain_root, index, count = contexts.get(name, (name, 0, 1))
        targets.append(
            BoneTarget(
                name=name,
                chain_root=chain_root,
                chain_index=index,
                chain_count=count,
                side=geometric_bone_side(armature, name, groups, args),
            )
        )
    return targets


def falloff_multiplier(falloff: str, index: int, count: int) -> float:
    if count <= 1 or falloff == "none":
        return 1.0
    amount = index / float(count - 1)
    if falloff == "toward_tip":
        return 0.35 + 0.65 * amount
    if falloff == "toward_root":
        return 1.0 - 0.65 * amount
    return 1.0


def phased_time(
    t: float,
    channel: dict[str, Any],
    side: str,
    index: int,
    loop: bool,
) -> float:
    shifted = t + channel["index_phase_offset"] * index
    if side == "right":
        shifted += channel["right_side_phase_offset"]
    if loop:
        return shifted % 1.0
    return clamp(shifted, 0.0, 1.0)


def channel_rotation_for_bone(
    channel: dict[str, Any],
    target: BoneTarget,
    index: int,
    count: int,
    t: float,
    loop: bool,
    rotation_space: str,
) -> Vector:
    local_t = phased_time(t, channel, target.side, index, loop)
    rotation = interpolate_keyframes(channel["keyframes"], local_t, "rotation")
    rotation *= channel["influence"] * falloff_multiplier(channel["falloff"], index, count)
    if channel["mirror_right_side"] and target.side == "right":
        if rotation_space == CREATURE_ROTATION_SPACE:
            rotation.y *= -1.0
            rotation.z *= -1.0
        else:
            rotation.x *= -1.0
            rotation.z *= -1.0
    return rotation


def creature_world_rotation_quaternion(
    rotation: Vector,
    args: argparse.Namespace,
) -> Quaternion:
    right, forward, up = creature_world_axes(args)
    return (
        Quaternion(up, rotation.z)
        @ Quaternion(forward, rotation.y)
        @ Quaternion(right, rotation.x)
    )


def creature_bone_rotation_quaternion(
    rotation: Vector,
    armature,
    pose_bone,
    args: argparse.Namespace,
    armature_world_rotation: Quaternion | None = None,
) -> Quaternion:
    right_world, forward_world, up_world = creature_world_axes(args)
    world_to_armature = (
        armature_world_rotation or armature.matrix_world.to_quaternion()
    ).inverted()
    bone_to_armature = pose_bone.bone.matrix_local.to_quaternion()
    armature_to_bone = bone_to_armature.inverted()
    right = armature_to_bone @ (world_to_armature @ right_world)
    forward = armature_to_bone @ (world_to_armature @ forward_world)
    up = armature_to_bone @ (world_to_armature @ up_world)
    return (
        Quaternion(up.normalized(), rotation.z)
        @ Quaternion(forward.normalized(), rotation.y)
        @ Quaternion(right.normalized(), rotation.x)
    )


def scaled_root_world_location(
    location: Vector,
    imported_objects: list,
    args: argparse.Namespace,
    rotation_space: str,
) -> Vector:
    if rotation_space == CREATURE_ROTATION_SPACE:
        dimensions = rigtools.scene_axis_dimensions(imported_objects, args)
        scaled = Vector(
            (
                location.x * dimensions.x,
                location.y * dimensions.y,
                location.z * dimensions.z,
            )
        )
        return root_location_to_world(scaled, args)
    return root_location_to_world(location, args) * rigtools.scene_extent(imported_objects)


def world_offset_to_object_parent(obj, offset: Vector) -> Vector:
    if obj.parent is None:
        return offset
    return obj.parent.matrix_world.to_3x3().inverted() @ offset


def object_rotation_with_world_delta(
    obj,
    base_rotation: Quaternion,
    world_delta: Quaternion,
) -> Quaternion:
    if obj.parent is None:
        return world_delta @ base_rotation
    parent_rotation = obj.parent.matrix_world.to_quaternion()
    local_delta = parent_rotation.inverted() @ world_delta @ parent_rotation
    return local_delta @ base_rotation


def sanitized_action_name(description: str, style: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", description).strip("_")[:40]
    return f"OpenAI_{style}_{slug or 'creature_motion'}"


def gait_chain_states(
    armature,
    groups: rigtools.RigGroups,
    plan: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[str]]:
    if not plan["gait"]["enabled"]:
        return [], []

    chains_by_effector = {
        chain[-1]: chain
        for chain in group_bone_chains(groups.limbs, armature)
        if len(chain) >= 2
    }
    states = []
    ignored = []
    for foot in plan["gait"]["feet"]:
        chain = chains_by_effector.get(foot["target"])
        if chain is None:
            ignored.append(foot["target"])
            continue
        solve_chain = chain
        effector = armature.pose.bones[solve_chain[-1]]
        root = armature.pose.bones[solve_chain[0]]
        segment_lengths = [
            (
                armature.matrix_world @ armature.pose.bones[name].tail
                - armature.matrix_world @ armature.pose.bones[name].head
            ).length
            for name in solve_chain
        ]
        states.append(
            {
                "foot": foot,
                "chain": chain,
                "solve_chain": solve_chain,
                "effector": effector,
                "root": root,
                "side": geometric_bone_side(armature, chain[0], groups, args),
                "rest_effector": (armature.matrix_world @ effector.tail).copy(),
                "rest_effector_rotation": (
                    armature.matrix_world @ effector.matrix
                ).to_quaternion(),
                "rest_armature_rotation": armature.matrix_world.to_quaternion().copy(),
                "rest_points": [
                    (armature.matrix_world @ armature.pose.bones[name].head).copy()
                    for name in solve_chain
                ]
                + [(armature.matrix_world @ effector.tail).copy()],
                "chain_length": sum(segment_lengths),
            }
        )
    return states, ignored


def gait_owned_bones(states: list[dict[str, Any]]) -> set[str]:
    return {name for state in states for name in state["chain"]}


def interpolate_vector_samples(samples: list[Vector], t: float) -> Vector:
    if len(samples) == 1:
        return samples[0].copy()
    if t <= 0.0:
        return samples[0] + ((samples[-1] - samples[0]) * t)
    if t >= 1.0:
        return samples[-1] + ((samples[-1] - samples[0]) * (t - 1.0))
    position = t * (len(samples) - 1)
    left = int(math.floor(position))
    amount = position - left
    return samples[left].lerp(samples[min(left + 1, len(samples) - 1)], amount)


def gait_target_position(
    state: dict[str, Any],
    gait: dict[str, Any],
    t: float,
    root_samples: list[Vector],
    chain_root_position: Vector,
    dimensions: Vector,
    args: argparse.Namespace,
    root_motion: bool,
) -> Vector:
    right, forward, up = creature_world_axes(args)
    del right
    foot = state["foot"]
    cycles = gait["cycle_count"]
    stance = gait["stance_fraction"]
    unwrapped = (t * cycles) + foot["phase"]
    step_index = math.floor(unwrapped)
    phase = unwrapped - step_index
    lift = min(
        gait["step_height_extent"] * dimensions.z * foot["lift_scale"],
        state["chain_length"] * 0.35,
    )

    if root_motion:
        root_start = root_samples[0]

        def planted_position(index: int) -> Vector:
            contact_t = (index - foot["phase"]) / float(cycles)
            root_delta = interpolate_vector_samples(root_samples, contact_t) - root_start
            root_delta -= up * root_delta.dot(up)
            return state["rest_effector"] + root_delta

        start = planted_position(step_index)
        if phase < stance:
            target = start
        else:
            swing_t = (phase - stance) / max(0.000001, 1.0 - stance)
            target = start.lerp(planted_position(step_index + 1), smoothstep(swing_t))
            target += up * (math.sin(math.pi * swing_t) * lift)
    else:
        stride = min(
            gait["stride_extent"] * dimensions.y * foot["stride_scale"],
            state["chain_length"] * 0.6,
        )
        if phase < stance:
            stance_t = phase / max(0.000001, stance)
            forward_offset = (0.5 - stance_t) * stride
            vertical_offset = 0.0
        else:
            swing_t = (phase - stance) / max(0.000001, 1.0 - stance)
            forward_offset = (-0.5 + smoothstep(swing_t)) * stride
            vertical_offset = math.sin(math.pi * swing_t) * lift
        target = (
            state["rest_effector"]
            + (forward * forward_offset)
            + (up * vertical_offset)
        )

    reach = max(0.000001, state["chain_length"] * 0.98)
    root_to_target = target - chain_root_position
    if root_to_target.length > reach:
        target = chain_root_position + (root_to_target.normalized() * reach)
    return target


def gait_pole_offset(
    state: dict[str, Any],
    args: argparse.Namespace,
) -> Vector:
    points = state["rest_points"]
    root = points[0]
    end = points[-1]
    axis = end - root
    if axis.length > 0.000001:
        axis_normalized = axis.normalized()
        candidates = []
        for point in points[1:-1]:
            projection = root + (axis_normalized * (point - root).dot(axis_normalized))
            candidates.append(point - projection)
        bend = max(
            candidates,
            key=lambda value: value.length,
            default=Vector((0.0, 0.0, 0.0)),
        )
    else:
        bend = Vector((0.0, 0.0, 0.0))

    right, forward, _up = creature_world_axes(args)
    bend -= right * bend.dot(right)
    if bend.length <= max(0.000000001, state["chain_length"] * 0.01):
        bend = forward
    return bend.normalized() * max(0.000001, state["chain_length"])


def choose_gait_pole_angle(
    armature,
    state: dict[str, Any],
    constraint,
    reference_rotations: dict[str, Quaternion],
) -> float:
    best_angle = 0.0
    best_score = float("inf")
    for index in range(32):
        angle = -math.pi + ((2.0 * math.pi * index) / 32.0)
        constraint.pole_angle = angle
        bpy.context.view_layer.update()
        score = 0.0
        for name in state["solve_chain"]:
            current = armature.pose.bones[name].matrix.to_quaternion()
            score += reference_rotations[name].rotation_difference(current).angle
        if score < best_score:
            best_score = score
            best_angle = angle
    constraint.pole_angle = best_angle
    bpy.context.view_layer.update()
    return best_angle


def close_baked_pose_loop(armature, frame_start: int, frame_end: int) -> None:
    scene = bpy.context.scene
    scene.frame_set(frame_start)
    first_basis = {
        pose_bone.name: pose_bone.matrix_basis.copy()
        for pose_bone in armature.pose.bones
    }
    scene.frame_set(frame_end)
    for pose_bone in armature.pose.bones:
        pose_bone.matrix_basis = first_basis[pose_bone.name]
        pose_bone.keyframe_insert(data_path="location", frame=frame_end)
        pose_bone.keyframe_insert(data_path="scale", frame=frame_end)
        if pose_bone.rotation_mode == "QUATERNION":
            pose_bone.keyframe_insert(data_path="rotation_quaternion", frame=frame_end)
        elif pose_bone.rotation_mode == "AXIS_ANGLE":
            pose_bone.keyframe_insert(data_path="rotation_axis_angle", frame=frame_end)
        else:
            pose_bone.keyframe_insert(data_path="rotation_euler", frame=frame_end)


def stabilize_gait_foot_rotations(
    armature,
    states: list[dict[str, Any]],
    frames: list[int],
    gait: dict[str, Any],
) -> None:
    scene = bpy.context.scene
    for sample_index, frame in enumerate(frames):
        scene.frame_set(frame)
        armature_world_rotation = armature.matrix_world.to_quaternion()
        for state in states:
            foot_bone = armature.pose.bones[state["chain"][-1]]
            relative_world_rotation = (
                armature_world_rotation
                @ state["rest_armature_rotation"].inverted()
                @ state["rest_effector_rotation"]
            )
            cycle_phase = (
                (sample_index / float(max(1, len(frames) - 1)))
                * gait["cycle_count"]
                + state["foot"]["phase"]
            ) % 1.0
            stance = gait["stance_fraction"]
            lock_weight = 0.0
            if cycle_phase < stance:
                stance_phase = cycle_phase / max(0.000001, stance)
                edge_distance = min(stance_phase, 1.0 - stance_phase) / 0.15
                lock_weight = smoothstep(edge_distance)
            desired_world_rotation = relative_world_rotation.slerp(
                state["rest_effector_rotation"], lock_weight
            )
            desired_armature_rotation = (
                armature_world_rotation.inverted()
                @ desired_world_rotation
            )
            desired_matrix = desired_armature_rotation.to_matrix().to_4x4()
            desired_matrix.translation = foot_bone.matrix.translation
            foot_bone.matrix = desired_matrix
            if foot_bone.rotation_mode == "QUATERNION":
                foot_bone.keyframe_insert(data_path="rotation_quaternion", frame=frame)
            elif foot_bone.rotation_mode == "AXIS_ANGLE":
                foot_bone.keyframe_insert(data_path="rotation_axis_angle", frame=frame)
            else:
                foot_bone.keyframe_insert(data_path="rotation_euler", frame=frame)


def apply_gait_ik(
    armature,
    imported_objects: list,
    states: list[dict[str, Any]],
    plan: dict[str, Any],
    description: str,
    args: argparse.Namespace,
    frames: list[int],
) -> None:
    if not states:
        return

    scene = bpy.context.scene
    frame_start = frames[0]
    frame_end = frames[-1]
    root_samples = []
    chain_root_samples: dict[str, list[Vector]] = {
        state["foot"]["target"]: [] for state in states
    }
    reference_rotations: dict[str, dict[str, Quaternion]] = {}
    for frame in frames:
        scene.frame_set(frame)
        root_samples.append(armature.matrix_world.translation.copy())
        for state in states:
            target_name = state["foot"]["target"]
            chain_root_samples[state["foot"]["target"]].append(
                (armature.matrix_world @ state["root"].head).copy()
            )
            if frame == frame_start:
                reference_rotations[target_name] = {
                    name: armature.pose.bones[name].matrix.to_quaternion().copy()
                    for name in state["solve_chain"]
                }

    dimensions = rigtools.scene_axis_dimensions(imported_objects, args)
    root_motion = infer_root_motion(description, args)
    helpers = []
    constraints = []
    gait = plan["gait"]

    gait_error: Exception | None = None
    try:
        for state in states:
            target_name = state["foot"]["target"]
            helper = bpy.data.objects.new(f"OpenAI_GaitTarget_{target_name}", None)
            helper.empty_display_type = "SPHERE"
            helper.empty_display_size = max(
                0.000001, state["chain_length"] * 0.06
            )
            helper["openai_temporary_gait_target"] = True
            scene.collection.objects.link(helper)
            helpers.append(helper)

            pole = bpy.data.objects.new(f"OpenAI_GaitPole_{target_name}", None)
            pole.empty_display_type = "CIRCLE"
            pole.empty_display_size = max(0.000001, state["chain_length"] * 0.08)
            pole["openai_temporary_gait_pole"] = True
            scene.collection.objects.link(pole)
            helpers.append(pole)

            constraint = state["effector"].constraints.new("IK")
            constraint.name = f"OpenAI_GaitIK_{target_name}"
            constraint.target = helper
            constraint.pole_target = pole
            constraint.chain_count = min(len(state["solve_chain"]), 5)
            constraint.iterations = 128
            constraint.use_stretch = False
            constraints.append((state["effector"], constraint))

            roots = chain_root_samples[target_name]
            pole_offset = gait_pole_offset(state, args)
            for sample_index, frame in enumerate(frames):
                t = sample_index / float(max(1, len(frames) - 1))
                helper.location = gait_target_position(
                    state,
                    gait,
                    t,
                    root_samples,
                    roots[sample_index],
                    dimensions,
                    args,
                    root_motion,
                )
                helper.keyframe_insert(data_path="location", frame=frame)
                pole.location = roots[sample_index] + pole_offset
                pole.keyframe_insert(data_path="location", frame=frame)

            scene.frame_set(frame_start)
            choose_gait_pole_angle(
                armature,
                state,
                constraint,
                reference_rotations[target_name],
            )

        active_object = bpy.context.view_layer.objects.active
        if active_object is not None and active_object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        bpy.ops.object.select_all(action="DESELECT")
        armature.hide_set(False)
        armature.hide_select = False
        armature.select_set(True)
        bpy.context.view_layer.objects.active = armature
        bpy.ops.object.mode_set(mode="POSE")

        bpy.ops.nla.bake(
            frame_start=frame_start,
            frame_end=frame_end,
            step=1,
            only_selected=False,
            visual_keying=True,
            clear_constraints=False,
            clear_parents=False,
            use_current_action=True,
            clean_curves=False,
            bake_types={"POSE"},
        )
    except Exception as exc:
        gait_error = exc
    finally:
        try:
            if armature.mode != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")
        except Exception:
            pass
        for pose_bone, constraint in constraints:
            if pose_bone.constraints.get(constraint.name) is constraint:
                pose_bone.constraints.remove(constraint)
        for helper in helpers:
            if helper.name in bpy.data.objects:
                bpy.data.objects.remove(helper, do_unlink=True)

    if gait_error is not None:
        raise SystemExit(f"Could not bake procedural gait IK: {gait_error}") from gait_error

    stabilize_gait_foot_rotations(armature, states, frames, gait)
    if plan["loop"]:
        close_baked_pose_loop(armature, frame_start, frame_end)
    scene.frame_set(frame_start)
    print(
        f"Baked procedural gait IK for {len(states)} limb chain(s) "
        f"at {len(frames)} frames."
    )


def apply_plan_to_armature(
    armature,
    imported_objects: list,
    groups: rigtools.RigGroups,
    plan: dict[str, Any],
    description: str,
    args: argparse.Namespace,
) -> None:
    duration = plan["duration_seconds"]
    fps = plan["fps"]
    frame_end = set_timeline(duration, fps)
    rigtools.reset_pose(armature)
    gait_states, ignored_gait_targets = gait_chain_states(armature, groups, plan, args)
    owned_by_gait = gait_owned_bones(gait_states)
    if ignored_gait_targets:
        print("Ignored invalid gait effectors: " + ", ".join(ignored_gait_targets))
    if plan["gait"]["enabled"] and not gait_states:
        raise SystemExit(
            "The plan enables gait IK, but none of its gait effectors match inferred limb chains."
        )

    action = bpy.data.actions.new(sanitized_action_name(description, plan["style"]))
    action.use_fake_user = True
    action["openai_animation_summary"] = plan["summary"]
    action["openai_animation_style"] = plan["style"]
    action["openai_model"] = args.model
    action["openai_plan_version"] = plan["plan_version"]
    action["openai_rotation_space"] = plan["rotation_space"]
    armature.animation_data_create()
    armature.animation_data.action = action

    base_location = armature.location.copy()
    base_armature_world_rotation = armature.matrix_world.to_quaternion()
    creature_rotation = plan["rotation_space"] == CREATURE_ROTATION_SPACE
    if creature_rotation:
        armature.rotation_mode = "QUATERNION"
        base_rotation_quaternion = armature.rotation_quaternion.copy()
        base_bone_rotations = {}
        for pose_bone in armature.pose.bones:
            pose_bone.rotation_mode = "QUATERNION"
            base_bone_rotations[pose_bone.name] = pose_bone.rotation_quaternion.copy()
    else:
        armature.rotation_mode = "XYZ"
        base_rotation_euler = armature.rotation_euler.copy()
        base_bone_rotations = {
            pose_bone.name: pose_bone.rotation_euler.copy()
            for pose_bone in armature.pose.bones
        }
    frames = sample_frames(duration, fps)

    compiled_channels = []
    ignored_channels = []
    for channel in plan["bone_channels"]:
        targets = target_contexts(channel, armature, groups, args)
        if owned_by_gait:
            targets = [target for target in targets if target.name not in owned_by_gait]
        if targets:
            compiled_channels.append((channel, targets))
        else:
            ignored_channels.append(f"{channel['target_type']}:{channel['target']}")

    if not compiled_channels and not gait_states:
        raise SystemExit(
            "Animation plan has no channels that match this rig. Refusing to animate an "
            "unrelated fallback bone."
        )
    if ignored_channels:
        print("Ignored unmatched plan channels: " + ", ".join(ignored_channels))

    for frame in frames:
        t = (frame - rigtools.DEFAULT_FRAME_START) / float(max(1, frame_end - rigtools.DEFAULT_FRAME_START))
        t = clamp(t, 0.0, 1.0)

        root_location = interpolate_keyframes(plan["root"]["keyframes"], t, "location")
        root_rotation = interpolate_keyframes(plan["root"]["keyframes"], t, "rotation")
        if args.in_place or not infer_root_motion(description, args):
            root_location.x = 0.0
            root_location.y = 0.0
        if args.lock_root_height:
            root_location.z = 0.0

        root_world_location = scaled_root_world_location(
            root_location,
            imported_objects,
            args,
            plan["rotation_space"],
        )
        armature.location = base_location + world_offset_to_object_parent(
            armature, root_world_location
        )
        if creature_rotation:
            world_delta = creature_world_rotation_quaternion(root_rotation, args)
            armature.rotation_quaternion = object_rotation_with_world_delta(
                armature, base_rotation_quaternion, world_delta
            )
        else:
            armature.rotation_euler = Euler(
                (
                    base_rotation_euler.x + root_rotation.x,
                    base_rotation_euler.y + root_rotation.y,
                    base_rotation_euler.z + root_rotation.z,
                ),
                "XYZ",
            )
        armature.keyframe_insert(data_path="location", frame=frame)
        armature.keyframe_insert(
            data_path="rotation_quaternion" if creature_rotation else "rotation_euler",
            frame=frame,
        )

        offsets: dict[str, Vector] = {}
        for channel, targets in compiled_channels:
            for target in targets:
                if target.name not in offsets:
                    offsets[target.name] = Vector((0.0, 0.0, 0.0))
                offsets[target.name] += channel_rotation_for_bone(
                    channel,
                    target,
                    target.chain_index,
                    target.chain_count,
                    t,
                    plan["loop"],
                    plan["rotation_space"],
                )

        for bone_name, offset in offsets.items():
            pose_bone = armature.pose.bones.get(bone_name)
            if pose_bone is None:
                continue
            base = base_bone_rotations[bone_name]
            clamped_offset = Vector(
                tuple(
                    clamp(value, -MAX_ROTATION_RADIANS, MAX_ROTATION_RADIANS)
                    for value in offset
                )
            )
            if creature_rotation:
                pose_bone.rotation_mode = "QUATERNION"
                pose_bone.rotation_quaternion = base @ creature_bone_rotation_quaternion(
                    clamped_offset,
                    armature,
                    pose_bone,
                    args,
                    base_armature_world_rotation,
                )
                pose_bone.keyframe_insert(data_path="rotation_quaternion", frame=frame)
            else:
                pose_bone.rotation_mode = "XYZ"
                pose_bone.rotation_euler = Euler(
                    (
                        base.x + clamped_offset.x,
                        base.y + clamped_offset.y,
                        base.z + clamped_offset.z,
                    ),
                    "XYZ",
                )
                pose_bone.keyframe_insert(data_path="rotation_euler", frame=frame)

    apply_gait_ik(
        armature,
        imported_objects,
        gait_states,
        plan,
        description,
        args,
        frames,
    )
    bpy.context.scene.frame_set(rigtools.DEFAULT_FRAME_START)


def apply_plan_to_objects(
    imported_objects: list,
    plan: dict[str, Any],
    description: str,
    args: argparse.Namespace,
) -> None:
    duration = plan["duration_seconds"]
    fps = plan["fps"]
    frame_end = set_timeline(duration, fps)
    targets = rigtools.top_level_imported_objects(imported_objects)
    frames = sample_frames(duration, fps)
    creature_rotation = plan["rotation_space"] == CREATURE_ROTATION_SPACE

    for obj in targets:
        action = bpy.data.actions.new(
            sanitized_action_name(description, plan["style"]) + f"_{obj.name}"
        )
        action.use_fake_user = True
        obj.animation_data_create()
        obj.animation_data.action = action
        base_location = obj.location.copy()
        if creature_rotation:
            obj.rotation_mode = "QUATERNION"
            base_rotation_quaternion = obj.rotation_quaternion.copy()
        else:
            obj.rotation_mode = "XYZ"
            base_rotation_euler = obj.rotation_euler.copy()

        for frame in frames:
            t = (frame - rigtools.DEFAULT_FRAME_START) / float(max(1, frame_end - rigtools.DEFAULT_FRAME_START))
            root_location = interpolate_keyframes(plan["root"]["keyframes"], t, "location")
            root_rotation = interpolate_keyframes(plan["root"]["keyframes"], t, "rotation")
            if args.in_place or not infer_root_motion(description, args):
                root_location.x = 0.0
                root_location.y = 0.0
            if args.lock_root_height:
                root_location.z = 0.0
            root_world_location = scaled_root_world_location(
                root_location,
                imported_objects,
                args,
                plan["rotation_space"],
            )
            obj.location = base_location + world_offset_to_object_parent(
                obj, root_world_location
            )
            if creature_rotation:
                world_delta = creature_world_rotation_quaternion(root_rotation, args)
                obj.rotation_quaternion = object_rotation_with_world_delta(
                    obj, base_rotation_quaternion, world_delta
                )
            else:
                obj.rotation_euler = Euler(
                    (
                        base_rotation_euler.x + root_rotation.x,
                        base_rotation_euler.y + root_rotation.y,
                        base_rotation_euler.z + root_rotation.z,
                    ),
                    "XYZ",
                )
            obj.keyframe_insert(data_path="location", frame=frame)
            obj.keyframe_insert(
                data_path="rotation_quaternion" if creature_rotation else "rotation_euler",
                frame=frame,
            )


def print_plan_summary(plan: dict[str, Any]) -> None:
    print(
        "OpenAI plan: "
        f"version={plan['plan_version']}, "
        f"rotation_space={plan['rotation_space']}, "
        f"style={plan['style']}, "
        f"duration={plan['duration_seconds']:.2f}s, "
        f"fps={plan['fps']}, "
        f"loop={plan['loop']}, "
        f"channels={len(plan['bone_channels'])}, "
        f"gait_feet={len(plan['gait']['feet']) if plan['gait']['enabled'] else 0}"
    )
    if plan["summary"]:
        print(f"Plan summary: {plan['summary']}")


def main() -> None:
    args = parse_args(script_args(sys.argv))
    require_blender()
    input_path, output_path = validate_paths(args)
    description = prompt_description(args)
    config = api_config(args)

    rigtools.clear_scene()
    imported_objects = rigtools.import_fbx(input_path)
    rigtools.clear_existing_animation(imported_objects)
    armature = rigtools.primary_armature(imported_objects)
    groups = rigtools.classify_rig(armature) if armature else None
    args.resolved_forward_axis = resolve_forward_axis(args, armature, groups)

    if args.plan_input:
        raw_plan = load_plan(args.plan_input)
        print(f"Loaded saved animation plan: {Path(args.plan_input).expanduser().resolve()}")
    else:
        api_input = build_api_input(
            description,
            args,
            imported_objects,
            armature,
            groups,
        )
        print(f"Requesting OpenAI animation plan with model: {config.model}")
        raw_plan = create_openai_plan(config, api_input)

    inferred_root_motion = infer_root_motion(description, args)
    if (
        args.plan_input
        and args.description is None
        and not args.in_place
        and not args.root_motion
    ):
        args.resolved_root_motion = plan_has_horizontal_root_motion(raw_plan)
    else:
        args.resolved_root_motion = inferred_root_motion
    apply_root_motion_policy_to_raw_plan(raw_plan, description, args)
    if args.reverse_gait_cycle:
        reverse_bone_channel_timing(raw_plan)
        print("Reversed bone-channel gait timing.")
    plan = validate_plan(raw_plan, args)
    if args.save_plan:
        save_plan(args.save_plan, raw_plan)
        print(f"Saved OpenAI animation plan: {Path(args.save_plan).expanduser().resolve()}")

    print(f"Input: {input_path}")
    print(f"Description: {description}")
    print(f"Forward axis: {args.resolved_forward_axis} (requested: {args.forward_axis})")
    print_plan_summary(plan)

    if armature and groups:
        rigtools.print_rig_summary(armature, groups)
        apply_plan_to_armature(
            armature,
            imported_objects,
            groups,
            plan,
            description,
            args,
        )
    else:
        print("No armature found. Applying OpenAI root/object motion only.")
        apply_plan_to_objects(imported_objects, plan, description, args)

    rigtools.export_fbx(output_path, imported_objects)
    print(f"Animated FBX written to: {output_path}")


if __name__ == "__main__":
    main()
