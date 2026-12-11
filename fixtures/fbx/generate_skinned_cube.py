"""Generate fixtures/fbx/skinned_cube.fbx — a real binary FBX authored by Blender.

Provenance: generated 2026-12-11 with Blender 5.3.0 headless on the lead host.
The geometry/material/armature are procedural (subdivided factory cube + one
Principled material + a two-bone vertical armature chain), generated for this
project and covered by the project license (MIT OR Apache-2.0) — no
third-party asset.

Run:  blender --background --python fixtures/fbx/generate_skinned_cube.py
Output: skinned_cube.fbx next to this script (binary FBX 7.4, 1 skinned mesh,
1 material, 1 armature with bones "BoneA" -> "BoneB").

Skin weights are assigned programmatically by vertex Z (cube spans -1..+1):
top ring (z > 0.5) -> BoneB 1.0, bottom ring (z < -0.5) -> BoneA 1.0,
middle ring (|z| <= 0.5, created by subdividing every edge once) -> 0.5/0.5.
"""
import os

import bmesh
import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)

# --- Cube, subdivided once so a middle ring exists for the 0.5/0.5 blend ---
bpy.ops.mesh.primitive_cube_add(size=2.0)
cube = bpy.context.active_object
cube.name = "SkinnedCube"
bm = bmesh.new()
bm.from_mesh(cube.data)
bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=1, use_grid_fill=True)
bm.to_mesh(cube.data)
bm.free()

mat = bpy.data.materials.new(name="ProbeMat")
mat.use_nodes = True
bsdf = mat.node_tree.nodes["Principled BSDF"]
bsdf.inputs["Base Color"].default_value = (0.8, 0.2, 0.1, 1.0)
bsdf.inputs["Metallic"].default_value = 0.25
bsdf.inputs["Roughness"].default_value = 0.4
cube.data.materials.append(mat)

# --- Vertex groups by Z ---
group_a = cube.vertex_groups.new(name="BoneA")
group_b = cube.vertex_groups.new(name="BoneB")
for vert in cube.data.vertices:
    z = vert.co.z
    if z > 0.5:
        group_b.add([vert.index], 1.0, "REPLACE")
    elif z < -0.5:
        group_a.add([vert.index], 1.0, "REPLACE")
    else:
        group_a.add([vert.index], 0.5, "REPLACE")
        group_b.add([vert.index], 0.5, "ADD")

# --- Two-bone vertical armature chain ---
arm_data = bpy.data.armatures.new(name="ArmatureData")
arm_obj = bpy.data.objects.new(name="Armature", object_data=arm_data)
bpy.context.collection.objects.link(arm_obj)
bpy.context.view_layer.objects.active = arm_obj
arm_obj.select_set(True)
bpy.ops.object.mode_set(mode="EDIT")
edit_bones = arm_data.edit_bones
bone_a = edit_bones.new(name="BoneA")
bone_a.head = (0.0, 0.0, -1.0)
bone_a.tail = (0.0, 0.0, 0.0)
bone_b = edit_bones.new(name="BoneB")
bone_b.head = (0.0, 0.0, 0.0)
bone_b.tail = (0.0, 0.0, 1.0)
bone_b.parent = bone_a
bone_b.use_connect = True
bpy.ops.object.mode_set(mode="OBJECT")

# --- Parent cube to armature with an Armature modifier (deform) ---
cube.parent = arm_obj
modifier = cube.modifiers.new(name="Armature", type="ARMATURE")
modifier.object = arm_obj

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "skinned_cube.fbx")
bpy.ops.export_scene.fbx(
    filepath=out,
    use_selection=False,
    embed_textures=True,
    path_mode="COPY",
)
print("FBX_EXPORT_OK", out, os.path.getsize(out))
print("SKINNED_CUBE_VERTS", len(cube.data.vertices))
