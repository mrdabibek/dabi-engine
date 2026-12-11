"""Generate fixtures/fbx/cube.fbx — a real binary FBX authored by Blender.

Provenance: generated 2026-12-11 with Blender 5.3.0 headless on the lead host
(see docs/research/fbx-ufbx-probe.md). The geometry/material are procedural
(factory cube + one Principled material), generated for this project and
covered by the project license (MIT OR Apache-2.0) — no third-party asset.

Run:  blender --background --python fixtures/fbx/generate_cube.py
Output: cube.fbx next to this script (binary FBX 7.4, 1 mesh, 1 material).
"""
import os

import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cube_add(size=2.0)
ob = bpy.context.active_object
ob.name = "ProbeCube"
mat = bpy.data.materials.new(name="ProbeMat")
mat.use_nodes = True
bsdf = mat.node_tree.nodes["Principled BSDF"]
bsdf.inputs["Base Color"].default_value = (0.8, 0.2, 0.1, 1.0)
bsdf.inputs["Metallic"].default_value = 0.25
bsdf.inputs["Roughness"].default_value = 0.4
ob.data.materials.append(mat)

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cube.fbx")
bpy.ops.export_scene.fbx(filepath=out, use_selection=False, embed_textures=True)
print("FBX_EXPORT_OK", out, os.path.getsize(out))
