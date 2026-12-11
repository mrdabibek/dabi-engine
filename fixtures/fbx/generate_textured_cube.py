"""Generate fixtures/fbx/textured_cube.fbx — a real binary FBX authored by Blender.

Provenance: generated 2026-12-11 with Blender 5.3.0 headless on the lead host
(same method as docs/research/fbx-ufbx-probe.md's probe textured fixture,
which loaded through the `ufbx` Rust crate with one embedded texture).
The geometry/material/image are procedural (factory cube with its default
UVs + a 4x4 in-script checker image packed into the blend), generated for
this project and covered by the project license (MIT OR Apache-2.0) — no
third-party asset content.

Run:  blender --background --python fixtures/fbx/generate_textured_cube.py
Output: textured_cube.fbx next to this script (binary FBX 7.4, 1 mesh with
UVs, 1 material whose Principled base color is driven by the packed image;
exported with embed_textures=True).
"""
import os

import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cube_add(size=2.0)
ob = bpy.context.active_object
ob.name = "ProbeCube"

# Small checker image created in-script and packed (self-generated fixture).
W = H = 4
img = bpy.data.images.new("ProbeChecker", width=W, height=H, alpha=False)
px = []
for y in range(H):
    for x in range(W):
        c = (0.9, 0.3, 0.1, 1.0) if (x + y) % 2 == 0 else (0.2, 0.4, 0.9, 1.0)
        px.extend(c)
img.pixels = px
img.pack()

mat = bpy.data.materials.new(name="ProbeMat")
nt = mat.node_tree
bsdf = nt.nodes["Principled BSDF"]
tex = nt.nodes.new("ShaderNodeTexImage")
tex.image = img
nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
bsdf.inputs["Metallic"].default_value = 0.25
bsdf.inputs["Roughness"].default_value = 0.4
ob.data.materials.append(mat)

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "textured_cube.fbx")
bpy.ops.export_scene.fbx(filepath=out, use_selection=False, embed_textures=True, path_mode='COPY')
print("FBX_EXPORT_OK", out, os.path.getsize(out), "packed=", img.packed_file is not None)
