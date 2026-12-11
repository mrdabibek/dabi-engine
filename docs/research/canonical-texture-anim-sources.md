# Research note — Canonical texture / UV / animation source facts (Phase 2)

Retrieval date for every external claim: **2026-12-11** (unless stated).
Rule: only facts actually seen on fetched pages / local crate sources are
stated; anything not fetched or not probed is marked NOT VERIFIED.
Companion: `docs/adr/0005-canonical-texture-uv-animation.md` (the decision
this note supports) and `docs/research/fbx-ufbx-probe.md` (ufbx adoption
probe; texture/anim counts below cross-reference its §5).

Local code facts (read 2026-12-11): `MeshData` has no UV/texture fields
and `MaterialData` only `base_color_factor`
(`crates/dabi_asset_types/src/lib.rs:48-61,105-110`); GLB importer drops
textures/images with diagnostics (`crates/dabi_import/src/lib.rs:50-52,
82-87`); OBJ drops `vt` values (`crates/dabi_import/src/obj.rs:27-30`);
FBX importer diagnostics for textures/UV/skins/anim
(`crates/dabi_import/src/fbx.rs:78-80,611-648`). Spec anchors: §6.1
texture row (master prompt line 220), §6.3 fidelity (line 242), §6.6
textured baseline (line 260), §8 animation scope (line 287).

## 1. glTF 2.0 specification (Khronos, fetched 2026-12-11)

Source: https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html —
fetched OK (HTTP 200, 1.5 MB HTML via curl; page header seen:
"glTF™ 2.0 Specification … version 2.0.1, 2021-10-11"). HTML anchors
verified present in the fetched page (`id=` attributes): `textures`,
`images`, `samplers`, `animations`, `skins`, `_image_bufferview`,
`_image_mimetype`, `_image_uri`, `_animation_channel_target_path`,
`_animation_sampler_input`, `_animation_sampler_interpolation`,
`_animation_sampler_output`, `_material_pbrmetallicroughness_basecolortexture`.
Section numbers below are the spec's own (§3.x Concepts, §5.x Properties
Reference). All quotes paraphrase-checked against the fetched text.

| # | Fact actually seen (2026-12-11) | Spec location |
|---|---|---|
| 1 | Texture data splits into three object kinds: "Textures, Images, and Samplers". A texture is `{source: imageIndex, sampler: samplerIndex}`; "When texture.source is undefined, the image SHOULD be provided by an extension or application-specific means, otherwise the texture object is undefined"; undefined sampler ⇒ repeat wrapping + auto filtering MUST be assumed. | §3.8.1-§3.8.2 (`#textures`) |
| 2 | Each image holds ONE of: external `uri`, data URI, or `bufferView` reference — "in that case mimeType MUST be defined". Example seen: `[{"uri":"duckCM.png"},{"bufferView":14,"mimeType":"image/jpeg"}]`. | §3.8.3 (`#images`, `#_image_bufferview`, `#_image_mimetype`) |
| 3 | Magic-byte table for manual media-type detection seen verbatim: `image/png` = 8 bytes `89 50 4E 47 0D 0A 1A 0A`; `image/jpeg` = 3 bytes `FF D8 FF`. "The image data MUST match the image.mimeType property when the latter is defined." Texture origin (0,0) = upper-left corner. Embedded PNG/JPEG colorspace info MUST be ignored; transfer function comes from the referencing glTF object. | §3.8.3 |
| 4 | Samplers live in top-level `samplers[]`, specify filter/wrap via integer enums. "Client implementations SHOULD follow specified filtering modes… MUST follow specified wrapping modes." (Numeric enum values NOT extracted this pass — see NOT VERIFIED.) | §3.8.4.1 (`#samplers`) |
| 5 | Animation = `channels[]` + `samplers[]`. Channel: `sampler` index + `target{node, path}`. "Valid path names are `translation`, `rotation`, `scale`, and `weights`." Non-animated properties MUST keep values; each (node,path) target MUST NOT repeat within one animation. Core glTF animates only node transforms + morph weights. | §3.11 (`#animations`, §5.6-§5.7) |
| 6 | Sampler: `input` (accessor of times), `output` (accessor of values), `interpolation` ∈ {STEP, LINEAR, CUBICSPLINE}. CUBICSPLINE stores in-tangent/value/out-tangent triples; rotation results MUST be normalized. Interpolation math in Appendix C seen (Step/Linear/Slerp/Cubic Spline sections listed in TOC). | §5.8, Appendix C (`#_animation_sampler_*`) |
| 7 | Skin: REQUIRED `joints[]` (node indices); OPTIONAL `inverseBindMatrices` (accessor, MUST be float MAT4, element order MUST match `joints`, count ≥ joints, 4th row `[0,0,0,1]`); OPTIONAL `skeleton` (common-root node). Joint hierarchy = node hierarchy. | §3.7.3.1-§3.7.3.2 (`#skins`, §5.28) |
| 8 | `material.pbrMetallicRoughness.baseColorTexture` is a textureInfo `{index, texCoord}`; `texCoord` selects `TEXCOORD_<set>` attribute (default 0); primitive MUST have the referenced coordinate attribute. Base-color RGB MUST be sRGB-encoded; `baseColorFactor` multiplies sampled texels. | §5.22.1-§5.22.2 (`#_material_pbrmetallicroughness_basecolortexture`), §5.30 |
| 9 | Core image formats are PNG/JPEG only (§2.6 media types seen: PNG `image/png`, JPEG `image/jpeg`). KTX2 enters glTF only via extension — the `KHR_texture_basisu` extension spec was NOT fetched this pass. | §2.6; KTX2 claim NOT VERIFIED beyond "extension introduces it" general knowledge — do not cite as fetched. |

## 2. ufbx Rust crate 0.11.7 source (local registry, read 2026-12-11)

Source: `~/.cargo/registry/src/index.crates.io-*/ufbx-0.11.7/` (the exact
pin already adopted; probe doc §2). Files read: `src/generated.rs`
(struct definitions) and `src/prelude.rs` (`Blob`). Field names below are
verbatim as seen. No code was run against these types beyond the probe
doc's §5 loads; semantics beyond field presence are as documented in
struct/field names only.

`Texture` (`generated.rs:1611`): `element`, `type_: TextureType`
(`File=0, Layered=1, Procedural=2, Shader=3` at `:1489`), `filename`,
`absolute_filename`, `relative_filename`, `raw_filename: Blob`,
`raw_absolute_filename: Blob`, `raw_relative_filename: Blob`,
`content: Blob`, `video`, `file_index: u32`, `has_file: bool`,
`layers: List<TextureLayer>`, `shader`, `file_textures`,
`uv_set: String`, `wrap_u/wrap_v: WrapMode` (`Repeat=0, Clamp=1` at
`:1542`), `has_uv_transform: bool`, `uv_transform: Transform`,
`texture_to_uv: Matrix`, `uv_to_texture: Matrix`. **No width/height or
mime-type fields exist on `Texture`** (full field list above) — dims/mime
cannot be recorded from ufbx without decoding/sniffing the bytes.

`Blob` (`prelude.rs:272`): `data: *const u8` (private), `pub size: usize`,
`Deref<Target=[u8]>` — safe copy-out is `texture.content.to_vec()` /
`&texture.content[..]` while the `SceneRoot` lives. Probe doc §5 measured
embedded content (`content_len > 0`: 1589/1547/2283/2773/1729 B on the
ufbx-data textured file; 630 B on the self-generated file) and external
refs (`content_len=0, has_file=true`, `Textures/albedo.png`).

Mesh UVs: `Mesh.vertex_uv: VertexVec2` (`generated.rs:633`) and
`Mesh.uv_sets: List<UvSet>` (`:638`); `VertexVec2` (`:453`):
`exists: bool, values: List<Vec2>, indices: List<u32>, value_reals,
unique_per_vertex, values_w: List<Real>`; `UvSet` (`:504`):
`name: String, index: u32, vertex_uv: VertexVec2, vertex_tangent,
vertex_bitangent`. Material maps: `Material.pbr.base_color: MaterialMap`
(probe doc §2); `MaterialMap` (`:1192`): `value_vec4, value_int,
texture: Option<Ref<Texture>>, has_value, texture_enabled,
feature_disabled, value_components: u8`; `MaterialPbrMaps` (`:1388`)
lists `base_factor, base_color, roughness, metalness, …` etc. (full list
seen; only `base_color`/`base_factor` are consumed by the current FBX
importer, `fbx.rs:562-588`).

Animation: `AnimStack{element, time_begin, time_end, layers, anim}`
(`:1699`), `AnimLayer{…, weight, blended, additive, compose_rotation,
compose_scale, anim_values, anim_props, anim}` (`:1716`),
`AnimValue{element, default_value: Vec3, curves: [Option<Ref<AnimCurve>>; 3]}`
(`:1733` — one scalar curve per Vec3 component), `AnimCurve{element,
keyframes: List<Keyframe>, pre/post_extrapolation, min/max_value,
min/max_time}` (`:1796ff`), `Keyframe{time: f64, value: Real,
interpolation: Interpolation{ConstantPrev,ConstantNext,Linear,Cubic},
left/right: Tangent{dx,dy}}`. Scene lists (`Scene:2208`): `textures,
anim_stacks, anim_layers, anim_values, anim_curves, skin_deformers,
skin_clusters, blend_deformers, …`. Bake/evaluate helper *existence* is
from the probe doc §2 (`evaluate_transform`, `bake_anim` named there);
their signatures/semantics were NOT re-read this pass — NOT VERIFIED
until the FBX animation slice reads `prelude.rs` fully.

Skins/blends (sketch support, ADR-0005): `SkinDeformer{…, clusters,
vertices: List<SkinVertex>, weights: List<SkinWeight>, …}` (`:1027`);
`SkinCluster{…, bone_node, geometry_to_bone: Matrix,
mesh_node_to_bone: Matrix, bind_to_world: Matrix, geometry_to_world,
…}` (`:1042ff`); `SkinVertex{weight_begin, num_weights, dq_weight}`,
`SkinWeight{cluster_index, weight}` (`:1011,:1021`);
`BlendDeformer/BlendChannel/BlendShape` (`:1054ff`) with
`position_offsets/normal_offsets`. `Pose{is_bind_pose, bone_poses:
List<BonePose{bone_node, bone_to_world, bone_to_parent}>}` (`:1925ff`).

## 3. OBJ/MTL `map_Kd` convention (fetched 2026-12-11)

Source: https://paulbourke.net/dataformats/mtl/ — fetched OK (webfetch,
full MTL chapter text returned). This is the Alias|Wavefront MTL
specification excerpt (FILE FORMATS v4.2, Oct 1995) hosted by Paul Bourke.

Facts actually seen:

- Sample material definition lists texture statements including
  `map_Kd -s 1 1 1 -o 0 0 0 -mm 0 1 chrome.mpc` alongside `map_Ka`,
  `map_Ks`, `map_Ns`, `map_d`, `disp`, `decal`, `bump`.
- `map_Kd -options args filename`: "Specifies that a color texture file
  or color procedural texture file is linked to the diffuse reflectivity
  of the material. During rendering, the map_Kd value is multiplied by
  the Kd value." `filename` may be a `.mpc` color texture, `.cxc`
  procedural file, or an image file.
- Options appear between keyword and filename (`-blendu/-blendv/-cc/
  -clamp/-mm/-o/-s/-t/-texres`, per-option semantics in the fetched
  "Options for texture map statements" section). Texture maps modify
  (multiply) the corresponding material parameter rather than replacing
  it — matching glTF's factor×texel model (ADR-0005 §Textures).
- Current Dabi OBJ importer handles only `newmtl` + `Kd`
  (`crates/dabi_import/src/obj.rs:276-336`); every other MTL line
  (including `map_Kd`) is counted into the "properties beyond Kd"
  diagnostic (`obj.rs:330-334`).

## NOT VERIFIED

- glTF sampler integer enum values (magFilter/minFilter/wrapS/wrapT
  numerics, §5.26) — section headings seen in TOC/fetched text, numeric
  tables not extracted. ADR-0005 defers sampler recording partly for
  this reason.
- `KHR_texture_basisu` / KTX2-in-glTF details (mime `image/ktx2`, uri vs
  bufferView rules) — extension spec not fetched. Core 2.0.1 PNG/JPEG
  facts above ARE verified (§2.6, §3.8.3 seen).
- ufbx `bake_anim`/`evaluate_transform` signatures, extrapolation
  folding, and curve→sampler sampling semantics — names only (probe doc
  §2). Keyframe/AnimCurve field shapes above ARE direct source reads.
- FBX embedded-texture mime types — ufbx `Texture` exposes no mime field
  (§2 full field list); PNG/JPEG sniffing table is verified from glTF
  §3.8.3, but whether FBX-embedded blobs are always PNG/JPEG is NOT
  VERIFIED (could be TGA/BMP per spec §6.1 row). Importer slice must
  sniff-or-`None` with diagnostics, never assume.
- Decoded image dimensions from any source — no core field exists
  (glTF image objects §5.18 carry uri/mimeType/bufferView only; ufbx
  `Texture` field list §2). ADR-0005 `width/height: Option` stays `None`
  until a decoder slice.
- MTL `map_Kd` on modern exporters (relative-path resolution base,
  backslash paths, `.png` vs `.mpc` prevalence) — 1995 spec text fetched;
  current exporter behavior NOT VERIFIED. ADR-0005 records the path
  verbatim as `External` without resolving it.
