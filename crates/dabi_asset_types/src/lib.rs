//! Dabi Engine canonical asset types (Tier 2): importer-neutral scene data.
//!
//! These types are the normalized, in-memory representation produced by
//! importers (Tier 3, e.g. `dabi_import`) regardless of source format. They
//! deliberately contain plain `serde`-serializable data (no renderer or
//! platform types), so canonical scenes can be persisted, compared, and
//! cooked by later tiers.
//!
//! # Coordinate convention
//!
//! Right-handed, Y-up, `-Z` forward, meters — the Dabi engine convention
//! (see `AGENTS.md` and `dabi_math`). Importers must normalize source data
//! into this convention before constructing these types. Positions, bounds,
//! translations, and scales are in meters; rotations are unit quaternions in
//! `(x, y, z, w)` order.
//!
//! # Scope
//!
//! Phase 1: nodes, meshes (positions / normals / indices), material
//! base-color factors. Phase 2 (ADR-0005, additive `#[serde(default)]`
//! fields so `.dabiscene` v1 stays loadable): per-mesh UVs + material
//! binding, scene textures, glTF-shaped animations, skin representation.
//! Audio slice (ADR-0011 Decision 5, likewise additive): scene audios
//! carrying encoded source bytes plus header-derived metadata; decoding
//! happens at runtime load in `dabi_audio`, never at import.
//! Physics-bodies slice (likewise additive): scene [`BodyDef`]s binding
//! ball/cuboid rigid bodies to nodes; simulation happens at runtime
//! load in `dabi_physics`, never at import.
//! Prefab slice (likewise additive): per-scene [`PrefabData`] templates
//! plus per-node instance links ([`NodeData::prefab_source`] /
//! [`NodeData::prefab_overrides`]); instantiation lives in `dabi_scene`.
//! Importers must report still-unrepresented source data (morphs, cameras,
//! lights, sampler state) as diagnostics rather than silently dropping it
//! (spec §6.3). Downgrade note: old binaries reading new JSON silently drop
//! the additive fields (acceptable pre-1.0; see ADR-0005).

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

/// Computes the axis-aligned bounds of `positions`.
///
/// Returns `(bounds_min, bounds_max)`. For an empty slice both corners are
/// `[0.0, 0.0, 0.0]` (documented degenerate bounds). Inputs are assumed
/// finite; importers validate finiteness before calling this.
#[inline]
#[must_use]
pub fn compute_bounds(positions: &[[f32; 3]]) -> ([f32; 3], [f32; 3]) {
    MeshData::compute_bounds(positions)
}

/// A canonical triangle mesh: vertex positions and normals plus `u32`
/// triangle indices into them.
///
/// `normals` is expected to have the same length as `positions` (importers
/// substitute all-zero normals, with a diagnostic, when a source omits them).
/// `bounds_min` / `bounds_max` are the axis-aligned bounds of `positions`;
/// use [`MeshData::compute_bounds`] to (re)compute them. Winding order is
/// preserved from the source; no coordinates are reoriented here.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct MeshData {
    /// Mesh name, or a generated default such as `mesh0` from an importer.
    pub name: String,
    /// Vertex positions in meters, Dabi convention (RH, Y-up, `-Z` forward).
    pub positions: Vec<[f32; 3]>,
    /// Per-vertex normals, parallel to `positions` (zeros when unknown).
    pub normals: Vec<[f32; 3]>,
    /// Triangle indices into `positions`, three per triangle.
    pub indices: Vec<u32>,
    /// Smallest corner of the axis-aligned bounds (`[0, 0, 0]` when empty).
    pub bounds_min: [f32; 3],
    /// Largest corner of the axis-aligned bounds (`[0, 0, 0]` when empty).
    pub bounds_max: [f32; 3],
    /// Per-vertex UVs parallel to `positions`; empty = no UVs (ADR-0005).
    /// Invariant (importer-enforced): either empty or `len == positions.len()`.
    #[serde(default)]
    pub uvs: Vec<[f32; 2]>,
    /// Index into the owning scene's `materials`, or `None` (ADR-0005).
    #[serde(default)]
    pub material: Option<usize>,
    /// Per-vertex skin joint indices (up to 4 influences, parallel to
    /// `positions`); empty = not skinned. Invariant (importer-enforced):
    /// either empty or `len == positions.len()`. Values index into the
    /// referencing skin's `joints` list, NOT scene nodes directly.
    #[serde(default)]
    pub joint_indices: Vec<[u16; 4]>,
    /// Per-vertex skin weights parallel to `joint_indices` (stored
    /// verbatim from source; normalization is a runtime concern).
    /// Empty iff `joint_indices` is empty.
    #[serde(default)]
    pub joint_weights: Vec<[f32; 4]>,
}

impl MeshData {
    /// Computes `(bounds_min, bounds_max)` for `positions`.
    ///
    /// Empty input yields `([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])`. Inputs are
    /// assumed finite (see the crate-level free function [`compute_bounds`]).
    #[must_use]
    pub fn compute_bounds(positions: &[[f32; 3]]) -> ([f32; 3], [f32; 3]) {
        let Some(first) = positions.first() else {
            return ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
        };
        let mut min = *first;
        let mut max = *first;
        for point in &positions[1..] {
            for axis in 0..3 {
                min[axis] = min[axis].min(point[axis]);
                max[axis] = max[axis].max(point[axis]);
            }
        }
        (min, max)
    }

    /// Number of complete triangles: `indices.len() / 3` (floor). A trailing
    /// incomplete index triple, if present, is not counted.
    #[inline]
    #[must_use]
    pub const fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Number of vertices (`positions.len()`).
    #[inline]
    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.positions.len()
    }

    /// Whether UVs are present (non-empty; see the `uvs` invariant).
    #[inline]
    #[must_use]
    pub fn has_uvs(&self) -> bool {
        !self.uvs.is_empty()
    }

    /// Whether skinning data is present (`joint_indices` non-empty).
    #[inline]
    #[must_use]
    pub fn has_skinning(&self) -> bool {
        !self.joint_indices.is_empty()
    }
}

/// Texture color space (ADR-0005). glTF base-color textures are sRGB by
/// spec; sources that do not label maps must use `Unknown`, not guess.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ColorSpace {
    /// sRGB-encoded texture data.
    SRgb,
    /// Linear texture data.
    Linear,
    /// Source did not label the color space.
    #[default]
    Unknown,
}

/// Where a texture's pixel data lives (ADR-0005).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum TextureSource {
    /// Bytes copied out of the source container at import time.
    Embedded {
        /// Raw encoded image bytes (e.g. PNG/JPEG as stored in source).
        bytes: Vec<u8>,
        /// Source MIME type when known (glTF `mimeType`; FBX has none).
        mime: Option<String>,
    },
    /// Path relative to the scene/source root; never fetched by import.
    External {
        /// Relative path recorded from the source, unresolved.
        relative_path: String,
    },
}

/// A canonical texture referenced by materials (ADR-0005).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TextureData {
    /// Texture/image name (empty when the source provides none).
    pub name: String,
    /// Where the pixel data lives.
    pub source: TextureSource,
    /// Decoded width when known without decoding; `None` in Phase 2
    /// importers (glTF/FBX core objects carry no dims — ADR-0005).
    pub width: Option<u32>,
    /// Decoded height when known; see `width`.
    pub height: Option<u32>,
    /// Color space of the data (see [`ColorSpace`]).
    pub color_space: ColorSpace,
}

/// Where an audio clip's encoded data lives (mirrors [`TextureSource`];
/// ADR-0011 Decision 5: source bytes are stored, decoding is a runtime
/// concern in `dabi_audio`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum AudioSource {
    /// Encoded audio bytes copied out of the source at import time
    /// (e.g. a whole WAV file; stored verbatim in the pack).
    Embedded {
        /// Raw encoded audio bytes as stored in the source.
        bytes: Vec<u8>,
        /// Source MIME type when known (`"audio/wav"` for WAV imports).
        mime: Option<String>,
    },
    /// Path relative to the scene/source root; never fetched by import.
    External {
        /// Relative path recorded from the source, unresolved.
        relative_path: String,
    },
}

/// A canonical audio clip (ADR-0011): encoded bytes plus header-derived
/// metadata. The optional fields are `Some` when an importer could read
/// them from the container header without decoding (WAV import does);
/// full decode validation (frame caps, codec support) is deferred to
/// `dabi_audio` at runtime load.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioData {
    /// Audio name (empty when the source provides none; WAV is unnamed).
    pub name: String,
    /// Where the encoded audio data lives.
    pub source: AudioSource,
    /// Sample rate in Hz when known from the header.
    pub sample_rate: Option<u32>,
    /// Channel count when known from the header.
    pub channels: Option<u16>,
    /// Duration in seconds when derivable from the header.
    pub duration_secs: Option<f32>,
}

/// Serde default for [`MaterialData::metallic_factor`] (see its docs):
/// the canonical default for hand-authored/legacy data is dielectric.
const fn default_metallic_factor() -> f32 {
    0.0
}

/// Serde default for [`MaterialData::roughness_factor`] (see its docs).
const fn default_roughness_factor() -> f32 {
    1.0
}

/// A canonical material: the glTF-style PBR base-color factor plus the
/// metallic/roughness factors. Maps not yet represented (e.g. metallic /
/// roughness textures) are reported by importers as diagnostics rather
/// than silently dropped, per spec §6.3 fidelity rules.
///
/// # Canonical factor defaults differ from glTF — read this
///
/// **Canonical defaults (this type's `Default` + serde defaults) are
/// `metallic_factor = 0.0`, `roughness_factor = 1.0`** — a fully
/// dielectric, fully rough material. That is *not* the glTF spec default
/// (`metallicFactor`/`roughnessFactor` both default to `1.0` when a
/// glTF material omits them). The divergence is deliberate: scenes
/// authored before the PBR slice were authored against the lambert-lite
/// renderer (dielectric shading, no metalness), so old hand-written
/// `.dabiscene` JSON — which has no metallic/roughness keys at all —
/// must keep loading as dielectric-rough and render as it did before,
/// not suddenly turn into mirror-smooth metal. Importers of glTF
/// content do **not** use these canonical defaults for absent fields:
/// they store the glTF spec defaults (`1.0`/`1.0`) verbatim for absent
/// glTF fields (see `dabi_import::parse_materials`), so imported
/// content keeps its authored glTF meaning while hand-authored legacy
/// JSON keeps its pre-PBR look. Both rules are documented loudly here
/// because silently conflating them would either break old scenes or
/// mis-import new ones.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaterialData {
    /// Material name (empty when the source provides none).
    pub name: String,
    /// Linear RGBA base-color factor, components expected in `0.0..=1.0`.
    pub base_color_factor: [f32; 4],
    /// Index into the owning scene's `textures` (base-color map), or
    /// `None` (ADR-0005).
    #[serde(default)]
    pub base_color_texture: Option<usize>,
    /// Metallic factor in `0.0..=1.0` (`0.0` = dielectric, `1.0` = metal).
    ///
    /// Canonical serde/`Default` value is `0.0` (dielectric) — **not**
    /// the glTF spec default of `1.0`; see the type-level docs for why
    /// legacy hand-authored JSON must load dielectric while glTF
    /// imports store spec values.
    #[serde(default = "default_metallic_factor")]
    pub metallic_factor: f32,
    /// Roughness factor in `0.0..=1.0` (`0.0` = mirror-smooth, `1.0` =
    /// fully rough).
    ///
    /// Canonical serde/`Default` value is `1.0`, which coincides with
    /// the glTF spec default; see the type-level docs.
    #[serde(default = "default_roughness_factor")]
    pub roughness_factor: f32,
}

impl Default for MaterialData {
    /// Default material: empty name, opaque white `(1, 1, 1, 1)`, no
    /// texture, dielectric (`metallic_factor = 0.0`) and fully rough
    /// (`roughness_factor = 1.0`) — the canonical defaults documented
    /// on [`MaterialData`] (deliberately not the glTF `1.0` metallic
    /// default, so pre-PBR hand-authored scenes keep their look).
    fn default() -> Self {
        Self {
            name: String::new(),
            base_color_factor: [1.0, 1.0, 1.0, 1.0],
            base_color_texture: None,
            metallic_factor: default_metallic_factor(),
            roughness_factor: default_roughness_factor(),
        }
    }
}

/// Whether a [`BodyDef`]'s rigid body is immovable (`Static`) or
/// simulated under gravity/contacts (`Dynamic`). Mirrors
/// `dabi_physics::BodyKind` without depending on it (Tier 2 stays
/// dependency-free of physics; the runtime maps this onto the facade).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BodyKindData {
    /// Fixed in place unless teleported by the simulation owner.
    Static,
    /// Responds to gravity, contacts, and its initial velocity
    /// (identity/zero in v1 authored data).
    Dynamic,
}

/// Collider shape authored for a [`BodyDef`] (v1: ball and cuboid
/// only — the shapes `dabi_physics` slice 1 supports). Sizes are in
/// meters and must be finite and `> 0` (validated by the runtime at
/// physics build; a non-positive size is invalid scene data, not a
/// silent clamp).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ShapeData {
    /// Sphere of `radius` meters centered on the body/node origin.
    Ball {
        /// Sphere radius in meters; must be finite and `> 0`.
        radius: f32,
    },
    /// Axis-aligned box (in body space) with the given half-extents.
    Cuboid {
        /// Half size along local X, Y, and Z in meters; every
        /// component must be finite and `> 0`.
        half_extents: [f32; 3],
    },
}

/// A canonical rigid-body definition bound to a scene node.
///
/// The body's initial world pose is the node's static world matrix
/// (`dabi_anim::node_world_matrix`) at runtime build time; authored
/// `ccd` requests Rapier's continuous collision detection upgrade
/// for this body (see `dabi_physics` crate docs for the exact
/// Rapier 0.36 semantics of the flag in a mixed world). No default
/// is provided: every persisted body names its node, kind, shape,
/// and CCD flag explicitly.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BodyDef {
    /// Index into the owning scene's `nodes` this body is bound to.
    pub node: usize,
    /// Static or dynamic.
    pub kind: BodyKindData,
    /// The body's single collider shape.
    pub shape: ShapeData,
    /// Request continuous collision detection for this body.
    pub ccd: bool,
}

/// A canonical scene node: a named transform in a hierarchy.
///
/// The transform composes as `T * R * S` (scale first, then rotation, then
/// translation), matching `dabi_math::Transform3`. `rotation_xyzw` is a unit
/// quaternion in `(x, y, z, w)` order. `mesh` and `children` indices refer
/// to the owning [`CanonicalScene`]'s `meshes` / `nodes` vectors.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeData {
    /// Node name (empty when the source provides none).
    pub name: String,
    /// Translation in meters.
    pub translation: [f32; 3],
    /// Rotation as a unit quaternion `(x, y, z, w)`.
    pub rotation_xyzw: [f32; 4],
    /// Per-axis scale.
    pub scale: [f32; 3],
    /// Index into the scene's `meshes`, or `None` for a plain transform node.
    pub mesh: Option<usize>,
    /// Index into the owning [`CanonicalScene`]'s `skins`, or `None` when
    /// this node references no skin (the usual case for non-mesh nodes).
    /// Additive `#[serde(default)]` field: node JSON written before this
    /// field existed loads as `None` (multi-mesh slice).
    #[serde(default)]
    pub skin: Option<usize>,
    /// Indices into the scene's `nodes` for child nodes, in source order.
    pub children: Vec<usize>,
    /// Index into the owning scene's `prefabs` when this node is a
    /// prefab-instance root, else `None`. Only meaningful on instance
    /// roots (see [`PrefabData`]); additive `#[serde(default)]` field:
    /// node JSON written before this field existed loads as `None`.
    #[serde(default)]
    pub prefab_source: Option<usize>,
    /// Field-level overrides applied to this instance (only instance
    /// roots carry a list; see [`PrefabOverride`]). Empty for ordinary
    /// nodes. Additive `#[serde(default)]` field.
    #[serde(default)]
    pub prefab_overrides: Vec<PrefabOverride>,
}

impl Default for NodeData {
    /// Identity transform: zero translation, identity rotation
    /// `(0, 0, 0, 1)`, unit scale `(1, 1, 1)`, no mesh, no children.
    fn default() -> Self {
        Self {
            name: String::new(),
            translation: [0.0, 0.0, 0.0],
            rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0, 1.0, 1.0],
            mesh: None,
            skin: None,
            children: Vec::new(),
            prefab_source: None,
            prefab_overrides: Vec::new(),
        }
    }
}

/// One field-level override value on a prefab instance (spec §5 prefab
/// slice v1): a replacement node transform component. Rotation is a
/// unit quaternion `(x, y, z, w)` like [`NodeData::rotation_xyzw`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum PrefabOverrideValue {
    /// Replacement `translation` in meters.
    Translation([f32; 3]),
    /// Replacement rotation quaternion `(x, y, z, w)`.
    Rotation([f32; 4]),
    /// Replacement per-axis `scale`.
    Scale([f32; 3]),
}

/// One field-level override on a prefab instance: `path` is a chain of
/// child indices from the instance root (empty = the root itself),
/// addressing nodes inside the prefab template's first-root subtree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrefabOverride {
    /// Child-index path from the instance root (empty = root).
    pub path: Vec<usize>,
    /// Replacement transform component for the addressed node.
    pub value: PrefabOverrideValue,
}

/// A named reusable prefab template (spec §5 slice v1): a full
/// canonical scene acting as the template. Templates produced by the
/// editor extraction are single-root; hand-authored templates may have
/// several roots (nodes appearing in no `children` list) — see
/// `dabi_scene::instantiate_prefab` for the v1 instantiation rules
/// (all nodes appended, overrides address the first root's subtree).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct PrefabData {
    /// Prefab name (editor extraction uses the source node's name, or
    /// `"Prefab"` when the node is unnamed).
    pub name: String,
    /// The template scene cloned into an instance on instantiation.
    pub template: CanonicalScene,
}

/// A canonical imported scene: the importer-neutral output of an import.
///
/// Node `mesh` / `children` indices and mesh/material ordering are indices
/// into these vectors. There is no separate root list yet (Phase 1): every
/// node in `nodes` is part of the scene, in source order.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct CanonicalScene {
    /// Scene name (importer-chosen, e.g. `"glb_import"` for GLB imports).
    pub name: String,
    /// All scene nodes, in source order.
    pub nodes: Vec<NodeData>,
    /// All canonical meshes; node `mesh` indices refer here.
    pub meshes: Vec<MeshData>,
    /// All canonical materials, in source order.
    pub materials: Vec<MaterialData>,
    /// All canonical textures (ADR-0005); material `base_color_texture`
    /// indices refer here.
    #[serde(default)]
    pub textures: Vec<TextureData>,
    /// All canonical animation clips (ADR-0005).
    #[serde(default)]
    pub animations: Vec<AnimClip>,
    /// All canonical skins (ADR-0005 representation; execution deferred).
    #[serde(default)]
    pub skins: Vec<SkinData>,
    /// All canonical audio clips (ADR-0011; encoded bytes + header
    /// metadata, decoded at runtime by `dabi_audio`).
    #[serde(default)]
    pub audios: Vec<AudioData>,
    /// All canonical rigid-body definitions (physics slice; additive
    /// `#[serde(default)]` field: scene JSON written before this field
    /// existed loads with no bodies, i.e. no physics, exactly as
    /// before. Old binaries reading new JSON silently drop the field
    /// — the documented ADR-0005 downgrade behaviour, acceptable
    /// pre-1.0).
    #[serde(default)]
    pub bodies: Vec<BodyDef>,
    /// Prefab templates registered in this scene (prefab slice v1;
    /// additive `#[serde(default)]` field: scene JSON written before
    /// prefabs existed loads with no prefabs, exactly as before).
    /// Instance roots reference entries here via
    /// [`NodeData::prefab_source`].
    #[serde(default)]
    pub prefabs: Vec<PrefabData>,
}

/// Which node property an [`AnimChannel`] animates (ADR-0005; glTF paths).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AnimPath {
    /// Node translation values (`Vec<[f32; 3]>` outputs).
    Translation,
    /// Node rotation quaternions `(x, y, z, w)` (`Vec<[f32; 4]>` outputs).
    Rotation,
    /// Node scale values (`Vec<[f32; 3]>` outputs).
    Scale,
    /// Morph-target weights (`Vec<f32>` outputs); morphs not yet imported.
    Weights,
}

/// Sampler interpolation mode (ADR-0005; glTF values).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum Interpolation {
    /// Hold each value until the next keyframe.
    Step,
    /// Linear interpolation between keyframes.
    #[default]
    Linear,
    /// Cubic Hermite spline (glTF Appendix C in/value/out triples).
    CubicSpline,
}

/// Typed sampler outputs (ADR-0005): the variant must match the consuming
/// channel's [`AnimPath`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum AnimOutputs {
    /// Translation keyframe values.
    Translation(Vec<[f32; 3]>),
    /// Rotation quaternion keyframes `(x, y, z, w)`.
    Rotation(Vec<[f32; 4]>),
    /// Scale keyframe values.
    Scale(Vec<[f32; 3]>),
    /// Morph weight keyframe values (flattened per keyframe).
    Weights(Vec<f32>),
}

/// A timed keyframe sampler (ADR-0005): `times` ascending seconds,
/// `outputs` holding one value set per time (triples for `CubicSpline`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnimSampler {
    /// Keyframe times in seconds, ascending.
    pub times: Vec<f32>,
    /// Interpolation between keyframes.
    pub interpolation: Interpolation,
    /// Typed keyframe outputs.
    pub outputs: AnimOutputs,
}

/// Binds one sampler to a node property (ADR-0005).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnimChannel {
    /// Index into the owning scene's `nodes`.
    pub target_node: usize,
    /// Which node property is animated.
    pub path: AnimPath,
    /// Index into the owning clip's `samplers`.
    pub sampler: usize,
}

/// A canonical animation clip (ADR-0005; glTF-shaped channels/samplers).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct AnimClip {
    /// Clip name (empty when the source provides none).
    pub name: String,
    /// Channels binding samplers to node properties.
    pub channels: Vec<AnimChannel>,
    /// Keyframe samplers.
    pub samplers: Vec<AnimSampler>,
}

/// A canonical skin (ADR-0005 representation; skinning execution is
/// deferred — inverse bind matrices are stored in glTF MAT4 accessor
/// order, column-major, verbatim).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct SkinData {
    /// Skin name (empty when the source provides none).
    pub name: String,
    /// Joint node indices, in joint order.
    pub joints: Vec<usize>,
    /// Inverse bind matrices per joint, parallel to `joints`, in glTF
    /// MAT4 accessor order (column-major, stored verbatim by importers).
    pub inverse_bind_matrices: Vec<[f32; 16]>,
    /// Common-root node index, if known.
    pub skeleton: Option<usize>,
}

impl CanonicalScene {
    /// Number of meshes in the scene.
    #[inline]
    #[must_use]
    pub fn mesh_count(&self) -> usize {
        self.meshes.len()
    }

    /// Number of nodes in the scene.
    #[inline]
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Number of materials in the scene.
    #[inline]
    #[must_use]
    pub fn material_count(&self) -> usize {
        self.materials.len()
    }

    /// Total complete triangles across all meshes (sum of
    /// [`MeshData::triangle_count`]).
    pub fn triangle_count(&self) -> usize {
        self.meshes.iter().map(MeshData::triangle_count).sum()
    }

    /// Number of textures (ADR-0005).
    #[inline]
    #[must_use]
    pub fn texture_count(&self) -> usize {
        self.textures.len()
    }

    /// Number of animation clips (ADR-0005).
    #[inline]
    #[must_use]
    pub fn animation_count(&self) -> usize {
        self.animations.len()
    }

    /// Number of skins (ADR-0005).
    #[inline]
    #[must_use]
    pub fn skin_count(&self) -> usize {
        self.skins.len()
    }

    /// Number of audio clips (ADR-0011).
    #[inline]
    #[must_use]
    pub fn audio_count(&self) -> usize {
        self.audios.len()
    }

    /// Number of rigid-body definitions (physics slice).
    #[inline]
    #[must_use]
    pub fn body_count(&self) -> usize {
        self.bodies.len()
    }

    /// Number of registered prefab templates (prefab slice).
    #[inline]
    #[must_use]
    pub fn prefab_count(&self) -> usize {
        self.prefabs.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn material_default_is_opaque_white() {
        let material = MaterialData::default();
        assert_eq!(material.name, "");
        assert_eq!(material.base_color_factor, [1.0, 1.0, 1.0, 1.0]);
        // Canonical defaults (documented on MaterialData): dielectric
        // + fully rough, deliberately NOT the glTF metallic default.
        assert_eq!(material.metallic_factor, 0.0);
        assert_eq!(material.roughness_factor, 1.0);
        assert_eq!(material.base_color_texture, None);
    }

    #[test]
    fn node_default_is_identity_transform() {
        let node = NodeData::default();
        assert_eq!(node.name, "");
        assert_eq!(node.translation, [0.0, 0.0, 0.0]);
        assert_eq!(node.rotation_xyzw, [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(node.scale, [1.0, 1.0, 1.0]);
        assert_eq!(node.mesh, None);
        assert_eq!(node.skin, None);
        assert_eq!(node.children, Vec::<usize>::new());
        assert_eq!(node.prefab_source, None);
        assert_eq!(node.prefab_overrides, Vec::<PrefabOverride>::new());
    }

    #[test]
    fn mesh_default_is_empty_with_zero_bounds() {
        let mesh = MeshData::default();
        assert_eq!(mesh.name, "");
        assert_eq!(mesh.positions, Vec::<[f32; 3]>::new());
        assert_eq!(mesh.normals, Vec::<[f32; 3]>::new());
        assert_eq!(mesh.indices, Vec::<u32>::new());
        assert_eq!(mesh.bounds_min, [0.0, 0.0, 0.0]);
        assert_eq!(mesh.bounds_max, [0.0, 0.0, 0.0]);
        assert_eq!(mesh.triangle_count(), 0);
        assert_eq!(mesh.vertex_count(), 0);
    }

    #[test]
    fn bounds_of_known_points() {
        let points = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let (min, max) = MeshData::compute_bounds(&points);
        assert_eq!(min, [0.0, 0.0, 0.0]);
        assert_eq!(max, [1.0, 1.0, 0.0]);
        // Free function and associated function agree.
        assert_eq!(compute_bounds(&points), (min, max));
    }

    #[test]
    fn bounds_handle_negative_and_single_point() {
        let points = [[-2.0, 3.0, -1.0], [4.0, -5.0, 0.5], [0.0, 0.0, -7.0]];
        assert_eq!(
            MeshData::compute_bounds(&points),
            ([-2.0, -5.0, -7.0], [4.0, 3.0, 0.5])
        );
        assert_eq!(
            MeshData::compute_bounds(&[[1.5, -2.5, 3.5]]),
            ([1.5, -2.5, 3.5], [1.5, -2.5, 3.5])
        );
    }

    #[test]
    fn bounds_of_empty_are_zero() {
        let empty: [[f32; 3]; 0] = [];
        assert_eq!(
            MeshData::compute_bounds(&empty),
            ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        );
        assert_eq!(compute_bounds(&[]), ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]));
    }

    #[test]
    fn triangle_count_counts_complete_triples() {
        let mut mesh = MeshData::default();
        assert_eq!(mesh.triangle_count(), 0);
        mesh.indices = vec![0, 1, 2];
        assert_eq!(mesh.triangle_count(), 1);
        mesh.indices = vec![0, 1, 2, 2, 3, 0];
        assert_eq!(mesh.triangle_count(), 2);
        // Trailing incomplete triple is not counted (documented floor).
        mesh.indices.push(4);
        assert_eq!(mesh.triangle_count(), 2);
    }

    #[test]
    fn scene_counts_and_defaults() {
        let mut scene = CanonicalScene::default();
        assert_eq!(scene.name, "");
        assert_eq!(scene.mesh_count(), 0);
        assert_eq!(scene.node_count(), 0);
        assert_eq!(scene.material_count(), 0);
        assert_eq!(scene.triangle_count(), 0);

        scene.nodes.push(NodeData::default());
        let mesh = MeshData {
            indices: vec![0, 1, 2, 3, 4, 5],
            ..MeshData::default()
        };
        scene.meshes.push(mesh);
        scene.materials.push(MaterialData::default());

        assert_eq!(scene.node_count(), 1);
        assert_eq!(scene.mesh_count(), 1);
        assert_eq!(scene.material_count(), 1);
        assert_eq!(scene.triangle_count(), 2);
        assert_eq!(scene.texture_count(), 0);
        assert_eq!(scene.animation_count(), 0);
        assert_eq!(scene.skin_count(), 0);
        assert_eq!(scene.audio_count(), 0);
        assert_eq!(scene.body_count(), 0);
        assert_eq!(scene.bodies, Vec::<BodyDef>::new());
    }

    #[test]
    fn phase2_defaults_are_empty() {
        let mesh = MeshData::default();
        assert!(!mesh.has_uvs());
        assert_eq!(mesh.material, None);
        assert_eq!(MaterialData::default().base_color_texture, None);
        assert_eq!(ColorSpace::default(), ColorSpace::Unknown);
        assert_eq!(Interpolation::default(), Interpolation::Linear);
    }

    #[test]
    fn pre_phase2_json_still_loads() {
        // JSON written before the ADR-0005 fields existed (no uvs/material/
        // textures/animations/skins keys) must deserialize with defaults.
        let old_json = r#"{"name":"legacy","nodes":[],"meshes":[{"name":"m","positions":[[0.0,0.0,0.0]],"normals":[[0.0,0.0,1.0]],"indices":[0],"bounds_min":[0.0,0.0,0.0],"bounds_max":[0.0,0.0,0.0]}],"materials":[{"name":"red","base_color_factor":[1.0,0.0,0.0,1.0]}]}"#;
        let scene: CanonicalScene =
            serde_json::from_str(old_json).expect("legacy scene JSON must load");
        assert_eq!(scene.name, "legacy");
        assert_eq!(scene.meshes[0].uvs, Vec::<[f32; 2]>::new());
        assert_eq!(scene.meshes[0].material, None);
        assert_eq!(scene.materials[0].base_color_texture, None);
        // Pre-PBR material JSON (no metallic/roughness keys) loads with
        // the canonical dielectric-rough defaults (0.0 / 1.0), NOT the
        // glTF spec defaults (1.0 / 1.0): pre-PBR scenes were authored
        // lambert-dielectric and must keep that look (see MaterialData
        // docs). glTF imports fill absent fields with spec values in
        // dabi_import instead — serde defaults never see glTF JSON.
        assert_eq!(scene.materials[0].metallic_factor, 0.0);
        assert_eq!(scene.materials[0].roughness_factor, 1.0);
        assert_eq!(scene.textures, Vec::<TextureData>::new());
        assert_eq!(scene.animations, Vec::<AnimClip>::new());
        assert_eq!(scene.skins, Vec::<SkinData>::new());
        assert_eq!(scene.audios, Vec::<AudioData>::new());
        assert_eq!(scene.audio_count(), 0);
        // Pre-physics JSON (no `bodies` key) loads with no bodies:
        // the additive serde-default pattern keeps v1 loadable.
        assert_eq!(scene.bodies, Vec::<BodyDef>::new());
        assert_eq!(scene.body_count(), 0);
        // Pre-prefab JSON (no `prefabs` key) loads with no prefabs:
        // the additive serde-default pattern keeps v1 loadable.
        assert_eq!(scene.prefabs, Vec::<PrefabData>::new());
        assert_eq!(scene.prefab_count(), 0);
    }

    #[test]
    fn prefab_fields_roundtrip_nested_scene() {
        // A scene carrying a prefab whose template is itself a nested
        // scene, plus an instance root with overrides, roundtrips
        // exactly (including equality through the nested template).
        let mut template = CanonicalScene {
            name: "crate_template".to_owned(),
            ..CanonicalScene::default()
        };
        template.nodes.push(NodeData {
            name: "crate".to_owned(),
            translation: [1.0, 2.0, 3.0],
            children: vec![1],
            ..NodeData::default()
        });
        template.nodes.push(NodeData {
            name: "lid".to_owned(),
            ..NodeData::default()
        });
        let prefab = PrefabData {
            name: "crate".to_owned(),
            template,
        };
        let mut scene = CanonicalScene::default();
        scene.prefabs.push(prefab);
        scene.nodes.push(NodeData {
            name: "instance".to_owned(),
            prefab_source: Some(0),
            prefab_overrides: vec![
                PrefabOverride {
                    path: Vec::new(),
                    value: PrefabOverrideValue::Translation([4.0, 5.0, 6.0]),
                },
                PrefabOverride {
                    path: vec![0],
                    value: PrefabOverrideValue::Rotation([0.0, 0.0, 0.0, 1.0]),
                },
                PrefabOverride {
                    path: vec![0],
                    value: PrefabOverrideValue::Scale([2.0, 2.0, 2.0]),
                },
            ],
            ..NodeData::default()
        });
        assert_eq!(scene.prefab_count(), 1);
        let text = serde_json::to_string(&scene).expect("serialize");
        let back: CanonicalScene = serde_json::from_str(&text).expect("deserialize");
        assert_eq!(back, scene);
        assert_eq!(back.prefabs[0].template.nodes[1].name, "lid");
        assert_eq!(back.nodes[0].prefab_source, Some(0));
        assert_eq!(back.nodes[0].prefab_overrides.len(), 3);

        // Legacy node JSON without prefab keys loads with defaults.
        let legacy_node = r#"{"name":"old","translation":[0.0,0.0,0.0],"rotation_xyzw":[0.0,0.0,0.0,1.0],"scale":[1.0,1.0,1.0],"mesh":null,"skin":null,"children":[]}"#;
        let node: NodeData = serde_json::from_str(legacy_node).expect("legacy node loads");
        assert_eq!(node.prefab_source, None);
        assert_eq!(node.prefab_overrides, Vec::<PrefabOverride>::new());
    }

    #[test]
    fn node_json_without_skin_loads_none_and_skin_roundtrips() {
        // Node JSON written before `NodeData.skin` existed (no `skin` key)
        // must load with `skin: None` (additive serde-default field).
        let old_node_json = r#"{"name":"legacy-node","translation":[1.0,2.0,3.0],"rotation_xyzw":[0.0,0.0,0.0,1.0],"scale":[1.0,1.0,1.0],"mesh":0,"children":[1]}"#;
        let node: NodeData =
            serde_json::from_str(old_node_json).expect("legacy node JSON must load");
        assert_eq!(node.name, "legacy-node");
        assert_eq!(node.mesh, Some(0));
        assert_eq!(node.skin, None);
        assert_eq!(node.children, vec![1]);

        let mut with_skin = node.clone();
        with_skin.skin = Some(2);
        let text = serde_json::to_string(&with_skin).expect("serialize");
        let back: NodeData = serde_json::from_str(&text).expect("deserialize");
        assert_eq!(back, with_skin);
        assert_eq!(back.skin, Some(2));
    }

    #[test]
    fn phase2_fields_roundtrip() {
        let mut scene = CanonicalScene::default();
        scene.textures.push(TextureData {
            name: "base".into(),
            source: TextureSource::Embedded {
                bytes: vec![137, 80, 78, 71],
                mime: Some("image/png".into()),
            },
            width: None,
            height: None,
            color_space: ColorSpace::SRgb,
        });
        scene.materials.push(MaterialData {
            base_color_texture: Some(0),
            metallic_factor: 0.25,
            roughness_factor: 0.75,
            ..MaterialData::default()
        });
        let mesh = MeshData {
            uvs: vec![[0.0, 0.0]],
            material: Some(0),
            ..MeshData::default()
        };
        scene.meshes.push(mesh);
        let text = serde_json::to_string(&scene).expect("serialize");
        let back: CanonicalScene = serde_json::from_str(&text).expect("deserialize");
        assert_eq!(back, scene);
    }

    #[test]
    fn audio_fields_roundtrip_both_source_variants() {
        let mut scene = CanonicalScene::default();
        scene.audios.push(AudioData {
            name: "tone".into(),
            source: AudioSource::Embedded {
                bytes: vec![82, 73, 70, 70, 36, 0, 0, 0],
                mime: Some("audio/wav".into()),
            },
            sample_rate: Some(22050),
            channels: Some(1),
            duration_secs: Some(0.5),
        });
        scene.audios.push(AudioData {
            name: String::new(),
            source: AudioSource::External {
                relative_path: "audio/click.wav".into(),
            },
            sample_rate: None,
            channels: None,
            duration_secs: None,
        });
        assert_eq!(scene.audio_count(), 2);
        let text = serde_json::to_string(&scene).expect("serialize");
        let back: CanonicalScene = serde_json::from_str(&text).expect("deserialize");
        assert_eq!(back, scene);
        assert_eq!(back.audio_count(), 2);
    }

    #[test]
    fn body_defs_roundtrip_both_shapes() {
        let mut scene = CanonicalScene::default();
        scene.bodies.push(BodyDef {
            node: 0,
            kind: BodyKindData::Static,
            shape: ShapeData::Cuboid {
                half_extents: [1.0, 0.5, 2.0],
            },
            ccd: false,
        });
        scene.bodies.push(BodyDef {
            node: 3,
            kind: BodyKindData::Dynamic,
            shape: ShapeData::Ball { radius: 0.25 },
            ccd: true,
        });
        assert_eq!(scene.body_count(), 2);
        let text = serde_json::to_string(&scene).expect("serialize");
        let back: CanonicalScene = serde_json::from_str(&text).expect("deserialize");
        assert_eq!(back, scene);
        assert_eq!(back.bodies[0].kind, BodyKindData::Static);
        assert_eq!(
            back.bodies[0].shape,
            ShapeData::Cuboid {
                half_extents: [1.0, 0.5, 2.0]
            }
        );
        assert_eq!(back.bodies[1].kind, BodyKindData::Dynamic);
        assert_eq!(back.bodies[1].shape, ShapeData::Ball { radius: 0.25 });
        assert!(back.bodies[1].ccd);
    }
}
