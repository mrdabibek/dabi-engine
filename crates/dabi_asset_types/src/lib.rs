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
//! # Scope (Phase 1)
//!
//! This slice represents nodes, meshes (positions / normals / indices), and
//! material base-color factors. Textures, skins, animations, morph targets,
//! cameras, and lights are not represented yet; importers must report such
//! source data as diagnostics rather than silently dropping it (spec §6.3).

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
}

/// A canonical material: only the glTF-style PBR base-color factor is
/// represented in this Phase 1 slice. Maps not yet represented (metallic /
/// roughness factors and textures from the source) are reported by importers
/// as diagnostics rather than silently dropped, per spec §6.3 fidelity rules.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaterialData {
    /// Material name (empty when the source provides none).
    pub name: String,
    /// Linear RGBA base-color factor, components expected in `0.0..=1.0`.
    pub base_color_factor: [f32; 4],
}

impl Default for MaterialData {
    /// Default material: empty name, opaque white `(1, 1, 1, 1)`.
    fn default() -> Self {
        Self {
            name: String::new(),
            base_color_factor: [1.0, 1.0, 1.0, 1.0],
        }
    }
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
    /// Indices into the scene's `nodes` for child nodes, in source order.
    pub children: Vec<usize>,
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
            children: Vec::new(),
        }
    }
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn material_default_is_opaque_white() {
        let material = MaterialData::default();
        assert_eq!(material.name, "");
        assert_eq!(material.base_color_factor, [1.0, 1.0, 1.0, 1.0]);
    }

    #[test]
    fn node_default_is_identity_transform() {
        let node = NodeData::default();
        assert_eq!(node.name, "");
        assert_eq!(node.translation, [0.0, 0.0, 0.0]);
        assert_eq!(node.rotation_xyzw, [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(node.scale, [1.0, 1.0, 1.0]);
        assert_eq!(node.mesh, None);
        assert_eq!(node.children, Vec::<usize>::new());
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
    }
}
