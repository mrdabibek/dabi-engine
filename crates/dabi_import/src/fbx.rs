//! FBX import via the official `ufbx` crate's safe wrappers.
//!
//! The loader is `ufbx = "=0.11.7"` pinned in the workspace root (it bundles
//! the ufbx C 0.24.0 sources and builds them with `cc`; see
//! `docs/research/fbx-ufbx-probe.md`). This module calls only safe wrappers
//! (`load_memory`, `triangulate_face_vec`, plain field access) and never the
//! `*_raw` unsafe functions, so the crate-level `#![forbid(unsafe_code)]`
//! holds. Everything is copied out of the `ufbx::SceneRoot` into owned
//! canonical data before the scene root is dropped; no reference into the
//! loaded scene escapes.

use std::collections::HashMap;

use dabi_asset_types::{
    CanonicalScene, ColorSpace, MaterialData, MeshData, NodeData, SkinData, TextureData,
    TextureSource, compute_bounds,
};

use crate::{ImportError, ImportOutcome, ImportReport};

/// Scene name assigned to every FBX import.
pub const FBX_SCENE_NAME: &str = "fbx_import";

/// Maximum embedded texture bytes copied out of the loaded scene per
/// texture (64 MiB). ufbx has already loaded the whole source file into
/// memory, so this bounds only the growth of the *canonical* scene when
/// embedded blobs are copied out: a texture whose `content` blob exceeds
/// the cap is skipped with a diagnostic (and materials referencing it
/// resolve to no texture) instead of being copied.
const MAX_EMBEDDED_TEXTURE_BYTES: usize = 64 * 1024 * 1024;

/// Imports an in-memory FBX file (binary or ASCII) into canonical Dabi
/// scene data via the pinned `ufbx` crate.
///
/// # Loader options and space conversion (measured, not assumed)
///
/// * `target_axes` is set to right-handed Y-up (`right = +X`, `up = +Y`,
///   `front = +Z`; `front` is the opposite of forward, so forward is `-Z`),
///   matching the Dabi convention, and `target_unit_meters = 1.0`.
/// * `space_conversion = AdjustTransforms`: ufbx folds the axis rotation
///   and the unit ratio into the top-level nodes' `local_transform` (via
///   its adjust transforms) and leaves mesh geometry in source units.
///   Measured on `fixtures/fbx/cube.fbx` (Blender 5.3.0 export): the file
///   declares `unit_meters = 0.01` with vertex positions already in meters
///   (extent 2.0) and a node scale of 100 compensating the centimeter
///   units. With these options the top node scale folds to 1.0
///   (100 × 0.01), canonical mesh bounds stay extent 2.0, and the composed
///   world extent is 2.0 m. (`ModifyGeometry` was probed and rejected for
///   this slice: it additionally scales the geometry by the 0.01 ratio,
///   giving mesh bounds of 0.02 for Blender-style files whose vertices are
///   already in meters while the node scale still carries the 100×
///   compensation.) A diagnostic records the conversion whenever the
///   source unit or axes differ from the target.
/// * `load_external_files = false` (the default, set explicitly): the
///   importer never touches the filesystem; external texture references
///   are recorded by `relative_filename` path only (see Textures below)
///   and never read. `generate_missing_normals = false` likewise keeps
///   missing mesh normals detectable (zero normals plus a diagnostic).
/// * All other options stay at ufbx defaults — notably
///   `GeometryTransformHandling::Preserve`,
///   `InheritModeHandling::Preserve`, and `PivotHandling::Retain`
///   (`local_transform` already has pivots baked in by ufbx). Nodes with
///   geometry transforms or non-normal inherit modes are counted into
///   diagnostics because canonical node TRS cannot represent them.
///
/// # Translation
///
/// * Meshes: canonical vertices are deduplicated per corner by
///   `(position value index, normal value index, UV value index)`,
///   mirroring the OBJ importer. This preserves split normals (e.g. cube
///   face normals) and split UV seams while sharing identical corners:
///   two corners with the same position and normal but different UVs are
///   distinct canonical vertices. UVs come from the first ufbx UV set
///   (`uv_sets[0].vertex_uv`, which ufbx documents as holding the same
///   data as the mesh-level `vertex_uv` shortcut; that shortcut is the
///   fallback when the set list is empty) and are stored parallel to
///   `positions`; a mesh without a UV set gets an empty `uvs`. Meshes
///   with more than one UV set contribute to one aggregated
///   `multiple UV sets; only set 0 imported` diagnostic. Faces are
///   triangulated with the crate's safe `triangulate_face_vec`; faces
///   with fewer than 3 corners are skipped with an aggregated
///   diagnostic. A mesh without vertex positions, or with no corners at
///   all, is omitted with a diagnostic. Non-finite positions, normals,
///   or UVs after copy-out are a hard [`ImportError::InvalidFbxMesh`]
///   error.
/// * Nodes: the full ufbx node list (including the synthetic root node) is
///   imported in order, with `local_transform` decomposed into canonical
///   TRS (quaternions renormalized; a degenerate/non-finite quaternion
///   falls back to identity with an aggregated diagnostic). Children and
///   mesh references are resolved by identity against the scene lists.
/// * Materials: the base color comes from `pbr.base_color` (multiplied by
///   the `pbr.base_factor` scalar when present), falling back to
///   `fbx.diffuse_color` × `fbx.diffuse_factor`, then to opaque white with
///   a per-material diagnostic. A readable color must be finite and within
///   `0.0..=1.0`, matching the GLB importer policy.
/// * Mesh material binding: `MeshData::material` is the first material in
///   the mesh's ufbx `materials` list that resolves (by pointer identity)
///   to a scene material. A mesh referencing several distinct materials
///   is bound to the first resolved one with an aggregated diagnostic;
///   per-instance node material lists that resolve differently from the
///   bound mesh material cannot be represented on a shared canonical
///   mesh and are likewise diagnosed (aggregated). Unresolvable mesh
///   materials leave `material` unset, also with a diagnostic.
/// * Textures (ADR-0005): embedded textures are copied out of
///   `Texture.content` (a `Blob` dereferencing to `[u8]`) while the
///   `SceneRoot` lives, capped per texture at
///   [`MAX_EMBEDDED_TEXTURE_BYTES`]; width/height stay `None` (ufbx
///   exposes no dims) and `color_space` is `Unknown` (FBX does not label
///   maps). The MIME type is sniffed from the PNG/JPEG magic prefix, or
///   left `None`. File textures without embedded content are recorded
///   as `External` by path and never read, with one aggregated
///   diagnostic; textures that are neither (layered/procedural/shader
///   kinds, or file textures with no path) are skipped with an
///   aggregated diagnostic. A material's `base_color_texture` resolves
///   `pbr.base_color.texture` by identity against the scene textures;
///   a reference that was not imported is diagnosed and left unset.
/// * Skins: each mesh binds the first ufbx `SkinDeformer` with clusters
///   in its `skin_deformers` list (a diagnostic fires when a mesh has
///   more than one such deformer). One canonical [`SkinData`] is created
///   per distinct bound deformer, shared by meshes binding the same
///   deformer: its `joints` are the cluster bone nodes resolved by
///   pointer identity against the scene node list (the same identity
///   mapping as node children), in cluster order, and each
///   `inverse_bind_matrices` entry is the cluster's `geometry_to_bone`
///   matrix (the binding matrix from local mesh vertices to the bone —
///   ufbx documents it in preference to `bind_to_world` /
///   `mesh_node_to_bone`). ufbx `Matrix` stores four 3-component columns
///   (`cols[0..2]` are the X/Y/Z basis vectors, `cols[3]` the
///   translation; the homogeneous row is implicit), so conversion to
///   the canonical glTF column-major `[f32; 16]` inserts a zero into
///   each column and appends the homogeneous `1` — see
///   `matrix_to_column_major`. Clusters whose bone node does not
///   resolve against the scene node list are dropped (with their
///   weights) under aggregated diagnostics, and the remaining clusters
///   are renumbered contiguously. Per-vertex influences come from the
///   deformer's `SkinVertex`/`SkinWeight` chains indexed by logical
///   vertex (`vertex_position` value index, which ufbx guarantees is
///   unique per logical vertex): influences are sorted by descending
///   weight, truncated to the 4 strongest WITHOUT renormalization
///   (stored verbatim, trimmed; a diagnostic fires per affected vertex
///   row), and padded with joint `0` / weight `0.0`. `joint_indices`
///   values are cluster slots in the bound skin (matching `joints`
///   order), so they are below `skin.joints.len()` by construction.
///   `skeleton` stays `None`: FBX clusters carry no explicit common
///   root and none is inferred in this slice. Canonical `MeshData` has
///   no mesh→skin link (nor does `NodeData` carry a skin reference), so
///   with several distinct skins a consumer cannot tell from a mesh
///   alone which skin its cluster-local joint indices belong to; skins
///   are recorded in first-binding order. Non-linear skinning methods
///   (rigid / dual-quaternion / blended) are recorded as the same
///   linear weights + bind matrices under a diagnostic; skinning is
///   not executed.
///
/// Everything else the loader exposes — animation stacks, blend
/// deformers, lights, cameras — is reported as an aggregated diagnostic
/// with counts and is not imported in this slice.
///
/// # Errors
///
/// Any loader rejection (garbage, truncated, or empty input included)
/// returns [`ImportError::FbxLoadFailed`] carrying the loader's error
/// description. Copied-out data that fails validation returns
/// [`ImportError::InvalidFbxMesh`].
pub fn import_fbx(bytes: &[u8]) -> Result<ImportOutcome, ImportError> {
    let scene_root = load_fbx_scene(bytes)?;
    let scene = &*scene_root;

    let mut diagnostics = Vec::new();
    note_space_conversion(scene, &mut diagnostics);
    note_loader_warnings(scene, &mut diagnostics);

    // Textures first: materials reference them by identity, and the
    // material↔mesh binding below needs the scene material identities.
    let (textures, canonical_texture_by_scene) = convert_textures(scene, &mut diagnostics);
    let materials = convert_materials(scene, &canonical_texture_by_scene, &mut diagnostics);
    let scene_materials: Vec<&ufbx::Material> =
        scene.materials.iter().map(|material| &**material).collect();

    let mut mesh_counters = MeshCounters::default();
    let mut meshes = Vec::new();
    let mut skins: Vec<SkinData> = Vec::new();
    // Deformer identity -> (canonical skin index, cluster->joint-slot map),
    // so meshes sharing one deformer share one canonical skin.
    let mut skin_registry: SkinRegistry<'_> = Vec::new();
    let scene_node_refs: Vec<&ufbx::Node> =
        scene.nodes.iter().map(|node_ref| &**node_ref).collect();
    let mut canonical_mesh_by_scene: Vec<Option<usize>> = Vec::with_capacity(scene.meshes.count);
    for (mesh_index, mesh) in scene.meshes.iter().enumerate() {
        match convert_mesh(
            mesh,
            mesh_index,
            &scene_materials,
            &scene_node_refs,
            &mut skins,
            &mut skin_registry,
            &mut mesh_counters,
        )? {
            Some(data) => {
                canonical_mesh_by_scene.push(Some(meshes.len()));
                meshes.push(data);
            }
            None => canonical_mesh_by_scene.push(None),
        }
    }
    mesh_counters.push_diagnostics(&mut diagnostics);

    let mut node_counters = NodeCounters::default();
    let nodes = convert_nodes(
        scene,
        &canonical_mesh_by_scene,
        &scene_materials,
        &mut node_counters,
    )?;
    node_counters.push_diagnostics(&mut diagnostics);

    note_unsupported_scene_features(scene, &mut diagnostics);

    let scene_out = CanonicalScene {
        prefabs: Vec::new(),
        name: FBX_SCENE_NAME.to_owned(),
        nodes,
        meshes,
        materials,
        textures,
        animations: Vec::new(),
        skins,
        audios: Vec::new(),
        bodies: Vec::new(),
    };
    let report = ImportReport {
        mesh_count: scene_out.mesh_count(),
        node_count: scene_out.node_count(),
        triangle_count: scene_out.triangle_count(),
        vertex_count: scene_out.meshes.iter().map(MeshData::vertex_count).sum(),
        diagnostics,
    };
    Ok(ImportOutcome {
        scene: scene_out,
        report,
    })
}

/// Loads `bytes` through the safe `ufbx::load_memory` wrapper with the
/// loader options documented on [`import_fbx`].
fn load_fbx_scene(bytes: &[u8]) -> Result<ufbx::SceneRoot, ImportError> {
    // Dabi target space: right-handed, Y-up, `-Z` forward, meters.
    // (`front` is the opposite of forward, hence `+Z` here.) This is the
    // same mapping as ufbx's own `ufbx_axes_right_handed_y_up` constant,
    // spelled out so the convention is visible at the call site. Every
    // other option stays at its ufbx default.
    let opts = ufbx::LoadOpts {
        target_axes: ufbx::CoordinateAxes {
            right: ufbx::CoordinateAxis::PositiveX,
            up: ufbx::CoordinateAxis::PositiveY,
            front: ufbx::CoordinateAxis::PositiveZ,
        },
        target_unit_meters: 1.0,
        space_conversion: ufbx::SpaceConversion::AdjustTransforms,
        load_external_files: false,
        generate_missing_normals: false,
        ..ufbx::LoadOpts::default()
    };
    ufbx::load_memory(bytes, opts).map_err(|error| {
        let description: &str = error.description.as_ref();
        if description.is_empty() {
            ImportError::FbxLoadFailed(format!("{:?}", error.type_))
        } else {
            ImportError::FbxLoadFailed(description.to_owned())
        }
    })
}

/// Records one diagnostic when the source axes or unit differ from the
/// Dabi target the loader options convert to.
fn note_space_conversion(scene: &ufbx::Scene, diagnostics: &mut Vec<String>) {
    let axes = &scene.settings.axes;
    let axes_differ = axes.right != ufbx::CoordinateAxis::PositiveX
        || axes.up != ufbx::CoordinateAxis::PositiveY
        || axes.front != ufbx::CoordinateAxis::PositiveZ;
    let unit = scene.settings.unit_meters;
    let unit_differs = unit.is_finite() && (unit - 1.0).abs() > f64::EPSILON;
    if axes_differ || unit_differs {
        diagnostics.push(format!(
            "fbx space conversion applied (AdjustTransforms): source axes \
             right={:?} up={:?} front={:?} and unit_meters={unit} converted to \
             RH Y-up (+X/+Y/+Z front) with 1.0 m units",
            axes.right, axes.up, axes.front
        ));
    }
}

/// Records ufbx load warnings (loader-side, non-fatal) as one diagnostic.
fn note_loader_warnings(scene: &ufbx::Scene, diagnostics: &mut Vec<String>) {
    let occurrences: usize = scene
        .metadata
        .warnings
        .iter()
        .map(|warning| warning.count)
        .sum();
    if occurrences > 0 {
        diagnostics.push(format!(
            "ufbx reported {occurrences} warning(s) while loading this file"
        ));
    }
}

/// Aggregated mesh-conversion counters, flushed as diagnostics afterwards.
#[derive(Debug, Default)]
struct MeshCounters {
    meshes_without_positions: usize,
    empty_meshes: usize,
    missing_normal_meshes: usize,
    multiple_uv_set_meshes: usize,
    multiple_material_meshes: usize,
    unresolved_material_meshes: usize,
    reversed_winding_meshes: usize,
    degenerate_faces: usize,
    multiple_skin_meshes: usize,
    clusterless_skin_meshes: usize,
    nonlinear_skin_meshes: usize,
    truncated_skin_vertices: usize,
    dropped_skin_clusters: usize,
    dropped_skin_weights: usize,
}

impl MeshCounters {
    fn push_diagnostics(&self, diagnostics: &mut Vec<String>) {
        if self.meshes_without_positions > 0 {
            diagnostics.push(format!(
                "meshes without vertex positions omitted ({} mesh(es))",
                self.meshes_without_positions
            ));
        }
        if self.empty_meshes > 0 {
            diagnostics.push(format!(
                "empty meshes omitted ({} mesh(es))",
                self.empty_meshes
            ));
        }
        if self.missing_normal_meshes > 0 {
            diagnostics.push(format!(
                "missing vertex normals in {} mesh(es); zero normals substituted",
                self.missing_normal_meshes
            ));
        }
        if self.multiple_uv_set_meshes > 0 {
            diagnostics.push("multiple UV sets; only set 0 imported".to_owned());
        }
        if self.multiple_material_meshes > 0 {
            diagnostics.push(format!(
                "meshes with multiple materials are bound to the first resolved material only ({} mesh(es))",
                self.multiple_material_meshes
            ));
        }
        if self.unresolved_material_meshes > 0 {
            diagnostics.push(format!(
                "mesh materials not found in the scene material list were not bound ({} mesh(es))",
                self.unresolved_material_meshes
            ));
        }
        if self.reversed_winding_meshes > 0 {
            diagnostics.push(format!(
                "meshes with reversed winding imported as-is ({} mesh(es))",
                self.reversed_winding_meshes
            ));
        }
        if self.degenerate_faces > 0 {
            diagnostics.push(format!(
                "degenerate faces with fewer than 3 vertices skipped ({} face(s))",
                self.degenerate_faces
            ));
        }
        if self.multiple_skin_meshes > 0 {
            diagnostics.push(format!(
                "meshes with multiple skin deformers are bound to the first skin deformer with clusters only ({} mesh(es))",
                self.multiple_skin_meshes
            ));
        }
        if self.clusterless_skin_meshes > 0 {
            diagnostics.push(format!(
                "skin deformers without clusters are not imported ({} mesh(es))",
                self.clusterless_skin_meshes
            ));
        }
        if self.nonlinear_skin_meshes > 0 {
            diagnostics.push(format!(
                "non-linear FBX skinning methods are recorded as linear weights and inverse bind matrices; skinning execution is not performed ({} mesh(es))",
                self.nonlinear_skin_meshes
            ));
        }
        if self.truncated_skin_vertices > 0 {
            diagnostics.push(format!(
                "skin weights truncated to the 4 strongest influences per vertex without renormalization ({} vertex row(s))",
                self.truncated_skin_vertices
            ));
        }
        if self.dropped_skin_clusters > 0 {
            diagnostics.push(format!(
                "skin clusters without a corresponding scene bone node were dropped ({} cluster(s))",
                self.dropped_skin_clusters
            ));
        }
        if self.dropped_skin_weights > 0 {
            diagnostics.push(format!(
                "skin weights referencing dropped skin clusters were dropped ({} weight(s))",
                self.dropped_skin_weights
            ));
        }
    }
}

/// Aggregated node-conversion counters, flushed as diagnostics afterwards.
#[derive(Debug, Default)]
struct NodeCounters {
    invalid_quaternions: usize,
    geometry_transform_nodes: usize,
    non_normal_inherit_nodes: usize,
    unresolved_children: usize,
    differing_node_materials: usize,
}

impl NodeCounters {
    fn push_diagnostics(&self, diagnostics: &mut Vec<String>) {
        if self.invalid_quaternions > 0 {
            diagnostics.push(format!(
                "nodes with invalid rotation quaternions imported with identity rotation ({} node(s))",
                self.invalid_quaternions
            ));
        }
        if self.geometry_transform_nodes > 0 {
            diagnostics.push(format!(
                "geometry transforms are not applied in this slice ({} node(s) have one)",
                self.geometry_transform_nodes
            ));
        }
        if self.non_normal_inherit_nodes > 0 {
            diagnostics.push(format!(
                "non-normal transform inherit modes are not represented ({} node(s))",
                self.non_normal_inherit_nodes
            ));
        }
        if self.unresolved_children > 0 {
            diagnostics.push(format!(
                "node children not found in the scene node list were dropped ({} reference(s))",
                self.unresolved_children
            ));
        }
        if self.differing_node_materials > 0 {
            diagnostics.push(format!(
                "node material assignments differing from the bound mesh material are not represented ({} node(s))",
                self.differing_node_materials
            ));
        }
    }
}

/// Skin deformer identity -> (canonical skin index, cluster->joint-slot
/// map) registry, shared across meshes in one import.
type SkinRegistry<'a> = Vec<(&'a ufbx::SkinDeformer, usize, Vec<Option<usize>>)>;

/// Per-vertex skin arrays for one mesh: (joint indices, joint weights).
type SkinWeights = (Vec<[u16; 4]>, Vec<[f32; 4]>);

/// One canonical skin plus its cluster->joint-slot map.
type CanonicalSkin = (SkinData, Vec<Option<usize>>);

/// Converts one ufbx mesh, or returns `None` (with a counter bumped) when
/// the mesh carries no usable geometry.
fn convert_mesh<'a>(
    mesh: &'a ufbx::Mesh,
    mesh_index: usize,
    scene_materials: &[&ufbx::Material],
    scene_node_refs: &[&ufbx::Node],
    skins: &mut Vec<SkinData>,
    skin_registry: &mut SkinRegistry<'a>,
    counters: &mut MeshCounters,
) -> Result<Option<MeshData>, ImportError> {
    let raw_name: &str = mesh.element.name.as_ref();
    if !mesh.vertex_position.exists {
        counters.meshes_without_positions += 1;
        return Ok(None);
    }
    if mesh.num_indices == 0 {
        counters.empty_meshes += 1;
        return Ok(None);
    }
    let has_normals = mesh.vertex_normal.exists;
    if !has_normals {
        counters.missing_normal_meshes += 1;
    }
    if mesh.uv_sets.count > 1 {
        counters.multiple_uv_set_meshes += 1;
    }
    if mesh.reversed_winding {
        counters.reversed_winding_meshes += 1;
    }

    let name = if raw_name.is_empty() {
        format!("mesh{mesh_index}")
    } else {
        raw_name.to_owned()
    };

    let (positions, normals, uvs, corner_canonical, source_vertices) =
        build_canonical_vertices(mesh, &name, has_normals)?;
    let indices = triangulate_mesh(mesh, &name, &corner_canonical, counters)?;
    let material = resolve_mesh_material(mesh, scene_materials, counters);
    let (joint_indices, joint_weights) = convert_mesh_skin(
        mesh,
        &name,
        &source_vertices,
        scene_node_refs,
        skins,
        skin_registry,
        counters,
    )?;

    let (bounds_min, bounds_max) = compute_bounds(&positions);
    Ok(Some(MeshData {
        name,
        positions,
        normals,
        indices,
        bounds_min,
        bounds_max,
        uvs,
        material,
        joint_indices,
        joint_weights,
    }))
}

/// Resolves a mesh's canonical material: the first entry of the mesh's
/// ufbx `materials` list that resolves by pointer identity to a scene
/// material. Bumps the multiple/unresolved counters when the list names
/// several distinct materials or none that resolves.
fn resolve_mesh_material(
    mesh: &ufbx::Mesh,
    scene_materials: &[&ufbx::Material],
    counters: &mut MeshCounters,
) -> Option<usize> {
    if mesh.materials.count == 0 {
        return None;
    }
    let mut first: Option<usize> = None;
    let mut has_multiple_distinct = false;
    for material_ref in mesh.materials.iter() {
        // `RefList::iter` yields `&Ref<T>` (slice Deref); deref to the
        // `&T` identity used for `ptr::eq`, as in `convert_nodes`.
        let material_ref: &ufbx::Material = material_ref;
        let Some(index) = scene_materials
            .iter()
            .position(|candidate| std::ptr::eq(*candidate, material_ref))
        else {
            continue;
        };
        match first {
            None => first = Some(index),
            Some(existing) if existing != index => has_multiple_distinct = true,
            Some(_) => {}
        }
    }
    if first.is_none() {
        counters.unresolved_material_meshes += 1;
    }
    if has_multiple_distinct {
        counters.multiple_material_meshes += 1;
    }
    first
}

/// First material in `candidates` resolving by pointer identity to a
/// scene material (pure helper for the node-material comparison). The
/// iterator items are `&Ref<Material>` because `RefList::iter` goes
/// through the slice `Deref` (see `convert_nodes`).
fn first_resolved_material<'m>(
    mut candidates: impl Iterator<Item = &'m ufbx::Ref<ufbx::Material>>,
    scene_materials: &[&ufbx::Material],
) -> Option<usize> {
    candidates.find_map(|material_ref| {
        let material_ref: &ufbx::Material = material_ref;
        scene_materials
            .iter()
            .position(|candidate| std::ptr::eq(*candidate, material_ref))
    })
}

/// Binds a mesh's first skin deformer with clusters and converts its
/// per-vertex weights, returning empty arrays when the mesh is not
/// skinned (no deformers, only clusterless deformers, or every cluster
/// dropped for lack of a resolvable bone node). See the module docs for
/// the full policy: descending-weight order, top-4 truncation without
/// renormalization, zero padding, and cluster-local joint indices.
#[allow(clippy::too_many_arguments)]
fn convert_mesh_skin<'a>(
    mesh: &'a ufbx::Mesh,
    mesh_name: &str,
    source_vertices: &[u32],
    scene_node_refs: &[&ufbx::Node],
    skins: &mut Vec<SkinData>,
    skin_registry: &mut SkinRegistry<'a>,
    counters: &mut MeshCounters,
) -> Result<SkinWeights, ImportError> {
    if mesh.skin_deformers.count == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let deformers: Vec<&ufbx::SkinDeformer> = mesh
        .skin_deformers
        .iter()
        .map(|deformer_ref| {
            let deformer: &ufbx::SkinDeformer = deformer_ref;
            deformer
        })
        .collect();
    let with_clusters: Vec<&ufbx::SkinDeformer> = deformers
        .iter()
        .copied()
        .filter(|deformer| deformer.clusters.count > 0)
        .collect();
    if with_clusters.is_empty() {
        counters.clusterless_skin_meshes += 1;
        return Ok((Vec::new(), Vec::new()));
    }
    if with_clusters.len() > 1 {
        counters.multiple_skin_meshes += 1;
    }
    let chosen = with_clusters[0];
    if chosen.skinning_method != ufbx::SkinningMethod::Linear {
        counters.nonlinear_skin_meshes += 1;
    }
    let cluster_map: Vec<Option<usize>> = if let Some((_, _, existing_map)) = skin_registry
        .iter()
        .find(|(candidate, _, _)| std::ptr::eq(*candidate, chosen))
    {
        existing_map.clone()
    } else {
        let Some((skin, map)) =
            canonical_skin_for_deformer(chosen, mesh_name, scene_node_refs, counters)?
        else {
            return Ok((Vec::new(), Vec::new()));
        };
        skins.push(skin);
        skin_registry.push((chosen, skins.len() - 1, map.clone()));
        map
    };

    let mut joint_indices: Vec<[u16; 4]> = Vec::with_capacity(source_vertices.len());
    let mut joint_weights: Vec<[f32; 4]> = Vec::with_capacity(source_vertices.len());
    for &logical_vertex in source_vertices {
        let mut influences: Vec<(u16, f32)> = Vec::new();
        let logical = usize::try_from(logical_vertex).unwrap_or(usize::MAX);
        if let Some(skin_vertex) = chosen.vertices.get(logical).copied() {
            let begin = usize::try_from(skin_vertex.weight_begin).unwrap_or(usize::MAX);
            let num = usize::try_from(skin_vertex.num_weights).unwrap_or(usize::MAX);
            let end = begin
                .checked_add(num)
                .ok_or_else(|| invalid_mesh(mesh_name, "skin weight range out of bounds"))?;
            let weights = chosen
                .weights
                .get(begin..end)
                .ok_or_else(|| invalid_mesh(mesh_name, "skin weight range out of bounds"))?;
            for weight in weights {
                let cluster_index = usize::try_from(weight.cluster_index).unwrap_or(usize::MAX);
                let Some(&slot) = cluster_map.get(cluster_index) else {
                    return Err(invalid_mesh(
                        mesh_name,
                        "skin weight cluster index out of bounds",
                    ));
                };
                let Some(slot) = slot else {
                    counters.dropped_skin_weights += 1;
                    continue;
                };
                let value = real_to_f32(weight.weight)
                    .ok_or_else(|| invalid_mesh(mesh_name, "non-finite skin weight"))?;
                let slot_u16 = u16::try_from(slot)
                    .map_err(|_| invalid_mesh(mesh_name, "skin joint count exceeds u16 range"))?;
                influences.push((slot_u16, value));
            }
        }
        let (joints, weights_row, truncated) = top4_influences(influences);
        if truncated {
            counters.truncated_skin_vertices += 1;
        }
        joint_indices.push(joints);
        joint_weights.push(weights_row);
    }
    Ok((joint_indices, joint_weights))
}

/// Builds the canonical skin for one deformer: joints are the cluster
/// bone nodes resolved by identity against the scene node list (in
/// cluster order), bind matrices are each cluster's `geometry_to_bone`
/// converted by [`matrix_to_column_major`]. Clusters that do not
/// resolve are dropped (counter bumped) and get `None` in the returned
/// cluster→joint-slot map, so remaining slots stay contiguous. Returns
/// `None` when no cluster resolves.
fn canonical_skin_for_deformer(
    deformer: &ufbx::SkinDeformer,
    mesh_name: &str,
    scene_node_refs: &[&ufbx::Node],
    counters: &mut MeshCounters,
) -> Result<Option<CanonicalSkin>, ImportError> {
    let raw_name: &str = deformer.element.name.as_ref();
    let mut joints: Vec<usize> = Vec::new();
    let mut inverse_bind_matrices: Vec<[f32; 16]> = Vec::new();
    let mut cluster_map: Vec<Option<usize>> = Vec::with_capacity(deformer.clusters.count);
    for cluster_ref in deformer.clusters.iter() {
        let cluster: &ufbx::SkinCluster = cluster_ref;
        let node_index = cluster.bone_node.as_deref().and_then(|bone_node| {
            scene_node_refs
                .iter()
                .position(|candidate| std::ptr::eq(*candidate, bone_node))
        });
        let Some(node_index) = node_index else {
            counters.dropped_skin_clusters += 1;
            cluster_map.push(None);
            continue;
        };
        let matrix = matrix_to_column_major(&cluster.geometry_to_bone).ok_or_else(|| {
            invalid_mesh(
                mesh_name,
                &format!("skin deformer '{raw_name}' has a non-finite bind matrix"),
            )
        })?;
        cluster_map.push(Some(joints.len()));
        joints.push(node_index);
        inverse_bind_matrices.push(matrix);
    }
    if joints.is_empty() {
        return Ok(None);
    }
    Ok(Some((
        SkinData {
            name: raw_name.to_owned(),
            joints,
            inverse_bind_matrices,
            skeleton: None,
        },
        cluster_map,
    )))
}

/// Converts a ufbx affine `Matrix` to canonical glTF column-major
/// `[f32; 16]` storage. ufbx documents its layout as four 3-component
/// columns — `cols[0..2]` are the X/Y/Z basis vectors and `cols[3]` is
/// the translation, with the homogeneous row implicit — so the fields
/// are already in column-major order (`m00, m10, m20` is column 0, …,
/// `m03, m13, m23` is the translation column); conversion inserts the
/// implicit `0, 0, 0, 1` homogeneous row. Returns `None` on any
/// non-finite component.
fn matrix_to_column_major(matrix: &ufbx::Matrix) -> Option<[f32; 16]> {
    Some([
        real_to_f32(matrix.m00)?,
        real_to_f32(matrix.m10)?,
        real_to_f32(matrix.m20)?,
        0.0,
        real_to_f32(matrix.m01)?,
        real_to_f32(matrix.m11)?,
        real_to_f32(matrix.m21)?,
        0.0,
        real_to_f32(matrix.m02)?,
        real_to_f32(matrix.m12)?,
        real_to_f32(matrix.m22)?,
        0.0,
        real_to_f32(matrix.m03)?,
        real_to_f32(matrix.m13)?,
        real_to_f32(matrix.m23)?,
        1.0,
    ])
}

/// Sorts influences by descending weight (stable, so source order wins
/// ties), keeps the 4 strongest verbatim without renormalization, and
/// pads the rest with joint `0` / weight `0.0`. The returned flag
/// reports whether any influence was truncated.
fn top4_influences(mut influences: Vec<(u16, f32)>) -> ([u16; 4], [f32; 4], bool) {
    influences.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let truncated = influences.len() > 4;
    let mut joints = [0_u16; 4];
    let mut weights = [0.0_f32; 4];
    for (slot, (joint, weight)) in joints
        .iter_mut()
        .zip(weights.iter_mut())
        .zip(influences.into_iter().take(4))
    {
        *slot.0 = joint;
        *slot.1 = weight;
    }
    (joints, weights, truncated)
}

/// Output of [`build_canonical_vertices`]: positions, normals, UVs
/// (empty when the mesh has no UV set, otherwise parallel to positions),
/// the per-corner canonical vertex index for each corner, and per
/// canonical vertex the source logical vertex index (the
/// `vertex_position` value index, unique per logical vertex in ufbx —
/// the index `SkinVertex` chains are keyed by).
type CanonicalVertices = (
    Vec<[f32; 3]>,
    Vec<[f32; 3]>,
    Vec<[f32; 2]>,
    Vec<u32>,
    Vec<u32>,
);

/// Builds deduplicated canonical vertices by walking every face corner:
/// the dedup key is the corner's `(position value index, normal value
/// index, UV value index)` triple, so identical corners share a vertex
/// while split normals and split UV seams stay split. Returns the
/// positions, normals, UVs, and the per-corner canonical index for each
/// of the mesh's `num_indices` corners.
fn build_canonical_vertices(
    mesh: &ufbx::Mesh,
    name: &str,
    has_normals: bool,
) -> Result<CanonicalVertices, ImportError> {
    // First UV set (`uv_sets[0].vertex_uv`); ufbx documents its contents
    // as identical to the mesh-level `vertex_uv` shortcut, which is the
    // fallback when the set list carries no usable first set.
    let uv_attribute: Option<&ufbx::VertexVec2> = match mesh.uv_sets.first() {
        Some(first_set) if first_set.vertex_uv.exists => Some(&first_set.vertex_uv),
        _ if mesh.vertex_uv.exists => Some(&mesh.vertex_uv),
        _ => None,
    };
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut dedup: HashMap<(u32, u32, u32), u32> = HashMap::new();
    let mut source_vertices: Vec<u32> = Vec::new();
    let mut corner_canonical: Vec<u32> = Vec::with_capacity(mesh.num_indices);
    for corner in 0..mesh.num_indices {
        let pos_idx = *mesh
            .vertex_position
            .indices
            .get(corner)
            .ok_or_else(|| invalid_mesh(name, "vertex position index out of bounds"))?;
        let normal_idx = if has_normals {
            *mesh
                .vertex_normal
                .indices
                .get(corner)
                .ok_or_else(|| invalid_mesh(name, "vertex normal index out of bounds"))?
        } else {
            u32::MAX
        };
        let uv_idx = if let Some(attribute) = uv_attribute {
            *attribute
                .indices
                .get(corner)
                .ok_or_else(|| invalid_mesh(name, "vertex UV index out of bounds"))?
        } else {
            u32::MAX
        };
        let key = (pos_idx, normal_idx, uv_idx);
        let canonical = if let Some(&existing) = dedup.get(&key) {
            existing
        } else {
            let value = mesh
                .vertex_position
                .values
                .get(usize::try_from(pos_idx).unwrap_or(usize::MAX))
                .ok_or_else(|| invalid_mesh(name, "vertex position index out of bounds"))?;
            let position = vec3_to_array(value)
                .ok_or_else(|| invalid_mesh(name, "non-finite vertex position"))?;
            let normal = if has_normals {
                let normal_value = mesh
                    .vertex_normal
                    .values
                    .get(usize::try_from(normal_idx).unwrap_or(usize::MAX))
                    .ok_or_else(|| invalid_mesh(name, "vertex normal index out of bounds"))?;
                vec3_to_array(normal_value)
                    .ok_or_else(|| invalid_mesh(name, "non-finite vertex normal"))?
            } else {
                [0.0, 0.0, 0.0]
            };
            let uv = if let Some(attribute) = uv_attribute {
                let uv_value = attribute
                    .values
                    .get(usize::try_from(uv_idx).unwrap_or(usize::MAX))
                    .ok_or_else(|| invalid_mesh(name, "vertex UV index out of bounds"))?;
                Some(
                    vec2_to_array(uv_value)
                        .ok_or_else(|| invalid_mesh(name, "non-finite vertex UV"))?,
                )
            } else {
                None
            };
            let index = u32::try_from(positions.len())
                .map_err(|_| invalid_mesh(name, "vertex count exceeds u32 range"))?;
            positions.push(position);
            source_vertices.push(pos_idx);
            normals.push(normal);
            if let Some(uv) = uv {
                uvs.push(uv);
            }
            dedup.insert(key, index);
            index
        };
        corner_canonical.push(canonical);
    }
    Ok((positions, normals, uvs, corner_canonical, source_vertices))
}

/// Triangulates every face into canonical indices. `triangulate_face_vec`
/// writes corner indices (`index_begin`-relative into the shared corner
/// arrays; measured on the cube fixture: the face at begin=4 yields
/// `[4, 5, 6, 6, 7, 4]`), which are mapped back through
/// `corner_canonical`.
fn triangulate_mesh(
    mesh: &ufbx::Mesh,
    name: &str,
    corner_canonical: &[u32],
    counters: &mut MeshCounters,
) -> Result<Vec<u32>, ImportError> {
    let mut indices: Vec<u32> = Vec::new();
    let mut scratch: Vec<u32> = Vec::new();
    for face in &mesh.faces {
        if face.num_indices < 3 {
            counters.degenerate_faces += 1;
            continue;
        }
        let begin = usize::try_from(face.index_begin)
            .map_err(|_| invalid_mesh(name, "face index range out of bounds"))?;
        let count = usize::try_from(face.num_indices)
            .map_err(|_| invalid_mesh(name, "face index range out of bounds"))?;
        let end = begin
            .checked_add(count)
            .ok_or_else(|| invalid_mesh(name, "face index range out of bounds"))?;
        if end > mesh.vertex_indices.len() || end > corner_canonical.len() {
            return Err(invalid_mesh(name, "face index range out of bounds"));
        }
        scratch.clear();
        ufbx::triangulate_face_vec(&mut scratch, mesh, *face);
        for &corner_index in &scratch {
            let corner = usize::try_from(corner_index)
                .map_err(|_| invalid_mesh(name, "triangulated index out of bounds"))?;
            let canonical = corner_canonical
                .get(corner)
                .copied()
                .ok_or_else(|| invalid_mesh(name, "triangulated index out of bounds"))?;
            indices.push(canonical);
        }
    }
    Ok(indices)
}

/// Builds an [`ImportError::InvalidFbxMesh`] naming `mesh_name`.
fn invalid_mesh(mesh_name: &str, problem: &str) -> ImportError {
    ImportError::InvalidFbxMesh(format!("mesh '{mesh_name}': {problem}"))
}

/// Converts the scene node tree, resolving children/mesh references by
/// identity against the scene's own node/mesh lists.
fn convert_nodes(
    scene: &ufbx::Scene,
    canonical_mesh_by_scene: &[Option<usize>],
    scene_materials: &[&ufbx::Material],
    counters: &mut NodeCounters,
) -> Result<Vec<NodeData>, ImportError> {
    // `RefList::iter` goes through the slice `Deref` and yields `&Ref<T>`;
    // deref explicitly to get the `&T` identities used for `ptr::eq`.
    let node_refs: Vec<&ufbx::Node> = scene.nodes.iter().map(|node_ref| &**node_ref).collect();
    let mesh_refs: Vec<&ufbx::Mesh> = scene.meshes.iter().map(|mesh_ref| &**mesh_ref).collect();
    let mut out = Vec::with_capacity(node_refs.len());
    for node in &node_refs {
        let raw_name: &str = node.element.name.as_ref();
        let transform = node.local_transform;
        let translation = vec3_to_array(&transform.translation).ok_or_else(|| {
            ImportError::InvalidFbxMesh(format!("node '{raw_name}': non-finite translation"))
        })?;
        let scale = vec3_to_array(&transform.scale).ok_or_else(|| {
            ImportError::InvalidFbxMesh(format!("node '{raw_name}': non-finite scale"))
        })?;
        let quat = normalize_quat([
            transform.rotation.x,
            transform.rotation.y,
            transform.rotation.z,
            transform.rotation.w,
        ]);
        let rotation_xyzw = if let Some(quat) = quat {
            quat
        } else {
            counters.invalid_quaternions += 1;
            [0.0, 0.0, 0.0, 1.0]
        };
        if node.has_geometry_transform {
            counters.geometry_transform_nodes += 1;
        }
        if node.inherit_mode != ufbx::InheritMode::Normal {
            counters.non_normal_inherit_nodes += 1;
        }
        // Per-instance node materials cannot be represented on the shared
        // canonical mesh (bound from `mesh.materials`); diagnose only
        // when the node's first resolved material actually differs from
        // the bound one, so the usual duplicated mesh/node lists stay
        // silent.
        if node.materials.count > 0 {
            let node_scene_mesh = node.mesh.as_deref().and_then(|mesh_ref| {
                mesh_refs
                    .iter()
                    .position(|candidate| std::ptr::eq(*candidate, mesh_ref))
            });
            if let Some(scene_pos) = node_scene_mesh {
                let bound = scene.meshes.get(scene_pos).and_then(|mesh_ref| {
                    first_resolved_material(mesh_ref.materials.iter(), scene_materials)
                });
                let node_material = first_resolved_material(node.materials.iter(), scene_materials);
                if node_material != bound {
                    counters.differing_node_materials += 1;
                }
            }
        }
        let mesh_index = node.mesh.as_deref().and_then(|mesh_ref| {
            let scene_pos = mesh_refs
                .iter()
                .position(|candidate| std::ptr::eq(*candidate, mesh_ref))?;
            canonical_mesh_by_scene.get(scene_pos).copied().flatten()
        });
        let mut children = Vec::with_capacity(node.children.count);
        for child in node.children.iter() {
            match node_refs
                .iter()
                .position(|candidate| std::ptr::eq(*candidate, &raw const **child))
            {
                Some(index) => children.push(index),
                None => counters.unresolved_children += 1,
            }
        }
        out.push(NodeData {
            prefab_source: None,
            prefab_overrides: Vec::new(),
            name: raw_name.to_owned(),
            translation,
            rotation_xyzw,
            scale,
            mesh: mesh_index,
            skin: None,
            children,
        });
    }
    Ok(out)
}

/// Converts scene materials, applying the documented color priority and
/// the white-fallback policy. Fallback diagnostics are appended here.
/// `canonical_texture_by_scene` maps each scene texture (by position in
/// `scene.textures`) to its canonical texture index, or `None` when the
/// texture was skipped during [`convert_textures`].
fn convert_materials(
    scene: &ufbx::Scene,
    canonical_texture_by_scene: &[Option<usize>],
    diagnostics: &mut Vec<String>,
) -> Vec<MaterialData> {
    let texture_refs: Vec<&ufbx::Texture> =
        scene.textures.iter().map(|texture| &**texture).collect();
    let mut out = Vec::with_capacity(scene.materials.count);
    for (index, material) in scene.materials.iter().enumerate() {
        let raw_name: &str = material.element.name.as_ref();
        let base_color_factor = if let Some(color) = material_base_color(material) {
            color
        } else {
            if raw_name.is_empty() {
                diagnostics.push(format!(
                    "material {index} has no readable base color; using default white"
                ));
            } else {
                diagnostics.push(format!(
                    "material '{raw_name}' has no readable base color; using default white"
                ));
            }
            MaterialData::default().base_color_factor
        };
        let base_color_texture = match material.pbr.base_color.texture.as_deref() {
            None => None,
            Some(texture_ref) => {
                let resolved = texture_refs
                    .iter()
                    .position(|candidate| std::ptr::eq(*candidate, texture_ref))
                    .and_then(|scene_pos| {
                        canonical_texture_by_scene.get(scene_pos).copied().flatten()
                    });
                if resolved.is_none() {
                    if raw_name.is_empty() {
                        diagnostics.push(format!(
                            "material {index} references a texture that was not imported; base_color_texture left unset"
                        ));
                    } else {
                        diagnostics.push(format!(
                            "material '{raw_name}' references a texture that was not imported; base_color_texture left unset"
                        ));
                    }
                }
                resolved
            }
        };
        out.push(MaterialData {
            name: raw_name.to_owned(),
            base_color_factor,
            base_color_texture,
            // Canonical defaults (mechanical literal fix for the new
            // fields): this slice reads only ufbx's base-color maps, so
            // metallic/roughness take the dielectric-rough canonical
            // defaults; ufbx `pbr.metalness`/`pbr.roughness` maps are
            // not read yet (documented limitation, not silent loss of
            // a field this slice claims to import).
            metallic_factor: 0.0,
            roughness_factor: 1.0,
        });
    }
    out
}

/// Converts scene textures (ADR-0005), returning the canonical textures
/// plus, per scene texture, its canonical index (`None` when skipped).
/// Embedded content is copied out of `Texture.content` while the scene
/// root lives, capped at [`MAX_EMBEDDED_TEXTURE_BYTES`] per texture.
/// File textures without content become `External` path records (never
/// read, one aggregated diagnostic); anything else without content or a
/// path is skipped with an aggregated diagnostic.
fn convert_textures(
    scene: &ufbx::Scene,
    diagnostics: &mut Vec<String>,
) -> (Vec<TextureData>, Vec<Option<usize>>) {
    let mut textures: Vec<TextureData> = Vec::new();
    let mut canonical_by_scene: Vec<Option<usize>> = Vec::with_capacity(scene.textures.count);
    let mut external_count = 0_usize;
    let mut unhandled_count = 0_usize;
    for (index, texture) in scene.textures.iter().enumerate() {
        // `Blob` derefs to `[u8]`; copying now (while the SceneRoot
        // lives) is the only safe-API way to own the bytes (ADR-0005).
        let content: &[u8] = &texture.content;
        if !content.is_empty() {
            if content.len() > MAX_EMBEDDED_TEXTURE_BYTES {
                let label = texture_label(texture, index);
                diagnostics.push(format!(
                    "embedded FBX texture '{label}' exceeds {MAX_EMBEDDED_TEXTURE_BYTES} byte copy limit ({} bytes); texture skipped",
                    content.len()
                ));
                canonical_by_scene.push(None);
                continue;
            }
            textures.push(TextureData {
                name: texture_file_name(texture).to_owned(),
                source: TextureSource::Embedded {
                    bytes: content.to_vec(),
                    mime: sniff_texture_mime(content).map(str::to_owned),
                },
                width: None,
                height: None,
                color_space: ColorSpace::Unknown,
            });
            canonical_by_scene.push(Some(textures.len() - 1));
            continue;
        }
        let relative_path = texture_relative_path(texture);
        if texture.type_ == ufbx::TextureType::File && !relative_path.is_empty() {
            textures.push(TextureData {
                name: texture_file_name(texture).to_owned(),
                source: TextureSource::External {
                    relative_path: relative_path.to_owned(),
                },
                width: None,
                height: None,
                color_space: ColorSpace::Unknown,
            });
            canonical_by_scene.push(Some(textures.len() - 1));
            external_count += 1;
        } else {
            canonical_by_scene.push(None);
            unhandled_count += 1;
        }
    }
    if external_count > 0 {
        diagnostics.push(format!(
            "external FBX textures recorded by path only and not read at import ({external_count} texture(s))"
        ));
    }
    if unhandled_count > 0 {
        diagnostics.push(format!(
            "FBX textures without embedded content or a file path are not imported in Phase 2 FBX slice ({unhandled_count} present)"
        ));
    }
    (textures, canonical_by_scene)
}

/// A texture's filename field (empty when the source provides none),
/// used as the canonical texture name (ADR-0005: FBX has no separate
/// display name beyond this and the element name).
fn texture_file_name(texture: &ufbx::Texture) -> &str {
    texture.filename.as_ref()
}

/// Display label for diagnostics: the filename when present, else the
/// scene texture index.
fn texture_label(texture: &ufbx::Texture, index: usize) -> String {
    let filename = texture_file_name(texture);
    if filename.is_empty() {
        format!("texture {index}")
    } else {
        filename.to_owned()
    }
}

/// Path recorded for an external texture: `relative_filename` when
/// present (ADR-0005), else `filename`, else `absolute_filename`.
fn texture_relative_path(texture: &ufbx::Texture) -> &str {
    let relative: &str = texture.relative_filename.as_ref();
    if !relative.is_empty() {
        return relative;
    }
    let filename = texture_file_name(texture);
    if !filename.is_empty() {
        return filename;
    }
    texture.absolute_filename.as_ref()
}

/// Sniffs a MIME type from the PNG/JPEG magic prefix; `None` otherwise
/// (FBX carries no MIME type, ADR-0005).
fn sniff_texture_mime(bytes: &[u8]) -> Option<&'static str> {
    const PNG_MAGIC: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    const JPEG_MAGIC: [u8; 3] = [0xFF, 0xD8, 0xFF];
    if bytes.starts_with(&PNG_MAGIC) {
        Some("image/png")
    } else if bytes.starts_with(&JPEG_MAGIC) {
        Some("image/jpeg")
    } else {
        None
    }
}

/// Reads the canonical base-color factor from a ufbx material: unified
/// PBR `base_color` × `base_factor` scalar first, then the builtin FBX
/// `diffuse_color` × `diffuse_factor`. Returns `None` when neither maps
/// holds a finite in-range color (the caller then falls back to white
/// with a diagnostic, mirroring the GLB importer).
fn material_base_color(material: &ufbx::Material) -> Option<[f32; 4]> {
    let (map, factor_map) = if material.pbr.base_color.has_value {
        (&material.pbr.base_color, &material.pbr.base_factor)
    } else if material.fbx.diffuse_color.has_value {
        (&material.fbx.diffuse_color, &material.fbx.diffuse_factor)
    } else {
        return None;
    };
    if map.value_components < 3 {
        return None;
    }
    let factor = if factor_map.has_value {
        factor_map.value_vec4.x
    } else {
        1.0
    };
    let alpha = if map.value_components >= 4 {
        map.value_vec4.w
    } else {
        1.0
    };
    validate_color_factor(
        [map.value_vec4.x, map.value_vec4.y, map.value_vec4.z],
        alpha,
        factor,
    )
}

/// Validates (and rescales) one candidate base color: every component
/// after the scalar factor must be finite and within `0.0..=1.0`.
fn validate_color_factor(rgb: [f64; 3], alpha: f64, factor: f64) -> Option<[f32; 4]> {
    if !factor.is_finite() {
        return None;
    }
    let mut out = [0.0_f32; 4];
    for (slot, component) in
        out.iter_mut()
            .zip([rgb[0] * factor, rgb[1] * factor, rgb[2] * factor, alpha])
    {
        let narrowed = real_to_f32(component)?;
        if !(0.0..=1.0).contains(&narrowed) {
            return None;
        }
        *slot = narrowed;
    }
    Some(out)
}

/// Notes scene-level features this slice does not import, with counts.
fn note_unsupported_scene_features(scene: &ufbx::Scene, diagnostics: &mut Vec<String>) {
    // Textures are imported (see `convert_textures`); only the kinds it
    // skips are diagnosed there. The features below remain unrepresented.
    if scene.anim_stacks.count > 0 {
        diagnostics.push(format!(
            "animation stacks are not imported in Phase 2 FBX slice ({} present)",
            scene.anim_stacks.count
        ));
    }
    // Skin deformers are imported per mesh (see `convert_mesh_skin`);
    // only blend deformers remain unrepresented here.
    let blend_count = blend_deformer_count(scene);
    if blend_count > 0 {
        diagnostics.push(format!(
            "blend shapes (morphs) are not imported in Phase 2 FBX slice ({blend_count} blend deformer(s) present)"
        ));
    }
    if scene.lights.count > 0 {
        diagnostics.push(format!(
            "lights are not imported in Phase 2 FBX slice ({} present)",
            scene.lights.count
        ));
    }
    if scene.cameras.count > 0 {
        diagnostics.push(format!(
            "cameras are not imported in Phase 2 FBX slice ({} present)",
            scene.cameras.count
        ));
    }
}

/// Scene-level blend-deformer count, falling back to the sum over
/// meshes when the scene list is empty but meshes reference deformers.
fn blend_deformer_count(scene: &ufbx::Scene) -> usize {
    if scene.blend_deformers.count > 0 {
        return scene.blend_deformers.count;
    }
    scene
        .meshes
        .iter()
        .map(|mesh| mesh.blend_deformers.count)
        .sum()
}

/// Converts a ufbx `Vec2` (f64 components) to finite `f32`s.
fn vec2_to_array(value: &ufbx::Vec2) -> Option<[f32; 2]> {
    Some([real_to_f32(value.x)?, real_to_f32(value.y)?])
}

/// Converts a ufbx `Vec3` (f64 components) to finite `f32`s.
fn vec3_to_array(value: &ufbx::Vec3) -> Option<[f32; 3]> {
    Some([
        real_to_f32(value.x)?,
        real_to_f32(value.y)?,
        real_to_f32(value.z)?,
    ])
}

/// Narrows an `f64` to `f32`, rejecting non-finite results (including
/// overflow of large finite values).
#[allow(clippy::cast_possible_truncation)]
fn real_to_f32(value: f64) -> Option<f32> {
    let narrowed = value as f32;
    narrowed.is_finite().then_some(narrowed)
}

/// Normalizes an `(x, y, z, w)` quaternion given as `f64`s. Returns
/// `None` for non-finite input or a zero quaternion. Scaling by the
/// largest component first keeps the squared length overflow-free for
/// extreme (but finite) inputs.
#[allow(clippy::cast_possible_truncation)]
fn normalize_quat(quat: [f64; 4]) -> Option<[f32; 4]> {
    if quat.iter().any(|component| !component.is_finite()) {
        return None;
    }
    let max_abs = quat
        .iter()
        .fold(0.0_f64, |acc, component| acc.max(component.abs()));
    if max_abs == 0.0 {
        return None;
    }
    let scaled: [f64; 4] = [
        quat[0] / max_abs,
        quat[1] / max_abs,
        quat[2] / max_abs,
        quat[3] / max_abs,
    ];
    let len_sq: f64 = scaled.iter().map(|component| component * component).sum();
    let inv_len = 1.0 / len_sq.sqrt();
    let mut out = [0.0_f32; 4];
    for (slot, component) in out.iter_mut().zip(scaled) {
        *slot = (component * inv_len) as f32;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_to_f32_accepts_finite_and_rejects_non_finite() {
        assert_eq!(real_to_f32(1.5), Some(1.5));
        assert_eq!(real_to_f32(0.0), Some(0.0));
        assert_eq!(real_to_f32(f64::NAN), None);
        assert_eq!(real_to_f32(f64::INFINITY), None);
        assert_eq!(real_to_f32(f64::NEG_INFINITY), None);
        // Finite in f64 but overflows f32.
        assert_eq!(real_to_f32(1e300), None);
    }

    #[test]
    fn vec3_to_array_rejects_non_finite_component() {
        assert_eq!(
            vec3_to_array(&ufbx::Vec3 {
                x: 1.0,
                y: -2.0,
                z: 0.25
            }),
            Some([1.0, -2.0, 0.25])
        );
        assert_eq!(
            vec3_to_array(&ufbx::Vec3 {
                x: 0.0,
                y: f64::NAN,
                z: 0.0
            }),
            None
        );
    }

    #[test]
    fn vec2_to_array_rejects_non_finite_component() {
        assert_eq!(
            vec2_to_array(&ufbx::Vec2 { x: 0.25, y: -1.5 }),
            Some([0.25, -1.5])
        );
        assert_eq!(
            vec2_to_array(&ufbx::Vec2 {
                x: f64::INFINITY,
                y: 0.0
            }),
            None
        );
    }

    #[test]
    fn sniff_texture_mime_uses_magic_prefixes() {
        assert_eq!(
            sniff_texture_mime(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0x00]),
            Some("image/png")
        );
        assert_eq!(
            sniff_texture_mime(&[0xFF, 0xD8, 0xFF, 0xE0]),
            Some("image/jpeg")
        );
        assert_eq!(sniff_texture_mime(b"GIF89a"), None);
        assert_eq!(sniff_texture_mime(&[]), None);
        // Truncated magic must not match.
        assert_eq!(sniff_texture_mime(&[0x89, b'P']), None);
    }

    #[test]
    fn validate_color_factor_applies_factor_and_range() {
        assert_eq!(
            validate_color_factor([0.8, 0.2, 0.1], 1.0, 1.0),
            Some([0.8, 0.2, 0.1, 1.0])
        );
        assert_eq!(
            validate_color_factor([0.8, 0.2, 0.1], 1.0, 0.5),
            Some([0.4, 0.1, 0.05, 1.0])
        );
        // Out-of-range and non-finite candidates are unreadable.
        assert_eq!(validate_color_factor([1.5, 0.0, 0.0], 1.0, 1.0), None);
        assert_eq!(validate_color_factor([0.0, 0.0, 0.0], -0.5, 1.0), None);
        assert_eq!(validate_color_factor([f64::NAN, 0.0, 0.0], 1.0, 1.0), None);
        assert_eq!(
            validate_color_factor([0.0, 0.0, 0.0], 1.0, f64::INFINITY),
            None
        );
    }

    #[test]
    fn normalize_quat_unit_and_degenerate_cases() {
        assert_eq!(
            normalize_quat([0.0, 0.0, 0.0, 2.0]),
            Some([0.0, 0.0, 0.0, 1.0])
        );
        let diag = normalize_quat([1.0, 1.0, 0.0, 0.0]).expect("non-zero quat normalizes");
        assert!((diag[0] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
        assert!((diag[1] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
        assert_eq!(normalize_quat([0.0, 0.0, 0.0, 0.0]), None);
        assert_eq!(normalize_quat([f64::NAN, 0.0, 0.0, 1.0]), None);
    }

    #[test]
    fn matrix_to_column_major_expands_fixture_bind_matrix() {
        // Non-symmetric matrix measured on fixtures/fbx/skinned_cube.fbx
        // cluster 0 (`geometry_to_bone`): basis columns (1,0,0), (0,0,-1),
        // (0,1,0) with translation (0,1,0). The -1 at field m21 and +1 at
        // m12 distinguish column-major storage from its transpose.
        let matrix = ufbx::Matrix {
            m00: 1.0,
            m10: 0.0,
            m20: 0.0,
            m01: 0.0,
            m11: 0.0,
            m21: -1.0,
            m02: 0.0,
            m12: 1.0,
            m22: 0.0,
            m03: 0.0,
            m13: 1.0,
            m23: 0.0,
        };
        assert_eq!(
            matrix_to_column_major(&matrix),
            Some([
                1.0, 0.0, 0.0, 0.0, //
                0.0, 0.0, -1.0, 0.0, //
                0.0, 1.0, 0.0, 0.0, //
                0.0, 1.0, 0.0, 1.0,
            ])
        );
        let mut bad = matrix;
        bad.m13 = f64::INFINITY;
        assert_eq!(matrix_to_column_major(&bad), None);
    }

    #[test]
    fn top4_influences_sorts_truncates_and_pads() {
        // Descending order, stable for ties, top 4 verbatim (no renorm).
        let (joints, weights, truncated) =
            top4_influences(vec![(3, 0.1), (0, 0.5), (2, 0.5), (1, 0.25), (4, 0.05)]);
        assert!(truncated);
        assert_eq!(joints, [0, 2, 1, 3]);
        assert_eq!(weights, [0.5, 0.5, 0.25, 0.1]);

        let (joints, weights, truncated) = top4_influences(vec![(1, 1.0)]);
        assert!(!truncated);
        assert_eq!(joints, [1, 0, 0, 0]);
        assert_eq!(weights, [1.0, 0.0, 0.0, 0.0]);

        let (joints, weights, truncated) = top4_influences(Vec::new());
        assert!(!truncated);
        assert_eq!(joints, [0, 0, 0, 0]);
        assert_eq!(weights, [0.0, 0.0, 0.0, 0.0]);
    }
}
