//! Dabi Engine scene persistence (Tier 4): deterministic, atomic
//! save/load of versioned `.dabiscene` files (Phase 1 slice).
//!
//! The on-disk form is pretty JSON of a
//! [`SceneFile`](dabi_scene_types::SceneFile) envelope
//! (`format_version` + canonical scene). Serialization is deterministic:
//! the schema (see `dabi_scene_types`) contains no hash maps and every
//! struct field / vector order is fixed by construction, so saving the
//! same scene always yields byte-identical bytes (diff-friendly, spec §5).
//!
//! Saving is atomic at the file level: the scene is fully serialized in
//! memory first (a serialization failure writes nothing), the bytes go to
//! a sibling temporary file (`<path>.tmp`, same directory), the temp file
//! is `sync_all`ed, and it is then renamed over the destination. On any
//! error the temp file is removed best-effort and an existing destination
//! is left untouched. `std::fs::rename` is atomic over the destination on
//! POSIX when source and destination are on the same filesystem — which
//! the sibling-temp placement guarantees. Caveat (honest): on Windows,
//! `rename` onto an existing destination fails rather than replacing it
//! (Rust std does not paper over this), so the final replace step is
//! POSIX-atomic and Windows-best-effort until a later slice adds a
//! platform-specific replace. Durability caveat: the file contents are
//! synced before rename, but the containing directory entry is not
//! synced, so a power loss could still lose the rename itself on some
//! filesystems.
//!
//! Phase 1 limitations (documented, later phases per spec §5): JSON pretty
//! text is the only authoring form (no cooked `.dabiscene.bin`), there are
//! no backups/`.bak` files and no format migrations — a version mismatch
//! is a hard [`SceneFormatError`](dabi_scene_types::SceneFormatError).
//!
//! Project manifests: [`load_project_manifest`] is the canonical
//! `.dabiproject` reader (the [`ProjectManifest`](dabi_scene_types::ProjectManifest)
//! type lives in `dabi_scene_types`). Its discovery/validation
//! semantics deliberately mirror the editor's E11
//! `dabi_editor::load_project_manifest` exactly (single
//! `*.dabiproject` case-insensitive, 16 MiB cap, `format_version`
//! checked, `start_scene` traversal guard).
//!
//! Tech debt (documented, not hidden): `dabi_editor` still carries
//! its own duplicate manifest parser/struct from E11, which stays
//! at v1 semantics until the editor migrates to this canonical
//! home. The two implementations must stay behaviourally in sync
//! until that migration lands; the scene-crate unit tests mirror
//! the editor's E11 cases (traversal, multiple, version, uppercase
//! extension) to pin the shared contract.

#![forbid(unsafe_code)]

use std::fs::File;
use std::io::{Read as _, Write};
use std::path::{Component, Path, PathBuf};

use dabi_asset_types::{CanonicalScene, PrefabData, PrefabOverride, PrefabOverrideValue};
use dabi_scene_types::{
    MAX_PROJECT_MANIFEST_BYTES, PREFAB_FORMAT_VERSION, PROJECT_FORMAT_VERSION, PrefabFile,
    ProjectManifest, SceneFormatError,
};
/// The `.dabiscene` envelope type and its persisted terrain spec,
/// re-exported so envelope-aware callers (the editor's terrain
/// authoring) can name them through this crate — the canonical
/// `save_scene` / `load_scene` pair below stays scene-only.
pub use dabi_scene_types::{SceneFile, TerrainSpec};

/// Errors from scene save/load.
#[derive(Debug, thiserror::Error)]
pub enum SceneError {
    /// Filesystem I/O failed (read, temp write, sync, or rename).
    #[error("scene I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// The scene envelope failed format validation (e.g. an unsupported
    /// `format_version`).
    #[error("scene format error: {0}")]
    Format(#[from] SceneFormatError),
    /// The text is not valid JSON for a [`SceneFile`] (parse error), or —
    /// for [`scene_to_json`] — serialization failed. Also used for
    /// `.dabiprefab` JSON parse/serialize failures. The payload is the
    /// underlying `serde_json` message.
    #[error("invalid scene JSON: {0}")]
    InvalidJson(String),
    /// A prefab file's `format_version` is not
    /// [`PREFAB_FORMAT_VERSION`](dabi_scene_types::PREFAB_FORMAT_VERSION);
    /// the payload is the actual version found (prefab slice v1: hard
    /// error, no migrations — the prefab analogue of the scene
    /// envelope's version rejection).
    #[error(
        "unsupported prefab format version {0} (expected {expected})",
        expected = PREFAB_FORMAT_VERSION
    )]
    UnsupportedPrefabVersion(u32),
    /// Project-manifest discovery/validation failed (see
    /// [`load_project_manifest`]). This single variant carries the
    /// whole human-readable message (the editor E11 strings,
    /// verbatim: `no .dabiproject manifest in …`, `multiple …`,
    /// `unsupported project format_version …`, `invalid
    /// start_scene …`, `parse …`, `read …`, the size-cap text) so
    /// callers get one stable error class for every manifest
    /// failure mode instead of a variant per case. I/O and parse
    /// details stay inside the message rather than reusing
    /// [`Self::Io`] / [`Self::InvalidJson`], because they are
    /// manifest-scoped, not scene-scoped.
    #[error("project manifest error: {0}")]
    Manifest(String),
}

/// Serializes `scene` to deterministic pretty JSON.
///
/// Determinism argument: the [`SceneFile`] schema has no hash maps and
/// all field/vector orders are fixed, and `serde_json::to_string_pretty`
/// emits struct fields in declaration order with fixed indentation, so
/// equal scenes serialize to identical bytes.
///
/// # Errors
///
/// Returns [`SceneError::InvalidJson`] if serialization fails (not
/// expected for this schema, which contains only plain data).
pub fn scene_to_json(scene: &CanonicalScene) -> Result<String, SceneError> {
    let file = SceneFile::new(scene.clone());
    scene_file_to_json(&file)
}

/// Serializes an envelope `file` (scene plus optional terrain spec)
/// to deterministic pretty JSON; the envelope-aware counterpart of
/// [`scene_to_json`]. A `None` terrain spec serializes without the
/// `terrain` key (byte-identical to pre-terrain files); `Some(spec)`
/// emits the key after `scene`.
///
/// # Errors
///
/// Returns [`SceneError::InvalidJson`] if serialization fails (not
/// expected for this schema, which contains only plain data).
pub fn scene_file_to_json(file: &SceneFile) -> Result<String, SceneError> {
    serde_json::to_string_pretty(file).map_err(|err| SceneError::InvalidJson(err.to_string()))
}

/// Parses a [`SceneFile`] envelope from `text` and returns it whole
/// (scene plus optional terrain spec); the envelope-aware counterpart
/// of [`scene_from_json`]. A legacy v1 text without the additive
/// `terrain` key loads with `terrain: None`.
///
/// # Errors
///
/// - [`SceneError::InvalidJson`] if `text` is not JSON for a `SceneFile`.
/// - [`SceneError::Format`] with
///   [`SceneFormatError::UnsupportedVersion`] if the envelope's
///   `format_version` is not the current version.
pub fn scene_file_from_json(text: &str) -> Result<SceneFile, SceneError> {
    let file: SceneFile =
        serde_json::from_str(text).map_err(|err| SceneError::InvalidJson(err.to_string()))?;
    file.validate()?;
    Ok(file)
}

/// Parses a [`SceneFile`] envelope from `text` and returns its scene.
///
/// # Errors
///
/// - [`SceneError::InvalidJson`] if `text` is not JSON for a `SceneFile`.
/// - [`SceneError::Format`] with
///   [`SceneFormatError::UnsupportedVersion`] if the envelope's
///   `format_version` is not the current version.
pub fn scene_from_json(text: &str) -> Result<CanonicalScene, SceneError> {
    Ok(scene_file_from_json(text)?.scene)
}

/// Atomically saves `scene` to `path` as a `.dabiscene` JSON file.
///
/// Steps (see crate docs for the full argument and platform caveat):
/// fully serialize in memory first, write to the sibling temp file
/// `<path>.tmp`, `sync_all` it, then rename it over `path`. On any error
/// the temp file is cleaned up best-effort and an existing destination
/// is left untouched.
///
/// # Errors
///
/// - [`SceneError::InvalidJson`] if serialization fails (nothing is
///   written in that case).
/// - [`SceneError::Io`] if creating/writing/syncing the temp file or the
///   rename fails (e.g. the parent directory does not exist).
pub fn save_scene(path: &Path, scene: &CanonicalScene) -> Result<(), SceneError> {
    // Envelope-blind convenience: wraps the scene with no terrain
    // spec — the file carries no `terrain` key. Callers holding an
    // envelope (with a spec) must use [`save_scene_file`] instead,
    // or resaving silently drops the spec.
    save_scene_file(path, &SceneFile::new(scene.clone()))
}

/// Atomically saves the envelope `file` to `path` as a `.dabiscene`
/// JSON file — the envelope-aware counterpart of [`save_scene`],
/// preserving `file.terrain` when present. Same atomicity contract
/// as [`save_scene`] (serialize fully first, sibling temp file,
/// `sync_all`, rename; see the crate docs).
///
/// # Errors
///
/// - [`SceneError::InvalidJson`] if serialization fails (nothing is
///   written in that case).
/// - [`SceneError::Io`] if creating/writing/syncing the temp file or the
///   rename fails (e.g. the parent directory does not exist).
pub fn save_scene_file(path: &Path, file: &SceneFile) -> Result<(), SceneError> {
    // Serialize fully first: a serialization error writes nothing.
    let bytes = scene_file_to_json(file)?.into_bytes();
    write_atomic_bytes(path, &bytes)
}

/// Write `bytes` to `path` atomically (the shared core of
/// [`save_scene`] / [`save_scene_file`] / [`save_prefab`]): sibling `<path>.tmp`, `sync_all`,
/// rename over the destination; temp cleaned up best-effort on any
/// error with an existing destination left untouched. See the crate
/// docs for the POSIX/Windows caveat.
fn write_atomic_bytes(path: &Path, bytes: &[u8]) -> Result<(), SceneError> {
    // Sibling temp file: same directory (hence same filesystem) as the
    // destination, which is what makes the final rename atomic on POSIX.
    let mut tmp_name = path.as_os_str().to_owned();
    tmp_name.push(".tmp");
    let tmp_path = PathBuf::from(tmp_name);

    // Write + sync the temp file. Any failure: clean up, destination
    // untouched.
    let write_result = (|| -> Result<(), SceneError> {
        let mut file = File::create(&tmp_path)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        Ok(())
    })();
    if let Err(err) = write_result {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }

    // Replace the destination. On failure the destination is unchanged
    // (rename either happens or it doesn't) and the temp file is removed.
    if let Err(err) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(SceneError::Io(err));
    }
    Ok(())
}

/// Loads a scene previously written by [`save_scene`].
///
/// # Errors
///
/// - [`SceneError::Io`] if the file cannot be read (missing file,
///   permission, invalid UTF-8 — `read_to_string` reports the latter as
///   an I/O error).
/// - [`SceneError::InvalidJson`] if the contents are not valid JSON for
///   a scene envelope.
/// - [`SceneError::Format`] if the `format_version` is unsupported.
pub fn load_scene(path: &Path) -> Result<CanonicalScene, SceneError> {
    Ok(load_scene_file_envelope(path)?.scene)
}

/// Loads a scene envelope previously written by [`save_scene_file`],
/// returning it whole (scene plus optional terrain spec); the
/// envelope-aware counterpart of [`load_scene`]. A legacy file
/// without the additive `terrain` key loads with `terrain: None`.
///
/// # Errors
///
/// - [`SceneError::Io`] if the file cannot be read (missing file,
///   permission, invalid UTF-8 — `read_to_string` reports the latter as
///   an I/O error).
/// - [`SceneError::InvalidJson`] if the contents are not valid JSON for
///   a scene envelope.
/// - [`SceneError::Format`] if the `format_version` is unsupported.
pub fn load_scene_file_envelope(path: &Path) -> Result<SceneFile, SceneError> {
    let text = std::fs::read_to_string(path)?;
    scene_file_from_json(&text)
}

/// Serializes `prefab` to deterministic pretty JSON (the
/// [`PrefabFile`] envelope; same determinism argument as
/// [`scene_to_json`]).
///
/// # Errors
///
/// Returns [`SceneError::InvalidJson`] if serialization fails.
pub fn prefab_to_json(prefab: &PrefabData) -> Result<String, SceneError> {
    let file = PrefabFile::new(prefab.clone());
    serde_json::to_string_pretty(&file).map_err(|err| SceneError::InvalidJson(err.to_string()))
}

/// Parses a [`PrefabFile`] envelope from `text` and returns its prefab.
///
/// # Errors
///
/// - [`SceneError::InvalidJson`] if `text` is not JSON for a
///   `PrefabFile`.
/// - [`SceneError::UnsupportedPrefabVersion`] carrying the actual
///   version if `format_version` is not
///   [`PREFAB_FORMAT_VERSION`](dabi_scene_types::PREFAB_FORMAT_VERSION).
pub fn prefab_from_json(text: &str) -> Result<PrefabData, SceneError> {
    let file: PrefabFile =
        serde_json::from_str(text).map_err(|err| SceneError::InvalidJson(err.to_string()))?;
    if file.format_version != PREFAB_FORMAT_VERSION {
        return Err(SceneError::UnsupportedPrefabVersion(file.format_version));
    }
    Ok(file.prefab)
}

/// Atomically saves `prefab` to `path` as a `.dabiprefab` JSON file
/// (same atomic write as [`save_scene`], via the shared helper).
///
/// # Errors
///
/// [`SceneError::InvalidJson`] (nothing written) or [`SceneError::Io`];
/// see [`save_scene`].
pub fn save_prefab(path: &Path, prefab: &PrefabData) -> Result<(), SceneError> {
    let bytes = prefab_to_json(prefab)?.into_bytes();
    write_atomic_bytes(path, &bytes)
}

/// Loads a prefab previously written by [`save_prefab`].
///
/// # Errors
///
/// [`SceneError::Io`] / [`SceneError::InvalidJson`] /
/// [`SceneError::UnsupportedPrefabVersion`]; see [`prefab_from_json`].
pub fn load_prefab(path: &Path) -> Result<PrefabData, SceneError> {
    let text = std::fs::read_to_string(path)?;
    prefab_from_json(&text)
}

/// Template root indices of `nodes`: every index appearing in no
/// `children` list, in source order (the same definition as the
/// editor's `hierarchy_roots`; duplicated here because `dabi_scene`
/// sits below the editor in the DAG). Out-of-range child indices are
/// ignored for root purposes (instantiation validates them).
fn template_roots(nodes: &[dabi_asset_types::NodeData]) -> Vec<usize> {
    let mut is_child = vec![false; nodes.len()];
    for node in nodes {
        for &child in &node.children {
            if let Some(flag) = is_child.get_mut(child) {
                *flag = true;
            }
        }
    }
    (0..nodes.len()).filter(|&index| !is_child[index]).collect()
}

/// Resolve a child-index override `path` against the template subtree
/// rooted at `first_root`, returning the template node index. `Err`
/// (message only) when any step leaves the subtree.
fn resolve_override_path(
    template: &CanonicalScene,
    first_root: usize,
    path: &[usize],
) -> Result<usize, String> {
    let mut current = first_root;
    for &step in path {
        let node = template
            .nodes
            .get(current)
            .ok_or_else(|| format!("prefab override path {path:?} out of range"))?;
        let Some(&child) = node.children.get(step) else {
            return Err(format!("prefab override path {path:?} out of range"));
        };
        current = child;
    }
    if template.nodes.get(current).is_none() {
        return Err(format!("prefab override path {path:?} out of range"));
    }
    Ok(current)
}

/// Validate a prefab template before any mutation (see
/// [`instantiate_prefab`]): returns the first root index plus the
/// template node index each override resolves to.
fn validate_prefab_template(
    template: &CanonicalScene,
    overrides: &[PrefabOverride],
) -> Result<(usize, Vec<usize>), String> {
    if template.nodes.is_empty() {
        return Err("prefab template has no nodes".to_owned());
    }
    let Some(&first_root) = template_roots(&template.nodes).first() else {
        return Err("prefab template has no root nodes".to_owned());
    };
    let mut resolved = Vec::with_capacity(overrides.len());
    for layer in overrides {
        resolved.push(resolve_override_path(template, first_root, &layer.path)?);
    }
    let invalid = |what: String| format!("invalid prefab template: {what}");
    for (index, node) in template.nodes.iter().enumerate() {
        for &child in &node.children {
            if child >= template.nodes.len() {
                return Err(invalid(format!("node {index} child {child} out of range")));
            }
        }
        if node.mesh.is_some_and(|mesh| mesh >= template.meshes.len()) {
            return Err(invalid(format!("node {index} mesh out of range")));
        }
        if node.skin.is_some_and(|skin| skin >= template.skins.len()) {
            return Err(invalid(format!("node {index} skin out of range")));
        }
    }
    for (index, mesh) in template.meshes.iter().enumerate() {
        if mesh
            .material
            .is_some_and(|mat| mat >= template.materials.len())
        {
            return Err(invalid(format!("mesh {index} material out of range")));
        }
    }
    for (index, material) in template.materials.iter().enumerate() {
        if material
            .base_color_texture
            .is_some_and(|tex| tex >= template.textures.len())
        {
            return Err(invalid(format!("material {index} texture out of range")));
        }
    }
    for (index, clip) in template.animations.iter().enumerate() {
        for channel in &clip.channels {
            if channel.target_node >= template.nodes.len() {
                return Err(invalid(format!(
                    "animation {index} channel target node out of range"
                )));
            }
        }
    }
    for (index, skin) in template.skins.iter().enumerate() {
        for &joint in &skin.joints {
            if joint >= template.nodes.len() {
                return Err(invalid(format!("skin {index} joint out of range")));
            }
        }
        if skin.skeleton.is_some_and(|s| s >= template.nodes.len()) {
            return Err(invalid(format!("skin {index} skeleton out of range")));
        }
    }
    for (index, body) in template.bodies.iter().enumerate() {
        if body.node >= template.nodes.len() {
            return Err(invalid(format!("body {index} node out of range")));
        }
    }
    Ok((first_root, resolved))
}

/// Instantiate `prefab` into `scene`, appending clones of the whole
/// template with every index remapped, and registering an owned copy
/// of the prefab in `scene.prefabs` (so [`NodeData::prefab_source`]
/// indices stay stable). Returns the new scene index of the template's
/// first root.
///
/// # V1 semantics (documented)
///
/// - **Validate first:** nothing is mutated when this returns `Err` —
///   zero-node templates (`"prefab template has no nodes"`), templates
///   with no root (pure cycle), unresolvable override paths, and
///   out-of-range template-internal references (children / mesh /
///   skin / material / texture / animation-target / skin-joint /
///   body-node indices) are all errors checked before any append.
/// - **Roots:** the template may have several roots (nodes in no
///   `children` list). *All* template nodes are appended preserving
///   internal `children`; the return value is the first root's new
///   index. Override paths are child-index paths from that first root
///   (empty = the root itself): v1 overrides address only the
///   first-root subtree — paths resolving outside it are `Err`.
///   Editor-extracted templates are single-root, so this is not a
///   limitation in the normal flow.
/// - **Remap table** (offsets are the scene vector lengths before
///   appending; the prefab is pushed into `scene.prefabs` first, at
///   the pre-append length):
///   - textures appended verbatim; each cloned material's
///     `base_color_texture` gets `+%texture_offset`;
///   - materials appended; each cloned mesh's `material` gets
///     `+%material_offset`;
///   - meshes appended (above);
///   - animations appended with each channel's `target_node` shifting
///     by `+%node_offset` (channel node indices are scene-level);
///     samplers unchanged;
///   - skins appended with `joints` and `skeleton` shifted by
///     `+%node_offset`;
///   - audios appended verbatim; bodies appended with `node` shifted
///     by `+%node_offset`;
///   - nodes appended with `children`/`mesh`/`skin` shifted by their
///     offsets. Only the first root keeps instance bookkeeping: its
///     `prefab_source` becomes `Some(prefab_index)` and its
///     `prefab_overrides` stores `overrides`; every other appended
///     node's `prefab_source`/`prefab_overrides` are cleared (template
///     bookkeeping referenced the template's own prefab list — nested
///     template instances are flattened at extraction in v1).
/// - **Overrides applied** to the cloned nodes at their paths (after
///   appending), and stored on the first root for save/reopen fidelity.
/// - Mesh-less templates are allowed (plain transform groups).
///
/// # Errors
///
/// `Err(String)` per the checks above; `scene` is untouched.
pub fn instantiate_prefab(
    scene: &mut CanonicalScene,
    prefab: &PrefabData,
    overrides: &[PrefabOverride],
) -> Result<usize, String> {
    let template = &prefab.template;
    let (first_root, resolved_targets) = validate_prefab_template(template, overrides)?;
    let resolved_overrides: Vec<(usize, &PrefabOverride)> =
        resolved_targets.into_iter().zip(overrides).collect();
    // ---- Append phase (offsets captured before any push) ----------
    let prefab_index = scene.prefabs.len();
    let node_offset = scene.nodes.len();
    let mesh_offset = scene.meshes.len();
    let material_offset = scene.materials.len();
    let texture_offset = scene.textures.len();
    let skin_offset = scene.skins.len();

    // Registration first: the scene gains the owned copy whose index
    // the first root will reference.
    scene.prefabs.push(prefab.clone());

    scene.textures.extend(template.textures.iter().cloned());
    for material in &template.materials {
        let mut cloned = material.clone();
        cloned.base_color_texture = material.base_color_texture.map(|tex| tex + texture_offset);
        scene.materials.push(cloned);
    }
    for mesh in &template.meshes {
        let mut cloned = mesh.clone();
        cloned.material = mesh.material.map(|mat| mat + material_offset);
        scene.meshes.push(cloned);
    }
    for clip in &template.animations {
        let mut cloned = clip.clone();
        for channel in &mut cloned.channels {
            channel.target_node += node_offset;
        }
        scene.animations.push(cloned);
    }
    for skin in &template.skins {
        let mut cloned = skin.clone();
        for joint in &mut cloned.joints {
            *joint += node_offset;
        }
        cloned.skeleton = skin.skeleton.map(|s| s + node_offset);
        scene.skins.push(cloned);
    }
    scene.audios.extend(template.audios.iter().cloned());
    for body in &template.bodies {
        let mut cloned = *body;
        cloned.node += node_offset;
        scene.bodies.push(cloned);
    }
    for (index, node) in template.nodes.iter().enumerate() {
        let mut cloned = node.clone();
        cloned.children = node
            .children
            .iter()
            .map(|child| child + node_offset)
            .collect();
        cloned.mesh = node.mesh.map(|mesh| mesh + mesh_offset);
        cloned.skin = node.skin.map(|skin| skin + skin_offset);
        cloned.prefab_source = None;
        cloned.prefab_overrides = Vec::new();
        if index == first_root {
            cloned.prefab_source = Some(prefab_index);
            cloned.prefab_overrides = overrides.to_vec();
        }
        scene.nodes.push(cloned);
    }

    // ---- Apply overrides to the clones ----------------------------
    for (target, layer) in resolved_overrides {
        let node = &mut scene.nodes[target + node_offset];
        match &layer.value {
            PrefabOverrideValue::Translation(value) => node.translation = *value,
            PrefabOverrideValue::Rotation(value) => node.rotation_xyzw = *value,
            PrefabOverrideValue::Scale(value) => node.scale = *value,
        }
    }

    Ok(node_offset + first_root)
}

/// Validate a manifest `start_scene` against `project_dir` and
/// return `project_dir.join(start_scene)`.
///
/// Guard (documented, strict; mirrors the editor E11 guard
/// exactly): the path must be non-empty and relative, and it must
/// contain no `..` component at all — even one that would stay
/// inside the project directory (`scenes/../scenes/main.dabiscene`
/// is rejected). `.` components are allowed. Absolute paths, an
/// empty path, and any `..` component are rejected, so the
/// returned path cannot escape `project_dir` through the manifest
/// text (symlinks inside the project are a filesystem-level
/// concern outside this guard).
fn project_start_scene_path(project_dir: &Path, start_scene: &str) -> Result<PathBuf, SceneError> {
    let manifest_err = |message: String| SceneError::Manifest(message);
    if start_scene.is_empty() {
        return Err(manifest_err(format!(
            "invalid start_scene \"\": empty path (project directory {})",
            project_dir.display()
        )));
    }
    let relative = Path::new(start_scene);
    if relative.is_absolute() {
        return Err(manifest_err(format!(
            "invalid start_scene {start_scene:?}: absolute paths are not allowed (project directory {})",
            project_dir.display()
        )));
    }
    for component in relative.components() {
        match component {
            Component::ParentDir => {
                return Err(manifest_err(format!(
                    "invalid start_scene {start_scene:?}: escapes project directory {}",
                    project_dir.display()
                )));
            }
            Component::Prefix(_) | Component::RootDir => {
                return Err(manifest_err(format!(
                    "invalid start_scene {start_scene:?}: absolute paths are not allowed (project directory {})",
                    project_dir.display()
                )));
            }
            Component::CurDir | Component::Normal(_) => {}
        }
    }
    Ok(project_dir.join(relative))
}

/// Find and parse the single `.dabiproject` manifest in
/// `project_dir` and return it together with the resolved
/// start-scene path (`project_dir.join(manifest.start_scene)`).
///
/// This is the canonical manifest reader: the
/// [`ProjectManifest`] type lives in `dabi_scene_types`, and this
/// function mirrors the editor's E11 `load_project_manifest`
/// semantics exactly (see the crate-level tech-debt note about
/// the editor's still-duplicated v1 parser).
///
/// Discovery and error rules (all failures are the single
/// [`SceneError::Manifest`] variant carrying these messages):
/// - Exactly one file directly inside `project_dir` whose
///   extension is `dabiproject` (case-insensitive, so
///   `proj.DABIPROJECT` counts; directories with that extension
///   are ignored) is expected:
///   - zero → exactly `"no .dabiproject manifest in <dir>"`;
///   - more than one → `multiple .dabiproject manifests in <dir>: a, b`
///     with the bare file names sorted ascending, joined by `", "`.
/// - The manifest is read bounded by
///   [`MAX_PROJECT_MANIFEST_BYTES`](dabi_scene_types::MAX_PROJECT_MANIFEST_BYTES)
///   (16 MiB): a file larger than the cap is rejected before
///   parsing with `"project manifest <path> exceeds <cap>-byte
///   limit …"`. I/O failures reading the directory or the file
///   are reported as `"read project directory <dir>: …"` /
///   `"read <path>: …"`.
/// - JSON that does not parse as a [`ProjectManifest`] fails as
///   `"parse <path>: …"`.
/// - `format_version` other than
///   [`PROJECT_FORMAT_VERSION`](dabi_scene_types::PROJECT_FORMAT_VERSION)
///   fails as exactly
///   `"unsupported project format_version N (expected 1)"`.
/// - `start_scene` is validated by the documented strict guard
///   in [`project_start_scene_path`] (non-empty, relative, no
///   `..` component), failing as `"invalid start_scene …"`; the
///   version check runs before the guard.
///
/// The returned start-scene path is **not** checked for existence
/// here: the pair this returns is exactly
/// `(manifest, project_dir.join(manifest.start_scene))`, so a
/// missing start-scene file surfaces at the caller's scene load.
///
/// # Errors
///
/// [`SceneError::Manifest`] for every failure mode above.
pub fn load_project_manifest(project_dir: &Path) -> Result<(ProjectManifest, PathBuf), SceneError> {
    let manifest_err = |message: String| SceneError::Manifest(message);
    let read_dir = std::fs::read_dir(project_dir).map_err(|error| {
        manifest_err(format!(
            "read project directory {}: {error}",
            project_dir.display()
        ))
    })?;
    let mut manifests: Vec<PathBuf> = Vec::new();
    for entry in read_dir {
        let entry = entry.map_err(|error| {
            manifest_err(format!(
                "read project directory {}: {error}",
                project_dir.display()
            ))
        })?;
        let path = entry.path();
        let is_manifest = path
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("dabiproject"));
        if is_manifest && path.is_file() {
            manifests.push(path);
        }
    }
    manifests.sort();
    if manifests.is_empty() {
        return Err(manifest_err(format!(
            "no .dabiproject manifest in {}",
            project_dir.display()
        )));
    }
    if manifests.len() > 1 {
        let names: Vec<String> = manifests
            .iter()
            .map(|path| {
                path.file_name().map_or_else(
                    || path.display().to_string(),
                    |name| name.to_string_lossy().into_owned(),
                )
            })
            .collect();
        return Err(manifest_err(format!(
            "multiple .dabiproject manifests in {}: {}",
            project_dir.display(),
            names.join(", ")
        )));
    }
    let Some(manifest_path) = manifests.first() else {
        // Unreachable after the emptiness check above; reported
        // with the same text rather than panicking.
        return Err(manifest_err(format!(
            "no .dabiproject manifest in {}",
            project_dir.display()
        )));
    };

    let file = std::fs::File::open(manifest_path)
        .map_err(|error| manifest_err(format!("read {}: {error}", manifest_path.display())))?;
    if let Ok(metadata) = file.metadata()
        && metadata.len() > MAX_PROJECT_MANIFEST_BYTES
    {
        return Err(manifest_err(format!(
            "project manifest {} exceeds {MAX_PROJECT_MANIFEST_BYTES}-byte limit ({} bytes)",
            manifest_path.display(),
            metadata.len()
        )));
    }
    let mut bytes = Vec::new();
    file.take(MAX_PROJECT_MANIFEST_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| manifest_err(format!("read {}: {error}", manifest_path.display())))?;
    let byte_len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    if byte_len > MAX_PROJECT_MANIFEST_BYTES {
        return Err(manifest_err(format!(
            "project manifest {} exceeds {MAX_PROJECT_MANIFEST_BYTES}-byte limit ({} bytes)",
            manifest_path.display(),
            bytes.len()
        )));
    }

    let manifest: ProjectManifest = serde_json::from_slice(&bytes)
        .map_err(|error| manifest_err(format!("parse {}: {error}", manifest_path.display())))?;
    if manifest.format_version != PROJECT_FORMAT_VERSION {
        return Err(manifest_err(format!(
            "unsupported project format_version {} (expected {PROJECT_FORMAT_VERSION})",
            manifest.format_version
        )));
    }
    let start_scene_path = project_start_scene_path(project_dir, &manifest.start_scene)?;
    Ok((manifest, start_scene_path))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Unique temp directory, removed best-effort on drop (same
    /// pattern as the editor E11 tests; no `tempfile` dependency).
    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |duration| duration.as_nanos());
            let path = std::env::temp_dir().join(format!(
                "dabi_scene_manifest_{tag}_{}_{nanos}_{n}",
                std::process::id()
            ));
            std::fs::create_dir_all(&path).expect("temp dir must be creatable");
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn manifest(start_scene: &str) -> ProjectManifest {
        ProjectManifest {
            name: "testproj".to_owned(),
            format_version: PROJECT_FORMAT_VERSION,
            engine_version: "0.1.0".to_owned(),
            start_scene: start_scene.to_owned(),
        }
    }

    fn write_manifest(dir: &Path, file_name: &str, value: &ProjectManifest) -> PathBuf {
        let text = serde_json::to_string_pretty(value).expect("manifest serializes");
        let path = dir.join(file_name);
        std::fs::write(&path, format!("{text}\n")).expect("write manifest");
        path
    }

    fn manifest_message(error: &SceneError) -> &str {
        match error {
            SceneError::Manifest(message) => message,
            other => panic!("expected Manifest error, got {other:?}"),
        }
    }

    #[test]
    fn load_project_manifest_roundtrips_and_resolves_start_scene() {
        let dir = TempDir::new("roundtrip");
        let value = manifest("scenes/main.dabiscene");
        write_manifest(&dir.path, "testproj.dabiproject", &value);

        let (loaded, start_path) = load_project_manifest(&dir.path).expect("manifest must load");
        assert_eq!(loaded, value);
        assert_eq!(start_path, dir.path.join("scenes").join("main.dabiscene"));
        // Existence is not checked here (mirrors E11): the start
        // scene file does not exist in this temp dir.
        assert!(!start_path.exists());
    }

    #[test]
    fn load_project_manifest_rejects_escaping_and_absolute_start_scene() {
        let dir = TempDir::new("traversal");
        for start_scene in ["../evil.dabiscene", "scenes/../../evil.dabiscene"] {
            write_manifest(&dir.path, "testproj.dabiproject", &manifest(start_scene));
            let error =
                load_project_manifest(&dir.path).expect_err("escaping start_scene must be Err");
            let message = manifest_message(&error);
            assert!(
                message.contains("invalid start_scene") && message.contains("escapes"),
                "error must name the traversal guard: {message}"
            );
            assert!(
                message.contains(start_scene),
                "error must show the start_scene {start_scene:?}: {message}"
            );
        }
        let absolute = dir.path.join("evil.dabiscene");
        write_manifest(
            &dir.path,
            "testproj.dabiproject",
            &manifest(&absolute.to_string_lossy()),
        );
        let error = load_project_manifest(&dir.path).expect_err("absolute start_scene must be Err");
        let message = manifest_message(&error);
        assert!(
            message.contains("invalid start_scene") && message.contains("absolute"),
            "error must name the absolute-path rejection: {message}"
        );
    }

    #[test]
    fn load_project_manifest_errors_on_zero_and_multiple() {
        let dir = TempDir::new("count");
        let error = load_project_manifest(&dir.path).expect_err("zero manifests must be Err");
        assert_eq!(
            manifest_message(&error),
            format!("no .dabiproject manifest in {}", dir.path.display())
        );

        // Written reverse-alphabetical on purpose: the error lists
        // bare names sorted ascending (E11 behaviour).
        write_manifest(
            &dir.path,
            "b.dabiproject",
            &manifest("scenes/main.dabiscene"),
        );
        write_manifest(
            &dir.path,
            "a.dabiproject",
            &manifest("scenes/main.dabiscene"),
        );
        let error = load_project_manifest(&dir.path).expect_err("two manifests must be Err");
        assert_eq!(
            manifest_message(&error),
            format!(
                "multiple .dabiproject manifests in {}: a.dabiproject, b.dabiproject",
                dir.path.display()
            )
        );
    }

    #[test]
    fn load_project_manifest_rejects_bad_version_and_malformed_json() {
        let dir = TempDir::new("bad_version");
        let mut future = manifest("scenes/main.dabiscene");
        future.format_version = 99;
        write_manifest(&dir.path, "testproj.dabiproject", &future);
        let error = load_project_manifest(&dir.path).expect_err("format_version 99 must be Err");
        assert_eq!(
            manifest_message(&error),
            "unsupported project format_version 99 (expected 1)"
        );

        std::fs::write(dir.path.join("testproj.dabiproject"), "{ not json")
            .expect("write malformed manifest");
        let error = load_project_manifest(&dir.path).expect_err("malformed JSON must be Err");
        let message = manifest_message(&error);
        assert!(
            message.contains("parse ") && message.contains("testproj.dabiproject"),
            "parse error must carry path context: {message}"
        );
    }

    #[test]
    fn load_project_manifest_matches_extension_case_insensitively() {
        let dir = TempDir::new("uppercase_ext");
        write_manifest(
            &dir.path,
            "proj.DABIPROJECT",
            &manifest("scenes/main.dabiscene"),
        );
        let (loaded, start_path) =
            load_project_manifest(&dir.path).expect("uppercase .DABIPROJECT must be found");
        assert_eq!(loaded.name, "testproj");
        assert_eq!(start_path, dir.path.join("scenes").join("main.dabiscene"));
    }

    #[test]
    fn load_project_manifest_rejects_oversized_manifest() {
        let dir = TempDir::new("oversized");
        let size = usize::try_from(MAX_PROJECT_MANIFEST_BYTES).expect("cap fits in usize") + 1;
        std::fs::write(dir.path.join("testproj.dabiproject"), vec![b' '; size])
            .expect("write oversized manifest");
        let error = load_project_manifest(&dir.path).expect_err("oversized manifest must be Err");
        let message = manifest_message(&error);
        assert!(
            message.contains(&format!("exceeds {MAX_PROJECT_MANIFEST_BYTES}-byte limit")),
            "error must name the size cap: {message}"
        );
    }

    /// A 2-mesh / 1-material / 1-texture / 3-node template referencing
    /// one animation (targeting node 1), one skin, one body, one audio.
    fn prefab_fixture() -> PrefabData {
        use dabi_asset_types::{
            AnimChannel, AnimClip, AnimPath, AnimSampler, AudioData, AudioSource, BodyDef,
            BodyKindData, ColorSpace, MaterialData, MeshData, NodeData, ShapeData, SkinData,
            TextureData, TextureSource,
        };
        let mesh = |name: &str| MeshData {
            name: name.to_owned(),
            material: Some(0),
            ..MeshData::default()
        };
        let template = CanonicalScene {
            name: "tpl".to_owned(),
            nodes: vec![
                NodeData {
                    name: "root".to_owned(),
                    children: vec![1, 2],
                    ..NodeData::default()
                },
                NodeData {
                    name: "left".to_owned(),
                    mesh: Some(0),
                    skin: Some(0),
                    translation: [9.0, 9.0, 9.0],
                    ..NodeData::default()
                },
                NodeData {
                    name: "right".to_owned(),
                    mesh: Some(1),
                    ..NodeData::default()
                },
            ],
            meshes: vec![mesh("m0"), mesh("m1")],
            materials: vec![MaterialData {
                name: "mat".to_owned(),
                base_color_texture: Some(0),
                ..MaterialData::default()
            }],
            textures: vec![TextureData {
                name: "tex".to_owned(),
                source: TextureSource::External {
                    relative_path: "tex.png".to_owned(),
                },
                width: None,
                height: None,
                color_space: ColorSpace::SRgb,
            }],
            animations: vec![AnimClip {
                name: "clip".to_owned(),
                channels: vec![AnimChannel {
                    target_node: 1,
                    path: AnimPath::Translation,
                    sampler: 0,
                }],
                samplers: vec![AnimSampler {
                    times: vec![0.0, 1.0],
                    interpolation: dabi_asset_types::Interpolation::Linear,
                    outputs: dabi_asset_types::AnimOutputs::Translation(vec![
                        [0.0, 0.0, 0.0],
                        [1.0, 0.0, 0.0],
                    ]),
                }],
            }],
            skins: vec![SkinData {
                name: "skin".to_owned(),
                joints: vec![0, 1],
                inverse_bind_matrices: vec![[1.0; 16], [1.0; 16]],
                skeleton: Some(0),
            }],
            audios: vec![AudioData {
                name: "beep".to_owned(),
                source: AudioSource::Embedded {
                    bytes: vec![1, 2, 3],
                    mime: Some("audio/wav".to_owned()),
                },
                sample_rate: Some(8000),
                channels: Some(1),
                duration_secs: Some(0.5),
            }],
            bodies: vec![BodyDef {
                node: 2,
                kind: BodyKindData::Static,
                shape: ShapeData::Ball { radius: 0.5 },
                ccd: false,
            }],
            ..CanonicalScene::default()
        };
        PrefabData {
            name: "fixture".to_owned(),
            template,
        }
    }

    #[test]
    fn prefab_save_load_roundtrip_and_version_rejected() {
        let dir = TempDir::new("prefab_roundtrip");
        let prefab = prefab_fixture();
        let path = dir.path.join("fixture.dabiprefab");
        save_prefab(&path, &prefab).expect("save prefab");
        assert_eq!(load_prefab(&path).expect("load prefab"), prefab);
        assert_eq!(
            prefab_from_json(&prefab_to_json(&prefab).expect("to json")).expect("from json"),
            prefab
        );

        let tampered = prefab_to_json(&prefab)
            .expect("to json")
            .replace("\"format_version\": 1", "\"format_version\": 999");
        let err = prefab_from_json(&tampered).expect_err("version 999 must be Err");
        assert!(
            matches!(err, SceneError::UnsupportedPrefabVersion(999)),
            "expected UnsupportedPrefabVersion(999), got {err:?}"
        );
    }

    #[test]
    fn instantiate_remaps_everything_and_applies_overrides() {
        let prefab = prefab_fixture();
        // Non-empty base scene so every offset is provably nonzero.
        let mut scene = CanonicalScene::default();
        scene.nodes.push(dabi_asset_types::NodeData::default());
        scene.meshes.push(dabi_asset_types::MeshData::default());
        scene
            .materials
            .push(dabi_asset_types::MaterialData::default());
        let overrides = vec![PrefabOverride {
            path: vec![0],
            value: PrefabOverrideValue::Translation([7.0, 8.0, 9.0]),
        }];
        let root = instantiate_prefab(&mut scene, &prefab, &overrides).expect("instantiate");
        assert_eq!(root, 1);
        assert_eq!(scene.node_count(), 1 + 3);
        assert_eq!(scene.mesh_count(), 1 + 2);
        assert_eq!(scene.material_count(), 1 + 1);
        assert_eq!(scene.texture_count(), 1);
        assert_eq!(scene.animation_count(), 1);
        assert_eq!(scene.skin_count(), 1);
        assert_eq!(scene.audio_count(), 1);
        assert_eq!(scene.body_count(), 1);
        assert_eq!(scene.prefab_count(), 1);
        // Prefab registered first at index 0 with an owned copy.
        assert_eq!(scene.prefabs[0], prefab);

        let root_node = &scene.nodes[root];
        assert_eq!(root_node.children, vec![2, 3]);
        assert_eq!(root_node.prefab_source, Some(0));
        assert_eq!(root_node.prefab_overrides, overrides);
        // Child remap + mesh/material/texture offsets.
        let left = &scene.nodes[2];
        assert_eq!(left.mesh, Some(1));
        assert_eq!(left.skin, Some(0));
        assert_eq!(left.translation, [7.0, 8.0, 9.0], "override applied");
        assert_eq!(left.prefab_source, None);
        let right = &scene.nodes[3];
        assert_eq!(right.mesh, Some(2));
        assert_eq!(scene.meshes[1].material, Some(1));
        assert_eq!(scene.meshes[2].material, Some(1));
        assert_eq!(scene.materials[1].base_color_texture, Some(0));
        // Animation channel + skin joints/skeleton + body remapped.
        assert_eq!(scene.animations[0].channels[0].target_node, 2);
        assert_eq!(scene.skins[0].joints, vec![1, 2]);
        assert_eq!(scene.skins[0].skeleton, Some(1));
        assert_eq!(scene.bodies[0].node, 3);
    }

    #[test]
    fn instantiate_invalid_override_and_zero_nodes_leave_scene_unchanged() {
        let prefab = prefab_fixture();
        let mut scene = CanonicalScene::default();
        scene.nodes.push(dabi_asset_types::NodeData::default());
        let before = scene.clone();
        let bad = vec![PrefabOverride {
            path: vec![0, 5],
            value: PrefabOverrideValue::Scale([1.0, 1.0, 1.0]),
        }];
        let err = instantiate_prefab(&mut scene, &prefab, &bad).expect_err("bad path must Err");
        assert!(err.contains("out of range"), "error names path: {err}");
        assert_eq!(scene, before, "nothing may be mutated on Err");

        let empty = PrefabData {
            name: "empty".to_owned(),
            template: CanonicalScene::default(),
        };
        assert_eq!(
            instantiate_prefab(&mut scene, &empty, &[]),
            Err("prefab template has no nodes".to_owned())
        );
        assert_eq!(scene, before);
    }

    #[test]
    fn instantiate_multi_root_returns_first_root_and_only_marks_it() {
        use dabi_asset_types::NodeData;
        let prefab = PrefabData {
            name: "multi".to_owned(),
            template: CanonicalScene {
                nodes: vec![
                    NodeData {
                        name: "second".to_owned(),
                        ..NodeData::default()
                    },
                    NodeData {
                        name: "first".to_owned(),
                        children: vec![2],
                        ..NodeData::default()
                    },
                    NodeData {
                        name: "kid".to_owned(),
                        ..NodeData::default()
                    },
                ],
                ..CanonicalScene::default()
            },
        };
        let mut scene = CanonicalScene::default();
        let root = instantiate_prefab(&mut scene, &prefab, &[]).expect("instantiate multi-root");
        // First root in source order is template node 0.
        assert_eq!(root, 0);
        assert_eq!(scene.node_count(), 3);
        assert_eq!(scene.nodes[0].prefab_source, Some(0));
        assert_eq!(scene.nodes[1].prefab_source, None);
        assert_eq!(scene.nodes[1].children, vec![2]);

        // Override from first root (node 0, a leaf) cannot reach node 2.
        let mut scene2 = CanonicalScene::default();
        let bad = vec![PrefabOverride {
            path: vec![0],
            value: PrefabOverrideValue::Translation([1.0, 1.0, 1.0]),
        }];
        assert!(instantiate_prefab(&mut scene2, &prefab, &bad).is_err());
        assert_eq!(scene2, CanonicalScene::default());
    }

    /// Distinctive non-default spec: every field pinned, including
    /// seed extremes and a non-dyadic color component.
    fn sample_terrain_spec() -> TerrainSpec {
        TerrainSpec {
            size: 14.5,
            resolution: 128,
            seed: 0xDEAD_BEEF,
            octaves: 7,
            base_height: -2.25,
            amplitude: 3.5,
            base_color: [0.125, 0.25, 0.375, 0.9],
        }
    }

    fn envelope_scene() -> CanonicalScene {
        CanonicalScene {
            name: "envelope_fixture".to_owned(),
            nodes: vec![dabi_asset_types::NodeData {
                name: "root".to_owned(),
                ..dabi_asset_types::NodeData::default()
            }],
            ..CanonicalScene::default()
        }
    }

    #[test]
    fn scene_file_envelope_terrain_roundtrip_preserves_every_field() {
        let dir = TempDir::new("envelope_terrain");
        let spec = sample_terrain_spec();
        let mut file = SceneFile::new(envelope_scene());
        file.terrain = Some(spec);
        let path = dir.path.join("with_terrain.dabiscene");

        save_scene_file(&path, &file).expect("save envelope with terrain");
        let raw = std::fs::read_to_string(&path).expect("read saved envelope");
        assert!(raw.contains("\"terrain\""), "terrain key present: {raw}");

        let back = load_scene_file_envelope(&path).expect("load envelope back");
        assert_eq!(back, file);
        let loaded = back.terrain.expect("terrain spec preserved");
        // Bit-for-bit on every field, not just `==` on the struct.
        assert_eq!(loaded.size.to_bits(), spec.size.to_bits());
        assert_eq!(loaded.resolution, spec.resolution);
        assert_eq!(loaded.seed, spec.seed);
        assert_eq!(loaded.octaves, spec.octaves);
        assert_eq!(loaded.base_height.to_bits(), spec.base_height.to_bits());
        assert_eq!(loaded.amplitude.to_bits(), spec.amplitude.to_bits());
        for (got, want) in loaded.base_color.iter().zip(spec.base_color) {
            assert_eq!(got.to_bits(), want.to_bits());
        }
        // The scene-only loader still reads the same file's scene.
        assert_eq!(load_scene(&path).expect("scene-only load"), file.scene);
        assert_eq!(
            scene_file_from_json(&scene_file_to_json(&file).expect("to json")).expect("from json"),
            file
        );
    }

    #[test]
    fn scene_file_envelope_without_terrain_omits_key_and_loads_none() {
        let dir = TempDir::new("envelope_plain");
        let file = SceneFile::new(envelope_scene());
        assert_eq!(file.terrain, None);
        let path = dir.path.join("plain.dabiscene");

        save_scene_file(&path, &file).expect("save envelope without terrain");
        let raw = std::fs::read_to_string(&path).expect("read saved envelope");
        assert!(
            !raw.contains("\"terrain\""),
            "terrain-less file must not serialize the key: {raw}"
        );
        let back = load_scene_file_envelope(&path).expect("load envelope back");
        assert_eq!(back, file);
        assert_eq!(back.terrain, None);

        // The envelope-blind save_scene writes the same terrain-less
        // shape (its documented backward-compatible behavior).
        let legacy_path = dir.path.join("plain_legacy.dabiscene");
        save_scene(&legacy_path, &envelope_scene()).expect("save via save_scene");
        let raw_legacy = std::fs::read_to_string(&legacy_path).expect("read legacy save");
        assert!(
            !raw_legacy.contains("\"terrain\""),
            "save_scene must not serialize a terrain key: {raw_legacy}"
        );
        assert_eq!(
            load_scene_file_envelope(&legacy_path)
                .expect("legacy save loads as envelope")
                .terrain,
            None
        );
    }

    #[test]
    fn legacy_envelope_without_terrain_key_loads_none() {
        let dir = TempDir::new("envelope_legacy");
        // Hand-written pre-terrain v1 fixture (no `terrain` key).
        let legacy = r#"{"format_version":1,"scene":{"name":"legacy","nodes":[],"meshes":[{"name":"m","positions":[[0.0,0.0,0.0]],"normals":[[0.0,0.0,1.0]],"indices":[0],"bounds_min":[0.0,0.0,0.0],"bounds_max":[0.0,0.0,0.0]}],"materials":[]}}"#;
        let path = dir.path.join("legacy.dabiscene");
        std::fs::write(&path, legacy).expect("write legacy fixture");

        let back = load_scene_file_envelope(&path).expect("legacy envelope must load");
        assert_eq!(back.format_version, 1);
        assert_eq!(back.terrain, None);
        assert_eq!(back.scene.name, "legacy");
        assert_eq!(back.scene.meshes.len(), 1);
    }

    #[test]
    fn scene_file_envelope_rejects_unsupported_version() {
        let dir = TempDir::new("envelope_version");
        let text = scene_file_to_json(&SceneFile::new(envelope_scene())).expect("to json");
        let tampered = text.replace("\"format_version\": 1", "\"format_version\": 999");
        let path = dir.path.join("future.dabiscene");
        std::fs::write(&path, &tampered).expect("write tampered envelope");

        let err = load_scene_file_envelope(&path).expect_err("version 999 must be Err");
        assert!(
            matches!(
                err,
                SceneError::Format(SceneFormatError::UnsupportedVersion(999))
            ),
            "expected UnsupportedVersion(999), got {err:?}"
        );
    }
}
