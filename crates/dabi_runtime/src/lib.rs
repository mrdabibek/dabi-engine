//! Dabi runtime player logic (Tier 6): the exportable desktop loop
//! core that a later Android player reuses — scene loading, animation
//! playback stepping, keyboard orbit input, and the posed/skinned
//! viewport MVP. See `PROGRESS.md`.
//!
//! This crate is deliberately standalone (it does **not** depend on
//! `dabi_editor`, the other Tier-6 crate): the small pieces it shares
//! with the editor — extension-dispatching scene load, the orbit
//! bounds fit, the drag-orbit angles, and the playback wrap — are
//! re-implemented here in minimal form over the Tier-3 `dabi_anim`
//! sampling/pose/skin math, so the runtime loop can evolve (and ship
//! on other platforms) without the editor shell.
//!
//! What is real in this slice:
//! - [`load_scene_any`]: `.glb` (via `dabi_import`), `.dabiscene`
//!   (via the `dabi_scene_types::SceneFile` envelope, so a persisted
//!   terrain spec expands to its generated mesh — see
//!   [`load_scene_from_scene_file`]), and `.dabipak` (via
//!   [`load_scene_from_pak_manifest`] / [`load_scene_from_pak`]:
//!   manifest-guided when an `export.json` entry is present, scan
//!   fallback otherwise) loading to a [`LoadedRuntimeScene`] — the
//!   first mesh plus its material base color, mirroring the
//!   editor's load semantics.
//! - [`PlaybackState`]: clip selection + play/pause + looping time,
//!   advanced per frame by [`PlaybackState::advance`].
//! - [`runtime_mesh_draws`]: hierarchy-aware, posed union-fit draws
//!   for EVERY mesh node (per-mesh MVP/colour, GPU skin matrices
//!   from that node's stored `NodeData::skin` when the mesh carries
//!   skinning); [`runtime_mvp`] remains as the primary-mesh
//!   compatibility wrapper.
//! - PBR wiring (windowed + smoke): a frame with **no** skinned
//!   mesh renders through `dabi_render::PbrRenderer` with live
//!   per-mesh material params (`base_color_factor` + metallic /
//!   roughness + cached embedded base-color texture, decoded via
//!   the local `decode_rgba8` — see its docs for why this crate
//!   does not depend on `dabi_cook`); if **any** drawn mesh carries
//!   skinning data the whole frame keeps the lambert(-lite) /
//!   GPU-skinned path (skinned PBR is deferred — see [`use_pbr`]).
//! - [`run_headless_smoke`]: one static offscreen render plus (for
//!   skinned/clipped scenes) one posed-skinned render on a real
//!   headless GPU device, counted against the clear bytes.
//! - [`default_runtime_map`] / [`apply_runtime_input`]: WASD/arrow
//!   orbit, `Space` play/pause, `R` reset view, over `dabi_input`.
//! - Physics (windowed path): [`build_runtime_physics`] turns the
//!   scene's canonical `bodies` into an isolated ECS + `dabi_physics`
//!   world ([`RuntimePhysics`]); the windowed draw steps it with a
//!   fixed-step accumulator ([`step_runtime_physics`], mirroring the
//!   editor PIE stepper) and overrides body mesh nodes' worlds with
//!   the simulated poses. Scenes with no bodies get `None` and behave
//!   exactly as before. Invalid body data is a fatal startup error
//!   (see [`build_runtime_physics`]).
//! - Audio (windowed path): [`prepare_audio`] decodes the scene's
//!   first audio (`scene.audios[0]`, looped at the runtime level —
//!   the clip is re-voiced whenever the mixer runs empty at a chunk
//!   boundary) into an offline `dabi_audio` mixer; the windowed
//!   draw renders per-frame chunks ([`render_audio_chunk`]) into a
//!   cpal sink opened once at player start, with a silent
//!   `NullSink` fallback (no device, open failure, or device/clip
//!   sample-rate or channel mismatch — there is no resampler in
//!   v1, see [`audio_rate_compatible`]). Before each chunk the draw
//!   spatializes the single loop voice against the orbit camera
//!   ([`update_spatial`], [`spatial_pan_gain`]): a camera-relative
//!   pan (applied through the mixer, which honours it only for a
//!   mono voice in a stereo mixer) plus a distance gain staged by
//!   scaling the rendered chunk at this runtime layer; when the
//!   scene also has physics bodies, that gain is graded-occluded
//!   by a 3-ray penumbra fan (×[`occlusion_gain_graded`], from
//!   `1.0` down to ×[`OCCLUDED_GAIN`] when every ray is blocked;
//!   [`update_spatial_occluded`] — pan unaffected). Occlusion also
//!   muffles the rendered voice: the latest blocked fraction drives a
//!   persistent second-order low-pass ([`SpatialOcclusionFilter`], one
//!   `dabi_audio::Biquad` per channel) with cutoff
//!   [`occlusion_lowpass_cutoff`] mapped in log-frequency from
//!   [`OCCLUSION_LOWPASS_OPEN_HZ`] (20 kHz) at fraction 0 down to
//!   [`OCCLUSION_LOWPASS_CLOSED_HZ`] (800 Hz) at fraction 1, applied
//!   in [`render_audio_chunk`] before spatial gain staging. Fraction
//!   `0` bypasses the filter completely, keeping the unoccluded render
//!   path bit-identical to the gain-only pre-filter pipeline. Running
//!   the windowed player on a scene with audio therefore starts real
//!   audible playback — that is the intended product behaviour. The
//!   headless smoke never opens a sink: it renders 0.5 s offline
//!   (identity spatial gain — no `update_spatial` call) and reports
//!   `audio_frames`/`audio_nonzero` counts.
//!
//! Explicitly deferred (documented, not stubbed): no `egui`/UI in
//! the runtime loop v1 — playback is animation plus orbit plus
//! canonical-body physics (ball/cuboid node bodies only, no joints
//! or character controller in the runtime loop) plus the
//! first-audio loop, through the same fixed 45-degree bounds-fit
//! camera the editor viewport uses.
//! Audio limits: first clip only, no volume/mute UI, no buses,
//! spatialization is the single voice's camera-relative pan/gain
//! plus the occlusion low-pass only (no HRTF/convolution; the
//! `dabi_audio::dsp` reverb/compressor primitives are library-level and
//! not wired into the runtime loop yet; gain is staged post-mix at the
//! runtime layer, not a true bus/voice gain — see
//! [`update_spatial`]), no resampling (clip rate/channels must match the
//! output device or playback falls back to silence), looping
//! restarts at chunk boundaries (a clip ending mid-chunk leaves
//! silence until the next chunk), and audio advancement is
//! independent of animation pause (`Space` does not pause sound —
//! while audio is present the windowed player also busy-repaints
//! so chunks keep being pushed). Morph-weight evaluation is not
//! applied (`dabi_anim` samples weights but pose application skips
//! them). Every mesh node is drawn with its own node's skin; a
//! skinned mesh whose node stores no skin (legacy saved scenes)
//! renders in bind pose through the plain pipeline. The windowed
//! path is IMPLEMENTED-UNVERIFIED on desktop: it compiles and shares
//! the headless-verified pieces, but no GUI window was launched
//! during development/testing.
//! - Save slots (v1): versioned (`format_version` 1),
//!   atomic-rename JSON persistence of player progress scalars —
//!   [`save_data_from_state`] / [`apply_save_data`] convert between
//!   [`RuntimeSaveData`] and the live [`OrbitState`] /
//!   [`PlaybackState`], [`write_save`] / [`read_save`] publish and
//!   load slot files atomically, [`save_path_for`] sanitizes slot
//!   names, and [`list_saves`] enumerates a slot directory. The
//!   desktop binary adds save-on-exit wiring (v1, desktop only):
//!   `--save-slot <name> [--slot-dir <dir>]` makes the windowed
//!   player call [`run_windowed_loaded_scene_with_save`], whose draw
//!   closure snapshots the latest orbit/playback state into a
//!   shared cell on every presented frame and whose entry finalizes
//!   it with [`finalize_save`] after the loop returns cleanly (a
//!   save failure is a loud `Err`, never silently dropped). The
//!   Android and wasm entries pass no save config in v1. See the
//!   save-slot section docs for the exact payload, limits, and
//!   atomicity scope.
//!
//! Android entry (Phase 6 slice, `cfg(target_os = "android")` only):
//! the crate also builds as a `cdylib` (`libdabi_runtime.so`, see
//! `Cargo.toml`) exporting `android_main`, which loads a
//! build-time-embedded cooked pak (`DABI_ANDROID_PAK` env ->
//! `build.rs`; manifest-guided) when one was provided, else the
//! embedded boot-smoke scene (`embedded_demo_scene`: the repo's
//! `fixtures/glb/Box.glb` compiled in via `include_bytes!` — a
//! clearly-labelled smoke scene), and runs the *same* draw/events
//! closures through
//! `dabi_platform::run_windowed_full_android`, with auto-orbit on
//! (no keyboard on device) so the cube visibly rotates. Evidence and
//! limits: `docs/research/android-apk-slice.md`.
//!
//! Web entry (Phase 6 slice, `cfg(target_family = "wasm")` only,
//! ADR-0013): the same cdylib exports `wasm_start`
//! (`#[wasm_bindgen(start)]`), which runs the same callbacks
//! through `dabi_platform::spawn_windowed_wasm` on the shell's
//! `#dabi-canvas`. Without a `scene` query parameter it loads
//! the same embedded demo scene as Android (slice 1). With
//! `?scene=<url>` it fetches that URL as bytes (`fetch()` →
//! `array_buffer()` → `Uint8Array`) and loads it through
//! [`load_scene_from_pak`] — cooked `.dabipak` only (v1; a
//! `.dabiscene`/GLB or any non-pak body fails in that parse and
//! is reported as a load failure). Loading is async on the
//! single browser thread (`spawn_local`, no blocking wait),
//! progress/failure is mirrored into the shell's `#status`
//! element, and *any* fetch/load failure falls back to the
//! embedded demo after logging the reason (the page always
//! renders something and the failure stays visible). Audio on
//! wasm is the silent `NullSink` (offline decode still runs; no
//! `AudioContext` in slice 1). Evidence and limits:
//! `docs/research/web-wasm-probe.md`, ADR-0013.

// `deny`, not the usual `forbid`: the Android `android_main` entry
// below must use `#[unsafe(no_mangle)]` (edition 2024), which
// `forbid` rejects even under an item-level `allow`. `deny` keeps
// every other unsafe construct an error; the single item-level
// allowance is documented at the entry point. No other unsafe code
// exists in this crate.
#![deny(unsafe_code)]

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::{Arc, Mutex};
/// Frame-clock instant for the player `dt`. `std::time::Instant::
/// now()` panics on `wasm32-unknown-unknown` (std
/// `sys/time/unsupported.rs` — reproduced in the first headless
/// web run), so wasm aliases the drop-in `web_time::Instant`
/// (same semantics for `now()`/`elapsed()`).
#[cfg(not(target_family = "wasm"))]
use std::time::Instant;
#[cfg(target_family = "wasm")]
use web_time::Instant;

#[cfg(test)]
use dabi_anim::world_from_locals;
use dabi_anim::{
    clip_duration, node_local_matrix, posed_local_matrices, skin_matrices_with_worlds,
    world_transforms,
};
use dabi_asset_types::{
    AnimClip, AudioSource, BodyKindData, CanonicalScene, MeshData, ShapeData, TextureSource,
};
use dabi_audio::AudioSink;
use dabi_input::{Control, InputMap, InputState, KeyCode};
use dabi_math::{EulerRot, Mat4, Quat, Transform3, Vec3};

/// Default runtime orbit yaw (radians), matching the editor viewport
/// and sample fit rotation's Y angle.
pub const DEFAULT_YAW: f32 = 0.7;
/// Default runtime orbit pitch (radians), matching the editor
/// viewport and sample fit rotation's X angle.
pub const DEFAULT_PITCH: f32 = 0.5;
/// Pitch clamp bound for [`apply_drag`] (radians, ~80 degrees).
pub const PITCH_LIMIT: f32 = 1.4;
/// Per-frame keyboard-orbit step in drag-pixel equivalents:
/// [`apply_drag`] turns each pixel into 0.01 rad, so 3.0 equals
/// 0.03 rad per presented frame while a key is held (frame-rate
/// dependent by design in v1, as in the editor; no `dt` scaling).
pub const KEYBOARD_ORBIT_STEP: f32 = 3.0;

/// A scene loaded for the runtime player: the full canonical scene,
/// the index of the first mesh the player draws, that mesh's
/// resolved base color, and the path it was loaded from.
#[derive(Debug, Clone)]
pub struct LoadedRuntimeScene {
    /// The full imported scene (nodes, meshes, materials, skins,
    /// animation clips, …).
    pub scene: CanonicalScene,
    /// Index into `scene.meshes` of the mesh the player renders
    /// (always `0` from [`load_scene_any`], which errors on
    /// mesh-less scenes, so this is a valid index for values it
    /// returns).
    pub mesh_index: usize,
    /// Base color factor resolved from the drawn mesh's material
    /// (see [`load_scene_any`]).
    pub base_color: [f32; 4],
    /// Path the scene was loaded from (exactly the `path` passed to
    /// [`load_scene_any`]).
    pub source_path: PathBuf,
}

impl LoadedRuntimeScene {
    /// The mesh the player renders (`scene.meshes[mesh_index]`), or
    /// `None` when `mesh_index` is out of range (only possible for a
    /// manually constructed scene; [`load_scene_any`] guarantees a
    /// valid index).
    #[must_use]
    pub fn mesh(&self) -> Option<&MeshData> {
        self.scene.meshes.get(self.mesh_index)
    }
}

/// Build a [`LoadedRuntimeScene`] from an already-imported canonical
/// `scene` and its `source_path`: the finishing rule shared by every
/// load path (`.glb`, `.dabiscene`, `.dabipak`, embedded GLB bytes)
/// so all derive identical player state.
///
/// `mesh_index` is 0 (the first mesh, which the player renders). The
/// base color is resolved from that mesh's material binding:
/// `mesh.material` indexes the scene's materials, and that
/// material's `base_color_factor` is used; when the mesh has no
/// material or the index is out of range, the documented fallback
/// is opaque white `[1.0, 1.0, 1.0, 1.0]`.
///
/// Errors: exactly `"no meshes"` when the scene has no mesh.
fn finish_loaded(
    scene: CanonicalScene,
    source_path: PathBuf,
) -> Result<LoadedRuntimeScene, String> {
    let mesh = scene.meshes.first().ok_or_else(|| "no meshes".to_owned())?;
    let base_color = mesh
        .material
        .and_then(|index| scene.materials.get(index))
        .map_or([1.0, 1.0, 1.0, 1.0], |material| material.base_color_factor);
    Ok(LoadedRuntimeScene {
        scene,
        mesh_index: 0,
        base_color,
        source_path,
    })
}

/// Load a scene file for the runtime player by dispatching on its
/// extension (case-insensitive):
///
/// - `glb` → [`dabi_import::import_glb`] over the file bytes.
/// - `dabiscene` → the `dabi_scene_types::SceneFile` envelope parsed
///   directly (the canonical `.dabiscene` load-back of a previously
///   saved scene, plus terrain-spec expansion — see
///   [`load_scene_from_scene_file`]; `dabi_scene::load_scene` returns
///   only the canonical scene and would drop the spec).
/// - `dabipak` → [`load_scene_from_pak_manifest`] over the file
///   bytes (the `dabi export` bundle: manifest-guided when an
///   `export.json` entry is present, scan fallback otherwise;
///   `source_path` is still `path` verbatim, not `"<pak>"` — the
///   synthetic tag is only for the in-memory API).
/// - anything else (including a missing or non-UTF-8 extension) →
///   `Err("unsupported scene file extension: …")`. Extension
///   dispatch happens before any filesystem access, so an
///   unsupported extension errors even for a missing file.
///
/// All supported paths funnel through the same `finish_loaded`
/// rule, so `mesh_index` is 0 (erroring `"no meshes"` on a
/// mesh-less scene), the base color derives from the first mesh's
/// material (opaque white fallback), and `source_path` is `path`
/// verbatim.
///
/// Errors are strings: `read <path>: …` for I/O failures on the
/// `.glb`/`.dabipak` paths, `import <path>: …` for GLB import
/// failures, `load <path>: …` for `.dabiscene`/`.dabipak`
/// failures, and exactly `"no meshes"` when the scene has no mesh.
pub fn load_scene_any(path: &Path) -> Result<LoadedRuntimeScene, String> {
    let extension = path.extension().and_then(|ext| ext.to_str()).unwrap_or("");
    if extension.eq_ignore_ascii_case("glb") {
        let bytes =
            std::fs::read(path).map_err(|error| format!("read {}: {error}", path.display()))?;
        load_scene_from_glb_bytes(&bytes, &path.display().to_string())
    } else if extension.eq_ignore_ascii_case("dabiscene") {
        // Parse the envelope directly instead of `dabi_scene::load_scene`
        // (which returns only the `CanonicalScene` and would drop the
        // persisted terrain spec). The error strings mirror
        // `dabi_scene`'s `SceneError` displays under the same
        // `load <path>: …` prefix this branch has always produced.
        let text = std::fs::read_to_string(path)
            .map_err(|error| format!("load {}: scene I/O error: {error}", path.display()))?;
        let file: dabi_scene_types::SceneFile = serde_json::from_str(&text)
            .map_err(|error| format!("load {}: invalid scene JSON: {error}", path.display()))?;
        file.validate()
            .map_err(|error| format!("load {}: scene format error: {error}", path.display()))?;
        loaded_from_scene_file(file, path.to_path_buf())
    } else if extension.eq_ignore_ascii_case("dabipak") {
        let bytes =
            std::fs::read(path).map_err(|error| format!("read {}: {error}", path.display()))?;
        let mut loaded = load_scene_from_pak_manifest(&bytes)
            .map_err(|error| format!("load {}: {error}", path.display()))?;
        // File dispatch keeps the verbatim-path invariant above;
        // the in-memory API tags its result `"<pak>"` instead.
        loaded.source_path = path.to_path_buf();
        Ok(loaded)
    } else {
        let shown = if extension.is_empty() {
            "<none>"
        } else {
            extension
        };
        Err(format!(
            "unsupported scene file extension: {shown} for {}",
            path.display()
        ))
    }
}

/// Load a runtime scene from in-memory GLB `bytes`, tagging the
/// result with `source_hint` as its `source_path` (no filesystem
/// access).
///
/// This is the `.glb` branch of [`load_scene_any`] factored out so
/// embedded content can use identical semantics — mesh index 0,
/// material-derived base color, `"no meshes"` on a mesh-less scene —
/// without a file on disk. The Android boot-smoke entry embeds the
/// demo GLB bytes this way (`embedded_demo_scene`).
///
/// Errors are strings: `import <source_hint>: …` for GLB import
/// failures, exactly `"no meshes"` when the scene has no mesh.
pub fn load_scene_from_glb_bytes(
    bytes: &[u8],
    source_hint: &str,
) -> Result<LoadedRuntimeScene, String> {
    let outcome =
        dabi_import::import_glb(bytes).map_err(|error| format!("import {source_hint}: {error}"))?;
    finish_loaded(outcome.scene, PathBuf::from(source_hint))
}

/// The only supported `export.json` manifest `format_version`
/// (v1). Mirrors `EXPORT_FORMAT_VERSION` in `dabi_cli` (the writer
/// in `run_export`): if the writer's schema changes, bump both
/// versions and update [`parse_export_manifest`] together — the
/// version guard makes a mismatch an error instead of a misread.
pub const EXPORT_MANIFEST_FORMAT_VERSION: u32 = 1;

/// One texture entry reference from an `export.json` manifest:
/// `{"key", "source_index", "bytes"}` as written by
/// `dabi_cli::run_export` (the key is the cooked-texture pack
/// entry key, `source_index` indexes the scene's textures, and
/// `bytes` is the payload length). Mirrored here for future
/// render wiring; scene loading itself does not resolve texture
/// entries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportTextureRef {
    /// Cook key (64 lowercase hex) of the texture pack entry.
    pub key: String,
    /// Index into the scene's textures (`scene.textures`).
    pub source_index: usize,
    /// Texture payload length in bytes.
    pub bytes: usize,
}

/// One audio entry reference from an `export.json` manifest:
/// `{"key", "source_index", "bytes"}` as written by
/// `dabi_cli::run_export` (the key is the passthrough pack entry
/// key, `source_index` indexes the scene's audios, and `bytes`
/// is the payload length). Mirrored here for future audio
/// wiring; scene loading itself does not resolve audio entries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportAudioRef {
    /// Cook key (64 lowercase hex) of the audio pack entry.
    pub key: String,
    /// Index into the scene's audios (`scene.audios`).
    pub source_index: usize,
    /// Audio payload length in bytes.
    pub bytes: usize,
}

/// Parsed `export.json` manifest (pack entry written by
/// `dabi_cli::run_export`): `{"project", "target", "scene_key",
/// "textures": [{"key", "source_index", "bytes"}], "audios":
/// [{"key", "source_index", "bytes"}], "format_version": 1}`.
///
/// Sync obligation: the writer schema lives in `dabi_cli`
/// (`run_export`, its `export.json` construction, and
/// `EXPORT_FORMAT_VERSION`); this runtime reader mirrors the v1
/// shape. A writer schema change must bump `format_version` and
/// update [`parse_export_manifest`] in the same change — the
/// format-version guard (see [`EXPORT_MANIFEST_FORMAT_VERSION`])
/// turns any drift into an error rather than a silent misread.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportManifest {
    /// Project name from the `.dabiproject` manifest (`project`).
    pub project: String,
    /// Cook target label (`target`): `"desktop"` or `"mobile"`.
    pub target: String,
    /// Cook key (64 lowercase hex) of the scene pack entry
    /// (`scene_key`).
    pub scene_key: String,
    /// Cooked texture entries, in scene-texture order.
    pub textures: Vec<ExportTextureRef>,
    /// Passthrough audio entries, in scene-audio order.
    pub audios: Vec<ExportAudioRef>,
    /// Manifest format version (`format_version`); only
    /// [`EXPORT_MANIFEST_FORMAT_VERSION`] (= 1) is accepted.
    pub format_version: u32,
}

/// Cook key of the `export.json` manifest pack entry for
/// `target`, mirroring `dabi_cli`'s `export_manifest_key`
/// exactly: `CookKey::compute(b"dabi-export-manifest",
/// "dabi_export", "1", "", 1, target)` — arguments in
/// `CookKey::compute(source, importer_id, importer_version,
/// settings_json, schema_version, target)` order, so the empty
/// settings string and fixed source bytes make the key depend
/// only on the target (`"desktop"` / `"mobile"`).
fn export_manifest_key(target: &str) -> dabi_assets::CookKey {
    dabi_assets::CookKey::compute(b"dabi-export-manifest", "dabi_export", "1", "", 1, target)
}

/// Required field `field` of a manifest JSON object (`context`
/// is `""` for the top level, or e.g. `"textures[0]"` for an
/// entry). The error names the field: `export manifest missing
/// <field>` at the top level (so a missing `scene_key` reads
/// exactly `export manifest missing scene_key`).
fn manifest_required<'a>(
    object: &'a serde_json::Map<String, serde_json::Value>,
    field: &str,
    context: &str,
) -> Result<&'a serde_json::Value, String> {
    object.get(field).ok_or_else(|| {
        if context.is_empty() {
            format!("export manifest missing {field}")
        } else {
            format!("export manifest {context} missing {field}")
        }
    })
}

/// Required string field of a manifest JSON object (see
/// [`manifest_required`]).
fn manifest_string_field(
    object: &serde_json::Map<String, serde_json::Value>,
    field: &str,
    context: &str,
) -> Result<String, String> {
    let label = if context.is_empty() {
        field.to_owned()
    } else {
        format!("{context}.{field}")
    };
    manifest_required(object, field, context)?
        .as_str()
        .map(ToOwned::to_owned)
        .ok_or_else(|| format!("export manifest field {label} must be a string"))
}

/// Required non-negative integer field of a manifest JSON
/// object, converted to `usize` (see [`manifest_required`]).
fn manifest_usize_field(
    object: &serde_json::Map<String, serde_json::Value>,
    field: &str,
    context: &str,
) -> Result<usize, String> {
    let label = if context.is_empty() {
        field.to_owned()
    } else {
        format!("{context}.{field}")
    };
    let value = manifest_required(object, field, context)?
        .as_u64()
        .ok_or_else(|| format!("export manifest field {label} must be a non-negative integer"))?;
    usize::try_from(value)
        .map_err(|_| format!("export manifest field {label} must be a non-negative integer"))
}

/// Parses and validates an `export.json` manifest payload (the
/// v1 shape documented on [`ExportManifest`]): every field is
/// required and typed, and `format_version` must be
/// [`EXPORT_MANIFEST_FORMAT_VERSION`]. Strict-ish by design —
/// this parser is the reader guard for the writer schema in
/// `dabi_cli`, so a wrong shape is an error naming the field,
/// never a partial manifest.
///
/// # Errors
///
/// Strings: `parse export manifest: …` for invalid JSON;
/// `export manifest missing <field>` for a missing required
/// field (top-level and per-entry); `export manifest field
/// <label> must be …` for a mistyped field; and `unsupported
/// export format_version <n>` when `format_version` is not 1.
pub fn parse_export_manifest(bytes: &[u8]) -> Result<ExportManifest, String> {
    let value: serde_json::Value =
        serde_json::from_slice(bytes).map_err(|error| format!("parse export manifest: {error}"))?;
    let Some(object) = value.as_object() else {
        return Err("export manifest must be a JSON object".to_owned());
    };
    let version = manifest_required(object, "format_version", "")?
        .as_u64()
        .ok_or_else(|| {
            "export manifest field format_version must be a non-negative integer".to_owned()
        })?;
    if version != u64::from(EXPORT_MANIFEST_FORMAT_VERSION) {
        return Err(format!("unsupported export format_version {version}"));
    }
    let project = manifest_string_field(object, "project", "")?;
    let target = manifest_string_field(object, "target", "")?;
    let scene_key = manifest_string_field(object, "scene_key", "")?;
    let Some(texture_entries) = manifest_required(object, "textures", "")?.as_array() else {
        return Err("export manifest field textures must be an array".to_owned());
    };
    let mut textures = Vec::with_capacity(texture_entries.len());
    for (index, entry) in texture_entries.iter().enumerate() {
        let context = format!("textures[{index}]");
        let Some(entry_object) = entry.as_object() else {
            return Err(format!("export manifest {context} must be a JSON object"));
        };
        textures.push(ExportTextureRef {
            key: manifest_string_field(entry_object, "key", &context)?,
            source_index: manifest_usize_field(entry_object, "source_index", &context)?,
            bytes: manifest_usize_field(entry_object, "bytes", &context)?,
        });
    }
    let Some(audio_entries) = manifest_required(object, "audios", "")?.as_array() else {
        return Err("export manifest field audios must be an array".to_owned());
    };
    let mut audios = Vec::with_capacity(audio_entries.len());
    for (index, entry) in audio_entries.iter().enumerate() {
        let context = format!("audios[{index}]");
        let Some(entry_object) = entry.as_object() else {
            return Err(format!("export manifest {context} must be a JSON object"));
        };
        audios.push(ExportAudioRef {
            key: manifest_string_field(entry_object, "key", &context)?,
            source_index: manifest_usize_field(entry_object, "source_index", &context)?,
            bytes: manifest_usize_field(entry_object, "bytes", &context)?,
        });
    }
    Ok(ExportManifest {
        project,
        target,
        scene_key,
        textures,
        audios,
        // `version` was just checked equal to the supported
        // version, so the constant is the parsed value.
        format_version: EXPORT_MANIFEST_FORMAT_VERSION,
    })
}

/// Finds and parses the `export.json` manifest entry of an open
/// pack, trying both targets in order (`"desktop"`, then
/// `"mobile"`; the key mirrors `dabi_cli`'s
/// `export_manifest_key` — see `export_manifest_key`).
///
/// - Neither target's entry present → `Ok(None)` (the caller
///   may fall back to scanning a plain handwritten pack).
/// - An entry present → `Ok(Some(manifest))`, or a parse error
///   from [`parse_export_manifest`] propagated as `Err`.
///
/// Strictness (pinned by tests): a present-but-corrupt manifest
/// (invalid JSON, a missing field, an unsupported
/// `format_version`, or a checksum failure when reading the
/// entry) is an `Err`, **not** `None` — callers must not
/// silently scan-fallback past a broken manifest. Only its
/// absence falls back.
pub fn manifest_for_pack(
    pack: &dabi_assets::PackReader<'_>,
) -> Result<Option<ExportManifest>, String> {
    for target in ["desktop", "mobile"] {
        let key = export_manifest_key(target);
        let payload = pack.get(&key).map_err(|error| {
            format!(
                "read export manifest entry {target} ({}): {error}",
                key.as_str()
            )
        })?;
        if let Some(payload) = payload {
            return Ok(Some(parse_export_manifest(payload)?));
        }
    }
    Ok(None)
}

/// Scan-heuristic scene load over an open pack: entries are
/// tried in pack-index order, and the first entry whose payload
/// parses as a [`dabi_scene_types::SceneFile`] with
/// `format_version == 1`
/// ([`dabi_scene_types::SCENE_FORMAT_VERSION`]) and a non-empty
/// `scene.meshes` (or a terrain spec, which generates a mesh) wins;
/// texture (`KTX2`), manifest, and any
/// other payloads simply fail that parse (or its checks) and
/// are skipped, as are entries whose checksum fails. This is
/// the legacy path for plain handwritten packs with no
/// `export.json` manifest entry — see
/// [`load_scene_from_pak_manifest`] for when it runs.
fn load_scene_from_pak_scan(
    reader: &dabi_assets::PackReader<'_>,
) -> Result<LoadedRuntimeScene, String> {
    for entry in reader.entries() {
        let key = dabi_assets::CookKey(entry.key.clone());
        // Entries that fail their checksum (or vanish, which
        // cannot happen for an opened pack) are not scene
        // candidates; the scan moves on (see docs).
        let Ok(Some(payload)) = reader.get(&key) else {
            continue;
        };
        let Ok(file) = serde_json::from_slice::<dabi_scene_types::SceneFile>(payload) else {
            continue;
        };
        if file.format_version != dabi_scene_types::SCENE_FORMAT_VERSION
            || (file.scene.meshes.is_empty() && file.terrain.is_none())
        {
            continue;
        }
        return loaded_from_scene_file(file, PathBuf::from("<pak>"));
    }
    Err("no scene entry found in pack".to_owned())
}

/// Load a runtime scene from in-memory `.dabipak` `bytes`
/// (no filesystem access), tagging the result
/// `source_path = "<pak>"`, guided by the pack's `export.json`
/// manifest entry when one is present.
///
/// Manifest-guided path: the manifest entry is located by key
/// (`"desktop"` then `"mobile"`, via [`manifest_for_pack`]),
/// parsed strictly ([`parse_export_manifest`]), and its
/// `scene_key` selects exactly one pack entry, whose payload
/// must parse as a [`dabi_scene_types::SceneFile`] with
/// `format_version == 1` and non-empty meshes (or a terrain spec).
/// This makes
/// multi-scene packs deterministic (the scan heuristic alone
/// resolves to the first scene entry in key order).
///
/// Strictness: a present-but-broken manifest (corrupt JSON,
/// missing `scene_key`, unsupported `format_version`, a
/// `scene_key` naming no pack entry, or an unparsable /
/// wrong-version scene payload) is an `Err` — there is **no**
/// scan fallback past a broken manifest, so a corrupt export
/// cannot silently load the wrong scene. The scan fallback
/// (`load_scene_from_pak_scan`) runs only when neither target
/// has a manifest entry, keeping plain handwritten packs
/// working exactly as before.
///
/// The winning scene finishes through the shared
/// `finish_loaded` rule (mesh index 0, material base color),
/// exactly like [`load_scene_any`]'s other paths.
///
/// # Errors
///
/// Strings: `open pack: …` when `bytes` are not a valid v1
/// pack; the manifest errors documented on
/// [`parse_export_manifest`] / [`manifest_for_pack`];
/// `export manifest scene_key <key>: …` for an invalid hex
/// key, `export manifest scene_key <key> not found in pack`
/// for a dangling reference, `parse scene entry <key>: …` /
/// `scene entry <key> has unsupported scene format_version …`
/// for an invalid guided payload; `terrain: …` for an invalid
/// persisted terrain spec; and, on the scan path only,
/// exactly `"no scene entry found in pack"`.
pub fn load_scene_from_pak_manifest(bytes: &[u8]) -> Result<LoadedRuntimeScene, String> {
    let reader =
        dabi_assets::PackReader::open(bytes).map_err(|error| format!("open pack: {error}"))?;
    let Some(manifest) = manifest_for_pack(&reader)? else {
        return load_scene_from_pak_scan(&reader);
    };
    let scene_key = dabi_assets::CookKey::from_hex(&manifest.scene_key)
        .map_err(|error| format!("export manifest scene_key {}: {error}", manifest.scene_key))?;
    let payload = reader
        .get(&scene_key)
        .map_err(|error| format!("read scene entry {}: {error}", manifest.scene_key))?
        .ok_or_else(|| {
            format!(
                "export manifest scene_key {} not found in pack",
                manifest.scene_key
            )
        })?;
    let file: dabi_scene_types::SceneFile = serde_json::from_slice(payload)
        .map_err(|error| format!("parse scene entry {}: {error}", manifest.scene_key))?;
    if file.format_version != dabi_scene_types::SCENE_FORMAT_VERSION {
        return Err(format!(
            "scene entry {} has unsupported scene format_version {}",
            manifest.scene_key, file.format_version
        ));
    }
    if file.scene.meshes.is_empty() && file.terrain.is_none() {
        return Err("no meshes".to_owned());
    }
    loaded_from_scene_file(file, PathBuf::from("<pak>"))
}

/// Load a runtime scene from in-memory `.dabipak` `bytes` (no
/// filesystem access), tagging the result `source_path =
/// "<pak>"`.
///
/// Behavior superset of the original scan-only loader: this is
/// now a thin wrapper over [`load_scene_from_pak_manifest`] —
/// packs carrying an `export.json` manifest entry resolve
/// deterministically through their `scene_key` (a broken
/// manifest is a strict error, never a silent scan), while
/// packs without a manifest entry keep the legacy scan
/// heuristic unchanged (first entry parsing as a v1
/// [`dabi_scene_types::SceneFile`] with meshes, in pack-index
/// order). See [`load_scene_from_pak_manifest`] for the full
/// contract and error strings.
pub fn load_scene_from_pak(bytes: &[u8]) -> Result<LoadedRuntimeScene, String> {
    load_scene_from_pak_manifest(bytes)
}

/// Extract the `scene` query parameter from a URL search string
/// (the `window.location.search` value on web, e.g.
/// `"?scene=scene.dabipak"`), returning its decoded value.
///
/// This is a small manual parse (no `UrlSearchParams` — kept
/// dependency-free and unit-testable on the desktop target,
/// since it is target-independent and wasm unit tests do not
/// run natively). Semantics (URLSearchParams-shaped, with the
/// divergences named):
///
/// - A single leading `?` is optional and stripped; a `#`
///   fragment (and everything after it) is ignored, as it is
///   not part of the query.
/// - Pairs are split on `&` (empty pairs skipped) and each pair
///   on its first `=`; a pair without `=` has an empty value.
/// - Keys and values are both percent-decoded (see
///   `percent_decode_query_component`); the key must decode to
///   exactly `scene` (case-sensitive).
/// - The first `scene` pair wins (like
///   `URLSearchParams.get`); later duplicates are ignored.
/// - `None` when no `scene` pair is present. A present-but-empty
///   value (`?scene=` or bare `?scene`) returns `Some("")` —
///   faithful to `URLSearchParams.get`; the wasm entry treats
///   an empty URL as a load failure (error status + embedded
///   fallback) rather than fetching the page itself.
#[must_use]
pub fn scene_url_from_search(search: &str) -> Option<String> {
    let query = search.strip_prefix('?').unwrap_or(search);
    let query = query.split('#').next().unwrap_or(query);
    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (raw_key, raw_value) = pair.split_once('=').unwrap_or((pair, ""));
        if percent_decode_query_component(raw_key) == "scene" {
            return Some(percent_decode_query_component(raw_value));
        }
    }
    None
}

/// Percent-decode one query component: `+` becomes a space
/// (query-string semantics, so a literal plus must arrive as
/// `%2B`), `%XX` with two hex digits becomes that byte, and an
/// invalid `%` sequence (non-hex digits or truncated at the end
/// of input) is kept literal — the `%` and following characters
/// pass through unchanged. Decoded bytes are interpreted as
/// UTF-8 with lossy replacement for invalid sequences (query
/// strings here are ASCII URLs, where decoding is exact).
fn percent_decode_query_component(input: &str) -> String {
    fn hex_value(byte: u8) -> Option<u8> {
        match byte {
            b'0'..=b'9' => Some(byte - b'0'),
            b'a'..=b'f' => Some(byte - b'a' + 10),
            b'A'..=b'F' => Some(byte - b'A' + 10),
            _ => None,
        }
    }
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        match bytes[index] {
            b'+' => {
                out.push(b' ');
                index += 1;
            }
            b'%' => {
                let decoded = if index + 2 < bytes.len() {
                    // index+2 is a valid position (needs index+2 <= len-1).
                    match (hex_value(bytes[index + 1]), hex_value(bytes[index + 2])) {
                        (Some(high), Some(low)) => Some(high << 4 | low),
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some(byte) = decoded {
                    out.push(byte);
                    index += 3;
                } else {
                    // Invalid/truncated escape: keep '%' literal
                    // (the following chars are copied next rounds).
                    out.push(b'%');
                    index += 1;
                }
            }
            byte => {
                out.push(byte);
                index += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Runtime audio state for the scene's first audio clip
/// (`scene.audios[0]`, the documented v1 first-audio rule): the
/// offline mixer the windowed draw renders chunks from (and the
/// headless smoke renders its 0.5 s proof from), plus the counters
/// smoke/tests assert on.
#[derive(Debug, Clone)]
pub struct RuntimeAudio {
    /// Offline mixer fixed at the clip's sample rate / channels
    /// (constructed so in [`prepare_audio`]).
    pub mixer: dabi_audio::Mixer,
    /// Decoded clip sample rate in Hz (== `mixer.sample_rate`).
    pub source_rate: u32,
    /// Decoded clip channel count (== `mixer.channels`).
    pub source_channels: u16,
    /// Total frames rendered through this state (incremented by
    /// [`render_audio_chunk`]).
    pub pushed_frames: u64,
    /// Total frames in the decoded clip (the loop length).
    pub decoded_frames: usize,
    /// Retained copy of the decoded clip used to re-voice the loop
    /// when the mixer runs empty. Memory: the clip's decoded f32
    /// samples are held twice in v1 (the sounding voice inside
    /// `mixer` plus this copy) — accepted, documented cost; a
    /// restartable-voice mixer API would remove the copy later,
    /// but `dabi_audio` is not edited by this slice.
    pub loop_pcm: dabi_audio::PcmData,
    /// Current loop-voice id in `mixer`, as returned by the most
    /// recent `add_voice` (at prepare time or at a loop restart
    /// inside [`render_audio_chunk`]). `dabi_audio::VoiceId`s are
    /// plain indices, unstable across voice removals: between the
    /// chunk that finishes the clip and the next chunk this may
    /// name a removed (stale) voice — `set_voice_pan` on it then
    /// harmlessly returns `false`, and the restart re-applies the
    /// stored pan to the fresh voice.
    pub voice_id: Option<dabi_audio::VoiceId>,
    /// Latest camera-relative pan in `[-1.0, 1.0]` (`-1` hard left,
    /// `+1` hard right), set by [`update_spatial`] (default `0.0`).
    /// Applied to the mixer only for a mono voice in a stereo mixer
    /// (the mixer's pan law — see [`update_spatial`]).
    pub spatial_pan: f32,
    /// Latest spatial distance gain in `[0.0, 1.0]`, set by
    /// [`update_spatial`] (default `1.0`, the identity the headless
    /// smoke uses). Staged at render time by scaling the mixed
    /// chunk in [`render_audio_chunk`] — there is no mixer
    /// voice-gain setter, so this is a runtime-layer post-scale,
    /// not a true bus/voice gain.
    pub spatial_gain: f32,
    /// Latest occluded fraction of the penumbra fan in `[0.0, 1.0]`
    /// (`0.0` = clear or no world, `1.0` = every ray blocked), set by
    /// [`update_spatial_occluded`] and consumed by [`render_audio_chunk`]
    /// through [`occlusion_lowpass_cutoff`]. Fraction `0.0` bypasses the
    /// occlusion filter bit-exactly.
    pub occlusion_blocked_fraction: f32,
    /// Persistent per-channel occlusion low-pass state, driven from
    /// `occlusion_blocked_fraction` in [`render_audio_chunk`]. Its
    /// channel count must match `mixer.channels` (prepared audio builds
    /// it from `source_channels == mixer.channels`; manually built
    /// states pass the mixer channel count to
    /// [`SpatialOcclusionFilter::new`]). Filter state persists across
    /// chunks so muffling has no per-chunk reset click.
    pub occlusion_filter: SpatialOcclusionFilter,
}

/// Prepare runtime audio for `scene` (first-audio-only v1):
/// decode `scene.audios[0]` and return a [`RuntimeAudio`] holding
/// one sounding voice at gain `1.0`.
///
/// Source resolution:
///
/// - No audios → `Ok(None)` (no audio state at all).
/// - [`AudioSource::Embedded`] → `dabi_audio::decode_audio` over
///   the stored encoded bytes.
/// - [`AudioSource::External`] → the relative path is resolved
///   against the parent directory of `source_path` (the loaded
///   scene's real file path) and read from disk, then decoded the
///   same way. When `source_path` is the synthetic `"<pak>"` tag
///   (in-memory pak load — no sibling files exist to resolve
///   against) this is an `Err`:
///   `external audio cannot play without files in v1: <path>`.
///   A `.dabipak` loaded from a real file keeps its real path, so
///   its external clips resolve next to the pack file.
///
/// The mixer is created at the decoded clip's own rate/channels,
/// so its voice can never hit the mixer's mismatched-rate skip
/// rule (mismatched voices never finish — see `dabi_audio::Mixer`);
/// that is what makes the loop-restart check in
/// [`render_audio_chunk`] sound: `active_voices() == 0` genuinely
/// means the clip ended. There is no resampling in v1: if the
/// output device's rate/channels differ from the clip's, the
/// windowed wiring falls back to a silent sink instead (see
/// [`audio_rate_compatible`] / `open_audio_sink`).
///
/// Errors are strings: `decode audio: …` for embedded decode
/// failures, `read audio <path>: …` for external read failures,
/// and the `external audio cannot play …` line above.
pub fn prepare_audio(
    scene: &CanonicalScene,
    source_path: &Path,
) -> Result<Option<RuntimeAudio>, String> {
    let Some(audio) = scene.audios.first() else {
        return Ok(None);
    };
    let bytes = match &audio.source {
        AudioSource::Embedded { bytes, .. } => bytes.clone(),
        AudioSource::External { relative_path } => {
            if source_path == Path::new("<pak>") {
                return Err(format!(
                    "external audio cannot play without files in v1: {relative_path}"
                ));
            }
            let parent = source_path.parent().unwrap_or_else(|| Path::new(""));
            let resolved = parent.join(relative_path);
            std::fs::read(&resolved)
                .map_err(|error| format!("read audio {}: {error}", resolved.display()))?
        }
    };
    let pcm = dabi_audio::decode_audio(&bytes).map_err(|error| format!("decode audio: {error}"))?;
    let decoded_frames = pcm.frames();
    let source_rate = pcm.sample_rate;
    let source_channels = pcm.channels;
    let loop_pcm = pcm.clone();
    let mut mixer = dabi_audio::Mixer::new(source_rate, source_channels);
    let voice_id = mixer.add_voice(pcm, 1.0);
    let occlusion_filter =
        SpatialOcclusionFilter::new(source_rate, usize::from(source_channels.max(1)));
    Ok(Some(RuntimeAudio {
        mixer,
        source_rate,
        source_channels,
        pushed_frames: 0,
        decoded_frames,
        loop_pcm,
        voice_id: Some(voice_id),
        spatial_pan: 0.0,
        spatial_gain: 1.0,
        occlusion_blocked_fraction: 0.0,
        occlusion_filter,
    }))
}

/// Distance falloff coefficient of [`spatial_pan_gain`], per metre:
/// `gain = 1.0 / (1.0 + SPATIAL_GAIN_FALLOFF_PER_METRE * dist)`
/// (dist `0` → `1.0`; `10` m → `0.4`).
pub const SPATIAL_GAIN_FALLOFF_PER_METRE: f32 = 0.15;

/// Pure camera-relative spatialization for the single looping
/// voice: `(pan, gain)` for a source at `source_pos` heard by a
/// listener at `listener_pos` facing along the orbit camera's
/// forward (listener at `centre + R*(0,0,2.4)`, so the view
/// direction is perpendicular to `listener_right` — see
/// [`orbit_camera`]).
///
/// - `pan = clamp(dot(normalize(source - listener), listener_right),
///   -1, 1)`: a source dead ahead pans `0`, hard right `+1`, hard
///   left `-1` (`listener_right` is expected unit-length, as
///   [`orbit_camera`] returns; the clamp keeps a longer vector
///   from panicking).
/// - `gain = 1.0 / (1.0 + 0.15 * dist)` (see
///   [`SPATIAL_GAIN_FALLOFF_PER_METRE`]).
/// - Coincident source (`dist < 1e-6`) → `(0.0, 1.0)`.
/// - Any non-finite input component (or a non-finite distance from
///   overflowing finite inputs) → `(0.0, 0.0)`: silence rather than
///   a poisoned mix. A zero `listener_right` is finite and pans `0`
///   at the distance gain.
#[must_use]
pub fn spatial_pan_gain(
    listener_pos: [f32; 3],
    listener_right: [f32; 3],
    source_pos: [f32; 3],
) -> (f32, f32) {
    let finite = listener_pos
        .iter()
        .chain(listener_right.iter())
        .chain(source_pos.iter())
        .all(|value| value.is_finite());
    if !finite {
        return (0.0, 0.0);
    }
    let to_source = Vec3::from(source_pos) - Vec3::from(listener_pos);
    let dist = to_source.length();
    if !dist.is_finite() {
        return (0.0, 0.0);
    }
    if dist < 1e-6 {
        return (0.0, 1.0);
    }
    let pan = (to_source / dist)
        .dot(Vec3::from(listener_right))
        .clamp(-1.0, 1.0);
    let gain = 1.0 / (1.0 + SPATIAL_GAIN_FALLOFF_PER_METRE * dist);
    (pan, gain)
}

/// Apply `audio.spatial_pan` to the current loop voice through the
/// mixer — but only where the mixer's pan law applies: a mono
/// voice (`source_channels == 1`) rendered into a stereo mixer
/// (`mixer.channels == 2`). Everywhere else the mixer ignores pan
/// anyway (stereo voices are passed through, mono/mono renders
/// mono), so the setter is skipped and the computed pan stays
/// bookkeeping in `audio.spatial_pan`. A stale `voice_id` (the
/// clip finished and was removed; see [`RuntimeAudio::voice_id`])
/// makes the setter return `false` — harmless: the loop restart
/// in [`render_audio_chunk`] re-applies the stored pan.
fn apply_spatial_pan(audio: &mut RuntimeAudio) {
    if audio.source_channels == 1
        && audio.mixer.channels == 2
        && let Some(voice_id) = audio.voice_id
    {
        let _ = audio.mixer.set_voice_pan(voice_id, audio.spatial_pan);
    }
}

/// Spatialize `audio`'s single looping voice for this frame:
/// compute `(pan, gain)` with [`spatial_pan_gain`], store them on
/// `audio` (`spatial_pan` / `spatial_gain`), and push the pan into
/// the mixer where its pan law applies (see `apply_spatial_pan`).
///
/// The gain is *not* pushed into the mixer — `dabi_audio` has no
/// voice-gain setter — it is staged at this runtime layer:
/// [`render_audio_chunk`] scales every rendered sample by
/// `audio.spatial_gain` after mixing. That post-scale works for
/// every channel layout (mono, stereo, …), so a stereo source —
/// whose pan the mixer ignores — still gets the distance gain.
///
/// Honest current-pipeline note: [`prepare_audio`] builds the
/// mixer at the clip's own channels, so for prepared audio the
/// pan *setter* is presently inert (mono clip → mono mixer, pan
/// law needs stereo; stereo clip → stereo mixer, pan ignored).
/// The stored pan becomes audible when a stereo mixer hosts a
/// mono voice (a manually built [`RuntimeAudio`], or a future
/// device-format mixer). The windowed draw calls this once per
/// frame before pushing its chunk; the headless smoke never
/// calls it (identity gain `1.0`).
pub fn update_spatial(
    audio: &mut RuntimeAudio,
    listener_pos: [f32; 3],
    listener_right: [f32; 3],
    source_pos: [f32; 3],
) {
    // The no-world path: occlusion defaults to the identity factor
    // (see [`update_spatial_occluded`]), so this stays exactly the
    // pre-occlusion behaviour for callers without a physics world.
    update_spatial_occluded(audio, listener_pos, listener_right, source_pos, None);
}

/// Gain factor applied when a physics raycast finds the listener →
/// source path blocked (see [`occlusion_gain`]): `0.25` ≈ −12 dB —
/// clearly muffled, still audible behind the blocker. Since the
/// graded-penumbra slice this is the *fully-blocked* multiplier:
/// [`occlusion_gain_graded`] interpolates linearly from `1.0`
/// (no ray blocked) down to this value (every penumbra ray
/// blocked), so a fully blocked source keeps the exact v1
/// behaviour.
pub const OCCLUDED_GAIN: f32 = 0.25;

/// Emitter-end margin of [`occlusion_gain`], in meters: a hit less
/// than this far short of the source distance is treated as the
/// source's own supporting geometry (emitters are transform points
/// that typically sit on or inside the mesh/node they are attached
/// to), not as a blocker. `0.5` m covers ordinary node/mesh bounds
/// without letting a genuinely intermediate wall through.
pub const OCCLUSION_EMITTER_EPSILON: f32 = 0.5;

/// Minimum hit distance, in meters, that [`occlusion_gain`]
/// treats as a real blocker. Hits closer than this are numerical
/// noise (a ray starting inside/against a collider can report
/// ~`0`), so they never occlude. Deliberately tiny: a wall `0.3` m
/// from the listener is real geometry and *does* occlude (pinned
/// by a test in `tests/audio_occlusion.rs`).
pub const OCCLUSION_MIN_HIT_DISTANCE: f32 = 0.05;

/// Lateral offset, in meters, of the two penumbra ray origins in
/// [`spatial_pan_gain_occluded`]: the offset origins sit
/// `±OCCLUSION_PENUMBRA_OFFSET` along the listener's lateral axis
/// from the listener position, and all three rays fan into the
/// emitter point. `0.35` m is roughly head-width scale — wide
/// enough that a doorframe/wall edge between listener and emitter
/// separates the rays, narrow enough that ordinary occluders
/// still block all three. Horizontal (listener-right) offsets
/// only: walls and doorframes occlude horizontally, and a
/// vertical pair would double the cast cost for marginal gain.
pub const OCCLUSION_PENUMBRA_OFFSET: f32 = 0.35;

/// Pure per-ray occlusion predicate factor for one listener →
/// source ray: `OCCLUDED_GAIN` when the ray is blocked, `1.0`
/// otherwise. [`spatial_pan_gain_occluded`] combines the three
/// penumbra rays' per-ray verdicts with [`occlusion_gain_graded`];
/// this single-ray predicate is unchanged from the binary v1
/// (it is also the whole test when the penumbra degenerates to
/// the centre ray only).
///
/// - `hit_distance` is the distance to the closest collider hit
///   along the ray ([`None`] = clear path → `1.0`).
/// - A hit occludes only when it lies strictly between the
///   start-inside guard and the emitter margin:
///   `OCCLUSION_MIN_HIT_DISTANCE <= hit < source_distance -
///   OCCLUSION_EMITTER_EPSILON`. A hit at or beyond the emitter
///   (within the epsilon margin, e.g. the emitter's own supporting
///   geometry) does not occlude.
/// - Non-finite `hit_distance`/`source_distance` → `1.0`: no
///   occlusion decision is possible. (Non-finite geometry is
///   already silenced by [`spatial_pan_gain`]'s `(0.0, 0.0)`
///   guard; this factor only ever scales a finite gain further.)
#[must_use]
pub fn occlusion_gain(hit_distance: Option<f32>, source_distance: f32) -> f32 {
    let Some(hit) = hit_distance else {
        return 1.0;
    };
    if !hit.is_finite() || !source_distance.is_finite() {
        return 1.0;
    }
    if hit < OCCLUSION_MIN_HIT_DISTANCE {
        return 1.0;
    }
    if hit < source_distance - OCCLUSION_EMITTER_EPSILON {
        OCCLUDED_GAIN
    } else {
        1.0
    }
}

/// Pure graded-occlusion multiplier for `blocked_rays` of
/// `total_rays` penumbra rays blocked: linear interpolation
/// between `1.0` (none blocked) and [`OCCLUDED_GAIN`] (all
/// blocked), `1.0 - f * (1.0 - OCCLUDED_GAIN)` with
/// `f = blocked_rays / total_rays`. For the 3-ray penumbra the
/// possible multipliers are exactly `1.0`, `0.75`, `0.5`, `0.25`.
///
/// Edge cases (no panics, never below [`OCCLUDED_GAIN`]):
/// `total_rays == 0` → `1.0` (no rays, no occlusion decision);
/// `blocked_rays > total_rays` clamps `f` to `1.0`, i.e.
/// [`OCCLUDED_GAIN`].
/// Blocked fraction `f = min(blocked_rays, total_rays) / total_rays` in
/// `[0.0, 1.0]` for the penumbra fan (`0.0` when `total_rays == 0` or
/// no ray is blocked). [`occlusion_gain_graded`] turns this fraction
/// into the gain multiplier `1 - f·(1 - OCCLUDED_GAIN)`, and
/// [`occlusion_lowpass_cutoff`] turns the same fraction into the
/// occlusion filter cutoff — one shared fraction drives both loudness
/// and muffling.
#[must_use]
#[allow(clippy::cast_precision_loss)] // ray counts are ≤ 3 by construction; exact in f32
pub fn occlusion_blocked_fraction(blocked_rays: u32, total_rays: u32) -> f32 {
    if total_rays == 0 {
        return 0.0;
    }
    blocked_rays.min(total_rays) as f32 / total_rays as f32
}

#[must_use]
pub fn occlusion_gain_graded(blocked_rays: u32, total_rays: u32) -> f32 {
    if total_rays == 0 {
        return 1.0;
    }
    let fraction = occlusion_blocked_fraction(blocked_rays, total_rays);
    1.0 - fraction * (1.0 - OCCLUDED_GAIN)
}

/// Cutoff in Hz of the occlusion low-pass when nothing blocks the
/// listener → source path (`blocked_fraction == 0`): 20 kHz, i.e. at or
/// above the top of normal hearing — and the filter is *bypassed*
/// entirely at fraction `0` so the open path is bit-exact.
pub const OCCLUSION_LOWPASS_OPEN_HZ: f32 = 20_000.0;

/// Cutoff in Hz of the occlusion low-pass when every penumbra ray is
/// blocked (`blocked_fraction == 1`): 800 Hz. Combined with the
/// [`OCCLUDED_GAIN`] loudness factor this makes a wall-blocked source
/// both quieter and muffled (a 4 kHz tone is attenuated ~28 dB by the
/// second-order lowpass on top of the 0.25 gain, while a 200 Hz tone
/// passes the filter at ~0 dB).
pub const OCCLUSION_LOWPASS_CLOSED_HZ: f32 = 800.0;

/// Pure cutoff mapping for the occlusion low-pass: `None` when
/// `blocked_fraction <= 0.0` or non-finite (bypass — no filtering at
/// all), otherwise a cutoff interpolated in log2 frequency between
/// [`OCCLUSION_LOWPASS_OPEN_HZ`] and [`OCCLUSION_LOWPASS_CLOSED_HZ`]:
///
/// `cutoff(f) = OPEN * (CLOSED / OPEN)^f` for `f = clamp(f, 0, 1)`,
/// with exact endpoints `f >= 1` → `Some(CLOSED)` (800 Hz) and
/// monotonic decreasing in between (`f = 0.5` → 4 kHz). Fraction `0`
/// returns `None` so callers bypass the filter bit-exactly rather than
/// running a near-transparent 20 kHz section.
#[must_use]
pub fn occlusion_lowpass_cutoff(blocked_fraction: f32) -> Option<f32> {
    if !blocked_fraction.is_finite() || blocked_fraction <= 0.0 {
        return None;
    }
    if blocked_fraction >= 1.0 {
        return Some(OCCLUSION_LOWPASS_CLOSED_HZ);
    }
    let ratio = OCCLUSION_LOWPASS_CLOSED_HZ / OCCLUSION_LOWPASS_OPEN_HZ;
    Some(OCCLUSION_LOWPASS_OPEN_HZ * ratio.powf(blocked_fraction))
}

/// Persistent per-channel occlusion low-pass for [`RuntimeAudio`],
/// wrapping one [`dabi_audio::Biquad`] (Butterworth `Q = 1/√2`) per
/// channel. [`SpatialOcclusionFilter::configure`] recomputes the RBJ
/// coefficients when the mapped cutoff changes (per chunk — coefficient
/// update is per-chunk, state is preserved across coefficient changes
/// so changing occlusion does not click/restart the filter); the
/// steady-state render path allocates nothing.
///
/// Bypass contract: when [`occlusion_lowpass_cutoff`] is `None`
/// (`blocked_fraction <= 0` or non-finite), or when the filter cannot be
/// built (e.g. a manually built zero-rate [`RuntimeAudio`]),
/// [`SpatialOcclusionFilter::is_active`] is `false`,
/// [`SpatialOcclusionFilter::process_interleaved`] leaves samples
/// bit-identical, and the coefficient filters are reset to exact
/// identity with zeroed state — so re-enabling occlusion starts from a
/// clean filter and the clear path stays bit-exact.
///
/// Channel layout: `channels` is the interleaved frame width; batches
/// are processed as whole frames and a trailing partial frame is left
/// untouched (matching the mixer's floor-frame convention).
#[derive(Clone, Debug)]
pub struct SpatialOcclusionFilter {
    sample_rate: u32,
    channels: usize,
    active_cutoff_hz: Option<f32>,
    filters: Vec<dabi_audio::Biquad>,
}

impl SpatialOcclusionFilter {
    /// Create an inactive (exact identity, zero-state) filter for
    /// `sample_rate` Hz and `channels` interleaved channels
    /// (`channels.max(1)`).
    #[must_use]
    pub fn new(sample_rate: u32, channels: usize) -> Self {
        let channels = channels.max(1);
        Self {
            sample_rate,
            channels,
            active_cutoff_hz: None,
            filters: vec![dabi_audio::Biquad::identity(); channels],
        }
    }

    /// Whether the filter is currently active (a non-bypassed cutoff is
    /// configured). When `false`, processing is a bit-exact no-op.
    #[must_use]
    pub const fn is_active(&self) -> bool {
        self.active_cutoff_hz.is_some()
    }

    /// Cutoff currently configured in Hz, or `None` when bypassed
    /// (mirrors [`occlusion_lowpass_cutoff`]).
    #[must_use]
    pub const fn active_cutoff_hz(&self) -> Option<f32> {
        self.active_cutoff_hz
    }

    /// Reconfigure from the latest `blocked_fraction` (per-chunk update;
    /// same-target calls are a no-op so coefficient bits and state stay
    /// untouched across chunks). Changing to another active cutoff
    /// replaces coefficients on every channel while preserving each
    /// channel's filter state; switching to bypass resets every channel
    /// to exact identity with zeroed state.
    pub fn configure(&mut self, blocked_fraction: f32) {
        let target = occlusion_lowpass_cutoff(blocked_fraction);
        match (target, self.active_cutoff_hz) {
            (None, None) => return,
            (Some(new_cutoff), Some(old_cutoff))
                if new_cutoff.to_bits() == old_cutoff.to_bits() =>
            {
                return;
            }
            _ => {}
        }
        let Some(cutoff) = target else {
            self.active_cutoff_hz = None;
            for filter in &mut self.filters {
                *filter = dabi_audio::Biquad::identity();
            }
            return;
        };
        if let Ok(fresh) =
            dabi_audio::Biquad::lowpass(self.sample_rate, cutoff, std::f32::consts::FRAC_1_SQRT_2)
        {
            let coeffs = fresh.coeffs();
            for filter in &mut self.filters {
                filter.set_coeffs(coeffs);
            }
            self.active_cutoff_hz = Some(cutoff);
        } else {
            // Invalid construction rate (e.g. manually built 0 Hz):
            // degrade to bit-exact bypass, never corrupt the mix.
            self.active_cutoff_hz = None;
            for filter in &mut self.filters {
                *filter = dabi_audio::Biquad::identity();
            }
        }
    }

    /// Filter an interleaved buffer in place through the per-channel
    /// low-pass. Bypassed (inactive) calls leave `buffer` bit-identical;
    /// a trailing partial frame (`buffer.len() % channels`) is untouched.
    pub fn process_interleaved(&mut self, buffer: &mut [f32]) {
        if self.active_cutoff_hz.is_none() {
            return;
        }
        let channels = self.channels;
        let frames = buffer.len() / channels;
        let usable = &mut buffer[..frames * channels];
        for frame in usable.chunks_exact_mut(channels) {
            for (sample, filter) in frame.iter_mut().zip(&mut self.filters) {
                *sample = filter.process_sample(*sample);
            }
        }
    }
}

/// [`spatial_pan_gain`] plus graded physics occlusion: when
/// `world` is `Some`, up to three fan rays are cast through
/// `dabi_physics` — the centre ray listener → source, plus two
/// penumbra rays whose origins are offset `±`
/// [`OCCLUSION_PENUMBRA_OFFSET`] along the listener's lateral
/// axis, all three converging on the source point (fan rays
/// model a point source behind an edge and keep the per-ray
/// emitter-epsilon semantics identical to the v1 centre ray).
/// Each ray is judged by the unchanged [`occlusion_gain`]
/// predicate against *its own* length, and the distance gain is
/// multiplied by [`occlusion_gain_graded`] of the blocked count:
/// fully blocked (3/3) is exactly the v1 `×OCCLUDED_GAIN`, an
/// edge blocker covering one or two rays gives the intermediate
/// `0.75` / `0.5` steps. The pan is returned unchanged — occlusion
/// never shifts pan. This pure gain function returns only `(pan,
/// gain)`; the same blocked fraction also drives the runtime
/// low-pass muffling ([`occlusion_lowpass_cutoff`],
/// [`SpatialOcclusionFilter`]) staged by [`update_spatial_occluded`]
/// and [`render_audio_chunk`].
///
/// Lateral axis: the component of `listener_right` perpendicular
/// to the listener → source direction, renormalized — only that
/// component actually spreads the fan (a listener-right aimed
/// straight at the source carries no lateral information). When
/// it is degenerate (zero/non-finite `listener_right`, or right
/// parallel to the source direction) the penumbra falls back to
/// the single centre ray, i.e. exactly the v1 result. Cost: at
/// most 3 raycasts per emitter per frame (1 on the fallback),
/// bounded and deterministic.
///
/// Degraded paths never break audio: `world == None` (no physics
/// world / pure-audio callers), a coincident or non-finite source
/// (already handled by [`spatial_pan_gain`]), a raycast miss,
/// and a raycast error all degrade to the unoccluded gain — a
/// failed ray counts as *not blocked* (conservative, matching
/// the v1 miss semantics), never as silence.
///
/// Emitters have no physics body in the runtime audio model (the
/// source is a transform point — see `spatial_source_pos`), so no
/// emitter self-exclusion is needed; the listener is the orbit
/// camera and likewise owns no body. The rays are cast with no
/// excluded body. A ray starting inside a collider can report a
/// ~`0` hit, which [`occlusion_gain`]'s minimum-distance guard
/// ignores.
#[must_use]
pub fn spatial_pan_gain_occluded(
    listener_pos: [f32; 3],
    listener_right: [f32; 3],
    source_pos: [f32; 3],
    world: Option<&dabi_physics::PhysicsWorld>,
) -> (f32, f32) {
    let (pan, gain, _fraction) =
        spatial_pan_gain_occluded_parts(listener_pos, listener_right, source_pos, world);
    (pan, gain)
}

/// Shared penumbra fan: returns `(pan, occluded_gain, blocked_fraction)`
/// where `blocked_fraction` is [`occlusion_blocked_fraction`] of the
/// fan rays (`0.0` on every degraded/no-world path). [`spatial_pan_gain_occluded`]
/// discards the fraction (its public `(pan, gain)` contract is
/// unchanged); [`update_spatial_occluded`] stores it so the render path
/// can low-pass filter with the same fraction that scaled the gain.
fn spatial_pan_gain_occluded_parts(
    listener_pos: [f32; 3],
    listener_right: [f32; 3],
    source_pos: [f32; 3],
    world: Option<&dabi_physics::PhysicsWorld>,
) -> (f32, f32, f32) {
    let (pan, gain) = spatial_pan_gain(listener_pos, listener_right, source_pos);
    let Some(world) = world else {
        return (pan, gain, 0.0);
    };
    if !listener_pos
        .iter()
        .chain(source_pos.iter())
        .all(|v| v.is_finite())
    {
        return (pan, gain, 0.0);
    }
    let listener = Vec3::from(listener_pos);
    let source = Vec3::from(source_pos);
    let to_source = source - listener;
    let dist = to_source.length();
    if !dist.is_finite() || dist < 1e-6 {
        return (pan, gain, 0.0);
    }
    let dir = to_source / dist;
    // Penumbra origins: centre first, then the ± lateral pair
    // when a usable lateral axis exists (see the doc comment).
    // `total` stays 1 on the degenerate-right fallback, which is
    // exactly the v1 single-ray behaviour.
    let mut origins = [listener_pos; 3];
    let mut total_rays: u32 = 1;
    if let Some(lateral) = penumbra_lateral(listener_right, dir) {
        let offset = lateral * OCCLUSION_PENUMBRA_OFFSET;
        origins[1] = (listener + offset).to_array();
        origins[2] = (listener - offset).to_array();
        total_rays = 3;
    }
    let mut blocked_rays: u32 = 0;
    for &origin in &origins[..usize::try_from(total_rays).unwrap_or(0)] {
        let to_emitter = source - Vec3::from(origin);
        let ray_len = to_emitter.length();
        if !ray_len.is_finite() || ray_len < 1e-6 {
            continue;
        }
        let ray_dir = (to_emitter / ray_len).to_array();
        // Miss or query failure: that ray counts as not blocked
        // (conservative degrade to the unoccluded gain for this
        // ray — occlusion is an enhancement, never a reason to
        // silence or corrupt the mix).
        let hit_distance = match world.raycast(origin, ray_dir, ray_len, None) {
            Ok(Some(hit)) => Some(hit.distance),
            Ok(None) | Err(_) => None,
        };
        if occlusion_gain(hit_distance, ray_len) == OCCLUDED_GAIN {
            blocked_rays += 1;
        }
    }
    let fraction = occlusion_blocked_fraction(blocked_rays, total_rays);
    (
        pan,
        gain * occlusion_gain_graded(blocked_rays, total_rays),
        fraction,
    )
}

/// Unit lateral axis for the penumbra fan: the component of
/// `listener_right` perpendicular to the unit listener → source
/// direction `dir`, renormalized. `None` when that component is
/// unusable — non-finite/zero `listener_right`, or a right vector
/// (anti-)parallel to `dir` (component length below `1e-6`; the
/// right vector is expected unit-length, so an absolute threshold
/// is the right scale) — in which case the caller casts the
/// centre ray only (the v1 behaviour).
fn penumbra_lateral(listener_right: [f32; 3], dir: Vec3) -> Option<Vec3> {
    if !listener_right.iter().all(|v| v.is_finite()) {
        return None;
    }
    let right = Vec3::from(listener_right);
    let lateral = right - dir * right.dot(dir);
    let len = lateral.length();
    if !len.is_finite() || len < 1e-6 {
        return None;
    }
    Some(lateral / len)
}

/// [`update_spatial`] with physics occlusion: compute `(pan, gain)`
/// with [`spatial_pan_gain_occluded`] (pass `None` for exactly the
/// [`update_spatial`] behaviour), store them on `audio`, and push the
/// pan into the mixer as usual. The stored `spatial_gain` therefore
/// already includes the occlusion factor when a world is supplied;
/// [`render_audio_chunk`]'s post-scale applies the combined gain
/// unchanged.
///
/// Also stores the fan's blocked fraction on
/// `audio.occlusion_blocked_fraction` (`0.0` for no world / open path,
/// clamped `blocked / total` otherwise); [`render_audio_chunk`] maps
/// that fraction through [`occlusion_lowpass_cutoff`] and configures
/// the persistent [`SpatialOcclusionFilter`], so the fully blocked
/// case gets both the `×0.25` gain and an 800 Hz low-pass, while fully
/// clear audio bypasses the filter bit-exactly.
pub fn update_spatial_occluded(
    audio: &mut RuntimeAudio,
    listener_pos: [f32; 3],
    listener_right: [f32; 3],
    source_pos: [f32; 3],
    world: Option<&dabi_physics::PhysicsWorld>,
) {
    let (pan, gain, blocked_fraction) =
        spatial_pan_gain_occluded_parts(listener_pos, listener_right, source_pos, world);
    audio.spatial_pan = pan;
    audio.spatial_gain = gain;
    audio.occlusion_blocked_fraction = blocked_fraction;
    apply_spatial_pan(audio);
}

/// World position of the spatial-audio source for one frame: the
/// translation column (`world * origin`) of the primary mesh
/// node's current (posed, physics-overridden) draw world, falling
/// back to the first draw when no draw carries the primary mesh.
/// `None` only for an empty draw batch (the windowed draw errors
/// on empty draws before reaching audio).
fn spatial_source_pos(loaded: &LoadedRuntimeScene, draws: &[MeshDraw]) -> Option<[f32; 3]> {
    let draw = draws
        .iter()
        .find(|draw| draw.mesh_index == loaded.mesh_index)
        .or_else(|| draws.first())?;
    Some(draw.world.transform_point3(Vec3::ZERO).to_array())
}

/// Render one chunk of looped audio from `audio`'s mixer into
/// `out` (overwritten), advancing the voice(s); returns the number
/// of whole frames rendered (`out.len() / channels`, floor — a
/// trailing partial frame follows the mixer's untouched-tail rule)
/// and adds it to `audio.pushed_frames`.
///
/// Looping is a runtime-level, chunk-boundary affair in v1: before
/// rendering, if the mixer has no active voices (the clip ended —
/// see [`prepare_audio`]: the voice's rate/channels equal the
/// mixer's by construction, so it cannot be stuck in the
/// never-finishing mismatched state), a fresh voice is added from
/// the retained `loop_pcm` clone, `audio.voice_id` is refreshed to
/// the returned id, and the stored `spatial_pan` is re-applied to
/// the fresh voice (a new voice starts at pan `0.0`). A clip ending
/// *mid-chunk* therefore leaves silence until the next chunk;
/// exact loop points are future work. A zero-frame clip re-voices
/// every chunk and renders silence.
///
/// Occlusion low-pass + spatial gain staging: after the mix, the
/// rendered frames are filtered by `audio.occlusion_filter` when the
/// latest `occlusion_blocked_fraction` maps to a cutoff (coefficients
/// are updated per chunk by [`SpatialOcclusionFilter::configure`],
/// state persists across chunks; fraction `0` or non-finite bypasses
/// the filter and resets it, leaving the mix untouched), then every
/// rendered sample is scaled by `audio.spatial_gain` (see
/// [`update_spatial`]; the default `1.0` leaves the mix bit-identical
/// and is skipped). Only the returned frames' samples are filtered or
/// scaled — a trailing partial frame keeps the mixer's untouched-tail
/// value. The filter-to-gain order (filter first, then gain post-scale)
/// matches the pipeline's `voice → occlusion low-pass → distance ×
/// occlusion gain`.
pub fn render_audio_chunk(audio: &mut RuntimeAudio, out: &mut [f32]) -> usize {
    if audio.mixer.active_voices() == 0 {
        audio.voice_id = Some(audio.mixer.add_voice(audio.loop_pcm.clone(), 1.0));
        apply_spatial_pan(audio);
    }
    let frames = audio.mixer.render_into(out);
    let channels = usize::from(audio.mixer.channels.max(1));
    let rendered_samples = frames.saturating_mul(channels);
    // Configure from the stored fraction on every chunk: identical
    // cutoffs are a no-op, cutoff changes update coefficients while
    // preserving per-channel state, and fraction 0/None returns samples
    // bit-identically (exact bypass).
    audio
        .occlusion_filter
        .configure(audio.occlusion_blocked_fraction);
    if audio.occlusion_filter.is_active() {
        audio
            .occlusion_filter
            .process_interleaved(&mut out[..rendered_samples]);
    }
    // Bit comparison: skip the scale only for the exact identity
    // gain (the default), keeping the default path bit-identical.
    if audio.spatial_gain.to_bits() != 1.0_f32.to_bits() {
        for sample in &mut out[..rendered_samples] {
            *sample *= audio.spatial_gain;
        }
    }
    audio.pushed_frames = audio.pushed_frames.saturating_add(frames as u64);
    frames
}

/// Whether a clip at `source_rate` may play through a sink opened
/// at `sink_rate` without resampling. V1 has no resampler (ADR-0011
/// slice-1 scope): rates must match exactly, so the windowed
/// wiring compares the decoded clip's rate against the opened
/// device sink's rate and falls back to a silent sink on mismatch
/// instead of silently pitch-shifting/garbling. Pure decision —
/// unit-tested; the real sink open is manual-only (see the
/// `#[ignore]`d test).
#[must_use]
pub const fn audio_rate_compatible(source_rate: u32, sink_rate: u32) -> bool {
    source_rate == sink_rate
}

/// Open the output sink for `audio` (windowed path only — this is
/// the *only* place a real device stream is started, and it runs
/// at player setup, never in tests/headless smoke): a started
/// `dabi_audio` cpal F32 sink when the device opens *and* its
/// sample rate/channels exactly match the clip's
/// ([`audio_rate_compatible`] + channel equality — the mixer
/// renders at the source format and there is no resampler or
/// channel remix in v1), else a silent
/// `dabi_audio::NullSink` nominally running at the clip's format.
/// Every failure path warns on stderr and falls back to silence —
/// audio must never crash the player (ADR-0011 safe silent
/// fallback).
fn open_audio_sink(audio: &RuntimeAudio) -> Box<dyn AudioSink> {
    // Wasm (ADR-0013 slice 1): always the silent sink. Browsers gate
    // `AudioContext` behind user gestures and cpal's wasm runtime
    // behavior is unprobed; the offline decode/mix above still runs,
    // its chunks are simply discarded. A WebAudio sink is a named
    // follow-up probe, not a silent cpal attempt.
    #[cfg(target_family = "wasm")]
    {
        return Box::new(dabi_audio::NullSink::new(
            audio.source_rate,
            audio.source_channels,
        ));
    }
    #[cfg(not(target_family = "wasm"))]
    {
        let silent = || {
            Box::new(dabi_audio::NullSink::new(
                audio.source_rate,
                audio.source_channels,
            )) as Box<dyn AudioSink>
        };
        match dabi_audio::open_default_sink() {
            Ok(sink) => {
                if audio_rate_compatible(audio.source_rate, sink.sample_rate())
                    && sink.channels() == audio.source_channels
                {
                    Box::new(sink)
                } else {
                    eprintln!(
                        "dabi_runtime: audio device format mismatch (clip {} Hz/{} ch, device {} Hz/{} ch); playing silent (no resampler in v1)",
                        audio.source_rate,
                        audio.source_channels,
                        sink.sample_rate(),
                        sink.channels()
                    );
                    silent()
                }
            }
            Err(error) => {
                eprintln!("dabi_runtime: audio output unavailable ({error}); playing silent");
                silent()
            }
        }
    }
    // Unreachable on wasm (early return above); present so the
    // cfg'd-out desktop block still leaves a typed tail expression.
    #[cfg(target_family = "wasm")]
    #[allow(unreachable_code)]
    {
        Box::new(dabi_audio::NullSink::new(
            audio.source_rate,
            audio.source_channels,
        )) as Box<dyn AudioSink>
    }
}

/// Frames of audio to push for a `dt`-second draw step at
/// `sample_rate` (the windowed per-frame push size). Non-finite or
/// non-positive `dt` pushes nothing. Sample rates are far below
/// 2^24, so the `f32` cast is exact for every real device rate.
/// The cast truncates toward zero; a sub-frame remainder is simply
/// not pushed this frame (no accumulator in v1 — at 60 fps the
/// dropped fraction is < 1 frame per presented frame).
// Sample rates are far below 2^24, so the f32 cast is exact here;
// `dt` is checked finite/positive above, so the float->usize cast
// can neither lose sign nor overflow a realistic rate.
#[allow(clippy::cast_precision_loss)]
#[allow(clippy::cast_possible_truncation)]
#[allow(clippy::cast_sign_loss)]
fn audio_frames_for_dt(dt: f32, sample_rate: u32) -> usize {
    if !dt.is_finite() || dt <= 0.0 {
        return 0;
    }
    (dt * sample_rate as f32) as usize
}

/// Width/height aspect for the runtime MVP, guarding zero
/// dimensions (the platform never draws zero-sized frames, but the
/// fit must never divide by zero).
// Pixel counts are far below 2^24, so the `f32` casts are exact here.
#[allow(clippy::cast_precision_loss)]
fn aspect_ratio(width: u32, height: u32) -> f32 {
    width.max(1) as f32 / height.max(1) as f32
}

/// Maximum playback step per presented frame, in seconds (the
/// windowed player's documented v1 clamp: a long stall must not
/// fast-forward the clip across the loop in one frame).
const MAX_FRAME_DT: f32 = 0.1;

/// Auto-orbit yaw rate for the Android entry (radians/second). There
/// is no keyboard on device, so the embedded demo slowly rotates
/// instead of sitting static; desktop keeps `auto_orbit = false`.
const AUTO_ORBIT_YAW_PER_SEC: f32 = 0.5;

/// Advance `orbit.yaw` by [`AUTO_ORBIT_YAW_PER_SEC`] * `dt` through
/// [`apply_drag`] (which wraps yaw into `[-π, π)`). Non-finite or
/// negative `dt` is a no-op (same guard shape as playback advance).
fn auto_orbit_advance(orbit: &mut OrbitState, dt: f32) {
    if !dt.is_finite() || dt < 0.0 {
        return;
    }
    // apply_drag turns drag pixels into 0.01 rad each.
    apply_drag(orbit, dt * AUTO_ORBIT_YAW_PER_SEC / 0.01, 0.0);
}

/// Maximum frame dt fed into [`step_runtime_physics`]'s
/// accumulator, in seconds (the editor PIE clamp,
/// `PIE_MAX_FRAME_DT`): larger frame times are clamped and the
/// excess dropped, bounding catch-up work after a stall.
pub const RUNTIME_PHYSICS_MAX_FRAME_DT: f32 = 0.25;

/// Maximum fixed physics steps [`step_runtime_physics`] runs per
/// call (the editor PIE spiral-of-death guard): at
/// [`dabi_physics::FIXED_DT`] = 1/60 s that is ~83 ms of simulation
/// per call. Leftover accumulator time past the cap is retained
/// for the next call.
pub const RUNTIME_PHYSICS_MAX_FIXED_STEPS: usize = 5;

/// One isolated runtime physics session built from a scene's
/// canonical `bodies` (see [`build_runtime_physics`]): an ECS world
/// holding one entity per body, the `dabi_physics` world they are
/// synced into, the node-index → `(Entity, BodyId)` map, and the
/// fixed-step accumulator.
///
/// The canonical scene is only read at build time; simulation
/// never writes back into it. The windowed draw reads simulated
/// world matrices back out through [`RuntimePhysics::world_matrices`]
/// and overrides the bound mesh nodes' posed worlds for drawing.
pub struct RuntimePhysics {
    /// Isolated ECS world: one entity per body, each carrying a
    /// `dabi_math::Transform3` plus a `dabi_physics::PhysicsBody`.
    pub world: dabi_ecs::World,
    /// Isolated physics world (one ball/cuboid collider per body).
    pub physics: dabi_physics::PhysicsWorld,
    /// Scene node index → `(ECS entity, physics body id)` for every
    /// authored body. If a scene binds two bodies to one node the
    /// last definition wins in this map (both bodies still
    /// simulate; only the last drives the draw override) —
    /// authored scenes should bind at most one body per node.
    pub bodies: HashMap<usize, (dabi_ecs::Entity, dabi_physics::BodyId)>,
    /// Fixed-step accumulator in seconds (see
    /// [`step_runtime_physics`]).
    pub accumulator: f32,
}

impl RuntimePhysics {
    /// Current simulated world matrix per bound node index, from
    /// each entity's ECS `Transform3` (`Transform3::to_matrix`,
    /// preserving the scale decomposed at build time — Rapier
    /// poses carry no scale and `sync_to_ecs` leaves it untouched).
    /// An entity missing its `Transform3` (impossible for worlds
    /// built by [`build_runtime_physics`]) contributes identity.
    #[must_use]
    pub fn world_matrices(&self) -> HashMap<usize, Mat4> {
        self.bodies
            .iter()
            .map(|(&node, &(entity, _))| {
                let world = self
                    .world
                    .get::<Transform3>(entity)
                    .map_or(Mat4::IDENTITY, Transform3::to_matrix);
                (node, world)
            })
            .collect()
    }
}

/// Build the runtime physics world for `scene` from its canonical
/// `bodies` (v1: ball/cuboid bodies bound to scene nodes only — no
/// joints, no character controller, no mesh-fitting proxies; the
/// editor PIE's mesh-derived ground/ball stay editor-only).
///
/// - `Ok(None)` when `scene.bodies` is empty: the runtime behaves
///   exactly as before physics existed (no ECS/physics state, no
///   draw overrides, no busy repaint).
/// - Otherwise, for each [`dabi_asset_types::BodyDef`] in order:
///   the node's static world matrix (every node's static world
///   resolved once via `world_transforms` over the static locals,
///   then indexed per body — bit-identical to the former per-body
///   `node_world_matrix` calls) is decomposed with glam's
///   `Mat4::to_scale_rotation_translation`
///   (verified via `dabi_math`'s glam 0.34 re-export: returns
///   `(scale, rotation, translation)`); a body is spawned at that
///   translation/rotation with the authored shape/kind/CCD mapped
///   verbatim onto `dabi_physics::BodyDesc` (default gravity scale
///   1.0, zero initial velocity), plus one ECS entity carrying
///   `Transform3 { translation, rotation, scale }` from the same
///   decomposition and `PhysicsBody { id }`.
///
/// Errors are strings — this is invalid authored scene data, and
/// the windowed player treats every error here as a fatal startup
/// error (printed, exit 1; never a silent no-physics fallback, so
/// a broken scene cannot masquerade as a working one):
///
/// - exactly `body <i> references missing node <node>` when a
///   body’s node index is out of range;
/// - `body <i> has invalid ball radius …` / `… invalid cuboid
///   half_extents …` when a shape size is non-finite or `<= 0`
///   (checked here before spawning, so the message names the
///   authored field);
/// - `body <i> spawn failed: …` wrapping a `dabi_physics`
///   validation error (e.g. a non-finite node world pose), and
///   `body <i> … insert failed: …` for ECS insertion failures.
pub fn build_runtime_physics(scene: &CanonicalScene) -> Result<Option<RuntimePhysics>, String> {
    if scene.bodies.is_empty() {
        return Ok(None);
    }
    let mut physics = dabi_physics::PhysicsWorld::new();
    let mut world = dabi_ecs::World::new();
    let mut bodies: HashMap<usize, (dabi_ecs::Entity, dabi_physics::BodyId)> = HashMap::new();
    // Resolve every node's static world once (linear); indexing per
    // body avoids rebuilding the locals vec and parent map on every
    // `node_world_matrix` call. `world_transforms` over the static
    // locals yields exactly the worlds `node_world_matrix` computed.
    let static_locals: Vec<Mat4> = scene.nodes.iter().map(node_local_matrix).collect();
    let worlds = world_transforms(scene, &static_locals);
    for (index, def) in scene.bodies.iter().enumerate() {
        if scene.nodes.get(def.node).is_none() {
            return Err(format!("body {index} references missing node {}", def.node));
        }
        // Validate the authored shape here so the error names the
        // scene field; `spawn_body` re-validates as a backstop.
        let shape = match def.shape {
            ShapeData::Ball { radius } => {
                if !radius.is_finite() || radius <= 0.0 {
                    return Err(format!(
                        "body {index} has invalid ball radius {radius}: must be finite and > 0"
                    ));
                }
                dabi_physics::ColliderShape::Ball { radius }
            }
            ShapeData::Cuboid { half_extents } => {
                if !half_extents
                    .iter()
                    .all(|component| component.is_finite() && *component > 0.0)
                {
                    return Err(format!(
                        "body {index} has invalid cuboid half_extents {half_extents:?}: must be finite and > 0"
                    ));
                }
                dabi_physics::ColliderShape::Cuboid { half_extents }
            }
        };
        let kind = match def.kind {
            BodyKindData::Static => dabi_physics::BodyKind::Static,
            BodyKindData::Dynamic => dabi_physics::BodyKind::Dynamic,
        };
        let node_world = worlds[def.node];
        let (scale, rotation, translation) = node_world.to_scale_rotation_translation();
        let body_id = physics
            .spawn_body(&dabi_physics::BodyDesc {
                position: translation.to_array(),
                rotation_xyzw: rotation.to_array(),
                kind,
                shape,
                ccd: def.ccd,
                ..dabi_physics::BodyDesc::default()
            })
            .map_err(|error| format!("body {index} spawn failed: {error}"))?;
        let entity = world.spawn();
        world
            .insert(
                entity,
                Transform3 {
                    translation,
                    rotation,
                    scale,
                },
            )
            .map_err(|error| format!("body {index} transform insert failed: {error}"))?;
        world
            .insert(entity, dabi_physics::PhysicsBody { id: body_id })
            .map_err(|error| format!("body {index} body insert failed: {error}"))?;
        bodies.insert(def.node, (entity, body_id));
    }
    Ok(Some(RuntimePhysics {
        world,
        physics,
        bodies,
        accumulator: 0.0,
    }))
}

/// Advance runtime physics by `dt` seconds of frame time using a
/// fixed-step accumulator (the `dabi_physics` facade only steps at
/// [`dabi_physics::FIXED_DT`]; mirrors the editor PIE stepper
/// `step_pie`):
///
/// - `dt` is sanitized first: non-finite values contribute `0`,
///   finite values are clamped into
///   `0.0..=RUNTIME_PHYSICS_MAX_FRAME_DT` (0.25 s), then added to
///   the accumulator;
/// - while the accumulator holds a full fixed step and fewer than
///   [`RUNTIME_PHYSICS_MAX_FIXED_STEPS`] (5) steps ran this call,
///   step once and subtract the step (leftover past the cap is
///   retained for the next call);
/// - if at least one step ran, the ECS tick advances once for this
///   call, then `sync_to_ecs` copies body poses into the ECS
///   `Transform3`s — on every call, stepped or not, per the facade
///   contract.
///
/// Animation playback is independent: this never touches the
/// transport. The windowed draw steps physics BEFORE computing
/// draws and overrides body mesh nodes' worlds with the synced
/// poses (see [`runtime_mesh_draws`]).
pub fn step_runtime_physics(rp: &mut RuntimePhysics, dt: f32) {
    let dt = if dt.is_finite() {
        dt.clamp(0.0, RUNTIME_PHYSICS_MAX_FRAME_DT)
    } else {
        0.0
    };
    rp.accumulator += dt;
    let mut steps = 0_usize;
    while rp.accumulator >= dabi_physics::FIXED_DT && steps < RUNTIME_PHYSICS_MAX_FIXED_STEPS {
        rp.physics.step_fixed();
        rp.accumulator -= dabi_physics::FIXED_DT;
        steps += 1;
    }
    if steps > 0 {
        rp.world.advance_tick();
    }
    rp.physics.sync_to_ecs(&mut rp.world);
}

/// Mutable windowed-player state shared by the draw and events
/// closures (`Rc<RefCell<…>>`, single-threaded winit loop): the
/// events closure feeds `input`, the draw closure consumes it.
struct RuntimeInner {
    loaded: LoadedRuntimeScene,
    playback: PlaybackState,
    orbit: OrbitState,
    input: InputState,
    /// Timestamp of the previous presented frame, for the playback
    /// `dt` (clamped to [`MAX_FRAME_DT`] per frame).
    last_instant: Instant,
    /// First-audio loop state, or `None` when the scene has no
    /// audio (or preparing it failed — warned, never fatal).
    audio: Option<RuntimeAudio>,
    /// Output sink the draw renders audio chunks into: a started
    /// cpal sink on the happy path, a silent `NullSink` on any
    /// fallback (see `open_audio_sink`). Present even with no
    /// audio (a zero-format-discarding null) so the draw's audio
    /// step stays branch-light; nothing is ever written to it
    /// when `audio` is `None`.
    sink: Box<dyn AudioSink>,
    /// Reusable per-frame render scratch for audio chunks; grown
    /// once (on the first frames) to the largest `dt`-clamped
    /// chunk (~`MAX_FRAME_DT` seconds of the clip's format) and
    /// then reused — no steady-state allocation in the draw.
    audio_scratch: Vec<f32>,
    /// Canonical-body physics state, or `None` when the scene has
    /// no bodies (the pre-physics behaviour exactly). Built once
    /// at player start by [`build_runtime_physics`]; a build error
    /// is fatal before any window opens (see [`player_callbacks`]).
    physics: Option<RuntimePhysics>,
    /// Lazy PBR renderer (PBR wiring slice), created on the first
    /// unskinned frame via `new_for_format` with that frame's
    /// surface format. Skinned-mesh frames never touch it (the
    /// lambert path draws them — see [`use_pbr`]).
    pbr_renderer: Option<dabi_render::PbrRenderer>,
    /// In-session decoded-texture cache for PBR base-color textures
    /// (scene texture index → uploaded texture or cached decode
    /// error; see [`MaterialTextureCache`]). One scene per player
    /// process, so no generation invalidation is needed.
    pbr_texture_cache: MaterialTextureCache,
    /// First base-color texture decode/upload failure text, set
    /// once (the affected material falls back to factor-only
    /// shading). Diagnostic only — the windowed draw logs via this
    /// field's existence, never crashes on texture data.
    material_texture_error: Option<String>,
}

/// Boxed platform draw callback (one hosted draw per
/// `run_windowed_full*` invocation), and events callback.
type BoxedDraw =
    Box<dyn FnMut(&dabi_platform::DrawContext) -> Result<(), dabi_platform::PlatformError>>;
type BoxedEvents = Box<dyn FnMut(&winit::event::WindowEvent, &winit::window::Window)>;

/// Windowed-path audio setup (called once from
/// [`player_callbacks`]): prepare the scene's first clip and open
/// the output sink. These are the only device-touching actions in
/// the crate — sink open *starts* playback — and they run only on
/// the windowed path, never in headless smoke/tests. Prepare
/// failure is non-fatal: warn on stderr and continue silent. A
/// scene with no audio gets `None` plus a zero-format `NullSink`
/// and no device is ever opened. The embedded Android demo scene
/// carries no audio, so no device is touched there either.
fn prepare_windowed_audio(
    loaded: &LoadedRuntimeScene,
) -> (Option<RuntimeAudio>, Box<dyn AudioSink>) {
    let audio = match prepare_audio(&loaded.scene, &loaded.source_path) {
        Ok(audio) => audio,
        Err(error) => {
            eprintln!("dabi_runtime: audio disabled: {error}");
            None
        }
    };
    let sink: Box<dyn AudioSink> = match &audio {
        Some(audio) => open_audio_sink(audio),
        None => Box::new(dabi_audio::NullSink::new(0, 0)),
    };
    (audio, sink)
}

/// Push one presented frame's worth of audio: render a
/// `dt`-sized chunk of the looped first clip (rate == sink rate by
/// construction — see `open_audio_sink`) into the reusable
/// scratch (grown once to the largest `dt`-clamped chunk, then
/// reused) and hand it to the sink (non-blocking; excess is
/// dropped by the sink's ring). No-op when the scene has no
/// audio. Independent of the animation play/pause state in v1
/// (documented in the crate docs).
fn push_audio_chunk(
    audio: &mut Option<RuntimeAudio>,
    sink: &mut dyn AudioSink,
    scratch: &mut Vec<f32>,
    dt: f32,
) {
    let Some(audio_state) = audio.as_mut() else {
        return;
    };
    let frames = audio_frames_for_dt(dt, audio_state.source_rate);
    let channels = usize::from(audio_state.source_channels);
    let samples_needed = frames.saturating_mul(channels);
    if scratch.len() < samples_needed {
        scratch.resize(samples_needed, 0.0);
    }
    let rendered = render_audio_chunk(audio_state, &mut scratch[..samples_needed]);
    sink.write(&scratch[..rendered.saturating_mul(channels)]);
}

/// Build the windowed player's draw/events callback pair plus its
/// exit flag (moved here from the desktop binary's `main.rs` so the
/// Android entry runs byte-identical closures; only the runner that
/// hosts them differs).
///
/// Per presented frame, in order: compute `dt` (clamped), advance
/// playback FIRST (this frame shows the new pose — no lag), step
/// canonical-body physics by the same `dt` when present (before
/// draws are computed, so this frame shows the new simulated
/// poses), auto-orbit when enabled, consume one frame of keyboard
/// input, compute the posed/skinned draws at the surface aspect,
/// spatialize the loop voice from this frame's camera/source
/// ([`update_spatial`]) and push one `dt`-sized audio chunk to the
/// sink when the scene has audio (rendered by
/// [`render_audio_chunk`] into the reusable scratch), draw
/// (skinned when skin matrices exist), submit, busy-repaint while
/// playing, auto-orbiting, physics is active, or audio is present
/// (physics/audio need continuous frames — audio needs
/// continuous pushes — a paused-but-sounding scene must keep
/// drawing), and close the input frame at the END of the draw so
/// edges fed between draws fire exactly once. The events closure
/// feeds translated keyboard events into `input` and requests a
/// redraw so consumed input presents promptly.
///
/// Audio setup happens here, once, at player start: the scene's
/// first clip is prepared ([`prepare_audio`]; a failure warns on
/// stderr and continues silent — audio never blocks the player)
/// and, only when preparation succeeded, a real output sink is
/// opened ([`open_audio_sink`], which starts the device stream:
/// this is the windowed path, the only place audible playback may
/// start). Scenes with no audio never touch a device.
///
/// Save-on-exit snapshot (desktop entry, opt-in): when
/// `save_cell` is `Some`, the draw closure writes a fresh
/// [`save_data_from_state`] snapshot (scene source read from the
/// inner loaded scene, post-input orbit/playback) into the cell on
/// every presented frame, so the cell always holds the state as of
/// the last presented frame when the loop exits (exit itself is
/// platform-owned — Esc/close in `dabi_platform` — and is not
/// observable from these closures). The per-frame cost when
/// enabled is one uncontended lock plus cloning a handful of
/// scalars and the scene-source string; when `None` (Android,
/// wasm, and plain desktop runs) the branch is never taken and
/// there is no snapshot cost. The caller keeps another clone of
/// the cell and reads it after the platform loop returns (see
/// [`run_windowed_loaded_scene_with_save`] / [`finalize_save`]).
///
/// Physics setup also happens here, once, at player start:
/// [`build_runtime_physics`] turns the scene's canonical bodies
/// into a [`RuntimePhysics`]. Unlike audio (never fatal), an
/// invalid body definition IS fatal: this function returns
/// `Err("physics: …")` before any window/callback exists, and
/// every host surfaces it as a startup failure (desktop: printed
/// by `main`, exit 1; Android: logged by `android_main`; wasm:
/// the `#status`/console error path of `wasm_start`). Invalid
/// authored scene data must not silently play without physics.
/// Scenes with no bodies get `physics: None` and the pre-physics
/// behaviour exactly.
// Long on purpose: player setup + the draw/events closures read
// top-to-bottom in one place (same precedent as the editor's
// `refresh_viewport_texture` allow).
#[allow(clippy::too_many_lines)]
fn player_callbacks(
    loaded: LoadedRuntimeScene,
    clip_index: usize,
    auto_orbit: bool,
    save_cell: Option<SaveSnapshotCell>,
) -> Result<(Rc<Cell<bool>>, BoxedDraw, BoxedEvents), String> {
    let physics =
        build_runtime_physics(&loaded.scene).map_err(|error| format!("physics: {error}"))?;
    let (audio, sink) = prepare_windowed_audio(&loaded);
    // Clamped to the clip range at every use site; an out-of-range
    // clip index therefore selects the last clip, not an error.
    let shared = Rc::new(RefCell::new(RuntimeInner {
        loaded,
        playback: PlaybackState {
            clip_index,
            ..PlaybackState::default()
        },
        orbit: OrbitState::default(),
        input: InputState::new(default_runtime_map()),
        last_instant: Instant::now(),
        audio,
        sink,
        audio_scratch: Vec::new(),
        physics,
        pbr_renderer: None,
        pbr_texture_cache: MaterialTextureCache::new(),
        material_texture_error: None,
    }));
    let exit_flag = Rc::new(Cell::new(false));
    let draw_shared = Rc::clone(&shared);
    let events_shared = Rc::clone(&shared);
    // Moved into the draw closure below (the only writer); the
    // entry variant keeps its own clone and reads it after the
    // loop returns.
    let draw_save_cell = save_cell;

    let draw: BoxedDraw = Box::new(
        move |ctx: &dabi_platform::DrawContext| -> Result<(), dabi_platform::PlatformError> {
            let mut inner = draw_shared.borrow_mut();
            // Disjoint field split so playback/orbit/input can be
            // borrowed independently below.
            let RuntimeInner {
                loaded,
                playback,
                orbit,
                input,
                last_instant,
                audio,
                sink,
                audio_scratch,
                physics,
                pbr_renderer,
                pbr_texture_cache,
                material_texture_error,
            } = &mut *inner;
            let dt = last_instant.elapsed().as_secs_f32().min(MAX_FRAME_DT);
            *last_instant = Instant::now();
            playback.advance(&loaded.scene, dt);
            // Physics steps BEFORE draws are computed (same dt), so
            // body mesh nodes show this frame's simulated poses.
            // Inactive (None) for body-less scenes: exact
            // pre-physics behaviour.
            if let Some(rp) = physics.as_mut() {
                step_runtime_physics(rp, dt);
            }
            if auto_orbit {
                auto_orbit_advance(orbit, dt);
            }
            apply_runtime_input(playback, orbit, input);
            // Save-on-exit snapshot (opt-in, see `player_callbacks`
            // docs): capture the post-advance, post-input state
            // this frame draws, before any early return below, so
            // the cell always holds the latest presented state.
            // A poisoned lock is recovered: the snapshot was fully
            // built before locking and this single assignment is
            // the only write, so overwriting cannot tear it.
            if let Some(cell) = &draw_save_cell {
                let snapshot = save_data_from_state(&loaded.source_path, orbit, playback);
                match cell.lock() {
                    Ok(mut guard) => *guard = Some(snapshot),
                    Err(poisoned) => *poisoned.into_inner() = Some(snapshot),
                }
            }
            let aspect = aspect_ratio(ctx.width, ctx.height);
            let physics_worlds = physics.as_ref().map(RuntimePhysics::world_matrices);
            let draws = runtime_mesh_draws(
                &loaded.scene,
                loaded,
                playback,
                orbit,
                aspect,
                physics_worlds.as_ref(),
            );
            if draws.is_empty() {
                input.begin_frame();
                return Err(dabi_platform::PlatformError::SurfaceCreateFailed(
                    "runtime scene mesh missing".to_owned(),
                ));
            }
            // Spatialize this frame's single loop voice from the
            // CURRENT frame's camera (post-input orbit, over the
            // draws' union centre — the same centre `runtime_mvp`
            // fits) and source (the primary mesh node's posed
            // world this frame), then push the chunk (the post-mix
            // gain staging happens inside `render_audio_chunk`).
            // When the scene has physics bodies, the distance gain
            // is additionally graded-occluded (3-ray penumbra,
            // ×[`occlusion_gain_graded`] down to [`OCCLUDED_GAIN`])
            // when colliders block the listener → source rays
            // (physics stepped above this frame, so the query
            // broad-phase is current); body-less scenes pass `None`
            // and keep the plain [`update_spatial`] behaviour.
            if let Some(audio_state) = audio.as_mut()
                && let Some(source_pos) = spatial_source_pos(loaded, &draws)
            {
                let (listener_pos, listener_right) = orbit_camera(
                    draws_union_centre(&loaded.scene, &draws),
                    orbit.yaw,
                    orbit.pitch,
                );
                let physics_world = physics.as_ref().map(|rp| &rp.physics);
                update_spatial_occluded(
                    audio_state,
                    listener_pos,
                    listener_right,
                    source_pos,
                    physics_world,
                );
            }
            push_audio_chunk(audio, sink.as_mut(), audio_scratch, dt);
            let mut encoder = ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("dabi_runtime encoder"),
                });
            // One encoder, one clear (first draw), every mesh node
            // accumulated in caller order. Draw-path selection (PBR
            // wiring slice, whole-frame rule — see `use_pbr`): a
            // frame with no skinned mesh renders through the lazy
            // PBR renderer direct to the surface view; any skinned
            // mesh keeps the lambert path, where skinned draws route
            // through the skinned pipeline inside `draw_meshes`.
            let draw_result = if use_pbr(&loaded.scene, &draws) {
                if pbr_renderer.is_none() {
                    *pbr_renderer = Some(dabi_render::PbrRenderer::new_for_format(
                        ctx.device, ctx.queue, ctx.format,
                    ));
                }
                match pbr_renderer {
                    Some(renderer) => with_pbr_mesh_draws(
                        &loaded.scene,
                        loaded,
                        &draws,
                        orbit.yaw,
                        orbit.pitch,
                        pbr_texture_cache,
                        ctx.device,
                        ctx.queue,
                        |pbr_draws| renderer.draw_meshes_pbr(&mut encoder, ctx.view, pbr_draws),
                    ),
                    None => Err(dabi_render::RenderError::InvalidMesh(
                        "pbr renderer missing after lazy creation",
                    )),
                }
            } else {
                let render_draws = render_mesh_draws(&loaded.scene, &draws);
                dabi_render::draw_meshes(
                    ctx.device,
                    ctx.queue,
                    &mut encoder,
                    ctx.view,
                    ctx.format,
                    &render_draws,
                )
            };
            // Texture decode failures (cached per texture index):
            // record the first once; the material already fell back
            // to factor-only shading above.
            if material_texture_error.is_none()
                && let Some(error) = pbr_texture_cache
                    .values()
                    .find_map(|entry| entry.as_ref().err().cloned())
            {
                *material_texture_error = Some(error);
            }
            draw_result.map_err(|error| {
                dabi_platform::PlatformError::SurfaceCreateFailed(format!("runtime draw: {error}"))
            })?;
            ctx.queue.submit(std::iter::once(encoder.finish()));
            // Audio present also busy-repaints: its chunks are
            // pushed per presented frame, so a paused-but-sounding
            // scene must keep presenting or the sink ring drains
            // to silence. Physics present busy-repaints for the
            // same reason: simulated bodies must keep stepping
            // every presented frame (documented v1 CPU busy loop,
            // like the editor's PIE host — no frame pacing yet).
            let busy_repaint =
                playback.playing || auto_orbit || audio.is_some() || physics.is_some();
            // Close the input frame at the END of the draw: the edges
            // consumed above fire exactly once per press.
            input.begin_frame();
            if busy_repaint {
                ctx.window.request_redraw();
            }
            Ok(())
        },
    );

    let events: BoxedEvents = Box::new(
        move |event: &winit::event::WindowEvent, window: &winit::window::Window| {
            if let Some(input_event) = dabi_input::translate::translate_window_event(event) {
                events_shared.borrow_mut().input.feed(input_event);
                window.request_redraw();
            }
        },
    );

    Ok((exit_flag, draw, events))
}

/// Run the windowed player for an already-loaded scene on desktop
/// (keyboard orbit, no auto-orbit) — the loop the `dabi_runtime`
/// binary delegates to after argument parsing and scene loading.
///
/// This is [`run_windowed_loaded_scene_with_save`] with no save
/// config: behaviour (including errors) is byte-identical to the
/// pre-save-on-exit entry.
///
/// Errors are strings: `physics: …` for an invalid canonical-body
/// definition (fatal before any window opens — the desktop binary
/// prints it and exits 1), `window: …` wraps the platform error.
pub fn run_windowed_loaded_scene(
    loaded: LoadedRuntimeScene,
    title: &str,
    clip_index: usize,
) -> Result<(), String> {
    run_windowed_loaded_scene_with_save(loaded, title, clip_index, None)
}

/// Run the windowed player like [`run_windowed_loaded_scene`],
/// additionally saving player state on clean exit when `save` is
/// `Some` (the desktop binary's `--save-slot` path; Android and
/// wasm pass no save config in v1).
///
/// Save-on-exit contract:
///
/// - The slot name is validated via [`save_path_for`] BEFORE any
///   window opens, so a bad `--save-slot` fails fast instead of
///   after a whole session.
/// - When `save` is `Some`, the draw closure snapshots state into
///   a shared cell every presented frame (see the
///   `player_callbacks` docs); when `None`, no cell exists and
///   there is no snapshot overhead.
/// - After the platform loop returns `Ok`, the snapshot is
///   finalized with [`finalize_save`]: a loop that exited before
///   the first presented frame has no snapshot and writes nothing
///   (`Ok`); otherwise the latest snapshot is written atomically.
/// - A save failure after a successful run is a loud `Err` (the
///   desktop binary prints it and exits 1) — mirroring how load
///   errors propagate, never a silent warning-and-`Ok`.
/// - If the platform loop itself fails (`window: …`), that error
///   wins and no save is attempted: a failed run must not publish
///   state from a partially presented session.
///
/// Errors are strings: the `physics: …` / `window: …` errors of
/// [`run_windowed_loaded_scene`], the [`save_path_for`] slot error,
/// or the [`finalize_save`] write error.
// `save` is taken by value so callers can move a prepared config
// in, mirroring `loaded`; only references to it are read here.
#[allow(clippy::needless_pass_by_value)]
pub fn run_windowed_loaded_scene_with_save(
    loaded: LoadedRuntimeScene,
    title: &str,
    clip_index: usize,
    save: Option<SaveOnExit>,
) -> Result<(), String> {
    if let Some(config) = &save {
        // Fail fast on a bad slot name, before any window opens.
        save_path_for(&config.slot_dir, &config.slot)?;
    }
    let save_cell: Option<SaveSnapshotCell> = save.as_ref().map(|_| Arc::new(Mutex::new(None)));
    let (exit_flag, draw, events) = player_callbacks(loaded, clip_index, false, save_cell.clone())?;
    dabi_platform::run_windowed_full(title, draw, events, &exit_flag)
        .map_err(|error| format!("window: {error}"))?;
    // The loop returned cleanly: publish the latest snapshot, if
    // any. A save error here propagates loud (documented above).
    if let (Some(config), Some(cell)) = (&save, &save_cell) {
        finalize_save(cell, config)?;
    }
    Ok(())
}

/// Cooked `.dabipak` bytes embedded at build time for Android
/// (`DABI_ANDROID_PAK` env -> `build.rs` -> `OUT_DIR/android_pak.bin`;
/// empty when unset). Consumed by `android_main` via
/// [`android_initial_scene_with`]: a non-empty pak is tried first
/// (manifest-guided, [`load_scene_from_pak_manifest`]); any failure
/// falls back to [`embedded_demo_scene`].
#[cfg(target_os = "android")]
static ANDROID_PAK: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/android_pak.bin"));

/// Pick the initial Android scene: the embedded pak when present
/// and loadable, otherwise the embedded demo (closure, so host
/// tests can drive the choice without the `cfg(android)`-only
/// loader). Returns the scene plus a short origin label for the
/// `android_main` log line / window title; the fallback label
/// carries the pak error so a corrupt embed is visible in logcat
/// instead of silently showing the demo. Compiled only where used:
/// Android builds (`android_main`) and `cfg(test)` host tests.
#[cfg(any(target_os = "android", test))]
pub(crate) fn android_initial_scene_with(
    pak: &[u8],
    embedded: impl FnOnce() -> Result<LoadedRuntimeScene, String>,
) -> Result<(LoadedRuntimeScene, String), String> {
    if pak.is_empty() {
        return embedded().map(|scene| (scene, "embedded demo".to_owned()));
    }
    match load_scene_from_pak_manifest(pak) {
        Ok(scene) => Ok((scene, "packed scene".to_owned())),
        Err(error) => embedded().map(|scene| {
            (
                scene,
                format!("embedded demo (packed scene failed: {error})"),
            )
        }),
    }
}

/// The embedded Android boot-smoke scene: the repo's
/// `fixtures/glb/Box.glb` compiled into the cdylib and parsed with
/// the same importer as a file load. Clearly a placeholder for
/// "APK boots and renders", not shipped game content — v1 packages
/// no assets into the APK (see `docs/research/android-apk-slice.md`).
/// Used when no pak was embedded at build time, and as the fallback
/// when the embedded pak fails to load.
#[cfg(any(target_os = "android", target_family = "wasm"))]
pub fn embedded_demo_scene() -> Result<LoadedRuntimeScene, String> {
    load_scene_from_glb_bytes(
        include_bytes!("../../../fixtures/glb/Box.glb"),
        "embedded:Box.glb",
    )
}

/// Run the player on Android: same callbacks as
/// [`run_windowed_loaded_scene`] (plus auto-orbit), hosted on the
/// event loop built from `app` by
/// `dabi_platform::run_windowed_full_android`. Save-on-exit is
/// desktop-only in v1: this entry passes no snapshot cell (its
/// signature is deliberately untouched by the desktop wiring).
#[cfg(target_os = "android")]
pub fn run_android_loaded_scene(
    app: winit::platform::android::activity::AndroidApp,
    loaded: LoadedRuntimeScene,
    title: &str,
    clip_index: usize,
) -> Result<(), String> {
    // Save-on-exit is desktop-only in v1: Android passes no cell.
    let (exit_flag, draw, events) = player_callbacks(loaded, clip_index, true, None)?;
    dabi_platform::run_windowed_full_android(app, title, draw, events, &exit_flag)
        .map_err(|error| format!("window: {error}"))
}

/// Android entry point invoked by the `android-activity`
/// NativeActivity glue (winit 0.30.13 `android-native-activity`
/// backend) on its dedicated `android_main` thread. Loads the
/// build-time-embedded packed scene when one was provided
/// (`DABI_ANDROID_PAK`, see [`android_initial_scene_with`]),
/// otherwise the embedded demo scene, and runs the player until
/// the activity is destroyed; a load/run failure is reported on
/// stderr (best-effort on Android — stdout/stderr are not generally
/// routed to logcat for NativeActivity apps) and `android_main`
/// then returns.
#[cfg(target_os = "android")]
// SAFETY: exporting the `android_main` symbol is the contract with
// the android-activity glue linked into this cdylib — it looks the
// symbol up by name to enter the Rust entry point (winit 0.30.13
// `src/platform/android.rs`). The function itself is safe Rust
// (takes the glue-owned `AndroidApp` by value, no raw pointers);
// the only unsafety accepted is the duplicate-symbol linker risk
// the `unsafe(no_mangle)` lint names, mitigated by this cdylib
// being the sole `android_main` provider in the APK. Narrow
// `allow` on this item only; the crate stays `deny(unsafe_code)`
// everywhere else (see the crate-root note on forbid vs deny).
#[allow(unsafe_code)]
// The glue defines this exact signature; `AndroidApp` is not an
// FFI-safe layout type, hence the narrow ctypes allowance.
#[allow(improper_ctypes_definitions)]
#[unsafe(no_mangle)]
pub extern "C" fn android_main(app: winit::platform::android::activity::AndroidApp) {
    match android_initial_scene_with(ANDROID_PAK, embedded_demo_scene) {
        Ok((loaded, origin)) => {
            eprintln!(
                "dabi_runtime: android_main {origin} (meshes={}, source={})",
                loaded.scene.meshes.len(),
                loaded.source_path.display()
            );
            let title = if origin == "packed scene" {
                "Dabi Runtime (packed scene)"
            } else {
                "Dabi Runtime (embedded Box demo)"
            };
            if let Err(error) = run_android_loaded_scene(app, loaded, title, 0) {
                eprintln!("dabi_runtime: android player exited with error: {error}");
            }
        }
        Err(error) => {
            eprintln!("dabi_runtime: android scene load failed: {error}");
        }
    }
}

/// Log one line to the browser console (`console.log`).
#[cfg(target_family = "wasm")]
fn log_info(message: &str) {
    web_sys::console::log_1(&wasm_bindgen::JsValue::from_str(message));
}

/// Log one line to the browser console as an error
/// (`console.error`) — the headless verify gate greps the
/// Chromium log for these (see `tools/build_web.sh`).
#[cfg(target_family = "wasm")]
fn log_error(message: &str) {
    web_sys::console::error_1(&wasm_bindgen::JsValue::from_str(message));
}

/// Mirror `message` into the shell's `#status` element
/// (`tools/web-shell/index.html`), best-effort: a missing
/// element or document is silently skipped (the console log
/// still carries the message).
#[cfg(target_family = "wasm")]
fn set_status_text(message: &str) {
    let Some(document) = web_sys::window().and_then(|window| window.document()) else {
        return;
    };
    let Ok(Some(element)) = document.query_selector("#status") else {
        return;
    };
    element.set_text_content(Some(message));
}

/// Fetch `url` as bytes and load it as a cooked `.dabipak`
/// scene (ADR-0013 cooked-content profile): `window.fetch`
/// → await the `Response` promise → require `response.ok()` →
/// `array_buffer()` → await → `Uint8Array` bytes →
/// [`load_scene_from_pak`]. Generic fetch/parse failures are
/// descriptive strings; a non-pak body surfaces the pack
/// parser's own error (v1 is pak-only — `.dabiscene`/GLB URLs
/// are not specially handled).
#[cfg(target_family = "wasm")]
async fn fetch_pak_scene(
    window: &web_sys::Window,
    url: &str,
) -> Result<LoadedRuntimeScene, String> {
    use wasm_bindgen::JsCast;
    use wasm_bindgen_futures::JsFuture;
    let response_value = JsFuture::from(window.fetch_with_str(url))
        .await
        .map_err(|error| format!("fetch {url} failed: {error:?}"))?;
    let response: web_sys::Response = response_value
        .dyn_into()
        .map_err(|_| format!("fetch {url}: response is not a Response object"))?;
    if !response.ok() {
        return Err(format!("fetch {url}: HTTP {}", response.status()));
    }
    let buffer_promise = response
        .array_buffer()
        .map_err(|error| format!("fetch {url}: array_buffer() failed: {error:?}"))?;
    let buffer_value = JsFuture::from(buffer_promise)
        .await
        .map_err(|error| format!("fetch {url}: reading body failed: {error:?}"))?;
    // `js_sys` is reached through the wasm-bindgen-futures
    // re-export (`pub use js_sys`) — same =0.3.107 the web-sys
    // pin resolves, no extra direct dependency.
    let bytes = wasm_bindgen_futures::js_sys::Uint8Array::new(&buffer_value).to_vec();
    load_scene_from_pak(&bytes).map_err(|error| format!("load pack fetched from {url}: {error}"))
}

/// Web entry point (ADR-0013, `cfg(target_family = "wasm")`
/// only): invoked by the `wasm-bindgen --target web` glue's
/// `init()` (the `start` hook). Finds the shell's `#dabi-canvas`
/// element, reads the `scene` query parameter
/// ([`scene_url_from_search`] over `location.search`), and:
///
/// - no `scene` param → the embedded boot-smoke demo (slice 1
///   behaviour, unchanged);
/// - `?scene=<url>` → [`fetch_pak_scene`] (`fetch()` bytes →
///   [`load_scene_from_pak`]), with `#status` updates
///   (`loading <url>…`, then `loaded <url> (N meshes)`). An
///   empty value counts as a load failure. ANY fetch/load
///   failure logs the reason to the console, shows
///   `failed to load scene: … — showing embedded demo` in
///   `#status`, and renders the embedded demo anyway (user
///   sees the demo plus the error note; the page never blanks
///   on a bad pak URL).
///
/// Either way the shared player callbacks (auto-orbit on: no
/// hover/keyboard assumptions) go to
/// `dabi_platform::spawn_windowed_wasm`, which awaits GPU
/// setup in `spawn_local` and drives winit via `spawn_app`.
#[cfg(target_family = "wasm")]
#[wasm_bindgen::prelude::wasm_bindgen(start)]
pub fn wasm_start() {
    // Panic hook: on wasm a panic unwinds into a bare JS
    // `RuntimeError: unreachable` trap with no location, so surface
    // the Rust panic message/location on console.error first.
    std::panic::set_hook(Box::new(|info| {
        log_error(&format!("dabi_runtime panic: {info}"));
    }));
    wasm_bindgen_futures::spawn_local(async {
        if let Err(error) = wasm_main().await {
            let message = format!("dabi_runtime wasm: {error}");
            log_error(&message);
            set_status_text(&message);
        }
    });
}

/// Async body of [`wasm_start`] (canvas lookup + scene param
/// dispatch + platform spawn); errors are reported by the
/// caller. Only a missing canvas/document/window or a failed
/// embedded-demo load escapes as `Err` — every `?scene=`
/// failure is handled internally with the embedded fallback.
#[cfg(target_family = "wasm")]
async fn wasm_main() -> Result<(), String> {
    use wasm_bindgen::JsCast;
    let window = web_sys::window().ok_or("no window")?;
    let document = window.document().ok_or("no DOM document")?;
    let canvas_element = document
        .query_selector("#dabi-canvas")
        .map_err(|error| format!("canvas lookup failed: {error:?}"))?
        .ok_or("no #dabi-canvas element in page shell")?;
    let canvas: web_sys::HtmlCanvasElement = canvas_element
        .dyn_into()
        .map_err(|_| "#dabi-canvas is not an HtmlCanvasElement".to_owned())?;
    // A throwing location getter degrades to "no param" (the
    // embedded demo) rather than failing the whole entry.
    let search = window.location().search().unwrap_or_default();
    let loaded_and_title = match scene_url_from_search(&search) {
        None => {
            log_info("dabi_runtime wasm: no ?scene= param; loading embedded demo");
            set_status_text("embedded demo (no ?scene= param)");
            (
                embedded_demo_scene()?,
                "Dabi Runtime (embedded Box demo)".to_owned(),
            )
        }
        Some(url) if url.is_empty() => {
            let message =
                "failed to load scene: empty ?scene= url — showing embedded demo".to_owned();
            log_error(&message);
            set_status_text(&message);
            (
                embedded_demo_scene()?,
                "Dabi Runtime (embedded Box demo)".to_owned(),
            )
        }
        Some(url) => {
            set_status_text(&format!("loading {url}…"));
            log_info(&format!("dabi_runtime wasm: fetching scene pak from {url}"));
            match fetch_pak_scene(&window, &url).await {
                Ok(loaded) => {
                    let meshes = loaded.scene.meshes.len();
                    let message = format!("loaded {url} ({meshes} meshes)");
                    log_info(&format!("dabi_runtime wasm: {message}"));
                    set_status_text(&message);
                    (loaded, format!("Dabi Runtime ({url})"))
                }
                Err(error) => {
                    let message = format!("failed to load scene: {error} — showing embedded demo");
                    log_error(&message);
                    set_status_text(&message);
                    (
                        embedded_demo_scene()?,
                        "Dabi Runtime (embedded Box demo)".to_owned(),
                    )
                }
            }
        }
    };
    let (loaded, title) = loaded_and_title;
    // Save-on-exit is desktop-only in v1: wasm passes no cell.
    let (exit_flag, draw, events) = player_callbacks(loaded, 0, true, None)?;
    dabi_platform::spawn_windowed_wasm(canvas, &title, draw, events, exit_flag);
    Ok(())
}

/// Animation playback state. Pure data (seconds + indices); the
/// scene's clips live in the loaded [`CanonicalScene`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlaybackState {
    /// Whether time advances automatically (looping, see
    /// [`Self::advance`]). Starts playing.
    pub playing: bool,
    /// Current time in seconds within the active clip.
    pub time: f32,
    /// Index into the loaded scene's `animations`; clamped to range
    /// at every use site (see [`Self::active_clip`]).
    pub clip_index: usize,
}

impl Default for PlaybackState {
    /// Fresh state: playing, time 0, first clip selected.
    fn default() -> Self {
        Self {
            playing: true,
            time: 0.0,
            clip_index: 0,
        }
    }
}

impl PlaybackState {
    /// The currently selected clip of `scene`: `animations[clip_index]`
    /// with the index clamped to the clip range at this use site
    /// (`None` when the scene has no clips).
    #[must_use]
    pub fn active_clip<'a>(&self, scene: &'a CanonicalScene) -> Option<&'a AnimClip> {
        let index = self
            .clip_index
            .min(scene.animations.len().saturating_sub(1));
        scene.animations.get(index)
    }

    /// Advance playback by `dt` seconds (the runtime loop step):
    /// no-op when paused, when the scene has no clips, or for a
    /// non-finite/negative `dt`. Otherwise `time += dt`, wrapping
    /// modulo [`clip_duration`] when it exceeds the duration (a
    /// zero-duration clip pins `time` to `0.0`). A non-finite result
    /// resets to `0.0`. Mirrors the editor transport exactly.
    pub fn advance(&mut self, scene: &CanonicalScene, dt: f32) {
        if !self.playing || !dt.is_finite() || dt < 0.0 {
            return;
        }
        let Some(clip) = self.active_clip(scene) else {
            return;
        };
        let duration = clip_duration(clip);
        if !matches!(
            duration.partial_cmp(&0.0),
            Some(core::cmp::Ordering::Greater)
        ) {
            self.time = 0.0;
            return;
        }
        self.time += dt;
        if self.time > duration {
            self.time %= duration;
        }
        if !self.time.is_finite() {
            self.time = 0.0;
        }
    }
}

/// Runtime orbit state: the yaw/pitch angles of the bounds-fit
/// camera (YXZ), kept in range by [`apply_drag`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrbitState {
    /// Orbit yaw in radians (YXZ Y angle), default
    /// [`DEFAULT_YAW`]. Kept in `[-π, π)` by [`apply_drag`].
    pub yaw: f32,
    /// Orbit pitch in radians (YXZ X angle), default
    /// [`DEFAULT_PITCH`]. Kept in `[-1.4, 1.4]` by [`apply_drag`].
    pub pitch: f32,
}

impl Default for OrbitState {
    /// Fresh state: the editor/sample default angles
    /// ([`DEFAULT_YAW`], [`DEFAULT_PITCH`]).
    fn default() -> Self {
        Self {
            yaw: DEFAULT_YAW,
            pitch: DEFAULT_PITCH,
        }
    }
}

impl OrbitState {
    /// Method form of the free [`apply_drag`] function.
    pub fn apply_drag(&mut self, dx: f32, dy: f32) {
        apply_drag(self, dx, dy);
    }
}

/// Apply a drag delta (pixels) to the runtime orbit angles.
///
/// `yaw += dx * 0.01`, wrapped into `[-π, π)` via `rem_euclid(2π)`
/// after a `+π` shift (so `+π` maps to the equivalent `-π`).
/// `pitch` becomes `(pitch + dy * 0.01)` clamped to
/// `[-1.4, 1.4]` ([`PITCH_LIMIT`]). Pure: no GPU/UI access;
/// unit-tested for clamp bounds and yaw wrap.
///
/// This duplicates the editor's tiny drag-orbit function on
/// purpose: the runtime crate must not depend on `dabi_editor`
/// (both are Tier 6), so the ten-line pure calculation is kept
/// here, documented as runtime-owned.
pub fn apply_drag(state: &mut OrbitState, dx: f32, dy: f32) {
    let two_pi = core::f32::consts::TAU;
    let pi = core::f32::consts::PI;
    state.yaw = (state.yaw + dx * 0.01 + pi).rem_euclid(two_pi) - pi;
    state.pitch = (state.pitch + dy * 0.01).clamp(-PITCH_LIMIT, PITCH_LIMIT);
}

/// Bounds-centred orbit fit (runtime copy of the editor viewport
/// fit): centre the given bounds, scale the largest extent
/// (floored at `1e-6`) to `1.4`, rotate YXZ `(yaw, pitch, 0)`, then
/// place the result in front of a perspective camera (`view`
/// translates `z` by `-2.4`; `perspective_rh` 45-degree vertical
/// FOV, near `0.1`, far `10.0`). Expands to
/// `P * T(0,0,-2.4) * R_yxz * S * T(-centre)`.
///
/// `aspect` is width/height and must be positive/finite (callers
/// pass `1.0` for square targets or `width/height` for a window).
fn orbit_mvp_bounds(min: [f32; 3], max: [f32; 3], yaw: f32, pitch: f32, aspect: f32) -> Mat4 {
    let center = Vec3::from(min).lerp(Vec3::from(max), 0.5);
    let extent = Vec3::from(max) - Vec3::from(min);
    let max_extent = extent.x.max(extent.y).max(extent.z).max(1e-6);
    let scale = 1.4 / max_extent;
    let rotation = Quat::from_euler(EulerRot::YXZ, yaw, pitch, 0.0);
    let model = Mat4::from_scale_rotation_translation(Vec3::splat(scale), rotation, Vec3::ZERO)
        * Mat4::from_translation(-center);
    let view = Mat4::from_translation(Vec3::new(0.0, 0.0, -2.4));
    let proj = dabi_math::perspective_rh(45f32.to_radians(), aspect, 0.1, 10.0);
    proj * view * model
}

/// Axis-aligned bounds of `mesh` transformed by `world`: all 8
/// corners of the mesh bounds are transformed and the min/max
/// recomputed (so rotations correctly grow the box). An empty mesh
/// (`positions.is_empty()`) yields `([0,0,0], [0,0,0])` even if
/// stale bound values are stored. Runtime copy of the editor's
/// world-bounds helper; for non-empty meshes the stored
/// `bounds_min`/`bounds_max` are used as-is (importer-maintained
/// invariant).
fn world_bounds(mesh: &MeshData, world: Mat4) -> ([f32; 3], [f32; 3]) {
    if mesh.positions.is_empty() {
        return ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
    }
    let min = Vec3::from(mesh.bounds_min);
    let max = Vec3::from(mesh.bounds_max);
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = Vec3::splat(f32::NEG_INFINITY);
    for mask in 0..8_u32 {
        let corner = Vec3::new(
            if (mask & 1) == 0 { min.x } else { max.x },
            if (mask & 2) == 0 { min.y } else { max.y },
            if (mask & 4) == 0 { min.z } else { max.z },
        );
        let transformed = world.transform_point3(corner);
        lo = lo.min(transformed);
        hi = hi.max(transformed);
    }
    ([lo.x, lo.y, lo.z], [hi.x, hi.y, hi.z])
}

/// One computed runtime draw (multi-mesh slice): the runtime-owned
/// counterpart of the editor's computed draw — mesh/node indices,
/// world and union-fit MVP, owned GPU skin matrices (resolved from
/// the node's stored `skin`), and live per-mesh base colour. Convert
/// with [`render_mesh_draws`] to borrowed `dabi_render::MeshDraw`s
/// for [`dabi_render::draw_meshes`] / the offscreen multi-mesh
/// renderers (the owned skins must outlive the recording).
#[derive(Debug, Clone, PartialEq)]
pub struct MeshDraw {
    /// Index into the scene's `meshes` drawn by this entry.
    pub mesh_index: usize,
    /// Scene node this draw came from (`None` only for the legacy
    /// orphan-primary-mesh fallback entry at identity world).
    pub node_index: Option<usize>,
    /// World matrix of the mesh node (posed or static).
    pub world: Mat4,
    /// `fit * world` with the single union orbit fit.
    pub mvp: Mat4,
    /// GPU skin matrices from this node's `NodeData::skin` when the
    /// mesh carries skinning data and the skin resolves, else `None`.
    pub skin: Option<Vec<Mat4>>,
    /// Per-mesh base colour (material factor; primary-mesh fallback
    /// is `loaded.base_color`, white otherwise).
    pub base_color: [f32; 4],
}

/// Per-mesh base colour for runtime draws: the mesh material's
/// factor when it resolves, else `loaded.base_color` for the primary
/// mesh (preserving the load-time resolution), white otherwise.
fn mesh_draw_base_color(
    scene: &CanonicalScene,
    loaded: &LoadedRuntimeScene,
    mesh_index: usize,
) -> [f32; 4] {
    let fallback = if mesh_index == loaded.mesh_index {
        loaded.base_color
    } else {
        [1.0, 1.0, 1.0, 1.0]
    };
    scene
        .meshes
        .get(mesh_index)
        .and_then(|mesh| mesh.material)
        .and_then(|index| scene.materials.get(index))
        .map_or(fallback, |material| material.base_color_factor)
}

/// Converts computed runtime draws into borrowed render-crate draws
/// (runtime counterpart of the editor's conversion): mesh references
/// from `scene` (out-of-range mesh indices skipped defensively),
/// skin slices borrowed from `draws`, which must outlive recording.
#[must_use]
pub fn render_mesh_draws<'a>(
    scene: &'a CanonicalScene,
    draws: &'a [MeshDraw],
) -> Vec<dabi_render::MeshDraw<'a>> {
    draws
        .iter()
        .filter_map(|draw| {
            scene
                .meshes
                .get(draw.mesh_index)
                .map(|mesh| dabi_render::MeshDraw {
                    mesh,
                    mvp: draw.mvp,
                    base_color: draw.base_color,
                    skin: draw.skin.as_deref(),
                })
        })
        .collect()
}

/// Live PBR material parameters for one drawn mesh (runtime-owned
/// counterpart of the editor's helper — the runtime crate must not
/// depend on `dabi_editor`, both are Tier 6): factors resolved
/// **live** from `scene.materials[mesh.material]` plus the resolved
/// base-color texture index. The GPU texture itself is resolved
/// separately through [`MaterialTextureCache`] /
/// [`texture_for_index`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiveMaterialParams {
    /// Linear RGBA base-color factor (fallback rule mirrors
    /// `mesh_draw_base_color`).
    pub base_color_factor: [f32; 4],
    /// Metallic factor from the material, else canonical `0.0`.
    pub metallic_factor: f32,
    /// Roughness factor from the material, else `1.0`.
    pub roughness_factor: f32,
    /// Index into `scene.textures` when the material binds a texture
    /// that exists; `None` when it binds none **or** the index is out
    /// of range (factor-only fallback).
    pub texture_index: Option<usize>,
}

/// Resolve [`LiveMaterialParams`] for `mesh_index` live from `scene`
/// (`scene` must be `loaded.scene`).
///
/// Colour mirrors `mesh_draw_base_color` exactly: the mesh
/// material's factor when it resolves, else `loaded.base_color` for
/// the primary mesh and opaque white otherwise. Metallic/roughness
/// come from the same material when it resolves, else the canonical
/// defaults (`0.0` / `1.0`). A bound texture index resolves only
/// when `scene.textures[index]` exists (out of bounds → `None`).
/// An out-of-range `mesh_index` defensively yields the primary
/// fallback colour with canonical factors and no texture.
#[must_use]
pub fn live_material_params(
    scene: &CanonicalScene,
    loaded: &LoadedRuntimeScene,
    mesh_index: usize,
) -> LiveMaterialParams {
    let fallback_color = if mesh_index == loaded.mesh_index {
        loaded.base_color
    } else {
        [1.0, 1.0, 1.0, 1.0]
    };
    let material = scene
        .meshes
        .get(mesh_index)
        .and_then(|mesh| mesh.material)
        .and_then(|index| scene.materials.get(index));
    match material {
        Some(material) => LiveMaterialParams {
            base_color_factor: material.base_color_factor,
            metallic_factor: material.metallic_factor,
            roughness_factor: material.roughness_factor,
            texture_index: material
                .base_color_texture
                .filter(|index| scene.textures.get(*index).is_some()),
        },
        None => LiveMaterialParams {
            base_color_factor: fallback_color,
            metallic_factor: 0.0,
            roughness_factor: 1.0,
            texture_index: None,
        },
    }
}

/// Whole-frame draw-path selection (PBR wiring slice; runtime-owned
/// copy of the editor's rule): `true` when the **whole frame** may
/// use the PBR pipeline, i.e. no draw's mesh carries skinning data
/// (`mesh.has_skinning()`).
///
/// Whole-frame, not per-draw: the PBR pipeline is non-skinned v1
/// (skinned PBR deferred), so any skinned mesh keeps the entire
/// frame on the lambert(-lite)/skinned path (Fox stays
/// byte-identical) and only fully unskinned frames (Box,
/// `BoxAnimated`) take PBR. An out-of-range mesh index (skipped by
/// [`render_mesh_draws`] anyway) does not force lambert. Pure;
/// unit-tested.
#[must_use]
pub fn use_pbr(scene: &CanonicalScene, draws: &[MeshDraw]) -> bool {
    draws.iter().all(|draw| {
        scene
            .meshes
            .get(draw.mesh_index)
            .is_none_or(|mesh| !mesh.has_skinning())
    })
}

/// World-space orbit camera `(position, right)` for a listener
/// centred on `centre`: the position is
/// `centre + R_yxz(yaw, pitch, 0) * (0, 0, 2.4)` and the right
/// vector is `R_yxz(yaw, pitch, 0) * (1, 0, 0)` — together the
/// listener pose the spatial-audio slice ([`spatial_pan_gain`] /
/// [`update_spatial`]) hears from, factored out of
/// [`orbit_camera_position`] so the camera maths lives in exactly
/// one place. `2.4` matches the view-translation distance in
/// `orbit_mvp_bounds`; the fit scale is not divided back out
/// (documented v1 simplification, same as the editor: specular view
/// vectors are approximate for very large/small models). Pure;
/// unit-tested (`yaw = pitch = 0` → position `centre + (0, 0, 2.4)`,
/// right `(1, 0, 0)`; `yaw = π/2` → right `≈ (0, 0, -1)`).
#[must_use]
pub fn orbit_camera(listener_centre: [f32; 3], yaw: f32, pitch: f32) -> ([f32; 3], [f32; 3]) {
    let rotation = Quat::from_euler(EulerRot::YXZ, yaw, pitch, 0.0);
    let position = Vec3::from(listener_centre) + rotation * Vec3::new(0.0, 0.0, 2.4);
    let right = rotation * Vec3::new(1.0, 0.0, 0.0);
    (position.to_array(), right.to_array())
}

/// World-space camera position for the runtime orbit camera:
/// `centre + R_yxz(yaw, pitch, 0) * (0, 0, 2.4)` — the runtime-owned
/// copy of the editor's helper (this crate must not depend on
/// `dabi_editor`), delegating to [`orbit_camera`] so both share one
/// rotation. `2.4` matches the view-translation distance in
/// `orbit_mvp_bounds`; the fit scale is not divided back out
/// (documented v1 simplification, same as the editor: specular view
/// vectors are approximate for very large/small models). Pure;
/// unit-tested (`yaw = pitch = 0` → `centre + (0, 0, 2.4)`).
#[must_use]
pub fn orbit_camera_position(centre: [f32; 3], yaw: f32, pitch: f32) -> [f32; 3] {
    orbit_camera(centre, yaw, pitch).0
}

/// In-session GPU cache of decoded base-color textures, keyed by
/// scene texture index: `Ok` is the uploaded texture, `Err` the
/// decode/upload failure text (cached so a broken texture is decoded
/// **once**, then falls back to factor-only shading — see
/// [`texture_for_index`]). Owned by the windowed player state /
/// smoke, never persisted.
pub type MaterialTextureCache = HashMap<usize, Result<dabi_render::SpriteTexture, String>>;

/// Decodes encoded image `bytes` (PNG/JPEG sniffed from magic bytes
/// via the `image` crate) to tight-packed RGBA8
/// `(width, height, rgba)`, `rgba.len() == width * height * 4`.
///
/// This is byte-for-byte the decode `dabi_cook::decode_rgba8`
/// performs (`image::load_from_memory` → `to_rgba8`), duplicated
/// locally **on purpose**: this crate is also the web/Android
/// player (ADR-0013), and `dabi_cook`'s pinned ASTC encoder
/// (`ctt-astcenc`) rejects wasm32 in its build script ("unsupported
/// target architecture: wasm32" — verified), so depending on
/// `dabi_cook` would break those builds for the sake of a five-line
/// decode. The desktop-only editor binary uses
/// `dabi_cook::decode_rgba8` directly. Errors are strings (empty
/// bytes, undecodable input, zero dimensions, length mismatch —
/// the last two are internal invariants `image` upholds, kept as
/// checks rather than assumptions).
fn decode_rgba8(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    if bytes.is_empty() {
        return Err("empty texture bytes".to_owned());
    }
    let decoded =
        image::load_from_memory(bytes).map_err(|error| format!("decode texture: {error}"))?;
    let (width, height) = (decoded.width(), decoded.height());
    if width == 0 || height == 0 {
        return Err(format!("decoded texture is {width}x{height}"));
    }
    let rgba = decoded.to_rgba8().into_raw();
    let expected = usize::try_from(width)
        .ok()
        .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or_else(|| "decoded texture size overflows".to_owned())?;
    if rgba.len() != expected {
        return Err(format!(
            "decoded RGBA8 length {} does not match {width}x{height} (expected {expected})",
            rgba.len()
        ));
    }
    Ok((width, height, rgba))
}

/// Get-or-decode the GPU texture for `scene.textures[texture_index]`
/// in `cache` (runtime-owned copy of the editor's helper; see its
/// docs for the full rule list).
///
/// Rules: a cache hit (success *or* failure) returns immediately
/// without calling `decode` again — a failed decode is attempted
/// exactly once per session. A miss decodes only
/// [`TextureSource::Embedded`] bytes (external textures are never
/// fetched: `None`, uncached); `decode` maps encoded bytes to
/// `(width, height, rgba8)` (production wiring passes the local
/// `decode_rgba8`), then uploads via
/// `SpriteTexture::from_rgba8`. Failures are cached as `Err(..)` and
/// yield `None` (factor-only fallback). An out-of-range index yields
/// `None` without caching.
pub fn texture_for_index<'cache, F>(
    cache: &'cache mut MaterialTextureCache,
    scene: &CanonicalScene,
    texture_index: usize,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    decode: F,
) -> Option<&'cache dabi_render::SpriteTexture>
where
    F: FnOnce(&[u8]) -> Result<(u32, u32, Vec<u8>), String>,
{
    use std::collections::hash_map::Entry;
    match cache.entry(texture_index) {
        Entry::Occupied(entry) => entry.into_mut().as_ref().ok(),
        Entry::Vacant(entry) => {
            let texture = scene.textures.get(texture_index)?;
            let TextureSource::Embedded { bytes, .. } = &texture.source else {
                return None;
            };
            let result = decode(bytes).and_then(|(width, height, rgba)| {
                dabi_render::SpriteTexture::from_rgba8(device, queue, width, height, &rgba)
                    .map_err(|error| error.to_string())
            });
            entry.insert(result).as_ref().ok()
        }
    }
}

/// Union midpoint of a draw batch's world bounds (the centre
/// [`runtime_mesh_draws_with_pose`] fitted with; the runtime fit has
/// no frozen-target override), or `[0, 0, 0]` for an empty batch.
fn draws_union_centre(scene: &CanonicalScene, draws: &[MeshDraw]) -> [f32; 3] {
    let mut union_min = [f32::INFINITY; 3];
    let mut union_max = [f32::NEG_INFINITY; 3];
    let mut any = false;
    for draw in draws {
        let Some(mesh) = scene.meshes.get(draw.mesh_index) else {
            continue;
        };
        any = true;
        let (min, max) = world_bounds(mesh, draw.world);
        for axis in 0_usize..3 {
            union_min[axis] = union_min[axis].min(min[axis]);
            union_max[axis] = union_max[axis].max(max[axis]);
        }
    }
    if any {
        Vec3::from(union_min)
            .lerp(Vec3::from(union_max), 0.5)
            .to_array()
    } else {
        [0.0; 3]
    }
}

/// Build the [`dabi_render::PbrMeshDraw`] batch for `draws` and hand
/// it to `render` (the shared conversion for the windowed draw and
/// the headless smoke): live material params per mesh
/// ([`live_material_params`]), textures resolved through `cache`
/// via [`texture_for_index`] with the local `decode_rgba8`
/// decoder, world = each draw's `world`,
/// normal matrix = `dabi_render::normal_matrix(world)`, and one
/// camera position from [`orbit_camera_position`] over the union
/// midpoint (`draws_union_centre`) at `yaw`/`pitch`.
///
/// The closure form exists because `PbrMeshDraw` borrows both the
/// scene meshes and the per-draw `PbrMaterial`s this helper builds.
/// Callers gate on [`use_pbr`] first. Draws whose mesh index is out
/// of range are skipped (as in [`render_mesh_draws`]).
#[allow(clippy::too_many_arguments)]
pub fn with_pbr_mesh_draws<R>(
    scene: &CanonicalScene,
    loaded: &LoadedRuntimeScene,
    draws: &[MeshDraw],
    yaw: f32,
    pitch: f32,
    cache: &mut MaterialTextureCache,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    render: impl FnOnce(&[dabi_render::PbrMeshDraw<'_>]) -> R,
) -> R {
    let params: Vec<LiveMaterialParams> = draws
        .iter()
        .map(|draw| live_material_params(scene, loaded, draw.mesh_index))
        .collect();
    for param in &params {
        if let Some(texture_index) = param.texture_index {
            let _ = texture_for_index(cache, scene, texture_index, device, queue, decode_rgba8);
        }
    }
    let materials: Vec<dabi_render::PbrMaterial<'_>> = params
        .iter()
        .map(|param| dabi_render::PbrMaterial {
            base_color_factor: param.base_color_factor,
            metallic: param.metallic_factor,
            roughness: param.roughness_factor,
            exposure: 1.0,
            texture: param
                .texture_index
                .and_then(|index| cache.get(&index))
                .and_then(|entry| entry.as_ref().ok()),
        })
        .collect();
    let camera_position = orbit_camera_position(draws_union_centre(scene, draws), yaw, pitch);
    let pbr_draws: Vec<dabi_render::PbrMeshDraw<'_>> = draws
        .iter()
        .zip(&materials)
        .filter_map(|(draw, material)| {
            scene
                .meshes
                .get(draw.mesh_index)
                .map(|mesh| dabi_render::PbrMeshDraw {
                    mesh,
                    mvp: draw.mvp,
                    model: draw.world,
                    normal_matrix: dabi_render::normal_matrix(&draw.world),
                    camera_position,
                    material,
                })
        })
        .collect();
    render(&pbr_draws)
}

/// Posed multi-mesh draws for an explicit clip/time (shared by
/// [`runtime_mesh_draws`], the compatibility [`runtime_mvp`], and
/// the headless smoke):
///
/// - pose locals: [`posed_local_matrices`] for `clip` at `time`,
///   else the static per-node locals ([`node_local_matrix`]);
/// - one draw per node carrying a mesh, in node order, its world
///   from [`world_transforms`] over those locals (resolved once for
///   the whole scene) — plus the legacy
///   orphan-primary entry at identity when `loaded.mesh_index` has
///   no node (so a node-less primary mesh still draws as the old
///   single-mesh path drew it);
/// - ONE bounds fit ([`orbit_mvp_bounds`]) over the UNION of all
///   entries' world bounds, times each entry's world — so animated
///   nodes stay framed under a single camera;
/// - skin matrices per entry from that node's stored
///   `NodeData::skin` via [`skin_matrices_with_worlds`] over the
///   `worlds` resolved once above, normalized by that node's posed
///   world (the mesh-node space the matrices are relative to) when
///   the mesh carries skinning data, else `None`.
///
/// Physics override (`physics_worlds`): when `Some`, a mesh node's
/// effective world is the map's entry for that node instead of its
/// posed world — `MeshDraw.world`, the union bounds fit, and the
/// MVP all use the simulated pose, so a body follows physics while
/// non-body nodes keep their posed worlds. Skin matrices keep the
/// POSED world as their normalization reference: the shader
/// composes `fit · override · skin`, and
/// `skin = posed⁻¹ · joint_world · IBM`, giving
/// `fit · override · posed⁻¹ · joint_world · IBM` — the rigid
/// physics delta (`override · posed⁻¹`) applied to the mesh-local
/// skinned pose (the same algebra as the editor PIE viewport; it
/// normalizes by the static world there, the posed world here).
/// Normalizing by the override instead would cancel the delta
/// exactly (`override · override⁻¹ = I`) and skinned vertices
/// would ignore the physics entirely. The orphan-primary entry
/// (`node_index: None`) has no node to override and always draws
/// at identity.
fn runtime_mesh_draws_with_pose(
    scene: &CanonicalScene,
    loaded: &LoadedRuntimeScene,
    clip: Option<&AnimClip>,
    time: f32,
    orbit: OrbitState,
    aspect: f32,
    physics_worlds: Option<&HashMap<usize, Mat4>>,
) -> Vec<MeshDraw> {
    let locals: Vec<Mat4> = match clip {
        Some(clip) => posed_local_matrices(scene, clip, time),
        None => scene.nodes.iter().map(node_local_matrix).collect(),
    };
    // All posed worlds resolved once (linear); indexing per mesh
    // node avoids rebuilding the parent map per node.
    let worlds = world_transforms(scene, &locals);
    // (node, mesh, effective_world, posed_world): effective is the
    // physics override when the node has a body, else posed.
    let mut entries: Vec<(Option<usize>, usize, Mat4, Mat4)> = Vec::new();
    for (node_index, node) in scene.nodes.iter().enumerate() {
        let Some(mesh_index) = node.mesh else {
            continue;
        };
        if scene.meshes.get(mesh_index).is_none() {
            continue;
        }
        let posed_world = worlds[node_index];
        let effective_world = physics_worlds
            .and_then(|worlds| worlds.get(&node_index).copied())
            .unwrap_or(posed_world);
        entries.push((Some(node_index), mesh_index, effective_world, posed_world));
    }
    if !entries
        .iter()
        .any(|(_, mesh_index, _, _)| *mesh_index == loaded.mesh_index)
        && scene.meshes.get(loaded.mesh_index).is_some()
    {
        entries.push((None, loaded.mesh_index, Mat4::IDENTITY, Mat4::IDENTITY));
    }
    if entries.is_empty() {
        return Vec::new();
    }
    let mut union_min = [f32::INFINITY; 3];
    let mut union_max = [f32::NEG_INFINITY; 3];
    for (_, mesh_index, world, _) in &entries {
        let (min, max) = world_bounds(&scene.meshes[*mesh_index], *world);
        for axis in 0..3 {
            union_min[axis] = union_min[axis].min(min[axis]);
            union_max[axis] = union_max[axis].max(max[axis]);
        }
    }
    let fit = orbit_mvp_bounds(union_min, union_max, orbit.yaw, orbit.pitch, aspect);
    entries
        .into_iter()
        .map(|(node_index, mesh_index, world, posed_world)| {
            let mesh = &scene.meshes[mesh_index];
            let skin = if mesh.has_skinning() {
                let node_skin = node_index
                    .and_then(|index| scene.nodes.get(index))
                    .and_then(|node| node.skin);
                node_skin
                    .and_then(|index| scene.skins.get(index))
                    .map(|skin_data| skin_matrices_with_worlds(skin_data, &worlds, posed_world))
            } else {
                None
            };
            MeshDraw {
                mesh_index,
                node_index,
                world,
                mvp: fit * world,
                skin,
                base_color: mesh_draw_base_color(scene, loaded, mesh_index),
            }
        })
        .collect()
}

/// Compatibility single-mesh composition: the primary
/// (`loaded.mesh_index`) entry of [`runtime_mesh_draws_with_pose`]
/// as `(mvp, skin)`. Single-mesh scenes are bit-identical to the
/// pre-multi-mesh formula (union of one); multi-mesh scenes now
/// return the primary mesh's union-fit MVP and its node-resolved
/// skin. Empty-draw scenes (no resolvable mesh) fall back to the
/// zero-bounds fit at identity, as the old `mesh == None` path did.
fn runtime_mvp_with_pose(
    scene: &CanonicalScene,
    loaded: &LoadedRuntimeScene,
    clip: Option<&AnimClip>,
    time: f32,
    orbit: OrbitState,
    aspect: f32,
) -> (Mat4, Option<Vec<Mat4>>) {
    let draws = runtime_mesh_draws_with_pose(scene, loaded, clip, time, orbit, aspect, None);
    draws
        .iter()
        .find(|draw| draw.mesh_index == loaded.mesh_index)
        .map_or_else(
            || {
                (
                    orbit_mvp_bounds([0.0; 3], [0.0; 3], orbit.yaw, orbit.pitch, aspect),
                    None,
                )
            },
            |draw| (draw.mvp, draw.skin.clone()),
        )
}

/// Runtime-player MVP plus GPU skin matrices for one frame
/// (compatibility wrapper): the playback's active clip
/// ([`PlaybackState::active_clip`]) posed at `playback.time`
/// (static pose when the scene has no clips), fitted by `orbit`
/// over the union of drawn meshes' world bounds. Delegates to
/// [`runtime_mesh_draws`] with no physics worlds and returns the
/// primary mesh's entry — prefer that batch API for new code (it
/// draws every mesh and accepts physics overrides).
///
/// `scene` must be `loaded.scene` (the caller passes the same
/// scene under two borrows). The returned skin matrices are `Some`
/// only when the primary mesh carries skinning data and its node
/// stores a resolving `skin`.
///
/// `aspect` is width/height and must be positive/finite (callers
/// pass `1.0` for square targets or `width/height` for a window).
#[must_use]
pub fn runtime_mvp(
    scene: &CanonicalScene,
    loaded: &LoadedRuntimeScene,
    playback: &PlaybackState,
    orbit: &OrbitState,
    aspect: f32,
) -> (Mat4, Option<Vec<Mat4>>) {
    let clip = playback.active_clip(scene);
    runtime_mvp_with_pose(scene, loaded, clip, playback.time, *orbit, aspect)
}

/// Every runtime-player draw for one frame (multi-mesh): the
/// playback's active clip ([`PlaybackState::active_clip`]) posed at
/// `playback.time` (static pose when the scene has no clips), one
/// entry per mesh node under a single union orbit fit — see
/// `runtime_mesh_draws_with_pose` for the composition. Convert with
/// [`render_mesh_draws`] and record through
/// `dabi_render::draw_meshes` (windowed) or
/// `OffscreenRenderer::render_meshes_offscreen` (smoke).
///
/// `scene` must be `loaded.scene` (the caller passes the same scene
/// under two borrows). `aspect` is width/height and must be
/// positive/finite (callers pass `1.0` for square targets or
/// `width/height` for a window).
///
/// `physics_worlds` is the optional simulated-world override map
/// (node index → world matrix, from
/// [`RuntimePhysics::world_matrices`]): a mesh node present in the
/// map draws at that world instead of its posed world (see
/// `runtime_mesh_draws_with_pose` for the fit/skin treatment).
/// `None` — or a map with no entry for a node — is exactly the
/// pre-physics posed behaviour for that node.
#[must_use]
#[allow(clippy::implicit_hasher)]
pub fn runtime_mesh_draws(
    scene: &CanonicalScene,
    loaded: &LoadedRuntimeScene,
    playback: &PlaybackState,
    orbit: &OrbitState,
    aspect: f32,
    physics_worlds: Option<&HashMap<usize, Mat4>>,
) -> Vec<MeshDraw> {
    let clip = playback.active_clip(scene);
    runtime_mesh_draws_with_pose(
        scene,
        loaded,
        clip,
        playback.time,
        *orbit,
        aspect,
        physics_worlds,
    )
}

/// Map a persisted [`dabi_scene_types::TerrainSpec`] onto the render
/// crate's [`dabi_render::TerrainConfig`] (field-for-field; the spec's
/// `base_color` is *not* part of the config — it becomes the generated
/// mesh's material factor, see `append_terrain_to_scene`).
#[must_use]
pub fn terrain_config_from_spec(
    spec: &dabi_scene_types::TerrainSpec,
) -> dabi_render::TerrainConfig {
    dabi_render::TerrainConfig {
        size: spec.size,
        resolution: spec.resolution,
        seed: spec.seed,
        octaves: spec.octaves,
        base_height: spec.base_height,
        amplitude: spec.amplitude,
    }
}

/// Append the generated terrain mesh for `config` to `scene`: one
/// mesh (from [`dabi_render::build_terrain_mesh`], named `"terrain"`),
/// one material (named `"terrain"`, factor `base_color`, canonical
/// metallic/roughness defaults), and one identity node carrying the
/// mesh — appended after any existing meshes/materials/nodes, so
/// terrain coexists with regular scene content and its mesh index is
/// the pre-append mesh count. Shared by the persisted-spec path
/// ([`load_scene_from_scene_file`]) and the in-memory demo scene
/// ([`build_terrain_demo_scene`]) so both build terrain identically.
///
/// Returns the appended mesh's index.
///
/// Errors are strings: `terrain: …` when `config` is invalid (the
/// render crate's `InvalidMesh` text). On error `scene` is unchanged
/// (generation runs before anything is pushed).
fn append_terrain_to_scene(
    scene: &mut CanonicalScene,
    config: &dabi_render::TerrainConfig,
    base_color: [f32; 4],
) -> Result<usize, String> {
    let (positions, normals, indices, uvs) =
        dabi_render::build_terrain_mesh(config).map_err(|error| format!("terrain: {error}"))?;
    let (bounds_min, bounds_max) = MeshData::compute_bounds(&positions);
    let material_index = scene.materials.len();
    let mesh_index = scene.meshes.len();
    scene.materials.push(dabi_asset_types::MaterialData {
        name: "terrain".to_owned(),
        base_color_factor: base_color,
        ..dabi_asset_types::MaterialData::default()
    });
    scene.meshes.push(MeshData {
        name: "terrain".to_owned(),
        positions,
        normals,
        indices,
        bounds_min,
        bounds_max,
        uvs,
        material: Some(material_index),
        joint_indices: Vec::new(),
        joint_weights: Vec::new(),
    });
    scene.nodes.push(dabi_asset_types::NodeData {
        name: "terrain".to_owned(),
        mesh: Some(mesh_index),
        ..dabi_asset_types::NodeData::default()
    });
    Ok(mesh_index)
}

/// Finish a [`dabi_scene_types::SceneFile`] whose envelope version has
/// already been validated (the shared core of
/// [`load_scene_from_scene_file`] and every file/pak load path):
/// expand the persisted terrain spec, when present, into an appended
/// mesh+material+node (see [`append_terrain_to_scene`]), then finish
/// through the shared [`finish_loaded`] rule. `terrain: None` scenes
/// finish exactly as before.
///
/// Errors are strings: `terrain: …` for an invalid terrain spec,
/// exactly `"no meshes"` when the scene has no mesh and no terrain.
fn loaded_from_scene_file(
    file: dabi_scene_types::SceneFile,
    source_path: PathBuf,
) -> Result<LoadedRuntimeScene, String> {
    let dabi_scene_types::SceneFile { scene, terrain, .. } = file;
    let mut scene = scene;
    if let Some(spec) = &terrain {
        let config = terrain_config_from_spec(spec);
        append_terrain_to_scene(&mut scene, &config, spec.base_color)?;
    }
    finish_loaded(scene, source_path)
}

/// Load a runtime scene from a parsed `.dabiscene`
/// [`dabi_scene_types::SceneFile`] envelope, tagging the result with
/// `source_path`.
///
/// When the envelope carries a terrain spec (`terrain: Some(..)`), the
/// terrain mesh is generated via [`dabi_render::build_terrain_mesh`]
/// from [`terrain_config_from_spec`] and appended after the scene's
/// own meshes/materials/nodes (see `append_terrain_to_scene`), so
/// [`runtime_mesh_draws`] emits its draw through the ordinary
/// mesh-node path alongside regular scene meshes — the terrain draw's
/// `mesh_index` is the original scene mesh count and its base color
/// is the spec's. A terrain-only scene (no authored meshes) loads
/// successfully with the terrain as mesh 0. `terrain: None` loads
/// exactly as the pre-terrain paths did.
///
/// This is the conversion every envelope-consuming load path funnels
/// through: [`load_scene_any`]'s `.dabiscene` branch and both
/// `.dabipak` paths parse the envelope and call the shared core
/// (`loaded_from_scene_file`); this public wrapper additionally
/// validates the envelope version for direct callers. (Note
/// `dabi_scene::load_scene` cannot serve here: it returns only the
/// `CanonicalScene`, dropping the envelope's terrain spec.)
///
/// Errors are strings: the envelope's
/// [`dabi_scene_types::SceneFormatError`] text for an unsupported
/// `format_version`, `terrain: …` for an invalid terrain spec, and
/// exactly `"no meshes"` when the scene has neither meshes nor
/// terrain.
pub fn load_scene_from_scene_file(
    file: dabi_scene_types::SceneFile,
    source_path: PathBuf,
) -> Result<LoadedRuntimeScene, String> {
    file.validate().map_err(|error| error.to_string())?;
    loaded_from_scene_file(file, source_path)
}

/// Build the minimal in-memory terrain demo scene for `config`.
///
/// Terrain is represented exactly like every other drawable — one
/// mesh generated by [`dabi_render::build_terrain_mesh`] from
/// `config`, bound to one material (factor `[0.4, 0.8, 0.3, 1.0]`,
/// canonical metallic/roughness defaults), and carried by one scene
/// node — via the same `append_terrain_to_scene` helper the
/// persisted-spec path ([`load_scene_from_scene_file`]) uses, so an
/// in-memory demo and a spec-loaded scene build terrain identically.
/// (The spec itself lives on the `SceneFile` envelope, not on
/// `CanonicalScene`; the demo has no envelope, so it takes the config
/// directly.) The ordinary draw builder ([`runtime_mesh_draws`])
/// therefore emits the terrain draw through the same mesh-node path
/// as any imported mesh — no terrain special-casing in the draw list.
///
/// Finishing goes through the shared `finish_loaded` rule, so
/// `mesh_index` is 0 and the base color resolves from the terrain
/// material; `source_path` is the synthetic `"<terrain-demo>"`.
///
/// Errors are strings: `terrain: …` when `config` is invalid (the
/// render crate's `InvalidMesh` text), exactly `"no meshes"` only if
/// the finished scene somehow carried no mesh (unreachable here).
pub fn build_terrain_demo_scene(
    config: &dabi_render::TerrainConfig,
) -> Result<LoadedRuntimeScene, String> {
    let mut scene = CanonicalScene {
        name: "terrain_demo".to_owned(),
        ..CanonicalScene::default()
    };
    append_terrain_to_scene(&mut scene, config, [0.4, 0.8, 0.3, 1.0])?;
    finish_loaded(scene, PathBuf::from("<terrain-demo>"))
}

/// Headless offscreen proof that a terrain-only scene renders
/// through the runtime draw path, returning a one-line summary:
/// `terrain-smoke: meshes=N draws=D viewport_nonclear=N adapter=<name>`.
///
/// Builds the demo scene via [`build_terrain_demo_scene`], computes
/// the static-pose draws at the default orbit exactly as
/// [`run_headless_smoke`] does (`runtime_mesh_draws_with_pose` with
/// no clip, aspect `1.0`), renders them at 256x256 on a real headless
/// GPU device through the PBR offscreen renderer when
/// [`use_pbr`] allows (the terrain mesh is unskinned, so it does),
/// otherwise the lambert offscreen multi-mesh renderer, and counts
/// pixels differing from the clear bytes `[63, 97, 153, 255]`.
///
/// Errors are strings prefixed with the failing stage:
/// `terrain: …` (invalid config / no draws emitted),
/// `device: …` (no headless adapter on this host),
/// `viewport render: …`.
pub fn run_terrain_demo_headless_smoke(
    config: &dabi_render::TerrainConfig,
) -> Result<String, String> {
    let loaded = build_terrain_demo_scene(config)?;
    let gpu = pollster::block_on(dabi_platform::request_headless_device())
        .map_err(|error| format!("device: {error}"))?;
    let adapter_name = gpu.report().adapter_name.clone();
    let renderer = dabi_render::OffscreenRenderer::new(&gpu);
    let orbit = OrbitState::default();
    let static_draws =
        runtime_mesh_draws_with_pose(&loaded.scene, &loaded, None, 0.0, orbit, 1.0, None);
    if static_draws.is_empty() {
        return Err("terrain: no draws emitted for terrain demo scene".to_owned());
    }
    let viewport_nonclear = if use_pbr(&loaded.scene, &static_draws) {
        let pbr_renderer = dabi_render::PbrRenderer::new(gpu.device(), gpu.queue());
        let mut cache = MaterialTextureCache::new();
        with_pbr_mesh_draws(
            &loaded.scene,
            &loaded,
            &static_draws,
            orbit.yaw,
            orbit.pitch,
            &mut cache,
            gpu.device(),
            gpu.queue(),
            |pbr_draws| {
                pbr_renderer
                    .render_meshes_pbr_offscreen(pbr_draws, 256, 256)
                    .map(|image| image.non_clear_pixel_count([63, 97, 153, 255]))
                    .map_err(|error| format!("viewport render: {error}"))
            },
        )?
    } else {
        let static_render_draws = render_mesh_draws(&loaded.scene, &static_draws);
        renderer
            .render_meshes_offscreen(&static_render_draws, 256, 256)
            .map(|image| image.non_clear_pixel_count([63, 97, 153, 255]))
            .map_err(|error| format!("viewport render: {error}"))?
    };
    Ok(format!(
        "terrain-smoke: meshes={} draws={} viewport_nonclear={} adapter={}",
        loaded.scene.meshes.len(),
        static_draws.len(),
        viewport_nonclear,
        adapter_name
    ))
}

/// Width in pixels of the procedural atlas used by
/// [`run_sprite_anim_headless_smoke`] / [`sprite_anim_demo_clip`]:
/// the left half is solid red, the right half solid green.
pub const SPRITE_ANIM_DEMO_WIDTH: u32 = 4;

/// Height in pixels of the procedural sprite-animation demo atlas
/// (see [`SPRITE_ANIM_DEMO_WIDTH`]).
pub const SPRITE_ANIM_DEMO_HEIGHT: u32 = 2;

/// Offscreen target size (square) drawn by
/// [`run_sprite_anim_headless_smoke`]; the identity-MVP quad covers
/// the centre half, so its centre pixel is `(SIZE/2, SIZE/2)`.
const SPRITE_ANIM_SMOKE_SIZE: u32 = 64;

/// Procedural RGBA8 bytes for the sprite-animation demo atlas:
/// `SPRITE_ANIM_DEMO_WIDTH x SPRITE_ANIM_DEMO_HEIGHT`, left half
/// `[255, 0, 0, 255]`, right half `[0, 255, 0, 255]`, every row
/// identical. The two halves are sampled by the two frames of
/// [`sprite_anim_demo_clip`], so frame 0 is red and frame 1 green.
#[must_use]
pub fn sprite_anim_demo_rgba8() -> Vec<u8> {
    let mut rgba =
        Vec::with_capacity((SPRITE_ANIM_DEMO_WIDTH * SPRITE_ANIM_DEMO_HEIGHT * 4) as usize);
    for _y in 0..SPRITE_ANIM_DEMO_HEIGHT {
        for x in 0..SPRITE_ANIM_DEMO_WIDTH {
            if x < SPRITE_ANIM_DEMO_WIDTH / 2 {
                rgba.extend_from_slice(&[255, 0, 0, 255]);
            } else {
                rgba.extend_from_slice(&[0, 255, 0, 255]);
            }
        }
    }
    rgba
}

/// The two-frame demo clip over [`sprite_anim_demo_rgba8`]: frame 0
/// is the left (red) atlas half `[0.0, 0.0, 0.5, 1.0]`, frame 1 the
/// right (green) half `[0.5, 0.0, 0.5, 1.0]` (offset + size, the
/// [`dabi_render::SpriteDraw::uv_rect`] representation), at 2 fps
/// looping (frame period 0.5 s, loop period 1.0 s).
#[must_use]
pub fn sprite_anim_demo_clip() -> dabi_render::SpriteAnimClip {
    dabi_render::SpriteAnimClip {
        frames: vec![[0.0, 0.0, 0.5, 1.0], [0.5, 0.0, 0.5, 1.0]],
        fps: 2.0,
        mode: dabi_render::SpriteAnimMode::Loop,
    }
}

/// UV rect sampled from `clip` at playback time `t` seconds — a
/// thin pure delegate to [`dabi_render::SpriteAnimClip::frame_at`]
/// (see its docs for the index math and `None` cases). Runtime
/// hosts pass an explicit `t` (a deterministic clock in tests);
/// this helper owns no clock.
#[must_use]
pub fn sprite_anim_frame_at(clip: &dabi_render::SpriteAnimClip, t: f32) -> Option<[f32; 4]> {
    clip.frame_at(t)
}

/// One sampled frame drawn by [`run_sprite_anim_headless_smoke`]:
/// the CPU readback plus which clip frame produced it.
#[derive(Debug, Clone, PartialEq)]
pub struct SpriteAnimHeadlessFrame {
    /// Offscreen readback (`SPRITE_ANIM_SMOKE_SIZE` square).
    pub image: dabi_render::RenderedImage,
    /// UV rect actually drawn (the `clip.frame_at(t)` output).
    pub uv_rect: [f32; 4],
    /// Index of the frame actually drawn.
    pub frame_index: usize,
}

/// Headless offscreen proof that a sprite animation clip samples
/// by time: validates `clip`, draws **one** sprite quad (identity
/// MVP, white tint) sampling `clip.frame_at(t)` from the
/// procedural two-half atlas ([`sprite_anim_demo_rgba8`]) through
/// the ordinary [`dabi_render::SpriteRenderer`] path on a real
/// headless GPU device, and returns the readback with the sampled
/// frame index/rect.
///
/// The runtime has no sprite entity/scene path yet (its scenes are
/// mesh-based [`CanonicalScene`]s; sprites today exist only as
/// material textures), so this is deliberately the smallest honest
/// wiring: a caller with an explicit `t` gets pixels that change
/// when `t` crosses a frame boundary. Carrying clips in the scene
/// format is a documented follow-up, not done here.
///
/// Errors are strings prefixed with the failing stage:
/// `sprite-anim: …` (invalid clip, or `t` samples no frame — empty
/// frames / invalid fps / non-finite `t`), `device: …` (no headless
/// adapter), `sprite-anim render: …`.
pub fn run_sprite_anim_headless_smoke(
    clip: &dabi_render::SpriteAnimClip,
    t: f32,
) -> Result<SpriteAnimHeadlessFrame, String> {
    clip.validate()
        .map_err(|error| format!("sprite-anim: {error}"))?;
    let frame_index = clip
        .frame_index_at(t)
        .ok_or("sprite-anim: clip samples no frame at t (empty/invalid fps/non-finite t)")?;
    let uv_rect = sprite_anim_frame_at(clip, t)
        .ok_or("sprite-anim: clip samples no frame at t (empty/invalid fps/non-finite t)")?;
    let gpu = pollster::block_on(dabi_platform::request_headless_device())
        .map_err(|error| format!("device: {error}"))?;
    let texture = dabi_render::SpriteTexture::from_rgba8(
        gpu.device(),
        gpu.queue(),
        SPRITE_ANIM_DEMO_WIDTH,
        SPRITE_ANIM_DEMO_HEIGHT,
        &sprite_anim_demo_rgba8(),
    )
    .map_err(|error| format!("sprite-anim render: {error}"))?;
    let renderer = dabi_render::SpriteRenderer::new(gpu.device(), gpu.queue());
    let image = renderer
        .render_sprite(
            &texture,
            Mat4::IDENTITY,
            [1.0, 1.0, 1.0, 1.0],
            uv_rect,
            SPRITE_ANIM_SMOKE_SIZE,
            SPRITE_ANIM_SMOKE_SIZE,
        )
        .map_err(|error| format!("sprite-anim render: {error}"))?;
    Ok(SpriteAnimHeadlessFrame {
        image,
        uv_rect,
        frame_index,
    })
}

/// The runtime player's default keyboard map: context `"runtime"`
/// (active) with `orbit_left` bound to the `ArrowLeft` and `A`
/// keys, `orbit_right` to `ArrowRight` and `D`, `orbit_up` to
/// `ArrowUp` and `W`, `orbit_down` to `ArrowDown` and `S`,
/// `toggle_play` to `Space`, and `reset_view` to `R`. Physical
/// keys ([`dabi_input::KeyCode`]) are layout-independent
/// positions, so WASD means the W/A/S/D *positions* on any layout.
///
/// # Panics
/// Panics if a static binding fails on the fresh map — impossible
/// by construction (see the `expect` comments in the body); a
/// panic here means this function's own invariant broke.
#[must_use]
pub fn default_runtime_map() -> InputMap {
    let mut map = InputMap::new();
    // These binds are infallible by construction (fresh map, a
    // just-created context, distinct controls per action), so an
    // `expect` here can only fire if this fn itself is broken —
    // preferable to a silently missing binding.
    let ctx = map
        .add_context("runtime")
        .expect("fresh map: runtime context is new");
    let key = |code: KeyCode| Control::Key(code);
    for (action, code) in [
        ("orbit_left", KeyCode::ArrowLeft),
        ("orbit_left", KeyCode::A),
        ("orbit_right", KeyCode::ArrowRight),
        ("orbit_right", KeyCode::D),
        ("orbit_up", KeyCode::ArrowUp),
        ("orbit_up", KeyCode::W),
        ("orbit_down", KeyCode::ArrowDown),
        ("orbit_down", KeyCode::S),
        ("toggle_play", KeyCode::Space),
        ("reset_view", KeyCode::R),
    ] {
        map.bind(ctx, action, key(code))
            .expect("fresh map: static runtime bindings do not conflict");
    }
    map.set_active_context("runtime")
        .expect("runtime context was just created");
    map
}

/// Apply one presented frame of runtime input:
///
/// - held `orbit_left`/`orbit_right`/`orbit_up`/`orbit_down`
///   actions move [`OrbitState`] by [`KEYBOARD_ORBIT_STEP`]
///   drag-pixel equivalents (0.03 rad) each through
///   [`apply_drag`] (left/down negative, right/up positive,
///   matching the editor's keyboard orbit);
/// - a `reset_view` just-pressed edge then restores the default
///   orbit (reset wins over a same-frame held orbit key);
/// - a `toggle_play` just-pressed edge flips
///   [`PlaybackState::playing`].
///
/// Frame lifecycle: this consumes edges accumulated since the
/// last presented frame (hosts feed translated events between
/// draws and the windowed draw consumes them once per frame).
/// The *caller* closes the frame with `input.begin_frame()`
/// afterwards (the windowed host does so at the end of its draw
/// callback), so `toggle_play`/`reset_view` fire once per
/// physical press, not once per frame while held.
pub fn apply_runtime_input(state: &mut PlaybackState, orbit: &mut OrbitState, input: &InputState) {
    let mut dx = 0.0_f32;
    let mut dy = 0.0_f32;
    if input.is_down("orbit_left") {
        dx -= KEYBOARD_ORBIT_STEP;
    }
    if input.is_down("orbit_right") {
        dx += KEYBOARD_ORBIT_STEP;
    }
    if input.is_down("orbit_up") {
        dy += KEYBOARD_ORBIT_STEP;
    }
    if input.is_down("orbit_down") {
        dy -= KEYBOARD_ORBIT_STEP;
    }
    if dx != 0.0 || dy != 0.0 {
        apply_drag(orbit, dx, dy);
    }
    if input.just_pressed("reset_view") {
        *orbit = OrbitState::default();
    }
    if input.just_pressed("toggle_play") {
        state.playing = !state.playing;
    }
}

/// Run the headless runtime smoke for `path` and return a one-line
/// summary of the form:
/// `runtime-smoke: meshes=N anim_clips=C skins=S viewport_nonclear=N skin_nonclear=M audio_frames=N audio_nonzero=M bodies=B adapter=<name>`
///
/// Steps: load the scene via [`load_scene_any`]; build (but do not
/// step) the scene's canonical-body physics via
/// [`build_runtime_physics`] — `physics: …` error prefix on an
/// invalid body definition, and the authored `bodies` count is
/// always printed (`0` when the scene has none). The renders below
/// stay at the authored static/posed poses (the initial physics
/// pose is that same authored pose by construction); prepare the first
/// audio clip ([`prepare_audio`] — `audio: …` error prefix on
/// failure) and render 0.5 s of it *offline* through the mixer
/// (never a device sink — headless smoke must stay silent and
/// deterministic; identity spatial gain — no `update_spatial`
/// call — so the counts stay format-stable), counting rendered
/// frames and nonzero samples
/// (`audio_frames`/`audio_nonzero`, both `0` when the scene has no
/// audio; the fields are always printed for format stability);
/// then all-real-GPU work: request a headless device via
/// `dabi_platform`; render every mesh node offscreen at 256x256
/// at the static pose (no clip) and default orbit — through the
/// PBR offscreen renderer when no drawn mesh is skinned
/// ([`use_pbr`]), else through
/// [`dabi_render::OffscreenRenderer::render_meshes_offscreen`] —
/// counting pixels
/// differing from the clear bytes `[63, 97, 153, 255]` (the sRGB
/// encoding of `dabi_render`'s clear color); when any posed draw is
/// skinned and the scene has clips, additionally render the posed
/// batch at half of clip 0's duration (`skin_nonclear`, `0` when
/// not applicable).
///
/// Errors are strings prefixed with the failing stage
/// (`load model: …`, `physics: …`, `audio: …`, `device: …`,
/// `viewport render: …`, `skin render: …`) so callers can distinguish "no GPU on this
/// host" (the `device` error carries the platform's device-error
/// text) from a real failure. Load/audio failure returns `Err`
/// before any GPU work.
pub fn run_headless_smoke(path: &Path) -> Result<String, String> {
    let loaded = load_scene_any(path).map_err(|error| format!("load model: {error}"))?;

    // Physics validation proof (no stepping, no sink): building
    // must succeed for authored bodies to be playable at all; the
    // world is dropped immediately (the still renders below use
    // the authored poses — the initial physics pose by
    // construction). Body-less scenes build to `None`.
    let _physics =
        build_runtime_physics(&loaded.scene).map_err(|error| format!("physics: {error}"))?;

    // Offline audio proof (no sink, no device — deterministic):
    // render 0.5 s of the looped first clip and count frames +
    // nonzero samples. 0/0 when the scene carries no audio.
    let (audio_frames, audio_nonzero) = match prepare_audio(&loaded.scene, &loaded.source_path) {
        Ok(Some(mut audio_state)) => {
            let frames = usize::try_from(audio_state.source_rate / 2).unwrap_or(usize::MAX);
            let channels = usize::from(audio_state.source_channels);
            let mut chunk = vec![0.0_f32; frames.saturating_mul(channels)];
            let rendered = render_audio_chunk(&mut audio_state, &mut chunk);
            let nonzero = chunk[..rendered.saturating_mul(channels)]
                .iter()
                .filter(|sample| **sample != 0.0)
                .count();
            (rendered, nonzero)
        }
        Ok(None) => (0, 0),
        Err(error) => return Err(format!("audio: {error}")),
    };

    let gpu = pollster::block_on(dabi_platform::request_headless_device())
        .map_err(|error| format!("device: {error}"))?;
    let adapter_name = gpu.report().adapter_name.clone();
    let renderer = dabi_render::OffscreenRenderer::new(&gpu);

    let orbit = OrbitState::default();
    if loaded.mesh().is_none() {
        return Err("no meshes".to_owned());
    }

    // Static proof: the clip-less pose at the default orbit, every
    // mesh node in one offscreen target (single-mesh scenes are
    // pixel-identical to the old single `render_mesh` proof).
    // Draw-path selection (whole-frame rule, see `use_pbr`): an
    // unskinned frame renders through PBR (Box's count changes with
    // PBR shading — measured; the smoke tests assert
    // `viewport_nonclear=` substrings only), a skinned frame keeps
    // the lambert renderer byte-identical (Fox unchanged).
    let static_draws =
        runtime_mesh_draws_with_pose(&loaded.scene, &loaded, None, 0.0, orbit, 1.0, None);
    let viewport_nonclear = if use_pbr(&loaded.scene, &static_draws) {
        let pbr_renderer = dabi_render::PbrRenderer::new(gpu.device(), gpu.queue());
        let mut cache = MaterialTextureCache::new();
        with_pbr_mesh_draws(
            &loaded.scene,
            &loaded,
            &static_draws,
            orbit.yaw,
            orbit.pitch,
            &mut cache,
            gpu.device(),
            gpu.queue(),
            |pbr_draws| {
                pbr_renderer
                    .render_meshes_pbr_offscreen(pbr_draws, 256, 256)
                    .map(|image| image.non_clear_pixel_count([63, 97, 153, 255]))
                    .map_err(|error| format!("viewport render: {error}"))
            },
        )?
    } else {
        let static_render_draws = render_mesh_draws(&loaded.scene, &static_draws);
        renderer
            .render_meshes_offscreen(&static_render_draws, 256, 256)
            .map(|image| image.non_clear_pixel_count([63, 97, 153, 255]))
            .map_err(|error| format!("viewport render: {error}"))?
    };

    // Posed-skinned proof when applicable (0 otherwise): the whole
    // posed batch at half clip 0 when any draw is skinned.
    let mut skin_nonclear = 0_usize;
    if let Some(clip) = loaded.scene.animations.first() {
        let time = clip_duration(clip) * 0.5;
        let posed_draws = runtime_mesh_draws_with_pose(
            &loaded.scene,
            &loaded,
            Some(clip),
            time,
            orbit,
            1.0,
            None,
        );
        if posed_draws.iter().any(|draw| draw.skin.is_some()) {
            let posed_render_draws = render_mesh_draws(&loaded.scene, &posed_draws);
            skin_nonclear = renderer
                .render_meshes_offscreen(&posed_render_draws, 256, 256)
                .map(|image| image.non_clear_pixel_count([63, 97, 153, 255]))
                .map_err(|error| format!("skin render: {error}"))?;
        }
    }

    Ok(format!(
        "runtime-smoke: meshes={} anim_clips={} skins={} viewport_nonclear={} skin_nonclear={} audio_frames={} audio_nonzero={} bodies={} adapter={}",
        loaded.scene.meshes.len(),
        loaded.scene.animations.len(),
        loaded.scene.skins.len(),
        viewport_nonclear,
        skin_nonclear,
        audio_frames,
        audio_nonzero,
        loaded.scene.body_count(),
        adapter_name
    ))
}

// ---------------------------------------------------------------------------
// Save slots (v1): versioned atomic persistence of player state
// ---------------------------------------------------------------------------

/// The only supported runtime save `format_version` (v1). A payload
/// stamped with any other version is rejected by [`read_save`] /
/// [`write_save`] with an error naming the actual version, never
/// silently misread.
pub const RUNTIME_SAVE_FORMAT_VERSION: u32 = 1;

/// Maximum save-slot name length (characters). Slot names are also
/// restricted to `[A-Za-z0-9_-]` — see [`save_path_for`].
pub const RUNTIME_SAVE_MAX_SLOT_LEN: usize = 64;

/// Saved orbit angles: field-for-field copies of [`OrbitState`]'s
/// values (`yaw`/`pitch` in radians). [`OrbitState`] has no stored
/// target or distance in v1 — the camera target and fit distance are
/// derived from scene bounds per frame (see `orbit_mvp_bounds`) — so
/// nothing else is persisted here.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RuntimeSaveOrbit {
    /// Orbit yaw in radians (YXZ Y angle), as stored in
    /// [`OrbitState::yaw`].
    pub yaw: f32,
    /// Orbit pitch in radians (YXZ X angle), as stored in
    /// [`OrbitState::pitch`].
    pub pitch: f32,
}

/// Versioned runtime save payload (v1): the window-independent
/// progress scalars that are worth restoring across runs — the scene
/// source path plus the orbit and playback state, including the
/// play/pause flag ([`apply_save_data`] restores
/// [`PlaybackState::playing`] from it). Everything else
/// (GPU/device handles, scene contents) is deliberately excluded;
/// the scene itself is reloaded from `scene_source`.
///
/// JSON shape (written by [`write_save`], read strictly by
/// [`read_save`]):
///
/// ```json
/// {
///   "format_version": 1,
///   "scene_source": "scenes/demo.glb",
///   "orbit": {"yaw": 0.7, "pitch": 0.5},
///   "clip_index": 0,
///   "playhead_secs": 0.0,
///   "playing": false
/// }
/// ```
///
/// Strictness: every field above except `playing` is required and
/// typed — a missing or mistyped field, a corrupt/truncated file,
/// a non-finite float, or a negative `playhead_secs` is an `Err`,
/// never a panic and never a silent default (the parser is
/// hand-written over `serde_json` like [`parse_export_manifest`],
/// because `dabi_runtime` depends on `serde_json` but not on
/// `serde` with derive). `playing` is the one additive-v1 field
/// with a reader default: the writer always emits it, but a legacy
/// v1 file written before it existed (no `playing` key) loads
/// with `playing == false`; a present-but-non-boolean `playing`
/// is an `Err`.
///
/// Format compatibility within v1 (`format_version` stays 1, the
/// same additive pattern `SceneFile` uses for new fields):
///
/// - New reader, old file: a file without `playing` reads as
///   paused (`playing == false`), every other field exact.
/// - Old reader, new file: a pre-`playing` binary looks up only
///   the fields it knows and ignores unknown extra fields (the
///   hand-written parser reads named fields only), so it loads the
///   new file and restores everything except `playing`, which that
///   binary by definition does not restore. Unknown extra fields
///   are likewise ignored here, so a future additive v1 writer
///   stays readable by this reader.
#[derive(Debug, Clone, PartialEq)]
pub struct RuntimeSaveData {
    /// Save format version; [`RuntimeSaveData::new`] stamps
    /// [`RUNTIME_SAVE_FORMAT_VERSION`] (= 1).
    pub format_version: u32,
    /// Scene source as a string (the loaded scene's `source_path`,
    /// lossy UTF-8 — see [`save_data_from_state`]).
    pub scene_source: String,
    /// Orbit angles copied from [`OrbitState`].
    pub orbit: RuntimeSaveOrbit,
    /// Selected animation clip index, copied from
    /// [`PlaybackState::clip_index`] (clamped to the clip range at
    /// use sites, as in the live state).
    pub clip_index: usize,
    /// Playhead within the active clip in seconds, copied from
    /// [`PlaybackState::time`]; must be finite and `>= 0.0`.
    pub playhead_secs: f32,
    /// Play/pause flag copied from [`PlaybackState::playing`] and
    /// restored by [`apply_save_data`]. The writer always emits
    /// it; the reader defaults a missing key (legacy v1 files) to
    /// `false` — see the type docs for the compatibility rules.
    pub playing: bool,
}

impl RuntimeSaveData {
    /// Build a v1 save payload, stamping `format_version` =
    /// [`RUNTIME_SAVE_FORMAT_VERSION`] (mirror of
    /// `dabi_scene_types::SceneFile::new`).
    #[must_use]
    pub fn new(
        scene_source: String,
        orbit: RuntimeSaveOrbit,
        clip_index: usize,
        playhead_secs: f32,
        playing: bool,
    ) -> Self {
        Self {
            format_version: RUNTIME_SAVE_FORMAT_VERSION,
            scene_source,
            orbit,
            clip_index,
            playhead_secs,
            playing,
        }
    }
}

/// Validate a save payload before it is written or applied: version
/// must be [`RUNTIME_SAVE_FORMAT_VERSION`], every float must be
/// finite (JSON cannot represent NaN, and `serde_json` would emit
/// `null` for a non-finite `f32`, producing an unreadable file),
/// and `playhead_secs` must not be negative.
fn validate_runtime_save_data(data: &RuntimeSaveData) -> Result<(), String> {
    if data.format_version != RUNTIME_SAVE_FORMAT_VERSION {
        return Err(format!(
            "unsupported save format_version {} (expected {})",
            data.format_version, RUNTIME_SAVE_FORMAT_VERSION
        ));
    }
    for (label, value) in [
        ("orbit.yaw", data.orbit.yaw),
        ("orbit.pitch", data.orbit.pitch),
        ("playhead_secs", data.playhead_secs),
    ] {
        if !value.is_finite() {
            return Err(format!("save field {label} must be finite"));
        }
    }
    if data.playhead_secs < 0.0 {
        return Err("save field playhead_secs must be >= 0".to_owned());
    }
    Ok(())
}

/// Whether `slot` is a valid save-slot name: 1–
/// [`RUNTIME_SAVE_MAX_SLOT_LEN`] characters of `[A-Za-z0-9_-]` only.
/// This rejects empty names, `.`/`..`, and every path separator, so
/// a slot name can never escape its slot directory.
fn valid_save_slot_name(slot: &str) -> bool {
    !slot.is_empty()
        && slot.len() <= RUNTIME_SAVE_MAX_SLOT_LEN
        && slot
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
}

/// Resolve the file path for save `slot` inside `slot_dir`
/// (`<slot_dir>/<slot>.json`).
///
/// Slot names are sanitized strictly: only 1–
/// [`RUNTIME_SAVE_MAX_SLOT_LEN`] characters of `[A-Za-z0-9_-]` are
/// accepted. Anything else — empty, `.`/`..`, `/` or `\` separators,
/// dots, spaces, non-ASCII — is an `Err` naming the rejected slot,
/// so a slot name can never traverse out of `slot_dir`.
///
/// # Errors
///
/// `invalid save slot name: "<slot>" (allowed: …)` for a rejected
/// name.
pub fn save_path_for(slot_dir: &Path, slot: &str) -> Result<PathBuf, String> {
    if !valid_save_slot_name(slot) {
        return Err(format!(
            "invalid save slot name: {slot:?} (allowed: 1-{RUNTIME_SAVE_MAX_SLOT_LEN} chars of [A-Za-z0-9_-])"
        ));
    }
    Ok(slot_dir.join(format!("{slot}.json")))
}

/// Temporary sibling path for atomic saves of `path`
/// (`<file_name>.<pid>.tmp` in the same directory), mirroring
/// `dabi_editor::settings`' atomic-save helper (duplicated here:
/// the runtime crate must not depend on `dabi_editor`, both Tier 6).
fn save_temp_sibling_path(path: &Path) -> PathBuf {
    if let Some(file_name) = path.file_name() {
        let mut name = file_name.to_owned();
        name.push(format!(".{}.tmp", std::process::id()));
        path.with_file_name(name)
    } else {
        let mut name = path.as_os_str().to_owned();
        name.push(format!(".{}.tmp", std::process::id()));
        PathBuf::from(name)
    }
}

/// Best-effort `fsync` of `path`'s parent directory after a
/// successful rename, so the rename itself is forced to stable
/// storage where the platform/filesystem supports opening and
/// syncing a directory (unix). Every failure — open or sync — is
/// ignored: the save is already published at that point, and some
/// filesystems refuse directory syncs outright. On non-unix
/// targets this is a no-op (the file itself is still synced
/// before the rename — see [`write_save`]).
fn sync_save_parent_dir(path: &Path) {
    #[cfg(unix)]
    {
        let dir = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        if let Ok(dir_file) = std::fs::File::open(dir) {
            let _ = dir_file.sync_all();
        }
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
}

/// Write `data` to `path` atomically and durably (rename publish
/// plus `fsync`): parent directories are created, the pretty JSON
/// is written to a temporary sibling file (`<name>.<pid>.tmp`,
/// mirroring the editor settings save) and synced to storage
/// (`File::sync_all`), then renamed over `path` — an atomic
/// replace on POSIX, and atomic across the rename because the
/// temp file is in the same directory as the target. After a
/// successful rename the parent directory is synced best-effort
/// where supported (unix; see `sync_save_parent_dir`). The target
/// is never written partially: readers see either the old file
/// or the new one. On any failure before the rename — including
/// a temp-file write or sync failure — the temp file is removed
/// (best effort), an error is returned, and the target is left
/// untouched.
///
/// Durability is unconditional (no opt-in flag): saves are
/// infrequent, so the per-save sync cost is accepted — there is
/// no non-durable fast path. Honest scope: the guarantee is
/// exactly rename-atomicity plus the `fsync` semantics above —
/// the temp file's contents are synced before the rename and the
/// directory entry after it, where the platform/filesystem
/// supports it. No broader claim is made (e.g. about hardware
/// that does not honour `fsync`, or filesystems where directory
/// sync is unavailable) beyond those semantics. The previous
/// save is likewise not retained.
///
/// `data` is validated first (see `validate_runtime_save_data`):
/// a wrong `format_version`, a non-finite float, or a negative
/// `playhead_secs` is an `Err` before any filesystem write.
///
/// # Errors
///
/// Strings: the validation errors; `serialize save <path>: …`;
/// `create save dir <dir>: …`; `write save <path>: …` (temp-file
/// create/write/sync failures); `rename save <temp> -> <path>: …`.
pub fn write_save(path: &Path, data: &RuntimeSaveData) -> Result<(), String> {
    validate_runtime_save_data(data)?;
    let payload = serde_json::json!({
        "format_version": data.format_version,
        "scene_source": data.scene_source,
        "orbit": {"yaw": data.orbit.yaw, "pitch": data.orbit.pitch},
        "clip_index": data.clip_index,
        "playhead_secs": data.playhead_secs,
        "playing": data.playing,
    });
    let text = serde_json::to_string_pretty(&payload)
        .map_err(|error| format!("serialize save {}: {error}", path.display()))?;
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("create save dir {}: {error}", parent.display()))?;
    }
    let temp_path = save_temp_sibling_path(path);
    // Write + sync the temp file before publishing: a write or
    // sync failure is an `Err` here, with the target untouched
    // and the temp file removed (same failure posture as the
    // rename below).
    let temp_result: std::io::Result<()> = (|| {
        use std::io::Write as _;
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(&temp_path)?;
        file.write_all(text.as_bytes())?;
        file.sync_all()?;
        Ok(())
    })();
    if let Err(error) = temp_result {
        let _ = std::fs::remove_file(&temp_path);
        return Err(format!("write save {}: {error}", temp_path.display()));
    }
    match std::fs::rename(&temp_path, path) {
        Ok(()) => {
            sync_save_parent_dir(path);
            Ok(())
        }
        Err(error) => {
            let _ = std::fs::remove_file(&temp_path);
            Err(format!(
                "rename save {} -> {}: {error}",
                temp_path.display(),
                path.display()
            ))
        }
    }
}

/// Required field `field` of a save JSON object.
fn save_required<'a>(
    object: &'a serde_json::Map<String, serde_json::Value>,
    field: &str,
) -> Result<&'a serde_json::Value, String> {
    object
        .get(field)
        .ok_or_else(|| format!("save missing field {field}"))
}

/// Required string field of a save JSON object.
fn save_string_field(
    object: &serde_json::Map<String, serde_json::Value>,
    field: &str,
) -> Result<String, String> {
    save_required(object, field)?
        .as_str()
        .map(ToOwned::to_owned)
        .ok_or_else(|| format!("save field {field} must be a string"))
}

/// Required non-negative integer field, converted to `usize`.
fn save_usize_field(
    object: &serde_json::Map<String, serde_json::Value>,
    field: &str,
) -> Result<usize, String> {
    let value = save_required(object, field)?
        .as_u64()
        .ok_or_else(|| format!("save field {field} must be a non-negative integer"))?;
    usize::try_from(value).map_err(|_| format!("save field {field} must be a non-negative integer"))
}

/// Required numeric field, converted to `f32`. Rejects non-finite
/// results: JSON text like `1e999` parses through `serde_json` to a
/// non-finite (or null) value, and a huge finite `f64` overflows
/// `f32` to infinity — both are errors here, never a poisoned
/// camera/playhead. The `f64 -> f32` truncation is deliberate and
/// guarded by the finite check immediately after it.
#[allow(clippy::cast_possible_truncation)]
fn save_f32_field(
    object: &serde_json::Map<String, serde_json::Value>,
    field: &str,
    label: &str,
) -> Result<f32, String> {
    let raw = save_required(object, field)?
        .as_f64()
        .ok_or_else(|| format!("save field {label} must be a number"))?;
    let value = raw as f32;
    if !value.is_finite() {
        return Err(format!("save field {label} must be finite"));
    }
    Ok(value)
}

/// Read and strictly validate a save file (see [`RuntimeSaveData`]
/// for the format and strictness rules). A corrupt save is always
/// an `Err`, never a panic and never a silent default — callers
/// decide whether to fall back to a fresh state.
///
/// # Errors
///
/// Strings: `save not found: <path>` when the file does not exist
/// (distinct from every other failure); `read save <path>: …` for
/// other I/O failures; `invalid save JSON in <path>: …` for
/// unparseable content; `save must be a JSON object`;
/// `unsupported save format_version <n> (expected 1)` naming the
/// actual version; `save missing field <field>` (every field
/// except `playing`, which defaults to `false` when absent);
/// `save field <label> must be …` for mistyped/non-finite/negative
/// values (including a present non-boolean `playing`).
pub fn read_save(path: &Path) -> Result<RuntimeSaveData, String> {
    let bytes = std::fs::read(path).map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            format!("save not found: {}", path.display())
        } else {
            format!("read save {}: {error}", path.display())
        }
    })?;
    let value: serde_json::Value = serde_json::from_slice(&bytes)
        .map_err(|error| format!("invalid save JSON in {}: {error}", path.display()))?;
    let Some(object) = value.as_object() else {
        return Err("save must be a JSON object".to_owned());
    };
    let version = save_required(object, "format_version")?
        .as_u64()
        .ok_or_else(|| "save field format_version must be a non-negative integer".to_owned())?;
    if version != u64::from(RUNTIME_SAVE_FORMAT_VERSION) {
        return Err(format!(
            "unsupported save format_version {version} (expected {RUNTIME_SAVE_FORMAT_VERSION})"
        ));
    }
    let scene_source = save_string_field(object, "scene_source")?;
    let orbit_value = save_required(object, "orbit")?;
    let Some(orbit_object) = orbit_value.as_object() else {
        return Err("save field orbit must be an object".to_owned());
    };
    let yaw = save_f32_field(orbit_object, "yaw", "orbit.yaw")?;
    let pitch = save_f32_field(orbit_object, "pitch", "orbit.pitch")?;
    let clip_index = save_usize_field(object, "clip_index")?;
    let playhead_secs = save_f32_field(object, "playhead_secs", "playhead_secs")?;
    // `playing` is the one additive-v1 optional field: legacy v1
    // files without the key load as paused, but a present
    // wrong-typed value is still a strict error.
    let playing = match object.get("playing") {
        Some(value) => value
            .as_bool()
            .ok_or_else(|| "save field playing must be a boolean".to_owned())?,
        None => false,
    };
    let data = RuntimeSaveData {
        format_version: RUNTIME_SAVE_FORMAT_VERSION,
        scene_source,
        orbit: RuntimeSaveOrbit { yaw, pitch },
        clip_index,
        playhead_secs,
        playing,
    };
    validate_runtime_save_data(&data)?;
    Ok(data)
}

/// List save-slot names in `dir`: the stems of regular `*.json`
/// files whose stem is a valid slot name (see
/// [`save_path_for`]), sorted ascending. Non-JSON files, invalid
/// slot stems, and subdirectories are ignored. A missing/unreadable
/// directory yields an empty vec (no error — mirrors the settings
/// load's never-fail posture), so callers can list unconditionally.
#[must_use]
pub fn list_saves(dir: &Path) -> Vec<String> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut names = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        if path.extension().and_then(|ext| ext.to_str()) != Some("json") {
            continue;
        }
        let Some(stem) = path.file_stem().and_then(|stem| stem.to_str()) else {
            continue;
        };
        if valid_save_slot_name(stem) {
            names.push(stem.to_owned());
        }
    }
    names.sort();
    names
}

/// Snapshot live player state as a v1 [`RuntimeSaveData`]: `orbit`
/// fields copied from `orbit`, `clip_index` / `playhead_secs` /
/// `playing` from `playback`, and `scene_source` from
/// `scene_source` via lossy UTF-8 (a non-UTF-8 path would not
/// round-trip byte-exact — scene
/// sources in practice are UTF-8). Values are copied verbatim; a
/// non-finite or negative value in the live state is rejected later
/// by [`write_save`], not here.
#[must_use]
pub fn save_data_from_state(
    scene_source: &Path,
    orbit: &OrbitState,
    playback: &PlaybackState,
) -> RuntimeSaveData {
    RuntimeSaveData::new(
        scene_source.to_string_lossy().into_owned(),
        RuntimeSaveOrbit {
            yaw: orbit.yaw,
            pitch: orbit.pitch,
        },
        playback.clip_index,
        playback.time,
        playback.playing,
    )
}

/// Restore `orbit` and `playback` from a v1 save payload: yaw is
/// wrapped into `[-π, π)` and pitch clamped to
/// `[-PITCH_LIMIT, PITCH_LIMIT]` — the same ranges [`apply_drag`]
/// maintains — `clip_index`, `playhead_secs`, and `playing` are
/// copied onto `playback` (so a saved pause stays paused and a
/// saved playing state resumes; legacy v1 saves without the key
/// arrive here as `playing == false` — see [`RuntimeSaveData`]).
/// The scene named by
/// [`RuntimeSaveData::scene_source`] is *not* loaded here; the
/// caller decides whether/how to reload it.
///
/// Validation happens before any mutation: an invalid payload
/// (wrong version, non-finite float, negative playhead — see
/// `validate_runtime_save_data`) is an `Err` and leaves both
/// states unchanged.
pub fn apply_save_data(
    data: &RuntimeSaveData,
    orbit: &mut OrbitState,
    playback: &mut PlaybackState,
) -> Result<(), String> {
    validate_runtime_save_data(data)?;
    let two_pi = core::f32::consts::TAU;
    let pi = core::f32::consts::PI;
    // Wrap only out-of-range yaw (the [`apply_drag`] formula), so an
    // in-range saved yaw restores bit-exactly.
    orbit.yaw = if data.orbit.yaw < -pi || data.orbit.yaw >= pi {
        (data.orbit.yaw + pi).rem_euclid(two_pi) - pi
    } else {
        data.orbit.yaw
    };
    orbit.pitch = data.orbit.pitch.clamp(-PITCH_LIMIT, PITCH_LIMIT);
    playback.clip_index = data.clip_index;
    playback.time = data.playhead_secs;
    playback.playing = data.playing;
    Ok(())
}

/// Default slot directory for save-on-exit ([`SaveOnExit`]) when the
/// caller does not choose one: the relative `saves` directory under
/// the process working directory. The desktop binary's
/// `--slot-dir` flag overrides it; `--save-slot` runs without
/// `--slot-dir` land here.
pub const DEFAULT_SAVE_SLOT_DIR: &str = "saves";

/// Shared snapshot cell for save-on-exit: the draw closure (sole
/// writer) stores the latest [`RuntimeSaveData`] snapshot on every
/// presented frame; the entry variant that ran the loop reads it
/// after the loop returns (see [`finalize_save`]). `Mutex` (rather
/// than the `Rc<RefCell<…>>` the in-process player state uses)
/// because the cell is a deliberately small standalone hand-off
/// seam: it is created and finalized outside the closures, is
/// poison-recoverable, and headless tests can seed and finalize it
/// without any window/GPU state.
pub type SaveSnapshotCell = Arc<Mutex<Option<RuntimeSaveData>>>;

/// Save-on-exit configuration: where to write the final snapshot
/// when a windowed run exits cleanly — `<slot_dir>/<slot>.json`
/// (see [`save_path_for`] for the slot-name rules). Consumed by
/// [`run_windowed_loaded_scene_with_save`] (desktop; Android and
/// wasm entries pass no config in v1) and by [`finalize_save`].
///
/// The scene source is deliberately NOT part of this config: the
/// snapshot already carries it, built by the draw closure from
/// the loaded scene's own `source_path` (the closures own the
/// loaded scene, so no copy needs capturing before the move).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SaveOnExit {
    /// Directory holding slot files (created on write by
    /// [`write_save`]); [`DEFAULT_SAVE_SLOT_DIR`] when unset.
    pub slot_dir: PathBuf,
    /// Slot name (`[A-Za-z0-9_-]`, 1–[`RUNTIME_SAVE_MAX_SLOT_LEN`]
    /// chars — validated by [`save_path_for`]).
    pub slot: String,
}

/// Finalize save-on-exit: publish the snapshot held in `cell` to
/// the slot named by `cfg`, if any.
///
/// Order and semantics (pinned by `tests/save_on_exit.rs`):
///
/// - `cfg.slot` is validated first via [`save_path_for`]: an
///   invalid slot is an `Err` even when the cell is empty — a bad
///   save config is never silently dropped as a no-op.
/// - The cell is then *taken* (`Option::take`): a second call
///   with the same cell finds it empty and is an `Ok` no-op. The
///   snapshot is consumed even if the write fails (the cell is
///   an ephemeral hand-off, not a retry queue; the `Err` is the
///   signal to surface).
/// - Empty cell (the loop exited before the first presented
///   frame) → `Ok(())`, and no file or directory is created.
/// - Otherwise the snapshot is written with [`write_save`]
///   (which re-validates the payload) and its errors propagate.
///
/// A poisoned cell lock is recovered via `into_inner`: the only
/// writer stores one fully-built snapshot per lock hold, so the
/// recovered value cannot be torn.
pub fn finalize_save(cell: &SaveSnapshotCell, cfg: &SaveOnExit) -> Result<(), String> {
    let path = save_path_for(&cfg.slot_dir, &cfg.slot)?;
    let snapshot = match cell.lock() {
        Ok(mut guard) => guard.take(),
        Err(poisoned) => poisoned.into_inner().take(),
    };
    let Some(data) = snapshot else {
        return Ok(());
    };
    write_save(&path, &data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use dabi_asset_types::{
        AnimChannel, AnimOutputs, AnimPath, AnimSampler, BodyDef, BodyKindData, Interpolation,
        MaterialData, MeshData, NodeData, ShapeData, TextureData, TextureSource,
    };
    use dabi_input::InputEvent;
    use dabi_math::{Mat4, Vec3, Vec4};

    fn box_glb_path() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/glb/Box.glb")
    }

    fn box_animated_glb_path() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/glb/BoxAnimated.glb")
    }

    fn fox_glb_path() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/glb/Fox.glb")
    }

    fn assert_f32_near(actual: f32, expected: f32, eps: f32, what: &str) {
        assert!(
            (actual - expected).abs() <= eps,
            "{what}: actual {actual}, expected {expected}, eps {eps}"
        );
    }

    /// Unique temp directory for the `.dabiscene` roundtrip test,
    /// removed best-effort on drop (pid + clock + counter; no
    /// `tempfile` dependency — same pattern as the editor tests).
    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> Self {
            use std::sync::atomic::{AtomicU32, Ordering};
            static COUNTER: AtomicU32 = AtomicU32::new(0);
            let unique = COUNTER.fetch_add(1, Ordering::Relaxed);
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |duration| duration.as_nanos());
            let path = std::env::temp_dir().join(format!(
                "dabi_runtime_test_{tag}_{}_{nanos}_{unique}",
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

    fn scene_with_clip(duration: f32) -> CanonicalScene {
        CanonicalScene {
            animations: vec![AnimClip {
                name: "test".to_owned(),
                channels: vec![AnimChannel {
                    sampler: 0,
                    target_node: 0,
                    path: AnimPath::Translation,
                }],
                samplers: vec![AnimSampler {
                    times: vec![0.0, duration],
                    interpolation: Interpolation::Linear,
                    outputs: AnimOutputs::Translation(vec![[0.0; 3], [0.0; 3]]),
                }],
            }],
            ..CanonicalScene::default()
        }
    }

    #[test]
    fn load_scene_any_reads_real_box_glb() {
        let path = box_glb_path();
        let loaded = load_scene_any(&path).expect("real Box.glb must load");
        assert_eq!(loaded.source_path, path);
        assert_eq!(loaded.mesh_index, 0);
        assert_eq!(loaded.scene.meshes.len(), 1);
        assert_eq!(loaded.scene.nodes.len(), 2);
        let mesh = loaded.mesh().expect("mesh_index 0 must be in range");
        assert_eq!(mesh.positions.len(), 24);
        assert_eq!(mesh.indices.len(), 36);
        assert_eq!(mesh.bounds_min, [-0.5, -0.5, -0.5]);
        assert_eq!(mesh.bounds_max, [0.5, 0.5, 0.5]);
        // Box material "Red" baseColorFactor [0.8, 0, 0, 1].
        let expected = [0.8f32, 0.0, 0.0, 1.0];
        for (actual, want) in loaded.base_color.iter().zip(expected) {
            assert!(
                (actual - want).abs() < 1e-6,
                "base_color {:?} vs {expected:?}",
                loaded.base_color
            );
        }
    }

    #[test]
    fn load_scene_any_roundtrips_dabiscene() {
        let loaded = load_scene_any(&box_glb_path()).expect("real Box.glb must load");
        let temp = TempDir::new("dabiscene");
        let saved_path = temp.path.join("Box.dabiscene");
        dabi_scene::save_scene(&saved_path, &loaded.scene).expect("scene must save");

        let reloaded = load_scene_any(&saved_path).expect("saved .dabiscene must load");
        assert_eq!(reloaded.source_path, saved_path);
        assert_eq!(reloaded.mesh_index, 0);
        assert_eq!(reloaded.scene.meshes.len(), 1);
        assert_eq!(reloaded.scene.nodes.len(), 2);
        let mesh = reloaded.mesh().expect("mesh_index 0 must be in range");
        assert_eq!(mesh.bounds_min, [-0.5, -0.5, -0.5]);
        assert_eq!(mesh.bounds_max, [0.5, 0.5, 0.5]);
        let expected = [0.8f32, 0.0, 0.0, 1.0];
        for (actual, want) in reloaded.base_color.iter().zip(expected) {
            assert!(
                (actual - want).abs() < 1e-6,
                "reloaded base_color {:?} vs {expected:?}",
                reloaded.base_color
            );
        }
    }

    #[test]
    fn load_scene_any_rejects_unknown_extension_before_reading() {
        // Dispatch happens before filesystem access: these paths do
        // not exist, yet the error must be the dispatch error.
        let unsupported = load_scene_any(Path::new("nope.fbx")).expect_err("fbx must be Err");
        assert!(
            unsupported.contains("unsupported scene file extension"),
            "error: {unsupported}"
        );
        assert!(unsupported.contains("fbx"), "error: {unsupported}");
        let no_ext = load_scene_any(Path::new("scene")).expect_err("no extension must be Err");
        assert!(
            no_ext.contains("unsupported scene file extension"),
            "error: {no_ext}"
        );
        assert!(no_ext.contains("<none>"), "error: {no_ext}");
    }

    #[test]
    fn load_scene_any_missing_glb_is_read_err() {
        let missing = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/glb/__missing_for_test__.glb");
        let error = load_scene_any(&missing).expect_err("missing .glb must be Err");
        assert!(
            error.contains("read"),
            "error should name the read: {error}"
        );
        assert!(
            error.contains("__missing_for_test__.glb"),
            "error should name the path: {error}"
        );
    }

    #[test]
    fn load_scene_from_glb_bytes_loads_embedded_box() {
        // The exact bytes the Android entry embeds via include_bytes!.
        let bytes = include_bytes!("../../../fixtures/glb/Box.glb");
        let loaded =
            load_scene_from_glb_bytes(bytes, "embedded:Box.glb").expect("embedded Box must load");
        assert_eq!(loaded.source_path, PathBuf::from("embedded:Box.glb"));
        assert_eq!(loaded.mesh_index, 0);
        assert_eq!(loaded.scene.meshes.len(), 1);
        let expected = [0.8f32, 0.0, 0.0, 1.0];
        for (actual, want) in loaded.base_color.iter().zip(expected) {
            assert!(
                (actual - want).abs() < 1e-6,
                "base_color {:?} vs {expected:?}",
                loaded.base_color
            );
        }
        let error =
            load_scene_from_glb_bytes(&[], "embedded:empty.glb").expect_err("empty bytes must Err");
        assert!(
            error.contains("import embedded:empty.glb:"),
            "error: {error}"
        );
    }

    /// Serializes a one-mesh scene named `name` as a v1
    /// `SceneFile` payload (the pack scene-entry shape).
    fn named_scene_file_json(name: &str) -> Vec<u8> {
        let scene = CanonicalScene {
            name: name.to_owned(),
            meshes: vec![MeshData::default()],
            ..CanonicalScene::default()
        };
        serde_json::to_vec(&dabi_scene_types::SceneFile::new(scene))
            .expect("named scene serializes")
    }

    /// Builds a valid v1 `export.json` manifest payload pointing
    /// at `scene_key` for `target`, with one texture and one
    /// audio reference (the full writer shape).
    fn export_manifest_json_bytes(scene_key: &str, target: &str) -> Vec<u8> {
        let texture_key =
            dabi_assets::CookKey::compute(b"texture-bytes", "test", "1", "", 1, target);
        let audio_key = dabi_assets::CookKey::compute(b"audio-bytes", "test", "1", "", 1, target);
        serde_json::to_vec(&serde_json::json!({
            "project": "testproj",
            "target": target,
            "scene_key": scene_key,
            "textures": [
                {"key": texture_key.as_str(), "source_index": 0, "bytes": 3}
            ],
            "audios": [
                {"key": audio_key.as_str(), "source_index": 0, "bytes": 10}
            ],
            "format_version": 1,
        }))
        .expect("test manifest serializes")
    }

    /// Builds a minimal export-style pack in memory: the Box scene
    /// as the scene entry plus a valid `export.json` manifest
    /// entry pointing at it (the manifest-guided happy path; a
    /// present-but-incomplete manifest is a strict error now, so
    /// the manifest must carry every required field).
    fn test_pack_bytes() -> Vec<u8> {
        use dabi_assets::{CookKey, build_pack};
        let loaded = load_scene_any(&box_glb_path()).expect("real Box.glb must load");
        let scene_json = dabi_scene::scene_to_json(&loaded.scene).expect("scene serializes");
        let scene_key = CookKey::compute(
            scene_json.as_bytes(),
            "dabi_export",
            "1",
            "target=desktop;compression=bc7",
            1,
            "desktop",
        );
        let manifest_key = export_manifest_key("desktop");
        let manifest = serde_json::json!({
            "project": "test",
            "target": "desktop",
            "scene_key": scene_key.as_str(),
            "textures": [],
            "audios": [],
            "format_version": 1,
        });
        let manifest_bytes = serde_json::to_vec(&manifest).expect("test manifest serializes");
        build_pack(&[
            (scene_key, scene_json.into_bytes()),
            (manifest_key, manifest_bytes),
        ])
        .expect("test pack builds")
    }

    #[test]
    fn load_scene_from_pak_finds_scene_entry() {
        let bytes = test_pack_bytes();
        let loaded = load_scene_from_pak(&bytes).expect("scene entry must load from pack");
        assert_eq!(loaded.source_path, PathBuf::from("<pak>"));
        assert_eq!(loaded.mesh_index, 0);
        assert_eq!(loaded.scene.meshes.len(), 1);
        assert_eq!(loaded.scene.nodes.len(), 2);
        let expected = [0.8f32, 0.0, 0.0, 1.0];
        for (actual, want) in loaded.base_color.iter().zip(expected) {
            assert!(
                (actual - want).abs() < 1e-6,
                "base_color {:?} vs {expected:?}",
                loaded.base_color
            );
        }
    }

    fn embedded_box() -> Result<LoadedRuntimeScene, String> {
        load_scene_from_glb_bytes(
            include_bytes!("../../../fixtures/glb/Box.glb"),
            "embedded:Box.glb",
        )
    }

    #[test]
    fn android_initial_scene_empty_pak_uses_embedded_demo() {
        let (loaded, origin) =
            android_initial_scene_with(&[], embedded_box).expect("embedded demo must load");
        assert_eq!(origin, "embedded demo");
        assert_eq!(loaded.source_path, PathBuf::from("embedded:Box.glb"));
        assert_eq!(loaded.scene.meshes.len(), 1, "Box demo has one mesh");
    }

    #[test]
    fn android_initial_scene_valid_pak_wins() {
        let bytes = test_pack_bytes();
        let (loaded, origin) =
            android_initial_scene_with(&bytes, embedded_box).expect("packed scene must load");
        assert_eq!(origin, "packed scene");
        assert_eq!(loaded.source_path, PathBuf::from("<pak>"));
        assert_eq!(loaded.scene.meshes.len(), 1);
    }

    #[test]
    fn android_initial_scene_garbage_pak_falls_back_with_diagnostic_label() {
        let (loaded, origin) = android_initial_scene_with(b"not a pack at all", embedded_box)
            .expect("embedded fallback must load");
        assert!(
            origin.starts_with("embedded demo (packed scene failed:"),
            "origin label must carry the pak failure: {origin}"
        );
        assert_eq!(loaded.source_path, PathBuf::from("embedded:Box.glb"));
    }

    #[test]
    fn load_scene_from_pak_rejects_garbage_and_sceneless_packs() {
        let garbage = load_scene_from_pak(b"not a pack at all").expect_err("garbage must Err");
        assert!(garbage.contains("open pack:"), "error: {garbage}");

        let empty = dabi_assets::build_pack(&[]).expect("empty pack builds");
        let sceneless = load_scene_from_pak(&empty).expect_err("empty pack must Err");
        assert_eq!(sceneless, "no scene entry found in pack");
    }

    #[test]
    fn load_scene_any_dispatches_dabipak_file() {
        let temp = TempDir::new("dabipak");
        let pak_path = temp.path.join("assets.dabipak");
        std::fs::write(&pak_path, test_pack_bytes()).expect("write pack file");

        let loaded = load_scene_any(&pak_path).expect(".dabipak must load via dispatch");
        assert_eq!(loaded.source_path, pak_path);
        assert_eq!(loaded.mesh_index, 0);
        assert_eq!(loaded.scene.meshes.len(), 1);
    }

    #[test]
    fn manifest_guided_load_prefers_manifest_scene_over_earlier_decoy() {
        use dabi_assets::{CookKey, PackReader, build_pack};
        let scene_key = CookKey::compute(b"scene-bytes", "test", "1", "", 1, "desktop");
        let manifest_key = export_manifest_key("desktop");
        // Find a decoy key sorting strictly before the real scene
        // key (deterministic nonce search over computed keys), so
        // the scan heuristic would pick the decoy by key order.
        let mut decoy_key = None;
        for nonce in 0..1000_u32 {
            let candidate = CookKey::compute(
                format!("decoy-{nonce}").as_bytes(),
                "test",
                "1",
                "",
                1,
                "desktop",
            );
            if candidate.as_str() < scene_key.as_str() && candidate != manifest_key {
                decoy_key = Some(candidate);
                break;
            }
        }
        let decoy_key = decoy_key.expect("decoy key search must find a smaller key");
        assert!(
            decoy_key.as_str() < scene_key.as_str(),
            "precondition: decoy key {} must sort before scene key {}",
            decoy_key.as_str(),
            scene_key.as_str()
        );
        let bytes = build_pack(&[
            (scene_key.clone(), named_scene_file_json("RealScene")),
            (decoy_key, named_scene_file_json("DecoyScene")),
            (
                manifest_key,
                export_manifest_json_bytes(scene_key.as_str(), "desktop"),
            ),
        ])
        .expect("guided test pack builds");
        // The scan alone resolves to the decoy (first in key
        // order) — proving the manifest guidance is what wins.
        let reader = PackReader::open(&bytes).expect("test pack opens");
        let scanned = load_scene_from_pak_scan(&reader).expect("scan finds a scene");
        assert_eq!(scanned.scene.name, "DecoyScene");

        let guided = load_scene_from_pak_manifest(&bytes).expect("manifest-guided load works");
        assert_eq!(guided.scene.name, "RealScene");
        assert_eq!(guided.source_path, PathBuf::from("<pak>"));
        // The legacy entry point is the same guided load (wrapper).
        let via_wrapper = load_scene_from_pak(&bytes).expect("wrapper load works");
        assert_eq!(via_wrapper.scene.name, "RealScene");

        let reader = PackReader::open(&bytes).expect("test pack reopens");
        let manifest = manifest_for_pack(&reader)
            .expect("manifest lookup works")
            .expect("desktop manifest present");
        assert_eq!(manifest.scene_key, scene_key.as_str());
        assert_eq!(manifest.target, "desktop");
    }

    #[test]
    fn pak_without_manifest_falls_back_to_scan() {
        use dabi_assets::{CookKey, PackReader, build_pack};
        let scene_key = CookKey::compute(b"scene-bytes", "test", "1", "", 1, "desktop");
        let bytes = build_pack(&[(scene_key, named_scene_file_json("ScannedScene"))])
            .expect("scan-only test pack builds");
        let reader = PackReader::open(&bytes).expect("test pack opens");
        assert_eq!(
            manifest_for_pack(&reader).expect("manifest lookup works"),
            None,
            "no manifest entry for either target"
        );
        let guided = load_scene_from_pak_manifest(&bytes).expect("scan fallback loads");
        assert_eq!(guided.scene.name, "ScannedScene");
        let via_wrapper = load_scene_from_pak(&bytes).expect("wrapper scan fallback loads");
        assert_eq!(via_wrapper.scene.name, "ScannedScene");
    }

    #[test]
    fn corrupt_manifest_is_strict_error_without_scan_fallback() {
        use dabi_assets::{CookKey, PackReader, build_pack};
        let scene_key = CookKey::compute(b"scene-bytes", "test", "1", "", 1, "desktop");
        let bytes = build_pack(&[
            (scene_key, named_scene_file_json("RealScene")),
            (export_manifest_key("desktop"), b"not json {".to_vec()),
        ])
        .expect("corrupt-manifest test pack builds");
        // The scene itself is scannable...
        let reader = PackReader::open(&bytes).expect("test pack opens");
        assert_eq!(
            load_scene_from_pak_scan(&reader)
                .expect("scan would find the scene")
                .scene
                .name,
            "RealScene"
        );
        assert!(
            manifest_for_pack(&reader).is_err(),
            "corrupt manifest must Err"
        );
        // ...but the manifest-guided load refuses to fall back.
        let error = load_scene_from_pak_manifest(&bytes)
            .expect_err("corrupt manifest must Err, no scan fallback");
        assert!(
            error.contains("export manifest"),
            "error must name the manifest: {error}"
        );
        let error =
            load_scene_from_pak(&bytes).expect_err("wrapper must also refuse corrupt manifest");
        assert!(error.contains("export manifest"), "error: {error}");
    }

    #[test]
    fn manifest_format_version_99_is_rejected() {
        use dabi_assets::{CookKey, build_pack};
        let scene_key = CookKey::compute(b"scene-bytes", "test", "1", "", 1, "desktop");
        let mut manifest: serde_json::Value =
            serde_json::from_slice(&export_manifest_json_bytes(scene_key.as_str(), "desktop"))
                .expect("valid manifest parses");
        manifest["format_version"] = serde_json::json!(99);
        let bytes = build_pack(&[
            (scene_key, named_scene_file_json("RealScene")),
            (
                export_manifest_key("desktop"),
                serde_json::to_vec(&manifest).expect("manifest serializes"),
            ),
        ])
        .expect("test pack builds");
        let error = load_scene_from_pak_manifest(&bytes).expect_err("version 99 must Err");
        assert!(error.contains("format_version"), "error: {error}");
        assert!(error.contains("99"), "error must name the version: {error}");
    }

    #[test]
    fn manifest_missing_scene_key_is_rejected() {
        use dabi_assets::{CookKey, build_pack};
        let scene_key = CookKey::compute(b"scene-bytes", "test", "1", "", 1, "desktop");
        let manifest = serde_json::json!({
            "project": "testproj",
            "target": "desktop",
            "textures": [],
            "audios": [],
            "format_version": 1,
        });
        let bytes = build_pack(&[
            (scene_key, named_scene_file_json("RealScene")),
            (
                export_manifest_key("desktop"),
                serde_json::to_vec(&manifest).expect("manifest serializes"),
            ),
        ])
        .expect("test pack builds");
        let error = load_scene_from_pak_manifest(&bytes).expect_err("missing scene_key must Err");
        assert!(error.contains("scene_key"), "error: {error}");
    }

    #[test]
    fn manifest_scene_key_without_pack_entry_is_rejected() {
        use dabi_assets::{CookKey, build_pack};
        let ghost_key = CookKey::compute(b"ghost-scene", "test", "1", "", 1, "desktop");
        let scene_key = CookKey::compute(b"scene-bytes", "test", "1", "", 1, "desktop");
        let bytes = build_pack(&[
            (scene_key, named_scene_file_json("RealScene")),
            (
                export_manifest_key("desktop"),
                export_manifest_json_bytes(ghost_key.as_str(), "desktop"),
            ),
        ])
        .expect("test pack builds");
        let error = load_scene_from_pak_manifest(&bytes).expect_err("dangling scene_key must Err");
        assert!(
            error.contains(ghost_key.as_str()),
            "error must contain the missing key {}: {error}",
            ghost_key.as_str()
        );
    }

    #[test]
    fn mobile_manifest_key_guides_load() {
        use dabi_assets::{CookKey, PackReader, build_pack};
        let scene_key = CookKey::compute(b"scene-bytes", "test", "1", "", 1, "mobile");
        let bytes = build_pack(&[
            (scene_key.clone(), named_scene_file_json("MobileScene")),
            (
                export_manifest_key("mobile"),
                export_manifest_json_bytes(scene_key.as_str(), "mobile"),
            ),
        ])
        .expect("mobile test pack builds");
        let reader = PackReader::open(&bytes).expect("test pack opens");
        let manifest = manifest_for_pack(&reader)
            .expect("manifest lookup works")
            .expect("mobile manifest present");
        assert_eq!(manifest.target, "mobile");
        let loaded = load_scene_from_pak_manifest(&bytes).expect("mobile-guided load works");
        assert_eq!(loaded.scene.name, "MobileScene");
    }

    #[test]
    fn parse_export_manifest_valid_full_json() {
        let valid = r#"{"project":"proj","target":"mobile","scene_key":"abc123","textures":[{"key":"aa","source_index":2,"bytes":34}],"audios":[{"key":"bb","source_index":1,"bytes":56}],"format_version":1}"#;
        let parsed = parse_export_manifest(valid.as_bytes()).expect("valid manifest parses");
        assert_eq!(parsed.project, "proj");
        assert_eq!(parsed.target, "mobile");
        assert_eq!(parsed.scene_key, "abc123");
        assert_eq!(parsed.format_version, 1);
        assert_eq!(parsed.textures.len(), 1);
        assert_eq!(parsed.textures[0].key, "aa");
        assert_eq!(parsed.textures[0].source_index, 2);
        assert_eq!(parsed.textures[0].bytes, 34);
        assert_eq!(parsed.audios.len(), 1);
        assert_eq!(parsed.audios[0].key, "bb");
        assert_eq!(parsed.audios[0].source_index, 1);
        assert_eq!(parsed.audios[0].bytes, 56);
    }

    #[test]
    fn parse_export_manifest_missing_fields_name_the_field() {
        let valid = r#"{"project":"proj","target":"mobile","scene_key":"abc123","textures":[],"audios":[],"format_version":1}"#;
        for field in [
            "project",
            "target",
            "scene_key",
            "format_version",
            "textures",
            "audios",
        ] {
            let mut value: serde_json::Value =
                serde_json::from_str(valid).expect("valid manifest parses");
            value
                .as_object_mut()
                .expect("manifest is an object")
                .remove(field);
            let bytes = serde_json::to_vec(&value).expect("manifest serializes");
            let error = parse_export_manifest(&bytes).expect_err("missing field must Err");
            assert!(
                error.contains(field),
                "missing {field} must Err naming it: {error}"
            );
        }
        let invalid = parse_export_manifest(b"not json").expect_err("invalid JSON must Err");
        assert!(invalid.contains("export manifest"), "error: {invalid}");
        let non_object = parse_export_manifest(b"[1,2]").expect_err("non-object must Err");
        assert!(non_object.contains("JSON object"), "error: {non_object}");
    }

    #[test]
    fn scene_url_from_search_extracts_scene_param() {
        assert_eq!(scene_url_from_search(""), None);
        assert_eq!(scene_url_from_search("?"), None);
        assert_eq!(scene_url_from_search("?other=1"), None);
        assert_eq!(
            scene_url_from_search("?scene=scene.dabipak").as_deref(),
            Some("scene.dabipak")
        );
        // Leading '?' is optional (bare query string also parses).
        assert_eq!(
            scene_url_from_search("scene=scene.dabipak").as_deref(),
            Some("scene.dabipak")
        );
        assert_eq!(
            scene_url_from_search("?x=1&scene=a.dabipak&y=2").as_deref(),
            Some("a.dabipak")
        );
        // Present-but-empty decodes to Some("") (the wasm entry
        // treats that as a load failure, not as "no param").
        assert_eq!(scene_url_from_search("?scene=").as_deref(), Some(""));
        assert_eq!(scene_url_from_search("?scene").as_deref(), Some(""));
        // Fragment is not part of the query.
        assert_eq!(
            scene_url_from_search("?scene=a.dabipak#frag&scene=b").as_deref(),
            Some("a.dabipak")
        );
    }

    #[test]
    fn scene_url_from_search_decodes_query_components() {
        assert_eq!(
            scene_url_from_search("?scene=a%20b.dabipak").as_deref(),
            Some("a b.dabipak")
        );
        // '+' is a space in query semantics; %2B is a literal plus.
        assert_eq!(scene_url_from_search("?scene=a+b").as_deref(), Some("a b"));
        assert_eq!(
            scene_url_from_search("?scene=a%2Bb").as_deref(),
            Some("a+b")
        );
        // Keys are decoded too (%73 = 's').
        assert_eq!(
            scene_url_from_search("?%73cene=x.dabipak").as_deref(),
            Some("x.dabipak")
        );
        // Multi-byte UTF-8 percent sequences decode exactly.
        assert_eq!(
            scene_url_from_search("?scene=caf%C3%A9").as_deref(),
            Some("café")
        );
        // Uppercase hex works the same as lowercase.
        assert_eq!(
            scene_url_from_search("?scene=a%2Fb").as_deref(),
            Some("a/b")
        );
    }

    #[test]
    fn scene_url_from_search_invalid_escapes_and_first_wins() {
        // Invalid/truncated % sequences stay literal.
        assert_eq!(
            scene_url_from_search("?scene=100%zz").as_deref(),
            Some("100%zz")
        );
        assert_eq!(
            scene_url_from_search("?scene=100%").as_deref(),
            Some("100%")
        );
        assert_eq!(
            scene_url_from_search("?scene=100%2").as_deref(),
            Some("100%2")
        );
        assert_eq!(
            scene_url_from_search("?scene=a%2Gb").as_deref(),
            Some("a%2Gb")
        );
        // First scene pair wins (URLSearchParams.get semantics).
        assert_eq!(
            scene_url_from_search("?scene=first&scene=second").as_deref(),
            Some("first")
        );
        // Case-sensitive key: Scene is not scene.
        assert_eq!(scene_url_from_search("?Scene=x.dabipak"), None);
    }

    #[test]
    fn headless_smoke_dabipak_reports_counts_or_no_adapter() {
        // Same Ok-or-NoAdapter pattern as the GLB smoke test: on a
        // host with a GPU this must render the pack's scene; only
        // a missing adapter/device may skip (a pack load failure
        // is a real failure and panics here).
        let temp = TempDir::new("dabipak_smoke");
        let pak_path = temp.path.join("assets.dabipak");
        std::fs::write(&pak_path, test_pack_bytes()).expect("write pack file");

        match run_headless_smoke(&pak_path) {
            Ok(summary) => {
                assert!(summary.starts_with("runtime-smoke:"), "summary: {summary}");
                assert!(summary.contains("meshes=1"), "summary: {summary}");
                assert!(
                    count_after(&summary, "viewport_nonclear=") > 0,
                    "pack scene must render non-clear pixels: {summary}"
                );
                assert_eq!(count_after(&summary, "bodies="), 0, "summary: {summary}");
            }
            Err(error) => {
                let lower = error.to_lowercase();
                if lower.contains("adapter")
                    || lower.contains("noadapter")
                    || lower.contains("device")
                {
                    eprintln!("skipping dabipak smoke GPU assertions: {error}");
                } else {
                    panic!(
                        "unexpected dabipak smoke failure (expected only no-adapter on GPU-less hosts): {error}"
                    );
                }
            }
        }
    }

    #[test]
    fn aspect_ratio_guards_zero() {
        assert!((aspect_ratio(800, 600) - 4.0 / 3.0).abs() < 1e-6);
        assert!((aspect_ratio(0, 600) - 1.0 / 600.0).abs() < 1e-9);
        assert!((aspect_ratio(800, 0) - 800.0).abs() < 1e-3);
    }

    #[test]
    fn auto_orbit_advances_yaw_and_rejects_bad_dt() {
        let mut orbit = OrbitState::default();
        // 2 s at 0.5 rad/s = +1.0 rad (via the 0.01 rad/px drag scale).
        auto_orbit_advance(&mut orbit, 2.0);
        assert_f32_near(
            orbit.yaw,
            DEFAULT_YAW + 1.0,
            1e-5,
            "yaw after 2s auto-orbit",
        );
        let yaw = orbit.yaw;
        auto_orbit_advance(&mut orbit, f32::NAN);
        auto_orbit_advance(&mut orbit, -1.0);
        assert_f32_near(orbit.yaw, yaw, 1e-6, "bad dt leaves yaw");
    }

    #[test]
    fn playback_default_starts_playing_at_zero() {
        let state = PlaybackState::default();
        assert!(state.playing);
        assert_f32_near(state.time, 0.0, 1e-6, "default time");
        assert_eq!(state.clip_index, 0);
    }

    #[test]
    fn playback_advance_wraps_pauses_and_rejects_bad_dt() {
        let scene = scene_with_clip(2.0);
        let mut state = PlaybackState {
            playing: false,
            time: 1.9,
            clip_index: 0,
        };

        // Paused: no-op.
        state.advance(&scene, 0.5);
        assert_f32_near(state.time, 1.9, 1e-6, "paused time");

        // Playing: 1.9 + 0.5 wraps modulo 2.0 to ~0.4.
        state.playing = true;
        state.advance(&scene, 0.5);
        assert_f32_near(state.time, 0.4, 1e-6, "wrapped time");

        // Large dt wraps repeatedly.
        state.advance(&scene, 5.0);
        assert_f32_near(state.time, 1.4, 1e-5, "multi-wrap time");

        // Negative/NaN/infinite dt: no-op.
        state.advance(&scene, -1.0);
        state.advance(&scene, f32::NAN);
        state.advance(&scene, f32::INFINITY);
        assert_f32_near(state.time, 1.4, 1e-5, "bad dt leaves time");

        // Zero-duration clip pins time to 0 while playing.
        let zero_scene = CanonicalScene {
            animations: vec![AnimClip::default()],
            ..CanonicalScene::default()
        };
        state.time = 3.0;
        state.advance(&zero_scene, 0.5);
        assert_f32_near(state.time, 0.0, 1e-6, "zero-duration pin");

        // No clips: no-op (time untouched).
        let empty = CanonicalScene::default();
        state.time = 3.0;
        state.advance(&empty, 0.5);
        assert_f32_near(state.time, 3.0, 1e-6, "no-clip time untouched");
    }

    #[test]
    fn playback_active_clip_clamps_index() {
        let mut scene = scene_with_clip(1.0);
        scene.animations.push(AnimClip {
            name: "second".to_owned(),
            ..AnimClip::default()
        });
        let mut state = PlaybackState::default();
        assert_eq!(state.active_clip(&scene).expect("clip 0").name, "test");
        state.clip_index = 99;
        assert_eq!(
            state.active_clip(&scene).expect("clamped clip").name,
            "second"
        );
        // Advance uses the clamped clip: the second clip has zero
        // duration, so time pins to 0.
        state.time = 5.0;
        state.advance(&scene, 0.25);
        assert_f32_near(state.time, 0.0, 1e-6, "clamped advance pin");

        let empty = CanonicalScene::default();
        assert!(state.active_clip(&empty).is_none());
    }

    #[test]
    fn orbit_defaults_and_drag_wrap_and_clamp() {
        let orbit = OrbitState::default();
        assert_f32_near(orbit.yaw, 0.7, 1e-6, "default yaw");
        assert_f32_near(orbit.pitch, 0.5, 1e-6, "default pitch");

        // Free fn and method agree.
        let mut via_free = OrbitState::default();
        let mut via_method = OrbitState::default();
        apply_drag(&mut via_free, 10.0, 10.0);
        via_method.apply_drag(10.0, 10.0);
        assert_f32_near(via_free.yaw, 0.8, 1e-6, "free drag yaw");
        assert_f32_near(via_free.pitch, 0.6, 1e-6, "free drag pitch");
        assert_f32_near(via_method.yaw, via_free.yaw, 1e-6, "method yaw matches");
        assert_f32_near(
            via_method.pitch,
            via_free.pitch,
            1e-6,
            "method pitch matches",
        );

        // Pitch clamps at both bounds.
        let mut clamped = OrbitState::default();
        clamped.apply_drag(0.0, 10_000.0);
        assert_f32_near(clamped.pitch, 1.4, 1e-6, "pitch upper clamp");
        clamped.apply_drag(0.0, -10_000.0);
        assert_f32_near(clamped.pitch, -1.4, 1e-6, "pitch lower clamp");

        // Yaw wraps into [-pi, pi): 3.0 + 50 * 0.01 = 3.5 rad,
        // equivalent to 3.5 - 2pi.
        let mut wrapped = OrbitState {
            yaw: 3.0,
            pitch: 0.0,
        };
        wrapped.apply_drag(50.0, 0.0);
        assert!(
            wrapped.yaw >= -core::f32::consts::PI && wrapped.yaw < core::f32::consts::PI,
            "wrapped yaw {} must be in [-pi, pi)",
            wrapped.yaw
        );
        assert_f32_near(
            wrapped.yaw,
            3.5 - core::f32::consts::TAU,
            1e-5,
            "wrapped yaw value",
        );
    }

    #[test]
    fn default_runtime_map_binds_runtime_actions() {
        assert_eq!(
            InputState::new(default_runtime_map()).active_context_name(),
            Some("runtime")
        );
        for (key, action) in [
            (KeyCode::ArrowLeft, "orbit_left"),
            (KeyCode::A, "orbit_left"),
            (KeyCode::ArrowRight, "orbit_right"),
            (KeyCode::D, "orbit_right"),
            (KeyCode::ArrowUp, "orbit_up"),
            (KeyCode::W, "orbit_up"),
            (KeyCode::ArrowDown, "orbit_down"),
            (KeyCode::S, "orbit_down"),
        ] {
            let mut input = InputState::new(default_runtime_map());
            input.feed(InputEvent::KeyPressed(key));
            assert!(input.is_down(action), "{action} via {key:?}");
        }
        let mut input = InputState::new(default_runtime_map());
        input.feed(InputEvent::KeyPressed(KeyCode::Space));
        assert!(input.is_down("toggle_play"));
        assert!(input.just_pressed("toggle_play"));
        let mut input = InputState::new(default_runtime_map());
        input.feed(InputEvent::KeyPressed(KeyCode::R));
        assert!(input.just_pressed("reset_view"));
    }

    #[test]
    fn apply_runtime_input_toggles_orbits_and_resets() {
        let mut playback = PlaybackState::default();
        let mut orbit = OrbitState::default();
        let mut input = InputState::new(default_runtime_map());
        // One simulated presented frame (consume, then close).
        let frame =
            |playback: &mut PlaybackState, orbit: &mut OrbitState, input: &mut InputState| {
                apply_runtime_input(playback, orbit, input);
                input.begin_frame();
            };

        // Space toggles once per press (begin_frame consumes the edge).
        input.feed(InputEvent::KeyPressed(KeyCode::Space));
        frame(&mut playback, &mut orbit, &mut input);
        assert!(!playback.playing, "Space must pause");
        frame(&mut playback, &mut orbit, &mut input); // held, edge gone
        assert!(!playback.playing, "held Space must not re-toggle");
        input.feed(InputEvent::KeyReleased(KeyCode::Space));
        input.feed(InputEvent::KeyPressed(KeyCode::Space));
        frame(&mut playback, &mut orbit, &mut input);
        assert!(playback.playing, "second Space press must resume");
        input.feed(InputEvent::KeyReleased(KeyCode::Space));

        // Held orbit keys step 0.03 rad per frame.
        input.feed(InputEvent::KeyPressed(KeyCode::ArrowLeft));
        frame(&mut playback, &mut orbit, &mut input);
        assert_f32_near(orbit.yaw, 0.67, 1e-6, "yaw after one left frame");
        frame(&mut playback, &mut orbit, &mut input); // still held
        assert_f32_near(orbit.yaw, 0.64, 1e-6, "yaw after two left frames");
        input.feed(InputEvent::KeyReleased(KeyCode::ArrowLeft));
        input.feed(InputEvent::KeyPressed(KeyCode::W));
        frame(&mut playback, &mut orbit, &mut input);
        assert_f32_near(orbit.pitch, 0.53, 1e-6, "pitch after W frame");
        input.feed(InputEvent::KeyReleased(KeyCode::W));

        // Reset via R just-pressed edge wins over the current orbit.
        orbit.yaw = 1.2;
        orbit.pitch = -0.3;
        input.feed(InputEvent::KeyPressed(KeyCode::R));
        frame(&mut playback, &mut orbit, &mut input);
        assert_f32_near(orbit.yaw, DEFAULT_YAW, 1e-6, "yaw after reset");
        assert_f32_near(orbit.pitch, DEFAULT_PITCH, 1e-6, "pitch after reset");
        orbit.yaw = 1.0;
        frame(&mut playback, &mut orbit, &mut input); // R held, edge consumed
        assert_f32_near(orbit.yaw, 1.0, 1e-6, "held R must not re-reset");
    }

    fn project_ndc(mvp: Mat4, point: [f32; 3]) -> Vec3 {
        let clip = mvp * Vec4::new(point[0], point[1], point[2], 1.0);
        clip.truncate() / clip.w
    }

    #[test]
    fn runtime_mvp_box_static_centre_in_frame_and_no_skin() {
        let loaded = load_scene_any(&box_glb_path()).expect("real Box.glb must load");
        let playback = PlaybackState::default();
        let orbit = OrbitState::default();
        let (mvp, skin) = runtime_mvp(&loaded.scene, &loaded, &playback, &orbit, 1.0);
        assert!(skin.is_none(), "Box has no skinning data");
        // The Box mesh centre (world origin) must project near the
        // centre of the frame (editor-style static fit).
        let ndc = project_ndc(mvp, [0.0, 0.0, 0.0]);
        assert!(
            ndc.x.abs() <= 1.05 && ndc.y.abs() <= 1.05,
            "centre NDC must be in frame, got {ndc}"
        );
        let corner = project_ndc(mvp, [0.5, 0.5, 0.5]);
        assert!(
            corner.x.abs() < 1.6 && corner.y.abs() < 1.6,
            "corner NDC {corner}"
        );
        // With no clips, runtime_mvp is exactly the clip-less pose.
        let (static_mvp, static_skin) =
            runtime_mvp_with_pose(&loaded.scene, &loaded, None, 0.0, orbit, 1.0);
        assert_eq!(mvp.to_cols_array(), static_mvp.to_cols_array());
        assert!(static_skin.is_none());
    }

    #[test]
    fn runtime_mvp_box_animated_posed_differs_from_start() {
        let loaded =
            load_scene_any(&box_animated_glb_path()).expect("real BoxAnimated.glb must load");
        let orbit = OrbitState::default();
        let start = PlaybackState {
            playing: true,
            time: 0.0,
            clip_index: 0,
        };
        let (mvp_start, skin_start) = runtime_mvp(&loaded.scene, &loaded, &start, &orbit, 1.0);
        assert!(skin_start.is_none(), "BoxAnimated has no skinning data");
        let mid = PlaybackState {
            time: 1.875,
            ..start
        };
        let (mvp_mid, skin_mid) = runtime_mvp(&loaded.scene, &loaded, &mid, &orbit, 1.0);
        assert!(skin_mid.is_none(), "BoxAnimated has no skinning data");
        assert_ne!(
            mvp_mid.to_cols_array(),
            mvp_start.to_cols_array(),
            "posed t=1.875 MVP must differ from t=0"
        );
    }

    #[test]
    fn runtime_mvp_fox_walk_skin_and_rest_identity() {
        let loaded = load_scene_any(&fox_glb_path()).expect("real Fox.glb must load");
        let orbit = OrbitState::default();
        let walk_index = loaded
            .scene
            .animations
            .iter()
            .position(|clip| clip.name == "Walk")
            .expect("Fox Walk clip by name");
        let walk = PlaybackState {
            playing: false,
            time: 0.35,
            clip_index: walk_index,
        };
        let (_walk_mvp, walk_skin) = runtime_mvp(&loaded.scene, &loaded, &walk, &orbit, 1.0);
        let walk_skin = walk_skin.expect("Fox Walk must produce skin matrices");
        assert_eq!(walk_skin.len(), 24, "Fox has 24 joints");

        // Rest pose: the same scene with clips removed takes the
        // clip-less path, whose skin matrices must cancel to
        // identity at the bind pose (max element deviation < 1e-3,
        // the editor's Fox tolerance).
        let mut rest_loaded = loaded.clone();
        rest_loaded.scene.animations.clear();
        let rest = PlaybackState {
            playing: false,
            time: 0.0,
            clip_index: 0,
        };
        let (_rest_mvp, rest_skin) =
            runtime_mvp(&rest_loaded.scene, &rest_loaded, &rest, &orbit, 1.0);
        let rest_skin = rest_skin.expect("Fox rest pose must produce skin matrices");
        assert_eq!(rest_skin.len(), 24);
        let mut max_dev = 0.0_f32;
        for matrix in &rest_skin {
            for (actual, expected) in matrix
                .to_cols_array()
                .iter()
                .zip(Mat4::IDENTITY.to_cols_array())
            {
                max_dev = max_dev.max((actual - expected).abs());
            }
        }
        assert!(
            max_dev < 1e-3,
            "rest-pose skin matrices must cancel to identity, max dev {max_dev}"
        );
        // The Walk pose must actually move joints vs rest.
        assert_ne!(
            walk_skin, rest_skin,
            "Walk t=0.35 pose must differ from rest"
        );
    }

    #[test]
    fn runtime_mesh_draws_box_animated_has_both_meshes() {
        let loaded =
            load_scene_any(&box_animated_glb_path()).expect("real BoxAnimated.glb must load");
        let playback = PlaybackState {
            playing: false,
            time: 0.0,
            clip_index: 0,
        };
        let draws = runtime_mesh_draws(
            &loaded.scene,
            &loaded,
            &playback,
            &OrbitState::default(),
            1.0,
            None,
        );
        assert_eq!(draws.len(), 2, "inner_box and outer_box must both draw");
        let names: Vec<&str> = draws
            .iter()
            .map(|draw| loaded.scene.meshes[draw.mesh_index].name.as_str())
            .collect();
        assert_eq!(names, ["inner_box", "outer_box"]);
        assert!(draws.iter().all(|draw| draw.skin.is_none()));
    }

    #[test]
    fn runtime_mesh_draws_fox_skin_from_node() {
        let loaded = load_scene_any(&fox_glb_path()).expect("real Fox.glb must load");
        let node = loaded
            .scene
            .nodes
            .iter()
            .find(|node| node.mesh == Some(0))
            .expect("Fox mesh node");
        assert_eq!(node.skin, Some(0));
        let playback = PlaybackState {
            playing: false,
            time: 0.0,
            clip_index: 0,
        };
        let draws = runtime_mesh_draws(
            &loaded.scene,
            &loaded,
            &playback,
            &OrbitState::default(),
            1.0,
            None,
        );
        assert_eq!(draws.len(), 1);
        let skin = draws[0].skin.as_ref().expect("Fox draw must be skinned");
        assert_eq!(skin.len(), loaded.scene.skins[0].joints.len());
    }

    #[test]
    fn runtime_mesh_draws_box_matches_old_single_formula() {
        let loaded = load_scene_any(&box_glb_path()).expect("real Box.glb must load");
        let orbit = OrbitState::default();
        let playback = PlaybackState {
            playing: false,
            time: 0.0,
            clip_index: 0,
        };
        let draws = runtime_mesh_draws(&loaded.scene, &loaded, &playback, &orbit, 1.0, None);
        assert_eq!(draws.len(), 1);
        // Pre-multi-mesh runtime_mvp_with_pose formula, by hand:
        let locals: Vec<Mat4> = loaded.scene.nodes.iter().map(node_local_matrix).collect();
        let node = loaded
            .scene
            .nodes
            .iter()
            .position(|node| node.mesh == Some(loaded.mesh_index))
            .expect("Box mesh node");
        let world = world_from_locals(&loaded.scene, &locals, node);
        let mesh = loaded.mesh().expect("Box mesh");
        let (world_min, world_max) = world_bounds(mesh, world);
        let expected = orbit_mvp_bounds(world_min, world_max, orbit.yaw, orbit.pitch, 1.0) * world;
        assert_eq!(draws[0].mvp, expected);
        // The compatibility wrapper returns the same primary entry.
        let (compat_mvp, compat_skin) = runtime_mvp(&loaded.scene, &loaded, &playback, &orbit, 1.0);
        assert_eq!(compat_mvp, expected);
        assert_eq!(compat_skin, None);
    }

    fn count_after(summary: &str, field: &str) -> usize {
        let start = summary
            .find(field)
            .unwrap_or_else(|| panic!("summary missing {field}: {summary}"))
            + field.len();
        let rest = &summary[start..];
        let digits: String = rest
            .chars()
            .take_while(|c: &char| c.is_ascii_digit())
            .collect();
        digits
            .parse()
            .unwrap_or_else(|_| panic!("summary field {field} not a count: {summary}"))
    }

    #[test]
    fn use_pbr_box_true_fox_false() {
        // Real fixtures: Box is unskinned (whole frame PBR), Fox's
        // mesh carries skinning data (whole frame stays lambert).
        let orbit = OrbitState::default();
        let loaded = load_scene_any(&box_glb_path()).expect("Box must load");
        let draws =
            runtime_mesh_draws_with_pose(&loaded.scene, &loaded, None, 0.0, orbit, 1.0, None);
        assert_eq!(draws.len(), 1, "Box has exactly one drawn mesh node");
        assert!(use_pbr(&loaded.scene, &draws), "Box draws must select PBR");

        let loaded = load_scene_any(&fox_glb_path()).expect("Fox must load");
        assert!(loaded.scene.meshes[0].has_skinning());
        let draws =
            runtime_mesh_draws_with_pose(&loaded.scene, &loaded, None, 0.0, orbit, 1.0, None);
        assert!(
            !use_pbr(&loaded.scene, &draws),
            "Fox (skinned) draws must stay lambert"
        );

        // Empty batch: vacuously PBR (nothing skinned to defer).
        assert!(use_pbr(&loaded.scene, &[]));
    }

    #[test]
    fn live_material_params_and_camera_position_helpers() {
        let scene = CanonicalScene {
            meshes: vec![MeshData {
                material: Some(0),
                ..MeshData::default()
            }],
            materials: vec![MaterialData {
                base_color_factor: [0.2, 0.4, 0.6, 1.0],
                metallic_factor: 0.3,
                roughness_factor: 0.8,
                base_color_texture: Some(0),
                ..MaterialData::default()
            }],
            textures: vec![TextureData {
                name: "base".to_owned(),
                source: TextureSource::Embedded {
                    bytes: vec![1, 2, 3],
                    mime: None,
                },
                width: None,
                height: None,
                color_space: dabi_asset_types::ColorSpace::default(),
            }],
            ..CanonicalScene::default()
        };
        let loaded = LoadedRuntimeScene {
            scene,
            mesh_index: 0,
            base_color: [0.9, 0.9, 0.9, 1.0],
            source_path: PathBuf::from("synthetic"),
        };
        let params = live_material_params(&loaded.scene, &loaded, 0);
        assert_eq!(params.base_color_factor, [0.2, 0.4, 0.6, 1.0]);
        assert_eq!(params.metallic_factor, 0.3);
        assert_eq!(params.roughness_factor, 0.8);
        assert_eq!(params.texture_index, Some(0));

        // Out-of-bounds texture index resolves to None; factors live.
        let mut scene = loaded.scene.clone();
        scene.materials[0].base_color_texture = Some(9);
        let loaded_oob = LoadedRuntimeScene {
            scene,
            ..loaded.clone()
        };
        let params = live_material_params(&loaded_oob.scene, &loaded_oob, 0);
        assert_eq!(params.metallic_factor, 0.3);
        assert_eq!(params.texture_index, None);

        // No material: cached-colour fallback + canonical factors.
        let mut scene = loaded.scene.clone();
        scene.meshes[0].material = None;
        let loaded_none = LoadedRuntimeScene {
            scene,
            ..loaded.clone()
        };
        let params = live_material_params(&loaded_none.scene, &loaded_none, 0);
        assert_eq!(params.base_color_factor, [0.9, 0.9, 0.9, 1.0]);
        assert_eq!(params.metallic_factor, 0.0);
        assert_eq!(params.roughness_factor, 1.0);
        assert_eq!(params.texture_index, None);

        // Camera helper: identity angles and a yaw quarter-turn.
        assert_eq!(
            orbit_camera_position([1.0, 2.0, 3.0], 0.0, 0.0),
            [1.0, 2.0, 5.4]
        );
        let pos = orbit_camera_position([1.0, 2.0, 3.0], core::f32::consts::FRAC_PI_2, 0.0);
        assert!((pos[0] - 3.4).abs() < 1e-5, "yaw90: {pos:?}");
        assert!((pos[1] - 2.0).abs() < 1e-5, "yaw90: {pos:?}");
        assert!((pos[2] - 3.0).abs() < 1e-5, "yaw90: {pos:?}");
    }

    #[test]
    fn decode_rgba8_local_helper_roundtrips_png() {
        use std::io::Cursor;
        let buffer = image::ImageBuffer::from_fn(2, 1, |x, _y| {
            image::Rgba([u8::try_from(x * 50).expect("test fits u8"), 10, 20, 255])
        });
        let mut bytes = Vec::new();
        image::DynamicImage::ImageRgba8(buffer)
            .write_to(&mut Cursor::new(&mut bytes), image::ImageFormat::Png)
            .expect("synthetic PNG must encode");
        let (width, height, rgba) =
            decode_rgba8(&bytes).expect("tiny PNG must decode via the local helper");
        assert_eq!((width, height), (2, 1));
        assert_eq!(rgba, vec![0, 10, 20, 255, 50, 10, 20, 255]);
        assert!(decode_rgba8(&[]).is_err());
        assert!(decode_rgba8(b"not an image").is_err());
    }

    #[test]
    fn texture_for_index_runtime_decodes_once_and_caches_failures() {
        use std::cell::Cell;
        use std::rc::Rc;
        let gpu = match pollster::block_on(dabi_platform::request_headless_device()) {
            Ok(gpu) => gpu,
            Err(error) => {
                eprintln!("skipping runtime texture cache test (no GPU): {error}");
                return;
            }
        };
        let scene = CanonicalScene {
            textures: vec![
                TextureData {
                    name: "good".to_owned(),
                    source: TextureSource::Embedded {
                        bytes: vec![137, 80, 78, 71],
                        mime: Some("image/png".to_owned()),
                    },
                    width: None,
                    height: None,
                    color_space: dabi_asset_types::ColorSpace::SRgb,
                },
                TextureData {
                    name: "bad".to_owned(),
                    source: TextureSource::Embedded {
                        bytes: vec![0],
                        mime: None,
                    },
                    width: None,
                    height: None,
                    color_space: dabi_asset_types::ColorSpace::SRgb,
                },
            ],
            ..CanonicalScene::default()
        };
        let mut cache = MaterialTextureCache::new();
        let calls = Rc::new(Cell::new(0_usize));
        let dims = {
            let counter = Rc::clone(&calls);
            texture_for_index(
                &mut cache,
                &scene,
                0,
                gpu.device(),
                gpu.queue(),
                move |_bytes| {
                    counter.set(counter.get() + 1);
                    Ok((1, 1, vec![255, 0, 0, 255]))
                },
            )
            .map(|texture| (texture.width, texture.height))
        };
        assert_eq!(dims, Some((1, 1)));
        assert_eq!(calls.get(), 1);
        let counter = Rc::clone(&calls);
        let dims = texture_for_index(
            &mut cache,
            &scene,
            0,
            gpu.device(),
            gpu.queue(),
            move |_bytes| {
                counter.set(counter.get() + 1);
                Ok((1, 1, vec![0, 255, 0, 255]))
            },
        )
        .map(|texture| (texture.width, texture.height));
        assert_eq!(dims, Some((1, 1)));
        assert_eq!(calls.get(), 1, "cache hit must not decode again");

        let missing =
            texture_for_index(&mut cache, &scene, 1, gpu.device(), gpu.queue(), |_bytes| {
                Err("boom".to_owned())
            });
        assert!(missing.is_none());
        match cache.get(&1) {
            Some(Err(error)) => assert_eq!(error, "boom"),
            other => panic!("failed decode must be cached as Err, got {other:?}"),
        }
    }

    #[test]
    fn headless_smoke_reports_counts_or_no_adapter() {
        // Ok-or-NoAdapter pattern (same as the editor smoke test):
        // on a host with a GPU this must be Ok with a real summary;
        // only a missing adapter/device may produce Err (a
        // model-load failure is a real failure and panics here).
        match run_headless_smoke(&box_glb_path()) {
            Ok(summary) => {
                assert!(summary.starts_with("runtime-smoke:"), "summary: {summary}");
                assert!(summary.contains("meshes=1"), "summary: {summary}");
                assert!(summary.contains("anim_clips="), "summary: {summary}");
                assert!(summary.contains("skins="), "summary: {summary}");
                assert!(summary.contains("adapter="), "summary: {summary}");
                assert!(
                    count_after(&summary, "viewport_nonclear=") > 0,
                    "Box must render non-clear pixels: {summary}"
                );
                assert_eq!(
                    count_after(&summary, "skin_nonclear="),
                    0,
                    "summary: {summary}"
                );
                // Box carries no audio: the always-printed offline
                // audio proof fields are exactly 0/0.
                assert_eq!(
                    count_after(&summary, "audio_frames="),
                    0,
                    "summary: {summary}"
                );
                assert_eq!(
                    count_after(&summary, "audio_nonzero="),
                    0,
                    "summary: {summary}"
                );
                // Box carries no authored bodies: always-printed
                // bodies count is exactly 0.
                assert_eq!(count_after(&summary, "bodies="), 0, "summary: {summary}");
            }
            Err(error) => {
                let lower = error.to_lowercase();
                if lower.contains("adapter")
                    || lower.contains("noadapter")
                    || lower.contains("device")
                {
                    eprintln!("skipping runtime smoke GPU assertions: {error}");
                } else {
                    panic!(
                        "unexpected smoke failure (expected only no-adapter on GPU-less hosts): {error}"
                    );
                }
            }
        }
    }

    #[test]
    fn headless_smoke_missing_model_is_load_err() {
        let missing = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/glb/__missing_for_test__.glb");
        let error = run_headless_smoke(&missing).expect_err("missing model must be Err");
        assert!(error.contains("load model:"), "error: {error}");
    }

    /// Hand-rolled RIFF/WAVE mono-s16 encoder for the audio tests
    /// (documented v1 duplication — the same tiny pattern exists in
    /// the `dabi_import`/`dabi_audio` tests; a shared fixture crate
    /// is future work. The decode under test is the real symphonia
    /// path either way).
    fn test_wav_mono_s16(sample_rate: u32, samples: &[i16]) -> Vec<u8> {
        let data_len = u32::try_from(samples.len() * 2).expect("test wav fits u32");
        let mut bytes = Vec::with_capacity(44 + samples.len() * 2);
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36 + data_len).to_le_bytes());
        bytes.extend_from_slice(b"WAVE");
        bytes.extend_from_slice(b"fmt ");
        bytes.extend_from_slice(&16_u32.to_le_bytes());
        bytes.extend_from_slice(&1_u16.to_le_bytes()); // PCM format tag
        bytes.extend_from_slice(&1_u16.to_le_bytes()); // mono
        bytes.extend_from_slice(&sample_rate.to_le_bytes());
        bytes.extend_from_slice(&sample_rate.wrapping_mul(2).to_le_bytes());
        bytes.extend_from_slice(&2_u16.to_le_bytes()); // block align
        bytes.extend_from_slice(&16_u16.to_le_bytes()); // bits per sample
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data_len.to_le_bytes());
        for sample in samples {
            bytes.extend_from_slice(&sample.to_le_bytes());
        }
        bytes
    }

    fn scene_with_audio(source: dabi_asset_types::AudioSource) -> CanonicalScene {
        CanonicalScene {
            audios: vec![dabi_asset_types::AudioData {
                name: "tone".to_owned(),
                source,
                sample_rate: None,
                channels: None,
                duration_secs: None,
            }],
            ..CanonicalScene::default()
        }
    }

    #[test]
    fn prepare_audio_no_audios_is_none() {
        let scene = CanonicalScene::default();
        assert!(
            prepare_audio(&scene, Path::new("scene.dabiscene"))
                .expect("no-audio scene prepares")
                .is_none()
        );
    }

    #[test]
    fn embedded_audio_prepares_and_renders_exact_nonzero_frames() {
        // 0.5 s of constant 0.5 (s16 16384) mono at 8000 Hz.
        let scene = scene_with_audio(dabi_asset_types::AudioSource::Embedded {
            bytes: test_wav_mono_s16(8000, &[16384; 4000]),
            mime: Some("audio/wav".to_owned()),
        });
        let mut audio = prepare_audio(&scene, Path::new("scene.dabiscene"))
            .expect("embedded wav prepares")
            .expect("audio present");
        assert_eq!(audio.source_rate, 8000);
        assert_eq!(audio.source_channels, 1);
        assert_eq!(audio.decoded_frames, 4000);
        assert_eq!(audio.pushed_frames, 0);

        let mut out = vec![0.0_f32; 4000];
        assert_eq!(render_audio_chunk(&mut audio, &mut out), 4000);
        assert!(
            out.iter().all(|s| s.to_bits() == 0.5_f32.to_bits()),
            "constant clip must render exact 0.5 samples"
        );
        assert_eq!(audio.pushed_frames, 4000);
        // Next chunk: the clip finished exactly at the boundary, so
        // the loop re-voices it — first sample is 0.5 again.
        let mut out2 = vec![0.0_f32; 2];
        assert_eq!(render_audio_chunk(&mut audio, &mut out2), 2);
        assert_eq!(out2[0].to_bits(), 0.5_f32.to_bits());
        assert_eq!(audio.pushed_frames, 4002);
    }

    #[test]
    fn audio_loop_restarts_at_chunk_boundary() {
        // Distinct exact binary fractions so order is observable:
        // s16 [16384, 8192, -8192, -16384] -> f32 [0.5, 0.25, -0.25, -0.5].
        let scene = scene_with_audio(dabi_asset_types::AudioSource::Embedded {
            bytes: test_wav_mono_s16(8000, &[16384, 8192, -8192, -16384]),
            mime: Some("audio/wav".to_owned()),
        });
        let mut audio = prepare_audio(&scene, Path::new("scene.dabiscene"))
            .expect("embedded wav prepares")
            .expect("audio present");
        let bits = |v: &[f32]| v.iter().map(|s| s.to_bits()).collect::<Vec<u32>>();

        let mut first = [0.0_f32; 2];
        assert_eq!(render_audio_chunk(&mut audio, &mut first), 2);
        assert_eq!(bits(&first), bits(&[0.5, 0.25]));
        let mut second = [0.0_f32; 2];
        assert_eq!(render_audio_chunk(&mut audio, &mut second), 2);
        assert_eq!(bits(&second), bits(&[-0.25, -0.5]));
        // Voice finished at the boundary: next chunk re-voices the
        // retained loop clip from its first frame.
        let mut third = [0.0_f32; 2];
        assert_eq!(render_audio_chunk(&mut audio, &mut third), 2);
        assert_eq!(bits(&third), bits(&[0.5, 0.25]));
        assert_eq!(audio.pushed_frames, 6);
    }

    #[test]
    fn spatial_pan_gain_table() {
        let listener = [0.0, 0.0, 0.0];
        let right = [1.0, 0.0, 0.0];
        // Dead ahead (-Z view): pan 0, dist 10 -> 1 / (1 + 0.15*10) = 0.4.
        let (pan, gain) = spatial_pan_gain(listener, right, [0.0, 0.0, -10.0]);
        assert_eq!(pan, 0.0);
        assert_f32_near(gain, 0.4, 1e-6, "ahead gain");
        // Hard right / hard left at the same distance.
        let (pan, gain) = spatial_pan_gain(listener, right, [10.0, 0.0, 0.0]);
        assert_eq!(pan, 1.0);
        assert_f32_near(gain, 0.4, 1e-6, "right gain");
        let (pan, gain) = spatial_pan_gain(listener, right, [-10.0, 0.0, 0.0]);
        assert_eq!(pan, -1.0);
        assert_f32_near(gain, 0.4, 1e-6, "left gain");
        // Behind the listener: still pan 0 (right is perpendicular
        // to the view axis), distance gain only.
        let (pan, gain) = spatial_pan_gain(listener, right, [0.0, 0.0, 10.0]);
        assert_eq!(pan, 0.0);
        assert_f32_near(gain, 0.4, 1e-6, "behind gain");
        // Diagonal ahead-right: dist sqrt(200), pan 1/sqrt(2).
        let (pan, gain) = spatial_pan_gain(listener, right, [10.0, 0.0, -10.0]);
        assert_f32_near(pan, std::f32::consts::FRAC_1_SQRT_2, 1e-6, "diag pan");
        assert_f32_near(gain, 0.320_377, 1e-5, "diag gain");
        // Coincident and near-coincident source: centre, full gain.
        assert_eq!(spatial_pan_gain(listener, right, listener), (0.0, 1.0));
        assert_eq!(
            spatial_pan_gain(listener, right, [1e-7, 0.0, 0.0]),
            (0.0, 1.0)
        );
        // Any non-finite input -> the documented (0, 0) silence guard.
        assert_eq!(
            spatial_pan_gain(listener, right, [f32::NAN, 0.0, 0.0]),
            (0.0, 0.0)
        );
        assert_eq!(
            spatial_pan_gain([f32::INFINITY, 0.0, 0.0], right, [0.0, 0.0, -1.0]),
            (0.0, 0.0)
        );
        assert_eq!(
            spatial_pan_gain(listener, [0.0, f32::NAN, 0.0], [1.0, 0.0, 0.0]),
            (0.0, 0.0)
        );
        // A zero right vector is finite: pan 0 at the distance gain.
        let (pan, gain) = spatial_pan_gain(listener, [0.0; 3], [10.0, 0.0, 0.0]);
        assert_eq!(pan, 0.0);
        assert_f32_near(gain, 0.4, 1e-6, "zero-right gain");
    }

    #[test]
    fn orbit_camera_position_and_right() {
        // Identity angles: pos = centre + (0, 0, 2.4), right = +X.
        let (pos, right) = orbit_camera([1.0, 2.0, 3.0], 0.0, 0.0);
        assert_eq!(pos, [1.0, 2.0, 5.4]);
        assert_eq!(right, [1.0, 0.0, 0.0]);
        assert_eq!(orbit_camera_position([1.0, 2.0, 3.0], 0.0, 0.0), pos);
        // Yaw quarter-turn: camera swings to +X of the centre and
        // the right vector points along -Z.
        let (pos, right) = orbit_camera([1.0, 2.0, 3.0], core::f32::consts::FRAC_PI_2, 0.0);
        assert_f32_near(pos[0], 3.4, 1e-5, "yaw90 pos x");
        assert_f32_near(pos[1], 2.0, 1e-5, "yaw90 pos y");
        assert_f32_near(pos[2], 3.0, 1e-5, "yaw90 pos z");
        assert_f32_near(right[0], 0.0, 1e-5, "yaw90 right x");
        assert_f32_near(right[1], 0.0, 1e-5, "yaw90 right y");
        assert_f32_near(right[2], -1.0, 1e-5, "yaw90 right z");
        // Pitch quarter-turn (yaw 0): camera below the centre,
        // right vector unchanged.
        let (pos, right) = orbit_camera([0.0, 0.0, 0.0], 0.0, core::f32::consts::FRAC_PI_2);
        assert_f32_near(pos[0], 0.0, 1e-5, "pitch90 pos x");
        assert_f32_near(pos[1], -2.4, 1e-5, "pitch90 pos y");
        assert_f32_near(pos[2], 0.0, 1e-5, "pitch90 pos z");
        assert_f32_near(right[0], 1.0, 1e-5, "pitch90 right x");
        assert_f32_near(right[1], 0.0, 1e-5, "pitch90 right y");
        assert_f32_near(right[2], 0.0, 1e-5, "pitch90 right z");
    }

    #[test]
    fn update_spatial_scales_prepared_chunk_by_distance_gain() {
        // 0.5 s of constant 0.5 (s16 16384) mono at 8000 Hz.
        let scene = scene_with_audio(dabi_asset_types::AudioSource::Embedded {
            bytes: test_wav_mono_s16(8000, &[16384; 4000]),
            mime: Some("audio/wav".to_owned()),
        });
        let prepare = || {
            prepare_audio(&scene, Path::new("scene.dabiscene"))
                .expect("embedded wav prepares")
                .expect("audio present")
        };
        let bits = |v: &[f32]| v.iter().map(|s| s.to_bits()).collect::<Vec<u32>>();

        // Identity defaults (the headless-smoke path): voice id
        // tracked from prepare, pan 0 / gain 1, exact 0.5 samples.
        let mut plain = prepare();
        assert_eq!(plain.voice_id, Some(dabi_audio::VoiceId(0)));
        assert_eq!(plain.spatial_pan, 0.0);
        assert_eq!(plain.spatial_gain, 1.0);
        let mut plain_out = [0.0_f32; 4];
        assert_eq!(render_audio_chunk(&mut plain, &mut plain_out), 4);
        assert_eq!(bits(&plain_out), bits(&[0.5, 0.5, 0.5, 0.5]));

        // Source hard right at dist 10: pan stored 1.0 and gain
        // ~0.4. The mixer is mono (built at clip channels), so the
        // pan setter is skipped — the voice pan stays at its 0.0
        // default — but the post-scale still applies exactly.
        let mut spatial = prepare();
        update_spatial(
            &mut spatial,
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
        );
        assert_eq!(spatial.spatial_pan, 1.0);
        assert_f32_near(spatial.spatial_gain, 0.4, 1e-6, "dist10 gain");
        assert_eq!(
            spatial.mixer.voice_pan(spatial.voice_id.expect("tracked")),
            Some(0.0)
        );
        let gain = spatial.spatial_gain;
        let mut scaled_out = [0.0_f32; 4];
        assert_eq!(render_audio_chunk(&mut spatial, &mut scaled_out), 4);
        assert_eq!(
            bits(&scaled_out),
            bits(&[0.5 * gain, 0.5 * gain, 0.5 * gain, 0.5 * gain])
        );

        // Literal halving: gain field 0.5 renders exact 0.25s.
        spatial.spatial_gain = 0.5;
        let mut halved = [0.0_f32; 2];
        assert_eq!(render_audio_chunk(&mut spatial, &mut halved), 2);
        assert_eq!(bits(&halved), bits(&[0.25, 0.25]));
    }

    #[test]
    fn loop_restart_reapplies_spatial_pan_to_fresh_voice() {
        // Manually built stereo mixer hosting a mono voice: the
        // one layout where the mixer pan law applies
        // (`prepare_audio` builds its mixer at the clip's channels,
        // so this layout is manual/future only — see
        // `update_spatial` docs).
        let pcm = dabi_audio::PcmData {
            sample_rate: 8000,
            channels: 1,
            samples: vec![0.5, 0.25],
        };
        let mut mixer = dabi_audio::Mixer::new(8000, 2);
        let voice_id = mixer.add_voice(pcm.clone(), 1.0);
        let mut audio = RuntimeAudio {
            mixer,
            source_rate: 8000,
            source_channels: 1,
            pushed_frames: 0,
            decoded_frames: 2,
            loop_pcm: pcm,
            voice_id: Some(voice_id),
            spatial_pan: 0.0,
            spatial_gain: 1.0,
            occlusion_blocked_fraction: 0.0,
            occlusion_filter: SpatialOcclusionFilter::new(8000, 2),
        };
        let bits = |v: &[f32]| v.iter().map(|s| s.to_bits()).collect::<Vec<u32>>();

        // Source hard right at dist 10: pan +1 must reach the mixer
        // voice (mono voice in a stereo mixer).
        update_spatial(
            &mut audio,
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
        );
        assert_eq!(audio.spatial_pan, 1.0);
        assert_f32_near(audio.spatial_gain, 0.4, 1e-6, "dist10 gain");
        assert_eq!(audio.mixer.voice_pan(voice_id), Some(1.0));
        let gain = audio.spatial_gain;

        // Hard right: L is silenced, R carries sample * gain.
        let mut first = [0.0_f32; 4];
        assert_eq!(render_audio_chunk(&mut audio, &mut first), 2);
        assert_eq!(bits(&first), bits(&[0.0, 0.5 * gain, 0.0, 0.25 * gain]));
        // The clip finished and its voice was removed; the stored
        // id is stale until the next chunk re-voices.
        assert_eq!(audio.mixer.active_voices(), 0);
        assert_eq!(audio.mixer.voice_pan(voice_id), None);

        // Next chunk: loop restart refreshes `voice_id` (the sole
        // voice again takes index 0 — `VoiceId`s are unstable
        // indices, so the *value* need not change) and re-applies
        // the stored pan + gain to the fresh voice. Render only
        // one frame here so the fresh voice is still live (and
        // its pan inspectable) when the chunk returns.
        let mut second = [0.0_f32; 2];
        assert_eq!(render_audio_chunk(&mut audio, &mut second), 1);
        assert_eq!(bits(&second), bits(&[0.0, 0.5 * gain]));
        assert_eq!(audio.voice_id, Some(voice_id));
        assert_eq!(audio.mixer.voice_pan(voice_id), Some(1.0));
        assert_eq!(audio.pushed_frames, 3);
    }

    #[test]
    fn stereo_source_ignores_pan_but_gain_postscale_applies() {
        // Stereo clip in a stereo mixer: the mixer ignores pan for
        // stereo voices (and `update_spatial` skips the setter),
        // but the distance gain post-scale still applies.
        let pcm = dabi_audio::PcmData {
            sample_rate: 8000,
            channels: 2,
            samples: vec![0.5, -0.5, 0.25, -0.25],
        };
        let mut mixer = dabi_audio::Mixer::new(8000, 2);
        let voice_id = mixer.add_voice(pcm.clone(), 1.0);
        let mut audio = RuntimeAudio {
            mixer,
            source_rate: 8000,
            source_channels: 2,
            pushed_frames: 0,
            decoded_frames: 2,
            loop_pcm: pcm,
            voice_id: Some(voice_id),
            spatial_pan: 0.0,
            spatial_gain: 1.0,
            occlusion_blocked_fraction: 0.0,
            occlusion_filter: SpatialOcclusionFilter::new(8000, 2),
        };
        let bits = |v: &[f32]| v.iter().map(|s| s.to_bits()).collect::<Vec<u32>>();

        update_spatial(
            &mut audio,
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
        );
        assert_eq!(audio.spatial_pan, 1.0);
        assert_eq!(audio.mixer.voice_pan(voice_id), Some(0.0));
        let gain = audio.spatial_gain;
        let mut out = [0.0_f32; 4];
        assert_eq!(render_audio_chunk(&mut audio, &mut out), 2);
        assert_eq!(
            bits(&out),
            bits(&[0.5 * gain, -0.5 * gain, 0.25 * gain, -0.25 * gain])
        );
    }

    #[test]
    fn external_audio_resolves_next_to_scene_file() {
        let temp = TempDir::new("audio_external");
        std::fs::write(
            temp.path.join("tone.wav"),
            test_wav_mono_s16(8000, &[16384, 16384, 16384, 16384]),
        )
        .expect("write tone.wav");
        let scene = scene_with_audio(dabi_asset_types::AudioSource::External {
            relative_path: "tone.wav".to_owned(),
        });
        let source_path = temp.path.join("Scene.dabiscene");
        let mut audio = prepare_audio(&scene, &source_path)
            .expect("external wav resolves and decodes")
            .expect("audio present");
        assert_eq!(audio.decoded_frames, 4);
        let mut out = [0.0_f32; 4];
        assert_eq!(render_audio_chunk(&mut audio, &mut out), 4);
        assert!(out.iter().all(|s| *s != 0.0), "rendered: {out:?}");
    }

    #[test]
    fn external_audio_missing_file_is_read_err() {
        let temp = TempDir::new("audio_external_missing");
        let scene = scene_with_audio(dabi_asset_types::AudioSource::External {
            relative_path: "missing.wav".to_owned(),
        });
        let source_path = temp.path.join("Scene.dabiscene");
        let error = prepare_audio(&scene, &source_path).expect_err("missing file must Err");
        assert!(error.contains("read audio"), "error: {error}");
        assert!(error.contains("missing.wav"), "error: {error}");
    }

    #[test]
    fn external_audio_pak_sourced_is_documented_err() {
        let scene = scene_with_audio(dabi_asset_types::AudioSource::External {
            relative_path: "tone.wav".to_owned(),
        });
        let error = prepare_audio(&scene, Path::new("<pak>"))
            .expect_err("pak-sourced external audio must Err");
        assert!(
            error.contains("external audio cannot play without files in v1: tone.wav"),
            "error: {error}"
        );
    }

    #[test]
    fn embedded_corrupt_audio_is_decode_err() {
        let scene = scene_with_audio(dabi_asset_types::AudioSource::Embedded {
            bytes: b"this is not an audio file at all".to_vec(),
            mime: None,
        });
        let error =
            prepare_audio(&scene, Path::new("scene.dabiscene")).expect_err("corrupt must Err");
        assert!(error.contains("decode audio:"), "error: {error}");
    }

    #[test]
    fn audio_rate_compatible_requires_exact_match() {
        assert!(audio_rate_compatible(48_000, 48_000));
        assert!(audio_rate_compatible(44_100, 44_100));
        assert!(!audio_rate_compatible(44_100, 48_000));
        assert!(!audio_rate_compatible(48_000, 44_100));
        assert!(!audio_rate_compatible(8000, 0));
    }

    #[test]
    fn audio_frames_for_dt_scales_and_guards() {
        assert_eq!(audio_frames_for_dt(0.1, 48_000), 4800);
        assert_eq!(audio_frames_for_dt(0.016, 8000), 128);
        assert_eq!(audio_frames_for_dt(0.0, 48_000), 0);
        assert_eq!(audio_frames_for_dt(-1.0, 48_000), 0);
        assert_eq!(audio_frames_for_dt(f32::NAN, 48_000), 0);
        assert_eq!(audio_frames_for_dt(f32::INFINITY, 48_000), 0);
    }

    /// Synthetic two-body physics scene: a static ground cuboid
    /// (node 0 at y=-2, `half_y=1`, so its top face is y=-1) and a
    /// dynamic ball (node 1 at y=3, radius 0.5, so it must settle
    /// centred at y=-0.5).
    fn physics_test_scene() -> CanonicalScene {
        let node = |name: &str, translation: [f32; 3]| NodeData {
            prefab_source: None,
            prefab_overrides: Vec::new(),
            name: name.to_owned(),
            translation,
            rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0, 1.0, 1.0],
            mesh: None,
            skin: None,
            children: Vec::new(),
        };
        CanonicalScene {
            name: "physics-test".to_owned(),
            nodes: vec![
                node("ground", [0.0, -2.0, 0.0]),
                node("ball", [0.0, 3.0, 0.0]),
            ],
            bodies: vec![
                BodyDef {
                    node: 0,
                    kind: BodyKindData::Static,
                    shape: ShapeData::Cuboid {
                        half_extents: [10.0, 1.0, 10.0],
                    },
                    ccd: false,
                },
                BodyDef {
                    node: 1,
                    kind: BodyKindData::Dynamic,
                    shape: ShapeData::Ball { radius: 0.5 },
                    ccd: false,
                },
            ],
            ..CanonicalScene::default()
        }
    }

    fn physics_transform(rp: &RuntimePhysics, node: usize) -> Transform3 {
        let (entity, _) = rp.bodies[&node];
        rp.world
            .get::<Transform3>(entity)
            .copied()
            .expect("body entity must carry a Transform3")
    }

    #[test]
    fn build_runtime_physics_empty_bodies_is_none() {
        let scene = CanonicalScene::default();
        assert!(
            build_runtime_physics(&scene)
                .expect("empty builds")
                .is_none()
        );
        let scene = physics_test_scene();
        let mut scene = scene;
        scene.bodies.clear();
        assert!(
            build_runtime_physics(&scene)
                .expect("cleared builds")
                .is_none()
        );
    }

    #[test]
    fn build_runtime_physics_rejects_oob_node_and_bad_shapes() {
        let mut scene = physics_test_scene();
        scene.bodies = vec![BodyDef {
            node: 99,
            kind: BodyKindData::Dynamic,
            shape: ShapeData::Ball { radius: 0.5 },
            ccd: false,
        }];
        let error = build_runtime_physics(&scene)
            .err()
            .expect("OOB node must Err");
        assert_eq!(error, "body 0 references missing node 99");

        scene.bodies = vec![BodyDef {
            node: 1,
            kind: BodyKindData::Dynamic,
            shape: ShapeData::Ball { radius: 0.0 },
            ccd: false,
        }];
        let error = build_runtime_physics(&scene)
            .err()
            .expect("zero radius must Err");
        assert!(error.contains("radius"), "error: {error}");

        scene.bodies = vec![BodyDef {
            node: 0,
            kind: BodyKindData::Static,
            shape: ShapeData::Cuboid {
                half_extents: [1.0, 0.0, 1.0],
            },
            ccd: false,
        }];
        let error = build_runtime_physics(&scene)
            .err()
            .expect("zero half extent must Err");
        assert!(error.contains("half_extents"), "error: {error}");
    }

    #[test]
    fn runtime_physics_ball_settles_on_ground() {
        let scene = physics_test_scene();
        let mut rp = build_runtime_physics(&scene)
            .expect("two-body scene builds")
            .expect("bodies present");
        assert_eq!(rp.bodies.len(), 2);
        // 120 fixed steps = 2 simulated seconds: the ball drops
        // 3.5 m and must come to rest on the ground top (y=-1)
        // with radius 0.5 -> centre y=-0.5.
        for _ in 0..120 {
            step_runtime_physics(&mut rp, dabi_physics::FIXED_DT);
        }
        let transform = physics_transform(&rp, 1);
        eprintln!(
            "measured settled ball centre: x={} y={} z={}",
            transform.translation.x, transform.translation.y, transform.translation.z
        );
        assert_f32_near(transform.translation.y, -0.5, 0.06, "settled ball centre y");
        assert_f32_near(transform.translation.x, 0.0, 0.06, "settled ball centre x");
        assert_f32_near(transform.translation.z, 0.0, 0.06, "settled ball centre z");
    }

    #[test]
    fn runtime_physics_is_deterministic_and_step_clamps() {
        let scene = physics_test_scene();
        let mut first = build_runtime_physics(&scene)
            .expect("builds")
            .expect("bodies present");
        let mut second = build_runtime_physics(&scene)
            .expect("builds")
            .expect("bodies present");
        for _ in 0..120 {
            step_runtime_physics(&mut first, dabi_physics::FIXED_DT);
            step_runtime_physics(&mut second, dabi_physics::FIXED_DT);
        }
        let a = physics_transform(&first, 1);
        let b = physics_transform(&second, 1);
        assert_eq!(
            a.translation.to_array().map(f32::to_bits),
            b.translation.to_array().map(f32::to_bits),
            "identical inputs must settle bit-identically (same-host determinism)"
        );
        assert_eq!(
            a.rotation.to_array().map(f32::to_bits),
            b.rotation.to_array().map(f32::to_bits),
            "identical inputs must settle bit-identically (rotation)"
        );

        // One huge dt is clamped + capped at 5 fixed steps: exactly
        // the pose of five explicit fixed steps on a fresh build.
        let mut capped = build_runtime_physics(&scene)
            .expect("builds")
            .expect("bodies present");
        step_runtime_physics(&mut capped, 10.0);
        let mut five = build_runtime_physics(&scene)
            .expect("builds")
            .expect("bodies present");
        for _ in 0..5 {
            step_runtime_physics(&mut five, dabi_physics::FIXED_DT);
        }
        let capped_t = physics_transform(&capped, 1);
        let five_t = physics_transform(&five, 1);
        assert_eq!(
            capped_t.translation.to_array().map(f32::to_bits),
            five_t.translation.to_array().map(f32::to_bits),
            "dt=10.0 must clamp/cap to exactly 5 fixed steps"
        );

        // Non-finite dt contributes nothing (pose untouched).
        let mut fresh = build_runtime_physics(&scene)
            .expect("builds")
            .expect("bodies present");
        step_runtime_physics(&mut fresh, f32::NAN);
        assert_f32_near(
            physics_transform(&fresh, 1).translation.y,
            3.0,
            1e-6,
            "NaN dt leaves the ball at its spawn pose",
        );
    }

    #[test]
    fn runtime_mesh_draws_physics_override_moves_only_body_node() {
        let loaded =
            load_scene_any(&box_animated_glb_path()).expect("real BoxAnimated.glb must load");
        let playback = PlaybackState {
            playing: false,
            time: 0.0,
            clip_index: 0,
        };
        let orbit = OrbitState::default();
        let baseline = runtime_mesh_draws(&loaded.scene, &loaded, &playback, &orbit, 1.0, None);
        assert_eq!(baseline.len(), 2);
        let body_node = baseline[0].node_index.expect("first draw has a node");
        let mut worlds = HashMap::new();
        worlds.insert(body_node, Mat4::from_translation(Vec3::new(5.0, 0.0, 0.0)));
        let overridden = runtime_mesh_draws(
            &loaded.scene,
            &loaded,
            &playback,
            &orbit,
            1.0,
            Some(&worlds),
        );
        assert_eq!(overridden.len(), 2);
        // The body node's world is replaced verbatim: its origin
        // now sits exactly 5 m along +X from the posed origin.
        assert_eq!(overridden[0].world, worlds[&body_node]);
        let posed_origin = baseline[0].world.transform_point3(Vec3::ZERO);
        let physics_origin = overridden[0].world.transform_point3(Vec3::ZERO);
        assert_f32_near(
            (physics_origin - posed_origin).x,
            5.0,
            1e-5,
            "override origin offset x",
        );
        assert_f32_near(
            (physics_origin - posed_origin).y,
            0.0,
            1e-5,
            "override origin offset y",
        );
        // The MVP also moves the transformed origin point (the
        // union fit changes with the overridden bounds, so the
        // screen offset is not a bare 5 m — it must differ).
        let base_ndc = project_ndc(baseline[0].mvp, [0.0, 0.0, 0.0]);
        let over_ndc = project_ndc(overridden[0].mvp, [0.0, 0.0, 0.0]);
        assert_ne!(over_ndc.to_array(), base_ndc.to_array());
        // The other mesh node keeps its posed world exactly.
        assert_eq!(overridden[1].world, baseline[1].world);
        assert_eq!(overridden[1].node_index, baseline[1].node_index);
    }

    #[test]
    fn runtime_mesh_draws_physics_override_keeps_skin_reference_posed() {
        // Skin algebra (editor PIE precedent): vertices compose as
        // fit · override · skin with skin = posed⁻¹ · joint · IBM,
        // so the rigid delta override·posed⁻¹ moves skinned
        // vertices. Normalizing by the override would cancel the
        // delta exactly. Lock that in: skin matrices are unchanged
        // by the override while the draw world (and hence MVP)
        // carries the simulated pose.
        let loaded = load_scene_any(&fox_glb_path()).expect("real Fox.glb must load");
        let playback = PlaybackState {
            playing: false,
            time: 0.0,
            clip_index: 0,
        };
        let orbit = OrbitState::default();
        let baseline = runtime_mesh_draws(&loaded.scene, &loaded, &playback, &orbit, 1.0, None);
        assert_eq!(baseline.len(), 1);
        let baseline_skin = baseline[0].skin.clone().expect("Fox draw is skinned");
        let node = baseline[0].node_index.expect("Fox draw has a node");
        let mut worlds = HashMap::new();
        worlds.insert(node, Mat4::from_translation(Vec3::new(5.0, 0.0, 0.0)));
        let overridden = runtime_mesh_draws(
            &loaded.scene,
            &loaded,
            &playback,
            &orbit,
            1.0,
            Some(&worlds),
        );
        assert_eq!(overridden[0].world, worlds[&node]);
        assert_eq!(
            overridden[0].skin.as_deref(),
            Some(baseline_skin.as_slice()),
            "skin normalization reference stays the posed world"
        );
        assert_ne!(overridden[0].mvp, baseline[0].mvp);
    }

    #[test]
    fn headless_smoke_with_bodies_reports_count_or_no_adapter() {
        // Synthetic .dabiscene with one authored body (the real Box
        // mesh/node plus a static cuboid body on its mesh node):
        // Ok-or-NoAdapter pattern like the other smoke tests, plus
        // bodies=1 in the summary.
        let loaded = load_scene_any(&box_glb_path()).expect("real Box.glb must load");
        let mesh_node = loaded
            .scene
            .nodes
            .iter()
            .position(|node| node.mesh == Some(loaded.mesh_index))
            .expect("Box mesh node");
        let mut scene = loaded.scene.clone();
        scene.bodies.push(BodyDef {
            node: mesh_node,
            kind: BodyKindData::Static,
            shape: ShapeData::Cuboid {
                half_extents: [0.5, 0.5, 0.5],
            },
            ccd: false,
        });
        let temp = TempDir::new("dabiscene_bodies");
        let path = temp.path.join("BoxBodies.dabiscene");
        dabi_scene::save_scene(&path, &scene).expect("scene with bodies must save");

        match run_headless_smoke(&path) {
            Ok(summary) => {
                assert!(summary.starts_with("runtime-smoke:"), "summary: {summary}");
                assert_eq!(count_after(&summary, "bodies="), 1, "summary: {summary}");
                assert!(
                    count_after(&summary, "viewport_nonclear=") > 0,
                    "Box must render non-clear pixels: {summary}"
                );
            }
            Err(error) => {
                let lower = error.to_lowercase();
                if lower.contains("adapter")
                    || lower.contains("noadapter")
                    || lower.contains("device")
                {
                    eprintln!("skipping bodies smoke GPU assertions: {error}");
                } else {
                    panic!(
                        "unexpected bodies smoke failure (expected only no-adapter on GPU-less hosts): {error}"
                    );
                }
            }
        }
    }

    /// Manual device test (never in default runs): opens the real
    /// default sink — which *starts* the stream — and writes 100 ms
    /// of zeros (silence; inaudible by construction), then drops it.
    /// Run explicitly on a device host:
    /// `cargo test -p dabi_runtime manual_sink -- --ignored`.
    #[test]
    #[ignore = "manual device test: opens the real audio device; run explicitly with --ignored on a device host"]
    fn manual_sink_writes_silence() {
        let mut sink = dabi_audio::open_default_sink().expect("manual: default sink opens");
        assert!(sink.sample_rate() > 0, "device rate must be positive");
        let frames = usize::try_from(sink.sample_rate() / 10).expect("rate fits usize");
        let samples = vec![0.0_f32; frames * usize::from(sink.channels())];
        sink.write(&samples);
    }
}
