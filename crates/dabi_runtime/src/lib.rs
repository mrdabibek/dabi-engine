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
//! - [`load_scene_any`]: `.glb` (via `dabi_import`) and `.dabiscene`
//!   (via `dabi_scene`) loading to a [`LoadedRuntimeScene`] — the
//!   first mesh plus its material base color, mirroring the editor's
//!   load semantics.
//! - [`PlaybackState`]: clip selection + play/pause + looping time,
//!   advanced per frame by [`PlaybackState::advance`].
//! - [`runtime_mvp`]: hierarchy-aware, posed bounds-fit MVP plus the
//!   GPU skin matrices (`skins[0]` when the mesh carries skinning,
//!   the editor's documented v1 first-skin rule: `NodeData` has no
//!   skin reference yet).
//! - [`run_headless_smoke`]: one static offscreen render plus (for
//!   skinned/clipped scenes) one posed-skinned render on a real
//!   headless GPU device, counted against the clear bytes.
//! - [`default_runtime_map`] / [`apply_runtime_input`]: WASD/arrow
//!   orbit, `Space` play/pause, `R` reset view, over `dabi_input`.
//!
//! Explicitly deferred (documented, not stubbed): no `egui`/UI, no
//! audio, no physics in the runtime loop v1 — playback is animation
//! plus orbit only, through the same fixed 45-degree bounds-fit
//! camera the editor viewport uses. Morph-weight evaluation is not
//! applied (`dabi_anim` samples weights but pose application skips
//! them). Only the first mesh and first skin are drawn. The windowed
//! path in `main.rs` is IMPLEMENTED-UNVERIFIED: it compiles and
//! shares the headless-verified pieces, but no GUI window was
//! launched during development/testing.

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};

use dabi_anim::{
    clip_duration, find_mesh_node, node_local_matrix, posed_local_matrices, skin_matrices,
    world_from_locals,
};
use dabi_asset_types::{AnimClip, CanonicalScene, MeshData};
use dabi_input::{Control, InputMap, InputState, KeyCode};
use dabi_math::{EulerRot, Mat4, Quat, Vec3};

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
/// `scene` and its `source_path`: the rule shared by the `.glb` and
/// `.dabiscene` paths of [`load_scene_any`] so both derive identical
/// player state.
///
/// `mesh_index` is 0 (the first mesh, which the player renders). The
/// base color is resolved from that mesh's material binding:
/// `mesh.material` indexes the scene's materials, and that
/// material's `base_color_factor` is used; when the mesh has no
/// material or the index is out of range, the documented fallback
/// is opaque white `[1.0, 1.0, 1.0, 1.0]`.
///
/// Errors: exactly `"no meshes"` when the scene has no mesh.
fn loaded_from_canonical(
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
/// - `dabiscene` → `dabi_scene::load_scene` (the canonical
///   `.dabiscene` load-back of a previously saved scene).
/// - anything else (including a missing or non-UTF-8 extension) →
///   `Err("unsupported scene file extension: …")`. Extension
///   dispatch happens before any filesystem access, so an
///   unsupported extension errors even for a missing file.
///
/// Both supported paths funnel through the same
/// `loaded_from_canonical` rule, so `mesh_index` is 0 (erroring
/// `"no meshes"` on a mesh-less scene), the base color derives from
/// the first mesh's material (opaque white fallback), and
/// `source_path` is `path` verbatim.
///
/// Errors are strings: `read <path>: …` for I/O failures on the
/// `.glb` path, `import <path>: …` for GLB import failures,
/// `load <path>: …` for `.dabiscene` failures, and exactly
/// `"no meshes"` when the scene has no mesh.
pub fn load_scene_any(path: &Path) -> Result<LoadedRuntimeScene, String> {
    let extension = path.extension().and_then(|ext| ext.to_str()).unwrap_or("");
    if extension.eq_ignore_ascii_case("glb") {
        let bytes =
            std::fs::read(path).map_err(|error| format!("read {}: {error}", path.display()))?;
        let outcome = dabi_import::import_glb(&bytes)
            .map_err(|error| format!("import {}: {error}", path.display()))?;
        loaded_from_canonical(outcome.scene, path.to_path_buf())
    } else if extension.eq_ignore_ascii_case("dabiscene") {
        let scene = dabi_scene::load_scene(path)
            .map_err(|error| format!("load {}: {error}", path.display()))?;
        loaded_from_canonical(scene, path.to_path_buf())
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

/// The posed/skinned MVP composition shared by [`runtime_mvp`] and
/// the headless smoke's static (`clip == None`) render:
///
/// - pose locals: [`posed_local_matrices`] for `clip` at `time`,
///   else the static per-node locals ([`node_local_matrix`]);
/// - mesh-node world: [`world_from_locals`] over those locals
///   (identity when no node references `loaded.mesh_index`);
/// - MVP: the bounds fit ([`orbit_mvp_bounds`]) over the world
///   bounds of the drawn mesh, times the mesh-node world — so an
///   animated node stays framed;
/// - skin matrices: [`skin_matrices`] for `skins[0]` (the
///   documented v1 first-skin rule) when the drawn mesh carries
///   skinning data, else `None`. The mesh-node world passed in is
///   the same posed world the MVP applies, because the skin
///   matrices are relative to mesh-node space.
fn runtime_mvp_with_pose(
    scene: &CanonicalScene,
    loaded: &LoadedRuntimeScene,
    clip: Option<&AnimClip>,
    time: f32,
    orbit: OrbitState,
    aspect: f32,
) -> (Mat4, Option<Vec<Mat4>>) {
    let locals: Vec<Mat4> = match clip {
        Some(clip) => posed_local_matrices(scene, clip, time),
        None => scene.nodes.iter().map(node_local_matrix).collect(),
    };
    let world = find_mesh_node(scene, loaded.mesh_index).map_or(Mat4::IDENTITY, |node| {
        world_from_locals(scene, &locals, node)
    });
    let mesh = loaded.mesh();
    let (world_min, world_max) =
        mesh.map_or(([0.0; 3], [0.0; 3]), |mesh| world_bounds(mesh, world));
    let mvp = orbit_mvp_bounds(world_min, world_max, orbit.yaw, orbit.pitch, aspect) * world;
    let skin = match mesh {
        Some(mesh) if mesh.has_skinning() => scene
            .skins
            .first()
            .map(|skin| skin_matrices(scene, skin, &locals, world)),
        _ => None,
    };
    (mvp, skin)
}

/// Runtime-player MVP plus GPU skin matrices for one frame: the
/// playback's active clip ([`PlaybackState::active_clip`]) posed
/// at `playback.time` (static pose when the scene has no clips),
/// fitted by [`orbit`] over the drawn mesh's world bounds.
///
/// `scene` must be `loaded.scene` (the caller passes the same
/// scene under two borrows); the drawn mesh and its index come
/// from `loaded`. The returned skin matrices are `Some` only when
/// the drawn mesh carries skinning data and the scene has a skin
/// (`skins[0]`, v1 first-skin rule) — draw those frames through
/// the skinned pipeline and the rest through the plain one.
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
/// `runtime-smoke: meshes=N anim_clips=C skins=S viewport_nonclear=N skin_nonclear=M adapter=<name>`
///
/// Steps, all real GPU work: load the scene via
/// [`load_scene_any`]; request a headless device via
/// `dabi_platform`; render the drawn mesh offscreen at 256x256
/// through [`dabi_render::OffscreenRenderer::render_mesh`] at the
/// static pose (no clip) and default orbit, counting pixels
/// differing from the clear bytes `[63, 97, 153, 255]` (the sRGB
/// encoding of `dabi_render`'s clear color); when the mesh is
/// skinned and the scene has skins + clips, additionally render
/// it posed-skinned at half of clip 0's duration
/// (`skin_nonclear`, `0` when not applicable — the field is
/// always printed for format stability).
///
/// Errors are strings prefixed with the failing stage
/// (`load model: …`, `device: …`, `viewport render: …`,
/// `skin render: …`) so callers can distinguish "no GPU on this
/// host" (the `device` error carries the platform's device-error
/// text) from a real failure. Load failure returns `Err` before
/// any GPU work.
pub fn run_headless_smoke(path: &Path) -> Result<String, String> {
    let loaded = load_scene_any(path).map_err(|error| format!("load model: {error}"))?;

    let gpu = pollster::block_on(dabi_platform::request_headless_device())
        .map_err(|error| format!("device: {error}"))?;
    let adapter_name = gpu.report().adapter_name.clone();
    let renderer = dabi_render::OffscreenRenderer::new(&gpu);

    let orbit = OrbitState::default();
    let mesh = loaded.mesh().ok_or_else(|| "no meshes".to_owned())?;

    // Static proof: the clip-less pose at the default orbit.
    let (static_mvp, _static_skin) =
        runtime_mvp_with_pose(&loaded.scene, &loaded, None, 0.0, orbit, 1.0);
    let viewport_nonclear = renderer
        .render_mesh(mesh, static_mvp, loaded.base_color, 256, 256)
        .map(|image| image.non_clear_pixel_count([63, 97, 153, 255]))
        .map_err(|error| format!("viewport render: {error}"))?;

    // Posed-skinned proof when applicable (0 otherwise).
    let mut skin_nonclear = 0_usize;
    if mesh.has_skinning()
        && !loaded.scene.skins.is_empty()
        && let Some(clip) = loaded.scene.animations.first()
    {
        let time = clip_duration(clip) * 0.5;
        let (posed_mvp, skin_matrices) =
            runtime_mvp_with_pose(&loaded.scene, &loaded, Some(clip), time, orbit, 1.0);
        if let Some(joint_matrices) = skin_matrices.as_ref() {
            skin_nonclear = renderer
                .render_mesh_skinned(mesh, joint_matrices, posed_mvp, loaded.base_color, 256, 256)
                .map(|image| image.non_clear_pixel_count([63, 97, 153, 255]))
                .map_err(|error| format!("skin render: {error}"))?;
        }
    }

    Ok(format!(
        "runtime-smoke: meshes={} anim_clips={} skins={} viewport_nonclear={} skin_nonclear={} adapter={}",
        loaded.scene.meshes.len(),
        loaded.scene.animations.len(),
        loaded.scene.skins.len(),
        viewport_nonclear,
        skin_nonclear,
        adapter_name
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use dabi_asset_types::{AnimChannel, AnimOutputs, AnimPath, AnimSampler, Interpolation};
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
}
