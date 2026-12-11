//! Dabi Studio editor shell logic (top tier, Phase 3 first slice).
//! See `PROGRESS.md` and `docs/adr/0008-editor-stack.md`.
//!
//! What is real in this slice (no placeholder UI):
//! - [`EditorState`]: the clear color actually used by the host's clear
//!   pass, the presented-frame counter, an adapter-info toggle, the
//!   viewport orbit angles (`yaw`/`pitch`), and an optional model-load
//!   error shown in the UI.
//! - [`draw_editor_ui`]: one `egui_dock` dock area (see
//!   [`initial_dock_state`]) with four real tabs — **Viewport** (the
//!   rendered mesh image with drag-to-orbit when the host supplies a
//!   viewport texture id, otherwise an "unavailable" label, any
//!   model-load error, and — above the image — the animation
//!   transport: clip selector, Play/Pause, time slider, and time
//!   label), **Hierarchy** (the loaded scene's node tree:
//!   roots from [`hierarchy_roots`], recursive collapsing rows, click
//!   to select into [`EditorState::selected_node`]), **Inspector**
//!   (the heading, the real adapter summary passed in from
//!   `dabi_platform`, RGB sliders bound to
//!   [`EditorState::clear_color`], the frame counter, a working
//!   "Reset clear color" button, and — for the selected node — its
//!   name/mesh/rotation/scale read-only labels plus translation
//!   sliders that edit the scene node's translation directly, and a
//!   "Save scene (.dabiscene)" button that persists the edited scene
//!   to the sibling file derived by [`scene_save_path_for`] from the
//!   loaded model's [`LoadedScene::source_path`] via
//!   [`apply_save_action`]), and
//!   **Assets** (a directory of `.glb` and `.dabiscene` files from
//!   [`list_asset_files`]: editable directory text + Refresh, a
//!   selectable entry list, and click-to-load via
//!   [`load_scene_file`] / [`try_replace_model`]). See
//!   [`apply_orbit_drag`] / [`orbit_mvp`] / [`viewport_mvp`] for the
//!   viewport orbit.
//! - [`load_scene`]: GLB-only v1 scene loading (other formats arrive
//!   worker-converted to GLB; see `dabi_import_worker`) returning the
//!   full canonical scene, the first-mesh index the viewport draws,
//!   and that mesh's material base color.
//! - [`load_scene_file`]: extension-dispatching load used by the
//!   Assets tab and the initial model load — `.glb` via
//!   [`load_scene`], `.dabiscene` via `dabi_scene::load_scene`
//!   (load-back of a saved scene, completing the editor save/load
//!   loop), any other extension (including `.gltf` in this slice)
//!   an `unsupported scene file extension` error.
//! - [`run_headless_smoke`]: one real egui frame on a real headless GPU
//!   device (`Renderer::new` → `run_pass` → tessellate → texture upload →
//!   render into an offscreen texture → submitted-work completion).
//!
//! Host contract for [`draw_editor_ui`]: call it from a
//! `Context::run_pass` callback (or between `begin_pass`/`end_pass`),
//! **not** from inside the `Context::run_ui` callback — it uses
//! `Context::root_ui` to host its `DockArea` (`DockArea::show_inside`
//! needs a `Ui` filling the window), and `root_ui` panics while the
//! root `Ui` is already borrowed by `run_ui` (egui 0.38,
//! `src/context.rs` `root_ui` docs). `run_pass` is documented in egui
//! 0.38 as "the same as `run_ui`, except the callback is given the
//! `Context`".
//!
//! Explicitly deferred (documented, not stubbed):
//! - **Viewport size/orbit**: the windowed viewport texture is a
//!   fixed 640x480 (displayed at 480x360) re-rendered only when the
//!   orbit angles, the loaded model, or the mesh node's world
//!   transform change ([`EditorState::model_generation`] plus the
//!   host's transform snapshot; per-change cost: new texture +
//!   pipeline via `dabi_render::draw_mesh` + egui texture registration —
//!   see `main.rs`); orbiting is by drag or keyboard (WASD/arrows,
//!   `R` resets — see [`apply_keyboard_orbit`]; no wheel zoom/pan).
//! - **Asset browser (v1 limits)**: `.glb` and `.dabiscene` files
//!   only (no `.gltf` browser/load dispatch in this slice), no
//!   thumbnails, no delete/rename; the asset directory is manual
//!   text (hosts seed it from the initial model path, then the user
//!   edits it in the tab). There is no `.dabiproject` open in the
//!   editor yet (project-less startup and `--model <file>` only).
//! - **Save scene (v1 limits)**: the Inspector save always targets the
//!   sibling `<stem>.dabiscene` of the loaded model (no Save-As
//!   dialog), overwriting it atomically via `dabi_scene::save_scene`.
//!   When the loaded model came from a `.dabiscene`, that sibling
//!   derivation yields the same path, so the save overwrites the
//!   scene's own file in place; a GLB-loaded scene saves to its new
//!   sibling `.dabiscene` as before. Saved scenes load back through
//!   [`load_scene_file`] (Assets tab / `--model`). There is no
//!   dirty-state tracking or unsaved-changes prompt.
//! - **Hierarchy/Inspector editing limits (documented, wired data)**: the
//!   Inspector edits the selected node's `translation` in the loaded
//!   scene directly (real scene data, mutated in place), and the
//!   viewport applies the mesh node's world matrix (see
//!   [`viewport_mvp`] / [`node_world_matrix`]) on its next refresh, so
//!   translation edits on the mesh node or an ancestor are visible in
//!   the viewport. The viewport applies the active clip's sampled
//!   mesh-node TRS pose ([`posed_local_matrices`] /
//!   [`viewport_mvp_posed`], driven by the transport); when the
//!   viewport mesh carries skinning data and the scene has skins,
//!   the same pose locals feed [`skin_matrices`] and the mesh is
//!   drawn through the GPU-skinning path
//!   (`dabi_render::OffscreenRenderer::render_skinned_texture` in
//!   the windowed host, `render_mesh_skinned` in the smoke test) —
//!   v1 uses `skins[0]` (see [`viewport_active_skin`]: `NodeData`
//!   carries no skin reference yet). Morph-weight evaluation is
//!   still **not** applied (weights channels are skipped). Rotation and scale are
//!   shown read-only (quaternion editing UI is deferred). Hierarchy rows
//!   expand/collapse via `egui` collapsing headers (parent-row click
//!   toggles **and** selects; leaf rows are `selectable_label`s);
//!   malformed scenes are rendered defensively (out-of-range children
//!   shown as disabled "(missing child #n)" labels, cycles as
//!   "(cycle)", depth capped at [`HIERARCHY_MAX_DEPTH`]) even though
//!   importers validate their output.
//! - **Docking (real, in-memory only)**: [`EditorState::dock_state`]
//!   starts as [`initial_dock_state`] — Viewport, Hierarchy, Inspector
//!   and Assets as tabs of one leaf (Viewport active first); users can drag/split/undock
//!   tabs via `egui_dock` 0.23 (its MIT-only license is recorded in
//!   ADR-0008). The layout is **not persisted**: a restart returns to
//!   the initial state. Closing a tab removes it from the dock state
//!   (`TabViewer::on_close` → `Close`, the `egui_dock` 0.23 name for the
//!   close hook) and there is **no reopen UI in v1** — a closed tab
//!   stays closed until restart. The former central-panel heading now
//!   lives at the top of the Inspector tab.
//! - **Busy repaint**: [`draw_editor_ui`] calls `ctx.request_repaint()`
//!   every frame and the windowed host re-requests a redraw after each
//!   presented frame, so the v1 shell repaints continuously (capped by
//!   the surface's `Fifo` present). Repaint-delay routing
//!   (`repaint_delay` → winit) is deferred to a later slice.
//! - **Esc** remains owned by `dabi_platform` after event forwarding
//!   (see `run_windowed_full`): egui consuming Esc does not stop exit
//!   in this shell.
//! - **Surface format**: the platform picks the first sRGB surface
//!   format and the `egui_wgpu::Renderer` is built with that format
//!   (egui-wgpu's linear-framebuffer path for sRGB formats). This is the
//!   one chosen path for v1 (ADR-0008 decision 4); no second format
//!   policy is inherited accidentally.
//!
//! The windowed runtime path (in `main.rs`) is
//! IMPLEMENTED-UNVERIFIED: it compiles and shares the headless-verified
//! pieces, but no GUI window was launched during development/testing.

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};

use dabi_asset_types::{
    AnimClip, AnimOutputs, AnimPath, AnimSampler, CanonicalScene, Interpolation, MeshData,
    NodeData, SkinData,
};
use dabi_input::{Control, InputMap, InputState};
use dabi_math::{EulerRot, Mat4, Quat, Transform3, Vec3};

/// Default viewport orbit yaw (radians), matching the sample fit
/// rotation's Y angle (`samples/asset_gallery` `fit_mvp`).
pub const DEFAULT_YAW: f32 = 0.7;
/// Default viewport orbit pitch (radians), matching the sample fit
/// rotation's X angle (`samples/asset_gallery` `fit_mvp`).
pub const DEFAULT_PITCH: f32 = 0.5;
/// Pitch clamp bound for [`apply_orbit_drag`] (radians, ~80°).
pub const PITCH_LIMIT: f32 = 1.4;

/// Default clear color (RGB, linear-ish editor units 0..=1): the same
/// dark blue `dabi_platform`'s clear window uses (0.05 / 0.12 / 0.32).
pub const DEFAULT_CLEAR_COLOR: [f32; 3] = [0.05, 0.12, 0.32];

/// Dock tab identity for the Phase-3 shell. A plain enum (not UI
/// state): `egui_dock` stores these values in its `DockState` tree and
/// [`EditorViewer`] renders content by matching on them. `Hash` is
/// needed for `egui::Id::unique(tab)` in the `TabViewer::id` impl,
/// `Clone` for `DockState`'s derived `Clone`, and `PartialEq` for
/// tab lookup APIs such as `DockState::find_tab`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EditorTab {
    /// Mesh viewport (image + drag orbit, or unavailable label).
    Viewport,
    /// Loaded scene's node tree; clicking a row selects the node.
    Hierarchy,
    /// Heading, adapter summary, clear-color sliders, frame counter,
    /// and the selected node's properties.
    Inspector,
    /// Directory of `.glb` and `.dabiscene` files; clicking an entry
    /// loads that scene.
    Assets,
}

/// Fresh dock layout: all four tabs in the main surface's root leaf,
/// in the order `[Viewport, Hierarchy, Inspector, Assets]`.
/// `egui_dock`'s `Tree::new` makes tab index 0 active, so the Viewport
/// content shows first and Hierarchy/Inspector/Assets are one tab
/// click (or drag/split) away. In-memory only: nothing persists this
/// layout across restarts (v1 documented limitation, see crate docs).
#[must_use]
pub fn initial_dock_state() -> egui_dock::DockState<EditorTab> {
    egui_dock::DockState::new(vec![
        EditorTab::Viewport,
        EditorTab::Hierarchy,
        EditorTab::Inspector,
        EditorTab::Assets,
    ])
}

/// Editor shell state. Pure data + `wgpu` color conversion; the GPU /
/// window objects live in the binary (`main.rs`), not here.
#[derive(Debug, Clone)]
pub struct EditorState {
    /// Clear color components (R, G, B), kept in 0..=1 by
    /// [`Self::clamp_clear_color`] (applied at the end of
    /// [`draw_editor_ui`] and by the hosts after each frame).
    pub clear_color: [f32; 3],
    /// Frames presented so far. Incremented by the host after each
    /// `run_pass` (windowed draw callback / headless smoke), not by
    /// [`draw_editor_ui`] itself, so the label shows the count of
    /// *previously* presented frames.
    pub frame_count: u64,
    /// Whether the adapter summary label is shown.
    pub show_adapter_info: bool,
    /// Viewport orbit yaw in radians (YXZ Y angle), default
    /// [`DEFAULT_YAW`]. Kept in `[-π, π)` by [`apply_orbit_drag`].
    pub yaw: f32,
    /// Viewport orbit pitch in radians (YXZ X angle), default
    /// [`DEFAULT_PITCH`]. Kept in `[-1.4, 1.4]` by [`apply_orbit_drag`].
    pub pitch: f32,
    /// Model-load failure text, shown in the UI when the host set it
    /// (windowed host sets it when [`load_scene_file`] fails). `None`
    /// when the model loaded (or in headless contexts without a model).
    pub load_error: Option<String>,
    /// Path of the last successful Inspector save
    /// ([`apply_save_action`]; always the sibling `.dabiscene` file
    /// derived by [`scene_save_path_for`]). `None` until a save
    /// succeeds; cleared by [`try_replace_model`] on a successful
    /// model replacement (the previous path described the old scene,
    /// not the newly loaded one). Shown in the Inspector tab.
    pub last_saved_path: Option<PathBuf>,
    /// Last Inspector-save failure text, shown in red in the
    /// Inspector tab. Deliberately **separate** from
    /// [`Self::load_error`] (shown in Viewport/Assets): a save failure
    /// does not mean the loaded model failed, and conflating the two
    /// would overwrite a useful message with an unrelated one. `None`
    /// after a successful save ([`apply_save_action`]) and after a
    /// successful [`try_replace_model`].
    pub save_error: Option<String>,
    /// Node selected in the Hierarchy tab (index into the loaded
    /// scene's `nodes`), shown/edited in the Inspector. `None` until
    /// the user clicks a hierarchy row. The scene itself is **not**
    /// owned here (double-ownership would need cloning per frame):
    /// the host passes `&mut Option<LoadedScene>` (the single loaded
    /// slot) into [`draw_editor_ui`] alongside this state (see its
    /// docs for the borrow split). A stale index (scene replaced/
    /// shrunk) is rendered as "no selection" by the Inspector, never
    /// panicked. [`try_replace_model`] clears it on a successful
    /// load replacement, because indices belong to the old scene.
    pub selected_node: Option<usize>,
    /// Asset-browser directory text, edited by the Assets tab's
    /// `TextEdit` and read by [`refresh_assets`]. Hosts seed it (the
    /// windowed host from the initial model's parent directory; see
    /// `main.rs`); [`EditorState::new`] leaves it empty, which the
    /// Assets tab shows alongside "No .glb or .dabiscene assets in
    /// this directory".
    pub asset_dir_text: String,
    /// `.glb`/`.dabiscene` files found by the last [`refresh_assets`]
    /// call, in [`list_asset_files`] order (file name ascending,
    /// mixed across extensions). Empty until the host (or the Assets
    /// tab's Refresh button) refreshes.
    pub asset_entries: Vec<AssetEntry>,
    /// Count of successful model-load replacements applied through
    /// [`try_replace_model`] (starts at 0, `+1` per success, wrapping
    /// at `u64::MAX` rather than panicking). The windowed host watches
    /// it — alongside the yaw/pitch bits — to re-render the viewport
    /// texture after an Assets-tab click swaps the loaded scene.
    pub model_generation: u64,
    /// Dock layout (tabs/splits/windows), mutated by `egui_dock` while
    /// [`draw_editor_ui`] runs. Starts as [`initial_dock_state`]; a
    /// tab the user closes is removed here and cannot be reopened in
    /// v1 (no reopen UI; restart restores all four tabs).
    pub dock_state: egui_dock::DockState<EditorTab>,
    /// Animation transport state (clip selection + play/pause + time
    /// in seconds); advanced per frame by [`advance_playback`] from
    /// `draw_editor_ui` using egui's `predicted_dt`.
    pub playback: PlaybackState,
    /// Keyboard input state for viewport orbit (see
    /// [`default_editor_map`] / [`apply_keyboard_orbit`]). The
    /// windowed host feeds translated winit events into it from its
    /// events closure (between presented frames);
    /// [`draw_editor_ui`] consumes it once per presented frame and
    /// then calls `begin_frame` to close that frame's edge sets.
    /// Pure UI-boundary state, like the rest of this struct: no
    /// window/GPU handles live here.
    pub input: InputState,
}

/// Animation playback transport state. Pure data (seconds + indices);
/// the scene's clips live in the loaded [`CanonicalScene`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct PlaybackState {
    /// Whether time advances automatically (looping, see
    /// [`advance_playback`]). Starts paused.
    pub playing: bool,
    /// Current time in seconds within the active clip.
    pub time: f32,
    /// Index into the loaded scene's `animations`; clamped to range
    /// at every use site (see [`active_clip`]).
    pub clip_index: usize,
}

impl Default for EditorState {
    fn default() -> Self {
        Self::new()
    }
}

/// Clamp one color component to 0..=1. `NaN` (e.g. typed into a slider
/// text field) becomes `0.0` — documented behavior, tested below.
/// Infinities clamp to the nearest bound via `f32::clamp`.
fn clamped_component(component: f32) -> f32 {
    if component.is_nan() {
        0.0
    } else {
        component.clamp(0.0, 1.0)
    }
}

impl EditorState {
    /// Fresh state: platform default clear color, no frames yet,
    /// adapter info shown, default orbit angles, no load error.
    #[must_use]
    pub fn new() -> Self {
        Self {
            clear_color: DEFAULT_CLEAR_COLOR,
            frame_count: 0,
            show_adapter_info: true,
            yaw: DEFAULT_YAW,
            pitch: DEFAULT_PITCH,
            load_error: None,
            last_saved_path: None,
            save_error: None,
            selected_node: None,
            asset_dir_text: String::new(),
            asset_entries: Vec::new(),
            model_generation: 0,
            dock_state: initial_dock_state(),
            playback: PlaybackState::default(),
            input: InputState::new(default_editor_map()),
        }
    }

    /// Clamp every clear-color component into 0..=1 (`NaN` → `0.0`).
    pub fn clamp_clear_color(&mut self) {
        for component in &mut self.clear_color {
            *component = clamped_component(*component);
        }
    }

    /// Restore the default clear color (the "Reset clear color"
    /// button calls exactly this).
    pub fn reset_clear_color(&mut self) {
        self.clear_color = DEFAULT_CLEAR_COLOR;
    }

    /// The clear color as a `wgpu::Color` with alpha 1.0. Components
    /// are clamped on a copy (same rule as [`Self::clamp_clear_color`])
    /// so an out-of-range value can never reach the clear pass.
    #[must_use]
    pub fn wgpu_clear_color(&self) -> wgpu::Color {
        wgpu::Color {
            r: f64::from(clamped_component(self.clear_color[0])),
            g: f64::from(clamped_component(self.clear_color[1])),
            b: f64::from(clamped_component(self.clear_color[2])),
            a: 1.0,
        }
    }
}

/// Apply a drag delta (egui points) to the viewport orbit angles.
///
/// `yaw += dx * 0.01`, wrapped into `[-π, π)` via
/// `rem_euclid(2π)` after a `+π` shift (so `+π` maps to the equivalent
/// `-π`; both are in the documented range). `pitch` becomes
/// `(pitch + dy * 0.01)` clamped to `[-1.4, 1.4]` ([`PITCH_LIMIT`]).
/// Pure: no GPU/UI access; unit-tested for clamp bounds and yaw wrap.
pub fn apply_orbit_drag(state: &mut EditorState, dx: f32, dy: f32) {
    let two_pi = core::f32::consts::TAU;
    let pi = core::f32::consts::PI;
    state.yaw = (state.yaw + dx * 0.01 + pi).rem_euclid(two_pi) - pi;
    state.pitch = (state.pitch + dy * 0.01).clamp(-PITCH_LIMIT, PITCH_LIMIT);
}

/// Per-frame keyboard-orbit step in drag-pixel equivalents:
/// [`apply_orbit_drag`] turns each pixel into 0.01 rad, so 3.0
/// equals 0.03 rad per presented frame while a key is held
/// (frame-rate dependent by design in v1 — the editor repaints
/// continuously; no `dt` scaling yet).
pub const KEYBOARD_ORBIT_STEP: f32 = 3.0;

/// The editor's default keyboard map: context `"editor"` (active)
/// with `orbit_left` bound to the `ArrowLeft` and `A` keys,
/// `orbit_right` to `ArrowRight` and `D`, `orbit_up` to `ArrowUp`
/// and `W`, `orbit_down` to `ArrowDown` and `S`, and `reset_view`
/// to `R`. Physical keys ([`dabi_input::KeyCode`]) are
/// layout-independent positions, so WASD means the W/A/S/D
/// *positions* on any layout.
///
/// # Panics
/// Panics if a static binding fails on the fresh map — impossible
/// by construction (see the `expect` comments in the body); a
/// panic here means this function's own invariant broke.
#[must_use]
pub fn default_editor_map() -> InputMap {
    let mut map = InputMap::new();
    // These binds are infallible by construction (fresh map, a
    // just-created context, distinct controls per action), so an
    // `expect` here can only fire if this fn itself is broken —
    // preferable to a silently missing binding.
    let ctx = map
        .add_context("editor")
        .expect("fresh map: editor context is new");
    let key = |code: dabi_input::KeyCode| Control::Key(code);
    for (action, code) in [
        ("orbit_left", dabi_input::KeyCode::ArrowLeft),
        ("orbit_left", dabi_input::KeyCode::A),
        ("orbit_right", dabi_input::KeyCode::ArrowRight),
        ("orbit_right", dabi_input::KeyCode::D),
        ("orbit_up", dabi_input::KeyCode::ArrowUp),
        ("orbit_up", dabi_input::KeyCode::W),
        ("orbit_down", dabi_input::KeyCode::ArrowDown),
        ("orbit_down", dabi_input::KeyCode::S),
        ("reset_view", dabi_input::KeyCode::R),
    ] {
        map.bind(ctx, action, key(code))
            .expect("fresh map: static editor bindings do not conflict");
    }
    map.set_active_context("editor")
        .expect("editor context was just created");
    map
}

/// Apply one presented frame of keyboard orbit to `state`'s
/// yaw/pitch: held `orbit_left`/`orbit_right`/`orbit_up`/
/// `orbit_down` actions move the angles by
/// [`KEYBOARD_ORBIT_STEP`] drag-pixel equivalents (0.03 rad) each
/// through [`apply_orbit_drag`] (so yaw wrap and pitch clamp are
/// shared with drag orbit); a `reset_view` just-pressed edge then
/// restores [`DEFAULT_YAW`]/[`DEFAULT_PITCH`] (reset wins over a
/// same-frame held orbit key).
///
/// Frame lifecycle: this consumes edges accumulated since the last
/// presented frame (hosts feed translated events between draws and
/// [`draw_editor_ui`] calls this once per frame). The *caller*
/// closes the frame with `state.input.begin_frame()` afterwards —
/// [`draw_editor_ui`] does exactly that — so `reset_view` fires
/// once per physical press, not once per frame while held.
pub fn apply_keyboard_orbit(state: &mut EditorState) {
    let mut dx = 0.0_f32;
    let mut dy = 0.0_f32;
    if state.input.is_down("orbit_left") {
        dx -= KEYBOARD_ORBIT_STEP;
    }
    if state.input.is_down("orbit_right") {
        dx += KEYBOARD_ORBIT_STEP;
    }
    if state.input.is_down("orbit_up") {
        dy += KEYBOARD_ORBIT_STEP;
    }
    if state.input.is_down("orbit_down") {
        dy -= KEYBOARD_ORBIT_STEP;
    }
    if dx != 0.0 || dy != 0.0 {
        apply_orbit_drag(state, dx, dy);
    }
    if state.input.just_pressed("reset_view") {
        state.yaw = DEFAULT_YAW;
        state.pitch = DEFAULT_PITCH;
    }
}

/// Bounds-centred orbit fit shared by [`orbit_mvp`] (mesh-local
/// bounds) and [`viewport_mvp`] (world bounds): centre the given
/// bounds, scale the largest extent (floored at `1e-6`) to `1.4`,
/// rotate YXZ `(yaw, pitch, 0)`, then place the result in front of a
/// perspective camera (`view` translates `z` by `-2.4`;
/// `perspective_rh` 45° vertical FOV, near `0.1`, far `10.0`).
/// Expands to `P * T(0,0,-2.4) * R_yxz * S * T(-centre)`.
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

/// Fit `mesh` into view for the given orbit angles, mirroring the
/// sample `fit_mvp` formula (`samples/asset_gallery`): centre the
/// mesh bounds at the origin, scale the largest extent (floored at
/// `1e-6`) to `1.4`, rotate YXZ `(yaw, pitch, 0)`, then place it in
/// front of a perspective camera (`view` translates `z` by `-2.4`;
/// `perspective_rh` 45° vertical FOV, near `0.1`, far `10.0`).
///
/// This is the mesh-local fit only: no node transform is applied.
/// [`viewport_mvp`] is the hierarchy-aware generalization the
/// viewport actually uses (identical when the mesh node's world
/// matrix is the identity).
///
/// `aspect` is width/height and must be positive/finite (callers pass
/// `1.0` for square targets or `width/height` for the viewport).
#[must_use]
pub fn orbit_mvp(mesh: &MeshData, yaw: f32, pitch: f32, aspect: f32) -> Mat4 {
    orbit_mvp_bounds(mesh.bounds_min, mesh.bounds_max, yaw, pitch, aspect)
}

/// The local `T * R * S` matrix of one node (scale first, then
/// rotation, then translation), via
/// [`Transform3::to_matrix`](dabi_math::Transform3::to_matrix).
///
/// The stored quaternion `(x, y, z, w)` is normalized defensively
/// (glTF importers emit unit quaternions, but a slightly drifted one
/// must not scale the view). A zero-length, near-zero
/// (`length² ≤ 1e-12`), or non-finite quaternion falls back to the
/// identity rotation instead of normalizing garbage — documented
/// and unit-tested.
#[must_use]
pub fn node_local_matrix(node: &NodeData) -> Mat4 {
    trs_matrix(node.translation, node.rotation_xyzw, node.scale)
}

/// Build the local `T * R * S` matrix from raw TRS components: the
/// stored quaternion `(x, y, z, w)` is normalized defensively (see
/// [`node_local_matrix`]); a zero-length/near-zero/non-finite
/// quaternion falls back to the identity rotation. Shared by the
/// static pose and the animated ([`posed_local_matrices`]) path so
/// both normalize identically.
fn trs_matrix(translation: [f32; 3], rotation_xyzw: [f32; 4], scale: [f32; 3]) -> Mat4 {
    let raw = Quat::from_xyzw(
        rotation_xyzw[0],
        rotation_xyzw[1],
        rotation_xyzw[2],
        rotation_xyzw[3],
    );
    let length_squared = raw.length_squared();
    let rotation = if length_squared.is_finite() && length_squared > 1e-12 {
        raw.normalize()
    } else {
        Quat::IDENTITY
    };
    Transform3 {
        translation: Vec3::from(translation),
        rotation,
        scale: Vec3::from(scale),
    }
    .to_matrix()
}

/// Index of the first node (in scene node order) referencing
/// `mesh_index`, or `None` when no node does. This first-match rule
/// is the viewport's documented mesh-node selection: a mesh bound by
/// several nodes renders through the first one only.
#[must_use]
pub fn find_mesh_node(scene: &CanonicalScene, mesh_index: usize) -> Option<usize> {
    scene
        .nodes
        .iter()
        .position(|node| node.mesh == Some(mesh_index))
}

/// World matrix of `node_idx`: the root-first composition of the
/// local matrices along its ancestor chain,
/// `world = local(root) * … * local(node)` (column-vector
/// convention: the node's own local applies first to its points).
///
/// Parent map: built by scanning parents in node-index order; the
/// **first** parent wins for a child listed under several parents
/// (later parents are ignored). Out-of-range child indices are
/// ignored.
///
/// Cycles never loop or panic: the ancestor walk stops just before
/// revisiting a node already on the chain, so that last distinct
/// ancestor is treated as the root of the remainder (its local
/// matrix is topmost, included exactly once) and all ancestry beyond
/// the repeat is omitted. A self-loop therefore contributes its
/// local matrix exactly once.
///
/// An out-of-range `node_idx` yields [`Mat4::IDENTITY`] (documented
/// fallback: the viewport stays renderable with the mesh-local fit).
#[must_use]
pub fn node_world_matrix(scene: &CanonicalScene, node_idx: usize) -> Mat4 {
    if scene.nodes.get(node_idx).is_none() {
        return Mat4::IDENTITY;
    }
    let locals: Vec<Mat4> = scene.nodes.iter().map(node_local_matrix).collect();
    world_from_locals(scene, &locals, node_idx)
}

/// Parent map of `scene`: `parent_of[child]` is the **first** parent
/// in node-index order listing that child (later parents ignored);
/// out-of-range child indices are ignored. Roots map to `None`.
fn parent_map(scene: &CanonicalScene) -> Vec<Option<usize>> {
    let mut parent_of: Vec<Option<usize>> = vec![None; scene.nodes.len()];
    for (parent_idx, node) in scene.nodes.iter().enumerate() {
        for &child in &node.children {
            if let Some(slot) = parent_of.get_mut(child)
                && slot.is_none()
            {
                *slot = Some(parent_idx);
            }
        }
    }
    parent_of
}

/// World matrix of `node` from per-node local matrices (`locals`
/// parallel to `scene.nodes`; a missing entry contributes identity):
/// the root-first composition along the ancestor chain, with the
/// same cycle rule as [`node_world_matrix`] (the walk stops just
/// before revisiting a node, so each distinct ancestor's local
/// applies exactly once) and the same out-of-range `node` identity
/// fallback. Shared by the static and posed paths.
fn world_from_locals(scene: &CanonicalScene, locals: &[Mat4], node: usize) -> Mat4 {
    if scene.nodes.get(node).is_none() {
        return Mat4::IDENTITY;
    }
    let parent_of = parent_map(scene);
    // Ancestor chain, node-first. `idx` stays in range: the start was
    // checked above and parents are only assigned in-range indices.
    let mut chain: Vec<usize> = Vec::new();
    let mut current = Some(node);
    while let Some(idx) = current {
        if chain.contains(&idx) {
            break;
        }
        chain.push(idx);
        current = parent_of[idx];
    }
    let mut world = Mat4::IDENTITY;
    for &idx in chain.iter().rev() {
        if let Some(local) = locals.get(idx) {
            world *= *local;
        }
    }
    world
}

/// Axis-aligned bounds of `mesh` transformed by `world`: all 8
/// corners of the mesh bounds are transformed and the min/max
/// recomputed (so rotations correctly grow the box).
///
/// An empty mesh (`positions.is_empty()`) yields `([0,0,0], [0,0,0])`
/// like [`MeshData::compute_bounds`] — even if stale bound values are
/// stored — because there is nothing to render. For non-empty
/// meshes the stored `bounds_min`/`bounds_max` are used as-is
/// (importer-maintained invariant; they are not recomputed here).
#[must_use]
pub fn world_bounds(mesh: &MeshData, world: Mat4) -> ([f32; 3], [f32; 3]) {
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

/// Hierarchy-aware viewport MVP: the mesh-local [`orbit_mvp`] fit
/// generalized to the mesh node's world transform,
/// `P * T(0,0,-2.4) * R_yxz(yaw, pitch) * S(fit) * T(-centre_world) * World`,
/// where `World` is [`node_world_matrix`] of the mesh node and the
/// fit centre/scale come from the *world* bounds (see
/// [`world_bounds`]), so a translated/rotated/scaled node stays
/// framed instead of drifting out of view.
///
/// `scene` must be `loaded.scene` (the host passes the same scene
/// under two borrows); the rendered mesh and its index come from
/// `loaded`. When no node references `loaded.mesh_index`, `World`
/// falls back to the identity and the result equals [`orbit_mvp`].
/// Only the static node-TRS pose is applied — animation channels
/// are not evaluated (see crate docs).
///
/// `aspect` is width/height and must be positive/finite (as in
/// [`orbit_mvp`]).
#[must_use]
pub fn viewport_mvp(
    scene: &CanonicalScene,
    loaded: &LoadedScene,
    yaw: f32,
    pitch: f32,
    aspect: f32,
) -> Mat4 {
    let world = find_mesh_node(scene, loaded.mesh_index)
        .map_or(Mat4::IDENTITY, |node| node_world_matrix(scene, node));
    let (world_min, world_max) = world_bounds(loaded.viewport_mesh(), world);
    orbit_mvp_bounds(world_min, world_max, yaw, pitch, aspect) * world
}

/// Locate the keyframe segment containing `t`: returns
/// `(segment_start, fraction)` with `fraction` in `[0, 1]`, where
/// `t` is clamped to `[times.first(), times.last()]` first (so
/// out-of-range times sample the end values). A single-key sampler
/// yields `(0, 0.0)`. Empty `times`, a non-finite `t`, or a reversed
/// (`first > last`) range yield `None`. Linear scan (v1; key counts
/// are small — documented cost, revisit if clips grow huge).
/// `times` is assumed ascending (importer-validated).
fn find_segment(times: &[f32], t: f32) -> Option<(usize, f32)> {
    let first = *times.first()?;
    let last = *times.last()?;
    if !t.is_finite()
        || first
            .partial_cmp(&last)
            .is_none_or(|order| order == core::cmp::Ordering::Greater)
    {
        return None;
    }
    if times.len() == 1 {
        return Some((0, 0.0));
    }
    let clamped = t.clamp(first, last);
    for (index, pair) in times.windows(2).enumerate() {
        if clamped < pair[1] {
            let dt = pair[1] - pair[0];
            let fraction = if dt > 0.0 {
                ((clamped - pair[0]) / dt).clamp(0.0, 1.0)
            } else {
                0.0
            };
            return Some((index, fraction));
        }
    }
    // `clamped == last` (or a non-finite interior key): the endpoint
    // of the final segment.
    Some((times.len() - 2, 1.0))
}

/// Cubic Hermite component (glTF §3.11.2 / Appendix C): with
/// `dt = t1 - t0` and normalized `u`, the value is
/// `(2u³-3u²+1)·v0 + dt·(u³-2u²+u)·m0 + (-2u³+3u²)·v1 + dt·(u³-u²)·m1`,
/// where `m0` is key `k`'s out-tangent and `m1` key `k+1`'s
/// in-tangent (tangents are per-second slopes, scaled here by `dt`).
fn hermite_component(v0: f32, m0: f32, v1: f32, m1: f32, dt: f32, u: f32) -> f32 {
    let u2 = u * u;
    let u3 = u2 * u;
    let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
    let h10 = u3 - 2.0 * u2 + u;
    let h01 = -2.0 * u3 + 3.0 * u2;
    let h11 = u3 - u2;
    h00 * v0 + dt * h10 * m0 + h01 * v1 + dt * h11 * m1
}

/// Sample a flat component list: `flat` holds `comps` components per
/// key (`3 × comps` per key for `CubicSpline`, laid out as
/// in-tangent/value/out-tangent triples per glTF). Returns `None`
/// on a count mismatch, empty `times`, or a bad segment (see
/// [`find_segment`]).
fn sample_flat(
    times: &[f32],
    interpolation: Interpolation,
    flat: &[f32],
    comps: usize,
    t: f32,
) -> Option<Vec<f32>> {
    let (index, fraction) = find_segment(times, t)?;
    let keys = times.len();
    let expected = match interpolation {
        Interpolation::CubicSpline => keys.checked_mul(3)?.checked_mul(comps)?,
        Interpolation::Step | Interpolation::Linear => keys.checked_mul(comps)?,
    };
    if comps == 0 || flat.len() != expected {
        return None;
    }
    let key_at = |key: usize| -> &[f32] {
        // Indexing is in range by the validation above (flat length
        // was checked against comps × keys for this interpolation).
        &flat[key * comps..(key + 1) * comps]
    };
    match interpolation {
        Interpolation::Step => {
            // `fraction == 1.0` only at the clamped final time.
            let key = if fraction >= 1.0 {
                (index + 1).min(keys - 1)
            } else {
                index
            };
            Some(key_at(key).to_vec())
        }
        Interpolation::Linear => {
            if keys == 1 {
                return Some(key_at(0).to_vec());
            }
            let a = key_at(index);
            let b = key_at(index + 1);
            Some(
                a.iter()
                    .zip(b)
                    .map(|(&x, &y)| x + (y - x) * fraction)
                    .collect(),
            )
        }
        Interpolation::CubicSpline => {
            if keys == 1 {
                // Value entry of the single in/value/out triple.
                return Some(flat[comps..2 * comps].to_vec());
            }
            let dt = times[index + 1] - times[index];
            let triple = |key: usize| -> (&[f32], &[f32], &[f32]) {
                let base = key * 3 * comps;
                (
                    &flat[base..base + comps],
                    &flat[base + comps..base + 2 * comps],
                    &flat[base + 2 * comps..base + 3 * comps],
                )
            };
            let (_, v0, m0) = triple(index);
            let (m1, v1, _) = triple(index + 1);
            Some(
                (0..comps)
                    .map(|c| hermite_component(v0[c], m0[c], v1[c], m1[c], dt, fraction))
                    .collect(),
            )
        }
    }
}

/// Normalize an `(x, y, z, w)` quaternion defensively: `None` for a
/// zero-length, near-zero (`length² ≤ 1e-12`), or non-finite input
/// (same rule as [`node_local_matrix`]).
fn normalized_quat(xyzw: [f32; 4]) -> Option<Quat> {
    let quat = Quat::from_xyzw(xyzw[0], xyzw[1], xyzw[2], xyzw[3]);
    let length_squared = quat.length_squared();
    if length_squared.is_finite() && length_squared > 1e-12 {
        Some(quat.normalize())
    } else {
        None
    }
}

/// Flatten `[[f32; 3]]` keyframes into the component layout
/// [`sample_flat`] consumes.
fn flatten3(values: &[[f32; 3]]) -> Vec<f32> {
    values.iter().flatten().copied().collect()
}

/// Sample a translation sampler at `time` (seconds, clamped to the
/// key range). `None` when `times` is empty, the outputs variant is
/// not [`AnimOutputs::Translation`], or the output count does not
/// match `times` (`times.len()` entries, `3 ×` for `CubicSpline`) —
/// the importer validates, but the editor stays robust on its own.
/// `LINEAR` lerps per component, `STEP` holds the segment's first
/// key, `CUBICSPLINE` applies the glTF Hermite formula.
#[must_use]
pub fn sample_translation(sampler: &AnimSampler, time: f32) -> Option<[f32; 3]> {
    let AnimOutputs::Translation(outputs) = &sampler.outputs else {
        return None;
    };
    let flat = flatten3(outputs);
    let translated = sample_flat(&sampler.times, sampler.interpolation, &flat, 3, time)?;
    Some([translated[0], translated[1], translated[2]])
}

/// Sample a scale sampler at `time`; same rules as
/// [`sample_translation`] (variant [`AnimOutputs::Scale`]).
#[must_use]
pub fn sample_scale(sampler: &AnimSampler, time: f32) -> Option<[f32; 3]> {
    let AnimOutputs::Scale(outputs) = &sampler.outputs else {
        return None;
    };
    let flat = flatten3(outputs);
    let scaled = sample_flat(&sampler.times, sampler.interpolation, &flat, 3, time)?;
    Some([scaled[0], scaled[1], scaled[2]])
}

/// Sample a rotation sampler at `time`, returning `(x, y, z, w)`.
/// `LINEAR` slerps between the normalized endpoint quaternions
/// (`Quat::slerp`, shortest arc; a non-normalizable endpoint yields
/// `None`), `STEP` holds the segment's key verbatim (pose
/// application normalizes it via [`trs_matrix`]), and
/// `CUBICSPLINE` Hermite-interpolates per component then
/// normalizes (`None` on a zero-length/non-finite result). Same
/// empty/count/variant `None` rules as [`sample_translation`]
/// (variant [`AnimOutputs::Rotation`]).
#[must_use]
pub fn sample_rotation(sampler: &AnimSampler, time: f32) -> Option<[f32; 4]> {
    let AnimOutputs::Rotation(outputs) = &sampler.outputs else {
        return None;
    };
    match sampler.interpolation {
        Interpolation::Linear => {
            let (index, fraction) = find_segment(&sampler.times, time)?;
            if outputs.len() != sampler.times.len() {
                return None;
            }
            let a = normalized_quat(outputs[index])?;
            if sampler.times.len() == 1 {
                return Some([a.x, a.y, a.z, a.w]);
            }
            let b = normalized_quat(outputs[index + 1])?;
            let slerped = a.slerp(b, fraction);
            Some([slerped.x, slerped.y, slerped.z, slerped.w])
        }
        Interpolation::Step => {
            let (index, fraction) = find_segment(&sampler.times, time)?;
            if outputs.len() != sampler.times.len() {
                return None;
            }
            let key = if fraction >= 1.0 {
                (index + 1).min(outputs.len() - 1)
            } else {
                index
            };
            Some(outputs[key])
        }
        Interpolation::CubicSpline => {
            let flat: Vec<f32> = outputs.iter().flatten().copied().collect();
            let hermite = sample_flat(&sampler.times, Interpolation::CubicSpline, &flat, 4, time)?;
            let quat = normalized_quat([hermite[0], hermite[1], hermite[2], hermite[3]])?;
            Some([quat.x, quat.y, quat.z, quat.w])
        }
    }
}

/// Sample a morph-weights sampler at `time`. The component count
/// per key is derived from the flat outputs (`len / times.len()`,
/// or `len / (3 × times.len())` for `CubicSpline`); a non-multiple
/// or empty output yields `None`, as do the usual empty-times and
/// wrong-variant ([`AnimOutputs::Weights`]) cases. Interpolation
/// matches [`sample_translation`]. Note: pose application does not
/// evaluate weights channels yet (morphs deferred) — this sampler
/// is provided for completeness/testing.
#[must_use]
pub fn sample_weights(sampler: &AnimSampler, time: f32) -> Option<Vec<f32>> {
    let AnimOutputs::Weights(outputs) = &sampler.outputs else {
        return None;
    };
    let keys = sampler.times.len();
    if keys == 0 || outputs.is_empty() {
        return None;
    }
    let divisor = match sampler.interpolation {
        Interpolation::CubicSpline => keys.checked_mul(3)?,
        Interpolation::Step | Interpolation::Linear => keys,
    };
    if outputs.len() % divisor != 0 {
        return None;
    }
    let comps = outputs.len() / divisor;
    sample_flat(&sampler.times, sampler.interpolation, outputs, comps, time)
}

/// Clip duration in seconds: the maximum last-key time across its
/// samplers (`0.0` for a clip with no sampler times).
#[must_use]
pub fn clip_duration(clip: &AnimClip) -> f32 {
    let mut duration = 0.0_f32;
    for sampler in &clip.samplers {
        if let Some(&last) = sampler.times.last() {
            duration = duration.max(last);
        }
    }
    duration
}

/// Per-node local matrices of `scene` with `clip` sampled at
/// `time` applied: each node's base TRS (from its [`NodeData`]) has
/// every channel component overwritten by that channel's sampled
/// value, in channel order (a later channel for the same
/// `(node, path)` overwrites an earlier one; glTF forbids
/// duplicates and the importer dedups first-wins, so this only
/// matters for hand-built clips). Channels targeting an
/// out-of-range node or sampler are skipped, as are `Weights`
/// channels (morph evaluation deferred) and channels whose sampler
/// samples to `None` (wrong outputs variant/count — the base
/// component is kept). This function itself does not evaluate
/// skinning: joint nodes pose as plain hierarchy nodes, and
/// [`skin_matrices`] turns the resulting locals into the GPU joint
/// matrices a skinned mesh (e.g. Fox) is drawn with.
#[must_use]
pub fn posed_local_matrices(scene: &CanonicalScene, clip: &AnimClip, time: f32) -> Vec<Mat4> {
    let mut translations: Vec<[f32; 3]> = scene.nodes.iter().map(|node| node.translation).collect();
    let mut rotations: Vec<[f32; 4]> = scene.nodes.iter().map(|node| node.rotation_xyzw).collect();
    let mut scales: Vec<[f32; 3]> = scene.nodes.iter().map(|node| node.scale).collect();
    for channel in &clip.channels {
        let Some(sampler) = clip.samplers.get(channel.sampler) else {
            continue;
        };
        match channel.path {
            AnimPath::Translation => {
                if let (Some(slot), Some(value)) = (
                    translations.get_mut(channel.target_node),
                    sample_translation(sampler, time),
                ) {
                    *slot = value;
                }
            }
            AnimPath::Rotation => {
                if let (Some(slot), Some(value)) = (
                    rotations.get_mut(channel.target_node),
                    sample_rotation(sampler, time),
                ) {
                    *slot = value;
                }
            }
            AnimPath::Scale => {
                if let (Some(slot), Some(value)) = (
                    scales.get_mut(channel.target_node),
                    sample_scale(sampler, time),
                ) {
                    *slot = value;
                }
            }
            AnimPath::Weights => {
                // Morph weights are not evaluated in this slice.
            }
        }
    }
    translations
        .iter()
        .zip(&rotations)
        .zip(&scales)
        .map(|((translation, rotation), scale)| trs_matrix(*translation, *rotation, *scale))
        .collect()
}

/// Hierarchy-aware viewport MVP with an optional animation pose —
/// the posed generalization of [`viewport_mvp`]: with `clip ==
/// None` the result is exactly [`viewport_mvp`]'s; with `Some`,
/// the mesh node's world matrix is composed from
/// [`posed_local_matrices`] at `time` (static local matrices are
/// the per-node base pose of that same computation). The fit still
/// uses the posed world bounds, so an animated node stays framed.
/// Morph evaluation is deferred; GPU skinning consumes the same
/// locals via [`skin_matrices`] (see [`viewport_skin_matrices`]).
///
/// `aspect` is width/height and must be positive/finite (as in
/// [`orbit_mvp`]).
#[must_use]
pub fn viewport_mvp_posed(
    scene: &CanonicalScene,
    loaded: &LoadedScene,
    clip: Option<&AnimClip>,
    time: f32,
    yaw: f32,
    pitch: f32,
    aspect: f32,
) -> Mat4 {
    let Some(clip) = clip else {
        return viewport_mvp(scene, loaded, yaw, pitch, aspect);
    };
    let locals = posed_local_matrices(scene, clip, time);
    let world = find_mesh_node(scene, loaded.mesh_index).map_or(Mat4::IDENTITY, |node| {
        world_from_locals(scene, &locals, node)
    });
    let (world_min, world_max) = world_bounds(loaded.viewport_mesh(), world);
    orbit_mvp_bounds(world_min, world_max, yaw, pitch, aspect) * world
}

/// Per-joint skin matrices for `skin` under the pose `pose_locals`
/// (per-node local matrices parallel to `scene.nodes`, as produced
/// by [`posed_local_matrices`] or the static [`node_local_matrix`]
/// chain), in the standard glTF mesh-node space:
///
/// `skin_matrix[j] = mesh_node_world⁻¹ · world_from_locals(joint_j) · IBM[j]`
///
/// where `IBM[j]` is `skin.inverse_bind_matrices[j]` interpreted
/// column-major via [`Mat4::from_cols_array`] (the importer stores
/// glTF MAT4 accessors verbatim column-major), and `world_from_locals`
/// composes the root-first ancestor chain. At the bind pose
/// (`pose_locals` = static locals and `mesh_node_world` = the mesh
/// node's bind world) every factor cancels to the identity for a
/// well-formed skin, so skinned-at-rest reproduces the unskinned
/// bind-pose vertices (verified on Fox in the tests below).
///
/// Defensive rules (malformed input never panics): a missing/short
/// `inverse_bind_matrices` entry contributes the identity IBM; an
/// out-of-range joint node contributes the identity world matrix
/// (the `world_from_locals` fallback); a singular
/// `mesh_node_world` (no inverse) falls back to the identity inverse
/// — callers pass `Mat4::IDENTITY` as `mesh_node_world` when no mesh
/// node is found, which likewise yields the identity inverse.
#[must_use]
pub fn skin_matrices(
    scene: &CanonicalScene,
    skin: &SkinData,
    pose_locals: &[Mat4],
    mesh_node_world: Mat4,
) -> Vec<Mat4> {
    let mesh_inverse = mesh_node_world.try_inverse().unwrap_or(Mat4::IDENTITY);
    skin.joints
        .iter()
        .enumerate()
        .map(|(joint_index, &joint_node)| {
            let inverse_bind = skin
                .inverse_bind_matrices
                .get(joint_index)
                .map_or(Mat4::IDENTITY, Mat4::from_cols_array);
            let joint_world = world_from_locals(scene, pose_locals, joint_node);
            mesh_inverse * joint_world * inverse_bind
        })
        .collect()
}

/// The skin the viewport draws `mesh` with, when skinning applies:
/// `scene.skins[0]` provided the mesh carries skinning data
/// (`mesh.has_skinning()`), else `None`.
///
/// **v1 limitation (documented):** `NodeData` has no skin reference
/// field, so the editor cannot yet resolve the skin a mesh node
/// actually references; it always uses the first skin. That is
/// exact for single-skin models (Fox has exactly one skin).
#[must_use]
pub fn viewport_active_skin<'a>(
    scene: &'a CanonicalScene,
    mesh: &MeshData,
) -> Option<&'a SkinData> {
    if mesh.has_skinning() {
        scene.skins.first()
    } else {
        None
    }
}

/// Skin matrices for the viewport mesh of `loaded`: pose locals from
/// `clip` sampled at `time` ([`posed_local_matrices`]) when a clip is
/// given, else the scene's static locals; the mesh node's world
/// matrix from those same locals ([`find_mesh_node`] →
/// `world_from_locals`, identity when no node references the mesh);
/// then [`skin_matrices`] for `skin`. Pair with a
/// [`viewport_mvp_posed`] MVP computed from the same clip/time (it
/// re-applies the mesh node's world, as the skin matrices are
/// relative to mesh-node space).
#[must_use]
pub fn viewport_skin_matrices(
    scene: &CanonicalScene,
    loaded: &LoadedScene,
    skin: &SkinData,
    clip: Option<&AnimClip>,
    time: f32,
) -> Vec<Mat4> {
    let locals: Vec<Mat4> = match clip {
        Some(clip) => posed_local_matrices(scene, clip, time),
        None => scene.nodes.iter().map(node_local_matrix).collect(),
    };
    let mesh_world = find_mesh_node(scene, loaded.mesh_index).map_or(Mat4::IDENTITY, |node| {
        world_from_locals(scene, &locals, node)
    });
    skin_matrices(scene, skin, &locals, mesh_world)
}

/// The currently selected clip of `scene` per `state`:
/// `animations[state.playback.clip_index]` with the index clamped
/// to the clip range at this use site (`None` when the scene has
/// no clips).
#[must_use]
pub fn active_clip<'a>(scene: &'a CanonicalScene, state: &EditorState) -> Option<&'a AnimClip> {
    let index = state
        .playback
        .clip_index
        .min(scene.animations.len().saturating_sub(1));
    scene.animations.get(index)
}

/// Advance the transport by `dt` seconds (the documented loop
/// transport): no-op when paused, when the scene has no clips, or
/// for a non-finite/negative `dt`. Otherwise `time += dt`, wrapping
/// modulo [`clip_duration`] when it exceeds the duration (a
/// zero-duration clip pins `time` to `0.0`).
pub fn advance_playback(state: &mut EditorState, scene: &CanonicalScene, dt: f32) {
    if !state.playback.playing || !dt.is_finite() || dt < 0.0 {
        return;
    }
    let Some(clip) = active_clip(scene, state) else {
        return;
    };
    let duration = clip_duration(clip);
    if !matches!(
        duration.partial_cmp(&0.0),
        Some(core::cmp::Ordering::Greater)
    ) {
        state.playback.time = 0.0;
        return;
    }
    state.playback.time += dt;
    if state.playback.time > duration {
        state.playback.time %= duration;
    }
    if !state.playback.time.is_finite() {
        state.playback.time = 0.0;
    }
}

/// A scene loaded for the editor: the full canonical scene (kept
/// whole so Hierarchy/Inspector operate on the real node tree, not a
/// discarded-mesh copy), the index of the first mesh the viewport
/// draws, and that mesh's resolved base color.
#[derive(Debug, Clone)]
pub struct LoadedScene {
    /// The full imported scene (nodes, meshes, materials, …).
    pub scene: CanonicalScene,
    /// Index into `scene.meshes` of the mesh the viewport renders
    /// (always `0` from [`load_scene`] / [`load_scene_file`], which
    /// error on mesh-less scenes, so this is a valid index for
    /// values they return).
    pub mesh_index: usize,
    /// Base color factor resolved from the viewport mesh's material
    /// (see [`load_scene`]).
    pub base_color: [f32; 4],
    /// Path the scene was loaded from (exactly the `path` passed to
    /// [`load_scene`] / [`load_scene_file`]). The Inspector's "Save
    /// scene" derives its sibling `.dabiscene` target from it via
    /// [`scene_save_path_for`] (the same path when the source is
    /// itself a `.dabiscene`). Manual construction (tests) must set
    /// a meaningful value when save behavior is under test; the
    /// save functions themselves never read the source file.
    pub source_path: PathBuf,
}

impl LoadedScene {
    /// The mesh the viewport renders (`scene.meshes[mesh_index]`;
    /// the invariant that this index is in range is established by
    /// the loaders' `"no meshes"` error — manual construction
    /// must uphold it).
    #[must_use]
    pub fn viewport_mesh(&self) -> &MeshData {
        &self.scene.meshes[self.mesh_index]
    }
}

/// Build a [`LoadedScene`] from an already-imported canonical
/// `scene` and its `source_path`: the rule shared by the GLB
/// ([`load_scene`]) and `.dabiscene` ([`load_scene_file`]) paths so
/// both derive identical viewport state.
///
/// `mesh_index` is 0 (the first mesh, which the viewport renders —
/// behavior identical to the former first-mesh-only loader). The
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
) -> Result<LoadedScene, String> {
    let mesh = scene.meshes.first().ok_or_else(|| "no meshes".to_owned())?;
    let base_color = mesh
        .material
        .and_then(|index| scene.materials.get(index))
        .map_or([1.0, 1.0, 1.0, 1.0], |material| material.base_color_factor);
    Ok(LoadedScene {
        scene,
        mesh_index: 0,
        base_color,
        source_path,
    })
}

/// Load `path` as a GLB scene for the editor (v1: GLB only; other
/// formats are expected to arrive as worker-converted GLB via
/// `dabi_import_worker`). For extension-based dispatch (GLB +
/// `.dabiscene`), use [`load_scene_file`].
///
/// Reads the file, imports it with [`dabi_import::import_glb`], and
/// keeps the whole canonical scene; the viewport derivations
/// (`mesh_index` 0, base color, `source_path`) come from the shared
/// `loaded_from_canonical` rule (see its docs).
///
/// Errors are strings: `read <path>: …` for I/O failures,
/// `import <path>: …` for import failures, and exactly `"no meshes"`
/// when the import produced no mesh.
pub fn load_scene(path: &Path) -> Result<LoadedScene, String> {
    let bytes = std::fs::read(path).map_err(|error| format!("read {}: {error}", path.display()))?;
    let outcome = dabi_import::import_glb(&bytes)
        .map_err(|error| format!("import {}: {error}", path.display()))?;
    loaded_from_canonical(outcome.scene, path.to_path_buf())
}

/// Load a scene file for the editor by dispatching on its extension
/// (case-insensitive), used by the Assets tab click-to-load and by
/// the hosts' initial `--model` load:
///
/// - `glb` → [`load_scene`] (GLB import via `dabi_import`; behavior
///   and error texts unchanged).
/// - `dabiscene` → `dabi_scene::load_scene` (the canonical
///   `.dabiscene` load-back of a previously saved scene), with
///   errors reported as `load <path>: …`.
/// - anything else → `Err("unsupported scene file extension: …")`.
///   That includes a missing or non-UTF-8 extension. Text `.gltf`
///   is deliberately **not** dispatched in this slice (the Assets
///   browser lists `glb`/`dabiscene` only); it can be added later by
///   routing through the `dabi_import` `.gltf` entry point.
///
/// Both supported paths funnel through the same
/// `loaded_from_canonical` rule, so `mesh_index` is 0 (erroring
/// `"no meshes"` on a mesh-less scene), the base color derives from
/// the first mesh's material (opaque white fallback), and
/// `source_path` is `path` verbatim — which is what makes an
/// Inspector save of a `.dabiscene`-loaded scene target (and
/// atomically overwrite) that same file, while a GLB-loaded scene
/// saves to its sibling `.dabiscene`. Extension dispatch happens
/// before any filesystem access, so an unsupported extension errors
/// even for a missing file.
pub fn load_scene_file(path: &Path) -> Result<LoadedScene, String> {
    let extension = path.extension().and_then(|ext| ext.to_str()).unwrap_or("");
    if extension.eq_ignore_ascii_case("glb") {
        load_scene(path)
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

/// Sibling `.dabiscene` path for a model file: the same directory and
/// file stem as `model_path`, with the extension replaced by
/// `dabiscene` (e.g. `fixtures/glb/Box.glb` → `fixtures/glb/Box.dabiscene`).
///
/// Rules (implemented by `Path::with_extension("dabiscene")`):
/// - An existing last extension is replaced (`Box.glb` →
///   `Box.dabiscene`, `archive.tar.glb` → `archive.tar.dabiscene`).
/// - With no extension, `.dabiscene` is appended (`model` →
///   `model.dabiscene`).
/// - Hidden names keep their leading dot in the stem
///   (`.hidden.glb` → `.hidden.dabiscene`; `.hidden` → `.hidden.dabiscene`).
/// - A path with no file stem at all (e.g. `/`) falls back to
///   appending `.dabiscene` to the whole path string.
///
/// Pure path computation (no filesystem access). Overwrite semantics
/// come from [`dabi_scene::save_scene`]: the save is atomic and
/// replaces any existing sibling file.
#[must_use]
pub fn scene_save_path_for(model_path: &Path) -> PathBuf {
    if model_path.file_stem().is_some() {
        model_path.with_extension("dabiscene")
    } else {
        // No file stem (root/empty/`..`-style paths): append textually.
        let mut name = model_path.as_os_str().to_owned();
        name.push(".dabiscene");
        PathBuf::from(name)
    }
}

/// Save `loaded`'s canonical scene to `path` as a `.dabiscene` file.
///
/// Delegates to [`dabi_scene::save_scene`], whose save is atomic:
/// the scene is fully serialized first, written and synced to a
/// sibling `<path>.tmp`, then renamed over `path` — an existing
/// destination is replaced wholesale and left untouched on any error
/// (POSIX rename; see `dabi_scene` crate docs for the Windows caveat).
/// The scene's additive serde fields (skins, textures, animations)
/// round-trip through the envelope, so a Fox save/load preserves its
/// 1 skin and clips (pinned by the tests below).
///
/// Only the scene is written: `loaded.mesh_index`/`base_color` are
/// viewport derivations the loader recomputes on load. Errors are the
/// `dabi_scene` error's `Display` text.
pub fn save_loaded_scene(loaded: &LoadedScene, path: &Path) -> Result<(), String> {
    dabi_scene::save_scene(path, &loaded.scene).map_err(|error| error.to_string())
}

/// Perform one Inspector "Save scene" action against `loaded`:
/// derive the sibling target with [`scene_save_path_for`] from
/// `loaded.source_path`, save with [`save_loaded_scene`], and record
/// the outcome in `state`. When `loaded.source_path` is itself a
/// `.dabiscene` (loaded via [`load_scene_file`]), the derived
/// target is that same path, so the save atomically overwrites the
/// scene's own file in place; a GLB source saves to its new sibling
/// `.dabiscene` (unchanged behavior).
///
/// - On `Ok`: `state.last_saved_path` becomes the target,
///   `state.save_error` is cleared, and `Ok(target)` is returned.
/// - On `Err`: `state.save_error` is set to the error text,
///   `state.last_saved_path` is left unchanged, and the error text is
///   returned.
///
/// Saving does not change the scene, so `model_generation` is
/// deliberately **not** bumped: the windowed host re-renders the
/// viewport keyed on that counter, and a save must not churn the
/// viewport texture. This is the exact logic the Inspector button
/// runs, factored out for headless unit tests (the button click
/// itself is egui behavior).
pub fn apply_save_action(state: &mut EditorState, loaded: &LoadedScene) -> Result<PathBuf, String> {
    let target = scene_save_path_for(&loaded.source_path);
    match save_loaded_scene(loaded, &target) {
        Ok(()) => {
            state.last_saved_path = Some(target.clone());
            state.save_error = None;
            Ok(target)
        }
        Err(error) => {
            state.save_error = Some(error.clone());
            Err(error)
        }
    }
}

/// One `.glb`/`.dabiscene` file listed by the Assets tab (see
/// [`list_asset_files`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssetEntry {
    /// Full path (`dir.join(file_name)` shape); the path
    /// [`load_scene_file`] is called with when the entry is clicked.
    pub path: PathBuf,
    /// Bare file name (e.g. `"Box.glb"`), used for sorting and labels.
    pub file_name: String,
    /// File size in bytes from metadata; `0` when metadata could not
    /// be read for a listed file (see [`list_asset_files`]).
    pub size_bytes: u64,
}

/// List the loadable asset files directly inside `dir`
/// (non-recursive), for the Assets tab: `.glb` and `.dabiscene`
/// files. Pure filesystem read: no GPU/UI access.
///
/// Rules:
/// - Files only (`Path::is_file`, which follows symlinks): a
///   directory named `x.glb`/`x.dabiscene` is ignored, as are other
///   non-files.
/// - Extension must be `glb` or `dabiscene`, case-insensitive
///   (`.GLB`/`.DABISCENE` count); non-UTF-8 extensions are skipped.
/// - Sorted by `file_name` ascending (plain `String` order, mixed
///   across extensions: e.g. `Box.dabiscene` sorts beside
///   `Box.glb`, not in a separate group).
/// - `size_bytes` comes from `std::fs::metadata`; if metadata fails
///   for a listed file (e.g. it vanished between `read_dir` and the
///   stat), the size falls back to `0` — documented, never panics.
/// - An unreadable/missing `dir` yields an empty `Vec` (documented):
///   the Assets tab then shows the directory text plus its
///   "No .glb or .dabiscene assets in this directory" label.
///   Individual unreadable directory entries are likewise skipped.
#[must_use]
pub fn list_asset_files(dir: &Path) -> Vec<AssetEntry> {
    let Ok(read_dir) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut entries = Vec::new();
    for entry in read_dir {
        let Ok(entry) = entry else {
            continue;
        };
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let is_loadable = path
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| {
                extension.eq_ignore_ascii_case("glb") || extension.eq_ignore_ascii_case("dabiscene")
            });
        if !is_loadable {
            continue;
        }
        let size_bytes = std::fs::metadata(&path).map_or(0, |metadata| metadata.len());
        entries.push(AssetEntry {
            file_name: entry.file_name().to_string_lossy().into_owned(),
            path,
            size_bytes,
        });
    }
    entries.sort_by(|a, b| a.file_name.cmp(&b.file_name));
    entries
}

/// List only the `.glb` assets directly inside `dir`
/// (non-recursive). Preserved API: a filter of [`list_asset_files`]
/// to the `glb` extension, with the same sorting/rules; the Assets
/// tab UI itself uses [`list_asset_files`] so `.dabiscene` files
/// saved beside their GLB sources appear (and load back) too.
#[must_use]
pub fn list_glb_assets(dir: &Path) -> Vec<AssetEntry> {
    list_asset_files(dir)
        .into_iter()
        .filter(|entry| {
            entry
                .path
                .extension()
                .and_then(|extension| extension.to_str())
                .is_some_and(|extension| extension.eq_ignore_ascii_case("glb"))
        })
        .collect()
}

/// Refresh `state.asset_entries` from `state.asset_dir_text`
/// (see [`list_asset_files`]): the Assets tab's Refresh button and the
/// windowed host at startup both call exactly this.
pub fn refresh_assets(state: &mut EditorState) {
    state.asset_entries = list_asset_files(Path::new(&state.asset_dir_text));
}

/// Apply one Assets-tab load attempt to the single loaded slot.
///
/// On `Ok(new_loaded)`: the slot is **replaced** (`*slot = Some(...)`),
/// `selected_node` is cleared (its index belonged to the old scene),
/// `model_generation` increments by 1 (wrapping at `u64::MAX`), and
/// any previous `load_error`, `save_error`, and `last_saved_path` are
/// cleared (they described the old scene) — the windowed host's
/// viewport-texture refresh keys off that generation bump.
///
/// On `Err(error)`: the previous scene in the slot is **retained**
/// untouched (and `selected_node`/`model_generation` stay as they
/// were); only `load_error` is set to the error text, which the
/// Viewport and Assets tabs both show. Pure logic over the slot +
/// state, factored out of the tab so it is unit-testable headlessly.
pub fn try_replace_model(
    state: &mut EditorState,
    slot: &mut Option<LoadedScene>,
    result: Result<LoadedScene, String>,
) {
    match result {
        Ok(new_loaded) => {
            *slot = Some(new_loaded);
            state.selected_node = None;
            state.model_generation = state.model_generation.wrapping_add(1);
            state.load_error = None;
            state.save_error = None;
            state.last_saved_path = None;
        }
        Err(error) => {
            state.load_error = Some(error);
        }
    }
}

/// Maximum depth the Hierarchy tab expands (roots are depth 0).
/// Defensive bound for malformed/cyclic node graphs: nodes at this
/// depth render as leaves (their children are not expanded).
pub const HIERARCHY_MAX_DEPTH: usize = 64;

/// Root node indices of `nodes`: every index that does not appear in
/// any node's `children` list, in source order. Out-of-range child
/// indices are ignored (defensive; importers validate). A pure cycle
/// (every node is somebody's child) yields an empty root list.
#[must_use]
pub fn hierarchy_roots(nodes: &[NodeData]) -> Vec<usize> {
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

/// Pre-order `(node_index, depth)` flattening of the node tree rooted
/// at [`hierarchy_roots`], for tests and non-UI consumers (the
/// Hierarchy tab walks the same shape recursively so it can show
/// cycle/missing markers that a flat list cannot).
///
/// Rules (all defensive; importers validate, the editor must not
/// panic on a malformed scene):
/// - A node at `depth == max_depth` is emitted but its children are
///   not expanded (`max_depth == 0` emits only roots).
/// - Shared children (a node listed under several parents, a
///   "diamond") are tree-unfolded: they appear once per parent path.
/// - Cycle back-edges (a child already on the current ancestor path)
///   are omitted — the walk always terminates. A cycle component
///   unreachable from any root is likewise omitted (a pure cycle has
///   no roots, so the result is empty).
/// - Out-of-range child indices are skipped.
#[must_use]
pub fn flatten_hierarchy(nodes: &[NodeData], max_depth: usize) -> Vec<(usize, usize)> {
    let mut flattened = Vec::new();
    let mut path: Vec<usize> = Vec::new();
    for root in hierarchy_roots(nodes) {
        flatten_hierarchy_into(nodes, root, 0, max_depth, &mut path, &mut flattened);
    }
    flattened
}

/// Recursive worker for [`flatten_hierarchy`]; `path` is the current
/// ancestor chain (pushed/popped around the child walk) and doubles
/// as the cycle guard.
fn flatten_hierarchy_into(
    nodes: &[NodeData],
    index: usize,
    depth: usize,
    max_depth: usize,
    path: &mut Vec<usize>,
    flattened: &mut Vec<(usize, usize)>,
) {
    let Some(node) = nodes.get(index) else {
        return;
    };
    if path.contains(&index) {
        return;
    }
    flattened.push((index, depth));
    if depth >= max_depth {
        return;
    }
    path.push(index);
    for &child in &node.children {
        flatten_hierarchy_into(nodes, child, depth + 1, max_depth, path, flattened);
    }
    path.pop();
}

/// Per-frame viewer handed to `egui_dock`: tab content mutates
/// [`Self::state`] while the dock layout itself lives in
/// [`EditorState::dock_state`] (see [`draw_editor_ui`] for how the
/// overlapping borrows are resolved). Built fresh each frame inside
/// [`draw_editor_ui`]; `adapter_summary` is cloned from the host's
/// `&str` parameter per frame (acceptable v1 cost: one short string).
///
/// Ownership/borrow design for the scene: the single loaded slot
/// (`Option<LoadedScene>`, whole scene + viewport mesh index + base
/// color) is owned by the **host** (`main.rs`'s inner struct,
/// alongside — not inside — `EditorState`), and [`draw_editor_ui`]
/// passes `&mut Option<LoadedScene>` through this viewer per frame.
/// Holding the whole slot (not just `&mut CanonicalScene`) is what
/// lets the Assets tab *replace* the loaded model on click via
/// [`try_replace_model`]. `state` and `loaded` are disjoint fields,
/// so tab code can destructure `self`
/// (`let Self { state, loaded, .. }`) and hand
/// `&loaded.scene.nodes` plus `&mut state.selected_node` to the
/// hierarchy walker, or copy `selected_node` (a `Copy` index) before
/// borrowing `loaded` mutably for Inspector edits — no clone of mesh
/// or scene data is needed per frame.
pub struct EditorViewer<'a> {
    /// Editor state mutated by tab content (sliders, orbit, reset,
    /// asset directory/entries, load errors, generation counter).
    pub state: &'a mut EditorState,
    /// The single loaded-scene slot read/edited by Hierarchy +
    /// Inspector and replaced by Assets (`None` when no model loaded
    /// — tabs then show a label, and a failed Assets load keeps the
    /// previous value untouched).
    pub loaded: &'a mut Option<LoadedScene>,
    /// Real adapter summary from `dabi_platform`'s report, owned for
    /// the frame (see type docs).
    pub adapter_summary: String,
    /// Registered viewport texture, when the host has one.
    pub viewport_texture: Option<egui::TextureId>,
}

/// Display label for a node: its name, or `#<index>` when unnamed
/// (or out of range, for the defensive markers below).
fn node_display_label(nodes: &[NodeData], index: usize) -> String {
    match nodes.get(index) {
        Some(node) if !node.name.is_empty() => node.name.clone(),
        _ => format!("#{index}"),
    }
}

/// Draw the Hierarchy tab content: one recursive row per node under
/// each root (see [`hierarchy_roots`]). Renders defensively — never
/// panics on out-of-range children, cycles, or deep graphs.
fn draw_hierarchy_tab(ui: &mut egui::Ui, nodes: &[NodeData], selected: &mut Option<usize>) {
    if nodes.is_empty() {
        ui.label("No scene loaded");
        return;
    }
    let roots = hierarchy_roots(nodes);
    if roots.is_empty() {
        ui.label("No root nodes (cycle?)");
        return;
    }
    egui::ScrollArea::vertical().show(ui, |ui| {
        let mut path: Vec<usize> = Vec::new();
        for root in roots {
            render_hierarchy_node(ui, nodes, root, 0, &mut path, selected);
        }
    });
}

/// Draw one hierarchy row (and, for parents, its collapsing subtree).
///
/// Selection: leaf rows are `selectable_label`s (selected state shown
/// by egui); parent rows are collapsing headers whose click both
/// toggles the subtree and selects (selected parents render strong).
/// The header `id_salt` encodes the ancestor path + this index, so a
/// shared child unfolded under several parents gets a distinct
/// collapse state per tree position. `path` is the ancestor chain:
/// a child already on it renders as a disabled "(cycle)" label, an
/// out-of-range child as "(missing child #n)", and at
/// [`HIERARCHY_MAX_DEPTH`] the row is a leaf (children not expanded).
fn render_hierarchy_node(
    ui: &mut egui::Ui,
    nodes: &[NodeData],
    index: usize,
    depth: usize,
    path: &mut Vec<usize>,
    selected: &mut Option<usize>,
) {
    let Some(node) = nodes.get(index) else {
        ui.add_enabled(false, egui::Label::new(format!("(missing child #{index})")));
        return;
    };
    if path.contains(&index) {
        ui.add_enabled(
            false,
            egui::Label::new(format!("(cycle) {}", node_display_label(nodes, index))),
        );
        return;
    }
    let label = node_display_label(nodes, index);
    let is_selected = *selected == Some(index);
    if node.children.is_empty() || depth >= HIERARCHY_MAX_DEPTH {
        if ui.selectable_label(is_selected, label).clicked() {
            *selected = Some(index);
        }
        return;
    }
    let header_text = if is_selected {
        egui::RichText::new(label).strong()
    } else {
        egui::RichText::new(label)
    };
    let id_salt = format!("dabi_hierarchy:{path:?}>{index}");
    path.push(index);
    let response = egui::CollapsingHeader::new(header_text)
        .id_salt(id_salt)
        .default_open(true)
        .show(ui, |ui| {
            for &child in &nodes[index].children {
                render_hierarchy_node(ui, nodes, child, depth + 1, path, selected);
            }
        });
    path.pop();
    if response.header_response.clicked() {
        *selected = Some(index);
    }
}

/// Draw the Inspector's selected-node section: name/mesh labels,
/// read-only rotation/scale labels, and translation sliders bound
/// **directly** to `scene.nodes[index].translation` (the edit is the
/// real scene data; showing another frame reads the new values back).
/// A stale `index` (scene replaced since selection) falls back to
/// the "select a node" label instead of panicking.
fn draw_selected_node_inspector(ui: &mut egui::Ui, scene: &mut CanonicalScene, index: usize) {
    let Some(node) = scene.nodes.get_mut(index) else {
        ui.label("Select a node in Hierarchy");
        return;
    };
    let name = if node.name.is_empty() {
        format!("#{index}")
    } else {
        node.name.clone()
    };
    ui.label(format!("Node: {name} ({index})"));
    match node.mesh {
        Some(mesh) => {
            ui.label(format!("mesh: {mesh}"));
        }
        None => {
            ui.label("mesh: —");
        }
    }
    ui.label(format!("rotation (xyzw): {:?}", node.rotation_xyzw));
    ui.label(format!("scale: {:?}", node.scale));
    ui.label("translation (editable):");
    for (label, component) in ["translation X", "translation Y", "translation Z"]
        .into_iter()
        .zip(&mut node.translation)
    {
        // Base range -10..=10, extended to include the current value
        // so merely viewing a node whose translation lies outside it
        // (e.g. Fox bone offsets ~42) never clamps real data.
        let lo = (-10.0f32).min(*component);
        let hi = 10.0f32.max(*component);
        ui.add(egui::Slider::new(component, lo..=hi).text(label));
    }
    ui.label(
        "rotation/scale editing deferred (quaternion UI); \
         translation edits apply in the viewport via the mesh node's \
         world matrix (mesh-node animation applies; skinned meshes \
         use GPU skinning in the viewport)",
    );
}

/// Display label for clip `index`: its name, or `#<index>` when
/// unnamed (the `BoxAnimated` clip is unnamed upstream).
fn clip_display_label(clip: &AnimClip, index: usize) -> String {
    if clip.name.is_empty() {
        format!("#{index}")
    } else {
        clip.name.clone()
    }
}

/// Draw the Viewport tab's animation transport: clip selector
/// (selecting resets `time` to 0), Play/Pause toggle, time slider
/// (only for a positive-duration clip), and a formatted time
/// label. `scene.animations` must be non-empty (caller checks);
/// `playback.clip_index` is clamped to range here at the use site.
fn draw_transport(ui: &mut egui::Ui, scene: &CanonicalScene, playback: &mut PlaybackState) {
    let last = scene.animations.len() - 1;
    playback.clip_index = playback.clip_index.min(last);
    let duration = clip_duration(&scene.animations[playback.clip_index]);
    ui.horizontal(|ui| {
        let selected =
            clip_display_label(&scene.animations[playback.clip_index], playback.clip_index);
        egui::ComboBox::from_id_salt("anim_clip")
            .selected_text(selected)
            .show_ui(ui, |ui| {
                for (index, clip) in scene.animations.iter().enumerate() {
                    let label = clip_display_label(clip, index);
                    if ui
                        .selectable_label(playback.clip_index == index, label)
                        .clicked()
                    {
                        playback.clip_index = index;
                        playback.time = 0.0;
                    }
                }
            });
        let play_label = if playback.playing { "Pause" } else { "Play" };
        if ui.button(play_label).clicked() {
            playback.playing = !playback.playing;
        }
        if duration > 0.0 {
            ui.add(egui::Slider::new(
                &mut playback.time,
                0.0..=duration.max(0.001),
            ));
        }
        ui.label(format!("{:.2} s", playback.time));
    });
}

impl EditorViewer<'_> {
    /// Draw the Viewport tab: load error, animation transport (when
    /// a model is loaded), skinning-limitation note, then the
    /// viewport image with drag-to-orbit (or the unavailable label).
    fn draw_viewport_tab(&mut self, ui: &mut egui::Ui) {
        // Disjoint field split: transport reads the loaded scene's
        // clips while writing `state.playback`.
        let Self {
            state,
            loaded,
            viewport_texture,
            ..
        } = self;
        if let Some(error) = &state.load_error {
            ui.label(egui::RichText::new(error.clone()).color(egui::Color32::RED));
        }
        if let Some(loaded) = loaded.as_ref() {
            if loaded.scene.animations.is_empty() {
                ui.label("No animation clips in this model");
            } else {
                draw_transport(ui, &loaded.scene, &mut state.playback);
            }
            // Skinning status line: the GPU-skinning note only when
            // the viewport mesh will actually take the skinned path
            // (skinning data + a scene skin; see
            // `viewport_active_skin`); the historical limitation
            // note otherwise, and only when clips exist at all.
            // Mesh lookup goes through `.get` (never `viewport_mesh`)
            // so a hand-built scene with no meshes cannot panic the
            // tab.
            let mesh_is_skinned = loaded
                .scene
                .meshes
                .get(loaded.mesh_index)
                .is_some_and(MeshData::has_skinning);
            if mesh_is_skinned && !loaded.scene.skins.is_empty() {
                ui.label("Skinned mesh: GPU skinning active (clip pose)");
            } else if !loaded.scene.animations.is_empty() {
                ui.label("Skinning not evaluated; mesh-node animation only");
            }
        }
        match *viewport_texture {
            Some(id) => {
                let response = ui.add(
                    egui::Image::new((id, egui::vec2(480.0, 360.0))).sense(egui::Sense::drag()),
                );
                let delta = response.drag_delta();
                if delta != egui::Vec2::ZERO {
                    apply_orbit_drag(state, delta.x, delta.y);
                }
            }
            None => {
                ui.label("Viewport texture unavailable");
            }
        }
    }

    /// Draw the Inspector tab: heading, adapter summary, clear-color
    /// sliders + reset, frame counter, the save-scene section
    /// (target label + "Save scene (.dabiscene)" button via
    /// [`apply_save_action`], last-saved label, red save-error label;
    /// "No scene loaded" with no button when the slot is empty), and
    /// the selected node's editable translation section.
    fn draw_inspector_tab(&mut self, ui: &mut egui::Ui) {
        ui.heading("Dabi Studio — Phase 3 shell");
        if self.state.show_adapter_info {
            ui.label(self.adapter_summary.as_str());
        }
        ui.separator();
        ui.add(egui::Slider::new(&mut self.state.clear_color[0], 0.0..=1.0).text("clear R"));
        ui.add(egui::Slider::new(&mut self.state.clear_color[1], 0.0..=1.0).text("clear G"));
        ui.add(egui::Slider::new(&mut self.state.clear_color[2], 0.0..=1.0).text("clear B"));
        self.state.clamp_clear_color();
        if ui.button("Reset clear color").clicked() {
            self.state.reset_clear_color();
        }
        ui.label(format!("frame: {}", self.state.frame_count));
        ui.separator();
        // Save-scene section. Disjoint field split:
        // `apply_save_action` needs `&mut state` plus `&loaded` at
        // once (button click → save the loaded scene to its sibling
        // `.dabiscene`), which the two viewer fields allow with no
        // clone.
        {
            let Self { state, loaded, .. } = self;
            match loaded.as_ref() {
                Some(loaded_scene) => {
                    let target = scene_save_path_for(&loaded_scene.source_path);
                    ui.label(format!("Save target: {}", target.display()));
                    if ui.button("Save scene (.dabiscene)").clicked() {
                        // Outcome is recorded in `state`
                        // (last_saved_path / save_error) and rendered
                        // below; the return value is the same
                        // information, kept out of the UI handler.
                        let _saved = apply_save_action(state, loaded_scene);
                    }
                }
                None => {
                    ui.label("No scene loaded");
                }
            }
            if let Some(saved) = &state.last_saved_path {
                ui.label(format!("Last saved: {}", saved.display()));
            }
            if let Some(error) = &state.save_error {
                ui.label(
                    egui::RichText::new(format!("Save failed: {error}")).color(egui::Color32::RED),
                );
            }
        }
        ui.separator();
        // `selected_node` is a Copy index: copy it out first, then
        // borrow the loaded slot mutably for the edit below (no
        // simultaneous state+loaded borrow needed).
        let selected = self.state.selected_node;
        match (selected, self.loaded.as_mut()) {
            (Some(index), Some(loaded)) => {
                draw_selected_node_inspector(ui, &mut loaded.scene, index);
            }
            _ => {
                ui.label("Select a node in Hierarchy");
            }
        }
    }
}

impl egui_dock::TabViewer for EditorViewer<'_> {
    type Tab = EditorTab;

    fn id(&mut self, tab: &mut Self::Tab) -> egui::Id {
        // `Id::unique` is egui 0.38's non-deprecated replacement for
        // `Id::new` (deterministic hash of the source, stable across
        // frames for the same tab).
        egui::Id::unique(*tab)
    }

    fn title(&mut self, tab: &mut Self::Tab) -> egui::WidgetText {
        match *tab {
            EditorTab::Viewport => "Viewport".into(),
            EditorTab::Hierarchy => "Hierarchy".into(),
            EditorTab::Inspector => "Inspector".into(),
            EditorTab::Assets => "Assets".into(),
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, tab: &mut Self::Tab) {
        match *tab {
            EditorTab::Viewport => {
                self.draw_viewport_tab(ui);
            }
            EditorTab::Hierarchy => {
                // Disjoint field split: the walker reads
                // `loaded.scene.nodes` (via `loaded.as_ref()`) while
                // writing the selection into `state` — the two viewer
                // fields are disjoint, so both borrows coexist.
                let Self { state, loaded, .. } = self;
                match loaded.as_ref() {
                    Some(loaded) => {
                        draw_hierarchy_tab(ui, &loaded.scene.nodes, &mut state.selected_node);
                    }
                    None => {
                        ui.label("No scene loaded");
                    }
                }
            }
            EditorTab::Inspector => {
                self.draw_inspector_tab(ui);
            }
            EditorTab::Assets => {
                // Disjoint field split: `state` (dir text, entries,
                // errors, generation) and `loaded` (the slot a click
                // replaces) are borrowed side by side; the clicked
                // path is copied out of the entry list first, so the
                // load + `try_replace_model` below run after the
                // entries borrow has ended.
                let Self { state, loaded, .. } = self;
                ui.add(
                    egui::TextEdit::singleline(&mut state.asset_dir_text)
                        .hint_text("directory with .glb / .dabiscene files"),
                );
                if ui.button("Refresh").clicked() {
                    refresh_assets(state);
                }
                ui.label(format!("Directory: {}", state.asset_dir_text));
                if let Some(error) = &state.load_error {
                    ui.label(egui::RichText::new(error.clone()).color(egui::Color32::RED));
                }
                if state.asset_entries.is_empty() {
                    ui.label("No .glb or .dabiscene assets in this directory");
                } else {
                    let mut clicked_path: Option<PathBuf> = None;
                    for entry in &state.asset_entries {
                        let label = format!("{} ({} bytes)", entry.file_name, entry.size_bytes);
                        if ui.selectable_label(false, label).clicked() {
                            clicked_path = Some(entry.path.clone());
                        }
                    }
                    if let Some(path) = clicked_path {
                        let result = load_scene_file(&path);
                        try_replace_model(state, loaded, result);
                    }
                }
            }
        }
    }

    /// `egui_dock` 0.23's close hook (there is no `clear()` method in
    /// this version's `TabViewer` trait — source
    /// `widgets/tab_viewer.rs`): accept the close, so the tab is
    /// removed from the dock state. No state cleanup is needed (tab
    /// content is stateless views over [`EditorViewer::state`]), and
    /// no reopen UI exists in v1 (crate-docs limitation).
    fn on_close(
        &mut self,
        _tab: &mut Self::Tab,
    ) -> egui_dock::widgets::tab_viewer::OnCloseResponse {
        egui_dock::widgets::tab_viewer::OnCloseResponse::Close
    }
}

/// Draw the Phase-3 shell UI for one frame as a `egui_dock` dock area
/// with the four [`EditorTab`] tabs (see [`EditorViewer`] for tab
/// content). `loaded` is the host-owned single loaded slot
/// (`None` when no model loaded or in contexts without one):
/// Hierarchy reads its scene's node tree, Inspector edits the
/// selected node's translation through it, and Assets replaces it on
/// a successful click-load ([`try_replace_model`]) — passed per frame
/// so no scene clone is taken and the `EditorState` stays pure UI
/// state (hosts that own both fields of an inner struct split the
/// borrows there; see [`EditorViewer`]).
/// The dock id is set explicitly to
/// `Id::unique("dabi_main_dock")` — a deterministic hash stable
/// across frames — rather than relying on `DockArea::new`'s default
/// `Id::unique("egui_dock::DockArea")`, keeping this area's identity
/// distinct if a second dock area ever appears.
/// Calls `ctx.request_repaint()` (busy-repaint v1, see crate docs) and
/// clamps `state.clear_color` before returning — the clamp runs
/// whether or not the Inspector tab is the active one this frame, so
/// slider sanitization is never skipped for a hidden Inspector.
///
/// Must be called from a `Context::run_pass` callback (see crate docs
/// for the host contract).
pub fn draw_editor_ui(
    ctx: &egui::Context,
    state: &mut EditorState,
    loaded: &mut Option<LoadedScene>,
    adapter_summary: &str,
    viewport_texture: Option<egui::TextureId>,
) {
    // Advance animation playback before rendering content so the
    // transport labels/slider show the new time this frame. The
    // windowed host's viewport texture refresh uses the state
    // snapshot at frame start (pre-UI advance), so the posed
    // texture follows one frame later (documented 1-frame lag).
    let dt = ctx.input(|input| input.predicted_dt);
    if let Some(loaded) = loaded.as_ref() {
        advance_playback(state, &loaded.scene, dt);
    }
    // Keyboard orbit before the viewport tab renders below: events
    // fed between presented frames (windowed host's events closure)
    // take effect in this frame's orbit state. The host's viewport
    // texture refresh keys off the yaw/pitch bits at the *next*
    // frame start — the same 1-frame path drag orbit and transport
    // edits already take, visible immediately under busy repaint.
    apply_keyboard_orbit(state);
    // Frame lifecycle close: events arrive between presented frames
    // (events-then-redraw in `run_windowed_full`), so the
    // just-pressed/released edges accumulated since the last draw
    // were just consumed by `apply_keyboard_orbit` and are cleared
    // here. Clearing at draw *start* would erase those edges
    // (e.g. `reset_view`) before they are ever read.
    state.input.begin_frame();
    ctx.request_repaint();
    ctx.root_ui(|ui| {
        // The viewer holds `&mut EditorState` while `DockArea` holds
        // `&mut DockState` — overlapping borrows of the same state.
        // Take the dock state out for the `show_inside` call (with an
        // empty placeholder) and put the mutated layout back after
        // the viewer is dropped.
        let mut dock_state =
            std::mem::replace(&mut state.dock_state, egui_dock::DockState::new(Vec::new()));
        {
            let mut viewer = EditorViewer {
                state: &mut *state,
                loaded: &mut *loaded,
                adapter_summary: adapter_summary.to_owned(),
                viewport_texture,
            };
            egui_dock::DockArea::new(&mut dock_state)
                .id(egui::Id::unique("dabi_main_dock"))
                .style(egui_dock::Style::from_egui(ui.style().as_ref()))
                .show_inside(ui, &mut viewer);
        }
        state.dock_state = dock_state;
    });
    state.clamp_clear_color();
}

/// Apply every pending texture delta before painting (egui-wgpu
/// painter order) and return how many `ImageDelta`s were applied.
/// Iteration order over the delta map does not matter (same
/// expectation upstream's painter carries).
#[allow(clippy::iter_over_hash_type)]
fn apply_texture_deltas(
    renderer: &mut egui_wgpu::Renderer,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    delta: &mut egui::TexturesDelta,
) -> usize {
    let mut applied: usize = 0;
    for (id, deltas) in delta.set.drain() {
        for image_delta in &deltas {
            renderer.update_texture(device, queue, id, image_delta);
            applied += 1;
        }
    }
    applied
}

/// Free every texture the delta expired. Must be called only after
/// the frame using them has been submitted (they may be in flight).
#[allow(clippy::iter_over_hash_type)]
fn free_expired_textures(renderer: &mut egui_wgpu::Renderer, delta: &mut egui::TexturesDelta) {
    for id in delta.free.drain() {
        renderer.free_texture(&id);
    }
}

/// Block until the GPU finishes all submitted work. In wgpu 30 the
/// `on_submitted_work_done` callback fires from `Device::poll`, so
/// poll (blocking) after registering it — the same wait loop
/// `dabi_render`'s readback uses.
fn wait_for_gpu_completion(device: &wgpu::Device, queue: &wgpu::Queue) -> Result<(), String> {
    let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
    queue.on_submitted_work_done(move || {
        done_tx.send(()).ok();
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|error| format!("render submit: device poll failed: {error:?}"))?;
    done_rx
        .recv_timeout(std::time::Duration::from_secs(10))
        .map_err(|error| format!("render submit: timed out waiting for GPU completion: {error}"))
}

/// Render `loaded` offscreen at 256x256 at the default orbit and
/// count pixels differing from the clear bytes `[63, 97, 153, 255]`
/// (the sRGB encoding of `dabi_render`'s clear color, as used by
/// `asset_gallery`). Exercises the `new_from_handles` constructor.
fn viewport_nonclear_count(
    loaded: &LoadedScene,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> Result<usize, String> {
    let mesh_renderer = dabi_render::OffscreenRenderer::new_from_handles(device, queue);
    let mesh = loaded.viewport_mesh();
    mesh_renderer
        .render_mesh(
            mesh,
            viewport_mvp(&loaded.scene, loaded, DEFAULT_YAW, DEFAULT_PITCH, 1.0),
            loaded.base_color,
            256,
            256,
        )
        .map(|image| image.non_clear_pixel_count([63, 97, 153, 255]))
        .map_err(|error| format!("viewport render: {error}"))
}

/// Posed-skinned counterpart of [`viewport_nonclear_count`]: when
/// the viewport mesh is skinned, the scene has a skin
/// ([`viewport_active_skin`]) and at least one clip, render it at
/// `t = clip_duration(clip0) * 0.5` with [`viewport_skin_matrices`]
/// via `render_mesh_skinned` and count non-clear pixels exactly as
/// [`viewport_nonclear_count`] does. Models without skinned
/// geometry/skins/clips report `0` (no render attempted) — the
/// summary field is always printed for format stability.
fn skin_nonclear_count(
    loaded: &LoadedScene,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> Result<usize, String> {
    let mesh = loaded.viewport_mesh();
    let Some(skin) = viewport_active_skin(&loaded.scene, mesh) else {
        return Ok(0);
    };
    let Some(clip) = loaded.scene.animations.first() else {
        return Ok(0);
    };
    let time = clip_duration(clip) * 0.5;
    let mesh_renderer = dabi_render::OffscreenRenderer::new_from_handles(device, queue);
    let joint_matrices = viewport_skin_matrices(&loaded.scene, loaded, skin, Some(clip), time);
    let mvp = viewport_mvp_posed(
        &loaded.scene,
        loaded,
        Some(clip),
        time,
        DEFAULT_YAW,
        DEFAULT_PITCH,
        1.0,
    );
    mesh_renderer
        .render_mesh_skinned(mesh, &joint_matrices, mvp, loaded.base_color, 256, 256)
        .map(|image| image.non_clear_pixel_count([63, 97, 153, 255]))
        .map_err(|error| format!("skin render: {error}"))
}

/// Run one real egui frame headlessly on a real GPU device and return a
/// one-line summary of the form:
/// `frames=1 shapes=N paint_jobs=M textures_updated=K renderer_ok=true viewport_nonclear=N skin_nonclear=N anim_clips=N adapter=<summary>`
/// where `shapes` is the clipped-shape count before tessellation,
/// `paint_jobs` the tessellated primitive count,
/// `textures_updated` the number of `ImageDelta`s applied via
/// `Renderer::update_texture` (the font atlas on frame 1), and
/// `viewport_nonclear` the non-clear pixel count of the model rendered
/// at the default orbit (see below).
///
/// Steps, all real GPU work: load the model at `model_path` via
/// [`load_scene_file`] (so a saved `.dabiscene` loads back exactly
/// like its GLB source); request a headless device via `dabi_platform`;
/// render the model offscreen at 256x256 with
/// `OffscreenRenderer::render_mesh` at [`viewport_mvp`] (the mesh
/// node's world matrix applied, static pose) of the default
/// yaw/pitch and count pixels differing from the clear bytes
/// `[63, 97, 153, 255]` (the sRGB encoding of `dabi_render`'s clear
/// color, as used by `asset_gallery`); when the model is skinned and
/// has skins+clips, additionally render it posed-skinned at half of
/// clip 0's duration (`skin_nonclear`, see [`skin_nonclear_count`],
/// `0` otherwise); build `egui_wgpu::Renderer::new(device,
/// Rgba8UnormSrgb, RendererOptions::default())` (egui-wgpu 0.38 API,
/// `renderer.rs:278`), run one [`draw_editor_ui`] frame (with no
/// viewport texture) through `Context::run_pass` with an 800x600
/// `RawInput` at time 0, apply the texture deltas, tessellate,
/// `update_buffers`, render into an 800x600 offscreen texture behind
/// a clear pass with the state's clear color, submit, free expired
/// textures, and wait for submitted-work completion.
///
/// Errors are strings prefixed with the failing stage (`load model: …`,
/// `adapter: …`, `viewport render: …`, `render submit: …`, …) so
/// callers/tests can distinguish "no GPU on this host"/"model missing"
/// from a real failure. Load failure returns `Err` before any GPU work.
// Long on purpose: the whole load→frame→submit pipeline is walked
// once, inline, so the smoke proof reads top-to-bottom.
#[allow(clippy::too_many_lines)]
pub fn run_headless_smoke(model_path: &Path) -> Result<String, String> {
    let loaded = load_scene_file(model_path).map_err(|error| format!("load model: {error}"))?;

    let gpu = pollster::block_on(dabi_platform::request_headless_device())
        .map_err(|error| format!("adapter: {error}"))?;
    let adapter_summary = gpu.report().summary();
    let device = gpu.device();
    let queue = gpu.queue();

    // Viewport proof: real offscreen mesh render at the default orbit.
    let viewport_nonclear = viewport_nonclear_count(&loaded, device, queue)?;
    // Skinned proof: posed GPU-skinning render when applicable
    // (0 for models without skinned geometry/skins/clips).
    let skin_nonclear = skin_nonclear_count(&loaded, device, queue)?;

    let mut renderer = egui_wgpu::Renderer::new(
        device,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        egui_wgpu::RendererOptions::default(),
    );
    let ctx = egui::Context::default();
    let mut state = EditorState::new();
    let anim_clips = loaded.scene.animations.len();
    // The single loaded slot the viewer receives (see `draw_editor_ui`).
    let mut loaded_slot = Some(loaded);

    let raw_input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(800.0, 600.0),
        )),
        time: Some(0.0),
        ..Default::default()
    };
    let output = ctx.run_pass(raw_input, |inner_ctx| {
        draw_editor_ui(
            inner_ctx,
            &mut state,
            &mut loaded_slot,
            &adapter_summary,
            None,
        );
    });
    state.frame_count += 1;
    state.clamp_clear_color();

    let egui::FullOutput {
        platform_output: _,
        mut textures_delta,
        shapes,
        pixels_per_point,
        viewport_output: _,
    } = output;
    let shape_count = shapes.len();
    let pixels_per_point = if pixels_per_point.is_finite() && pixels_per_point > 0.0 {
        pixels_per_point
    } else {
        1.0
    };

    let textures_updated = apply_texture_deltas(&mut renderer, device, queue, &mut textures_delta);

    let paint_jobs = ctx.tessellate(shapes, pixels_per_point);
    let paint_job_count = paint_jobs.len();
    let screen_descriptor = egui_wgpu::ScreenDescriptor {
        size_in_pixels: [800, 600],
        pixels_per_point,
    };

    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("dabi_editor smoke target"),
        size: wgpu::Extent3d {
            width: 800,
            height: 600,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("dabi_editor smoke encoder"),
    });
    let user_command_buffers =
        renderer.update_buffers(device, queue, &mut encoder, &paint_jobs, &screen_descriptor);
    {
        let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("dabi_editor smoke pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &target_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(state.wgpu_clear_color()),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        renderer.render(&mut pass.forget_lifetime(), &paint_jobs, &screen_descriptor);
    }
    queue.submit(std::iter::chain(
        user_command_buffers,
        std::iter::once(encoder.finish()),
    ));

    free_expired_textures(&mut renderer, &mut textures_delta);
    wait_for_gpu_completion(device, queue)?;

    // `textures_delta` must be fully drained by now (its Drop impl
    // debug-asserts in egui 0.38); drop it explicitly for clarity.
    drop(textures_delta);

    Ok(format!(
        "frames={} shapes={} paint_jobs={} textures_updated={} renderer_ok=true viewport_nonclear={} skin_nonclear={} anim_clips={} adapter={}",
        state.frame_count,
        shape_count,
        paint_job_count,
        textures_updated,
        viewport_nonclear,
        skin_nonclear,
        anim_clips,
        adapter_summary
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_state_uses_platform_clear_color() {
        let state = EditorState::new();
        // Same dark blue as dabi_platform's CLEAR_COLOR (0.05/0.12/0.32).
        assert!((state.clear_color[0] - 0.05).abs() < 1e-6);
        assert!((state.clear_color[1] - 0.12).abs() < 1e-6);
        assert!((state.clear_color[2] - 0.32).abs() < 1e-6);
        assert_eq!(state.frame_count, 0);
        assert!(state.show_adapter_info);
        assert_eq!(EditorState::default().clear_color, DEFAULT_CLEAR_COLOR);
        assert_eq!(state.yaw, DEFAULT_YAW);
        assert_eq!(state.yaw, 0.7);
        assert_eq!(state.pitch, DEFAULT_PITCH);
        assert_eq!(state.pitch, 0.5);
        assert_eq!(state.load_error, None);
        assert_eq!(state.last_saved_path, None);
        assert_eq!(state.save_error, None);
        assert_eq!(state.selected_node, None);
        assert_eq!(state.asset_dir_text, "");
        assert_eq!(state.asset_entries, Vec::new());
        assert_eq!(state.model_generation, 0);
    }

    #[test]
    fn initial_dock_state_contains_all_tabs_in_order() {
        // `DockState::iter_all_tabs` is `egui_dock` 0.23's public tab
        // enumeration API (`dock_state/mod.rs` in the crate source).
        let dock_state = initial_dock_state();
        let tabs: Vec<EditorTab> = dock_state.iter_all_tabs().map(|(_, tab)| *tab).collect();
        assert_eq!(
            tabs,
            vec![
                EditorTab::Viewport,
                EditorTab::Hierarchy,
                EditorTab::Inspector,
                EditorTab::Assets
            ]
        );
    }

    #[test]
    fn editor_state_default_has_initial_dock_state() {
        for state in [EditorState::new(), EditorState::default()] {
            let tabs: Vec<EditorTab> = state
                .dock_state
                .iter_all_tabs()
                .map(|(_, tab)| *tab)
                .collect();
            assert_eq!(
                tabs,
                vec![
                    EditorTab::Viewport,
                    EditorTab::Hierarchy,
                    EditorTab::Inspector,
                    EditorTab::Assets
                ]
            );
        }
    }

    #[test]
    fn apply_orbit_drag_moves_and_clamps_pitch() {
        let mut state = EditorState::new();
        apply_orbit_drag(&mut state, 100.0, -50.0);
        assert!((state.yaw - 1.7).abs() < 1e-6, "yaw {}", state.yaw);
        assert!((state.pitch - 0.0).abs() < 1e-6, "pitch {}", state.pitch);

        // Pitch clamps at both bounds and stays there.
        state.pitch = 1.4;
        apply_orbit_drag(&mut state, 0.0, 100.0);
        assert_eq!(state.pitch, 1.4);
        state.pitch = -1.4;
        apply_orbit_drag(&mut state, 0.0, -100.0);
        assert_eq!(state.pitch, -1.4);
        // Large dy from inside still clamps to exactly the bound.
        state.pitch = 0.5;
        apply_orbit_drag(&mut state, 0.0, 10_000.0);
        assert_eq!(state.pitch, PITCH_LIMIT);
        state.pitch = 0.5;
        apply_orbit_drag(&mut state, 0.0, -10_000.0);
        assert_eq!(state.pitch, -PITCH_LIMIT);
    }

    #[test]
    fn apply_orbit_drag_wraps_yaw_at_pi_boundary() {
        use core::f32::consts::{PI, TAU};
        let mut state = EditorState::new();

        // Crossing +PI wraps to the equivalent negative angle.
        state.yaw = 3.0;
        apply_orbit_drag(&mut state, 20.0, 0.0); // +0.2 -> 3.2 - 2PI
        let expected = 3.2 - TAU;
        assert!((state.yaw - expected).abs() < 1e-6, "yaw {}", state.yaw);
        assert!((-PI..=PI).contains(&state.yaw));

        // Crossing -PI wraps to the equivalent positive angle.
        state.yaw = -3.0;
        apply_orbit_drag(&mut state, -20.0, 0.0); // -0.2 -> -3.2 + 2PI
        let expected = -3.2 + TAU;
        assert!((state.yaw - expected).abs() < 1e-6, "yaw {}", state.yaw);
        assert!((-PI..=PI).contains(&state.yaw));

        // Exactly +PI with no drag stays in range (maps to -PI, same angle).
        state.yaw = PI;
        apply_orbit_drag(&mut state, 0.0, 0.0);
        assert!((-PI..=PI).contains(&state.yaw), "yaw {}", state.yaw);
        assert!(
            (state.yaw.abs() - PI).abs() < 1e-6,
            "yaw at boundary must be ±PI, got {}",
            state.yaw
        );

        // Just below +PI pushed over wraps to just above -PI.
        state.yaw = PI - 0.001;
        apply_orbit_drag(&mut state, 20.0, 0.0);
        assert!((-PI..=PI).contains(&state.yaw), "yaw {}", state.yaw);
        // PI - 0.001 + 0.2 - 2PI == -PI + 0.199.
        let expected = PI - 0.001 + 0.2 - TAU;
        assert!(
            (state.yaw - expected).abs() < 1e-6,
            "wrapped yaw {expected}, got {}",
            state.yaw
        );
        assert!(
            state.yaw < -2.9,
            "wrapped yaw must be near -PI, got {}",
            state.yaw
        );
    }

    #[test]
    fn default_editor_map_binds_orbit_and_reset_keys() {
        use dabi_input::{InputEvent, KeyCode};
        assert_eq!(
            EditorState::new().input.active_context_name(),
            Some("editor")
        );
        // Each action is down via *either* of its two controls.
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
            let mut state = EditorState::new();
            state.input.feed(InputEvent::KeyPressed(key));
            assert!(state.input.is_down(action), "{action} via {key:?}");
            assert!(
                state.input.just_pressed(action),
                "{action} edge via {key:?}"
            );
        }
        let mut state = EditorState::new();
        state.input.feed(InputEvent::KeyPressed(KeyCode::R));
        assert!(state.input.is_down("reset_view"));
        assert!(state.input.just_pressed("reset_view"));
    }

    #[test]
    fn apply_keyboard_orbit_moves_resets_and_consumes_edges() {
        use dabi_input::{InputEvent, KeyCode};
        // One simulated presented frame, in the host's cadence:
        // events fed between draws are consumed by
        // `apply_keyboard_orbit`, then `begin_frame` closes the
        // frame (what draw_editor_ui does every frame).
        fn frame(state: &mut EditorState) {
            apply_keyboard_orbit(state);
            state.input.begin_frame();
        }

        let mut state = EditorState::new();
        assert_eq!((state.yaw, state.pitch), (DEFAULT_YAW, DEFAULT_PITCH));

        // ArrowLeft held: -0.03 rad/frame, pitch untouched.
        state.input.feed(InputEvent::KeyPressed(KeyCode::ArrowLeft));
        frame(&mut state);
        assert!((state.yaw - 0.67).abs() < 1e-6, "yaw {}", state.yaw);
        assert_eq!(state.pitch, DEFAULT_PITCH);
        // Still held next frame (no new event): moves again.
        frame(&mut state);
        assert!((state.yaw - 0.64).abs() < 1e-6, "yaw {}", state.yaw);
        // Released: no further movement.
        state
            .input
            .feed(InputEvent::KeyReleased(KeyCode::ArrowLeft));
        frame(&mut state);
        assert!((state.yaw - 0.64).abs() < 1e-6, "yaw {}", state.yaw);

        // W held one frame: pitch +0.03.
        state.input.feed(InputEvent::KeyPressed(KeyCode::W));
        frame(&mut state);
        assert!((state.pitch - 0.53).abs() < 1e-6, "pitch {}", state.pitch);
        state.input.feed(InputEvent::KeyReleased(KeyCode::W));
        frame(&mut state);

        // R just-pressed resets to the defaults ...
        state.yaw = 1.2;
        state.pitch = -0.3;
        state.input.feed(InputEvent::KeyPressed(KeyCode::R));
        frame(&mut state);
        assert_eq!((state.yaw, state.pitch), (DEFAULT_YAW, DEFAULT_PITCH));
        // ... exactly once per press: R still held, the edge was
        // consumed by begin_frame, so the next frame keeps the
        // manually moved yaw instead of resetting again.
        state.yaw = 1.0;
        frame(&mut state);
        assert_eq!(state.yaw, 1.0);
        assert_eq!(state.pitch, DEFAULT_PITCH);
    }

    #[test]
    fn orbit_mvp_projects_centre_inside_ndc_grid() {
        // Offset-bounds mesh so the centre/translation path is exercised:
        // bounds [1,2,3]..[3,4,5], centre [2,3,4], extent 2 per axis.
        let mesh = MeshData {
            name: "offset cube".to_owned(),
            positions: vec![[2.0, 3.0, 4.0]],
            normals: vec![[0.0, 0.0, 1.0]],
            indices: vec![0],
            bounds_min: [1.0, 2.0, 3.0],
            bounds_max: [3.0, 4.0, 5.0],
            ..MeshData::default()
        };
        for (yaw, pitch) in [(0.0, 0.0), (0.7, 0.5), (-1.2, -0.9), (3.0, 1.4)] {
            let mvp = orbit_mvp(&mesh, yaw, pitch, 1.0);
            let clip = mvp * dabi_math::Vec4::new(2.0, 3.0, 4.0, 1.0);
            assert!(clip.w > 0.0, "centre must be in front for ({yaw}, {pitch})");
            let ndc = clip.truncate() / clip.w;
            assert!(
                (-1.05..=1.05).contains(&ndc.x) && (-1.05..=1.05).contains(&ndc.y),
                "centre NDC must be inside for ({yaw}, {pitch}), got {ndc}"
            );
        }
    }

    fn trs_node(
        name: &str,
        translation: [f32; 3],
        rotation_xyzw: [f32; 4],
        scale: [f32; 3],
        mesh: Option<usize>,
        children: Vec<usize>,
    ) -> NodeData {
        NodeData {
            name: name.to_owned(),
            translation,
            rotation_xyzw,
            scale,
            mesh,
            children,
        }
    }

    /// Unit quaternion for +90° about +Y (`(x, y, z, w)`).
    fn quat_y_90() -> [f32; 4] {
        let s = core::f32::consts::FRAC_1_SQRT_2;
        [0.0, s, 0.0, s]
    }

    fn cube_mesh_with_bounds(bounds_min: [f32; 3], bounds_max: [f32; 3]) -> MeshData {
        let centre = [
            f32::midpoint(bounds_min[0], bounds_max[0]),
            f32::midpoint(bounds_min[1], bounds_max[1]),
            f32::midpoint(bounds_min[2], bounds_max[2]),
        ];
        MeshData {
            name: "cube".to_owned(),
            positions: vec![centre],
            normals: vec![[0.0, 0.0, 1.0]],
            indices: vec![0],
            bounds_min,
            bounds_max,
            ..MeshData::default()
        }
    }

    fn loaded_with(nodes: Vec<NodeData>, mesh: MeshData) -> LoadedScene {
        LoadedScene {
            scene: CanonicalScene {
                nodes,
                meshes: vec![mesh],
                ..CanonicalScene::default()
            },
            mesh_index: 0,
            base_color: [1.0, 1.0, 1.0, 1.0],
            source_path: PathBuf::from("synthetic.glb"),
        }
    }

    fn assert_vec3_near(actual: Vec3, expected: [f32; 3], eps: f32, what: &str) {
        let expected = Vec3::from(expected);
        let diff = (actual - expected).length();
        assert!(
            diff <= eps,
            "{what}: actual {actual:?}, expected {expected:?}, |diff| {diff} > {eps}"
        );
    }

    fn project_ndc(mvp: Mat4, point: [f32; 3]) -> Vec3 {
        let clip = mvp * dabi_math::Vec4::new(point[0], point[1], point[2], 1.0);
        assert!(clip.w > 0.0, "point must be in front of the camera");
        clip.truncate() / clip.w
    }

    #[test]
    fn node_local_matrix_applies_trs_and_normalizes_quat() {
        // Default node is the identity transform.
        assert_eq!(node_local_matrix(&NodeData::default()), Mat4::IDENTITY);

        // T*R*S order with a *non-unit* (2x-scaled) +90°Z quaternion:
        // (1,1,1) --scale (2,3,4)--> (2,3,4) --rotZ90--> (-3,2,4)
        // --translate (5,-2,7)--> (2,0,11). Normalization means the
        // 2x quat scale must not leak into the result.
        let s2 = 2.0 * core::f32::consts::FRAC_1_SQRT_2;
        let node = trs_node(
            "trs",
            [5.0, -2.0, 7.0],
            [0.0, 0.0, s2, s2],
            [2.0, 3.0, 4.0],
            None,
            Vec::new(),
        );
        assert_vec3_near(
            node_local_matrix(&node).transform_point3(Vec3::ONE),
            [2.0, 0.0, 11.0],
            1e-5,
            "local T*R*S with normalized quat",
        );

        // Zero quaternion: documented identity-rotation fallback.
        let zero_quat = trs_node(
            "zero",
            [1.0, 2.0, 3.0],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            None,
            Vec::new(),
        );
        assert_vec3_near(
            node_local_matrix(&zero_quat).transform_point3(Vec3::X),
            [2.0, 2.0, 3.0],
            1e-6,
            "zero quat falls back to identity rotation",
        );

        // Non-finite quaternion: same identity fallback, no NaN spread.
        let nan_quat = trs_node(
            "nan",
            [0.0, 0.0, 0.0],
            [f32::NAN, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            None,
            Vec::new(),
        );
        assert_vec3_near(
            node_local_matrix(&nan_quat).transform_point3(Vec3::X),
            [1.0, 0.0, 0.0],
            1e-6,
            "NaN quat falls back to identity rotation",
        );
    }

    #[test]
    fn find_mesh_node_returns_first_match_or_none() {
        let scene = CanonicalScene {
            nodes: vec![
                trs_node(
                    "plain",
                    [0.0; 3],
                    [0.0, 0.0, 0.0, 1.0],
                    [1.0; 3],
                    None,
                    Vec::new(),
                ),
                trs_node(
                    "m0a",
                    [0.0; 3],
                    [0.0, 0.0, 0.0, 1.0],
                    [1.0; 3],
                    Some(0),
                    Vec::new(),
                ),
                trs_node(
                    "m0b",
                    [0.0; 3],
                    [0.0, 0.0, 0.0, 1.0],
                    [1.0; 3],
                    Some(0),
                    Vec::new(),
                ),
                trs_node(
                    "m1",
                    [0.0; 3],
                    [0.0, 0.0, 0.0, 1.0],
                    [1.0; 3],
                    Some(1),
                    Vec::new(),
                ),
            ],
            ..CanonicalScene::default()
        };
        assert_eq!(find_mesh_node(&scene, 0), Some(1));
        assert_eq!(find_mesh_node(&scene, 1), Some(3));
        assert_eq!(find_mesh_node(&scene, 99), None);
        assert_eq!(find_mesh_node(&CanonicalScene::default(), 0), None);
    }

    #[test]
    fn node_world_matrix_composes_root_first() {
        // root T(10,0,0) -> child T(0,2,0): origin lands at (10,2,0).
        let scene = CanonicalScene {
            nodes: vec![
                trs_node(
                    "root",
                    [10.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                    [1.0; 3],
                    None,
                    vec![1],
                ),
                trs_node(
                    "child",
                    [0.0, 2.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                    [1.0; 3],
                    Some(0),
                    Vec::new(),
                ),
            ],
            ..CanonicalScene::default()
        };
        let world = node_world_matrix(&scene, 1);
        assert_vec3_near(
            world.transform_point3(Vec3::ZERO),
            [10.0, 2.0, 0.0],
            1e-6,
            "chain world origin",
        );
        assert_vec3_near(
            world.transform_point3(Vec3::ONE),
            [11.0, 3.0, 1.0],
            1e-6,
            "chain world unit point",
        );
        // The root's own world is just its local matrix.
        assert_vec3_near(
            node_world_matrix(&scene, 0).transform_point3(Vec3::ZERO),
            [10.0, 0.0, 0.0],
            1e-6,
            "root world origin",
        );
    }

    #[test]
    fn node_world_matrix_parent_rotation_rotates_child_offset() {
        // Parent +90°Y maps +X to -Z, so child T(1,0,0) lands at -Z.
        let scene = CanonicalScene {
            nodes: vec![
                trs_node("root", [0.0; 3], quat_y_90(), [1.0; 3], None, vec![1]),
                trs_node(
                    "child",
                    [1.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                    [1.0; 3],
                    Some(0),
                    Vec::new(),
                ),
            ],
            ..CanonicalScene::default()
        };
        let world = node_world_matrix(&scene, 1);
        assert_vec3_near(
            world.transform_point3(Vec3::ZERO),
            [0.0, 0.0, -1.0],
            1e-5,
            "rotated child offset (origin)",
        );
        assert_vec3_near(
            world.transform_point3(Vec3::X),
            [0.0, 0.0, -2.0],
            1e-5,
            "rotated child offset (point X)",
        );
    }

    #[test]
    fn node_world_matrix_first_parent_wins() {
        // Node 2 is listed under both node 0 (T x=10) and node 1
        // (T y=20); the first parent in node order (0) wins.
        let scene = CanonicalScene {
            nodes: vec![
                trs_node(
                    "p0",
                    [10.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                    [1.0; 3],
                    None,
                    vec![2],
                ),
                trs_node(
                    "p1",
                    [0.0, 20.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                    [1.0; 3],
                    None,
                    vec![2],
                ),
                trs_node(
                    "leaf",
                    [0.0, 0.0, 1.0],
                    [0.0, 0.0, 0.0, 1.0],
                    [1.0; 3],
                    Some(0),
                    Vec::new(),
                ),
            ],
            ..CanonicalScene::default()
        };
        assert_vec3_near(
            node_world_matrix(&scene, 2).transform_point3(Vec3::ZERO),
            [10.0, 0.0, 1.0],
            1e-6,
            "first parent wins",
        );
    }

    #[test]
    fn node_world_matrix_cycle_self_loop_and_oob_terminate() {
        // Two-node cycle 0 <-> 1: each local is included exactly
        // once (the repeat stops the walk; a duplicated round would
        // double the offsets to (2,4,0)).
        let cyclic = CanonicalScene {
            nodes: vec![
                trs_node(
                    "a",
                    [1.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                    [1.0; 3],
                    None,
                    vec![1],
                ),
                trs_node(
                    "b",
                    [0.0, 2.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                    [1.0; 3],
                    Some(0),
                    vec![0],
                ),
            ],
            ..CanonicalScene::default()
        };
        for idx in [0, 1] {
            assert_vec3_near(
                node_world_matrix(&cyclic, idx).transform_point3(Vec3::ZERO),
                [1.0, 2.0, 0.0],
                1e-6,
                "cycle includes each local once",
            );
        }

        // Self-loop: local applied exactly once.
        let self_loop = CanonicalScene {
            nodes: vec![trs_node(
                "self",
                [3.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [1.0; 3],
                Some(0),
                vec![0],
            )],
            ..CanonicalScene::default()
        };
        assert_vec3_near(
            node_world_matrix(&self_loop, 0).transform_point3(Vec3::ZERO),
            [3.0, 0.0, 0.0],
            1e-6,
            "self-loop local applied once",
        );

        // Out-of-range index: documented identity fallback.
        assert_eq!(node_world_matrix(&cyclic, 99), Mat4::IDENTITY);
        assert_eq!(
            node_world_matrix(&CanonicalScene::default(), 0),
            Mat4::IDENTITY
        );
    }

    #[test]
    fn world_bounds_transforms_all_eight_corners() {
        let mesh = cube_mesh_with_bounds([-1.0, -2.0, -3.0], [1.0, 2.0, 3.0]);

        // Identity: bounds unchanged.
        assert_eq!(
            world_bounds(&mesh, Mat4::IDENTITY),
            ([-1.0, -2.0, -3.0], [1.0, 2.0, 3.0])
        );

        // Translation shifts both corners.
        let (min, max) = world_bounds(&mesh, Mat4::from_translation(Vec3::new(10.0, 0.0, 0.0)));
        assert_eq!(min, [9.0, -2.0, -3.0]);
        assert_eq!(max, [11.0, 2.0, 3.0]);

        // +90°Y swaps the x/z extents: x' from z, z' from -x.
        let rot_y_90 = Mat4::from_quat(Quat::from_xyzw(
            0.0,
            core::f32::consts::FRAC_1_SQRT_2,
            0.0,
            core::f32::consts::FRAC_1_SQRT_2,
        ));
        let (min, max) = world_bounds(&mesh, rot_y_90);
        for (actual, want) in min.iter().zip([-3.0, -2.0, -1.0]) {
            assert!((actual - want).abs() < 1e-5, "rotated min {min:?}");
        }
        for (actual, want) in max.iter().zip([3.0, 2.0, 1.0]) {
            assert!((actual - want).abs() < 1e-5, "rotated max {max:?}");
        }

        // Empty mesh: documented zeros even with stale stored bounds
        // and a translating world (mirrors compute_bounds).
        let empty = MeshData {
            bounds_min: [5.0, 5.0, 5.0],
            bounds_max: [6.0, 6.0, 6.0],
            ..MeshData::default()
        };
        assert_eq!(
            world_bounds(&empty, Mat4::from_translation(Vec3::new(10.0, 0.0, 0.0))),
            ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        );
    }

    #[test]
    fn viewport_mvp_identity_world_equals_orbit_mvp() {
        // Mesh node under an identity root: world == identity, so
        // the hierarchy-aware fit reduces exactly to orbit_mvp.
        let mesh = cube_mesh_with_bounds([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]);
        let loaded = loaded_with(
            vec![
                NodeData::default(),
                trs_node(
                    "mesh-node",
                    [0.0; 3],
                    [0.0, 0.0, 0.0, 1.0],
                    [1.0; 3],
                    Some(0),
                    Vec::new(),
                ),
            ],
            mesh.clone(),
        );
        // Re-parent the mesh node under the identity root.
        let mut loaded = loaded;
        loaded.scene.nodes[0].children = vec![1];
        assert_eq!(
            viewport_mvp(&loaded.scene, &loaded, DEFAULT_YAW, DEFAULT_PITCH, 1.0),
            orbit_mvp(&mesh, DEFAULT_YAW, DEFAULT_PITCH, 1.0)
        );

        // No node references the mesh: identity fallback, same result.
        let orphan = loaded_with(
            vec![trs_node(
                "plain",
                [7.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [1.0; 3],
                None,
                Vec::new(),
            )],
            mesh.clone(),
        );
        assert_eq!(
            viewport_mvp(&orphan.scene, &orphan, DEFAULT_YAW, DEFAULT_PITCH, 1.0),
            orbit_mvp(&mesh, DEFAULT_YAW, DEFAULT_PITCH, 1.0)
        );
    }

    #[test]
    fn viewport_mvp_translated_node_centre_stays_in_frame() {
        // Root T(10,0,0) -> mesh node T(0,2,0): world centre (10,2,0)
        // must still project inside the frame (fit uses world bounds).
        let mesh = cube_mesh_with_bounds([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]);
        let loaded = loaded_with(
            vec![
                trs_node(
                    "root",
                    [10.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                    [1.0; 3],
                    None,
                    vec![1],
                ),
                trs_node(
                    "mesh-node",
                    [0.0, 2.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                    [1.0; 3],
                    Some(0),
                    Vec::new(),
                ),
            ],
            mesh.clone(),
        );
        let mvp = viewport_mvp(&loaded.scene, &loaded, DEFAULT_YAW, DEFAULT_PITCH, 1.0);
        assert_ne!(mvp, orbit_mvp(&mesh, DEFAULT_YAW, DEFAULT_PITCH, 1.0));
        // The MVP maps mesh-local points (World is innermost); the
        // local centre [0,0,0] is the point World sends to (10,2,0).
        let ndc = project_ndc(mvp, [0.0, 0.0, 0.0]);
        assert!(
            ndc.x.abs() <= 1.05 && ndc.y.abs() <= 1.05,
            "translated centre must stay in frame, got NDC {ndc}"
        );
    }

    #[test]
    fn viewport_mvp_rotated_parent_centre_stays_in_frame() {
        // Parent T(5,0,0) + rotY90 -> mesh node T(1,0,0): world
        // centre = (5,0,0) + R_y90*(1,0,0) = (5,0,-1).
        let mesh = cube_mesh_with_bounds([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]);
        let loaded = loaded_with(
            vec![
                trs_node(
                    "root",
                    [5.0, 0.0, 0.0],
                    quat_y_90(),
                    [1.0; 3],
                    None,
                    vec![1],
                ),
                trs_node(
                    "mesh-node",
                    [1.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                    [1.0; 3],
                    Some(0),
                    Vec::new(),
                ),
            ],
            mesh,
        );
        let mvp = viewport_mvp(&loaded.scene, &loaded, DEFAULT_YAW, DEFAULT_PITCH, 1.0);
        // Local centre [0,0,0] again (World maps it to (5,0,-1)).
        let ndc = project_ndc(mvp, [0.0, 0.0, 0.0]);
        assert!(
            ndc.x.abs() <= 1.05 && ndc.y.abs() <= 1.05,
            "rotated-parent centre must stay in frame, got NDC {ndc}"
        );
    }

    fn box_glb_path() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/glb/Box.glb")
    }

    fn fox_glb_path() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/glb/Fox.glb")
    }

    #[test]
    fn load_scene_reads_real_box_glb() {
        let loaded = load_scene(&box_glb_path()).expect("real Box.glb must load");
        assert_eq!(loaded.source_path, box_glb_path());
        assert_eq!(loaded.mesh_index, 0);
        assert_eq!(loaded.scene.meshes.len(), 1);
        assert_eq!(loaded.scene.nodes.len(), 2);
        let mesh = loaded.viewport_mesh();
        assert_eq!(mesh.name, "Mesh");
        assert_eq!(mesh.positions.len(), 24);
        assert_eq!(mesh.indices.len(), 36);
        assert_eq!(mesh.triangle_count(), 12);
        assert_eq!(mesh.material, Some(0));
        assert_eq!(mesh.bounds_min, [-0.5, -0.5, -0.5]);
        assert_eq!(mesh.bounds_max, [0.5, 0.5, 0.5]);
        // Box material "Red" baseColorFactor [0.8, 0, 0, 1] (GLB JSON
        // checked): component-wise near the f32 literals.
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
    fn load_scene_missing_file_is_err() {
        let missing = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/glb/__missing_for_test__.glb");
        let error = load_scene(&missing).expect_err("missing file must be Err");
        assert_ne!(error, "");
        assert!(
            error.contains("__missing_for_test__.glb") || error.contains("read"),
            "error should name the read failure: {error}"
        );
    }

    /// Unique temp directory for asset-listing tests, removed
    /// best-effort on drop (pid + clock + counter; no `tempfile`
    /// dependency in this slice — same pattern as `dabi_assets` tests).
    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            use std::sync::atomic::{AtomicU64, Ordering};
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("system clock is after the Unix epoch")
                .as_nanos();
            let path = std::env::temp_dir().join(format!(
                "dabi_editor_{label}_{}_{nanos}_{n}",
                std::process::id()
            ));
            std::fs::create_dir_all(&path).expect("create unique temp dir for test");
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn list_glb_assets_filters_sorts_and_sizes() {
        let dir = TempDir::new("list_glb");
        // Two .glb files (one uppercase extension), a .txt decoy, and a
        // directory whose name ends in .glb (must be ignored: not a file).
        std::fs::write(dir.path.join("zeta.glb"), b"12345").expect("write zeta.glb");
        std::fs::write(dir.path.join("Alpha.GLB"), b"abc").expect("write Alpha.GLB");
        std::fs::write(dir.path.join("notes.txt"), b"not a model").expect("write notes.txt");
        std::fs::create_dir(dir.path.join("folder.glb")).expect("create folder.glb dir");

        let entries = list_glb_assets(&dir.path);
        let names: Vec<&str> = entries
            .iter()
            .map(|entry| entry.file_name.as_str())
            .collect();
        // Sorted by file_name ascending: "Alpha.GLB" < "zeta.glb".
        assert_eq!(names, vec!["Alpha.GLB", "zeta.glb"]);
        let sizes: Vec<u64> = entries.iter().map(|entry| entry.size_bytes).collect();
        assert_eq!(sizes, vec![3, 5]);
        for entry in &entries {
            assert_eq!(entry.path, dir.path.join(&entry.file_name));
            assert!(
                entry.path.is_file(),
                "listed path must be a file: {:?}",
                entry.path
            );
        }

        // Unreadable/missing directory: documented empty Vec.
        assert_eq!(
            list_glb_assets(&dir.path.join("__missing_dir__")),
            Vec::new()
        );
    }

    #[test]
    fn refresh_assets_updates_entries_from_dir_text() {
        let dir = TempDir::new("refresh_assets");
        std::fs::write(dir.path.join("b.glb"), b"bb").expect("write b.glb");
        std::fs::write(dir.path.join("a.glb"), b"a").expect("write a.glb");

        let mut state = EditorState::new();
        assert_eq!(state.asset_entries, Vec::new());
        state.asset_dir_text = dir.path.to_string_lossy().into_owned();
        refresh_assets(&mut state);
        let names: Vec<&str> = state
            .asset_entries
            .iter()
            .map(|entry| entry.file_name.as_str())
            .collect();
        assert_eq!(names, vec!["a.glb", "b.glb"]);
        assert_eq!(state.asset_entries[0].size_bytes, 1);
        assert_eq!(state.asset_entries[1].size_bytes, 2);

        // Pointing the text at a missing directory clears the list.
        state.asset_dir_text = dir
            .path
            .join("__missing_dir__")
            .to_string_lossy()
            .into_owned();
        refresh_assets(&mut state);
        assert_eq!(state.asset_entries, Vec::new());
    }

    #[test]
    fn try_replace_model_ok_replaces_and_bumps_generation() {
        // Real fixtures distinguish old (Box: 2 nodes) from new
        // (Fox: 26 nodes) slot contents.
        let mut slot = Some(load_scene(&box_glb_path()).expect("real Box.glb must load"));
        let mut state = EditorState::new();
        state.selected_node = Some(1);
        state.load_error = Some("previous failure".to_owned());
        state.save_error = Some("previous save failure".to_owned());
        state.last_saved_path = Some(PathBuf::from("/tmp/old.dabiscene"));
        assert_eq!(state.model_generation, 0);

        let fox = load_scene(&fox_glb_path()).expect("real Fox.glb must load");
        try_replace_model(&mut state, &mut slot, Ok(fox));

        let loaded = slot.as_ref().expect("slot must stay populated");
        assert_eq!(loaded.scene.nodes.len(), 26);
        assert_eq!(state.selected_node, None);
        assert_eq!(state.load_error, None);
        // Save bookkeeping described the old scene: cleared.
        assert_eq!(state.save_error, None);
        assert_eq!(state.last_saved_path, None);
        assert_eq!(state.model_generation, 1);
    }

    #[test]
    fn try_replace_model_err_keeps_previous_scene_and_sets_error() {
        let mut slot = Some(load_scene(&box_glb_path()).expect("real Box.glb must load"));
        let mut state = EditorState::new();
        state.selected_node = Some(1);

        try_replace_model(
            &mut state,
            &mut slot,
            Err("read X.glb: fake failure".to_owned()),
        );

        // Previous scene retained untouched; only the error is recorded.
        let loaded = slot.as_ref().expect("slot must keep the previous scene");
        assert_eq!(loaded.scene.nodes.len(), 2);
        assert_eq!(loaded.viewport_mesh().name, "Mesh");
        assert_eq!(state.selected_node, Some(1));
        assert_eq!(state.model_generation, 0);
        assert_eq!(
            state.load_error.as_deref(),
            Some("read X.glb: fake failure")
        );
    }

    #[test]
    fn scene_save_path_for_replaces_extension_and_appends() {
        // Documented example: same directory, extension replaced.
        assert_eq!(
            scene_save_path_for(Path::new("fixtures/glb/Box.glb")),
            PathBuf::from("fixtures/glb/Box.dabiscene")
        );
        assert_eq!(
            scene_save_path_for(Path::new("/tmp/models/Fox.glb")),
            PathBuf::from("/tmp/models/Fox.dabiscene")
        );
        // Only the last extension is replaced.
        assert_eq!(
            scene_save_path_for(Path::new("archive.tar.glb")),
            PathBuf::from("archive.tar.dabiscene")
        );
        // No extension: appended.
        assert_eq!(
            scene_save_path_for(Path::new("dir/model")),
            PathBuf::from("dir/model.dabiscene")
        );
        assert_eq!(
            scene_save_path_for(Path::new("model")),
            PathBuf::from("model.dabiscene")
        );
        // Hidden names: the leading dot stays part of the stem.
        assert_eq!(
            scene_save_path_for(Path::new("dir/.hidden.glb")),
            PathBuf::from("dir/.hidden.dabiscene")
        );
        assert_eq!(
            scene_save_path_for(Path::new("dir/.hidden")),
            PathBuf::from("dir/.hidden.dabiscene")
        );
        // Bare file name stays bare.
        assert_eq!(
            scene_save_path_for(Path::new("Box.glb")),
            PathBuf::from("Box.dabiscene")
        );
    }

    #[test]
    fn save_loaded_scene_roundtrip_preserves_mutated_translation_box() {
        // Real Box (2 nodes, node 1 holds the mesh): simulate an
        // Inspector translation edit, save to a TEMP .dabiscene
        // (never into fixtures/), and load it back via dabi_scene.
        let mut loaded = load_scene(&box_glb_path()).expect("real Box.glb must load");
        assert_eq!(loaded.scene.nodes.len(), 2);
        let original_name = loaded.scene.name.clone();
        loaded.scene.nodes[1].translation = [9.0, 9.0, 9.0];

        let dir = TempDir::new("save_box");
        let saved_path = dir.path.join("Box.dabiscene");
        save_loaded_scene(&loaded, &saved_path).expect("save to temp must succeed");
        assert!(saved_path.is_file(), "saved .dabiscene must exist");

        let roundtripped =
            dabi_scene::load_scene(&saved_path).expect("saved .dabiscene must load back");
        assert_eq!(roundtripped.name, original_name);
        assert_eq!(roundtripped.nodes.len(), 2);
        assert_eq!(roundtripped.nodes[1].translation, [9.0, 9.0, 9.0]);
        assert_eq!(
            roundtripped.nodes[0].translation,
            loaded.scene.nodes[0].translation
        );
        assert_eq!(roundtripped.meshes.len(), 1);
    }

    #[test]
    fn save_loaded_scene_roundtrip_fox_preserves_skins_and_animations() {
        // The additive serde fields (skins/textures/animations) must
        // survive the .dabiscene roundtrip for a skinned, animated
        // scene: Fox has exactly 1 skin and 3 clips.
        let loaded = load_scene(&fox_glb_path()).expect("real Fox.glb must load");
        assert_eq!(loaded.scene.skins.len(), 1);
        assert_eq!(loaded.scene.animations.len(), 3);

        let dir = TempDir::new("save_fox");
        let saved_path = dir.path.join("Fox.dabiscene");
        save_loaded_scene(&loaded, &saved_path).expect("Fox save to temp must succeed");

        let roundtripped =
            dabi_scene::load_scene(&saved_path).expect("saved Fox .dabiscene must load back");
        assert_eq!(roundtripped.skins.len(), 1);
        assert_eq!(roundtripped.animations.len(), 3);
        assert_eq!(roundtripped.textures.len(), loaded.scene.textures.len());
        assert_eq!(roundtripped.nodes.len(), loaded.scene.nodes.len());
        assert_eq!(roundtripped.name, loaded.scene.name);
        // Joint data rides along: 24 joints on the preserved skin.
        assert_eq!(roundtripped.skins[0].joints.len(), 24);
    }

    #[test]
    fn apply_save_action_ok_writes_sibling_and_records_path() {
        // Loaded Box repointed at a temp source path (the source file
        // itself is never read by save): the action must write the
        // sibling .dabiscene, record it, clear save_error, and NOT
        // bump model_generation (saving does not change the scene).
        let dir = TempDir::new("apply_save_ok");
        let mut loaded = load_scene(&box_glb_path()).expect("real Box.glb must load");
        loaded.source_path = dir.path.join("Box.glb");
        loaded.scene.nodes[1].translation = [9.0, 9.0, 9.0];

        let mut state = EditorState::new();
        state.model_generation = 7;
        state.save_error = Some("stale failure".to_owned());

        let target = apply_save_action(&mut state, &loaded).expect("temp-dir save must succeed");
        let expected = dir.path.join("Box.dabiscene");
        assert_eq!(target, expected);
        assert!(expected.is_file(), "sibling .dabiscene must exist");
        assert_eq!(state.last_saved_path, Some(expected.clone()));
        assert_eq!(state.save_error, None);
        assert_eq!(state.model_generation, 7);

        let roundtripped =
            dabi_scene::load_scene(&expected).expect("apply_save output must load back");
        assert_eq!(roundtripped.nodes[1].translation, [9.0, 9.0, 9.0]);
        assert_eq!(roundtripped.name, loaded.scene.name);
    }

    #[test]
    fn apply_save_action_err_records_save_error_and_keeps_last_saved() {
        // Source path inside a nonexistent directory: the atomic
        // save's temp-file create fails. The error is recorded in
        // save_error (separate from load_error), last_saved_path is
        // left untouched, and model_generation does not move.
        let dir = TempDir::new("apply_save_err");
        let mut loaded = load_scene(&box_glb_path()).expect("real Box.glb must load");
        loaded.source_path = dir.path.join("__missing_dir__").join("Box.glb");

        let mut state = EditorState::new();
        state.model_generation = 3;
        state.last_saved_path = Some(PathBuf::from("keep.dabiscene"));

        let error = apply_save_action(&mut state, &loaded)
            .expect_err("save into a missing directory must fail");
        assert_ne!(error, "");
        assert_eq!(state.save_error.as_deref(), Some(error.as_str()));
        assert_eq!(state.last_saved_path, Some(PathBuf::from("keep.dabiscene")));
        assert_eq!(state.model_generation, 3);
        assert_eq!(state.load_error, None);
        // Nothing was written into the missing directory.
        assert!(!dir.path.join("__missing_dir__").exists());
    }

    #[test]
    fn list_asset_files_mixed_includes_glb_and_dabiscene_sorted() {
        // Mixed dir: .glb + .dabiscene (one uppercase each), a .txt
        // decoy, and directories named with loadable extensions
        // (must be ignored: not files). Sorted by file_name across
        // extensions (plain String order).
        let dir = TempDir::new("list_asset");
        std::fs::write(dir.path.join("zeta.glb"), b"12345").expect("write zeta.glb");
        std::fs::write(dir.path.join("Alpha.GLB"), b"abc").expect("write Alpha.GLB");
        std::fs::write(dir.path.join("middle.dabiscene"), b"1234").expect("write middle.dabiscene");
        std::fs::write(dir.path.join("Beta.DABISCENE"), b"ab").expect("write Beta.DABISCENE");
        std::fs::write(dir.path.join("notes.txt"), b"not a model").expect("write notes.txt");
        std::fs::create_dir(dir.path.join("folder.glb")).expect("create folder.glb dir");
        std::fs::create_dir(dir.path.join("scenes.dabiscene"))
            .expect("create scenes.dabiscene dir");

        let entries = list_asset_files(&dir.path);
        let names: Vec<&str> = entries
            .iter()
            .map(|entry| entry.file_name.as_str())
            .collect();
        assert_eq!(
            names,
            vec![
                "Alpha.GLB",
                "Beta.DABISCENE",
                "middle.dabiscene",
                "zeta.glb"
            ]
        );
        let sizes: Vec<u64> = entries.iter().map(|entry| entry.size_bytes).collect();
        assert_eq!(sizes, vec![3, 2, 4, 5]);
        for entry in &entries {
            assert_eq!(entry.path, dir.path.join(&entry.file_name));
            assert!(
                entry.path.is_file(),
                "listed path must be a file: {:?}",
                entry.path
            );
        }

        // `list_glb_assets` is preserved as the glb-only filter.
        let glb_entries = list_glb_assets(&dir.path);
        let glb_names: Vec<&str> = glb_entries
            .iter()
            .map(|entry| entry.file_name.as_str())
            .collect();
        assert_eq!(glb_names, vec!["Alpha.GLB", "zeta.glb"]);

        // Unreadable/missing directory: documented empty Vec.
        assert_eq!(
            list_asset_files(&dir.path.join("__missing_dir__")),
            Vec::new()
        );
    }

    #[test]
    fn load_scene_file_dispatches_glb_and_dabiscene() {
        // GLB still works through the dispatch wrapper, with the
        // same derivations as `load_scene`.
        let glb_loaded = load_scene_file(&box_glb_path()).expect("Box.glb via dispatch must load");
        assert_eq!(glb_loaded.source_path, box_glb_path());
        assert_eq!(glb_loaded.mesh_index, 0);
        assert_eq!(glb_loaded.scene.nodes.len(), 2);
        let direct = load_scene(&box_glb_path()).expect("real Box.glb must load");
        assert_eq!(glb_loaded.base_color, direct.base_color);

        // Save a mutated Box to a temp .dabiscene (E8 pattern:
        // never into fixtures/) and load it back through dispatch.
        let mut loaded = load_scene(&box_glb_path()).expect("real Box.glb must load");
        loaded.scene.nodes[1].translation = [9.0, 9.0, 9.0];
        let dir = TempDir::new("load_file_dabiscene");
        let saved_path = dir.path.join("Box.dabiscene");
        save_loaded_scene(&loaded, &saved_path).expect("save to temp must succeed");

        let back = load_scene_file(&saved_path).expect("saved .dabiscene must load back");
        assert_eq!(back.source_path, saved_path);
        assert_eq!(back.mesh_index, 0);
        assert_eq!(back.scene.nodes.len(), 2);
        assert_eq!(back.scene.nodes[1].translation, [9.0, 9.0, 9.0]);
        assert_eq!(
            back.scene.nodes[0].translation,
            loaded.scene.nodes[0].translation
        );
        assert_eq!(back.scene.meshes.len(), 1);
        assert_eq!(back.viewport_mesh().name, "Mesh");
        for (actual, want) in back.base_color.iter().zip(loaded.base_color) {
            assert!(
                (actual - want).abs() < 1e-6,
                "base_color {:?} vs {want:?}",
                back.base_color
            );
        }

        // Extension dispatch is case-insensitive (.DABISCENE too).
        let upper_path = dir.path.join("BoxUpper.DABISCENE");
        save_loaded_scene(&loaded, &upper_path).expect("save to uppercase temp must succeed");
        let back_upper =
            load_scene_file(&upper_path).expect("uppercase .DABISCENE must load via dispatch");
        assert_eq!(back_upper.source_path, upper_path);
        assert_eq!(back_upper.scene.nodes[1].translation, [9.0, 9.0, 9.0]);
    }

    #[test]
    fn load_scene_file_rejects_unknown_extensions() {
        // Dispatch happens before any filesystem access: these
        // paths need not exist. `.gltf` is documented unsupported
        // in this slice (browser/dispatch are glb+dabiscene only).
        for (path, shown) in [
            (PathBuf::from("model.txt"), "txt"),
            (PathBuf::from("model.gltf"), "gltf"),
            (PathBuf::from("model"), "<none>"),
        ] {
            let error = load_scene_file(&path).expect_err("unsupported extension must be Err");
            assert!(
                error.starts_with("unsupported scene file extension:"),
                "error must name the dispatch rejection: {error}"
            );
            assert!(error.contains(shown), "error must show {shown:?}: {error}");
        }
        // An existing .txt file is rejected the same way (the
        // check is on the extension, not on readability).
        let dir = TempDir::new("load_file_unknown");
        let txt_path = dir.path.join("notes.txt");
        std::fs::write(&txt_path, b"hello").expect("write notes.txt");
        let error = load_scene_file(&txt_path).expect_err("existing .txt must be Err");
        assert!(error.starts_with("unsupported scene file extension:"));
    }

    #[test]
    fn apply_save_after_dabiscene_load_overwrites_same_file() {
        // Load back a saved .dabiscene via dispatch, edit it, then
        // Inspector-save: the sibling derivation yields the same
        // .dabiscene path, so the save overwrites that file in
        // place (atomically, via save_scene) and the new content
        // loads back.
        let dir = TempDir::new("apply_save_dabiscene");
        let dabiscene_path = dir.path.join("Box.dabiscene");
        let mut original = load_scene(&box_glb_path()).expect("real Box.glb must load");
        original.scene.nodes[1].translation = [9.0, 9.0, 9.0];
        save_loaded_scene(&original, &dabiscene_path).expect("save to temp must succeed");

        let mut loaded = load_scene_file(&dabiscene_path).expect(".dabiscene must load back");
        assert_eq!(loaded.source_path, dabiscene_path);
        assert_eq!(loaded.scene.nodes[1].translation, [9.0, 9.0, 9.0]);
        loaded.scene.nodes[1].translation = [3.0, 4.0, 5.0];

        let mut state = EditorState::new();
        let target = apply_save_action(&mut state, &loaded).expect("temp-dir save must succeed");
        assert_eq!(target, dabiscene_path);
        assert_eq!(state.last_saved_path, Some(dabiscene_path.clone()));
        assert_eq!(state.save_error, None);

        let reloaded =
            load_scene_file(&dabiscene_path).expect("overwritten .dabiscene must load back");
        assert_eq!(reloaded.source_path, dabiscene_path);
        assert_eq!(reloaded.scene.nodes.len(), 2);
        assert_eq!(reloaded.scene.nodes[1].translation, [3.0, 4.0, 5.0]);
    }

    #[test]
    fn assets_tab_draws_mixed_glb_and_dabiscene_dir_without_panic() {
        // Dummy contents are fine here: with no click input the tab
        // only lists entries (click-to-load dispatch is covered by
        // the load_scene_file tests above). Refresh must now list
        // the .dabiscene beside the .glb.
        let dir = TempDir::new("assets_mixed");
        std::fs::write(dir.path.join("one.glb"), b"one").expect("write one.glb");
        std::fs::write(dir.path.join("two.dabiscene"), b"two!").expect("write two.dabiscene");
        std::fs::write(dir.path.join("notes.txt"), b"ignored").expect("write notes.txt");

        let mut state = EditorState::new();
        state.dock_state = egui_dock::DockState::new(vec![EditorTab::Assets]);
        state.asset_dir_text = dir.path.to_string_lossy().into_owned();
        refresh_assets(&mut state);
        let names: Vec<&str> = state
            .asset_entries
            .iter()
            .map(|entry| entry.file_name.as_str())
            .collect();
        assert_eq!(names, vec!["one.glb", "two.dabiscene"]);

        let mut loaded_slot = Some(load_scene(&box_glb_path()).expect("real Box.glb must load"));
        draw_one_frame(&mut state, &mut loaded_slot);
        assert_eq!(state.model_generation, 0);
        assert_eq!(
            loaded_slot
                .as_ref()
                .expect("slot untouched")
                .scene
                .nodes
                .len(),
            2
        );
    }

    #[test]
    fn dabiscene_loadback_smoke_model() {
        // Load-back proof headlessly: save the real Box to a temp
        // .dabiscene, load it back via dispatch, then run the
        // headless smoke on the .dabiscene path — the viewport
        // render must produce the same non-clear pixel count as
        // the GLB source (Box.glb: 52549), proving the saved scene
        // renders identically. Same GPU-skip semantics as
        // `headless_smoke_reports_renderer_ok_or_no_adapter`: only
        // a missing adapter/device may skip; a load/render failure
        // panics.
        let loaded = load_scene(&box_glb_path()).expect("real Box.glb must load");
        let dir = TempDir::new("dabiscene_smoke");
        let saved_path = dir.path.join("Box.dabiscene");
        save_loaded_scene(&loaded, &saved_path).expect("save to temp must succeed");

        let back = load_scene_file(&saved_path).expect("saved .dabiscene must load back");
        assert_eq!(back.source_path, saved_path);
        assert_eq!(back.scene.nodes.len(), 2);
        assert_eq!(back.viewport_mesh().name, "Mesh");

        match run_headless_smoke(&saved_path) {
            Ok(summary) => {
                assert!(summary.contains("renderer_ok=true"), "summary: {summary}");
                assert!(
                    summary.contains("viewport_nonclear=52549 "),
                    "dabiscene Box smoke must match the GLB Box count: {summary}"
                );
            }
            Err(error) => {
                let lower = error.to_lowercase();
                if lower.contains("adapter")
                    || lower.contains("noadapter")
                    || lower.contains("device")
                {
                    eprintln!("skipping dabiscene loadback smoke GPU assertions: {error}");
                } else {
                    panic!(
                        "unexpected dabiscene smoke failure (expected only no-adapter on GPU-less hosts): {error}"
                    );
                }
            }
        }
    }

    #[test]
    fn inspector_save_section_draws_with_and_without_scene() {
        // Inspector tab with a loaded Box + preset save bookkeeping:
        // the save section (target label, button, last-saved label,
        // red save_error label) draws without panic; with no click
        // input the button does not fire, so the bookkeeping is
        // untouched (click → apply_save_action is covered above).
        let mut loaded_slot = Some(load_scene(&box_glb_path()).expect("real Box.glb must load"));
        let mut state = EditorState::new();
        state.dock_state = egui_dock::DockState::new(vec![EditorTab::Inspector]);
        state.last_saved_path = Some(PathBuf::from("/tmp/Box.dabiscene"));
        state.save_error = Some("fake save failure for draw test".to_owned());
        draw_one_frame(&mut state, &mut loaded_slot);
        assert_eq!(
            state.last_saved_path,
            Some(PathBuf::from("/tmp/Box.dabiscene"))
        );
        assert_eq!(
            state.save_error.as_deref(),
            Some("fake save failure for draw test")
        );
        assert_eq!(state.model_generation, 0);

        // No scene loaded: the save section shows "No scene loaded"
        // instead of the button; the draw still executes.
        let mut state = EditorState::new();
        state.dock_state = egui_dock::DockState::new(vec![EditorTab::Inspector]);
        draw_one_frame(&mut state, &mut None);
        assert_eq!(state.last_saved_path, None);
        assert_eq!(state.save_error, None);
    }

    #[test]
    fn assets_tab_draws_populated_dir_without_panic() {
        // Dummy .glb contents are fine here: with no click input the
        // tab only lists entries (click-to-load is covered at the
        // `try_replace_model` + `load_scene` level above).
        let dir = TempDir::new("assets_tab");
        std::fs::write(dir.path.join("one.glb"), b"one").expect("write one.glb");
        std::fs::write(dir.path.join("two.glb"), b"two!").expect("write two.glb");

        let mut state = EditorState::new();
        state.dock_state = egui_dock::DockState::new(vec![EditorTab::Assets]);
        state.asset_dir_text = dir.path.to_string_lossy().into_owned();
        refresh_assets(&mut state);
        assert_eq!(state.asset_entries.len(), 2);

        let mut loaded_slot = Some(load_scene(&box_glb_path()).expect("real Box.glb must load"));
        draw_one_frame(&mut state, &mut loaded_slot);
        // No click input in this pass: nothing loaded or replaced.
        assert_eq!(state.model_generation, 0);
        assert_eq!(
            loaded_slot
                .as_ref()
                .expect("slot untouched")
                .scene
                .nodes
                .len(),
            2
        );
    }

    fn node_helper(name: &str, children: Vec<usize>) -> NodeData {
        NodeData {
            name: name.to_owned(),
            children,
            ..NodeData::default()
        }
    }

    /// Run one pure-egui frame with `state`/`loaded` and assert the UI
    /// really produced shapes (same proof style as the other
    /// `draw_editor_ui` tests: headless draw executes, no panic).
    fn draw_one_frame(state: &mut EditorState, loaded: &mut Option<LoadedScene>) {
        let ctx = egui::Context::default();
        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(800.0, 600.0),
            )),
            time: Some(0.0),
            ..Default::default()
        };
        let output = ctx.run_pass(raw_input, |inner_ctx| {
            draw_editor_ui(
                inner_ctx,
                state,
                loaded,
                "Test Adapter (fake) backend=test",
                None,
            );
        });
        assert!(!output.shapes.is_empty(), "expected non-empty shapes");
        output.drop_without_applying_deltas();
    }

    #[test]
    fn hierarchy_roots_and_flatten_on_real_box_glb() {
        // Measured Box.glb: 2 unnamed nodes, 0 -> [1], node 1 has the
        // mesh. So roots=[0] and the flatten is the 2-node chain.
        let loaded = load_scene(&box_glb_path()).expect("real Box.glb must load");
        let nodes = &loaded.scene.nodes;
        assert_eq!(nodes.len(), 2);
        assert_eq!(hierarchy_roots(nodes), vec![0]);
        assert_eq!(
            flatten_hierarchy(nodes, HIERARCHY_MAX_DEPTH),
            vec![(0, 0), (1, 1)]
        );
        // Depth cap: max_depth 0 emits only the roots.
        assert_eq!(flatten_hierarchy(nodes, 0), vec![(0, 0)]);
    }

    #[test]
    fn hierarchy_roots_and_flatten_on_real_fox_glb() {
        // Measured Fox.glb: 26 nodes, glTF scene roots 0 and 1
        // ("root" -> joint chain, "fox" mesh node), every node
        // reachable exactly once (a proper tree).
        let loaded = load_scene(&fox_glb_path()).expect("real Fox.glb must load");
        let nodes = &loaded.scene.nodes;
        assert_eq!(nodes.len(), 26);
        assert_eq!(hierarchy_roots(nodes), vec![0, 1]);
        let flattened = flatten_hierarchy(nodes, HIERARCHY_MAX_DEPTH);
        assert_eq!(flattened.len(), 26);
        assert_eq!(flattened.first(), Some(&(0, 0)));
        assert_eq!(flattened.get(1), Some(&(2, 1)));
        // Fox's mesh node is index 1 (second root, depth 0).
        assert!(
            flattened.contains(&(1, 0)),
            "flatten must include the fox mesh root: {flattened:?}"
        );
        assert_eq!(nodes[1].mesh, Some(0));
    }

    #[test]
    fn hierarchy_helpers_chain_diamond_cycle_and_oob() {
        // Chain + second root.
        let chain = vec![
            node_helper("a", vec![1]),
            node_helper("b", vec![2]),
            node_helper("c", vec![]),
            node_helper("d", vec![]),
        ];
        assert_eq!(hierarchy_roots(&chain), vec![0, 3]);
        assert_eq!(
            flatten_hierarchy(&chain, HIERARCHY_MAX_DEPTH),
            vec![(0, 0), (1, 1), (2, 2), (3, 0)]
        );

        // Diamond: shared child 3 is tree-unfolded under both parents.
        let diamond = vec![
            node_helper("root", vec![1, 2]),
            node_helper("left", vec![3]),
            node_helper("right", vec![3]),
            node_helper("leaf", vec![]),
        ];
        assert_eq!(hierarchy_roots(&diamond), vec![0]);
        assert_eq!(
            flatten_hierarchy(&diamond, HIERARCHY_MAX_DEPTH),
            vec![(0, 0), (1, 1), (3, 2), (2, 1), (3, 2)]
        );

        // Cycle reachable from a root (top -> 0 -> 1 -> 0) plus an
        // out-of-range child: back-edge and OOB are omitted, walk ends.
        let cyclic = vec![
            node_helper("zero", vec![1, 99]),
            node_helper("one", vec![0]),
            node_helper("top", vec![0]),
        ];
        assert_eq!(hierarchy_roots(&cyclic), vec![2]);
        assert_eq!(
            flatten_hierarchy(&cyclic, HIERARCHY_MAX_DEPTH),
            vec![(2, 0), (0, 1), (1, 2)]
        );

        // Pure cycle: no roots, empty flatten/callers handle it.
        let pure_cycle = vec![node_helper("x", vec![1]), node_helper("y", vec![0])];
        assert_eq!(hierarchy_roots(&pure_cycle), Vec::<usize>::new());
        assert_eq!(
            flatten_hierarchy(&pure_cycle, HIERARCHY_MAX_DEPTH),
            Vec::<(usize, usize)>::new()
        );

        // Empty scene.
        assert_eq!(hierarchy_roots(&[]), Vec::<usize>::new());
        assert_eq!(
            flatten_hierarchy(&[], HIERARCHY_MAX_DEPTH),
            Vec::<(usize, usize)>::new()
        );
    }

    #[test]
    fn hierarchy_tab_draws_malformed_scene_without_panic() {
        // Cycle + OOB child + self-loop reachable from root 3: the
        // defensive renderer must draw (missing/cycle labels) and
        // terminate, never panic. Pure draw proof (no click input):
        // selection-on-click is egui widget behavior bound in
        // render_hierarchy_node, exercised by a user drag/click.
        let scene = CanonicalScene {
            nodes: vec![
                node_helper("zero", vec![1, 99]),
                node_helper("", vec![0, 1]),
                node_helper("self", vec![2]),
                node_helper("top", vec![0, 2]),
            ],
            ..CanonicalScene::default()
        };
        let mut loaded_slot = Some(LoadedScene {
            scene,
            mesh_index: 0,
            base_color: [1.0, 1.0, 1.0, 1.0],
            source_path: PathBuf::from("synthetic.glb"),
        });
        let mut state = EditorState::new();
        state.dock_state = egui_dock::DockState::new(vec![EditorTab::Hierarchy]);
        draw_one_frame(&mut state, &mut loaded_slot);
        // No click input in this pass: selection untouched.
        assert_eq!(state.selected_node, None);
    }

    #[test]
    fn hierarchy_tab_without_scene_and_inspector_selection_draw() {
        // Hierarchy with no scene: "No scene loaded" label path.
        let mut state = EditorState::new();
        state.dock_state = egui_dock::DockState::new(vec![EditorTab::Hierarchy]);
        draw_one_frame(&mut state, &mut None);

        // Inspector with a real Box scene + selection: node section
        // (name/mesh/rotation/scale labels + translation sliders
        // bound to the scene node) draws; with no drag input the
        // translation binding leaves the values untouched this frame.
        let mut loaded_slot = Some(load_scene(&box_glb_path()).expect("real Box.glb must load"));
        loaded_slot.as_mut().expect("just loaded").scene.nodes[1].translation = [0.25, -0.5, 2.0];
        let mut state = EditorState::new();
        state.dock_state = egui_dock::DockState::new(vec![EditorTab::Inspector]);
        state.selected_node = Some(1);
        draw_one_frame(&mut state, &mut loaded_slot);
        assert_eq!(state.selected_node, Some(1));
        assert_eq!(
            loaded_slot.as_ref().expect("just loaded").scene.nodes[1].translation,
            [0.25, -0.5, 2.0]
        );

        // Stale selection index: falls back to the select-a-node
        // label instead of panicking.
        let mut state = EditorState::new();
        state.dock_state = egui_dock::DockState::new(vec![EditorTab::Inspector]);
        state.selected_node = Some(99);
        draw_one_frame(&mut state, &mut loaded_slot);
        assert_eq!(state.selected_node, Some(99));

        // Inspector with selection but no scene: same fallback label.
        let mut state = EditorState::new();
        state.dock_state = egui_dock::DockState::new(vec![EditorTab::Inspector]);
        state.selected_node = Some(0);
        draw_one_frame(&mut state, &mut None);

        // Real Fox hierarchy (26 nodes incl. the joint chain) draws
        // as the active Hierarchy tab.
        let mut fox_slot = Some(load_scene(&fox_glb_path()).expect("real Fox.glb must load"));
        let mut state = EditorState::new();
        state.dock_state = egui_dock::DockState::new(vec![EditorTab::Hierarchy]);
        draw_one_frame(&mut state, &mut fox_slot);
        assert_eq!(state.selected_node, None);
    }

    #[test]
    fn clamp_clear_color_clamps_and_nan_to_zero() {
        let mut state = EditorState::new();
        state.clear_color = [2.0, -1.0, f32::NAN];
        state.clamp_clear_color();
        assert_eq!(state.clear_color, [1.0, 0.0, 0.0]);

        state.clear_color = [f32::INFINITY, f32::NEG_INFINITY, 0.5];
        state.clamp_clear_color();
        assert_eq!(state.clear_color, [1.0, 0.0, 0.5]);

        state.clear_color = [0.25, 0.5, 0.75];
        state.clamp_clear_color();
        assert_eq!(state.clear_color, [0.25, 0.5, 0.75]);
    }

    #[test]
    fn reset_restores_default_clear_color() {
        let mut state = EditorState::new();
        state.clear_color = [0.9, 0.1, 0.0];
        state.reset_clear_color();
        assert_eq!(state.clear_color, DEFAULT_CLEAR_COLOR);
    }

    #[test]
    fn wgpu_clear_color_is_opaque_and_clamped() {
        let mut state = EditorState::new();
        state.clear_color = [2.0, f32::NAN, 0.25];
        let color = state.wgpu_clear_color();
        assert_eq!(
            color,
            wgpu::Color {
                r: 1.0,
                g: 0.0,
                b: 0.25,
                a: 1.0
            }
        );
        // wgpu_clear_color clamps on a copy; the state is untouched.
        assert_eq!(state.clear_color[0], 2.0);
        assert!(state.clear_color[1].is_nan());
    }

    #[test]
    fn draw_editor_ui_runs_without_gpu_and_clamps() {
        // Pure UI pass (no device/window): proves draw_editor_ui
        // executes, produces shapes, and clamps out-of-range state.
        let ctx = egui::Context::default();
        let mut state = EditorState::new();
        state.clear_color = [2.0, -1.0, f32::NAN];
        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(800.0, 600.0),
            )),
            time: Some(0.0),
            ..Default::default()
        };
        let mut loaded_slot: Option<LoadedScene> = None;
        let output = ctx.run_pass(raw_input, |inner_ctx| {
            draw_editor_ui(
                inner_ctx,
                &mut state,
                &mut loaded_slot,
                "Test Adapter (fake) backend=test",
                None,
            );
        });
        // The UI really produced shapes (heading/sliders/labels).
        assert!(!output.shapes.is_empty(), "expected non-empty shapes");
        // Deltas must be cleared before drop (egui 0.38 Drop assert).
        output.drop_without_applying_deltas();
        // draw_editor_ui clamps after the DockArea show regardless of
        // the active tab (this pass shows the Viewport tab, so the
        // Inspector sliders are not even drawn); the pure NaN→0.0 rule
        // is pinned by clamp_clear_color_clamps_and_nan_to_zero.
        assert_eq!(state.clear_color[0], 1.0);
        assert_eq!(state.clear_color[1], 0.0);
        assert!(
            (0.0..=1.0).contains(&state.clear_color[2]),
            "B must be in range after the UI pass, got {}",
            state.clear_color[2]
        );
        // The host increments the counter, not the UI function.
        assert_eq!(state.frame_count, 0);
    }

    #[test]
    fn draw_editor_ui_with_viewport_texture_runs_without_gpu() {
        // Pure UI pass with a (backend-unknown) user texture id: proves
        // the Some branch executes and produces shapes headlessly. The
        // id is not backed by a real GPU texture here — egui paints an
        // error placeholder and still tessellates; the real registered
        // texture path is the windowed host (UNVERIFIED) plus the
        // headless mesh render proof below.
        let ctx = egui::Context::default();
        let mut state = EditorState::new();
        state.load_error = Some("fake load error for test".to_owned());
        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(800.0, 600.0),
            )),
            time: Some(0.0),
            ..Default::default()
        };
        let mut loaded_slot: Option<LoadedScene> = None;
        let output = ctx.run_pass(raw_input, |inner_ctx| {
            draw_editor_ui(
                inner_ctx,
                &mut state,
                &mut loaded_slot,
                "Test Adapter (fake) backend=test",
                Some(egui::TextureId::User(999_001)),
            );
        });
        assert!(!output.shapes.is_empty(), "expected non-empty shapes");
        output.drop_without_applying_deltas();
        // No drag input in this pass: orbit angles untouched.
        assert_eq!(state.yaw, DEFAULT_YAW);
        assert_eq!(state.pitch, DEFAULT_PITCH);
    }

    /// Headless proof of the windowed viewport registration path:
    /// render the Box mesh into a real `render_mesh_texture` texture,
    /// register its (sRGB) view with `egui_wgpu::Renderer`, draw one
    /// egui frame showing it, and assert a Validation error scope
    /// captured nothing. egui-wgpu 0.38 docs state native textures
    /// "must have format `Rgba8Unorm`"; this test proves the spec'd
    /// `Rgba8UnormSrgb` texture (sample type Float/filterable in
    /// egui-wgpu's bind-group layout) is accepted on this backend.
    /// The actual windowed present path remains UNVERIFIED (no GUI).
    // Long on purpose: the whole register→frame→submit pipeline is
    // walked once, inline, so the proof reads top-to-bottom.
    #[allow(clippy::too_many_lines)]
    #[test]
    fn headless_viewport_texture_registers_and_renders() {
        use std::future::Future;
        let loaded = load_scene(&box_glb_path()).expect("real Box.glb must load");
        let mesh = loaded.viewport_mesh();
        let gpu = match pollster::block_on(dabi_platform::request_headless_device()) {
            Ok(gpu) => gpu,
            Err(error) => {
                eprintln!("skipping viewport registration test (no GPU): {error}");
                return;
            }
        };
        let device = gpu.device();
        let queue = gpu.queue();

        let mut renderer = egui_wgpu::Renderer::new(
            device,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            egui_wgpu::RendererOptions::default(),
        );
        let mesh_renderer = dabi_render::OffscreenRenderer::new_from_handles(device, queue);

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let texture = mesh_renderer
            .render_mesh_texture(
                mesh,
                viewport_mvp(
                    &loaded.scene,
                    &loaded,
                    DEFAULT_YAW,
                    DEFAULT_PITCH,
                    640.0 / 480.0,
                ),
                loaded.base_color,
                640,
                480,
            )
            .expect("viewport texture must render");
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let texture_id = renderer.register_native_texture(device, &view, wgpu::FilterMode::Linear);

        let mut loaded_slot = Some(loaded);
        let ctx = egui::Context::default();
        let mut state = EditorState::new();
        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(800.0, 600.0),
            )),
            time: Some(0.0),
            ..Default::default()
        };
        let output = ctx.run_pass(raw_input, |inner_ctx| {
            draw_editor_ui(
                inner_ctx,
                &mut state,
                &mut loaded_slot,
                "Test Adapter (fake) backend=test",
                Some(texture_id),
            );
        });

        let egui::FullOutput {
            platform_output: _,
            mut textures_delta,
            shapes,
            pixels_per_point,
            viewport_output: _,
        } = output;
        let pixels_per_point = if pixels_per_point.is_finite() && pixels_per_point > 0.0 {
            pixels_per_point
        } else {
            1.0
        };
        apply_texture_deltas(&mut renderer, device, queue, &mut textures_delta);
        let paint_jobs = ctx.tessellate(shapes, pixels_per_point);
        let screen_descriptor = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [800, 600],
            pixels_per_point,
        };
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("dabi_editor viewport test target"),
            size: wgpu::Extent3d {
                width: 800,
                height: 600,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("dabi_editor viewport test encoder"),
        });
        let user_command_buffers =
            renderer.update_buffers(device, queue, &mut encoder, &paint_jobs, &screen_descriptor);
        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("dabi_editor viewport test pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(state.wgpu_clear_color()),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            renderer.render(&mut pass.forget_lifetime(), &paint_jobs, &screen_descriptor);
        }
        queue.submit(std::iter::chain(
            user_command_buffers,
            std::iter::once(encoder.finish()),
        ));
        free_expired_textures(&mut renderer, &mut textures_delta);
        wait_for_gpu_completion(device, queue).expect("submitted frame must complete");
        drop(textures_delta);

        // Drive the error-scope pop future to completion (same manual
        // poll loop dabi_render uses; pop futures are ready on
        // wgpu-core backends).
        let mut pop_future = std::pin::pin!(scope.pop());
        let waker = std::task::Waker::noop();
        let mut poll_ctx = std::task::Context::from_waker(waker);
        let mut iterations = 0_u32;
        let validation_error = loop {
            match pop_future.as_mut().poll(&mut poll_ctx) {
                std::task::Poll::Ready(error) => break error,
                std::task::Poll::Pending => {
                    iterations += 1;
                    assert!(iterations < 1000, "error scope pop never resolved");
                    device
                        .poll(wgpu::PollType::wait_indefinitely())
                        .expect("device poll");
                }
            }
        };
        assert!(
            validation_error.is_none(),
            "no validation error expected, got: {validation_error:?}"
        );
        // Keep the registered texture alive until after the frame;
        // dropping it here mirrors the windowed host's replacement.
        renderer.free_texture(&texture_id);
    }

    fn box_animated_glb_path() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/glb/BoxAnimated.glb")
    }

    fn translation_sampler(
        times: Vec<f32>,
        interpolation: Interpolation,
        outputs: Vec<[f32; 3]>,
    ) -> AnimSampler {
        AnimSampler {
            times,
            interpolation,
            outputs: AnimOutputs::Translation(outputs),
        }
    }

    fn assert_arr3_near(actual: [f32; 3], expected: [f32; 3], eps: f32, what: &str) {
        for (a, e) in actual.iter().zip(expected) {
            assert!(
                (a - e).abs() <= eps,
                "{what}: actual {actual:?}, expected {expected:?}"
            );
        }
    }

    #[test]
    fn sampler_linear_translation_clamps_ends_and_single_key() {
        let sampler = translation_sampler(
            vec![1.0, 3.0],
            Interpolation::Linear,
            vec![[0.0, 0.0, 0.0], [4.0, 2.0, -1.0]],
        );
        assert_arr3_near(
            sample_translation(&sampler, 2.0).expect("midpoint"),
            [2.0, 1.0, -0.5],
            1e-6,
            "linear midpoint",
        );
        // Clamped to the key range at both ends.
        assert_eq!(sample_translation(&sampler, -5.0), Some([0.0, 0.0, 0.0]));
        assert_eq!(sample_translation(&sampler, 99.0), Some([4.0, 2.0, -1.0]));
        assert_eq!(sample_translation(&sampler, 1.0), Some([0.0, 0.0, 0.0]));
        assert_eq!(sample_translation(&sampler, 3.0), Some([4.0, 2.0, -1.0]));

        let single = translation_sampler(vec![2.0], Interpolation::Linear, vec![[1.0, 2.0, 3.0]]);
        assert_eq!(sample_translation(&single, 0.0), Some([1.0, 2.0, 3.0]));
        assert_eq!(sample_translation(&single, 8.0), Some([1.0, 2.0, 3.0]));

        let empty = translation_sampler(vec![], Interpolation::Linear, vec![]);
        assert_eq!(sample_translation(&empty, 0.0), None);
        assert_eq!(sample_translation(&sampler, f32::NAN), None);
    }

    #[test]
    fn sampler_step_holds_segment_key_until_next() {
        let sampler = translation_sampler(
            vec![0.0, 1.0, 2.0],
            Interpolation::Step,
            vec![[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0]],
        );
        assert_eq!(sample_translation(&sampler, 0.0), Some([0.0, 0.0, 0.0]));
        assert_eq!(sample_translation(&sampler, 0.999), Some([0.0, 0.0, 0.0]));
        assert_eq!(sample_translation(&sampler, 1.0), Some([10.0, 0.0, 0.0]));
        assert_eq!(sample_translation(&sampler, 1.5), Some([10.0, 0.0, 0.0]));
        assert_eq!(sample_translation(&sampler, 2.0), Some([20.0, 0.0, 0.0]));
        assert_eq!(sample_translation(&sampler, 50.0), Some([20.0, 0.0, 0.0]));
    }

    #[test]
    fn sampler_cubic_hermite_zero_and_out_tangent_cases() {
        // Two keys, values 0 -> 2 on X, zero tangents: the Hermite
        // midpoint is smoothstep(0.5) * (v0 + v1) = 1.0.
        let zero_tangents = translation_sampler(
            vec![0.0, 1.0],
            Interpolation::CubicSpline,
            vec![
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0], // key0 in/val/out
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [0.0, 0.0, 0.0], // key1 in/val/out
            ],
        );
        let mid = sample_translation(&zero_tangents, 0.5).expect("cubic midpoint");
        assert!((mid[0] - 1.0).abs() < 1e-6, "cubic midpoint {mid:?} != 1.0");
        assert_eq!(
            sample_translation(&zero_tangents, 0.0),
            Some([0.0, 0.0, 0.0])
        );
        assert_eq!(
            sample_translation(&zero_tangents, 1.0),
            Some([2.0, 0.0, 0.0])
        );
        assert_eq!(
            sample_translation(&zero_tangents, -3.0),
            Some([0.0, 0.0, 0.0])
        );
        assert_eq!(
            sample_translation(&zero_tangents, 9.0),
            Some([2.0, 0.0, 0.0])
        );

        // Out-tangent of key0 = 2 (per second), dt = 1, u = 0.5:
        // h10(0.5) = 0.125, so x = 0.5*0 + 1*0.125*2 + 0.5*2 + 0 = 1.25.
        let out_tangent = translation_sampler(
            vec![0.0, 1.0],
            Interpolation::CubicSpline,
            vec![
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ],
        );
        let mid = sample_translation(&out_tangent, 0.5).expect("cubic out-tangent midpoint");
        assert!(
            (mid[0] - 1.25).abs() < 1e-6,
            "cubic out-tangent midpoint {mid:?} != 1.25"
        );
    }

    #[test]
    fn sampler_rotation_slerp_step_and_cubic() {
        let s45 = core::f32::consts::FRAC_1_SQRT_2;
        // LINEAR: identity -> 180 deg about X; midpoint is 90 deg
        // about X: (sin45, 0, 0, cos45).
        let linear = AnimSampler {
            times: vec![0.0, 1.0],
            interpolation: Interpolation::Linear,
            outputs: AnimOutputs::Rotation(vec![[0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0]]),
        };
        let mid = sample_rotation(&linear, 0.5).expect("slerp midpoint");
        assert!((mid[0] - s45).abs() < 1e-5, "slerp mid x {mid:?}");
        assert!(
            mid[1].abs() < 1e-6 && mid[2].abs() < 1e-6,
            "slerp mid yz {mid:?}"
        );
        assert!((mid[3] - s45).abs() < 1e-5, "slerp mid w {mid:?}");
        assert_eq!(sample_rotation(&linear, 0.0), Some([0.0, 0.0, 0.0, 1.0]));

        // STEP holds the key verbatim.
        let step = AnimSampler {
            interpolation: Interpolation::Step,
            ..linear.clone()
        };
        assert_eq!(sample_rotation(&step, 0.9), Some([0.0, 0.0, 0.0, 1.0]));
        assert_eq!(sample_rotation(&step, 1.0), Some([1.0, 0.0, 0.0, 0.0]));

        // CUBICSPLINE: Hermite then normalize. Values (0,0,0,2) ->
        // (0,0,0,4) with zero tangents give (0,0,0,3) at the
        // midpoint, normalized to identity.
        let cubic = AnimSampler {
            times: vec![0.0, 1.0],
            interpolation: Interpolation::CubicSpline,
            outputs: AnimOutputs::Rotation(vec![
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 2.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 4.0],
                [0.0, 0.0, 0.0, 0.0],
            ]),
        };
        let mid = sample_rotation(&cubic, 0.5).expect("cubic rotation midpoint");
        assert!(
            (mid[3] - 1.0).abs() < 1e-6,
            "cubic rotation normalized {mid:?}"
        );

        // All-zero cubic values normalize to zero length -> None.
        let zero = AnimSampler {
            outputs: AnimOutputs::Rotation(vec![[0.0; 4]; 6]),
            ..cubic.clone()
        };
        assert_eq!(sample_rotation(&zero, 0.5), None);
    }

    #[test]
    fn sampler_weights_linear_step_cubic() {
        let linear = AnimSampler {
            times: vec![0.0, 2.0],
            interpolation: Interpolation::Linear,
            outputs: AnimOutputs::Weights(vec![0.0, 10.0, 2.0, 20.0]),
        };
        assert_eq!(sample_weights(&linear, 1.0), Some(vec![1.0, 15.0]));
        let step = AnimSampler {
            interpolation: Interpolation::Step,
            ..linear.clone()
        };
        assert_eq!(sample_weights(&step, 1.5), Some(vec![0.0, 10.0]));
        assert_eq!(sample_weights(&step, 2.0), Some(vec![2.0, 20.0]));
        // Cubic, 2 components/key, zero tangents: midpoint averages.
        let cubic = AnimSampler {
            times: vec![0.0, 1.0],
            interpolation: Interpolation::CubicSpline,
            outputs: AnimOutputs::Weights(vec![
                0.0, 0.0, 0.0, 10.0, 0.0, 0.0, // key0 in/val/out
                0.0, 0.0, 2.0, 20.0, 0.0, 0.0, // key1 in/val/out
            ]),
        };
        assert_eq!(sample_weights(&cubic, 0.5), Some(vec![1.0, 15.0]));
    }

    #[test]
    fn samplers_reject_variant_and_count_mismatches() {
        let rotation_sampler = AnimSampler {
            times: vec![0.0, 1.0],
            interpolation: Interpolation::Linear,
            outputs: AnimOutputs::Rotation(vec![[0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0]]),
        };
        // Wrong outputs variant for the requested sampler shape.
        assert_eq!(sample_translation(&rotation_sampler, 0.5), None);
        assert_eq!(sample_scale(&rotation_sampler, 0.5), None);
        assert_eq!(sample_weights(&rotation_sampler, 0.5), None);
        let translation = translation_sampler(
            vec![0.0, 1.0],
            Interpolation::Linear,
            vec![[0.0; 3], [1.0; 3]],
        );
        assert_eq!(sample_rotation(&translation, 0.5), None);

        // Count mismatch: 2 times but 1 output.
        let short = translation_sampler(vec![0.0, 1.0], Interpolation::Linear, vec![[0.0; 3]]);
        assert_eq!(sample_translation(&short, 0.5), None);
        // Cubic count mismatch: 2 times need 6 outputs, got 2.
        let short_cubic = translation_sampler(
            vec![0.0, 1.0],
            Interpolation::CubicSpline,
            vec![[0.0; 3], [1.0; 3]],
        );
        assert_eq!(sample_translation(&short_cubic, 0.5), None);
        // Weights count not a multiple of the key count.
        let weights = AnimSampler {
            times: vec![0.0, 1.0],
            interpolation: Interpolation::Linear,
            outputs: AnimOutputs::Weights(vec![1.0, 2.0, 3.0]),
        };
        assert_eq!(sample_weights(&weights, 0.5), None);
        // Scale sampling works on a Scale variant (same shape).
        let scale_sampler = AnimSampler {
            times: vec![0.0, 1.0],
            interpolation: Interpolation::Linear,
            outputs: AnimOutputs::Scale(vec![[1.0; 3], [3.0; 3]]),
        };
        assert_eq!(sample_scale(&scale_sampler, 0.5), Some([2.0, 2.0, 2.0]));
    }

    #[test]
    fn posed_locals_and_duration_on_real_box_animated() {
        let loaded = load_scene(&box_animated_glb_path()).expect("real BoxAnimated.glb must load");
        let scene = &loaded.scene;
        assert_eq!(scene.animations.len(), 1, "BoxAnimated clip count");
        let clip = &scene.animations[0];
        assert_eq!(clip.channels.len(), 2);
        let duration = clip_duration(clip);
        assert!(
            (duration - 3.708_33).abs() < 1e-3,
            "duration {duration} vs 3.70833 (manifest accessor fact)"
        );

        // t=0: node0 translation is the first key (0,0,0); node2
        // rotation clamps to its first key (-0,-0,-0,-1) == identity.
        let locals_start = posed_local_matrices(scene, clip, 0.0);
        assert_eq!(locals_start.len(), scene.nodes.len());
        let origin0 = locals_start[0].transform_point3(Vec3::ZERO);
        assert!(origin0.y.abs() < 1e-6, "node0 y at t=0: {origin0:?}");
        assert_vec3_near(
            locals_start[2].transform_vector3(Vec3::Y),
            [0.0, 1.0, 0.0],
            1e-5,
            "node2 rotation at t=0 is identity",
        );

        // t=1.25: node0 translation key is (0, 2.52, 0) (manifest:
        // decoded output y = 2.5199999809265137).
        let locals_raised = posed_local_matrices(scene, clip, 1.25);
        let origin125 = locals_raised[0].transform_point3(Vec3::ZERO);
        assert!(
            origin125.y > 2.0,
            "node0 y at t=1.25 must have risen: {origin125:?}"
        );
        assert!(
            (origin125.y - 2.52).abs() < 1e-3,
            "node0 y at t=1.25 pinned to manifested 2.52, got {}",
            origin125.y
        );

        // t=2.5: node2 rotation key is (1,0,0,~0) = 180 deg about X,
        // mapping +Y to -Y.
        let locals_flipped = posed_local_matrices(scene, clip, 2.5);
        assert_vec3_near(
            locals_flipped[2].transform_vector3(Vec3::Y),
            [0.0, -1.0, 0.0],
            1e-3,
            "node2 rotation at t=2.5 is 180 deg about X",
        );

        // t beyond the end clamps: node0 back to the last key y=0.
        let locals_end = posed_local_matrices(scene, clip, 99.0);
        let origin_end = locals_end[0].transform_point3(Vec3::ZERO);
        assert!(
            origin_end.y.abs() < 1e-6,
            "node0 y clamped at end: {origin_end:?}"
        );
    }

    #[test]
    fn viewport_mvp_posed_none_clip_equals_static() {
        let loaded = load_scene(&box_animated_glb_path()).expect("real BoxAnimated.glb must load");
        let static_mvp = viewport_mvp(&loaded.scene, &loaded, DEFAULT_YAW, DEFAULT_PITCH, 1.0);
        assert_eq!(
            viewport_mvp_posed(
                &loaded.scene,
                &loaded,
                None,
                0.0,
                DEFAULT_YAW,
                DEFAULT_PITCH,
                1.0
            ),
            static_mvp
        );
        // A Some clip changes the posed MVP (node0 rises/flips the
        // inner box out of the outer one mid-clip).
        let posed = viewport_mvp_posed(
            &loaded.scene,
            &loaded,
            Some(&loaded.scene.animations[0]),
            1.875,
            DEFAULT_YAW,
            DEFAULT_PITCH,
            1.0,
        );
        assert_ne!(posed, static_mvp);
    }

    fn scene_with_clip(duration: f32) -> CanonicalScene {
        CanonicalScene {
            animations: vec![AnimClip {
                name: "test".to_owned(),
                channels: vec![],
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
    fn advance_playback_wraps_pauses_and_clamps_clip_index() {
        let scene = scene_with_clip(2.0);
        let mut state = EditorState::new();
        // Paused: no-op.
        state.playback.time = 1.9;
        advance_playback(&mut state, &scene, 0.5);
        assert_eq!(state.playback.time, 1.9);
        // Playing: 1.9 + 0.5 wraps modulo 2.0 to ~0.4.
        state.playback.playing = true;
        advance_playback(&mut state, &scene, 0.5);
        assert!(
            (state.playback.time - 0.4).abs() < 1e-6,
            "wrapped time {}",
            state.playback.time
        );
        // Large dt wraps repeatedly.
        advance_playback(&mut state, &scene, 5.0);
        assert!(
            (state.playback.time - 1.4).abs() < 1e-5,
            "multi-wrap {}",
            state.playback.time
        );
        // Negative/NaN dt: no-op.
        advance_playback(&mut state, &scene, -1.0);
        advance_playback(&mut state, &scene, f32::NAN);
        assert!((state.playback.time - 1.4).abs() < 1e-5);

        // Zero-duration clip pins time to 0 while playing.
        let zero_scene = CanonicalScene {
            animations: vec![AnimClip::default()],
            ..CanonicalScene::default()
        };
        state.playback.time = 3.0;
        advance_playback(&mut state, &zero_scene, 0.5);
        assert_eq!(state.playback.time, 0.0);

        // No clips: no-op (time retained).
        state.playback.time = 1.25;
        advance_playback(&mut state, &CanonicalScene::default(), 0.5);
        assert_eq!(state.playback.time, 1.25);
        assert_eq!(active_clip(&CanonicalScene::default(), &state), None);

        // Stale clip_index clamps to the last clip at the use site.
        state.playback.clip_index = 99;
        assert!(active_clip(&scene, &state).is_some());
        assert_eq!(
            active_clip(&scene, &state).map(|clip| clip.name.as_str()),
            Some("test")
        );
        // Fresh state defaults: paused at 0 on clip 0.
        let fresh = EditorState::new();
        assert!(!fresh.playback.playing);
        assert_eq!(fresh.playback.time, 0.0);
        assert_eq!(fresh.playback.clip_index, 0);
    }

    #[test]
    fn viewport_transport_draws_box_animated_and_advances() {
        // Viewport tab with the real animated fixture: transport
        // executes (combo + play button + slider) without panic,
        // and a playing state advances by predicted_dt (1/60
        // default in egui's RawInput) during draw_editor_ui.
        let mut loaded_slot =
            Some(load_scene(&box_animated_glb_path()).expect("real BoxAnimated.glb must load"));
        let mut state = EditorState::new();
        state.dock_state = egui_dock::DockState::new(vec![EditorTab::Viewport]);
        state.playback.playing = true;
        draw_one_frame(&mut state, &mut loaded_slot);
        assert!(
            (state.playback.time - (1.0 / 60.0)).abs() < 1e-5,
            "playing time must advance by predicted_dt, got {}",
            state.playback.time
        );

        // Paused: time untouched by the draw.
        let mut state = EditorState::new();
        state.dock_state = egui_dock::DockState::new(vec![EditorTab::Viewport]);
        state.playback.time = 1.0;
        draw_one_frame(&mut state, &mut loaded_slot);
        assert_eq!(state.playback.time, 1.0);
    }

    /// GPU proof that the posed MVP changes the rendered pixels:
    /// `BoxAnimated`'s inner box (mesh 0, the viewport mesh) flips
    /// 0->180 deg about X between t=1.25 and t=2.5 while node0
    /// lifts it; at the mid-flip t=1.875 the silhouette/scale fit
    /// differs from t=0. (At t=1.25 exactly the rotation is still
    /// identity and the pure ancestor translation is cancelled by
    /// the bounds fit, so t=1.875 is the differing time — measured
    /// in-test below and asserted.) `NoAdapter` skip follows the
    /// repo's GPU-test pattern.
    #[test]
    fn headless_posed_render_differs_between_times() {
        let loaded = load_scene(&box_animated_glb_path()).expect("real BoxAnimated.glb must load");
        let gpu = match pollster::block_on(dabi_platform::request_headless_device()) {
            Ok(gpu) => gpu,
            Err(error) => {
                eprintln!("skipping posed-render GPU test (no GPU): {error}");
                return;
            }
        };
        let device = gpu.device();
        let queue = gpu.queue();
        let renderer = dabi_render::OffscreenRenderer::new_from_handles(device, queue);
        let clip = &loaded.scene.animations[0];
        let render_at = |time: f32| {
            renderer
                .render_mesh(
                    loaded.viewport_mesh(),
                    viewport_mvp_posed(
                        &loaded.scene,
                        &loaded,
                        Some(clip),
                        time,
                        DEFAULT_YAW,
                        DEFAULT_PITCH,
                        1.0,
                    ),
                    loaded.base_color,
                    256,
                    256,
                )
                .expect("posed render must succeed")
        };
        let image_start = render_at(0.0);
        let image_mid_flip = render_at(1.875);
        let clear = [63_u8, 97, 153, 255];
        let count0 = image_start.non_clear_pixel_count(clear);
        let count1875 = image_mid_flip.non_clear_pixel_count(clear);
        let differing = image_start
            .rgba
            .as_chunks::<4>()
            .0
            .iter()
            .zip(image_mid_flip.rgba.as_chunks::<4>().0)
            .filter(|(a, b)| a != b)
            .count();
        eprintln!(
            "posed GPU evidence: t=0 nonclear={count0}, t=1.875 nonclear={count1875}, differing_pixels={differing}"
        );
        assert!(count0 > 0, "t=0 must render the inner box");
        assert!(count1875 > 0, "t=1.875 must render the inner box");
        assert!(
            differing > 0,
            "posed renders at t=0 vs t=1.875 must differ (nonclear {count0} vs {count1875})"
        );
    }

    fn assert_mat_near(actual: Mat4, expected: Mat4, eps: f32, what: &str) {
        for (idx, (a, e)) in actual
            .to_cols_array()
            .iter()
            .zip(expected.to_cols_array())
            .enumerate()
        {
            assert!(
                (a - e).abs() <= eps,
                "{what} element {idx}: {a} vs {e} (actual {actual:?} expected {expected:?})"
            );
        }
    }

    /// Root T(2,0,0) -> joint T(0,3,0) with the exact inverse-bind
    /// T(-2,-3,0): at the bind pose world*IBM cancels to identity.
    fn skin_test_scene() -> (CanonicalScene, SkinData) {
        let scene = CanonicalScene {
            nodes: vec![
                trs_node(
                    "root",
                    [2.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                    [1.0; 3],
                    None,
                    vec![1],
                ),
                trs_node(
                    "joint",
                    [0.0, 3.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                    [1.0; 3],
                    None,
                    Vec::new(),
                ),
            ],
            ..CanonicalScene::default()
        };
        let skin = SkinData {
            name: "test skin".to_owned(),
            joints: vec![1],
            inverse_bind_matrices: vec![
                Mat4::from_translation(Vec3::new(-2.0, -3.0, 0.0)).to_cols_array(),
            ],
            skeleton: Some(0),
        };
        (scene, skin)
    }

    #[test]
    fn skin_matrices_identity_at_bind_and_track_joint_motion() {
        let (scene, skin) = skin_test_scene();
        let locals: Vec<Mat4> = scene.nodes.iter().map(node_local_matrix).collect();

        // Bind pose + identity mesh world: world * IBM == I.
        let mats = skin_matrices(&scene, &skin, &locals, Mat4::IDENTITY);
        assert_eq!(mats.len(), 1);
        assert_mat_near(mats[0], Mat4::IDENTITY, 1e-6, "bind-pose skin matrix");

        // Joint local moves +1y (3 -> 4): skin becomes T(0,1,0).
        let mut moved = locals.clone();
        moved[1] = Mat4::from_translation(Vec3::new(0.0, 4.0, 0.0));
        let mats = skin_matrices(&scene, &skin, &moved, Mat4::IDENTITY);
        assert_mat_near(
            mats[0],
            Mat4::from_translation(Vec3::new(0.0, 1.0, 0.0)),
            1e-6,
            "joint moved +1y skin matrix",
        );
        assert_vec3_near(
            mats[0].transform_point3(Vec3::ZERO),
            [0.0, 1.0, 0.0],
            1e-6,
            "joint moved +1y origin",
        );

        // Mesh-node world factor: bind pose with mesh_world
        // T(10,0,0) leaves only its inverse, T(-10,0,0).
        let mats = skin_matrices(
            &scene,
            &skin,
            &locals,
            Mat4::from_translation(Vec3::new(10.0, 0.0, 0.0)),
        );
        assert_mat_near(
            mats[0],
            Mat4::from_translation(Vec3::new(-10.0, 0.0, 0.0)),
            1e-6,
            "mesh-world inverse factor",
        );
    }

    #[test]
    fn skin_matrices_fallbacks_for_missing_ibm_oob_joint_and_singular_world() {
        let (scene, _skin) = skin_test_scene();
        // No IBM entries at all + out-of-range and in-range joints,
        // empty pose locals: identity world * identity IBM == I.
        let skin = SkinData {
            name: String::new(),
            joints: vec![99, 0],
            inverse_bind_matrices: Vec::new(),
            skeleton: None,
        };
        let mats = skin_matrices(&scene, &skin, &[], Mat4::IDENTITY);
        assert_eq!(mats.len(), 2);
        assert_mat_near(mats[0], Mat4::IDENTITY, 1e-6, "oob joint fallback");
        assert_mat_near(mats[1], Mat4::IDENTITY, 1e-6, "missing IBM fallback");

        // Singular mesh world: documented identity-inverse fallback,
        // so the bind pose still cancels to identity.
        let (scene2, skin2) = skin_test_scene();
        let locals: Vec<Mat4> = scene2.nodes.iter().map(node_local_matrix).collect();
        let mats = skin_matrices(&scene2, &skin2, &locals, Mat4::ZERO);
        assert_mat_near(
            mats[0],
            Mat4::IDENTITY,
            1e-6,
            "singular mesh world fallback",
        );
    }

    fn fox_skin(scene: &CanonicalScene) -> &SkinData {
        assert_eq!(scene.skins.len(), 1, "Fox has exactly one skin");
        &scene.skins[0]
    }

    #[test]
    fn fox_rest_skin_matrices_cancel_to_identity() {
        // CPU-side math evidence for the glTF convention used by
        // `skin_matrices`: Fox's actual IBMs (column-major verbatim)
        // composed with the static joint worlds and the mesh node's
        // world inverse must cancel to identity at the bind pose.
        let loaded = load_scene(&fox_glb_path()).expect("real Fox.glb must load");
        let scene = &loaded.scene;
        let skin = fox_skin(scene);
        assert_eq!(skin.joints.len(), 24);
        assert_eq!(loaded.viewport_mesh().positions.len(), 1728);
        assert!(loaded.viewport_mesh().has_skinning());

        let locals: Vec<Mat4> = scene.nodes.iter().map(node_local_matrix).collect();
        let mesh_node = find_mesh_node(scene, loaded.mesh_index).expect("Fox mesh node");
        let mesh_world = world_from_locals(scene, &locals, mesh_node);
        let mesh_world_dev = mesh_world
            .to_cols_array()
            .iter()
            .zip(Mat4::IDENTITY.to_cols_array())
            .map(|(a, e)| (a - e).abs())
            .fold(0.0_f32, f32::max);
        let mats = skin_matrices(scene, skin, &locals, mesh_world);
        assert_eq!(mats.len(), 24);
        let mut max_dev = 0.0_f32;
        for matrix in &mats {
            for (actual, expected) in matrix
                .to_cols_array()
                .iter()
                .zip(Mat4::IDENTITY.to_cols_array())
            {
                max_dev = max_dev.max((actual - expected).abs());
            }
        }
        eprintln!(
            "fox rest evidence: mesh_node={mesh_node} mesh_world_max_dev_from_identity={mesh_world_dev} skin_matrix_max_dev_from_identity={max_dev}"
        );
        assert!(
            max_dev < 1e-3,
            "bind-pose skin matrices must cancel to identity (mesh world dev {mesh_world_dev}), max dev {max_dev}"
        );

        // The viewport helper with no clip reproduces the direct call.
        let helper_mats = viewport_skin_matrices(scene, &loaded, skin, None, 0.0);
        assert_eq!(helper_mats, mats);
        // And `viewport_active_skin` resolves skins[0] for Fox, None
        // for the unskinned Box mesh shape (empty joint data).
        assert!(std::ptr::eq(
            viewport_active_skin(scene, loaded.viewport_mesh()).expect("Fox skin"),
            skin
        ));
        let box_loaded = load_scene(&box_glb_path()).expect("real Box.glb must load");
        assert!(viewport_active_skin(&box_loaded.scene, box_loaded.viewport_mesh()).is_none());
        assert_eq!(
            viewport_skin_matrices(
                scene,
                &loaded,
                skin,
                scene.animations.first(),
                clip_duration(scene.animations.first().expect("Fox clip 0")) * 0.5,
            )
            .len(),
            24
        );
    }

    /// GPU skinning proof on the real Fox fixture: at the bind pose
    /// the skinned render must reproduce the unskinned render's
    /// non-clear count closely (identity convention check — a wrong
    /// matrix order/convention would deviate wildly), and the
    /// "Walk" clip at t=0.35s must visibly change the render vs
    /// rest. Measured values are printed; `NoAdapter` skips like
    /// the other GPU tests.
    #[test]
    fn headless_fox_skinned_rest_close_and_walk_differs() {
        let loaded = load_scene(&fox_glb_path()).expect("real Fox.glb must load");
        let gpu = match pollster::block_on(dabi_platform::request_headless_device()) {
            Ok(gpu) => gpu,
            Err(error) => {
                eprintln!("skipping Fox skinning GPU test (no GPU): {error}");
                return;
            }
        };
        let device = gpu.device();
        let queue = gpu.queue();
        let renderer = dabi_render::OffscreenRenderer::new_from_handles(device, queue);
        assert!(
            !renderer.skinned_shader_fallback_active(),
            "skinned shader must not be on magenta fallback: {:?}",
            renderer.skinned_shader_diagnostics()
        );
        let scene = &loaded.scene;
        let skin = fox_skin(scene);
        let mesh = loaded.viewport_mesh();
        let clear = [63_u8, 97, 153, 255];

        let rest_mats = viewport_skin_matrices(scene, &loaded, skin, None, 0.0);
        let static_mvp = viewport_mvp(scene, &loaded, DEFAULT_YAW, DEFAULT_PITCH, 1.0);
        let unskinned = renderer
            .render_mesh(mesh, static_mvp, loaded.base_color, 256, 256)
            .expect("Fox unskinned render");
        let rest_skinned = renderer
            .render_mesh_skinned(mesh, &rest_mats, static_mvp, loaded.base_color, 256, 256)
            .expect("Fox rest skinned render");
        let count_unskinned = unskinned.non_clear_pixel_count(clear);
        let count_rest = rest_skinned.non_clear_pixel_count(clear);
        let differing_rest = unskinned
            .rgba
            .as_chunks::<4>()
            .0
            .iter()
            .zip(rest_skinned.rgba.as_chunks::<4>().0)
            .filter(|(a, b)| a != b)
            .count();
        let rest_delta = count_unskinned.abs_diff(count_rest);
        eprintln!(
            "fox skinning rest evidence: unskinned_nonclear={count_unskinned} rest_skinned_nonclear={count_rest} delta={rest_delta} differing_pixels={differing_rest}"
        );
        assert!(count_unskinned > 0, "Fox must render unskinned");
        assert!(count_rest > 0, "Fox must render skinned at rest");
        // Measured on the reference host: delta 0 (identical counts,
        // 0 differing pixels). The 1% bound leaves cross-adapter
        // rasterization slack while still catching any wild
        // convention error (which would shift most of the silhouette).
        assert!(
            rest_delta <= (count_unskinned / 100).max(10),
            "skinned-at-rest must closely match unskinned (delta {rest_delta} vs {count_unskinned})"
        );

        let walk = scene
            .animations
            .iter()
            .find(|clip| clip.name == "Walk")
            .expect("Fox Walk clip by name");
        let t = 0.35;
        let posed_mats = viewport_skin_matrices(scene, &loaded, skin, Some(walk), t);
        let posed_mvp = viewport_mvp_posed(
            scene,
            &loaded,
            Some(walk),
            t,
            DEFAULT_YAW,
            DEFAULT_PITCH,
            1.0,
        );
        let posed = renderer
            .render_mesh_skinned(mesh, &posed_mats, posed_mvp, loaded.base_color, 256, 256)
            .expect("Fox Walk posed skinned render");
        let count_walk = posed.non_clear_pixel_count(clear);
        let differing_walk = rest_skinned
            .rgba
            .as_chunks::<4>()
            .0
            .iter()
            .zip(posed.rgba.as_chunks::<4>().0)
            .filter(|(a, b)| a != b)
            .count();
        eprintln!(
            "fox skinning Walk evidence: walk_nonclear={count_walk} rest_skinned_nonclear={count_rest} differing_pixels={differing_walk} walk_duration={}",
            clip_duration(walk)
        );
        assert!(count_walk > 0, "Fox Walk pose must render");
        assert!(
            differing_walk > 0,
            "Walk t=0.35 pose must change pixels vs rest"
        );
        assert_ne!(
            count_walk, count_rest,
            "Walk t=0.35 non-clear count must differ from rest ({count_rest})"
        );
    }

    #[test]
    fn headless_smoke_reports_renderer_ok_or_no_adapter() {
        // Documented GPU-skip semantics (same pattern as the repo's
        // other GPU tests): on a host with a GPU this must be Ok with
        // a real summary including the viewport proof; only a missing
        // adapter/device may produce Err (a model-load failure is a
        // real failure and panics here).
        match run_headless_smoke(&box_glb_path()) {
            Ok(summary) => {
                assert!(summary.contains("renderer_ok=true"), "summary: {summary}");
                assert!(summary.contains("viewport_nonclear="), "summary: {summary}");
                assert!(summary.contains("frames=1"), "summary: {summary}");
                assert!(summary.contains("shapes="), "summary: {summary}");
                assert!(summary.contains("textures_updated="), "summary: {summary}");
            }
            Err(error) => {
                let lower = error.to_lowercase();
                if lower.contains("adapter")
                    || lower.contains("noadapter")
                    || lower.contains("device")
                {
                    eprintln!("skipping headless smoke GPU assertions: {error}");
                } else {
                    panic!(
                        "unexpected smoke failure (expected only no-adapter on GPU-less hosts): {error}"
                    );
                }
            }
        }
    }
}
