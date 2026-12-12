//! Dabi Studio binary: Phase 3 first editor slice.
//!
//! Modes:
//! - (no args) windowed shell on `dabi_platform::run_windowed_full`
//!   with manually integrated `egui-winit` events + `egui-wgpu`
//!   rendering over the platform clear pass (ADR-0008 Option 1). The
//!   startup source is `--model <file>` (default
//!   `fixtures/glb/Box.glb` relative to the current working
//!   directory) **or** `--project <dir>` (exactly one
//!   `.dabiproject` manifest in `dir`, as written by `dabi new`;
//!   its `start_scene` is resolved and loaded — see
//!   `dabi_editor::resolve_start_scene`); `--model` and
//!   `--project` given together are a usage error (exit 2). The
//!   startup source is loaded before the window loop
//!   and rendered into the egui viewport (fixed 640x480 texture,
//!   drag-to-orbit plus WASD/arrow keyboard orbit with `R` reset
//!   via `dabi_input` translation, world-axis gizmo-lite handles
//!   at the mesh-node origin derived from each refresh's draws;
//!   re-rendered only when the orbit
//!   angles, the loaded model, or the mesh node's world transform
//!   change). The Viewport tab's "Play (PIE physics)" / "Stop"
//!   toggle runs an isolated PIE physics session in an ECS+physics
//!   clone owned here (`EditorInner::pie`): Play builds it from the
//!   loaded scene, Stop drops it discarding all PIE edits (the
//!   canonical scene is never touched — spec §5). The AI tab's Ask
//!   similarly only sets a spawn flag in the UI pass; at frame
//!   start `handle_ai_spawn_request` consumes it (provider build +
//!   scene-snapshot executor + worker thread over an `mpsc`
//!   channel in `EditorInner::ai_rx`) and `poll_ai_completions`
//!   folds worker events/outcome back into the panel state.
//!   Stage+ tool proposals additionally block the worker on the
//!   AI tab's approval card (`ChannelApprover` + the
//!   `ai_decision_tx` channel); read-only proposals never ask.
//!   Approved mutation tools (`transaction.apply` /
//!   `transaction.undo`) additionally round-trip through the
//!   apply bridge (`ai_apply_rx`/`ai_apply_tx`): the worker
//!   executor blocks until this main thread executes the request
//!   on the live scene via `dabi_editor::execute_apply_request`
//!   and replies.
//!   Frame order:
//!   `handle_pie_requests` (applies the previous frame UI pass's
//!   Play/Stop flags) → `handle_script_run_request` (same 1-frame
//!   pattern for the Assets Script panel's Run flag; runs on the
//!   lazily created `ScriptHost` in `EditorInner::script_host`, in
//!   its own world) → PIE step (dt from the previous frame's
//!   `Instant`, clamped at 0.25 s inside `step_pie`; the same dt
//!   is recorded into the Profiler tab's ring before the UI pass)
//!   → viewport texture refresh (PIE MVP while active) → UI pass, so start/
//!   stop transitions land one frame after the click, like
//!   transport edits.
//!   The Assets tab starts in that model's parent directory
//!   (`fixtures/glb` for the default), refreshed
//!   once at startup; clicking an entry loads that `.glb` or
//!   `.dabiscene` in place (via `dabi_editor::load_scene_file`).
//!   With `--project` the Assets tab instead seeds to the start
//!   scene's parent directory (`scenes/` for a `dabi new`
//!   project, so the saved scenes are listed; the listing is
//!   non-recursive over that one directory), or to the project
//!   root when the manifest cannot be read. A startup load
//!   failure (model or project start scene) keeps the shell
//!   usable with `load_error` shown and no scene loaded.
//! - `--headless-smoke [--model <path> | --project <dir>]`: one
//!   real egui frame on a headless GPU device plus the offscreen
//!   viewport render proof (see
//!   `dabi_editor::run_headless_smoke` /
//!   `run_headless_smoke_project`); prints the summary line
//!   (always carrying `project=<name|none>`) and exits 0 on
//!   success, 1 on failure. No window is created, and no Profiler
//!   samples are recorded (there is no frame loop / `Instant` dt
//!   in this one-shot path; the windowed host records in
//!   `draw_frame`).
//! - `--help`: usage. Unknown args exit 2.
//!
//! Runtime status of the windowed path: IMPLEMENTED-UNVERIFIED. It
//! compiles, is clippy-clean, and shares the headless-verified egui /
//! renderer pieces, but no GUI window was launched during
//! development/testing (per task rule); a user-desktop run with a
//! screenshot is the spec §9 proof step, pending authorization.
//!
//! V1 limitations (documented in the lib crate docs): docking is
//! real but in-memory only (six tabs — Viewport/Hierarchy/Inspector/
//! Assets/AI/Profiler — in one `egui_dock` area; a closed tab cannot be reopened until restart),
//! busy repaint (the draw callback re-requests a redraw after every
//! presented frame, on top of egui's per-frame `request_repaint`),
//! Esc-to-exit owned by the platform after event forwarding, and only
//! `ViewportCommand::Close` is acted on (all other viewport commands
//! are ignored in v1 — this shell never emits any because it creates
//! no additional OS viewports; `egui_dock` undocked tabs float as
//! in-window `egui::Window`s).

use std::cell::{Cell, RefCell};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::rc::Rc;

use dabi_platform::{DrawContext, PlatformError};
use winit::window::Window;

/// Default model path, relative to the current working directory
/// (documented on `--help`): the Khronos Box fixture at the repo root.
const DEFAULT_MODEL: &str = "fixtures/glb/Box.glb";

/// Windowed viewport texture size in pixels (fixed v1; displayed at
/// 480x360 in the UI). The texture is recreated only when the orbit
/// angles, the loaded model (`EditorState::model_generation`), or
/// the mesh node's world transform (Inspector translation edits)
/// change — per-change cost is a new texture, a full `draw_mesh`
/// pipeline/buffer creation, and egui texture
/// deregistration/registration (see `refresh_viewport_texture`).
const VIEWPORT_WIDTH: u32 = 640;
const VIEWPORT_HEIGHT: u32 = 480;

const USAGE: &str = "usage: dabi_editor [--model <path.glb|.dabiscene> | --project <dir>] [--headless-smoke | --help]";

/// What to open at startup: a single model file (`--model`, the
/// default when neither flag is given) or a project directory
/// (`--project`, whose manifest's `start_scene` is loaded). The
/// two flags conflict — the parser rejects them together rather
/// than this enum representing both.
#[derive(Debug, PartialEq)]
enum StartSource {
    Model(PathBuf),
    Project(PathBuf),
}

/// Parsed command-line mode. Pure parsing (`parse_args`) is
/// unit-tested; actually opening a window is not (see crate docs).
#[derive(Debug, PartialEq)]
enum Mode {
    Window { start: StartSource },
    HeadlessSmoke { start: StartSource },
    Help,
}

fn default_model() -> PathBuf {
    PathBuf::from(DEFAULT_MODEL)
}

/// Lossy text for an asset-directory path, with `"."` for an
/// empty path.
fn path_asset_dir_text(path: &Path) -> String {
    if path.as_os_str().is_empty() {
        ".".to_owned()
    } else {
        path.to_string_lossy().into_owned()
    }
}

/// Initial Assets-tab directory for `model`: its parent directory
/// (`fixtures/glb/Box.glb` → `fixtures/glb`), or `"."` when the model
/// path has no parent or an empty one (`Box.glb` → `"."`).
///
/// For `--project` startup the windowed host passes the resolved
/// start-scene path here, so the tab seeds to the start scene's
/// parent directory (`scenes/` for a `dabi new` project — the
/// documented seeding decision, so saved scenes are listed).
fn initial_asset_dir(model: &Path) -> String {
    match model.parent() {
        Some(parent) => path_asset_dir_text(parent),
        _ => ".".to_owned(),
    }
}

/// Fallback Assets-tab directory for `--project` startup when the
/// manifest cannot be read (so no start-scene parent is known):
/// the project directory itself.
fn project_dir_asset_text(project_dir: &Path) -> String {
    path_asset_dir_text(project_dir)
}

/// Parse CLI args (`std::env::args().skip(1)` shape). Rules:
///
/// - `--help` / `-h` only as the sole argument → [`Mode::Help`].
/// - `--headless-smoke` selects [`Mode::HeadlessSmoke`] (in either
///   position relative to a source flag); otherwise
///   [`Mode::Window`].
/// - `--model <path>` and `--project <dir>` select the startup
///   source ([`StartSource::Model`] / [`StartSource::Project`]);
///   neither flag means the default model. **Both flags together
///   are a usage error** (`Err`, exit 2 in `main`), as are
///   duplicates of any flag, a missing value, a flag-like value
///   (starting with `-`), and any unknown token.
fn parse_args(args: &[String]) -> Result<Mode, ()> {
    if args.len() == 1 && (args[0] == "--help" || args[0] == "-h") {
        return Ok(Mode::Help);
    }
    let mut smoke = false;
    let mut start: Option<StartSource> = None;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--headless-smoke" if !smoke => smoke = true,
            "--model" | "--project" if start.is_none() => {
                let value = iter.next().filter(|value| !value.starts_with('-'));
                let Some(value) = value else {
                    return Err(());
                };
                start = Some(if arg == "--model" {
                    StartSource::Model(PathBuf::from(value))
                } else {
                    StartSource::Project(PathBuf::from(value))
                });
            }
            _ => return Err(()),
        }
    }
    let start = start.unwrap_or_else(|| StartSource::Model(default_model()));
    Ok(if smoke {
        Mode::HeadlessSmoke { start }
    } else {
        Mode::Window { start }
    })
}

/// Windowed-host state behind `Rc<RefCell<…>>`: the winit event
/// callback and the draw callback are separate closures on the same
/// thread, and both need mutable access to the egui state/renderer
/// (created lazily on first event / first frame respectively).
struct EditorInner {
    editor: dabi_editor::EditorState,
    egui_ctx: egui::Context,
    egui_state: Option<egui_winit::State>,
    renderer: Option<egui_wgpu::Renderer>,
    /// Filled from the first frame's `DrawContext::report`.
    adapter_summary: String,
    viewport_info_initialized: bool,
    /// Scene document loaded before the window loop
    /// (`document.loaded` is `None` on load failure, with
    /// `editor.load_error` set), replaced in place by Assets-tab
    /// clicks. Windowed path only. Owned here, **separately** from
    /// `editor` state: each frame `draw_frame` splits the borrows of
    /// the two fields (`editor` mutably for UI state, `document`
    /// mutably for Hierarchy/Inspector/Assets + journal commands)
    /// into `draw_editor_ui` — disjoint fields of one struct, so
    /// the closure can hold both at once with no clone.
    document: dabi_editor::SceneDocument,
    /// Lazy viewport mesh renderer, created once on the first
    /// frame's shared device/queue (the platform serves one device
    /// for the window's lifetime, same assumption as the lazy egui
    /// renderer above).
    mesh_renderer: Option<dabi_render::OffscreenRenderer>,
    /// Lazy PBR viewport renderer (PBR wiring slice), created on the
    /// first refresh via `new_for_format` with that frame's
    /// `DrawContext::format` (the surface format) plus the shared
    /// device/queue. Used for the whole frame whenever no drawn mesh
    /// is skinned (`dabi_editor::use_pbr`); skinned frames keep the
    /// lambert `mesh_renderer` above.
    pbr_renderer: Option<dabi_render::PbrRenderer>,
    /// In-session decoded-texture cache for PBR base-color textures
    /// (scene texture index → uploaded texture or cached decode
    /// error; see `dabi_editor::MaterialTextureCache`). Cleared when
    /// [`EditorState::model_generation`] changes (indices belong to
    /// the replaced scene — tracked by `pbr_cache_generation`).
    pbr_texture_cache: dabi_editor::MaterialTextureCache,
    /// `model_generation` the texture cache was built for (`None`
    /// until the first PBR refresh). A mismatch at refresh time
    /// clears `pbr_texture_cache` before rendering.
    pbr_cache_generation: Option<u64>,
    /// Currently registered egui viewport texture, if any.
    viewport_texture_id: Option<egui::TextureId>,
    /// The `wgpu` texture backing `viewport_texture_id`; kept alive
    /// here for the registration's lifetime (the egui bind group also
    /// holds the view).
    viewport_wgpu_texture: Option<wgpu::Texture>,
    /// `(yaw, pitch)` bits at the last viewport render attempt.
    /// Compared before each frame's UI pass: a changed orbit triggers
    /// a re-render (which then shows on the next presented frame —
    /// with the busy-repaint loop that is the immediately following
    /// frame); an unchanged orbit reuses the registered texture. Set
    /// on attempt (success or failure) so a failing render is not
    /// retried every frame — it retries on the next orbit change.
    viewport_last_bits: Option<(u32, u32)>,
    /// `EditorState::model_generation` at the last viewport render
    /// attempt. Compared alongside the orbit bits: an Assets-tab
    /// click that successfully replaces the loaded scene bumps the
    /// generation, which must re-render even at an unchanged orbit.
    /// Set together with `viewport_last_bits` on attempt.
    viewport_last_generation: Option<u64>,
    /// Local `translation` of the mesh node (first node referencing
    /// the viewport mesh, see `dabi_editor::find_mesh_node`) at the
    /// last viewport render attempt, compared by bit pattern. An
    /// Inspector slider edit of that node's translation therefore
    /// re-renders on the next frame even at an unchanged orbit.
    /// Set together with `viewport_last_bits` on attempt.
    viewport_last_translation: Option<[f32; 3]>,
    /// Column array of the mesh node's world matrix at the last
    /// attempt, compared by bit pattern alongside the translation
    /// snapshot. This superset catches edits to *ancestor* nodes
    /// (rotation/scale/translation of a parent changes the world
    /// matrix even when the mesh node's local translation is
    /// untouched), so any hierarchy edit affecting the drawn mesh
    /// refreshes the viewport. Set together with the other
    /// snapshots on attempt.
    viewport_last_world: Option<[f32; 16]>,
    /// `(playing, time bits, clip_index)` at the last viewport render
    /// attempt. While playing, `time` advances every frame (in
    /// `draw_editor_ui`), so this snapshot changes each frame and
    /// the posed texture re-renders; paused with a static time it
    /// stays equal and no churn occurs. Set together with the other
    /// snapshots on attempt.
    viewport_last_playback: Option<(bool, u32, usize)>,
    /// Isolated PIE physics world (see `dabi_editor::PieWorld`),
    /// owned **here**, outside `editor` state:
    /// `dabi_physics::PhysicsWorld` is not `Clone` while
    /// `EditorState` derives `Clone`. Built from the loaded scene
    /// by the Viewport tab's Play and dropped by Stop (discarding
    /// all PIE edits; the canonical scene is untouched) via
    /// `dabi_editor::handle_pie_requests` at the next frame start.
    pie: Option<dabi_editor::PieWorld>,
    /// `Instant` of the previous `draw_frame`, for the PIE step's
    /// frame dt (clamped inside `step_pie`). Updated every frame
    /// while the window lives, PIE or not, so the first PIE dt
    /// after Play is a normal frame dt rather than a session gap.
    last_instant: Option<std::time::Instant>,
    /// `pie_mesh_world` column bits at the last viewport render
    /// attempt (`Some` only while PIE was active;
    /// `None` = PIE inactive at that attempt, also the initial
    /// value). While PIE runs the simulated transform changes
    /// almost every frame, so this snapshot is what re-renders the
    /// viewport texture during playback; a settled (sleeping)
    /// body stops changing it and the texture goes idle again.
    viewport_last_pie_world: Option<[u32; 16]>,
    /// Frozen fit centre bits at the last viewport render attempt,
    /// tagged: outer `None` = never attempted (initial value);
    /// `Some([0, 0, 0, 0])` = auto-fit (`camera_target == None`);
    /// `Some([1, x, y, z])` = frozen centre (component bits).
    /// Compared alongside the other snapshots so a target *clear*
    /// (e.g. `R` reset while the orbit angles already sit at the
    /// defaults, where no other snapshot changes) or *freeze*
    /// re-renders instead of leaving the texture showing the old
    /// fit until the next orbit edit.
    viewport_last_camera_target: Option<[u32; 4]>,
    /// Live viewport material-color bits
    /// (`dabi_editor::viewport_material_color_bits`) at the last
    /// viewport render attempt. Compared alongside the other
    /// snapshots: an Inspector material-color edit changes the
    /// live color derived from `scene.materials[mesh.material]`
    /// (not the load-time cached `LoadedScene::base_color`), so
    /// this bits snapshot is what re-renders the viewport texture
    /// after a material edit at an unchanged orbit. Set together
    /// with the other snapshots on attempt.
    viewport_last_material_color: Option<[u32; 4]>,
    /// Multi-mesh draw signature (`dabi_editor::draws_signature`)
    /// at the last viewport render attempt: covers EVERY drawn mesh
    /// node's world/MVP/colour/skin bits, so an edit or animation
    /// touching a non-primary mesh node re-renders even when the
    /// first-mesh snapshots above are unchanged. Computed from the
    /// current frame's draws before the gate (v1 cost: pose/skin
    /// math per frame, accepted/documented). Set on attempt.
    viewport_last_draws_signature: Option<Vec<u32>>,
    /// Gizmo placement (`dabi_editor::GizmoContext`) derived from
    /// the most recent refresh's computed draws (primary mesh
    /// draw's FIT-ONLY matrix/origin/axis length — the fit matrix
    /// carries no node world, so world-space origin/tips project
    /// with the node transform applied once, via
    /// `dabi_editor::gizmo_context_for_primary_draw`): set in
    /// `refresh_viewport_texture` right after the draws are
    /// computed (before the unchanged-signature early return, so
    /// it is populated on the first frame and refreshed whenever
    /// the draws move); `None` until the first refresh with a
    /// loaded scene, and whenever no scene is loaded. Handed to
    /// `draw_editor_ui` each frame (copied out before the UI
    /// destructure): the Viewport tab overlays world-axis drag
    /// handles from it (never while PIE runs — the library guards
    /// that).
    viewport_gizmo: Option<dabi_editor::GizmoContext>,
    /// Lazily created Luau `ScriptHost` for the Assets-tab Script
    /// panel (see `dabi_editor::execute_script_request`). Owned
    /// **here**, outside `editor` state: `ScriptHost` owns a Lua
    /// state plus a world-worker thread and is not `Clone`. Created
    /// on the first run request (never at startup, so a host-setup
    /// failure cannot block the shell) and reused across runs.
    script_host: Option<dabi_script::ScriptHost>,
    /// Receiving end of the ASK worker thread's `mpsc` channel
    /// ([`dabi_editor::AiWorkerMsg`]): set when an Ask spawns (see
    /// `handle_ai_spawn_request`), drained each frame by
    /// `poll_ai_completions` into the panel state. `None` while no
    /// run is in flight (and after its `Done` is folded in).
    ai_rx: Option<std::sync::mpsc::Receiver<dabi_editor::AiWorkerMsg>>,
    /// Host-side clone of the in-flight run's cancellation token
    /// (the panel state holds the same token for its Cancel
    /// button): kept here so the host owns the run's channel/token
    /// pair for its lifetime and clears both together on `Done`.
    ai_cancel: Option<dabi_editor::CancellationToken>,
    /// Sending end of the approval-decision channel for the
    /// in-flight run: the receiving end lives in the worker
    /// thread's `ChannelApprover`. The AI tab's Approve/Reject
    /// click records `editor.ai.approval_decision` during the UI
    /// pass; `draw_frame` forwards it here right after the pass.
    /// Set at spawn (see `handle_ai_spawn_request`), cleared with
    /// `ai_rx`/`ai_cancel` on `Done`/disconnect.
    ai_decision_tx: Option<std::sync::mpsc::Sender<dabi_editor::ApprovalDecision>>,
    /// Receiving end of the mutation-apply channel for the
    /// in-flight run (worker → main): the sending end lives in
    /// the worker thread's `SceneReadExecutor`. Drained **first**
    /// each frame by `poll_ai_apply_requests` (before the events
    /// channel), executing each `ApplyRequest` on the live
    /// document via `dabi_editor::execute_apply_request`. Set at
    /// spawn, cleared with `ai_rx`/`ai_cancel`/`ai_decision_tx`
    /// on `Done`/disconnect.
    ai_apply_rx: Option<std::sync::mpsc::Receiver<dabi_editor::ApplyRequest>>,
    /// Sending end of the apply-result channel for the in-flight
    /// run (main → worker): the receiving end lives in the
    /// worker executor, which blocks awaiting the reply. Set at
    /// spawn, cleared alongside `ai_apply_rx`.
    ai_apply_tx: Option<std::sync::mpsc::Sender<dabi_editor::ApplyResult>>,
}

/// Snapshot of what the viewport draw depends on besides orbit and
/// generation: the mesh node's local translation and its world
/// matrix columns (see the `EditorInner` field docs). Copied out as
/// owned values so the refresh check needs no borrow of `loaded`.
fn mesh_node_snapshots(loaded: &dabi_editor::LoadedScene) -> ([f32; 3], [f32; 16]) {
    let scene = &loaded.scene;
    let node_idx = dabi_editor::find_mesh_node(scene, loaded.mesh_index);
    let local_translation = node_idx
        .and_then(|index| scene.nodes.get(index))
        .map_or([0.0, 0.0, 0.0], |node| node.translation);
    let world = node_idx.map_or(dabi_math::Mat4::IDENTITY, |index| {
        dabi_editor::node_world_matrix(scene, index)
    });
    (local_translation, world.to_cols_array())
}

/// Bit-pattern equality for a translation snapshot: `NaN` components
/// compare unequal with `!=`, which would refresh every frame, so
/// snapshots are compared through `to_bits`.
fn translation_bits_equal(a: [f32; 3], b: [f32; 3]) -> bool {
    a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Bit-pattern equality for a world-matrix snapshot (same `NaN`
/// rationale as [`translation_bits_equal`]).
fn world_cols_bits_equal(a: [f32; 16], b: [f32; 16]) -> bool {
    a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

impl EditorInner {
    /// Fresh host state for `model_path`: the editor state is seeded
    /// with the model's parent directory as the Assets-tab directory
    /// (see [`initial_asset_dir`]) and refreshed once here, before
    /// the first frame, so the tab lists the initial model's
    /// neighbours without a manual Refresh. For `--project` the
    /// caller passes the resolved start-scene path, seeding the
    /// tab to the start scene's parent (`scenes/`).
    fn new(model_path: &Path) -> Self {
        Self::from_asset_dir(initial_asset_dir(model_path))
    }

    /// Fresh host state with an explicit Assets-tab directory
    /// (see [`project_dir_asset_text`] for the `--project`
    /// fallback), refreshed once here before the first frame.
    fn from_asset_dir(asset_dir_text: String) -> Self {
        let mut editor = dabi_editor::EditorState::new();
        editor.asset_dir_text = asset_dir_text;
        dabi_editor::refresh_assets(&mut editor);
        Self {
            editor,
            egui_ctx: egui::Context::default(),
            egui_state: None,
            renderer: None,
            adapter_summary: String::new(),
            viewport_info_initialized: false,
            document: dabi_editor::SceneDocument::default(),
            mesh_renderer: None,
            pbr_renderer: None,
            pbr_texture_cache: dabi_editor::MaterialTextureCache::new(),
            pbr_cache_generation: None,
            viewport_texture_id: None,
            viewport_wgpu_texture: None,
            viewport_last_bits: None,
            viewport_last_generation: None,
            viewport_last_translation: None,
            viewport_last_world: None,
            viewport_last_playback: None,
            pie: None,
            last_instant: None,
            viewport_last_pie_world: None,
            viewport_last_camera_target: None,
            viewport_last_material_color: None,
            viewport_last_draws_signature: None,
            viewport_gizmo: None,
            script_host: None,
            ai_rx: None,
            ai_cancel: None,
            ai_decision_tx: None,
            ai_apply_rx: None,
            ai_apply_tx: None,
        }
    }

    /// Lazily create the viewport mesh renderer on the shared device.
    fn ensure_mesh_renderer(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if self.mesh_renderer.is_none() {
            self.mesh_renderer = Some(dabi_render::OffscreenRenderer::new_from_handles(
                device, queue,
            ));
        }
    }

    /// Lazily create the PBR viewport renderer on the shared device
    /// for target `format` (the first refresh's `DrawContext::format`).
    fn ensure_pbr_renderer(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
    ) {
        if self.pbr_renderer.is_none() {
            self.pbr_renderer = Some(dabi_render::PbrRenderer::new_for_format(
                device, queue, format,
            ));
        }
    }

    /// Re-render the viewport texture iff the orbit angles, **the
    /// loaded model**, **the mesh node's transform**, the
    /// **animation playback snapshot**, the **PIE world
    /// snapshot**, the **viewport material color** (live-derived
    /// via `dabi_editor::live_base_color`, bits via
    /// `dabi_editor::viewport_material_color_bits`), or the
    /// **frozen fit centre**
    /// (`EditorState::camera_target`) changed since the last
    /// attempt: bits comparisons
    /// on `yaw`/`pitch`, `EditorState::model_generation`, the mesh
    /// node's local translation/world-matrix snapshots (the latter
    /// also catches ancestor edits), `(playing, time bits,
    /// clip_index)` — the latter changes every frame while playing
    /// (time advances in the UI pass) and on slider scrubs, and is
    /// stable while paused, so an idle paused viewport does not
    /// churn — the PIE mesh-world column bits (`Some` while a
    /// PIE session is active, `None` otherwise), which change
    /// while the simulated mesh moves and stabilize once it sleeps,
    /// and the tagged fit-centre bits (tag 0 = auto-fit), which
    /// change when an edit session freezes the centre or a
    /// reset/replace/PIE-stop clears it — including an `R` reset at
    /// the default angles, where no other snapshot moves.
    /// An Inspector translation edit made during one frame's UI
    /// pass therefore re-renders here on the next frame, now
    /// visibly offset around the frozen centre instead of being
    /// re-centred away (the PIE path still ignores the centre).
    ///
    /// The multi-mesh signature snapshot
    /// (`dabi_editor::draws_signature` over
    /// `dabi_editor::viewport_mesh_worlds`, or
    /// `dabi_editor::pie_viewport_mesh_draws` while PIE runs) gates
    /// alongside the others above, so edits/animation on ANY mesh
    /// node re-render (pose/skin math runs per frame to compute it;
    /// idle frames skip only the GPU re-render).
    ///
    /// On change: free the old egui texture id
    /// (`Renderer::free_texture`), render a fresh 640x480 texture
    /// with every computed draw (first draw clears, the rest load —
    /// one texture carrying all mesh nodes; clip/time snapshot taken
    /// here at frame start, pre-UI advance, so the texture lags the
    /// UI transport by one frame). Draw-path selection (PBR wiring
    /// slice): when no drawn mesh is skinned
    /// (`dabi_editor::use_pbr`), the frame renders through the lazy
    /// `PbrRenderer` (`render_meshes_pbr_texture`, built for the
    /// surface format on first refresh) with live material params
    /// and cached base-color textures
    /// (`dabi_editor::with_pbr_mesh_draws`); a decode failure is
    /// recorded once in `EditorState::material_texture_error` and
    /// that material falls back to factor-only shading. When any
    /// drawn mesh is skinned, the whole frame keeps the lambert
    /// `render_meshes_texture` path via
    /// `dabi_editor::render_mesh_draws` (skinned PBR is deferred).
    /// While PIE is
    /// active the PIE mesh node's world is replaced by the PIE
    /// world's (skin normalized by its static world, so the PIE
    /// rigid motion moves skinned vertices). Register the result
    /// with `register_native_texture(device, view,
    /// FilterMode::Linear)` (egui-wgpu 0.38, `renderer.rs:870`).
    /// Per-change cost: texture creation + a submitted multi-mesh
    /// draw (pipeline + buffers recreated per draw inside
    /// `dabi_render::draw_meshes`, no cache in this slice) +
    /// sampler/bind-group creation — paid once per drag frame,
    /// model swap, or transform edit, never on idle frames. On
    /// render failure the previous texture (if any) stays registered
    /// and the error is logged to stderr; no retry until a snapshot
    /// changes again.
    // 640/480 are exact in f32 (far below 2^24).
    // Long on purpose: snapshot gate + PIE/posed/skinned render
    // branching read top-to-bottom in one place (same precedent as
    // `run_headless_smoke`'s allow in the lib).
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn refresh_viewport_texture(&mut self, ctx: &DrawContext) {
        let device = ctx.device;
        let bits = (self.editor.yaw.to_bits(), self.editor.pitch.to_bits());
        let generation = self.editor.model_generation;
        let playback = (
            self.editor.playback.playing,
            self.editor.playback.time.to_bits(),
            self.editor.playback.clip_index,
        );
        let snapshot = self.document.loaded.as_ref().map(mesh_node_snapshots);
        let transform_unchanged = match (
            self.viewport_last_translation,
            self.viewport_last_world,
            snapshot,
        ) {
            (Some(last_translation), Some(last_world), Some((translation, world_cols))) => {
                translation_bits_equal(last_translation, translation)
                    && world_cols_bits_equal(last_world, world_cols)
            }
            _ => false,
        };
        // PIE snapshot: the simulated mesh world while a session is
        // active (see the field docs). `None` compares equal to
        // `None`, so idle non-PIE frames never churn through it.
        let pie_world = match (&self.pie, self.editor.pie_active) {
            (Some(pie), true) => Some(
                dabi_editor::pie_mesh_world(pie)
                    .to_cols_array()
                    .map(f32::to_bits),
            ),
            _ => None,
        };
        let pie_unchanged = self.viewport_last_pie_world == pie_world;
        // Fit-centre snapshot (see the field docs): tag 0 =
        // auto-fit, tag 1 + component bits = frozen centre.
        let camera_target = match self.editor.camera_target {
            Some(centre) => {
                let [x, y, z] = centre.map(f32::to_bits);
                [1, x, y, z]
            }
            None => [0, 0, 0, 0],
        };
        let camera_target_unchanged = self.viewport_last_camera_target == Some(camera_target);
        // Material-color snapshot: live color bits from the loaded
        // scene (see the field docs). An Inspector material edit
        // changes this without touching orbit/generation/transform,
        // so it must gate the refresh on its own. Pure helper:
        // `dabi_editor::material_color_bits_unchanged` (bit-pattern
        // compare of the live-derived color).
        let material_color = self
            .document
            .loaded
            .as_ref()
            .map(dabi_editor::viewport_material_color_bits);
        let material_color_unchanged = match material_color {
            Some(current) => self.viewport_last_material_color == Some(current),
            None => false,
        };
        // Multi-mesh draws for this frame (frame-start snapshot:
        // clip/time from the previous frame's UI advance, so the
        // posed texture lags the transport by one frame, as before).
        // Computed BEFORE the gate so its signature can gate the
        // refresh — v1 cost accepted (pose/skin math per frame);
        // idle frames then skip only the GPU texture re-render.
        // PIE active: the PIE mesh node's world comes from the
        // simulated ECS entity (skin normalized by its static world
        // so the PIE rigid motion moves skinned vertices — see
        // `dabi_editor::pie_viewport_mesh_draws`); other mesh nodes
        // keep their posed/static worlds. The PIE path ignores the
        // frozen fit centre exactly as the single-mesh path did.
        let aspect = VIEWPORT_WIDTH as f32 / VIEWPORT_HEIGHT as f32;
        let computed_draws = self.document.loaded.as_ref().map(|loaded| {
            let clip = dabi_editor::active_clip(&loaded.scene, &self.editor);
            match (&self.pie, self.editor.pie_active) {
                (Some(pie), true) => dabi_editor::pie_viewport_mesh_draws(
                    &loaded.scene,
                    loaded,
                    pie,
                    clip,
                    self.editor.playback.time,
                    self.editor.yaw,
                    self.editor.pitch,
                    aspect,
                ),
                _ => dabi_editor::viewport_mesh_worlds(
                    &loaded.scene,
                    loaded,
                    self.editor.camera_target,
                    clip,
                    self.editor.playback.time,
                    self.editor.yaw,
                    self.editor.pitch,
                    aspect,
                ),
            }
        });
        let draws_signature = computed_draws.as_deref().map(dabi_editor::draws_signature);
        // Gizmo placement from this frame's draws (primary draw's
        // fit-only matrix + world origin + clamped axis length —
        // during PIE this derives from the PIE draws, but the
        // library never draws the gizmo while PIE is active): set
        // before the unchanged gate below so the first frame (and
        // every moved frame) populates it; an unchanged signature
        // re-derives the identical context. Clears with the scene.
        self.viewport_gizmo = computed_draws.as_deref().and_then(|draws| {
            self.document
                .loaded
                .as_ref()
                .and_then(|loaded| dabi_editor::gizmo_context_for_primary_draw(loaded, draws))
        });
        let draws_unchanged = matches!(
            (self.viewport_last_draws_signature.as_deref(), draws_signature.as_deref()),
            (Some(last), Some(current)) if last == current
        );
        if self.viewport_last_bits == Some(bits)
            && self.viewport_last_generation == Some(generation)
            && self.viewport_last_playback == Some(playback)
            && transform_unchanged
            && pie_unchanged
            && camera_target_unchanged
            && material_color_unchanged
            && draws_unchanged
        {
            return;
        }
        // Lazy PBR renderer for the surface format (first refresh
        // creates it; the platform serves one format per window).
        self.ensure_pbr_renderer(ctx.device, ctx.queue, ctx.format);
        if self.document.loaded.is_none() || self.mesh_renderer.is_none() {
            return;
        }
        // Texture indices belong to the loaded scene: a generation
        // change invalidates every cached GPU texture.
        if self.pbr_cache_generation != Some(generation) {
            self.pbr_texture_cache.clear();
            self.pbr_cache_generation = Some(generation);
        }
        self.viewport_last_bits = Some(bits);
        self.viewport_last_generation = Some(generation);
        self.viewport_last_playback = Some(playback);
        self.viewport_last_pie_world = pie_world;
        self.viewport_last_camera_target = Some(camera_target);
        self.viewport_last_material_color = material_color;
        self.viewport_last_draws_signature = draws_signature;
        if let Some((translation, world_cols)) = snapshot {
            self.viewport_last_translation = Some(translation);
            self.viewport_last_world = Some(world_cols);
        }
        // Scoped immutable borrows produce an owned texture; the
        // &mut registration below happens after they end. Per-mesh
        // live colours and skins are already in `computed_draws`, so
        // Inspector material/transform edits (any mesh node) show on
        // this refresh without a model reload.
        //
        // PBR camera target: the frozen centre, except while PIE
        // runs (the PIE fit ignores it, exactly as its MVP does).
        // Copied out before the block so the PBR branch borrows only
        // disjoint fields (`document` / `pbr_renderer` /
        // `pbr_texture_cache`) of `self`.
        let pbr_camera_target = match (&self.pie, self.editor.pie_active) {
            (Some(_), true) => None,
            _ => self.editor.camera_target,
        };
        let rendered = {
            let (Some(loaded), Some(draws)) = (&self.document.loaded, &computed_draws) else {
                return;
            };
            if dabi_editor::use_pbr(&loaded.scene, draws) {
                let Some(pbr_renderer) = &self.pbr_renderer else {
                    return;
                };
                let (yaw, pitch) = (self.editor.yaw, self.editor.pitch);
                dabi_editor::with_pbr_mesh_draws(
                    &loaded.scene,
                    loaded,
                    draws,
                    pbr_camera_target,
                    yaw,
                    pitch,
                    &mut self.pbr_texture_cache,
                    ctx.device,
                    ctx.queue,
                    |pbr_draws| {
                        pbr_renderer.render_meshes_pbr_texture(
                            pbr_draws,
                            VIEWPORT_WIDTH,
                            VIEWPORT_HEIGHT,
                        )
                    },
                )
            } else {
                let Some(mesh_renderer) = &self.mesh_renderer else {
                    return;
                };
                let render_draws = dabi_editor::render_mesh_draws(&loaded.scene, draws);
                mesh_renderer.render_meshes_texture(&render_draws, VIEWPORT_WIDTH, VIEWPORT_HEIGHT)
            }
        };
        // Texture decode failures (cached per texture index): surface
        // the first one once into the editor state; the material
        // already fell back to factor-only shading above.
        if self.editor.material_texture_error.is_none()
            && let Some(error) = self
                .pbr_texture_cache
                .values()
                .find_map(|entry| entry.as_ref().err().cloned())
        {
            self.editor.material_texture_error = Some(error);
        }
        match rendered {
            Ok(texture) => {
                let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
                if let Some(renderer) = self.renderer.as_mut() {
                    // Free the old registration before replacing it; the
                    // old wgpu texture handle is dropped below (its bind
                    // group went away with free_texture).
                    if let Some(old_id) = self.viewport_texture_id.take() {
                        renderer.free_texture(&old_id);
                    }
                    let id =
                        renderer.register_native_texture(device, &view, wgpu::FilterMode::Linear);
                    self.viewport_texture_id = Some(id);
                }
                self.viewport_wgpu_texture = Some(texture);
            }
            Err(error) => {
                eprintln!("dabi_editor: viewport render failed: {error}");
            }
        }
    }

    /// Create the `egui-winit` state on first use (egui-winit 0.38:
    /// `State::new(ctx, viewport_id, &dyn HasDisplayHandle,
    /// native_pixels_per_point, theme, max_texture_side)`).
    /// Single-window shell: the root viewport of the one winit window.
    fn ensure_egui_state(&mut self, window: &Window) {
        if self.egui_state.is_none() {
            self.egui_state = Some(egui_winit::State::new(
                self.egui_ctx.clone(),
                egui::ViewportId::ROOT,
                window,
                Some(window_pixels_per_point(window)),
                window.theme(),
                None,
            ));
        }
    }

    /// Create the `egui-wgpu` renderer on first frame, on the shared
    /// platform device/queue and the surface format (egui-wgpu 0.38:
    /// `Renderer::new(device, format, RendererOptions)`).
    fn ensure_renderer(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat) {
        if self.renderer.is_none() {
            self.renderer = Some(egui_wgpu::Renderer::new(
                device,
                format,
                egui_wgpu::RendererOptions::default(),
            ));
        }
    }
}

/// Window scale factor as `f32` pixels-per-point (values are ~1.0-3.0,
/// well inside f32's exact-enough range for a scale factor).
#[allow(clippy::cast_possible_truncation)]
fn window_pixels_per_point(window: &Window) -> f32 {
    window.scale_factor() as f32
}

/// Apply every pending texture delta before painting (order does not
/// matter; same expectation upstream's painter carries).
#[allow(clippy::iter_over_hash_type)]
fn apply_texture_deltas(
    renderer: &mut egui_wgpu::Renderer,
    ctx: &DrawContext,
    delta: &mut egui::TexturesDelta,
) {
    for (id, deltas) in delta.set.drain() {
        for image_delta in &deltas {
            renderer.update_texture(ctx.device, ctx.queue, id, image_delta);
        }
    }
}

/// Free every texture the delta expired. Call only after submitting
/// the frame that may still reference them.
#[allow(clippy::iter_over_hash_type)]
fn free_expired_textures(renderer: &mut egui_wgpu::Renderer, delta: &mut egui::TexturesDelta) {
    for id in delta.free.drain() {
        renderer.free_texture(&id);
    }
}

/// V1 viewport-command handling: `Close` (from any viewport — only
/// ROOT exists in this shell) requests exit; every other command is
/// ignored (this shell never emits any: no extra viewports).
fn viewport_close_requested(
    viewport_output: &egui::OrderedViewportIdMap<egui::ViewportOutput>,
) -> bool {
    viewport_output.values().any(|viewport| {
        viewport
            .commands
            .iter()
            .any(|command| matches!(command, egui::ViewportCommand::Close))
    })
}

/// Encode one frame: upload egui buffers, run the clear pass with
/// `clear_color`, render egui over it in the same pass, submit.
/// (Presenting is the platform's job after the draw callback.)
fn encode_clear_and_egui(
    renderer: &mut egui_wgpu::Renderer,
    ctx: &DrawContext,
    paint_jobs: &[egui::ClippedPrimitive],
    screen_descriptor: &egui_wgpu::ScreenDescriptor,
    clear_color: wgpu::Color,
) {
    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("dabi_editor encoder"),
        });
    let user_command_buffers = renderer.update_buffers(
        ctx.device,
        ctx.queue,
        &mut encoder,
        paint_jobs,
        screen_descriptor,
    );
    {
        let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("dabi_editor clear+egui pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: ctx.view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(clear_color),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        renderer.render(&mut pass.forget_lifetime(), paint_jobs, screen_descriptor);
    }
    ctx.queue.submit(std::iter::chain(
        user_command_buffers,
        std::iter::once(encoder.finish()),
    ));
}

/// Worker-thread-backed [`dabi_editor::ProposalApprover`] bridging
/// the runner's approval callback to the AI tab's approval card:
///
/// - [`dabi_editor::ToolRisk::ReadOnly`] proposals are approved
///   immediately, with no UI round-trip.
/// - Every other proposal sends
///   [`dabi_editor::AiWorkerMsg::ApprovalRequested`] (summary via
///   [`dabi_editor::PendingApproval::from_proposal`]) over `tx` and
///   then **blocks the worker thread** polling `rx` with a 50 ms
///   `recv_timeout`: a received decision is returned as-is; a
///   cancelled run rejects (checked each timeout, so cancellation
///   latency is at most ~50 ms once the send has happened); a
///   disconnected decision channel (host dropped it — run over)
///   rejects. There is no other timeout: an unanswered card waits
///   until the user clicks or cancels the run.
/// - If sending the request itself fails (UI receiver gone), the
///   decision is reject.
///
/// `rx` is the receiving end of the decision channel whose sending
/// end the host stores in `EditorInner::ai_decision_tx` and feeds
/// from the UI pass's recorded decision.
struct ChannelApprover {
    tx: std::sync::mpsc::Sender<dabi_editor::AiWorkerMsg>,
    rx: std::sync::mpsc::Receiver<dabi_editor::ApprovalDecision>,
    cancel: dabi_editor::CancellationToken,
}

impl dabi_editor::ProposalApprover for ChannelApprover {
    fn decide(&mut self, proposal: &dabi_editor::ToolProposal) -> dabi_editor::ApprovalDecision {
        if proposal.risk == dabi_editor::ToolRisk::ReadOnly {
            return dabi_editor::ApprovalDecision::Approve;
        }
        let summary = dabi_editor::PendingApproval::from_proposal(proposal);
        if self
            .tx
            .send(dabi_editor::AiWorkerMsg::ApprovalRequested { summary })
            .is_err()
        {
            return dabi_editor::ApprovalDecision::Reject;
        }
        loop {
            match self.rx.recv_timeout(std::time::Duration::from_millis(50)) {
                Ok(decision) => return decision,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    if self.cancel.is_cancelled() {
                        return dabi_editor::ApprovalDecision::Reject;
                    }
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    return dabi_editor::ApprovalDecision::Reject;
                }
            }
        }
    }
}

/// Consume the AI tab's pending Ask (`EditorState::ai.spawn_request`,
/// set by the previous frame's UI pass — the same 1-frame pattern as
/// the PIE/script flags below) and spawn the ASK worker thread:
///
/// 1. Build the provider from the real environment
///    (`dabi_editor::ai_env_config` over `std::env::var` +
///    `dabi_editor::build_provider` with `DABI_AI_API_KEY`). On
///    failure (e.g. an `openai.com` endpoint with no key) there is
///    no thread: the panel goes back to `running = false` with a
///    `failed: …` status, set directly here.
/// 2. Snapshot the executor inputs — a clone of the loaded scene
///    (`SceneReadExecutor::from_loaded`, or an empty default scene
///    when nothing is loaded) plus the current script log lines.
///    The snapshot is frozen for the run; later scene edits do not
///    leak into it. Reads/plans run against the snapshot only;
///    approved mutations bridge back to this main thread (step 3)
///    and execute on the live scene there, never worker-side.
/// 3. Spawn `dabi-ai-ask`: an `AiRunner` over the default catalog
///    drives provider ⇄ executor via `run_with_approver` with a
///    [`ChannelApprover`] (read-only auto-approved in the worker;
///    stage+ proposals ask the AI tab's approval card and block
///    the worker until answered — see the struct docs) under a
///    fresh cancellation token (cloned into the panel state for
///    its Cancel button, kept in `inner.ai_cancel`, and cloned
///    into the executor's apply bridge). The decision channel's
///    sending end is kept in `inner.ai_decision_tx` for
///    `draw_frame` to forward UI decisions into, and the apply
///    channel pair is kept in `inner.ai_apply_rx`/`ai_apply_tx`
///    for `poll_ai_apply_requests`. Every runner event (an owned
///    `AiEvent`
///    value) is moved into the channel as
///    [`dabi_editor::AiWorkerMsg::Event`]; the terminal outcome
///    follows as `Done` (`Err` stringified at the send site). The
///    blocking HTTP exchange (and any approval wait) happens on
///    this worker thread (the provider's 30 s timeout applies to
///    the HTTP leg), never on the UI thread. A thread-spawn
///    failure folds back into the panel status instead of
///    panicking the frame loop.
fn handle_ai_spawn_request(inner: &mut EditorInner) {
    let Some(request) = inner.editor.ai.spawn_request.take() else {
        return;
    };
    let cfg = dabi_editor::ai_env_config(|name| std::env::var(name).ok());
    let api_key = std::env::var("DABI_AI_API_KEY").ok();
    let provider = match dabi_editor::build_provider(&cfg, api_key) {
        Ok(provider) => provider,
        Err(error) => {
            inner.editor.ai.running = false;
            inner.editor.ai.status = Some(format!("failed: {error}"));
            return;
        }
    };
    let script_logs = inner.editor.script_log_lines.clone();
    let executor = match &inner.document.loaded {
        Some(loaded) => dabi_editor::SceneReadExecutor::from_loaded(loaded, script_logs),
        None => dabi_editor::SceneReadExecutor {
            scene: dabi_asset_types::CanonicalScene::default(),
            source_file_name: String::new(),
            script_logs,
            apply_tx: None,
            apply_rx: None,
            apply_cancel: None,
        },
    };
    let cancel = dabi_editor::CancellationToken::new();
    inner.editor.ai.cancel_token = Some(cancel.clone());
    inner.ai_cancel = Some(cancel.clone());
    let (tx, rx) = std::sync::mpsc::channel::<dabi_editor::AiWorkerMsg>();
    inner.ai_rx = Some(rx);
    // Mutation-apply bridge: requests flow worker → main over
    // `apply_req_*`, results flow back over `apply_res_*`. The
    // executor keeps the sending end + the result receiver (+ a
    // cancel clone); this host keeps the other two ends and
    // executes each request on the live document on the main
    // thread (`poll_ai_apply_requests`).
    let (apply_req_tx, apply_req_rx) = std::sync::mpsc::channel::<dabi_editor::ApplyRequest>();
    let (apply_res_tx, apply_res_rx) = std::sync::mpsc::channel::<dabi_editor::ApplyResult>();
    inner.ai_apply_rx = Some(apply_req_rx);
    inner.ai_apply_tx = Some(apply_res_tx);
    let executor = executor.with_apply_bridge(apply_req_tx, apply_res_rx, cancel.clone());
    // Approval-decision channel: the receiving end moves into the
    // worker's ChannelApprover; the sending end stays here for
    // draw_frame to forward the UI pass's recorded decision.
    let (decision_tx, decision_rx) = std::sync::mpsc::channel::<dabi_editor::ApprovalDecision>();
    inner.ai_decision_tx = Some(decision_tx);
    let req = dabi_editor::build_ai_run_request(&cfg, &request.prompt);
    let events_tx = tx.clone();
    let approver_tx = tx.clone();
    let spawn_result = std::thread::Builder::new()
        .name("dabi-ai-ask".to_owned())
        .spawn(move || {
            let mut provider = provider;
            let mut executor = executor;
            let mut runner = dabi_editor::AiRunner::new(dabi_editor::default_catalog());
            let mut approver = ChannelApprover {
                tx: approver_tx,
                rx: decision_rx,
                cancel: cancel.clone(),
            };
            let limits = dabi_editor::RunnerLimits::default();
            let events_tx = events_tx;
            let mut events = |event: dabi_editor::AiEvent| {
                let _sent = events_tx.send(dabi_editor::AiWorkerMsg::Event(event));
            };
            let outcome = runner.run_with_approver(
                &mut *provider,
                &mut executor,
                req,
                &mut approver,
                &limits,
                &cancel,
                &mut events,
            );
            let msg = dabi_editor::AiWorkerMsg::Done(match outcome {
                Ok(outcome) => Ok(outcome),
                Err(error) => Err(error.to_string()),
            });
            let _sent = tx.send(msg);
        });
    if let Err(error) = spawn_result {
        inner.ai_rx = None;
        inner.ai_cancel = None;
        inner.ai_decision_tx = None;
        inner.ai_apply_rx = None;
        inner.ai_apply_tx = None;
        inner.editor.ai.cancel_token = None;
        inner.editor.ai.running = false;
        inner.editor.ai.status = Some(format!("failed: could not spawn AI worker: {error}"));
    }
}

/// Drain every pending mutation-apply request each frame and
/// execute it on the live document **on this (main) thread** via
/// [`dabi_editor::execute_apply_request`], replying on
/// `ai_apply_tx` and appending the transcript line via
/// [`dabi_editor::note_ai_apply_applied`]. Called **before**
/// [`poll_ai_completions`] so a blocked worker is unblocked (and
/// its `ToolExecuted`/`Done` events fold in afterwards) in the
/// same frame; requests are collected first so no channel borrow
/// overlaps the `&mut editor`/`&mut document` execution. The
/// bridge is strictly sequential (the worker blocks awaiting
/// each reply), so at most one request is ever queued. A
/// disconnected apply channel (worker thread gone) just stops
/// the drain — `poll_ai_completions` owns the run teardown and
/// clears both apply ends there. No worker: a no-op.
fn poll_ai_apply_requests(inner: &mut EditorInner) {
    let mut requests: Vec<dabi_editor::ApplyRequest> = Vec::new();
    if let Some(rx) = inner.ai_apply_rx.as_ref() {
        while let Ok(req) = rx.try_recv() {
            requests.push(req);
        }
    }
    for req in requests {
        let result =
            dabi_editor::execute_apply_request(&mut inner.editor, &mut inner.document, req);
        dabi_editor::note_ai_apply_applied(
            &mut inner.editor,
            &result.call_id,
            result.ok,
            &result.message,
        );
        if let Some(tx) = inner.ai_apply_tx.as_ref() {
            let _sent = tx.send(result);
        }
    }
}

/// Drain every pending ASK worker message each frame and fold it
/// into the panel state via [`dabi_editor::handle_ai_completion`]
/// (events append transcript lines; the terminal `Done` ends the
/// run). Messages are collected first so the reducer's `&mut`
/// panel borrow never overlaps the channel borrow. On `Done` (or
/// a worker disconnect without one — e.g. a panicked thread, which
/// must not leave the panel `running` forever) the host drops the
/// channel/token/decision-sender/apply-end set (and any pending
/// approval); a disconnect while running also marks the panel
/// failed. No worker: a no-op.
fn poll_ai_completions(inner: &mut EditorInner) {
    let mut messages: Vec<dabi_editor::AiWorkerMsg> = Vec::new();
    let mut disconnected = false;
    if let Some(rx) = inner.ai_rx.as_ref() {
        loop {
            match rx.try_recv() {
                Ok(msg) => messages.push(msg),
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    disconnected = true;
                    break;
                }
            }
        }
    }
    let mut done = false;
    for msg in messages {
        done |= matches!(msg, dabi_editor::AiWorkerMsg::Done(_));
        dabi_editor::handle_ai_completion(&mut inner.editor.ai, msg);
    }
    if done {
        inner.ai_rx = None;
        inner.ai_cancel = None;
        inner.ai_decision_tx = None;
        inner.ai_apply_rx = None;
        inner.ai_apply_tx = None;
    } else if disconnected {
        inner.ai_rx = None;
        inner.ai_cancel = None;
        inner.ai_decision_tx = None;
        inner.ai_apply_rx = None;
        inner.ai_apply_tx = None;
        // No Done message arrives on disconnect, so the pending
        // approval bookkeeping is cleared here instead (the Done
        // branch of handle_ai_completion clears it otherwise).
        inner.editor.ai.pending_approval = None;
        inner.editor.ai.approval_decision = None;
        if inner.editor.ai.running {
            inner.editor.ai.running = false;
            inner.editor.ai.cancel_token = None;
            inner.editor.ai.status = Some("failed: AI worker disconnected".to_owned());
        }
    }
}

/// One presented frame: egui pass → clear pass → egui render → submit.
/// Returns `Err` only on internal invariant failure (state/renderer
/// missing right after lazy init), which the platform turns into a
/// loop exit with that error.
#[allow(clippy::too_many_lines)] // frame pipeline (init → PIE/script flags → refresh → UI → present) reads top-to-bottom in one place
fn draw_frame(
    shared: &Rc<RefCell<EditorInner>>,
    ctx: &DrawContext,
    exit_flag: &Cell<bool>,
) -> Result<(), PlatformError> {
    let mut inner = shared.borrow_mut();
    if inner.adapter_summary.is_empty() {
        inner.adapter_summary = ctx.report.summary();
    }
    inner.ensure_egui_state(ctx.window);
    inner.ensure_renderer(ctx.device, ctx.format);
    inner.ensure_mesh_renderer(ctx.device, ctx.queue);
    // 0) AI ASK: consume the previous frame UI pass's Ask flag
    // (`handle_ai_spawn_request` spawns the worker thread with a
    // scene snapshot), then execute any approved mutation the
    // worker is blocked on (`poll_ai_apply_requests`, main
    // thread, live document + journal), then drain every pending
    // worker message into the panel state so this frame's AI tab
    // shows the new events/status (busy repaint makes the lag
    // one frame).
    handle_ai_spawn_request(&mut inner);
    poll_ai_apply_requests(&mut inner);
    poll_ai_completions(&mut inner);
    // 1) Apply the previous frame UI pass's PIE Play/Stop flags
    // (the Viewport buttons only set flags on `editor`; the
    // PieWorld lives in `inner.pie`, host-side). A start builds
    // the cloned world from the current loaded scene; a stop
    // drops it, discarding every PIE edit — the canonical scene
    // was never touched.
    {
        // Disjoint field split (through the `RefMut` guard the
        // fields must be destructured to borrow side by side).
        let EditorInner {
            editor,
            pie,
            document,
            script_host,
            ..
        } = &mut *inner;
        dabi_editor::handle_pie_requests(editor, pie, &document.loaded);
        // 1b) Consume the previous UI pass's Assets-script Run flag
        // (same 1-frame pattern as PIE above: the flag was set
        // after the UI pass that drew the Run button, and runs
        // here at frame start, so status/logs land in this frame's
        // UI). The ScriptHost (owned in `inner.script_host`, never
        // in `EditorState`) is created lazily inside
        // `execute_script_request` on first use; the script's world
        // is its own, separate from the editor scene and PIE.
        let _ran = dabi_editor::handle_script_run_request(editor, script_host);
    }
    // 2) PIE physics step, before the viewport refresh below so
    // this frame's texture already shows the stepped pose. dt
    // comes from the previous frame's Instant (clamped to 0.25 s
    // inside `step_pie`); `last_instant` resets every frame
    // whether PIE is active or not. Play/Stop clicks in this
    // frame's UI pass apply at the next frame's step 1
    // (documented 1-frame transitions).
    let pie_dt = inner
        .last_instant
        .map_or(0.0, |instant| instant.elapsed().as_secs_f32());
    inner.last_instant = Some(std::time::Instant::now());
    // Profiler: record this frame's host dt (the same `Instant`
    // delta PIE steps with above) into the Profiler tab's ring
    // BEFORE the UI pass below, so the panel shows the current
    // frame. The first frame's dt is 0.0 by construction and
    // `record` ignores it (finite-and-positive only). The
    // headless smoke path bypasses `draw_frame` entirely (no
    // loop, no `Instant`), so it records nothing — its Profiler
    // tab stays empty (documented in `dabi_editor`).
    inner.editor.profiler.record(pie_dt);
    if inner.editor.pie_active
        && let Some(pie) = inner.pie.as_mut()
    {
        dabi_editor::step_pie(pie, pie_dt);
    }
    // 3) Re-render the viewport texture iff the orbit, the
    // loaded model, the mesh node's transform, or the PIE world
    // changed since the last attempt (a drag, an Assets-tab load,
    // an Inspector translation edit, or a moving PIE body in this
    // frame's step shows up here; busy repaint presents it on
    // the next frame). While PIE is active the refresh uses
    // `pie_viewport_mvp_posed` instead of the posed path.
    inner.refresh_viewport_texture(ctx);
    let viewport_texture = inner.viewport_texture_id;
    // Copy out (disjoint-field destructure below cannot borrow it):
    // this frame's gizmo placement, derived by the refresh above.
    let viewport_gizmo = inner.viewport_gizmo;

    // Disjoint field split: `editor` (UI state) and `document`
    // (loaded scene document) are separate fields, so both can be
    // borrowed mutably at once below — `document` into
    // Hierarchy/Inspector editing and Assets load replacement via
    // `draw_editor_ui`, `editor` for the rest of frame bookkeeping.
    let EditorInner {
        editor,
        egui_ctx,
        egui_state,
        renderer,
        adapter_summary,
        viewport_info_initialized,
        document,
        ai_decision_tx,
        ..
    } = &mut *inner;

    // Refresh viewport info, then take this frame's accumulated input.
    let raw_input = {
        let Some(state) = egui_state.as_mut() else {
            return Err(PlatformError::WindowFailed(
                "egui-winit state missing after init".to_owned(),
            ));
        };
        let is_init = !*viewport_info_initialized;
        let info = state
            .egui_input_mut()
            .viewports
            .entry(egui::ViewportId::ROOT)
            .or_default();
        egui_winit::update_viewport_info(info, egui_ctx, ctx.window, is_init);
        *viewport_info_initialized = true;
        state.take_egui_input(ctx.window)
    };

    let output = egui_ctx.run_pass(raw_input, |inner_ctx| {
        dabi_editor::draw_editor_ui(
            inner_ctx,
            editor,
            document,
            adapter_summary,
            viewport_texture,
            viewport_gizmo.as_ref(),
        );
    });
    editor.frame_count += 1;
    editor.clamp_clear_color();
    // Forward an approval decision recorded by this frame's UI
    // pass (AI tab Approve/Reject button) to the worker thread's
    // blocked approver — same 1-frame pattern as the PIE/script/Ask
    // flags consumed at frame start. A missing/dead decision
    // channel (run already over) drops the decision silently.
    if let Some(decision) = editor.ai.approval_decision.take()
        && let Some(tx) = ai_decision_tx.as_ref()
    {
        let _sent = tx.send(decision);
    }
    // Read the (possibly just-moved) sliders for this frame's clear.
    let clear_color = editor.wgpu_clear_color();

    let egui::FullOutput {
        platform_output,
        mut textures_delta,
        shapes,
        pixels_per_point,
        viewport_output,
    } = output;

    let close_requested = viewport_close_requested(&viewport_output);

    // Cursor / clipboard / IME application for this frame's output.
    if let Some(state) = egui_state.as_mut() {
        state.handle_platform_output(ctx.window, platform_output);
    }

    let Some(renderer) = renderer.as_mut() else {
        return Err(PlatformError::WindowFailed(
            "egui-wgpu renderer missing after init".to_owned(),
        ));
    };

    let pixels_per_point = if pixels_per_point.is_finite() && pixels_per_point > 0.0 {
        pixels_per_point
    } else {
        window_pixels_per_point(ctx.window)
    };

    apply_texture_deltas(renderer, ctx, &mut textures_delta);

    let paint_jobs = egui_ctx.tessellate(shapes, pixels_per_point);
    let screen_descriptor = egui_wgpu::ScreenDescriptor {
        size_in_pixels: [ctx.width, ctx.height],
        pixels_per_point,
    };

    encode_clear_and_egui(renderer, ctx, &paint_jobs, &screen_descriptor, clear_color);

    free_expired_textures(renderer, &mut textures_delta);

    // Busy repaint (v1): keep redrawing; the Fifo present paces it.
    ctx.window.request_redraw();

    if close_requested {
        exit_flag.set(true);
    }
    Ok(())
}

/// Windowed shell for a `--model` startup source. Event
/// forwarding happens before platform handling (platform docs):
/// egui-winit sees every event first; Esc/close exit stays
/// platform-owned afterwards.
fn run_window(model_path: &Path) -> Result<(), String> {
    // `EditorInner::new` also seeds + refreshes the Assets-tab
    // directory from `model_path` (its parent dir) before first frame.
    let mut initial = EditorInner::new(model_path);
    // Load before opening the window: failure keeps the shell usable
    // with the error shown in the UI (no viewport texture). This
    // initial load is not a *replacement*, so `model_generation`
    // stays 0; the first viewport render is still triggered because
    // `viewport_last_generation` starts as `None`.
    match dabi_editor::load_scene_file(model_path) {
        Ok(loaded) => initial.document.loaded = Some(loaded),
        Err(error) => initial.editor.load_error = Some(error),
    }
    run_window_inner(initial)
}

/// Windowed shell for a `--project` startup source: resolve the
/// manifest in `project_dir` and load its start scene before
/// opening the window. Failure handling mirrors the `--model`
/// path (existing behaviour): the shell still opens with no
/// scene and the error in `load_error`.
///
/// Assets seeding (documented decision): when the manifest
/// resolves, the tab seeds to the start scene's parent directory
/// (`scenes/` for a `dabi new` project) via
/// `EditorInner::new(&start_scene_path)`, so saved scenes are
/// listed (non-recursive over that one directory in v1). When
/// the manifest itself fails there is no start parent to seed,
/// so the tab seeds to the project root instead.
fn run_window_project(project_dir: &Path) -> Result<(), String> {
    match dabi_editor::load_project_manifest(project_dir) {
        Ok((_manifest, start_scene_path)) => {
            let mut initial = EditorInner::new(&start_scene_path);
            match dabi_editor::resolve_start_scene(project_dir) {
                Ok(loaded) => initial.document.loaded = Some(loaded),
                Err(error) => initial.editor.load_error = Some(error),
            }
            run_window_inner(initial)
        }
        Err(error) => {
            let mut initial = EditorInner::from_asset_dir(project_dir_asset_text(project_dir));
            initial.editor.load_error = Some(error);
            run_window_inner(initial)
        }
    }
}

/// Shared windowed loop for both startup sources, taking the
/// pre-seeded host state (loaded scene or `load_error` already
/// applied by the caller).
fn run_window_inner(initial: EditorInner) -> Result<(), String> {
    let shared = Rc::new(RefCell::new(initial));
    let exit_flag = Rc::new(Cell::new(false));

    let events_shared = Rc::clone(&shared);
    let draw_shared = Rc::clone(&shared);
    let draw_exit_flag = Rc::clone(&exit_flag);

    dabi_platform::run_windowed_full(
        "Dabi Studio — Phase 3 shell",
        move |ctx: &DrawContext| draw_frame(&draw_shared, ctx, &draw_exit_flag),
        move |event: &winit::event::WindowEvent, window: &Window| {
            let mut inner = events_shared.borrow_mut();
            // Feed `dabi_input` first: translated keyboard/mouse/
            // focus events accumulate in the editor input state and
            // are consumed by the next draw (`draw_editor_ui`'s
            // keyboard orbit + `begin_frame`). egui-winit still
            // receives the raw event below exactly as before.
            if let Some(input_event) = dabi_input::translate::translate_window_event(event) {
                inner.editor.input.feed(input_event);
            }
            inner.ensure_egui_state(window);
            if let Some(state) = inner.egui_state.as_mut() {
                let response = state.on_window_event(window, event);
                if response.repaint {
                    window.request_redraw();
                }
            }
        },
        &exit_flag,
    )
    .map_err(|error| format!("window: {error}"))
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match parse_args(&args) {
        Err(()) => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
        Ok(Mode::Help) => {
            println!("{USAGE}");
            println!(
                "  --model <path>      .glb or .dabiscene model to show (default {DEFAULT_MODEL}, relative to cwd)"
            );
            println!(
                "  --project <dir>     project directory holding one .dabiproject manifest; loads its start_scene (conflicts with --model)"
            );
            println!(
                "  --headless-smoke    one headless egui frame + viewport render proof, then exit (summary includes project=<name|none>)"
            );
            ExitCode::SUCCESS
        }
        Ok(Mode::HeadlessSmoke { start }) => {
            let result = match &start {
                StartSource::Model(model) => dabi_editor::run_headless_smoke(model),
                StartSource::Project(project_dir) => {
                    dabi_editor::run_headless_smoke_project(project_dir)
                }
            };
            match result {
                Ok(summary) => {
                    println!("headless-smoke: {summary}");
                    ExitCode::SUCCESS
                }
                Err(error) => {
                    eprintln!("headless-smoke: {error}");
                    ExitCode::FAILURE
                }
            }
        }
        Ok(Mode::Window { start }) => {
            let result = match &start {
                StartSource::Model(model) => run_window(model),
                StartSource::Project(project_dir) => run_window_project(project_dir),
            };
            match result {
                Ok(()) => ExitCode::SUCCESS,
                Err(error) => {
                    eprintln!("dabi_editor: {error}");
                    ExitCode::FAILURE
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        DEFAULT_MODEL, EditorInner, Mode, StartSource, initial_asset_dir, parse_args,
        project_dir_asset_text,
    };
    use std::path::{Path, PathBuf};

    fn args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    fn default_model() -> PathBuf {
        PathBuf::from(DEFAULT_MODEL)
    }

    fn window_model(path: &str) -> Mode {
        Mode::Window {
            start: StartSource::Model(PathBuf::from(path)),
        }
    }

    fn smoke_model(path: &str) -> Mode {
        Mode::HeadlessSmoke {
            start: StartSource::Model(PathBuf::from(path)),
        }
    }

    fn window_project(path: &str) -> Mode {
        Mode::Window {
            start: StartSource::Project(PathBuf::from(path)),
        }
    }

    fn smoke_project(path: &str) -> Mode {
        Mode::HeadlessSmoke {
            start: StartSource::Project(PathBuf::from(path)),
        }
    }

    #[test]
    fn initial_asset_dir_uses_model_parent() {
        // Default model parent (the documented seeding), absolute
        // parent, and the bare-filename fallback to ".".
        assert_eq!(
            initial_asset_dir(&PathBuf::from(DEFAULT_MODEL)),
            "fixtures/glb"
        );
        assert_eq!(
            initial_asset_dir(&PathBuf::from("/tmp/models/Fox.glb")),
            "/tmp/models"
        );
        assert_eq!(initial_asset_dir(&PathBuf::from("Box.glb")), ".");
        // Project seeding reuses the same rule on the resolved
        // start-scene path: a `dabi new` project seeds `scenes/`.
        assert_eq!(
            initial_asset_dir(&PathBuf::from("/tmp/proj/scenes/main.dabiscene")),
            "/tmp/proj/scenes"
        );
        assert_eq!(
            initial_asset_dir(&PathBuf::from("/tmp/proj/main.dabiscene")),
            "/tmp/proj"
        );
        // Manifest-failure fallback seeds the project root itself.
        assert_eq!(project_dir_asset_text(Path::new("/tmp/proj")), "/tmp/proj");
        assert_eq!(project_dir_asset_text(Path::new("")), ".");
    }

    #[test]
    fn editor_inner_seeds_assets_to_start_scene_parent() {
        // The documented `--project` seeding decision, exercised
        // headlessly (struct construction only, no window/GPU):
        // `EditorInner::new(start_scene_path)` seeds + refreshes
        // `scenes/`, so the saved start scene is listed.
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock is after the Unix epoch")
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "dabi_editor_main_seed_{}_{nanos}_{n}",
            std::process::id()
        ));
        let scenes = root.join("scenes");
        std::fs::create_dir_all(&scenes).expect("create scenes dir");
        std::fs::write(scenes.join("main.dabiscene"), b"dummy").expect("write dummy scene");

        let inner = EditorInner::new(&scenes.join("main.dabiscene"));
        assert_eq!(
            inner.editor.asset_dir_text,
            scenes.to_string_lossy().into_owned()
        );
        let names: Vec<&str> = inner
            .editor
            .asset_entries
            .iter()
            .map(|entry| entry.file_name.as_str())
            .collect();
        assert_eq!(names, vec!["main.dabiscene"]);
        std::fs::remove_dir_all(&root).expect("remove temp seed dir");
    }

    #[test]
    fn parse_args_modes() {
        assert_eq!(parse_args(&[]), Ok(window_model(DEFAULT_MODEL)));
        assert_eq!(
            parse_args(&args(&["--headless-smoke"])),
            Ok(smoke_model(DEFAULT_MODEL))
        );
        assert_eq!(parse_args(&args(&["--help"])), Ok(Mode::Help));
        assert_eq!(parse_args(&args(&["-h"])), Ok(Mode::Help));
        assert_eq!(DEFAULT_MODEL, "fixtures/glb/Box.glb");
    }

    #[test]
    fn parse_args_model_flag() {
        // --model alone selects the windowed mode with that model.
        assert_eq!(
            parse_args(&args(&["--model", "custom.glb"])),
            Ok(window_model("custom.glb"))
        );
        // --headless-smoke uses --model when given (both orders).
        assert_eq!(
            parse_args(&args(&["--headless-smoke", "--model", "custom.glb"])),
            Ok(smoke_model("custom.glb"))
        );
        assert_eq!(
            parse_args(&args(&["--model", "custom.glb", "--headless-smoke"])),
            Ok(smoke_model("custom.glb"))
        );
    }

    #[test]
    fn parse_args_project_flag() {
        // --project alone selects the windowed project mode.
        assert_eq!(
            parse_args(&args(&["--project", "myproj"])),
            Ok(window_project("myproj"))
        );
        assert_eq!(
            parse_args(&args(&["--project", "/tmp/some/proj"])),
            Ok(window_project("/tmp/some/proj"))
        );
        // --headless-smoke respects --project (both orders).
        assert_eq!(
            parse_args(&args(&["--headless-smoke", "--project", "myproj"])),
            Ok(smoke_project("myproj"))
        );
        assert_eq!(
            parse_args(&args(&["--project", "myproj", "--headless-smoke"])),
            Ok(smoke_project("myproj"))
        );
    }

    #[test]
    fn parse_args_rejects_model_project_conflict() {
        // Both source flags together are a usage error (exit 2),
        // in either order, with or without the smoke flag.
        for conflict in [
            args(&["--model", "a.glb", "--project", "proj"]),
            args(&["--project", "proj", "--model", "a.glb"]),
            args(&["--headless-smoke", "--model", "a.glb", "--project", "proj"]),
            args(&["--model", "a.glb", "--headless-smoke", "--project", "proj"]),
            args(&["--project", "proj", "--headless-smoke", "--model", "a.glb"]),
        ] {
            assert_eq!(
                parse_args(&conflict),
                Err(()),
                "conflict {conflict:?} must be Err"
            );
        }
        assert_eq!(default_model(), PathBuf::from(DEFAULT_MODEL));
    }

    #[test]
    fn parse_args_rejects_unknown() {
        assert_eq!(parse_args(&args(&["--bogus"])), Err(()));
        assert_eq!(parse_args(&args(&["--window"])), Err(()));
        assert_eq!(parse_args(&args(&["--headless-smoke", "extra"])), Err(()));
        assert_eq!(parse_args(&args(&["file.glb"])), Err(()));
        // Missing values, flag-like values, duplicated flags.
        assert_eq!(parse_args(&args(&["--model"])), Err(()));
        assert_eq!(parse_args(&args(&["--model", "--headless-smoke"])), Err(()));
        assert_eq!(
            parse_args(&args(&["--model", "a.glb", "--model", "b.glb"])),
            Err(())
        );
        assert_eq!(parse_args(&args(&["--headless-smoke", "--model"])), Err(()));
        assert_eq!(parse_args(&args(&["--help", "--model", "a.glb"])), Err(()));
        assert_eq!(parse_args(&args(&["--project"])), Err(()));
        assert_eq!(
            parse_args(&args(&["--project", "--model", "a.glb"])),
            Err(())
        );
        assert_eq!(
            parse_args(&args(&["--project", "a", "--project", "b"])),
            Err(())
        );
        assert_eq!(
            parse_args(&args(&["--headless-smoke", "--project"])),
            Err(())
        );
        assert_eq!(
            parse_args(&args(&["--headless-smoke", "--headless-smoke"])),
            Err(())
        );
    }

    /// Staged proposal for `tool` from the real default catalog
    /// (bridge-approver tests only; no network).
    fn staged_proposal(tool: &str) -> dabi_editor::ToolProposal {
        let spec = dabi_editor::default_catalog()
            .get(tool)
            .expect("tool must be in the default catalog")
            .clone();
        dabi_editor::ToolProposal::new(
            dabi_editor::ToolCall {
                id: "call-1".to_owned(),
                tool: tool.to_owned(),
                arguments: serde_json::json!({ "operations": [] }),
            },
            &spec,
            dabi_ai_protocol::WorldRevision(0),
            dabi_editor::AiRunId(1),
        )
    }

    #[test]
    fn channel_approver_read_only_approves_without_asking_ui() {
        use dabi_editor::ProposalApprover;
        let (msg_tx, msg_rx) = std::sync::mpsc::channel::<dabi_editor::AiWorkerMsg>();
        let (_decision_tx, decision_rx) =
            std::sync::mpsc::channel::<dabi_editor::ApprovalDecision>();
        let mut approver = super::ChannelApprover {
            tx: msg_tx,
            rx: decision_rx,
            cancel: dabi_editor::CancellationToken::new(),
        };
        let decision = approver.decide(&staged_proposal("scene.inspect"));
        assert_eq!(decision, dabi_editor::ApprovalDecision::Approve);
        assert!(
            matches!(msg_rx.try_recv(), Err(std::sync::mpsc::TryRecvError::Empty)),
            "read-only approval must not send an approval request"
        );
    }

    #[test]
    fn channel_approver_stage_proposal_waits_for_ui_decision() {
        use dabi_editor::ProposalApprover;
        let (msg_tx, msg_rx) = std::sync::mpsc::channel::<dabi_editor::AiWorkerMsg>();
        let (decision_tx, decision_rx) =
            std::sync::mpsc::channel::<dabi_editor::ApprovalDecision>();
        let proposal = staged_proposal("scene.plan");
        let worker = std::thread::spawn(move || {
            let mut approver = super::ChannelApprover {
                tx: msg_tx,
                rx: decision_rx,
                cancel: dabi_editor::CancellationToken::new(),
            };
            approver.decide(&proposal)
        });
        let msg = msg_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("approval request must reach the UI side");
        match msg {
            dabi_editor::AiWorkerMsg::ApprovalRequested { summary } => {
                assert_eq!(summary.call_id, "call-1");
                assert_eq!(summary.tool, "scene.plan");
                assert_eq!(summary.risk, dabi_editor::ToolRisk::StageOnly);
            }
            other => panic!("expected ApprovalRequested, got {other:?}"),
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
        decision_tx
            .send(dabi_editor::ApprovalDecision::Approve)
            .expect("decision send must succeed while worker waits");
        assert_eq!(
            worker.join().expect("approver thread must finish"),
            dabi_editor::ApprovalDecision::Approve
        );
    }

    #[test]
    fn channel_approver_rejects_fast_when_run_cancelled() {
        use dabi_editor::ProposalApprover;
        let (msg_tx, msg_rx) = std::sync::mpsc::channel::<dabi_editor::AiWorkerMsg>();
        let (_decision_tx, decision_rx) =
            std::sync::mpsc::channel::<dabi_editor::ApprovalDecision>();
        let cancel = dabi_editor::CancellationToken::new();
        cancel.cancel();
        let mut approver = super::ChannelApprover {
            tx: msg_tx,
            rx: decision_rx,
            cancel,
        };
        let started = std::time::Instant::now();
        let decision = approver.decide(&staged_proposal("scene.plan"));
        assert_eq!(decision, dabi_editor::ApprovalDecision::Reject);
        assert!(
            started.elapsed() < std::time::Duration::from_secs(2),
            "cancelled wait must reject within the 50 ms poll granularity"
        );
        // The request was still sent before the wait began.
        let msg = msg_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("approval request must have been sent");
        assert!(matches!(
            msg,
            dabi_editor::AiWorkerMsg::ApprovalRequested { .. }
        ));
    }

    /// Drive `worker` to completion by polling the apply bridge
    /// from this (test-main) thread, bounded so a broken bridge
    /// fails the test instead of hanging it.
    fn drive_apply_poll_until_finished(
        inner: &mut super::EditorInner,
        worker: &std::thread::JoinHandle<dabi_editor::ToolResult>,
    ) {
        for _ in 0..200 {
            super::poll_ai_apply_requests(inner);
            if worker.is_finished() {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        panic!("AI apply worker did not finish within the poll budget");
    }

    #[test]
    fn ai_apply_bridge_executes_approved_transaction_on_main_thread() {
        // Real channels + a real worker thread running the
        // executor (the A9 bridge-test pattern): the executor
        // blocks on the bridge while this thread plays the host
        // poll, which must execute the approved
        // `transaction.apply` on the live document through the
        // journal and reply.
        let box_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/glb/Box.glb");
        let loaded = dabi_editor::load_scene(&box_path).expect("real Box.glb must load");
        let before = loaded.scene.nodes[0].translation;
        let mut inner = super::EditorInner::from_asset_dir(".".to_owned());
        let snapshot = dabi_editor::SceneReadExecutor::from_loaded(&loaded, Vec::new());
        inner.document.loaded = Some(loaded);
        let (apply_req_tx, apply_req_rx) = std::sync::mpsc::channel::<dabi_editor::ApplyRequest>();
        let (apply_res_tx, apply_res_rx) = std::sync::mpsc::channel::<dabi_editor::ApplyResult>();
        inner.ai_apply_rx = Some(apply_req_rx);
        inner.ai_apply_tx = Some(apply_res_tx);
        let mut executor = snapshot.with_apply_bridge(
            apply_req_tx,
            apply_res_rx,
            dabi_editor::CancellationToken::new(),
        );
        let worker = std::thread::spawn(move || {
            let spec = dabi_editor::default_catalog()
                .get("transaction.apply")
                .expect("transaction.apply is in the default catalog")
                .clone();
            let call = dabi_editor::ToolCall {
                id: "call-1".to_owned(),
                tool: "transaction.apply".to_owned(),
                arguments: serde_json::json!({
                    "operations": [
                        { "op": "set_translation", "node": 0, "value": [3.0, 4.0, 5.0] }
                    ]
                }),
            };
            dabi_editor::ToolExecutor::execute(&mut executor, &call, &spec)
                .expect("executor always returns an in-band result")
        });
        drive_apply_poll_until_finished(&mut inner, &worker);
        let result = worker.join().expect("apply worker thread must finish");
        assert!(result.ok, "bridged apply must succeed: {:?}", result.error);
        assert_eq!(result.error, None);
        assert_eq!(result.call_id, "call-1");
        assert_eq!(result.output, serde_json::json!({ "applied": 1 }));
        let doc_loaded = inner.document.loaded.as_ref().expect("scene loaded");
        assert_eq!(doc_loaded.scene.nodes[0].translation, [3.0, 4.0, 5.0]);
        assert_eq!(
            inner.editor.journal.undo_depth(),
            1,
            "the bridged apply committed exactly one journal transaction"
        );
        assert!(
            inner.editor.ai.output_lines.iter().any(|line| {
                line == "applied call-1: ok=true (applied 1 operation(s) via ai apply call-1)"
            }),
            "transcript must carry the apply line: {:?}",
            inner.editor.ai.output_lines
        );

        // The same bridge carries `transaction.undo` back to the
        // pre-apply translation.
        let snapshot = dabi_editor::SceneReadExecutor::from_loaded(
            inner.document.loaded.as_ref().expect("scene loaded"),
            Vec::new(),
        );
        let (apply_req_tx, apply_req_rx) = std::sync::mpsc::channel::<dabi_editor::ApplyRequest>();
        let (apply_res_tx, apply_res_rx) = std::sync::mpsc::channel::<dabi_editor::ApplyResult>();
        inner.ai_apply_rx = Some(apply_req_rx);
        inner.ai_apply_tx = Some(apply_res_tx);
        let mut executor = snapshot.with_apply_bridge(
            apply_req_tx,
            apply_res_rx,
            dabi_editor::CancellationToken::new(),
        );
        let worker = std::thread::spawn(move || {
            let spec = dabi_editor::default_catalog()
                .get("transaction.undo")
                .expect("transaction.undo is in the default catalog")
                .clone();
            let call = dabi_editor::ToolCall {
                id: "call-2".to_owned(),
                tool: "transaction.undo".to_owned(),
                arguments: serde_json::json!({}),
            };
            dabi_editor::ToolExecutor::execute(&mut executor, &call, &spec)
                .expect("executor always returns an in-band result")
        });
        drive_apply_poll_until_finished(&mut inner, &worker);
        let result = worker.join().expect("undo worker thread must finish");
        assert!(result.ok, "bridged undo must succeed: {:?}", result.error);
        assert_eq!(result.output, serde_json::json!({ "undone": true }));
        let doc_loaded = inner.document.loaded.as_ref().expect("scene loaded");
        assert_eq!(doc_loaded.scene.nodes[0].translation, before);
        assert_eq!(inner.editor.journal.undo_depth(), 0);
    }
}
