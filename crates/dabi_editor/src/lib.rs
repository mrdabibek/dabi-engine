//! Dabi Studio editor shell logic (top tier, Phase 3 first slice).
//! See `PROGRESS.md` and `docs/adr/0008-editor-stack.md`.
//!
//! What is real in this slice (no placeholder UI):
//! - [`EditorState`]: the clear color actually used by the host's clear
//!   pass, the presented-frame counter, an adapter-info toggle, the
//!   viewport orbit angles (`yaw`/`pitch`), the persistent viewport
//!   fit centre (`camera_target`: `None` = auto-fit the current world
//!   bounds every frame, `Some(centre)` = frozen fit centre, see the
//!   Viewport-size/orbit limitation below), and an optional model-load
//!   error shown in the UI.
//! - [`draw_editor_ui`]: one `egui_dock` dock area (see
//!   [`initial_dock_state`]) with six real tabs — **Viewport** (the
//!   rendered mesh image with drag-to-orbit when the host supplies a
//!   viewport texture id (Alt+drag instead translates the mesh node
//!   in the camera plane, feeding the undo journal — see
//!   [`apply_viewport_drag`] / [`finish_viewport_drag`]), otherwise
//!   the project hub when nothing is loaded (see the hub bullet
//!   under "Explicitly deferred" below) or an "unavailable"
//!   label, world-axis gizmo-lite drag handles
//!   overlaid at the mesh-node origin when the host supplies a
//!   [`GizmoContext`] (see [`project_to_screen`] for the documented
//!   orientation assumption; a plain axis drag translates along
//!   that world axis, while **Shift+drag** on an axis rotates the
//!   mesh node about that world axis — see [`ViewportDragSession`] /
//!   [`SessionKind::Rotate`] and [`rotation_delta_for_pointer`] —
//!   and **Ctrl+drag** on an axis scales the mesh node along that
//!   world axis (the centre handle scales uniformly; see
//!   [`SessionKind::Scale`] / [`gizmo_scale_after_drag`])), any
//!   model-load error, and — above the image — the animation
//!   transport: clip selector, Play/Pause, time slider, and time
//!   label, plus the isolated PIE-physics Play/Stop toggle — see
//!   the PIE bullet at the end of these docs), **Hierarchy** (the
//!   loaded scene's node tree:
//!   roots from [`hierarchy_roots`], recursive collapsing rows, click
//!   to select into [`EditorState::selected_node`]), **Inspector**
//!   (the heading, the real adapter summary passed in from
//!   `dabi_platform`, an Undo/Redo button row bound to the bounded
//!   undo journal in [`EditorState::journal`] (see the journal bullet
//!   below; `Ctrl`/`Cmd`+`Z`, `Ctrl`/`Cmd`+`Shift`+`Z` and
//!   `Ctrl`/`Cmd`+`Y` drive the same journal from
//!   [`draw_editor_ui`]), RGB sliders bound to
//!   [`EditorState::clear_color`], the frame counter, a working
//!   "Reset clear color" button, and — for the selected node — its
//!   name/mesh labels plus translation sliders, YXZ Euler-degree
//!   rotation sliders, and scale sliders that edit the scene node's
//!   TRS directly (each drag is one journal transaction, see the
//!   journal bullet below); when the selected node is a prefab
//!   instance root the Inspector also lists its stored overrides
//!   (path + kind + per-kind value sliders bound to a temporary
//!   draft in [`EditorState::override_edit_session`], live-applied
//!   to the addressed descendant during the drag and journaled as
//!   one `editor.set_prefab_override` on finish, plus an `X`
//!   remove button), and when the selected node sits inside a
//!   prefab instance a "+ Translation override (selected node)"
//!   button captures its current translation as a new override on
//!   the instance root (see the journal bullet for the
//!   remove-does-not-revert limitation), and a
//!   "Save scene (.dabiscene)" button that persists the edited scene
//!   to the sibling file derived by [`scene_save_path_for`] from the
//!   loaded model's [`LoadedScene::source_path`] via
//!   [`apply_save_action`]) and a "Save selected node as prefab"
//!   button extracting the selected subtree ([`extract_prefab`]) to
//!   a sibling `.dabiprefab` ([`prefab_save_path_for`] /
//!   [`apply_save_prefab_action`]), and
//!   **Assets** (a directory of `.glb`, `.dabiscene`, `.dabiprefab`
//!   and `.luau` files from [`list_asset_files`]: editable directory
//!   text + Refresh, a selectable entry list, click-to-load for
//!   scenes via [`load_scene_file`] / [`try_replace_model`],
//!   click-to-instantiate for prefabs via
//!   [`try_instantiate_prefab`], and a **Script**
//!   section at the bottom — selected `.luau` file, Run button,
//!   last-run status, and the last 8 log lines (monospace). Run
//!   requests travel through [`EditorState::script_run_request`]
//!   (consumed by the windowed host after the UI pass that set it,
//!   like the PIE flags, via [`handle_script_run_request`]) to a
//!   lazily created `dabi_script::ScriptHost` owned by the host
//!   (`main.rs`), **not** by `EditorState` (`ScriptHost` owns a Lua
//!   state + worker thread and is not `Clone`). Source reads are
//!   capped at [`SCRIPT_SOURCE_MAX_BYTES`] (1 MiB); logs are capped
//!   at [`SCRIPT_LOG_CAP`] lines (drop-oldest). The script's
//!   `dabi.*` world is the host's **own ECS world**, separate from
//!   the editor scene and from PIE (documented v1 boundary, like
//!   the PIE isolated clone): running is allowed during PIE and
//!   never touches the canonical scene. There is **no hot reload**
//!   in the editor panel v1 (re-clicking Run re-reads and re-runs
//!   the file on the same host; `register_module` is not used).
//!   **AI** (Phase 7 first visible AI, ASK mode v1): a prompt field +
//!   Ask over an OpenAI-compatible endpoint configured from the
//!   environment ([`ai_env_config`]: `DABI_AI_ENDPOINT` /
//!   `DABI_AI_MODEL` / `DABI_AI_API_KEY`, documented defaults below).
//!   Ask only *sets* [`AiPanelState::spawn_request`]; the windowed
//!   host consumes it after the UI pass, clones a scene snapshot into
//!   a read-only [`SceneReadExecutor`], and runs
//!   [`dabi_ai_protocol::AiRunner::run_with_approver`] on a worker
//!   thread with a channel-backed approver (host-side, `main.rs`):
//!   read-only proposals are auto-approved with no UI, while
//!   [`dabi_ai_protocol::ToolRisk::StageOnly`]+ proposals send an
//!   [`AiWorkerMsg::ApprovalRequested`] and block the worker until
//!   the user answers the AI tab's approval card (or the run is
//!   cancelled/dropped, which decide as reject; there is no other
//!   timeout on a pending approval). Approved stage tools execute
//!   against the frozen snapshot — `scene.plan` validates its
//!   operations but applies nothing and other stage tools report
//!   not-implemented. Approved mutation tools (`transaction.apply`
//!   with `set_translation` operations, and `transaction.undo`)
//!   are the exception: the worker executor sends an
//!   [`ApplyRequest`] over a dedicated channel and blocks until
//!   the main thread replies — the main thread re-validates
//!   against the live scene and executes through the undo journal
//!   on the editor main thread (see [`execute_apply_request`];
//!   the approval card's preview already showed the operations
//!   arguments, and the apply itself runs the same frame the
//!   request lands, so there is no pending-apply card — the
//!   transcript line from [`note_ai_apply_applied`] is the status).
//!   Events flow back over an `mpsc` channel and are folded
//!   by [`handle_ai_completion`]. The HTTP call blocks the worker
//!   thread (30 s provider timeout), not the UI; the executor's
//!   scene snapshot is frozen at Ask time (like the PIE/script
//!   isolated worlds), so reads/plans never observe later edits
//!   and the worker itself never mutates the canonical scene —
//!   only the main-thread bridge execution does, through the
//!   journal. See
//!   [`apply_orbit_drag`] / [`orbit_mvp`] / [`viewport_mvp`] for the
//!   viewport orbit), and **Profiler** (spec §9 Developer tools, v1
//!   frame-time only): frames recorded count, average/p95/max/latest
//!   milliseconds, and a 120 px bar graph (y-max
//!   `max(33.34, max sample)` ms, white 16.67 ms target line; bars
//!   green ≤16.7 ms, amber ≤33.4 ms, red above — see
//!   [`frame_bar_color`]). Samples are real host frame dt from the
//!   editor's own loop, **not** egui's `predicted_dt`: the windowed
//!   host records each frame's `Instant` delta into
//!   [`EditorState::profiler`] before the UI pass (`main.rs`
//!   `draw_frame`, the same dt PIE steps with; the first frame's
//!   zero dt is ignored by [`ProfilerState::record`]). The headless
//!   smoke path has no loop and records nothing. **No GPU timing,
//!   render-pass breakdown, or memory counters in v1** (a
//!   puffin-style integration is deferred; spec §9's CPU/GPU/memory
//!   counters are only partly covered by this frame-time slice).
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
//! - Worker-offloaded model import: Assets-tab opens of
//!   worker-routed formats (`.glb`, `.gltf`, `.fbx`, `.obj`, `.usda`;
//!   see [`worker_route_for_path`]) go
//!   through [`open_model_path`], which (when a `dabi_import_worker`
//!   binary sits next to the editor exe or on `PATH`) sends the job
//!   (with `"include_scene": true`) to a **long-lived** worker
//!   session reused across imports — one outstanding job at a time
//!   (the NDJSON protocol is lockstep line-in/line-out with no job
//!   id, so a superseding open queues behind the in-flight response
//!   and is sent only when it arrives; see [`WorkerQueue`]) — and
//!   reads each one-line response on a reader thread into an `mpsc`
//!   channel, applying it on the main thread via
//!   [`poll_worker_import`] + [`try_replace_model`] — the parse
//!   never blocks the draw loop. Job lines are written from the
//!   main thread (one small line into the pipe buffer; no writer
//!   thread). The worker is respawned lazily on the next open after
//!   a death/timeout killed the previous one. Any worker failure
//!   (absent binary, spawn/job error, timeout, death) falls back to
//!   the in-process [`load_scene_file`] path for that file.
//!   Non-routed opens (`.dabiscene` load-backs, `.wav`, …) stay
//!   in-process (they are not scene imports). Note the in-process
//!   fallback itself only loads `.glb`/`.dabiscene`, so a routed
//!   `.fbx` with no reachable worker surfaces the chained error.
//! - [`load_project_manifest`] / [`resolve_start_scene`]: project
//!   open used by the binary's `--project <dir>` startup — finds the
//!   single `*.dabiproject` manifest in the project directory
//!   (the format `dabi new` writes), validates `format_version`
//!   and guards `start_scene` against escaping the project
//!   directory, then loads the start scene through
//!   [`load_scene_file`] (so `source_path` is the start-scene path).
//! - [`dabi_commands::CommandJournal`] (in [`EditorState::journal`]):
//!   the bounded undo/redo journal (spec §5's "Undo/Redo is a
//!   user-facing journal … bounded history"), migrated onto
//!   `dabi_commands` (Tier 2). Five editor commands run against the
//!   [`SceneDocument`] document type: `editor.set_translation`
//!   (Inspector drags — one transaction per drag session, captured
//!   by [`update_translation_edit_session`] — and viewport Alt+drag
//!   translations, one per finished drag via
//!   [`finish_viewport_drag`]), `editor.set_rotation` (Inspector
//!   Euler-degree drags — one transaction per drag session,
//!   captured by [`update_rotation_edit_session`] /
//!   [`finish_rotation_edit`]; transaction label `"edit rotation"` —
//!   and viewport gizmo Shift+drag rotations, one per finished
//!   drag via [`finish_viewport_drag`]; transaction label
//!   `"rotate node"`),
//!   `editor.set_scale` (Inspector scale drags — one per drag
//!   session via [`update_scale_edit_session`] /
//!   [`finish_scale_edit`]; label `"edit scale"` — and viewport
//!   gizmo Ctrl+drag scales, one per finished drag via
//!   [`finish_viewport_drag`]; transaction label `"scale node"`),
//!   `editor.set_material_color`
//!   (Inspector material-color drags — one transaction per drag
//!   session, captured by [`update_color_edit_session`] /
//!   [`finish_color_edit`]; transaction label `"edit material
//!   color"`), and `editor.replace_scene`
//!   whole-scene replacements via [`try_replace_model`] (full
//!   before/after [`LoadedScene`] snapshots cloned into the
//!   document on apply/revert — the documented v1 clone cost), and
//!   `editor.instantiate_prefab` (prefab instantiation via
//!   [`try_instantiate_prefab`], append-only apply undone by
//!   truncating every scene vector to its pre-instantiation length),
//!   `editor.set_prefab_override` (one prefab-instance override slot
//!   on an instance root: apply/revert rewrite **both** the stored
//!   `prefab_overrides[index]` entry and the addressed descendant
//!   node's TRS field (see `editor.set_prefab_override` in the code
//!   below; an unresolved
//!   descendant path is a documented no-op for the node write while
//!   the stored entry still updates),
//!   `editor.add_prefab_override` (append one override to an
//!   instance root; the value is captured from the node's current
//!   TRS, so apply changes no node), and
//!   `editor.remove_prefab_override` (remove one override slot;
//!   **loud v1 limitation:** removing an override does **not**
//!   revert the descendant to its template value — the template
//!   value is not retained anywhere once overridden, so only a
//!   re-instantiation restores it; the descendant keeps its current
//!   values). All three are tolerant no-op successes on a missing
//!   scene/root/index, exactly like the TRS commands.
//!   Translation slider/drag mutations still commit directly to
//!   the scene first; recording then executes the command against
//!   the document (its `apply` rewrites the same `after` value),
//!   so the journal owns the before/after pair and the revision.
//!   Saving does **not** clear the journal. The
//!   `CommandRegistry`/`CommandEnvelope` surface of
//!   `dabi_commands` is not used by the editor yet (commands are
//!   constructed directly and executed with
//!   [`dabi_commands::Permission::Write`]).
//! - [`run_headless_smoke`]: one real egui frame on a real headless GPU
//!   device (`Renderer::new` → `run_pass` → tessellate → texture upload →
//!   render into an offscreen texture → submitted-work completion).
//!   Its summary always carries a `project=<name|none>` field
//!   (`none` for a plain model path, the manifest `name` via
//!   [`run_headless_smoke_project`]).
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
//!   Alt+drag on the image translates the mesh node in the camera
//!   plane instead (mesh-node only; the grab scale is the documented
//!   approximation in [`viewport_world_per_pixel`]). Gizmo-lite
//!   handles (world X/Y/Z arrows at the mesh-node origin, drawn when
//!   the host passes a [`GizmoContext`] and PIE is inactive) translate
//!   **only along the dragged world axis** and take precedence over
//!   Alt+drag and orbit (see [`viewport_drag_mode`]); Shift+drag
//!   on a gizmo axis instead **rotates** the mesh node about that
//!   world axis (the pointer's angle around the node origin on
//!   screen drives the rotation — see
//!   [`rotation_delta_for_pointer`] for the documented sign
//!   convention and its near-origin singularity); Ctrl+drag on a
//!   gizmo axis instead **scales** the mesh node along that
//!   world axis, and Ctrl+drag on the centre handle scales
//!   uniformly (clamped to `0.01..=5.0` per edited component —
//!   see [`gizmo_scale_after_drag`]); there is no local-axis
//!   gizmo in v1. The fit centre is **persistent**
//!   ([`EditorState::camera_target`]): while it is `None` the viewport
//!   auto-fits the current world-bounds midpoint every frame (the old
//!   behaviour, which also re-centred a pure mesh-node translation
//!   away). The first Alt+drag or Inspector translation-slider
//!   session freezes the pre-edit world-bounds centre into it, so
//!   the edit visibly moves the mesh; orbiting then rotates around
//!   that frozen centre (there is no pan/zoom camera yet). Auto-fit
//!   resumes when the target clears: `R` reset
//!   ([`apply_keyboard_orbit`]), a successful
//!   [`try_replace_model`], a scene-replaced undo/redo
//!   ([`EditorState::apply_undo`]), or PIE stop
//!   ([`handle_pie_requests`]). Translation undo/redo deliberately
//!   keep the frozen target, so the mesh visibly moves back. The PIE
//!   fit always uses the PIE bounds centre (it tracks the simulated
//!   subject) and ignores `camera_target` entirely.
//! - **Asset browser (v1 limits)**: `.glb`, `.dabiscene` and
//!   `.luau` files are listed (`.luau` is runnable from the Script
//!   section, never dispatched to [`load_scene_file`]); no
//!   `.gltf` browser/load dispatch in this slice, no
//!   thumbnails, no delete/rename; the asset directory is manual
//!   text (hosts seed it from the initial model path, then the user
//!   edits it in the tab). Project open exists via the binary's
//!   `--project <dir>` (see [`resolve_start_scene`]): hosts seed
//!   the Assets tab to the start scene's parent directory (e.g.
//!   `scenes/`, so saved scenes are listed; the listing itself is
//!   still non-recursive — only top-level entries of the seeded
//!   directory are shown), and to the project root when the
//!   manifest cannot be read. There are no project settings beyond
//!   the manifest fields. **Project hub (v1):** with no scene
//!   loaded and no project opened, the Viewport tab shows a hub
//!   panel instead of the unavailable label — a recent-projects
//!   list (persisted across restarts in the editor settings file
//!   — [`settings::EditorSettings`] JSON at the location resolved
//!   by [`settings::default_settings_path`]; most-recent-first,
//!   deduped, capped at [`RECENT_PROJECTS_CAP`]; successful hub
//!   opens save best-effort, so a save failure never blocks the
//!   open), an
//!   "Open project…" path field + button that opens a project
//!   directory through the same [`resolve_start_scene`] load path
//!   as the binary's `--project` flag, and a disabled "Create
//!   project" button (its tooltip points at `dabi new`: the
//!   editor does not depend on `dabi_cli`, so there is no
//!   in-editor create path in v1). Recents track hub-initiated
//!   opens only; host-seeded `--project`/`--model` loads hide the
//!   hub but are not recorded as recents (no close-project path
//!   exists in v1 either).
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
//!   [`viewport_mvp`] / [`node_world_matrix`]) on its next refresh.
//!   Starting a slider edit also freezes the viewport fit centre
//!   ([`EditorState::camera_target`], see the Viewport bullet above),
//!   so a pure translation of the mesh node or an ancestor is
//!   *visibly* offset in the viewport instead of being re-centred
//!   away by the bounds fit; resetting the view, replacing the
//!   model, or stopping PIE resumes auto-fit. The viewport applies
//!   the active clip's sampled
//!   mesh-node TRS pose ([`posed_local_matrices`] /
//!   [`viewport_mvp_posed`], driven by the transport); the viewport
//!   now draws **every** mesh node (multi-mesh slice,
//!   [`viewport_mesh_worlds`]: one union-fit orbit camera, per-mesh
//!   MVP/colour/skin, recorded into one texture via
//!   `dabi_render::draw_meshes`); when a mesh carries skinning data
//!   and its node stores a `skin`, the same pose locals feed
//!   [`skin_matrices`] for that node's skin and the mesh is drawn
//!   through the GPU-skinning path (no first-skin fallback — legacy
//!   scenes without a stored skin render bind pose). Morph-weight
//!   evaluation is
//!   still **not** applied (weights channels are skipped). Rotation
//!   is editable as YXZ Euler **degrees** (`-180.0..=180.0` per
//!   component, via [`quat_to_euler_degrees`] /
//!   [`euler_degrees_to_quat`]; the ±180° seam jump and the 90° pitch
//!   (gimbal) equivalent-representation jump are known Euler v1
//!   limitations; viewport gizmo rotation is Shift+drag about a
//!   **world** axis only — see the Viewport bullet above) and scale is editable in `0.01..=5.0` per component
//!   ([`SCALE_EDIT_MIN`]..=[`SCALE_EDIT_MAX`]; edits clamp to that
//!   range, while an imported out-of-range value — zero, negative
//!   mirroring, or above 5 — is preserved until the user edits that
//!   component, via egui `SliderClamping::Edits`; viewport gizmo
//!   Ctrl+drag scales clamp to the same range per edited
//!   component). There are still no local-axis handles
//!   (rotation and scale are world-axis only). When the
//!   selected node's mesh carries a material, the Inspector also
//!   shows the material name, editable `base_color_factor` RGBA
//!   sliders (0.0..=1.0 per component, journaled like translation;
//!   live-written to `scene.materials[m].base_color_factor` during
//!   the drag), and a read-only texture label
//!   (`Texture: <name> (#idx)` or `Texture: none`). There is **no
//!   texture-assignment UI in v1** (documented limitation): the
//!   texture row is display-only. The windowed viewport derives
//!   each mesh's draw color **live** from
//!   `scene.materials[mesh.material]` each refresh (primary-mesh
//!   fallback to the cached [`LoadedScene::base_color`], white for
//!   other meshes — see [`viewport_mesh_worlds`]), and the host's
//!   refresh condition includes the per-draw signature
//!   ([`draws_signature`]) plus the material-color bits
//!   ([`viewport_material_color_bits`], held in `main.rs`'s
//!   `viewport_last_material_color`), so a material edit
//!   re-renders the viewport exactly like a transform edit. Material,
//!   rotation, and scale editing are disabled (read-only) while PIE
//!   runs, like translation. Hierarchy rows
//!   expand/collapse via `egui` collapsing headers (parent-row click
//!   toggles **and** selects; leaf rows are `selectable_label`s);
//!   malformed scenes are rendered defensively (out-of-range children
//!   shown as disabled "(missing child #n)" labels, cycles as
//!   "(cycle)", depth capped at [`HIERARCHY_MAX_DEPTH`]) even though
//!   importers validate their output.
//! - **Undo journal (v1 limits)**: only translation, rotation,
//!   scale, and material color edits, and whole scene replacements
//!   are journaled; snapshot memory is two full
//!   [`LoadedScene`] clones per replacement entry retained up to
//!   [`DEFAULT_JOURNAL_LIMIT`] entries (plus one document clone per
//!   apply/revert replay). A new executed transaction clears the
//!   redo stack. A translation entry whose target vanished (no
//!   scene loaded, node index out of range after a scene swap) is
//!   a **tolerant no-op**: the command applies/reverts nothing and
//!   succeeds, so the entry is consumed and moved between stacks
//!   exactly like the pre-migration `Skipped` path — except the
//!   journal revision still bumps (the old journal had no
//!   revision; `model_generation` is untouched either way, and
//!   [`EditorState::apply_undo`] reports `true` because a receipt
//!   exists). There is no dirty-state tracking: undoing past a
//!   save does not mark the scene modified, and saving does not
//!   clear the journal. Journal revision and
//!   [`EditorState::model_generation`] are separate counters: the
//!   revision bumps on every commit (execute/undo/redo), the
//!   generation only on a whole-scene replacement/apply.
//! - **Docking (real, in-memory only)**: [`EditorState::dock_state`]
//!   starts as [`initial_dock_state`] — Viewport, Hierarchy, Inspector,
//!   Assets, AI and Profiler as tabs of one leaf (Viewport active first); users can drag/split/undock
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
//! - **PIE physics (v1, isolated clone)**: the Viewport tab's
//!   "Play (PIE physics)" / "Stop" toggle
//!   ([`EditorState::pie_active`] plus the `pie_wants_start` /
//!   `pie_wants_stop` request flags) drives an isolated runtime
//!   world — a cloned ECS + `dabi_physics` world built by
//!   [`build_pie`] from the loaded scene's first (viewport) mesh
//!   node only. Spec §5: PIE clones an isolated runtime world and
//!   Stop discards gameplay edits; there is **no apply-back** in v1
//!   (the canonical scene is never mutated by PIE, Inspector
//!   translation sliders are read-only while PIE runs, and saving
//!   during PIE writes the untouched scene). The `PieWorld` itself
//!   lives in the host (`main.rs`'s inner struct), outside
//!   `EditorState`, because `PhysicsWorld` is not `Clone`;
//!   [`handle_pie_requests`] applies the previous UI pass's flags
//!   to that slot at the start of the next frame (1-frame
//!   transitions, like the existing viewport refresh lag). For a
//!   skinned mesh the PIE viewport ([`pie_viewport_mvp_posed`])
//!   normalizes skin matrices by the static mesh-node world and
//!   carries `pie_world` as the MVP model factor, so the rigid
//!   PIE motion moves skinned vertices while the clip's joint
//!   pose still applies; the rigid body itself remains the mesh
//!   node only (joints are not simulated). The PIE fit ignores
//!   [`EditorState::camera_target`] (it always centres the PIE
//!   bounds, tracking the simulated subject); PIE stop clears a
//!   frozen target so the static view re-centres on the canonical
//!   scene (see [`handle_pie_requests`]). A drivable vehicle may
//!   be spawned into the same session from the Viewport PIE
//!   toolbar ("Spawn vehicle" / "Remove vehicle", applied by
//!   [`handle_pie_requests`] like the Play/Stop flags): a default
//!   `dabi_physics` vehicle over the PIE ground built by
//!   [`build_pie`], driven by WASD + Space polled from egui while
//!   PIE runs (see [`vehicle_controls_from_keys`]), rendered as
//!   an extra rescaled-primary-mesh draw in
//!   [`pie_viewport_mesh_draws`]. Like PIE scripts it is
//!   session-only state — not persisted in scene v1 and discarded
//!   with the `PieWorld` on Stop.
//!
//! The windowed runtime path (in `main.rs`) is
//! IMPLEMENTED-UNVERIFIED: it compiles and shares the headless-verified
//! pieces, but no GUI window was launched during development/testing.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::ffi::OsStr;
use std::io::{BufRead, BufReader, Read as _, Write as _};
use std::path::{Component, Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

/// AI protocol types the host (`main.rs`) drives the ASK panel with,
/// re-exported so the binary needs no second direct naming path for
/// the runner/provider contract it spawns threads from. The editor
/// lib itself uses the same names internally.
pub use dabi_ai_protocol::{
    AiEvent, AiProvider, AiRunId, AiRunRequest, AiRunner, ApprovalDecision, ApprovalPolicy,
    CancellationToken, ChatMessage, ChatRole, ModelConfig, OpenAiCompatibleProvider,
    PolicyApprover, ProposalApprover, ProtocolError, RunnerLimits, RunnerOutcome, ToolCall,
    ToolCatalog, ToolExecutor, ToolProposal, ToolResult, ToolRisk, ToolSpec, UsageReport,
    default_catalog,
};
use dabi_asset_types::{
    AnimClip, CanonicalScene, MaterialData, MeshData, NodeData, PrefabData, PrefabOverride,
    PrefabOverrideValue, SkinData, TextureSource,
};
use dabi_commands::{
    CommandContext, CommandJournal, DynCommand, Permission, Transaction, TransactionReceipt,
    doc_mut,
};
use dabi_input::{Control, InputMap, InputState};
use dabi_math::{EulerRot, Mat4, Quat, Transform3, Vec3, Vec4};
use dabi_reflect::{
    RefValue, ReflectError, TypeInfo, TypeRegistry, ValueKind, field as reflect_field,
};
/// The persisted terrain spec (the `.dabiscene` envelope's `terrain`
/// field), re-exported from `dabi_scene` so hosts/tests name the one
/// type [`EditorState::terrain_spec`] holds without a second path.
pub use dabi_scene::TerrainSpec;
/// One persisted script attachment (the `.dabiscene` envelope's
/// `scripts` records), re-exported from `dabi_scene_types` so
/// hosts/tests name the type the envelope open pair returns without
/// a second path (mirrors the [`TerrainSpec`] re-export above).
pub use dabi_scene_types::ScriptRef;
use serde::{Deserialize, Serialize};

/// Editor settings persistence (hub recents): file format, path
/// resolution, and atomic save — see the module docs.
pub mod settings;
pub use settings::{EditorSettings, default_settings_path, settings_path_from};

// Animation sampling/pose/skin-matrix math lives in `dabi_anim`
// (Tier 3); the editor consumes it and re-exports the moved names so
// the `dabi_editor::sample_*` / `posed_local_matrices` / ... paths
// and the binary (`main.rs` uses `find_mesh_node` /
// `node_world_matrix`) keep working unchanged. `world_from_locals`
// was private in the editor, so it stays a private import here (the
// inline tests' hand-computed expectations use it; production
// paths resolve worlds via `world_transforms`); `parent_map` (first
// parent in node-index order wins) is used editor-side by the
// prefab-override path search ([`find_path_from_root`]) so its
// multi-parent semantics match the animation ancestor walks exactly.
#[cfg(test)]
use dabi_anim::world_from_locals;
pub use dabi_anim::{
    clip_duration, find_mesh_node, node_local_matrix, node_world_matrix, posed_local_matrices,
    sample_rotation, sample_scale, sample_translation, sample_weights, skin_matrices, trs_matrix,
};
use dabi_anim::{parent_map, skin_matrices_with_worlds, world_transforms};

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
    /// ASK-mode AI assistant over the loaded scene (read-only tools;
    /// see [`SceneReadExecutor`]).
    Ai,
    /// Frame-time profiler over host-recorded dt samples (see
    /// [`ProfilerState`]).
    Profiler,
}

/// Fresh dock layout: all six tabs in the main surface's root leaf,
/// in the order `[Viewport, Hierarchy, Inspector, Assets, Ai, Profiler]`.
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
        EditorTab::Ai,
        EditorTab::Profiler,
    ])
}

/// Editor shell state. Pure data + `wgpu` color conversion; the GPU /
/// window objects live in the binary (`main.rs`), not here. Not
/// `Clone`/`Debug`: [`Self::journal`] (`dabi_commands::CommandJournal`)
/// owns boxed trait-object commands, which are neither.
// Four bools: `show_adapter_info` plus the three spec-mandated PIE
// flags (`pie_active` / `pie_wants_start` / `pie_wants_stop`), kept
// as plain fields because the UI/host contract names them directly.
#[allow(clippy::struct_excessive_bools)]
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
    /// Persistent viewport fit centre in world space (the point the
    /// bounds fit centres on): `None` = auto-fit (current behaviour:
    /// centre on the mesh's current world-bounds midpoint every
    /// frame, see [`viewport_mvp`]); `Some(centre)` = frozen centre
    /// (orbiting still rotates around it; there is no pan/zoom yet).
    /// Frozen by the first Alt+drag session
    /// ([`apply_viewport_drag`]) or Inspector slider session
    /// ([`update_translation_edit_session`]) after a clear — to the
    /// mesh node's pre-edit static world-bounds centre — so a pure
    /// translation visibly moves the mesh instead of being
    /// re-centred away; later sessions keep the frozen centre (so
    /// cumulative edits stay visible) until a clear rule fires:
    /// `R` reset ([`apply_keyboard_orbit`]), successful
    /// [`try_replace_model`], scene-replaced undo/redo
    /// ([`Self::apply_undo`]), or PIE stop
    /// ([`handle_pie_requests`]). Translation undo/redo keep it.
    /// The PIE fit ignores it. Default `None`.
    pub camera_target: Option<[f32; 3]>,
    /// Model-load failure text, shown in the UI when the host set it
    /// (windowed host sets it when [`load_scene_file`] /
    /// [`resolve_start_scene`] fails). `None`
    /// when the model loaded (or in headless contexts without a model).
    pub load_error: Option<String>,
    /// Last base-color texture decode/upload failure from the PBR
    /// viewport path (`main.rs` refresh): set **once** (the first
    /// failure wins; later failures keep the original text) when an
    /// embedded texture fails to decode via `dabi_cook::decode_rgba8`
    /// or upload via `SpriteTexture::from_rgba8`. The affected
    /// material then renders factor-only (no texture) — a graceful
    /// fallback, never a crash. Cleared on a successful whole-scene
    /// replacement ([`try_replace_model`] / scene-replaced
    /// undo/redo). Pure UI-boundary state, like the rest of this
    /// struct: the GPU texture cache itself lives in the host
    /// (`main.rs`), not here.
    pub material_texture_error: Option<String>,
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
    /// Last successful Inspector "Save selected node as prefab"
    /// outcome text (`"Saved prefab: <path>"`), shown in the
    /// Inspector tab. `None` until a prefab save succeeds; cleared
    /// by [`try_replace_model`] on a successful replacement (the
    /// text described the old scene). Prefab-save failures go to
    /// [`Self::load_error`] instead (see
    /// [`apply_save_prefab_action`]).
    pub prefab_status: Option<String>,
    /// Persisted terrain specification of the scene envelope
    /// (`Some` = the scene carries generated terrain; `None` = no
    /// terrain). **State-only in v1:** add/remove/edit of this spec
    /// (the Inspector Terrain section, [`add_terrain`] /
    /// [`remove_terrain`] / [`set_terrain_spec`]) is deliberately
    /// **not** undo-journaled — undo/redo never touches it, so a
    /// terrain add cannot be undone and must not be expected to.
    ///
    /// Wiring (documented v1 limits): the Inspector "Save scene"
    /// action ([`apply_save_action`]) writes this spec into the
    /// `.dabiscene` envelope via `dabi_scene::save_scene_file`, and
    /// the envelope open pair ([`open_scene_envelope`] +
    /// [`apply_open_scene_envelope`]) is the load path that restores
    /// it into state. **Other load paths leave it untouched** — the
    /// Assets-tab click, host initial `--model` loads, and project
    /// hub opens all go through [`load_scene_file`] +
    /// [`try_replace_model`], which know only the canonical scene;
    /// after such a load this spec still describes the previous
    /// scene until a save/open-envelope path replaces it (a stale
    /// spec carried into a save is the documented v1 hazard of this
    /// split — hosts that care should open scenes through the
    /// envelope pair).
    pub terrain_spec: Option<TerrainSpec>,
    /// Node selected in the Hierarchy tab (index into the loaded
    /// scene's `nodes`), shown/edited in the Inspector. `None` until
    /// the user clicks a hierarchy row. The scene itself is **not**
    /// owned here (double-ownership would need cloning per frame):
    /// the host passes `&mut SceneDocument` (owning the single
    /// loaded slot) into [`draw_editor_ui`] alongside this state (see its
    /// docs for the borrow split). A stale index (scene replaced/
    /// shrunk) is rendered as "no selection" by the Inspector, never
    /// panicked. [`try_replace_model`] clears it on a successful
    /// load replacement, because indices belong to the old scene.
    pub selected_node: Option<usize>,
    /// Asset-browser directory text, edited by the Assets tab's
    /// `TextEdit` and read by [`refresh_assets`]. Hosts seed it (the
    /// windowed host from the initial model's parent directory; see
    /// `main.rs`); [`EditorState::new`] leaves it empty, which the
    /// Assets tab shows alongside "No .glb, .dabiscene, .dabiprefab
    /// or .luau assets in this directory".
    pub asset_dir_text: String,
    /// `.glb`/`.dabiscene`/`.dabiprefab`/`.luau` files found by the last
    /// [`refresh_assets`]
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
    /// Monotonic id of the latest model-open attempt (starts at 0,
    /// `+1` wrapping per attempt in [`open_model_path`]). Worker
    /// import sessions tag themselves with the id current at queue
    /// time; a response whose id no longer matches
    /// ([`should_apply_response`]) is stale — the user opened another
    /// file meanwhile — and is silently discarded. Deliberately
    /// separate from [`Self::model_generation`] (which counts
    /// *applied* replacements): this counts *attempts*, including
    /// ones that fall back in-process.
    pub import_generation: u64,
    /// The one in-flight worker-import session, if any (see
    /// [`WorkerImportSession`]): the outstanding job (plus at most
    /// one queued superseding open — the worker protocol is
    /// lockstep, one job at a time) and the long-lived
    /// `dabi_import_worker` process serving it, polled
    /// non-blockingly by [`poll_worker_import`] from
    /// `draw_editor_ui`. `Some` only while a job is outstanding;
    /// when a job settles the process moves back to the parked
    /// idle slot ([`Self::worker_process`]) for reuse by the next
    /// open, so repeated Assets browsing spawns the worker once.
    /// Death/timeout drops the session (killing/reaping the child)
    /// instead of parking it; the next open then re-locates and
    /// respawns lazily. Always `None` in headless contexts that
    /// never open a model through [`open_model_path`].
    pub worker_import: Option<WorkerImportSession>,
    /// The parked idle import-worker process ([`WorkerProcess`]):
    /// the long-lived `dabi_import_worker --serve` child plus its
    /// reader thread, held between imports after [`poll_worker_import`]
    /// settles a job. `Some` exactly when no job is outstanding
    /// ([`Self::worker_import`] is `None`) and a previously spawned
    /// worker is still believed alive; the next worker-routed open
    /// moves it into that job's session instead of spawning a new
    /// process. Dropped (killed/reaped) with the state, or on
    /// death/timeout/write-error teardown — see
    /// [`WorkerProcess`] lifecycle docs.
    pub worker_process: Option<WorkerProcess>,
    /// Per-job worker-import deadline applied to a [`WorkerQueue`]
    /// created by [`open_model_path`]: defaults to
    /// [`WORKER_IMPORT_TIMEOUT`] (30 s, production). Hosts/tests may
    /// shorten it (e.g. a wedged-worker timeout E2E drives the real
    /// deadline path with a sub-second value); a session already in
    /// flight keeps the timeout its queue was created with, and a
    /// promoted queued job reuses that same timeout.
    pub worker_import_timeout: Duration,
    /// Dock layout (tabs/splits/windows), mutated by `egui_dock` while
    /// [`draw_editor_ui`] runs. Starts as [`initial_dock_state`]; a
    /// tab the user closes is removed here and cannot be reopened in
    /// v1 (no reopen UI; restart restores all six tabs).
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
    /// Whether an isolated PIE physics session is running (spec §5).
    /// UI state only: the runtime [`PieWorld`] lives in the host
    /// (`main.rs`'s inner struct), outside this struct, because
    /// `dabi_physics::PhysicsWorld` is not `Clone`. The host keeps the two in sync through
    /// [`handle_pie_requests`] (after it runs, `pie_active` equals
    /// "a `PieWorld` exists in the host slot").
    pub pie_active: bool,
    /// Pending PIE start requested by the Viewport tab's
    /// "Play (PIE physics)" button during the current UI pass; the
    /// host applies it after the pass via [`handle_pie_requests`]
    /// (which clears the flag). 1-frame transition by design.
    pub pie_wants_start: bool,
    /// Pending PIE stop requested by the Viewport tab's "Stop"
    /// button (or by [`try_replace_model`] on a model swap). The
    /// host applies it after the UI pass, dropping the `PieWorld`
    /// and discarding every PIE edit (spec §5).
    pub pie_wants_stop: bool,
    /// Last PIE start failure text (e.g. no scene loaded, no node
    /// referencing the viewport mesh), shown red in the Viewport
    /// tab. Cleared on a successful start, on Stop, and when the
    /// user clicks Play again.
    pub pie_error: Option<String>,
    /// Pending PIE vehicle spawn requested by the Viewport PIE
    /// toolbar's "Spawn vehicle" button during the current UI
    /// pass; [`handle_pie_requests`] applies it to the host-owned
    /// `PieWorld` after the pass (which clears the flag) — the
    /// vehicle is PIE-session state only, never persisted in the
    /// scene (same boundary as PIE scripts).
    pub pie_vehicle_wants_spawn: bool,
    /// Pending PIE vehicle removal requested by the Viewport PIE
    /// toolbar's "Remove vehicle" button; applied (and cleared)
    /// by [`handle_pie_requests`] exactly like the spawn flag.
    pub pie_vehicle_wants_remove: bool,
    /// Mirror of "a vehicle is live in the host `PieWorld`",
    /// re-synced by [`handle_pie_requests`] every call (the same
    /// mirror pattern as [`Self::pie_active`]) so the toolbar can
    /// enable its Remove button without owning the `PieWorld`.
    pub pie_vehicle_live: bool,
    /// Desired PIE vehicle inputs for the current frame, written
    /// by the Viewport tab's egui key poll while PIE runs (see
    /// [`vehicle_controls_from_keys`]) and copied into the
    /// `PieWorld` by [`handle_pie_requests`] before the next
    /// `step_pie`. Zero whenever PIE is inactive or egui reports
    /// a focused text-entry widget. Tests drive PIE vehicles by
    /// setting this field (the same field the egui wiring writes)
    /// and calling [`handle_pie_requests`].
    pub pie_vehicle_controls: dabi_physics::VehicleControls,
    /// Bounded undo/redo journal (`dabi_commands::CommandJournal`,
    /// limit [`DEFAULT_JOURNAL_LIMIT`]; v1 commands:
    /// `editor.set_translation`, `editor.set_rotation`,
    /// `editor.set_scale`, `editor.set_material_color`, and
    /// `editor.replace_scene` against [`SceneDocument`]). Lives
    /// here so every mutation site
    /// (`try_replace_model`, Inspector sliders, the Inspector
    /// Undo/Redo row, the keyboard shortcuts) shares one journal
    /// without extra parameters; `execute` clears the redo stack
    /// and evicts the oldest transaction past the limit. Saving
    /// does not clear it (documented v1 behavior).
    pub journal: CommandJournal,
    /// Reflection registry driving the Inspector's property rows
    /// (`dabi_reflect`, Tier 1): `NodeData`/`MaterialData` types are
    /// registered at init by [`register_editor_reflect_types`] (see
    /// [`EditorState::new`]), and the selected-node/material sections
    /// iterate [`inspector_rows_for_type`] over it. Hosts/tests may
    /// register additional types at runtime; they then appear as rows
    /// from [`inspector_rows_for_type`] (the generic reflected-row
    /// widget path in the draw code handles fields beyond the
    /// journaled TRS/color sliders).
    pub reflect_registry: TypeRegistry,
    /// In-progress Inspector translation-drag session: the node and
    /// its pre-drag translation captured when the drag began (see
    /// [`update_translation_edit_session`] for the capture rules).
    /// `None` between edits. Cleared (without recording) on scene
    /// replacement, on undo/redo, when PIE disables the sliders, and
    /// when the selected node changes mid-session.
    pub translation_edit_session: Option<TranslationEditSession>,
    /// In-progress Inspector material-color drag session: the
    /// material index and its pre-drag `base_color_factor` captured
    /// when the drag began (see [`update_color_edit_session`] /
    /// [`finish_color_edit`] for the capture rules). `None` between
    /// edits. Cleared (without recording) on scene replacement, on
    /// undo/redo, when PIE disables the sliders, and when the
    /// selected material changes mid-session.
    pub color_edit_session: Option<ColorEditSession>,
    /// In-progress Inspector rotation-drag session: the node and
    /// its pre-drag `rotation_xyzw` captured when the drag began
    /// (see [`update_rotation_edit_session`] /
    /// [`finish_rotation_edit`]). `None` between edits. Cleared
    /// (without recording) on scene replacement, on undo/redo,
    /// when PIE disables the sliders, and when the selected node
    /// changes mid-session.
    pub rotation_edit_session: Option<RotationEditSession>,
    /// In-progress Inspector scale-drag session: the node and its
    /// pre-drag `scale` captured when the drag began (see
    /// [`update_scale_edit_session`] / [`finish_scale_edit`]).
    /// `None` between edits. Discard rules mirror
    /// [`Self::rotation_edit_session`].
    pub scale_edit_session: Option<ScaleEditSession>,
    /// In-progress Inspector prefab-override drag session: the
    /// instance root, the override slot index, the stored override
    /// when the drag began (`before`), and the **draft** value the
    /// sliders edit (a temporary copy — the stored
    /// `prefab_overrides[index]` entry is only rewritten when the
    /// session finishes and executes one
    /// `editor.set_prefab_override`; the draft is live-applied to
    /// the addressed descendant node during the drag, see
    /// [`update_override_edit_session`]). `None` between edits.
    /// Discard rules mirror the other sessions: cleared without
    /// recording on scene replacement, undo/redo, any AI apply,
    /// PIE activation (host-side start and the read-only Inspector
    /// branch), and when the selected node/row changes mid-session
    /// (detected by the per-frame update/draw for that row).
    pub override_edit_session: Option<OverrideEditSession>,
    /// In-progress viewport Alt+drag / gizmo-axis session (see
    /// [`ViewportDragSession`] / [`apply_viewport_drag`]): the mesh
    /// node, its pre-drag translation, and — by
    /// [`SessionKind`] — either the accumulated translation delta
    /// in **world units** (Alt+drag accumulates camera-plane
    /// deltas from [`drag_translation_delta`]; gizmo drags
    /// accumulate deltas along one world axis), or, for a
    /// Shift+drag gizmo rotation, the pre-drag quaternion and the
    /// accumulated angle about one world axis, or, for a
    /// Ctrl+drag gizmo scale, the pre-drag scale and the
    /// accumulated pointer delta along one world axis (or
    /// uniformly from the centre handle). `None` between drags.
    /// Cleared (without recording) on scene replacement, on
    /// undo/redo, and when PIE becomes active (PIE
    /// alt-drag/gizmo are ignored — the `Option` is cleared
    /// wholesale, rotate/scale sessions included); a finished
    /// drag with a net change executes one
    /// `editor.set_translation` (translate sessions),
    /// `editor.set_rotation` (rotate sessions), or
    /// `editor.set_scale` (scale sessions) transaction (see
    /// [`finish_viewport_drag`]).
    pub viewport_drag: Option<ViewportDragSession>,
    /// Captured `dabi.log` lines from script runs, oldest first,
    /// capped at [`SCRIPT_LOG_CAP`] (drop-oldest; see
    /// [`execute_script_request`]). The Assets Script section shows
    /// the last 8. Empty until a script logs.
    pub script_log_lines: Vec<String>,
    /// Last script-run outcome text (`"Ok: ran …"` or
    /// `"Err: …"`), shown in the Assets Script section. `None`
    /// until the first run request is executed.
    pub script_status: Option<String>,
    /// `.luau` file selected in the Assets tab (clicking a `.luau`
    /// entry selects it here; it never loads as a scene).
    pub selected_script: Option<PathBuf>,
    /// Pending script run requested by the Assets Script section's
    /// Run button during the current UI pass; the windowed host
    /// consumes it after that UI pass (frame-start of the next
    /// frame, like the PIE flags) via
    /// [`handle_script_run_request`] / [`execute_script_request`],
    /// which clears the flag. The `ScriptHost` itself lives in the
    /// host (`main.rs`), not here — it is not `Clone` (Lua state +
    /// worker thread).
    pub script_run_request: Option<PathBuf>,
    /// Per-node Luau script attachments (Inspector "Scripts"
    /// section): `(node, path)` pairs in attach order, deduped per
    /// `(node, path)` by [`attach_script`]. Scripts run **only
    /// during PIE** (see [`PieScriptSession`]).
    ///
    /// **Persistence (envelope paths only, mirroring
    /// [`Self::terrain_spec`]):** attachments persist into the
    /// `.dabiscene` envelope as name-keyed [`ScriptRef`] records.
    /// The Inspector "Save scene" action ([`apply_save_action`])
    /// converts each attachment's node index to that node's name in
    /// the scene being saved (an out-of-range index or a non-UTF-8
    /// path is silently skipped on save — see
    /// `script_refs_from_attachments`), and the envelope open pair
    /// ([`open_scene_envelope`] + [`apply_open_scene_envelope`])
    /// restores them into this list by first-match name resolution
    /// against the newly opened scene, **replacing** any previous
    /// attachments (the envelope is the truth on that path, exactly
    /// like `terrain_spec`; opening a legacy/script-less envelope
    /// therefore clears the list). Script paths are stored verbatim
    /// (relative paths resolve against the working directory at
    /// restore; absolute paths are preserved but not portable — see
    /// [`ScriptRef`]). **Other load paths leave this list
    /// untouched** — Assets-tab clicks, host `--model` loads, and
    /// hub opens go through [`load_scene_file`] +
    /// [`try_replace_model`], which know only the canonical scene;
    /// after such a load stale entries still describe the previous
    /// scene until an envelope save/open replaces them (documented
    /// v1 hazard, mirroring the [`Self::terrain_spec`] split). PIE
    /// start skips out-of-range entries with a script error
    /// recorded. Attachments carry no journal entries (undo/redo
    /// never touches them).
    pub script_attachments: Vec<ScriptAttachment>,
    /// Inspector Scripts-section path text field (mirrors
    /// [`Self::asset_dir_text`]'s text-field pattern); the Attach
    /// button trims it into [`attach_script`] and clears it on
    /// success.
    pub script_attach_text: String,
    /// Last attach failure text (`"attach failed: …"`), shown red
    /// in the Inspector Scripts section (mirrors
    /// [`Self::save_error`]). An invalid attach leaves
    /// [`Self::script_attachments`] unchanged. Cleared on the next
    /// successful attach (including a deduped re-attach). The
    /// envelope open pair also writes here: when restoring a saved
    /// scene's attachments skips any record (node name gone, or
    /// script file missing at restore), it becomes
    /// `"<n> script attachment(s) could not be restored"` for the
    /// skipped count `n` (see [`apply_open_scene_envelope`]).
    pub script_attach_error: Option<String>,
    /// AI tab panel state (Phase 7 ASK mode): prompt draft, status,
    /// capped output lines, running flag, cancellation token, and
    /// the pending spawn request the windowed host consumes after
    /// the UI pass (see [`AiPanelState`] / [`SceneReadExecutor`]).
    /// Pure UI-boundary state like the rest of this struct: the
    /// worker thread + channel live in the host (`main.rs`).
    pub ai: AiPanelState,
    /// Profiler panel state: bounded frame-time samples (capacity
    /// [`PROFILER_SAMPLE_CAP`]) recorded by the windowed host from
    /// its own frame `Instant` delta before each UI pass (see
    /// [`ProfilerState::record`] / `main.rs` `draw_frame`). The
    /// headless smoke path never records (no loop), so a fresh
    /// state's Profiler tab shows the empty state.
    pub profiler: ProfilerState,
    /// Project-hub recents: project directories opened through
    /// the hub ([`try_open_project`]), most-recent-first, deduped,
    /// capped at [`RECENT_PROJECTS_CAP`] (see [`push_recent`] /
    /// [`record_recent`]). Persisted across restarts: seeded from
    /// [`EditorSettings`] at [`Self::settings_path`] by
    /// [`Self::new`] / [`Self::new_with_settings_path`] and saved
    /// best-effort by [`record_recent`] on every successful hub
    /// open (a save failure never breaks the open). Host-seeded
    /// `--project`/`--model` loads are not recorded here (they
    /// still hide the hub via [`hub_has_project`]).
    pub recent_projects: Vec<PathBuf>,
    /// Project directory of the last successful hub open
    /// ([`try_open_project`]); `None` until one succeeds. There
    /// is no close-project path in v1, so once set it stays set
    /// for the session (the hub also hides whenever any scene is
    /// loaded — see [`hub_has_project`]).
    pub current_project_dir: Option<PathBuf>,
    /// Project-directory text field of the hub's "Open project…"
    /// row (mirrors [`Self::asset_dir_text`]'s text-field pattern;
    /// the editor has no file-dialog dependency in v1). Empty at
    /// init; the hub button trims it and opens it through
    /// [`try_open_project`].
    pub hub_project_dir_text: String,
    /// Settings file hub recents persist to (seeded at
    /// construction from [`EditorSettings::load`], saved
    /// best-effort by [`record_recent`]). Production location is
    /// [`settings::default_settings_path`]; tests point it at a
    /// temp path via [`Self::new_with_settings_path`].
    pub settings_path: PathBuf,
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

/// Maximum retained frame-time samples in [`ProfilerState`]
/// (240 at 60 Hz ≈ 4 s of history; documented v1 cap).
pub const PROFILER_SAMPLE_CAP: usize = 240;

/// 60 Hz frame budget in milliseconds (`1000 / 60`, rounded to
/// 16.67), drawn as the Profiler graph's white target line. The
/// bar-color green threshold ([`FRAME_BAR_GREEN_MAX_MS`], 16.7) is
/// deliberately a hair above this line's position.
pub const FRAME_TARGET_MS: f32 = 16.67;

/// Bar-color threshold: samples `<=` this many ms are green
/// (at/under the 60 Hz budget, within rounding).
pub const FRAME_BAR_GREEN_MAX_MS: f32 = 16.7;

/// Bar-color threshold: samples `<=` this many ms (but above
/// [`FRAME_BAR_GREEN_MAX_MS`]) are amber (at/under the 30 Hz
/// budget); anything above is red. See [`frame_bar_color`].
pub const FRAME_BAR_AMBER_MAX_MS: f32 = 33.4;

/// Profiler bar-graph height in points (egui units), fixed v1.
pub const PROFILER_GRAPH_HEIGHT: f32 = 120.0;

/// Minimum y-axis maximum (ms) of the Profiler bar graph: the
/// graph's y-max is `max(PROFILER_GRAPH_MIN_Y_MAX_MS, max sample)`,
/// so a quiet 60 Hz run still shows headroom above the 30 Hz line.
pub const PROFILER_GRAPH_MIN_Y_MAX_MS: f32 = 33.34;

/// Bounded ring of frame-time samples in milliseconds, oldest
/// first / newest last (see [`Self::samples`]). Pure data: the
/// windowed host feeds it the real elapsed dt between presented
/// frames via [`ProfilerState::record`]; no timing happens here.
///
/// Storage is a plain `Vec` with `drain(..excess)` eviction of the
/// oldest samples on overflow — O(capacity) per push, documented
/// v1 fine at the [`PROFILER_SAMPLE_CAP`] (240) cap (a `VecDeque`
/// ring is the obvious upgrade if the cap ever grows).
#[derive(Debug, Clone, PartialEq)]
pub struct FrameStats {
    /// Retained samples, oldest first / newest last; every entry
    /// is finite and `>= 0.0` (enforced by [`Self::push`]).
    samples: Vec<f32>,
    /// Maximum retained samples; always `>= 1` (enforced by
    /// [`Self::new`]'s documented clamp).
    capacity: usize,
}

impl Default for FrameStats {
    fn default() -> Self {
        Self::new(PROFILER_SAMPLE_CAP)
    }
}

impl FrameStats {
    /// Fresh, empty stats retaining at most `capacity` samples.
    /// A `capacity` of 0 is clamped to 1 (documented): a zero-cap
    /// ring could never retain the latest frame, which is the one
    /// sample the Profiler always shows.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self {
            samples: Vec::new(),
            capacity: capacity.max(1),
        }
    }

    /// Maximum retained samples (see [`Self::new`]).
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Free slots before the next push evicts an old sample
    /// (`capacity - count`, saturating).
    #[must_use]
    pub fn headroom(&self) -> usize {
        self.capacity.saturating_sub(self.samples.len())
    }

    /// Retained samples in milliseconds, oldest first / newest
    /// last (so the newest sample is the rightmost bar).
    #[must_use]
    pub fn samples(&self) -> &[f32] {
        &self.samples
    }

    /// Number of retained samples.
    #[must_use]
    pub fn count(&self) -> usize {
        self.samples.len()
    }

    /// Append one frame-time sample in milliseconds, evicting the
    /// oldest sample(s) past capacity (newest-last order kept).
    /// Non-finite (`NaN`/`±∞`) and negative values are ignored
    /// (documented no-op: a broken clock reading must not poison
    /// the averages); `0.0` is accepted (`-0.0` is normalized to
    /// `0.0`).
    pub fn push(&mut self, ms: f32) {
        if !ms.is_finite() || ms < 0.0 {
            return;
        }
        let ms = if ms == 0.0 { 0.0 } else { ms };
        self.samples.push(ms);
        let excess = self.samples.len().saturating_sub(self.capacity);
        if excess > 0 {
            self.samples.drain(..excess);
        }
    }

    /// Newest retained sample, or `None` when empty.
    #[must_use]
    pub fn latest(&self) -> Option<f32> {
        self.samples.last().copied()
    }

    /// Mean of the retained samples; `0.0` when empty.
    #[must_use]
    pub fn average(&self) -> f32 {
        let (sum, count) = self
            .samples
            .iter()
            .fold((0.0_f32, 0.0_f32), |(sum, count), &ms| {
                (sum + ms, count + 1.0)
            });
        if count == 0.0 { 0.0 } else { sum / count }
    }

    /// 95th percentile by the **nearest-rank** method (no
    /// interpolation, documented): sort a copy ascending, take
    /// rank `ceil(0.95 * n)` (1-based), i.e. index
    /// `ceil(0.95 * n) - 1`. So `n = 1` → the only sample,
    /// `n = 20` → the 19th smallest, `n = 100` → the 95th
    /// smallest. `0.0` when empty. The rank is computed in integer
    /// arithmetic (`(95 * n).div_ceil(100)`) so float rounding can
    /// never shift the pinned index.
    #[must_use]
    pub fn p95(&self) -> f32 {
        let n = self.samples.len();
        if n == 0 {
            return 0.0;
        }
        let mut sorted = self.samples.clone();
        sorted.sort_by(f32::total_cmp);
        // ceil(0.95 * n) in integer arithmetic; rank >= 1 for n >= 1.
        let rank = (95 * n).div_ceil(100);
        let index = rank.saturating_sub(1).min(n - 1);
        sorted[index]
    }

    /// Largest retained sample; `0.0` when empty.
    #[must_use]
    pub fn max(&self) -> f32 {
        self.samples.iter().copied().fold(0.0, f32::max)
    }
}

/// Profiler panel state: the bounded [`FrameStats`] ring plus the
/// last recorded frame dt. Pure UI-boundary state like the rest of
/// [`EditorState`]: the windowed host calls
/// [`Self::record`] once per presented frame (from its own
/// `Instant` delta, before the UI pass — see `main.rs`
/// `draw_frame`); the headless smoke path has no loop and never
/// records.
#[derive(Debug, Clone, PartialEq)]
pub struct ProfilerState {
    /// Retained frame-time samples (capacity
    /// [`PROFILER_SAMPLE_CAP`]), fed by [`Self::record`].
    pub stats: FrameStats,
    /// Last recorded frame dt in milliseconds (`0.0` until the
    /// first accepted [`Self::record`]).
    pub last_dt_ms: f32,
}

impl Default for ProfilerState {
    fn default() -> Self {
        Self::new()
    }
}

impl ProfilerState {
    /// Fresh state: empty 240-sample ring, no frame recorded yet.
    #[must_use]
    pub fn new() -> Self {
        Self {
            stats: FrameStats::new(PROFILER_SAMPLE_CAP),
            last_dt_ms: 0.0,
        }
    }

    /// Record one host frame dt (seconds, from the host's own
    /// `Instant` delta between presented frames — not egui's
    /// `predicted_dt`): converts to milliseconds, stores it as
    /// [`Self::last_dt_ms`], and pushes it into [`Self::stats`].
    /// Only finite, strictly positive values are recorded
    /// (documented no-op otherwise — including the host's first
    /// frame, whose dt is `0.0` by construction, and overflow to
    /// non-finite milliseconds).
    pub fn record(&mut self, dt_secs: f32) {
        if !dt_secs.is_finite() || dt_secs <= 0.0 {
            return;
        }
        let ms = dt_secs * 1000.0;
        if !ms.is_finite() {
            return;
        }
        self.last_dt_ms = ms;
        self.stats.push(ms);
    }
}

/// Bar color for one frame-time sample (milliseconds), by the
/// documented thresholds: green (`[80, 200, 120]`) at
/// `<= `[`FRAME_BAR_GREEN_MAX_MS`] (16.7 ms, the 60 Hz budget
/// within rounding), amber (`[240, 180, 80]`) at
/// `<= `[`FRAME_BAR_AMBER_MAX_MS`] (33.4 ms, the 30 Hz budget),
/// red (`[240, 90, 90]`) above. A `NaN` input falls through to
/// red (both `<=` comparisons are false); stored samples are
/// never `NaN` (see [`FrameStats::push`]), so this only matters
/// for direct callers. Pure and unit-tested at the boundaries.
#[must_use]
pub fn frame_bar_color(ms: f32) -> egui::Color32 {
    if ms <= FRAME_BAR_GREEN_MAX_MS {
        egui::Color32::from_rgb(80, 200, 120)
    } else if ms <= FRAME_BAR_AMBER_MAX_MS {
        egui::Color32::from_rgb(240, 180, 80)
    } else {
        egui::Color32::from_rgb(240, 90, 90)
    }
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
    /// Fresh state with production settings wiring: hub recents
    /// are loaded from [`settings::default_settings_path`] (see
    /// [`Self::new_with_settings_path`]). Platform default clear
    /// color, no frames yet, adapter info shown, default orbit
    /// angles, no load error.
    #[must_use]
    pub fn new() -> Self {
        Self::new_with_settings_path(settings::default_settings_path())
    }

    /// Fresh state backed by the settings file at `settings_path`:
    /// hub recents ([`Self::recent_projects`]) seed from
    /// [`EditorSettings::load`] (missing/corrupt file → empty,
    /// never fails) and later [`record_recent`] calls persist
    /// back to the same path. Tests pass an explicit temp path
    /// here so they never touch the developer's real config.
    #[must_use]
    pub fn new_with_settings_path(settings_path: PathBuf) -> Self {
        let loaded_settings = EditorSettings::load(&settings_path);
        Self {
            clear_color: DEFAULT_CLEAR_COLOR,
            frame_count: 0,
            show_adapter_info: true,
            yaw: DEFAULT_YAW,
            pitch: DEFAULT_PITCH,
            camera_target: None,
            load_error: None,
            material_texture_error: None,
            last_saved_path: None,
            save_error: None,
            prefab_status: None,
            terrain_spec: None,
            selected_node: None,
            asset_dir_text: String::new(),
            asset_entries: Vec::new(),
            model_generation: 0,
            import_generation: 0,
            worker_import: None,
            worker_process: None,
            worker_import_timeout: WORKER_IMPORT_TIMEOUT,
            dock_state: initial_dock_state(),
            playback: PlaybackState::default(),
            input: InputState::new(default_editor_map()),
            pie_active: false,
            pie_wants_start: false,
            pie_wants_stop: false,
            pie_error: None,
            pie_vehicle_wants_spawn: false,
            pie_vehicle_wants_remove: false,
            pie_vehicle_live: false,
            pie_vehicle_controls: dabi_physics::VehicleControls::default(),
            journal: CommandJournal::new(DEFAULT_JOURNAL_LIMIT),
            reflect_registry: editor_reflect_registry(),
            translation_edit_session: None,
            color_edit_session: None,
            rotation_edit_session: None,
            scale_edit_session: None,
            override_edit_session: None,
            viewport_drag: None,
            script_log_lines: Vec::new(),
            script_status: None,
            selected_script: None,
            script_run_request: None,
            script_attachments: Vec::new(),
            script_attach_text: String::new(),
            script_attach_error: None,
            ai: AiPanelState::new(),
            profiler: ProfilerState::new(),
            recent_projects: loaded_settings.recent_projects,
            current_project_dir: None,
            hub_project_dir_text: String::new(),
            settings_path,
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

    /// Undo the newest journal transaction against `doc` (the
    /// Inspector Undo button and `Ctrl`/`Cmd`+`Z` call exactly
    /// this). Returns `true` iff a receipt was produced (a
    /// transaction was undone — including a tolerant no-op
    /// translation whose node vanished; see the crate docs).
    /// Any in-progress translation-drag session (Inspector sliders
    /// or viewport Alt+drag) is discarded first, so a drag already
    /// in flight cannot record a stale entry over the undo. When
    /// the transaction replaced the whole scene (its receipt names
    /// `editor.replace_scene`), [`Self::model_generation`] bumps
    /// (wrapping) so the host re-renders the viewport, the
    /// selection and save bookkeeping clear (they described the
    /// other scene), a running PIE session requests its stop (it
    /// was built from the replaced scene; the host drops it via
    /// [`handle_pie_requests`]), and the frozen viewport fit
    /// centre clears ([`Self::camera_target`] described the
    /// swapped-away scene, so auto-fit resumes on the restored
    /// scene). A translation undo deliberately does **not** bump
    /// the generation or clear the frozen target: the host's
    /// world-matrix snapshot comparison already detects the
    /// translation change, and keeping the target lets the mesh
    /// visibly move back. On journal error (broken journal — the
    /// only reachable failure for the tolerant editor commands
    /// barring a bug) the error is recorded in
    /// [`Self::load_error`] and `false` is returned.
    pub fn apply_undo(&mut self, doc: &mut SceneDocument) -> bool {
        self.translation_edit_session = None;
        self.color_edit_session = None;
        self.rotation_edit_session = None;
        self.scale_edit_session = None;
        self.override_edit_session = None;
        self.viewport_drag = None;
        match self.journal.undo(doc) {
            Ok(Some(receipt)) => {
                self.after_journal_apply(&receipt);
                true
            }
            Ok(None) => false,
            Err(error) => {
                self.load_error = Some(format!("undo failed: {error}"));
                false
            }
        }
    }

    /// Redo the newest undone journal transaction (the Inspector
    /// Redo button and `Ctrl`/`Cmd`+`Shift`+`Z` / `Ctrl`/`Cmd`+`Y`
    /// call exactly this). Same session-discard, scene-replaced
    /// bookkeeping, and error reporting (into
    /// [`Self::load_error`]) as [`Self::apply_undo`].
    pub fn apply_redo(&mut self, doc: &mut SceneDocument) -> bool {
        self.translation_edit_session = None;
        self.color_edit_session = None;
        self.rotation_edit_session = None;
        self.scale_edit_session = None;
        self.override_edit_session = None;
        self.viewport_drag = None;
        match self.journal.redo(doc) {
            Ok(Some(receipt)) => {
                self.after_journal_apply(&receipt);
                true
            }
            Ok(None) => false,
            Err(error) => {
                self.load_error = Some(format!("redo failed: {error}"));
                false
            }
        }
    }

    /// Post-apply bookkeeping for a whole-scene journal apply
    /// (mirrors the successful-[`try_replace_model`] clears, plus the
    /// generation bump): translation applies and empty results
    /// leave generation/selection/bookkeeping untouched.
    fn after_journal_apply(&mut self, receipt: &TransactionReceipt) {
        if receipt
            .command_names
            .iter()
            .any(|name| name == REPLACE_SCENE_COMMAND_NAME)
        {
            self.model_generation = self.model_generation.wrapping_add(1);
            self.selected_node = None;
            self.load_error = None;
            self.material_texture_error = None;
            self.save_error = None;
            self.last_saved_path = None;
            self.prefab_status = None;
            // PIE was built from the scene being swapped away:
            // request its stop (the host drops the world after this
            // UI pass, discarding it).
            self.pie_wants_stop = self.pie_active;
            self.pie_wants_start = false;
            self.pie_active = false;
            self.pie_error = None;
            // All drag sessions described the swapped-away scene.
            self.translation_edit_session = None;
            self.color_edit_session = None;
            self.rotation_edit_session = None;
            self.scale_edit_session = None;
            self.override_edit_session = None;
            self.viewport_drag = None;
            // The frozen fit centre described the swapped-away
            // scene too: clear it so auto-fit resumes on the
            // restored scene (mirrors `try_replace_model`).
            // Translation applies never reach this branch, so they
            // keep the target and the mesh visibly moves back.
            self.camera_target = None;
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

/// Divisor for the v1 approximate viewport grab scale (see
/// [`viewport_world_per_pixel`]): the mesh node's world-bounds
/// largest extent is assumed to span roughly 300 displayed pixels,
/// so one drag point moves the mesh by `extent / 300` world units.
/// Documented approximation (v1 grab fidelity): the displayed image
/// is a fixed 480x360 egui size while the fit scale depends on the
/// orbit, so the mesh does not track the pointer pixel-perfectly.
pub const VIEWPORT_WORLD_PER_PIXEL_DIVISOR: f32 = 300.0;

/// Fallback world-per-pixel scale when the viewport mesh's world
/// bounds have no positive finite extent (empty mesh, zero-size
/// bounds): a documented `0.01` world units per drag point.
pub const VIEWPORT_WORLD_PER_PIXEL_FALLBACK: f32 = 0.01;

/// Camera-plane translation delta for a viewport drag of `dx`/`dy`
/// egui points at orbit angles `yaw`/`pitch` (YXZ, the same
/// rotation `orbit_mvp_bounds` fits with).
///
/// With `q = Quat::from_euler(EulerRot::YXZ, yaw, pitch, 0)`, the
/// camera-right vector is `q * (1, 0, 0)` and the camera-up vector
/// is `q * (0, 1, 0)`; the world delta is
/// `(right * dx - up * dy) * world_per_pixel` component-wise.
/// Sign convention (screen space, egui `dy` grows **downward**):
/// dragging right (`dx > 0`) moves the mesh to the viewer's right;
/// dragging down (`dy > 0`) moves the mesh **down** in view, i.e.
/// `-up * dy` — the mesh follows the pointer in the camera plane.
/// Pure: unit-tested at identity and 90° yaw.
#[must_use]
pub fn drag_translation_delta(
    yaw: f32,
    pitch: f32,
    dx: f32,
    dy: f32,
    world_per_pixel: f32,
) -> [f32; 3] {
    let q = Quat::from_euler(EulerRot::YXZ, yaw, pitch, 0.0);
    let right = q * Vec3::X;
    let up = q * Vec3::Y;
    ((right * dx - up * dy) * world_per_pixel).to_array()
}

/// Approximate world-units-per-drag-point scale for viewport
/// Alt+drag (see [`drag_translation_delta`]): the largest extent
/// of the viewport mesh's **world** bounds — [`world_bounds`] of
/// `loaded`'s viewport mesh under the mesh node's static world
/// matrix ([`node_world_matrix`], identity when no node references
/// the mesh, mirroring [`viewport_mvp`]) — divided by
/// [`VIEWPORT_WORLD_PER_PIXEL_DIVISOR`] (300).
///
/// Documented v1 approximation ("grab fidelity approximate"): the
/// extent is assumed to span ~300 displayed pixels regardless of
/// the actual 480x360 image size, orbit foreshortening, or window
/// scaling, so the mesh tracks the pointer only approximately.
/// A zero, negative, or non-finite extent (empty or degenerate
/// mesh, missing mesh) yields [`VIEWPORT_WORLD_PER_PIXEL_FALLBACK`]
/// (`0.01`). `scene` must be `loaded.scene` (the same two-borrow
/// pattern as [`viewport_mvp`]); only its mesh/node data is read.
#[must_use]
pub fn viewport_world_per_pixel(loaded: &LoadedScene, scene: &CanonicalScene) -> f32 {
    let Some(mesh) = loaded.scene.meshes.get(loaded.mesh_index) else {
        return VIEWPORT_WORLD_PER_PIXEL_FALLBACK;
    };
    let world = find_mesh_node(scene, loaded.mesh_index)
        .map_or(Mat4::IDENTITY, |node| node_world_matrix(scene, node));
    let (min, max) = world_bounds(mesh, world);
    let extent = Vec3::from(max) - Vec3::from(min);
    let max_extent = extent.x.max(extent.y).max(extent.z);
    if !max_extent.is_finite() || max_extent <= 0.0 {
        return VIEWPORT_WORLD_PER_PIXEL_FALLBACK;
    }
    max_extent / VIEWPORT_WORLD_PER_PIXEL_DIVISOR
}

/// The viewport mesh's current **static** world-bounds centre: the
/// midpoint of [`world_bounds`] of `loaded`'s viewport mesh under
/// the mesh node's static world matrix ([`node_world_matrix`],
/// identity when no node references the mesh — the same static
/// locals source [`viewport_mvp`] fits from, deliberately *not*
/// the posed locals: Alt+drag and the Inspector sliders edit the
/// static scene data, so the frozen centre must be the static
/// pre-edit centre those edits are measured against).
///
/// This is the value frozen into [`EditorState::camera_target`]
/// when a translation edit session starts (see
/// [`apply_viewport_drag`] / [`update_translation_edit_session`]).
/// `None` when the loaded slot has no viewport mesh (defensive;
/// loaders guarantee one, hand-built scenes may not) — callers
/// then leave the target untouched. `scene` must be
/// `loaded.scene`'s contents (same two-borrow pattern as
/// [`viewport_world_per_pixel`]).
fn static_mesh_fit_centre(scene: &CanonicalScene, loaded: &LoadedScene) -> Option<[f32; 3]> {
    // Multi-mesh: the frozen centre is now the static UNION centre
    // over every drawn mesh (single-mesh scenes reduce to the old
    // primary-mesh centre exactly), matching the union fit in
    // `viewport_mesh_worlds` whose centre this freezes.
    let (min, max) = static_union_bounds(scene, loaded)?;
    Some(effective_fit_centre(min, max, None))
}

/// The three world axes, indexed `0 = +X`, `1 = +Y`, `2 = +Z`
/// (the gizmo draws world axes only in v1; local-axis handles
/// would need the node's rotation and are deferred).
pub const GIZMO_AXIS_WORLD: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// What one in-progress viewport drag session does. The kind is
/// latched at session creation — by the modifiers on the first
/// gizmo-drag frame (Ctrl held ⇒ [`SessionKind::Scale`], else
/// Shift held ⇒ [`SessionKind::Rotate`], otherwise
/// [`SessionKind::Translate`]; see [`GizmoMode::for_modifiers`]):
/// releasing Shift/Ctrl mid-rotate/scale keeps rotating/scaling,
/// and pressing them mid-translate keeps translating, until the
/// drag finishes or the session is discarded (see
/// [`EditorState::viewport_drag`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SessionKind {
    /// Translate the mesh node (Alt+drag, or a gizmo-axis drag
    /// without Shift). `from_gizmo` is set at creation by the
    /// gizmo path via `apply_translation_delta_core`'s
    /// `from_gizmo` parameter (Alt+drag sessions carry `false`);
    /// while a gizmo translation session is active it takes
    /// precedence over Alt+drag and orbit (see
    /// [`viewport_drag_mode`]) and suppresses the
    /// finish-on-release check until the axis drag itself ends.
    Translate {
        /// Whether a gizmo-axis drag started this session.
        from_gizmo: bool,
    },
    /// Rotate the mesh node about one **world** axis (Shift+drag
    /// on a gizmo axis; see [`rotation_delta_for_pointer`] for
    /// the sign convention). The node's rotation is recomputed
    /// from `before_quat` and the accumulated angle every frame
    /// (`quat(axis, acc_angle) * before_quat`, normalized) — no
    /// per-frame composition drift.
    Rotate {
        /// Index into [`GIZMO_AXIS_WORLD`] (`0 = +X`, `1 = +Y`,
        /// `2 = +Z`).
        axis: usize,
        /// The node's normalized quaternion at session start
        /// (the journal entry's `before` when the session
        /// finishes with a net change).
        before_quat: [f32; 4],
        /// egui-coords pointer angle (`atan2(dy, dx)` around the
        /// node origin on screen) at the last applied frame.
        /// Stored because [`rotation_delta_for_pointer`] works
        /// on pointer positions: the apply core reconstructs
        /// the previous pointer position from this angle at the
        /// current pointer radius. Updated every applied frame
        /// whose pointer is off the origin, including frames the
        /// delta itself is skipped (radius below
        /// [`ROTATION_POINTER_MIN_RADIUS`]), so leaving the
        /// singularity does not produce a jump.
        last_pointer_angle: f32,
        /// Accumulated signed rotation (radians, right-hand
        /// about the world axis) since session start.
        acc_angle: f32,
    },
    /// Scale the mesh node (Ctrl+drag on a gizmo axis, or on the
    /// centre handle for a uniform scale; see
    /// [`gizmo_scale_after_drag`]). The node's scale is recomputed
    /// from `before_scale` and the accumulated pointer delta along
    /// the axis every frame (`before * exp(acc * sensitivity)`,
    /// clamped per edited component to
    /// [`SCALE_EDIT_MIN`]..=[`SCALE_EDIT_MAX`]) — no per-frame
    /// compounding drift.
    Scale {
        /// Index into [`GIZMO_AXIS_WORLD`] (`0 = +X`, `1 = +Y`,
        /// `2 = +Z`) of the dragged axis, or `None` for a uniform
        /// scale (the centre handle, which scales every component
        /// by the same factor).
        axis: Option<usize>,
        /// The node's `scale` at session start (the journal
        /// entry's `before` when the session finishes with a net
        /// change).
        before_scale: [f32; 3],
        /// Accumulated pointer delta along the dragged axis since
        /// session start, in egui points (signed: along the axis's
        /// screen direction for an axis drag, radially outward
        /// for the centre handle).
        acc_delta_px: f32,
    },
}

/// Normalize a quaternion stored `[x, y, z, w]`: any non-finite
/// component, or a zero quaternion, yields the identity
/// `[0, 0, 0, 1]` (mirroring [`quat_to_euler_degrees`]'s
/// defensive rule). Other inputs are rescaled by their largest
/// component first so huge-but-finite components cannot overflow.
fn normalized_quat(q: [f32; 4]) -> [f32; 4] {
    if !q.iter().all(|component| component.is_finite()) {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let max_abs = q.iter().fold(0.0_f32, |acc, c| acc.max(c.abs()));
    if max_abs == 0.0 {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let scaled = Quat::from_xyzw(
        q[0] / max_abs,
        q[1] / max_abs,
        q[2] / max_abs,
        q[3] / max_abs,
    )
    .normalize();
    [scaled.x, scaled.y, scaled.z, scaled.w]
}

/// One in-progress viewport Alt+drag / gizmo-axis session: the
/// mesh node being dragged, its translation when the drag
/// started, and — by [`SessionKind`] — the accumulated
/// translation delta (translate sessions) or rotation state
/// (rotate sessions). Stored in [`EditorState::viewport_drag`]
/// between frames; see [`apply_viewport_drag`] for the lifecycle
/// (one journal transaction per finished drag, executed by
/// [`finish_viewport_drag`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewportDragSession {
    /// Index into the loaded scene's `nodes` being dragged (the
    /// first node referencing the viewport mesh, see
    /// [`find_mesh_node`]).
    pub node: usize,
    /// The node's translation at session start (the journal
    /// entry's `before` when a **translate** session finishes
    /// with a net change; rotate sessions capture it too so the
    /// discard/fresh-start rules stay uniform, but never write
    /// it — rotation leaves translation bit-identical).
    pub before: [f32; 3],
    /// Accumulated world-space translation delta since session
    /// start (world units per component; translate sessions
    /// only — rotate sessions keep it at the value captured at
    /// creation, normally `[0.0; 3]`). Alt+drag adds one
    /// [`drag_translation_delta`] per frame; a gizmo-axis
    /// translate drag adds deltas along a single world axis
    /// only. `node.translation` is always
    /// `before + acc_delta` while a translate session lives.
    pub acc_delta: [f32; 3],
    /// Whether this session translates or rotates (latched at
    /// creation; see [`SessionKind`]).
    pub kind: SessionKind,
}

/// Shared session-apply core for viewport Alt+drag and gizmo-axis
/// drags: accumulate one **world-space** `delta_world` into the
/// session in `state` (creating it from the mesh node's current
/// translation on first call) and write
/// `before + session.acc_delta` into
/// `scene.nodes[node].translation`.
///
/// Callers pre-resolve `mesh_node`/`pre_drag_fit_centre` immutably
/// (the public wrapper resolves them from `loaded`+`scene`; the
/// Viewport tab resolves them in an immutable phase because it
/// cannot borrow `loaded.scene` mutably while also borrowing
/// `loaded` immutably — see [`apply_viewport_drag`]'s borrow note;
/// the task shorthand `(state, scene, loaded, delta)` is therefore
/// realised with these resolved inputs instead of `loaded`).
/// `pre_drag_fit_centre` is the mesh node's static world-bounds
/// centre *before* this frame's write (see
/// [`static_mesh_fit_centre`]). The Alt+drag path
/// ([`apply_viewport_drag_scaled`]) converts its pixel delta via
/// [`drag_translation_delta`] and calls this core with
/// `from_gizmo = false`; the gizmo path passes an axis-locked
/// world delta with `from_gizmo = true` (consulted only when a
/// session is first created — an existing translate session
/// keeps its [`SessionKind::Translate`] flag). An existing
/// **rotate** session for the same node locks the mode: this
/// core then returns `false` leaving the session untouched
/// (the Viewport tab never calls it in that state; the lock is
/// defence for direct callers).
///
/// Freeze rule: creating a session freezes
/// [`EditorState::camera_target`] to `pre_drag_fit_centre` — but
/// only when the target is still `None` (auto-fit). A target
/// frozen by an earlier drag/slider session is preserved, so
/// cumulative edits stay visible instead of re-centring at the
/// next drag's first frame; it clears only via the `reset_view` /
/// model-replace / scene-replaced-undo / PIE-stop rules (see the
/// field docs). Mid-session calls never re-freeze.
///
/// Returns `false` (no-op, session cleared) when `pie_active` is
/// set, when there is no mesh node, or when the session's node is
/// out of range for `scene`. A session whose node no longer
/// matches `mesh_node` (scene swapped mid-drag) is discarded and
/// a fresh one starts from the current mesh node.
#[allow(clippy::too_many_arguments)]
fn apply_translation_delta_core(
    state: &mut EditorState,
    scene: &mut CanonicalScene,
    mesh_node: Option<usize>,
    pre_drag_fit_centre: Option<[f32; 3]>,
    pie_active: bool,
    delta_world: [f32; 3],
    from_gizmo: bool,
) -> bool {
    if pie_active {
        return false;
    }
    let mut session = match state.viewport_drag {
        Some(active) if mesh_node == Some(active.node) => match active.kind {
            SessionKind::Translate { .. } => active,
            // Mode latched at creation: a rotate/scale session
            // owns this drag until it finishes/discards (see
            // above).
            SessionKind::Rotate { .. } | SessionKind::Scale { .. } => return false,
        },
        _ => {
            let Some(node) = mesh_node else {
                state.viewport_drag = None;
                return false;
            };
            let Some(current) = scene.nodes.get(node) else {
                state.viewport_drag = None;
                return false;
            };
            // Freeze the fit centre at the pre-edit static bounds
            // centre (only on the auto-fit -> frozen transition;
            // see the freeze rule above), before this call writes
            // the new translation below.
            if state.camera_target.is_none()
                && let Some(centre) = pre_drag_fit_centre
            {
                state.camera_target = Some(centre);
            }
            ViewportDragSession {
                node,
                before: current.translation,
                acc_delta: [0.0, 0.0, 0.0],
                kind: SessionKind::Translate { from_gizmo },
            }
        }
    };
    session.acc_delta = [
        session.acc_delta[0] + delta_world[0],
        session.acc_delta[1] + delta_world[1],
        session.acc_delta[2] + delta_world[2],
    ];
    let Some(node_data) = scene.nodes.get_mut(session.node) else {
        state.viewport_drag = None;
        return false;
    };
    node_data.translation = [
        session.before[0] + session.acc_delta[0],
        session.before[1] + session.acc_delta[1],
        session.before[2] + session.acc_delta[2],
    ];
    state.viewport_drag = Some(session);
    true
}

/// Alt+drag adapter over [`apply_translation_delta_core`]:
/// converts this frame's pixel delta (`dx`/`dy` egui points) to a
/// camera-plane world delta via [`drag_translation_delta`] at the
/// current orbit and pre-resolved `world_per_pixel` grab scale,
/// then delegates (accumulation happens inside the core, in world
/// space). Behaviour-preserving versus the pre-refactor core,
/// which recomputed the delta from the accumulated pixel totals
/// each frame: identical while yaw/pitch stay fixed during an
/// Alt+drag (orbit is suppressed then), and the incremental form
/// is the correct one if they ever move mid-session.
#[allow(clippy::too_many_arguments)]
fn apply_viewport_drag_scaled(
    state: &mut EditorState,
    scene: &mut CanonicalScene,
    mesh_node: Option<usize>,
    world_per_pixel: f32,
    pre_drag_fit_centre: Option<[f32; 3]>,
    pie_active: bool,
    dx: f32,
    dy: f32,
) -> bool {
    let delta_world = drag_translation_delta(state.yaw, state.pitch, dx, dy, world_per_pixel);
    apply_translation_delta_core(
        state,
        scene,
        mesh_node,
        pre_drag_fit_centre,
        pie_active,
        delta_world,
        false,
    )
}

/// Signed one-frame rotation delta for a gizmo rotate apply:
/// [`rotation_delta_for_pointer`] for in-plane-dominant axes
/// (whose flip already equals [`axis_facing_sign`]), and the
/// same pure fn with a zero axis direction (its documented
/// `+1` fallback) times [`axis_facing_sign`] for
/// view-dominant axes, whose projected segment direction is a
/// perspective artefact. Either way the result equals the y-up
/// pointer sweep times `axis_facing_sign(axis_world, yaw,
/// pitch)`. Pure; exercised through the core tests.
#[allow(clippy::too_many_arguments)]
fn rotate_signed_delta(
    axis_world: [f32; 3],
    origin_screen: egui::Pos2,
    prev_pointer: egui::Pos2,
    curr_pointer: egui::Pos2,
    axis_screen_dir: egui::Vec2,
    yaw: f32,
    pitch: f32,
) -> f32 {
    let orbit_q = Quat::from_euler(EulerRot::YXZ, yaw, pitch, 0.0);
    let axis_cam = orbit_q * Vec3::from(axis_world);
    let view_dominant =
        axis_cam.z.abs() >= axis_cam.x.abs() && axis_cam.z.abs() >= axis_cam.y.abs();
    let base_delta = rotation_delta_for_pointer(
        origin_screen,
        prev_pointer,
        curr_pointer,
        if view_dominant {
            egui::Vec2::ZERO
        } else {
            axis_screen_dir
        },
    );
    if view_dominant {
        base_delta * axis_facing_sign(axis_world, yaw, pitch)
    } else {
        base_delta
    }
}

/// Shared session-apply core for gizmo Shift+drag rotation
/// (mirror of [`apply_translation_delta_core`]): accumulate this
/// frame's signed pointer-angle delta — from
/// [`rotation_delta_for_pointer`], sign-corrected for
/// view-dominant axes (below) — into the session's `acc_angle`
/// (creating a [`SessionKind::Rotate`] session from the mesh
/// node's current quaternion on first call) and write
/// `normalize(quat(axis_world, acc_angle) * before_quat)` into
/// `scene.nodes[node].rotation_xyzw`. Translation is never
/// written. The rotation is recomputed from the session-start
/// quaternion every frame, so there is no composition drift.
///
/// Signed-delta rule: `rotation_delta_for_pointer` already
/// carries the in-plane flip for the axis's screen direction,
/// which **is** [`axis_facing_sign`] whenever the axis's
/// dominant camera-space component lies in the screen plane.
/// When the dominant component is the toward-viewer axis the
/// projected segment is degenerate (its screen direction is a
/// perspective artefact of the node's offset from the fit
/// centre), so this core instead passes a zero axis direction
/// (the pure fn's documented `+1` fallback) and multiplies by
/// [`axis_facing_sign`] — the dominant-component (here:
/// toward/away) sign. Either way the applied delta equals
/// `delta_yup * axis_facing_sign(axis_world, yaw, pitch)`.
///
/// `last_pointer_angle` handling: a fresh session captures the
/// current pointer's angle, so its first frame contributes a
/// zero delta (no jump on press). Later frames reconstruct the
/// previous pointer position from the stored angle at the
/// current pointer radius, call the pure fn, accumulate, and
/// store the current angle — including frames inside
/// [`ROTATION_POINTER_MIN_RADIUS`], whose delta is skipped by
/// the pure fn (see its docs) but whose angle is still recorded
/// so leaving the singularity does not jump.
///
/// Freeze/mismatch/PIE rules mirror the translation core:
/// creating a session freezes [`EditorState::camera_target`]
/// (geometry moves when rotating) when still `None`; a session
/// whose node no longer matches `mesh_node` is discarded and a
/// fresh one starts; an existing **translate** session for the
/// same node, or a rotate session for a different axis, locks
/// the mode and this core returns `false` leaving it untouched;
/// `pie_active`, a missing mesh node, an out-of-range axis, or
/// an out-of-range session node return `false` (the last clears
/// the session; PIE/no-node mirror the translation core).
#[allow(clippy::too_many_arguments)]
fn apply_rotation_delta_core(
    state: &mut EditorState,
    scene: &mut CanonicalScene,
    mesh_node: Option<usize>,
    pre_drag_fit_centre: Option<[f32; 3]>,
    pie_active: bool,
    axis: usize,
    origin_screen: egui::Pos2,
    curr_pointer: egui::Pos2,
    axis_screen_dir: egui::Vec2,
    yaw: f32,
    pitch: f32,
) -> bool {
    if pie_active {
        return false;
    }
    let Some(axis_world) = GIZMO_AXIS_WORLD.get(axis).copied() else {
        return false;
    };
    let curr_vec = curr_pointer - origin_screen;
    let curr_radius = curr_vec.length();
    let curr_angle = if curr_radius > 0.0 && curr_vec.x.is_finite() && curr_vec.y.is_finite() {
        curr_vec.y.atan2(curr_vec.x)
    } else {
        0.0
    };
    // (axis, before_quat, last_pointer_angle, acc_angle, before,
    // acc_delta) of the session being advanced.
    let (before_quat, mut last_pointer_angle, mut acc_angle, before, acc_delta, node) =
        match state.viewport_drag {
            Some(active) if mesh_node == Some(active.node) => match active.kind {
                SessionKind::Rotate {
                    axis: active_axis,
                    before_quat,
                    last_pointer_angle,
                    acc_angle,
                } if active_axis == axis => (
                    before_quat,
                    last_pointer_angle,
                    acc_angle,
                    active.before,
                    active.acc_delta,
                    active.node,
                ),
                // Mode/axis latched at creation (see above).
                _ => return false,
            },
            _ => {
                let Some(node) = mesh_node else {
                    state.viewport_drag = None;
                    return false;
                };
                let Some(current) = scene.nodes.get(node) else {
                    state.viewport_drag = None;
                    return false;
                };
                if state.camera_target.is_none()
                    && let Some(centre) = pre_drag_fit_centre
                {
                    state.camera_target = Some(centre);
                }
                (
                    normalized_quat(current.rotation_xyzw),
                    curr_angle,
                    0.0,
                    current.translation,
                    [0.0, 0.0, 0.0],
                    node,
                )
            }
        };
    // Previous pointer position reconstructed from the stored
    // angle at the current radius (see above); a fresh session
    // stored the current angle, so this frame's delta is zero.
    let prev_pointer = egui::pos2(
        origin_screen.x + last_pointer_angle.cos() * curr_radius,
        origin_screen.y + last_pointer_angle.sin() * curr_radius,
    );
    let signed_delta = rotate_signed_delta(
        axis_world,
        origin_screen,
        prev_pointer,
        curr_pointer,
        axis_screen_dir,
        yaw,
        pitch,
    );
    acc_angle += signed_delta;
    if curr_radius > 0.0 && curr_vec.x.is_finite() && curr_vec.y.is_finite() {
        last_pointer_angle = curr_angle;
    }
    let before_q = Quat::from_xyzw(
        before_quat[0],
        before_quat[1],
        before_quat[2],
        before_quat[3],
    );
    let rotated = Quat::from_axis_angle(Vec3::from(axis_world), acc_angle) * before_q;
    let Some(node_data) = scene.nodes.get_mut(node) else {
        state.viewport_drag = None;
        return false;
    };
    node_data.rotation_xyzw = normalized_quat([rotated.x, rotated.y, rotated.z, rotated.w]);
    state.viewport_drag = Some(ViewportDragSession {
        node,
        before,
        acc_delta,
        kind: SessionKind::Rotate {
            axis,
            before_quat,
            last_pointer_angle,
            acc_angle,
        },
    });
    true
}

/// Sensitivity of a gizmo scale drag: one egui point of pointer
/// delta along the dragged axis changes the scale factor by
/// `exp(±GIZMO_SCALE_DRAG_SENSITIVITY)` (≈1% per point), so
/// dragging grows/shrinks multiplicatively from the pre-drag
/// scale (see [`gizmo_scale_after_drag`]).
pub const GIZMO_SCALE_DRAG_SENSITIVITY: f32 = 0.01;

/// Multiplicative scale factor for an accumulated gizmo drag
/// delta of `acc_delta_px` egui points along the dragged axis:
/// `exp(acc_delta_px * `[`GIZMO_SCALE_DRAG_SENSITIVITY`]`)`.
/// Positive (outward/along-axis) deltas grow the node, negative
/// deltas shrink it, and a zero delta yields exactly `1.0`. A
/// non-finite delta yields `1.0` (no change) rather than a NaN
/// scale. Pure; unit-tested via [`gizmo_scale_after_drag`].
#[must_use]
pub fn gizmo_scale_factor(acc_delta_px: f32) -> f32 {
    if !acc_delta_px.is_finite() {
        return 1.0;
    }
    (acc_delta_px * GIZMO_SCALE_DRAG_SENSITIVITY).exp()
}

/// Clamp one edited scale component to the Inspector's edit range
/// ([`SCALE_EDIT_MIN`]..=[`SCALE_EDIT_MAX`]): a NaN component
/// (only reachable from an already-degenerate imported scene)
/// edits to the range minimum instead of propagating, and
/// ±∞ clamps to the corresponding bound via `f32::clamp`.
fn clamped_scale_component(component: f32) -> f32 {
    if component.is_nan() {
        SCALE_EDIT_MIN
    } else {
        component.clamp(SCALE_EDIT_MIN, SCALE_EDIT_MAX)
    }
}

/// The mesh node's scale after a gizmo scale drag: `before`
/// scaled by [`gizmo_scale_factor`]`(acc_delta_px)` on the dragged
/// component (`axis = Some(i)`, index into [`GIZMO_AXIS_WORLD`])
/// or on every component (`axis = None`, the centre-handle
/// uniform drag), each edited component clamped to
/// [`SCALE_EDIT_MIN`]..=[`SCALE_EDIT_MAX`] — the same range the
/// Inspector scale sliders edit to, so a gizmo drag can never
/// produce a degenerate (zero/negative) or runaway scale, and a
/// negative imported component is pulled into range only when
/// that component is the one being edited (un-dragged components
/// are returned bit-identical, mirroring the Inspector's
/// preserve-until-edited rule).
///
/// A zero (or non-finite) accumulated delta returns `before`
/// bit-identical — including for an out-of-range imported
/// `before`, which a net-zero drag must not silently "fix" — and
/// an out-of-range `axis` likewise returns `before` unchanged.
/// Pure; mirrors [`drag_translation_delta`] /
/// [`rotation_delta_for_pointer`] as the gizmo math entry point.
#[must_use]
pub fn gizmo_scale_after_drag(
    before: [f32; 3],
    axis: Option<usize>,
    acc_delta_px: f32,
) -> [f32; 3] {
    if !acc_delta_px.is_finite() || acc_delta_px == 0.0 {
        return before;
    }
    let factor = gizmo_scale_factor(acc_delta_px);
    match axis {
        None => before.map(|component| clamped_scale_component(component * factor)),
        Some(axis) if axis < 3 => {
            let mut after = before;
            after[axis] = clamped_scale_component(before[axis] * factor);
            after
        }
        Some(_) => before,
    }
}

/// Shared session-apply core for gizmo Ctrl+drag scaling (mirror
/// of [`apply_rotation_delta_core`]): accumulate this frame's
/// pointer delta along the dragged axis (`delta_px`, already
/// projected onto the axis's screen direction by the caller, or
/// radially outward for the centre handle) into the session's
/// `acc_delta_px` (creating a [`SessionKind::Scale`] session from
/// the mesh node's current scale on first call) and write
/// [`gizmo_scale_after_drag`]`(before_scale, axis, acc)` into
/// `scene.nodes[node].scale`. Translation and rotation are never
/// written. The scale is recomputed from the session-start scale
/// every frame, so there is no compounding drift.
///
/// Freeze/mismatch/PIE rules mirror the rotation core: creating
/// a session freezes [`EditorState::camera_target`] (geometry
/// moves when scaling) when still `None`; a session whose node
/// no longer matches `mesh_node` is discarded and a fresh one
/// starts; an existing **translate**/**rotate** session for the
/// same node, or a scale session for a different axis (including
/// axis-vs-centre), locks the mode and this core returns `false`
/// leaving it untouched; `pie_active`, a missing mesh node, an
/// axis out of range (`>= 3`), or an out-of-range session node
/// return `false` (the last clears the session). A non-finite
/// `delta_px` contributes nothing this frame (the session still
/// advances and the write is a net-zero recompute).
#[allow(clippy::too_many_arguments)]
fn apply_scale_delta_core(
    state: &mut EditorState,
    scene: &mut CanonicalScene,
    mesh_node: Option<usize>,
    pre_drag_fit_centre: Option<[f32; 3]>,
    pie_active: bool,
    axis: Option<usize>,
    delta_px: f32,
) -> bool {
    if pie_active {
        return false;
    }
    if axis.is_some_and(|axis| axis >= 3) {
        return false;
    }
    // (axis, before_scale, acc_delta_px, before, acc_delta, node)
    // of the session being advanced.
    let (before_scale, mut acc_delta_px, before, acc_delta, node) = match state.viewport_drag {
        Some(active) if mesh_node == Some(active.node) => match active.kind {
            SessionKind::Scale {
                axis: active_axis,
                before_scale,
                acc_delta_px,
            } if active_axis == axis => (
                before_scale,
                acc_delta_px,
                active.before,
                active.acc_delta,
                active.node,
            ),
            // Mode/axis latched at creation (see above).
            _ => return false,
        },
        _ => {
            let Some(node) = mesh_node else {
                state.viewport_drag = None;
                return false;
            };
            let Some(current) = scene.nodes.get(node) else {
                state.viewport_drag = None;
                return false;
            };
            if state.camera_target.is_none()
                && let Some(centre) = pre_drag_fit_centre
            {
                state.camera_target = Some(centre);
            }
            (
                current.scale,
                0.0,
                current.translation,
                [0.0, 0.0, 0.0],
                node,
            )
        }
    };
    if delta_px.is_finite() {
        acc_delta_px += delta_px;
    }
    let Some(node_data) = scene.nodes.get_mut(node) else {
        state.viewport_drag = None;
        return false;
    };
    node_data.scale = gizmo_scale_after_drag(before_scale, axis, acc_delta_px);
    state.viewport_drag = Some(ViewportDragSession {
        node,
        before,
        acc_delta,
        kind: SessionKind::Scale {
            axis,
            before_scale,
            acc_delta_px,
        },
    });
    true
}

/// Advance a gizmo Ctrl+drag scale by one frame's pointer delta
/// along its axis (`delta_px` egui points, signed along the
/// axis's screen direction — or radially outward for the centre
/// handle with `axis = None`): creates the
/// [`ViewportDragSession`] from the mesh node's current scale on
/// the first call, accumulates the delta, and sets the mesh
/// node's scale to [`gizmo_scale_after_drag`] in `scene`.
/// Returns `true` iff the drag was applied. Mirror of
/// [`apply_viewport_drag`] (the public Alt+drag wrapper) for the
/// gizmo scale path; the Viewport tab calls the shared core
/// directly because it resolves the mesh node immutably first
/// (see [`apply_viewport_drag`]'s borrow note). Finishing
/// (journal recording) is [`finish_viewport_drag`]'s job; this fn
/// never records.
///
/// `pie_active` is passed explicitly (callers pass
/// `state.pie_active`): while PIE runs, gizmo scaling is ignored
/// and this returns `false` with no session created and the scene
/// untouched. Also returns `false` (no-op) when no node
/// references `loaded.mesh_index`, when `axis` is `Some(>= 3)`,
/// or when the session's node is out of range for `scene`.
///
/// Freeze: the first call creating a session freezes
/// `state.camera_target` to the mesh node's current static
/// world-bounds centre (see `static_mesh_fit_centre`) when it
/// is still `None`, so the drag visibly scales the mesh (see the
/// shared core's freeze rule). Finishing keeps the target.
pub fn apply_gizmo_scale_drag(
    state: &mut EditorState,
    scene: &mut CanonicalScene,
    loaded: &LoadedScene,
    pie_active: bool,
    axis: Option<usize>,
    delta_px: f32,
) -> bool {
    if pie_active {
        return false;
    }
    let mesh_node = find_mesh_node(scene, loaded.mesh_index);
    let pre_drag_fit_centre = static_mesh_fit_centre(scene, loaded);
    apply_scale_delta_core(
        state,
        scene,
        mesh_node,
        pre_drag_fit_centre,
        pie_active,
        axis,
        delta_px,
    )
}

/// Advance the viewport Alt+drag by one frame's drag delta
/// (`dx`/`dy` in egui points, from `Response::drag_delta`):
/// creates the [`ViewportDragSession`] from the mesh node's
/// current translation on the first call, accumulates the delta,
/// and sets the mesh node's translation to
/// `before + drag_translation_delta(state.yaw, state.pitch, acc,
/// viewport_world_per_pixel(loaded, scene))` in `scene` — so the
/// mesh follows the pointer in the camera plane (see
/// [`drag_translation_delta`] for the sign convention). Returns
/// `true` iff the drag was applied.
///
/// `pie_active` is passed explicitly (callers pass
/// `state.pie_active`): while PIE runs, alt-drag is ignored and
/// this returns `false` with no session created and the scene
/// untouched (the PIE world is an isolated clone; see
/// [`build_pie`]). Also returns `false` (no-op) when no node
/// references `loaded.mesh_index`, or when the session's node is
/// out of range for `scene`.
///
/// Borrow note: `scene` is the scene the translation is written
/// to and must be `loaded.scene`'s contents. Safe callers cannot
/// pass `&mut loaded.scene` together with `&loaded` (overlapping
/// mutable/immutable borrows of one value), so callers that hold
/// the loaded slot — the Viewport tab — resolve the mesh node and
/// scale immutably first and call the shared core; this wrapper
/// serves callers holding `scene` as a separate value (tests).
/// Finishing (journal recording) is [`finish_viewport_drag`]'s
/// job; this fn never records.
///
/// Freeze: the first call creating a session freezes
/// `state.camera_target` to the mesh node's current static
/// world-bounds centre (see `static_mesh_fit_centre`) when it
/// is still `None`, so the drag visibly moves the mesh (see the
/// shared core's freeze rule). Finishing keeps the target.
pub fn apply_viewport_drag(
    state: &mut EditorState,
    scene: &mut CanonicalScene,
    loaded: &LoadedScene,
    pie_active: bool,
    dx: f32,
    dy: f32,
) -> bool {
    if pie_active {
        return false;
    }
    let mesh_node = find_mesh_node(scene, loaded.mesh_index);
    let world_per_pixel = viewport_world_per_pixel(loaded, scene);
    let pre_drag_fit_centre = static_mesh_fit_centre(scene, loaded);
    apply_viewport_drag_scaled(
        state,
        scene,
        mesh_node,
        world_per_pixel,
        pre_drag_fit_centre,
        false,
        dx,
        dy,
    )
}

/// Finish the in-progress viewport drag: takes the session from
/// `state` and, by [`SessionKind`]:
///
/// - **Translate**: iff the mesh node's current translation in
///   `doc` differs from the session's `before` by exact bit
///   pattern, executes one `editor.set_translation` transaction
///   (`before` = session start, `after` = current) on
///   `state.journal` — the same command the Inspector sliders
///   record (see [`update_translation_edit_session`]), so
///   undo/redo treats both drag kinds identically.
/// - **Rotate**: iff the node's current quaternion differs from
///   the session's `before_quat` (`|dot| < 1 - 1e-6` on the
///   normalized pair — the absolute value because `q` and `-q`
///   are the same rotation, so a full turn records nothing),
///   executes one `editor.set_rotation` transaction (label
///   `"rotate node"`, built via `execute_editor_transaction`
///   with the same `SetNodeRotationCommand` the Inspector
///   rotation sliders record through `execute_set_rotation`, so
///   undo/redo treats both rotation sources identically).
/// - **Scale**: iff the node's current scale differs from the
///   session's `before_scale` by exact bit pattern, executes one
///   `editor.set_scale` transaction (label `"scale node"`, built
///   via `execute_editor_transaction` with the same
///   `SetNodeScaleCommand` the Inspector scale sliders record
///   through `execute_set_scale`, so undo/redo treats both scale
///   sources identically).
///
/// Either way the drag already wrote `after` into the scene;
/// the command's `apply` rewrites the same value against the
/// document. Returns `true` iff a transaction was executed. No
/// session, a missing/out-of-range node, or a net-zero drag
/// records nothing and returns `false` (a present session is
/// always taken/cleared). An execute failure (only reachable
/// with a broken journal for the tolerant commands) is recorded
/// in [`EditorState::load_error`] and returns `false`. The
/// frozen fit centre ([`EditorState::camera_target`]) is
/// deliberately kept: the mesh must stay visibly offset after
/// the drag ends (only the reset/replace/scene-replaced/PIE-stop
/// rules clear it).
pub fn finish_viewport_drag(state: &mut EditorState, doc: &mut SceneDocument) -> bool {
    let Some(session) = state.viewport_drag.take() else {
        return false;
    };
    let Some((current_translation, current_rotation, current_scale)) = doc
        .loaded
        .as_ref()
        .and_then(|loaded| loaded.scene.nodes.get(session.node))
        .map(|node_data| {
            (
                node_data.translation,
                node_data.rotation_xyzw,
                node_data.scale,
            )
        })
    else {
        return false;
    };
    match session.kind {
        SessionKind::Rotate { before_quat, .. } => {
            let before = normalized_quat(before_quat);
            let after = normalized_quat(current_rotation);
            let dot: f32 = before.iter().zip(after.iter()).map(|(b, a)| b * a).sum();
            if !dot.is_finite() || dot.abs() >= 1.0 - 1e-6 {
                return false;
            }
            match execute_editor_transaction(
                &mut state.journal,
                doc,
                "rotate node",
                Box::new(SetNodeRotationCommand {
                    node: session.node,
                    before: before_quat,
                    after: current_rotation,
                }),
            ) {
                Ok(_) => true,
                Err(error) => {
                    state.load_error = Some(format!("rotate node failed: {error}"));
                    false
                }
            }
        }
        SessionKind::Scale { before_scale, .. } => {
            // Exact-bit equality, mirroring the translate arm
            // below (the net-zero rule is "the drag wrote back
            // the precise value it started from").
            if before_scale.map(f32::to_bits) == current_scale.map(f32::to_bits) {
                return false;
            }
            match execute_editor_transaction(
                &mut state.journal,
                doc,
                "scale node",
                Box::new(SetNodeScaleCommand {
                    node: session.node,
                    before: before_scale,
                    after: current_scale,
                }),
            ) {
                Ok(_) => true,
                Err(error) => {
                    state.load_error = Some(format!("scale node failed: {error}"));
                    false
                }
            }
        }
        SessionKind::Translate { .. } => {
            // Exact-bit equality: the net-zero check is "the drag
            // wrote back the precise value it started from"
            // (same rule as the Inspector session in
            // `update_translation_edit_session`).
            if session.before.map(f32::to_bits) == current_translation.map(f32::to_bits) {
                return false;
            }
            match execute_set_translation(
                &mut state.journal,
                doc,
                session.node,
                session.before,
                current_translation,
            ) {
                Ok(_) => true,
                Err(error) => {
                    state.load_error = Some(format!("edit translation failed: {error}"));
                    false
                }
            }
        }
    }
}

/// Fraction of the primary mesh's world-bounds max extent used
/// for the gizmo axis length (see [`gizmo_context_for_primary_draw`]).
pub const GIZMO_AXIS_LENGTH_FRACTION: f32 = 0.35;
/// Minimum gizmo axis length in world units (the fraction above,
/// floored): keeps degenerate/empty meshes' handles grabbable.
pub const GIZMO_AXIS_MIN_LENGTH: f32 = 0.1;
/// Hit tolerance (egui points) for gizmo axis picking: the hover
/// distance in [`gizmo_axis_at`] and the hit-rect expansion around
/// each axis segment in the Viewport tab.
pub const GIZMO_HIT_TOLERANCE: f32 = 6.0;

/// Host-supplied gizmo placement for one frame: the primary mesh
/// draw's FIT-ONLY matrix, the mesh-node origin in world space,
/// and the arrow length in world units.
///
/// **Projection contract:** [`MeshDraw::fit_mvp`] is the
/// projection/view/fit matrix only (`P * T(0,0,-2.4) * R * S *
/// T(-centre)`, WITHOUT any node's world transform; per draw
/// `mvp == fit_mvp * world`). The Viewport tab feeds
/// **world-space** points (the node origin and the three
/// world-axis tips) into [`project_to_screen`] with this
/// fit-only matrix, so the node world transform is applied
/// exactly once. (Feeding the full `fit * world` MVP instead
/// would apply the node world twice and offset the gizmo for
/// every non-identity-world node; identity-world nodes like the
/// Box fixture were unaffected, which is why the double-apply
/// only showed on translated/rotated nodes in a real window.)
/// The tab then draws/drags along **world** axes (v1: local-axis
/// gizmo needs the node rotation and is deferred). `None`
/// (smoke/headless/no texture) draws nothing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GizmoContext {
    /// FIT-ONLY matrix of the primary draw (`MeshDraw::fit_mvp`):
    /// projection * view * fit scale/centre, WITHOUT the node
    /// world. Project world-space points through it (see the
    /// struct docs) — never substitute the full `fit * world`
    /// [`MeshDraw::mvp`].
    pub fit_mvp: Mat4,
    /// Mesh-node origin in world space (world matrix col 3).
    pub origin_world: [f32; 3],
    /// Arrow length in world units along each axis.
    pub axis_length: f32,
}

/// Derive the [`GizmoContext`] for the primary draw of `draws`
/// (the entry with `mesh_index == loaded.mesh_index`, else the
/// first): its **fit-only** matrix ([`MeshDraw::fit_mvp`], NOT
/// the full `fit * world` [`MeshDraw::mvp`] — the Viewport tab
/// projects world-space points through it, so carrying the full
/// MVP would apply the node world twice; see [`GizmoContext`]),
/// its world translation (col 3), and an axis length of
/// [`GIZMO_AXIS_LENGTH_FRACTION`] × the primary mesh's
/// world-bounds max extent (see [`world_bounds`]), floored at
/// [`GIZMO_AXIS_MIN_LENGTH`] (also the value for a missing mesh or
/// a non-finite extent). `None` when there are no draws.
///
/// Built from PIE draws the context is likewise well-formed (the
/// PIE batch carries its own pie-bounds fit), but the Viewport
/// tab skips the gizmo entirely while PIE is active, so it is
/// never drawn then.
#[must_use]
pub fn gizmo_context_for_primary_draw(
    loaded: &LoadedScene,
    draws: &[MeshDraw],
) -> Option<GizmoContext> {
    let primary = draws
        .iter()
        .find(|draw| draw.mesh_index == loaded.mesh_index)
        .or_else(|| draws.first())?;
    let cols = primary.world.to_cols_array();
    let axis_length =
        loaded
            .scene
            .meshes
            .get(primary.mesh_index)
            .map_or(GIZMO_AXIS_MIN_LENGTH, |mesh| {
                let (min, max) = world_bounds(mesh, primary.world);
                let extent = Vec3::from(max) - Vec3::from(min);
                let scaled = GIZMO_AXIS_LENGTH_FRACTION * extent.x.max(extent.y).max(extent.z);
                if scaled.is_finite() {
                    scaled.max(GIZMO_AXIS_MIN_LENGTH)
                } else {
                    GIZMO_AXIS_MIN_LENGTH
                }
            });
    Some(GizmoContext {
        fit_mvp: primary.fit_mvp,
        origin_world: [cols[12], cols[13], cols[14]],
        axis_length,
    })
}

/// Project a world point to an egui screen position inside
/// `image_rect` through `mvp`: `clip = mvp * (world, 1)`, `None`
/// when `clip.w` is non-finite or `<= 0` (point at/behind the
/// camera plane) or the resulting NDC is non-finite. Otherwise
/// NDC (`[-1, 1]`, Y-up) maps to the rect with egui's Y-down
/// convention: `x = min.x + (ndc.x*0.5+0.5)*width`,
/// `y = max.y - (ndc.y*0.5+0.5)*height` — so `+X` NDC is screen
/// right and `+Y` NDC is screen **up** (smaller `y`). Points
/// outside NDC `[-1, 1]` still project (no clipping).
///
/// `mvp` must be composed for the points being projected: for
/// WORLD-space points it must be a fit-only matrix (no node
/// world factor), e.g. [`GizmoContext::fit_mvp`] — passing a
/// full `fit * world` MVP with world points would apply the
/// node world twice (see [`GizmoContext`]).
///
/// **Orientation assumption (unverified without a GUI window):**
/// this mapping assumes the viewport texture appears upright in
/// the egui `Image` — egui samples the texture with UV `(0, 0)` at
/// the rect's top-left, and texture row 0 is the top row of the
/// rendered image (NDC `+y` up), matching the CPU readback
/// orientation of the smoke renders. The headless smokes cannot
/// prove the windowed display orientation (they read pixels back
/// CPU-side only, never presenting through egui). If a windowed
/// run shows the gizmo Y/Z tips mirrored against the mesh, the fix
/// is one line: swap `image_rect.max.y - …` for
/// `image_rect.min.y + …` (and symmetrically check x). Pure;
/// unit-tested with a synthetic MVP and the real Box `viewport_mvp`.
#[must_use]
pub fn project_to_screen(
    mvp: &Mat4,
    world: [f32; 3],
    image_rect: egui::Rect,
) -> Option<egui::Pos2> {
    let clip = *mvp * Vec4::new(world[0], world[1], world[2], 1.0);
    if !clip.w.is_finite() || clip.w <= 0.0 {
        return None;
    }
    let ndc_x = clip.x / clip.w;
    let ndc_y = clip.y / clip.w;
    if !ndc_x.is_finite() || !ndc_y.is_finite() {
        return None;
    }
    Some(egui::pos2(
        image_rect.min.x + (ndc_x * 0.5 + 0.5) * image_rect.width(),
        image_rect.max.y - (ndc_y * 0.5 + 0.5) * image_rect.height(),
    ))
}

/// Nearest gizmo axis segment (`origin → tips[i]`) within
/// `tolerance` points of `point`, by point-segment distance
/// (projection clamped to the segment, so endpoints hit too);
/// ties keep the lowest axis index. `None` when every axis is
/// farther than `tolerance` (a `NaN` tolerance hits nothing).
/// Pure; unit-tested.
#[must_use]
pub fn gizmo_axis_at(
    origin: egui::Pos2,
    tips: [egui::Pos2; 3],
    point: egui::Pos2,
    tolerance: f32,
) -> Option<usize> {
    let mut best: Option<(usize, f32)> = None;
    for (index, tip) in tips.iter().enumerate() {
        let segment = *tip - origin;
        let len_sq = segment.length_sq();
        let t = if len_sq > 0.0 {
            ((point - origin).dot(segment) / len_sq).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let distance = (point - (origin + segment * t)).length();
        if distance <= tolerance && best.is_none_or(|(_, best_d)| distance < best_d) {
            best = Some((index, distance));
        }
    }
    best.map(|(index, _)| index)
}

/// Normalized screen direction `origin → tip` for axis-locked
/// drag projection; `None` for a zero-length or non-finite
/// segment. Pure; unit-tested.
#[must_use]
pub fn axis_screen_dir(origin: egui::Pos2, tip: egui::Pos2) -> Option<egui::Vec2> {
    let dir = tip - origin;
    let len = dir.length();
    if len.is_finite() && len > 0.0 {
        Some(dir / len)
    } else {
        None
    }
}

/// Minimum pointer radius (egui points from the node origin on
/// screen) for a rotation-delta frame to count: inside it the
/// pointer angle is meaningless (the method's singularity), so
/// [`rotation_delta_for_pointer`] returns `0.0`. See its docs.
pub const ROTATION_POINTER_MIN_RADIUS: f32 = 4.0;

/// Wrap an angle in radians to `[-π, π)`.
fn wrap_to_pi(angle: f32) -> f32 {
    (angle + core::f32::consts::PI).rem_euclid(core::f32::consts::TAU) - core::f32::consts::PI
}

/// `+1.0` for `v >= 0.0` (and for `NaN`, whose comparisons are
/// false), else `-1.0` — the documented zero/non-finite fallback
/// of the two sign helpers below.
fn sign_or_positive(v: f32) -> f32 {
    if v < 0.0 { -1.0 } else { 1.0 }
}

/// Signed rotation (radians, right-hand about the dragged world
/// axis) for one frame of gizmo Shift+drag pointer motion.
///
/// **Documented sign convention.** Let `ang(p)` be the
/// egui-coords angle `atan2(p.y - origin.y, p.x - origin.x)`
/// around the node origin on screen (egui `y` grows **down**),
/// and `delta = wrap_to_pi(ang(curr) - ang(prev))` in `[-π, π)`.
/// The result is `-delta * m`, i.e. the **y-up** (visually
/// counter-clockwise) pointer sweep is positive before the axis
/// flip, where `m` is the axis's in-plane flip (below).
/// Concretely, at yaw/pitch 0 with the `+X` axis pointing screen
/// right (`axis_screen_dir = (+1, 0)`): a pointer at the right
/// of the origin moving up-screen to angle `+90°` CCW in y-up
/// terms — egui `(1, 0) → (0, -1)`, `delta = -π/2` — yields
/// `+π/2`, a positive rotation about `+X` (right-hand: `+Y`
/// toward the viewer). This is a *convention* for the
/// pointer-angle method (the pointer is not a material point
/// constrained to the plane perpendicular to the axis, which
/// projects edge-on for in-plane axes); what matters is that it
/// is consistent and flips with the axis: with the axis
/// pointing screen **left** (`axis_screen_dir = (-1, 0)`, e.g.
/// world `+X` at yaw `180°`), the same clockwise pointer sweep
/// yields the opposite signed rotation about world `+X`.
///
/// `m` is the sign of the **dominant in-plane component** of
/// `axis_screen_dir` in y-up screen coordinates (`x` right,
/// `y` up = `-`egui`_y`): `sign(dir.x)` when `|dir.x|` dominates,
/// else `sign(-dir.y)`; a zero or non-finite direction yields
/// `+1` (a view-aligned axis projects to a point — the caller
/// then applies [`axis_facing_sign`] instead; see
/// `apply_rotation_delta_core`). Reversing the axis direction
/// reverses `m`, exactly the self-consistency a flip requires.
///
/// Singularity: if either pointer position is within
/// [`ROTATION_POINTER_MIN_RADIUS`] (4 egui points) of the origin
/// or non-finite, the angle is unstable and the result is `0.0`
/// (the gizmo apply core still records the new angle, so
/// leaving the singularity does not jump — see
/// [`SessionKind::Rotate::last_pointer_angle`]). Pure;
/// unit-tested.
#[must_use]
pub fn rotation_delta_for_pointer(
    origin_screen: egui::Pos2,
    prev_pointer: egui::Pos2,
    curr_pointer: egui::Pos2,
    axis_screen_dir: egui::Vec2,
) -> f32 {
    let prev_vec = prev_pointer - origin_screen;
    let curr_vec = curr_pointer - origin_screen;
    if !prev_vec.x.is_finite()
        || !prev_vec.y.is_finite()
        || !curr_vec.x.is_finite()
        || !curr_vec.y.is_finite()
        || prev_vec.length() < ROTATION_POINTER_MIN_RADIUS
        || curr_vec.length() < ROTATION_POINTER_MIN_RADIUS
    {
        return 0.0;
    }
    let delta = wrap_to_pi(curr_vec.y.atan2(curr_vec.x) - prev_vec.y.atan2(prev_vec.x));
    let dir_up_y = -axis_screen_dir.y;
    let flip = if axis_screen_dir.x.is_finite() && axis_screen_dir.y.is_finite() {
        if axis_screen_dir.x.abs() >= dir_up_y.abs() {
            sign_or_positive(axis_screen_dir.x)
        } else {
            sign_or_positive(dir_up_y)
        }
    } else {
        1.0
    };
    -delta * flip
}

/// Hemisphere sign (`+1`/`-1`) of a world axis for the
/// pointer-angle rotation convention (see
/// [`rotation_delta_for_pointer`]).
///
/// Derived from [`orbit_mvp`]'s composition — `proj * view *
/// model` with `view` a pure translation and the model rotation
/// `q = Quat::from_euler(YXZ, yaw, pitch, 0)` — so the axis in
/// **camera space** is `a_cam = q * axis_world`, whose
/// components are (screen-right, screen-up, toward-viewer):
/// the camera sits at `+Z` in view space looking down `-Z`
/// (`perspective_rh`), hence a `+Z` camera component points
/// toward the viewer. The result is the **sign of the dominant
/// absolute camera component** of `a_cam`, ties broken
/// toward-viewer (`z`), then right (`x`), then up (`y`); a zero
/// or non-finite axis (or orbit angle) yields `+1`. So a pure
/// toward-viewer axis (`a_cam = +Z`, i.e. `dot(axis,
/// cam_forward) < 0` for `cam_forward = q⁻¹*(0,0,-1)`) is `+1`
/// and a pure away axis is `-1` — the toward-viewer test — and
/// the same single rule extends it to in-plane axes: screen
/// right/up are `+1`, screen left/down are `-1` (notably world
/// `+X` flips sign at yaw `180°`, where it points screen-left).
/// Negating the axis negates the result (modulo the documented
/// `+1` fallback for a zero axis). Pure; table-tested.
#[must_use]
pub fn axis_facing_sign(axis_world: [f32; 3], yaw: f32, pitch: f32) -> f32 {
    if !axis_world.iter().all(|c| c.is_finite()) || !yaw.is_finite() || !pitch.is_finite() {
        return 1.0;
    }
    let orbit_q = Quat::from_euler(EulerRot::YXZ, yaw, pitch, 0.0);
    let axis_cam = orbit_q * Vec3::from(axis_world);
    if axis_cam.x == 0.0 && axis_cam.y == 0.0 && axis_cam.z == 0.0 {
        return 1.0;
    }
    if axis_cam.z.abs() >= axis_cam.x.abs() && axis_cam.z.abs() >= axis_cam.y.abs() {
        sign_or_positive(axis_cam.z)
    } else if axis_cam.x.abs() >= axis_cam.y.abs() {
        sign_or_positive(axis_cam.x)
    } else {
        sign_or_positive(axis_cam.y)
    }
}

/// What a gizmo-axis drag does, selected by this frame's
/// modifiers (see [`GizmoMode::for_modifiers`]) and latched for
/// the whole drag by the resulting [`SessionKind`]: a plain drag
/// on a gizmo axis translates along that world axis, Shift+drag
/// rotates about it, and Ctrl+drag scales along it (the centre
/// handle, in scale mode only, scales uniformly).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GizmoMode {
    /// Dragging a gizmo axis translates the mesh node along that
    /// world axis.
    #[default]
    Translate,
    /// Dragging a gizmo axis rotates the mesh node about that
    /// world axis.
    Rotate,
    /// Dragging a gizmo axis scales the mesh node along that
    /// world axis; dragging the centre handle scales uniformly.
    Scale,
}

impl GizmoMode {
    /// The gizmo mode for one frame's modifiers: Ctrl held ⇒
    /// [`GizmoMode::Scale`], else Shift held ⇒
    /// [`GizmoMode::Rotate`], else [`GizmoMode::Translate`]
    /// (Ctrl wins when both are held — the documented
    /// precedence). This is the same modifier-at-drag-start
    /// selection the translate/rotate split always used, with
    /// Ctrl added for scale; the session latches the result (see
    /// [`SessionKind`]), so releasing the modifier mid-drag keeps
    /// the latched mode. Pure; unit-tested.
    #[must_use]
    pub fn for_modifiers(shift: bool, ctrl: bool) -> Self {
        if ctrl {
            GizmoMode::Scale
        } else if shift {
            GizmoMode::Rotate
        } else {
            GizmoMode::Translate
        }
    }
}

/// Which viewport drag owns this frame (pure precedence decision,
/// see [`viewport_drag_mode`] / [`viewport_drag_mode_with_ctrl`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewportDragMode {
    /// Plain drag orbits the camera.
    Orbit,
    /// Alt+drag translates in the camera plane.
    Translate,
    /// A gizmo axis drag (or an active gizmo translate session)
    /// translates along one world axis.
    Gizmo,
    /// A gizmo axis drag with Shift held at drag start (or an
    /// active latched rotate session) rotates about one world
    /// axis.
    Rotate,
    /// A gizmo axis (or centre-handle) drag with Ctrl held at
    /// drag start (or an active latched scale session) scales
    /// along one world axis, or uniformly from the centre
    /// handle.
    Scale,
}

/// Viewport drag precedence: **gizmo > Alt+drag translate >
/// orbit**, with a gizmo drag split by `shift`:
/// `gizmo_active && shift` ⇒ [`ViewportDragMode::Rotate`],
/// `gizmo_active` alone ⇒ [`ViewportDragMode::Gizmo`]
/// (translate), `alt` alone ⇒ [`ViewportDragMode::Translate`],
/// else [`ViewportDragMode::Orbit`]. `gizmo_active` is "a gizmo
/// axis was dragged this frame OR a gizmo session (translate or
/// rotate) is active" (the latter keeps the session owning
/// frames after the pointer moves off the axis hit-rect, until
/// release finishes it); `shift` is the **effective** Shift for
/// this frame — callers latch it at session creation (frame
/// Shift for a new gizmo drag, `true` for an active rotate
/// session even after Shift is released, `false` for an active
/// translate session even if Shift is then pressed); `alt` is
/// the frame's Alt modifier (callers pass `alt && !pie_active`
/// with `gizmo_active = false` during PIE — the gizmo is not
/// drawn and any session is discarded in PIE — so during PIE
/// every combination orbits exactly as before gizmo/rotate
/// existed). Pure; table-tested.
#[must_use]
pub fn viewport_drag_mode(alt: bool, shift: bool, gizmo_active: bool) -> ViewportDragMode {
    viewport_drag_mode_with_ctrl(alt, shift, false, gizmo_active)
}

/// [`viewport_drag_mode`] with the Ctrl modifier the gizmo scale
/// mode keys off (see [`GizmoMode::for_modifiers`]): when a gizmo
/// axis/centre drag owns the frame (`gizmo_active`), the
/// effective mode — Ctrl ⇒ [`ViewportDragMode::Scale`], else
/// Shift ⇒ [`ViewportDragMode::Rotate`], else
/// [`ViewportDragMode::Gizmo`] (translate) — wins over Alt+drag
/// translation and orbit exactly as before. Callers pass the
/// **effective** modifiers (frame modifiers for a new drag, the
/// latched session's mode while one is active — see
/// [`viewport_drag_mode`]'s latch paragraph). Pure; unit-tested.
#[must_use]
#[allow(clippy::fn_params_excessive_bools)] // the four modifier/active flags mirror the precedence table 1:1
pub fn viewport_drag_mode_with_ctrl(
    alt: bool,
    shift: bool,
    ctrl: bool,
    gizmo_active: bool,
) -> ViewportDragMode {
    if gizmo_active {
        match GizmoMode::for_modifiers(shift, ctrl) {
            GizmoMode::Scale => ViewportDragMode::Scale,
            GizmoMode::Rotate => ViewportDragMode::Rotate,
            GizmoMode::Translate => ViewportDragMode::Gizmo,
        }
    } else if alt {
        ViewportDragMode::Translate
    } else {
        ViewportDragMode::Orbit
    }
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

/// Whether the WASD portion of keyboard orbit is suppressed for
/// this frame: only while PIE is active **and** a PIE vehicle is
/// live ([`EditorState::pie_vehicle_live`]), when the same held
/// WASD keys steer/throttle the vehicle through the Viewport
/// tab's egui poll ([`vehicle_controls_from_keys`]). The arrow
/// keys bound to the same orbit actions (and `reset_view`) are
/// **not** suppressed and keep orbiting while driving — see
/// [`apply_keyboard_orbit`]. Pure; unit-tested.
#[must_use]
pub fn keyboard_orbit_suppressed(pie_active: bool, vehicle_live: bool) -> bool {
    pie_active && vehicle_live
}

/// Apply one presented frame of keyboard orbit to `state`'s
/// yaw/pitch: held `orbit_left`/`orbit_right`/`orbit_up`/
/// `orbit_down` actions move the angles by
/// [`KEYBOARD_ORBIT_STEP`] drag-pixel equivalents (0.03 rad) each
/// through [`apply_orbit_drag`] (so yaw wrap and pitch clamp are
/// shared with drag orbit); a `reset_view` just-pressed edge then
/// restores [`DEFAULT_YAW`]/[`DEFAULT_PITCH`] **and clears the
/// frozen fit centre** ([`EditorState::camera_target`] → `None`,
/// resuming auto-fit; reset wins over a same-frame held orbit
/// key). Plain orbit keys never touch the target: orbiting around
/// a frozen centre is the intended behaviour.
///
/// PIE vehicle split: while PIE is active and a vehicle is live
/// ([`keyboard_orbit_suppressed`]), the WASD half of each orbit
/// action is skipped (those keys drive the vehicle instead, so
/// yaw/pitch are unchanged by them); the arrow keys bound to the
/// same actions and `reset_view` still orbit. Mouse-drag orbit
/// ([`apply_orbit_drag`] from the viewport drag) is unaffected
/// either way. With no live vehicle, or PIE inactive, every key
/// behaves exactly as the pre-split bindings.
///
/// Frame lifecycle: this consumes edges accumulated since the last
/// presented frame (hosts feed translated events between draws and
/// [`draw_editor_ui`] calls this once per frame). The *caller*
/// closes the frame with `state.input.begin_frame()` afterwards —
/// [`draw_editor_ui`] does exactly that — so `reset_view` fires
/// once per physical press, not once per frame while held.
pub fn apply_keyboard_orbit(state: &mut EditorState) {
    // The action-level `is_down` conflates each action's arrow
    // key with its WASD key (see [`default_editor_map`]), so the
    // suppressed path reads the arrows' physical state directly
    // via `control_down` instead of skipping the whole action.
    let wasd_suppressed = keyboard_orbit_suppressed(state.pie_active, state.pie_vehicle_live);
    let left = if wasd_suppressed {
        state
            .input
            .control_down(Control::Key(dabi_input::KeyCode::ArrowLeft))
    } else {
        state.input.is_down("orbit_left")
    };
    let right = if wasd_suppressed {
        state
            .input
            .control_down(Control::Key(dabi_input::KeyCode::ArrowRight))
    } else {
        state.input.is_down("orbit_right")
    };
    let up = if wasd_suppressed {
        state
            .input
            .control_down(Control::Key(dabi_input::KeyCode::ArrowUp))
    } else {
        state.input.is_down("orbit_up")
    };
    let down = if wasd_suppressed {
        state
            .input
            .control_down(Control::Key(dabi_input::KeyCode::ArrowDown))
    } else {
        state.input.is_down("orbit_down")
    };
    let mut dx = 0.0_f32;
    let mut dy = 0.0_f32;
    if left {
        dx -= KEYBOARD_ORBIT_STEP;
    }
    if right {
        dx += KEYBOARD_ORBIT_STEP;
    }
    if up {
        dy += KEYBOARD_ORBIT_STEP;
    }
    if down {
        dy -= KEYBOARD_ORBIT_STEP;
    }
    if dx != 0.0 || dy != 0.0 {
        apply_orbit_drag(state, dx, dy);
    }
    if state.input.just_pressed("reset_view") {
        state.yaw = DEFAULT_YAW;
        state.pitch = DEFAULT_PITCH;
        // Reset means "back to auto-fit": drop any frozen centre
        // so the next fit uses the current bounds midpoint again.
        state.camera_target = None;
    }
}

/// The fit centre to use for bounds `bounds_min..=bounds_max`:
/// the explicit `camera_target` when present (a frozen
/// world-space centre, see [`EditorState::camera_target`]),
/// otherwise the bounds midpoint (auto-fit). Pure; unit-tested.
#[must_use]
pub fn effective_fit_centre(
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
    camera_target: Option<[f32; 3]>,
) -> [f32; 3] {
    camera_target.unwrap_or_else(|| {
        Vec3::from(bounds_min)
            .lerp(Vec3::from(bounds_max), 0.5)
            .to_array()
    })
}

/// World-space camera position for the orbit viewport:
/// `centre + R_yxz(yaw, pitch, 0) * (0, 0, 2.4)`, where `centre` is
/// the fit centre ([`EditorState::camera_target`] when frozen, else
/// the union-bounds midpoint — see [`effective_fit_centre`]) and
/// `2.4` is the same view-translation distance
/// [`orbit_mvp_bounds_centered`] places the fitted model at.
///
/// This is the position the PBR pipeline needs (`V` in the shader):
/// the lambert path never used a camera position. Documented v1
/// simplification: the fit's uniform scale is not divided back out,
/// so the returned point is exactly `2.4` world units from `centre`
/// along the rotated `+Z` axis for every scene scale (specular view
/// vectors are therefore approximate for very large/small models;
/// diffuse terms, which dominate dielectric materials, do not use
/// the camera position at all). Pure; unit-tested
/// (`yaw = pitch = 0` → `centre + (0, 0, 2.4)`).
#[must_use]
pub fn orbit_camera_position(centre: [f32; 3], yaw: f32, pitch: f32) -> [f32; 3] {
    let rotation = Quat::from_euler(EulerRot::YXZ, yaw, pitch, 0.0);
    (Vec3::from(centre) + rotation * Vec3::new(0.0, 0.0, 2.4)).to_array()
}

/// Bounds-centred orbit fit with an explicit fit centre: scale
/// the largest extent of `bounds_min..=bounds_max` (floored at
/// `1e-6`) to `1.4` exactly as before, rotate YXZ `(yaw, pitch,
/// 0)`, then place the result in front of a perspective camera
/// (`view` translates `z` by `-2.4`; `perspective_rh` 45° vertical
/// FOV, near `0.1`, far `10.0`) — but translate by the **given**
/// `centre` instead of the bounds midpoint. Expands to
/// `P * T(0,0,-2.4) * R_yxz * S * T(-centre)`; only the fit scale
/// depends on the bounds, so a frozen centre keeps the mesh's
/// offset when its bounds move (see [`viewport_mvp`]).
///
/// `aspect` is width/height and must be positive/finite (as in
/// [`orbit_mvp`]).
#[must_use]
pub fn orbit_mvp_bounds_centered(
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
    centre: [f32; 3],
    yaw: f32,
    pitch: f32,
    aspect: f32,
) -> Mat4 {
    let extent = Vec3::from(bounds_max) - Vec3::from(bounds_min);
    let max_extent = extent.x.max(extent.y).max(extent.z).max(1e-6);
    let scale = 1.4 / max_extent;
    let rotation = Quat::from_euler(EulerRot::YXZ, yaw, pitch, 0.0);
    let model = Mat4::from_scale_rotation_translation(Vec3::splat(scale), rotation, Vec3::ZERO)
        * Mat4::from_translation(-Vec3::from(centre));
    let view = Mat4::from_translation(Vec3::new(0.0, 0.0, -2.4));
    let proj = dabi_math::perspective_rh(45f32.to_radians(), aspect, 0.1, 10.0);
    proj * view * model
}

/// Bounds-centred orbit fit shared by [`orbit_mvp`] (mesh-local
/// bounds), [`viewport_mvp`] (world bounds) and the PIE fit:
/// centre the given bounds on their midpoint. Delegates to
/// [`orbit_mvp_bounds_centered`] with
/// [`effective_fit_centre`]`(…, None)`, so its behaviour is
/// bit-identical to the pre-freeze implementation.
fn orbit_mvp_bounds(min: [f32; 3], max: [f32; 3], yaw: f32, pitch: f32, aspect: f32) -> Mat4 {
    orbit_mvp_bounds_centered(
        min,
        max,
        effective_fit_centre(min, max, None),
        yaw,
        pitch,
        aspect,
    )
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

/// One computed viewport draw (multi-mesh slice): everything the
/// windowed host / headless smoke need to record one mesh node into
/// the shared viewport target, before conversion to a borrowed
/// `dabi_render::MeshDraw` (see [`render_mesh_draws`]). Skin matrices
/// are owned here (computed per refresh from the pose); the render
/// crate's draw type borrows them.
#[derive(Debug, Clone, PartialEq)]
pub struct MeshDraw {
    /// Index into the scene's `meshes` drawn by this entry.
    pub mesh_index: usize,
    /// Scene node this draw came from (`None` only for the legacy
    /// orphan-primary-mesh fallback entry, whose world is identity).
    pub node_index: Option<usize>,
    /// World matrix of the mesh node (posed/static per the clip, or
    /// the PIE world for the PIE-conditioned entry).
    pub world: Mat4,
    /// `fit * world`: the union-fit MVP for this mesh (see
    /// [`viewport_mesh_worlds`]).
    pub mvp: Mat4,
    /// The FIT-ONLY matrix behind [`Self::mvp`]: the union orbit
    /// fit itself (`P * T(0,0,-2.4) * R_yxz * S(fit) *
    /// T(-centre)` over the union bounds — see
    /// [`orbit_mvp_bounds_centered`]), WITHOUT this node's
    /// `world`. Identical for every draw in a batch (computed
    /// once per `compute_mesh_draws` call), so
    /// `fit_mvp * world == mvp` holds per draw, and world-space
    /// points (the gizmo origin/tips) project correctly through
    /// `fit_mvp` alone (see [`GizmoContext`] — feeding them the
    /// full `mvp` would apply `world` twice). On the PIE path the
    /// fit covers the PIE-union bounds instead; the documented
    /// `mvp == fit_mvp * world` identity holds there too (with
    /// `world` the PIE world for the PIE-conditioned entry).
    pub fit_mvp: Mat4,
    /// GPU skin matrices for this mesh's node-resolved skin
    /// (`node.skin`), when the mesh carries skinning data and the
    /// node's skin resolves; else `None` (plain pipeline).
    pub skin: Option<Vec<Mat4>>,
    /// Live per-mesh base colour (see [`viewport_mesh_worlds`]).
    pub base_color: [f32; 4],
}

/// Live base colour for one drawn mesh: its material's
/// `base_color_factor` when `mesh.material` resolves, else the
/// load-time cached [`LoadedScene::base_color`] for the primary
/// (`loaded.mesh_index`) mesh — preserving [`live_base_color`]'s
/// fallback exactly — and opaque white `[1, 1, 1, 1]` for every other
/// mesh. `scene` must be `loaded.scene` (same two-borrow pattern as
/// [`viewport_mvp`]), and `mesh_index` must be in range (callers
/// check); out of range defensively yields the primary fallback.
fn mesh_draw_base_color(
    scene: &CanonicalScene,
    loaded: &LoadedScene,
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

/// Static union bounds over every mesh node's static world bounds
/// (plus the legacy orphan-primary entry at identity when the primary
/// mesh has no node but other mesh nodes exist) — the multi-mesh
/// generalization of the single-mesh static bounds behind
/// [`static_mesh_fit_centre`]. `None` when no mesh can be drawn.
fn static_union_bounds(
    scene: &CanonicalScene,
    loaded: &LoadedScene,
) -> Option<([f32; 3], [f32; 3])> {
    // Resolve every node's static world exactly once (linear):
    // calling `node_world_matrix` per mesh node rebuilds the locals
    // vec and parent map on every call. `world_transforms` over the
    // full-length static locals yields the same worlds
    // `node_world_matrix` computed (`world_from_locals` over
    // `scene.nodes.iter().map(node_local_matrix)`), so the union
    // below is unchanged.
    let static_locals: Vec<Mat4> = scene.nodes.iter().map(node_local_matrix).collect();
    let worlds = world_transforms(scene, &static_locals);
    let mut union: Option<([f32; 3], [f32; 3])> = None;
    let primary_seen = scene.meshes.get(loaded.mesh_index).is_some()
        && scene
            .nodes
            .iter()
            .any(|node| node.mesh == Some(loaded.mesh_index));
    let mut fold = |mesh_index: usize, world: Mat4| {
        let Some(mesh) = scene.meshes.get(mesh_index) else {
            return;
        };
        let (min, max) = world_bounds(mesh, world);
        union = Some(match union {
            None => (min, max),
            Some((lo, hi)) => (
                [lo[0].min(min[0]), lo[1].min(min[1]), lo[2].min(min[2])],
                [hi[0].max(max[0]), hi[1].max(max[1]), hi[2].max(max[2])],
            ),
        });
    };
    for (node_index, node) in scene.nodes.iter().enumerate() {
        if let Some(mesh_index) = node.mesh {
            fold(mesh_index, worlds[node_index]);
        }
    }
    if !primary_seen {
        fold(loaded.mesh_index, Mat4::IDENTITY);
    }
    union
}

/// Shared multi-mesh draw computation behind [`viewport_mesh_worlds`]
/// and [`pie_viewport_mesh_draws`]: one entry per node carrying a
/// mesh (in node order), with the orphan-primary fallback described
/// on [`static_union_bounds`], fitted by ONE orbit camera over the
/// union of all entry world bounds. `pose_locals` supply every
/// entry's world (static locals give the unposed path);
/// `pie_override` replaces the world of its node with the PIE world
/// and switches that entry's skin normalization to
/// `static_locals` (the unposed locals, `Some` only on the PIE path).
/// `camera_target` is the fit-centre override (`None` = union
/// midpoint; the PIE path passes `None` by construction, preserving
/// its ignore-the-frozen-target decision).
#[allow(clippy::too_many_arguments)]
fn compute_mesh_draws(
    scene: &CanonicalScene,
    loaded: &LoadedScene,
    pose_locals: &[Mat4],
    static_locals: Option<&[Mat4]>,
    pie_override: Option<(usize, Mat4)>,
    camera_target: Option<[f32; 3]>,
    yaw: f32,
    pitch: f32,
    aspect: f32,
) -> Vec<MeshDraw> {
    // All posed worlds resolved once (linear); indexing per mesh
    // node avoids rebuilding the parent map per node. The PIE path's
    // static worlds are likewise resolved once, only when supplied.
    let posed_worlds = world_transforms(scene, pose_locals);
    let static_worlds = static_locals.map(|locals| world_transforms(scene, locals));
    // (node_index, mesh_index, world) per draw, in node order.
    let mut entries: Vec<(Option<usize>, usize, Mat4)> = Vec::new();
    for (node_index, node) in scene.nodes.iter().enumerate() {
        let Some(mesh_index) = node.mesh else {
            continue;
        };
        if scene.meshes.get(mesh_index).is_none() {
            continue;
        }
        let world = match pie_override {
            Some((pie_node, pie_world)) if pie_node == node_index => pie_world,
            _ => posed_worlds[node_index],
        };
        entries.push((Some(node_index), mesh_index, world));
    }
    if !entries
        .iter()
        .any(|(_, mesh_index, _)| *mesh_index == loaded.mesh_index)
        && let Some(mesh) = scene.meshes.get(loaded.mesh_index)
    {
        let _ = mesh;
        let (node_index, world) = match pie_override {
            Some((pie_node, pie_world)) => (Some(pie_node), pie_world),
            None => (None, Mat4::IDENTITY),
        };
        entries.push((node_index, loaded.mesh_index, world));
    }
    if entries.is_empty() {
        return Vec::new();
    }
    // One fit over the union of every entry's world bounds.
    let mut union_min = [f32::INFINITY; 3];
    let mut union_max = [f32::NEG_INFINITY; 3];
    for (_, mesh_index, world) in &entries {
        let mesh = &scene.meshes[*mesh_index];
        let (min, max) = world_bounds(mesh, *world);
        for axis in 0..3 {
            union_min[axis] = union_min[axis].min(min[axis]);
            union_max[axis] = union_max[axis].max(max[axis]);
        }
    }
    let centre = effective_fit_centre(union_min, union_max, camera_target);
    let fit = orbit_mvp_bounds_centered(union_min, union_max, centre, yaw, pitch, aspect);
    entries
        .into_iter()
        .map(|(node_index, mesh_index, world)| {
            let mesh = &scene.meshes[mesh_index];
            let skin = if mesh.has_skinning() {
                let node_skin = node_index
                    .and_then(|index| scene.nodes.get(index))
                    .and_then(|node| node.skin);
                let skin_data = node_skin.and_then(|index| scene.skins.get(index));
                skin_data.map(|skin_data| {
                    let is_pie_entry =
                        matches!(pie_override, Some((pie_node, _)) if Some(pie_node) == node_index);
                    if is_pie_entry && static_worlds.is_some() {
                        // PIE: normalize by the STATIC world of this
                        // node (E12 composition), pose from the clip
                        // (the `posed_worlds` resolved once above).
                        let static_world = node_index.map_or(Mat4::IDENTITY, |index| {
                            static_worlds
                                .as_ref()
                                .and_then(|worlds| worlds.get(index).copied())
                                .unwrap_or(Mat4::IDENTITY)
                        });
                        skin_matrices_with_worlds(skin_data, &posed_worlds, static_world)
                    } else {
                        // Per-node correct: the skin matrices expect
                        // the world of the node carrying this mesh as
                        // their normalization reference.
                        skin_matrices_with_worlds(skin_data, &posed_worlds, world)
                    }
                })
            } else {
                None
            };
            MeshDraw {
                mesh_index,
                node_index,
                world,
                mvp: fit * world,
                fit_mvp: fit,
                skin,
                base_color: mesh_draw_base_color(scene, loaded, mesh_index),
            }
        })
        .collect()
}

/// All viewport mesh draws for one frame (multi-mesh slice): one
/// [`MeshDraw`] per scene node carrying a mesh, in node order, plus
/// the legacy orphan-primary entry when `loaded.mesh_index` has no
/// node (identity world, so a hand-built mesh-less-node scene still
/// draws its primary mesh exactly as [`viewport_mvp`] did).
///
/// Each entry's `world` is composed from the posed locals
/// ([`posed_local_matrices`] at `time` for `clip`, static locals
/// otherwise) via `world_from_locals`; its `skin` resolves the
/// node's own `NodeData::skin` (`scene.skins[node.skin]`) and is
/// computed with that node's world when the mesh has skinning data,
/// else `None` (a node without a stored skin draws its mesh
/// unskinned — importers always store it; legacy saved scenes
/// without the field render bind pose, a documented limitation).
/// `base_color` is live per mesh (see `mesh_draw_base_color`).
///
/// Fit: ONE orbit camera over the UNION of all entries' world bounds
/// (centre = [`effective_fit_centre`]`(union, camera_target)`, scale
/// from the union extent); per mesh `mvp = fit * world`. With a
/// single drawn mesh the union is that mesh's bounds, so the result
/// is bit-identical to the pre-multi-mesh [`viewport_mvp_posed`]
/// formula (unit-tested against the old formula for Box). There is
/// no per-mesh camera in v1 (documented limitation).
///
/// `scene` must be `loaded.scene` (the usual two-borrow pattern).
/// `aspect` is width/height and must be positive/finite (as in
/// [`viewport_mvp`]).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn viewport_mesh_worlds(
    scene: &CanonicalScene,
    loaded: &LoadedScene,
    camera_target: Option<[f32; 3]>,
    clip: Option<&AnimClip>,
    time: f32,
    yaw: f32,
    pitch: f32,
    aspect: f32,
) -> Vec<MeshDraw> {
    let locals: Vec<Mat4> = match clip {
        Some(clip) => posed_local_matrices(scene, clip, time),
        None => scene.nodes.iter().map(node_local_matrix).collect(),
    };
    compute_mesh_draws(
        scene,
        loaded,
        &locals,
        None,
        None,
        camera_target,
        yaw,
        pitch,
        aspect,
    )
}

/// Deterministic bit-pattern signature of a [`MeshDraw`] batch: the
/// windowed host's multi-mesh refresh key. Concatenates, per draw in
/// order, the mesh/node indices, world, MVP, and fit-only matrix
/// column bits, base colour bits, and skin presence/length/matrix
/// bits — so ANY change to any drawn mesh's transform, colour, or
/// pose (including a non-primary mesh node's Inspector edit or
/// animation, and any orbit/fit change) changes the signature,
/// while an unchanged frame reproduces it exactly (`NaN`
/// components compare by bits, like the other snapshots). Pure;
/// unit-tested.
#[must_use]
pub fn draws_signature(draws: &[MeshDraw]) -> Vec<u32> {
    fn as_u32(value: usize) -> u32 {
        u32::try_from(value).unwrap_or(u32::MAX)
    }
    // Per draw: 2 indices + 16 world + 16 mvp + 16 fit_mvp + 4
    // colour bits, plus skin header/matrices handled below.
    let mut signature = Vec::with_capacity(1 + draws.len() * 58);
    signature.push(as_u32(draws.len()));
    for draw in draws {
        signature.push(as_u32(draw.mesh_index));
        signature.push(match draw.node_index {
            None => 0,
            Some(index) => as_u32(index).saturating_add(1),
        });
        signature.extend(draw.world.to_cols_array().map(f32::to_bits));
        signature.extend(draw.mvp.to_cols_array().map(f32::to_bits));
        signature.extend(draw.fit_mvp.to_cols_array().map(f32::to_bits));
        signature.extend(draw.base_color.map(f32::to_bits));
        match &draw.skin {
            None => signature.push(0),
            Some(matrices) => {
                signature.push(1);
                signature.push(as_u32(matrices.len()));
                for matrix in matrices {
                    signature.extend(matrix.to_cols_array().map(f32::to_bits));
                }
            }
        }
    }
    signature
}

/// Converts computed editor draws into borrowed render-crate draws
/// for [`dabi_render::draw_meshes`] / the offscreen multi-mesh
/// renderers: mesh references from `scene` (draws whose mesh index
/// is out of range are skipped defensively; draws built by
/// [`viewport_mesh_worlds`] always resolve), skin slices borrowed
/// from `draws` (which must outlive the recording, as every caller
/// here guarantees by keeping the computed batch in scope).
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

/// Hierarchy-aware viewport MVP: the mesh-local [`orbit_mvp`] fit
/// generalized to the mesh node's world transform,
/// `P * T(0,0,-2.4) * R_yxz(yaw, pitch) * S(fit) * T(-centre) * World`,
/// where `World` is [`node_world_matrix`] of the mesh node and the
/// fit scale comes from the *world* bounds (see [`world_bounds`]),
/// so a translated/rotated/scaled node stays framed instead of
/// drifting out of view. The fit centre is
/// [`effective_fit_centre`]`(world_bounds, camera_target)`: the
/// explicit `camera_target` when `Some` (pass
/// `state.camera_target`), else the current bounds midpoint
/// (auto-fit, the pre-freeze behaviour — a pure translation is
/// then re-centred away, which the frozen target exists to
/// prevent; see [`EditorState::camera_target`]).
///
/// `scene` must be `loaded.scene` (the host passes the same scene
/// under two borrows); the rendered mesh and its index come from
/// `loaded`. When no node references `loaded.mesh_index`, `World`
/// falls back to the identity and the result equals [`orbit_mvp`]
/// (with `camera_target == None`). Only the static node-TRS pose
/// is applied — animation channels are not evaluated (see crate
/// docs).
///
/// `aspect` is width/height and must be positive/finite (as in
/// [`orbit_mvp`]).
#[must_use]
pub fn viewport_mvp(
    scene: &CanonicalScene,
    loaded: &LoadedScene,
    camera_target: Option<[f32; 3]>,
    yaw: f32,
    pitch: f32,
    aspect: f32,
) -> Mat4 {
    // Multi-mesh delegation (minimal breakage): the primary mesh's
    // union-fit MVP. Single-mesh scenes are bit-identical to the
    // pre-multi formula; multi-mesh scenes now fit the union (see
    // `viewport_mesh_worlds` docs).
    let draws = viewport_mesh_worlds(scene, loaded, camera_target, None, 0.0, yaw, pitch, aspect);
    draws
        .iter()
        .find(|draw| draw.mesh_index == loaded.mesh_index)
        .map_or_else(
            || {
                orbit_mvp_bounds_centered(
                    [0.0; 3],
                    [0.0; 3],
                    effective_fit_centre([0.0; 3], [0.0; 3], camera_target),
                    yaw,
                    pitch,
                    aspect,
                )
            },
            |draw| draw.mvp,
        )
}

/// Hierarchy-aware viewport MVP with an optional animation pose —
/// the posed generalization of [`viewport_mvp`]: with `clip ==
/// None` the result is exactly [`viewport_mvp`]'s (same
/// `camera_target`); with `Some`, the mesh node's world matrix is
/// composed from [`posed_local_matrices`] at `time` (static local
/// matrices are the per-node base pose of that same computation).
/// The fit scale still uses the posed world bounds and the fit
/// centre is [`effective_fit_centre`]`(posed_bounds,
/// camera_target)`, so an animated node stays framed under
/// auto-fit while a frozen target keeps its offset. (The frozen
/// target is captured from the *static* pose — see
/// `static_mesh_fit_centre` — which is the pose translation
/// edits mutate.) Morph evaluation is deferred; GPU skinning
/// consumes the same locals via [`skin_matrices`] (see
/// [`viewport_skin_matrices`]).
///
/// `aspect` is width/height and must be positive/finite (as in
/// [`orbit_mvp`]).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn viewport_mvp_posed(
    scene: &CanonicalScene,
    loaded: &LoadedScene,
    camera_target: Option<[f32; 3]>,
    clip: Option<&AnimClip>,
    time: f32,
    yaw: f32,
    pitch: f32,
    aspect: f32,
) -> Mat4 {
    // Multi-mesh delegation (minimal breakage): the primary mesh's
    // union-fit posed MVP from `viewport_mesh_worlds`. With
    // `clip == None` that builder uses the static locals, so the
    // result equals `viewport_mvp`'s exactly as before; single-mesh
    // scenes are bit-identical to the pre-multi formula (union of
    // one), multi-mesh scenes fit the union instead (documented
    // change; the full batch is `viewport_mesh_worlds`).
    let draws = viewport_mesh_worlds(scene, loaded, camera_target, clip, time, yaw, pitch, aspect);
    draws
        .iter()
        .find(|draw| draw.mesh_index == loaded.mesh_index)
        .map_or_else(
            || {
                orbit_mvp_bounds_centered(
                    [0.0; 3],
                    [0.0; 3],
                    effective_fit_centre([0.0; 3], [0.0; 3], camera_target),
                    yaw,
                    pitch,
                    aspect,
                )
            },
            |draw| draw.mvp,
        )
}

/// Legacy single-mesh skin helper: `scene.skins[0]` provided the
/// mesh carries skinning data (`mesh.has_skinning()`), else `None`.
///
/// **Superseded (multi-mesh slice):** new draw paths resolve each
/// mesh node's own `NodeData::skin` per node (see
/// [`viewport_mesh_worlds`]); this first-skin helper remains only for
/// compatibility callers/tests that hold no node context. It is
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

/// Legacy single-mesh skin matrices for the viewport mesh of
/// `loaded` (explicit `skin` argument, first-mesh-node world):
/// pose locals from
/// `clip` sampled at `time` ([`posed_local_matrices`]) when a clip is
/// given, else the scene's static locals; every node's world
/// resolved ONCE from those same locals (`world_transforms`), with
/// the mesh node's world ([`find_mesh_node`]) indexed out of that
/// resolution (identity when no node references the mesh); then
/// `skin_matrices_with_worlds` for `skin` over those same worlds.
/// The result is bit-identical to the former
/// `world_from_locals` + [`skin_matrices`] composition (which
/// resolved the worlds twice). Pair with a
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
    // Resolve every node's world once (linear) and index the mesh
    // node's entry, instead of a single-node `world_from_locals`
    // walk plus the second full resolution inside `skin_matrices`.
    let worlds = world_transforms(scene, &locals);
    let mesh_world = find_mesh_node(scene, loaded.mesh_index)
        .and_then(|node| worlds.get(node).copied())
        .unwrap_or(Mat4::IDENTITY);
    skin_matrices_with_worlds(skin, &worlds, mesh_world)
}

/// Maximum frame dt fed into [`step_pie`]'s accumulator, in
/// seconds. Larger frame times are clamped (the excess is dropped,
/// not simulated later), bounding catch-up work after a stall.
pub const PIE_MAX_FRAME_DT: f32 = 0.25;

/// Maximum fixed physics steps [`step_pie`] runs per call (the
/// spiral-of-death guard): at [`dabi_physics::FIXED_DT`] = 1/60 s
/// that is ~83 ms of simulation per call. Leftover accumulator
/// time past the cap is retained for the next call (see
/// [`PieWorld::step_pie`]).
pub const PIE_MAX_FIXED_STEPS: usize = 5;

/// Settled chassis-centre height above flat ground for the default
/// [`dabi_physics::VehicleSpec`] (derived in
/// `crates/dabi_physics/tests/vehicle.rs`:
/// `rest - g / (4 * stiffness) + wheel_radius - wheel_offset_y`
/// `= 0.5 - 9.81 / 80 + 0.35 + 0.3 ~= 1.0274` m). PIE vehicle spawns
/// use this plus [`PIE_VEHICLE_SPAWN_DROP_M`] above the PIE ground
/// top.
pub const PIE_VEHICLE_REST_HEIGHT_M: f32 = 1.0274;

/// Extra drop above rest height at PIE vehicle spawn (meters), so
/// the chassis settles onto its suspension instead of spawning
/// interpenetrating the ground (mirrors the physics vehicle tests).
pub const PIE_VEHICLE_SPAWN_DROP_M: f32 = 0.5;

/// Map one frame of held PIE driving keys to
/// [`dabi_physics::VehicleControls`] (the pure mapping the
/// Viewport tab's egui key poll uses every frame while PIE runs,
/// mirroring `samples/vehicle_drive`'s `dabi_input` wiring):
/// `w` throttle `+1`, `s` throttle `-1` (both cancel to `0`),
/// `a` steer `+1` (left at identity heading — the facade sign,
/// `VehicleControls.steer = +1` is full lock left), `d` steer
/// `-1` (both cancel), `space` brake `1`. Pure; unit-tested.
#[must_use]
#[allow(clippy::fn_params_excessive_bools)] // one bool per driving key (w/a/s/d/space), by design
pub fn vehicle_controls_from_keys(
    w: bool,
    a: bool,
    s: bool,
    d: bool,
    space: bool,
) -> dabi_physics::VehicleControls {
    dabi_physics::VehicleControls {
        throttle: if w && !s {
            1.0
        } else if s && !w {
            -1.0
        } else {
            0.0
        },
        steer: if a && !d {
            1.0
        } else if d && !a {
            -1.0
        } else {
            0.0
        },
        brake: if space { 1.0 } else { 0.0 },
    }
}

/// One isolated PIE (Play-In-Editor) physics session (spec §5):
/// a cloned runtime world holding an ECS [`dabi_ecs::World`], a
/// `dabi_physics` world, and the single mesh entity they share.
///
/// Ownership: this type lives in the **host** (`main.rs`'s inner
/// struct), not in [`EditorState`] — `dabi_physics::PhysicsWorld`
/// is not `Clone`. UI state
/// (`pie_active` / request flags / `pie_error`) lives in
/// `EditorState`; [`handle_pie_requests`] keeps the two in sync.
///
/// Clone/discard semantics: the world is built from the loaded
/// scene by [`build_pie`] (a snapshot — later scene edits never
/// leak into it) and simply dropped on Stop, discarding every PIE
/// mutation. The canonical scene is never written by PIE.
pub struct PieWorld {
    /// Isolated ECS world of the PIE session: one entity (plus its
    /// components) per simulated mesh in v1.
    pub ecs: dabi_ecs::World,
    /// Isolated physics world (ground + mesh proxy bodies).
    pub physics: dabi_physics::PhysicsWorld,
    /// Scene node index the viewport mesh is bound to (the first
    /// node referencing `loaded.mesh_index`, see [`find_mesh_node`]).
    pub mesh_node: usize,
    /// ECS entity carrying `Transform3` + `PhysicsBody` for the
    /// simulated mesh (kept in sync by `PhysicsWorld::sync_to_ecs`).
    pub mesh_entity: dabi_ecs::Entity,
    /// Fixed-step accumulator in seconds (see [`step_pie`]).
    pub accumulator: f32,
    /// Per-entity Luau script session for this PIE run (see
    /// [`PieScriptSession`]): `Some` only when the editor had
    /// attachments at PIE start ([`EditorState::script_attachments`]);
    /// `None` keeps PIE behaviour bit-identical to the pre-script
    /// world. Lives in the PIE clone like the physics world, so
    /// Stop drops it with every scripted transform — script writes
    /// never touch the canonical scene, the undo journal, or any
    /// persisted file.
    pub pie_scripts: Option<PieScriptSession>,
    /// Live PIE vehicle (see [`PieWorld::spawn_vehicle_on_pie`]):
    /// `Some` only between a spawn and a remove/stop in this PIE
    /// session. Session state like the scripts above — dropping
    /// the `PieWorld` on Stop discards it with everything else;
    /// it is **not** persisted in scene v1.
    pub vehicle: Option<dabi_physics::VehicleId>,
    /// Desired inputs for [`Self::vehicle`], applied by
    /// [`Self::step_pie`] via
    /// `PhysicsWorld::set_vehicle_controls` immediately before
    /// each fixed physics step. The windowed flow writes it from
    /// [`EditorState::pie_vehicle_controls`] in
    /// [`handle_pie_requests`]; headless tests may set it
    /// directly and step without an intervening
    /// `handle_pie_requests` call.
    pub vehicle_controls: dabi_physics::VehicleControls,
    /// World-space Y of the PIE ground's top face, recorded by
    /// [`build_pie`] (the mesh world-bounds minimum Y — see its
    /// ground snap). Vehicle spawns sit
    /// [`PIE_VEHICLE_REST_HEIGHT_M`] + [`PIE_VEHICLE_SPAWN_DROP_M`]
    /// above it.
    pub ground_top_y: f32,
    /// World-space X/Z lane [`Self::spawn_vehicle_on_pie`] spawns
    /// at: the PIE ground centre offset in `+X` by the mesh ball
    /// radius + 3 m (capped at 40 m so the lane stays on the
    /// 50 m-half-extent ground), so the vehicle never lands on
    /// the falling mesh proxy ball sharing the ground centre.
    pub vehicle_spawn_xz: [f32; 2],
    /// Whether the PIE ground body is known present. [`build_pie`]
    /// always spawns it (so this is `true` for every built world);
    /// the vehicle-spawn path checks it flag-style and only adds
    /// its own large static ground (top at `y = 0`, mirroring the
    /// physics vehicle tests) for a hand-built groundless world,
    /// so a double spawn never duplicates the ground.
    pub vehicle_ground_ensured: bool,
}

/// Build an isolated PIE world from the loaded scene (v1: the
/// viewport mesh node only, with a ball proxy collider).
///
/// Steps:
/// - Find the mesh node via [`find_mesh_node`]; when no node
///   references `loaded.mesh_index` this errors with exactly
///   `"no node references the viewport mesh"` (the viewport itself
///   falls back to mesh-local fitting in that case, but there is no
///   node to simulate).
/// - Decompose the node's world matrix
///   ([`node_world_matrix`]) with glam's
///   `Mat4::to_scale_rotation_translation` (verified via
///   `dabi_math`'s re-export of glam 0.34: returns `(Vec3 scale,
///   Quat rotation, Vec3 translation)`). The rotation becomes the
///   body orientation; the decomposed scale/translation are not
///   used for the spawn (see the bounds-centre spawn below).
/// - Spawn a **dynamic ball** proxy: radius
///   `0.5 * max_extent` of the mesh's *world* bounds
///   ([`world_bounds`]), centred at the world bounds centre
///   (X/Z centre and Y centre) — a documented v1 proxy. A
///   zero/non-finite world extent errors (there is no ball to
///   spawn).
/// - Spawn a **static ground** cuboid, half-extents
///   `(50, 1, 50)`, centred under the world bounds in X/Z with its
///   top face exactly at the world bounds' minimum Y
///   (`centre_y = min_y - 1.0`). This documented v1 ground snap
///   means a mesh whose ball bottom starts at its lowest bound
///   point (the common centred-mesh case) begins already resting.
/// - Spawn one ECS entity with
///   `Transform3 { translation: bounds centre, rotation: world
///   rotation, scale: Vec3::ONE }` (v1: the ball has no scale, so
///   the entity starts unit-scale — hierarchy scale is flattened
///   away) and `PhysicsBody` for the ball.
///
/// The scene is only read. Errors are strings: the exact
/// no-mesh-node text above, or a prefixed spawn/insert failure
/// (non-finite scene transforms, degenerate shapes).
pub fn build_pie(scene: &CanonicalScene, loaded: &LoadedScene) -> Result<PieWorld, String> {
    let Some(mesh_node) = find_mesh_node(scene, loaded.mesh_index) else {
        return Err("no node references the viewport mesh".to_owned());
    };
    let world = node_world_matrix(scene, mesh_node);
    let (_scale, rotation, _translation) = world.to_scale_rotation_translation();
    let (world_min, world_max) = world_bounds(loaded.viewport_mesh(), world);
    let extent = Vec3::from(world_max) - Vec3::from(world_min);
    let max_extent = extent.x.max(extent.y).max(extent.z);
    if !max_extent.is_finite() || max_extent <= 0.0 {
        return Err("viewport mesh has zero world extent".to_owned());
    }
    let radius = 0.5 * max_extent;
    let centre = Vec3::from(world_min).lerp(Vec3::from(world_max), 0.5);

    let mut physics = dabi_physics::PhysicsWorld::new();
    physics
        .spawn_body(&dabi_physics::BodyDesc {
            position: [
                f32::midpoint(world_min[0], world_max[0]),
                world_min[1] - 1.0,
                f32::midpoint(world_min[2], world_max[2]),
            ],
            kind: dabi_physics::BodyKind::Static,
            shape: dabi_physics::ColliderShape::Cuboid {
                half_extents: [50.0, 1.0, 50.0],
            },
            ..Default::default()
        })
        .map_err(|error| format!("PIE ground spawn failed: {error}"))?;
    let body_id = physics
        .spawn_body(&dabi_physics::BodyDesc {
            position: centre.to_array(),
            rotation_xyzw: rotation.to_array(),
            kind: dabi_physics::BodyKind::Dynamic,
            shape: dabi_physics::ColliderShape::Ball { radius },
            ..Default::default()
        })
        .map_err(|error| format!("PIE mesh body spawn failed: {error}"))?;

    let mut ecs = dabi_ecs::World::new();
    let mesh_entity = ecs.spawn();
    ecs.insert(
        mesh_entity,
        Transform3 {
            translation: centre,
            rotation,
            scale: Vec3::ONE,
        },
    )
    .map_err(|error| format!("PIE transform insert failed: {error}"))?;
    ecs.insert(mesh_entity, dabi_physics::PhysicsBody { id: body_id })
        .map_err(|error| format!("PIE body insert failed: {error}"))?;

    Ok(PieWorld {
        ecs,
        physics,
        mesh_node,
        mesh_entity,
        accumulator: 0.0,
        pie_scripts: None,
        vehicle: None,
        vehicle_controls: dabi_physics::VehicleControls::default(),
        // The ground spawned above: top face at the world-bounds
        // minimum Y, centred under the bounds in X/Z.
        ground_top_y: world_min[1],
        vehicle_spawn_xz: [
            f32::midpoint(world_min[0], world_max[0]) + (radius + 3.0).min(40.0),
            f32::midpoint(world_min[2], world_max[2]),
        ],
        vehicle_ground_ensured: true,
    })
}

impl PieWorld {
    /// Advance PIE physics by `dt` seconds of wall/frame time using
    /// a fixed-step accumulator (the `dabi_physics` facade only
    /// steps at [`dabi_physics::FIXED_DT`]):
    ///
    /// - `dt` is sanitized first: non-finite values contribute `0`,
    ///   finite values are clamped into `0.0..=PIE_MAX_FRAME_DT`
    ///   (0.25 s), then added to `self.accumulator`.
    /// - While the accumulator holds a full fixed step and fewer
    ///   than [`PIE_MAX_FIXED_STEPS`] (5) steps ran this call, step
    ///   once and subtract the step. Leftover accumulator time past
    ///   the 5-step cap is **retained** for the next call (the bar
    ///   against a spiral of death is the per-call cap plus the
    ///   0.25 s dt clamp, bounding each call's work).
    /// - If at least one step ran, the ECS tick advances once for
    ///   this call (frame-granular change stamps), then
    ///   `sync_to_ecs` copies body poses into the ECS `Transform3`s
    ///   — on every call, stepped or not, per the facade contract.
    ///
    /// Animation playback is independent: this never touches the
    /// transport, so a playing clip keeps sampling while physics
    /// steps (the mesh node's world is overridden by the PIE
    /// world in the viewport while joints keep the clip pose —
    /// see [`pie_viewport_mvp_posed`]).
    pub fn step_pie(&mut self, dt: f32) {
        let dt = if dt.is_finite() {
            dt.clamp(0.0, PIE_MAX_FRAME_DT)
        } else {
            0.0
        };
        self.accumulator += dt;
        let mut steps = 0_usize;
        while self.accumulator >= dabi_physics::FIXED_DT && steps < PIE_MAX_FIXED_STEPS {
            // Vehicle first, before the step: the facade applies
            // stored controls inside `step_fixed`
            // (`update_vehicles` runs before the pipeline step),
            // so `set_vehicle_controls` must land before each
            // `step_fixed` to take effect on that step (the same
            // order the physics vehicle tests drive in). A stale
            // id (chassis cascaded away) clears the session
            // vehicle instead of erroring the step.
            if let Some(vehicle) = self.vehicle
                && self
                    .physics
                    .set_vehicle_controls(vehicle, self.vehicle_controls)
                    .is_err()
            {
                self.vehicle = None;
                self.vehicle_controls = dabi_physics::VehicleControls::default();
            }
            self.physics.step_fixed();
            self.accumulator -= dabi_physics::FIXED_DT;
            steps += 1;
        }
        if steps > 0 {
            self.ecs.advance_tick();
        }
        self.physics.sync_to_ecs(&mut self.ecs);
        // PIE scripts tick once per fixed physics step actually run
        // above (scripted time == simulated time; see
        // [`PieScriptSession`]). No steps ran (sub-step frame dt
        // retained in the accumulator) means no script calls this
        // frame — the accumulator keeps the time for the next call.
        // Tick order per fixed step is therefore: vehicle controls
        // are set, then the physics step (including the vehicle
        // controller) runs, then scripts tick — vehicles are not
        // script-attached nodes in v1, so the two never interact
        // beyond sharing the stepped world.
        if steps > 0
            && let Some(session) = self.pie_scripts.as_mut()
        {
            for _ in 0..steps {
                session.tick(dabi_physics::FIXED_DT);
            }
        }
    }

    /// World matrix of the PIE mesh entity, from its ECS
    /// `Transform3` (identity fallback when the component is
    /// missing — defensive, same style as the viewport fit
    /// fallbacks; a world built by [`build_pie`] always carries
    /// it).
    #[must_use]
    pub fn pie_mesh_world(&self) -> Mat4 {
        self.ecs
            .get::<Transform3>(self.mesh_entity)
            .map_or(Mat4::IDENTITY, Transform3::to_matrix)
    }

    /// Spawn the PIE vehicle (default
    /// [`dabi_physics::VehicleSpec`]) in this session, replacing
    /// any live vehicle (the old one is removed first, so the
    /// session never holds two). The chassis spawns at
    /// [`Self::vehicle_spawn_xz`] (the ground-centre lane offset
    /// clear of the mesh proxy ball), hovering
    /// [`PIE_VEHICLE_REST_HEIGHT_M`] + [`PIE_VEHICLE_SPAWN_DROP_M`]
    /// above [`Self::ground_top_y`], identity heading (forward
    /// `-Z`), zero controls. [`build_pie`] already spawns the PIE
    /// ground this sits over; for a hand-built world without one
    /// ([`Self::vehicle_ground_ensured`] false) this adds one
    /// large static ground with its top at `y = 0` (mirroring the
    /// physics vehicle tests) and records it, flag-style, so a
    /// repeated spawn never duplicates it. Session state only:
    /// dropping the `PieWorld` on Stop discards the vehicle, and
    /// nothing here touches the canonical scene.
    ///
    /// # Errors
    /// Returns the facade spawn failure as a prefixed string
    /// (nothing is left spawned on error; a replaced vehicle is
    /// still removed, per the replace-first contract above).
    pub fn spawn_vehicle_on_pie(&mut self) -> Result<dabi_physics::VehicleId, String> {
        // Replace-first: a live session vehicle goes away before
        // the new spawn, whatever the outcome below.
        let _ = self.remove_vehicle_from_pie();
        if !self.vehicle_ground_ensured {
            self.physics
                .spawn_body(&dabi_physics::BodyDesc {
                    position: [self.vehicle_spawn_xz[0], -1.0, self.vehicle_spawn_xz[1]],
                    kind: dabi_physics::BodyKind::Static,
                    shape: dabi_physics::ColliderShape::Cuboid {
                        half_extents: [100.0, 1.0, 100.0],
                    },
                    ..Default::default()
                })
                .map_err(|error| format!("PIE vehicle ground spawn failed: {error}"))?;
            self.ground_top_y = 0.0;
            self.vehicle_ground_ensured = true;
        }
        let spec = dabi_physics::VehicleSpec {
            position: [
                self.vehicle_spawn_xz[0],
                self.ground_top_y + PIE_VEHICLE_REST_HEIGHT_M + PIE_VEHICLE_SPAWN_DROP_M,
                self.vehicle_spawn_xz[1],
            ],
            ..Default::default()
        };
        let vehicle = self
            .physics
            .spawn_vehicle(&spec)
            .map_err(|error| format!("PIE vehicle spawn failed: {error}"))?;
        self.vehicle = Some(vehicle);
        self.vehicle_controls = dabi_physics::VehicleControls::default();
        Ok(vehicle)
    }

    /// Remove the live PIE vehicle (and its chassis body),
    /// clearing the session controls. Returns `true` when a
    /// session vehicle was present (even if the facade had
    /// already cascaded it away — the session state is cleared
    /// either way), `false` when none was live.
    pub fn remove_vehicle_from_pie(&mut self) -> bool {
        let Some(vehicle) = self.vehicle.take() else {
            return false;
        };
        self.vehicle_controls = dabi_physics::VehicleControls::default();
        let _removed = self.physics.remove_vehicle(vehicle);
        true
    }
}

/// Free-function form of [`PieWorld::step_pie`] (kept for callers
/// that already hold a `&mut PieWorld` variable).
pub fn step_pie(pie: &mut PieWorld, dt: f32) {
    pie.step_pie(dt);
}

/// Free-function form of [`PieWorld::pie_mesh_world`].
#[must_use]
pub fn pie_mesh_world(pie: &PieWorld) -> Mat4 {
    pie.pie_mesh_world()
}

/// World matrix for the PIE vehicle draw in
/// [`pie_viewport_mesh_draws`]: the chassis pose (position +
/// rotation from the physics facade) composed with a scale that
/// resizes the primary mesh's bounds to the default vehicle
/// chassis extents, centred on the chassis origin. The vehicle
/// has no document node (the `PieWorld` holds no scene clone to
/// add one to — it owns only the ECS/physics worlds and node
/// indices, and the canonical scene the host passes in must
/// never be mutated by PIE), so option (b) of the vehicle slice:
/// an extra draw appended by `pie_viewport_mesh_draws` reusing
/// the primary mesh as a rescaled proxy. `None` when no vehicle
/// is live or its chassis/mesh cannot be read (defensive).
fn pie_vehicle_draw_world(
    pie: &PieWorld,
    scene: &CanonicalScene,
    loaded: &LoadedScene,
) -> Option<Mat4> {
    let vehicle = pie.vehicle?;
    let body = pie.physics.vehicle_body(vehicle).ok()?;
    let position = pie.physics.body_position(body).ok()?;
    let rotation = pie.physics.body_rotation_xyzw(body).ok()?;
    let mesh = scene.meshes.get(loaded.mesh_index)?;
    let chassis = Transform3 {
        translation: Vec3::from(position),
        rotation: Quat::from_xyzw(rotation[0], rotation[1], rotation[2], rotation[3]),
        scale: Vec3::ONE,
    }
    .to_matrix();
    let bounds_min = Vec3::from(mesh.bounds_min);
    let bounds_max = Vec3::from(mesh.bounds_max);
    let extent = bounds_max - bounds_min;
    let target = Vec3::from(dabi_physics::VehicleSpec::default().chassis_half_extents) * 2.0;
    let scale_component = |extent: f32, target: f32| {
        if extent.is_finite() && extent > f32::EPSILON && target.is_finite() && target > 0.0 {
            target / extent
        } else {
            1.0
        }
    };
    let scale = Vec3::new(
        scale_component(extent.x, target.x),
        scale_component(extent.y, target.y),
        scale_component(extent.z, target.z),
    );
    let centre = (bounds_min + bounds_max) * 0.5;
    Some(chassis * Mat4::from_scale(scale) * Mat4::from_translation(-centre))
}

/// Viewport MVP for PIE playback with an optional animation pose,
/// plus skin matrices when the viewport mesh is skinned (`Some`
/// exactly when the PIE node's stored `node.skin` resolves), with
/// the mesh node's world overridden by the PIE entity's world.
/// (This combined doc heads [`pie_viewport_mesh_draws`]; the
/// single-mesh [`pie_viewport_mvp_posed`] below delegates to it.)
///
/// - `mvp = orbit_fit(world_bounds(mesh, pie_world)) * pie_world`
///   (via `orbit_mvp_bounds`; fit centre/scale follow the
///   simulated bounds, so a falling mesh stays framed). The
///   `pie_world` factor at the head of the MVP is the rigid model
///   transform the skinning below is composed *under*.
///   **Decision (freeze-fit slice):** this path takes no
///   `camera_target` — the PIE fit always centres the PIE bounds
///   midpoint, tracking the simulated subject, even when the
///   static viewport has a frozen target. PIE stop clears the
///   frozen target (see [`handle_pie_requests`]) so the static
///   view re-centres afterwards.
/// - Skin matrices are
///   `skin_matrices(scene, skins[node.skin], pose_locals, static_mesh_world)`
///   whenever the mesh has skinning data and the node's skin
///   resolves: `pose_locals` are the clip
///   pose at `time` ([`posed_local_matrices`], static locals when
///   `clip` is `None`), while the normalization reference is the
///   **static** (unposed) mesh-node world
///   (`world_from_locals(static_locals, mesh_node)`, identity when
///   no node references the mesh).
///
/// Algebra (shader: `clip = mvp · Σ wᵢ·skinᵢ · v`): the world
/// point is `pie_world · static_mesh_world⁻¹ · joint_world(pose) ·
/// IBM · v`, so the PIE rigid delta actually moves skinned
/// vertices. (Normalizing by `pie_world` instead — the pre-fix
/// composition — cancelled it exactly:
/// `pie_world · pie_world⁻¹ · joint · IBM`.) At rest
/// (`pie_world == static_mesh_world`) the composition reduces to
/// `joint_world(pose) · IBM · v`, exactly the static posed path's
/// pre-fit result (`posed_mesh_world · posed_mesh_world⁻¹ · …`),
/// and with `clip == None` the skin matrices are the static
/// path's, bit for bit.
///
/// Remaining v1 limits: the PIE rigid body is the mesh node only
/// (one ball proxy from [`build_pie`]; joints keep their clip
/// pose and are not simulated), the fit uses the unposed mesh
/// bounds through `pie_world`, and each mesh's skin is its node's
/// stored `node.skin` (no first-skin fallback).
///
/// `aspect` is width/height and must be positive/finite (as in
/// [`orbit_mvp`]).
/// All PIE viewport draws (multi-mesh slice): like
/// [`viewport_mesh_worlds`], but the PIE mesh node's world is
/// overridden by the simulated [`PieWorld::pie_mesh_world`] (its
/// skin, resolved from that node's `NodeData::skin`, is normalized
/// by the STATIC world of that node — the E12 composition in
/// [`pie_viewport_mvp_posed`]'s docs — while joint pose locals still
/// come from `clip`/`time`); every other mesh node keeps its
/// posed/static world and its own node-resolved skin. The single
/// orbit fit covers the union of all entries' bounds (the PIE
/// entry's bounds through `pie_world`) and ignores
/// [`EditorState::camera_target`] exactly as the single-mesh PIE fit
/// did. Single-mesh scenes reduce bit-identically to the old
/// `pie_viewport_mvp_posed` formula (union of one).
///
/// When a PIE vehicle is live ([`PieWorld::vehicle`]), one extra
/// entry is appended: the primary mesh rescaled to the chassis
/// extents at the chassis pose, `node_index: None`, and the fit
/// is recomputed over the union including it (see
/// `pie_vehicle_draw_world` for why there is no document node).
///
/// `aspect` is width/height and must be positive/finite (as in
/// [`pie_viewport_mvp_posed`]).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn pie_viewport_mesh_draws(
    scene: &CanonicalScene,
    loaded: &LoadedScene,
    pie: &PieWorld,
    clip: Option<&AnimClip>,
    time: f32,
    yaw: f32,
    pitch: f32,
    aspect: f32,
) -> Vec<MeshDraw> {
    let static_locals: Vec<Mat4> = scene.nodes.iter().map(node_local_matrix).collect();
    let pose_locals: Vec<Mat4> = match clip {
        Some(clip) => posed_local_matrices(scene, clip, time),
        None => static_locals.clone(),
    };
    // PIE scripts: a scripted node's local is its current
    // script-written TRS from the PIE session clone (see
    // [`PieScriptSession`]); the canonical scene is never written.
    // A scripted node's clip pose is overridden for that node in
    // v1 (script TRS wins over the posed local). The physics mesh
    // node's world override inside `compute_mesh_draws` still
    // wins for `pie.mesh_node` itself (physics body > script).
    let mut pose_locals = pose_locals;
    if let Some(session) = &pie.pie_scripts {
        for (node_index, trs) in &session.node_trs {
            if let Some(local) = pose_locals.get_mut(*node_index) {
                *local = trs.to_local_matrix();
            }
        }
    }
    let mut draws = compute_mesh_draws(
        scene,
        loaded,
        &pose_locals,
        Some(&static_locals),
        Some((pie.mesh_node, pie.pie_mesh_world())),
        None,
        yaw,
        pitch,
        aspect,
    );
    // PIE vehicle (v1): an extra draw appended after the document
    // entries — the primary mesh rescaled to the chassis extents
    // at the chassis pose (see `pie_vehicle_draw_world`), with
    // `node_index: None` marking it as not a document node (the
    // canonical scene is never mutated; the `PieWorld` holds no
    // scene clone to add a node to). It is appended last so the
    // legacy single-mesh delegation above still finds the
    // document primary entry first. The one orbit fit is then
    // recomputed over the union including the vehicle, so a
    // driving vehicle stays framed (and every draw's
    // `mvp == fit_mvp * world` identity is preserved).
    if let Some(world) = pie_vehicle_draw_world(pie, scene, loaded) {
        let fit = draws.first().map_or_else(
            || orbit_mvp_bounds_centered([0.0; 3], [0.0; 3], [0.0; 3], yaw, pitch, aspect),
            |draw| draw.fit_mvp,
        );
        draws.push(MeshDraw {
            mesh_index: loaded.mesh_index,
            node_index: None,
            world,
            mvp: fit * world,
            fit_mvp: fit,
            skin: None,
            base_color: mesh_draw_base_color(scene, loaded, loaded.mesh_index),
        });
        let mut union_min = [f32::INFINITY; 3];
        let mut union_max = [f32::NEG_INFINITY; 3];
        for draw in &draws {
            if let Some(mesh) = scene.meshes.get(draw.mesh_index) {
                let (min, max) = world_bounds(mesh, draw.world);
                for axis in 0..3 {
                    union_min[axis] = union_min[axis].min(min[axis]);
                    union_max[axis] = union_max[axis].max(max[axis]);
                }
            }
        }
        if union_min.iter().all(|value| value.is_finite())
            && union_max.iter().all(|value| value.is_finite())
        {
            let centre = effective_fit_centre(union_min, union_max, None);
            let fit = orbit_mvp_bounds_centered(union_min, union_max, centre, yaw, pitch, aspect);
            for draw in &mut draws {
                draw.fit_mvp = fit;
                draw.mvp = fit * draw.world;
            }
        }
    }
    draws
}

/// Single-mesh PIE viewport MVP + skin matrices (legacy signature):
/// delegates to [`pie_viewport_mesh_draws`] and returns the primary
/// mesh's entry. See that function's docs (and the combined PIE
/// composition docs above it) for the algebra and limits.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn pie_viewport_mvp_posed(
    scene: &CanonicalScene,
    loaded: &LoadedScene,
    pie: &PieWorld,
    clip: Option<&AnimClip>,
    time: f32,
    yaw: f32,
    pitch: f32,
    aspect: f32,
) -> (Mat4, Option<Vec<Mat4>>) {
    // Multi-mesh delegation (minimal breakage): the primary mesh's
    // entry from `pie_viewport_mesh_draws`. Single-mesh scenes are
    // bit-identical to the pre-multi formula (including the static-
    // world skin normalization, now keyed on the PIE node's own
    // `node.skin`); multi-mesh scenes fit the union and draw every
    // mesh through the batch path in the host.
    let draws = pie_viewport_mesh_draws(scene, loaded, pie, clip, time, yaw, pitch, aspect);
    draws
        .iter()
        .find(|draw| draw.mesh_index == loaded.mesh_index)
        .map_or_else(
            || {
                (
                    orbit_mvp_bounds([0.0; 3], [0.0; 3], yaw, pitch, aspect),
                    None,
                )
            },
            |draw| (draw.mvp, draw.skin.clone()),
        )
}

/// Viewport MVP for PIE playback, plus skin matrices when the
/// viewport mesh is skinned (`Some` exactly when
/// [`viewport_active_skin`] applies), with the mesh node's world
/// overridden by the PIE entity's world. The no-clip form of
/// [`pie_viewport_mvp_posed`]: joints render at bind pose
/// (static locals), normalized by the static mesh-node world so
/// the returned MVP's `pie_world` model factor moves skinned
/// vertices rigidly with the simulated body. Use
/// [`pie_viewport_mvp_posed`] to keep a playing clip's joint pose
/// during PIE.
///
/// `aspect` is width/height and must be positive/finite (as in
/// [`orbit_mvp`]).
#[must_use]
pub fn pie_viewport_mvp(
    scene: &CanonicalScene,
    loaded: &LoadedScene,
    pie: &PieWorld,
    yaw: f32,
    pitch: f32,
    aspect: f32,
) -> (Mat4, Option<Vec<Mat4>>) {
    pie_viewport_mvp_posed(scene, loaded, pie, None, 0.0, yaw, pitch, aspect)
}

/// Apply the Viewport tab's pending PIE requests to the host-owned
/// PIE slot — the host calls this once per frame at frame start,
/// applying the previous UI pass's flags (the buttons only set
/// flags on [`EditorState`], because the `PieWorld` lives
/// host-side; see [`PieWorld`] docs).
///
/// - **Stop wins:** with `pie_wants_stop` set (button, or
///   [`try_replace_model`] rejecting the old scene), the slot is
///   dropped — discarding every PIE edit, the canonical scene
///   untouched — `pie_active` and both request flags clear, any
///   `pie_error` clears, and the frozen fit centre clears
///   ([`EditorState::camera_target`] → `None`): PIE exits to the
///   static view, which re-centres via auto-fit instead of
///   orbiting around a centre frozen before the session.
/// - **Start:** with `pie_wants_start` set and no world yet, build
///   one from `loaded` via [`build_pie`]: success sets
///   `pie_active`, clears `pie_error`, and discards any in-progress
///   viewport Alt+drag session without recording (alt-drag is
///   ignored while PIE runs — see [`apply_viewport_drag`]);
///   failure (including
///   `loaded == None`, reported as `"no scene loaded"`) keeps the
///   slot empty, `pie_active` false, and records `pie_error`. A
///   start request while a world already exists is an idempotent
///   no-op that just re-asserts `pie_active`. Start leaves
///   `camera_target` unchanged: the PIE fit ignores it (it always
///   centres the PIE bounds — see [`pie_viewport_mvp_posed`]), and
///   the stop branch above decides the post-PIE static centre.
/// - **PIE scripts:** on a successful start, attached per-node
///   Luau scripts ([`EditorState::script_attachments`]) are loaded
///   into a [`PieScriptSession`] inside the new world (load/read
///   failures skip that script, record the first error, and PIE
///   still starts). Every call also surfaces the session's first
///   error into `pie_error` (first-error-wins) and drains its
///   `dabi.log` lines into [`EditorState::script_log_lines`].
///   Stop drops the session with the world (script transforms are
///   discarded with the clone; the canonical scene was never
///   written).
/// - **PIE vehicle:** pending spawn/remove flags
///   ([`EditorState::pie_vehicle_wants_spawn`] /
///   [`EditorState::pie_vehicle_wants_remove`]) apply to the live
///   world (remove first, then spawn, so a same-frame pair nets
///   spawned; a spawn replaces any live vehicle — see
///   [`PieWorld::spawn_vehicle_on_pie`]; a spawn failure records
///   `pie_error` first-error-wins). Every call then copies
///   [`EditorState::pie_vehicle_controls`] into the live vehicle
///   (the windowed host calls this at frame start, before stepping,
///   so keys polled in the previous UI pass drive the next step)
///   and re-syncs [`EditorState::pie_vehicle_live`]. Stop drops
///   the vehicle with the world and clears all vehicle flags,
///   controls, and the live mirror.
/// - Afterwards the invariant `pie_active == pie.is_some()` is
///   re-asserted, so an externally dropped world cannot leave the
///   UI claiming PIE is running.
pub fn handle_pie_requests(
    state: &mut EditorState,
    pie: &mut Option<PieWorld>,
    loaded: &Option<LoadedScene>,
) {
    if state.pie_wants_stop {
        state.pie_wants_stop = false;
        state.pie_wants_start = false;
        *pie = None;
        state.pie_active = false;
        state.pie_error = None;
        state.pie_vehicle_wants_spawn = false;
        state.pie_vehicle_wants_remove = false;
        state.pie_vehicle_live = false;
        state.pie_vehicle_controls = dabi_physics::VehicleControls::default();
        // Back to the static view: resume auto-fit (see the Stop
        // docs above) instead of keeping a pre-PIE frozen centre.
        state.camera_target = None;
        return;
    }
    if state.pie_wants_start {
        state.pie_wants_start = false;
        if pie.is_none() {
            match loaded.as_ref() {
                Some(loaded) => match build_pie(&loaded.scene, loaded) {
                    Ok(world) => {
                        *pie = Some(world);
                        // Load per-node Luau attachments into the
                        // PIE clone (skips failed scripts with a
                        // recorded first error; `None` when nothing
                        // is attached, preserving pre-script PIE).
                        if let Some(pie_world) = pie.as_mut() {
                            pie_world.pie_scripts =
                                PieScriptSession::start(&state.script_attachments, &loaded.scene);
                        }
                        state.pie_error = None;
                        state.pie_vehicle_live = false;
                        state.pie_vehicle_controls = dabi_physics::VehicleControls::default();
                        state.viewport_drag = None;
                        state.color_edit_session = None;
                        state.rotation_edit_session = None;
                        state.scale_edit_session = None;
                        state.override_edit_session = None;
                    }
                    Err(error) => {
                        state.pie_error = Some(error);
                    }
                },
                None => {
                    state.pie_error = Some("no scene loaded".to_owned());
                }
            }
        }
    }
    // Surface PIE-script outcome into editor state (frame-start
    // sync; the windowed host calls this once per frame): the
    // session's first error becomes `pie_error` (first-error-wins —
    // a start failure already recorded there is never overwritten)
    // and captured `dabi.log` lines join the script log buffer.
    if let Some(session) = pie
        .as_mut()
        .and_then(|pie_world| pie_world.pie_scripts.as_mut())
    {
        if state.pie_error.is_none()
            && let Some(error) = session.first_error()
        {
            state.pie_error = Some(format!("PIE script error: {error}"));
        }
        let logs = session.take_logs();
        if !logs.is_empty() {
            append_script_logs(state, logs);
        }
    }
    // PIE vehicle sync (see the PIE-vehicle bullet above): apply
    // pending spawn/remove flags to the live world, copy this
    // frame's desired controls in, and mirror liveness back for
    // the toolbar. With no world the flags simply clear.
    if let Some(pie_world) = pie.as_mut() {
        if state.pie_vehicle_wants_remove {
            state.pie_vehicle_wants_remove = false;
            pie_world.remove_vehicle_from_pie();
        }
        if state.pie_vehicle_wants_spawn {
            state.pie_vehicle_wants_spawn = false;
            if let Err(error) = pie_world.spawn_vehicle_on_pie()
                && state.pie_error.is_none()
            {
                state.pie_error = Some(error);
            }
        }
        if pie_world.vehicle.is_some() {
            pie_world.vehicle_controls = state.pie_vehicle_controls;
        }
        state.pie_vehicle_live = pie_world.vehicle.is_some();
    } else {
        state.pie_vehicle_wants_spawn = false;
        state.pie_vehicle_wants_remove = false;
        state.pie_vehicle_live = false;
    }
    state.pie_active = pie.is_some();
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

/// Scrub the transport to `t` seconds, clamped to
/// `[0.0, duration]` of the active clip (see [`active_clip`];
/// scrubbing clamps, it does not wrap — wrapping is
/// [`advance_playback`]'s loop behaviour). The `playing` flag is
/// preserved. A `NaN` `t` maps to `0.0`; `+inf`/`-inf` clamp to
/// the duration / `0.0`. A zero-, negative-, or `NaN`-duration
/// clip pins `time` to `0.0`. With no clips the state is left
/// untouched (mirroring [`advance_playback`]'s no-clip no-op).
pub fn set_anim_time(state: &mut EditorState, scene: &CanonicalScene, t: f32) {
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
    state.playback.time = if t.is_nan() {
        0.0
    } else {
        t.clamp(0.0, duration)
    };
}

/// A scene loaded for the editor: the full canonical scene (kept
/// whole so Hierarchy/Inspector operate on the real node tree, not a
/// discarded-mesh copy), the primary-mesh index the legacy
/// single-mesh helpers draw (the multi-mesh viewport draws every
/// mesh node; see [`viewport_mesh_worlds`]), and that mesh's
/// resolved base color.
#[derive(Debug, Clone)]
pub struct LoadedScene {
    /// The full imported scene (nodes, meshes, materials, …).
    pub scene: CanonicalScene,
    /// Index into `scene.meshes` of the primary mesh (always `0`
    /// from [`load_scene`] / [`load_scene_file`], which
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

/// The viewport draw color derived **live** from the scene: the
/// viewport mesh's (`scene.meshes[mesh_index]`) material
/// `base_color_factor` when that mesh has a material and the index
/// is in range, otherwise the cached [`LoadedScene::base_color`]
/// (resolved at load by `loaded_from_canonical`).
///
/// This is the E15 material-editing fix: the cached `base_color` is
/// frozen at load, so editing `scene.materials[m]` in the Inspector
/// would not change the viewport unless the draw path re-derives it.
/// The windowed host (`main.rs` refresh) and the headless-smoke
/// render helpers draw with this live value, so material edits show
/// immediately on the next refresh (the refresh condition keys on
/// [`viewport_material_color_bits`]).
#[must_use]
pub fn live_base_color(loaded: &LoadedScene) -> [f32; 4] {
    let Some(mesh) = loaded.scene.meshes.get(loaded.mesh_index) else {
        return loaded.base_color;
    };
    mesh.material
        .and_then(|index| loaded.scene.materials.get(index))
        .map_or(loaded.base_color, |material| material.base_color_factor)
}

/// Live PBR material parameters for one drawn mesh (the editor's
/// counterpart of `dabi_render::PbrMaterial` setup): factors resolved
/// **live** from `scene.materials[mesh.material]` plus the resolved
/// base-color texture index. The GPU texture itself is resolved
/// separately through [`MaterialTextureCache`] /
/// [`texture_for_index`] (texture upload needs a device); this type
/// is the pure-data half.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiveMaterialParams {
    /// Linear RGBA base-color factor (see
    /// `mesh_draw_base_color` for the fallback rule).
    pub base_color_factor: [f32; 4],
    /// Metallic factor from the material, else the canonical
    /// dielectric default `0.0`.
    pub metallic_factor: f32,
    /// Roughness factor from the material, else `1.0`.
    pub roughness_factor: f32,
    /// Index into `scene.textures` when the material binds a texture
    /// that exists; `None` when it binds none **or** the index is out
    /// of range (factor-only fallback, like the lambert path).
    pub texture_index: Option<usize>,
}

/// Resolve [`LiveMaterialParams`] for `mesh_index` live from `scene`
/// (same two-borrow pattern as [`viewport_mvp`]: `scene` must be
/// `loaded.scene`).
///
/// Resolution mirrors `mesh_draw_base_color` exactly for the
/// colour: the mesh's material factor when `mesh.material` resolves,
/// else the load-time cached [`LoadedScene::base_color`] for the
/// primary (`loaded.mesh_index`) mesh and opaque white otherwise.
/// Metallic/roughness come from the same material when it resolves,
/// else the canonical defaults (`0.0` / `1.0`). A bound texture index
/// resolves only when `scene.textures[index]` exists — an
/// out-of-bounds index yields `None` (factor-only), never a panic.
/// An out-of-range `mesh_index` defensively yields the primary-mesh
/// fallback colour with canonical factors and no texture.
#[must_use]
pub fn live_material_params(
    scene: &CanonicalScene,
    loaded: &LoadedScene,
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

/// Whole-frame draw-path selection (PBR wiring slice): `true` when
/// the **whole frame** may use the PBR pipeline, i.e. no draw's mesh
/// carries skinning data (`mesh.has_skinning()`).
///
/// The rule is deliberately whole-frame, not per-draw: the PBR
/// pipeline is non-skinned v1 (skinned PBR is deferred), and mixing
/// pipelines per draw in one target would need two clear/load
/// passes. So if *any* drawn mesh is skinned, the entire frame
/// takes the existing lambert(-lite)/skinned path (Fox stays
/// byte-identical), and only fully unskinned frames (Box,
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

/// In-session GPU cache of decoded base-color textures, keyed by
/// scene texture index: `Ok` is the uploaded texture, `Err` the
/// decode/upload failure text (cached so a broken texture is decoded
/// **once**, then falls back to factor-only shading — see
/// [`texture_for_index`]). Owned by the hosts (`main.rs` viewport
/// refresh / headless smoke), never by [`EditorState`]; the windowed
/// host clears it when the model generation changes (indices belong
/// to the old scene).
pub type MaterialTextureCache = HashMap<usize, Result<dabi_render::SpriteTexture, String>>;

/// Get-or-decode the GPU texture for `scene.textures[texture_index]`
/// in `cache` (see [`MaterialTextureCache`]), returning it when
/// usable.
///
/// Rules: a cache hit (success *or* failure) returns immediately
/// without calling `decode` again — a failed decode is attempted
/// exactly once per session. A miss decodes only
/// [`TextureSource::Embedded`] bytes (external textures are never
/// fetched: `None`, uncached); `decode` maps encoded bytes to
/// `(width, height, rgba8)` (production wiring passes
/// `dabi_cook::decode_rgba8`), then uploads via
/// `SpriteTexture::from_rgba8`. Decode/upload failures are cached
/// as `Err(..)` and yield `None` (factor-only fallback; the host
/// surfaces the first error into
/// [`EditorState::material_texture_error`]). An out-of-range index
/// yields `None` without caching.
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
            // Miss: only embedded bytes decode. Missing/external
            // textures leave the entry vacant (uncached `None`).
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

/// Union-fit centre for a draw batch: [`effective_fit_centre`] over
/// the union of every draw's world bounds (the centre
/// [`compute_mesh_draws`] fitted with), or the zero-bounds centre
/// for an empty batch.
fn draws_fit_centre(
    scene: &CanonicalScene,
    draws: &[MeshDraw],
    camera_target: Option<[f32; 3]>,
) -> [f32; 3] {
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
        effective_fit_centre(union_min, union_max, camera_target)
    } else {
        effective_fit_centre([0.0; 3], [0.0; 3], camera_target)
    }
}

/// Build the [`dabi_render::PbrMeshDraw`] batch for `draws` and hand
/// it to `render` (the PBR wiring slice's shared conversion for the
/// windowed refresh and the headless smoke): live material params
/// per mesh ([`live_material_params`]), textures resolved through
/// `cache` via [`texture_for_index`] with the production
/// `dabi_cook::decode_rgba8` decoder, world = each draw's `world`,
/// normal matrix = `dabi_render::normal_matrix(world)`, and one
/// camera position from [`orbit_camera_position`] over the union
/// fit centre (`draws_fit_centre` with `camera_target`).
///
/// The closure form exists because `PbrMeshDraw` borrows both the
/// scene meshes and the per-draw `PbrMaterial`s this helper builds:
/// the batch is only valid inside the call, so recording/rendering
/// happens in `render`. Callers gate on [`use_pbr`] first (a skinned
/// mesh anywhere means the lambert path, never this helper).
/// Draws whose mesh index is out of range are skipped (as in
/// [`render_mesh_draws`]).
#[allow(clippy::too_many_arguments)]
pub fn with_pbr_mesh_draws<R>(
    scene: &CanonicalScene,
    loaded: &LoadedScene,
    draws: &[MeshDraw],
    camera_target: Option<[f32; 3]>,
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
    // Populate the cache first (discarding the refs): the materials
    // below then borrow the finished cache immutably.
    for param in &params {
        if let Some(texture_index) = param.texture_index {
            let _ = texture_for_index(cache, scene, texture_index, device, queue, |bytes| {
                dabi_cook::decode_rgba8(bytes).map_err(|error| error.to_string())
            });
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
    let centre = draws_fit_centre(scene, draws, camera_target);
    let camera_position = orbit_camera_position(centre, yaw, pitch);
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

/// Bit-pattern snapshot of the viewport's live base color (see
/// [`live_base_color`]): the refresh-condition key the windowed host
/// stores as `viewport_last_material_color` and compares by exact
/// bits (so `NaN` components compare equal to themselves, like the
/// translation/world snapshots).
#[must_use]
pub fn viewport_material_color_bits(loaded: &LoadedScene) -> [u32; 4] {
    live_base_color(loaded).map(f32::to_bits)
}

/// Whether `previous` (the host's last-attempt
/// [`viewport_material_color_bits`] snapshot) still matches
/// `loaded`'s current live color. `None` (never attempted) never
/// matches, so the first frame always renders.
#[must_use]
pub fn material_color_bits_unchanged(previous: Option<[u32; 4]>, loaded: &LoadedScene) -> bool {
    previous == Some(viewport_material_color_bits(loaded))
}

/// Display label for a material's base-color texture binding:
/// `"Texture: <name> (#<idx>)"` when the material binds a texture
/// that exists in `scene.textures`, `"Texture: #<idx> (missing)"`
/// when the index is out of range, and `"Texture: none"` when the
/// material binds no texture (or the material itself is missing).
/// Read-only in v1: there is no texture-assignment UI.
#[must_use]
pub fn material_texture_label(scene: &CanonicalScene, material: usize) -> String {
    match scene
        .materials
        .get(material)
        .and_then(|mat| mat.base_color_texture)
    {
        None => "Texture: none".to_owned(),
        Some(index) => match scene.textures.get(index) {
            Some(texture) => format!("Texture: {} (#{index})", texture.name),
            None => format!("Texture: #{index} (missing)"),
        },
    }
}

/// Default undo/redo history bound (transactions retained on the
/// `dabi_commands::CommandJournal` undo stack): executing past it
/// evicts the oldest transaction. Spec §5 requires bounded
/// history; 50 is the v1 bound. (The journal's `limit == 0`
/// "unbounded" sentinel is never used by the editor.)
pub const DEFAULT_JOURNAL_LIMIT: usize = 50;

/// The document editor commands operate on: the single loaded
/// scene slot, owned as one concrete struct so it can be passed
/// to `dabi_commands::CommandJournal` as `&mut dyn Any` at every
/// execute/undo/redo call site. The host (`main.rs`'s inner
/// struct) and [`EditorViewer`] hold this instead of a raw
/// `Option<LoadedScene>`; scene code reaches the slot through
/// `document.loaded`.
#[derive(Debug, Clone, Default)]
pub struct SceneDocument {
    /// The loaded scene (`None` when no model is loaded).
    pub loaded: Option<LoadedScene>,
}

/// `DynCommand::name()` of the translation-edit command.
pub const SET_TRANSLATION_COMMAND_NAME: &str = "editor.set_translation";
/// `DynCommand::name()` of the whole-scene replacement command.
pub const REPLACE_SCENE_COMMAND_NAME: &str = "editor.replace_scene";
/// `DynCommand::name()` of the material-color edit command.
pub const SET_MATERIAL_COLOR_COMMAND_NAME: &str = "editor.set_material_color";
/// `DynCommand::name()` of the node-rotation edit command.
pub const SET_ROTATION_COMMAND_NAME: &str = "editor.set_rotation";
/// `DynCommand::name()` of the node-scale edit command.
pub const SET_SCALE_COMMAND_NAME: &str = "editor.set_scale";
/// `DynCommand::name()` of the prefab-instantiation command.
pub const INSTANTIATE_PREFAB_COMMAND_NAME: &str = "editor.instantiate_prefab";
/// `DynCommand::name()` of the prefab-override value edit command.
pub const SET_PREFAB_OVERRIDE_COMMAND_NAME: &str = "editor.set_prefab_override";
/// `DynCommand::name()` of the prefab-override append command.
pub const ADD_PREFAB_OVERRIDE_COMMAND_NAME: &str = "editor.add_prefab_override";
/// `DynCommand::name()` of the prefab-override removal command.
pub const REMOVE_PREFAB_OVERRIDE_COMMAND_NAME: &str = "editor.remove_prefab_override";

/// Minimum component the Inspector scale sliders *edit* to (v1
/// chosen bound: edits clamp to `0.01..=5.0`, avoiding a degenerate
/// zero matrix; an imported out-of-range component is preserved
/// until edited — see the crate docs).
pub const SCALE_EDIT_MIN: f32 = 0.01;
/// Maximum component the Inspector scale sliders *edit* to.
pub const SCALE_EDIT_MAX: f32 = 5.0;

/// YXZ Euler-degree `Quat::to_euler` extraction, verified present
/// in glam 0.34.3 (`src/f32/coresimd/quat.rs` `to_euler`, delegating
/// to `Mat3::from_quat(...).to_euler_angles(order)`); glam has no
/// `to_xyzw` in 0.34.3 — `[x, y, z, w]` comes from the public fields
/// / `to_array()` (documented "`[x, y, z, w]`").
///
/// Converts a quaternion stored as `[x, y, z, w]` (the
/// [`NodeData::rotation_xyzw`] layout) to YXZ Euler angles in
/// **degrees**, returned as `[x_degrees, y_degrees, z_degrees]`
/// (rotation about X / Y / Z respectively; internally
/// `Quat::from_euler(EulerRot::YXZ, y, x, z)` — the glam argument
/// order is axis order Y, X, Z).
///
/// Defensive normalization: any non-finite component, or a zero
/// quaternion, yields the documented identity Euler `[0.0, 0.0,
/// 0.0]` instead of NaNs. Other inputs are rescaled by their
/// largest component before normalizing, so huge-but-finite
/// components cannot overflow the length computation.
///
/// Euler limitations (v1, documented): extraction returns the
/// middle (pitch/X) angle in `[-90, 90]` and yaw/roll in
/// `[-180, 180]`, so very large axis angles come back as an
/// equivalent representation; at ±90° pitch (gimbal lock) yaw and
/// roll are not separately recoverable — the returned triple
/// reconstructs the same rotation (see the roundtrip tests) but
/// need not equal the triple that produced the quaternion. The
/// ±180° seam is likewise a slider jump (see the Inspector).
#[must_use]
pub fn quat_to_euler_degrees(q: [f32; 4]) -> [f32; 3] {
    if !q.iter().all(|component| component.is_finite()) {
        return [0.0, 0.0, 0.0];
    }
    let max_abs = q.iter().fold(0.0_f32, |acc, c| acc.max(c.abs()));
    if max_abs == 0.0 {
        return [0.0, 0.0, 0.0];
    }
    let scaled = [
        q[0] / max_abs,
        q[1] / max_abs,
        q[2] / max_abs,
        q[3] / max_abs,
    ];
    let quat = Quat::from_xyzw(scaled[0], scaled[1], scaled[2], scaled[3]).normalize();
    // glam returns (yaw_Y, pitch_X, roll_Z) for EulerRot::YXZ.
    let (yaw_y, pitch_x, roll_z) = quat.to_euler(EulerRot::YXZ);
    let to_degrees = 180.0 / core::f32::consts::PI;
    [
        pitch_x * to_degrees,
        yaw_y * to_degrees,
        roll_z * to_degrees,
    ]
}

/// Converts YXZ Euler angles in **degrees**,
/// `[x_degrees, y_degrees, z_degrees]`, to a quaternion stored as
/// `[x, y, z, w]` (see [`quat_to_euler_degrees`] for the convention
/// and its limitations). Delegates to
/// `Quat::from_euler(EulerRot::YXZ, y_rad, x_rad, z_rad)` (glam
/// 0.34.3, verified in the registry source) and reads back the
/// public `x`/`y`/`z`/`w` fields — glam 0.34.3 has no `to_xyzw`.
///
/// Defensive: a non-finite component is treated as `0.0` degrees
/// (mirroring `clamped_component`'s NaN rule) instead of
/// propagating NaNs into the scene.
#[must_use]
pub fn euler_degrees_to_quat(e: [f32; 3]) -> [f32; 4] {
    let degrees = e.map(|component| {
        if component.is_finite() {
            component
        } else {
            0.0
        }
    });
    let to_radians = core::f32::consts::PI / 180.0;
    let quat = Quat::from_euler(
        EulerRot::YXZ,
        degrees[1] * to_radians,
        degrees[0] * to_radians,
        degrees[2] * to_radians,
    );
    [quat.x, quat.y, quat.z, quat.w]
}

/// Shared tolerant node write for the editor node commands
/// (translation, rotation, scale): run `write` on
/// `nodes[node]` when a scene is loaded and the index resolves;
/// otherwise a no-op success (see the crate docs on the tolerant
/// editor commands). One helper so the three node commands cannot
/// drift apart on OOB/no-scene semantics.
fn with_node_mut(doc: &mut SceneDocument, node: usize, write: impl FnOnce(&mut NodeData)) {
    if let Some(node_data) = doc
        .loaded
        .as_mut()
        .and_then(|loaded| loaded.scene.nodes.get_mut(node))
    {
        write(node_data);
    }
}

/// Set `nodes[node].translation` to `value`, tolerantly: no scene
/// loaded or node out of range is a no-op (see the crate docs on
/// the tolerant translation command).
fn set_translation_value(doc: &mut SceneDocument, node: usize, value: [f32; 3]) {
    with_node_mut(doc, node, |node_data| {
        node_data.translation = value;
    });
}

/// Set `nodes[node].rotation_xyzw` to `value`, tolerantly (mirror
/// of [`set_translation_value`]).
fn set_rotation_value(doc: &mut SceneDocument, node: usize, value: [f32; 4]) {
    with_node_mut(doc, node, |node_data| {
        node_data.rotation_xyzw = value;
    });
}

/// Set `nodes[node].scale` to `value`, tolerantly (mirror of
/// [`set_translation_value`]).
fn set_scale_value(doc: &mut SceneDocument, node: usize, value: [f32; 3]) {
    with_node_mut(doc, node, |node_data| {
        node_data.scale = value;
    });
}

/// One node-translation edit (`editor.set_translation`): `apply`
/// writes `after`, `revert` writes `before` — both tolerantly
/// (a vanished scene/node is a no-op success, preserving the
/// pre-migration skip-and-move-on undo semantics; the journal
/// revision still bumps, see the crate docs).
#[derive(Debug, Clone, Copy)]
struct SetTranslationCommand {
    node: usize,
    before: [f32; 3],
    after: [f32; 3],
}

impl DynCommand for SetTranslationCommand {
    fn name(&self) -> &str {
        SET_TRANSLATION_COMMAND_NAME
    }

    fn apply(&mut self, doc: &mut dyn std::any::Any, ctx: &CommandContext) -> Result<(), String> {
        ctx.ensure_write().map_err(|error| error.to_string())?;
        let doc = doc_mut::<SceneDocument>(doc)?;
        set_translation_value(doc, self.node, self.after);
        Ok(())
    }

    fn revert(&mut self, doc: &mut dyn std::any::Any, ctx: &CommandContext) -> Result<(), String> {
        ctx.ensure_write().map_err(|error| error.to_string())?;
        let doc = doc_mut::<SceneDocument>(doc)?;
        set_translation_value(doc, self.node, self.before);
        Ok(())
    }
}

/// One node-rotation edit (`editor.set_rotation`, quaternion
/// `[x, y, z, w]`): `apply` writes `after`, `revert` writes
/// `before` — both tolerantly (a vanished scene/node is a no-op
/// success, exactly like [`SetTranslationCommand`]; the journal
/// revision still bumps).
#[derive(Debug, Clone, Copy)]
struct SetNodeRotationCommand {
    node: usize,
    before: [f32; 4],
    after: [f32; 4],
}

impl DynCommand for SetNodeRotationCommand {
    fn name(&self) -> &str {
        SET_ROTATION_COMMAND_NAME
    }

    fn apply(&mut self, doc: &mut dyn std::any::Any, ctx: &CommandContext) -> Result<(), String> {
        ctx.ensure_write().map_err(|error| error.to_string())?;
        let doc = doc_mut::<SceneDocument>(doc)?;
        set_rotation_value(doc, self.node, self.after);
        Ok(())
    }

    fn revert(&mut self, doc: &mut dyn std::any::Any, ctx: &CommandContext) -> Result<(), String> {
        ctx.ensure_write().map_err(|error| error.to_string())?;
        let doc = doc_mut::<SceneDocument>(doc)?;
        set_rotation_value(doc, self.node, self.before);
        Ok(())
    }
}

/// One node-scale edit (`editor.set_scale`): `apply` writes
/// `after`, `revert` writes `before` — both tolerantly (mirror of
/// [`SetNodeRotationCommand`]).
#[derive(Debug, Clone, Copy)]
struct SetNodeScaleCommand {
    node: usize,
    before: [f32; 3],
    after: [f32; 3],
}

impl DynCommand for SetNodeScaleCommand {
    fn name(&self) -> &str {
        SET_SCALE_COMMAND_NAME
    }

    fn apply(&mut self, doc: &mut dyn std::any::Any, ctx: &CommandContext) -> Result<(), String> {
        ctx.ensure_write().map_err(|error| error.to_string())?;
        let doc = doc_mut::<SceneDocument>(doc)?;
        set_scale_value(doc, self.node, self.after);
        Ok(())
    }

    fn revert(&mut self, doc: &mut dyn std::any::Any, ctx: &CommandContext) -> Result<(), String> {
        ctx.ensure_write().map_err(|error| error.to_string())?;
        let doc = doc_mut::<SceneDocument>(doc)?;
        set_scale_value(doc, self.node, self.before);
        Ok(())
    }
}

/// Set `materials[material].base_color_factor` to `value`,
/// tolerantly: no scene loaded or material out of range is a no-op
/// (mirrors [`set_translation_value`]; see the crate docs on the
/// tolerant editor commands).
fn set_material_color_value(doc: &mut SceneDocument, material: usize, value: [f32; 4]) {
    if let Some(mat) = doc
        .loaded
        .as_mut()
        .and_then(|loaded| loaded.scene.materials.get_mut(material))
    {
        mat.base_color_factor = value;
    }
}

/// One material-color edit (`editor.set_material_color`): `apply`
/// writes `after`, `revert` writes `before` — both tolerantly
/// (a vanished scene/material is a no-op success, exactly like
/// [`SetTranslationCommand`]; the journal revision still bumps).
#[derive(Debug, Clone, Copy)]
struct SetMaterialColorCommand {
    material: usize,
    before: [f32; 4],
    after: [f32; 4],
}

impl DynCommand for SetMaterialColorCommand {
    fn name(&self) -> &str {
        SET_MATERIAL_COLOR_COMMAND_NAME
    }

    fn apply(&mut self, doc: &mut dyn std::any::Any, ctx: &CommandContext) -> Result<(), String> {
        ctx.ensure_write().map_err(|error| error.to_string())?;
        let doc = doc_mut::<SceneDocument>(doc)?;
        set_material_color_value(doc, self.material, self.after);
        Ok(())
    }

    fn revert(&mut self, doc: &mut dyn std::any::Any, ctx: &CommandContext) -> Result<(), String> {
        ctx.ensure_write().map_err(|error| error.to_string())?;
        let doc = doc_mut::<SceneDocument>(doc)?;
        set_material_color_value(doc, self.material, self.before);
        Ok(())
    }
}

/// One whole-scene replacement (`editor.replace_scene`): `apply`
/// installs a clone of `after`, `revert` restores a clone of
/// `before` (`None` empties the slot). The journal owns the
/// snapshots; cloning per apply/redo replay is the documented
/// v1 cost (two retained snapshots per entry).
#[derive(Debug, Clone)]
struct ReplaceSceneCommand {
    before: Option<Box<LoadedScene>>,
    after: Box<LoadedScene>,
}

impl DynCommand for ReplaceSceneCommand {
    fn name(&self) -> &str {
        REPLACE_SCENE_COMMAND_NAME
    }

    fn apply(&mut self, doc: &mut dyn std::any::Any, ctx: &CommandContext) -> Result<(), String> {
        ctx.ensure_write().map_err(|error| error.to_string())?;
        let doc = doc_mut::<SceneDocument>(doc)?;
        doc.loaded = Some((*self.after).clone());
        Ok(())
    }

    fn revert(&mut self, doc: &mut dyn std::any::Any, ctx: &CommandContext) -> Result<(), String> {
        ctx.ensure_write().map_err(|error| error.to_string())?;
        let doc = doc_mut::<SceneDocument>(doc)?;
        doc.loaded = self.before.as_deref().cloned();
        Ok(())
    }
}

/// Scene vector lengths captured before an append-only mutation
/// (prefab instantiation): `revert` truncates every scene vector
/// back to these lengths — the documented exact inverse, since
/// instantiation only appends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SceneVecLens {
    nodes: usize,
    meshes: usize,
    materials: usize,
    textures: usize,
    animations: usize,
    skins: usize,
    audios: usize,
    bodies: usize,
    prefabs: usize,
}

impl SceneVecLens {
    fn of(scene: &CanonicalScene) -> Self {
        Self {
            nodes: scene.nodes.len(),
            meshes: scene.meshes.len(),
            materials: scene.materials.len(),
            textures: scene.textures.len(),
            animations: scene.animations.len(),
            skins: scene.skins.len(),
            audios: scene.audios.len(),
            bodies: scene.bodies.len(),
            prefabs: scene.prefabs.len(),
        }
    }

    fn truncate_scene(&self, scene: &mut CanonicalScene) {
        if scene.nodes.len() > self.nodes {
            scene.nodes.truncate(self.nodes);
        }
        if scene.meshes.len() > self.meshes {
            scene.meshes.truncate(self.meshes);
        }
        if scene.materials.len() > self.materials {
            scene.materials.truncate(self.materials);
        }
        if scene.textures.len() > self.textures {
            scene.textures.truncate(self.textures);
        }
        if scene.animations.len() > self.animations {
            scene.animations.truncate(self.animations);
        }
        if scene.skins.len() > self.skins {
            scene.skins.truncate(self.skins);
        }
        if scene.audios.len() > self.audios {
            scene.audios.truncate(self.audios);
        }
        if scene.bodies.len() > self.bodies {
            scene.bodies.truncate(self.bodies);
        }
        if scene.prefabs.len() > self.prefabs {
            scene.prefabs.truncate(self.prefabs);
        }
    }
}

/// One prefab instantiation (`editor.instantiate_prefab`): `apply`
/// appends the prefab via `dabi_scene::instantiate_prefab` (which
/// validates first, so a failure leaves the scene untouched),
/// `revert` truncates every scene vector back to `before_lens`
/// (the documented exact inverse of the append-only apply, the
/// prefabs vector included — a redo re-registers the prefab).
/// Unlike the tolerant TRS commands, apply *fails* with no scene
/// loaded or an invalid prefab; the journal then records nothing.
#[derive(Debug, Clone)]
struct InstantiatePrefabCommand {
    prefab: Box<PrefabData>,
    overrides: Vec<PrefabOverride>,
    before_lens: SceneVecLens,
}

impl DynCommand for InstantiatePrefabCommand {
    fn name(&self) -> &str {
        INSTANTIATE_PREFAB_COMMAND_NAME
    }

    fn apply(&mut self, doc: &mut dyn std::any::Any, ctx: &CommandContext) -> Result<(), String> {
        ctx.ensure_write().map_err(|error| error.to_string())?;
        let doc = doc_mut::<SceneDocument>(doc)?;
        let scene = &mut doc
            .loaded
            .as_mut()
            .ok_or_else(|| "no scene loaded".to_owned())?
            .scene;
        dabi_scene::instantiate_prefab(scene, &self.prefab, &self.overrides)?;
        Ok(())
    }

    fn revert(&mut self, doc: &mut dyn std::any::Any, ctx: &CommandContext) -> Result<(), String> {
        ctx.ensure_write().map_err(|error| error.to_string())?;
        let doc = doc_mut::<SceneDocument>(doc)?;
        if let Some(loaded) = doc.loaded.as_mut() {
            self.before_lens.truncate_scene(&mut loaded.scene);
        }
        Ok(())
    }
}

/// Resolve a prefab-override child-index `path` from instance root
/// `root` to the addressed node index: walk `children` lists by
/// position (the same addressing [`dabi_scene::instantiate_prefab`]
/// validates against the template — an empty path addresses the
/// root itself). `None` when the root or any step (child position
/// out of range, or a child index out of range in a malformed
/// scene) leaves the scene; callers treat that as a documented
/// no-op for the node write (the stored override entry still
/// updates — see `set_prefab_override_in_scene`).
#[must_use]
pub fn resolve_prefab_override_target(
    scene: &CanonicalScene,
    root: usize,
    path: &[usize],
) -> Option<usize> {
    let mut current = root;
    scene.nodes.get(current)?;
    for &step in path {
        let child = *scene.nodes.get(current)?.children.get(step)?;
        scene.nodes.get(child)?;
        current = child;
    }
    Some(current)
}

/// Child-index path from instance root `root` down to `node`
/// (positions in each parent's `children` list; empty when
/// `root == node`), or `None` when `node` is not reachable from
/// `root`, the root/node index is out of range, or the ancestor
/// walk cycles. The walk follows the **first-parent** map
/// ([`parent_map`]: the lowest-indexed parent listing a child
/// wins), consistent with the animation ancestor semantics, so a
/// child shared by several parents resolves only through its
/// first parent — `find_path_from_root(second_parent, shared)` is
/// `None` even though the second parent lists it. Pure; used by
/// the Inspector's "+ Translation override (selected node)" capture
/// and by [`find_prefab_instance_root`].
#[must_use]
pub fn find_path_from_root(scene: &CanonicalScene, root: usize, node: usize) -> Option<Vec<usize>> {
    if scene.nodes.get(root).is_none() || scene.nodes.get(node).is_none() {
        return None;
    }
    if root == node {
        return Some(Vec::new());
    }
    let parent_of = parent_map(scene);
    let mut reversed_steps: Vec<usize> = Vec::new();
    let mut visited: Vec<usize> = vec![node];
    let mut current = node;
    loop {
        let parent = parent_of.get(current).copied().flatten()?;
        let parent_node = scene.nodes.get(parent)?;
        let step = parent_node
            .children
            .iter()
            .position(|&child| child == current)?;
        reversed_steps.push(step);
        if parent == root {
            reversed_steps.reverse();
            return Some(reversed_steps);
        }
        if visited.contains(&parent) {
            return None;
        }
        visited.push(parent);
        current = parent;
    }
}

/// The prefab instance root governing `node`: the closest
/// ancestor-or-self with `prefab_source.is_some()` (closest =
/// shortest [`find_path_from_root`] path; ties go to the lowest
/// node index), returned with that path. `None` when `node` is out
/// of range or no instance root's first-parent subtree contains
/// it. Used by the Inspector's add-override capture so a selected
/// descendant attaches its override to the instance it visibly
/// belongs to.
#[must_use]
pub fn find_prefab_instance_root(
    scene: &CanonicalScene,
    node: usize,
) -> Option<(usize, Vec<usize>)> {
    scene.nodes.get(node)?;
    let mut best: Option<(usize, Vec<usize>)> = None;
    for (candidate, candidate_node) in scene.nodes.iter().enumerate() {
        if candidate_node.prefab_source.is_none() {
            continue;
        }
        if let Some(path) = find_path_from_root(scene, candidate, node) {
            let closer = match &best {
                None => true,
                Some((_, best_path)) => path.len() < best_path.len(),
            };
            if closer {
                best = Some((candidate, path));
            }
        }
    }
    best
}

/// Display label for an override `path`: `"(root)"` for the empty
/// path (the instance root itself), otherwise the child indices
/// joined with dots (`"1.0"`).
#[must_use]
pub fn prefab_override_path_label(path: &[usize]) -> String {
    if path.is_empty() {
        return "(root)".to_owned();
    }
    path.iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(".")
}

/// Display label for an override value's kind.
#[must_use]
pub fn prefab_override_kind_label(value: &PrefabOverrideValue) -> &'static str {
    match value {
        PrefabOverrideValue::Translation(_) => "Translation",
        PrefabOverrideValue::Rotation(_) => "Rotation",
        PrefabOverrideValue::Scale(_) => "Scale",
    }
}

/// Write one override `value` onto `node` by kind (the live-node
/// half of an override edit — mirrors the apply-layers step of
/// `dabi_scene::instantiate_prefab`).
fn apply_override_value_to_node(node: &mut NodeData, value: &PrefabOverrideValue) {
    match value {
        PrefabOverrideValue::Translation(translation) => node.translation = *translation,
        PrefabOverrideValue::Rotation(rotation) => node.rotation_xyzw = *rotation,
        PrefabOverrideValue::Scale(scale) => node.scale = *scale,
    }
}

/// Set `scene.nodes[root].prefab_overrides[index]` to `replacement`
/// **and** re-apply the replacement value to the descendant its
/// path resolves to, tolerantly: a missing scene node or an
/// out-of-range `index` is a whole no-op; an unresolved path still
/// updates the stored entry (so the override persists for
/// save/re-instantiate) but writes no node. The path is resolved
/// before either write, so a root-addressing override (`path ==
/// []`) updates the root's own field after its list entry.
fn set_prefab_override_in_scene(
    scene: &mut CanonicalScene,
    root: usize,
    index: usize,
    replacement: &PrefabOverride,
) {
    let target = resolve_prefab_override_target(scene, root, &replacement.path);
    let Some(root_node) = scene.nodes.get_mut(root) else {
        return;
    };
    if index >= root_node.prefab_overrides.len() {
        return;
    }
    root_node.prefab_overrides[index] = replacement.clone();
    if let Some(target) = target
        && let Some(target_node) = scene.nodes.get_mut(target)
    {
        apply_override_value_to_node(target_node, &replacement.value);
    }
}

/// Live-apply a prefab-override `draft` value to its addressed
/// descendant during an Inspector drag (the temporary-copy half of
/// an override edit: the stored list entry is untouched until the
/// session finishes and journals [`SetPrefabOverrideCommand`], but
/// the descendant node moves immediately, like the direct TRS
/// slider writes). Unresolved path / missing scene is a no-op.
fn live_apply_prefab_override_value(
    doc: &mut SceneDocument,
    root: usize,
    path: &[usize],
    value: PrefabOverrideValue,
) {
    let Some(loaded) = doc.loaded.as_mut() else {
        return;
    };
    let Some(target) = resolve_prefab_override_target(&loaded.scene, root, path) else {
        return;
    };
    if let Some(target_node) = loaded.scene.nodes.get_mut(target) {
        apply_override_value_to_node(target_node, &value);
    }
}

/// Exact-bit equality of two override values (kind must match);
/// the net-zero test for override edit sessions, mirroring the
/// TRS sessions' `f32::to_bits` comparisons.
fn prefab_override_values_bit_equal(a: &PrefabOverrideValue, b: &PrefabOverrideValue) -> bool {
    match (a, b) {
        // Translation and Scale are both `[f32; 3]` payloads.
        (PrefabOverrideValue::Translation(x), PrefabOverrideValue::Translation(y))
        | (PrefabOverrideValue::Scale(x), PrefabOverrideValue::Scale(y)) => {
            x.map(f32::to_bits) == y.map(f32::to_bits)
        }
        (PrefabOverrideValue::Rotation(x), PrefabOverrideValue::Rotation(y)) => {
            x.map(f32::to_bits) == y.map(f32::to_bits)
        }
        _ => false,
    }
}

/// Whether two override values are the same kind (an edit session
/// must never change a slot's kind — the Inspector editors are
/// generated per stored kind, so a mismatch is a stale-session bug
/// the finish step refuses to record).
fn prefab_override_kinds_match(a: &PrefabOverrideValue, b: &PrefabOverrideValue) -> bool {
    matches!(
        (a, b),
        (
            PrefabOverrideValue::Translation(_),
            PrefabOverrideValue::Translation(_)
        ) | (
            PrefabOverrideValue::Rotation(_),
            PrefabOverrideValue::Rotation(_)
        ) | (PrefabOverrideValue::Scale(_), PrefabOverrideValue::Scale(_))
    )
}

/// One prefab-override slot edit (`editor.set_prefab_override`):
/// `apply` installs `after` (stored entry **and** descendant node
/// field), `revert` installs `before` the same way — both
/// tolerantly (missing scene/root/index is a no-op success, an
/// unresolved descendant path updates only the stored entry; see
/// [`set_prefab_override_in_scene`]). `before`/`after` are expected
/// to share one `path` (the Inspector never rewrites a path); the
/// value being installed is applied to *its* path.
#[derive(Debug, Clone)]
struct SetPrefabOverrideCommand {
    root: usize,
    index: usize,
    before: PrefabOverride,
    after: PrefabOverride,
}

impl DynCommand for SetPrefabOverrideCommand {
    fn name(&self) -> &str {
        SET_PREFAB_OVERRIDE_COMMAND_NAME
    }

    fn apply(&mut self, doc: &mut dyn std::any::Any, ctx: &CommandContext) -> Result<(), String> {
        ctx.ensure_write().map_err(|error| error.to_string())?;
        let doc = doc_mut::<SceneDocument>(doc)?;
        if let Some(loaded) = doc.loaded.as_mut() {
            set_prefab_override_in_scene(&mut loaded.scene, self.root, self.index, &self.after);
        }
        Ok(())
    }

    fn revert(&mut self, doc: &mut dyn std::any::Any, ctx: &CommandContext) -> Result<(), String> {
        ctx.ensure_write().map_err(|error| error.to_string())?;
        let doc = doc_mut::<SceneDocument>(doc)?;
        if let Some(loaded) = doc.loaded.as_mut() {
            set_prefab_override_in_scene(&mut loaded.scene, self.root, self.index, &self.before);
        }
        Ok(())
    }
}

/// One prefab-override append (`editor.add_prefab_override`):
/// `apply` pushes `override` onto the instance root's list (the
/// value was captured from the addressed node's current TRS, so
/// apply changes no node field), `revert` truncates the list back
/// to `before_len`. Tolerantly a no-op when the scene/root is
/// missing (redo after a scene swap cannot resurrect a root).
#[derive(Debug, Clone)]
struct AddPrefabOverrideCommand {
    root: usize,
    before_len: usize,
    added: PrefabOverride,
}

impl DynCommand for AddPrefabOverrideCommand {
    fn name(&self) -> &str {
        ADD_PREFAB_OVERRIDE_COMMAND_NAME
    }

    fn apply(&mut self, doc: &mut dyn std::any::Any, ctx: &CommandContext) -> Result<(), String> {
        ctx.ensure_write().map_err(|error| error.to_string())?;
        let doc = doc_mut::<SceneDocument>(doc)?;
        if let Some(root_node) = doc
            .loaded
            .as_mut()
            .and_then(|loaded| loaded.scene.nodes.get_mut(self.root))
        {
            root_node.prefab_overrides.push(self.added.clone());
        }
        Ok(())
    }

    fn revert(&mut self, doc: &mut dyn std::any::Any, ctx: &CommandContext) -> Result<(), String> {
        ctx.ensure_write().map_err(|error| error.to_string())?;
        let doc = doc_mut::<SceneDocument>(doc)?;
        if let Some(root_node) = doc
            .loaded
            .as_mut()
            .and_then(|loaded| loaded.scene.nodes.get_mut(self.root))
            && root_node.prefab_overrides.len() > self.before_len
        {
            root_node.prefab_overrides.truncate(self.before_len);
        }
        Ok(())
    }
}

/// One prefab-override removal (`editor.remove_prefab_override`):
/// `apply` removes slot `index` from the instance root's list,
/// `revert` re-inserts `removed` at `index`. **Removing an
/// override does not revert the addressed descendant to its
/// template value in v1** (documented loudly in the crate docs and
/// the Inspector): the descendant keeps whatever values the
/// override had live-applied; only undoing the removal (or a
/// re-instantiation) brings the stored entry back. Tolerantly a
/// no-op (apply) / clamped re-insert (revert) on a missing
/// scene/root/index.
#[derive(Debug, Clone)]
struct RemovePrefabOverrideCommand {
    root: usize,
    index: usize,
    removed: PrefabOverride,
}

impl DynCommand for RemovePrefabOverrideCommand {
    fn name(&self) -> &str {
        REMOVE_PREFAB_OVERRIDE_COMMAND_NAME
    }

    fn apply(&mut self, doc: &mut dyn std::any::Any, ctx: &CommandContext) -> Result<(), String> {
        ctx.ensure_write().map_err(|error| error.to_string())?;
        let doc = doc_mut::<SceneDocument>(doc)?;
        if let Some(root_node) = doc
            .loaded
            .as_mut()
            .and_then(|loaded| loaded.scene.nodes.get_mut(self.root))
            && self.index < root_node.prefab_overrides.len()
        {
            root_node.prefab_overrides.remove(self.index);
        }
        Ok(())
    }

    fn revert(&mut self, doc: &mut dyn std::any::Any, ctx: &CommandContext) -> Result<(), String> {
        ctx.ensure_write().map_err(|error| error.to_string())?;
        let doc = doc_mut::<SceneDocument>(doc)?;
        if let Some(root_node) = doc
            .loaded
            .as_mut()
            .and_then(|loaded| loaded.scene.nodes.get_mut(self.root))
        {
            if self.index <= root_node.prefab_overrides.len() {
                root_node
                    .prefab_overrides
                    .insert(self.index, self.removed.clone());
            } else {
                root_node.prefab_overrides.push(self.removed.clone());
            }
        }
        Ok(())
    }
}

/// Shared single-command transaction execute: build a one-command
/// transaction with `label` at the journal's current revision and
/// execute it under [`Permission::Write`]. Single-threaded UI
/// callers always pass the live revision, so the stale-revision
/// path is unreachable barring a bug; the tolerant editor commands
/// themselves only fail on permission/document type, neither of
/// which these call sites can trip.
fn execute_editor_transaction(
    journal: &mut CommandJournal,
    doc: &mut SceneDocument,
    label: &'static str,
    command: Box<dyn DynCommand>,
) -> Result<TransactionReceipt, dabi_commands::CommandError> {
    let base_revision = journal.revision();
    let transaction = Transaction::new(label, base_revision).push(command);
    journal.execute(doc, transaction, Permission::Write)
}

/// Execute one `editor.set_translation` transaction (label
/// `"edit translation"`). See [`execute_editor_transaction`].
fn execute_set_translation(
    journal: &mut CommandJournal,
    doc: &mut SceneDocument,
    node: usize,
    before: [f32; 3],
    after: [f32; 3],
) -> Result<TransactionReceipt, dabi_commands::CommandError> {
    execute_editor_transaction(
        journal,
        doc,
        "edit translation",
        Box::new(SetTranslationCommand {
            node,
            before,
            after,
        }),
    )
}

/// Execute one `editor.set_rotation` transaction (label
/// `"edit rotation"`). Mirror of [`execute_set_translation`]; see
/// [`execute_editor_transaction`].
fn execute_set_rotation(
    journal: &mut CommandJournal,
    doc: &mut SceneDocument,
    node: usize,
    before: [f32; 4],
    after: [f32; 4],
) -> Result<TransactionReceipt, dabi_commands::CommandError> {
    execute_editor_transaction(
        journal,
        doc,
        "edit rotation",
        Box::new(SetNodeRotationCommand {
            node,
            before,
            after,
        }),
    )
}

/// Execute one `editor.set_scale` transaction (label
/// `"edit scale"`). Mirror of [`execute_set_translation`]; see
/// [`execute_editor_transaction`].
fn execute_set_scale(
    journal: &mut CommandJournal,
    doc: &mut SceneDocument,
    node: usize,
    before: [f32; 3],
    after: [f32; 3],
) -> Result<TransactionReceipt, dabi_commands::CommandError> {
    execute_editor_transaction(
        journal,
        doc,
        "edit scale",
        Box::new(SetNodeScaleCommand {
            node,
            before,
            after,
        }),
    )
}

/// Execute one `editor.set_material_color` transaction (label
/// `"edit material color"`). Mirror of [`execute_set_translation`];
/// see [`execute_editor_transaction`].
fn execute_set_material_color(
    journal: &mut CommandJournal,
    doc: &mut SceneDocument,
    material: usize,
    before: [f32; 4],
    after: [f32; 4],
) -> Result<TransactionReceipt, dabi_commands::CommandError> {
    execute_editor_transaction(
        journal,
        doc,
        "edit material color",
        Box::new(SetMaterialColorCommand {
            material,
            before,
            after,
        }),
    )
}

/// Execute one `editor.set_prefab_override` transaction (label
/// `"edit prefab override"`). Mirror of [`execute_set_translation`];
/// see [`execute_editor_transaction`].
fn execute_set_prefab_override(
    journal: &mut CommandJournal,
    doc: &mut SceneDocument,
    root: usize,
    index: usize,
    before: PrefabOverride,
    after: PrefabOverride,
) -> Result<TransactionReceipt, dabi_commands::CommandError> {
    execute_editor_transaction(
        journal,
        doc,
        "edit prefab override",
        Box::new(SetPrefabOverrideCommand {
            root,
            index,
            before,
            after,
        }),
    )
}

/// Execute one `editor.add_prefab_override` transaction (label
/// `"add prefab override"`). Mirror of [`execute_set_translation`];
/// see [`execute_editor_transaction`].
fn execute_add_prefab_override(
    journal: &mut CommandJournal,
    doc: &mut SceneDocument,
    root: usize,
    before_len: usize,
    added: PrefabOverride,
) -> Result<TransactionReceipt, dabi_commands::CommandError> {
    execute_editor_transaction(
        journal,
        doc,
        "add prefab override",
        Box::new(AddPrefabOverrideCommand {
            root,
            before_len,
            added,
        }),
    )
}

/// Execute one `editor.remove_prefab_override` transaction (label
/// `"remove prefab override"`). Mirror of [`execute_set_translation`];
/// see [`execute_editor_transaction`].
fn execute_remove_prefab_override(
    journal: &mut CommandJournal,
    doc: &mut SceneDocument,
    root: usize,
    index: usize,
    removed: PrefabOverride,
) -> Result<TransactionReceipt, dabi_commands::CommandError> {
    execute_editor_transaction(
        journal,
        doc,
        "remove prefab override",
        Box::new(RemovePrefabOverrideCommand {
            root,
            index,
            removed,
        }),
    )
}

/// One in-progress Inspector translation edit session: which node
/// is being dragged and its translation when the drag started.
/// Stored in [`EditorState::translation_edit_session`] between
/// frames; see [`update_translation_edit_session`] for the lifecycle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TranslationEditSession {
    /// Index into the loaded scene's `nodes` being edited.
    pub node: usize,
    /// The node's translation at session start (the journal entry's
    /// `before` when the session finishes with a net change).
    pub before: [f32; 3],
}

/// Per-frame interaction signals from the three translation sliders,
/// aggregated by the Inspector draw into
/// [`update_translation_edit_session`]. All fields are "any of the
/// three sliders this frame" (egui 0.38 `Response` methods:
/// `drag_started`/`drag_stopped`/`dragged`/`changed`/`has_focus`/
/// `lost_focus`).
// Six signal bools: the allow mirrors `EditorState`'s bool allow.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TranslationEditSignals {
    /// Any slider reported `drag_started()` this frame.
    pub drag_started: bool,
    /// Any slider reported `drag_stopped()` this frame.
    pub drag_stopped: bool,
    /// Any slider reported `changed()` this frame.
    pub changed: bool,
    /// Any slider reported `dragged()` this frame.
    pub dragging: bool,
    /// Any slider reported `has_focus()` this frame (rail or the
    /// `DragValue` text field): value commits are deferred until
    /// focus is lost.
    pub has_focus: bool,
    /// Any slider reported `lost_focus()` this frame.
    pub lost_focus: bool,
}

/// Advance the translation-edit session by one Inspector frame and
/// execute an `editor.set_translation` transaction when an edit
/// finishes. Returns `true` iff a transaction was executed this
/// call. An execute failure is written to `load_error` (the
/// caller's sink — the Inspector passes
/// [`EditorState::load_error`]) and returns `false`; with the
/// tolerant command under [`Permission::Write`] on the correct
/// document type this is unreachable barring a broken journal.
/// Pure logic over the session/journal state (the egui widget calls
/// live in the Inspector draw, which aggregates
/// [`TranslationEditSignals`] from the slider responses).
///
/// Rules (v1 capture mechanism, chosen from the egui 0.38 API —
/// `Response::drag_started`/`drag_stopped` exist at
/// `response.rs:471/523` and the slider allocates `Sense::drag()`
/// at `slider.rs:594`, with `Response::union` OR-ing the drag flags
/// into the widget's returned response):
/// - No session yet: a session starts when any slider drag-starts
///   or changes, capturing `frame_start_translation` — the node's
///   translation **before this frame's sliders ran**, passed in by
///   the caller. This matters because a click on the slider rail
///   both starts the drag and jumps the value in the same frame;
///   snapshotting at the `drag_started` response would capture the
///   post-jump value as `before`. The same start also freezes the
///   viewport fit centre: `*camera_target` becomes
///   `fit_centre_before_edit` (the mesh node's static
///   world-bounds centre before this frame's sliders ran, passed
///   in by the caller like `frame_start_translation`) — but only
///   when `camera_target` is still `None`, so later edit sessions
///   keep the frozen centre instead of re-centring (see
///   [`EditorState::camera_target`]). `fit_centre_before_edit ==
///   None` (no viewport mesh) leaves the target untouched.
/// - Session active for a different node: discarded without
///   recording (selection changed mid-edit), then the no-session
///   rule applies to the current node.
/// - Finished: `drag_stopped`, `lost_focus`, or a same-frame
///   discrete change (`changed` while neither dragging nor focused
///   — e.g. an accessibility/keyboard set that commits in one
///   frame). While dragging, or while the value field merely has
///   focus, the session persists (one entry per drag / per
///   text-edit commit, never per frame).
/// - On finish the session clears; an entry is recorded iff
///   `current_translation != session.before`, with `after` =
///   `current_translation`. Finishing keeps the frozen target.
#[allow(clippy::too_many_arguments)]
pub fn update_translation_edit_session(
    session: &mut Option<TranslationEditSession>,
    journal: &mut CommandJournal,
    doc: &mut SceneDocument,
    node: usize,
    frame_start_translation: [f32; 3],
    current_translation: [f32; 3],
    signals: TranslationEditSignals,
    camera_target: &mut Option<[f32; 3]>,
    fit_centre_before_edit: Option<[f32; 3]>,
    load_error: &mut Option<String>,
) -> bool {
    // Selection changed mid-session: the captured `before` belongs
    // to another node; discard instead of recording a wrong entry.
    if session.is_some_and(|active| active.node != node) {
        *session = None;
    }
    if session.is_none() && (signals.drag_started || signals.changed) {
        *session = Some(TranslationEditSession {
            node,
            before: frame_start_translation,
        });
        // Freeze the fit centre at the pre-edit bounds centre
        // (only on the auto-fit -> frozen transition; see the
        // rules above), alongside the `before` capture.
        if camera_target.is_none()
            && let Some(centre) = fit_centre_before_edit
        {
            *camera_target = Some(centre);
        }
    }
    let Some(active) = *session else {
        return false;
    };
    let finished = signals.drag_stopped
        || signals.lost_focus
        || (signals.changed && !signals.dragging && !signals.has_focus);
    if !finished {
        return false;
    }
    *session = None;
    // Exact-bit equality: the net-zero check is "the slider wrote
    // back the precise value it started from", not approximate
    // float equality (and bit-equal NaNs count as unchanged).
    if active.before.map(f32::to_bits) == current_translation.map(f32::to_bits) {
        return false;
    }
    // The sliders already wrote `current_translation` into the
    // scene; execute rewrites it through the command so the
    // journal owns the before/after pair + revision.
    match execute_set_translation(
        journal,
        doc,
        active.node,
        active.before,
        current_translation,
    ) {
        Ok(_) => true,
        Err(error) => {
            *load_error = Some(format!("edit translation failed: {error}"));
            false
        }
    }
}

/// One in-progress Inspector material-color edit session: which
/// material is being dragged and its `base_color_factor` when the
/// drag started. Stored in [`EditorState::color_edit_session`]
/// between frames; see [`update_color_edit_session`] for the
/// lifecycle (parallel to [`TranslationEditSession`], without the
/// camera-target freeze: a color edit does not move geometry).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColorEditSession {
    /// Index into the loaded scene's `materials` being edited.
    pub material: usize,
    /// The material's `base_color_factor` at session start (the
    /// journal entry's `before` when the session finishes with a
    /// net change).
    pub before: [f32; 4],
}

/// Per-frame interaction signals from the four material-color
/// sliders, aggregated by the Inspector draw into
/// [`update_color_edit_session`]. Mirror of
/// [`TranslationEditSignals`] (same egui `Response` methods).
// Six signal bools: the allow mirrors `TranslationEditSignals`.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ColorEditSignals {
    /// Any slider reported `drag_started()` this frame.
    pub drag_started: bool,
    /// Any slider reported `drag_stopped()` this frame.
    pub drag_stopped: bool,
    /// Any slider reported `changed()` this frame.
    pub changed: bool,
    /// Any slider reported `dragged()` this frame.
    pub dragging: bool,
    /// Any slider reported `has_focus()` this frame.
    pub has_focus: bool,
    /// Any slider reported `lost_focus()` this frame.
    pub lost_focus: bool,
}

/// Shared finish step for color sessions: take the session and, iff
/// `current` differs from `before` by exact bit pattern, execute
/// one `editor.set_material_color` transaction. On execute failure
/// the error is written to `load_error` and `false` is returned.
fn finish_color_session(
    session: &mut Option<ColorEditSession>,
    journal: &mut CommandJournal,
    doc: &mut SceneDocument,
    current: [f32; 4],
    load_error: &mut Option<String>,
) -> bool {
    let Some(active) = session.take() else {
        return false;
    };
    if active.before.map(f32::to_bits) == current.map(f32::to_bits) {
        return false;
    }
    match execute_set_material_color(journal, doc, active.material, active.before, current) {
        Ok(_) => true,
        Err(error) => {
            *load_error = Some(format!("edit material color failed: {error}"));
            false
        }
    }
}

/// Finish the in-progress Inspector material-color session in
/// `state` against `doc`: reads the material's current color from
/// the document and, iff it differs from the session `before` by
/// exact bit pattern, executes one `editor.set_material_color`
/// transaction (label `"edit material color"`, journal =
/// `state.journal`). No session, a missing/out-of-range material,
/// or a net-zero edit records nothing and returns `false` (a
/// present session is always taken/cleared). Mirror of
/// [`finish_viewport_drag`] for translation; the per-frame slider
/// path is [`update_color_edit_session`], which funnels its finish
/// through the same core.
pub fn finish_color_edit(state: &mut EditorState, doc: &mut SceneDocument) -> bool {
    let Some(active) = state.color_edit_session else {
        return false;
    };
    let Some(current) = doc
        .loaded
        .as_ref()
        .and_then(|loaded| loaded.scene.materials.get(active.material))
        .map(|mat| mat.base_color_factor)
    else {
        state.color_edit_session = None;
        return false;
    };
    // Re-borrow split: `state` supplies both the session slot and
    // the journal; the finish core takes them separately. `take`
    // clears the slot in `state` (the local copy is the session
    // the core consumes).
    let mut session = state.color_edit_session.take();
    finish_color_session(
        &mut session,
        &mut state.journal,
        doc,
        current,
        &mut state.load_error,
    )
}

/// Advance the material-color edit session by one Inspector frame
/// and execute an `editor.set_material_color` transaction when an
/// edit finishes. Returns `true` iff a transaction was executed
/// this call. Mirror of [`update_translation_edit_session`]
/// without the camera-target freeze (color edits do not move
/// geometry, so there is no fit centre to freeze):
///
/// - No session yet: a session starts when any slider drag-starts
///   or changes, capturing `frame_start_color` — the material's
///   color **before this frame's sliders ran**, passed in by the
///   caller (a click on the rail both starts the drag and jumps
///   the value in the same frame).
/// - Session active for a different material: discarded without
///   recording (selection changed mid-edit), then the no-session
///   rule applies to the current material.
/// - Finished: `drag_stopped`, `lost_focus`, or a same-frame
///   discrete change (`changed` while neither dragging nor
///   focused). While dragging or focused the session persists
///   (one entry per drag / per text-edit commit).
/// - On finish the session clears; an entry is recorded iff
///   `current_color` differs from `before` by exact bit pattern.
#[allow(clippy::too_many_arguments)]
pub fn update_color_edit_session(
    session: &mut Option<ColorEditSession>,
    journal: &mut CommandJournal,
    doc: &mut SceneDocument,
    material: usize,
    frame_start_color: [f32; 4],
    current_color: [f32; 4],
    signals: ColorEditSignals,
    load_error: &mut Option<String>,
) -> bool {
    if session.is_some_and(|active| active.material != material) {
        *session = None;
    }
    if session.is_none() && (signals.drag_started || signals.changed) {
        *session = Some(ColorEditSession {
            material,
            before: frame_start_color,
        });
    }
    let Some(_active) = *session else {
        return false;
    };
    let finished = signals.drag_stopped
        || signals.lost_focus
        || (signals.changed && !signals.dragging && !signals.has_focus);
    if !finished {
        return false;
    }
    finish_color_session(session, journal, doc, current_color, load_error)
}

/// One in-progress Inspector rotation edit session: which node
/// is being dragged and its `rotation_xyzw` when the drag started.
/// Stored in [`EditorState::rotation_edit_session`] between frames;
/// see [`update_rotation_edit_session`] for the lifecycle (parallel
/// to [`TranslationEditSession`], including the camera-target
/// freeze, since a rotation moves geometry).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RotationEditSession {
    /// Index into the loaded scene's `nodes` being edited.
    pub node: usize,
    /// The node's `rotation_xyzw` at session start (the journal
    /// entry's `before` when the session finishes with a net
    /// change).
    pub before_quat: [f32; 4],
}

/// One in-progress Inspector scale edit session: which node is
/// being dragged and its `scale` when the drag started. Stored in
/// [`EditorState::scale_edit_session`] between frames; see
/// [`update_scale_edit_session`] (parallel to
/// [`TranslationEditSession`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScaleEditSession {
    /// Index into the loaded scene's `nodes` being edited.
    pub node: usize,
    /// The node's `scale` at session start (the journal entry's
    /// `before` when the session finishes with a net change).
    pub before: [f32; 3],
}

/// Per-frame interaction signals from the rotation (or scale)
/// sliders, aggregated by the Inspector draw into
/// [`update_rotation_edit_session`] / [`update_scale_edit_session`].
/// One shared signal type for the two TRS sessions added after
/// translation/color (whose `TranslationEditSignals` /
/// `ColorEditSignals` keep their existing shapes): all fields are
/// "any of the three sliders this frame" (egui 0.38 `Response`
/// methods `drag_started`/`drag_stopped`/`dragged`/`changed`/
/// `has_focus`/`lost_focus`).
// Six signal bools: the allow mirrors `TranslationEditSignals`.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct InspectorEditSignals {
    /// Any slider reported `drag_started()` this frame.
    pub drag_started: bool,
    /// Any slider reported `drag_stopped()` this frame.
    pub drag_stopped: bool,
    /// Any slider reported `changed()` this frame.
    pub changed: bool,
    /// Any slider reported `dragged()` this frame.
    pub dragging: bool,
    /// Any slider reported `has_focus()` this frame.
    pub has_focus: bool,
    /// Any slider reported `lost_focus()` this frame.
    pub lost_focus: bool,
}

/// Shared session-start test for the rotation/scale sessions: a
/// session starts on any drag-start or change this frame (the
/// caller snapshots the frame-start value *before* its sliders ran,
/// so a same-frame rail-click jump cannot poison `before`).
fn inspector_edit_started(signals: InspectorEditSignals) -> bool {
    signals.drag_started || signals.changed
}

/// Shared session-finish test for the rotation/scale sessions:
/// `drag_stopped`, `lost_focus`, or a same-frame discrete change
/// (`changed` while neither dragging nor focused). While dragging
/// or merely focused the session persists (one entry per drag /
/// per text-edit commit).
fn inspector_edit_finished(signals: InspectorEditSignals) -> bool {
    signals.drag_stopped
        || signals.lost_focus
        || (signals.changed && !signals.dragging && !signals.has_focus)
}

/// Shared finish step for rotation sessions: take the session and,
/// iff `current` differs from `before_quat` by exact bit pattern,
/// execute one `editor.set_rotation` transaction.
fn finish_rotation_session(
    session: &mut Option<RotationEditSession>,
    journal: &mut CommandJournal,
    doc: &mut SceneDocument,
    current: [f32; 4],
    load_error: &mut Option<String>,
) -> bool {
    let Some(active) = session.take() else {
        return false;
    };
    if active.before_quat.map(f32::to_bits) == current.map(f32::to_bits) {
        return false;
    }
    match execute_set_rotation(journal, doc, active.node, active.before_quat, current) {
        Ok(_) => true,
        Err(error) => {
            *load_error = Some(format!("edit rotation failed: {error}"));
            false
        }
    }
}

/// Shared finish step for scale sessions (mirror of
/// [`finish_rotation_session`]).
fn finish_scale_session(
    session: &mut Option<ScaleEditSession>,
    journal: &mut CommandJournal,
    doc: &mut SceneDocument,
    current: [f32; 3],
    load_error: &mut Option<String>,
) -> bool {
    let Some(active) = session.take() else {
        return false;
    };
    if active.before.map(f32::to_bits) == current.map(f32::to_bits) {
        return false;
    }
    match execute_set_scale(journal, doc, active.node, active.before, current) {
        Ok(_) => true,
        Err(error) => {
            *load_error = Some(format!("edit scale failed: {error}"));
            false
        }
    }
}

/// Finish the in-progress Inspector rotation session in `state`
/// against `doc`: reads the node's current `rotation_xyzw` from
/// the document and, iff it differs from the session `before_quat`
/// by exact bit pattern, executes one `editor.set_rotation`
/// transaction (label `"edit rotation"`, journal =
/// `state.journal`). No session, a missing/out-of-range node, or a
/// net-zero edit records nothing and returns `false` (a present
/// session is always taken/cleared). Mirror of
/// [`finish_color_edit`]; the per-frame slider path is
/// [`update_rotation_edit_session`], which funnels its finish
/// through the same core.
pub fn finish_rotation_edit(state: &mut EditorState, doc: &mut SceneDocument) -> bool {
    let Some(active) = state.rotation_edit_session else {
        return false;
    };
    let Some(current) = doc
        .loaded
        .as_ref()
        .and_then(|loaded| loaded.scene.nodes.get(active.node))
        .map(|node| node.rotation_xyzw)
    else {
        state.rotation_edit_session = None;
        return false;
    };
    let mut session = state.rotation_edit_session.take();
    finish_rotation_session(
        &mut session,
        &mut state.journal,
        doc,
        current,
        &mut state.load_error,
    )
}

/// Finish the in-progress Inspector scale session in `state`
/// against `doc` (mirror of [`finish_rotation_edit`]).
pub fn finish_scale_edit(state: &mut EditorState, doc: &mut SceneDocument) -> bool {
    let Some(active) = state.scale_edit_session else {
        return false;
    };
    let Some(current) = doc
        .loaded
        .as_ref()
        .and_then(|loaded| loaded.scene.nodes.get(active.node))
        .map(|node| node.scale)
    else {
        state.scale_edit_session = None;
        return false;
    };
    let mut session = state.scale_edit_session.take();
    finish_scale_session(
        &mut session,
        &mut state.journal,
        doc,
        current,
        &mut state.load_error,
    )
}

/// Advance the rotation edit session by one Inspector frame and
/// execute an `editor.set_rotation` transaction when an edit
/// finishes. Returns `true` iff a transaction was executed this
/// call. Mirror of [`update_translation_edit_session`] (including
/// the camera-target freeze on session start, since a rotation
/// moves geometry) with the start/finish tests shared via
/// `inspector_edit_started` / `inspector_edit_finished`:
///
/// - No session yet: a session starts when any slider drag-starts
///   or changes, capturing `frame_start_quat` — the node's
///   quaternion **before this frame's sliders ran** — and freezing
///   `*camera_target` to `fit_centre_before_edit` when still `None`.
/// - Session active for a different node: discarded without
///   recording, then the no-session rule applies.
/// - Finished: `drag_stopped`, `lost_focus`, or a same-frame
///   discrete change. On finish the session clears; an entry is
///   recorded iff `current_quat` differs from `before_quat` by
///   exact bit pattern. Finishing keeps the frozen target.
#[allow(clippy::too_many_arguments)]
pub fn update_rotation_edit_session(
    session: &mut Option<RotationEditSession>,
    journal: &mut CommandJournal,
    doc: &mut SceneDocument,
    node: usize,
    frame_start_quat: [f32; 4],
    current_quat: [f32; 4],
    signals: InspectorEditSignals,
    camera_target: &mut Option<[f32; 3]>,
    fit_centre_before_edit: Option<[f32; 3]>,
    load_error: &mut Option<String>,
) -> bool {
    if session.is_some_and(|active| active.node != node) {
        *session = None;
    }
    if session.is_none() && inspector_edit_started(signals) {
        *session = Some(RotationEditSession {
            node,
            before_quat: frame_start_quat,
        });
        if camera_target.is_none()
            && let Some(centre) = fit_centre_before_edit
        {
            *camera_target = Some(centre);
        }
    }
    if session.is_none() || !inspector_edit_finished(signals) {
        return false;
    }
    finish_rotation_session(session, journal, doc, current_quat, load_error)
}

/// Advance the scale edit session by one Inspector frame and
/// execute an `editor.set_scale` transaction when an edit
/// finishes. Mirror of [`update_rotation_edit_session`].
#[allow(clippy::too_many_arguments)]
pub fn update_scale_edit_session(
    session: &mut Option<ScaleEditSession>,
    journal: &mut CommandJournal,
    doc: &mut SceneDocument,
    node: usize,
    frame_start_scale: [f32; 3],
    current_scale: [f32; 3],
    signals: InspectorEditSignals,
    camera_target: &mut Option<[f32; 3]>,
    fit_centre_before_edit: Option<[f32; 3]>,
    load_error: &mut Option<String>,
) -> bool {
    if session.is_some_and(|active| active.node != node) {
        *session = None;
    }
    if session.is_none() && inspector_edit_started(signals) {
        *session = Some(ScaleEditSession {
            node,
            before: frame_start_scale,
        });
        if camera_target.is_none()
            && let Some(centre) = fit_centre_before_edit
        {
            *camera_target = Some(centre);
        }
    }
    if session.is_none() || !inspector_edit_finished(signals) {
        return false;
    }
    finish_scale_session(session, journal, doc, current_scale, load_error)
}

/// One in-progress Inspector prefab-override edit session: the
/// instance `root`, the override slot `index`, the stored override
/// at drag start (`before`, the journal entry's `before` when the
/// session finishes with a net change), and `draft` — the
/// temporary copy the row's sliders bind to. Stored in
/// [`EditorState::override_edit_session`] between frames; see
/// [`update_override_edit_session`] for the lifecycle. This is a
/// parallel struct to the per-field TRS/color sessions (not a
/// generalization of them) because an override edit differs
/// structurally: the sliders edit a **draft** (the stored list
/// entry is rewritten only on finish), while the addressed
/// descendant node is live-written during the drag.
#[derive(Debug, Clone, PartialEq)]
pub struct OverrideEditSession {
    /// Index into the loaded scene's `nodes` of the instance root
    /// being edited.
    pub root: usize,
    /// Index into the root's `prefab_overrides` being edited.
    pub index: usize,
    /// The stored override at session start.
    pub before: PrefabOverride,
    /// The draft value the sliders currently edit (live-applied to
    /// the addressed descendant during the drag; becomes the
    /// journal entry's `after` value on finish).
    pub draft: PrefabOverrideValue,
}

/// Shared finish step for override sessions: take the session and,
/// iff `draft` is the same kind as `before.value` and differs from
/// it by exact bit pattern, execute one
/// `editor.set_prefab_override` transaction (path from `before`;
/// the Inspector never rewrites a path).
fn finish_override_session(
    session: &mut Option<OverrideEditSession>,
    journal: &mut CommandJournal,
    doc: &mut SceneDocument,
    load_error: &mut Option<String>,
) -> bool {
    let Some(active) = session.take() else {
        return false;
    };
    if !prefab_override_kinds_match(&active.before.value, &active.draft)
        || prefab_override_values_bit_equal(&active.before.value, &active.draft)
    {
        return false;
    }
    let after = PrefabOverride {
        path: active.before.path.clone(),
        value: active.draft,
    };
    match execute_set_prefab_override(
        journal,
        doc,
        active.root,
        active.index,
        active.before,
        after,
    ) {
        Ok(_) => true,
        Err(error) => {
            *load_error = Some(format!("edit prefab override failed: {error}"));
            false
        }
    }
}

/// Finish the in-progress Inspector prefab-override session in
/// `state` against `doc`: the session `draft` is authoritative
/// (the stored list entry still holds `before` until the execute
/// rewrites it), so iff the root/slot still exists and the draft
/// differs from `before` by exact bit pattern (same kind),
/// executes one `editor.set_prefab_override` transaction (label
/// `"edit prefab override"`, journal = `state.journal`). No
/// session, a missing root/slot, or a net-zero edit records
/// nothing and returns `false` (a present session is always
/// taken/cleared). Mirror of [`finish_color_edit`]; the per-frame
/// slider path is [`update_override_edit_session`], which funnels
/// its finish through the same core.
pub fn finish_override_edit(state: &mut EditorState, doc: &mut SceneDocument) -> bool {
    let Some((root, index)) = state
        .override_edit_session
        .as_ref()
        .map(|active| (active.root, active.index))
    else {
        return false;
    };
    let slot_exists = doc
        .loaded
        .as_ref()
        .and_then(|loaded| loaded.scene.nodes.get(root))
        .is_some_and(|node| index < node.prefab_overrides.len());
    if !slot_exists {
        state.override_edit_session = None;
        return false;
    }
    let mut session = state.override_edit_session.take();
    finish_override_session(&mut session, &mut state.journal, doc, &mut state.load_error)
}

/// Advance the prefab-override edit session by one Inspector row
/// frame and execute an `editor.set_prefab_override` transaction
/// when an edit finishes. Returns `true` iff a transaction was
/// executed this call. Mirror of [`update_color_edit_session`]
/// without a camera-target freeze (v1 documented limitation: an
/// override edit may address any descendant, and the viewport fit
/// is not frozen for it — the descendant's live write still shows
/// through the host's world-snapshot refresh):
///
/// - No session yet: a session starts when any of the row's
///   sliders drag-starts or changes, capturing
///   `frame_start_override` — the stored override **before this
///   frame's sliders ran** — as `before`, with `current_draft` as
///   the initial draft. The caller live-applies the draft to the
///   addressed descendant during the drag (direct write, like the
///   TRS sliders); the stored list entry is untouched until the
///   finish execute rewrites it through the command.
/// - Session active for a different root/index: discarded without
///   recording (selection/row changed mid-edit), then the
///   no-session rule applies to the current row.
/// - Session active for this row: its `draft` temp copy is synced
///   to `current_draft` every frame (the sliders bind to that
///   copy — seeded from the session draft by the draw on later
///   frames — so the in-flight value persists between frames
///   without touching the stored entry).
/// - Finished: `inspector_edit_finished` (`drag_stopped`,
///   `lost_focus`, or a same-frame discrete change). On finish
///   the session clears; an entry is recorded iff the draft is the
///   same kind as `before.value` and differs by exact bit pattern.
#[allow(clippy::too_many_arguments)]
pub fn update_override_edit_session(
    session: &mut Option<OverrideEditSession>,
    journal: &mut CommandJournal,
    doc: &mut SceneDocument,
    root: usize,
    index: usize,
    frame_start_override: &PrefabOverride,
    current_draft: PrefabOverrideValue,
    signals: InspectorEditSignals,
    load_error: &mut Option<String>,
) -> bool {
    if session
        .as_ref()
        .is_some_and(|active| active.root != root || active.index != index)
    {
        *session = None;
    }
    if session.is_none() && inspector_edit_started(signals) {
        *session = Some(OverrideEditSession {
            root,
            index,
            before: frame_start_override.clone(),
            draft: current_draft,
        });
    } else if let Some(active) = session.as_mut() {
        active.draft = current_draft;
    }
    if session.is_none() || !inspector_edit_finished(signals) {
        return false;
    }
    finish_override_session(session, journal, doc, load_error)
}

/// One frame's undo-shortcut key state, read from egui by
/// [`draw_editor_ui`] and dispatched by [`handle_undo_shortcuts`].
/// `command` is egui's cross-platform command modifier (`Ctrl` on
/// Windows/Linux, `Cmd` on macOS — `Modifiers::command`).
// Four signal bools: the allow mirrors `EditorState`'s bool allow.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct UndoShortcutKeys {
    /// Command modifier held (`Ctrl`/`Cmd`).
    pub command: bool,
    /// Shift modifier held.
    pub shift: bool,
    /// `Z` was pressed this frame (`key_pressed` edge).
    pub z_pressed: bool,
    /// `Y` was pressed this frame (`key_pressed` edge).
    pub y_pressed: bool,
}

/// Keyboard undo/redo dispatch (pure — the egui read lives in
/// [`draw_editor_ui`]). Table: `command`+`Z` → undo,
/// `command`+`shift`+`Z` → redo, `command`+`Y` → redo; anything
/// without `command`, or with neither key, does nothing. Returns
/// `true` iff a journal transaction was applied (an empty stack
/// or a journal error returns `false`; a tolerant no-op
/// translation still returns `true` because a receipt exists —
/// see the crate docs). Both directions go through
/// [`EditorState::apply_undo`] / [`EditorState::apply_redo`], so
/// generation bump and bookkeeping match the Inspector buttons
/// exactly.
pub fn handle_undo_shortcuts(
    state: &mut EditorState,
    doc: &mut SceneDocument,
    keys: UndoShortcutKeys,
) -> bool {
    if !keys.command {
        return false;
    }
    if keys.z_pressed && keys.shift {
        return state.apply_redo(doc);
    }
    if keys.z_pressed {
        return state.apply_undo(doc);
    }
    if keys.y_pressed {
        return state.apply_redo(doc);
    }
    false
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

/// File name of the import-worker binary the editor spawns for
/// off-thread model imports (see [`open_model_path`]). A sibling
/// `<name>.exe` is also probed on Windows (see
/// [`locate_worker_binary_in`]).
pub const WORKER_BINARY_NAME: &str = "dabi_import_worker";

/// Environment variable overriding the import-worker binary location
/// (see [`locate_worker_binary_from`]). Checked first, before the
/// sibling next to the editor exe and the bare-name `PATH` lookup.
pub const WORKER_BINARY_ENV_VAR: &str = "DABI_IMPORT_WORKER_BIN";

/// How long one outstanding worker job may run before
/// [`poll_worker_import`] kills the long-lived worker session and
/// falls back to the in-process load for the latest wanted file
/// (the queued superseding open when one exists, else the
/// outstanding job's file). Generous on purpose: the worker is
/// parsing on another core while the editor stays responsive, so
/// the deadline only guards a wedged/crashed worker. The deadline
/// starts when the job line is actually written to the worker
/// (a queued superseding job gets a fresh deadline on send).
pub const WORKER_IMPORT_TIMEOUT: Duration = Duration::from_secs(30);

/// Outcome of one [`open_model_path`] attempt: whether the import
/// was queued/sent to the long-lived worker session (parse
/// completes off-thread; the scene lands later via
/// [`poll_worker_import`]) or executed in-process right away
/// (worker unavailable, spawn/write failure, or the file is not a
/// worker-routed import at all — see [`worker_route_for_path`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkerImportRoute {
    /// Sent to the long-lived `dabi_import_worker --serve`
    /// session, or queued behind its one outstanding job when the
    /// worker is busy (lockstep protocol — see [`WorkerQueue`]);
    /// see [`EditorState::worker_import`] /
    /// [`EditorState::worker_process`].
    QueuedToWorker,
    /// Loaded in-process synchronously via [`load_scene_file`].
    FellBackInProcess,
}

/// Whether `path` is routed to the long-lived import worker by
/// [`open_model_path`] (pure; the extension match is ASCII
/// case-insensitive, mirroring the pre-existing `.glb` check).
///
/// Routed: `glb`, `gltf`, `fbx`, `obj`, `usda` — exactly the
/// extensions whose worker response (sent with
/// `"include_scene": true`) carries a canonical scene (see the
/// `dabi_import_worker` serve dispatch table; the editor sends no
/// explicit `format`, so the worker dispatches on the lowercased
/// extension). Excluded:
///
/// - `wav` — the worker supports it, but a wav import has no
///   canonical scene to apply;
/// - `usd` — the worker rejects binary USD *by extension* (only an
///   explicit `"format": "usd"` job field would dispatch it, and
///   the editor never sends one), so routing it would only ever
///   error and fall back identically;
/// - `dabiscene` — canonical load-backs, not imports;
/// - everything else (including a missing/non-UTF-8 extension):
///   the in-process [`load_scene_file`] path, as before.
#[must_use]
pub fn worker_route_for_path(path: &Path) -> bool {
    let Some(extension) = path.extension().and_then(|ext| ext.to_str()) else {
        return false;
    };
    ["glb", "gltf", "fbx", "obj", "usda"]
        .iter()
        .any(|routed| extension.eq_ignore_ascii_case(routed))
}

/// One long-lived `dabi_import_worker --serve` process serving
/// sequential import jobs: the child, its stdin (written directly
/// from the main/UI thread — one small job line fits the pipe
/// buffer, so the old per-import writer thread is gone), and the
/// reader thread forwarding every response line over `receiver`
/// for the whole session lifetime (the worker answers exactly one
/// line per job, in FIFO order).
///
/// Lifecycle: created lazily by the first worker-routed open that
/// finds no parked process ([`EditorState::worker_process`]),
/// parked idle by [`poll_worker_import`] when a job settles with
/// nothing queued, and moved into the in-flight
/// [`WorkerImportSession`] while a job is outstanding. It is
/// **not** re-located/re-spawned per import any more (the v1
/// per-import spawn this replaces cost a process creation per
/// Assets open); a fresh binary location + spawn happens only
/// when no live process is parked (first use, or after a
/// death/timeout/write-error teardown dropped the previous one),
/// so env/sibling changes are picked up on respawn. `shutdown`
/// (explicit, and from `Drop`) drops stdin (EOF ends an idle
/// worker's read loop), kills and reaps the child, then joins the
/// reader thread (unblocked by stdout EOF). Idempotent: every
/// handle is `take()`n, so a second call is a no-op. Fields are
/// private: hosts observe routing only through
/// [`WorkerImportRoute`] and the applied scene.
pub struct WorkerProcess {
    /// Worker child (`None` once shut down).
    child: Option<Child>,
    /// Job-line writer end (`None` once shut down). Held across
    /// jobs for the session lifetime (unlike the per-import writer
    /// thread, stdin is no longer dropped after one job — EOF
    /// would end the long-lived serve loop).
    stdin: Option<ChildStdin>,
    /// Response lines from the reader thread (one per job, FIFO).
    receiver: mpsc::Receiver<String>,
    /// Reader thread: loops `read_line` → channel until EOF/error
    /// or the channel closes.
    reader: Option<thread::JoinHandle<()>>,
}

impl WorkerProcess {
    /// Spawn `binary --serve` with piped stdin/stdout (stderr to
    /// null, so worker diagnostics can never fill an unread pipe
    /// and wedge it) and start its reader thread. Errors are
    /// strings for the fallback chain in [`open_model_path`].
    fn spawn(binary: &Path) -> Result<Self, String> {
        let mut child = Command::new(binary)
            .arg("--serve")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|error| format!("spawn {}: {error}", binary.display()))?;
        let (Some(stdin), Some(stdout)) = (child.stdin.take(), child.stdout.take()) else {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!(
                "worker {} did not expose stdin/stdout pipes",
                binary.display()
            ));
        };
        let (sender, receiver) = mpsc::channel::<String>();
        let reader = thread::Builder::new()
            .name("dabi-import-worker-reader".to_owned())
            .spawn(move || {
                let mut reader = BufReader::new(stdout);
                loop {
                    let mut line = String::new();
                    match reader.read_line(&mut line) {
                        Ok(0) | Err(_) => break,
                        Ok(_) => {
                            if sender.send(line).is_err() {
                                break;
                            }
                        }
                    }
                }
                // EOF/error/channel-close: drop the sender; a poll
                // of an outstanding job then sees `Disconnected`
                // and falls back in-process.
            })
            .map_err(|error| {
                let _ = child.kill();
                let _ = child.wait();
                format!("spawn reader thread: {error}")
            })?;
        Ok(Self {
            child: Some(child),
            stdin: Some(stdin),
            receiver,
            reader: Some(reader),
        })
    }

    /// Write one job line (plus newline) to the worker's stdin on
    /// the calling (main/UI) thread and flush. The line is a short
    /// JSON object (a path), far below the pipe buffer, so this
    /// does not block in practice. A write/flush error (typically
    /// `EPIPE` from a dead worker) is returned for the caller's
    /// fallback chain — the caller tears the process down (kills
    /// it) rather than parking it.
    fn send_job(&mut self, path: &Path) -> Result<(), String> {
        let job_line = build_worker_job_line(path, None, true);
        let stdin = self
            .stdin
            .as_mut()
            .ok_or_else(|| "worker stdin unavailable".to_owned())?;
        stdin
            .write_all(job_line.as_bytes())
            .and_then(|()| stdin.write_all(b"\n"))
            .and_then(|()| stdin.flush())
            .map_err(|error| format!("write job to worker: {error}"))
    }

    /// Whether the reader channel is disconnected (reader thread
    /// exited: worker stdout EOF/error). Probed only on a parked
    /// idle process at open time, where the lockstep invariant
    /// guarantees no response line can be outstanding, so the
    /// probe consumes nothing (`Empty`/`Disconnected` only). A
    /// `true` result means the parked worker died while idle and
    /// must be discarded + respawned instead of reused.
    fn is_disconnected(&self) -> bool {
        matches!(
            self.receiver.try_recv(),
            Err(mpsc::TryRecvError::Disconnected)
        )
    }

    /// Drop stdin (EOF), kill (if still present), reap, and join
    /// the reader thread. Idempotent; safe to call from `Drop`.
    fn shutdown(&mut self) {
        // Dropping stdin first lets an idle worker exit its read
        // loop cleanly; killing covers a worker mid-job.
        drop(self.stdin.take());
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        if let Some(handle) = self.reader.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for WorkerProcess {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Pure lockstep queue for the worker protocol: at most **one
/// outstanding job** plus at most **one queued superseding open**.
///
/// The NDJSON protocol is line-in/line-out with no job id, so
/// responses pair with jobs strictly FIFO and job N+1 must not be
/// written until response N has arrived (writing ahead would
/// desync the pairing). A new open while a job is outstanding
/// therefore does not touch the worker: it replaces the queued
/// slot (latest wanted file wins; any earlier queued open is
/// dropped sight-unseen — its generation is already stale). When
/// the outstanding response arrives, [`Self::response_arrived`]
/// promotes the queued job (fresh deadline from the queue's
/// [`Self::timeout`] budget at promotion/send time) for the caller
/// to write next.
///
/// No I/O lives here (no process/channel access) so the whole
/// state machine is headless-unit-testable; [`poll_worker_import`]
/// drives it against the real [`WorkerProcess`]. Invariants: a
/// queued job exists only while a job is pending; pending is set
/// by [`Self::enqueue`] (idle → ready-to-send) or by promotion in
/// [`Self::response_arrived`].
#[derive(Debug, Clone)]
pub struct WorkerQueue {
    outstanding: Option<PendingJob>,
    queued: Option<QueuedJob>,
    /// Per-job deadline budget: every outstanding job (including a
    /// promoted queued job) gets `Instant::now() + timeout` at
    /// enqueue/promotion. Defaults to [`WORKER_IMPORT_TIMEOUT`];
    /// [`Self::new_with_timeout`] is the seam tests/hosts use to
    /// shorten it without touching the production constant.
    timeout: Duration,
}

/// The one job written to (or about to be written to) the worker
/// and not yet answered, with its deadline starting at
/// enqueue/promotion (see [`WorkerQueue::timeout`]; the caller
/// writes the line immediately after, so enqueue/send differ by
/// microseconds; a queued job's deadline starts at promotion,
/// i.e. at send).
#[derive(Debug, Clone)]
struct PendingJob {
    /// [`EditorState::import_generation`] value at open time.
    generation: u64,
    /// File being imported (the applied scene's `source_path`).
    path: PathBuf,
    /// Deadline after which [`poll_worker_import`] gives up
    /// (enqueue/promotion instant + [`WorkerQueue::timeout`]).
    deadline: Instant,
}

/// A superseding open waiting for the outstanding job's response.
#[derive(Debug, Clone)]
struct QueuedJob {
    /// [`EditorState::import_generation`] value at open time.
    generation: u64,
    /// File the user most recently asked for.
    path: PathBuf,
}

/// Outcome of [`WorkerQueue::enqueue`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkerQueueEnqueue {
    /// Queue was idle: the job is now the outstanding one and the
    /// caller must write its line to the worker immediately.
    ReadyToSend,
    /// A job is already outstanding (lockstep): the open is
    /// recorded as the queued superseding job (replacing any
    /// earlier queued open) and must not be written yet.
    Queued,
}

impl WorkerQueue {
    /// Empty queue (no outstanding job, nothing queued).
    #[must_use]
    pub fn new() -> Self {
        Self {
            outstanding: None,
            queued: None,
            timeout: WORKER_IMPORT_TIMEOUT,
        }
    }

    /// Empty queue with a custom per-job deadline budget instead of
    /// the production [`WORKER_IMPORT_TIMEOUT`]. Test seam (also
    /// usable by hosts): [`open_model_path`] builds its fresh queue
    /// from [`EditorState::worker_import_timeout`], so an
    /// integration test can drive the real timeout path — wedged
    /// worker, deadline expiry, teardown + in-process fallback —
    /// with a sub-second budget while production keeps 30 s.
    #[must_use]
    pub fn new_with_timeout(timeout: Duration) -> Self {
        Self {
            outstanding: None,
            queued: None,
            timeout,
        }
    }

    /// The per-job deadline budget every outstanding job gets at
    /// enqueue/promotion ([`WORKER_IMPORT_TIMEOUT`] by default).
    #[must_use]
    pub fn timeout(&self) -> Duration {
        self.timeout
    }

    /// Record an open attempt for `path` under `generation`
    /// ([`EditorState::import_generation`]).
    ///
    /// Idle → the job becomes outstanding (deadline
    /// `now + `[`Self::timeout`]) and
    /// [`WorkerQueueEnqueue::ReadyToSend`] tells the caller to
    /// write it now. Busy → the job becomes the queued superseding
    /// open (replacing any earlier queued open, which is dropped)
    /// and [`WorkerQueueEnqueue::Queued`] tells the caller to
    /// write nothing yet.
    pub fn enqueue(&mut self, generation: u64, path: &Path) -> WorkerQueueEnqueue {
        if self.outstanding.is_none() {
            self.queued = None;
            self.outstanding = Some(PendingJob {
                generation,
                path: path.to_path_buf(),
                deadline: Instant::now() + self.timeout,
            });
            WorkerQueueEnqueue::ReadyToSend
        } else {
            self.queued = Some(QueuedJob {
                generation,
                path: path.to_path_buf(),
            });
            WorkerQueueEnqueue::Queued
        }
    }

    /// Record that the outstanding job's response arrived: pop it
    /// and promote the queued superseding job (if any) to
    /// outstanding with a fresh deadline, returning it (generation,
    /// path) for the caller to write next. `None` = queue idle
    /// after this response (caller parks the process). FIFO
    /// pairing is the caller's contract: call this exactly once
    /// per received response line, in arrival order.
    pub fn response_arrived(&mut self) -> Option<(u64, PathBuf)> {
        let next = self.queued.take();
        self.outstanding = next.as_ref().map(|queued| PendingJob {
            generation: queued.generation,
            path: queued.path.clone(),
            deadline: Instant::now() + self.timeout,
        });
        next.map(|queued| (queued.generation, queued.path))
    }

    /// The `(generation, path)` to fall back in-process for after
    /// a teardown (death/timeout): the queued superseding open
    /// when one exists (it is what the user most recently asked
    /// for; the outstanding job is already stale or being given
    /// up on), else the outstanding job. Clears the queue. `None`
    /// when idle.
    pub fn fallback_target(&mut self) -> Option<(u64, PathBuf)> {
        let queued = self.queued.take();
        let outstanding = self.outstanding.take();
        queued
            .map(|job| (job.generation, job.path))
            .or_else(|| outstanding.map(|job| (job.generation, job.path)))
    }

    /// Generation of the outstanding job, if any.
    #[must_use]
    pub fn pending_generation(&self) -> Option<u64> {
        self.outstanding.as_ref().map(|job| job.generation)
    }

    /// Path of the outstanding job, if any.
    #[must_use]
    pub fn pending_path(&self) -> Option<&Path> {
        self.outstanding.as_ref().map(|job| job.path.as_path())
    }

    /// Generation of the queued superseding job, if any.
    #[must_use]
    pub fn queued_generation(&self) -> Option<u64> {
        self.queued.as_ref().map(|job| job.generation)
    }

    /// Whether a job is outstanding (worker busy / lockstep held).
    #[must_use]
    pub fn is_busy(&self) -> bool {
        self.outstanding.is_some()
    }

    /// Whether the outstanding job's deadline has passed at `now`
    /// (`false` when idle). Pure: the caller supplies the clock so
    /// tests can probe past/future instants deterministically.
    #[must_use]
    pub fn pending_expired(&self, now: Instant) -> bool {
        self.outstanding
            .as_ref()
            .is_some_and(|job| now >= job.deadline)
    }
}

impl Default for WorkerQueue {
    fn default() -> Self {
        Self::new()
    }
}

/// One in-flight worker-import session: the [`WorkerQueue`] of
/// outstanding/queued jobs plus the long-lived [`WorkerProcess`]
/// serving them (moved in from the parked idle slot
/// [`EditorState::worker_process`] at open, moved back there when
/// the queue drains). Exists only while a job is outstanding —
/// [`EditorState::worker_import`] is `None` between jobs.
///
/// Lifecycle/kill guarantee: dropping the session (editor-state
/// drop, death/timeout/write-error teardown in
/// [`poll_worker_import`]/[`open_model_path`]) runs the process
/// `shutdown`/`Drop` path (stdin EOF, kill, reap, reader join), so
/// no worker process or thread outlives its session. A
/// superseding open does **not** drop the session (the worker is
/// mid-job): the in-flight response is discarded as stale on
/// arrival by [`poll_worker_import`] (via
/// [`should_apply_response`]) and the queued job is sent next.
/// Fields are private: hosts observe
/// routing only through [`WorkerImportRoute`] and applied scenes.
pub struct WorkerImportSession {
    /// Outstanding job + queued superseding open (see [`WorkerQueue`]).
    queue: WorkerQueue,
    /// Long-lived worker serving the queue (`None` only after an
    /// explicit park/teardown took it, moments before this session
    /// itself is dropped).
    process: Option<WorkerProcess>,
}

impl WorkerImportSession {
    /// Kill (if still present), reap, and join the reader thread
    /// via the owned process. Idempotent; safe to call from `Drop`.
    fn shutdown(&mut self) {
        if let Some(process) = self.process.as_mut() {
            process.shutdown();
        }
    }

    /// Generation id of the outstanding job (0 when none — the
    /// session only exists while a job is outstanding, so this is
    /// defensive). A superseding queued open has a higher id; see
    /// [`WorkerQueue::queued_generation`] via the session only
    /// indirectly (hosts observe routing outcomes, not the queue).
    #[must_use]
    pub fn id(&self) -> u64 {
        self.queue.pending_generation().unwrap_or(0)
    }

    /// File of the outstanding job (empty path when none).
    #[must_use]
    pub fn path(&self) -> &Path {
        self.queue.pending_path().unwrap_or_else(|| Path::new(""))
    }

    /// Whether a job is currently outstanding to the worker.
    #[must_use]
    pub fn has_pending(&self) -> bool {
        self.queue.is_busy()
    }
}

impl Drop for WorkerImportSession {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Probe `exe_dir` for a `dabi_import_worker` binary sitting next to
/// the editor executable: `<exe_dir>/dabi_import_worker` (plus
/// `<exe_dir>/dabi_import_worker.exe` on Windows). Pure filesystem
/// check — factored out with the directory as a parameter so tests
/// can point it at temp dirs (a missing sibling is exactly the
/// in-process-fallback case). `None` means "no sibling"; the caller
/// may still attempt a `PATH` lookup by spawning the bare name.
#[must_use]
pub fn locate_worker_binary_in(exe_dir: &Path) -> Option<PathBuf> {
    let plain = exe_dir.join(WORKER_BINARY_NAME);
    if plain.is_file() {
        return Some(plain);
    }
    #[cfg(windows)]
    {
        let exe = exe_dir.join(format!("{WORKER_BINARY_NAME}.exe"));
        if exe.is_file() {
            return Some(exe);
        }
    }
    None
}

/// Resolve the worker binary to spawn from an explicit environment
/// override and the editor executable's directory (pure; production
/// wiring passes [`std::env::var_os`]'s `DABI_IMPORT_WORKER_BIN`
/// result plus `current_exe`'s parent — see [`locate_worker_binary`];
/// mirrors [`settings_path_from`]'s pure-over-env style).
///
/// Search order:
///
/// 1. `env_override` ([`WORKER_BINARY_ENV_VAR`]) when set and
///    non-empty — an empty value counts as unset. The override is
///    returned **verbatim, with no existence check**: it is a hint,
///    not a mandate, so a bogus override surfaces as a spawn failure
///    at the call site and [`open_model_path`] falls back to the
///    in-process load (it does not silently fall through to steps
///    2–3 for that import).
/// 2. A sibling next to the editor executable
///    ([`locate_worker_binary_in`]: `<exe_dir>/dabi_import_worker`,
///    plus `<exe_dir>/dabi_import_worker.exe` on Windows).
///
/// `None` means neither step found anything; the caller may still
/// attempt step 3, spawning the bare [`WORKER_BINARY_NAME`] via
/// `PATH` ([`open_model_path`] does exactly that).
#[must_use]
pub fn locate_worker_binary_from(env_override: Option<&OsStr>, exe_dir: &Path) -> Option<PathBuf> {
    if let Some(override_path) = env_override.filter(|value| !value.is_empty()) {
        return Some(PathBuf::from(override_path));
    }
    locate_worker_binary_in(exe_dir)
}

/// Locate the worker binary for this process: the
/// [`WORKER_BINARY_ENV_VAR`] override first, then a sibling next to
/// the running editor executable ([`std::env::current_exe`]'s parent
/// directory) — see [`locate_worker_binary_from`] for the full search
/// order and the hint-not-a-mandate override semantics. `None` when
/// `current_exe` (or its parent) is unavailable and no override step
/// had a directory to resolve against, or when no sibling exists.
#[must_use]
pub fn locate_worker_binary() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let dir = exe.parent()?;
    let env_override = std::env::var_os(WORKER_BINARY_ENV_VAR);
    locate_worker_binary_from(env_override.as_deref(), dir)
}

/// Encode one worker job line (NDJSON): `path` always, `format` when
/// `Some`, `include_scene` only when `true` — e.g.
/// `{"path":"/abs/Box.glb","include_scene":true}`. Field order is
/// fixed (`path`, `format`, `include_scene`) and string values are
/// JSON-escaped via `serde_json`, so the encoding is deterministic
/// and byte-exact testable. (The worker parses fields by name; the
/// fixed order is for humans/tests, not the protocol.)
#[must_use]
pub fn build_worker_job_line(path: &Path, format: Option<&str>, include_scene: bool) -> String {
    fn quoted(value: &str) -> String {
        // Serializing a string cannot fail in practice; the fallback
        // keeps this panic-free on any input anyway.
        serde_json::to_string(value).unwrap_or_else(|_| "\"\"".to_owned())
    }
    let mut line = format!("{{\"path\":{}", quoted(&path.to_string_lossy()));
    if let Some(format) = format {
        line.push_str(",\"format\":");
        line.push_str(&quoted(format));
    }
    if include_scene {
        line.push_str(",\"include_scene\":true");
    }
    line.push('}');
    line
}

/// Parse one worker response line into the canonical scene it
/// carries. Pure seam (no I/O), factored for headless tests:
///
/// - malformed JSON, a non-object payload, or a missing/non-boolean
///   `ok` → `Err("malformed worker response: …")`;
/// - `{"ok": false, "error": …}` → `Err(<worker error text>)`
///   (verbatim, so the editor's fallback chaining can quote it);
/// - `{"ok": true, "result": {"scene": …}}` → the deserialized
///   [`CanonicalScene`]; a missing or ill-typed `scene` →
///   `Err("invalid scene in worker response: …")`.
pub fn parse_worker_response(line: &str) -> Result<CanonicalScene, String> {
    let value: serde_json::Value = serde_json::from_str(line)
        .map_err(|error| format!("malformed worker response: {error}"))?;
    match value.get("ok").and_then(serde_json::Value::as_bool) {
        Some(true) => {
            let scene_value = value
                .get("result")
                .and_then(|result| result.get("scene"))
                .cloned()
                .ok_or_else(|| {
                    "invalid scene in worker response: missing result.scene".to_owned()
                })?;
            serde_json::from_value(scene_value)
                .map_err(|error| format!("invalid scene in worker response: {error}"))
        }
        Some(false) => Err(value
            .get("error")
            .and_then(serde_json::Value::as_str)
            .map_or_else(
                || "malformed worker response: ok=false without error text".to_owned(),
                str::to_owned,
            )),
        None => Err("malformed worker response: missing boolean ok".to_owned()),
    }
}

/// Whether a worker response tagged `attempt_id` may still be
/// applied: only while it is the latest attempt
/// (`current_generation`, i.e. [`EditorState::import_generation`]).
/// A mismatch means the user opened another file (queued or
/// in-process) after this job was sent — the stale response is
/// silently discarded by [`poll_worker_import`].
#[must_use]
pub fn should_apply_response(attempt_id: u64, current_generation: u64) -> bool {
    attempt_id == current_generation
}

/// Apply the in-process load for `path` (today's [`load_scene_file`]
/// path) after a worker failure described by `worker_error`.
///
/// Error-surfacing decision: the worker failure is chained into
/// `load_error` **only** when the in-process load then also fails
/// (`"import worker unavailable (<worker error>); in-process load
/// failed: <load error>"`) — a fallback *success* shows no error,
/// exactly as if no worker existed (the worker failure remains
/// discoverable in code/tests, and load errors only ever describe
/// failures to load). With `worker_error: None` (non-routed opens,
/// which never try the worker — see [`worker_route_for_path`]) the
/// load error is verbatim.
fn fallback_in_process(
    state: &mut EditorState,
    doc: &mut SceneDocument,
    path: &Path,
    worker_error: Option<String>,
) {
    match load_scene_file(path) {
        Ok(loaded) => try_replace_model(state, doc, Ok(loaded)),
        Err(error) => {
            let shown = match worker_error {
                Some(worker) => {
                    format!("import worker unavailable ({worker}); in-process load failed: {error}")
                }
                None => error,
            };
            try_replace_model(state, doc, Err(shown));
        }
    }
}

/// Take the parked idle worker process out of
/// [`EditorState::worker_process`] for reuse by a new job, or —
/// when none is parked (first use, or a previous
/// death/timeout/write-error teardown dropped it) — locate and
/// spawn a fresh `dabi_import_worker --serve` process. A parked
/// process found disconnected (the worker died while idle) is
/// dropped (reaped by its `Drop`) and replaced the same way.
///
/// The binary is re-located on every spawn (env override →
/// sibling → bare `PATH` name, see [`locate_worker_binary`]), so
/// a respawn picks up env/sibling changes; a parked process is
/// reused as-is without re-locating. Errors are strings for the
/// fallback chain in [`open_model_path`]; the *parse* — the
/// expensive part — runs in the worker while the editor thread
/// only ever polls the channel.
fn take_or_spawn_worker_process(state: &mut EditorState) -> Result<WorkerProcess, String> {
    // A parked process found disconnected died while idle: the
    // `filter` drops it (kill/reap/join via its `Drop`) and a
    // fresh process is spawned below.
    if let Some(parked) = state
        .worker_process
        .take()
        .filter(|parked| !parked.is_disconnected())
    {
        return Ok(parked);
    }
    let binary = locate_worker_binary().unwrap_or_else(|| PathBuf::from(WORKER_BINARY_NAME));
    WorkerProcess::spawn(&binary)
}

/// Open the model at `path` for the Assets tab: the worker-first
/// replacement for a direct `load_scene_file` + `try_replace_model`
/// pair.
///
/// Every attempt bumps [`EditorState::import_generation`] first, so
/// any earlier in-flight worker response becomes stale on the spot
/// ([`should_apply_response`]; a non-routed open still loads
/// in-process synchronously over it, exactly as before). For
/// worker-routed files ([`worker_route_for_path`]: `.glb`, `.gltf`,
/// `.fbx`, `.obj`, `.usda`) the long-lived worker session is tried:
///
/// - **Worker idle** (no outstanding job): reuse the parked
///   process ([`EditorState::worker_process`]) or spawn one
///   (binary located by [`locate_worker_binary`] — the
///   `DABI_IMPORT_WORKER_BIN` env override first, then a sibling
///   next to the editor exe, else the bare name via `PATH`; a
///   bogus override is not a mandate, its spawn failure falls back
///   in-process like any other worker failure), record the job in
///   a fresh [`WorkerQueue`], and write its line now.
/// - **Worker busy** (one job outstanding): the protocol is
///   lockstep (see [`WorkerQueue`]), so nothing is written and
///   the (possibly just-spawned) worker is not killed — the open
///   is recorded as the queued superseding job, replacing any
///   earlier queued open. [`poll_worker_import`] sends it when
///   the in-flight response arrives (that response is then stale
///   and discarded). The route is still
///   [`WorkerImportRoute::QueuedToWorker`] (queued-or-sent).
///
/// On any failure — binary absent, spawn error, reader-thread
/// error, stdin write error — the process (if any) is torn down
/// and the file loads in-process now
/// ([`WorkerImportRoute::FellBackInProcess`], see
/// `fallback_in_process` for the error-chaining rule); the next
/// worker-routed open re-locates and respawns lazily. Note the
/// in-process fallback ([`load_scene_file`]) itself only loads
/// `.glb`/`.dabiscene`, so a routed `.fbx`/`.obj`/`.usda`/`.gltf`
/// with no reachable worker surfaces the chained
/// unsupported-extension error instead of landing. Non-routed
/// opens (`.dabiscene` load-backs, `.wav`, anything else) never
/// try the worker and behave exactly as before (a parked/in-flight
/// worker is untouched). A fresh session's [`WorkerQueue`] takes
/// its per-job timeout from [`EditorState::worker_import_timeout`]
/// ([`WORKER_IMPORT_TIMEOUT`] by default).
pub fn open_model_path(
    state: &mut EditorState,
    doc: &mut SceneDocument,
    path: &Path,
) -> WorkerImportRoute {
    state.import_generation = state.import_generation.wrapping_add(1);
    let generation = state.import_generation;
    if !worker_route_for_path(path) {
        fallback_in_process(state, doc, path, None);
        return WorkerImportRoute::FellBackInProcess;
    }
    // Worker busy: lockstep — queue the superseding open behind
    // the outstanding job without touching the worker process.
    if state.worker_import.is_some() {
        let mut queued = false;
        let mut write_error: Option<String> = None;
        if let Some(session) = state.worker_import.as_mut() {
            match session.queue.enqueue(generation, path) {
                WorkerQueueEnqueue::Queued => queued = true,
                // Defensive: a session exists only while busy, so
                // enqueue reports Queued above; ReadyToSend here
                // would mean the invariant broke — send now rather
                // than strand the job.
                WorkerQueueEnqueue::ReadyToSend => match session
                    .process
                    .as_mut()
                    .map(|process| process.send_job(path))
                {
                    Some(Ok(())) => queued = true,
                    Some(Err(error)) => write_error = Some(error),
                    None => write_error = Some("worker process unavailable".to_owned()),
                },
            }
        }
        if queued {
            return WorkerImportRoute::QueuedToWorker;
        }
        // Write failed: tear the session down (dropping it kills
        // and reaps the worker) and fall back for this file.
        state.worker_import = None;
        fallback_in_process(state, doc, path, write_error);
        return WorkerImportRoute::FellBackInProcess;
    }
    // Worker idle: reuse the parked process or spawn a fresh one,
    // then write this job's line from the main thread.
    let mut process = match take_or_spawn_worker_process(state) {
        Ok(process) => process,
        Err(error) => {
            fallback_in_process(state, doc, path, Some(error));
            return WorkerImportRoute::FellBackInProcess;
        }
    };
    let mut queue = WorkerQueue::new_with_timeout(state.worker_import_timeout);
    // Fresh queue is idle, so this records the outstanding job
    // (ReadyToSend) for the write below.
    let _ready = queue.enqueue(generation, path);
    match process.send_job(path) {
        Ok(()) => {
            state.worker_import = Some(WorkerImportSession {
                queue,
                process: Some(process),
            });
            WorkerImportRoute::QueuedToWorker
        }
        Err(error) => {
            // `process` drops here (killed/reaped by its `Drop`);
            // nothing is parked, so the next open respawns lazily.
            drop(process);
            fallback_in_process(state, doc, path, Some(error));
            WorkerImportRoute::FellBackInProcess
        }
    }
}

/// Settle the session after one response line was consumed (the
/// answered job is already popped from its [`WorkerQueue`]):
/// park the process for reuse when nothing is queued, send the
/// queued superseding job when one exists and is still the latest
/// attempt, or tear the session down + fall back in-process when
/// writing that next job fails. A queued job made stale by a
/// synchronous (non-worker) open meanwhile is dropped unsent —
/// its intent was already superseded — and the process parks.
/// Always returns `true` (a job finished this call).
fn advance_after_response(
    state: &mut EditorState,
    doc: &mut SceneDocument,
    mut session: WorkerImportSession,
    next: Option<(u64, PathBuf)>,
) -> bool {
    let Some((next_generation, next_path)) = next else {
        // Queue drained: park the long-lived process for the next
        // open (session drops empty; nothing is killed).
        state.worker_process = session.process.take();
        return true;
    };
    if !should_apply_response(next_generation, state.import_generation) {
        // Superseded by a synchronous open after it queued: never
        // send it (its response could only be discarded anyway).
        state.worker_process = session.process.take();
        return true;
    }
    match session
        .process
        .as_mut()
        .map(|process| process.send_job(&next_path))
    {
        Some(Ok(())) => {
            state.worker_import = Some(session);
        }
        Some(Err(error)) => {
            // Dead worker on write: tear down (dropping the
            // session kills/reaps it; nothing parks) and fall
            // back for the latest wanted file.
            drop(session);
            fallback_in_process(state, doc, &next_path, Some(error));
        }
        None => {
            drop(session);
            fallback_in_process(
                state,
                doc,
                &next_path,
                Some("worker process unavailable".to_owned()),
            );
        }
    }
    true
}

/// Tear the session down after a death/timeout and fall back
/// in-process for the queue's latest wanted file (queued superseding
/// open when present, else the outstanding job — see
/// [`WorkerQueue::fallback_target`]), unless that file is already
/// stale against [`EditorState::import_generation`] (a synchronous
/// open superseded it meanwhile — then discard silently, the
/// synchronous load is the user's latest intent). Dropping the
/// session kills/reaps the worker; nothing is parked, so the next
/// worker-routed open re-locates and respawns lazily. Always
/// `true` (the session finished this call).
fn teardown_and_fallback(
    state: &mut EditorState,
    doc: &mut SceneDocument,
    mut session: WorkerImportSession,
    worker_error: String,
) -> bool {
    let target = session.queue.fallback_target();
    drop(session);
    if let Some((_, path)) =
        target.filter(|(generation, _)| should_apply_response(*generation, state.import_generation))
    {
        fallback_in_process(state, doc, &path, Some(worker_error));
    }
    true
}

/// Poll the in-flight worker import (called once per frame from
/// `draw_editor_ui`, on the main/UI thread): non-blocking
/// `try_recv` on the long-lived reader thread's channel. Returns
/// `true` when a job finished this call (applied, discarded as
/// stale — with the queued superseding job sent next when one is
/// waiting — or settled into the in-process fallback).
///
/// Outcomes, in order:
///
/// - response ready + [`should_apply_response`] + parses: the
///   canonical scene goes through the shared `loaded_from_canonical`
///   constructor (identical rules to the in-process path) and is
///   applied via [`try_replace_model`];
/// - response ready but stale (a newer open attempt superseded it):
///   silently discarded — no scene change, no error (the newer
///   attempt is what the user asked for);
/// - after any consumed response: the queued superseding job, if
///   any and still latest, is written next (see
///   `advance_after_response`); otherwise the process parks idle
///   in [`EditorState::worker_process`] for reuse;
/// - response ready but unparsable / worker `ok: false`: falls back
///   to the in-process load for the same file
///   (`fallback_in_process`) — by the generation rule this implies
///   nothing is queued behind it;
/// - no response yet and the queue's per-job timeout (see
///   [`WorkerQueue::timeout`]; [`WORKER_IMPORT_TIMEOUT`] by
///   default) has passed: kill the worker session, fall back
///   in-process for the latest wanted file;
/// - reader channel disconnected (worker died silently): same
///   teardown + fallback. The next worker-routed open respawns
///   lazily.
pub fn poll_worker_import(state: &mut EditorState, doc: &mut SceneDocument) -> bool {
    let Some(mut session) = state.worker_import.take() else {
        return false;
    };
    let Some(process) = session.process.as_ref() else {
        // Defensive: a session always owns its process while a job
        // is outstanding. Settle instead of stranding it.
        let next = session.queue.response_arrived();
        return advance_after_response(state, doc, session, next);
    };
    match process.receiver.try_recv() {
        Ok(line) => {
            let answered_generation = session.queue.pending_generation().unwrap_or(0);
            let answered_path = session
                .queue
                .pending_path()
                .map_or_default(Path::to_path_buf);
            let next = session.queue.response_arrived();
            if should_apply_response(answered_generation, state.import_generation) {
                match parse_worker_response(&line) {
                    Ok(scene) => {
                        let result = loaded_from_canonical(scene, answered_path);
                        try_replace_model(state, doc, result);
                    }
                    Err(error) => fallback_in_process(state, doc, &answered_path, Some(error)),
                }
            }
            // Stale answered job (or applied/fell-back above):
            // send the queued superseding job if one is waiting
            // and still latest, else park the process for reuse.
            advance_after_response(state, doc, session, next)
        }
        Err(mpsc::TryRecvError::Empty) => {
            if session.queue.pending_expired(Instant::now()) {
                let timeout = session.queue.timeout();
                let timeout_text = if timeout >= Duration::from_secs(1) {
                    format!("timeout after {}s", timeout.as_secs())
                } else {
                    format!("timeout after {}ms", timeout.as_millis())
                };
                teardown_and_fallback(state, doc, session, timeout_text)
            } else {
                state.worker_import = Some(session);
                false
            }
        }
        Err(mpsc::TryRecvError::Disconnected) => teardown_and_fallback(
            state,
            doc,
            session,
            "worker exited without a response".to_owned(),
        ),
    }
}

/// The only supported `.dabiproject` manifest `format_version`
/// (v1, as written by `dabi new`; see [`load_project_manifest`]).
pub const PROJECT_FORMAT_VERSION: u32 = 1;

/// Maximum accepted size of a `.dabiproject` manifest file in
/// bytes (16 MiB, the same cap style as the external glTF JSON
/// cap in `dabi_import`). Larger manifests are rejected by
/// [`load_project_manifest`] before any parsing happens.
pub const MAX_PROJECT_MANIFEST_BYTES: u64 = 16 * 1024 * 1024;

/// A `.dabiproject` project manifest: the JSON document `dabi new`
/// writes into a project directory (pretty JSON, exactly these
/// four fields at v1).
///
/// - `name`: project name (`dabi new` derives it from the project
///   directory's file name).
/// - `format_version`: manifest format version; only
///   [`PROJECT_FORMAT_VERSION`] (= 1) is accepted by
///   [`load_project_manifest`].
/// - `engine_version`: engine version stamp (`"0.1.0"` at v1).
///   Recorded for information only in this slice — it is **not**
///   compared against the running editor version.
/// - `start_scene`: path of the scene to open at startup,
///   relative to the project directory (e.g.
///   `"scenes/main.dabiscene"`); validated by
///   [`load_project_manifest`] so it cannot escape the project
///   directory.
///
/// Unknown JSON fields are ignored by `serde`'s default struct
/// behaviour (forward-compatible reading of additive fields); a
/// missing or mistyped required field is a parse error.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectManifest {
    /// Project name from the manifest (`name` field).
    pub name: String,
    /// Manifest format version (`format_version` field; only
    /// [`PROJECT_FORMAT_VERSION`] is accepted).
    pub format_version: u32,
    /// Engine version stamp recorded in the manifest
    /// (`engine_version` field; informational in v1).
    pub engine_version: String,
    /// Start-scene path relative to the project directory
    /// (`start_scene` field).
    pub start_scene: String,
}

/// Validate a manifest `start_scene` against `project_dir` and
/// return `project_dir.join(start_scene)`.
///
/// Guard (documented, strict): the path must be non-empty and
/// relative, and it must contain no `..` component at all — even
/// one that would stay inside the project directory
/// (`scenes/../scenes/main.dabiscene` is rejected). `.` components
/// are allowed. Absolute paths, an empty path, and any `..`
/// component are rejected, so the returned path cannot escape
/// `project_dir` through the manifest text (symlinks inside the
/// project are a filesystem-level concern outside this guard).
fn project_start_scene_path(project_dir: &Path, start_scene: &str) -> Result<PathBuf, String> {
    if start_scene.is_empty() {
        return Err(format!(
            "invalid start_scene \"\": empty path (project directory {})",
            project_dir.display()
        ));
    }
    let relative = Path::new(start_scene);
    if relative.is_absolute() {
        return Err(format!(
            "invalid start_scene {start_scene:?}: absolute paths are not allowed (project directory {})",
            project_dir.display()
        ));
    }
    for component in relative.components() {
        match component {
            Component::ParentDir => {
                return Err(format!(
                    "invalid start_scene {start_scene:?}: escapes project directory {}",
                    project_dir.display()
                ));
            }
            Component::Prefix(_) | Component::RootDir => {
                return Err(format!(
                    "invalid start_scene {start_scene:?}: absolute paths are not allowed (project directory {})",
                    project_dir.display()
                ));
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
/// This is the manifest format written by `dabi new`
/// (`dabi_cli::run_new`): pretty JSON with `name`,
/// `format_version` 1, `engine_version`, and `start_scene`.
///
/// Discovery and error rules (all errors are strings):
/// - Exactly one file directly inside `project_dir` whose
///   extension is `dabiproject` (case-insensitive, so
///   `proj.DABIPROJECT` counts; directories with that extension
///   are ignored) is expected:
///   - zero → exactly `"no .dabiproject manifest in <dir>"`;
///   - more than one → `multiple .dabiproject manifests in <dir>: a, b`
///     with the bare file names sorted ascending, joined by `", "`.
/// - The manifest is read bounded by
///   [`MAX_PROJECT_MANIFEST_BYTES`] (16 MiB): a file larger than
///   the cap is rejected before parsing with
///   `"project manifest <path> exceeds <cap>-byte limit …"`.
///   I/O failures reading the directory or the file are reported
///   as `"read project directory <dir>: …"` / `"read <path>: …"`.
/// - JSON that does not parse as a [`ProjectManifest`] fails as
///   `"parse <path>: …"`.
/// - `format_version` other than [`PROJECT_FORMAT_VERSION`]
///   fails as exactly
///   `"unsupported project format_version N (expected 1)"`.
/// - `start_scene` is validated by the documented strict guard
///   in `project_start_scene_path` (non-empty, relative, no `..`
///   component), failing as `"invalid start_scene …"`; see that
///   helper's docs. The version check runs before the guard.
///
/// The returned start-scene path is **not** checked for existence
/// here (that is [`resolve_start_scene`]'s load step): the pair
/// this returns is exactly
/// `(manifest, project_dir.join(manifest.start_scene))`.
pub fn load_project_manifest(project_dir: &Path) -> Result<(ProjectManifest, PathBuf), String> {
    let read_dir = std::fs::read_dir(project_dir)
        .map_err(|error| format!("read project directory {}: {error}", project_dir.display()))?;
    let mut manifests: Vec<PathBuf> = Vec::new();
    for entry in read_dir {
        let entry = entry.map_err(|error| {
            format!("read project directory {}: {error}", project_dir.display())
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
        return Err(format!(
            "no .dabiproject manifest in {}",
            project_dir.display()
        ));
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
        return Err(format!(
            "multiple .dabiproject manifests in {}: {}",
            project_dir.display(),
            names.join(", ")
        ));
    }
    let Some(manifest_path) = manifests.first() else {
        // Unreachable after the emptiness check above; reported
        // with the same text rather than panicking.
        return Err(format!(
            "no .dabiproject manifest in {}",
            project_dir.display()
        ));
    };

    let file = std::fs::File::open(manifest_path)
        .map_err(|error| format!("read {}: {error}", manifest_path.display()))?;
    if let Ok(metadata) = file.metadata()
        && metadata.len() > MAX_PROJECT_MANIFEST_BYTES
    {
        return Err(format!(
            "project manifest {} exceeds {MAX_PROJECT_MANIFEST_BYTES}-byte limit ({} bytes)",
            manifest_path.display(),
            metadata.len()
        ));
    }
    let mut bytes = Vec::new();
    file.take(MAX_PROJECT_MANIFEST_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| format!("read {}: {error}", manifest_path.display()))?;
    if bytes.len() as u64 > MAX_PROJECT_MANIFEST_BYTES {
        return Err(format!(
            "project manifest {} exceeds {MAX_PROJECT_MANIFEST_BYTES}-byte limit ({} bytes)",
            manifest_path.display(),
            bytes.len()
        ));
    }

    let manifest: ProjectManifest = serde_json::from_slice(&bytes)
        .map_err(|error| format!("parse {}: {error}", manifest_path.display()))?;
    if manifest.format_version != PROJECT_FORMAT_VERSION {
        return Err(format!(
            "unsupported project format_version {} (expected {PROJECT_FORMAT_VERSION})",
            manifest.format_version
        ));
    }
    let start_scene_path = project_start_scene_path(project_dir, &manifest.start_scene)?;
    Ok((manifest, start_scene_path))
}

/// Load the manifest and the start scene of the project in
/// `project_dir`: [`load_project_manifest`] plus
/// [`load_scene_file`] on the resolved start-scene path (E9
/// extension dispatch, so a `.dabiscene` or `.glb` start scene
/// both load).
///
/// The returned scene's [`LoadedScene::source_path`] is the
/// start-scene path, so an Inspector save of a `.dabiscene`
/// start scene overwrites that file in place (same rule as a
/// direct [`load_scene_file`] load).
///
/// Errors are the [`load_project_manifest`] strings, or the
/// [`load_scene_file`] load error for the start scene — notably
/// a missing start-scene file surfaces its `load <path>: …` /
/// `read <path>: …` text, and a mesh-less start scene (such as
/// the empty scene `dabi new` scaffolds) fails with exactly
/// `"no meshes"`, the same rule as every other scene load.
fn load_project_scene(project_dir: &Path) -> Result<(ProjectManifest, LoadedScene), String> {
    let (manifest, start_scene_path) = load_project_manifest(project_dir)?;
    let loaded = load_scene_file(&start_scene_path)?;
    Ok((manifest, loaded))
}

/// Resolve and load the start scene of the project in
/// `project_dir` (see `load_project_scene` for the full
/// contract): manifest discovery/validation, traversal guard on
/// `start_scene`, then [`load_scene_file`] dispatch on the
/// resolved path. Only the [`LoadedScene`] is returned; callers
/// that also need the manifest (name, start-scene path for
/// asset seeding) call [`load_project_manifest`] themselves.
pub fn resolve_start_scene(project_dir: &Path) -> Result<LoadedScene, String> {
    Ok(load_project_scene(project_dir)?.1)
}

/// Maximum retained entries in [`EditorState::recent_projects`]
/// (the project hub's recent-projects list, v1).
pub const RECENT_PROJECTS_CAP: usize = 8;

/// Tooltip/hint for the hub's disabled "Create project" button.
/// Honest v1 wiring: the editor does not depend on `dabi_cli`
/// (where `run_new` lives), so there is no in-editor create
/// path; the button is disabled and points at the CLI instead
/// of faking a create flow.
pub const HUB_CREATE_PROJECT_HINT: &str =
    "use `dabi new <dir>` in a terminal — no in-editor create path in v1";

/// Record `path` as the most recent project in `list`
/// (most-recent-first): any existing equal entry is removed
/// first (dedupe by `PathBuf` equality), the new entry goes to
/// the front, and the list truncates to
/// [`RECENT_PROJECTS_CAP`]. An empty path is ignored (the hub's
/// text field submits nothing for blank input; this is the
/// same guard for direct callers). Pure list logic — the
/// hub's recents store is exactly this `Vec`
/// (see [`EditorState::recent_projects`]), persisted
/// best-effort by [`record_recent`].
pub fn push_recent(list: &mut Vec<PathBuf>, path: PathBuf) {
    if path.as_os_str().is_empty() {
        return;
    }
    list.retain(|existing| existing != &path);
    list.insert(0, path);
    list.truncate(RECENT_PROJECTS_CAP);
}

/// Record `path` as a hub recent on `state` and persist the
/// updated list to [`EditorState::settings_path`] (the single
/// record+persist path [`try_open_project`] uses on success):
/// [`push_recent`] updates the in-memory list, then the list is
/// saved via [`EditorSettings::save`]. The save is best-effort —
/// a failure (unwritable config dir, …) is silently ignored,
/// following this crate's library style (no `eprintln!` outside
/// tests), and never breaks the open that recorded the recent.
/// An empty path records and saves nothing (same guard as
/// [`push_recent`]).
pub fn record_recent(state: &mut EditorState, path: PathBuf) {
    if path.as_os_str().is_empty() {
        return;
    }
    push_recent(&mut state.recent_projects, path);
    let settings = EditorSettings {
        recent_projects: state.recent_projects.clone(),
    };
    let _ = settings.save(&state.settings_path);
}

/// Whether the project hub should be the Viewport tab's main
/// content: iff no project/scene is loaded (`has_project` is
/// [`hub_has_project`]'s answer). Factored out so the
/// visible/hidden rule is unit-testable without egui.
#[must_use]
pub const fn hub_should_show(has_project: bool) -> bool {
    !has_project
}

/// Whether a project (or any scene) counts as loaded for hub
/// visibility: a successful hub open recorded
/// [`EditorState::current_project_dir`], **or** any scene sits
/// in the document slot (host-seeded `--project`/`--model`
/// loads and Assets-tab scene loads included — the hub is the
/// start screen for the nothing-loaded state, so any loaded
/// scene hides it).
#[must_use]
pub fn hub_has_project(state: &EditorState, document: &SceneDocument) -> bool {
    state.current_project_dir.is_some() || document.loaded.is_some()
}

/// Whether a recent-project path no longer exists on disk
/// (checked at draw/label time; the hub keeps such entries
/// clickable-to-retry — see [`recent_project_label`]).
#[must_use]
pub fn recent_project_is_missing(path: &Path) -> bool {
    !path.exists()
}

/// Hub list label for a recent project: the path as typed/
/// recorded, plus a `" (missing)"` suffix when
/// [`recent_project_is_missing`] holds at label time.
#[must_use]
pub fn recent_project_label(path: &Path) -> String {
    if recent_project_is_missing(path) {
        format!("{} (missing)", path.display())
    } else {
        path.display().to_string()
    }
}

/// Open the project in `project_dir` through the hub: load its
/// start scene via [`resolve_start_scene`] (the same manifest +
/// [`load_scene_file`] path as the binary's `--project` flag)
/// and replace the document through [`try_replace_model`], so
/// success/failure bookkeeping (journal entry, generation
/// bump, [`EditorState::load_error`] surfacing — shown red by
/// the hub and the Assets tab) matches every other load.
/// On success only: [`EditorState::current_project_dir`] is
/// set and `project_dir` is recorded in
/// [`EditorState::recent_projects`] via [`record_recent`]
/// (which also persists the list to
/// [`EditorState::settings_path`], best-effort — a save failure
/// never breaks the open). A failed open — missing manifest,
/// missing/mesh-less start scene, … — leaves both untouched,
/// nothing persisted, and the previous scene in place, exactly
/// like a failed Assets-tab load. The exact
/// logic the hub's Open button and recent-entry clicks run,
/// factored out for headless tests.
pub fn try_open_project(state: &mut EditorState, document: &mut SceneDocument, project_dir: &Path) {
    let result = resolve_start_scene(project_dir);
    try_replace_model(state, document, result);
    // `try_replace_model` clears `load_error` only on a
    // successful execute; a load or execute failure sets it.
    if state.load_error.is_none() && document.loaded.is_some() {
        state.current_project_dir = Some(project_dir.to_path_buf());
        record_recent(state, project_dir.to_path_buf());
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

/// Save `loaded`'s canonical scene to `path` as a `.dabiscene` file,
/// with **no** terrain spec and **no** script attachments in the
/// envelope.
///
/// Delegates to [`save_loaded_scene_with_terrain`] with `None` and
/// an empty scripts list (equivalently `dabi_scene::save_scene_file`
/// over a bare envelope; byte-identical to the historical
/// `dabi_scene::save_scene` output): the save is atomic — the scene
/// is fully serialized first, written and synced to a sibling
/// `<path>.tmp`, then renamed over `path`, so an existing
/// destination is replaced wholesale and left untouched on any
/// error (POSIX rename; see `dabi_scene` crate docs for the Windows
/// caveat). The scene's additive serde fields (skins, textures,
/// animations) round-trip through the envelope, so a Fox save/load
/// preserves its 1 skin and clips (pinned by the tests below).
///
/// Only the scene is written: `loaded.mesh_index`/`base_color` are
/// viewport derivations the loader recomputes on load. Errors are the
/// `dabi_scene` error's `Display` text. Callers holding a terrain
/// spec or script attachments must use
/// [`save_loaded_scene_with_terrain`] (the Inspector save action
/// does), or both are silently dropped.
pub fn save_loaded_scene(loaded: &LoadedScene, path: &Path) -> Result<(), String> {
    save_loaded_scene_with_terrain(loaded, path, None, Vec::new())
}

/// Save `loaded`'s canonical scene plus the envelope `terrain` spec
/// and `scripts` attachment records to `path` as a `.dabiscene`
/// file: the envelope-aware counterpart of [`save_loaded_scene`],
/// delegating to `dabi_scene::save_scene_file` (same atomic
/// contract).
///
/// The spec is run through [`clamped_terrain_spec`] before writing,
/// so the envelope on disk always satisfies the terrain generation
/// ranges (a cap/repair, never a silent field drop: `Some` stays
/// `Some`, `None` writes no `terrain` key). `scripts` is written
/// verbatim in the given order (an empty vec writes no `scripts`
/// key, byte-identical to pre-persistence files). Errors are the
/// `dabi_scene` error's `Display` text.
pub fn save_loaded_scene_with_terrain(
    loaded: &LoadedScene,
    path: &Path,
    terrain: Option<TerrainSpec>,
    scripts: Vec<ScriptRef>,
) -> Result<(), String> {
    let mut file = dabi_scene::SceneFile::new(loaded.scene.clone());
    file.terrain = terrain.map(clamped_terrain_spec);
    file.scripts = scripts;
    dabi_scene::save_scene_file(path, &file).map_err(|error| error.to_string())
}

/// Convert session attachments to their persisted [`ScriptRef`]
/// records for a save of `scene`: each attachment's node index is
/// resolved to that node's name in `scene` (the stable-across-edits
/// key; see [`ScriptRef`]), and its path is stored as the attached
/// string verbatim (relative preserved; absolute preserved — see
/// the portability caveat on [`ScriptRef`]). Attach order is
/// preserved.
///
/// Silent skips (documented v1, mirroring [`clamped_terrain_spec`]'s
/// repair-don't-fail stance — a save must not fail over one stale
/// attachment, and no count is surfaced): an attachment whose
/// `node_index` is out of range for `scene`, and an attachment
/// whose path is not valid UTF-8 (`Path::to_str` is `None`).
fn script_refs_from_attachments(
    attachments: &[ScriptAttachment],
    scene: &CanonicalScene,
) -> Vec<ScriptRef> {
    let mut refs = Vec::with_capacity(attachments.len());
    for attachment in attachments {
        // Out-of-range index (scene replaced/shrunk since attach):
        // skip silently — there is no name to key the record by.
        let Some(node) = scene.nodes.get(attachment.node_index) else {
            continue;
        };
        // Non-UTF-8 paths cannot be stored in the JSON envelope:
        // skip silently rather than lossy-mangling the path.
        let Some(script_path) = attachment.path.to_str() else {
            continue;
        };
        refs.push(ScriptRef {
            node_name: node.name.clone(),
            script_path: script_path.to_owned(),
        });
    }
    refs
}

/// Perform one Inspector "Save scene" action against `loaded`:
/// derive the sibling target with [`scene_save_path_for`] from
/// `loaded.source_path`, save with
/// [`save_loaded_scene_with_terrain`] carrying
/// `state.terrain_spec` into the envelope (so a terrain authored in
/// the Inspector Terrain section, or restored by
/// [`apply_open_scene_envelope`], survives the save; a `None` spec
/// writes the historical terrain-less envelope) and
/// `state.script_attachments` converted to name-keyed [`ScriptRef`]
/// records against `loaded`'s scene (see
/// `script_refs_from_attachments`; an empty attachment list writes
/// no `scripts` key), and record the outcome in `state`. When
/// `loaded.source_path` is itself a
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
/// viewport texture. Saving also does **not** clear
/// `state.journal` (documented v1 behavior: there is no dirty-state
/// tracking, so undo history survives a save). This is the exact logic the Inspector button
/// runs, factored out for headless unit tests (the button click
/// itself is egui behavior).
pub fn apply_save_action(state: &mut EditorState, loaded: &LoadedScene) -> Result<PathBuf, String> {
    let target = scene_save_path_for(&loaded.source_path);
    let scripts = script_refs_from_attachments(&state.script_attachments, &loaded.scene);
    match save_loaded_scene_with_terrain(loaded, &target, state.terrain_spec, scripts) {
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

/// Repair value written by [`sanitize_terrain_spec`] when a spec's
/// `size` is not finite-positive: the smallest size the Inspector
/// Terrain sliders offer. (A finite positive size below this is
/// *valid* per terrain generation and is preserved untouched — this
/// is a repair for invalid values only, not a minimum clamp.)
pub const MIN_TERRAIN_SIZE_REPAIR: f32 = 1.0;

/// Clamp/repair `spec` in place so it satisfies the terrain
/// generation ranges (`dabi_render`'s terrain validation: finite
/// `size > 0`, `resolution` in `1..=512`
/// ([`dabi_render::MAX_TERRAIN_RESOLUTION`]), `octaves` in `1..=8`
/// ([`dabi_render::MAX_TERRAIN_OCTAVES`]), finite `base_height` with
/// finite `base_height ± amplitude`, finite `amplitude >= 0`; `seed`
/// accepts any `u32`):
///
/// - `size`: non-finite or `<= 0.0` → [`MIN_TERRAIN_SIZE_REPAIR`];
///   any other finite positive value is kept (no upper clamp —
///   generation validates the same way; the Inspector slider bounds
///   interactive edits to `1.0..=1000.0`).
/// - `resolution` / `octaves`: clamped into their generation ranges.
/// - `seed`: untouched (every `u32` is a valid, distinct seed).
/// - `amplitude`: non-finite or negative → `0.0`.
/// - `base_height`: non-finite → `0.0`; if `base_height ± amplitude`
///   would then be non-finite (overflow), `base_height` → `0.0`,
///   after which the extremes are finite because `amplitude` itself
///   is finite by then.
/// - `base_color`: non-finite components → `0.0` (range otherwise
///   untouched: generation imposes no color range, and `NaN` must
///   never reach JSON/`f32` math downstream).
///
/// Pure function over the spec; the Inspector Terrain sliders call
/// it after every edit frame, and [`set_terrain_spec`] /
/// [`save_loaded_scene_with_terrain`] apply it on their paths.
pub fn sanitize_terrain_spec(spec: &mut TerrainSpec) {
    if !spec.size.is_finite() || spec.size <= 0.0 {
        spec.size = MIN_TERRAIN_SIZE_REPAIR;
    }
    spec.resolution = spec
        .resolution
        .clamp(1, dabi_render::MAX_TERRAIN_RESOLUTION);
    spec.octaves = spec.octaves.clamp(1, dabi_render::MAX_TERRAIN_OCTAVES);
    if !spec.amplitude.is_finite() || spec.amplitude < 0.0 {
        spec.amplitude = 0.0;
    }
    if !spec.base_height.is_finite() {
        spec.base_height = 0.0;
    }
    if !(spec.base_height + spec.amplitude).is_finite()
        || !(spec.base_height - spec.amplitude).is_finite()
    {
        spec.base_height = 0.0;
    }
    for component in &mut spec.base_color {
        if !component.is_finite() {
            *component = 0.0;
        }
    }
}

/// [`sanitize_terrain_spec`] as a pure value-to-value function:
/// returns the clamped/repaired copy of `spec`.
#[must_use]
pub fn clamped_terrain_spec(mut spec: TerrainSpec) -> TerrainSpec {
    sanitize_terrain_spec(&mut spec);
    spec
}

/// "Add terrain" (Inspector Terrain section): set
/// `state.terrain_spec` to `Some(TerrainSpec::default())` (the
/// render-terrain defaults; sanitizing a default is a no-op),
/// replacing any existing spec. State-only v1: **not**
/// undo-journaled — Undo never removes an added terrain (see the
/// [`EditorState::terrain_spec`] field docs).
pub fn add_terrain(state: &mut EditorState) {
    state.terrain_spec = Some(clamped_terrain_spec(TerrainSpec::default()));
}

/// "Remove terrain" (Inspector Terrain section): clear
/// `state.terrain_spec` to `None` (the next envelope save writes no
/// `terrain` key). State-only v1: **not** undo-journaled.
pub fn remove_terrain(state: &mut EditorState) {
    state.terrain_spec = None;
}

/// Replace `state.terrain_spec` with `Some(spec)` after
/// [`clamped_terrain_spec`]: the programmatic edit entry point
/// (hosts/tests); the Inspector sliders mutate the stored spec and
/// re-sanitize per frame instead. State-only v1: **not**
/// undo-journaled.
pub fn set_terrain_spec(state: &mut EditorState, spec: TerrainSpec) {
    state.terrain_spec = Some(clamped_terrain_spec(spec));
}

/// Load a scene file *with its envelope terrain spec and script
/// attachments*: the envelope-aware counterpart of
/// [`load_scene_file`] for callers (hosts / a future load button)
/// that want the spec restored into
/// [`EditorState::terrain_spec`] and the attachments into
/// [`EditorState::script_attachments`] via
/// [`apply_open_scene_envelope`].
///
/// Dispatch mirrors [`load_scene_file`] (case-insensitive):
/// - `dabiscene` → `dabi_scene::load_scene_file_envelope`, errors as
///   `load <path>: …`; the returned spec is the envelope's `terrain`
///   (`None` for legacy terrain-less files) and the returned scripts
///   are the envelope's `scripts` records (empty for legacy
///   script-less files).
/// - `glb` → [`load_scene`] with spec `None` and no scripts (GLB
///   has no envelope).
/// - anything else → the same `Err("unsupported scene file
///   extension: …")` as [`load_scene_file`], before filesystem access.
///
/// Both paths funnel through the same `loaded_from_canonical` rule
/// (mesh-less scenes error `"no meshes"`, exactly as
/// [`load_scene_file`]).
pub fn open_scene_envelope(
    path: &Path,
) -> Result<(LoadedScene, Option<TerrainSpec>, Vec<ScriptRef>), String> {
    let extension = path.extension().and_then(|ext| ext.to_str()).unwrap_or("");
    if extension.eq_ignore_ascii_case("glb") {
        Ok((load_scene(path)?, None, Vec::new()))
    } else if extension.eq_ignore_ascii_case("dabiscene") {
        let file = dabi_scene::load_scene_file_envelope(path)
            .map_err(|error| format!("load {}: {error}", path.display()))?;
        let terrain = file.terrain;
        let scripts = file.scripts;
        Ok((
            loaded_from_canonical(file.scene, path.to_path_buf())?,
            terrain,
            scripts,
        ))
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

/// Apply an [`open_scene_envelope`] result: the load pair of the
/// Inspector save action ([`apply_save_action`]). On success the
/// scene replaces the document slot through exactly
/// [`try_replace_model`]'s journal transaction + bookkeeping, and —
/// only when that replacement actually applied (detected by the
/// documented `model_generation` bump) — `state.terrain_spec`
/// becomes the envelope's spec (`Some` or `None`, so opening a
/// terrain-less envelope clears any previous spec) and
/// `state.script_attachments` is **replaced** by the envelope's
/// restored attachments (see `restore_script_attachments`);
/// opening a script-less envelope therefore clears the list, the
/// same envelope-is-truth rule as the terrain spec — stale
/// index-keyed attachments from the previous scene must not leak
/// onto the new scene's nodes). On any error only `load_error` is
/// set (via [`try_replace_model`]'s error branch) and both
/// `terrain_spec` and `script_attachments` are left untouched,
/// mirroring the old scene being retained.
///
/// Note the v1 scope: the Inspector has no load button today, so
/// this pair is the wiring hosts/future buttons use; the existing
/// Assets-tab and initial/project loads keep going through
/// [`load_scene_file`] + [`try_replace_model`] and leave both
/// `terrain_spec` and `script_attachments` untouched (see the
/// field docs).
pub fn apply_open_scene_envelope(
    state: &mut EditorState,
    doc: &mut SceneDocument,
    result: Result<(LoadedScene, Option<TerrainSpec>, Vec<ScriptRef>), String>,
) {
    match result {
        Ok((loaded, terrain, scripts)) => {
            let generation_before = state.model_generation;
            try_replace_model(state, doc, Ok(loaded));
            if state.model_generation != generation_before {
                state.terrain_spec = terrain;
                restore_script_attachments(state, doc, &scripts);
            }
        }
        Err(error) => try_replace_model(state, doc, Err(error)),
    }
}

/// Restore envelope [`ScriptRef`] records into
/// `state.script_attachments` after `doc` was replaced by
/// [`apply_open_scene_envelope`]: the list is first cleared (the
/// envelope is the truth — see that fn's docs), then each record is
/// resolved against the **new** document by node name (the
/// **first** node with a matching name wins; `CanonicalScene` does
/// not guarantee unique names, and an empty `node_name` matches the
/// first unnamed node) and applied through [`attach_script`], so
/// the manual-attach rules hold verbatim: the script file must
/// exist at restore time (the stored path as-is — relative paths
/// resolve against the working directory, absolute paths as
/// written), and duplicate `(node, path)` records dedupe to one
/// attachment.
///
/// Records that do not resolve (no node with that name) or whose
/// script file is missing are skipped and counted; when the count
/// is non-zero, [`EditorState::script_attach_error`] becomes
/// `"<n> script attachment(s) could not be restored"` (overriding
/// the per-record attach error `attach_script` wrote). When nothing
/// was skipped the attach error is cleared. If the document holds
/// no scene (unreachable after a successful replacement, kept as a
/// fail-closed guard), every record counts as skipped.
fn restore_script_attachments(state: &mut EditorState, doc: &SceneDocument, scripts: &[ScriptRef]) {
    state.script_attachments.clear();
    let mut skipped = 0_usize;
    match &doc.loaded {
        Some(loaded) => {
            for record in scripts {
                let resolved = loaded
                    .scene
                    .nodes
                    .iter()
                    .position(|node| node.name == record.node_name)
                    .is_some_and(|node_index| {
                        attach_script(state, node_index, Path::new(&record.script_path))
                    });
                if !resolved {
                    skipped += 1;
                }
            }
        }
        None => skipped = scripts.len(),
    }
    if skipped > 0 {
        state.script_attach_error = Some(format!(
            "{skipped} script attachment(s) could not be restored"
        ));
    } else {
        state.script_attach_error = None;
    }
}

/// Draw the Inspector "Terrain" authoring section (called from the
/// Inspector tab right below the save-scene section): an
/// "Add terrain" button when `state.terrain_spec` is `None`, else
/// direct sliders/drag for `size` / `resolution` / `seed` /
/// `octaves` / `base_height` / `amplitude` over
/// [`EditorState::terrain_spec`] (re-sanitized by
/// [`sanitize_terrain_spec`] after each frame's edits, so the
/// generation ranges always hold) plus a "Remove terrain" button.
///
/// Honest v1 limits (also on the field docs): edits here are
/// state-only — **not undo-journaled** and not reflected into the
/// loaded scene's meshes/materials (the spec only reaches disk
/// through the envelope on save, and reaches the runtime terrain
/// only when a runtime loads that envelope). `base_color` is not
/// edited here (preserved verbatim from load/default through
/// saves); reflect-registry rows for the spec are follow-up work.
fn draw_terrain_authoring_section(ui: &mut egui::Ui, state: &mut EditorState) {
    ui.label("Terrain");
    if state.terrain_spec.is_none() {
        if ui.button("Add terrain").clicked() {
            add_terrain(state);
        }
        return;
    }
    let mut remove_clicked = false;
    if let Some(spec) = &mut state.terrain_spec {
        ui.add(egui::Slider::new(&mut spec.size, 1.0..=1000.0).text("terrain size"));
        ui.add(
            egui::Slider::new(
                &mut spec.resolution,
                1..=dabi_render::MAX_TERRAIN_RESOLUTION,
            )
            .text("terrain resolution"),
        );
        ui.add(egui::DragValue::new(&mut spec.seed).prefix("terrain seed "));
        ui.add(
            egui::Slider::new(&mut spec.octaves, 1..=dabi_render::MAX_TERRAIN_OCTAVES)
                .text("terrain octaves"),
        );
        ui.add(
            egui::Slider::new(&mut spec.base_height, -100.0..=100.0).text("terrain base height"),
        );
        ui.add(egui::Slider::new(&mut spec.amplitude, 0.0..=100.0).text("terrain amplitude"));
        sanitize_terrain_spec(spec);
        remove_clicked = ui.button("Remove terrain").clicked();
    }
    if remove_clicked {
        remove_terrain(state);
    }
    ui.label("terrain edits are not undo-journaled in v1");
}

/// Pre-order DFS worker for [`extract_prefab`]: records visit
/// order, old→new positions, and the traversed tree edges
/// (shared/cycle/OOB children skipped).
fn collect_prefab_subtree(
    scene: &CanonicalScene,
    node: usize,
    order: &mut Vec<usize>,
    position: &mut [Option<usize>],
    tree_children: &mut [Vec<usize>],
) {
    position[node] = Some(order.len());
    order.push(node);
    for &child in &scene.nodes[node].children {
        if child >= scene.nodes.len() || position[child].is_some() {
            continue;
        }
        tree_children[node].push(child);
        collect_prefab_subtree(scene, child, order, position, tree_children);
    }
}

/// Extract the subtree rooted at `root` into a standalone
/// [`PrefabData`] template (Inspector "Save selected node as
/// prefab"; pure, unit-tested below).
///
/// Rules (v1, documented losses included):
/// - **Nodes:** pre-order DFS from `root` (children in source order),
///   each reachable node copied once (shared/cycle back-edges are
///   single-copy tree edges, mirroring [`flatten_hierarchy`]'s
///   cycle omission). Template children are remapped by old→new
///   position; the subtree root becomes template node 0. Instance
///   bookkeeping (`prefab_source`/`prefab_overrides`) is cleared on
///   every template node — the prefab becomes a plain template.
/// - **Meshes/materials/textures:** only entries referenced by
///   subtree nodes/meshes are collected (first-appearance order) and
///   remapped. Out-of-range references are dropped to `None`
///   (defensive; importers validate).
/// - **Animations:** *all* scene clips are included with samplers
///   cloned verbatim (even if a clip ends up with no channels);
///   channels targeting nodes outside the subtree are filtered out,
///   the rest remapped to template-local indices.
/// - **Skins:** a skin referenced by a subtree node's `skin` is
///   included only when *every* joint lies inside the subtree
///   (all-or-nothing v1 rule: joints outside would dangle); skipped
///   skins leave the template node's `skin` as `None`. An included
///   skin's `skeleton` is kept only when it also lies inside the
///   subtree, else dropped to `None`.
/// - **Bodies:** bodies bound to subtree nodes are included,
///   remapped. **Audios:** always empty — the schema binds no audio
///   to a node, so nothing is "referenced by the subtree".
///
/// The prefab name is the root node's name, or `"Prefab"` when
/// unnamed. `Err` only when `root` is out of range.
#[allow(clippy::too_many_lines)]
pub fn extract_prefab(scene: &CanonicalScene, root: usize) -> Result<PrefabData, String> {
    let Some(root_node) = scene.nodes.get(root) else {
        return Err(format!("node {root} out of range"));
    };
    let name = if root_node.name.is_empty() {
        "Prefab".to_owned()
    } else {
        root_node.name.clone()
    };

    // Pre-order DFS collecting the subtree exactly once.
    let mut order: Vec<usize> = Vec::new();
    let mut position: Vec<Option<usize>> = vec![None; scene.nodes.len()];
    let mut tree_children: Vec<Vec<usize>> = vec![Vec::new(); scene.nodes.len()];
    collect_prefab_subtree(scene, root, &mut order, &mut position, &mut tree_children);
    let in_subtree = |node: usize| position.get(node).copied().flatten();

    // Referenced meshes/materials/textures, first-appearance order.
    let mut mesh_map: Vec<Option<usize>> = vec![None; scene.meshes.len()];
    let mut material_map: Vec<Option<usize>> = vec![None; scene.materials.len()];
    let mut texture_map: Vec<Option<usize>> = vec![None; scene.textures.len()];
    let mut meshes_old: Vec<usize> = Vec::new();
    let mut materials_old: Vec<usize> = Vec::new();
    let mut textures_old: Vec<usize> = Vec::new();
    for &old in &order {
        if let Some(mesh) = scene.nodes[old].mesh
            && mesh < scene.meshes.len()
            && mesh_map[mesh].is_none()
        {
            mesh_map[mesh] = Some(meshes_old.len());
            meshes_old.push(mesh);
            if let Some(mat) = scene.meshes[mesh].material
                && mat < scene.materials.len()
                && material_map[mat].is_none()
            {
                material_map[mat] = Some(materials_old.len());
                materials_old.push(mat);
                if let Some(tex) = scene.materials[mat].base_color_texture
                    && tex < scene.textures.len()
                    && texture_map[tex].is_none()
                {
                    texture_map[tex] = Some(textures_old.len());
                    textures_old.push(tex);
                }
            }
        }
    }

    // Skins: all-or-nothing on joints (see docs).
    let mut skin_map: Vec<Option<usize>> = vec![None; scene.skins.len()];
    let mut skin_decided: Vec<bool> = vec![false; scene.skins.len()];
    let mut skins: Vec<SkinData> = Vec::new();
    for &old in &order {
        let Some(old_skin) = scene.nodes[old].skin else {
            continue;
        };
        if old_skin >= scene.skins.len() || skin_decided[old_skin] {
            continue;
        }
        skin_decided[old_skin] = true;
        let skin = &scene.skins[old_skin];
        if skin.joints.iter().all(|joint| in_subtree(*joint).is_some()) {
            skin_map[old_skin] = Some(skins.len());
            skins.push(SkinData {
                name: skin.name.clone(),
                joints: skin.joints.iter().filter_map(|j| in_subtree(*j)).collect(),
                inverse_bind_matrices: skin.inverse_bind_matrices.clone(),
                skeleton: skin.skeleton.and_then(in_subtree),
            });
        }
    }

    let materials = materials_old
        .iter()
        .map(|&old| {
            let mut cloned = scene.materials[old].clone();
            cloned.base_color_texture = scene.materials[old]
                .base_color_texture
                .and_then(|tex| texture_map[tex]);
            cloned
        })
        .collect();
    let meshes = meshes_old
        .iter()
        .map(|&old| {
            let mut cloned = scene.meshes[old].clone();
            cloned.material = scene.meshes[old].material.and_then(|mat| material_map[mat]);
            cloned
        })
        .collect();
    let textures = textures_old
        .iter()
        .map(|&old| scene.textures[old].clone())
        .collect();

    let nodes = order
        .iter()
        .map(|&old| {
            let mut cloned = scene.nodes[old].clone();
            cloned.children = tree_children[old]
                .iter()
                .filter_map(|c| position[*c])
                .collect();
            cloned.mesh = scene.nodes[old]
                .mesh
                .and_then(|mesh| mesh_map.get(mesh).copied().flatten());
            cloned.skin = scene.nodes[old]
                .skin
                .and_then(|skin| skin_map.get(skin).copied().flatten());
            cloned.prefab_source = None;
            cloned.prefab_overrides = Vec::new();
            cloned
        })
        .collect();

    let animations = scene
        .animations
        .iter()
        .map(|clip| {
            let mut cloned = clip.clone();
            cloned
                .channels
                .retain(|channel| in_subtree(channel.target_node).is_some());
            for channel in &mut cloned.channels {
                channel.target_node = in_subtree(channel.target_node).unwrap_or(0);
            }
            cloned
        })
        .collect();

    let bodies = scene
        .bodies
        .iter()
        .filter_map(|body| {
            in_subtree(body.node).map(|node| dabi_asset_types::BodyDef { node, ..*body })
        })
        .collect();

    Ok(PrefabData {
        name: name.clone(),
        template: CanonicalScene {
            name,
            nodes,
            meshes,
            materials,
            textures,
            animations,
            skins,
            audios: Vec::new(),
            bodies,
            prefabs: Vec::new(),
        },
    })
}

/// Deterministic sibling `.dabiprefab` path for saving node `node_name`
/// from the scene at `source_path` (pure path computation; tested):
/// `<source dir>/<source stem>_<sanitized node name>.dabiprefab`,
/// where sanitization keeps ASCII alphanumerics, `-` and `_`, maps
/// every other character to `_`, and an empty node name falls back to
/// `"Prefab"`. A source path without a file stem uses stem `"scene"`.
#[must_use]
pub fn prefab_save_path_for(source_path: &Path, node_name: &str) -> PathBuf {
    let sanitized: String = node_name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let sanitized = if sanitized.is_empty() {
        "Prefab".to_owned()
    } else {
        sanitized
    };
    let stem = source_path.file_stem().map_or_else(
        || "scene".to_owned(),
        |stem| stem.to_string_lossy().into_owned(),
    );
    let file_name = format!("{stem}_{sanitized}.dabiprefab");
    match source_path.parent() {
        Some(parent) => parent.join(file_name),
        None => PathBuf::from(file_name),
    }
}

/// Perform one Inspector "Save selected node as prefab" action:
/// extract the subtree at `root` ([`extract_prefab`]), save it
/// atomically to [`prefab_save_path_for`] beside
/// `loaded.source_path` via `dabi_scene::save_prefab`, and record the
/// outcome in `state`.
///
/// - On `Ok`: `state.prefab_status` becomes
///   `"Saved prefab: <path>"`, `state.load_error` clears, the asset
///   list refreshes ([`refresh_assets`]) so the new file appears,
///   and `Ok(path)` is returned.
/// - On `Err`: `state.load_error` is set (previous `prefab_status`
///   kept) and the error text is returned. This is the exact logic
///   the Inspector button runs, factored out for headless tests.
pub fn apply_save_prefab_action(
    state: &mut EditorState,
    loaded: &LoadedScene,
    root: usize,
) -> Result<PathBuf, String> {
    let prefab = match extract_prefab(&loaded.scene, root) {
        Ok(prefab) => prefab,
        Err(error) => {
            state.load_error = Some(error.clone());
            return Err(error);
        }
    };
    let target = prefab_save_path_for(&loaded.source_path, &prefab.name);
    match dabi_scene::save_prefab(&target, &prefab) {
        Ok(()) => {
            state.prefab_status = Some(format!("Saved prefab: {}", target.display()));
            state.load_error = None;
            refresh_assets(state);
            Ok(target)
        }
        Err(error) => {
            let message = error.to_string();
            state.load_error = Some(message.clone());
            Err(message)
        }
    }
}

/// One `.glb`/`.dabiscene`/`.dabiprefab`/`.luau` file listed by the
/// Assets tab (see [`list_asset_files`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssetEntry {
    /// Full path (`dir.join(file_name)` shape); the path the Assets
    /// tab dispatches on click (`load_scene_file` for scenes,
    /// `dabi_scene::load_prefab` for prefabs, script selection for
    /// `.luau`).
    pub path: PathBuf,
    /// Bare file name (e.g. `"Box.glb"`), used for sorting and labels.
    pub file_name: String,
    /// File size in bytes from metadata; `0` when metadata could not
    /// be read for a listed file (see [`list_asset_files`]).
    pub size_bytes: u64,
}

/// List the asset files directly inside `dir` (non-recursive),
/// for the Assets tab: `.glb`, `.dabiscene`, `.dabiprefab` and
/// `.luau` files (`.luau` entries are runnable scripts, not loadable
/// scenes — see [`is_script_asset`]; `.dabiprefab` entries instantiate
/// on click — see [`is_prefab_asset`]). Pure filesystem read: no
/// GPU/UI access.
///
/// Rules:
/// - Files only (`Path::is_file`, which follows symlinks): a
///   directory named `x.glb`/`x.dabiscene`/`x.dabiprefab`/`x.luau` is
///   ignored, as are other non-files.
/// - Extension must be `glb`, `dabiscene`, `dabiprefab` or `luau`,
///   case-insensitive (`.GLB`/`.DABISCENE`/`.DABIPREFAB`/`.LUAU`
///   count); non-UTF-8 extensions are skipped.
/// - Sorted by `file_name` ascending (plain `String` order, mixed
///   across extensions: e.g. `Box.dabiscene` sorts beside
///   `Box.glb`, not in a separate group).
/// - `size_bytes` comes from `std::fs::metadata`; if metadata fails
///   for a listed file (e.g. it vanished between `read_dir` and the
///   stat), the size falls back to `0` — documented, never panics.
/// - An unreadable/missing `dir` yields an empty `Vec` (documented):
///   the Assets tab then shows the directory text plus its
///   "No .glb, .dabiscene, .dabiprefab or .luau assets in this
///   directory" label.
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
                extension.eq_ignore_ascii_case("glb")
                    || extension.eq_ignore_ascii_case("dabiscene")
                    || extension.eq_ignore_ascii_case("dabiprefab")
                    || extension.eq_ignore_ascii_case("luau")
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

/// Maximum `.luau` source size the Assets Script panel will read
/// and run (1 MiB, documented v1 cap): larger files are rejected
/// with an `Err` status before any host work.
pub const SCRIPT_SOURCE_MAX_BYTES: usize = 1024 * 1024;

/// Maximum retained `dabi.log` lines in
/// [`EditorState::script_log_lines`] (drop-oldest on overflow).
pub const SCRIPT_LOG_CAP: usize = 100;

/// Whether `path` names a runnable script asset (extension
/// `luau`, case-insensitive). The Assets tab uses this to route a
/// click to script selection instead of scene loading
/// ([`load_scene_file`] rejects `.luau` as a scene).
#[must_use]
pub fn is_script_asset(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("luau"))
}

/// Whether `path` names a prefab asset (extension `dabiprefab`,
/// case-insensitive). The Assets tab routes a click on one to
/// instantiation ([`try_instantiate_prefab`]) instead of scene
/// loading ([`load_scene_file`] rejects `.dabiprefab` as a scene).
#[must_use]
pub fn is_prefab_asset(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("dabiprefab"))
}

/// Read a script file for [`execute_script_request`], bounded by
/// [`SCRIPT_SOURCE_MAX_BYTES`]. Errors are `read <path>: …` for
/// I/O and UTF-8 failures (so the status text contains `"read"`),
/// and `script too large: …` past the cap.
fn read_script_source(path: &Path) -> Result<String, String> {
    // Metadata pre-check so an oversized file is rejected without
    // allocating its full contents first (best-effort; the
    // post-read length check below still applies).
    if let Ok(metadata) = std::fs::metadata(path)
        && metadata.len() > SCRIPT_SOURCE_MAX_BYTES as u64
    {
        return Err(format!(
            "script too large: {} bytes (max {SCRIPT_SOURCE_MAX_BYTES})",
            metadata.len()
        ));
    }
    let bytes = std::fs::read(path).map_err(|error| format!("read {}: {error}", path.display()))?;
    if bytes.len() > SCRIPT_SOURCE_MAX_BYTES {
        return Err(format!(
            "script too large: {} bytes (max {SCRIPT_SOURCE_MAX_BYTES})",
            bytes.len()
        ));
    }
    String::from_utf8(bytes)
        .map_err(|error| format!("read {}: invalid UTF-8: {error}", path.display()))
}

/// Append captured `dabi.log` lines to `state.script_log_lines`,
/// dropping the oldest past [`SCRIPT_LOG_CAP`].
fn append_script_logs(state: &mut EditorState, logs: Vec<String>) {
    state.script_log_lines.extend(logs);
    let excess = state.script_log_lines.len().saturating_sub(SCRIPT_LOG_CAP);
    if excess > 0 {
        state.script_log_lines.drain(..excess);
    }
}

/// Read `path` (bounded, see [`SCRIPT_SOURCE_MAX_BYTES`]) and run
/// it on `host`, creating the host lazily on first use, then fold
/// the outcome into `state`: `dabi.log` lines are drained via
/// `take_logs` into [`EditorState::script_log_lines`] (capped,
/// drop-oldest) even when the chunk fails, and
/// [`EditorState::script_status`] becomes `"Ok: ran <path>"` or
/// `"Err: <error>"`. The chunk name is the file stem (e.g.
/// `hello` for `hello.luau`), passed to
/// `ScriptHost::run(stem, source)` (which names it `=dabi:<stem>`).
///
/// Host creation failure (`ScriptHost::new` returns
/// `ScriptError::HostError`) maps to an `"Err: script host setup
/// failed: …"` status and leaves `host` as `None`, so a later run
/// retries creation. A failed chunk never poisons the host: the
/// next call reuses the same `ScriptHost` (globals persist between
/// runs, per `dabi_script` semantics). The script runs in the
/// host's own ECS world — separate from the editor scene and from
/// PIE (allowed during PIE; never mutates the canonical scene).
pub fn execute_script_request(
    state: &mut EditorState,
    host: &mut Option<dabi_script::ScriptHost>,
    path: &Path,
) {
    let source = match read_script_source(path) {
        Ok(source) => source,
        Err(error) => {
            state.script_status = Some(format!("Err: {error}"));
            return;
        }
    };
    if host.is_none() {
        match dabi_script::ScriptHost::new() {
            Ok(created) => *host = Some(created),
            Err(error) => {
                state.script_status = Some(format!("Err: script host setup failed: {error}"));
                return;
            }
        }
    }
    let Some(host) = host.as_mut() else {
        state.script_status =
            Some("Err: script host setup failed: host missing after creation".to_owned());
        return;
    };
    let stem = path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .filter(|stem| !stem.is_empty())
        .unwrap_or("script");
    let result = host.run(stem, &source);
    let logs = host.take_logs();
    append_script_logs(state, logs);
    state.script_status = Some(match result {
        Ok(()) => format!("Ok: ran {}", path.display()),
        Err(error) => format!("Err: {error}"),
    });
}

/// Consume [`EditorState::script_run_request`] (the Assets Run
/// button's flag): when set, clear it and
/// [`execute_script_request`] that path against `host`; no flag is
/// a no-op. Returns `true` iff a request was consumed. The
/// windowed host calls this at frame start (after the previous
/// frame's UI pass set the flag, mirroring
/// [`handle_pie_requests`]' 1-frame transition), so status/log
/// updates land in the same frame's Assets UI.
pub fn handle_script_run_request(
    state: &mut EditorState,
    host: &mut Option<dabi_script::ScriptHost>,
) -> bool {
    let Some(path) = state.script_run_request.take() else {
        return false;
    };
    execute_script_request(state, host, &path);
    true
}

/// One per-node Luau script attachment (see
/// [`EditorState::script_attachments`]): the scene node index the
/// script drives during PIE plus the `.luau` file to load at PIE
/// start. Persisted into the `.dabiscene` envelope as a name-keyed
/// [`ScriptRef`] on the Inspector save path and restored on the
/// envelope open path (see the field docs on
/// [`EditorState::script_attachments`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptAttachment {
    /// Index into the loaded scene's `nodes` (a plain index; the
    /// scene itself lives in [`SceneDocument`], not in state).
    pub node_index: usize,
    /// Script file path as typed in the Inspector (stored
    /// verbatim, trimmed by the UI; no canonicalization in v1, so
    /// `a.luau` and `./a.luau` are distinct attachments).
    pub path: PathBuf,
}

/// Attach `path` to `node_index` (Inspector "Scripts" → Attach):
/// validates the file exists, then records the attachment.
///
/// - Missing/non-file path: returns `false`, sets
///   [`EditorState::script_attach_error`], and changes **no**
///   attachment state.
/// - Duplicate `(node_index, path)`: **deduped** — returns `true`
///   (the desired end state already holds), clears the attach
///   error, and adds no second entry.
/// - Success: pushes the attachment (attach order preserved),
///   clears the attach error, returns `true`.
///
/// The node index is intentionally not bounds-checked here (the
/// pure state fn has no scene); PIE start skips out-of-range
/// attachments with a recorded script error (see
/// [`PieScriptSession::start`]). Attachments never journal.
pub fn attach_script(state: &mut EditorState, node_index: usize, path: &Path) -> bool {
    if !path.is_file() {
        state.script_attach_error = Some(format!(
            "attach failed: no such script file: {}",
            path.display()
        ));
        return false;
    }
    if state
        .script_attachments
        .iter()
        .any(|existing| existing.node_index == node_index && existing.path == path)
    {
        state.script_attach_error = None;
        return true;
    }
    state.script_attachments.push(ScriptAttachment {
        node_index,
        path: path.to_path_buf(),
    });
    state.script_attach_error = None;
    true
}

/// Remove the `(node_index, path)` attachment, if present
/// (Inspector "Scripts" → Remove). Returns `true` iff an entry was
/// removed. Never journals; a running PIE session is unaffected
/// (its runners were copied at PIE start).
pub fn remove_script_attachment(state: &mut EditorState, node_index: usize, path: &Path) -> bool {
    let before = state.script_attachments.len();
    state
        .script_attachments
        .retain(|existing| !(existing.node_index == node_index && existing.path == path));
    state.script_attachments.len() != before
}

/// Attachments recorded for `node_index`, in attach order.
#[must_use]
pub fn script_attachments_for_node(
    state: &EditorState,
    node_index: usize,
) -> Vec<&ScriptAttachment> {
    state
        .script_attachments
        .iter()
        .filter(|existing| existing.node_index == node_index)
        .collect()
}

/// One node's script-visible transform during PIE: `position` /
/// `rotation_xyzw` / `scale` mirroring `NodeData`'s TRS exactly
/// (meters, `(x, y, z, w)` unit quaternion, per-axis scale).
/// Sanitized at session start (non-finite components fall back to
/// `0.0` / identity / `1.0`) and on every script write-back
/// (non-finite or malformed writes disable the writing script —
/// see [`PieScriptSession`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PieScriptTrs {
    /// Translation in meters (`NodeData::translation`).
    pub translation: [f32; 3],
    /// Rotation quaternion `(x, y, z, w)` (`NodeData::rotation_xyzw`).
    pub rotation_xyzw: [f32; 4],
    /// Per-axis scale (`NodeData::scale`).
    pub scale: [f32; 3],
}

impl Default for PieScriptTrs {
    fn default() -> Self {
        Self {
            translation: [0.0; 3],
            rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0; 3],
        }
    }
}

impl PieScriptTrs {
    /// TRS of `node`, sanitized componentwise (see the type docs).
    // f64 intermediate for the length computation; the result is
    // in unit-quaternion range by construction.
    #[allow(clippy::cast_possible_truncation)]
    fn from_node(node: &NodeData) -> Self {
        let finite_or = |value: f32, fallback: f32| {
            if value.is_finite() { value } else { fallback }
        };
        let raw = [
            finite_or(node.rotation_xyzw[0], 0.0),
            finite_or(node.rotation_xyzw[1], 0.0),
            finite_or(node.rotation_xyzw[2], 0.0),
            finite_or(node.rotation_xyzw[3], 1.0),
        ];
        let len = f64::from(raw[0]).mul_add(f64::from(raw[0]), 0.0)
            + f64::from(raw[1]).mul_add(f64::from(raw[1]), 0.0)
            + f64::from(raw[2]).mul_add(f64::from(raw[2]), 0.0)
            + f64::from(raw[3]).mul_add(f64::from(raw[3]), 0.0);
        let rotation_xyzw = if len > 1e-12 && len.is_finite() {
            let inv = 1.0 / len.sqrt();
            [
                (f64::from(raw[0]) * inv) as f32,
                (f64::from(raw[1]) * inv) as f32,
                (f64::from(raw[2]) * inv) as f32,
                (f64::from(raw[3]) * inv) as f32,
            ]
        } else {
            [0.0, 0.0, 0.0, 1.0]
        };
        Self {
            translation: [
                finite_or(node.translation[0], 0.0),
                finite_or(node.translation[1], 0.0),
                finite_or(node.translation[2], 0.0),
            ],
            rotation_xyzw,
            scale: [
                finite_or(node.scale[0], 1.0),
                finite_or(node.scale[1], 1.0),
                finite_or(node.scale[2], 1.0),
            ],
        }
    }

    /// Local `T * R * S` matrix (same normalization as the static
    /// pose path, via [`trs_matrix`]).
    fn to_local_matrix(self) -> Mat4 {
        trs_matrix(self.translation, self.rotation_xyzw, self.scale)
    }
}

/// Log-line prefix carrying a script tick's read-back TRS (see
/// [`PieScriptSession`] docs). Reserved: scripts must not emit
/// lines with this prefix (the session's own line is appended
/// after the script call, so it wins any spoof attempt — the
/// *last* matching line is parsed).
const PIE_TRS_LOG_PREFIX: &str = "DABI_PIE_TRS:";

/// File-stem chunk name for `ScriptHost::run` (mirrors
/// [`execute_script_request`]'s naming: `hello` for `hello.luau`,
/// `"script"` when no stem is usable).
fn script_file_stem(path: &Path) -> String {
    path.file_stem()
        .and_then(|stem| stem.to_str())
        .filter(|stem| !stem.is_empty())
        .map_or_else(|| "script".to_owned(), str::to_owned)
}

/// Format one finite `f32` as a Luau number literal (exact
/// `f32 → f64 → decimal → Luau double` round-trip); non-finite
/// values (unreachable for session TRS, which is sanitized)
/// degrade to `0`.
fn luau_number(value: f32) -> String {
    if value.is_finite() {
        format!("{}", f64::from(value))
    } else {
        "0".to_owned()
    }
}

/// Generated wrapper chunk invoking one script callback with a
/// fresh `entity` table, then logging the read-back TRS on one
/// `DABI_PIE_TRS:` line (see [`PieScriptSession`] for why the
/// bridge is shaped this way). The script mutates fields of the
/// passed table (`entity.position.x`, `entity.rotation.w`,
/// `entity.scale.y`, … or replaces whole `position`/`rotation`/
/// `scale` sub-tables); rebinding its own `entity` parameter has
/// no effect. Any field left missing/non-numeric/non-finite after
/// the call makes the read-back invalid (the caller disables the
/// script). `dt` is embedded only for `on_update` calls.
fn pie_script_call_source(callback_name: &str, trs: &PieScriptTrs, dt: Option<f32>) -> String {
    let mut source = String::new();
    source.push_str("__dabi_pie_entity = { position = { x = ");
    source.push_str(&luau_number(trs.translation[0]));
    source.push_str(", y = ");
    source.push_str(&luau_number(trs.translation[1]));
    source.push_str(", z = ");
    source.push_str(&luau_number(trs.translation[2]));
    source.push_str(" }, rotation = { x = ");
    source.push_str(&luau_number(trs.rotation_xyzw[0]));
    source.push_str(", y = ");
    source.push_str(&luau_number(trs.rotation_xyzw[1]));
    source.push_str(", z = ");
    source.push_str(&luau_number(trs.rotation_xyzw[2]));
    source.push_str(", w = ");
    source.push_str(&luau_number(trs.rotation_xyzw[3]));
    source.push_str(" }, scale = { x = ");
    source.push_str(&luau_number(trs.scale[0]));
    source.push_str(", y = ");
    source.push_str(&luau_number(trs.scale[1]));
    source.push_str(", z = ");
    source.push_str(&luau_number(trs.scale[2]));
    source.push_str(" } }\nlocal __dabi_pie_fn = ");
    source.push_str(callback_name);
    source.push_str("\nif __dabi_pie_fn ~= nil then\n");
    match dt {
        Some(dt) => {
            source.push_str("__dabi_pie_fn(__dabi_pie_entity, ");
            source.push_str(&luau_number(dt));
            source.push_str(")\n");
        }
        None => source.push_str("__dabi_pie_fn(__dabi_pie_entity)\n"),
    }
    source.push_str(
        "end\n\
local function __dabi_pie_num(v) if type(v) == \"number\" then return string.format(\"%.17g\", v) end return \"nil\" end\n\
local function __dabi_pie_field(t, k) if type(t) == \"table\" then return __dabi_pie_num(t[k]) end return \"nil\" end\n\
local __dabi_pie_p = __dabi_pie_entity.position\n\
local __dabi_pie_r = __dabi_pie_entity.rotation\n\
local __dabi_pie_s = __dabi_pie_entity.scale\n\
dabi.log(\"",
    );
    source.push_str(PIE_TRS_LOG_PREFIX);
    source.push_str(
        "\" .. __dabi_pie_field(__dabi_pie_p, \"x\") .. \",\" \
         .. __dabi_pie_field(__dabi_pie_p, \"y\") .. \",\" \
         .. __dabi_pie_field(__dabi_pie_p, \"z\") .. \",\" \
         .. __dabi_pie_field(__dabi_pie_r, \"x\") .. \",\" \
         .. __dabi_pie_field(__dabi_pie_r, \"y\") .. \",\" \
         .. __dabi_pie_field(__dabi_pie_r, \"z\") .. \",\" \
         .. __dabi_pie_field(__dabi_pie_r, \"w\") .. \",\" \
         .. __dabi_pie_field(__dabi_pie_s, \"x\") .. \",\" \
         .. __dabi_pie_field(__dabi_pie_s, \"y\") .. \",\" \
         .. __dabi_pie_field(__dabi_pie_s, \"z\"))\n",
    );
    source
}

/// Parse the last `DABI_PIE_TRS:` log line into a sanitized TRS:
/// exactly 10 comma-separated finite numbers (position xyz,
/// rotation xyzw, scale xyz; `%.17g` round-trips the Luau double
/// exactly). Rotation is renormalized; a near-zero/non-finite
/// quaternion or any non-finite/overflowed component is invalid
/// (`None` → the caller disables the script).
// Script numbers are Luau doubles; components are contractually
// f32 (finite-checked above before each cast).
#[allow(clippy::cast_possible_truncation)]
fn parse_pie_script_trs(logs: &[String]) -> Option<PieScriptTrs> {
    let line = logs
        .iter()
        .rev()
        .find(|entry| entry.starts_with(PIE_TRS_LOG_PREFIX))?;
    let body = &line[PIE_TRS_LOG_PREFIX.len()..];
    let mut numbers = [0.0_f64; 10];
    let mut count = 0_usize;
    for token in body.split(',') {
        if count >= numbers.len() {
            return None;
        }
        numbers[count] = token.trim().parse::<f64>().ok()?;
        count += 1;
    }
    if count != numbers.len() || !numbers.iter().all(|value| value.is_finite()) {
        return None;
    }
    let mut components = [0.0_f32; 10];
    for (component, number) in components.iter_mut().zip(numbers) {
        *component = number as f32;
        if !component.is_finite() {
            return None;
        }
    }
    let len_sq = numbers[3].mul_add(numbers[3], 0.0)
        + numbers[4].mul_add(numbers[4], 0.0)
        + numbers[5].mul_add(numbers[5], 0.0)
        + numbers[6].mul_add(numbers[6], 0.0);
    if len_sq <= 1e-24 || !len_sq.is_finite() {
        return None;
    }
    let inv_len = 1.0 / len_sq.sqrt();
    Some(PieScriptTrs {
        translation: [components[0], components[1], components[2]],
        rotation_xyzw: [
            (numbers[3] * inv_len) as f32,
            (numbers[4] * inv_len) as f32,
            (numbers[5] * inv_len) as f32,
            (numbers[6] * inv_len) as f32,
        ],
        scale: [components[7], components[8], components[9]],
    })
}

/// Append `new_logs` to a session log buffer, drop-oldest past
/// [`SCRIPT_LOG_CAP`] (same rule as [`append_script_logs`] for
/// the Assets panel buffer).
fn push_capped_script_logs(logs: &mut Vec<String>, new_logs: Vec<String>) {
    logs.extend(new_logs);
    let excess = logs.len().saturating_sub(SCRIPT_LOG_CAP);
    if excess > 0 {
        logs.drain(..excess);
    }
}

/// One attached script's live PIE runner: its node, its file, its
/// sandboxed host, and its disabled flag. The node's current TRS
/// is **not** stored here — it lives in the session map so
/// multiple scripts on one node observe each other's sequential
/// writes (attachment order within a tick).
struct PieScriptRunner {
    node_index: usize,
    path: PathBuf,
    host: Option<dabi_script::ScriptHost>,
    disabled: bool,
}

/// Outcome of one script callback invocation (see
/// `pie_script_invoke`).
enum PieScriptOutcome {
    /// Callback ran; `trs` is the validated read-back to apply and
    /// `logs` the script's own `dabi.log` lines (marker stripped).
    Applied {
        trs: PieScriptTrs,
        logs: Vec<String>,
    },
    /// Callback failed (runtime error / interrupt / invalid
    /// write-back): the runner is already disabled and its host
    /// dropped by the invoke; `error` is ready to record.
    Failed { logs: Vec<String>, error: String },
    /// Runner was disabled/hostless before the call (no-op).
    Skipped,
}

/// Invoke `callback_name` (`on_start`/`on_update`) on `runner`'s
/// host with a fresh entity table built from `current`, applying
/// the script's field mutations on success only. On any failure
/// the runner is disabled and its host dropped (partial writes
/// from the failed call are discarded — the session TRS keeps its
/// pre-call value). Script `dabi.log` lines (minus the read-back
/// marker) ride along in both outcomes. Never panics across the
/// FFI boundary: `dabi_script` converts Lua failures (including
/// sandbox denials, the 100 ms interrupt, and the 64 MiB cap) to
/// `ScriptError`, which lands here as `Failed`.
fn pie_script_invoke(
    runner: &mut PieScriptRunner,
    callback_name: &str,
    dt: Option<f32>,
    current: PieScriptTrs,
) -> PieScriptOutcome {
    if runner.disabled {
        return PieScriptOutcome::Skipped;
    }
    let Some(host) = runner.host.as_mut() else {
        return PieScriptOutcome::Skipped;
    };
    let source = pie_script_call_source(callback_name, &current, dt);
    let chunk_name = script_file_stem(&runner.path);
    let result = host.run(&chunk_name, &source);
    let logs = host.take_logs();
    let script_logs: Vec<String> = logs
        .iter()
        .filter(|entry| !entry.starts_with(PIE_TRS_LOG_PREFIX))
        .cloned()
        .collect();
    let fail = |runner: &mut PieScriptRunner, logs: Vec<String>, error: String| {
        runner.disabled = true;
        runner.host = None;
        PieScriptOutcome::Failed { logs, error }
    };
    match result {
        Err(error) => fail(
            runner,
            script_logs,
            format!("script {}: {error}", runner.path.display()),
        ),
        Ok(()) => match parse_pie_script_trs(&logs) {
            Some(trs) => PieScriptOutcome::Applied {
                trs,
                logs: script_logs,
            },
            None => fail(
                runner,
                script_logs,
                format!(
                    "script {}: invalid transform written by {callback_name}",
                    runner.path.display()
                ),
            ),
        },
    }
}

/// Per-entity Luau scripts for one PIE session (the script half
/// of the PIE clone): one sandboxed `dabi_script::ScriptHost`
/// per attachment, created at PIE start by
/// [`PieScriptSession::start`] (called from [`handle_pie_requests`]
/// on a successful start) and ticked from [`PieWorld::step_pie`].
/// Dropping the `PieWorld` on Stop drops the session and every
/// host; scripted transforms live only here (and in the PIE
/// viewport draws built from them), so Stop discards them exactly
/// like physics poses — the canonical scene document is **never**
/// written by PIE scripts, journaled, or persisted.
///
/// # Host model (per-attachment hosts)
///
/// `dabi_script`'s public API is one Lua state per `ScriptHost`
/// with persistent globals and no per-chunk environment or
/// named-function call entry point: an `on_update` defined by one
/// chunk would overwrite another's in a shared host. Each
/// attachment therefore gets its **own** host (script isolation),
/// loaded once at PIE start. Callbacks are invoked through the
/// public `run` API only: a generated wrapper chunk installs a
/// fresh `entity` table global, calls the script's global
/// callback, and logs the mutated table back on a
/// `DABI_PIE_TRS:` line that Rust parses (see
/// `pie_script_call_source`).
///
/// # Script contract
///
/// A script chunk may define globals `on_start(entity)` and/or
/// `on_update(entity, dt)` (`dt` = [`dabi_physics::FIXED_DT`] per
/// call, once per fixed physics step that actually ran).
/// `entity` is a plain table mirroring the node's TRS:
/// `entity.position = {x, y, z}`, `entity.rotation = {x, y, z,
/// w}` (xyzw), `entity.scale = {x, y, z}` — mutate fields (or
/// replace a sub-table); rebinding the `entity` parameter does
/// nothing. Top-level chunk code runs once at load (PIE start), so
/// load-time errors are contained like callback errors. Scripts
/// keep the sandbox surface of `dabi_script` (`os`/`io`/… denied;
/// 100 ms + 64 MiB per call).
///
/// # Error containment
///
/// The first error (read failure, host setup, load, callback
/// runtime, interrupt, memory, or invalid write-back) is recorded
/// once ([`Self::first_error`], surfaced into
/// `EditorState::pie_error` by [`handle_pie_requests`]); the
/// offending script is disabled for the rest of the session (its
/// host is dropped, so a failing script cannot spam errors);
/// other scripts and PIE physics continue. Ticks that fail apply
/// no writes (the node's TRS keeps its pre-call value).
pub struct PieScriptSession {
    runners: Vec<PieScriptRunner>,
    /// Current script-written TRS per scripted node, in first-touch
    /// order (initialized from the scene at PIE start).
    node_trs: Vec<(usize, PieScriptTrs)>,
    /// Captured script `dabi.log` lines awaiting the host sync
    /// into `EditorState::script_log_lines` (capped, drop-oldest).
    logs: Vec<String>,
    first_error: Option<String>,
}

impl PieScriptSession {
    /// Build a session for `attachments` against `scene`: per
    /// attachment (in order), bounds-check the node, read the
    /// file (bounded by [`SCRIPT_SOURCE_MAX_BYTES`]), create its
    /// host, run its chunk, then call `on_start` (if defined).
    /// Each failure skips that script (no runner, or a disabled
    /// runner whose host is already dropped) and records the
    /// session's first error; later attachments still load.
    /// Returns `None` iff `attachments` is empty (PIE then behaves
    /// exactly as before scripts existed). Attachments added or
    /// removed after PIE start do not affect the live session.
    #[must_use]
    pub fn start(attachments: &[ScriptAttachment], scene: &CanonicalScene) -> Option<Self> {
        if attachments.is_empty() {
            return None;
        }
        let mut session = Self {
            runners: Vec::new(),
            node_trs: Vec::new(),
            logs: Vec::new(),
            first_error: None,
        };
        for attachment in attachments {
            let Some(node) = scene.nodes.get(attachment.node_index) else {
                session.record_error(format!(
                    "script {}: node {} out of range ({} nodes)",
                    attachment.path.display(),
                    attachment.node_index,
                    scene.nodes.len()
                ));
                continue;
            };
            session.ensure_node_trs(attachment.node_index, PieScriptTrs::from_node(node));
            let source = match read_script_source(&attachment.path) {
                Ok(source) => source,
                Err(error) => {
                    session.record_error(format!("script {}: {error}", attachment.path.display()));
                    continue;
                }
            };
            let mut host = match dabi_script::ScriptHost::new() {
                Ok(host) => host,
                Err(error) => {
                    session.record_error(format!(
                        "script {}: host setup failed: {error}",
                        attachment.path.display()
                    ));
                    continue;
                }
            };
            let chunk_name = script_file_stem(&attachment.path);
            if let Err(error) = host.run(&chunk_name, &source) {
                session.record_error(format!("script {}: {error}", attachment.path.display()));
                continue;
            }
            push_capped_script_logs(&mut session.logs, host.take_logs());
            let mut runner = PieScriptRunner {
                node_index: attachment.node_index,
                path: attachment.path.clone(),
                host: Some(host),
                disabled: false,
            };
            let current = session
                .trs_for_node(attachment.node_index)
                .unwrap_or_default();
            session.apply_outcome(
                attachment.node_index,
                pie_script_invoke(&mut runner, "on_start", None, current),
            );
            session.runners.push(runner);
        }
        Some(session)
    }

    /// Record `error` as the session's first error (first-wins;
    /// later errors still disable their script but never replace
    /// the surfaced text).
    fn record_error(&mut self, error: String) {
        if self.first_error.is_none() {
            self.first_error = Some(error);
        }
    }

    /// Ensure the session map carries `node_index` (inserting
    /// `initial` on first touch; existing entries keep the
    /// script-evolved TRS).
    fn ensure_node_trs(&mut self, node_index: usize, initial: PieScriptTrs) {
        if !self
            .node_trs
            .iter()
            .any(|(index, _trs)| *index == node_index)
        {
            self.node_trs.push((node_index, initial));
        }
    }

    /// Fold one invoke outcome into the session: stash logs, apply
    /// TRS on success, record the first error on failure.
    fn apply_outcome(&mut self, node_index: usize, outcome: PieScriptOutcome) {
        match outcome {
            PieScriptOutcome::Applied { trs, logs } => {
                push_capped_script_logs(&mut self.logs, logs);
                self.ensure_node_trs(node_index, trs);
                if let Some((_, stored)) = self
                    .node_trs
                    .iter_mut()
                    .find(|(index, _trs)| *index == node_index)
                {
                    *stored = trs;
                }
            }
            PieScriptOutcome::Failed { logs, error } => {
                push_capped_script_logs(&mut self.logs, logs);
                self.record_error(error);
            }
            PieScriptOutcome::Skipped => {}
        }
    }

    /// Call `on_update(entity, dt)` once on every live runner, in
    /// attachment order (multiple scripts on one node run
    /// sequentially, each seeing the previous script's writes).
    /// `dt` is sanitized (non-finite → `0.0`, negative → `0.0`).
    /// Disabled runners are skipped forever; see the type docs
    /// for containment semantics.
    pub fn tick(&mut self, dt: f32) {
        let dt = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };
        for index in 0..self.runners.len() {
            // Split the borrow: take the runner out, invoke with
            // only the session map/logs/error in play, put it back.
            let mut runner = std::mem::replace(
                &mut self.runners[index],
                PieScriptRunner {
                    node_index: 0,
                    path: PathBuf::new(),
                    host: None,
                    disabled: true,
                },
            );
            let node_index = runner.node_index;
            let current = self.trs_for_node(node_index).unwrap_or_default();
            let outcome = pie_script_invoke(&mut runner, "on_update", Some(dt), current);
            self.runners[index] = runner;
            self.apply_outcome(node_index, outcome);
        }
    }

    /// Current script-written TRS for `node_index` (`None` when no
    /// attachment touched that node this PIE session).
    #[must_use]
    pub fn trs_for_node(&self, node_index: usize) -> Option<PieScriptTrs> {
        self.node_trs
            .iter()
            .find(|(index, _trs)| *index == node_index)
            .map(|(_index, trs)| *trs)
    }

    /// First recorded script error this session (`None` until one
    /// occurs); surfaced into `EditorState::pie_error` by
    /// [`handle_pie_requests`].
    #[must_use]
    pub fn first_error(&self) -> Option<&str> {
        self.first_error.as_deref()
    }

    /// Number of runners still live (not disabled); dropped by
    /// every failure in this session.
    #[must_use]
    pub fn active_runner_count(&self) -> usize {
        self.runners
            .iter()
            .filter(|runner| !runner.disabled && runner.host.is_some())
            .count()
    }

    /// Drain captured script `dabi.log` lines (oldest first).
    pub fn take_logs(&mut self) -> Vec<String> {
        std::mem::take(&mut self.logs)
    }
}

/// Inspector "Scripts" subsection for the selected node: path text
/// field + Attach button, the node's attached scripts with Remove
/// buttons, the red attach-error label, and the honest v1 hint
/// (PIE-only, not saved yet). Drawn after
/// [`draw_selected_node_inspector`] in the Inspector tab, so it
/// stays visible during PIE (attaching mid-PIE affects only the
/// next PIE start — the live session holds its own copies).
fn draw_script_attachments_section(ui: &mut egui::Ui, state: &mut EditorState, node_index: usize) {
    ui.separator();
    ui.label("Scripts:");
    let hint = ui.label(
        "Scripts run in PIE only and aren't saved in the scene yet \
         (session-only v1 — attachments won't persist in .dabiscene).",
    );
    hint.on_hover_text(
        "Attached .luau scripts run per node during PIE (Play): \
         on_start(entity) once at PIE start, then on_update(entity, dt) \
         once per physics step. entity.position / entity.rotation (xyzw) / \
         entity.scale mirror the node TRS. PIE script transforms live in \
         the PIE clone only: Stop discards them — the scene, undo \
         history, and saved files are never touched.",
    );
    ui.horizontal(|ui| {
        ui.add(
            egui::TextEdit::singleline(&mut state.script_attach_text)
                .hint_text("script path (.luau)"),
        );
        if ui.button("Attach").clicked() {
            let text = state.script_attach_text.trim().to_owned();
            if text.is_empty() {
                state.script_attach_error = Some("attach failed: script path is empty".to_owned());
            } else if attach_script(state, node_index, Path::new(&text)) {
                state.script_attach_text.clear();
            }
        }
    });
    if let Some(error) = &state.script_attach_error {
        ui.label(
            egui::RichText::new(format!("Script attach failed: {error}")).color(egui::Color32::RED),
        );
    }
    let positions: Vec<usize> = state
        .script_attachments
        .iter()
        .enumerate()
        .filter(|(_index, attachment)| attachment.node_index == node_index)
        .map(|(index, _attachment)| index)
        .collect();
    if positions.is_empty() {
        ui.label("No scripts attached to this node.");
    }
    for position in positions {
        let path = state.script_attachments[position].path.clone();
        ui.horizontal(|ui| {
            ui.label(path.display().to_string());
            if ui.button("Remove").clicked() {
                let _removed = remove_script_attachment(state, node_index, &path);
            }
        });
    }
}

/// Default AI endpoint when `DABI_AI_ENDPOINT` is unset: a local
/// Ollama OpenAI-compatible server (no API key needed).
pub const AI_DEFAULT_ENDPOINT: &str = "http://127.0.0.1:11434/v1";
/// Default model for a local/non-OpenAI endpoint when
/// `DABI_AI_MODEL` is unset.
pub const AI_DEFAULT_LOCAL_MODEL: &str = "llama3.1";
/// Default model for an `openai.com` endpoint when `DABI_AI_MODEL`
/// is unset (a remote endpoint additionally requires
/// `DABI_AI_API_KEY`, see [`build_provider`]).
pub const AI_DEFAULT_OPENAI_MODEL: &str = "gpt-4o-mini";

/// Maximum retained AI panel output lines (drop-oldest).
pub const AI_OUTPUT_LINE_CAP: usize = 100;
/// Default `logs.query` limit when the call carries none.
pub const AI_LOGS_DEFAULT_LIMIT: usize = 20;

/// Environment-derived AI endpoint configuration for the AI tab.
/// The API key itself is deliberately **not** stored here — only
/// whether one is present ([`Self::api_key_present`]) — so this
/// struct is safe to display/log; [`build_provider`] takes the key
/// separately at construction time.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AiEnvConfig {
    /// Endpoint base URL (`DABI_AI_ENDPOINT`, else
    /// [`AI_DEFAULT_ENDPOINT`]).
    pub endpoint: String,
    /// Model name (`DABI_AI_MODEL`, else [`AI_DEFAULT_OPENAI_MODEL`]
    /// for an `openai.com` endpoint, else
    /// [`AI_DEFAULT_LOCAL_MODEL`]).
    pub model: String,
    /// Whether `DABI_AI_API_KEY` was set to a non-empty value.
    pub api_key_present: bool,
    /// Whether the endpoint host is loopback (string heuristic, see
    /// [`ai_env_config`]).
    pub local_only: bool,
}

/// Whether `endpoint`'s host is loopback, by a documented string
/// heuristic (not full URL parsing): strip an optional
/// `scheme://`, drop any `userinfo@`, take the authority up to the
/// first `/`, strip brackets for `[::1]`-style literals, then the
/// host is the part before the first `:` — loopback iff it is
/// `127.0.0.1`, `localhost`, or `::1`.
fn endpoint_is_loopback(endpoint: &str) -> bool {
    let lower = endpoint.to_ascii_lowercase();
    let after_scheme = lower.split("://").nth(1).unwrap_or(lower.as_str());
    let authority = after_scheme.split('/').next().unwrap_or_default();
    let host_port = authority.rsplit('@').next().unwrap_or_default();
    let host = if let Some(stripped) = host_port.strip_prefix('[') {
        stripped.split(']').next().unwrap_or_default()
    } else {
        host_port.split(':').next().unwrap_or_default()
    };
    matches!(host, "127.0.0.1" | "localhost" | "::1")
}

/// Build an [`AiEnvConfig`] from an injected environment getter
/// (`std::env::var`-shaped; tests inject a map, the UI/host pass
/// the real environment):
///
/// - `endpoint`: `DABI_AI_ENDPOINT` (non-empty), else
///   [`AI_DEFAULT_ENDPOINT`].
/// - `model`: `DABI_AI_MODEL` (non-empty), else
///   [`AI_DEFAULT_OPENAI_MODEL`] when `endpoint` contains
///   `openai.com`, else [`AI_DEFAULT_LOCAL_MODEL`].
/// - `api_key_present`: `DABI_AI_API_KEY` set and non-empty after
///   trimming (the key value itself is never retained).
/// - `local_only`: `endpoint_is_loopback` on the resolved
///   endpoint.
#[must_use]
pub fn ai_env_config(getenv: impl Fn(&str) -> Option<String>) -> AiEnvConfig {
    let endpoint = getenv("DABI_AI_ENDPOINT")
        .filter(|value| !value.trim().is_empty())
        .unwrap_or_else(|| AI_DEFAULT_ENDPOINT.to_owned());
    let model = getenv("DABI_AI_MODEL")
        .filter(|value| !value.trim().is_empty())
        .unwrap_or_else(|| {
            if endpoint.contains("openai.com") {
                AI_DEFAULT_OPENAI_MODEL.to_owned()
            } else {
                AI_DEFAULT_LOCAL_MODEL.to_owned()
            }
        });
    let api_key_present = getenv("DABI_AI_API_KEY").is_some_and(|key| !key.trim().is_empty());
    let local_only = endpoint_is_loopback(&endpoint);
    AiEnvConfig {
        endpoint,
        model,
        api_key_present,
        local_only,
    }
}

/// One-line display summary of an [`AiEnvConfig`]:
/// `endpoint <e> · model <m> · key <set|none> · local|remote`.
/// Never contains the API key value.
#[must_use]
pub fn ai_env_summary(cfg: &AiEnvConfig) -> String {
    format!(
        "endpoint {} · model {} · key {} · {}",
        cfg.endpoint,
        cfg.model,
        if cfg.api_key_present { "set" } else { "none" },
        if cfg.local_only { "local" } else { "remote" }
    )
}

/// Build the boxed OpenAI-compatible provider for `cfg` from an
/// optional API key. An `openai.com` endpoint with no (or an
/// empty/whitespace) key is an `Err` — a remote endpoint must never
/// silently run keyless; any other endpoint accepts `None` (local
/// servers such as Ollama need no key). Construction is pure: no
/// network call happens here.
pub fn build_provider(
    cfg: &AiEnvConfig,
    api_key: Option<String>,
) -> Result<Box<dyn AiProvider>, String> {
    let api_key = api_key.filter(|key| !key.trim().is_empty());
    if cfg.endpoint.contains("openai.com") && api_key.is_none() {
        return Err("API key required for remote endpoint (set DABI_AI_API_KEY)".to_owned());
    }
    Ok(Box::new(OpenAiCompatibleProvider::new(api_key)))
}

/// Build the [`AiRunRequest`] for one ASK-mode prompt against
/// `cfg`: run id `AiRunId(1)` (v1 runs one Ask at a time; the
/// runner's proposal bookkeeping is internal), the catalog's tool
/// specs cloned as the initial tool list (the runner overwrites
/// `tools` from its own catalog every round), and a single user
/// message carrying `prompt`.
#[must_use]
pub fn build_ai_run_request(cfg: &AiEnvConfig, prompt: &str) -> AiRunRequest {
    AiRunRequest {
        run_id: AiRunId(1),
        model: ModelConfig {
            provider_id: dabi_ai_protocol::provider::PROVIDER_ID.to_owned(),
            model: cfg.model.clone(),
            endpoint: cfg.endpoint.clone(),
            local_only: cfg.local_only,
        },
        messages: vec![ChatMessage {
            role: ChatRole::User,
            content: prompt.to_owned(),
        }],
        tools: default_catalog().list().into_iter().cloned().collect(),
    }
}

/// The static `MeshData` field list `schema.describe` returns for
/// `"mesh"` (the canonical mesh struct's fields, in declaration
/// order).
pub const AI_MESH_SCHEMA_FIELDS: [&str; 10] = [
    "name",
    "positions",
    "normals",
    "indices",
    "bounds_min",
    "bounds_max",
    "uvs",
    "material",
    "joint_indices",
    "joint_weights",
];

/// One `set_translation` operation of an approved
/// `transaction.apply` call (the only operation kind in v1):
/// set `nodes[node].translation` to `value`. Produced worker-side
/// by [`validate_apply_ops`] against the frozen snapshot and
/// re-validated main-side against the live scene before anything
/// executes (see [`execute_apply_request`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ApplyOp {
    /// Index into the scene's `nodes`.
    pub node: usize,
    /// New translation `[x, y, z]` (finite; validated both sides).
    pub value: [f32; 3],
}

/// What an approved mutation tool asks the editor main thread to
/// do (see [`ApplyRequest`]).
#[derive(Debug, Clone, PartialEq)]
pub enum ApplyRequestKind {
    /// `transaction.apply`: run these `set_translation` operations
    /// as one journal transaction.
    Apply {
        /// Validated operations, in application order.
        operations: Vec<ApplyOp>,
    },
    /// `transaction.undo`: undo the most recent journal entry,
    /// whatever its origin (see [`execute_apply_request`]).
    Undo,
}

/// One approved-mutation request from the AI worker executor to
/// the editor main thread: cut across the dedicated apply channel
/// (separate from the `AiWorkerMsg` events channel), executed by
/// the host's per-frame poll via [`execute_apply_request`], and
/// answered with an [`ApplyResult`] on the return channel.
#[derive(Debug, Clone, PartialEq)]
pub struct ApplyRequest {
    /// [`ToolCall::id`] of the approved call (the reply echoes it;
    /// the worker waits for its own id).
    pub call_id: String,
    /// The mutation to perform.
    pub kind: ApplyRequestKind,
}

/// The main thread's answer to one [`ApplyRequest`]: `ok` mirrors
/// whether the journal transaction (or the undo) committed;
/// `message` is the receipt summary on success or the failure
/// reason on error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApplyResult {
    /// [`ApplyRequest::call_id`] echoed back.
    pub call_id: String,
    /// Whether the mutation committed.
    pub ok: bool,
    /// Receipt summary (`ok`) or failure reason (`!ok`).
    pub message: String,
}

/// Read-only [`ToolExecutor`] over a frozen snapshot of the loaded
/// scene (Phase 7 ASK mode v1). The snapshot is cloned at Ask time
/// by the host, so reads/plans never observe (and never mutate)
/// the live canonical scene; the one exception is the approved
/// mutation bridge (see [`Self::with_apply_bridge`]), where the
/// *main thread* — never this worker-side executor — applies the
/// change to the live scene through the journal. `script_logs`
/// are the editor's captured `dabi.log` lines at Ask time (the
/// script world's own ECS state is separate — only its log lines
/// cross over).
///
/// Tools (every outcome is an in-band `Ok(ToolResult)`; `ok: false`
/// results carry the error in both `output.error` and `error`):
///
/// - `scene.inspect` → scene counts object (see
///   `scene_counts_json`).
/// - `project.describe` → `{scene_name, source_file, mesh_count}`.
/// - `asset.inspect {index}` (a numeric-string `index`/`asset_id`
///   also parses) → one mesh's `{name, vertices, triangles,
///   bounds_min, bounds_max, material}`, or `ok: false` with
///   `"mesh index out of range"`.
/// - `schema.describe {type}` (`schema` accepted as an alias) →
///   `"scene"` the counts object, `"mesh"` the static
///   [`AI_MESH_SCHEMA_FIELDS`] array, anything else `ok: false`.
/// - `logs.query {limit?}` → the last `limit` script log lines as
///   a JSON string array (default [`AI_LOGS_DEFAULT_LIMIT`],
///   clamped `1..=100`).
/// - `scene.plan {operations: [{op: "set_translation", node,
///   value: [x, y, z]}]}` → validates every operation against the
///   frozen snapshot (node exists, `value` is a finite 3-number
///   array) and returns `{valid: true, operations: <echoed>,
///   summary: "N operation(s) validated (not applied)"}` — a plan
///   is validated, never applied in panel v1, so nothing mutates.
///   Any malformed operation (unknown `op`, missing/out-of-range
///   `node`, non-finite/wrong-shaped `value`, non-array
///   `operations`) → `ok: false` with a `scene.plan: …` reason.
/// - other stage-only tools (`material.plan`, `script.stage_patch`,
///   `asset.plan_import`, `build.plan`, `transaction.preview`) →
///   `ok: false`, `"not implemented: <name>"` (approving them still
///   exercises the approval gate; execution arrives in later
///   slices).
/// - `transaction.apply {operations: [{op: "set_translation",
///   node, value: [x, y, z]}]}` → validates the operations against
///   the frozen snapshot with the same rules as `scene.plan`
///   (`scene.plan: …` reasons become `transaction.apply: …` here;
///   invalid arguments produce an in-band `ok: false` and **no**
///   bridge traffic). A valid call made on the host-spawned
///   executor (see [`SceneReadExecutor::with_apply_bridge`]) sends
///   an [`ApplyRequest`] to the main thread and blocks the worker
///   until the reply arrives: the main thread re-validates against
///   the **live** scene and executes one journal transaction (see
///   [`execute_apply_request`]), so the result is
///   `{applied: <count>}` on success or `{error: <message>}` on
///   failure. On an executor without a bridge (direct unit-test
///   construction) it reports `ok: false`,
///   `"mutation bridge unavailable"`.
/// - `transaction.undo` → the same bridge with
///   [`ApplyRequestKind::Undo`]: the main thread undoes the most
///   recent journal entry (whatever its origin — see
///   [`execute_apply_request`]) and the result is `{undone: true}`
///   on success or `{error: <message>}` (including
///   `"nothing to undo"`).
/// - any other tool → `ok: false`,
///   `"tool not available in ASK mode: <name>"` (executor-side
///   backstop for tools with no panel implementation).
pub struct SceneReadExecutor {
    /// Frozen scene snapshot taken at Ask time.
    pub scene: CanonicalScene,
    /// Display name of the file the snapshot was loaded from
    /// (the source path's file name; see [`Self::from_loaded`]).
    pub source_file_name: String,
    /// Script log lines captured at Ask time, oldest first.
    pub script_logs: Vec<String>,
    /// Sending end of the apply channel (worker → main thread);
    /// `Some` only on the host-spawned executor (see
    /// [`Self::with_apply_bridge`]). `None` on directly constructed
    /// executors (unit tests), where mutation tools report
    /// `"mutation bridge unavailable"`.
    pub apply_tx: Option<std::sync::mpsc::Sender<ApplyRequest>>,
    /// Receiving end of the apply-result channel (main → worker);
    /// paired with `apply_tx` by [`Self::with_apply_bridge`].
    pub apply_rx: Option<std::sync::mpsc::Receiver<ApplyResult>>,
    /// Cancellation token polled while blocked awaiting an
    /// [`ApplyResult`] (50 ms `recv_timeout` slices, mirroring the
    /// host's `ChannelApprover`); `Some` on the host-spawned
    /// executor (a clone of the run's token), `None` otherwise
    /// (the wait then has no timeout, like an unanswered approval).
    pub apply_cancel: Option<CancellationToken>,
}

impl SceneReadExecutor {
    /// Snapshot executor from a loaded scene: clones
    /// `loaded.scene`, derives `source_file_name` from
    /// `loaded.source_path`'s file name (falling back to the full
    /// lossy path), and takes the given script logs.
    #[must_use]
    pub fn from_loaded(loaded: &LoadedScene, script_logs: Vec<String>) -> Self {
        let source_file_name = loaded
            .source_path
            .file_name()
            .and_then(|name| name.to_str())
            .map_or_else(
                || loaded.source_path.to_string_lossy().into_owned(),
                str::to_owned,
            );
        Self {
            scene: loaded.scene.clone(),
            source_file_name,
            script_logs,
            apply_tx: None,
            apply_rx: None,
            apply_cancel: None,
        }
    }

    /// Attach the main-thread mutation bridge: `apply_tx` carries
    /// [`ApplyRequest`]s to the host (worker → main), `apply_rx`
    /// receives [`ApplyResult`]s back (main → worker), and
    /// `cancel` is polled while the worker blocks awaiting a
    /// reply. The windowed host creates both channels at spawn
    /// and keeps the other ends in its inner state (see
    /// `main.rs`); without this call (direct construction, unit
    /// tests) mutation tools report `"mutation bridge unavailable"`.
    #[must_use]
    pub fn with_apply_bridge(
        mut self,
        apply_tx: std::sync::mpsc::Sender<ApplyRequest>,
        apply_rx: std::sync::mpsc::Receiver<ApplyResult>,
        cancel: CancellationToken,
    ) -> Self {
        self.apply_tx = Some(apply_tx);
        self.apply_rx = Some(apply_rx);
        self.apply_cancel = Some(cancel);
        self
    }

    /// Whether the mutation bridge is fully attached (both channel
    /// ends present; a half-attached bridge counts as absent).
    #[must_use]
    pub fn has_apply_bridge(&self) -> bool {
        self.apply_tx.is_some() && self.apply_rx.is_some()
    }

    /// Send one [`ApplyRequest`] over the bridge and block the
    /// worker until the main thread replies (50 ms
    /// `recv_timeout` slices polling the cancel token when one is
    /// attached — the same pattern as the host's approval bridge;
    /// no other timeout). Replies naming a different call id are
    /// ignored (the bridge is strictly sequential: at most one
    /// request is ever in flight, so a mismatched reply can only
    /// be stale). Errors are in-band tool messages:
    /// `"mutation bridge unavailable"` (no/partial bridge),
    /// `"mutation bridge disconnected"` (host end dropped), and
    /// `"cancelled while waiting for mutation bridge"`.
    fn send_apply_request(&mut self, request: ApplyRequest) -> Result<ApplyResult, String> {
        let (Some(tx), Some(rx)) = (&self.apply_tx, &self.apply_rx) else {
            return Err("mutation bridge unavailable".to_owned());
        };
        if self
            .apply_cancel
            .as_ref()
            .is_some_and(CancellationToken::is_cancelled)
        {
            return Err("cancelled while waiting for mutation bridge".to_owned());
        }
        let call_id = request.call_id.clone();
        tx.send(request)
            .map_err(|_| "mutation bridge disconnected".to_owned())?;
        loop {
            match rx.recv_timeout(std::time::Duration::from_millis(50)) {
                Ok(result) if result.call_id == call_id => return Ok(result),
                Ok(_) => {}
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    if self
                        .apply_cancel
                        .as_ref()
                        .is_some_and(CancellationToken::is_cancelled)
                    {
                        return Err("cancelled while waiting for mutation bridge".to_owned());
                    }
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    return Err("mutation bridge disconnected".to_owned());
                }
            }
        }
    }

    /// `transaction.apply` worker side: validate against the
    /// frozen snapshot (invalid arguments never touch the
    /// bridge), then bridge to the main thread and map the reply
    /// to `{applied: <count>}` / an in-band error.
    fn execute_transaction_apply(&mut self, call: &ToolCall) -> ToolResult {
        match validate_apply_ops(&call.arguments, &self.scene) {
            Ok(operations) => {
                let applied = operations.len();
                let request = ApplyRequest {
                    call_id: call.id.clone(),
                    kind: ApplyRequestKind::Apply { operations },
                };
                match self.send_apply_request(request) {
                    Ok(result) if result.ok => {
                        ai_tool_ok(call, serde_json::json!({ "applied": applied }))
                    }
                    Ok(result) => ai_tool_error(call, result.message),
                    Err(reason) => ai_tool_error(call, reason),
                }
            }
            Err(reason) => ai_tool_error(call, format!("transaction.apply: {reason}")),
        }
    }

    /// `transaction.undo` worker side: bridge an undo request to
    /// the main thread and map the reply to `{undone: true}` /
    /// an in-band error.
    fn execute_transaction_undo(&mut self, call: &ToolCall) -> ToolResult {
        let request = ApplyRequest {
            call_id: call.id.clone(),
            kind: ApplyRequestKind::Undo,
        };
        match self.send_apply_request(request) {
            Ok(result) if result.ok => ai_tool_ok(call, serde_json::json!({ "undone": true })),
            Ok(result) => ai_tool_error(call, result.message),
            Err(reason) => ai_tool_error(call, reason),
        }
    }
}

/// Scene counts object shared by `scene.inspect` and
/// `schema.describe` (`"scene"`): name plus per-collection counts
/// and the total triangle count (saturating sum).
fn scene_counts_json(scene: &CanonicalScene) -> serde_json::Value {
    let triangles = scene.meshes.iter().fold(0_usize, |acc, mesh| {
        acc.saturating_add(mesh.triangle_count())
    });
    serde_json::json!({
        "name": scene.name,
        "meshes": scene.meshes.len(),
        "nodes": scene.nodes.len(),
        "triangles": triangles,
        "materials": scene.materials.len(),
        "textures": scene.textures.len(),
        "animations": scene.animations.len(),
        "skins": scene.skins.len(),
        "audios": scene.audios.len(),
        "bodies": scene.bodies.len(),
    })
}

/// Successful in-band tool result (`error: None`).
fn ai_tool_ok(call: &ToolCall, output: serde_json::Value) -> ToolResult {
    ToolResult {
        call_id: call.id.clone(),
        ok: true,
        output,
        error: None,
    }
}

/// Failed in-band tool result: the message appears both as
/// `output.error` and as the result's `error` field (the runner
/// feeds the whole result JSON back to the model).
fn ai_tool_error(call: &ToolCall, message: String) -> ToolResult {
    ToolResult {
        call_id: call.id.clone(),
        ok: false,
        output: serde_json::json!({ "error": message.clone() }),
        error: Some(message),
    }
}

/// Mesh index from `asset.inspect` arguments: a non-negative
/// integer (or a numeric string) under `index`, else under
/// `asset_id` (the catalog schema's name). `None` when neither
/// parses.
fn ai_mesh_index_arg(arguments: &serde_json::Value) -> Option<usize> {
    for key in ["index", "asset_id"] {
        let Some(value) = arguments.get(key) else {
            continue;
        };
        if let Some(index) = value.as_u64() {
            return usize::try_from(index).ok();
        }
        if let Some(index) = value.as_i64()
            && index >= 0
        {
            return usize::try_from(index).ok();
        }
        if let Some(text) = value.as_str()
            && let Ok(index) = text.trim().parse::<usize>()
        {
            return Some(index);
        }
    }
    None
}

/// Effective `logs.query` limit: the `limit` argument (integer;
/// an unsigned value above `i64::MAX` saturates) or
/// [`AI_LOGS_DEFAULT_LIMIT`], clamped into `1..=100`.
fn ai_logs_limit(arguments: &serde_json::Value) -> usize {
    let value = arguments.get("limit");
    let raw = value
        .and_then(serde_json::Value::as_i64)
        .or_else(|| {
            value
                .and_then(serde_json::Value::as_u64)
                .map(|n| i64::try_from(n).unwrap_or(i64::MAX))
        })
        .unwrap_or(i64::try_from(AI_LOGS_DEFAULT_LIMIT).unwrap_or(20));
    usize::try_from(raw.clamp(1, 100)).unwrap_or(100)
}

/// Node index from a `scene.plan` operation: a non-negative
/// integer (or a numeric string) under `node`. `None` when it does
/// not parse (mirrors [`ai_mesh_index_arg`]'s tolerance).
fn ai_node_index_arg(operation: &serde_json::Value) -> Option<usize> {
    let value = operation.get("node")?;
    if let Some(index) = value.as_u64() {
        return usize::try_from(index).ok();
    }
    if let Some(index) = value.as_i64()
        && index >= 0
    {
        return usize::try_from(index).ok();
    }
    value.as_str()?.trim().parse::<usize>().ok()
}

/// Validate `transaction.apply`/`scene.plan` arguments against
/// `snapshot`: every operation must be
/// `{op: "set_translation", node: <index into snapshot.nodes>,
/// value: [x, y, z]}` with a value that is finite in both `f64`
/// and `f32`. Returns the parsed [`ApplyOp`]s in order, or a
/// tool-agnostic failure reason (callers prefix their tool name,
/// e.g. `scene.plan: …` / `transaction.apply: …`) for the first
/// invalid operation. Shared by the worker-side snapshot check
/// (`scene.plan` counts them, `transaction.apply` forwards them
/// over the bridge); the main thread additionally re-validates
/// the parsed ops against the live scene in
/// [`execute_apply_request`].
// The `as f32` narrowing is guarded by the finite checks around
// it (a finite `f64` beyond `f32::MAX` becomes infinite and is
// rejected), never a silent truncation of a usable value.
#[allow(clippy::cast_possible_truncation)]
pub fn validate_apply_ops(
    arguments: &serde_json::Value,
    snapshot: &CanonicalScene,
) -> Result<Vec<ApplyOp>, String> {
    let Some(operations) = arguments.get("operations") else {
        return Err("missing operations".to_owned());
    };
    let Some(operations) = operations.as_array() else {
        return Err("operations must be an array".to_owned());
    };
    let mut ops = Vec::with_capacity(operations.len());
    for (index, operation) in operations.iter().enumerate() {
        if !operation.is_object() {
            return Err(format!("operation {index} must be an object"));
        }
        let op = operation
            .get("op")
            .and_then(|value| value.as_str())
            .unwrap_or("");
        if op != "set_translation" {
            return Err(format!("operation {index}: unsupported op: {op}"));
        }
        let Some(node) = ai_node_index_arg(operation) else {
            return Err(format!("operation {index}: invalid node"));
        };
        if snapshot.nodes.get(node).is_none() {
            return Err(format!("operation {index}: node index out of range"));
        }
        let value = operation
            .get("value")
            .and_then(|value| value.as_array())
            .and_then(|components| {
                if components.len() != 3 {
                    return None;
                }
                let mut triple = [0.0_f32; 3];
                for (slot, component) in triple.iter_mut().zip(components) {
                    let wide = component.as_f64()?;
                    if !wide.is_finite() {
                        return None;
                    }
                    let narrow = wide as f32;
                    if !narrow.is_finite() {
                        return None;
                    }
                    *slot = narrow;
                }
                Some(triple)
            });
        let Some(value) = value else {
            return Err(format!(
                "operation {index}: value must be a finite [x, y, z] array"
            ));
        };
        ops.push(ApplyOp { node, value });
    }
    Ok(ops)
}

/// Validate `scene.plan` arguments against the frozen snapshot:
/// the [`validate_apply_ops`] rules, returning the operation
/// count or a `scene.plan: …` reason. Validation only — a valid
/// plan is never applied by the panel executor.
fn validate_scene_plan(
    scene: &CanonicalScene,
    arguments: &serde_json::Value,
) -> Result<usize, String> {
    validate_apply_ops(arguments, scene)
        .map(|ops| ops.len())
        .map_err(|reason| format!("scene.plan: {reason}"))
}

impl ToolExecutor for SceneReadExecutor {
    /// Dispatch by tool name (see the type docs). The `spec`
    /// parameter is unused: panel availability is decided by
    /// name here, and the runner has already obtained an approval
    /// decision before any call reaches the executor.
    fn execute(&mut self, call: &ToolCall, _spec: &ToolSpec) -> Result<ToolResult, ProtocolError> {
        Ok(match call.tool.as_str() {
            "scene.inspect" => ai_tool_ok(call, scene_counts_json(&self.scene)),
            "project.describe" => ai_tool_ok(
                call,
                serde_json::json!({
                    "scene_name": self.scene.name,
                    "source_file": self.source_file_name,
                    "mesh_count": self.scene.meshes.len(),
                }),
            ),
            "asset.inspect" => {
                let mesh = ai_mesh_index_arg(&call.arguments)
                    .and_then(|index| self.scene.meshes.get(index));
                match mesh {
                    Some(mesh) => ai_tool_ok(
                        call,
                        serde_json::json!({
                            "name": mesh.name,
                            "vertices": mesh.vertex_count(),
                            "triangles": mesh.triangle_count(),
                            "bounds_min": mesh.bounds_min,
                            "bounds_max": mesh.bounds_max,
                            "material": mesh.material,
                        }),
                    ),
                    None => ai_tool_error(call, "mesh index out of range".to_owned()),
                }
            }
            "schema.describe" => {
                let kind = call
                    .arguments
                    .get("type")
                    .or_else(|| call.arguments.get("schema"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                match kind {
                    "scene" => ai_tool_ok(call, scene_counts_json(&self.scene)),
                    "mesh" => ai_tool_ok(call, serde_json::json!(AI_MESH_SCHEMA_FIELDS)),
                    "" => ai_tool_error(call, "missing schema type".to_owned()),
                    other => ai_tool_error(call, format!("unknown schema type: {other}")),
                }
            }
            "logs.query" => {
                let limit = ai_logs_limit(&call.arguments);
                let start = self.script_logs.len().saturating_sub(limit);
                ai_tool_ok(call, serde_json::json!(&self.script_logs[start..]))
            }
            "scene.plan" => match validate_scene_plan(&self.scene, &call.arguments) {
                Ok(count) => ai_tool_ok(
                    call,
                    serde_json::json!({
                        "valid": true,
                        "operations": call
                            .arguments
                            .get("operations")
                            .cloned()
                            .unwrap_or(serde_json::Value::Null),
                        "summary": format!("{count} operation(s) validated (not applied)"),
                    }),
                ),
                Err(reason) => ai_tool_error(call, reason),
            },
            // Stage tools whose execution is not built yet: approval
            // is still exercised (the user may approve), and the
            // not-implemented result is fed back so the model adapts.
            "material.plan"
            | "script.stage_patch"
            | "asset.plan_import"
            | "build.plan"
            | "transaction.preview" => {
                ai_tool_error(call, format!("not implemented: {}", call.tool))
            }
            // Mutation tools execute on the editor main thread via
            // the apply bridge (see `with_apply_bridge`): validate
            // against the frozen snapshot first (invalid arguments
            // never touch the bridge), then block the worker until
            // the main thread replies. Without a bridge (direct
            // construction) this is the documented
            // "mutation bridge unavailable" in-band error.
            "transaction.apply" => self.execute_transaction_apply(call),
            "transaction.undo" => self.execute_transaction_undo(call),
            other => ai_tool_error(call, format!("tool not available in ASK mode: {other}")),
        })
    }
}

/// One pending ASK-mode run requested by the AI tab's Ask button
/// during a UI pass. The windowed host consumes it (see
/// [`EditorState::ai`]) and spawns the worker thread; lib-side
/// drawing never spawns threads itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AiSpawnRequest {
    /// The prompt text exactly as submitted (trimmed by the UI).
    pub prompt: String,
}

/// Maximum characters kept in a [`PendingApproval`]
/// arguments preview (and shown on the approval card).
pub const APPROVAL_PREVIEW_MAX_CHARS: usize = 300;

/// Truncate `text` to [`APPROVAL_PREVIEW_MAX_CHARS`] characters
/// (char-boundary safe: counts `char`s, never bytes).
#[must_use]
pub fn truncate_approval_preview(text: &str) -> String {
    text.chars().take(APPROVAL_PREVIEW_MAX_CHARS).collect()
}

/// One staged tool proposal awaiting the user's approval decision
/// in the AI tab. Built worker-side from the staged
/// [`ToolProposal`] (see [`PendingApproval::from_proposal`]),
/// carried to the UI over [`AiWorkerMsg::ApprovalRequested`], and
/// shown as the approval card; the user's click sets
/// [`AiPanelState::approval_decision`], which the windowed host
/// forwards to the blocked worker approver after the UI pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingApproval {
    /// [`ToolCall::id`] of the staged proposal.
    pub call_id: String,
    /// Dotted tool name (e.g. `scene.plan`).
    pub tool: String,
    /// Risk copied from the proposal at staging time.
    pub risk: ToolRisk,
    /// Arguments JSON, truncated to [`APPROVAL_PREVIEW_MAX_CHARS`]
    /// characters.
    pub arguments_preview: String,
}

impl PendingApproval {
    /// Approval summary for a staged `proposal`: call id/tool/risk
    /// copied over, arguments previewed via
    /// [`truncate_approval_preview`].
    #[must_use]
    pub fn from_proposal(proposal: &ToolProposal) -> Self {
        Self {
            call_id: proposal.call.id.clone(),
            tool: proposal.call.tool.clone(),
            risk: proposal.risk,
            arguments_preview: truncate_approval_preview(&proposal.call.arguments.to_string()),
        }
    }
}

/// AI tab panel state (Phase 7 ASK mode v1). Pure UI-boundary
/// state: the worker thread and its `mpsc` channel live in the
/// host (`main.rs`), which folds [`AiWorkerMsg`]s back in through
/// [`handle_ai_completion`].
#[derive(Debug, Clone)]
pub struct AiPanelState {
    /// Prompt text being edited in the AI tab's single-line field.
    pub prompt_draft: String,
    /// Latest status text (running/done/cancelled/failed…), shown
    /// under the prompt row. `None` before the first Ask.
    pub status: Option<String>,
    /// Transcript lines (the user's prompts plus one formatted
    /// line per run event), capped at [`AI_OUTPUT_LINE_CAP`]
    /// (drop-oldest); the tab shows the last 12.
    pub output_lines: Vec<String>,
    /// Whether a run is currently in flight (set by the Ask
    /// button, cleared by [`handle_ai_completion`] on `Done`).
    pub running: bool,
    /// Cancellation token for the in-flight run (a clone is also
    /// held by the host's worker thread); the Cancel button
    /// cancels through this clone. Cleared on `Done`.
    pub cancel_token: Option<CancellationToken>,
    /// Pending spawn request set by the Ask button during the
    /// current UI pass; the windowed host takes it after the pass
    /// (1-frame transition, like the PIE/script flags) and spawns
    /// the runner thread with it. `None` when no Ask is pending.
    pub spawn_request: Option<AiSpawnRequest>,
    /// Staged proposal awaiting the user's decision (set by
    /// [`handle_ai_completion`] on
    /// [`AiWorkerMsg::ApprovalRequested`], cleared by an
    /// Approve/Reject click in the AI tab and on run `Done`).
    /// `None` when no approval is pending — the approval card is
    /// hidden then, so idle frames draw exactly as before.
    pub pending_approval: Option<PendingApproval>,
    /// Decision recorded by the approval card's Approve/Reject
    /// buttons during the current UI pass; the windowed host takes
    /// it after the pass (`Option::take`) and forwards it to the
    /// worker approver over its decision channel — the same
    /// 1-frame pattern as the PIE/script/Ask flags. `None` when no
    /// decision is pending.
    pub approval_decision: Option<ApprovalDecision>,
}

impl Default for AiPanelState {
    fn default() -> Self {
        Self::new()
    }
}

impl AiPanelState {
    /// Fresh panel state: empty draft/transcript, not running.
    #[must_use]
    pub fn new() -> Self {
        Self {
            prompt_draft: String::new(),
            status: None,
            output_lines: Vec::new(),
            running: false,
            cancel_token: None,
            spawn_request: None,
            pending_approval: None,
            approval_decision: None,
        }
    }

    /// Whether the Ask button is enabled (see [`can_ask`]).
    #[must_use]
    pub fn can_ask(&self) -> bool {
        can_ask(self)
    }
}

/// Whether an Ask may start from `panel`: not already running and
/// the prompt draft is non-empty after trimming. Pure gate shared
/// by the Ask button's enabled state and tests.
#[must_use]
pub fn can_ask(panel: &AiPanelState) -> bool {
    !panel.running && !panel.prompt_draft.trim().is_empty()
}

/// One message from the ASK worker thread back to the UI thread:
/// a forwarded run [`AiEvent`], an approval request for a staged
/// proposal, or the run's terminal outcome (`Err` carries the
/// stringified [`ProtocolError`] / provider construction failure —
/// the worker maps at the send site so the channel payload stays a
/// plain `String`).
#[derive(Debug, Clone, PartialEq)]
pub enum AiWorkerMsg {
    /// A run event, forwarded verbatim from the runner's event
    /// sink (owned value moved into the channel; no clone of the
    /// event is needed worker-side beyond the channel send).
    Event(AiEvent),
    /// The run finished: `Ok` carries the [`RunnerOutcome`]
    /// (which is `Debug`, so it crosses the channel as-is);
    /// `Err` carries a human-readable failure string.
    Done(Result<RunnerOutcome, String>),
    /// A staged proposal needs the user's approval decision: the
    /// worker-side approver sends this and then blocks until the
    /// UI answers (or the run is cancelled/dropped). Folded into
    /// [`AiPanelState::pending_approval`] by
    /// [`handle_ai_completion`].
    ApprovalRequested {
        /// Summary of the staged proposal awaiting a decision.
        summary: PendingApproval,
    },
}

/// Append one transcript line to `panel`, dropping oldest past
/// [`AI_OUTPUT_LINE_CAP`].
fn push_ai_output_line(panel: &mut AiPanelState, line: String) {
    panel.output_lines.push(line);
    let excess = panel.output_lines.len().saturating_sub(AI_OUTPUT_LINE_CAP);
    if excess > 0 {
        panel.output_lines.drain(..excess);
    }
}

/// One-line transcript rendering of a run event (pinned strings):
///
/// - `ToolProposed` → `proposed: <tool>(<arguments JSON>)`
/// - `ToolStaged` → `staged: <call_id>`
/// - `ToolApproved` → `approved: <call_id>`
/// - `ToolRejected` → `rejected: <call_id>`
/// - `ToolExecuted` → `executed: <call_id> ok=<true|false>`
/// - `RunStarted` → `run started`
/// - `RunFinished` → `run finished (see status)`
#[must_use]
pub fn format_ai_event_line(event: &AiEvent) -> String {
    match event {
        AiEvent::RunStarted { .. } => "run started".to_owned(),
        AiEvent::ToolProposed { call } => {
            format!("proposed: {}({})", call.tool, call.arguments)
        }
        AiEvent::ToolStaged { call_id } => format!("staged: {call_id}"),
        AiEvent::ToolApproved { call_id } => format!("approved: {call_id}"),
        AiEvent::ToolRejected { call_id } => format!("rejected: {call_id}"),
        AiEvent::ToolExecuted { result } => {
            format!("executed: {} ok={}", result.call_id, result.ok)
        }
        AiEvent::RunFinished { .. } => "run finished (see status)".to_owned(),
    }
}

/// Status-line rendering of a finished run's [`RunnerOutcome`]:
/// `done: <prompt> prompt / <completion> completion tokens`,
/// `cancelled`, or `budget exhausted: <reason>`. The windowed
/// host/worker may stringify outcomes with exactly this fn so the
/// status text has one definition.
#[must_use]
pub fn format_runner_outcome(outcome: &RunnerOutcome) -> String {
    match outcome {
        RunnerOutcome::Completed { usage } => format!(
            "done: {} prompt / {} completion tokens",
            usage.prompt_tokens, usage.completion_tokens
        ),
        RunnerOutcome::BudgetExhausted { reason } => {
            format!("budget exhausted: {reason}")
        }
        RunnerOutcome::Cancelled => "cancelled".to_owned(),
    }
}

/// Pure reducer folding one worker message into the panel state:
/// `Event` appends its [`format_ai_event_line`] (capped);
/// `ApprovalRequested` stores the [`PendingApproval`] summary for
/// the approval card and appends an `approval needed: <tool>`
/// transcript line (the run stays `running` — the worker is
/// blocked awaiting the decision);
/// `Done(Ok(outcome))` ends the run (`running = false`, token and
/// any pending approval cleared, status from
/// [`format_runner_outcome`]);
/// `Done(Err(e))` ends it likewise with status `failed: <e>`. The
/// host's per-frame channel poll calls exactly this (see
/// `main.rs`).
pub fn handle_ai_completion(panel: &mut AiPanelState, msg: AiWorkerMsg) {
    match msg {
        AiWorkerMsg::Event(event) => {
            let line = format_ai_event_line(&event);
            push_ai_output_line(panel, line);
        }
        AiWorkerMsg::ApprovalRequested { summary } => {
            push_ai_output_line(panel, format!("approval needed: {}", summary.tool));
            panel.pending_approval = Some(summary);
        }
        AiWorkerMsg::Done(Ok(outcome)) => {
            panel.running = false;
            panel.cancel_token = None;
            panel.pending_approval = None;
            panel.approval_decision = None;
            panel.status = Some(format_runner_outcome(&outcome));
        }
        AiWorkerMsg::Done(Err(error)) => {
            panel.running = false;
            panel.cancel_token = None;
            panel.pending_approval = None;
            panel.approval_decision = None;
            panel.status = Some(format!("failed: {error}"));
        }
    }
}

/// Execute one approved mutation [`ApplyRequest`] on the **live**
/// document (editor main thread only — the windowed host drains
/// the apply channel each frame and calls exactly this).
///
/// - [`ApplyRequestKind::Apply`]: every operation is re-validated
///   against the live scene first (a scene must be loaded, each
///   `node` must exist, each `value` must be finite) — the worker
///   validated against its Ask-time snapshot, and the live scene
///   may have changed since (a node deleted by a scene swap must
///   fail here with the document and journal untouched, never a
///   tolerant partial write: validation of **all** ops precedes
///   any execution). One journal transaction labelled
///   `ai apply <call_id>` (base = the journal's current revision)
///   then runs one `editor.set_translation` command per op, each
///   `before` captured from the live node translation before the
///   transaction executes, so undo restores the true pre-apply
///   values. An empty operation list is a successful no-op
///   (`"applied 0 operation(s)"`, no journal entry — an empty
///   committed transaction would otherwise swallow the next
///   undo). On success the in-progress edit sessions are
///   discarded (they captured pre-apply node values; recording
///   one over the apply would corrupt the before/after pairs),
///   mirroring [`EditorState::apply_undo`]; `model_generation`
///   does **not** bump and `camera_target` is **not** cleared
///   (exactly like a manual translation edit: the host refreshes
///   the viewport from its world-matrix snapshot and the frozen
///   fit centre stays so the mesh visibly moves). A journal
///   execute error leaves the document unchanged for this
///   transaction (the journal compensates the applied prefix —
///   see `dabi_commands`) and is reported verbatim.
/// - [`ApplyRequestKind::Undo`]: [`EditorState::apply_undo`] —
///   the **most recent journal entry, whatever its origin**
///   (an AI apply, a manual slider edit, a scene replacement…).
///   There is no AI-only undo stack in v1 (documented
///   limitation); the scene-replaced branch of `apply_undo`
///   (generation bump, selection/save clears, PIE stop request,
///   fit-centre clear) applies exactly as for the Inspector
///   Undo button. Nothing to undo → `ok: false`,
///   `"nothing to undo"`; a journal error (surfaced by
///   `apply_undo` in [`EditorState::load_error`]) → `ok: false`
///   with that text.
///
/// PIE note: an apply lands on the canonical scene even while a
/// PIE session runs (the Inspector sliders are read-only then);
/// the isolated PIE world is unaffected and the change becomes
/// visible on PIE Stop, exactly like any canonical edit made
/// outside the PIE viewport.
#[must_use]
pub fn execute_apply_request(
    state: &mut EditorState,
    doc: &mut SceneDocument,
    req: ApplyRequest,
) -> ApplyResult {
    let call_id = req.call_id.clone();
    match req.kind {
        ApplyRequestKind::Apply { operations } => {
            let Some(loaded) = doc.loaded.as_ref() else {
                return ApplyResult {
                    call_id,
                    ok: false,
                    message: "transaction.apply: no scene loaded".to_owned(),
                };
            };
            // Live re-validation of every op BEFORE anything runs.
            let mut commands: Vec<SetTranslationCommand> = Vec::new();
            for (index, op) in operations.iter().enumerate() {
                let Some(node_data) = loaded.scene.nodes.get(op.node) else {
                    return ApplyResult {
                        call_id,
                        ok: false,
                        message: format!(
                            "transaction.apply: operation {index}: node {} out of range",
                            op.node
                        ),
                    };
                };
                if !op.value.iter().all(|component| component.is_finite()) {
                    return ApplyResult {
                        call_id,
                        ok: false,
                        message: format!(
                            "transaction.apply: operation {index}: value must be finite"
                        ),
                    };
                }
                commands.push(SetTranslationCommand {
                    node: op.node,
                    before: node_data.translation,
                    after: op.value,
                });
            }
            if commands.is_empty() {
                return ApplyResult {
                    call_id,
                    ok: true,
                    message: "applied 0 operation(s)".to_owned(),
                };
            }
            let mut transaction =
                Transaction::new(format!("ai apply {call_id}"), state.journal.revision());
            for command in commands {
                transaction = transaction.push(Box::new(command));
            }
            match state.journal.execute(doc, transaction, Permission::Write) {
                Ok(receipt) => {
                    state.translation_edit_session = None;
                    state.color_edit_session = None;
                    state.rotation_edit_session = None;
                    state.scale_edit_session = None;
                    state.override_edit_session = None;
                    state.viewport_drag = None;
                    ApplyResult {
                        call_id,
                        ok: true,
                        message: format!(
                            "applied {} operation(s) via {}",
                            receipt.applied, receipt.label
                        ),
                    }
                }
                Err(error) => ApplyResult {
                    call_id,
                    ok: false,
                    message: error.to_string(),
                },
            }
        }
        ApplyRequestKind::Undo => {
            let can_undo = state.journal.can_undo();
            if state.apply_undo(doc) {
                ApplyResult {
                    call_id,
                    ok: true,
                    message: "undone most recent transaction".to_owned(),
                }
            } else if can_undo {
                ApplyResult {
                    call_id,
                    ok: false,
                    message: state
                        .load_error
                        .clone()
                        .unwrap_or_else(|| "undo failed".to_owned()),
                }
            } else {
                ApplyResult {
                    call_id,
                    ok: false,
                    message: "nothing to undo".to_owned(),
                }
            }
        }
    }
}

/// Append the transcript line for a main-thread-executed AI
/// mutation: `applied <call_id>: ok=<true|false> (<message>)`,
/// capped like every other AI output line (drop-oldest past
/// [`AI_OUTPUT_LINE_CAP`]). The host calls this right after
/// [`execute_apply_request`] each frame; there is no
/// pending-apply card because the request executes the same
/// frame it lands (the approval card already showed the
/// operations arguments before the worker was unblocked).
pub fn note_ai_apply_applied(state: &mut EditorState, call_id: &str, ok: bool, message: &str) {
    push_ai_output_line(
        &mut state.ai,
        format!("applied {call_id}: ok={ok} ({message})"),
    );
}

/// Apply one Assets-tab load attempt to the document's loaded
/// slot.
///
/// On `Ok(new_loaded)`: one `editor.replace_scene` transaction
/// (label `"replace scene"`) is executed on `state.journal`
/// against `doc` — the slot assignment happens **inside** the
/// command's `apply` (which clones the command's `after`
/// snapshot into `doc.loaded`), so on success the bookkeeping
/// below runs: `selected_node` is cleared (its index belonged to
/// the old scene), `model_generation` increments by 1 (wrapping
/// at `u64::MAX` — a separate counter from the journal revision,
/// which the execute also bumps), and any previous `load_error`,
/// `save_error`, and `last_saved_path` are cleared (they
/// described the old scene), and the frozen fit centre clears
/// ([`EditorState::camera_target`] → `None`, so the new scene
/// auto-fits) — the windowed host's viewport-texture refresh
/// keys off that generation bump. A running PIE session was
/// built from the *old* scene, so success also requests its
/// stop (`pie_wants_stop` set when `pie_active`, both request
/// flags otherwise cleared, `pie_active`/`pie_error` cleared):
/// the host drops the PIE world after this frame's UI pass via
/// [`handle_pie_requests`], discarding it rather than letting it
/// pose the new scene. Any in-progress translation-edit session
/// is discarded (it belonged to the old scene). Undo/redo of the
/// transaction goes through
/// [`EditorState::apply_undo`]/[`EditorState::apply_redo`].
///
/// Snapshots: `before` is a clone of the slot's previous contents
/// (`None` when the slot was empty, so undoing a first load
/// empties the slot again); `after` owns the loaded replacement
/// and is cloned into the document on each apply/replay — two
/// retained snapshots per entry plus the apply clone, the
/// documented v1 memory cost.
///
/// On `Err(error)` from the load — or on a journal execute error
/// (only reachable with a broken journal for this command): the
/// previous scene in the slot is **retained** untouched (and
/// `selected_node`/`model_generation`/journal stay as they were;
/// a failed execute applies nothing); only `load_error` is set
/// to the error text, which the Viewport and Assets tabs both
/// show. Pure logic over the document + state, factored out of
/// the tab so it is unit-testable headlessly.
pub fn try_replace_model(
    state: &mut EditorState,
    doc: &mut SceneDocument,
    result: Result<LoadedScene, String>,
) {
    match result {
        Ok(new_loaded) => {
            let before = doc.loaded.clone().map(Box::new);
            let command = ReplaceSceneCommand {
                before,
                after: Box::new(new_loaded),
            };
            let base_revision = state.journal.revision();
            let transaction =
                Transaction::new("replace scene", base_revision).push(Box::new(command));
            match state.journal.execute(doc, transaction, Permission::Write) {
                Ok(_) => {
                    state.selected_node = None;
                    state.model_generation = state.model_generation.wrapping_add(1);
                    state.load_error = None;
                    state.material_texture_error = None;
                    state.save_error = None;
                    state.last_saved_path = None;
                    // PIE was built from the old scene: request its stop
                    // (the host drops the world after this UI pass).
                    state.pie_wants_stop = state.pie_active;
                    state.pie_wants_start = false;
                    state.pie_active = false;
                    state.pie_error = None;
                    // A translation session captured the old scene's node:
                    // discard it (both Inspector and viewport Alt+drag).
                    state.translation_edit_session = None;
                    state.color_edit_session = None;
                    state.rotation_edit_session = None;
                    state.scale_edit_session = None;
                    state.override_edit_session = None;
                    state.viewport_drag = None;
                    // The frozen fit centre described the old scene:
                    // clear it so the new scene auto-fits.
                    state.camera_target = None;
                }
                Err(error) => {
                    state.load_error = Some(format!("replace scene failed: {error}"));
                }
            }
        }
        Err(error) => {
            state.load_error = Some(error);
        }
    }
}

/// Instantiate a prefab `result` (typically `dabi_scene::load_prefab`
/// of the clicked `.dabiprefab` Assets entry) into the loaded scene
/// through one `editor.instantiate_prefab` journal transaction
/// (label `"instantiate prefab"`, no overrides in v1).
///
/// - On success: the new first root becomes
///   [`EditorState::selected_node`], the frozen fit centre clears
///   ([`EditorState::camera_target`] → `None`, fresh-content framing
///   like [`try_replace_model`]), and `load_error` clears.
///   `model_generation` is deliberately **not** bumped: the scene is
///   mutated in place, and the host's viewport refresh keys on the
///   world-snapshot/draws signature (which changes when nodes are
///   appended), not only on the generation counter.
/// - On `Err(error)` (invalid prefab file, no scene loaded, or an
///   instantiation failure — `dabi_scene::instantiate_prefab`
///   validates before mutating, so the scene is untouched): only
///   `load_error` is set.
///
/// Undo truncates every scene vector to its pre-instantiation length
/// (see `InstantiatePrefabCommand`); redo re-instantiates. Pure
/// logic over document + state, factored out of the tab for headless
/// tests.
pub fn try_instantiate_prefab(
    state: &mut EditorState,
    doc: &mut SceneDocument,
    result: Result<PrefabData, String>,
) {
    match result {
        Ok(prefab) => {
            let Some(loaded) = doc.loaded.as_ref() else {
                state.load_error = Some("no scene loaded".to_owned());
                return;
            };
            let before_lens = SceneVecLens::of(&loaded.scene);
            // Deterministic: successful instantiation appends the
            // whole template after the existing nodes, so the first
            // root lands at before_len + its template index.
            let expected_root = hierarchy_roots(&prefab.template.nodes)
                .first()
                .copied()
                .map(|root| before_lens.nodes + root);
            let command = InstantiatePrefabCommand {
                prefab: Box::new(prefab),
                overrides: Vec::new(),
                before_lens,
            };
            match execute_editor_transaction(
                &mut state.journal,
                doc,
                "instantiate prefab",
                Box::new(command),
            ) {
                Ok(_) => {
                    state.selected_node = expected_root;
                    state.camera_target = None;
                    state.load_error = None;
                }
                Err(error) => {
                    state.load_error = Some(format!("instantiate prefab failed: {error}"));
                }
            }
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
/// (`Option<LoadedScene>` inside [`SceneDocument`], whole scene +
/// viewport mesh index + base color) is owned by the **host**
/// (`main.rs`'s inner struct, alongside — not inside —
/// `EditorState`), and [`draw_editor_ui`] passes
/// `&mut SceneDocument` through this viewer per frame. Holding
/// the whole document (not just `&mut CanonicalScene`) is what
/// lets the Assets tab *replace* the loaded model on click via
/// [`try_replace_model`] and lets every tab execute journal
/// commands against the document. `state` and `document` are
/// disjoint fields, so tab code can destructure `self`
/// (`let Self { state, document, .. }`) and hand
/// `&document.loaded.scene.nodes` plus
/// `&mut state.selected_node` to the hierarchy walker, or copy
/// `selected_node` (a `Copy` index) before borrowing `document`
/// mutably for Inspector edits — no clone of mesh or scene data
/// is needed per frame.
pub struct EditorViewer<'a> {
    /// Editor state mutated by tab content (sliders, orbit, reset,
    /// asset directory/entries, load errors, generation counter).
    pub state: &'a mut EditorState,
    /// The scene document read/edited by Hierarchy + Inspector and
    /// replaced by Assets (`document.loaded` is `None` when no
    /// model loaded — tabs then show a label, and a failed Assets
    /// load keeps the previous value untouched).
    pub document: &'a mut SceneDocument,
    /// Real adapter summary from `dabi_platform`'s report, owned for
    /// the frame (see type docs).
    pub adapter_summary: String,
    /// Registered viewport texture, when the host has one.
    pub viewport_texture: Option<egui::TextureId>,
    /// Gizmo placement for this frame (owned copy of the host's
    /// `Option<&GizmoContext>`; `None` draws no handles).
    pub gizmo: Option<GizmoContext>,
}

/// Display label for a node: its name, or `#<index>` when unnamed
/// (or out of range, for the defensive markers below).
fn node_display_label(nodes: &[NodeData], index: usize) -> String {
    match nodes.get(index) {
        Some(node) if !node.name.is_empty() => node.name.clone(),
        _ => format!("#{index}"),
    }
}

/// Hierarchy label for `scene.nodes[index]`: the display label plus,
/// for prefab-instance roots, a `" [prefab:<name>]"` suffix (the name
/// from `scene.prefabs[prefab_source]`, or `"#<idx>"` when that index
/// is out of range or the prefab is unnamed — defensive).
#[must_use]
pub fn node_label(scene: &CanonicalScene, index: usize) -> String {
    let base = node_display_label(&scene.nodes, index);
    let Some(node) = scene.nodes.get(index) else {
        return base;
    };
    match node.prefab_source {
        None => base,
        Some(prefab_index) => {
            let name = scene
                .prefabs
                .get(prefab_index)
                .filter(|prefab| !prefab.name.is_empty())
                .map_or_else(|| format!("#{prefab_index}"), |prefab| prefab.name.clone());
            format!("{base} [prefab:{name}]")
        }
    }
}

/// Draw the Hierarchy tab content: one recursive row per node under
/// each root (see [`hierarchy_roots`]). Renders defensively — never
/// panics on out-of-range children, cycles, or deep graphs.
fn draw_hierarchy_tab(ui: &mut egui::Ui, scene: &CanonicalScene, selected: &mut Option<usize>) {
    let nodes = &scene.nodes;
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
            render_hierarchy_node(ui, scene, root, 0, &mut path, selected);
        }
    });
}

/// Draw the Profiler tab content: recorded-frame count and
/// average/p95/max/latest in milliseconds (2 decimal places, real
/// host-recorded values only — see [`ProfilerState::record`]),
/// then a bar graph `ui.available_width()` wide and
/// [`PROFILER_GRAPH_HEIGHT`] px tall. One bar per retained sample,
/// oldest left / newest right, each `rect.width() / capacity`
/// wide (so the graph fills left-to-right as the ring fills) and
/// tall in proportion to the y-max
/// `max(PROFILER_GRAPH_MIN_Y_MAX_MS, max sample)`; bar colors come
/// from [`frame_bar_color`]. A white line marks
/// [`FRAME_TARGET_MS`] (16.67 ms, the 60 Hz budget). With no
/// samples the tab shows only the empty-state label (the headless
/// smoke path never records, so this is its state too).
// `capacity as f32` below: the production cap is 240, exactly
// representable; a hypothetical huge custom cap only makes the
// bar width approximate, never wrong enough to misrender.
#[allow(clippy::cast_precision_loss)]
fn draw_profiler_tab(ui: &mut egui::Ui, profiler: &ProfilerState) {
    ui.heading("Profiler");
    let stats = &profiler.stats;
    if stats.count() == 0 {
        ui.label("No frame samples yet — interact with the editor to record frames.");
        return;
    }
    ui.label(format!("frames recorded: {}", stats.count()));
    ui.label(format!("average: {:.2} ms", stats.average()));
    ui.label(format!("p95: {:.2} ms", stats.p95()));
    ui.label(format!("max: {:.2} ms", stats.max()));
    ui.label(format!("latest: {:.2} ms", stats.latest().unwrap_or(0.0)));
    let width = ui.available_width();
    let width = if width.is_finite() && width > 0.0 {
        width
    } else {
        0.0
    };
    let (rect, _response) = ui.allocate_exact_size(
        egui::vec2(width, PROFILER_GRAPH_HEIGHT),
        egui::Sense::hover(),
    );
    let painter = ui.painter_at(rect);
    let y_max = PROFILER_GRAPH_MIN_Y_MAX_MS.max(stats.max());
    // `capacity >= 1` by construction (see `FrameStats::new`).
    let bar_width = rect.width() / stats.capacity() as f32;
    let mut x_offset = 0.0_f32;
    for &ms in stats.samples() {
        if ms > 0.0 && x_offset < rect.width() {
            let bar_height = (ms / y_max * rect.height())
                .clamp(0.0, rect.height())
                .max(1.0);
            let bar_rect = egui::Rect::from_min_size(
                egui::pos2(rect.min.x + x_offset, rect.max.y - bar_height),
                egui::vec2(bar_width, bar_height),
            )
            .intersect(rect);
            painter.rect_filled(bar_rect, egui::CornerRadius::ZERO, frame_bar_color(ms));
        }
        x_offset += bar_width;
    }
    // 16.67 ms target line (white, alpha) across the graph.
    let target_y = rect.max.y - (FRAME_TARGET_MS / y_max * rect.height());
    painter.line_segment(
        [
            egui::pos2(rect.min.x, target_y),
            egui::pos2(rect.max.x, target_y),
        ],
        egui::Stroke::new(1.0, egui::Color32::from_white_alpha(180)),
    );
    ui.label(format!("target: {FRAME_TARGET_MS:.2} ms (60 Hz)"));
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
    scene: &CanonicalScene,
    index: usize,
    depth: usize,
    path: &mut Vec<usize>,
    selected: &mut Option<usize>,
) {
    let nodes = &scene.nodes;
    let Some(node) = nodes.get(index) else {
        ui.add_enabled(false, egui::Label::new(format!("(missing child #{index})")));
        return;
    };
    if path.contains(&index) {
        ui.add_enabled(
            false,
            egui::Label::new(format!("(cycle) {}", node_label(scene, index))),
        );
        return;
    }
    let label = node_label(scene, index);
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
                render_hierarchy_node(ui, scene, child, depth + 1, path, selected);
            }
        });
    path.pop();
    if response.header_response.clicked() {
        *selected = Some(index);
    }
}

/// Fold one slider `Response`'s egui 0.38 interaction signals
/// into the shared rotation/scale [`InspectorEditSignals`].
fn aggregate_inspector_signals(signals: &mut InspectorEditSignals, response: &egui::Response) {
    signals.drag_started |= response.drag_started();
    signals.drag_stopped |= response.drag_stopped();
    signals.changed |= response.changed();
    signals.dragging |= response.dragged();
    signals.has_focus |= response.has_focus();
    signals.lost_focus |= response.lost_focus();
}

/// Registered reflect type name for scene nodes (see
/// [`register_editor_reflect_types`]).
pub const INSPECTOR_NODE_TYPE: &str = "NodeData";

/// Registered reflect type name for scene materials (see
/// [`register_editor_reflect_types`]).
pub const INSPECTOR_MATERIAL_TYPE: &str = "MaterialData";

/// The egui widget the Inspector uses for one reflected
/// [`ValueKind`] (see [`inspector_widget_for_kind`]). The journaled
/// TRS/material-color sections render their registered fields with
/// the pre-existing range sliders bound like-for-like (see
/// `draw_selected_node_inspector`); every other reflected field
/// uses the generic widget named here (see
/// `draw_reflected_generic_row`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InspectorWidgetKind {
    /// One `egui::DragValue` over an `f32` ([`ValueKind::F32`]).
    DragValue,
    /// One `egui::DragValue` over an `i32` ([`ValueKind::I32`]).
    IntDragValue,
    /// One `egui::Checkbox` ([`ValueKind::Bool`]).
    Checkbox,
    /// One single-line `egui::TextEdit` ([`ValueKind::String`]).
    TextEdit,
    /// Three `egui::DragValue`s ([`ValueKind::Vec3`]).
    Vec3DragValues,
    /// Four `egui::DragValue`s ([`ValueKind::Vec4`], e.g. RGBA).
    Vec4DragValues,
    /// Four `egui::DragValue`s over quaternion components
    /// ([`ValueKind::Quat`]; the node-rotation section renders its
    /// quat as YXZ Euler degrees instead, as before).
    QuatDragValues,
}

/// Map a reflected value kind to its Inspector widget. Pure and
/// total over the closed [`ValueKind`] set.
#[must_use]
pub const fn inspector_widget_for_kind(kind: ValueKind) -> InspectorWidgetKind {
    match kind {
        ValueKind::F32 => InspectorWidgetKind::DragValue,
        ValueKind::I32 => InspectorWidgetKind::IntDragValue,
        ValueKind::Bool => InspectorWidgetKind::Checkbox,
        ValueKind::String => InspectorWidgetKind::TextEdit,
        ValueKind::Vec3 => InspectorWidgetKind::Vec3DragValues,
        ValueKind::Vec4 => InspectorWidgetKind::Vec4DragValues,
        ValueKind::Quat => InspectorWidgetKind::QuatDragValues,
    }
}

/// One Inspector property row derived from registry metadata: the
/// registered type/field identity, its display label (the field
/// name verbatim in v1), its declared [`ValueKind`], and the
/// widget [`inspector_widget_for_kind`] assigns to that kind.
/// Returned by [`inspector_rows_for_type`] so the field-row logic
/// is testable headlessly (no GPU/window); the draw code iterates
/// the same rows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReflectInspectorRow {
    /// Registered type name the field belongs to.
    pub type_name: String,
    /// Registered field name.
    pub field_name: String,
    /// Display label for the row (field name verbatim in v1).
    pub label: String,
    /// Declared kind of the field's values.
    pub kind: ValueKind,
    /// Widget assigned to [`Self::kind`].
    pub widget: InspectorWidgetKind,
}

/// Inspector rows for `type_name` in `registry`, in registration
/// (declaration) order; empty when no such type is registered.
/// Registering a type at runtime therefore adds its rows here —
/// the draw code consumes exactly this list.
#[must_use]
pub fn inspector_rows_for_type(
    registry: &TypeRegistry,
    type_name: &str,
) -> Vec<ReflectInspectorRow> {
    registry.get(type_name).map_or_else(Vec::new, |info| {
        info.fields
            .iter()
            .map(|f| ReflectInspectorRow {
                type_name: type_name.to_string(),
                field_name: f.name.clone(),
                label: f.name.clone(),
                kind: f.kind,
                widget: inspector_widget_for_kind(f.kind),
            })
            .collect()
    })
}

fn reflect_type_mismatch(field: &str, expected: ValueKind, actual: ValueKind) -> ReflectError {
    ReflectError::TypeMismatch {
        field: field.to_string(),
        expected,
        actual,
    }
}

/// Register the editor's editable property types in `registry`:
/// `NodeData` (`name`: string, `translation`: vec3,
/// `rotation_xyzw`: quat, `scale`: vec3 — the fields the
/// selected-node Inspector edits) and `MaterialData` (`name`:
/// string, `base_color_factor`: vec4 — the material fields the
/// Inspector shows/edits in v1; `metallic_factor`/
/// `roughness_factor`/texture assignment have no Inspector UI or
/// journal command and are deliberately not registered). Fails
/// (leaving `registry` with any earlier registrations intact, per
/// `dabi_reflect` semantics) if a type is already registered.
#[allow(clippy::too_many_lines)]
pub fn register_editor_reflect_types(registry: &mut TypeRegistry) -> Result<(), ReflectError> {
    registry.register(
        TypeInfo::new(INSPECTOR_NODE_TYPE)
            .with_field(reflect_field(
                "name",
                ValueKind::String,
                |node: &NodeData| RefValue::String(node.name.clone()),
                |node: &mut NodeData, value: &RefValue| match value {
                    RefValue::String(text) => {
                        node.name.clone_from(text);
                        Ok(())
                    }
                    other => Err(reflect_type_mismatch(
                        "name",
                        ValueKind::String,
                        other.kind(),
                    )),
                },
            ))
            .with_field(reflect_field(
                "translation",
                ValueKind::Vec3,
                |node: &NodeData| RefValue::Vec3(node.translation),
                |node: &mut NodeData, value: &RefValue| match value {
                    RefValue::Vec3(vec) => {
                        node.translation = *vec;
                        Ok(())
                    }
                    other => Err(reflect_type_mismatch(
                        "translation",
                        ValueKind::Vec3,
                        other.kind(),
                    )),
                },
            ))
            .with_field(reflect_field(
                "rotation_xyzw",
                ValueKind::Quat,
                |node: &NodeData| RefValue::Quat(node.rotation_xyzw),
                |node: &mut NodeData, value: &RefValue| match value {
                    RefValue::Quat(quat) => {
                        node.rotation_xyzw = *quat;
                        Ok(())
                    }
                    other => Err(reflect_type_mismatch(
                        "rotation_xyzw",
                        ValueKind::Quat,
                        other.kind(),
                    )),
                },
            ))
            .with_field(reflect_field(
                "scale",
                ValueKind::Vec3,
                |node: &NodeData| RefValue::Vec3(node.scale),
                |node: &mut NodeData, value: &RefValue| match value {
                    RefValue::Vec3(vec) => {
                        node.scale = *vec;
                        Ok(())
                    }
                    other => Err(reflect_type_mismatch(
                        "scale",
                        ValueKind::Vec3,
                        other.kind(),
                    )),
                },
            )),
    )?;
    registry.register(
        TypeInfo::new(INSPECTOR_MATERIAL_TYPE)
            .with_field(reflect_field(
                "name",
                ValueKind::String,
                |material: &MaterialData| RefValue::String(material.name.clone()),
                |material: &mut MaterialData, value: &RefValue| match value {
                    RefValue::String(text) => {
                        material.name.clone_from(text);
                        Ok(())
                    }
                    other => Err(reflect_type_mismatch(
                        "name",
                        ValueKind::String,
                        other.kind(),
                    )),
                },
            ))
            .with_field(reflect_field(
                "base_color_factor",
                ValueKind::Vec4,
                |material: &MaterialData| RefValue::Vec4(material.base_color_factor),
                |material: &mut MaterialData, value: &RefValue| match value {
                    RefValue::Vec4(vec) => {
                        material.base_color_factor = *vec;
                        Ok(())
                    }
                    other => Err(reflect_type_mismatch(
                        "base_color_factor",
                        ValueKind::Vec4,
                        other.kind(),
                    )),
                },
            )),
    )
}

/// A fresh registry with [`register_editor_reflect_types`] applied
/// (the registrations are static and valid; `EditorState::new`
/// uses this — a failed registration here would leave the registry
/// incomplete and is caught by the reflect-inspector tests
/// asserting its contents).
#[must_use]
pub fn editor_reflect_registry() -> TypeRegistry {
    let mut registry = TypeRegistry::new();
    let _registered = register_editor_reflect_types(&mut registry);
    registry
}

/// Draw one generic reflected-value row (the
/// [`inspector_widget_for_kind`] widget for its kind) and return
/// whether it changed. Used for registered fields beyond the
/// journaled TRS/material-color sections in v1: edits write back
/// through the registry setter with no journal transaction
/// (documented limitation — there is no editor command for such
/// fields yet).
fn draw_reflected_generic_row(ui: &mut egui::Ui, label: &str, value: &mut RefValue) -> bool {
    match value {
        RefValue::F32(component) => ui
            .add(egui::DragValue::new(component).prefix(format!("{label} ")))
            .changed(),
        RefValue::I32(component) => ui
            .add(egui::DragValue::new(component).prefix(format!("{label} ")))
            .changed(),
        RefValue::Bool(flag) => ui.checkbox(flag, label).changed(),
        RefValue::String(text) => {
            ui.label(label);
            ui.add(egui::TextEdit::singleline(text)).changed()
        }
        RefValue::Vec3(vec) => {
            let mut changed = false;
            for (axis, component) in ["X", "Y", "Z"].into_iter().zip(vec.iter_mut()) {
                changed |= ui
                    .add(egui::DragValue::new(component).prefix(format!("{label} {axis} ")))
                    .changed();
            }
            changed
        }
        RefValue::Vec4(vec) => {
            let mut changed = false;
            for (axis, component) in ["X", "Y", "Z", "W"].into_iter().zip(vec.iter_mut()) {
                changed |= ui
                    .add(egui::DragValue::new(component).prefix(format!("{label} {axis} ")))
                    .changed();
            }
            changed
        }
        RefValue::Quat(quat) => {
            let mut changed = false;
            for (axis, component) in ["X", "Y", "Z", "W"].into_iter().zip(quat.iter_mut()) {
                changed |= ui
                    .add(egui::DragValue::new(component).prefix(format!("{label} {axis} ")))
                    .changed();
            }
            changed
        }
    }
}

/// Draw the Inspector's selected-node section: name/mesh labels,
/// translation sliders, YXZ Euler-degree rotation sliders, and
/// scale sliders. Translation and scale bind **directly** to
/// `scene.nodes[index]` fields; rotation edits a local Euler triple
/// live-written back as a quaternion on change (the edit is the
/// real scene data; showing another frame reads the new values
/// back). While PIE runs (`pie_active`) the translation sliders
/// render disabled (`ui.add_enabled(false, …)`) and rotation/scale
/// render as read-only labels (v1:
/// the PIE world is an isolated clone — see [`build_pie`]) and any
/// in-progress edit session is discarded, leaving the journal
/// untouched. A stale `index` (scene replaced since selection)
/// falls back to the "select a node" label instead of panicking.
///
/// Journal capture (editable branch): the node's translation is
/// snapshotted **before** this frame's sliders run
/// (`frame_start`), each slider's egui response is aggregated into
/// [`TranslationEditSignals`], and
/// [`update_translation_edit_session`] executes exactly one
/// `editor.set_translation` transaction when the drag/commit
/// finishes — frames mid-drag record nothing. The caller likewise snapshots
/// `fit_centre_before_edit` (the mesh node's static world-bounds
/// centre before this frame) so the session start can freeze
/// `camera_target` at the pre-edit centre (see the pure fn); the
/// PIE branch leaves both untouched (session discarded, target
/// kept until PIE stop clears it).
/// Draw the Inspector's material section for the selected node's
/// mesh material (editable branch only; PIE renders read-only
/// labels in [`draw_selected_node_inspector`]): material name,
/// `base_color_factor` RGBA sliders (0.0..=1.0) bound **directly**
/// to `scene.materials[m].base_color_factor` (live-written during
/// the drag, so the viewport re-renders via the host's
/// material-color refresh bits), and the read-only texture label
/// from [`material_texture_label`]. No material (`None`) renders
/// nothing and discards any stale color session; an out-of-range
/// material index renders a "(missing)" label, also discarding the
/// session. Journal capture mirrors translation: the frame-start
/// color is snapshotted before the sliders run (inside the mutable
/// material borrow below) and [`update_color_edit_session`]
/// executes one `editor.set_material_color` transaction on finish.
/// `material_name`/`texture_label` are snapshotted immutably by
/// the caller before the node's mutable borrow.
#[allow(clippy::too_many_arguments)]
fn draw_material_inspector(
    ui: &mut egui::Ui,
    doc: &mut SceneDocument,
    registry: &TypeRegistry,
    material_index: Option<usize>,
    material_name: Option<&str>,
    texture_label: Option<&str>,
    journal: &mut CommandJournal,
    color_session: &mut Option<ColorEditSession>,
    load_error: &mut Option<String>,
) {
    let Some(material) = material_index else {
        *color_session = None;
        return;
    };
    let Some(name) = material_name else {
        ui.label(format!("Material: #{material} (missing)"));
        ui.label("Texture: none");
        *color_session = None;
        return;
    };
    if name.is_empty() {
        ui.label(format!("Material: #{material}"));
    } else {
        ui.label(format!("Material: {name} (#{material})"));
    }
    // Registry-driven rows (see `inspector_rows_for_type`): the
    // `name` row is the header label above; `base_color_factor`
    // keeps its journaled sliders (same widgets, same direct
    // binding, same one-transaction-per-drag capture below); any
    // other registered material field renders the generic
    // reflected widget and writes back through the registry.
    let mut signals = ColorEditSignals::default();
    let mut frame_start_color: Option<[f32; 4]> = None;
    let mut current_color: Option<[f32; 4]> = None;
    for row in inspector_rows_for_type(registry, INSPECTOR_MATERIAL_TYPE) {
        match row.field_name.as_str() {
            "name" => {}
            "base_color_factor" => {
                ui.label("base_color_factor (editable):");
                // Re-borrow the material mutably for the sliders; the
                // frame-start snapshot comes from the live value before any
                // slider ran this frame (rail-click jump guard, like
                // translation).
                if let Some(mat) = doc
                    .loaded
                    .as_mut()
                    .and_then(|loaded| loaded.scene.materials.get_mut(material))
                {
                    frame_start_color = Some(mat.base_color_factor);
                    for (label, component) in ["base R", "base G", "base B", "base A"]
                        .into_iter()
                        .zip(&mut mat.base_color_factor)
                    {
                        let response = ui.add(egui::Slider::new(component, 0.0..=1.0).text(label));
                        signals.drag_started |= response.drag_started();
                        signals.drag_stopped |= response.drag_stopped();
                        signals.changed |= response.changed();
                        signals.dragging |= response.dragged();
                        signals.has_focus |= response.has_focus();
                        signals.lost_focus |= response.lost_focus();
                    }
                    current_color = Some(mat.base_color_factor);
                }
            }
            other => {
                if let Some(mat) = doc
                    .loaded
                    .as_mut()
                    .and_then(|loaded| loaded.scene.materials.get_mut(material))
                {
                    let erased: &dyn std::any::Any = &*mat;
                    if let Ok(mut value) =
                        registry.get_field(INSPECTOR_MATERIAL_TYPE, erased, other)
                        && draw_reflected_generic_row(ui, &row.label, &mut value)
                    {
                        let erased_mut: &mut dyn std::any::Any = &mut *mat;
                        let _set =
                            registry.set_field(INSPECTOR_MATERIAL_TYPE, erased_mut, other, &value);
                    }
                }
            }
        }
    }
    if let Some(texture_label) = texture_label {
        ui.label(texture_label);
    }
    ui.label("texture assignment deferred (read-only in v1)");
    let (Some(frame_start_color), Some(current_color)) = (frame_start_color, current_color) else {
        *color_session = None;
        return;
    };
    // `mat` above is dead, so `doc` can be re-borrowed for the
    // journal execute (same pattern as the translation sliders).
    let _recorded = update_color_edit_session(
        color_session,
        journal,
        doc,
        material,
        frame_start_color,
        current_color,
        signals,
        load_error,
    );
}

/// Draw the Inspector's prefab-override section for `selected`
/// (called after the TRS/material sections with the node borrow
/// dead, so `doc` can be re-borrowed freely):
///
/// - Selected node is a prefab instance root
///   (`prefab_source.is_some()`): one row per stored override —
///   path label ([`prefab_override_path_label`]), kind label, an
///   `X` remove button, and per-kind value sliders. The sliders
///   edit a **draft** seeded from the active
///   [`OverrideEditSession`] draft for this row (or the stored
///   value when no session is active), live-applied to the
///   addressed descendant on change, and synced back into the
///   session by [`update_override_edit_session`] — the stored
///   `prefab_overrides[index]` entry changes only when the session
///   finishes and executes `editor.set_prefab_override`. Rotation
///   sliders edit YXZ Euler degrees converted from/into the draft
///   quaternion (same v1 Euler limitations as the node rotation
///   section); scale sliders clamp edits to
///   [`SCALE_EDIT_MIN`]..=[`SCALE_EDIT_MAX`]; translation sliders
///   extend their ±10 range to include the current component
///   (never-clamp-on-view, like the node sliders). Removing an
///   override (the `X` button) executes
///   `editor.remove_prefab_override` and discards any override
///   session (slot indices shift): the descendant keeps its
///   current values — **removing does not revert it to the
///   template value in v1** (labelled in the UI).
/// - The selected node sits inside a prefab instance
///   ([`find_prefab_instance_root`] resolves, including the root
///   itself): a "+ Translation override (selected node)" button
///   appending `Translation(current node translation)` at the
///   computed path via `editor.add_prefab_override`.
/// - Otherwise nothing renders; a stale session for another root
///   is discarded (selection changed, mirror of the other
///   sessions' discard rules).
///
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn draw_prefab_overrides_inspector(
    ui: &mut egui::Ui,
    doc: &mut SceneDocument,
    selected: usize,
    journal: &mut CommandJournal,
    override_session: &mut Option<OverrideEditSession>,
    load_error: &mut Option<String>,
) {
    // Owned snapshot (the mutable rows below re-borrow `doc`):
    // instance-root flag + stored overrides for `selected`, and
    // the add-override candidate for the selected node.
    let snapshot = doc.loaded.as_ref().and_then(|loaded| {
        let node = loaded.scene.nodes.get(selected)?;
        Some((
            node.prefab_source.is_some(),
            node.prefab_overrides.clone(),
            find_prefab_instance_root(&loaded.scene, selected),
        ))
    });
    let Some((is_instance_root, overrides, add_candidate)) = snapshot else {
        *override_session = None;
        return;
    };
    // Selection changed to a node this session does not belong to
    // (its rows are not drawn here): discard without recording.
    if override_session
        .as_ref()
        .is_some_and(|active| active.root != selected)
    {
        *override_session = None;
    }
    if is_instance_root {
        ui.label("Prefab overrides (editable):");
        if overrides.is_empty() {
            ui.label("Prefab overrides: (none)");
        }
        let mut remove_request: Option<(usize, PrefabOverride)> = None;
        for (index, stored) in overrides.iter().enumerate() {
            ui.horizontal(|ui| {
                ui.label(format!(
                    "override {index}: path {} ({})",
                    prefab_override_path_label(&stored.path),
                    prefab_override_kind_label(&stored.value)
                ));
                if ui.button("X").clicked() {
                    remove_request = Some((index, stored.clone()));
                }
            });
            // Draft seed: the session temp copy when this row's
            // session is active (mid-drag frames), else the stored
            // value. The widgets edit this frame-local copy; the
            // session sync + descendant live-write happen below.
            let seeded = match override_session.as_ref() {
                Some(active) if active.root == selected && active.index == index => active.draft,
                _ => stored.value,
            };
            let mut signals = InspectorEditSignals::default();
            let draft = match seeded {
                PrefabOverrideValue::Translation(mut value) => {
                    for (axis, component) in ["X", "Y", "Z"].into_iter().zip(&mut value) {
                        // Extends ±10 to include the current value
                        // (never clamp-on-view, like node translation).
                        let lo = (-10.0f32).min(*component);
                        let hi = 10.0f32.max(*component);
                        let response = ui.add(
                            egui::Slider::new(component, lo..=hi)
                                .text(format!("override {index} T{axis}")),
                        );
                        aggregate_inspector_signals(&mut signals, &response);
                    }
                    PrefabOverrideValue::Translation(value)
                }
                PrefabOverrideValue::Rotation(quat) => {
                    let mut euler_degrees = quat_to_euler_degrees(quat);
                    for (axis, component) in ["X", "Y", "Z"].into_iter().zip(&mut euler_degrees) {
                        let response = ui.add(
                            egui::Slider::new(component, -180.0..=180.0)
                                .text(format!("override {index} R{axis}")),
                        );
                        aggregate_inspector_signals(&mut signals, &response);
                    }
                    if signals.changed {
                        PrefabOverrideValue::Rotation(euler_degrees_to_quat(euler_degrees))
                    } else {
                        PrefabOverrideValue::Rotation(quat)
                    }
                }
                PrefabOverrideValue::Scale(mut value) => {
                    for (axis, component) in ["X", "Y", "Z"].into_iter().zip(&mut value) {
                        let response = ui.add(
                            egui::Slider::new(component, SCALE_EDIT_MIN..=SCALE_EDIT_MAX)
                                .clamping(egui::SliderClamping::Edits)
                                .text(format!("override {index} S{axis}")),
                        );
                        aggregate_inspector_signals(&mut signals, &response);
                    }
                    PrefabOverrideValue::Scale(value)
                }
            };
            if signals.changed {
                live_apply_prefab_override_value(doc, selected, &stored.path, draft);
            }
            let _recorded = update_override_edit_session(
                override_session,
                journal,
                doc,
                selected,
                index,
                stored,
                draft,
                signals,
                load_error,
            );
        }
        if let Some((removed_index, removed)) = remove_request {
            // Slot indices shift under any active session: discard
            // it wholesale (mirror of the other discard sites).
            *override_session = None;
            if let Err(error) =
                execute_remove_prefab_override(journal, doc, selected, removed_index, removed)
            {
                *load_error = Some(format!("remove prefab override failed: {error}"));
            }
        }
        if !overrides.is_empty() {
            ui.label(
                "Removing an override (X) does NOT revert the descendant to its \
                 template value in v1: it keeps its current values (re-instantiate \
                 the prefab to restore template values).",
            );
        }
    }
    if let Some((instance_root, path)) = add_candidate {
        ui.label("Prefab override for selected node:");
        if ui
            .button("+ Translation override (selected node)")
            .clicked()
        {
            // Fresh lengths/values at click time (an edit may have
            // executed earlier this same frame).
            let capture = doc.loaded.as_ref().and_then(|loaded| {
                let root_node = loaded.scene.nodes.get(instance_root)?;
                let selected_node = loaded.scene.nodes.get(selected)?;
                Some((root_node.prefab_overrides.len(), selected_node.translation))
            });
            if let Some((before_len, current_translation)) = capture {
                let added = PrefabOverride {
                    path,
                    value: PrefabOverrideValue::Translation(current_translation),
                };
                if let Err(error) =
                    execute_add_prefab_override(journal, doc, instance_root, before_len, added)
                {
                    *load_error = Some(format!("add prefab override failed: {error}"));
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn draw_selected_node_inspector(
    ui: &mut egui::Ui,
    doc: &mut SceneDocument,
    registry: &TypeRegistry,
    index: usize,
    pie_active: bool,
    journal: &mut CommandJournal,
    session: &mut Option<TranslationEditSession>,
    color_session: &mut Option<ColorEditSession>,
    rotation_session: &mut Option<RotationEditSession>,
    scale_session: &mut Option<ScaleEditSession>,
    override_session: &mut Option<OverrideEditSession>,
    camera_target: &mut Option<[f32; 3]>,
    fit_centre_before_edit: Option<[f32; 3]>,
    load_error: &mut Option<String>,
) {
    // Registry-driven property rows for this section (see
    // `inspector_rows_for_type`): computed from `registry` before
    // any mutable borrow; the PIE branch guards its read-only
    // sections by them and the editable branch iterates them.
    let node_rows = inspector_rows_for_type(registry, INSPECTOR_NODE_TYPE);
    let material_rows = inspector_rows_for_type(registry, INSPECTOR_MATERIAL_TYPE);
    // Material snapshot for this node (mesh -> material), read
    // immutably before the mutable node borrow below: the raw
    // material index (for the missing-material label), plus the
    // validated name/color/texture label when the index resolves.
    let (material_index, material_snapshot) = doc.loaded.as_ref().map_or((None, None), |loaded| {
        let raw = loaded
            .scene
            .nodes
            .get(index)
            .and_then(|node| node.mesh)
            .and_then(|mesh| loaded.scene.meshes.get(mesh))
            .and_then(|mesh| mesh.material);
        let snapshot = raw.and_then(|mat_idx| {
            let mat = loaded.scene.materials.get(mat_idx)?;
            Some((
                mat.name.clone(),
                mat.base_color_factor,
                material_texture_label(&loaded.scene, mat_idx),
            ))
        });
        (raw, snapshot)
    });
    let (material_name, material_texture) = match &material_snapshot {
        Some((name, _color, texture)) => (Some(name.as_str()), Some(texture.as_str())),
        None => (None, None),
    };
    let Some(node) = doc
        .loaded
        .as_mut()
        .and_then(|loaded| loaded.scene.nodes.get_mut(index))
    else {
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
    if pie_active {
        // PIE runs an isolated clone (spec §5): editing the scene
        // here would mutate a document the PIE viewport no longer
        // shows, so the sliders render disabled (read-only) until
        // Stop discards the PIE world. Any edit session in flight
        // is discarded without recording (journal untouched).
        *session = None;
        *color_session = None;
        *rotation_session = None;
        *scale_session = None;
        *override_session = None;
        if node_rows.iter().any(|row| row.field_name == "translation") {
            ui.label("translation (PIE running, read-only):");
            for (label, component) in ["translation X", "translation Y", "translation Z"]
                .into_iter()
                .zip(&mut node.translation)
            {
                let lo = (-10.0f32).min(*component);
                let hi = 10.0f32.max(*component);
                ui.add_enabled(false, egui::Slider::new(component, lo..=hi).text(label));
            }
        }
        if node_rows
            .iter()
            .any(|row| row.field_name == "rotation_xyzw")
        {
            ui.label(format!(
                "rotation (degrees, PIE running, read-only): {:?}",
                quat_to_euler_degrees(node.rotation_xyzw)
            ));
            ui.label(format!(
                "rotation (xyzw, PIE running, read-only): {:?}",
                node.rotation_xyzw
            ));
        }
        if node_rows.iter().any(|row| row.field_name == "scale") {
            ui.label(format!("scale (PIE running, read-only): {:?}", node.scale));
        }
        if node.prefab_source.is_some() {
            ui.label("Prefab overrides (PIE running, read-only):");
            if node.prefab_overrides.is_empty() {
                ui.label("Prefab overrides: (none)");
            }
            for (override_index, stored) in node.prefab_overrides.iter().enumerate() {
                ui.label(format!(
                    "override {override_index}: path {} ({}) {:?}",
                    prefab_override_path_label(&stored.path),
                    prefab_override_kind_label(&stored.value),
                    stored.value
                ));
            }
        }
        if let Some((name, color, texture)) = &material_snapshot {
            if name.is_empty() {
                ui.label(format!(
                    "Material: #{} (PIE running, read-only)",
                    material_index.unwrap_or(0)
                ));
            } else {
                ui.label(format!(
                    "Material: {name} (#{}) (PIE running, read-only)",
                    material_index.unwrap_or(0)
                ));
            }
            if material_rows
                .iter()
                .any(|row| row.field_name == "base_color_factor")
            {
                ui.label(format!("base_color_factor (read-only): {color:?}"));
            }
            ui.label(texture.as_str());
        }
        ui.label(
            "Scene edits are disabled during PIE: the play world is an \
             isolated clone and Stop discards its changes.",
        );
        return;
    }
    // Registry-driven TRS sections: iterate the registered
    // `NodeData` fields in declaration order — `name` is the
    // header label above; `translation`, `rotation_xyzw` and
    // `scale` keep their existing slider widgets, direct scene
    // bindings and per-drag journal capture verbatim (hybrid: the
    // registry drives the field list/order, the widgets are
    // unchanged); any other registered node field renders the
    // generic reflected widget and writes back through the
    // registry. Frame-start snapshots precede the loop: a click
    // on a rail jumps the value in the same frame the drag
    // starts, so each session's `before` must come from before
    // any slider ran this frame.
    let frame_start = node.translation;
    let mut signals = TranslationEditSignals::default();
    let mut current_translation = node.translation;
    let frame_start_quat = node.rotation_xyzw;
    let mut current_quat = node.rotation_xyzw;
    let mut rotation_signals = InspectorEditSignals::default();
    let frame_start_scale = node.scale;
    let mut current_scale = node.scale;
    let mut scale_signals = InspectorEditSignals::default();
    for row in node_rows {
        match row.field_name.as_str() {
            "name" => {}
            "translation" => {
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
                    let response = ui.add(egui::Slider::new(component, lo..=hi).text(label));
                    signals.drag_started |= response.drag_started();
                    signals.drag_stopped |= response.drag_stopped();
                    signals.changed |= response.changed();
                    signals.dragging |= response.dragged();
                    signals.has_focus |= response.has_focus();
                    signals.lost_focus |= response.lost_focus();
                }
                current_translation = node.translation;
            }
            "rotation_xyzw" => {
                // Rotation sliders (YXZ Euler degrees): the local euler triple
                // is extracted from the frame-start quaternion before any
                // slider runs; sliders edit the triple and — only when a slider
                // actually changed this frame, so merely viewing a node never
                // rewrites its quaternion through an Euler roundtrip — the
                // result is live-written back as a quaternion, like translation
                // live-writes its components during the drag. The ±180° seam
                // and 90° pitch jumps are the documented Euler v1 limitations.
                let mut euler_degrees = quat_to_euler_degrees(frame_start_quat);
                ui.label("rotation (degrees, editable):");
                for (label, component) in ["rotation X", "rotation Y", "rotation Z"]
                    .into_iter()
                    .zip(&mut euler_degrees)
                {
                    let response = ui.add(egui::Slider::new(component, -180.0..=180.0).text(label));
                    aggregate_inspector_signals(&mut rotation_signals, &response);
                }
                if rotation_signals.changed {
                    node.rotation_xyzw = euler_degrees_to_quat(euler_degrees);
                }
                current_quat = node.rotation_xyzw;
            }
            "scale" => {
                // Scale sliders (0.01..=5.0 on edit): `SliderClamping::Edits`
                // (egui 0.38, verified in the registry source) clamps only once
                // the user edits, so viewing an imported zero/negative/large
                // component never clamps real data — the same never-clamp-on-
                // view rule the translation sliders enforce by extending their
                // range. An edit therefore lands in the documented v1 range
                // (avoiding a degenerate zero matrix) while stored data outside
                // it survives untouched until edited.
                ui.label("scale (editable):");
                for (label, component) in ["scale X", "scale Y", "scale Z"]
                    .into_iter()
                    .zip(&mut node.scale)
                {
                    let response = ui.add(
                        egui::Slider::new(component, SCALE_EDIT_MIN..=SCALE_EDIT_MAX)
                            .clamping(egui::SliderClamping::Edits)
                            .text(label),
                    );
                    aggregate_inspector_signals(&mut scale_signals, &response);
                }
                current_scale = node.scale;
            }
            other => {
                let erased: &dyn std::any::Any = &*node;
                if let Ok(mut value) = registry.get_field(INSPECTOR_NODE_TYPE, erased, other)
                    && draw_reflected_generic_row(ui, &row.label, &mut value)
                {
                    let erased_mut: &mut dyn std::any::Any = &mut *node;
                    let _set = registry.set_field(INSPECTOR_NODE_TYPE, erased_mut, other, &value);
                }
            }
        }
    }
    // One journal transaction per finished drag/commit per TRS axis
    // group (nothing while a drag is still in flight); see the pure
    // fns for the rules. `node` (borrowed from `doc`) is dead after
    // this point, so `doc` can be re-borrowed for the executes.
    let _recorded = update_translation_edit_session(
        session,
        journal,
        doc,
        index,
        frame_start,
        current_translation,
        signals,
        camera_target,
        fit_centre_before_edit,
        load_error,
    );
    let _recorded = update_rotation_edit_session(
        rotation_session,
        journal,
        doc,
        index,
        frame_start_quat,
        current_quat,
        rotation_signals,
        camera_target,
        fit_centre_before_edit,
        load_error,
    );
    let _recorded = update_scale_edit_session(
        scale_session,
        journal,
        doc,
        index,
        frame_start_scale,
        current_scale,
        scale_signals,
        camera_target,
        fit_centre_before_edit,
        load_error,
    );
    // Material section (after TRS; `node` is dead, so the material
    // borrow inside the helper is disjoint).
    draw_material_inspector(
        ui,
        doc,
        registry,
        material_index,
        material_name,
        material_texture,
        journal,
        color_session,
        load_error,
    );
    // Prefab-override section (instance roots list/edit/remove;
    // descendants get the add-override capture) — see
    // `draw_prefab_overrides_inspector`; `node` is long dead, so
    // the helper re-borrows `doc` freely.
    draw_prefab_overrides_inspector(ui, doc, index, journal, override_session, load_error);
    ui.label(
        "rotation uses YXZ Euler degrees (-180..=180; jumps at the \
         ±180 seam and at 90° pitch are known Euler limitations; \
         viewport gizmo rotation is Shift+drag about a world \
         axis); scale edits clamp to \
         0.01..=5.0 (out-of-range imported values are preserved \
         until edited; viewport gizmo scale is Ctrl+drag on an \
         axis, or on the centre handle for uniform scale); \
         TRS edits apply in the viewport via the \
         mesh node's world matrix (mesh-node animation applies; \
         skinned meshes use GPU skinning in the viewport)",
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
/// (only for a positive-duration clip; scrubs go through
/// [`set_anim_time`]'s clamp and preserve `playing`), and a
/// `time / duration` label. `scene.animations` must be non-empty
/// (caller checks — with no clips the caller shows a label and
/// this row is not drawn); `clip_index` is clamped to range here
/// at the use site, and a stale `time` from a previous scene /
/// shorter clip is clamped into the active clip's range before
/// the slider renders (a paused transport would otherwise keep
/// posing past the end of the new clip).
fn draw_transport(ui: &mut egui::Ui, scene: &CanonicalScene, state: &mut EditorState) {
    let last = scene.animations.len() - 1;
    state.playback.clip_index = state.playback.clip_index.min(last);
    let duration = clip_duration(&scene.animations[state.playback.clip_index]);
    set_anim_time(state, scene, state.playback.time);
    ui.horizontal(|ui| {
        let selected = clip_display_label(
            &scene.animations[state.playback.clip_index],
            state.playback.clip_index,
        );
        egui::ComboBox::from_id_salt("anim_clip")
            .selected_text(selected)
            .show_ui(ui, |ui| {
                for (index, clip) in scene.animations.iter().enumerate() {
                    let label = clip_display_label(clip, index);
                    if ui
                        .selectable_label(state.playback.clip_index == index, label)
                        .clicked()
                    {
                        state.playback.clip_index = index;
                        state.playback.time = 0.0;
                    }
                }
            });
        let play_label = if state.playback.playing {
            "Pause"
        } else {
            "Play"
        };
        if ui.button(play_label).clicked() {
            state.playback.playing = !state.playback.playing;
        }
        if duration > 0.0 {
            let mut scrub_time = state.playback.time;
            if ui
                .add(egui::Slider::new(
                    &mut scrub_time,
                    0.0..=duration.max(0.001),
                ))
                .changed()
            {
                set_anim_time(state, scene, scrub_time);
            }
        }
        ui.label(format!("{:.2}s / {:.2}s", state.playback.time, duration));
    });
}

/// Finish any active viewport Alt+drag session against the
/// document (one journal transaction iff the mesh node moved; a
/// bare clear when no scene is loaded). No-op between drags.
fn finish_active_viewport_drag(state: &mut EditorState, doc: &mut SceneDocument) {
    if state.viewport_drag.is_some() {
        let _recorded = finish_viewport_drag(state, doc);
    }
}

/// Draw the primary mesh node's world-axis gizmo over the
/// viewport image and apply any axis drags: projects the origin
/// and the three axis tips (world `+X`/`+Y`/`+Z` at the node
/// origin, see [`GizmoContext`]) through the context's FIT-ONLY
/// matrix (`gizmo.fit_mvp`, so each world point's node transform
/// is applied once — see [`GizmoContext`]'s projection contract)
/// via [`project_to_screen`] onto `image_rect`, draws each arrow
/// (segment + arrowhead;
/// hovered axis thicker), and registers a `Sense::drag` interact
/// per axis over the segment's bounding rect expanded by
/// [`GIZMO_HIT_TOLERANCE`]. A dragged axis projects the pointer
/// delta onto its screen direction and feeds
/// `axis * (mag_px * viewport_world_per_pixel)` to
/// [`apply_translation_delta_core`] with `from_gizmo = true` —
/// translation **only along that world axis** (the grab scale is
/// the same documented approximation as Alt+drag) — **unless**
/// the drag is a rotation or a scale: an active
/// [`SessionKind::Rotate`] session, or no session yet with
/// `shift` held this frame, latches rotate mode for the drag
/// (releasing Shift mid-drag keeps rotating; pressing Shift
/// mid-translate keeps translating), and each dragged axis feeds
/// its interact pointer position
/// (`Response::interact_pointer_pos`, egui 0.38) plus its screen
/// direction to [`apply_rotation_delta_core`], which accumulates
/// via [`rotation_delta_for_pointer`] about that **world** axis;
/// likewise an active [`SessionKind::Scale`] session, or no
/// session yet with `ctrl` held this frame, latches scale mode
/// for the drag (see [`GizmoMode::for_modifiers`]), and each
/// dragged axis's pointer delta projected onto its screen
/// direction feeds [`apply_scale_delta_core`] to scale **only
/// along that world axis** (clamped to the Inspector's scale
/// range — see [`gizmo_scale_after_drag`]). In scale mode only, a
/// small centre handle at the origin additionally drags for a
/// **uniform** scale (delta projected radially outward).
///
/// Returns `true` iff any axis reported `dragged()` this frame
/// (egui keeps the drag source for the whole press, so it stays
/// true even when the pointer moves off the hit-rect). Axes whose
/// origin or tip projects to `None` (behind the camera) are
/// skipped entirely; an unprojectable origin draws nothing. The
/// caller suppresses orbit/Alt handling and the
/// finish-on-release check while this (or an active gizmo
/// session) owns the drag — see [`viewport_drag_mode`].
#[allow(clippy::too_many_lines)]
fn draw_gizmo_and_apply_drag(
    ui: &mut egui::Ui,
    state: &mut EditorState,
    document: &mut SceneDocument,
    gizmo: &GizmoContext,
    image_rect: egui::Rect,
    shift: bool,
    ctrl: bool,
) -> bool {
    const AXIS_COLORS: [egui::Color32; 3] = [
        egui::Color32::from_rgb(255, 90, 90),
        egui::Color32::from_rgb(120, 255, 120),
        egui::Color32::from_rgb(100, 140, 255),
    ];
    // Arrowhead: 8pt segments at ±150° from the axis direction —
    // cos(150°) = −√3/2 ≈ −0.8660, sin(150°) = 0.5 (perpendicular).
    const ARROWHEAD_BACK: f32 = -0.866_025_4;
    const ARROWHEAD_SIDE: f32 = 0.5;
    const ARROWHEAD_LEN: f32 = 8.0;

    let Some(origin) = project_to_screen(&gizmo.fit_mvp, gizmo.origin_world, image_rect) else {
        return false;
    };
    let mut tips: [Option<egui::Pos2>; 3] = [None, None, None];
    for (axis, tip) in tips.iter_mut().enumerate() {
        let world = GIZMO_AXIS_WORLD[axis];
        let tip_world = [
            gizmo.origin_world[0] + world[0] * gizmo.axis_length,
            gizmo.origin_world[1] + world[1] * gizmo.axis_length,
            gizmo.origin_world[2] + world[2] * gizmo.axis_length,
        ];
        *tip = project_to_screen(&gizmo.fit_mvp, tip_world, image_rect);
    }
    let hovered = match tips {
        [Some(x), Some(y), Some(z)] => ui
            .ctx()
            .input(|input| input.pointer.latest_pos())
            .and_then(|pos| gizmo_axis_at(origin, [x, y, z], pos, GIZMO_HIT_TOLERANCE)),
        _ => None,
    };

    // The gizmo mode is latched by the session kind when one is
    // active; with no session, this frame's modifiers decide
    // (and the session created below latches it for the whole
    // drag).
    let gizmo_mode = match state.viewport_drag {
        Some(session) => match session.kind {
            SessionKind::Translate { .. } => GizmoMode::Translate,
            SessionKind::Rotate { .. } => GizmoMode::Rotate,
            SessionKind::Scale { .. } => GizmoMode::Scale,
        },
        None => GizmoMode::for_modifiers(shift, ctrl),
    };
    let painter = ui.painter();
    let mut any_dragged = false;
    let mut pending_translate: Vec<(usize, f32)> = Vec::new();
    let mut pending_rotate: Vec<(usize, egui::Pos2, egui::Vec2)> = Vec::new();
    let mut pending_scale: Vec<(Option<usize>, f32)> = Vec::new();
    for axis in 0..3 {
        let Some(tip) = tips[axis] else {
            continue;
        };
        let width = if hovered == Some(axis) { 3.0 } else { 2.0 };
        let stroke = egui::Stroke::new(width, AXIS_COLORS[axis]);
        painter.line_segment([origin, tip], stroke);
        if let Some(dir) = axis_screen_dir(origin, tip) {
            let perp = egui::vec2(-dir.y, dir.x);
            for sign in [ARROWHEAD_SIDE, -ARROWHEAD_SIDE] {
                let head_dir = dir * ARROWHEAD_BACK + perp * sign;
                painter.line_segment([tip, tip + head_dir * ARROWHEAD_LEN], stroke);
            }
        }
        let hit_rect = egui::Rect::from_two_pos(origin, tip).expand(GIZMO_HIT_TOLERANCE);
        let axis_response = ui.interact(
            hit_rect,
            // `Id::unique` (egui 0.38's `Id::new` replacement):
            // deterministic hash of the ("gizmo_axis", axis) salt.
            egui::Id::unique(("gizmo_axis", axis)),
            egui::Sense::drag(),
        );
        if axis_response.dragged() {
            any_dragged = true;
            match gizmo_mode {
                GizmoMode::Rotate => {
                    // `interact_pointer_pos` (egui 0.38): the pointer
                    // position while this widget is being dragged
                    // (`None` off-interaction — a non-source axis
                    // never reports `dragged()`, so this is the
                    // drag-source axis's live pointer).
                    if let Some(curr) = axis_response.interact_pointer_pos() {
                        let dir = axis_screen_dir(origin, tip).unwrap_or(egui::Vec2::ZERO);
                        pending_rotate.push((axis, curr, dir));
                    }
                }
                GizmoMode::Scale => {
                    if let Some(dir) = axis_screen_dir(origin, tip) {
                        let mag_px = axis_response.drag_delta().dot(dir);
                        pending_scale.push((Some(axis), mag_px));
                    }
                }
                GizmoMode::Translate => {
                    if let Some(dir) = axis_screen_dir(origin, tip) {
                        let mag_px = axis_response.drag_delta().dot(dir);
                        pending_translate.push((axis, mag_px));
                    }
                }
            }
        }
    }
    // Centre handle (scale mode only): a small disc at the origin
    // whose drag scales uniformly. Registered after the axes so
    // it wins hit-testing near the origin; its delta projects
    // radially outward from the origin (falling back to
    // right/up-grows when the pointer sits on the origin).
    if gizmo_mode == GizmoMode::Scale {
        painter.circle_filled(origin, 5.0, egui::Color32::WHITE);
        let center_rect = egui::Rect::from_center_size(
            origin,
            egui::vec2(2.0 * GIZMO_HIT_TOLERANCE, 2.0 * GIZMO_HIT_TOLERANCE),
        );
        let center_response = ui.interact(
            center_rect,
            egui::Id::unique("gizmo_scale_center"),
            egui::Sense::drag(),
        );
        if center_response.dragged() {
            any_dragged = true;
            let delta = center_response.drag_delta();
            let mag_px = match center_response
                .interact_pointer_pos()
                .map(|pos| pos - origin)
            {
                Some(outward) if outward.length() > 0.0 && outward.length().is_finite() => {
                    delta.dot(outward.normalized())
                }
                _ => delta.x - delta.y,
            };
            pending_scale.push((None, mag_px));
        }
    }
    if !pending_translate.is_empty() || !pending_rotate.is_empty() || !pending_scale.is_empty() {
        // Resolved immutably before the mutable borrow (same
        // pattern as the Alt+drag path; see `draw_viewport_image`).
        let drag_inputs = document.loaded.as_ref().map(|loaded_scene| {
            (
                find_mesh_node(&loaded_scene.scene, loaded_scene.mesh_index),
                viewport_world_per_pixel(loaded_scene, &loaded_scene.scene),
                static_mesh_fit_centre(&loaded_scene.scene, loaded_scene),
            )
        });
        let (yaw, pitch) = (state.yaw, state.pitch);
        if let (Some(loaded_scene), Some((mesh_node, world_per_pixel, pre_drag_fit_centre))) =
            (document.loaded.as_mut(), drag_inputs)
        {
            for (axis, mag_px) in pending_translate {
                let scale = mag_px * world_per_pixel;
                let world = GIZMO_AXIS_WORLD[axis];
                let delta_world = [world[0] * scale, world[1] * scale, world[2] * scale];
                // PIE is excluded by the caller (no gizmo drawn or
                // interacted while PIE runs), hence `false` here.
                let _applied = apply_translation_delta_core(
                    state,
                    &mut loaded_scene.scene,
                    mesh_node,
                    pre_drag_fit_centre,
                    false,
                    delta_world,
                    true,
                );
            }
            for (axis, curr_pointer, axis_dir) in pending_rotate {
                // PIE excluded by the caller, hence `false` here
                // (the core's own PIE guard mirrors translate's).
                let _applied = apply_rotation_delta_core(
                    state,
                    &mut loaded_scene.scene,
                    mesh_node,
                    pre_drag_fit_centre,
                    false,
                    axis,
                    origin,
                    curr_pointer,
                    axis_dir,
                    yaw,
                    pitch,
                );
            }
            for (axis, mag_px) in pending_scale {
                // PIE excluded by the caller, hence `false` here
                // (the core's own PIE guard mirrors translate's).
                let _applied = apply_scale_delta_core(
                    state,
                    &mut loaded_scene.scene,
                    mesh_node,
                    pre_drag_fit_centre,
                    false,
                    axis,
                    mag_px,
                );
            }
        }
    }
    any_dragged
}

/// Draw the viewport image (or the unavailable label) and handle
/// its drag: gizmo-axis drags first (translate, or rotate when
/// Shift latched rotate mode at drag start, or scale when Ctrl
/// latched scale mode at drag start — see
/// [`draw_gizmo_and_apply_drag`]), then Alt+drag translates the
/// mesh node in the camera plane (see [`apply_viewport_drag`]),
/// a plain drag orbits (see [`apply_orbit_drag`]) — the pure
/// precedence is [`viewport_drag_mode_with_ctrl`]. Extracted
/// from `EditorViewer::draw_viewport_tab` (which captures `alt` /
/// `shift` / `ctrl` / `pie_active` at tab start) to keep that fn
/// readable.
///
/// Rules per frame, with the image `Response`:
/// - Gizmo (`gizmo.is_some() && !pie_active`): world-axis arrows
///   at the mesh-node origin (see [`draw_gizmo_and_apply_drag`]).
///   An axis `dragged()` — or an active gizmo session — owns the
///   frame: neither Alt+drag nor orbit runs, and the
///   finish-on-release check below is suppressed until the axis
///   drag itself reports not-dragged (egui retains the drag
///   source off-rect, so the session continues until release).
/// - `alt && dragged && !pie_active` (and no gizmo ownership):
///   translate via the shared core (session created on the first
///   applied frame), resolving mesh node + grab scale + fit
///   centre immutably first (`loaded.scene` cannot be borrowed
///   mutably and immutably at once — see `apply_viewport_drag`'s
///   borrow note).
/// - Orbit otherwise when `dragged`, delta non-zero, and there is
///   **no active drag session** (translate or rotate):
///   releasing Alt (or Shift) mid-drag must not suddenly orbit
///   with the remaining movement — the session simply pauses
///   (translation resumes if Alt is re-pressed before release).
///   `alt && !pie_active` is passed
///   to [`viewport_drag_mode`] as its `alt`, so while PIE runs an
///   Alt+drag falls through to this orbit path (translation is
///   inert there), exactly as before.
/// - `!dragged && !gizmo_axis_dragged` with an active session
///   finishes it (pointer released): one journal entry iff the
///   mesh node moved (translation), rotated, or scaled. With no
///   texture at all, any stale session finishes the same way.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::fn_params_excessive_bools)] // alt/shift/ctrl/pie_active snapshot egui's Modifiers fields 1:1
fn draw_viewport_image(
    ui: &mut egui::Ui,
    state: &mut EditorState,
    document: &mut SceneDocument,
    viewport_texture: Option<egui::TextureId>,
    alt: bool,
    shift: bool,
    ctrl: bool,
    pie_active: bool,
    gizmo: Option<&GizmoContext>,
) {
    if let Some(id) = viewport_texture {
        let response =
            ui.add(egui::Image::new((id, egui::vec2(480.0, 360.0))).sense(egui::Sense::drag()));
        let dragged = response.dragged();
        let delta = response.drag_delta();
        // Gizmo first: drawn/interacted only outside PIE (the PIE
        // tab start already discarded any gizmo session).
        let gizmo_axis_dragged = match gizmo {
            Some(gizmo_ctx) if !pie_active => draw_gizmo_and_apply_drag(
                ui,
                state,
                document,
                gizmo_ctx,
                response.rect,
                shift,
                ctrl,
            ),
            _ => false,
        };
        // Effective gizmo mode for the precedence fn: latched by
        // the session kind while a drag is active (rotate stays
        // rotate after Shift is released; scale stays scale
        // after Ctrl is released; translate stays translate if
        // Shift/Ctrl are then pressed), else this frame's
        // modifiers via [`GizmoMode::for_modifiers`].
        let (gizmo_mode, session_is_gizmo) = match state.viewport_drag {
            Some(session) => match session.kind {
                SessionKind::Rotate { .. } => (GizmoMode::Rotate, true),
                SessionKind::Scale { .. } => (GizmoMode::Scale, true),
                SessionKind::Translate { from_gizmo } => (GizmoMode::Translate, from_gizmo),
            },
            None => (GizmoMode::for_modifiers(shift, ctrl), false),
        };
        let (shift_effective, ctrl_effective) = match gizmo_mode {
            GizmoMode::Rotate => (true, false),
            GizmoMode::Scale => (false, true),
            GizmoMode::Translate => (false, false),
        };
        let gizmo_active = gizmo_axis_dragged || session_is_gizmo;
        match viewport_drag_mode_with_ctrl(
            alt && !pie_active,
            shift_effective,
            ctrl_effective,
            gizmo_active,
        ) {
            ViewportDragMode::Gizmo | ViewportDragMode::Rotate | ViewportDragMode::Scale => {
                // Already applied above; consumes the drag.
            }
            ViewportDragMode::Translate => {
                if dragged {
                    // Resolved immutably before the mutable borrow:
                    // mesh node, grab scale, and the pre-drag static
                    // fit centre (frozen into `state.camera_target`
                    // if this frame creates the session — see
                    // `apply_translation_delta_core`).
                    let drag_inputs = document.loaded.as_ref().map(|loaded_scene| {
                        (
                            find_mesh_node(&loaded_scene.scene, loaded_scene.mesh_index),
                            viewport_world_per_pixel(loaded_scene, &loaded_scene.scene),
                            static_mesh_fit_centre(&loaded_scene.scene, loaded_scene),
                        )
                    });
                    if let (
                        Some(loaded_scene),
                        Some((mesh_node, world_per_pixel, pre_drag_fit_centre)),
                    ) = (document.loaded.as_mut(), drag_inputs)
                    {
                        let _applied = apply_viewport_drag_scaled(
                            state,
                            &mut loaded_scene.scene,
                            mesh_node,
                            world_per_pixel,
                            pre_drag_fit_centre,
                            pie_active,
                            delta.x,
                            delta.y,
                        );
                    }
                }
            }
            ViewportDragMode::Orbit => {
                if dragged && delta != egui::Vec2::ZERO && state.viewport_drag.is_none() {
                    apply_orbit_drag(state, delta.x, delta.y);
                }
            }
        }
        if !dragged && !gizmo_axis_dragged {
            finish_active_viewport_drag(state, document);
        }
    } else {
        ui.label("Viewport texture unavailable");
        finish_active_viewport_drag(state, document);
    }
}

/// Draw the project hub: the Viewport tab's content while
/// nothing is loaded ([`hub_should_show`]). Shows the load
/// error (same red treatment as the Viewport/Assets tabs —
/// [`try_open_project`] failures land in
/// [`EditorState::load_error`]), the recent-projects list
/// (click attempts that project through [`try_open_project`],
/// missing paths keep their `"(missing)"` label and stay
/// clickable-to-retry via [`recent_project_label`]), the
/// "Open project…" text field + button (the Assets tab's
/// directory-text pattern; no file dialog in v1), and the
/// disabled "Create project" button with
/// [`HUB_CREATE_PROJECT_HINT`] (no in-editor create path in
/// v1 — honest, not faked).
fn draw_hub_panel(ui: &mut egui::Ui, state: &mut EditorState, document: &mut SceneDocument) {
    ui.heading("Dabi Studio");
    ui.label("No project is open.");
    if let Some(error) = &state.load_error {
        ui.label(egui::RichText::new(error.clone()).color(egui::Color32::RED));
    }
    ui.separator();
    ui.label("Recent projects");
    if state.recent_projects.is_empty() {
        ui.label("No recent projects yet — recents are kept for this session only.");
    } else {
        // Clicked path copied out first: the load below needs
        // `&mut state` while the entries borrow it (same
        // pattern as the Assets tab's clicked-scene copy-out).
        let mut clicked: Option<PathBuf> = None;
        for path in &state.recent_projects {
            if ui
                .selectable_label(false, recent_project_label(path))
                .clicked()
            {
                clicked = Some(path.clone());
            }
        }
        if let Some(path) = clicked {
            try_open_project(state, document, &path);
        }
    }
    ui.separator();
    ui.label("Open project");
    ui.add(
        egui::TextEdit::singleline(&mut state.hub_project_dir_text)
            .hint_text("project directory containing a .dabiproject manifest"),
    );
    let open_text = state.hub_project_dir_text.trim().to_owned();
    if ui.button("Open project…").clicked() && !open_text.is_empty() {
        try_open_project(state, document, Path::new(&open_text));
    }
    // Disabled in v1 (see `HUB_CREATE_PROJECT_HINT`): creating a
    // project is `dabi_cli::run_new`'s job and the editor does
    // not depend on `dabi_cli`.
    ui.add_enabled(false, egui::Button::new("Create project"))
        .on_hover_text(HUB_CREATE_PROJECT_HINT);
    ui.label("Tip: `dabi new <dir>` creates a project in a terminal.");
}

/// Draw the Inspector's "Save selected node as prefab" button:
/// enabled only with a selection in a loaded scene; the outcome
/// lands in [`EditorState::prefab_status`] (shown in the save
/// section) or [`EditorState::load_error`].
fn draw_save_prefab_button(
    ui: &mut egui::Ui,
    state: &mut EditorState,
    document: &mut SceneDocument,
) {
    let can_save_prefab = state.selected_node.is_some() && document.loaded.is_some();
    if ui
        .add_enabled(
            can_save_prefab,
            egui::Button::new("Save selected node as prefab"),
        )
        .clicked()
        && let (Some(index), Some(loaded)) = (state.selected_node, document.loaded.as_ref())
    {
        let _saved = apply_save_prefab_action(state, loaded, index);
    }
}

impl EditorViewer<'_> {
    /// Draw the Viewport tab: load error, animation transport (when
    /// a model is loaded), skinning-limitation note, then the
    /// viewport image with drag-to-orbit — or, while Alt is held,
    /// Alt+drag camera-plane translation of the mesh node feeding
    /// the undo journal (see [`apply_viewport_drag`] /
    /// [`finish_viewport_drag`]) — or the unavailable label.
    fn draw_viewport_tab(&mut self, ui: &mut egui::Ui) {
        // Disjoint field split: transport reads the loaded scene's
        // clips while writing `state.playback`.
        let Self {
            state,
            document,
            viewport_texture,
            gizmo,
            ..
        } = self;
        // Alt/Shift/Ctrl snapshots for this frame, captured
        // before the image draws (egui 0.38
        // `InputState::modifiers`, `Modifiers::alt` /
        // `Modifiers::shift` / `Modifiers::ctrl` — the same
        // `ctx.input(|i| i.modifiers.…)` pattern the undo
        // shortcuts use in `draw_editor_ui`): the whole pointer
        // drag below keys off these one-frame values (the gizmo
        // mode is latched by the session kind once a gizmo drag
        // starts — see `draw_gizmo_and_apply_drag`).
        let alt = ui.ctx().input(|i| i.modifiers.alt);
        let shift = ui.ctx().input(|i| i.modifiers.shift);
        let ctrl = ui.ctx().input(|i| i.modifiers.ctrl);
        let pie_active = state.pie_active;
        if pie_active {
            // PIE runs an isolated clone (see `build_pie`): any
            // in-progress viewport drag session (Alt+drag, gizmo
            // translate, or gizmo rotate — cleared wholesale
            // here) is discarded without recording (journal
            // untouched, mirroring the Inspector's PIE session
            // discard); alt-drag is ignored while PIE runs and
            // the drag orbits instead (below).
            state.viewport_drag = None;
            state.color_edit_session = None;
            state.rotation_edit_session = None;
            state.scale_edit_session = None;
            state.override_edit_session = None;
        }
        // PIE vehicle keys (v1): poll egui's held keys once per
        // presented frame while PIE runs — the same
        // `ctx.input(...)` snapshot pattern as the gizmo
        // modifiers above and the undo shortcuts in
        // `draw_editor_ui` — and map them through the pure
        // [`vehicle_controls_from_keys`]. PIE itself receives no
        // keys any other way (`step_pie` reads only the
        // `PieWorld` field [`handle_pie_requests`] copies this
        // value into at frame start). Guarded by egui's
        // text-entry focus report (the undo-shortcut pattern), so
        // typing WASD/Space into a focused text field drives
        // nothing and zeroes the controls instead. While a
        // vehicle is live in PIE, `apply_keyboard_orbit`
        // suppresses its WASD bindings (arrows still orbit), so
        // held WASD drives without also orbiting the camera.
        // WASD/Space do not collide with the gizmo, whose modes
        // key off Alt/Shift/Ctrl modifiers only (and gizmo drags
        // are disabled while PIE runs anyway).
        if pie_active && !ui.ctx().egui_wants_keyboard_input() {
            let (w, a, s, d, space) = ui.ctx().input(|input| {
                (
                    input.key_down(egui::Key::W),
                    input.key_down(egui::Key::A),
                    input.key_down(egui::Key::S),
                    input.key_down(egui::Key::D),
                    input.key_down(egui::Key::Space),
                )
            });
            state.pie_vehicle_controls = vehicle_controls_from_keys(w, a, s, d, space);
        } else {
            state.pie_vehicle_controls = dabi_physics::VehicleControls::default();
        }
        // Project hub: with no project/scene loaded the main
        // area is the start screen (recents + open-by-path +
        // disabled create) instead of the empty viewport. Any
        // loaded scene (host seed, Assets load, hub open) hides
        // it — see `hub_has_project` / `hub_should_show`.
        if hub_should_show(hub_has_project(state, document)) {
            draw_hub_panel(ui, state, document);
            finish_active_viewport_drag(state, document);
            return;
        }
        if let Some(error) = &state.load_error {
            ui.label(egui::RichText::new(error.clone()).color(egui::Color32::RED));
        }
        // PIE physics toggle (spec §5/§9, v1): the buttons only set
        // request flags — the host builds/drops the cloned PieWorld
        // after this UI pass via `handle_pie_requests` (1-frame
        // transition). Play needs a loaded scene; Stop is always
        // available while a session is active.
        ui.horizontal(|ui| {
            if state.pie_active {
                if ui.button("Stop").clicked() {
                    state.pie_wants_stop = true;
                }
                // PIE vehicle (v1, session-only — see
                // `PieWorld::spawn_vehicle_on_pie`): the buttons
                // only set flags; `handle_pie_requests` applies
                // them to the host `PieWorld` next frame. Spawn
                // replaces a live vehicle; Remove is enabled
                // only while one is live in the session.
                if ui.button("Spawn vehicle").clicked() {
                    state.pie_vehicle_wants_spawn = true;
                }
                if ui
                    .add_enabled(state.pie_vehicle_live, egui::Button::new("Remove vehicle"))
                    .clicked()
                {
                    state.pie_vehicle_wants_remove = true;
                }
                ui.label("PIE running — scene edits discarded on stop");
            } else {
                let can_play = document.loaded.is_some();
                if ui
                    .add_enabled(can_play, egui::Button::new("Play (PIE physics)"))
                    .clicked()
                {
                    state.pie_wants_start = true;
                    state.pie_error = None;
                }
            }
        });
        if state.pie_active {
            ui.label("WASD drive, Space brake (PIE only, not saved)");
        }
        if let Some(error) = &state.pie_error {
            ui.label(egui::RichText::new(format!("PIE failed: {error}")).color(egui::Color32::RED));
        }
        if let Some(loaded) = document.loaded.as_ref() {
            if loaded.scene.animations.is_empty() {
                ui.label("No animation clips in this model");
            } else {
                draw_transport(ui, &loaded.scene, state);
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
        draw_viewport_image(
            ui,
            state,
            document,
            *viewport_texture,
            alt,
            shift,
            ctrl,
            pie_active,
            gizmo.as_ref(),
        );
    }

    /// Draw the Inspector tab: heading, the Undo/Redo journal row
    /// (`CommandJournal` depths + buttons), adapter summary, clear-color
    /// sliders + reset, frame counter, the save-scene section
    /// (target label + "Save scene (.dabiscene)" button via
    /// [`apply_save_action`], last-saved label, red save-error label;
    /// "No scene loaded" with no button when the slot is empty), and
    /// the selected node's editable translation section.
    // Section bodies live in helpers (terrain, scripts, selected
    // node); the tab fn itself stays a thin sequencer.
    #[allow(clippy::too_many_lines)]
    fn draw_inspector_tab(&mut self, ui: &mut egui::Ui) {
        ui.heading("Dabi Studio — Phase 3 shell");
        // Undo/redo row (top of the Inspector): the buttons call the
        // same `EditorState` journal applies as the keyboard
        // shortcuts, so generation/selection bookkeeping cannot
        // diverge between the two paths.
        ui.horizontal(|ui| {
            let can_undo = self.state.journal.can_undo();
            if ui
                .add_enabled(can_undo, egui::Button::new("Undo"))
                .clicked()
            {
                let _result = self.state.apply_undo(self.document);
            }
            let can_redo = self.state.journal.can_redo();
            if ui
                .add_enabled(can_redo, egui::Button::new("Redo"))
                .clicked()
            {
                let _result = self.state.apply_redo(self.document);
            }
            ui.label(format!(
                "history: undo {} · redo {}",
                self.state.journal.undo_depth(),
                self.state.journal.redo_depth()
            ));
        });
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
            let Self {
                state, document, ..
            } = self;
            match document.loaded.as_ref() {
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
            if let Some(status) = &state.prefab_status {
                ui.label(status.as_str());
            }
        }
        // Terrain authoring section (envelope spec on state; its
        // save half is the "Save scene" action above, its load half
        // is `apply_open_scene_envelope`).
        draw_terrain_authoring_section(ui, &mut *self.state);
        ui.separator();
        // Disjoint field split: the selected-node section edits the
        // loaded scene while journaling into `state` — the two
        // viewer fields are disjoint, so both borrows coexist (the
        // Copy index/`pie_active` are read out first).
        let Self {
            state, document, ..
        } = self;
        let selected = state.selected_node;
        let pie_active = state.pie_active;
        // Pre-slider fit-centre snapshot (like the Inspector's
        // `frame_start` translation): the mesh node's static
        // world-bounds centre before this frame's sliders run, so
        // a session starting this frame freezes the pre-edit
        // centre. Computed immutably before the mutable borrow.
        let fit_centre_before_edit = document
            .loaded
            .as_ref()
            .and_then(|loaded_scene| static_mesh_fit_centre(&loaded_scene.scene, loaded_scene));
        match selected {
            Some(index) => {
                draw_selected_node_inspector(
                    ui,
                    document,
                    &state.reflect_registry,
                    index,
                    pie_active,
                    &mut state.journal,
                    &mut state.translation_edit_session,
                    &mut state.color_edit_session,
                    &mut state.rotation_edit_session,
                    &mut state.scale_edit_session,
                    &mut state.override_edit_session,
                    &mut state.camera_target,
                    fit_centre_before_edit,
                    &mut state.load_error,
                );
            }
            None => {
                ui.label("Select a node in Hierarchy");
            }
        }
        if let Some(index) = selected {
            draw_script_attachments_section(ui, state, index);
        }
        draw_save_prefab_button(ui, state, document);
    }

    /// Draw the AI tab (Phase 7 ASK mode v1): the environment
    /// summary line, the single-line prompt field, the Ask/Cancel
    /// row, the status label, the approval card while a staged
    /// proposal awaits a decision, and the last 12 transcript
    /// lines.
    ///
    /// Ask only *records intent* — `running`/`status` flip here and
    /// [`AiPanelState::spawn_request`] is set; spawning the worker
    /// thread (which needs a scene clone + provider construction)
    /// is the windowed host's job after this UI pass (see
    /// `main.rs`). The environment is re-read once per draw via
    /// `std::env::var` (v1: a handful of getenv calls per frame is
    /// acceptable, and edits to the environment apply without a
    /// restart showing the new summary; the pure
    /// [`ai_env_config`] logic is unit-tested with an injected
    /// getter separately).
    fn draw_ai_tab(&mut self, ui: &mut egui::Ui) {
        ui.heading("AI assistant — ASK mode");
        let cfg = ai_env_config(|name| std::env::var(name).ok());
        ui.label(ai_env_summary(&cfg));
        ui.add(
            egui::TextEdit::singleline(&mut self.state.ai.prompt_draft)
                .hint_text("Ask about the loaded scene…"),
        );
        ui.horizontal(|ui| {
            let ask_enabled = can_ask(&self.state.ai);
            if ui
                .add_enabled(ask_enabled, egui::Button::new("Ask"))
                .clicked()
            {
                let prompt = self.state.ai.prompt_draft.trim().to_owned();
                self.state.ai.running = true;
                self.state.ai.status = Some("running…".to_owned());
                push_ai_output_line(&mut self.state.ai, format!("you: {prompt}"));
                self.state.ai.spawn_request = Some(AiSpawnRequest { prompt });
            }
            if self.state.ai.running && ui.button("Cancel").clicked() {
                if let Some(token) = &self.state.ai.cancel_token {
                    token.cancel();
                }
                self.state.ai.status = Some("cancelling…".to_owned());
            }
        });
        if let Some(status) = &self.state.ai.status {
            ui.label(status.as_str());
        }
        // Approval card: shown only while a staged proposal awaits
        // the user's decision (the worker thread is blocked on it).
        // A click records the decision and clears the card UI-side;
        // the windowed host forwards the decision to the worker
        // after this UI pass (see `main.rs`).
        if let Some(pending) = self.state.ai.pending_approval.clone() {
            let mut decision: Option<ApprovalDecision> = None;
            ui.group(|ui| {
                ui.label(format!("Approve {}? risk {:?}", pending.tool, pending.risk));
                ui.label(
                    egui::RichText::new(truncate_approval_preview(&pending.arguments_preview))
                        .monospace()
                        .size(11.0),
                );
                ui.horizontal(|ui| {
                    if ui.button("Approve").clicked() {
                        decision = Some(ApprovalDecision::Approve);
                    }
                    if ui.button("Reject").clicked() {
                        decision = Some(ApprovalDecision::Reject);
                    }
                });
            });
            if let Some(decision) = decision {
                self.state.ai.approval_decision = Some(decision);
                self.state.ai.pending_approval = None;
            }
        }
        // Last 12 transcript lines, oldest first, monospace (the
        // panel retains up to `AI_OUTPUT_LINE_CAP`).
        let start = self.state.ai.output_lines.len().saturating_sub(12);
        for line in &self.state.ai.output_lines[start..] {
            ui.label(egui::RichText::new(line.clone()).monospace().size(11.0));
        }
        ui.label(
            "Approvals: read-only tools auto-approved; staged tools ask here (scene.plan validates plans, applies nothing; approved transaction.apply runs on the live scene)",
        );
    }
    /// Draw the Assets tab: directory text + Refresh, the entry
    /// list (scene clicks replace, `.dabiprefab` clicks instantiate,
    /// `.luau` clicks select the script), and the Script section.
    fn draw_assets_tab(&mut self, ui: &mut egui::Ui) {
        // Disjoint field split: `state` (dir text, entries,
        // errors, generation, script selection/log) and
        // `loaded` (the slot a click replaces) are borrowed
        // side by side; the clicked path is copied out of
        // the entry list first, so the load +
        // `try_replace_model` below run after the entries
        // borrow has ended.
        let Self {
            state, document, ..
        } = self;
        ui.add(
            egui::TextEdit::singleline(&mut state.asset_dir_text)
                .hint_text("directory with .glb / .dabiscene / .dabiprefab / .luau files"),
        );
        if ui.button("Refresh").clicked() {
            refresh_assets(state);
        }
        ui.label(format!("Directory: {}", state.asset_dir_text));
        if let Some(error) = &state.load_error {
            ui.label(egui::RichText::new(error.clone()).color(egui::Color32::RED));
        }
        if state.asset_entries.is_empty() {
            ui.label("No .glb, .dabiscene, .dabiprefab or .luau assets in this directory");
        } else {
            // `.luau` clicks select the script (never load
            // it as a scene — `load_scene_file` rejects it);
            // `.dabiprefab` clicks instantiate into the loaded
            // scene (never replace it — `try_instantiate_prefab`);
            // scene clicks load. Selection is a selectable
            // label, runs only via the explicit Run button
            // below (documented: no accidental runs).
            let mut clicked_scene: Option<PathBuf> = None;
            let mut clicked_prefab: Option<PathBuf> = None;
            let mut clicked_script: Option<PathBuf> = None;
            for entry in &state.asset_entries {
                let label = format!("{} ({} bytes)", entry.file_name, entry.size_bytes);
                if is_script_asset(&entry.path) {
                    let selected = state.selected_script.as_deref() == Some(entry.path.as_path());
                    if ui.selectable_label(selected, label).clicked() {
                        clicked_script = Some(entry.path.clone());
                    }
                } else if is_prefab_asset(&entry.path) {
                    if ui.selectable_label(false, label).clicked() {
                        clicked_prefab = Some(entry.path.clone());
                    }
                } else if ui.selectable_label(false, label).clicked() {
                    clicked_scene = Some(entry.path.clone());
                }
            }
            if let Some(path) = clicked_script {
                state.selected_script = Some(path);
            }
            if let Some(path) = clicked_prefab {
                let result = dabi_scene::load_prefab(&path).map_err(|error| error.to_string());
                try_instantiate_prefab(state, document, result);
            }
            if let Some(path) = clicked_scene {
                // Worker-first open: `.glb` imports queue to a
                // `dabi_import_worker` process when one is available
                // and apply later via `poll_worker_import`; anything
                // else (`.dabiscene`, worker unavailable) loads
                // in-process exactly as before.
                let _route = open_model_path(state, document, &path);
            }
        }
        // Script section (bottom of the Assets tab): the
        // Run button only sets the request flag; the host
        // executes it after this UI pass (see
        // `handle_script_run_request`).
        ui.separator();
        ui.label("Script");
        match &state.selected_script {
            Some(path) => {
                ui.label(format!("Selected: {}", path.display()));
            }
            None => {
                ui.label("Selected: none");
            }
        }
        let can_run = state.selected_script.is_some();
        if ui.add_enabled(can_run, egui::Button::new("Run")).clicked() {
            state.script_run_request.clone_from(&state.selected_script);
        }
        if let Some(status) = &state.script_status {
            if status.starts_with("Err:") {
                ui.label(egui::RichText::new(status.clone()).color(egui::Color32::RED));
            } else {
                ui.label(status.as_str());
            }
        }
        ui.label("script runs in its own world (v1) — separate from the editor scene and PIE");
        // Last 8 log lines, oldest first, monospace.
        let start = state.script_log_lines.len().saturating_sub(8);
        for line in &state.script_log_lines[start..] {
            ui.label(egui::RichText::new(line.clone()).monospace().size(11.0));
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
            EditorTab::Ai => "AI".into(),
            EditorTab::Profiler => "Profiler".into(),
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
                let Self {
                    state, document, ..
                } = self;
                match document.loaded.as_ref() {
                    Some(loaded) => {
                        draw_hierarchy_tab(ui, &loaded.scene, &mut state.selected_node);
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
                self.draw_assets_tab(ui);
            }
            EditorTab::Ai => {
                self.draw_ai_tab(ui);
            }
            EditorTab::Profiler => {
                draw_profiler_tab(ui, &self.state.profiler);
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
/// with the six [`EditorTab`] tabs (see [`EditorViewer`] for tab
/// content). `document` is the host-owned scene document
/// (`document.loaded` is `None` when no model loaded or in contexts without one):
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
/// Also dispatches the undo/redo keyboard shortcuts
/// ([`handle_undo_shortcuts`], skipped while egui has a text-entry
/// widget focused) before rendering. Calls
/// `ctx.request_repaint()` (busy-repaint v1, see crate docs) and
/// clamps `state.clear_color` before returning — the clamp runs
/// whether or not the Inspector tab is the active one this frame, so
/// slider sanitization is never skipped for a hidden Inspector.
///
/// `gizmo` is the host's per-frame [`GizmoContext`] (primary
/// mesh-node world-axis handles overlaid on the viewport image);
/// `None` — headless smoke, no texture — draws no handles and
/// leaves drag behaviour exactly as before.
///
/// Must be called from a `Context::run_pass` callback (see crate docs
/// for the host contract).
pub fn draw_editor_ui(
    ctx: &egui::Context,
    state: &mut EditorState,
    document: &mut SceneDocument,
    adapter_summary: &str,
    viewport_texture: Option<egui::TextureId>,
    gizmo: Option<&GizmoContext>,
) {
    // Advance animation playback before rendering content so the
    // transport labels/slider show the new time this frame. The
    // windowed host's viewport texture refresh uses the state
    // snapshot at frame start (pre-UI advance), so the posed
    // texture follows one frame later (documented 1-frame lag).
    let dt = ctx.input(|input| input.predicted_dt);
    if let Some(loaded) = document.loaded.as_ref() {
        advance_playback(state, &loaded.scene, dt);
    }
    // Apply any finished worker import on this (main/UI) thread
    // before rendering: non-blocking channel poll; the import parse
    // itself happened in the worker process + its reader thread.
    let _import_finished = poll_worker_import(state, document);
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
    // Undo/redo shortcuts (`Ctrl`/`Cmd`+`Z`, `Ctrl`/`Cmd`+`Shift`+`Z`,
    // `Ctrl`/`Cmd`+`Y` — egui's cross-platform `command` modifier).
    // Skipped while egui reports a focused text-entry widget
    // (`egui_wants_keyboard_input`: the Assets directory field, a
    // slider's DragValue text), so those keep their own text undo;
    // the pure dispatch is [`handle_undo_shortcuts`]. Runs before
    // the dock renders so the Inspector history label reflects the
    // apply this frame (the host's viewport snapshot still lags one
    // frame, as with drag orbit).
    if !ctx.egui_wants_keyboard_input() {
        let keys = ctx.input(|input| UndoShortcutKeys {
            command: input.modifiers.command,
            shift: input.modifiers.shift,
            z_pressed: input.key_pressed(egui::Key::Z),
            y_pressed: input.key_pressed(egui::Key::Y),
        });
        let _acted = handle_undo_shortcuts(state, document, keys);
    }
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
                document: &mut *document,
                adapter_summary: adapter_summary.to_owned(),
                viewport_texture,
                gizmo: gizmo.copied(),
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
/// The smoke renders a freshly loaded scene with no edit session,
/// so it passes `camera_target = None` (auto-fit) explicitly —
/// the byte-identical pre-freeze path.
fn viewport_nonclear_count(
    loaded: &LoadedScene,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> Result<usize, String> {
    // Multi-mesh path (static pose, auto-fit): every mesh node in
    // one offscreen target. Single-mesh scenes are pixel-identical
    // to the old single `render_mesh` proof (union fit of one).
    let draws = viewport_mesh_worlds(
        &loaded.scene,
        loaded,
        None,
        None,
        0.0,
        DEFAULT_YAW,
        DEFAULT_PITCH,
        1.0,
    );
    // PBR wiring slice: a fully unskinned frame renders through the
    // PBR pipeline (the same whole-frame rule as the windowed
    // viewport — see `use_pbr`); any skinned mesh keeps the lambert
    // path byte-identical (Fox's count is unchanged). The count is
    // a non-clear pixel count either way; Box's count changes with
    // PBR shading (measured and pinned by the smoke tests'
    // substring checks, which assert `viewport_nonclear=` only).
    if use_pbr(&loaded.scene, &draws) {
        let renderer = dabi_render::PbrRenderer::new(device, queue);
        let mut cache = MaterialTextureCache::new();
        return with_pbr_mesh_draws(
            &loaded.scene,
            loaded,
            &draws,
            None,
            DEFAULT_YAW,
            DEFAULT_PITCH,
            &mut cache,
            device,
            queue,
            |pbr_draws| {
                renderer
                    .render_meshes_pbr_offscreen(pbr_draws, 256, 256)
                    .map(|image| image.non_clear_pixel_count([63, 97, 153, 255]))
                    .map_err(|error| format!("viewport render: {error}"))
            },
        );
    }
    let mesh_renderer = dabi_render::OffscreenRenderer::new_from_handles(device, queue);
    let render_draws = render_mesh_draws(&loaded.scene, &draws);
    mesh_renderer
        .render_meshes_offscreen(&render_draws, 256, 256)
        .map(|image| image.non_clear_pixel_count([63, 97, 153, 255]))
        .map_err(|error| format!("viewport render: {error}"))
}

/// Posed-skinned counterpart of [`viewport_nonclear_count`]: when
/// any posed draw is skinned (a mesh with skinning data whose node
/// stores a `skin`) and the scene has at least one clip, render the
/// whole posed batch at `t = clip_duration(clip0) * 0.5` via
/// `render_meshes_offscreen` and count non-clear pixels exactly as
/// [`viewport_nonclear_count`] does. Models without skinned
/// draws/clips report `0` (no render attempted) — the summary field
/// is always printed for format stability.
fn skin_nonclear_count(
    loaded: &LoadedScene,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> Result<usize, String> {
    let Some(clip) = loaded.scene.animations.first() else {
        return Ok(0);
    };
    let time = clip_duration(clip) * 0.5;
    // Posed multi-mesh draws at half clip 0 (auto-fit, same as
    // `viewport_nonclear_count`): any skinned draw makes the whole
    // posed batch the proof; scenes without skinned draws report 0.
    let draws = viewport_mesh_worlds(
        &loaded.scene,
        loaded,
        None,
        Some(clip),
        time,
        DEFAULT_YAW,
        DEFAULT_PITCH,
        1.0,
    );
    if !draws.iter().any(|draw| draw.skin.is_some()) {
        return Ok(0);
    }
    let mesh_renderer = dabi_render::OffscreenRenderer::new_from_handles(device, queue);
    let render_draws = render_mesh_draws(&loaded.scene, &draws);
    mesh_renderer
        .render_meshes_offscreen(&render_draws, 256, 256)
        .map(|image| image.non_clear_pixel_count([63, 97, 153, 255]))
        .map_err(|error| format!("skin render: {error}"))
}

/// Run one real egui frame headlessly on a real GPU device and return a
/// one-line summary of the form:
/// `frames=1 shapes=N paint_jobs=M textures_updated=K renderer_ok=true viewport_nonclear=N skin_nonclear=N anim_clips=N pie=0 project=<name|none> adapter=<summary>` (`pie=0`: the smoke never starts a PIE session — PIE is exercised by the `build_pie`/`step_pie` unit tests and the windowed host; `project=none` for this model-path entry point, the manifest `name` verbatim for [`run_headless_smoke_project`])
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
/// clip 0's duration (`skin_nonclear`, see `skin_nonclear_count`,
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
///
/// The summary's `project=` field is always printed (documented
/// format addition; existing consumers match substrings): `none`
/// here. For a project directory use
/// [`run_headless_smoke_project`], which resolves the manifest
/// and smokes its start scene with `project=<manifest name>`.
pub fn run_headless_smoke(model_path: &Path) -> Result<String, String> {
    let loaded = load_scene_file(model_path).map_err(|error| format!("load model: {error}"))?;
    run_headless_smoke_loaded(loaded, "none")
}

/// Project form of [`run_headless_smoke`]: resolve the project in
/// `project_dir` via `load_project_scene` (manifest discovery,
/// version and `start_scene` guard, then [`load_scene_file`]
/// dispatch on the start scene) and smoke that scene, with the
/// summary's `project=` field set to the manifest `name`
/// verbatim. All other summary fields are identical to
/// [`run_headless_smoke`]'s.
///
/// Errors are prefixed `load project <dir>: …` wrapping the
/// manifest/load error text (so the documented manifest errors
/// stay substrings), then the usual stage-prefixed GPU errors.
pub fn run_headless_smoke_project(project_dir: &Path) -> Result<String, String> {
    let (manifest, loaded) = load_project_scene(project_dir)
        .map_err(|error| format!("load project {}: {error}", project_dir.display()))?;
    run_headless_smoke_loaded(loaded, &manifest.name)
}

// Long on purpose: the whole load→frame→submit pipeline is walked
// once, inline, so the smoke proof reads top-to-bottom.
#[allow(clippy::too_many_lines)]
fn run_headless_smoke_loaded(loaded: LoadedScene, project_label: &str) -> Result<String, String> {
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
    // The scene document the viewer receives (see `draw_editor_ui`).
    let mut document = SceneDocument {
        loaded: Some(loaded),
    };

    let raw_input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(800.0, 600.0),
        )),
        time: Some(0.0),
        ..Default::default()
    };
    let output = ctx.run_pass(raw_input, |inner_ctx| {
        // Headless smoke: gizmo handles are a windowed-host
        // overlay only (nothing to drag without a window), so the
        // smoke passes `None` and its pixel counts are unchanged.
        // Profiler likewise records nothing here: there is no host
        // frame loop / `Instant` dt in this one-shot path (the
        // windowed host records in `draw_frame` before its UI
        // pass), so the smoke's Profiler tab stays in its empty
        // state and only the tab-bar title adds shapes.
        draw_editor_ui(
            inner_ctx,
            &mut state,
            &mut document,
            &adapter_summary,
            None,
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
        "frames={} shapes={} paint_jobs={} textures_updated={} renderer_ok=true viewport_nonclear={} skin_nonclear={} anim_clips={} pie=0 project={} adapter={}",
        state.frame_count,
        shape_count,
        paint_job_count,
        textures_updated,
        viewport_nonclear,
        skin_nonclear,
        anim_clips,
        project_label,
        adapter_summary
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use dabi_asset_types::{
        AnimOutputs, AnimSampler, Interpolation, MaterialData, TextureData, TextureSource,
    };

    /// Fresh state backed by a unique, nonexistent temp settings
    /// path (pid + counter; no directory is created — `load` of a
    /// missing file yields empty recents, and a later `save` would
    /// create parents). Tests must never read the developer's real
    /// config via the production constructors (both route through
    /// the env-derived default settings path).
    fn test_editor_state() -> EditorState {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        EditorState::new_with_settings_path(
            std::env::temp_dir()
                .join(format!("dabi-editor-tests-{}-{n}", std::process::id()))
                .join("settings.json"),
        )
    }

    #[test]
    fn new_state_uses_platform_clear_color() {
        let state = test_editor_state();
        // Same dark blue as dabi_platform's CLEAR_COLOR (0.05/0.12/0.32).
        assert!((state.clear_color[0] - 0.05).abs() < 1e-6);
        assert!((state.clear_color[1] - 0.12).abs() < 1e-6);
        assert!((state.clear_color[2] - 0.32).abs() < 1e-6);
        assert_eq!(state.frame_count, 0);
        assert!(state.show_adapter_info);
        assert_eq!(test_editor_state().clear_color, DEFAULT_CLEAR_COLOR);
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
        assert!(!state.pie_active);
        assert!(!state.pie_wants_start);
        assert!(!state.pie_wants_stop);
        assert_eq!(state.pie_error, None);
        // Fresh journal: bounded at the default, empty, no session.
        assert_eq!(state.journal.limit(), DEFAULT_JOURNAL_LIMIT);
        assert_eq!(state.journal.limit(), 50);
        assert_eq!(state.journal.undo_depth(), 0);
        assert_eq!(state.journal.redo_depth(), 0);
        assert!(!state.journal.can_undo());
        assert!(!state.journal.can_redo());
        assert_eq!(state.translation_edit_session, None);
        assert_eq!(state.viewport_drag, None);
        // Fresh profiler: empty 240-sample ring, nothing recorded.
        assert_eq!(state.profiler.stats.capacity(), PROFILER_SAMPLE_CAP);
        assert_eq!(state.profiler.stats.capacity(), 240);
        assert_eq!(state.profiler.stats.count(), 0);
        assert_eq!(state.profiler.last_dt_ms, 0.0);
        // Fresh state auto-fits: no frozen viewport centre.
        assert_eq!(state.camera_target, None);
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
                EditorTab::Assets,
                EditorTab::Ai,
                EditorTab::Profiler
            ]
        );
    }

    #[test]
    fn editor_state_default_has_initial_dock_state() {
        for state in [test_editor_state(), test_editor_state()] {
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
                    EditorTab::Assets,
                    EditorTab::Ai,
                    EditorTab::Profiler
                ]
            );
        }
    }

    #[test]
    fn frame_stats_push_evicts_oldest_newest_last() {
        let mut stats = FrameStats::new(3);
        assert_eq!(stats.capacity(), 3);
        assert_eq!(stats.headroom(), 3);
        stats.push(1.0);
        stats.push(2.0);
        stats.push(3.0);
        // Newest-last order, ring exactly full.
        assert_eq!(stats.samples(), &[1.0, 2.0, 3.0]);
        assert_eq!(stats.count(), 3);
        assert_eq!(stats.headroom(), 0);
        assert_eq!(stats.latest(), Some(3.0));
        // Overflow evicts the oldest, preserving order.
        stats.push(4.0);
        assert_eq!(stats.samples(), &[2.0, 3.0, 4.0]);
        assert_eq!(stats.latest(), Some(4.0));
        stats.push(5.0);
        assert_eq!(stats.samples(), &[3.0, 4.0, 5.0]);
    }

    #[test]
    fn frame_stats_capacity_zero_clamps_to_one() {
        // Documented clamp: capacity 0 -> 1 (the latest frame is
        // always retainable).
        let mut stats = FrameStats::new(0);
        assert_eq!(stats.capacity(), 1);
        assert_eq!(stats.headroom(), 1);
        stats.push(5.0);
        assert_eq!(stats.count(), 1);
        assert_eq!(stats.headroom(), 0);
        assert_eq!(stats.latest(), Some(5.0));
        stats.push(6.0);
        assert_eq!(stats.samples(), &[6.0]);
    }

    #[test]
    fn frame_stats_ignores_non_finite_and_negative() {
        let mut stats = FrameStats::new(10);
        stats.push(f32::NAN);
        stats.push(f32::INFINITY);
        stats.push(f32::NEG_INFINITY);
        stats.push(-1.0);
        // Every rejected push is a no-op; empty stats read as 0.
        assert_eq!(stats.count(), 0);
        assert_eq!(stats.latest(), None);
        assert_eq!(stats.average(), 0.0);
        assert_eq!(stats.p95(), 0.0);
        assert_eq!(stats.max(), 0.0);
        // A rejected push between valid ones changes nothing.
        stats.push(10.0);
        stats.push(f32::NAN);
        stats.push(-5.0);
        assert_eq!(stats.count(), 1);
        assert_eq!(stats.latest(), Some(10.0));
        // Zero is a valid sample (and -0.0 normalizes to 0.0).
        stats.push(-0.0);
        assert_eq!(stats.count(), 2);
        assert_eq!(stats.latest(), Some(0.0));
        assert_eq!(stats.average(), 5.0);
    }

    #[test]
    fn frame_stats_average_and_max_exact() {
        let mut stats = FrameStats::new(10);
        for ms in [10.0, 20.0, 30.0] {
            stats.push(ms);
        }
        assert_eq!(stats.average(), 20.0);
        assert_eq!(stats.max(), 30.0);
        // Eviction is reflected in both aggregates.
        let mut small = FrameStats::new(2);
        small.push(100.0);
        small.push(4.0);
        small.push(8.0);
        assert_eq!(small.samples(), &[4.0, 8.0]);
        assert_eq!(small.average(), 6.0);
        assert_eq!(small.max(), 8.0);
    }

    // Values 1..=100 are all exactly representable in f32.
    #[allow(clippy::cast_precision_loss)]
    #[test]
    fn frame_stats_p95_nearest_rank_cases() {
        // Nearest-rank (documented, no interpolation): sorted
        // index ceil(0.95 * n) - 1.
        // n = 1 -> rank 1 -> the only sample.
        let mut one = FrameStats::new(10);
        one.push(42.0);
        assert_eq!(one.p95(), 42.0);
        // n = 20 -> rank ceil(19.0) = 19 -> 19th smallest of 1..=20.
        // (An interpolating percentile would give 19.05; nearest-
        // rank pins exactly 19.0.)
        let mut twenty = FrameStats::new(100);
        for value in 1..=20 {
            twenty.push(value as f32);
        }
        assert_eq!(twenty.count(), 20);
        assert_eq!(twenty.p95(), 19.0);
        // n = 21 -> rank ceil(19.95) = 20 -> 20th smallest.
        let mut twenty_one = FrameStats::new(100);
        for value in 1..=21 {
            twenty_one.push(value as f32);
        }
        assert_eq!(twenty_one.p95(), 20.0);
        // n = 100 -> rank 95 -> 95th smallest of 1..=100.
        let mut hundred = FrameStats::new(200);
        for value in 1..=100 {
            hundred.push(value as f32);
        }
        assert_eq!(hundred.count(), 100);
        assert_eq!(hundred.p95(), 95.0);
        // Input order does not matter (p95 sorts a copy; the
        // retained newest-last order is untouched).
        let mut shuffled = FrameStats::new(100);
        for value in (1..=20).rev() {
            shuffled.push(value as f32);
        }
        assert_eq!(shuffled.p95(), 19.0);
        assert_eq!(shuffled.latest(), Some(1.0));
    }

    #[test]
    fn profiler_state_record_converts_and_ignores_non_positive() {
        let mut profiler = ProfilerState::new();
        assert_eq!(profiler.stats.capacity(), 240);
        assert_eq!(profiler.stats.count(), 0);
        assert_eq!(profiler.last_dt_ms, 0.0);
        // 0.016 s -> 16 ms (f32 rounding well under 0.001 ms).
        profiler.record(0.016);
        assert!(
            (profiler.last_dt_ms - 16.0).abs() < 0.001,
            "last_dt_ms {} must be ~16",
            profiler.last_dt_ms
        );
        assert_eq!(profiler.stats.count(), 1);
        assert_eq!(profiler.stats.latest(), Some(profiler.last_dt_ms));
        // Zero / negative / non-finite are documented no-ops.
        for rejected in [0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            profiler.record(rejected);
        }
        assert_eq!(profiler.stats.count(), 1);
        assert!(
            (profiler.last_dt_ms - 16.0).abs() < 0.001,
            "rejected records must not move last_dt_ms, got {}",
            profiler.last_dt_ms
        );
        profiler.record(0.033);
        assert_eq!(profiler.stats.count(), 2);
        assert!(
            (profiler.last_dt_ms - 33.0).abs() < 0.001,
            "last_dt_ms {} must be ~33",
            profiler.last_dt_ms
        );
    }

    #[test]
    fn frame_bar_color_threshold_boundaries() {
        let green = egui::Color32::from_rgb(80, 200, 120);
        let amber = egui::Color32::from_rgb(240, 180, 80);
        let red = egui::Color32::from_rgb(240, 90, 90);
        assert_eq!(frame_bar_color(0.0), green);
        assert_eq!(
            frame_bar_color(16.7),
            green,
            "16.7 is the green bound (inclusive)"
        );
        assert_eq!(frame_bar_color(16.8), amber);
        assert_eq!(
            frame_bar_color(33.4),
            amber,
            "33.4 is the amber bound (inclusive)"
        );
        assert_eq!(frame_bar_color(33.5), red);
        assert_eq!(frame_bar_color(100.0), red);
    }

    #[test]
    fn profiler_tab_draws_with_prefilled_samples_and_empty_state() {
        // Same draw pattern as the other tab tests: set the dock
        // to the single Profiler tab and run one headless pass
        // (draw_one_frame also asserts non-empty shapes).
        fn shape_count_with(state: &mut EditorState) -> usize {
            let ctx = egui::Context::default();
            let raw_input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(800.0, 600.0),
                )),
                time: Some(0.0),
                ..Default::default()
            };
            let mut document = SceneDocument::default();
            let output = ctx.run_pass(raw_input, |inner_ctx| {
                draw_editor_ui(
                    inner_ctx,
                    state,
                    &mut document,
                    "Test Adapter (fake) backend=test",
                    None,
                    None,
                );
            });
            let count = output.shapes.len();
            output.drop_without_applying_deltas();
            count
        }

        // Empty state: the "No frame samples yet" label path draws.
        let mut empty = test_editor_state();
        empty.dock_state = egui_dock::DockState::new(vec![EditorTab::Profiler]);
        let empty_shapes = shape_count_with(&mut empty);
        assert!(empty_shapes > 0, "empty profiler tab must draw shapes");
        assert_eq!(empty.profiler.stats.count(), 0);

        // Pre-filled through the same pure path the host uses:
        // labels + one bar per sample + the target line draw, so
        // the shape count strictly exceeds the empty tab's.
        let mut state = test_editor_state();
        state.dock_state = egui_dock::DockState::new(vec![EditorTab::Profiler]);
        state.profiler.record(0.008);
        state.profiler.stats.push(16.7);
        state.profiler.stats.push(40.0);
        let filled_shapes = shape_count_with(&mut state);
        assert!(
            filled_shapes > empty_shapes,
            "prefilled profiler ({filled_shapes} shapes) must draw more than empty ({empty_shapes})"
        );
        // Drawing records nothing itself: samples are the host's
        // to feed, exactly as pre-filled before the pass.
        assert_eq!(state.profiler.stats.count(), 3);
        assert_eq!(state.profiler.stats.latest(), Some(40.0));

        // And via the shared draw_one_frame helper (loaded=None).
        let mut loaded_slot = None;
        draw_one_frame(&mut state, &mut loaded_slot);
        assert_eq!(state.profiler.stats.count(), 3);
    }

    #[test]
    fn apply_orbit_drag_moves_and_clamps_pitch() {
        let mut state = test_editor_state();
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
        let mut state = test_editor_state();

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
            test_editor_state().input.active_context_name(),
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
            let mut state = test_editor_state();
            state.input.feed(InputEvent::KeyPressed(key));
            assert!(state.input.is_down(action), "{action} via {key:?}");
            assert!(
                state.input.just_pressed(action),
                "{action} edge via {key:?}"
            );
        }
        let mut state = test_editor_state();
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

        let mut state = test_editor_state();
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
    fn reset_view_clears_camera_target_but_orbit_keys_keep_it() {
        use dabi_input::{InputEvent, KeyCode};
        fn frame(state: &mut EditorState) {
            apply_keyboard_orbit(state);
            state.input.begin_frame();
        }
        let mut state = test_editor_state();
        state.camera_target = Some([9.0, 9.0, 9.0]);
        state.yaw = 1.2;
        state.pitch = -0.3;
        // A plain orbit key rotates around the frozen centre and
        // leaves the target alone.
        state.input.feed(InputEvent::KeyPressed(KeyCode::ArrowLeft));
        frame(&mut state);
        assert_eq!(state.camera_target, Some([9.0, 9.0, 9.0]));
        state
            .input
            .feed(InputEvent::KeyReleased(KeyCode::ArrowLeft));
        frame(&mut state);
        // `R` reset restores the default angles and clears the
        // frozen centre back to auto-fit.
        state.input.feed(InputEvent::KeyPressed(KeyCode::R));
        frame(&mut state);
        assert_eq!(state.camera_target, None);
        assert_eq!((state.yaw, state.pitch), (DEFAULT_YAW, DEFAULT_PITCH));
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
            prefab_source: None,
            prefab_overrides: Vec::new(),
            name: name.to_owned(),
            translation,
            rotation_xyzw,
            scale,
            mesh,
            skin: None,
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
            viewport_mvp(
                &loaded.scene,
                &loaded,
                None,
                DEFAULT_YAW,
                DEFAULT_PITCH,
                1.0
            ),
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
            viewport_mvp(
                &orphan.scene,
                &orphan,
                None,
                DEFAULT_YAW,
                DEFAULT_PITCH,
                1.0
            ),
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
        let mvp = viewport_mvp(
            &loaded.scene,
            &loaded,
            None,
            DEFAULT_YAW,
            DEFAULT_PITCH,
            1.0,
        );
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
        let mvp = viewport_mvp(
            &loaded.scene,
            &loaded,
            None,
            DEFAULT_YAW,
            DEFAULT_PITCH,
            1.0,
        );
        // Local centre [0,0,0] again (World maps it to (5,0,-1)).
        let ndc = project_ndc(mvp, [0.0, 0.0, 0.0]);
        assert!(
            ndc.x.abs() <= 1.05 && ndc.y.abs() <= 1.05,
            "rotated-parent centre must stay in frame, got NDC {ndc}"
        );
    }

    #[test]
    fn effective_fit_centre_and_orbit_mvp_bounds_centered() {
        // `None` picks the bounds midpoint; `Some` passes through.
        assert_eq!(
            effective_fit_centre([-1.0, 2.0, 0.0], [3.0, 6.0, 4.0], None),
            [1.0, 4.0, 2.0]
        );
        assert_eq!(
            effective_fit_centre([-1.0, 2.0, 0.0], [3.0, 6.0, 4.0], Some([9.0, 9.0, 9.0])),
            [9.0, 9.0, 9.0]
        );

        let (min, max) = ([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]);
        // Midpoint delegation is bit-identical to the old fit at
        // several orbits/aspects (fit scale from the extent only).
        for (yaw, pitch, aspect) in [
            (0.0, 0.0, 1.0),
            (DEFAULT_YAW, DEFAULT_PITCH, 1.0),
            (-1.2, -0.9, 640.0 / 480.0),
        ] {
            assert_eq!(
                orbit_mvp_bounds(min, max, yaw, pitch, aspect),
                orbit_mvp_bounds_centered(
                    min,
                    max,
                    effective_fit_centre(min, max, None),
                    yaw,
                    pitch,
                    aspect,
                ),
                "midpoint delegation at yaw {yaw} pitch {pitch} aspect {aspect}"
            );
        }

        // Sign derivation (yaw = pitch = 0, scale = 1.4 / 1): the
        // model is `S * T(-centre)`, so the original centre
        // C1=(0,0,0) seen through a fit centred on
        // C2=C1+(2,0,0) sits at view x = 1.4*(0-2) = -2.8 (left of
        // centre), i.e. NDC x = -2.8 * (1/tan(22.5°)) / 2.4 =
        // -2.816…; conversely C2 seen through the C1 fit is at
        // +2.816…, and each centre is at 0 under its own fit.
        let base = orbit_mvp_bounds(min, max, 0.0, 0.0, 1.0);
        let shifted = orbit_mvp_bounds_centered(min, max, [2.0, 0.0, 0.0], 0.0, 0.0, 1.0);
        let centre_at_base = project_ndc(base, [0.0, 0.0, 0.0]);
        let centre_at_shifted = project_ndc(shifted, [0.0, 0.0, 0.0]);
        let override_at_shifted = project_ndc(shifted, [2.0, 0.0, 0.0]);
        let override_at_base = project_ndc(base, [2.0, 0.0, 0.0]);
        eprintln!(
            "centred fit evidence: C1@C1 x={} C1@C2 x={} C2@C2 x={} C2@C1 x={}",
            centre_at_base.x, centre_at_shifted.x, override_at_shifted.x, override_at_base.x
        );
        assert!(centre_at_base.x.abs() < 1e-6, "C1@C1 {centre_at_base}");
        assert!(
            (-2.9..=-2.7).contains(&centre_at_shifted.x),
            "centre override +2x must move C1 left to NDC x ~-2.816, got {}",
            centre_at_shifted.x
        );
        assert!(
            centre_at_shifted.y.abs() < 1e-6,
            "C1@C2 {centre_at_shifted}"
        );
        assert!(
            override_at_shifted.x.abs() < 1e-6,
            "C2@C2 {override_at_shifted}"
        );
        assert!(
            (2.7..=2.9).contains(&override_at_base.x),
            "C2@C1 must be ~+2.816, got {}",
            override_at_base.x
        );
    }

    #[test]
    fn viewport_mvp_camera_target_override_offsets_translated_centre() {
        // Mesh node translated +0.4x; at yaw = pitch = 0 the frozen
        // pre-translation centre (the origin) must leave the mesh
        // centre right of screen centre by the derived amount
        // 0.4 * 1.4 * (1/tan(22.5°)) / 2.4 ≈ 0.563 NDC, while
        // auto-fit centres it exactly.
        let mesh = cube_mesh_with_bounds([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]);
        let loaded = loaded_with(
            vec![trs_node(
                "mesh-node",
                [0.4, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [1.0; 3],
                Some(0),
                Vec::new(),
            )],
            mesh,
        );
        let auto = viewport_mvp(&loaded.scene, &loaded, None, 0.0, 0.0, 1.0);
        let frozen = viewport_mvp(&loaded.scene, &loaded, Some([0.0, 0.0, 0.0]), 0.0, 0.0, 1.0);
        // Local centre [0,0,0] is the point World sends to (0.4,0,0).
        let auto_ndc = project_ndc(auto, [0.0, 0.0, 0.0]);
        let frozen_ndc = project_ndc(frozen, [0.0, 0.0, 0.0]);
        eprintln!(
            "viewport override evidence: auto_ndc_x={} frozen_ndc_x={}",
            auto_ndc.x, frozen_ndc.x
        );
        assert!(
            auto_ndc.x.abs() < 1e-6 && auto_ndc.y.abs() < 1e-6,
            "auto {auto_ndc}"
        );
        assert!(
            (0.5..=0.65).contains(&frozen_ndc.x),
            "frozen centre must offset the mesh centre to NDC x ~0.563, got {}",
            frozen_ndc.x
        );
        assert!(frozen_ndc.y.abs() < 1e-6, "frozen {frozen_ndc}");
        // The posed path with no clip is exactly the static path
        // for the same target.
        assert_eq!(
            viewport_mvp_posed(
                &loaded.scene,
                &loaded,
                Some([0.0, 0.0, 0.0]),
                None,
                0.0,
                0.0,
                0.0,
                1.0,
            ),
            frozen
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

        let mut state = test_editor_state();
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
        let mut doc = SceneDocument {
            loaded: Some(load_scene(&box_glb_path()).expect("real Box.glb must load")),
        };
        let mut state = test_editor_state();
        state.selected_node = Some(1);
        state.load_error = Some("previous failure".to_owned());
        state.save_error = Some("previous save failure".to_owned());
        state.last_saved_path = Some(PathBuf::from("/tmp/old.dabiscene"));
        assert_eq!(state.model_generation, 0);

        let fox = load_scene(&fox_glb_path()).expect("real Fox.glb must load");
        try_replace_model(&mut state, &mut doc, Ok(fox));

        let loaded = doc.loaded.as_ref().expect("doc must stay populated");
        assert_eq!(loaded.scene.nodes.len(), 26);
        assert_eq!(state.selected_node, None);
        assert_eq!(state.load_error, None);
        // Save bookkeeping described the old scene: cleared.
        assert_eq!(state.save_error, None);
        assert_eq!(state.last_saved_path, None);
        assert_eq!(state.model_generation, 1);
        // The successful swap is journaled for undo (one entry, no
        // redo) — undo/redo roundtrip is pinned by
        // `try_replace_records_replace_scene_and_undo_redo_restores`.
        assert_eq!(state.journal.undo_depth(), 1);
        assert_eq!(state.journal.redo_depth(), 0);
        assert!(state.journal.can_undo());
    }

    #[test]
    fn try_replace_model_err_keeps_previous_scene_and_sets_error() {
        let mut doc = SceneDocument {
            loaded: Some(load_scene(&box_glb_path()).expect("real Box.glb must load")),
        };
        let mut state = test_editor_state();
        state.selected_node = Some(1);

        try_replace_model(
            &mut state,
            &mut doc,
            Err("read X.glb: fake failure".to_owned()),
        );

        // Previous scene retained untouched; only the error is recorded.
        let loaded = doc
            .loaded
            .as_ref()
            .expect("doc must keep the previous scene");
        assert_eq!(loaded.scene.nodes.len(), 2);
        assert_eq!(loaded.viewport_mesh().name, "Mesh");
        assert_eq!(state.selected_node, Some(1));
        assert_eq!(state.model_generation, 0);
        assert_eq!(
            state.load_error.as_deref(),
            Some("read X.glb: fake failure")
        );
        // A failed load records nothing.
        assert_eq!(state.journal.undo_depth(), 0);
        assert!(!state.journal.can_undo() && !state.journal.can_redo());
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

        let mut state = test_editor_state();
        state.model_generation = 7;
        state.save_error = Some("stale failure".to_owned());
        // Pre-existing journal entry: saving must not clear it.
        let mut journal_doc = SceneDocument {
            loaded: Some(loaded.clone()),
        };
        record_translation(
            &mut state.journal,
            &mut journal_doc,
            1,
            [0.0; 3],
            [9.0, 9.0, 9.0],
        );

        let target = apply_save_action(&mut state, &loaded).expect("temp-dir save must succeed");
        assert_eq!(state.journal.undo_depth(), 1, "save keeps the journal");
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

        let mut state = test_editor_state();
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

    fn project_manifest(start_scene: &str) -> ProjectManifest {
        ProjectManifest {
            name: "testproj".to_owned(),
            format_version: 1,
            engine_version: "0.1.0".to_owned(),
            start_scene: start_scene.to_owned(),
        }
    }

    fn write_project_manifest(dir: &Path, file_name: &str, manifest: &ProjectManifest) -> PathBuf {
        let text = serde_json::to_string_pretty(manifest).expect("manifest serializes");
        let path = dir.join(file_name);
        std::fs::write(&path, format!("{text}\n")).expect("write manifest");
        path
    }

    fn write_project_main_scene(project_dir: &Path) -> PathBuf {
        let scenes_dir = project_dir.join("scenes");
        std::fs::create_dir_all(&scenes_dir).expect("create scenes dir");
        let mut node = node_helper("root", Vec::new());
        node.mesh = Some(0);
        let scene = CanonicalScene {
            name: "main".to_owned(),
            nodes: vec![node],
            meshes: vec![cube_mesh_with_bounds([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0])],
            ..CanonicalScene::default()
        };
        let path = scenes_dir.join("main.dabiscene");
        dabi_scene::save_scene(&path, &scene).expect("save main.dabiscene");
        path
    }

    #[test]
    fn project_manifest_roundtrips_and_resolve_loads_start_scene() {
        // Serialize roundtrip (the struct is Serialize + Deserialize).
        let manifest = project_manifest("scenes/main.dabiscene");
        let reparsed: ProjectManifest =
            serde_json::from_str(&serde_json::to_string(&manifest).expect("serialize manifest"))
                .expect("manifest JSON parses back");
        assert_eq!(reparsed, manifest);

        let dir = TempDir::new("project_resolve_dabiscene");
        write_project_manifest(&dir.path, "testproj.dabiproject", &manifest);
        let scene_path = write_project_main_scene(&dir.path);

        let (loaded_manifest, start_path) =
            load_project_manifest(&dir.path).expect("manifest must load");
        assert_eq!(loaded_manifest, manifest);
        assert_eq!(start_path, scene_path);

        let loaded = resolve_start_scene(&dir.path).expect("start scene must load");
        assert_eq!(loaded.scene.name, "main");
        assert_eq!(loaded.source_path, scene_path);
        assert_eq!(loaded.mesh_index, 0);
        assert_eq!(loaded.scene.meshes.len(), 1);

        // Asset-seeding basis (binary seeds the start scene's
        // parent dir): the seeded `scenes/` listing contains the
        // saved start scene.
        let entries = list_asset_files(&dir.path.join("scenes"));
        let names: Vec<&str> = entries.iter().map(|e| e.file_name.as_str()).collect();
        assert_eq!(names, vec!["main.dabiscene"]);
    }

    #[test]
    fn resolve_start_scene_loads_glb_start_scene() {
        // E9 dispatch covers both start-scene kinds: a `.glb`
        // start scene loads through the same resolve path.
        let dir = TempDir::new("project_resolve_glb");
        std::fs::create_dir_all(dir.path.join("scenes")).expect("create scenes dir");
        let glb_path = dir.path.join("scenes").join("Box.glb");
        std::fs::copy(box_glb_path(), &glb_path).expect("copy Box.glb into project");
        write_project_manifest(
            &dir.path,
            "testproj.dabiproject",
            &project_manifest("scenes/Box.glb"),
        );

        let loaded = resolve_start_scene(&dir.path).expect(".glb start scene must load");
        assert_eq!(loaded.source_path, glb_path);
        assert_eq!(loaded.scene.nodes.len(), 2);
    }

    #[test]
    fn load_project_manifest_rejects_escaping_start_scene() {
        let dir = TempDir::new("project_traversal");
        // Any `..` component is rejected, even mid-path.
        for start_scene in ["../evil.dabiscene", "scenes/../../evil.dabiscene"] {
            write_project_manifest(
                &dir.path,
                "testproj.dabiproject",
                &project_manifest(start_scene),
            );
            let error =
                load_project_manifest(&dir.path).expect_err("escaping start_scene must be Err");
            assert!(
                error.contains("invalid start_scene") && error.contains("escapes"),
                "error must name the traversal guard: {error}"
            );
            assert!(
                error.contains(start_scene),
                "error must show the start_scene {start_scene:?}: {error}"
            );
        }
        // Absolute start_scene is rejected as well.
        let absolute = dir.path.join("evil.dabiscene");
        write_project_manifest(
            &dir.path,
            "testproj.dabiproject",
            &project_manifest(&absolute.to_string_lossy()),
        );
        let error = load_project_manifest(&dir.path).expect_err("absolute start_scene must be Err");
        assert!(
            error.contains("invalid start_scene") && error.contains("absolute"),
            "error must name the absolute-path rejection: {error}"
        );
    }

    #[test]
    fn load_project_manifest_errors_on_zero_and_multiple_manifests() {
        let dir = TempDir::new("project_count");
        let error = load_project_manifest(&dir.path).expect_err("zero manifests must be Err");
        assert_eq!(
            error,
            format!("no .dabiproject manifest in {}", dir.path.display())
        );

        // Written reverse-alphabetical on purpose: the error
        // lists bare names sorted ascending.
        write_project_manifest(
            &dir.path,
            "b.dabiproject",
            &project_manifest("scenes/main.dabiscene"),
        );
        write_project_manifest(
            &dir.path,
            "a.dabiproject",
            &project_manifest("scenes/main.dabiscene"),
        );
        let error = load_project_manifest(&dir.path).expect_err("two manifests must be Err");
        assert_eq!(
            error,
            format!(
                "multiple .dabiproject manifests in {}: a.dabiproject, b.dabiproject",
                dir.path.display()
            )
        );
    }

    #[test]
    fn load_project_manifest_rejects_bad_version_and_malformed_json() {
        let dir = TempDir::new("project_bad");
        let mut future = project_manifest("scenes/main.dabiscene");
        future.format_version = 99;
        write_project_manifest(&dir.path, "testproj.dabiproject", &future);
        let error = load_project_manifest(&dir.path).expect_err("format_version 99 must be Err");
        assert_eq!(error, "unsupported project format_version 99 (expected 1)");

        std::fs::write(dir.path.join("testproj.dabiproject"), "{ not json")
            .expect("write malformed manifest");
        let error = load_project_manifest(&dir.path).expect_err("malformed JSON must be Err");
        assert!(
            error.contains("parse ") && error.contains("testproj.dabiproject"),
            "parse error must carry path context: {error}"
        );
    }

    #[test]
    fn load_project_manifest_missing_start_file_surfaces_on_resolve() {
        // Manifest resolution itself succeeds (it does not stat
        // the start scene); the load step surfaces the missing
        // file error from `load_scene_file`.
        let dir = TempDir::new("project_missing_start");
        write_project_manifest(
            &dir.path,
            "testproj.dabiproject",
            &project_manifest("scenes/main.dabiscene"),
        );
        let (_manifest, start_path) = load_project_manifest(&dir.path).expect("manifest must load");
        assert_eq!(start_path, dir.path.join("scenes").join("main.dabiscene"));

        let error = resolve_start_scene(&dir.path).expect_err("missing start file must be Err");
        assert!(
            error.contains("main.dabiscene"),
            "load error must name the missing start scene: {error}"
        );
    }

    #[test]
    fn load_project_manifest_matches_extension_case_insensitively() {
        let dir = TempDir::new("project_uppercase_ext");
        write_project_manifest(
            &dir.path,
            "proj.DABIPROJECT",
            &project_manifest("scenes/main.dabiscene"),
        );
        write_project_main_scene(&dir.path);

        let (manifest, _start_path) =
            load_project_manifest(&dir.path).expect("uppercase .DABIPROJECT must be found");
        assert_eq!(manifest.name, "testproj");
        let loaded = resolve_start_scene(&dir.path).expect("start scene must load");
        assert_eq!(loaded.scene.name, "main");
    }

    #[test]
    fn load_project_manifest_rejects_oversized_manifest() {
        let dir = TempDir::new("project_oversized");
        let size = usize::try_from(MAX_PROJECT_MANIFEST_BYTES).expect("cap fits in usize") + 1;
        std::fs::write(dir.path.join("testproj.dabiproject"), vec![b' '; size])
            .expect("write oversized manifest");

        let error = load_project_manifest(&dir.path).expect_err("oversized manifest must be Err");
        assert!(
            error.contains(&format!("exceeds {MAX_PROJECT_MANIFEST_BYTES}-byte limit")),
            "error must name the size cap: {error}"
        );
    }

    #[test]
    fn project_smoke_reports_project_name_or_no_adapter() {
        // Project smoke (manual-run path): temp project whose
        // start scene is the real Box.glb; same GPU-skip
        // semantics as the model smoke tests (only a missing
        // adapter/device may skip; load failures panic).
        let dir = TempDir::new("project_smoke");
        std::fs::create_dir_all(dir.path.join("scenes")).expect("create scenes dir");
        std::fs::copy(box_glb_path(), dir.path.join("scenes").join("Box.glb"))
            .expect("copy Box.glb into project");
        write_project_manifest(
            &dir.path,
            "testproj.dabiproject",
            &project_manifest("scenes/Box.glb"),
        );

        match run_headless_smoke_project(&dir.path) {
            Ok(summary) => {
                assert!(summary.contains("renderer_ok=true"), "summary: {summary}");
                assert!(
                    summary.contains("project=testproj "),
                    "summary must carry the manifest name: {summary}"
                );
                assert!(
                    summary.contains("viewport_nonclear=52549 "),
                    "project Box smoke must match the GLB Box count: {summary}"
                );
            }
            Err(error) => {
                let lower = error.to_lowercase();
                if lower.contains("adapter")
                    || lower.contains("noadapter")
                    || lower.contains("device")
                {
                    eprintln!("skipping project smoke GPU assertions: {error}");
                } else {
                    panic!(
                        "unexpected project smoke failure (expected only no-adapter on GPU-less hosts): {error}"
                    );
                }
            }
        }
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

        let mut state = test_editor_state();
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

        let mut state = test_editor_state();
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
                    summary.contains("project=none "),
                    "model-path smoke must report project=none: {summary}"
                );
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
        let mut state = test_editor_state();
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
        let mut state = test_editor_state();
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

        let mut state = test_editor_state();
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
    /// The `Option` slot these tests hold is moved into a
    /// [`SceneDocument`] for the frame and back out afterwards, so
    /// draw-level tests keep their slot-shaped locals.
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
        let mut document = SceneDocument {
            loaded: loaded.take(),
        };
        let output = ctx.run_pass(raw_input, |inner_ctx| {
            draw_editor_ui(
                inner_ctx,
                state,
                &mut document,
                "Test Adapter (fake) backend=test",
                None,
                None,
            );
        });
        *loaded = document.loaded;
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
        let mut state = test_editor_state();
        state.dock_state = egui_dock::DockState::new(vec![EditorTab::Hierarchy]);
        draw_one_frame(&mut state, &mut loaded_slot);
        // No click input in this pass: selection untouched.
        assert_eq!(state.selected_node, None);
    }

    #[test]
    fn hierarchy_tab_without_scene_and_inspector_selection_draw() {
        // Hierarchy with no scene: "No scene loaded" label path.
        let mut state = test_editor_state();
        state.dock_state = egui_dock::DockState::new(vec![EditorTab::Hierarchy]);
        draw_one_frame(&mut state, &mut None);

        // Inspector with a real Box scene + selection: node section
        // (name/mesh/rotation/scale labels + translation sliders
        // bound to the scene node) draws; with no drag input the
        // translation binding leaves the values untouched this frame.
        let mut loaded_slot = Some(load_scene(&box_glb_path()).expect("real Box.glb must load"));
        loaded_slot.as_mut().expect("just loaded").scene.nodes[1].translation = [0.25, -0.5, 2.0];
        let mut state = test_editor_state();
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
        let mut state = test_editor_state();
        state.dock_state = egui_dock::DockState::new(vec![EditorTab::Inspector]);
        state.selected_node = Some(99);
        draw_one_frame(&mut state, &mut loaded_slot);
        assert_eq!(state.selected_node, Some(99));

        // Inspector with selection but no scene: same fallback label.
        let mut state = test_editor_state();
        state.dock_state = egui_dock::DockState::new(vec![EditorTab::Inspector]);
        state.selected_node = Some(0);
        draw_one_frame(&mut state, &mut None);

        // Real Fox hierarchy (26 nodes incl. the joint chain) draws
        // as the active Hierarchy tab.
        let mut fox_slot = Some(load_scene(&fox_glb_path()).expect("real Fox.glb must load"));
        let mut state = test_editor_state();
        state.dock_state = egui_dock::DockState::new(vec![EditorTab::Hierarchy]);
        draw_one_frame(&mut state, &mut fox_slot);
        assert_eq!(state.selected_node, None);
    }

    #[test]
    fn clamp_clear_color_clamps_and_nan_to_zero() {
        let mut state = test_editor_state();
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
        let mut state = test_editor_state();
        state.clear_color = [0.9, 0.1, 0.0];
        state.reset_clear_color();
        assert_eq!(state.clear_color, DEFAULT_CLEAR_COLOR);
    }

    #[test]
    fn wgpu_clear_color_is_opaque_and_clamped() {
        let mut state = test_editor_state();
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
        let mut state = test_editor_state();
        state.clear_color = [2.0, -1.0, f32::NAN];
        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(800.0, 600.0),
            )),
            time: Some(0.0),
            ..Default::default()
        };
        let mut document = SceneDocument::default();
        let output = ctx.run_pass(raw_input, |inner_ctx| {
            draw_editor_ui(
                inner_ctx,
                &mut state,
                &mut document,
                "Test Adapter (fake) backend=test",
                None,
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
        let mut state = test_editor_state();
        state.load_error = Some("fake load error for test".to_owned());
        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(800.0, 600.0),
            )),
            time: Some(0.0),
            ..Default::default()
        };
        let mut document = SceneDocument::default();
        let output = ctx.run_pass(raw_input, |inner_ctx| {
            draw_editor_ui(
                inner_ctx,
                &mut state,
                &mut document,
                "Test Adapter (fake) backend=test",
                Some(egui::TextureId::User(999_001)),
                None,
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
                    None,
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

        let mut document = SceneDocument {
            loaded: Some(loaded),
        };
        let ctx = egui::Context::default();
        let mut state = test_editor_state();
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
                &mut document,
                "Test Adapter (fake) backend=test",
                Some(texture_id),
                None,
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
        let static_mvp = viewport_mvp(
            &loaded.scene,
            &loaded,
            None,
            DEFAULT_YAW,
            DEFAULT_PITCH,
            1.0,
        );
        assert_eq!(
            viewport_mvp_posed(
                &loaded.scene,
                &loaded,
                None,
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
            None,
            Some(&loaded.scene.animations[0]),
            1.875,
            DEFAULT_YAW,
            DEFAULT_PITCH,
            1.0,
        );
        assert_ne!(posed, static_mvp);
    }

    /// Two unit-cube meshes on nodes offset ±3 in x (multi-mesh tests).
    fn two_offset_loaded() -> LoadedScene {
        let mut mesh_a = cube_mesh_with_bounds([-0.5; 3], [0.5; 3]);
        mesh_a.name = "a".to_owned();
        let mut mesh_b = cube_mesh_with_bounds([-0.5; 3], [0.5; 3]);
        mesh_b.name = "b".to_owned();
        LoadedScene {
            scene: CanonicalScene {
                nodes: vec![
                    trs_node(
                        "na",
                        [-3.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                        [1.0; 3],
                        Some(0),
                        vec![],
                    ),
                    trs_node(
                        "nb",
                        [3.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                        [1.0; 3],
                        Some(1),
                        vec![],
                    ),
                ],
                meshes: vec![mesh_a, mesh_b],
                ..CanonicalScene::default()
            },
            mesh_index: 0,
            base_color: [1.0, 1.0, 1.0, 1.0],
            source_path: PathBuf::from("two-offset.dabiscene"),
        }
    }

    #[test]
    fn viewport_mesh_worlds_union_fit_frames_both_meshes() {
        let loaded = two_offset_loaded();
        let draws = viewport_mesh_worlds(&loaded.scene, &loaded, None, None, 0.0, 0.0, 0.0, 1.0);
        assert_eq!(draws.len(), 2);
        assert_eq!(draws[0].mesh_index, 0);
        assert_eq!(draws[1].mesh_index, 1);
        assert_eq!(draws[0].node_index, Some(0));
        assert_eq!(draws[1].node_index, Some(1));
        for draw in &draws {
            // Project the mesh-LOCAL centre (mvp already includes
            // this node's world, which places it at x = ±3).
            let clip = draw.mvp * dabi_math::Vec4::new(0.0, 0.0, 0.0, 1.0);
            assert!(clip.w > 0.0, "centre must be in front: {clip:?}");
            let ndc = clip.truncate() / clip.w;
            assert!(
                (-1.0..=1.0).contains(&ndc.x) && (-1.0..=1.0).contains(&ndc.y),
                "both mesh centres must be framed by the union fit, got {ndc}",
            );
        }
    }

    #[test]
    fn viewport_mesh_worlds_single_mesh_matches_old_formula_for_box() {
        let loaded = load_scene(&box_glb_path()).expect("real Box.glb must load");
        let draws = viewport_mesh_worlds(
            &loaded.scene,
            &loaded,
            None,
            None,
            0.0,
            DEFAULT_YAW,
            DEFAULT_PITCH,
            1.0,
        );
        assert_eq!(draws.len(), 1);
        // Pre-multi-mesh viewport_mvp formula, written out by hand:
        let world = node_world_matrix(
            &loaded.scene,
            find_mesh_node(&loaded.scene, loaded.mesh_index).expect("Box mesh node"),
        );
        let (world_min, world_max) = world_bounds(loaded.viewport_mesh(), world);
        let centre = effective_fit_centre(world_min, world_max, None);
        let expected = orbit_mvp_bounds_centered(
            world_min,
            world_max,
            centre,
            DEFAULT_YAW,
            DEFAULT_PITCH,
            1.0,
        ) * world;
        assert_eq!(draws[0].mvp, expected);
        assert_eq!(
            viewport_mvp(
                &loaded.scene,
                &loaded,
                None,
                DEFAULT_YAW,
                DEFAULT_PITCH,
                1.0
            ),
            expected
        );
    }

    #[test]
    fn viewport_mesh_worlds_resolves_skin_per_mesh_node() {
        // Real Fox: one mesh, node stores skin 0, draw is skinned.
        let fox = load_scene(&fox_glb_path()).expect("real Fox.glb must load");
        let fox_node = find_mesh_node(&fox.scene, fox.mesh_index).expect("Fox mesh node");
        assert_eq!(fox.scene.nodes[fox_node].skin, Some(0));
        let fox_draws = viewport_mesh_worlds(
            &fox.scene,
            &fox,
            None,
            None,
            0.0,
            DEFAULT_YAW,
            DEFAULT_PITCH,
            1.0,
        );
        assert_eq!(fox_draws.len(), 1);
        let fox_skin = fox_draws[0]
            .skin
            .as_ref()
            .expect("Fox draw must be skinned");
        assert_eq!(fox_skin.len(), fox.scene.skins[0].joints.len());

        // Synthetic two-skin scene: each draw uses ITS node's skin.
        let identity16 = [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        let skinned_mesh = |name: &str| {
            let mut mesh = cube_mesh_with_bounds([-0.5; 3], [0.5; 3]);
            mesh.name = name.to_owned();
            mesh.joint_indices = vec![[0, 0, 0, 0]; mesh.positions.len()];
            mesh.joint_weights = vec![[1.0, 0.0, 0.0, 0.0]; mesh.positions.len()];
            mesh
        };
        let mut node_a = trs_node(
            "na",
            [0.0; 3],
            [0.0, 0.0, 0.0, 1.0],
            [1.0; 3],
            Some(0),
            vec![],
        );
        node_a.skin = Some(1);
        let mut node_b = trs_node(
            "nb",
            [2.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [1.0; 3],
            Some(1),
            vec![],
        );
        node_b.skin = Some(0);
        let loaded = LoadedScene {
            scene: CanonicalScene {
                nodes: vec![node_a, node_b],
                meshes: vec![skinned_mesh("a"), skinned_mesh("b")],
                skins: vec![
                    SkinData {
                        joints: vec![0],
                        inverse_bind_matrices: vec![identity16],
                        ..SkinData::default()
                    },
                    SkinData {
                        joints: vec![0, 1],
                        inverse_bind_matrices: vec![identity16, identity16],
                        ..SkinData::default()
                    },
                ],
                ..CanonicalScene::default()
            },
            mesh_index: 0,
            base_color: [1.0, 1.0, 1.0, 1.0],
            source_path: PathBuf::from("two-skins.dabiscene"),
        };
        let draws = viewport_mesh_worlds(&loaded.scene, &loaded, None, None, 0.0, 0.0, 0.0, 1.0);
        assert_eq!(draws.len(), 2);
        assert_eq!(draws[0].skin.as_ref().expect("draw a skinned").len(), 2);
        assert_eq!(draws[1].skin.as_ref().expect("draw b skinned").len(), 1);
    }

    #[test]
    fn draws_signature_changes_on_second_mesh_node_edit() {
        let loaded = two_offset_loaded();
        let make = |loaded: &LoadedScene| {
            draws_signature(&viewport_mesh_worlds(
                &loaded.scene,
                loaded,
                None,
                None,
                0.0,
                0.0,
                0.0,
                1.0,
            ))
        };
        let before = make(&loaded);
        assert_eq!(make(&loaded), before, "unchanged scene must keep signature");
        let mut edited = loaded.clone();
        edited.scene.nodes[1].translation = [3.5, 0.0, 0.0];
        assert_ne!(
            make(&edited),
            before,
            "translating the SECOND mesh node must change the signature"
        );
    }

    #[test]
    fn headless_box_animated_multi_mesh_covers_both_boxes() {
        let loaded = load_scene(&box_animated_glb_path()).expect("real BoxAnimated.glb must load");
        let gpu = match pollster::block_on(dabi_platform::request_headless_device()) {
            Ok(gpu) => gpu,
            Err(error) => {
                eprintln!("skipping BoxAnimated multi-mesh GPU test (no GPU): {error}");
                return;
            }
        };
        let renderer = dabi_render::OffscreenRenderer::new_from_handles(gpu.device(), gpu.queue());
        let draws = viewport_mesh_worlds(
            &loaded.scene,
            &loaded,
            None,
            None,
            0.0,
            DEFAULT_YAW,
            DEFAULT_PITCH,
            1.0,
        );
        assert_eq!(draws.len(), 2, "BoxAnimated must draw inner + outer");
        let names: Vec<&str> = draws
            .iter()
            .map(|draw| loaded.scene.meshes[draw.mesh_index].name.as_str())
            .collect();
        assert_eq!(names, ["inner_box", "outer_box"]);

        let clear_image = renderer
            .render_mesh(&MeshData::default(), Mat4::IDENTITY, [1.0; 4], 256, 256)
            .expect("empty render gives the clear pixel");
        let clear = clear_image.pixel(0, 0).expect("corner pixel");

        let render_draws = render_mesh_draws(&loaded.scene, &draws);
        let multi = renderer
            .render_meshes_offscreen(&render_draws, 256, 256)
            .expect("multi-mesh render")
            .non_clear_pixel_count(clear);

        // Old single-mesh path (pre-multi formula, first mesh only):
        let world = node_world_matrix(
            &loaded.scene,
            find_mesh_node(&loaded.scene, loaded.mesh_index).expect("inner mesh node"),
        );
        let (world_min, world_max) = world_bounds(loaded.viewport_mesh(), world);
        let old_mvp = orbit_mvp_bounds_centered(
            world_min,
            world_max,
            effective_fit_centre(world_min, world_max, None),
            DEFAULT_YAW,
            DEFAULT_PITCH,
            1.0,
        ) * world;
        let single = renderer
            .render_mesh(
                loaded.viewport_mesh(),
                old_mvp,
                live_base_color(&loaded),
                256,
                256,
            )
            .expect("single-mesh render")
            .non_clear_pixel_count(clear);
        eprintln!("BoxAnimated coverage: multi={multi}, single(inner-only)={single}");
        assert!(single > 0, "inner-only render must cover pixels");
        assert!(
            multi > single,
            "both boxes must cover more than inner-only ({multi} vs {single})"
        );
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
        let mut state = test_editor_state();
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
        let fresh = test_editor_state();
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
        let mut state = test_editor_state();
        state.dock_state = egui_dock::DockState::new(vec![EditorTab::Viewport]);
        state.playback.playing = true;
        draw_one_frame(&mut state, &mut loaded_slot);
        assert!(
            (state.playback.time - (1.0 / 60.0)).abs() < 1e-5,
            "playing time must advance by predicted_dt, got {}",
            state.playback.time
        );

        // Paused: time untouched by the draw.
        let mut state = test_editor_state();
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
                        None,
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

    /// GPU proof that a frozen fit centre makes a pure mesh-node
    /// translation *visible*: real Box, mesh-node translation
    /// +0.6x in the scene data, rendered at yaw = pitch = 0
    /// (screen-right is world +X there). Auto-fit (`None`)
    /// re-centres the cube (centre pixel is mesh colour); with
    /// the pre-translation centre frozen, the centre pixel is
    /// the clear colour and the cube shows at the +x offset
    /// pixel instead.
    ///
    /// Variant choice measured on the reference host (256²):
    /// +0.4x leaves the centre pixel covered at *every* orbit
    /// (frozen centre pixel `[124, 0, 0, 255]`, the front-face
    /// shade — the 0.4 shift is smaller than the cube's
    /// ~0.5-extent screen half-width), and at the default orbit
    /// even +0.6x still covers it (rotated silhouette). At
    /// yaw = pitch = 0 with +0.6x: auto centre =
    /// `[124, 0, 0, 255]` (nonclear 64516), frozen centre =
    /// clear `[63, 97, 153, 255]`, frozen pixel (180, 128) =
    /// `[124, 0, 0, 255]` (nonclear 28296, cube clipped at the
    /// right edge). Asserts pin those measured values as ranges
    /// (exact for the clear colour, which is adapter-stable).
    #[test]
    fn headless_frozen_camera_target_translation_moves_mesh_off_centre() {
        let base = load_scene(&box_glb_path()).expect("real Box.glb must load");
        let frozen = static_mesh_fit_centre(&base.scene, &base).expect("Box fit centre");
        assert_eq!(frozen, [0.0, 0.0, 0.0]);
        let mesh_node = find_mesh_node(&base.scene, base.mesh_index).expect("Box mesh node");
        let mut loaded = base.clone();
        loaded.scene.nodes[mesh_node].translation[0] += 0.6;

        let gpu = match pollster::block_on(dabi_platform::request_headless_device()) {
            Ok(gpu) => gpu,
            Err(error) => {
                eprintln!("skipping frozen-target GPU test (no GPU): {error}");
                return;
            }
        };
        let device = gpu.device();
        let queue = gpu.queue();
        let renderer = dabi_render::OffscreenRenderer::new_from_handles(device, queue);
        let clear = [63_u8, 97, 153, 255];
        let render = |target: Option<[f32; 3]>| {
            renderer
                .render_mesh(
                    loaded.viewport_mesh(),
                    viewport_mvp(&loaded.scene, &loaded, target, 0.0, 0.0, 1.0),
                    loaded.base_color,
                    256,
                    256,
                )
                .expect("frozen-target render must succeed")
        };
        let auto = render(None);
        let frozen_image = render(Some(frozen));
        let auto_centre = auto.pixel(128, 128).expect("centre in bounds");
        let frozen_centre = frozen_image.pixel(128, 128).expect("centre in bounds");
        let frozen_offset = frozen_image.pixel(180, 128).expect("offset in bounds");
        let auto_nonclear = auto.non_clear_pixel_count(clear);
        let frozen_nonclear = frozen_image.non_clear_pixel_count(clear);
        eprintln!(
            "frozen-target GPU evidence: auto_centre={auto_centre:?} auto_nonclear={auto_nonclear} frozen_centre={frozen_centre:?} frozen_offset(180,128)={frozen_offset:?} frozen_nonclear={frozen_nonclear}"
        );

        // Auto-fit re-centres: the centre pixel is the cube's
        // front-face shade (measured [124, 0, 0, 255]).
        assert_ne!(auto_centre, clear, "auto-fit must centre the cube");
        assert!(
            (100..=160).contains(&auto_centre[0]) && auto_centre[1] <= 40 && auto_centre[2] <= 40,
            "auto centre must be the red front face, got {auto_centre:?}"
        );
        // Frozen pre-translation centre: the centre is vacated
        // (exact clear bytes) and the cube appears at +x.
        assert_eq!(
            frozen_centre, clear,
            "frozen centre must be vacated to clear"
        );
        assert_ne!(frozen_offset, clear, "offset pixel must be cube, not clear");
        assert!(
            (100..=160).contains(&frozen_offset[0])
                && frozen_offset[1] <= 40
                && frozen_offset[2] <= 40
                && frozen_offset[3] == 255,
            "offset pixel must be the red front face (measured [124, 0, 0, 255]), got {frozen_offset:?}"
        );
        // Same face, moved: auto centre and frozen offset are the
        // same measured shade on the reference host.
        assert_eq!(auto_centre, frozen_offset);
        assert!(
            auto_nonclear > frozen_nonclear && frozen_nonclear > 0,
            "frozen cube is clipped at the right edge: auto {auto_nonclear} vs frozen {frozen_nonclear}"
        );
    }

    fn fox_skin(scene: &CanonicalScene) -> &SkinData {
        assert_eq!(scene.skins.len(), 1, "Fox has exactly one skin");
        &scene.skins[0]
    }

    /// Overwrite a PIE world's mesh transform with `world`
    /// (decomposed back to a `Transform3`).
    fn set_pie_world_for_test(pie: &mut PieWorld, world: Mat4) {
        let (scale, rotation, translation) = world.to_scale_rotation_translation();
        pie.ecs
            .insert(
                pie.mesh_entity,
                Transform3 {
                    translation,
                    rotation,
                    scale,
                },
            )
            .expect("set PIE mesh transform");
    }

    /// Shader blend on the CPU: `Σ wᵢ · mats[jᵢ] · v` for one vertex.
    fn blended_skinned_point(mats: &[Mat4], mesh: &MeshData, vertex: usize) -> Vec3 {
        let point = Vec3::from(mesh.positions[vertex]);
        let mut blended = Vec3::ZERO;
        for influence in 0..4 {
            let weight = mesh.joint_weights[vertex][influence];
            if weight != 0.0 {
                let joint = mesh.joint_indices[vertex][influence] as usize;
                blended += mats[joint].transform_point3(point) * weight;
            }
        }
        blended
    }

    /// First vertex whose largest skin weight is effectively 1.
    fn fox_fully_weighted_vertex(mesh: &MeshData) -> usize {
        mesh.joint_weights
            .iter()
            .position(|weights| weights.iter().copied().fold(0.0_f32, f32::max) >= 0.999)
            .expect("Fox has a fully-weighted vertex")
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
        let static_mvp = viewport_mvp(scene, &loaded, None, DEFAULT_YAW, DEFAULT_PITCH, 1.0);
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
            None,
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

    /// Synthetic PIE scene: a mesh node at y=3 whose mesh bounds
    /// hang *below* the node origin (bounds y −1.5..−0.5, so world
    /// bounds y 1.5..2.5). The ball spawns at the world bounds
    /// centre (y=2.0, radius 0.5) exactly resting on the snapped
    /// ground (top at world min-y 1.5; rest centre y = 1.5 + 0.5 =
    /// 2.0) — separating spawn-centre-from-bounds from the node
    /// translation (y=3) is exactly what this scene pins. The real
    /// Box mesh likewise starts exactly resting (see Box test).
    fn pie_synthetic_loaded() -> LoadedScene {
        loaded_with(
            vec![trs_node(
                "mesh-node",
                [0.0, 3.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [1.0; 3],
                Some(0),
                Vec::new(),
            )],
            cube_mesh_with_bounds([-0.5, -1.5, -0.5], [0.5, -0.5, 0.5]),
        )
    }

    #[test]
    fn build_pie_on_real_box_settles_without_touching_scene() {
        let loaded = load_scene(&box_glb_path()).expect("real Box.glb must load");
        let nodes_before = loaded.scene.nodes.clone();
        let mut pie = build_pie(&loaded.scene, &loaded).expect("Box PIE must build");
        assert_eq!(
            pie.mesh_node,
            find_mesh_node(&loaded.scene, loaded.mesh_index).expect("Box mesh node")
        );
        assert_eq!(pie.physics.body_count(), 2, "ground + ball proxy");
        let initial = pie
            .ecs
            .get::<Transform3>(pie.mesh_entity)
            .expect("mesh transform")
            .translation;
        // Box mesh-node world is the root's X-rot only: origin at 0.
        assert!(
            initial.length() < 1e-6,
            "Box PIE spawn at world origin, got {initial:?}"
        );

        // 2 s of simulation in per-step chunks (one fixed step per
        // call, so the spiral guard never truncates).
        for _ in 0..120 {
            step_pie(&mut pie, 1.0 / 60.0);
        }
        let settled = pie
            .ecs
            .get::<Transform3>(pie.mesh_entity)
            .expect("mesh transform")
            .translation;
        eprintln!(
            "pie Box evidence: initial_y={} settled={settled:?}",
            initial.y
        );
        // Ground top = world min-y (-0.5), ball radius 0.5, so the
        // rest centre is y=0. The Box ball starts exactly touching
        // that ground, so the settle offset is contact slop only
        // (measured on this host: y = -6.9e-5, cf. the physics
        // probe's -0.500070 rest offset).
        assert!(
            settled.y.abs() < 0.06,
            "Box PIE must settle near y=0, got {}",
            settled.y
        );
        assert!(
            settled.y < initial.y,
            "settled y {} must drop below spawn {} (contact slop)",
            settled.y,
            initial.y
        );
        assert_eq!(
            loaded.scene.nodes, nodes_before,
            "PIE steps must never mutate the canonical scene"
        );
        // pie_mesh_world is exactly the ECS transform's matrix.
        let ecs_matrix = pie
            .ecs
            .get::<Transform3>(pie.mesh_entity)
            .expect("mesh transform")
            .to_matrix();
        assert_eq!(pie_mesh_world(&pie), ecs_matrix);
        assert_eq!(pie.pie_mesh_world(), ecs_matrix);
    }

    /// Spec measurement protocol: 2.0 s fed as forty 0.05 s calls
    /// through the [`PieWorld::step_pie`] method (3 fixed steps per
    /// call, under the 5-step cap). Box: extent 1.0 → radius 0.5,
    /// ground top at bounds min-y −0.5, so the settled centre is
    /// y ≈ 0.0 (±0.06).
    #[test]
    fn pie_box_point_zero_five_calls_settle_near_rest() {
        let loaded = load_scene(&box_glb_path()).expect("real Box.glb must load");
        let mut pie = build_pie(&loaded.scene, &loaded).expect("Box PIE must build");
        for _ in 0..40 {
            pie.step_pie(0.05);
        }
        let settled = pie
            .ecs
            .get::<Transform3>(pie.mesh_entity)
            .expect("mesh transform")
            .translation;
        eprintln!("pie Box 0.05-loop evidence: settled={settled:?}");
        assert!(
            (settled.y - 0.0).abs() <= 0.06,
            "settled centre y must be ≈ ground_top (-0.5) + radius (0.5) = 0.0 ±0.06, got {}",
            settled.y
        );
        assert!(pie.accumulator.is_finite(), "accumulator must stay finite");
    }

    #[test]
    fn pie_synthetic_settles_deterministically() {
        fn run() -> ([u32; 3], [u32; 4], Vec3, Vec3) {
            let loaded = pie_synthetic_loaded();
            let mut pie = build_pie(&loaded.scene, &loaded).expect("synthetic PIE builds");
            let initial = pie
                .ecs
                .get::<Transform3>(pie.mesh_entity)
                .expect("mesh transform")
                .translation;
            for _ in 0..120 {
                step_pie(&mut pie, 1.0 / 60.0);
            }
            let transform = pie
                .ecs
                .get::<Transform3>(pie.mesh_entity)
                .expect("mesh transform");
            (
                transform.translation.to_array().map(f32::to_bits),
                transform.rotation.to_array().map(f32::to_bits),
                transform.translation,
                initial,
            )
        }
        let (translation_bits, rotation_bits, settled, initial) = run();
        let (translation_bits_2, rotation_bits_2, _, _) = run();
        eprintln!("pie synthetic evidence: initial={initial:?} settled={settled:?}");
        assert_eq!(
            (translation_bits, rotation_bits),
            (translation_bits_2, rotation_bits_2),
            "two fresh PIE worlds must be bit-identical (same host)"
        );
        assert!(
            (initial.y - 2.0).abs() < 1e-6,
            "spawn centre must be the world bounds centre y=2.0 (not node y=3), got {}",
            initial.y
        );
        assert!(
            (settled.y - 2.0).abs() < 0.06,
            "rest centre = ground top (1.5) + radius (0.5) = 2.0, got {}",
            settled.y
        );
        assert!(
            settled.x.abs() < 1e-4 && settled.z.abs() < 1e-4,
            "straight fall must not drift in x/z, got {settled:?}"
        );
    }

    #[test]
    fn step_pie_clamps_dt_and_caps_steps() {
        let loaded = pie_synthetic_loaded();
        let mut pie = build_pie(&loaded.scene, &loaded).expect("synthetic PIE builds");
        // Huge dt clamps to 0.25 s and runs the 5-step cap; the
        // leftover accumulator is retained for the next call.
        step_pie(&mut pie, 10.0);
        let expected_leftover = PIE_MAX_FRAME_DT - 5.0 * dabi_physics::FIXED_DT;
        assert!(
            (pie.accumulator - expected_leftover).abs() < 1e-6,
            "leftover accumulator {} must be ≈ {expected_leftover} (0.25 - 5 steps)",
            pie.accumulator
        );
        let after_huge = pie.accumulator;
        // Non-finite / negative dt contribute nothing (and cannot
        // poison the accumulator with NaN); a 0 dt still drains
        // retained time at the 5-step cap.
        step_pie(&mut pie, f32::NAN);
        step_pie(&mut pie, -1.0);
        assert!(
            pie.accumulator.is_finite() && pie.accumulator < after_huge,
            "NaN/negative dt must not grow or poison the accumulator ({} vs {after_huge})",
            pie.accumulator
        );
        // Exactly one fixed step of dt on a fresh world leaves no
        // remainder worth a step.
        let mut fresh = build_pie(&loaded.scene, &loaded).expect("synthetic PIE builds");
        step_pie(&mut fresh, 1.0 / 60.0);
        assert!(
            fresh.accumulator < dabi_physics::FIXED_DT,
            "accumulator {} must be below one fixed step",
            fresh.accumulator
        );
    }

    #[test]
    fn build_pie_without_mesh_node_errors() {
        let loaded = loaded_with(
            vec![trs_node(
                "plain",
                [0.0; 3],
                [0.0, 0.0, 0.0, 1.0],
                [1.0; 3],
                None,
                Vec::new(),
            )],
            cube_mesh_with_bounds([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]),
        );
        let error = build_pie(&loaded.scene, &loaded)
            .err()
            .expect("no mesh node must error");
        assert_eq!(error, "no node references the viewport mesh");
    }

    #[test]
    fn build_pie_zero_extent_errors() {
        // Degenerate bounds (min == max on every axis): the ball
        // radius would be 0, so build_pie must refuse.
        let loaded = loaded_with(
            vec![trs_node(
                "mesh-node",
                [0.0; 3],
                [0.0, 0.0, 0.0, 1.0],
                [1.0; 3],
                Some(0),
                Vec::new(),
            )],
            cube_mesh_with_bounds([1.0, 1.0, 1.0], [1.0, 1.0, 1.0]),
        );
        let error = build_pie(&loaded.scene, &loaded)
            .err()
            .expect("zero-extent mesh must error");
        assert_eq!(error, "viewport mesh has zero world extent");
    }

    #[test]
    fn handle_pie_requests_start_stop_and_no_scene() {
        let loaded_slot = Some(load_scene(&box_glb_path()).expect("real Box.glb must load"));
        let mut state = test_editor_state();
        let mut pie: Option<PieWorld> = None;

        // Start: builds from the loaded scene, activates, clears flag.
        state.pie_wants_start = true;
        handle_pie_requests(&mut state, &mut pie, &loaded_slot);
        assert!(pie.is_some(), "start must build the PIE world");
        assert!(state.pie_active);
        assert!(!state.pie_wants_start);
        assert_eq!(state.pie_error, None);

        // Start while running is an idempotent no-op.
        state.pie_wants_start = true;
        handle_pie_requests(&mut state, &mut pie, &loaded_slot);
        assert!(pie.is_some());
        assert!(state.pie_active);
        assert!(!state.pie_wants_start);

        // Stop: drops the world (discard), deactivates, clears flag.
        state.pie_wants_stop = true;
        handle_pie_requests(&mut state, &mut pie, &loaded_slot);
        assert!(pie.is_none(), "stop must drop the PIE world");
        assert!(!state.pie_active);
        assert!(!state.pie_wants_stop);
        assert_eq!(state.pie_error, None);

        // Start with no scene loaded: error recorded, stays inactive.
        let empty_slot: Option<LoadedScene> = None;
        state.pie_wants_start = true;
        handle_pie_requests(&mut state, &mut pie, &empty_slot);
        assert!(pie.is_none());
        assert!(!state.pie_active);
        assert!(
            state.pie_error.is_some(),
            "no-scene start must record pie_error"
        );
    }

    #[test]
    fn pie_start_keeps_camera_target_and_stop_clears_it() {
        // PIE start leaves the frozen target unchanged (the PIE
        // fit ignores it and tracks the simulated bounds); PIE
        // stop clears it so the static view re-centres.
        let loaded_slot = Some(load_scene(&box_glb_path()).expect("real Box.glb must load"));
        let mut state = test_editor_state();
        state.camera_target = Some([4.0, 4.0, 4.0]);
        let mut pie: Option<PieWorld> = None;

        state.pie_wants_start = true;
        handle_pie_requests(&mut state, &mut pie, &loaded_slot);
        assert!(pie.is_some() && state.pie_active);
        assert_eq!(
            state.camera_target,
            Some([4.0, 4.0, 4.0]),
            "PIE start must not disturb the frozen target"
        );

        state.pie_wants_stop = true;
        handle_pie_requests(&mut state, &mut pie, &loaded_slot);
        assert!(pie.is_none() && !state.pie_active);
        assert_eq!(state.camera_target, None, "PIE stop resumes auto-fit");
    }

    #[test]
    fn try_replace_model_requests_pie_stop() {
        let mesh = || cube_mesh_with_bounds([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]);
        let mut doc = SceneDocument {
            loaded: Some(loaded_with(
                vec![trs_node(
                    "mesh-node",
                    [0.0; 3],
                    [0.0, 0.0, 0.0, 1.0],
                    [1.0; 3],
                    Some(0),
                    Vec::new(),
                )],
                mesh(),
            )),
        };
        let mut state = test_editor_state();
        state.pie_active = true;
        state.pie_wants_start = true;

        let replacement = loaded_with(
            vec![trs_node(
                "other",
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [1.0; 3],
                Some(0),
                Vec::new(),
            )],
            mesh(),
        );
        try_replace_model(&mut state, &mut doc, Ok(replacement));
        assert!(!state.pie_active, "replacement must deactivate PIE state");
        assert!(state.pie_wants_stop, "replacement must request PIE stop");
        assert!(!state.pie_wants_start);
        assert_eq!(state.journal.undo_depth(), 1, "swap is journaled");

        // The host then drops the world on its next handle call.
        let mut pie: Option<PieWorld> = None;
        handle_pie_requests(&mut state, &mut pie, &doc.loaded);
        assert!(!state.pie_wants_stop);
        assert!(pie.is_none());
    }

    #[test]
    fn pie_viewport_mvp_synthetic_differs_and_fox_skin_matches_static() {
        // Synthetic: after settling at the bounds-centre spawn,
        // the PIE MVP differs from the scene-static MVP (the PIE
        // mesh world is the bounds-centre transform, not the node
        // hierarchy's), and an unskinned mesh yields no matrices.
        let loaded = pie_synthetic_loaded();
        let mut pie = build_pie(&loaded.scene, &loaded).expect("synthetic PIE builds");
        for _ in 0..120 {
            step_pie(&mut pie, 1.0 / 60.0);
        }
        let (pie_mvp, pie_skin) = pie_viewport_mvp(
            &loaded.scene,
            &loaded,
            &pie,
            DEFAULT_YAW,
            DEFAULT_PITCH,
            1.0,
        );
        assert!(
            pie_skin.is_none(),
            "unskinned mesh must yield no skin matrices"
        );
        assert_ne!(
            pie_mvp,
            viewport_mvp(
                &loaded.scene,
                &loaded,
                None,
                DEFAULT_YAW,
                DEFAULT_PITCH,
                1.0
            ),
            "settled PIE pose must change the viewport MVP"
        );

        // Fox (skinned, mesh node at the root): build_pie succeeds
        // and pie_viewport_mvp yields skins[0] matrices from the
        // static locals normalized by the STATIC mesh-node world
        // (not pie_world — normalizing by pie_world would cancel
        // the PIE rigid delta against the MVP's pie_world factor;
        // see pie_viewport_mvp_posed docs).
        let fox = load_scene(&fox_glb_path()).expect("real Fox.glb must load");
        let fox_pie = build_pie(&fox.scene, &fox).expect("Fox PIE must build");
        assert_eq!(
            fox_pie.mesh_node,
            find_mesh_node(&fox.scene, fox.mesh_index).expect("Fox mesh node")
        );
        let skin = fox_skin(&fox.scene);
        let (_mvp, mats) =
            pie_viewport_mvp(&fox.scene, &fox, &fox_pie, DEFAULT_YAW, DEFAULT_PITCH, 1.0);
        let mats = mats.expect("Fox PIE must yield skin matrices");
        assert_eq!(mats.len(), 24);
        let static_locals: Vec<Mat4> = fox.scene.nodes.iter().map(node_local_matrix).collect();
        let static_mesh_world = world_from_locals(&fox.scene, &static_locals, fox_pie.mesh_node);
        assert_eq!(
            mats,
            skin_matrices(&fox.scene, skin, &static_locals, static_mesh_world),
            "PIE skin matrices are the static-locals skins normalized by the static mesh world"
        );
    }

    /// Matrix-level PIE skinning proof on real Fox: with the PIE
    /// world set exactly to the static mesh-node world, the
    /// skinned world point (`pie_world · Σ w·skin·v`, the model
    /// factor carried by the returned MVP times the shader blend)
    /// must equal the static world point (`static_world · v`); with
    /// the PIE world translated by `(2, 0, 0)` on top of the static
    /// world, the same point must move by exactly `(2, 0, 0)` for a
    /// fully-weighted vertex. Writes the measured deltas so a
    /// failure here shows whether the rigid delta is absent.
    #[test]
    fn pie_skinning_rest_identity_and_rigid_translation_delta() {
        let loaded = load_scene(&fox_glb_path()).expect("real Fox.glb must load");
        let scene = &loaded.scene;
        let mesh = loaded.viewport_mesh();
        let skin = fox_skin(scene);
        let vertex = fox_fully_weighted_vertex(mesh);
        eprintln!(
            "pie skinning evidence: vertex={vertex} weights0={:?} weights={:?} position={:?}",
            mesh.joint_weights[0], mesh.joint_weights[vertex], mesh.positions[vertex]
        );

        let static_locals: Vec<Mat4> = scene.nodes.iter().map(node_local_matrix).collect();
        let mesh_node = find_mesh_node(scene, loaded.mesh_index).expect("Fox mesh node");
        let static_world = world_from_locals(scene, &static_locals, mesh_node);
        let bind_point = Vec3::from(mesh.positions[vertex]);
        let static_point = static_world.transform_point3(bind_point);

        // Rest: PIE world == static mesh world.
        let mut pie = build_pie(scene, &loaded).expect("Fox PIE must build");
        set_pie_world_for_test(&mut pie, static_world);
        let (mvp, mats) = pie_viewport_mvp(scene, &loaded, &pie, DEFAULT_YAW, DEFAULT_PITCH, 1.0);
        let mats = mats.expect("Fox PIE must yield skin matrices");
        let pie_world = pie.pie_mesh_world();
        let (pie_min, pie_max) = world_bounds(mesh, pie_world);
        assert_eq!(
            mvp,
            orbit_mvp_bounds(pie_min, pie_max, DEFAULT_YAW, DEFAULT_PITCH, 1.0) * pie_world,
            "PIE MVP model factor must be pie_world ahead of skinning"
        );
        assert_eq!(
            mats,
            viewport_skin_matrices(scene, &loaded, skin, None, 0.0),
            "at rest PIE skin matrices must equal the static-path matrices"
        );
        let rest_point = pie_world.transform_point3(blended_skinned_point(&mats, mesh, vertex));
        let rest_delta = (rest_point - static_point).length();
        eprintln!(
            "pie skinning rest evidence: static={static_point:?} rest={rest_point:?} delta={rest_delta}"
        );
        assert!(
            rest_delta <= 1e-4,
            "rest skinned point must equal static point within 1e-4, delta {rest_delta}"
        );

        // Rigid delta: PIE world = T(2,0,0) * static world.
        let shifted_world = Mat4::from_translation(Vec3::new(2.0, 0.0, 0.0)) * static_world;
        set_pie_world_for_test(&mut pie, shifted_world);
        let (mvp, mats) = pie_viewport_mvp(scene, &loaded, &pie, DEFAULT_YAW, DEFAULT_PITCH, 1.0);
        let mats = mats.expect("Fox PIE must yield skin matrices");
        let pie_world = pie.pie_mesh_world();
        let (pie_min, pie_max) = world_bounds(mesh, pie_world);
        assert_eq!(
            mvp,
            orbit_mvp_bounds(pie_min, pie_max, DEFAULT_YAW, DEFAULT_PITCH, 1.0) * pie_world,
            "PIE MVP model factor must be pie_world ahead of skinning"
        );
        let shifted_point = pie_world.transform_point3(blended_skinned_point(&mats, mesh, vertex));
        let expected = static_point + Vec3::new(2.0, 0.0, 0.0);
        let delta_error = (shifted_point - expected).length();
        let observed_delta = shifted_point - static_point;
        eprintln!(
            "pie skinning delta evidence: static={static_point:?} shifted={shifted_point:?} observed_delta={observed_delta:?} error_vs_expected={delta_error}"
        );
        assert!(
            delta_error <= 1e-4,
            "PIE rigid +2x must move the skinned point by (2,0,0), error {delta_error}, observed {observed_delta:?}"
        );
    }

    /// Posed PIE skinning on real Fox: with a clip pose, the PIE
    /// world set to the static mesh world must reproduce the
    /// static posed path's world point (joint clip pose applied,
    /// mesh-node world cancelling either way), and the same pose
    /// under a `(2, 0, 0)`-shifted PIE world must move by exactly
    /// that delta — clip pose and rigid PIE motion compose.
    #[test]
    fn pie_posed_skinning_matches_static_posed_and_shifts() {
        let loaded = load_scene(&fox_glb_path()).expect("real Fox.glb must load");
        let scene = &loaded.scene;
        let mesh = loaded.viewport_mesh();
        let skin = fox_skin(scene);
        let walk = scene
            .animations
            .iter()
            .find(|clip| clip.name == "Walk")
            .expect("Fox Walk clip by name");
        let time = 0.35;
        let vertex = fox_fully_weighted_vertex(mesh);

        let static_locals: Vec<Mat4> = scene.nodes.iter().map(node_local_matrix).collect();
        let mesh_node = find_mesh_node(scene, loaded.mesh_index).expect("Fox mesh node");
        let static_world = world_from_locals(scene, &static_locals, mesh_node);
        let posed_locals = posed_local_matrices(scene, walk, time);
        let posed_world = world_from_locals(scene, &posed_locals, mesh_node);
        let posed_matrices = skin_matrices(scene, skin, &posed_locals, static_world);
        let static_bind = skin_matrices(scene, skin, &static_locals, static_world);
        let pose_dev = posed_matrices
            .iter()
            .zip(&static_bind)
            .flat_map(|(posed, bind)| {
                posed
                    .to_cols_array()
                    .into_iter()
                    .zip(bind.to_cols_array())
                    .map(|(a, b)| (a - b).abs())
            })
            .fold(0.0_f32, f32::max);
        eprintln!("pie posed evidence: pose_max_dev_from_bind={pose_dev}");
        assert!(
            pose_dev > 1e-6,
            "Walk pose at {time}s must move some joint matrix, dev {pose_dev}"
        );
        // Static posed path world point (posed mesh world times the
        // posed-path skin blend normalized by that same world).
        let static_posed_mats = viewport_skin_matrices(scene, &loaded, skin, Some(walk), time);
        let static_posed_point =
            posed_world.transform_point3(blended_skinned_point(&static_posed_mats, mesh, vertex));

        let mut pie = build_pie(scene, &loaded).expect("Fox PIE must build");
        set_pie_world_for_test(&mut pie, static_world);
        let (_mvp, mats) = pie_viewport_mvp_posed(
            scene,
            &loaded,
            &pie,
            Some(walk),
            time,
            DEFAULT_YAW,
            DEFAULT_PITCH,
            1.0,
        );
        let mats = mats.expect("Fox PIE must yield skin matrices");
        assert_eq!(
            mats, posed_matrices,
            "posed PIE skins are the posed-locals skins normalized by the static mesh world"
        );
        let rest_point = pie
            .pie_mesh_world()
            .transform_point3(blended_skinned_point(&mats, mesh, vertex));
        let rest_delta = (rest_point - static_posed_point).length();
        eprintln!(
            "pie posed rest evidence: static_posed={static_posed_point:?} pie_rest={rest_point:?} delta={rest_delta}"
        );
        assert!(
            rest_delta <= 1e-4,
            "posed PIE at rest must equal the static posed point within 1e-4, delta {rest_delta}"
        );

        let shifted_world = Mat4::from_translation(Vec3::new(2.0, 0.0, 0.0)) * static_world;
        set_pie_world_for_test(&mut pie, shifted_world);
        let (_mvp, mats) = pie_viewport_mvp_posed(
            scene,
            &loaded,
            &pie,
            Some(walk),
            time,
            DEFAULT_YAW,
            DEFAULT_PITCH,
            1.0,
        );
        let mats = mats.expect("Fox PIE must yield skin matrices");
        let shifted_point = pie
            .pie_mesh_world()
            .transform_point3(blended_skinned_point(&mats, mesh, vertex));
        let expected = static_posed_point + Vec3::new(2.0, 0.0, 0.0);
        let delta_error = (shifted_point - expected).length();
        eprintln!(
            "pie posed delta evidence: shifted={shifted_point:?} expected={expected:?} error={delta_error}"
        );
        assert!(
            delta_error <= 1e-4,
            "posed PIE +2x must move the posed point by (2,0,0), error {delta_error}"
        );
    }

    #[test]
    fn pie_controls_and_readonly_inspector_draw_without_click() {
        // Viewport PIE toggle draws both with PIE inactive (Play
        // button) and active (Stop + status); with no click input
        // the request flags stay clear.
        let mut loaded_slot = Some(load_scene(&box_glb_path()).expect("real Box.glb must load"));
        let mut state = test_editor_state();
        state.dock_state = egui_dock::DockState::new(vec![EditorTab::Viewport]);
        draw_one_frame(&mut state, &mut loaded_slot);
        assert!(!state.pie_wants_start && !state.pie_wants_stop);
        assert!(!state.pie_active);

        let mut state = test_editor_state();
        state.dock_state = egui_dock::DockState::new(vec![EditorTab::Viewport]);
        state.pie_active = true;
        draw_one_frame(&mut state, &mut loaded_slot);
        assert!(!state.pie_wants_start && !state.pie_wants_stop);

        // Inspector with PIE active: the disabled-slider branch
        // draws and the scene translation is untouched.
        loaded_slot.as_mut().expect("just loaded").scene.nodes[1].translation = [0.25, -0.5, 2.0];
        let mut state = test_editor_state();
        state.dock_state = egui_dock::DockState::new(vec![EditorTab::Inspector]);
        state.pie_active = true;
        state.selected_node = Some(1);
        draw_one_frame(&mut state, &mut loaded_slot);
        assert_eq!(
            loaded_slot.as_ref().expect("just loaded").scene.nodes[1].translation,
            [0.25, -0.5, 2.0]
        );
    }

    /// Execute one translation edit on `journal`/`doc`: the
    /// tolerant command must succeed under `Permission::Write`.
    fn record_translation(
        journal: &mut CommandJournal,
        doc: &mut SceneDocument,
        node: usize,
        before: [f32; 3],
        after: [f32; 3],
    ) {
        execute_set_translation(journal, doc, node, before, after)
            .expect("tolerant translation execute must succeed");
    }

    /// Wrap a `loaded`+`scene` clone pair (the viewport-drag
    /// tests' separate-scene pattern) as a document whose scene
    /// is the mutated clone.
    fn doc_with_scene(loaded: &LoadedScene, scene: &CanonicalScene) -> SceneDocument {
        let mut loaded = loaded.clone();
        loaded.scene = scene.clone();
        SceneDocument {
            loaded: Some(loaded),
        }
    }

    fn synthetic_loaded(translation: [f32; 3]) -> LoadedScene {
        loaded_with(
            vec![trs_node(
                "only-node",
                translation,
                [0.0, 0.0, 0.0, 1.0],
                [1.0; 3],
                Some(0),
                Vec::new(),
            )],
            cube_mesh_with_bounds([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]),
        )
    }

    #[test]
    fn journal_translation_undo_redo_roundtrip() {
        let mut doc = SceneDocument {
            loaded: Some(synthetic_loaded([1.0, 2.0, 3.0])),
        };
        let mut journal = CommandJournal::new(DEFAULT_JOURNAL_LIMIT);
        record_translation(&mut journal, &mut doc, 0, [0.0, 0.0, 0.0], [1.0, 2.0, 3.0]);
        assert!(journal.can_undo() && !journal.can_redo());
        assert_eq!((journal.undo_depth(), journal.redo_depth()), (1, 0));

        let receipt = journal
            .undo(&mut doc)
            .expect("undo must not error")
            .expect("undo receipt");
        assert_eq!(
            receipt.command_names,
            vec!["editor.set_translation".to_owned()]
        );
        assert_eq!(
            doc.loaded.as_ref().expect("doc").scene.nodes[0].translation,
            [0.0, 0.0, 0.0]
        );
        assert_eq!((journal.undo_depth(), journal.redo_depth()), (0, 1));

        let receipt = journal
            .redo(&mut doc)
            .expect("redo must not error")
            .expect("redo receipt");
        assert_eq!(
            doc.loaded.as_ref().expect("doc").scene.nodes[0].translation,
            [1.0, 2.0, 3.0]
        );
        assert_eq!((journal.undo_depth(), journal.redo_depth()), (1, 0));
        let _ = receipt;
    }

    #[test]
    fn journal_new_execute_clears_redo() {
        let mut doc = SceneDocument {
            loaded: Some(synthetic_loaded([1.0, 0.0, 0.0])),
        };
        let mut journal = CommandJournal::new(DEFAULT_JOURNAL_LIMIT);
        record_translation(&mut journal, &mut doc, 0, [0.0; 3], [1.0, 0.0, 0.0]);
        assert!(journal.undo(&mut doc).expect("undo").is_some());
        assert_eq!(journal.redo_depth(), 1);

        // A new edit invalidates the undone future.
        record_translation(&mut journal, &mut doc, 0, [0.0; 3], [9.0, 0.0, 0.0]);
        assert_eq!(journal.redo_depth(), 0);
        assert!(!journal.can_redo());
        assert_eq!(journal.undo_depth(), 1);
    }

    #[test]
    fn journal_limit_evicts_oldest_custom_limit() {
        let mut journal = CommandJournal::new(3);
        assert_eq!(journal.limit(), 3);
        let mut doc = SceneDocument {
            loaded: Some(synthetic_loaded([0.0; 3])),
        };
        for (before, after) in [
            ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
            ([1.0, 0.0, 0.0], [2.0, 0.0, 0.0]),
            ([2.0, 0.0, 0.0], [3.0, 0.0, 0.0]),
            ([3.0, 0.0, 0.0], [4.0, 0.0, 0.0]),
        ] {
            record_translation(&mut journal, &mut doc, 0, before, after);
        }
        assert_eq!(journal.undo_depth(), 3, "oldest entry evicted at limit 3");

        // Undoing the retained three lands on the second entry's
        // `before` (the first entry, which would restore 0, is gone).
        for _ in 0..3 {
            assert!(journal.undo(&mut doc).expect("undo").is_some());
        }
        assert_eq!(
            doc.loaded.as_ref().expect("doc").scene.nodes[0].translation,
            [1.0, 0.0, 0.0]
        );
        assert!(matches!(journal.undo(&mut doc), Ok(None)));
    }

    #[test]
    fn journal_default_limit_evicts_oldest_editor_journal() {
        // The editor journal is bounded at DEFAULT_JOURNAL_LIMIT
        // (50): 51 executed translation edits retain 50.
        let mut state = test_editor_state();
        assert_eq!(state.journal.limit(), DEFAULT_JOURNAL_LIMIT);
        let mut doc = SceneDocument {
            loaded: Some(synthetic_loaded([0.0; 3])),
        };
        let mut value = 0.0_f32;
        for _ in 0..51 {
            record_translation(
                &mut state.journal,
                &mut doc,
                0,
                [value, 0.0, 0.0],
                [value + 1.0, 0.0, 0.0],
            );
            value += 1.0;
        }
        assert_eq!(state.journal.undo_depth(), DEFAULT_JOURNAL_LIMIT);
        assert_eq!(state.journal.undo_depth(), 50);
    }

    #[test]
    fn journal_empty_and_tolerant_applies() {
        // Empty stacks: Ok(None), no panic, even with no scene.
        let mut journal = CommandJournal::new(DEFAULT_JOURNAL_LIMIT);
        let mut empty_doc = SceneDocument::default();
        assert!(matches!(journal.undo(&mut empty_doc), Ok(None)));
        assert!(matches!(journal.redo(&mut empty_doc), Ok(None)));

        // Node out of range: the tolerant command is a no-op
        // success — receipt produced, stacks move, revision
        // bumps, scene untouched (the migrated Skipped semantics).
        let mut doc = SceneDocument {
            loaded: Some(synthetic_loaded([7.0, 7.0, 7.0])),
        };
        record_translation(&mut journal, &mut doc, 99, [0.0; 3], [1.0, 1.0, 1.0]);
        assert_eq!(
            doc.loaded.as_ref().expect("doc").scene.nodes[0].translation,
            [7.0, 7.0, 7.0],
            "tolerant execute changes nothing"
        );
        let revision_before = journal.revision();
        assert!(journal.undo(&mut doc).expect("undo").is_some());
        assert_eq!(journal.revision().0, revision_before.0 + 1);
        assert_eq!(
            doc.loaded.as_ref().expect("doc").scene.nodes[0].translation,
            [7.0, 7.0, 7.0]
        );
        assert_eq!((journal.undo_depth(), journal.redo_depth()), (0, 1));
        assert!(journal.redo(&mut doc).expect("redo").is_some());
        assert_eq!((journal.undo_depth(), journal.redo_depth()), (1, 0));

        // No scene loaded at all: also a tolerant no-op success.
        let mut journal = CommandJournal::new(DEFAULT_JOURNAL_LIMIT);
        record_translation(&mut journal, &mut empty_doc, 0, [0.0; 3], [1.0, 1.0, 1.0]);
        assert!(journal.undo(&mut empty_doc).expect("undo").is_some());
        assert_eq!(journal.redo_depth(), 1);
        assert!(empty_doc.loaded.is_none());
    }

    #[test]
    fn try_replace_records_replace_scene_and_undo_redo_restores() {
        // Real fixtures: Box (2 nodes, box path) -> Fox (26 nodes).
        let mut doc = SceneDocument {
            loaded: Some(load_scene(&box_glb_path()).expect("real Box.glb must load")),
        };
        let mut state = test_editor_state();
        let fox = load_scene(&fox_glb_path()).expect("real Fox.glb must load");
        try_replace_model(&mut state, &mut doc, Ok(fox));
        assert_eq!(
            doc.loaded.as_ref().expect("doc").scene.nodes.len(),
            26,
            "Fox installed"
        );
        assert_eq!(state.model_generation, 1);
        state.selected_node = Some(5);
        state.pie_active = true;

        // Undo restores the Box scene identity and bumps generation.
        assert!(state.apply_undo(&mut doc), "undo receipt");
        assert!(
            state.pie_wants_stop,
            "scene-replaced undo must request PIE stop"
        );
        assert!(!state.pie_active);
        let restored = doc.loaded.as_ref().expect("doc after undo");
        assert_eq!(restored.scene.nodes.len(), 2);
        assert_eq!(restored.source_path, box_glb_path());
        assert_eq!(restored.viewport_mesh().name, "Mesh");
        assert_eq!(state.selected_node, None, "selection belonged to Fox");
        assert_eq!(state.model_generation, 2);
        assert_eq!(
            (state.journal.undo_depth(), state.journal.redo_depth()),
            (0, 1)
        );

        // Redo reapplies Fox and bumps generation again.
        assert!(state.apply_redo(&mut doc), "redo receipt");
        let redone = doc.loaded.as_ref().expect("doc after redo");
        assert_eq!(redone.scene.nodes.len(), 26);
        assert_eq!(redone.source_path, fox_glb_path());
        assert_eq!(state.model_generation, 3);
        assert_eq!(
            (state.journal.undo_depth(), state.journal.redo_depth()),
            (1, 0)
        );
    }

    #[test]
    fn replace_scene_from_empty_undo_empties_slot() {
        // First load into an empty slot: `before` is None, so undo
        // returns to the empty slot and redo reinstalls the scene.
        let mut doc = SceneDocument::default();
        let mut state = test_editor_state();
        let loaded = synthetic_loaded([0.0; 3]);
        try_replace_model(&mut state, &mut doc, Ok(loaded));
        assert!(doc.loaded.is_some());
        assert_eq!(state.model_generation, 1);

        assert!(state.apply_undo(&mut doc));
        assert!(
            doc.loaded.is_none(),
            "undo of a first load empties the slot"
        );
        assert_eq!(state.model_generation, 2);

        assert!(state.apply_redo(&mut doc));
        assert_eq!(
            doc.loaded
                .as_ref()
                .expect("doc after redo")
                .scene
                .nodes
                .len(),
            1
        );
        assert_eq!(state.model_generation, 3);
    }

    #[test]
    fn camera_target_clears_on_replace_and_replace_scene_journal_only() {
        let mesh = || cube_mesh_with_bounds([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]);
        let node = |translation: [f32; 3]| {
            trs_node(
                "mesh-node",
                translation,
                [0.0, 0.0, 0.0, 1.0],
                [1.0; 3],
                Some(0),
                Vec::new(),
            )
        };
        let mut doc = SceneDocument {
            loaded: Some(loaded_with(vec![node([0.0; 3])], mesh())),
        };
        let mut state = test_editor_state();

        // Failed replace: scene retained, frozen target retained.
        state.camera_target = Some([1.0, 2.0, 3.0]);
        try_replace_model(&mut state, &mut doc, Err("nope".to_owned()));
        assert_eq!(state.camera_target, Some([1.0, 2.0, 3.0]));
        assert_eq!(state.load_error.as_deref(), Some("nope"));

        // Successful replace: target clears (new scene auto-fits)
        // and the swap is journaled as a replace-scene transaction.
        try_replace_model(
            &mut state,
            &mut doc,
            Ok(loaded_with(vec![node([2.0, 0.0, 0.0])], mesh())),
        );
        assert_eq!(state.camera_target, None);

        // Scene-replaced undo/redo clear the target too.
        state.camera_target = Some([9.0, 9.0, 9.0]);
        assert!(state.apply_undo(&mut doc));
        assert_eq!(state.camera_target, None);
        assert_eq!(
            doc.loaded.as_ref().expect("doc after undo").scene.nodes[0].translation,
            [0.0; 3]
        );
        state.camera_target = Some([8.0, 8.0, 8.0]);
        assert!(state.apply_redo(&mut doc));
        assert_eq!(state.camera_target, None);
        assert_eq!(
            doc.loaded.as_ref().expect("doc after redo").scene.nodes[0].translation,
            [2.0, 0.0, 0.0]
        );

        // Translation undo/redo keep the target, so the mesh
        // visibly moves back under the same frozen centre.
        record_translation(
            &mut state.journal,
            &mut doc,
            0,
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
        );
        state.camera_target = Some([7.0, 7.0, 7.0]);
        assert!(state.apply_undo(&mut doc));
        assert_eq!(state.camera_target, Some([7.0, 7.0, 7.0]));
        assert_eq!(
            doc.loaded.as_ref().expect("doc after undo").scene.nodes[0].translation,
            [2.0, 0.0, 0.0]
        );
        assert!(state.apply_redo(&mut doc));
        assert_eq!(state.camera_target, Some([7.0, 7.0, 7.0]));
        assert_eq!(
            doc.loaded.as_ref().expect("doc after redo").scene.nodes[0].translation,
            [3.0, 0.0, 0.0]
        );
    }

    #[test]
    fn translation_edit_session_drag_lifecycle() {
        // Drag lifecycle: start (with a same-frame click-jump)
        // records nothing, mid-drag records nothing, stop records
        // exactly one entry spanning frame-start -> final value.
        let mut journal = CommandJournal::new(DEFAULT_JOURNAL_LIMIT);
        let mut doc = SceneDocument {
            loaded: Some(synthetic_loaded([0.0; 3])),
        };
        let mut load_error: Option<String> = None;
        let mut session: Option<TranslationEditSession> = None;
        let mut camera_target: Option<[f32; 3]> = None;
        let idle = TranslationEditSignals::default();
        assert!(!update_translation_edit_session(
            &mut session,
            &mut journal,
            &mut doc,
            0,
            [0.0; 3],
            [0.0; 3],
            idle,
            &mut camera_target,
            None,
            &mut load_error,
        ));
        assert_eq!(session, None);

        let started = TranslationEditSignals {
            drag_started: true,
            dragging: true,
            changed: true,
            has_focus: true,
            ..Default::default()
        };
        assert!(!update_translation_edit_session(
            &mut session,
            &mut journal,
            &mut doc,
            0,
            [0.0; 3],
            [5.0, 0.0, 0.0],
            started,
            &mut camera_target,
            None,
            &mut load_error,
        ));
        assert_eq!(
            session,
            Some(TranslationEditSession {
                node: 0,
                before: [0.0; 3]
            }),
            "before is the pre-frame value, not the post-jump value"
        );
        let dragging = TranslationEditSignals {
            dragging: true,
            changed: true,
            has_focus: true,
            ..Default::default()
        };
        assert!(!update_translation_edit_session(
            &mut session,
            &mut journal,
            &mut doc,
            0,
            [5.0, 0.0, 0.0],
            [7.0, 0.0, 0.0],
            dragging,
            &mut camera_target,
            None,
            &mut load_error,
        ));
        assert_eq!(journal.undo_depth(), 0, "no per-frame flooding");
        let stopped = TranslationEditSignals {
            drag_stopped: true,
            ..Default::default()
        };
        assert!(update_translation_edit_session(
            &mut session,
            &mut journal,
            &mut doc,
            0,
            [7.0, 0.0, 0.0],
            [7.0, 0.0, 0.0],
            stopped,
            &mut camera_target,
            None,
            &mut load_error,
        ));
        assert_eq!(session, None);
        assert_eq!(journal.undo_depth(), 1);
        assert_eq!(load_error, None);
        // The executed entry spans frame-start -> final value:
        // undo writes `before` ([0, 0, 0]) into the doc, redo
        // writes `after` ([7, 0, 0]).
        assert!(journal.undo(&mut doc).expect("undo").is_some());
        assert_eq!(
            doc.loaded.as_ref().expect("doc").scene.nodes[0].translation,
            [0.0; 3]
        );
        assert!(journal.redo(&mut doc).expect("redo").is_some());
        assert_eq!(
            doc.loaded.as_ref().expect("doc").scene.nodes[0].translation,
            [7.0, 0.0, 0.0]
        );
    }

    #[test]
    fn translation_edit_session_no_change_and_text_commit() {
        let stopped = TranslationEditSignals {
            drag_stopped: true,
            ..Default::default()
        };

        // No-net-change drag: stops without recording.
        let mut journal = CommandJournal::new(DEFAULT_JOURNAL_LIMIT);
        let mut doc = SceneDocument {
            loaded: Some(synthetic_loaded([0.0; 3])),
        };
        let mut load_error: Option<String> = None;
        let mut session: Option<TranslationEditSession> = None;
        let mut camera_target: Option<[f32; 3]> = None;
        assert!(!update_translation_edit_session(
            &mut session,
            &mut journal,
            &mut doc,
            0,
            [2.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            TranslationEditSignals {
                drag_started: true,
                dragging: true,
                has_focus: true,
                ..Default::default()
            },
            &mut camera_target,
            None,
            &mut load_error,
        ));
        assert!(!update_translation_edit_session(
            &mut session,
            &mut journal,
            &mut doc,
            0,
            [2.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            stopped,
            &mut camera_target,
            None,
            &mut load_error,
        ));
        assert_eq!(session, None);
        assert_eq!(journal.undo_depth(), 0);

        // Text-field commit: typing while focused holds the
        // session; losing focus records one entry.
        let mut journal = CommandJournal::new(DEFAULT_JOURNAL_LIMIT);
        let mut doc = SceneDocument {
            loaded: Some(synthetic_loaded([0.0; 3])),
        };
        let mut load_error: Option<String> = None;
        let mut session: Option<TranslationEditSession> = None;
        let mut camera_target: Option<[f32; 3]> = None;
        assert!(!update_translation_edit_session(
            &mut session,
            &mut journal,
            &mut doc,
            0,
            [0.0; 3],
            [3.0, 0.0, 0.0],
            TranslationEditSignals {
                changed: true,
                has_focus: true,
                ..Default::default()
            },
            &mut camera_target,
            None,
            &mut load_error,
        ));
        assert!(session.is_some());
        assert!(update_translation_edit_session(
            &mut session,
            &mut journal,
            &mut doc,
            0,
            [3.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            TranslationEditSignals {
                lost_focus: true,
                ..Default::default()
            },
            &mut camera_target,
            None,
            &mut load_error,
        ));
        assert_eq!(journal.undo_depth(), 1);
    }

    #[test]
    fn translation_edit_session_discrete_and_mismatch() {
        let stopped = TranslationEditSignals {
            drag_stopped: true,
            ..Default::default()
        };

        // Discrete single-frame change (neither dragging nor
        // focused): records immediately.
        let mut journal = CommandJournal::new(DEFAULT_JOURNAL_LIMIT);
        let mut doc = SceneDocument {
            loaded: Some(synthetic_loaded([0.0; 3])),
        };
        let mut load_error: Option<String> = None;
        let mut session: Option<TranslationEditSession> = None;
        let mut camera_target: Option<[f32; 3]> = None;
        assert!(update_translation_edit_session(
            &mut session,
            &mut journal,
            &mut doc,
            0,
            [0.0; 3],
            [4.0, 0.0, 0.0],
            TranslationEditSignals {
                changed: true,
                ..Default::default()
            },
            &mut camera_target,
            None,
            &mut load_error,
        ));
        assert_eq!(journal.undo_depth(), 1);

        // Session for another node: discarded, nothing recorded.
        let mut journal = CommandJournal::new(DEFAULT_JOURNAL_LIMIT);
        let mut doc = SceneDocument {
            loaded: Some(synthetic_loaded([0.0; 3])),
        };
        let mut load_error: Option<String> = None;
        let mut session = Some(TranslationEditSession {
            node: 1,
            before: [9.0; 3],
        });
        assert!(!update_translation_edit_session(
            &mut session,
            &mut journal,
            &mut doc,
            0,
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            stopped,
            &mut camera_target,
            None,
            &mut load_error,
        ));
        assert_eq!(session, None);
        assert_eq!(journal.undo_depth(), 0);
    }

    #[test]
    fn translation_slider_session_start_freezes_camera_target() {
        // Synthetic mesh node at x=5 (bounds 4.5..=5.5): the
        // pre-edit static fit centre is exactly (5, 0, 0).
        let loaded = synthetic_loaded([5.0, 0.0, 0.0]);
        let fit_centre = static_mesh_fit_centre(&loaded.scene, &loaded);
        assert_eq!(fit_centre, Some([5.0, 0.0, 0.0]));

        let mut journal = CommandJournal::new(DEFAULT_JOURNAL_LIMIT);
        let mut doc = SceneDocument {
            loaded: Some(synthetic_loaded([0.0; 3])),
        };
        let mut load_error: Option<String> = None;
        let mut session: Option<TranslationEditSession> = None;
        let mut camera_target: Option<[f32; 3]> = None;
        // Session start (with a same-frame rail jump 5 -> 6): the
        // target freezes at the pre-edit centre, nothing records.
        assert!(!update_translation_edit_session(
            &mut session,
            &mut journal,
            &mut doc,
            0,
            [5.0, 0.0, 0.0],
            [6.0, 0.0, 0.0],
            TranslationEditSignals {
                drag_started: true,
                dragging: true,
                changed: true,
                has_focus: true,
                ..Default::default()
            },
            &mut camera_target,
            fit_centre,
            &mut load_error,
        ));
        assert_eq!(camera_target, Some([5.0, 0.0, 0.0]));
        assert_eq!(journal.undo_depth(), 0);

        // Mid-drag frames never re-freeze, even if the caller
        // recomputes a (now moved) centre argument.
        assert!(!update_translation_edit_session(
            &mut session,
            &mut journal,
            &mut doc,
            0,
            [6.0, 0.0, 0.0],
            [7.0, 0.0, 0.0],
            TranslationEditSignals {
                dragging: true,
                changed: true,
                has_focus: true,
                ..Default::default()
            },
            &mut camera_target,
            Some([6.0, 0.0, 0.0]),
            &mut load_error,
        ));
        assert_eq!(camera_target, Some([5.0, 0.0, 0.0]));

        // Finish records one entry and keeps the frozen target.
        assert!(update_translation_edit_session(
            &mut session,
            &mut journal,
            &mut doc,
            0,
            [7.0, 0.0, 0.0],
            [7.0, 0.0, 0.0],
            TranslationEditSignals {
                drag_stopped: true,
                ..Default::default()
            },
            &mut camera_target,
            Some([7.0, 0.0, 0.0]),
            &mut load_error,
        ));
        assert_eq!(camera_target, Some([5.0, 0.0, 0.0]));
        assert_eq!(journal.undo_depth(), 1);
    }

    #[test]
    fn drag_translation_delta_axis_cases() {
        let k = 0.01_f32;
        // Identity orbit: right = +X, up = +Y. Drag right moves
        // +X; drag down (dy+, egui screen space) moves DOWN in
        // view = -Y world.
        let delta = drag_translation_delta(0.0, 0.0, 30.0, 0.0, k);
        assert!(
            (delta[0] - 0.3).abs() < 1e-6 && delta[1].abs() < 1e-6 && delta[2].abs() < 1e-6,
            "dx at yaw0: {delta:?}"
        );
        let delta = drag_translation_delta(0.0, 0.0, 0.0, 30.0, k);
        assert!(
            delta[0].abs() < 1e-6 && (delta[1] + 0.3).abs() < 1e-6 && delta[2].abs() < 1e-6,
            "dy down at yaw0 must be -Y: {delta:?}"
        );
        let delta = drag_translation_delta(0.0, 0.0, -30.0, 0.0, k);
        assert!((delta[0] + 0.3).abs() < 1e-6, "dx left at yaw0: {delta:?}");

        // Yaw +90°: camera right (q * +X) points along -Z, so a
        // rightward drag moves the mesh along -Z (dominant axis);
        // camera up stays +Y, so drag down still moves -Y.
        let yaw90 = core::f32::consts::FRAC_PI_2;
        let delta = drag_translation_delta(yaw90, 0.0, 30.0, 0.0, k);
        assert!(delta[2] < -0.29, "dx at yaw90 dominant -Z: {delta:?}");
        assert!(
            delta[2].abs() > delta[0].abs() && delta[2].abs() > delta[1].abs(),
            "dx at yaw90 dominant axis: {delta:?}"
        );
        let delta = drag_translation_delta(yaw90, 0.0, 0.0, 30.0, k);
        assert!(
            (delta[1] + 0.3).abs() < 1e-5,
            "dy at yaw90 still -Y: {delta:?}"
        );
    }

    #[test]
    fn viewport_world_per_pixel_extent_and_fallback() {
        // Synthetic extent-1 mesh under an identity mesh node:
        // 1.0 / 300 (the loaded `scene` is the same value
        // `viewport_world_per_pixel` reads through `loaded`).
        let loaded = synthetic_loaded([5.0, 0.0, 0.0]);
        let wpp = viewport_world_per_pixel(&loaded, &loaded.scene);
        assert!(
            (wpp - 1.0 / 300.0).abs() < 1e-9,
            "extent 1 / 300, got {wpp}"
        );
        // Zero-extent (degenerate bounds) mesh: documented 0.01.
        let zero = loaded_with(
            vec![trs_node(
                "only-node",
                [0.0; 3],
                [0.0, 0.0, 0.0, 1.0],
                [1.0; 3],
                Some(0),
                Vec::new(),
            )],
            cube_mesh_with_bounds([1.0, 1.0, 1.0], [1.0, 1.0, 1.0]),
        );
        assert_eq!(
            viewport_world_per_pixel(&zero, &zero.scene),
            VIEWPORT_WORLD_PER_PIXEL_FALLBACK
        );
        assert_eq!(VIEWPORT_WORLD_PER_PIXEL_FALLBACK, 0.01);
        // Empty mesh: world_bounds is documented zeros -> fallback.
        let empty = loaded_with(
            vec![trs_node(
                "only-node",
                [0.0; 3],
                [0.0, 0.0, 0.0, 1.0],
                [1.0; 3],
                Some(0),
                Vec::new(),
            )],
            MeshData::default(),
        );
        assert_eq!(
            viewport_world_per_pixel(&empty, &empty.scene),
            VIEWPORT_WORLD_PER_PIXEL_FALLBACK
        );
    }

    #[test]
    fn apply_viewport_drag_accumulates_and_finish_records_one_entry() {
        // The public wrapper takes `scene` as a separate value
        // (safe callers cannot borrow `loaded.scene` mutably while
        // borrowing `loaded` — see its borrow note; the Viewport
        // tab uses the shared core), so this test clones the
        // synthetic scene and applies/finishes against the clone.
        let loaded = synthetic_loaded([1.0, 2.0, 3.0]);
        let mut scene = loaded.scene.clone();
        let mut state = test_editor_state();
        state.yaw = 0.0;
        state.pitch = 0.0;
        assert_eq!(state.viewport_drag, None);

        // First frame creates the session from the current
        // translation and applies +30pt right (30 * 1/300 = +0.1 X
        // at yaw/pitch 0 with the extent-1 synthetic mesh).
        assert!(apply_viewport_drag(
            &mut state, &mut scene, &loaded, false, 30.0, 0.0
        ));
        assert_eq!(
            state.viewport_drag,
            Some(ViewportDragSession {
                node: 0,
                before: [1.0, 2.0, 3.0],
                // World-space accumulation (post-refactor): the
                // incremental camera-plane delta for +30pt at
                // yaw/pitch 0 with the extent-1 synthetic mesh
                // (wpp = 1/300), computed exactly as the core did.
                acc_delta: drag_translation_delta(0.0, 0.0, 30.0, 0.0, 1.0 / 300.0),
                kind: SessionKind::Translate { from_gizmo: false },
            })
        );
        let t = scene.nodes[0].translation;
        assert!(
            (t[0] - 1.1).abs() < 1e-6 && (t[1] - 2.0).abs() < 1e-6 && (t[2] - 3.0).abs() < 1e-6,
            "{t:?}"
        );
        assert_eq!(state.journal.undo_depth(), 0, "nothing mid-drag");

        // Second frame accumulates: +30pt down -> -0.1 Y.
        assert!(apply_viewport_drag(
            &mut state, &mut scene, &loaded, false, 0.0, 30.0
        ));
        let t = scene.nodes[0].translation;
        assert!(
            (t[0] - 1.1).abs() < 1e-6 && (t[1] - 1.9).abs() < 1e-6 && (t[2] - 3.0).abs() < 1e-6,
            "{t:?}"
        );
        assert_eq!(state.journal.undo_depth(), 0, "nothing mid-drag");

        // Finish executes exactly one entry with exact
        // before/after (pinned via the undo/redo roundtrip).
        let after_drag = scene.nodes[0].translation;
        let mut doc = doc_with_scene(&loaded, &scene);
        assert!(finish_viewport_drag(&mut state, &mut doc));
        assert_eq!(state.viewport_drag, None);
        assert_eq!(state.journal.undo_depth(), 1);
        assert_eq!(
            doc.loaded.as_ref().expect("doc").scene.nodes[0].translation,
            after_drag
        );
        // The entry undoes through the ordinary journal path.
        assert!(state.apply_undo(&mut doc));
        assert_eq!(
            doc.loaded.as_ref().expect("doc").scene.nodes[0].translation,
            [1.0, 2.0, 3.0]
        );
        assert!(state.apply_redo(&mut doc));
        assert_eq!(
            doc.loaded.as_ref().expect("doc").scene.nodes[0].translation,
            after_drag
        );
    }

    #[test]
    fn apply_viewport_drag_freezes_camera_target_and_finish_keeps_it() {
        // Synthetic mesh node at x=5 (extent-1 bounds 4.5..=5.5):
        // the first drag call freezes the pre-drag static bounds
        // centre (5, 0, 0) exactly (the `.scene` clone pattern of
        // the accumulates test above).
        let loaded = synthetic_loaded([5.0, 0.0, 0.0]);
        let mut scene = loaded.scene.clone();
        let mut state = test_editor_state();
        state.yaw = 0.0;
        state.pitch = 0.0;
        assert_eq!(state.camera_target, None);

        assert!(apply_viewport_drag(
            &mut state, &mut scene, &loaded, false, 30.0, 0.0
        ));
        assert_eq!(state.camera_target, Some([5.0, 0.0, 0.0]));

        // Mid-drag calls never re-freeze the (moved) centre.
        assert!(apply_viewport_drag(
            &mut state, &mut scene, &loaded, false, 0.0, 30.0
        ));
        assert_eq!(state.camera_target, Some([5.0, 0.0, 0.0]));

        // Finish keeps the target (mesh stays visibly offset).
        assert!(finish_viewport_drag(
            &mut state,
            &mut doc_with_scene(&loaded, &scene)
        ));
        assert_eq!(state.camera_target, Some([5.0, 0.0, 0.0]));

        // A later drag session preserves the frozen centre
        // instead of re-centring to the moved bounds (5.1, -0.1, 0)
        // at its first frame — cumulative edits stay visible
        // until a reset/replace clear rule fires.
        assert!(apply_viewport_drag(
            &mut state, &mut scene, &loaded, false, 30.0, 0.0
        ));
        assert_eq!(state.camera_target, Some([5.0, 0.0, 0.0]));
        assert!(finish_viewport_drag(
            &mut state,
            &mut doc_with_scene(&loaded, &scene)
        ));
        assert_eq!(state.camera_target, Some([5.0, 0.0, 0.0]));

        // Real Box fixture: bounds ±0.5 at the origin, so the
        // frozen centre is ~(0, 0, 0).
        let box_loaded = load_scene(&box_glb_path()).expect("real Box.glb must load");
        let mut box_scene = box_loaded.scene.clone();
        let mut box_state = test_editor_state();
        box_state.yaw = 0.0;
        box_state.pitch = 0.0;
        assert!(apply_viewport_drag(
            &mut box_state,
            &mut box_scene,
            &box_loaded,
            false,
            30.0,
            0.0
        ));
        let target = box_state.camera_target.expect("Box drag must freeze");
        for component in target {
            assert!(component.abs() < 1e-6, "Box frozen centre {target:?}");
        }
    }

    #[test]
    fn apply_viewport_drag_no_change_missing_node_and_pie_guards() {
        let loaded = synthetic_loaded([1.0, 2.0, 3.0]);
        let mut scene = loaded.scene.clone();
        let mut state = test_editor_state();
        state.yaw = 0.0;
        state.pitch = 0.0;

        // Zero drag: session created, translation bit-identical,
        // finish records nothing.
        assert!(apply_viewport_drag(
            &mut state, &mut scene, &loaded, false, 0.0, 0.0
        ));
        assert_eq!(scene.nodes[0].translation, [1.0, 2.0, 3.0]);
        // Even a zero drag creates the session, so it freezes the
        // fit centre at the pre-drag bounds centre (1, 2, 3)+centre.
        assert_eq!(state.camera_target, Some([1.0, 2.0, 3.0]));
        assert!(!finish_viewport_drag(
            &mut state,
            &mut doc_with_scene(&loaded, &scene)
        ));
        assert_eq!(state.viewport_drag, None);
        assert_eq!(state.journal.undo_depth(), 0);
        // Finish without a session: false, no-op.
        assert!(!finish_viewport_drag(
            &mut state,
            &mut doc_with_scene(&loaded, &scene)
        ));

        // PIE active (factored bool param): ignored entirely,
        // including the freeze (target untouched).
        assert!(!apply_viewport_drag(
            &mut state, &mut scene, &loaded, true, 30.0, 30.0
        ));
        assert_eq!(state.camera_target, Some([1.0, 2.0, 3.0]));
        assert_eq!(state.viewport_drag, None);
        assert_eq!(scene.nodes[0].translation, [1.0, 2.0, 3.0]);
        assert_eq!(state.journal.undo_depth(), 0);

        // No node references the mesh: false no-op.
        let orphan = loaded_with(
            vec![trs_node(
                "plain",
                [7.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [1.0; 3],
                None,
                Vec::new(),
            )],
            cube_mesh_with_bounds([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]),
        );
        let mut orphan_scene = orphan.scene.clone();
        assert!(!apply_viewport_drag(
            &mut state,
            &mut orphan_scene,
            &orphan,
            false,
            30.0,
            0.0
        ));
        assert_eq!(state.viewport_drag, None);
        assert_eq!(orphan_scene.nodes[0].translation, [7.0, 0.0, 0.0]);

        // Session node out of range for the target scene: the
        // shared core clears the stale session and refuses.
        state.viewport_drag = Some(ViewportDragSession {
            node: 99,
            before: [0.0; 3],
            acc_delta: [0.0; 3],
            kind: SessionKind::Translate { from_gizmo: false },
        });
        assert!(!apply_viewport_drag_scaled(
            &mut state,
            &mut scene,
            Some(99),
            0.01,
            None,
            false,
            1.0,
            0.0,
        ));
        assert_eq!(state.viewport_drag, None);
        assert!(!finish_viewport_drag(
            &mut state,
            &mut doc_with_scene(&loaded, &scene)
        ));
    }

    #[test]
    fn project_to_screen_synthetic_mvp_origin_center_axes_and_behind() {
        // Scale-2 identity-ish MVP (w = 1): world origin maps to
        // the rect centre, +X to screen right, +Y to screen UP
        // (smaller egui y) — the documented orientation assumption.
        let mvp = Mat4::from_cols_array(&[
            2.0, 0.0, 0.0, 0.0, //
            0.0, 2.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0,
        ]);
        let rect = egui::Rect::from_min_size(egui::pos2(10.0, 20.0), egui::vec2(480.0, 360.0));
        assert_eq!(
            project_to_screen(&mvp, [0.0, 0.0, 0.0], rect),
            Some(egui::pos2(250.0, 200.0))
        );
        assert_eq!(
            project_to_screen(&mvp, [0.25, 0.0, 0.0], rect),
            Some(egui::pos2(370.0, 200.0))
        );
        assert_eq!(
            project_to_screen(&mvp, [0.0, 0.25, 0.0], rect),
            Some(egui::pos2(250.0, 110.0))
        );
        // Behind: w = 1 - z here (col2 carries -1 into w), so
        // z = 2 gives w = -1 <= 0 -> None; z = 0.5 (w = 0.5) is in
        // front and projects.
        let behind_mvp = Mat4::from_cols_array(&[
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, -1.0, //
            0.0, 0.0, 0.0, 1.0,
        ]);
        assert_eq!(project_to_screen(&behind_mvp, [0.0, 0.0, 2.0], rect), None);
        assert!(project_to_screen(&behind_mvp, [0.0, 0.0, 0.5], rect).is_some());
        // Exactly on the camera plane (w = 0) is also None.
        assert_eq!(project_to_screen(&behind_mvp, [0.0, 0.0, 1.0], rect), None);
    }

    #[test]
    fn project_to_screen_real_viewport_mvp_box_axes_and_behind() {
        // Real Box fit at yaw/pitch 0: the centred origin projects
        // to the rect centre, +X world to screen right, +Y world
        // to screen up, and a point behind the camera (world
        // z = +10, camera looks down -Z from z = +2.4 in view
        // space) returns None.
        let loaded = load_scene(&box_glb_path()).expect("real Box.glb must load");
        let mvp = viewport_mvp(&loaded.scene, &loaded, None, 0.0, 0.0, 480.0 / 360.0);
        let rect = egui::Rect::from_min_size(egui::pos2(10.0, 20.0), egui::vec2(480.0, 360.0));
        let centre = project_to_screen(&mvp, [0.0, 0.0, 0.0], rect).expect("origin in front");
        assert!(
            (centre.x - 250.0).abs() < 1e-3 && (centre.y - 200.0).abs() < 1e-3,
            "origin must project to the centre, got {centre:?}"
        );
        let plus_x = project_to_screen(&mvp, [0.1, 0.0, 0.0], rect).expect("+X point in front");
        assert!(plus_x.x > centre.x, "+X must go right: {plus_x:?}");
        let plus_y = project_to_screen(&mvp, [0.0, 0.1, 0.0], rect).expect("+Y point in front");
        assert!(plus_y.y < centre.y, "+Y must go up (smaller y): {plus_y:?}");
        assert_eq!(project_to_screen(&mvp, [0.0, 0.0, 10.0], rect), None);
    }

    #[test]
    fn gizmo_axis_at_hits_nearest_endpoint_and_tolerance() {
        let origin = egui::pos2(100.0, 100.0);
        let tips = [
            egui::pos2(200.0, 100.0), // X: right
            egui::pos2(100.0, 20.0),  // Y: up
            egui::pos2(170.0, 170.0), // Z: diagonal
        ];
        // On the X segment (4pt below it, within tolerance).
        assert_eq!(
            gizmo_axis_at(origin, tips, egui::pos2(150.0, 104.0), 6.0),
            Some(0)
        );
        // On the Y segment.
        assert_eq!(
            gizmo_axis_at(origin, tips, egui::pos2(104.0, 50.0), 6.0),
            Some(1)
        );
        // Endpoint hit (projection clamped to the tip).
        assert_eq!(
            gizmo_axis_at(origin, tips, egui::pos2(202.0, 100.0), 6.0),
            Some(0)
        );
        // Nearest wins near the shared origin: (103, 100) is ON
        // the X segment (distance 0) but 3pt from Y, ~2.1pt from Z.
        assert_eq!(
            gizmo_axis_at(origin, tips, egui::pos2(103.0, 100.0), 6.0),
            Some(0)
        );
        // Beyond tolerance of every axis.
        assert_eq!(
            gizmo_axis_at(origin, tips, egui::pos2(40.0, 180.0), 6.0),
            None
        );
        // Zero tolerance still hits a point exactly on an axis.
        assert_eq!(
            gizmo_axis_at(origin, tips, egui::pos2(150.0, 100.0), 0.0),
            Some(0)
        );
        // axis_screen_dir: normalized, and None for zero-length.
        let dir = axis_screen_dir(origin, tips[0]).expect("nonzero segment");
        assert!((dir - egui::vec2(1.0, 0.0)).length() < 1e-6, "{dir:?}");
        assert_eq!(axis_screen_dir(origin, origin), None);
        let diag =
            axis_screen_dir(egui::pos2(0.0, 0.0), egui::pos2(3.0, 4.0)).expect("3-4-5 segment");
        assert!(
            (diag - egui::vec2(0.6, 0.8)).length() < 1e-6,
            "expected (0.6, 0.8), got {diag:?}"
        );
    }

    #[test]
    fn viewport_drag_mode_precedence_table() {
        // Gizmo beats everything; Shift splits gizmo into
        // Rotate; Alt beats orbit; plain/Shift-alone = orbit.
        // (PIE reaches only Orbit: callers pass gizmo_active =
        // false and alt && !pie_active there — see the fn docs.)
        assert_eq!(
            viewport_drag_mode(false, false, false),
            ViewportDragMode::Orbit
        );
        assert_eq!(
            viewport_drag_mode(false, true, false),
            ViewportDragMode::Orbit,
            "Shift alone (no gizmo) must not rotate"
        );
        assert_eq!(
            viewport_drag_mode(true, false, false),
            ViewportDragMode::Translate
        );
        assert_eq!(
            viewport_drag_mode(true, true, false),
            ViewportDragMode::Translate,
            "Alt+drag stays translate without a gizmo axis"
        );
        assert_eq!(
            viewport_drag_mode(false, false, true),
            ViewportDragMode::Gizmo
        );
        assert_eq!(
            viewport_drag_mode(true, false, true),
            ViewportDragMode::Gizmo,
            "gizmo translate beats Alt+drag"
        );
        assert_eq!(
            viewport_drag_mode(false, true, true),
            ViewportDragMode::Rotate
        );
        assert_eq!(
            viewport_drag_mode(true, true, true),
            ViewportDragMode::Rotate,
            "gizmo+shift beats Alt+drag"
        );
    }

    #[test]
    fn rotation_delta_for_pointer_signs_singularity_and_wrap() {
        // Pins the documented convention (see the fn docs): the
        // y-up CCW pointer sweep is positive before the axis
        // flip `m` (dominant in-plane component of the axis
        // screen direction, y-up). Origin at (100, 100); radius
        // 40pt in every case (well outside the 4pt singularity).
        let origin = egui::pos2(100.0, 100.0);
        let east = egui::pos2(140.0, 100.0);
        let north = egui::pos2(100.0, 60.0); // egui -y = screen up
        let south = egui::pos2(100.0, 140.0); // egui +y = screen down
        let west = egui::pos2(60.0, 100.0);
        let half_pi = core::f32::consts::FRAC_PI_2;
        let right = egui::vec2(1.0, 0.0);
        let left = egui::vec2(-1.0, 0.0);
        let up_egui = egui::vec2(0.0, -1.0);
        let down_egui = egui::vec2(0.0, 1.0);

        // Axis screen-right (+X at yaw/pitch 0): CCW (east ->
        // north) is POSITIVE about +X; CW (east -> south) is
        // negative.
        let ccw = rotation_delta_for_pointer(origin, east, north, right);
        assert!((ccw - half_pi).abs() < 1e-6, "CCW about +X: {ccw}");
        let cw = rotation_delta_for_pointer(origin, east, south, right);
        assert!((cw + half_pi).abs() < 1e-6, "CW about +X: {cw}");

        // Axis screen-left (world +X at yaw 180°): the SAME
        // pointer sweeps give the opposite signed rotation
        // about world +X (self-consistency under axis flip).
        let north_left_axis = rotation_delta_for_pointer(origin, east, north, left);
        assert!(
            (north_left_axis + half_pi).abs() < 1e-6,
            "CCW about left-pointing +X: {north_left_axis}"
        );
        let south_left_axis = rotation_delta_for_pointer(origin, east, south, left);
        assert!(
            (south_left_axis - half_pi).abs() < 1e-6,
            "CW about left-pointing +X: {south_left_axis}"
        );
        assert!(
            (south_left_axis.abs() - cw.abs()).abs() < 1e-6
                && south_left_axis.signum() != cw.signum(),
            "flip must invert, not just change magnitude"
        );

        // Axis screen-up (+Y at yaw/pitch 0; egui dir (0, -1)):
        // north -> east is CW in y-up terms (delta_egui = +π/2),
        // so it is negative about +Y; the down-pointing axis
        // inverts it.
        let cw_up = rotation_delta_for_pointer(origin, north, east, up_egui);
        assert!((cw_up + half_pi).abs() < 1e-6, "CW about +Y: {cw_up}");
        let cw_down = rotation_delta_for_pointer(origin, north, east, down_egui);
        assert!(
            (cw_down - half_pi).abs() < 1e-6,
            "CW about down-pointing +Y: {cw_down}"
        );

        // Continuing CCW west-ward accumulates the same sign.
        let ccw2 = rotation_delta_for_pointer(origin, north, west, right);
        assert!((ccw2 - half_pi).abs() < 1e-6, "north->west CCW: {ccw2}");

        // Zero direction: documented +1 fallback (view-aligned
        // axis; the apply core's facing correction decides).
        let zero_dir = rotation_delta_for_pointer(origin, east, north, egui::Vec2::ZERO);
        assert!(
            (zero_dir - half_pi).abs() < 1e-6,
            "zero dir fallback: {zero_dir}"
        );

        // Singularity: either endpoint inside 4pt of the origin
        // (or exactly on it) yields exactly 0.0.
        let near = egui::pos2(102.0, 100.0);
        assert_eq!(rotation_delta_for_pointer(origin, east, near, right), 0.0);
        assert_eq!(rotation_delta_for_pointer(origin, near, north, right), 0.0);
        assert_eq!(rotation_delta_for_pointer(origin, east, origin, right), 0.0);
        // Non-finite positions yield 0.0, never NaN.
        let nan_pos = egui::pos2(f32::NAN, 100.0);
        assert_eq!(
            rotation_delta_for_pointer(origin, east, nan_pos, right),
            0.0
        );

        // Seam wrap: crossing the ±π egui-angle seam (west,
        // slightly below -> slightly above) is a small step,
        // not a ~2π jump. prev angle ≈ π - 0.1, curr ≈ -π + 0.1
        // in egui coords, so delta_egui ≈ +0.2 (wrapped) and the
        // result is ≈ -0.2 for a right-pointing axis.
        let seam_prev = egui::pos2(60.0, 104.0);
        let seam_curr = egui::pos2(60.0, 96.0);
        let seam = rotation_delta_for_pointer(origin, seam_prev, seam_curr, right);
        assert!(
            seam < 0.0 && seam > -0.3,
            "seam step must be small and negative here: {seam}"
        );
    }

    #[test]
    fn axis_facing_sign_table() {
        // Pins the dominant-camera-component rule (see the fn
        // docs): a_cam = q * axis with q = YXZ(yaw, pitch, 0);
        // components are (right, up, toward-viewer).
        let pi = core::f32::consts::PI;
        let half_pi = core::f32::consts::FRAC_PI_2;
        // Identity orbit: +X/+Y/+Z (toward) are +, negatives -.
        assert_eq!(axis_facing_sign([1.0, 0.0, 0.0], 0.0, 0.0), 1.0);
        assert_eq!(axis_facing_sign([0.0, 1.0, 0.0], 0.0, 0.0), 1.0);
        assert_eq!(axis_facing_sign([0.0, 0.0, 1.0], 0.0, 0.0), 1.0);
        assert_eq!(axis_facing_sign([-1.0, 0.0, 0.0], 0.0, 0.0), -1.0);
        assert_eq!(axis_facing_sign([0.0, -1.0, 0.0], 0.0, 0.0), -1.0);
        assert_eq!(axis_facing_sign([0.0, 0.0, -1.0], 0.0, 0.0), -1.0);
        // Yaw 180°: world +X points screen-left (-), world +Z
        // points away from the viewer (-), +Y still up (+).
        assert_eq!(axis_facing_sign([1.0, 0.0, 0.0], pi, 0.0), -1.0);
        assert_eq!(axis_facing_sign([0.0, 0.0, 1.0], pi, 0.0), -1.0);
        assert_eq!(axis_facing_sign([0.0, 1.0, 0.0], pi, 0.0), 1.0);
        // Yaw +90°: q*(+X) = -Z cam (away, dominant) => -;
        // q*(+Z) = +X cam (right, dominant) => +.
        assert_eq!(axis_facing_sign([1.0, 0.0, 0.0], half_pi, 0.0), -1.0);
        assert_eq!(axis_facing_sign([0.0, 0.0, 1.0], half_pi, 0.0), 1.0);
        // Pitch +90°: q*(+Y) = +Z cam (toward) => +;
        // q*(+Z) = -Y cam (down, dominant) => -.
        assert_eq!(axis_facing_sign([0.0, 1.0, 0.0], 0.0, half_pi), 1.0);
        assert_eq!(axis_facing_sign([0.0, 0.0, 1.0], 0.0, half_pi), -1.0);
        // Negating the axis negates the sign (identity + yaw90).
        assert_eq!(
            axis_facing_sign([-1.0, 0.0, 0.0], half_pi, 0.0),
            -axis_facing_sign([1.0, 0.0, 0.0], half_pi, 0.0)
        );
        // Degenerate inputs: documented +1 fallback, never NaN.
        assert_eq!(axis_facing_sign([0.0; 3], 0.0, 0.0), 1.0);
        assert_eq!(axis_facing_sign([f32::NAN, 0.0, 0.0], 0.0, 0.0), 1.0);
        assert_eq!(axis_facing_sign([1.0, 0.0, 0.0], f32::NAN, 0.0), 1.0);
    }

    #[test]
    #[allow(clippy::too_many_lines)] // scripted multi-frame sequence; the Scale panic arm tipped it over 100
    fn gizmo_rotate_core_apply_and_finish_records_once_roundtrip() {
        // Shift+drag core at yaw/pitch 0 on the +X axis: press
        // east of the origin (session creation, zero delta),
        // sweep CCW to north (+90° about +X by the documented
        // convention), then to west (+180° total). Rotation is
        // recomputed from before_quat each frame; translation
        // stays bit-identical; finishing records exactly one
        // editor.set_rotation entry whose undo/redo roundtrip
        // restores the exact quaternions.
        let loaded = synthetic_loaded([1.0, 2.0, 3.0]);
        let mut scene = loaded.scene.clone();
        let mut state = test_editor_state();
        let origin = egui::pos2(100.0, 100.0);
        let east = egui::pos2(140.0, 100.0);
        let north = egui::pos2(100.0, 60.0);
        let west = egui::pos2(60.0, 100.0);
        let right = egui::vec2(1.0, 0.0);
        let apply = |state: &mut EditorState, scene: &mut CanonicalScene, curr: egui::Pos2| {
            apply_rotation_delta_core(
                state,
                scene,
                Some(0),
                None,
                false,
                0,
                origin,
                curr,
                right,
                0.0,
                0.0,
            )
        };

        // Creation frame: east press captures before_quat and
        // contributes no rotation.
        assert!(apply(&mut state, &mut scene, east));
        let session = state.viewport_drag.expect("rotate session must exist");
        match session.kind {
            SessionKind::Rotate {
                axis,
                before_quat,
                acc_angle,
                ..
            } => {
                assert_eq!(axis, 0);
                assert_eq!(before_quat, [0.0, 0.0, 0.0, 1.0]);
                assert_eq!(acc_angle, 0.0, "creation frame must not rotate");
            }
            SessionKind::Translate { .. } | SessionKind::Scale { .. } => {
                panic!("expected a rotate session")
            }
        }
        assert_eq!(scene.nodes[0].rotation_xyzw, [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(state.journal.undo_depth(), 0, "nothing mid-drag");

        // CCW to north: +90° about +X =>
        // [sin45, 0, 0, cos45].
        assert!(apply(&mut state, &mut scene, north));
        let s = core::f32::consts::FRAC_1_SQRT_2;
        let q90 = scene.nodes[0].rotation_xyzw;
        assert!(
            (q90[0] - s).abs() < 1e-6
                && q90[1].abs() < 1e-6
                && q90[2].abs() < 1e-6
                && (q90[3] - s).abs() < 1e-6,
            "+90° about X expected, got {q90:?}"
        );
        assert_eq!(state.journal.undo_depth(), 0, "nothing mid-drag");

        // CCW to west: +180° total => [1, 0, 0, 0].
        assert!(apply(&mut state, &mut scene, west));
        let q180 = scene.nodes[0].rotation_xyzw;
        assert!(
            (q180[0] - 1.0).abs() < 1e-6 && q180[1].abs() < 1e-6 && q180[3].abs() < 1e-6,
            "+180° about X expected, got {q180:?}"
        );
        // Translation bit-identical throughout; acc_angle = π.
        assert_eq!(
            scene.nodes[0].translation.map(f32::to_bits),
            [1.0_f32, 2.0, 3.0].map(f32::to_bits),
            "rotation must not write translation"
        );
        match state.viewport_drag.expect("session").kind {
            SessionKind::Rotate { acc_angle, .. } => {
                assert!(
                    (acc_angle - core::f32::consts::PI).abs() < 1e-5,
                    "accumulated angle π expected, got {acc_angle}"
                );
            }
            SessionKind::Translate { .. } | SessionKind::Scale { .. } => {
                panic!("expected a rotate session")
            }
        }

        // Finish records exactly one entry; undo restores the
        // identity quaternion exactly, redo the +180° one.
        let mut doc = doc_with_scene(&loaded, &scene);
        assert!(finish_viewport_drag(&mut state, &mut doc));
        assert_eq!(state.viewport_drag, None);
        assert_eq!(state.journal.undo_depth(), 1);
        assert_eq!(
            doc.loaded.as_ref().expect("doc").scene.nodes[0].rotation_xyzw,
            q180
        );
        assert!(state.apply_undo(&mut doc));
        assert_eq!(
            doc.loaded.as_ref().expect("doc").scene.nodes[0].rotation_xyzw,
            [0.0, 0.0, 0.0, 1.0]
        );
        assert!(state.apply_redo(&mut doc));
        assert_eq!(
            doc.loaded.as_ref().expect("doc").scene.nodes[0].rotation_xyzw,
            q180
        );

        // Net-zero rotate (press east, stay east): finish
        // records nothing.
        let mut state2 = test_editor_state();
        let mut scene2 = loaded.scene.clone();
        assert!(apply(&mut state2, &mut scene2, east));
        assert!(apply(&mut state2, &mut scene2, east));
        assert!(!finish_viewport_drag(
            &mut state2,
            &mut doc_with_scene(&loaded, &scene2)
        ));
        assert_eq!(state2.journal.undo_depth(), 0);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn gizmo_rotate_pie_guard_mode_lock_and_bad_axis() {
        // PIE guard mirrors translate: ignored entirely (no
        // session, quaternion untouched, no freeze).
        let loaded = synthetic_loaded([1.0, 2.0, 3.0]);
        let mut scene = loaded.scene.clone();
        let mut state = test_editor_state();
        let origin = egui::pos2(100.0, 100.0);
        let east = egui::pos2(140.0, 100.0);
        let north = egui::pos2(100.0, 60.0);
        assert!(!apply_rotation_delta_core(
            &mut state,
            &mut scene,
            Some(0),
            Some([1.0, 2.0, 3.0]),
            true,
            0,
            origin,
            east,
            egui::vec2(1.0, 0.0),
            0.0,
            0.0,
        ));
        assert_eq!(state.viewport_drag, None);
        assert_eq!(state.camera_target, None, "PIE must not freeze");
        assert_eq!(scene.nodes[0].rotation_xyzw, [0.0, 0.0, 0.0, 1.0]);

        // Out-of-range axis: refused, no session.
        assert!(!apply_rotation_delta_core(
            &mut state,
            &mut scene,
            Some(0),
            None,
            false,
            3,
            origin,
            east,
            egui::vec2(1.0, 0.0),
            0.0,
            0.0,
        ));
        assert_eq!(state.viewport_drag, None);

        // No mesh node: refused, no session.
        assert!(!apply_rotation_delta_core(
            &mut state,
            &mut scene,
            None,
            None,
            false,
            0,
            origin,
            east,
            egui::vec2(1.0, 0.0),
            0.0,
            0.0,
        ));
        assert_eq!(state.viewport_drag, None);

        // Mode lock, both directions: a translate session
        // refuses rotate applies (and vice versa), untouched.
        assert!(apply_translation_delta_core(
            &mut state,
            &mut scene,
            Some(0),
            None,
            false,
            [0.1, 0.0, 0.0],
            true,
        ));
        let translate_session = state.viewport_drag;
        assert!(!apply_rotation_delta_core(
            &mut state,
            &mut scene,
            Some(0),
            None,
            false,
            0,
            origin,
            north,
            egui::vec2(1.0, 0.0),
            0.0,
            0.0,
        ));
        assert_eq!(state.viewport_drag, translate_session);
        assert_eq!(scene.nodes[0].rotation_xyzw, [0.0, 0.0, 0.0, 1.0]);

        let mut state2 = test_editor_state();
        let mut scene2 = loaded.scene.clone();
        assert!(apply_rotation_delta_core(
            &mut state2,
            &mut scene2,
            Some(0),
            None,
            false,
            0,
            origin,
            east,
            egui::vec2(1.0, 0.0),
            0.0,
            0.0,
        ));
        let rotate_session = state2.viewport_drag;
        assert!(!apply_translation_delta_core(
            &mut state2,
            &mut scene2,
            Some(0),
            None,
            false,
            [0.1, 0.0, 0.0],
            true,
        ));
        assert_eq!(state2.viewport_drag, rotate_session);
        assert_eq!(scene2.nodes[0].translation, [1.0, 2.0, 3.0]);

        // A rotate apply for a DIFFERENT axis also refuses
        // (axis latched at creation).
        assert!(!apply_rotation_delta_core(
            &mut state2,
            &mut scene2,
            Some(0),
            None,
            false,
            1,
            origin,
            north,
            egui::vec2(0.0, -1.0),
            0.0,
            0.0,
        ));
        assert_eq!(state2.viewport_drag, rotate_session);
    }

    #[test]
    fn gizmo_core_axis_locked_translation_records_x_only() {
        // Two axis-locked core applies along +X only: the finished
        // journal entry moves X and leaves Y/Z bit-identical, and
        // the session is a gizmo translate session.
        let loaded = synthetic_loaded([1.0, 2.0, 3.0]);
        let mut scene = loaded.scene.clone();
        let mut state = test_editor_state();
        assert!(apply_translation_delta_core(
            &mut state,
            &mut scene,
            Some(0),
            None,
            false,
            [0.3, 0.0, 0.0],
            true,
        ));
        assert!(apply_translation_delta_core(
            &mut state,
            &mut scene,
            Some(0),
            None,
            false,
            [0.2, 0.0, 0.0],
            true,
        ));
        let session = state.viewport_drag.expect("gizmo session must exist");
        assert_eq!(
            session.kind,
            SessionKind::Translate { from_gizmo: true },
            "core must mark gizmo sessions"
        );
        assert!(
            (session.acc_delta[0] - 0.5).abs() < 1e-6
                && session.acc_delta[1] == 0.0
                && session.acc_delta[2] == 0.0,
            "accumulated delta must be X-only, got {:?}",
            session.acc_delta
        );
        let mutated = scene.nodes[0].translation;
        assert!((mutated[0] - 1.5).abs() < 1e-6, "{mutated:?}");
        assert_eq!(mutated[1].to_bits(), 2.0f32.to_bits());
        assert_eq!(mutated[2].to_bits(), 3.0f32.to_bits());

        let mut doc = doc_with_scene(&loaded, &scene);
        assert!(finish_viewport_drag(&mut state, &mut doc));
        assert_eq!(state.journal.undo_depth(), 1);
        let after = doc.loaded.as_ref().expect("doc").scene.nodes[0].translation;
        assert!((after[0] - 1.5).abs() < 1e-6, "{after:?}");
        assert_eq!(after[1].to_bits(), 2.0f32.to_bits(), "Y must be untouched");
        assert_eq!(after[2].to_bits(), 3.0f32.to_bits(), "Z must be untouched");
        // Undo restores the exact pre-drag translation.
        assert!(state.apply_undo(&mut doc));
        assert_eq!(
            doc.loaded.as_ref().expect("doc").scene.nodes[0].translation,
            [1.0, 2.0, 3.0]
        );
    }

    #[test]
    fn gizmo_context_for_primary_draw_uses_fit_mvp_origin_and_clamped_len() {
        // Real Box: origin at its (identity) node origin, axis
        // length 0.35 * extent-1 world bounds = 0.35.
        let loaded = load_scene(&box_glb_path()).expect("real Box.glb must load");
        let draws = viewport_mesh_worlds(
            &loaded.scene,
            &loaded,
            None,
            None,
            0.0,
            DEFAULT_YAW,
            DEFAULT_PITCH,
            480.0 / 360.0,
        );
        let ctx = gizmo_context_for_primary_draw(&loaded, &draws).expect("primary draw");
        let primary = draws
            .iter()
            .find(|draw| draw.mesh_index == loaded.mesh_index)
            .expect("primary draw present");
        // The context carries the FIT-ONLY matrix, not the full
        // MVP: `fit_mvp * world == mvp` (Box's node world is the
        // identity, so here fit and full MVP coincide — the
        // translated-node regression test below separates them).
        assert_eq!(ctx.fit_mvp, primary.fit_mvp);
        assert_eq!(primary.fit_mvp * primary.world, primary.mvp);
        for component in ctx.origin_world {
            assert!(component.abs() < 1e-6, "origin {ctx:?}");
        }
        assert!(
            (ctx.axis_length - GIZMO_AXIS_LENGTH_FRACTION).abs() < 1e-6,
            "extent-1 box axis length must be the fraction itself: {ctx:?}"
        );

        // Degenerate (empty positions -> zero bounds): the length
        // clamps to the floor, and the origin is world col 3.
        let empty = loaded_with(
            vec![trs_node(
                "only-node",
                [0.0; 3],
                [0.0, 0.0, 0.0, 1.0],
                [1.0; 3],
                Some(0),
                Vec::new(),
            )],
            MeshData::default(),
        );
        // Distinct fit-only marker (≠ the stub's full MVP) proves
        // the context propagates `fit_mvp`, not `mvp`.
        let stub_fit = Mat4::from_translation(Vec3::new(7.0, 8.0, 9.0));
        let stub_draw = MeshDraw {
            mesh_index: 0,
            node_index: Some(0),
            world: Mat4::from_translation(Vec3::new(1.0, 2.0, 3.0)),
            mvp: Mat4::IDENTITY,
            fit_mvp: stub_fit,
            skin: None,
            base_color: [1.0; 4],
        };
        let clamped = gizmo_context_for_primary_draw(&empty, std::slice::from_ref(&stub_draw))
            .expect("stub draw");
        assert_eq!(clamped.fit_mvp, stub_fit);
        assert_eq!(clamped.origin_world, [1.0, 2.0, 3.0]);
        assert_eq!(clamped.axis_length, GIZMO_AXIS_MIN_LENGTH);
        // No draws at all -> None.
        assert_eq!(gizmo_context_for_primary_draw(&loaded, &[]), None);
    }

    #[test]
    fn gizmo_fit_mvp_projects_translated_node_origin_once() {
        // Regression (E19): the gizmo context must carry the
        // FIT-ONLY matrix. Feeding world points through the full
        // `fit * world` MVP applies the node world twice; for a
        // node translated to x=5 that flung the projected origin
        // far outside the image rect (identity-world nodes like
        // Box were unaffected, which hid the bug). Here auto-fit
        // centres the union bounds at (5,0,0), so the node origin
        // must land at the image centre (400,300) of an 800x600
        // rect — and the OLD full-MVP projection must not.
        let loaded = synthetic_loaded([5.0, 0.0, 0.0]);
        let draws = viewport_mesh_worlds(
            &loaded.scene,
            &loaded,
            None,
            None,
            0.0,
            0.0,
            0.0,
            480.0 / 360.0,
        );
        assert_eq!(draws.len(), 1);
        let draw = &draws[0];
        assert_eq!(draw.fit_mvp * draw.world, draw.mvp);
        let gizmo = gizmo_context_for_primary_draw(&loaded, &draws)
            .expect("primary draw for translated node");
        assert_eq!(gizmo.fit_mvp, draw.fit_mvp);
        assert_eq!(gizmo.origin_world, [5.0, 0.0, 0.0]);
        let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(800.0, 600.0));
        let new_pos = project_to_screen(&gizmo.fit_mvp, gizmo.origin_world, rect)
            .expect("fit-only origin must be in front of the camera");
        let new_tip_world = [5.0 + gizmo.axis_length, 0.0, 0.0];
        let new_tip = project_to_screen(&gizmo.fit_mvp, new_tip_world, rect)
            .expect("fit-only X tip must be in front of the camera");
        let old_pos = project_to_screen(&draw.mvp, gizmo.origin_world, rect)
            .expect("old double-transformed origin is still in front");
        let old_tip = project_to_screen(&draw.mvp, new_tip_world, rect)
            .expect("old double-transformed tip is still in front");
        assert!(
            rect.contains(new_pos),
            "fit-only origin must land inside the rect: {new_pos:?}"
        );
        assert!(
            (new_pos.x - 400.0).abs() < 1.0 && (new_pos.y - 300.0).abs() < 1.0,
            "auto-fit centres (5,0,0) on the image centre: {new_pos:?}"
        );
        assert!(
            rect.contains(new_tip),
            "fit-only X tip must land inside the rect: {new_tip:?}"
        );
        assert!(
            old_pos.x > rect.max.x,
            "old double-transformed origin must project outside the rect: {old_pos:?}"
        );
        assert!(
            old_tip.x > rect.max.x,
            "old double-transformed X tip must project outside the rect: {old_tip:?}"
        );
    }

    #[test]
    fn mesh_draws_fit_mvp_times_world_equals_mvp_for_every_draw() {
        // Exact composition identity `fit_mvp * world == mvp` for
        // EVERY draw of every batch (translated single mesh,
        // rotated+translated mesh, two offset meshes at ±3, and a
        // PIE batch whose PIE entry's world is the simulated
        // world), with one batch-identical fit matrix per batch.
        let rotated = loaded_with(
            vec![trs_node(
                "rot",
                [5.0, 0.0, 0.0],
                quat_y_90(),
                [1.0; 3],
                Some(0),
                Vec::new(),
            )],
            cube_mesh_with_bounds([-0.5; 3], [0.5; 3]),
        );
        for loaded in [
            synthetic_loaded([5.0, 0.0, 0.0]),
            rotated,
            two_offset_loaded(),
        ] {
            let draws = viewport_mesh_worlds(
                &loaded.scene,
                &loaded,
                None,
                None,
                0.0,
                DEFAULT_YAW,
                DEFAULT_PITCH,
                480.0 / 360.0,
            );
            assert!(!draws.is_empty(), "batch must not be empty");
            for draw in &draws {
                assert_eq!(draw.fit_mvp * draw.world, draw.mvp, "draw {draw:?}");
                assert_eq!(
                    draw.fit_mvp, draws[0].fit_mvp,
                    "fit must be batch-identical"
                );
            }
        }
        // PIE batch (fit over the PIE bounds; the gizmo context
        // derived from it is well-formed but never drawn while
        // PIE is active — see `GizmoContext`).
        let loaded = synthetic_loaded([5.0, 0.0, 0.0]);
        let pie = build_pie(&loaded.scene, &loaded).expect("synthetic PIE world builds");
        let pie_draws = pie_viewport_mesh_draws(
            &loaded.scene,
            &loaded,
            &pie,
            None,
            0.0,
            DEFAULT_YAW,
            DEFAULT_PITCH,
            480.0 / 360.0,
        );
        assert!(!pie_draws.is_empty(), "PIE batch must not be empty");
        for draw in &pie_draws {
            assert_eq!(draw.fit_mvp * draw.world, draw.mvp, "pie draw {draw:?}");
            assert_eq!(draw.fit_mvp, pie_draws[0].fit_mvp);
        }
    }

    #[test]
    fn draw_editor_ui_with_translated_node_gizmo_runs_without_gpu() {
        // Draw-executes proof for the migrated context on a
        // TRANSLATED node (the case the double-apply bug broke):
        // one headless frame with a fake viewport texture id, no
        // pointer input — the overlay path must run, and orbit /
        // journal state must stay untouched.
        let loaded = synthetic_loaded([5.0, 0.0, 0.0]);
        let draws = viewport_mesh_worlds(
            &loaded.scene,
            &loaded,
            None,
            None,
            0.0,
            0.0,
            0.0,
            480.0 / 360.0,
        );
        let gizmo =
            gizmo_context_for_primary_draw(&loaded, &draws).expect("translated primary draw");
        let ctx = egui::Context::default();
        let mut state = test_editor_state();
        state.yaw = 0.0;
        state.pitch = 0.0;
        let mut document = SceneDocument {
            loaded: Some(loaded),
        };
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
                &mut document,
                "Test Adapter (fake) backend=test",
                Some(egui::TextureId::User(999_005)),
                Some(&gizmo),
            );
        });
        assert!(!output.shapes.is_empty(), "expected non-empty shapes");
        output.drop_without_applying_deltas();
        assert_eq!((state.yaw, state.pitch), (0.0, 0.0));
        assert_eq!(state.journal.undo_depth(), 0);
        assert_eq!(state.viewport_drag, None);
    }

    #[test]
    fn draw_editor_ui_with_gizmo_context_runs_without_gpu() {
        // Draw-executes proof (no pointer input): the gizmo
        // overlay path (project + arrows + per-axis interacts)
        // runs headlessly with a fake viewport texture id; a
        // behind-camera origin draws nothing and also cannot
        // panic. Orbit angles and the journal stay untouched.
        let loaded = load_scene(&box_glb_path()).expect("real Box.glb must load");
        // Box's mesh-node world is the identity, so the full
        // viewport MVP and the fit-only matrix coincide here;
        // the field is `fit_mvp` per the projection contract
        // (see `GizmoContext`).
        let fit_mvp = viewport_mvp(
            &loaded.scene,
            &loaded,
            None,
            DEFAULT_YAW,
            DEFAULT_PITCH,
            480.0 / 360.0,
        );
        let gizmo = GizmoContext {
            fit_mvp,
            origin_world: [0.0, 0.0, 0.0],
            axis_length: 0.35,
        };
        let behind = GizmoContext {
            origin_world: [0.0, 0.0, 10.0],
            ..gizmo
        };
        let ctx = egui::Context::default();
        let mut state = test_editor_state();
        let mut document = SceneDocument {
            loaded: Some(loaded),
        };
        for (gizmo_ctx, time) in [(gizmo, 0.0), (behind, 1.0 / 60.0)] {
            let raw_input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(800.0, 600.0),
                )),
                time: Some(time),
                ..Default::default()
            };
            let output = ctx.run_pass(raw_input, |inner_ctx| {
                draw_editor_ui(
                    inner_ctx,
                    &mut state,
                    &mut document,
                    "Test Adapter (fake) backend=test",
                    Some(egui::TextureId::User(999_003)),
                    Some(&gizmo_ctx),
                );
            });
            assert!(!output.shapes.is_empty(), "expected non-empty shapes");
            output.drop_without_applying_deltas();
        }
        assert_eq!(state.yaw, DEFAULT_YAW);
        assert_eq!(state.pitch, DEFAULT_PITCH);
        assert_eq!(state.journal.undo_depth(), 0);
        assert_eq!(state.viewport_drag, None);
    }

    /// One `draw_editor_ui` frame with a (fake, GPU-less) viewport
    /// texture id and the given raw input on an existing context —
    /// multi-frame pointer sequences reuse one `Context`.
    fn draw_frame_with_texture(
        ctx: &egui::Context,
        state: &mut EditorState,
        loaded: &mut Option<LoadedScene>,
        raw_input: egui::RawInput,
    ) {
        // Slot -> document for the frame, back out afterwards (see
        // `draw_one_frame`).
        let mut document = SceneDocument {
            loaded: loaded.take(),
        };
        let output = ctx.run_pass(raw_input, |inner_ctx| {
            draw_editor_ui(
                inner_ctx,
                state,
                &mut document,
                "Test Adapter (fake) backend=test",
                Some(egui::TextureId::User(999_002)),
                None,
            );
        });
        *loaded = document.loaded;
        assert!(!output.shapes.is_empty(), "expected non-empty shapes");
        output.drop_without_applying_deltas();
    }

    /// Like [`draw_frame_with_texture`] but with a gizmo context
    /// (the Shift+drag rotation pointer test); returns the
    /// frame's shapes so the test can locate the drawn gizmo
    /// arrows on screen instead of guessing layout coordinates.
    fn draw_frame_with_gizmo_texture(
        ctx: &egui::Context,
        state: &mut EditorState,
        loaded: &mut Option<LoadedScene>,
        raw_input: egui::RawInput,
        gizmo: &GizmoContext,
    ) -> Vec<egui::Shape> {
        let mut document = SceneDocument {
            loaded: loaded.take(),
        };
        let output = ctx.run_pass(raw_input, |inner_ctx| {
            draw_editor_ui(
                inner_ctx,
                state,
                &mut document,
                "Test Adapter (fake) backend=test",
                Some(egui::TextureId::User(999_004)),
                Some(gizmo),
            );
        });
        *loaded = document.loaded;
        assert!(!output.shapes.is_empty(), "expected non-empty shapes");
        // `FullOutput.shapes` are clipped shapes; the test only
        // needs the inner primitives (arrow positions).
        let shapes: Vec<egui::Shape> = output
            .shapes
            .iter()
            .map(|clipped| clipped.shape.clone())
            .collect();
        output.drop_without_applying_deltas();
        shapes
    }

    fn viewport_raw_input(time: f64, events: Vec<egui::Event>) -> egui::RawInput {
        egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(800.0, 600.0),
            )),
            time: Some(time),
            events,
            ..Default::default()
        }
    }

    #[test]
    fn viewport_alt_pointer_drag_translates_and_journals() {
        // End-to-end headless pointer proof (no window/GPU): egui
        // 0.38 carries Alt in `InputState::modifiers` via
        // `Event::ModifiersChanged` (persisting across frames on
        // one Context), and `Sense::drag` reports `dragged()` from
        // the press frame. The press point (24, 150) is inside the
        // 480x360 viewport image (which starts below the tab's
        // PIE/transport rows in the 800x600 test window and spans
        // most of its height) for the synthetic no-animation
        // scene; a miss would leave yaw/pitch/session untouched
        // and fail the asserts below.
        let press_pos = egui::pos2(24.0, 150.0);
        let moved_pos = egui::pos2(54.0, 150.0); // +30pt right
        let ctx = egui::Context::default();
        let mut loaded_slot = Some(synthetic_loaded([1.0, 2.0, 3.0]));
        let mut state = test_editor_state();
        let (yaw0, pitch0) = (state.yaw, state.pitch);

        // Layout frame (no input) so dock/image rects exist.
        draw_frame_with_texture(
            &ctx,
            &mut state,
            &mut loaded_slot,
            viewport_raw_input(0.0, Vec::new()),
        );
        // Press with Alt held.
        draw_frame_with_texture(
            &ctx,
            &mut state,
            &mut loaded_slot,
            viewport_raw_input(
                1.0 / 60.0,
                vec![
                    egui::Event::ModifiersChanged(egui::Modifiers::ALT),
                    egui::Event::PointerButton {
                        pos: press_pos,
                        button: egui::PointerButton::Primary,
                        pressed: true,
                        modifiers: egui::Modifiers::ALT,
                    },
                ],
            ),
        );
        assert!(
            state.viewport_drag.is_some(),
            "Alt+press on the image must start a viewport drag session"
        );
        assert_eq!(state.journal.undo_depth(), 0, "nothing mid-drag");
        // Move right with Alt still held (modifiers persist).
        draw_frame_with_texture(
            &ctx,
            &mut state,
            &mut loaded_slot,
            viewport_raw_input(2.0 / 60.0, vec![egui::Event::PointerMoved(moved_pos)]),
        );
        let expected_delta = drag_translation_delta(yaw0, pitch0, 30.0, 0.0, 1.0 / 300.0);
        let expected = [
            1.0 + expected_delta[0],
            2.0 + expected_delta[1],
            3.0 + expected_delta[2],
        ];
        let current = loaded_slot.as_ref().expect("slot").scene.nodes[0].translation;
        for (actual, want) in current.iter().zip(expected) {
            assert!(
                (actual - want).abs() < 1e-5,
                "alt-dragged {current:?} vs {expected:?}"
            );
        }
        assert_eq!(
            (state.yaw, state.pitch),
            (yaw0, pitch0),
            "Alt+drag must not orbit"
        );
        assert_eq!(state.journal.undo_depth(), 0, "nothing until release");
        // Release: !dragged finishes the session and journals once.
        draw_frame_with_texture(
            &ctx,
            &mut state,
            &mut loaded_slot,
            viewport_raw_input(
                3.0 / 60.0,
                vec![egui::Event::PointerButton {
                    pos: moved_pos,
                    button: egui::PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::ALT,
                }],
            ),
        );
        assert_eq!(state.viewport_drag, None);
        assert_eq!(state.journal.undo_depth(), 1);
        // The executed entry spans [1, 2, 3] -> the dragged value.
        let mut doc = SceneDocument {
            loaded: loaded_slot.clone(),
        };
        assert!(state.apply_undo(&mut doc));
        assert_eq!(
            doc.loaded.as_ref().expect("doc").scene.nodes[0].translation,
            [1.0, 2.0, 3.0]
        );
        assert!(state.apply_redo(&mut doc));
        let current = doc.loaded.as_ref().expect("doc").scene.nodes[0].translation;
        for (actual, want) in current.iter().zip(expected) {
            assert!(
                (actual - want).abs() < 1e-5,
                "redone {current:?} vs {expected:?}"
            );
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn viewport_gizmo_shift_pointer_drag_rotates_and_journals() {
        // End-to-end headless pointer proof for gizmo rotation
        // (no window/GPU), mirroring the Alt+drag test above:
        // egui 0.38 carries Shift via `Event::ModifiersChanged`
        // (persisting across frames on one Context), and
        // `Sense::drag` reports `dragged()` from the press
        // frame. The gizmo X tip / origin are read back from
        // the layout frame's painted red line segment instead
        // of guessing dock layout coordinates. Pressing the tip
        // with Shift held must latch a Rotate session on axis
        // 0; sweeping the pointer CCW (east tip -> north ->
        // west, y-up) rotates +90°/+180° about world +X by the
        // documented convention — including after Shift is
        // released mid-drag (latched) — while translation bits
        // and yaw/pitch stay untouched; release journals
        // exactly one editor.set_rotation entry.
        let loaded = synthetic_loaded([0.0, 0.0, 0.0]);
        // Identity node world at the origin: full MVP == fit-only
        // matrix here (the E18 pointer behaviour is origin-relative
        // and unchanged by the fit-only migration — see
        // `GizmoContext`); the field name follows the contract.
        let fit_mvp = viewport_mvp(&loaded.scene, &loaded, None, 0.0, 0.0, 480.0 / 360.0);
        let gizmo = GizmoContext {
            fit_mvp,
            origin_world: [0.0, 0.0, 0.0],
            axis_length: 0.35,
        };
        let ctx = egui::Context::default();
        let mut loaded_slot = Some(loaded);
        let mut state = test_editor_state();
        state.yaw = 0.0;
        state.pitch = 0.0;

        // Layout frame: locate the painted X arrow (longest red
        // segment; arrowheads are the short red segments).
        let shapes = draw_frame_with_gizmo_texture(
            &ctx,
            &mut state,
            &mut loaded_slot,
            viewport_raw_input(0.0, Vec::new()),
            &gizmo,
        );
        // (The synthetic node sits at the origin, like the Box
        // fixture the E16 gizmo tests use, so the primary-draw
        // MVP projects its node origin to the image centre.)
        let red = egui::Color32::from_rgb(255, 90, 90);
        let [origin, tip] = shapes
            .iter()
            .filter_map(|shape| match shape {
                egui::Shape::LineSegment { points, stroke } if stroke.color == red => Some(*points),
                _ => None,
            })
            .max_by(|a, b| {
                let la = (a[1] - a[0]).length();
                let lb = (b[1] - b[0]).length();
                la.partial_cmp(&lb).expect("finite segment lengths")
            })
            .expect("gizmo X arrow must be painted");
        let radius = (tip - origin).length();
        assert!(
            tip.x > origin.x && radius > 20.0,
            "X tip must be right of the origin at yaw 0: {origin:?} -> {tip:?}"
        );
        let north_pos = egui::pos2(origin.x, origin.y - radius);
        let west_pos = egui::pos2(origin.x - radius, origin.y);

        // Press the X tip with Shift held: latches Rotate(0).
        draw_frame_with_gizmo_texture(
            &ctx,
            &mut state,
            &mut loaded_slot,
            viewport_raw_input(
                1.0 / 60.0,
                vec![
                    egui::Event::ModifiersChanged(egui::Modifiers::SHIFT),
                    egui::Event::PointerButton {
                        pos: tip,
                        button: egui::PointerButton::Primary,
                        pressed: true,
                        modifiers: egui::Modifiers::SHIFT,
                    },
                ],
            ),
            &gizmo,
        );
        match state
            .viewport_drag
            .expect("press must start a drag session")
            .kind
        {
            SessionKind::Rotate {
                axis, acc_angle, ..
            } => {
                assert_eq!(axis, 0, "X axis press must rotate about +X");
                assert_eq!(acc_angle, 0.0, "creation frame must not rotate");
            }
            SessionKind::Translate { .. } | SessionKind::Scale { .. } => {
                panic!("Shift+press on a gizmo axis must latch Rotate, not Translate/Scale")
            }
        }
        assert_eq!(
            loaded_slot.as_ref().expect("slot").scene.nodes[0].rotation_xyzw,
            [0.0, 0.0, 0.0, 1.0],
            "creation frame leaves the quaternion at identity"
        );
        assert_eq!(state.journal.undo_depth(), 0, "nothing mid-drag");

        // Sweep CCW to north (Shift still held): +90° about +X.
        draw_frame_with_gizmo_texture(
            &ctx,
            &mut state,
            &mut loaded_slot,
            viewport_raw_input(2.0 / 60.0, vec![egui::Event::PointerMoved(north_pos)]),
            &gizmo,
        );
        let s = core::f32::consts::FRAC_1_SQRT_2;
        let q90 = loaded_slot.as_ref().expect("slot").scene.nodes[0].rotation_xyzw;
        assert!(
            (q90[0] - s).abs() < 1e-5 && q90[1].abs() < 1e-5 && (q90[3] - s).abs() < 1e-5,
            "CCW sweep to north must give +90° about X, got {q90:?}"
        );

        // Release Shift mid-drag, then sweep to west: the
        // latched rotate session keeps rotating to +180°,
        // exactly as documented (mode decided at drag start).
        draw_frame_with_gizmo_texture(
            &ctx,
            &mut state,
            &mut loaded_slot,
            viewport_raw_input(
                3.0 / 60.0,
                vec![
                    egui::Event::ModifiersChanged(egui::Modifiers::default()),
                    egui::Event::PointerMoved(west_pos),
                ],
            ),
            &gizmo,
        );
        let q180 = loaded_slot.as_ref().expect("slot").scene.nodes[0].rotation_xyzw;
        assert!(
            (q180[0] - 1.0).abs() < 1e-5 && q180[1].abs() < 1e-5 && q180[3].abs() < 1e-5,
            "latched rotate must reach +180° about X, got {q180:?}"
        );
        // Rotation never writes translation, never orbits,
        // and records nothing until release.
        assert_eq!(
            loaded_slot.as_ref().expect("slot").scene.nodes[0]
                .translation
                .map(f32::to_bits),
            [0.0_f32, 0.0, 0.0].map(f32::to_bits),
            "Shift+drag rotate must leave translation bit-identical"
        );
        assert_eq!(
            (state.yaw.to_bits(), state.pitch.to_bits()),
            (0.0_f32.to_bits(), 0.0_f32.to_bits()),
            "gizmo rotate must not orbit"
        );
        assert_eq!(state.journal.undo_depth(), 0, "nothing until release");

        // Release: finish journals exactly one entry; undo
        // restores the identity quaternion exactly, redo the
        // +180° rotation.
        draw_frame_with_gizmo_texture(
            &ctx,
            &mut state,
            &mut loaded_slot,
            viewport_raw_input(
                4.0 / 60.0,
                vec![egui::Event::PointerButton {
                    pos: west_pos,
                    button: egui::PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::default(),
                }],
            ),
            &gizmo,
        );
        assert_eq!(state.viewport_drag, None);
        assert_eq!(state.journal.undo_depth(), 1);
        let mut doc = SceneDocument {
            loaded: loaded_slot.clone(),
        };
        assert!(state.apply_undo(&mut doc));
        assert_eq!(
            doc.loaded.as_ref().expect("doc").scene.nodes[0].rotation_xyzw,
            [0.0, 0.0, 0.0, 1.0]
        );
        assert_eq!(
            doc.loaded.as_ref().expect("doc").scene.nodes[0].translation,
            [0.0, 0.0, 0.0]
        );
        assert!(state.apply_redo(&mut doc));
        let redone = doc.loaded.as_ref().expect("doc").scene.nodes[0].rotation_xyzw;
        assert!(
            (redone[0] - 1.0).abs() < 1e-5 && redone[3].abs() < 1e-5,
            "redone rotation must be +180° about X, got {redone:?}"
        );
    }

    #[test]
    fn viewport_draw_pie_discards_rotate_session() {
        // PIE guard at draw level (mirror of the translate
        // discard in the next test): a stale rotate session is
        // cleared wholesale without recording, and the node's
        // quaternion is left exactly as it was.
        let ctx = egui::Context::default();
        let mut loaded_slot = Some(synthetic_loaded([1.0, 2.0, 3.0]));
        let mut state = test_editor_state();
        state.pie_active = true;
        state.viewport_drag = Some(ViewportDragSession {
            node: 0,
            before: [1.0, 2.0, 3.0],
            acc_delta: [0.0; 3],
            kind: SessionKind::Rotate {
                axis: 0,
                before_quat: [0.0, 0.0, 0.0, 1.0],
                last_pointer_angle: 0.0,
                acc_angle: 1.0,
            },
        });
        draw_frame_with_texture(
            &ctx,
            &mut state,
            &mut loaded_slot,
            viewport_raw_input(0.0, Vec::new()),
        );
        assert_eq!(
            state.viewport_drag, None,
            "PIE must discard rotate sessions too"
        );
        assert_eq!(state.journal.undo_depth(), 0, "PIE discard records nothing");
        let node = &loaded_slot.as_ref().expect("slot").scene.nodes[0];
        assert_eq!(node.rotation_xyzw, [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(node.translation, [1.0, 2.0, 3.0]);
    }

    #[test]
    fn viewport_draw_pie_discards_session_and_idle_frame_finishes() {
        // Deterministic draw-level guards (no pointer hit-testing):
        // (a) PIE active discards a stale viewport session without
        // recording; (b) a non-dragged frame finishes a session
        // whose node moved, recording exactly one entry.
        let ctx = egui::Context::default();

        // (a) PIE discard.
        let mut loaded_slot = Some(synthetic_loaded([1.0, 2.0, 3.0]));
        let mut state = test_editor_state();
        state.pie_active = true;
        state.viewport_drag = Some(ViewportDragSession {
            node: 0,
            before: [0.0; 3],
            acc_delta: [30.0, 0.0, 0.0],
            kind: SessionKind::Translate { from_gizmo: false },
        });
        draw_frame_with_texture(
            &ctx,
            &mut state,
            &mut loaded_slot,
            viewport_raw_input(0.0, Vec::new()),
        );
        assert_eq!(state.viewport_drag, None, "PIE must discard the session");
        assert_eq!(state.journal.undo_depth(), 0, "PIE discard records nothing");
        assert_eq!(
            loaded_slot.as_ref().expect("slot").scene.nodes[0].translation,
            [1.0, 2.0, 3.0]
        );

        // (b) Idle (!dragged) finish records one entry.
        let mut state = test_editor_state();
        state.viewport_drag = Some(ViewportDragSession {
            node: 0,
            before: [0.0; 3],
            acc_delta: [30.0, 0.0, 0.0],
            kind: SessionKind::Translate { from_gizmo: false },
        });
        draw_frame_with_texture(
            &ctx,
            &mut state,
            &mut loaded_slot,
            viewport_raw_input(1.0 / 60.0, Vec::new()),
        );
        assert_eq!(state.viewport_drag, None);
        assert_eq!(state.journal.undo_depth(), 1);
        // The executed entry spans [0, 0, 0] -> [1, 2, 3].
        let mut doc = SceneDocument {
            loaded: loaded_slot.clone(),
        };
        assert!(state.apply_undo(&mut doc));
        assert_eq!(
            doc.loaded.as_ref().expect("doc").scene.nodes[0].translation,
            [0.0; 3]
        );
        assert!(state.apply_redo(&mut doc));
        assert_eq!(
            doc.loaded.as_ref().expect("doc").scene.nodes[0].translation,
            [1.0, 2.0, 3.0]
        );
    }

    #[test]
    fn handle_undo_shortcuts_table() {
        let mut doc = SceneDocument {
            loaded: Some(synthetic_loaded([1.0, 2.0, 3.0])),
        };
        let mut state = test_editor_state();
        state.model_generation = 7;
        state.selected_node = Some(0);
        record_translation(&mut state.journal, &mut doc, 0, [0.0; 3], [1.0, 2.0, 3.0]);
        let translation =
            |doc: &SceneDocument| doc.loaded.as_ref().expect("doc").scene.nodes[0].translation;

        let keys = |command: bool, shift: bool, z: bool, y: bool| UndoShortcutKeys {
            command,
            shift,
            z_pressed: z,
            y_pressed: y,
        };

        // Plain Z (no command modifier): nothing.
        assert!(!handle_undo_shortcuts(
            &mut state,
            &mut doc,
            keys(false, false, true, false)
        ));
        assert_eq!(translation(&doc), [1.0, 2.0, 3.0]);
        // Command with no key: nothing.
        assert!(!handle_undo_shortcuts(
            &mut state,
            &mut doc,
            keys(true, false, false, false)
        ));
        // Ctrl+Z: undo; translation apply keeps generation/selection.
        assert!(handle_undo_shortcuts(
            &mut state,
            &mut doc,
            keys(true, false, true, false)
        ));
        assert_eq!(translation(&doc), [0.0; 3]);
        assert_eq!(state.model_generation, 7);
        assert_eq!(state.selected_node, Some(0));
        // Ctrl+Shift+Z: redo.
        assert!(handle_undo_shortcuts(
            &mut state,
            &mut doc,
            keys(true, true, true, false)
        ));
        assert_eq!(translation(&doc), [1.0, 2.0, 3.0]);
        // Ctrl+Z again, then Ctrl+Y: undo then redo.
        assert!(handle_undo_shortcuts(
            &mut state,
            &mut doc,
            keys(true, false, true, false)
        ));
        assert!(handle_undo_shortcuts(
            &mut state,
            &mut doc,
            keys(true, false, false, true)
        ));
        assert_eq!(translation(&doc), [1.0, 2.0, 3.0]);
        // Drain the undo stack; the next Ctrl+Z reports not-acted.
        assert!(handle_undo_shortcuts(
            &mut state,
            &mut doc,
            keys(true, false, true, false)
        ));
        assert!(!handle_undo_shortcuts(
            &mut state,
            &mut doc,
            keys(true, false, true, false)
        ));
    }

    #[test]
    fn inspector_draw_with_journal_records_nothing_without_input() {
        // The Undo/Redo row draws with an existing entry; plain
        // frames (no drag/change signals) record nothing and leave
        // the scene untouched (button clicks are egui behavior,
        // covered at the apply level above). PIE discards a stale
        // session without touching the journal.
        let mut loaded_slot = Some(load_scene(&box_glb_path()).expect("real Box.glb must load"));
        loaded_slot.as_mut().expect("just loaded").scene.nodes[1].translation = [1.0, 1.0, 1.0];
        let mut state = test_editor_state();
        state.dock_state = egui_dock::DockState::new(vec![EditorTab::Inspector]);
        state.selected_node = Some(1);
        let mut journal_doc = SceneDocument {
            loaded: loaded_slot.clone(),
        };
        record_translation(
            &mut state.journal,
            &mut journal_doc,
            1,
            [0.0; 3],
            [1.0, 1.0, 1.0],
        );
        draw_one_frame(&mut state, &mut loaded_slot);
        draw_one_frame(&mut state, &mut loaded_slot);
        assert_eq!(
            loaded_slot.as_ref().expect("just loaded").scene.nodes[1].translation,
            [1.0, 1.0, 1.0]
        );
        assert_eq!(
            (state.journal.undo_depth(), state.journal.redo_depth()),
            (1, 0)
        );
        assert_eq!(state.translation_edit_session, None);

        state.translation_edit_session = Some(TranslationEditSession {
            node: 1,
            before: [0.0; 3],
        });
        state.pie_active = true;
        draw_one_frame(&mut state, &mut loaded_slot);
        assert_eq!(state.translation_edit_session, None, "PIE discards session");
        assert_eq!(
            state.journal.undo_depth(),
            1,
            "PIE leaves journal untouched"
        );
        assert_eq!(
            loaded_slot.as_ref().expect("just loaded").scene.nodes[1].translation,
            [1.0, 1.0, 1.0]
        );
    }

    /// Synthetic loaded scene whose single mesh binds material 0
    /// with `color` (cache `base_color` left at opaque white on
    /// purpose, so live-vs-cache divergence is observable).
    fn synthetic_material_loaded(color: [f32; 4]) -> LoadedScene {
        let mut loaded = synthetic_loaded([0.0; 3]);
        loaded.scene.meshes[0].material = Some(0);
        loaded.scene.materials = vec![MaterialData {
            name: "SyntheticRed".to_owned(),
            base_color_factor: color,
            base_color_texture: None,
            metallic_factor: 0.0,
            roughness_factor: 1.0,
        }];
        loaded
    }

    fn record_material_color(
        journal: &mut CommandJournal,
        doc: &mut SceneDocument,
        material: usize,
        before: [f32; 4],
        after: [f32; 4],
    ) {
        execute_set_material_color(journal, doc, material, before, after)
            .expect("tolerant material execute must succeed");
    }

    fn record_rotation(
        journal: &mut CommandJournal,
        doc: &mut SceneDocument,
        node: usize,
        before: [f32; 4],
        after: [f32; 4],
    ) {
        execute_set_rotation(journal, doc, node, before, after)
            .expect("tolerant rotation execute must succeed");
    }

    fn record_scale(
        journal: &mut CommandJournal,
        doc: &mut SceneDocument,
        node: usize,
        before: [f32; 3],
        after: [f32; 3],
    ) {
        execute_set_scale(journal, doc, node, before, after)
            .expect("tolerant scale execute must succeed");
    }

    #[test]
    fn material_color_command_roundtrip_and_label() {
        let mut doc = SceneDocument {
            loaded: Some(synthetic_material_loaded([0.8, 0.0, 0.0, 1.0])),
        };
        let mut journal = CommandJournal::new(DEFAULT_JOURNAL_LIMIT);
        let receipt = execute_set_material_color(
            &mut journal,
            &mut doc,
            0,
            [0.8, 0.0, 0.0, 1.0],
            [0.1, 0.2, 0.3, 1.0],
        )
        .expect("execute must succeed");
        assert_eq!(receipt.label, "edit material color");
        assert_eq!(
            receipt.command_names,
            vec!["editor.set_material_color".to_owned()]
        );
        assert_eq!(
            doc.loaded.as_ref().expect("doc").scene.materials[0].base_color_factor,
            [0.1, 0.2, 0.3, 1.0]
        );
        let undo = journal.undo(&mut doc).expect("undo").expect("receipt");
        assert_eq!(
            undo.command_names,
            vec!["editor.set_material_color".to_owned()]
        );
        assert_eq!(
            doc.loaded.as_ref().expect("doc").scene.materials[0].base_color_factor,
            [0.8, 0.0, 0.0, 1.0]
        );
        assert!(journal.redo(&mut doc).expect("redo").is_some());
        assert_eq!(
            doc.loaded.as_ref().expect("doc").scene.materials[0].base_color_factor,
            [0.1, 0.2, 0.3, 1.0]
        );
    }

    #[test]
    fn material_color_command_tolerant_oob_and_no_scene() {
        // Material index out of range: execute/undo/redo all succeed
        // as no-ops (journal entry still consumed/moved).
        let mut doc = SceneDocument {
            loaded: Some(synthetic_material_loaded([0.5, 0.5, 0.5, 1.0])),
        };
        let mut journal = CommandJournal::new(DEFAULT_JOURNAL_LIMIT);
        record_material_color(&mut journal, &mut doc, 99, [0.0; 4], [1.0; 4]);
        assert_eq!(journal.undo_depth(), 1);
        assert_eq!(
            doc.loaded.as_ref().expect("doc").scene.materials[0].base_color_factor,
            [0.5, 0.5, 0.5, 1.0]
        );
        assert!(journal.undo(&mut doc).expect("undo").is_some());
        assert!(journal.redo(&mut doc).expect("redo").is_some());

        // No scene loaded at all: also a tolerant no-op success.
        let mut empty = SceneDocument::default();
        let mut journal2 = CommandJournal::new(DEFAULT_JOURNAL_LIMIT);
        record_material_color(&mut journal2, &mut empty, 0, [0.0; 4], [1.0; 4]);
        assert!(journal2.undo(&mut empty).expect("undo").is_some());
        assert!(empty.loaded.is_none());
    }

    #[test]
    fn color_edit_session_drag_lifecycle_and_finish_once() {
        // Drag lifecycle mirrors translation: start (with same-frame
        // jump) records nothing, mid-drag nothing, stop records one.
        let mut journal = CommandJournal::new(DEFAULT_JOURNAL_LIMIT);
        let mut doc = SceneDocument {
            loaded: Some(synthetic_material_loaded([0.8, 0.0, 0.0, 1.0])),
        };
        let mut load_error: Option<String> = None;
        let mut session: Option<ColorEditSession> = None;
        assert!(!update_color_edit_session(
            &mut session,
            &mut journal,
            &mut doc,
            0,
            [0.8, 0.0, 0.0, 1.0],
            [0.1, 0.0, 0.0, 1.0],
            ColorEditSignals {
                drag_started: true,
                dragging: true,
                changed: true,
                has_focus: true,
                ..Default::default()
            },
            &mut load_error,
        ));
        assert_eq!(
            session,
            Some(ColorEditSession {
                material: 0,
                before: [0.8, 0.0, 0.0, 1.0]
            })
        );
        assert!(!update_color_edit_session(
            &mut session,
            &mut journal,
            &mut doc,
            0,
            [0.1, 0.0, 0.0, 1.0],
            [0.2, 0.0, 0.0, 1.0],
            ColorEditSignals {
                dragging: true,
                changed: true,
                has_focus: true,
                ..Default::default()
            },
            &mut load_error,
        ));
        assert_eq!(journal.undo_depth(), 0);
        // Live-written scene value (the Inspector sliders wrote it
        // before calling the pure fn; simulate that write here).
        doc.loaded.as_mut().expect("doc").scene.materials[0].base_color_factor =
            [0.2, 0.1, 0.0, 1.0];
        assert!(update_color_edit_session(
            &mut session,
            &mut journal,
            &mut doc,
            0,
            [0.2, 0.0, 0.0, 1.0],
            [0.2, 0.1, 0.0, 1.0],
            ColorEditSignals {
                drag_stopped: true,
                ..Default::default()
            },
            &mut load_error,
        ));
        assert_eq!(session, None);
        assert_eq!(journal.undo_depth(), 1);
        assert!(journal.undo(&mut doc).expect("undo").is_some());
        assert_eq!(
            doc.loaded.as_ref().expect("doc").scene.materials[0].base_color_factor,
            [0.8, 0.0, 0.0, 1.0]
        );
        assert!(journal.redo(&mut doc).expect("redo").is_some());
        assert_eq!(
            doc.loaded.as_ref().expect("doc").scene.materials[0].base_color_factor,
            [0.2, 0.1, 0.0, 1.0]
        );

        // finish_color_edit on EditorState: records exactly once.
        let mut state = test_editor_state();
        let mut doc2 = SceneDocument {
            loaded: Some(synthetic_material_loaded([0.9, 0.9, 0.9, 1.0])),
        };
        doc2.loaded.as_mut().expect("doc2").scene.materials[0].base_color_factor =
            [0.1, 0.1, 0.1, 1.0];
        state.color_edit_session = Some(ColorEditSession {
            material: 0,
            before: [0.9, 0.9, 0.9, 1.0],
        });
        assert!(finish_color_edit(&mut state, &mut doc2));
        assert_eq!(state.color_edit_session, None);
        assert_eq!(state.journal.undo_depth(), 1);
        assert!(
            !finish_color_edit(&mut state, &mut doc2),
            "second finish is a no-op"
        );
        assert_eq!(state.journal.undo_depth(), 1);
    }

    #[test]
    fn live_base_color_and_material_bits_helper() {
        // Material present: live color wins over the stale cache.
        let mut loaded = synthetic_material_loaded([0.25, 0.5, 0.75, 1.0]);
        assert_eq!(
            loaded.base_color,
            [1.0, 1.0, 1.0, 1.0],
            "cache is stale on purpose"
        );
        assert_eq!(live_base_color(&loaded), [0.25, 0.5, 0.75, 1.0]);
        let bits = viewport_material_color_bits(&loaded);
        assert!(material_color_bits_unchanged(Some(bits), &loaded));
        assert!(!material_color_bits_unchanged(None, &loaded));
        loaded.scene.materials[0].base_color_factor = [0.0, 0.0, 0.0, 1.0];
        assert!(
            !material_color_bits_unchanged(Some(bits), &loaded),
            "color edit must flip the refresh bits"
        );
        // No material / OOB material: cached fallback.
        loaded.scene.meshes[0].material = None;
        assert_eq!(live_base_color(&loaded), [1.0, 1.0, 1.0, 1.0]);
        loaded.scene.meshes[0].material = Some(99);
        assert_eq!(live_base_color(&loaded), [1.0, 1.0, 1.0, 1.0]);
    }

    #[test]
    fn live_material_params_resolve_factors_and_texture_index() {
        let mut loaded = synthetic_material_loaded([0.25, 0.5, 0.75, 1.0]);
        loaded.scene.materials[0].metallic_factor = 0.3;
        loaded.scene.materials[0].roughness_factor = 0.8;
        loaded.scene.textures = vec![TextureData {
            name: "base".to_owned(),
            source: TextureSource::Embedded {
                bytes: vec![1, 2, 3],
                mime: None,
            },
            width: None,
            height: None,
            color_space: dabi_asset_types::ColorSpace::default(),
        }];
        loaded.scene.materials[0].base_color_texture = Some(0);
        let params = live_material_params(&loaded.scene, &loaded, 0);
        assert_eq!(params.base_color_factor, [0.25, 0.5, 0.75, 1.0]);
        assert_eq!(params.metallic_factor, 0.3);
        assert_eq!(params.roughness_factor, 0.8);
        assert_eq!(params.texture_index, Some(0));

        // Out-of-bounds texture index: factors still resolve live,
        // texture resolves to None (factor-only fallback).
        loaded.scene.materials[0].base_color_texture = Some(7);
        let params = live_material_params(&loaded.scene, &loaded, 0);
        assert_eq!(params.base_color_factor, [0.25, 0.5, 0.75, 1.0]);
        assert_eq!(params.metallic_factor, 0.3);
        assert_eq!(params.texture_index, None);

        // No material: cached-colour fallback (white in this fixture)
        // with canonical dielectric-rough factors and no texture.
        loaded.scene.meshes[0].material = None;
        let params = live_material_params(&loaded.scene, &loaded, 0);
        assert_eq!(params.base_color_factor, [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(params.metallic_factor, 0.0);
        assert_eq!(params.roughness_factor, 1.0);
        assert_eq!(params.texture_index, None);

        // Out-of-bounds material index: same fallback, no panic.
        loaded.scene.meshes[0].material = Some(99);
        let params = live_material_params(&loaded.scene, &loaded, 0);
        assert_eq!(params.base_color_factor, [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(params.texture_index, None);
    }

    #[test]
    fn orbit_camera_position_zero_and_quarter_turns() {
        // Identity angles: centre + (0, 0, 2.4) exactly.
        assert_eq!(
            orbit_camera_position([1.0, 2.0, 3.0], 0.0, 0.0),
            [1.0, 2.0, 5.4]
        );
        // Yaw +90° about Y: +Z rotates onto +X.
        let pos = orbit_camera_position([1.0, 2.0, 3.0], core::f32::consts::FRAC_PI_2, 0.0);
        assert!((pos[0] - 3.4).abs() < 1e-5, "yaw90 x: {pos:?}");
        assert!((pos[1] - 2.0).abs() < 1e-5, "yaw90 y: {pos:?}");
        assert!((pos[2] - 3.0).abs() < 1e-5, "yaw90 z: {pos:?}");
        // Pitch +90° about X: +Z rotates onto -Y.
        let pos = orbit_camera_position([1.0, 2.0, 3.0], 0.0, core::f32::consts::FRAC_PI_2);
        assert!((pos[0] - 1.0).abs() < 1e-5, "pitch90 x: {pos:?}");
        assert!((pos[1] + 0.4).abs() < 1e-5, "pitch90 y: {pos:?}");
        assert!((pos[2] - 3.0).abs() < 1e-5, "pitch90 z: {pos:?}");
    }

    #[test]
    fn use_pbr_switches_off_when_any_drawn_mesh_is_skinned() {
        fn draw(mesh_index: usize) -> MeshDraw {
            MeshDraw {
                mesh_index,
                node_index: Some(0),
                world: Mat4::IDENTITY,
                mvp: Mat4::IDENTITY,
                fit_mvp: Mat4::IDENTITY,
                skin: None,
                base_color: [1.0, 1.0, 1.0, 1.0],
            }
        }
        let mut loaded = synthetic_material_loaded([1.0, 1.0, 1.0, 1.0]);
        // Unskinned mesh: PBR. Empty batch: vacuously PBR.
        assert!(use_pbr(&loaded.scene, &[draw(0)]));
        assert!(use_pbr(&loaded.scene, &[]));
        // Skinning data on the mesh (even with no resolved skin
        // matrices in the draw) forces the whole frame lambert.
        loaded.scene.meshes[0].joint_indices = vec![[0, 0, 0, 0]];
        assert!(loaded.scene.meshes[0].has_skinning());
        assert!(!use_pbr(&loaded.scene, &[draw(0)]));
        // An out-of-range mesh index is skipped by the render
        // conversion anyway and does not force lambert.
        assert!(use_pbr(&loaded.scene, &[draw(99)]));
    }

    #[test]
    fn texture_for_index_decodes_once_and_caches_failures() {
        use std::cell::Cell;
        use std::rc::Rc;
        let gpu = match pollster::block_on(dabi_platform::request_headless_device()) {
            Ok(gpu) => gpu,
            Err(error) => {
                eprintln!("skipping texture cache test (no GPU): {error}");
                return;
            }
        };
        let device = gpu.device();
        let queue = gpu.queue();
        let mut loaded = synthetic_material_loaded([1.0, 1.0, 1.0, 1.0]);
        loaded.scene.textures = vec![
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
            TextureData {
                name: "ext".to_owned(),
                source: TextureSource::External {
                    relative_path: "tex.png".to_owned(),
                },
                width: None,
                height: None,
                color_space: dabi_asset_types::ColorSpace::SRgb,
            },
        ];
        let scene = &loaded.scene;
        let mut cache = MaterialTextureCache::new();

        // First call decodes (stub counts) and uploads a 1x1 texture;
        // second call is a cache hit: the stub must not run again.
        let calls = Rc::new(Cell::new(0_usize));
        let dims = {
            let counter = Rc::clone(&calls);
            texture_for_index(&mut cache, scene, 0, device, queue, move |_bytes| {
                counter.set(counter.get() + 1);
                Ok((1, 1, vec![255, 0, 0, 255]))
            })
            .map(|texture| (texture.width, texture.height))
        };
        assert_eq!(dims, Some((1, 1)));
        assert_eq!(calls.get(), 1);
        let dims = {
            let counter = Rc::clone(&calls);
            texture_for_index(&mut cache, scene, 0, device, queue, move |_bytes| {
                counter.set(counter.get() + 1);
                Ok((1, 1, vec![0, 255, 0, 255]))
            })
            .map(|texture| (texture.width, texture.height))
        };
        assert_eq!(dims, Some((1, 1)));
        assert_eq!(calls.get(), 1, "cache hit must not decode again");

        // Decode failure: None, cached as Err, attempted exactly once.
        let fail_calls = Rc::new(Cell::new(0_usize));
        let counter = Rc::clone(&fail_calls);
        let missing = texture_for_index(&mut cache, scene, 1, device, queue, move |_bytes| {
            counter.set(counter.get() + 1);
            Err("boom".to_owned())
        });
        assert!(missing.is_none());
        assert_eq!(fail_calls.get(), 1);
        match cache.get(&1) {
            Some(Err(error)) => assert_eq!(error, "boom"),
            other => panic!("failed decode must be cached as Err, got {other:?}"),
        }
        let counter = Rc::clone(&fail_calls);
        let missing = texture_for_index(&mut cache, scene, 1, device, queue, move |_bytes| {
            counter.set(counter.get() + 1);
            Ok((1, 1, vec![0, 0, 0, 255]))
        });
        assert!(missing.is_none());
        assert_eq!(fail_calls.get(), 1, "cached failure must not re-decode");

        // External textures are never fetched/cached; OOB is None.
        let external = texture_for_index(&mut cache, scene, 2, device, queue, |_bytes| {
            panic!("external texture bytes must never reach the decoder")
        });
        assert!(external.is_none());
        assert!(!cache.contains_key(&2));
        let oob = texture_for_index(&mut cache, scene, 99, device, queue, |_bytes| {
            panic!("out-of-range texture must never reach the decoder")
        });
        assert!(oob.is_none());
        assert!(!cache.contains_key(&99));
    }

    #[test]
    fn material_texture_label_cases() {
        let mut loaded = synthetic_material_loaded([1.0, 1.0, 1.0, 1.0]);
        assert_eq!(material_texture_label(&loaded.scene, 0), "Texture: none");
        loaded.scene.textures = vec![TextureData {
            name: "RedChecker".to_owned(),
            source: TextureSource::External {
                relative_path: "red.png".to_owned(),
            },
            width: None,
            height: None,
            color_space: dabi_asset_types::ColorSpace::default(),
        }];
        loaded.scene.materials[0].base_color_texture = Some(0);
        assert_eq!(
            material_texture_label(&loaded.scene, 0),
            "Texture: RedChecker (#0)"
        );
        loaded.scene.materials[0].base_color_texture = Some(7);
        assert_eq!(
            material_texture_label(&loaded.scene, 0),
            "Texture: #7 (missing)"
        );
        assert_eq!(material_texture_label(&loaded.scene, 42), "Texture: none");
    }

    #[test]
    fn inspector_material_section_draws_and_pie_discards_color_session() {
        // Real Box: node 1 -> mesh 0 -> material 0 ("Red").
        let mut loaded_slot = Some(load_scene(&box_glb_path()).expect("real Box.glb must load"));
        let before_color =
            loaded_slot.as_ref().expect("loaded").scene.materials[0].base_color_factor;
        let mut state = test_editor_state();
        state.dock_state = egui_dock::DockState::new(vec![EditorTab::Inspector]);
        state.selected_node = Some(1);
        draw_one_frame(&mut state, &mut loaded_slot);
        draw_one_frame(&mut state, &mut loaded_slot);
        assert_eq!(
            loaded_slot.as_ref().expect("loaded").scene.materials[0].base_color_factor,
            before_color,
            "no input: material unchanged"
        );
        assert_eq!(state.journal.undo_depth(), 0, "no input: nothing journaled");
        assert_eq!(state.color_edit_session, None);

        // PIE: a stale color session is discarded, journal untouched.
        state.color_edit_session = Some(ColorEditSession {
            material: 0,
            before: [0.0; 4],
        });
        state.pie_active = true;
        draw_one_frame(&mut state, &mut loaded_slot);
        assert_eq!(state.color_edit_session, None, "PIE discards color session");
        assert_eq!(state.journal.undo_depth(), 0);
    }

    #[test]
    fn euler_degrees_roundtrip_and_defensive_cases() {
        // Non-gimbal triple: euler -> quat -> euler is the identity
        // (YXZ: X is pitch, extracted in [-90, 90]).
        let original = [10.0, -20.0, 30.0];
        let quat = euler_degrees_to_quat(original);
        let extracted = quat_to_euler_degrees(quat);
        for (got, want) in extracted.iter().zip(original) {
            assert!(
                (got - want).abs() < 1e-3,
                "roundtrip {original:?}: got {extracted:?}"
            );
        }
        // Identity, non-unit, zero, and non-finite quaternions.
        assert_eq!(quat_to_euler_degrees([0.0, 0.0, 0.0, 1.0]), [0.0; 3]);
        assert_eq!(quat_to_euler_degrees([0.0, 0.0, 0.0, 2.0]), [0.0; 3]);
        assert_eq!(quat_to_euler_degrees([0.0; 4]), [0.0; 3]);
        assert_eq!(quat_to_euler_degrees([f32::NAN, 0.0, 0.0, 1.0]), [0.0; 3]);
        assert_eq!(
            quat_to_euler_degrees([0.0, 0.0, 0.0, f32::INFINITY]),
            [0.0; 3]
        );
        // Non-finite Euler components are treated as 0 degrees.
        assert_eq!(
            euler_degrees_to_quat([f32::NAN, f32::INFINITY, 0.0]),
            [0.0, 0.0, 0.0, 1.0]
        );
    }

    #[test]
    fn euler_pitch_90_reconstructs_same_quaternion() {
        // Gimbal case (pitch X = ±90°): yaw and roll are not
        // separately recoverable, so extraction may return an
        // equivalent triple. The reconstructed quaternion must
        // still match the original (|dot| > 0.999, sign-free),
        // which is the documented v1 guarantee.
        // Array order is [x, y, z], so pitch (the YXZ middle axis)
        // is the X component: gimbal triples have x = ±90.
        for gimbal in [[90.0, 30.0, -20.0], [-90.0, 15.0, 40.0]] {
            let quat = euler_degrees_to_quat(gimbal);
            let reconstructed = euler_degrees_to_quat(quat_to_euler_degrees(quat));
            let dot: f32 = quat.iter().zip(reconstructed).map(|(a, b)| a * b).sum();
            assert!(
                dot.abs() > 0.999,
                "pitch-90 {gimbal:?}: quat {quat:?} vs reconstructed {reconstructed:?} (dot {dot})"
            );
        }
    }

    #[test]
    fn rotation_command_roundtrip_and_label() {
        let identity = [0.0, 0.0, 0.0, 1.0];
        let rotated = euler_degrees_to_quat([0.0, 45.0, 0.0]);
        let mut doc = SceneDocument {
            loaded: Some(synthetic_loaded([0.0; 3])),
        };
        let mut journal = CommandJournal::new(DEFAULT_JOURNAL_LIMIT);
        let receipt =
            execute_set_rotation(&mut journal, &mut doc, 0, identity, rotated).expect("execute");
        assert_eq!(receipt.label, "edit rotation");
        assert_eq!(
            receipt.command_names,
            vec!["editor.set_rotation".to_owned()]
        );
        assert_eq!(
            doc.loaded.as_ref().expect("doc").scene.nodes[0].rotation_xyzw,
            rotated
        );
        assert!(journal.undo(&mut doc).expect("undo").is_some());
        assert_eq!(
            doc.loaded.as_ref().expect("doc").scene.nodes[0].rotation_xyzw,
            identity
        );
        assert!(journal.redo(&mut doc).expect("redo").is_some());
        assert_eq!(
            doc.loaded.as_ref().expect("doc").scene.nodes[0].rotation_xyzw,
            rotated
        );
    }

    #[test]
    fn scale_command_roundtrip_and_label() {
        let mut doc = SceneDocument {
            loaded: Some(synthetic_loaded([0.0; 3])),
        };
        let mut journal = CommandJournal::new(DEFAULT_JOURNAL_LIMIT);
        let receipt = execute_set_scale(&mut journal, &mut doc, 0, [1.0; 3], [2.0, 0.5, 3.0])
            .expect("execute");
        assert_eq!(receipt.label, "edit scale");
        assert_eq!(receipt.command_names, vec!["editor.set_scale".to_owned()]);
        assert_eq!(
            doc.loaded.as_ref().expect("doc").scene.nodes[0].scale,
            [2.0, 0.5, 3.0]
        );
        assert!(journal.undo(&mut doc).expect("undo").is_some());
        assert_eq!(
            doc.loaded.as_ref().expect("doc").scene.nodes[0].scale,
            [1.0; 3]
        );
        assert!(journal.redo(&mut doc).expect("redo").is_some());
        assert_eq!(
            doc.loaded.as_ref().expect("doc").scene.nodes[0].scale,
            [2.0, 0.5, 3.0]
        );
    }

    #[test]
    fn rotation_scale_commands_tolerant_oob_and_no_scene() {
        // Node index out of range: execute/undo/redo are tolerant
        // no-op successes (entry still consumed/moved).
        let mut doc = SceneDocument {
            loaded: Some(synthetic_loaded([0.0; 3])),
        };
        let mut journal = CommandJournal::new(DEFAULT_JOURNAL_LIMIT);
        record_rotation(
            &mut journal,
            &mut doc,
            99,
            [0.0, 0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 0.0],
        );
        record_scale(&mut journal, &mut doc, 99, [1.0; 3], [2.0; 3]);
        assert_eq!(journal.undo_depth(), 2);
        assert_eq!(
            doc.loaded.as_ref().expect("doc").scene.nodes[0].rotation_xyzw,
            [0.0, 0.0, 0.0, 1.0]
        );
        assert_eq!(
            doc.loaded.as_ref().expect("doc").scene.nodes[0].scale,
            [1.0; 3]
        );
        assert!(journal.undo(&mut doc).expect("undo").is_some());
        assert!(journal.undo(&mut doc).expect("undo").is_some());
        assert!(journal.redo(&mut doc).expect("redo").is_some());
        assert!(journal.redo(&mut doc).expect("redo").is_some());

        // No scene loaded: also tolerant no-op successes.
        let mut empty = SceneDocument::default();
        let mut journal2 = CommandJournal::new(DEFAULT_JOURNAL_LIMIT);
        record_rotation(
            &mut journal2,
            &mut empty,
            0,
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 0.0],
        );
        record_scale(&mut journal2, &mut empty, 0, [1.0; 3], [0.0; 3]);
        assert!(journal2.undo(&mut empty).expect("undo").is_some());
        assert!(empty.loaded.is_none());
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn rotation_edit_session_drag_lifecycle_and_finish_once() {
        let identity = [0.0, 0.0, 0.0, 1.0];
        let yaw45 = euler_degrees_to_quat([0.0, 45.0, 0.0]);
        let mut journal = CommandJournal::new(DEFAULT_JOURNAL_LIMIT);
        let mut doc = SceneDocument {
            loaded: Some(synthetic_loaded([0.0; 3])),
        };
        let mut load_error: Option<String> = None;
        let mut session: Option<RotationEditSession> = None;
        let mut camera_target: Option<[f32; 3]> = None;
        // Drag start with a same-frame rail jump: session captures
        // the frame-start quaternion, records nothing, and freezes
        // the (mirrored translation) camera target.
        assert!(!update_rotation_edit_session(
            &mut session,
            &mut journal,
            &mut doc,
            0,
            identity,
            yaw45,
            InspectorEditSignals {
                drag_started: true,
                dragging: true,
                changed: true,
                has_focus: true,
                ..Default::default()
            },
            &mut camera_target,
            Some([5.0, 0.0, 0.0]),
            &mut load_error,
        ));
        assert_eq!(
            session,
            Some(RotationEditSession {
                node: 0,
                before_quat: identity
            })
        );
        assert_eq!(camera_target, Some([5.0, 0.0, 0.0]));
        assert_eq!(journal.undo_depth(), 0);
        // Mid-drag: nothing records. Stop: exactly one entry.
        assert!(!update_rotation_edit_session(
            &mut session,
            &mut journal,
            &mut doc,
            0,
            identity,
            yaw45,
            InspectorEditSignals {
                dragging: true,
                changed: true,
                has_focus: true,
                ..Default::default()
            },
            &mut camera_target,
            Some([9.0, 0.0, 0.0]),
            &mut load_error,
        ));
        assert_eq!(journal.undo_depth(), 0);
        doc.loaded.as_mut().expect("doc").scene.nodes[0].rotation_xyzw = yaw45;
        assert!(update_rotation_edit_session(
            &mut session,
            &mut journal,
            &mut doc,
            0,
            yaw45,
            yaw45,
            InspectorEditSignals {
                drag_stopped: true,
                ..Default::default()
            },
            &mut camera_target,
            None,
            &mut load_error,
        ));
        assert_eq!(session, None);
        assert_eq!(journal.undo_depth(), 1);
        assert!(journal.undo(&mut doc).expect("undo").is_some());
        assert_eq!(
            doc.loaded.as_ref().expect("doc").scene.nodes[0].rotation_xyzw,
            identity
        );
        assert!(journal.redo(&mut doc).expect("redo").is_some());

        // finish_rotation_edit on EditorState: records exactly
        // once, and a net-zero session records nothing.
        let mut state = test_editor_state();
        let mut doc2 = SceneDocument {
            loaded: Some(synthetic_loaded([0.0; 3])),
        };
        doc2.loaded.as_mut().expect("doc2").scene.nodes[0].rotation_xyzw = yaw45;
        state.rotation_edit_session = Some(RotationEditSession {
            node: 0,
            before_quat: identity,
        });
        assert!(finish_rotation_edit(&mut state, &mut doc2));
        assert_eq!(state.rotation_edit_session, None);
        assert_eq!(state.journal.undo_depth(), 1);
        assert!(!finish_rotation_edit(&mut state, &mut doc2));
        assert_eq!(state.journal.undo_depth(), 1);
        state.rotation_edit_session = Some(RotationEditSession {
            node: 0,
            before_quat: yaw45,
        });
        assert!(
            !finish_rotation_edit(&mut state, &mut doc2),
            "net-zero edit records nothing"
        );
        assert_eq!(state.rotation_edit_session, None);
        assert_eq!(state.journal.undo_depth(), 1);
    }

    #[test]
    fn scale_edit_session_drag_lifecycle_and_finish_once() {
        let mut journal = CommandJournal::new(DEFAULT_JOURNAL_LIMIT);
        let mut doc = SceneDocument {
            loaded: Some(synthetic_loaded([0.0; 3])),
        };
        let mut load_error: Option<String> = None;
        let mut session: Option<ScaleEditSession> = None;
        let mut camera_target: Option<[f32; 3]> = None;
        assert!(!update_scale_edit_session(
            &mut session,
            &mut journal,
            &mut doc,
            0,
            [1.0; 3],
            [2.0, 1.0, 1.0],
            InspectorEditSignals {
                drag_started: true,
                dragging: true,
                changed: true,
                has_focus: true,
                ..Default::default()
            },
            &mut camera_target,
            Some([5.0, 0.0, 0.0]),
            &mut load_error,
        ));
        assert_eq!(
            session,
            Some(ScaleEditSession {
                node: 0,
                before: [1.0; 3]
            })
        );
        assert_eq!(camera_target, Some([5.0, 0.0, 0.0]));
        assert_eq!(journal.undo_depth(), 0);
        doc.loaded.as_mut().expect("doc").scene.nodes[0].scale = [2.0, 0.5, 3.0];
        assert!(update_scale_edit_session(
            &mut session,
            &mut journal,
            &mut doc,
            0,
            [2.0, 1.0, 1.0],
            [2.0, 0.5, 3.0],
            InspectorEditSignals {
                drag_stopped: true,
                ..Default::default()
            },
            &mut camera_target,
            None,
            &mut load_error,
        ));
        assert_eq!(journal.undo_depth(), 1);
        assert!(journal.undo(&mut doc).expect("undo").is_some());
        assert_eq!(
            doc.loaded.as_ref().expect("doc").scene.nodes[0].scale,
            [1.0; 3]
        );
        assert!(journal.redo(&mut doc).expect("redo").is_some());
        assert_eq!(
            doc.loaded.as_ref().expect("doc").scene.nodes[0].scale,
            [2.0, 0.5, 3.0]
        );

        // Discrete single-frame change records immediately; a
        // net-zero drag records nothing (mirror of translation).
        let mut session2: Option<ScaleEditSession> = None;
        assert!(update_scale_edit_session(
            &mut session2,
            &mut journal,
            &mut doc,
            0,
            [2.0, 0.5, 3.0],
            [4.0, 0.5, 3.0],
            InspectorEditSignals {
                changed: true,
                ..Default::default()
            },
            &mut camera_target,
            None,
            &mut load_error,
        ));
        assert_eq!(journal.undo_depth(), 2);

        // finish_scale_edit on EditorState: exactly once.
        let mut state = test_editor_state();
        let mut doc2 = SceneDocument {
            loaded: Some(synthetic_loaded([0.0; 3])),
        };
        doc2.loaded.as_mut().expect("doc2").scene.nodes[0].scale = [3.0, 1.0, 1.0];
        state.scale_edit_session = Some(ScaleEditSession {
            node: 0,
            before: [1.0; 3],
        });
        assert!(finish_scale_edit(&mut state, &mut doc2));
        assert!(!finish_scale_edit(&mut state, &mut doc2));
        assert_eq!(state.journal.undo_depth(), 1);
        state.scale_edit_session = Some(ScaleEditSession {
            node: 0,
            before: [3.0, 1.0, 1.0],
        });
        assert!(
            !finish_scale_edit(&mut state, &mut doc2),
            "net-zero records nothing"
        );
        assert_eq!(state.journal.undo_depth(), 1);
    }

    #[test]
    fn rotation_scale_sessions_discarded_on_undo_and_replace() {
        let mut state = test_editor_state();
        let mut doc = SceneDocument {
            loaded: Some(synthetic_loaded([0.0; 3])),
        };
        record_rotation(
            &mut state.journal,
            &mut doc,
            0,
            [0.0, 0.0, 0.0, 1.0],
            euler_degrees_to_quat([10.0, 0.0, 0.0]),
        );
        state.rotation_edit_session = Some(RotationEditSession {
            node: 0,
            before_quat: [0.0, 0.0, 0.0, 1.0],
        });
        state.scale_edit_session = Some(ScaleEditSession {
            node: 0,
            before: [1.0; 3],
        });
        assert!(state.apply_undo(&mut doc));
        assert_eq!(
            state.rotation_edit_session, None,
            "undo discards rotation session"
        );
        assert_eq!(
            state.scale_edit_session, None,
            "undo discards scale session"
        );

        state.rotation_edit_session = Some(RotationEditSession {
            node: 0,
            before_quat: [0.0, 0.0, 0.0, 1.0],
        });
        state.scale_edit_session = Some(ScaleEditSession {
            node: 0,
            before: [1.0; 3],
        });
        try_replace_model(&mut state, &mut doc, Ok(synthetic_loaded([0.0; 3])));
        assert_eq!(
            state.rotation_edit_session, None,
            "replace discards rotation session"
        );
        assert_eq!(
            state.scale_edit_session, None,
            "replace discards scale session"
        );
    }

    #[test]
    fn inspector_rotation_scale_draws_and_pie_discards_sessions() {
        // Real Box: node 1 selected in the Inspector tab. Drawing
        // with no input must leave rotation/scale untouched (no
        // Euler roundtrip rewrite, no slider-clamp on view) and
        // journal nothing; PIE then discards stale sessions.
        let mut loaded_slot = Some(load_scene(&box_glb_path()).expect("real Box.glb must load"));
        let before_rotation = loaded_slot.as_ref().expect("loaded").scene.nodes[1].rotation_xyzw;
        let before_scale = loaded_slot.as_ref().expect("loaded").scene.nodes[1].scale;
        let mut state = test_editor_state();
        state.dock_state = egui_dock::DockState::new(vec![EditorTab::Inspector]);
        state.selected_node = Some(1);
        draw_one_frame(&mut state, &mut loaded_slot);
        draw_one_frame(&mut state, &mut loaded_slot);
        assert_eq!(
            loaded_slot.as_ref().expect("loaded").scene.nodes[1].rotation_xyzw,
            before_rotation,
            "no input: rotation unchanged"
        );
        assert_eq!(
            loaded_slot.as_ref().expect("loaded").scene.nodes[1].scale,
            before_scale,
            "no input: scale unchanged"
        );
        assert_eq!(state.journal.undo_depth(), 0, "no input: nothing journaled");
        assert_eq!(state.rotation_edit_session, None);
        assert_eq!(state.scale_edit_session, None);

        state.rotation_edit_session = Some(RotationEditSession {
            node: 1,
            before_quat: [0.0, 0.0, 0.0, 1.0],
        });
        state.scale_edit_session = Some(ScaleEditSession {
            node: 1,
            before: [1.0; 3],
        });
        state.pie_active = true;
        draw_one_frame(&mut state, &mut loaded_slot);
        assert_eq!(
            state.rotation_edit_session, None,
            "PIE discards rotation session"
        );
        assert_eq!(state.scale_edit_session, None, "PIE discards scale session");
        assert_eq!(state.journal.undo_depth(), 0);
        assert_eq!(
            loaded_slot.as_ref().expect("loaded").scene.nodes[1].rotation_xyzw,
            before_rotation
        );
        assert_eq!(
            loaded_slot.as_ref().expect("loaded").scene.nodes[1].scale,
            before_scale
        );
    }

    #[test]
    fn list_asset_files_includes_luau_and_glb_filter_excludes_it() {
        let dir = TempDir::new("list_luau");
        std::fs::write(dir.path.join("hello.luau"), b"dabi.log(\"hi\")").expect("write hello");
        std::fs::write(dir.path.join("UPPER.LUAU"), b"-- upper").expect("write upper");
        std::fs::write(dir.path.join("a.glb"), b"123").expect("write a.glb");
        std::fs::write(dir.path.join("notes.txt"), b"x").expect("write notes");
        std::fs::create_dir(dir.path.join("folder.luau")).expect("create folder.luau dir");

        let entries = list_asset_files(&dir.path);
        let names: Vec<&str> = entries
            .iter()
            .map(|entry| entry.file_name.as_str())
            .collect();
        assert_eq!(names, vec!["UPPER.LUAU", "a.glb", "hello.luau"]);
        assert!(is_script_asset(&dir.path.join("hello.luau")));
        assert!(is_script_asset(&dir.path.join("UPPER.LUAU")));
        assert!(!is_script_asset(&dir.path.join("a.glb")));

        let glb_names: Vec<String> = list_glb_assets(&dir.path)
            .iter()
            .map(|entry| entry.file_name.clone())
            .collect();
        assert_eq!(
            glb_names,
            vec!["a.glb".to_owned()],
            "glb wrapper stays glb-only"
        );
    }

    #[test]
    fn execute_script_request_runs_and_collects_logs() {
        let dir = TempDir::new("script_run");
        let script = dir.path.join("hello.luau");
        std::fs::write(&script, "dabi.log(\"from editor panel\")\n").expect("write script");

        let mut state = test_editor_state();
        let mut host: Option<dabi_script::ScriptHost> = None;
        execute_script_request(&mut state, &mut host, &script);
        assert!(host.is_some(), "host created lazily on first run");
        let status = state.script_status.clone().expect("status set");
        assert!(status.starts_with("Ok:"), "status: {status}");
        assert!(
            state
                .script_log_lines
                .iter()
                .any(|line| line == "from editor panel"),
            "logs: {:?}",
            state.script_log_lines
        );

        // Flag consumption: handle_ clears the flag and runs once.
        state.script_run_request = Some(script.clone());
        assert!(handle_script_run_request(&mut state, &mut host));
        assert_eq!(state.script_run_request, None);
        assert!(!handle_script_run_request(&mut state, &mut host));
        assert_eq!(
            state
                .script_log_lines
                .iter()
                .filter(|line| *line == "from editor panel")
                .count(),
            2,
            "second run appended a second identical log line"
        );
    }

    #[test]
    fn execute_script_request_missing_syntax_and_oversized_errors() {
        let dir = TempDir::new("script_err");
        let mut state = test_editor_state();
        let mut host: Option<dabi_script::ScriptHost> = None;

        // Missing file: Err status containing "read", host not created.
        execute_script_request(&mut state, &mut host, &dir.path.join("missing.luau"));
        let status = state.script_status.clone().expect("status");
        assert!(
            status.starts_with("Err:") && status.contains("read"),
            "status: {status}"
        );
        assert!(host.is_none(), "read failure must not create the host");

        // Syntax error: Err status, host created and reusable.
        let bad = dir.path.join("bad.luau");
        std::fs::write(&bad, "dabi.log(((\n").expect("write bad");
        execute_script_request(&mut state, &mut host, &bad);
        let status = state.script_status.clone().expect("status");
        assert!(status.starts_with("Err:"), "status: {status}");
        assert!(host.is_some());

        // Subsequent good script still runs on the same host.
        let good = dir.path.join("good.luau");
        std::fs::write(&good, "dabi.log(\"recovered\")\n").expect("write good");
        execute_script_request(&mut state, &mut host, &good);
        let status = state.script_status.clone().expect("status");
        assert!(status.starts_with("Ok:"), "status: {status}");
        assert!(
            state
                .script_log_lines
                .iter()
                .any(|line| line == "recovered")
        );

        // Oversized source (>1 MiB): Err before running, host reused.
        let big = dir.path.join("big.luau");
        std::fs::write(&big, vec![b'a'; SCRIPT_SOURCE_MAX_BYTES + 1]).expect("write big");
        execute_script_request(&mut state, &mut host, &big);
        let status = state.script_status.clone().expect("status");
        assert!(
            status.starts_with("Err:") && status.contains("too large"),
            "status: {status}"
        );
    }

    #[test]
    fn script_log_cap_drops_oldest() {
        let dir = TempDir::new("script_cap");
        let script = dir.path.join("many.luau");
        std::fs::write(&script, "for i = 1, 150 do dabi.log(\"line\" .. i) end\n")
            .expect("write many");
        let mut state = test_editor_state();
        let mut host: Option<dabi_script::ScriptHost> = None;
        execute_script_request(&mut state, &mut host, &script);
        assert_eq!(state.script_log_lines.len(), SCRIPT_LOG_CAP);
        assert_eq!(
            state.script_log_lines.first().map(String::as_str),
            Some("line51")
        );
        assert_eq!(
            state.script_log_lines.last().map(String::as_str),
            Some("line150")
        );
    }

    #[test]
    fn assets_tab_with_luau_draws_without_running() {
        // No click input in a plain-egui frame: the Script section
        // draws (selected label, Run button, status, logs) but
        // nothing runs — the request flag stays unset.
        let dir = TempDir::new("assets_luau_tab");
        let script = dir.path.join("hello.luau");
        std::fs::write(&script, "dabi.log(\"hi\")\n").expect("write hello");

        let mut state = test_editor_state();
        state.dock_state = egui_dock::DockState::new(vec![EditorTab::Assets]);
        state.asset_dir_text = dir.path.to_string_lossy().into_owned();
        refresh_assets(&mut state);
        assert_eq!(state.asset_entries.len(), 1);
        state.selected_script = Some(script);
        state.script_status = Some("Ok: ran previous".to_owned());
        state.script_log_lines = vec!["previous log".to_owned()];

        let mut loaded_slot = Some(load_scene(&box_glb_path()).expect("real Box.glb must load"));
        draw_one_frame(&mut state, &mut loaded_slot);
        assert_eq!(state.script_run_request, None, "no click: no run request");
        assert_eq!(state.script_status.as_deref(), Some("Ok: ran previous"));
        assert_eq!(state.script_log_lines, vec!["previous log".to_owned()]);
        assert_eq!(
            state.model_generation, 0,
            "luau selection never loads a scene"
        );
    }

    /// Execute one tool call against an executor in AI tests,
    /// resolving the spec from the real default catalog when the
    /// tool exists there (a fabricated spec only for names the
    /// catalog does not know, which the executor must still reject
    /// in-band).
    fn execute_ai_tool(
        executor: &mut SceneReadExecutor,
        tool: &str,
        arguments: serde_json::Value,
    ) -> ToolResult {
        use dabi_ai_protocol::{PermissionRequirement, ToolRisk};
        let call = ToolCall {
            id: "call-1".to_owned(),
            tool: tool.to_owned(),
            arguments,
        };
        let spec = default_catalog()
            .get(tool)
            .cloned()
            .unwrap_or_else(|| ToolSpec {
                name: tool.to_owned(),
                description: "fabricated test spec".to_owned(),
                input_schema: serde_json::json!({}),
                output_schema: serde_json::json!({}),
                risk: ToolRisk::ReadOnly,
                required_permission: PermissionRequirement::ReadOnlyScope,
            });
        executor
            .execute(&call, &spec)
            .expect("ASK executor always returns an in-band result")
    }

    fn box_scene_executor(script_logs: Vec<String>) -> (LoadedScene, SceneReadExecutor) {
        let loaded = load_scene(&box_glb_path()).expect("real Box.glb must load");
        let executor = SceneReadExecutor::from_loaded(&loaded, script_logs);
        (loaded, executor)
    }

    #[test]
    fn scene_read_executor_counts_on_box() {
        let (loaded, mut executor) = box_scene_executor(vec!["log a".to_owned()]);
        assert_eq!(executor.source_file_name, "Box.glb");

        let inspected = execute_ai_tool(&mut executor, "scene.inspect", serde_json::json!({}));
        assert!(inspected.ok);
        assert_eq!(inspected.error, None);
        assert_eq!(inspected.call_id, "call-1");
        // Measured Box.glb facts (see load_scene_reads_real_box_glb).
        assert_eq!(inspected.output["meshes"], 1);
        assert_eq!(inspected.output["nodes"], 2);
        assert_eq!(inspected.output["triangles"], 12);
        assert_eq!(inspected.output["materials"], loaded.scene.materials.len());
        assert_eq!(inspected.output["textures"], loaded.scene.textures.len());
        assert_eq!(inspected.output["animations"], 0);
        assert_eq!(inspected.output["skins"], 0);
        assert_eq!(inspected.output["audios"], 0);
        assert_eq!(inspected.output["bodies"], 0);
        assert_eq!(inspected.output["name"], loaded.scene.name.as_str());

        let described = execute_ai_tool(&mut executor, "project.describe", serde_json::json!({}));
        assert!(described.ok);
        assert_eq!(described.output["scene_name"], loaded.scene.name.as_str());
        assert_eq!(described.output["source_file"], "Box.glb");
        assert_eq!(described.output["mesh_count"], 1);
    }

    #[test]
    fn scene_read_executor_asset_inspect_bounds_and_out_of_range() {
        let (_loaded, mut executor) = box_scene_executor(Vec::new());

        let first = execute_ai_tool(
            &mut executor,
            "asset.inspect",
            serde_json::json!({ "index": 0 }),
        );
        assert!(first.ok, "index 0 must succeed: {:?}", first.error);
        assert_eq!(first.output["name"], "Mesh");
        assert_eq!(first.output["vertices"], 24);
        assert_eq!(first.output["triangles"], 12);
        assert_eq!(
            first.output["bounds_min"],
            serde_json::json!([-0.5, -0.5, -0.5])
        );
        assert_eq!(
            first.output["bounds_max"],
            serde_json::json!([0.5, 0.5, 0.5])
        );
        assert_eq!(first.output["material"], 0);

        // Numeric-string index (the catalog schema's asset_id shape)
        // resolves the same mesh.
        let by_string = execute_ai_tool(
            &mut executor,
            "asset.inspect",
            serde_json::json!({ "asset_id": "0" }),
        );
        assert!(by_string.ok);
        assert_eq!(by_string.output["name"], "Mesh");

        for arguments in [
            serde_json::json!({ "index": 999 }),
            serde_json::json!({ "index": -1 }),
            serde_json::json!({}),
        ] {
            let out = execute_ai_tool(&mut executor, "asset.inspect", arguments);
            assert!(!out.ok, "out-of-range index must be ok:false");
            assert_eq!(out.error.as_deref(), Some("mesh index out of range"));
            assert_eq!(out.output["error"], "mesh index out of range");
        }
    }

    #[test]
    fn scene_read_executor_schema_describe_variants() {
        let (_loaded, mut executor) = box_scene_executor(Vec::new());

        let scene = execute_ai_tool(
            &mut executor,
            "schema.describe",
            serde_json::json!({ "type": "scene" }),
        );
        assert!(scene.ok);
        let inspected = execute_ai_tool(&mut executor, "scene.inspect", serde_json::json!({}));
        assert_eq!(
            scene.output, inspected.output,
            "scene schema = counts object"
        );

        // The catalog schema's argument name works as an alias.
        let aliased = execute_ai_tool(
            &mut executor,
            "schema.describe",
            serde_json::json!({ "schema": "scene" }),
        );
        assert!(aliased.ok);
        assert_eq!(aliased.output, scene.output);

        let mesh = execute_ai_tool(
            &mut executor,
            "schema.describe",
            serde_json::json!({ "type": "mesh" }),
        );
        assert!(mesh.ok);
        assert_eq!(mesh.output, serde_json::json!(AI_MESH_SCHEMA_FIELDS));
        assert!(
            mesh.output
                .as_array()
                .is_some_and(|fields| { fields.iter().any(|f| f == "positions") })
        );

        let unknown = execute_ai_tool(
            &mut executor,
            "schema.describe",
            serde_json::json!({ "type": "bogus" }),
        );
        assert!(!unknown.ok);
        assert_eq!(unknown.error.as_deref(), Some("unknown schema type: bogus"));
        assert_eq!(unknown.output["error"], "unknown schema type: bogus");

        let missing = execute_ai_tool(&mut executor, "schema.describe", serde_json::json!({}));
        assert!(!missing.ok);
        assert_eq!(missing.error.as_deref(), Some("missing schema type"));
    }

    #[test]
    fn scene_read_executor_logs_query_limit_clamping() {
        let logs: Vec<String> = (0..30).map(|n| format!("line{n}")).collect();
        let (_loaded, mut executor) = box_scene_executor(logs);

        let default = execute_ai_tool(&mut executor, "logs.query", serde_json::json!({}));
        assert!(default.ok);
        let entries = default.output.as_array().expect("logs are an array");
        assert_eq!(entries.len(), AI_LOGS_DEFAULT_LIMIT);
        assert_eq!(entries[0], "line10");
        assert_eq!(entries[19], "line29");

        let zero = execute_ai_tool(
            &mut executor,
            "logs.query",
            serde_json::json!({ "limit": 0 }),
        );
        assert_eq!(
            zero.output,
            serde_json::json!(["line29"]),
            "limit 0 clamps to 1"
        );

        let negative = execute_ai_tool(
            &mut executor,
            "logs.query",
            serde_json::json!({ "limit": -5 }),
        );
        assert_eq!(
            negative.output,
            serde_json::json!(["line29"]),
            "negative limit clamps to 1"
        );

        let huge = execute_ai_tool(
            &mut executor,
            "logs.query",
            serde_json::json!({ "limit": 999 }),
        );
        let all = huge.output.as_array().expect("logs are an array");
        assert_eq!(all.len(), 30, "limit clamps at 100, only 30 lines exist");
        assert_eq!(all[0], "line0");

        let three = execute_ai_tool(
            &mut executor,
            "logs.query",
            serde_json::json!({ "limit": 3 }),
        );
        assert_eq!(
            three.output,
            serde_json::json!(["line27", "line28", "line29"])
        );
    }

    #[test]
    fn scene_read_executor_unavailable_tool_is_inband_error() {
        let (_loaded, mut executor) = box_scene_executor(Vec::new());
        // `scene.plan` left this list when it became implemented
        // (validated plans; see the scene.plan tests below).
        for tool in ["test.run", "nope.nope"] {
            let result = execute_ai_tool(&mut executor, tool, serde_json::json!({}));
            assert!(!result.ok, "{tool} must be ok:false in ASK mode");
            let expected = format!("tool not available in ASK mode: {tool}");
            assert_eq!(result.error.as_deref(), Some(expected.as_str()));
            assert_eq!(result.output["error"], expected.as_str());
            assert_eq!(result.call_id, "call-1");
        }
    }

    #[test]
    fn scene_read_executor_scene_plan_validates_operations() {
        let (_loaded, mut executor) = box_scene_executor(Vec::new());
        // Box.glb has 2 nodes (see hierarchy_roots test).
        let operations = serde_json::json!([
            { "op": "set_translation", "node": 0, "value": [1.0, 2.0, 3.0] },
            { "op": "set_translation", "node": 1, "value": [0, -1, 2] },
        ]);
        let result = execute_ai_tool(
            &mut executor,
            "scene.plan",
            serde_json::json!({ "operations": operations.clone() }),
        );
        assert!(result.ok, "valid plan must succeed: {:?}", result.error);
        assert_eq!(result.error, None);
        assert_eq!(result.call_id, "call-1");
        assert_eq!(result.output["valid"], true);
        assert_eq!(result.output["operations"], operations, "operations echoed");
        assert_eq!(
            result.output["summary"],
            "2 operation(s) validated (not applied)"
        );

        // An empty operations list is a valid (no-op) plan.
        let empty = execute_ai_tool(
            &mut executor,
            "scene.plan",
            serde_json::json!({ "operations": [] }),
        );
        assert!(empty.ok);
        assert_eq!(empty.output["valid"], true);
        assert_eq!(
            empty.output["summary"],
            "0 operation(s) validated (not applied)"
        );
    }

    #[test]
    fn scene_read_executor_scene_plan_rejects_invalid_operations() {
        let (_loaded, mut executor) = box_scene_executor(Vec::new());
        for (arguments, expected) in [
            (serde_json::json!({}), "scene.plan: missing operations"),
            (
                serde_json::json!({ "operations": "nope" }),
                "scene.plan: operations must be an array",
            ),
            (
                serde_json::json!({ "operations": [42] }),
                "scene.plan: operation 0 must be an object",
            ),
            (
                serde_json::json!({
                    "operations": [{ "op": "rotate", "node": 0, "value": [0, 0, 0] }]
                }),
                "scene.plan: operation 0: unsupported op: rotate",
            ),
            (
                serde_json::json!({
                    "operations": [{ "op": "set_translation", "value": [0, 0, 0] }]
                }),
                "scene.plan: operation 0: invalid node",
            ),
            (
                serde_json::json!({
                    "operations": [{ "op": "set_translation", "node": 999, "value": [0, 0, 0] }]
                }),
                "scene.plan: operation 0: node index out of range",
            ),
            (
                serde_json::json!({
                    "operations": [{ "op": "set_translation", "node": 0, "value": [1, 2] }]
                }),
                "scene.plan: operation 0: value must be a finite [x, y, z] array",
            ),
            (
                serde_json::json!({
                    "operations": [{ "op": "set_translation", "node": 0, "value": [1, "x", 3] }]
                }),
                "scene.plan: operation 0: value must be a finite [x, y, z] array",
            ),
            (
                serde_json::json!({
                    "operations": [{ "op": "set_translation", "node": 0 }]
                }),
                "scene.plan: operation 0: value must be a finite [x, y, z] array",
            ),
        ] {
            let result = execute_ai_tool(&mut executor, "scene.plan", arguments);
            assert!(!result.ok, "invalid plan must be ok:false");
            assert_eq!(result.error.as_deref(), Some(expected));
            assert_eq!(result.output["error"], expected);
        }
    }

    #[test]
    fn scene_read_executor_stage_and_mutation_tools_report_unavailable() {
        let (_loaded, mut executor) = box_scene_executor(Vec::new());
        // Other stage tools: approval is still exercised upstream,
        // the executor reports not-implemented in-band.
        for tool in [
            "material.plan",
            "script.stage_patch",
            "asset.plan_import",
            "build.plan",
            "transaction.preview",
        ] {
            let result = execute_ai_tool(&mut executor, tool, serde_json::json!({}));
            assert!(!result.ok, "{tool} must be ok:false (not implemented)");
            let expected = format!("not implemented: {tool}");
            assert_eq!(result.error.as_deref(), Some(expected.as_str()));
            assert_eq!(result.output["error"], expected.as_str());
        }
        // Mutation tools on a directly constructed executor (no
        // bridge): valid `transaction.apply` arguments and any
        // `transaction.undo` reach the bridge check and report
        // the unavailable bridge.
        let applied = execute_ai_tool(
            &mut executor,
            "transaction.apply",
            serde_json::json!({
                "operations": [{ "op": "set_translation", "node": 0, "value": [1.0, 2.0, 3.0] }]
            }),
        );
        assert!(!applied.ok, "bridge-less apply must be ok:false");
        assert_eq!(
            applied.error.as_deref(),
            Some("mutation bridge unavailable")
        );
        assert_eq!(applied.output["error"], "mutation bridge unavailable");
        let undone = execute_ai_tool(&mut executor, "transaction.undo", serde_json::json!({}));
        assert!(!undone.ok, "bridge-less undo must be ok:false");
        assert_eq!(undone.error.as_deref(), Some("mutation bridge unavailable"));
        assert_eq!(undone.output["error"], "mutation bridge unavailable");
        // Invalid apply arguments fail snapshot validation before
        // the bridge is consulted (no bridge traffic either way).
        let invalid = execute_ai_tool(&mut executor, "transaction.apply", serde_json::json!({}));
        assert!(!invalid.ok);
        assert_eq!(
            invalid.error.as_deref(),
            Some("transaction.apply: missing operations")
        );
    }

    #[test]
    fn validate_apply_ops_parses_valid_and_rejects_invalid() {
        let loaded = load_scene(&box_glb_path()).expect("real Box.glb must load");
        let valid = serde_json::json!({
            "operations": [
                { "op": "set_translation", "node": 0, "value": [1.0, 2.0, 3.0] },
                { "op": "set_translation", "node": "1", "value": [0, -1, 2] },
            ]
        });
        assert_eq!(
            validate_apply_ops(&valid, &loaded.scene),
            Ok(vec![
                ApplyOp {
                    node: 0,
                    value: [1.0, 2.0, 3.0]
                },
                ApplyOp {
                    node: 1,
                    value: [0.0, -1.0, 2.0]
                },
            ])
        );
        for (arguments, expected) in [
            (serde_json::json!({}), "missing operations"),
            (
                serde_json::json!({ "operations": {} }),
                "operations must be an array",
            ),
            (
                serde_json::json!({ "operations": [42] }),
                "operation 0 must be an object",
            ),
            (
                serde_json::json!({
                    "operations": [{ "op": "rotate", "node": 0, "value": [0, 0, 0] }]
                }),
                "operation 0: unsupported op: rotate",
            ),
            (
                serde_json::json!({
                    "operations": [{ "op": "set_translation", "value": [0, 0, 0] }]
                }),
                "operation 0: invalid node",
            ),
            (
                serde_json::json!({
                    "operations": [{ "op": "set_translation", "node": 999, "value": [0, 0, 0] }]
                }),
                "operation 0: node index out of range",
            ),
            (
                serde_json::json!({
                    "operations": [{ "op": "set_translation", "node": 0, "value": [1, 2] }]
                }),
                "operation 0: value must be a finite [x, y, z] array",
            ),
            // Finite in f64 but beyond f32 range (narrows to
            // infinite f32): rejected as non-finite.
            (
                serde_json::json!({
                    "operations": [{ "op": "set_translation", "node": 0, "value": [1e100, 0, 0] }]
                }),
                "operation 0: value must be a finite [x, y, z] array",
            ),
            (
                serde_json::json!({
                    "operations": [{ "op": "set_translation", "node": 0, "value": [1, "x", 3] }]
                }),
                "operation 0: value must be a finite [x, y, z] array",
            ),
        ] {
            assert_eq!(
                validate_apply_ops(&arguments, &loaded.scene),
                Err(expected.to_owned()),
                "arguments: {arguments}"
            );
        }
    }

    #[test]
    fn execute_apply_request_applies_on_live_scene_and_undo_restores() {
        let loaded = load_scene(&box_glb_path()).expect("real Box.glb must load");
        let before = loaded.scene.nodes[0].translation;
        let mut state = test_editor_state();
        let mut doc = SceneDocument {
            loaded: Some(loaded),
        };
        // An empty apply is a successful no-op with no journal entry.
        let empty = execute_apply_request(
            &mut state,
            &mut doc,
            ApplyRequest {
                call_id: "call-0".to_owned(),
                kind: ApplyRequestKind::Apply {
                    operations: Vec::new(),
                },
            },
        );
        assert!(empty.ok);
        assert_eq!(empty.message, "applied 0 operation(s)");
        assert_eq!(state.journal.undo_depth(), 0);
        // A stale in-progress edit session is discarded by a
        // successful apply (it captured pre-apply values).
        state.translation_edit_session = Some(TranslationEditSession { node: 0, before });
        let result = execute_apply_request(
            &mut state,
            &mut doc,
            ApplyRequest {
                call_id: "call-1".to_owned(),
                kind: ApplyRequestKind::Apply {
                    operations: vec![ApplyOp {
                        node: 0,
                        value: [4.0, 5.0, 6.0],
                    }],
                },
            },
        );
        assert!(result.ok, "apply must succeed: {}", result.message);
        assert_eq!(result.call_id, "call-1");
        assert_eq!(result.message, "applied 1 operation(s) via ai apply call-1");
        let doc_loaded = doc.loaded.as_ref().expect("scene still loaded");
        assert_eq!(doc_loaded.scene.nodes[0].translation, [4.0, 5.0, 6.0]);
        assert_eq!(state.journal.undo_depth(), 1);
        assert_eq!(
            state.model_generation, 0,
            "translation applies never bump the generation (manual-edit semantics)"
        );
        assert_eq!(state.translation_edit_session, None);
        // Undo through the same bridge restores the live `before`.
        let undone = execute_apply_request(
            &mut state,
            &mut doc,
            ApplyRequest {
                call_id: "call-2".to_owned(),
                kind: ApplyRequestKind::Undo,
            },
        );
        assert!(undone.ok, "undo must succeed: {}", undone.message);
        assert_eq!(undone.message, "undone most recent transaction");
        let doc_loaded = doc.loaded.as_ref().expect("scene still loaded");
        assert_eq!(doc_loaded.scene.nodes[0].translation, before);
        assert_eq!(state.journal.undo_depth(), 0);
        assert_eq!(state.journal.redo_depth(), 1);
    }

    #[test]
    fn execute_apply_request_rejects_stale_node_against_live_scene() {
        let loaded = load_scene(&box_glb_path()).expect("real Box.glb must load");
        // Worker-side validation passes against the snapshot…
        let operations = validate_apply_ops(
            &serde_json::json!({
                "operations": [{ "op": "set_translation", "node": 1, "value": [7.0, 8.0, 9.0] }]
            }),
            &loaded.scene,
        )
        .expect("node 1 exists in the snapshot");
        // …but the live scene no longer has node 1.
        let mut live = loaded.clone();
        live.scene.nodes.truncate(1);
        let before = live.scene.nodes[0].translation;
        let mut state = test_editor_state();
        let mut doc = SceneDocument { loaded: Some(live) };
        let revision_before = state.journal.revision();
        let result = execute_apply_request(
            &mut state,
            &mut doc,
            ApplyRequest {
                call_id: "call-1".to_owned(),
                kind: ApplyRequestKind::Apply { operations },
            },
        );
        assert!(!result.ok, "stale node must fail live re-validation");
        assert_eq!(
            result.message,
            "transaction.apply: operation 0: node 1 out of range"
        );
        let doc_loaded = doc.loaded.as_ref().expect("scene still loaded");
        assert_eq!(
            doc_loaded.scene.nodes[0].translation, before,
            "failed apply leaves the document unchanged"
        );
        assert_eq!(state.journal.undo_depth(), 0, "journal unchanged");
        assert_eq!(state.journal.revision(), revision_before);
        // Non-finite values are likewise rejected main-side.
        let non_finite = execute_apply_request(
            &mut state,
            &mut doc,
            ApplyRequest {
                call_id: "call-2".to_owned(),
                kind: ApplyRequestKind::Apply {
                    operations: vec![ApplyOp {
                        node: 0,
                        value: [f32::NAN, 0.0, 0.0],
                    }],
                },
            },
        );
        assert!(!non_finite.ok);
        assert_eq!(
            non_finite.message,
            "transaction.apply: operation 0: value must be finite"
        );
        assert_eq!(state.journal.undo_depth(), 0);
    }

    #[test]
    fn execute_apply_request_undo_undoes_manual_entry_and_reports_empty_journal() {
        let loaded = load_scene(&box_glb_path()).expect("real Box.glb must load");
        let before = loaded.scene.nodes[0].translation;
        let mut state = test_editor_state();
        let mut doc = SceneDocument {
            loaded: Some(loaded),
        };
        // A *manual* journal entry (the same execute the Inspector
        // slider finish path runs)…
        execute_set_translation(&mut state.journal, &mut doc, 0, before, [9.0, 9.0, 9.0])
            .expect("manual translation execute must succeed");
        assert_eq!(state.journal.undo_depth(), 1);
        // …is what `transaction.undo` undoes (most recent entry,
        // whatever its origin — no AI-only undo stack in v1).
        let undone = execute_apply_request(
            &mut state,
            &mut doc,
            ApplyRequest {
                call_id: "call-1".to_owned(),
                kind: ApplyRequestKind::Undo,
            },
        );
        assert!(undone.ok, "undo must succeed: {}", undone.message);
        let doc_loaded = doc.loaded.as_ref().expect("scene still loaded");
        assert_eq!(doc_loaded.scene.nodes[0].translation, before);
        // With the entry consumed, a further undo reports empty.
        let again = execute_apply_request(
            &mut state,
            &mut doc,
            ApplyRequest {
                call_id: "call-2".to_owned(),
                kind: ApplyRequestKind::Undo,
            },
        );
        assert!(!again.ok);
        assert_eq!(again.message, "nothing to undo");
    }

    #[test]
    fn note_ai_apply_applied_appends_formatted_line() {
        let mut state = test_editor_state();
        note_ai_apply_applied(
            &mut state,
            "call-7",
            true,
            "applied 1 operation(s) via ai apply call-7",
        );
        assert_eq!(
            state.ai.output_lines,
            vec!["applied call-7: ok=true (applied 1 operation(s) via ai apply call-7)"]
        );
        note_ai_apply_applied(&mut state, "call-8", false, "nothing to undo");
        assert_eq!(
            state.ai.output_lines.last().map(String::as_str),
            Some("applied call-8: ok=false (nothing to undo)")
        );
    }

    #[test]
    fn handle_ai_completion_approval_requested_sets_pending_and_done_clears() {
        let mut panel = AiPanelState::new();
        panel.running = true;
        let summary = PendingApproval {
            call_id: "call-9".to_owned(),
            tool: "scene.plan".to_owned(),
            risk: ToolRisk::StageOnly,
            arguments_preview: "{\"operations\":[]}".to_owned(),
        };
        handle_ai_completion(
            &mut panel,
            AiWorkerMsg::ApprovalRequested {
                summary: summary.clone(),
            },
        );
        assert_eq!(panel.pending_approval, Some(summary));
        assert_eq!(panel.output_lines, vec!["approval needed: scene.plan"]);
        assert!(panel.running, "approval request alone does not end the run");
        assert_eq!(panel.approval_decision, None);

        handle_ai_completion(&mut panel, AiWorkerMsg::Done(Ok(RunnerOutcome::Cancelled)));
        assert_eq!(panel.pending_approval, None, "Done clears the pending card");
        assert_eq!(panel.approval_decision, None);
        assert!(!panel.running);
        assert_eq!(panel.status.as_deref(), Some("cancelled"));
    }

    #[test]
    fn pending_approval_from_proposal_truncates_preview() {
        let spec = default_catalog()
            .get("scene.plan")
            .expect("scene.plan is in the default catalog")
            .clone();
        let long_args = "x".repeat(500);
        let proposal = ToolProposal::new(
            ToolCall {
                id: "call-1".to_owned(),
                tool: "scene.plan".to_owned(),
                arguments: serde_json::json!({ "blob": long_args }),
            },
            &spec,
            dabi_ai_protocol::WorldRevision(0),
            AiRunId(1),
        );
        let summary = PendingApproval::from_proposal(&proposal);
        assert_eq!(summary.call_id, "call-1");
        assert_eq!(summary.tool, "scene.plan");
        assert_eq!(summary.risk, ToolRisk::StageOnly);
        assert_eq!(summary.arguments_preview.chars().count(), 300);
        assert_eq!(
            truncate_approval_preview("short"),
            "short",
            "short previews pass through unchanged"
        );
    }

    #[test]
    fn ai_env_config_defaults_are_local() {
        let cfg = ai_env_config(|_| None);
        assert_eq!(cfg.endpoint, AI_DEFAULT_ENDPOINT);
        assert_eq!(cfg.endpoint, "http://127.0.0.1:11434/v1");
        assert_eq!(cfg.model, "llama3.1");
        assert!(!cfg.api_key_present);
        assert!(cfg.local_only);
        assert_eq!(
            ai_env_summary(&cfg),
            "endpoint http://127.0.0.1:11434/v1 · model llama3.1 · key none · local"
        );

        // Empty/whitespace values count as unset.
        let blank = ai_env_config(|name| {
            Some(if name == "DABI_AI_API_KEY" {
                "   ".to_owned()
            } else {
                String::new()
            })
        });
        assert_eq!(blank.endpoint, AI_DEFAULT_ENDPOINT);
        assert_eq!(blank.model, AI_DEFAULT_LOCAL_MODEL);
        assert!(!blank.api_key_present);
    }

    #[test]
    fn ai_env_config_openai_defaults_and_key_presence() {
        let cfg = ai_env_config(|name| match name {
            "DABI_AI_ENDPOINT" => Some("https://api.openai.com/v1".to_owned()),
            "DABI_AI_API_KEY" => Some("sk-secret-value".to_owned()),
            _ => None,
        });
        assert_eq!(cfg.model, "gpt-4o-mini");
        assert!(cfg.api_key_present);
        assert!(!cfg.local_only);
        let summary = ai_env_summary(&cfg);
        assert_eq!(
            summary,
            "endpoint https://api.openai.com/v1 · model gpt-4o-mini · key set · remote"
        );
        assert!(
            !summary.contains("sk-secret"),
            "the key value must never appear in the summary/config display"
        );

        // An explicit model always wins over the endpoint default.
        let custom = ai_env_config(|name| match name {
            "DABI_AI_ENDPOINT" => Some("https://api.openai.com/v1".to_owned()),
            "DABI_AI_MODEL" => Some("my-model".to_owned()),
            _ => None,
        });
        assert_eq!(custom.model, "my-model");
        assert!(!custom.api_key_present);
    }

    #[test]
    fn ai_env_config_loopback_heuristic_table() {
        for (endpoint, expected) in [
            ("http://127.0.0.1:11434/v1", true),
            ("http://localhost:11434/v1", true),
            ("http://[::1]:11434/v1", true),
            ("http://user@localhost:8080/v1", true),
            ("127.0.0.1:11434/v1", true),
            ("https://api.openai.com/v1", false),
            ("https://example.com/v1", false),
            ("http://127.0.0.1.evil.com/v1", false),
            ("http://192.168.1.20:11434/v1", false),
        ] {
            let cfg =
                ai_env_config(|name| (name == "DABI_AI_ENDPOINT").then(|| endpoint.to_owned()));
            assert_eq!(cfg.local_only, expected, "endpoint {endpoint}");
            assert_eq!(cfg.endpoint, endpoint);
        }
    }

    #[test]
    fn build_provider_requires_key_for_openai_only() {
        let openai = ai_env_config(|name| {
            (name == "DABI_AI_ENDPOINT").then(|| "https://api.openai.com/v1".to_owned())
        });
        let missing = build_provider(&openai, None)
            .err()
            .expect("openai endpoint without a key must fail");
        assert_eq!(
            missing,
            "API key required for remote endpoint (set DABI_AI_API_KEY)"
        );
        // An empty key is no key.
        assert!(
            build_provider(&openai, Some(String::new())).is_err(),
            "empty key must still fail for openai.com"
        );
        let with_key = build_provider(&openai, Some("sk-test".to_owned()))
            .expect("openai endpoint with a key builds (no network call)");
        assert_eq!(with_key.id(), "openai-compatible");
        assert!(with_key.capabilities().tool_calling);

        let local = ai_env_config(|_| None);
        let keyless = build_provider(&local, None)
            .expect("local endpoint builds without a key (no network call)");
        assert_eq!(keyless.id(), "openai-compatible");
    }

    #[test]
    fn build_ai_run_request_shape() {
        let cfg = ai_env_config(|_| None);
        let req = build_ai_run_request(&cfg, "what meshes are loaded?");
        assert_eq!(req.run_id, AiRunId(1));
        assert_eq!(req.model.provider_id, "openai-compatible");
        assert_eq!(req.model.model, "llama3.1");
        assert_eq!(req.model.endpoint, "http://127.0.0.1:11434/v1");
        assert!(req.model.local_only);
        assert_eq!(req.messages.len(), 1);
        assert_eq!(req.messages[0].role, ChatRole::User);
        assert_eq!(req.messages[0].content, "what meshes are loaded?");
        assert_eq!(req.tools.len(), default_catalog().len());
        assert!(
            req.tools.iter().any(|spec| spec.name == "scene.inspect"),
            "catalog specs are offered initially (runner refreshes per round)"
        );
    }

    #[test]
    fn format_ai_event_line_table() {
        let call = ToolCall {
            id: "c1".to_owned(),
            tool: "scene.inspect".to_owned(),
            arguments: serde_json::json!({ "entity_id": "x" }),
        };
        assert_eq!(
            format_ai_event_line(&AiEvent::RunStarted { run: AiRunId(1) }),
            "run started"
        );
        assert_eq!(
            format_ai_event_line(&AiEvent::ToolProposed { call: call.clone() }),
            "proposed: scene.inspect({\"entity_id\":\"x\"})"
        );
        assert_eq!(
            format_ai_event_line(&AiEvent::ToolStaged {
                call_id: "c1".to_owned()
            }),
            "staged: c1"
        );
        assert_eq!(
            format_ai_event_line(&AiEvent::ToolApproved {
                call_id: "c1".to_owned()
            }),
            "approved: c1"
        );
        assert_eq!(
            format_ai_event_line(&AiEvent::ToolRejected {
                call_id: "c1".to_owned()
            }),
            "rejected: c1"
        );
        assert_eq!(
            format_ai_event_line(&AiEvent::ToolExecuted {
                result: ToolResult {
                    call_id: "c1".to_owned(),
                    ok: true,
                    output: serde_json::json!({}),
                    error: None,
                },
            }),
            "executed: c1 ok=true"
        );
        assert_eq!(
            format_ai_event_line(&AiEvent::ToolExecuted {
                result: ToolResult {
                    call_id: "c2".to_owned(),
                    ok: false,
                    output: serde_json::json!({ "error": "boom" }),
                    error: Some("boom".to_owned()),
                },
            }),
            "executed: c2 ok=false"
        );
        assert_eq!(
            format_ai_event_line(&AiEvent::RunFinished {
                run: AiRunId(1),
                usage: UsageReport::default(),
            }),
            "run finished (see status)"
        );
    }

    #[test]
    fn format_runner_outcome_table() {
        assert_eq!(
            format_runner_outcome(&RunnerOutcome::Completed {
                usage: UsageReport {
                    prompt_tokens: 12,
                    completion_tokens: 34,
                    tool_calls: 1,
                    estimated_cost_usd: None,
                },
            }),
            "done: 12 prompt / 34 completion tokens"
        );
        assert_eq!(
            format_runner_outcome(&RunnerOutcome::Cancelled),
            "cancelled"
        );
        assert_eq!(
            format_runner_outcome(&RunnerOutcome::BudgetExhausted {
                reason: "iterations".to_owned(),
            }),
            "budget exhausted: iterations"
        );
    }

    #[test]
    fn handle_ai_completion_transitions_and_cap() {
        let mut panel = AiPanelState::new();
        panel.running = true;
        panel.cancel_token = Some(CancellationToken::new());
        handle_ai_completion(
            &mut panel,
            AiWorkerMsg::Event(AiEvent::ToolStaged {
                call_id: "c1".to_owned(),
            }),
        );
        assert_eq!(panel.output_lines, vec!["staged: c1"]);
        assert!(panel.running, "events alone do not end the run");
        assert_eq!(panel.status, None);

        handle_ai_completion(
            &mut panel,
            AiWorkerMsg::Done(Ok(RunnerOutcome::Completed {
                usage: UsageReport {
                    prompt_tokens: 3,
                    completion_tokens: 4,
                    tool_calls: 0,
                    estimated_cost_usd: None,
                },
            })),
        );
        assert!(!panel.running);
        assert!(panel.cancel_token.is_none());
        assert_eq!(
            panel.status.as_deref(),
            Some("done: 3 prompt / 4 completion tokens")
        );

        panel.running = true;
        handle_ai_completion(&mut panel, AiWorkerMsg::Done(Ok(RunnerOutcome::Cancelled)));
        assert!(!panel.running);
        assert_eq!(panel.status.as_deref(), Some("cancelled"));

        handle_ai_completion(
            &mut panel,
            AiWorkerMsg::Done(Ok(RunnerOutcome::BudgetExhausted {
                reason: "tool_calls".to_owned(),
            })),
        );
        assert_eq!(
            panel.status.as_deref(),
            Some("budget exhausted: tool_calls")
        );

        handle_ai_completion(&mut panel, AiWorkerMsg::Done(Err("boom".to_owned())));
        assert!(!panel.running);
        assert_eq!(panel.status.as_deref(), Some("failed: boom"));

        // Transcript cap: drop-oldest at AI_OUTPUT_LINE_CAP.
        let mut capped = AiPanelState::new();
        for n in 0..150 {
            handle_ai_completion(
                &mut capped,
                AiWorkerMsg::Event(AiEvent::ToolStaged {
                    call_id: format!("c{n}"),
                }),
            );
        }
        assert_eq!(capped.output_lines.len(), AI_OUTPUT_LINE_CAP);
        assert_eq!(capped.output_lines[0], "staged: c50");
        assert_eq!(capped.output_lines[99], "staged: c149");
    }

    #[test]
    fn can_ask_gating() {
        let mut panel = AiPanelState::new();
        assert_eq!(panel.prompt_draft, "");
        assert!(!panel.running);
        assert_eq!(panel.spawn_request, None);
        assert!(!can_ask(&panel));
        assert!(!panel.can_ask());
        panel.prompt_draft = "   ".to_owned();
        assert!(!can_ask(&panel), "whitespace-only draft cannot ask");
        panel.prompt_draft = "describe the scene".to_owned();
        assert!(can_ask(&panel));
        assert!(panel.can_ask());
        panel.running = true;
        assert!(!can_ask(&panel), "a running panel cannot ask again");
    }

    /// Explicitly-labeled stub provider for ASK wiring tests only:
    /// proposes one fixed tool call on its first round and nothing
    /// afterwards. No network is involved.
    struct StubAskProvider {
        tool: &'static str,
        rounds: u32,
    }

    impl AiProvider for StubAskProvider {
        fn id(&self) -> &'static str {
            "stub-for-test"
        }

        fn capabilities(&self) -> dabi_ai_protocol::ProviderCapabilities {
            dabi_ai_protocol::ProviderCapabilities::default()
        }

        fn run(
            &mut self,
            _req: &AiRunRequest,
            _cancel: &CancellationToken,
            events: &mut dyn FnMut(AiEvent),
        ) -> Result<UsageReport, ProtocolError> {
            self.rounds += 1;
            if self.rounds == 1 {
                events(AiEvent::ToolProposed {
                    call: ToolCall {
                        id: "stub-call".to_owned(),
                        tool: self.tool.to_owned(),
                        arguments: serde_json::json!({}),
                    },
                });
                Ok(UsageReport {
                    prompt_tokens: 10,
                    completion_tokens: 5,
                    tool_calls: 1,
                    estimated_cost_usd: None,
                })
            } else {
                Ok(UsageReport {
                    prompt_tokens: 3,
                    completion_tokens: 2,
                    tool_calls: 0,
                    estimated_cost_usd: None,
                })
            }
        }
    }

    #[test]
    fn ask_runner_executes_read_only_and_rejects_stage() {
        // Read-only tool: auto-approved, executed by the snapshot
        // executor, run completes with summed usage. Stub provider
        // only — no network.
        let (_loaded, mut executor) = box_scene_executor(Vec::new());
        let mut provider = StubAskProvider {
            tool: "scene.inspect",
            rounds: 0,
        };
        let mut runner = AiRunner::new(default_catalog());
        let cfg = ai_env_config(|_| None);
        let req = build_ai_run_request(&cfg, "inspect the scene");
        let policy = ApprovalPolicy {
            auto_approve_read_only: true,
            auto_approve_stage: false,
        };
        let mut collected: Vec<AiEvent> = Vec::new();
        let outcome = runner
            .run(
                &mut provider,
                &mut executor,
                req,
                &policy,
                &RunnerLimits::default(),
                &CancellationToken::new(),
                &mut |event| collected.push(event),
            )
            .expect("stub run must not error");
        match &outcome {
            RunnerOutcome::Completed { usage } => {
                assert_eq!(usage.prompt_tokens, 13);
                assert_eq!(usage.completion_tokens, 7);
            }
            other => panic!("expected Completed, got {other:?}"),
        }
        let executed_ok = collected.iter().any(|event| {
            matches!(event, AiEvent::ToolExecuted { result } if result.call_id == "stub-call" && result.ok && result.output["meshes"] == 1)
        });
        assert!(executed_ok, "read-only tool must execute: {collected:?}");

        // Stage tool under the ASK policy: rejected by the runner,
        // executor never runs it, run still completes.
        let (_loaded2, mut executor2) = box_scene_executor(Vec::new());
        let mut provider2 = StubAskProvider {
            tool: "scene.plan",
            rounds: 0,
        };
        let mut runner2 = AiRunner::new(default_catalog());
        let req2 = build_ai_run_request(&cfg, "plan something");
        let mut collected2: Vec<AiEvent> = Vec::new();
        let outcome2 = runner2
            .run(
                &mut provider2,
                &mut executor2,
                req2,
                &policy,
                &RunnerLimits::default(),
                &CancellationToken::new(),
                &mut |event| collected2.push(event),
            )
            .expect("stub run must not error");
        assert!(matches!(outcome2, RunnerOutcome::Completed { .. }));
        assert!(
            collected2.iter().any(
                |event| matches!(event, AiEvent::ToolRejected { call_id } if call_id == "stub-call")
            ),
            "stage tool must be rejected in ASK mode: {collected2:?}"
        );
        assert!(
            !collected2
                .iter()
                .any(|event| matches!(event, AiEvent::ToolExecuted { .. })),
            "rejected tool must never execute: {collected2:?}"
        );
    }

    #[test]
    fn draw_ai_tab_executes_without_gpu_and_sets_no_spawn_without_click() {
        let mut state = test_editor_state();
        state.dock_state = egui_dock::DockState::new(vec![EditorTab::Ai]);
        state.ai.prompt_draft = "describe the loaded meshes".to_owned();
        let mut loaded_slot = Some(load_scene(&box_glb_path()).expect("real Box.glb must load"));
        draw_one_frame(&mut state, &mut loaded_slot);
        // No click was injected: the host-consumed spawn flag stays
        // clear (main.rs consumes it after a real Ask click), and
        // the pure gate reports the draft askable.
        assert_eq!(state.ai.spawn_request, None);
        assert!(can_ask(&state.ai));
        assert!(!state.ai.running);
    }

    #[test]
    fn draw_ai_tab_with_pending_approval_executes_and_keeps_pending_without_click() {
        // egui click injection is not available in these headless
        // draw tests (same convention as the other tab draw tests):
        // with a pending approval pre-set, one draw pass must
        // execute the approval card without panicking and leave
        // the pending summary, the (unset) decision, the transcript
        // and the spawn flag untouched — a real click is what sets
        // `approval_decision` and clears the card (host-forwarded
        // after the UI pass in `main.rs`).
        let mut state = test_editor_state();
        state.dock_state = egui_dock::DockState::new(vec![EditorTab::Ai]);
        state.ai.prompt_draft = "plan a move".to_owned();
        state.ai.running = true;
        state.ai.output_lines = vec!["approval needed: scene.plan".to_owned()];
        let pending = PendingApproval {
            call_id: "call-1".to_owned(),
            tool: "scene.plan".to_owned(),
            risk: ToolRisk::StageOnly,
            arguments_preview: "{\"operations\":[]}".to_owned(),
        };
        state.ai.pending_approval = Some(pending.clone());
        let mut loaded_slot = Some(load_scene(&box_glb_path()).expect("real Box.glb must load"));
        draw_one_frame(&mut state, &mut loaded_slot);
        assert_eq!(state.ai.pending_approval, Some(pending));
        assert_eq!(state.ai.approval_decision, None, "no click was injected");
        assert_eq!(
            state.ai.output_lines,
            vec!["approval needed: scene.plan"],
            "draw alone appends no transcript lines"
        );
        assert_eq!(state.ai.spawn_request, None);
    }

    #[test]
    fn extract_prefab_box_whole_scene_and_fox_bone_subtree() {
        // Box root 0 spans the whole 2-node / 1-mesh scene.
        let loaded = load_scene(&box_glb_path()).expect("real Box.glb must load");
        let prefab = extract_prefab(&loaded.scene, 0).expect("extract Box root");
        assert_eq!(prefab.name, "Prefab", "unnamed root falls back to Prefab");
        assert_eq!(prefab.template.nodes.len(), 2);
        assert_eq!(prefab.template.meshes.len(), 1);
        assert_eq!(prefab.template.nodes[0].children, vec![1]);
        assert_eq!(prefab.template.nodes[1].mesh, Some(0));

        // Fox node 2 is the `_rootJoint` bone subtree: the skin is
        // referenced by the mesh node outside the subtree, so the
        // v1 all-or-nothing rule skips it (documented loss).
        let fox = load_scene(&fox_glb_path()).expect("real Fox.glb must load");
        assert_eq!(fox.scene.nodes[2].name, "_rootJoint");
        let bones = extract_prefab(&fox.scene, 2).expect("extract Fox bones");
        assert_eq!(bones.name, "_rootJoint");
        assert!(bones.template.nodes.len() > 1);
        assert_eq!(bones.template.skins.len(), 0);
        assert!(
            bones.template.nodes.iter().all(|node| node.skin.is_none()),
            "skipped skin leaves template node.skin None"
        );
        // All clips ride along (channels filtered to the subtree).
        assert_eq!(bones.template.animations.len(), fox.scene.animations.len());
        assert!(
            bones
                .template
                .animations
                .iter()
                .flat_map(|clip| &clip.channels)
                .all(|channel| channel.target_node < bones.template.nodes.len())
        );
        // Out-of-range root is an Err, not a panic.
        assert!(extract_prefab(&fox.scene, 999).is_err());
    }

    #[test]
    fn extract_prefab_skin_all_or_nothing_and_body_filter() {
        use dabi_asset_types::{BodyDef, BodyKindData, ShapeData, SkinData};
        let scene = CanonicalScene {
            nodes: vec![
                NodeData {
                    name: "root".to_owned(),
                    children: vec![1],
                    ..NodeData::default()
                },
                NodeData {
                    name: "j".to_owned(),
                    skin: Some(0),
                    ..NodeData::default()
                },
            ],
            skins: vec![SkinData {
                name: "s".to_owned(),
                joints: vec![0, 1],
                inverse_bind_matrices: vec![[1.0; 16], [1.0; 16]],
                skeleton: Some(0),
            }],
            bodies: vec![
                BodyDef {
                    node: 0,
                    kind: BodyKindData::Static,
                    shape: ShapeData::Ball { radius: 1.0 },
                    ccd: false,
                },
                BodyDef {
                    node: 1,
                    kind: BodyKindData::Static,
                    shape: ShapeData::Ball { radius: 1.0 },
                    ccd: false,
                },
            ],
            ..CanonicalScene::default()
        };
        // Whole-scene extraction: every joint inside -> skin kept.
        let whole = extract_prefab(&scene, 0).expect("extract whole");
        assert_eq!(whole.template.skins.len(), 1);
        assert_eq!(whole.template.skins[0].joints, vec![0, 1]);
        assert_eq!(whole.template.bodies.len(), 2);
        assert!(
            whole.template.audios.is_empty(),
            "audios are not node-bound"
        );
        // Bone-only extraction: joint 0 is outside -> skin skipped,
        // and only the body bound inside survives.
        let bone = extract_prefab(&scene, 1).expect("extract bone");
        assert_eq!(bone.template.skins.len(), 0);
        assert_eq!(bone.template.nodes[0].skin, None);
        assert_eq!(bone.template.bodies.len(), 1);
        assert_eq!(bone.template.bodies[0].node, 0);
    }

    #[test]
    fn prefab_save_path_naming_table() {
        let cases: [(PathBuf, &str, PathBuf); 3] = [
            (
                PathBuf::from("fixtures/glb/Box.glb"),
                "crate",
                PathBuf::from("fixtures/glb/Box_crate.dabiprefab"),
            ),
            (
                PathBuf::from("Box.glb"),
                "My Node!",
                PathBuf::from("Box_My_Node_.dabiprefab"),
            ),
            (
                PathBuf::from("/tmp/models/Fox.glb"),
                "",
                PathBuf::from("/tmp/models/Fox_Prefab.dabiprefab"),
            ),
        ];
        for (source, node_name, expected) in cases {
            assert_eq!(
                prefab_save_path_for(&source, node_name),
                expected,
                "source={source:?} node={node_name:?}"
            );
        }
        // `_`/`-` survive, `.`/`/` sanitize to `_`.
        assert_eq!(
            prefab_save_path_for(Path::new("archive.tar.glb"), "_rootJoint-1.a/b"),
            PathBuf::from("archive.tar__rootJoint-1_a_b.dabiprefab")
        );
    }

    #[test]
    fn node_label_prefab_suffix_and_fallbacks() {
        let mut scene = CanonicalScene::default();
        scene.prefabs.push(PrefabData {
            name: "crate".to_owned(),
            template: CanonicalScene::default(),
        });
        scene.nodes = vec![
            NodeData {
                name: "inst".to_owned(),
                prefab_source: Some(0),
                ..NodeData::default()
            },
            NodeData {
                name: "plain".to_owned(),
                ..NodeData::default()
            },
            NodeData {
                name: String::new(),
                prefab_source: Some(9),
                ..NodeData::default()
            },
        ];
        assert_eq!(node_label(&scene, 0), "inst [prefab:crate]");
        assert_eq!(node_label(&scene, 1), "plain");
        assert_eq!(node_label(&scene, 2), "#2 [prefab:#9]");
        assert_eq!(node_label(&scene, 99), "#99");
    }

    fn synthetic_prefab() -> PrefabData {
        PrefabData {
            name: "crate".to_owned(),
            template: CanonicalScene {
                name: "crate".to_owned(),
                nodes: vec![
                    NodeData {
                        name: "crate".to_owned(),
                        children: vec![1],
                        ..NodeData::default()
                    },
                    NodeData {
                        name: "lid".to_owned(),
                        mesh: Some(0),
                        ..NodeData::default()
                    },
                ],
                meshes: vec![MeshData {
                    name: "box".to_owned(),
                    ..MeshData::default()
                }],
                materials: vec![dabi_asset_types::MaterialData::default()],
                ..CanonicalScene::default()
            },
        }
    }

    #[test]
    fn try_instantiate_prefab_journal_undo_redo_truncates() {
        let mut state = test_editor_state();
        let mut doc = SceneDocument {
            loaded: Some(load_scene(&box_glb_path()).expect("real Box.glb must load")),
        };
        let before = doc.loaded.as_ref().expect("loaded").scene.clone();
        state.camera_target = Some([1.0, 2.0, 3.0]);

        try_instantiate_prefab(&mut state, &mut doc, Ok(synthetic_prefab()));
        let scene = &doc.loaded.as_ref().expect("loaded").scene;
        assert_eq!(scene.prefabs.len(), 1);
        assert_eq!(scene.nodes.len(), before.nodes.len() + 2);
        assert_eq!(scene.meshes.len(), before.meshes.len() + 1);
        // First root (template node 0 appended after Box's 2 nodes).
        assert_eq!(state.selected_node, Some(2));
        assert_eq!(state.camera_target, None, "fresh content framing");
        assert_eq!(
            scene.nodes[2].prefab_source,
            Some(0),
            "instance root marked"
        );
        assert_eq!(state.model_generation, 0, "in-place mutation: no bump");
        assert_eq!(state.journal.undo_depth(), 1);

        assert!(state.apply_undo(&mut doc));
        assert_eq!(
            doc.loaded.as_ref().expect("loaded").scene,
            before,
            "undo truncates every vector back to the pre-instantiation scene"
        );
        assert!(state.apply_redo(&mut doc));
        let scene = &doc.loaded.as_ref().expect("loaded").scene;
        assert_eq!(scene.prefabs.len(), 1, "redo re-registers the prefab");
        assert_eq!(scene.nodes.len(), before.nodes.len() + 2);
    }

    #[test]
    fn try_instantiate_prefab_errors_leave_scene_untouched() {
        let mut state = test_editor_state();
        let mut doc = SceneDocument {
            loaded: Some(load_scene(&box_glb_path()).expect("real Box.glb must load")),
        };
        let before = doc.loaded.as_ref().expect("loaded").scene.clone();
        // Zero-node prefab: instantiate validation Err, no mutation,
        // no journal entry.
        try_instantiate_prefab(
            &mut state,
            &mut doc,
            Ok(PrefabData {
                name: "empty".to_owned(),
                template: CanonicalScene::default(),
            }),
        );
        assert_eq!(doc.loaded.as_ref().expect("loaded").scene, before);
        assert!(state.load_error.is_some());
        assert_eq!(state.journal.undo_depth(), 0);
        assert_eq!(state.selected_node, None);

        // Load failure (invalid prefab file) sets load_error only.
        state.load_error = None;
        try_instantiate_prefab(&mut state, &mut doc, Err("bad prefab file".to_owned()));
        assert_eq!(state.load_error.as_deref(), Some("bad prefab file"));
        assert_eq!(doc.loaded.as_ref().expect("loaded").scene, before);

        // No scene loaded at all.
        let mut empty_doc = SceneDocument::default();
        try_instantiate_prefab(&mut state, &mut empty_doc, Ok(synthetic_prefab()));
        assert_eq!(state.load_error.as_deref(), Some("no scene loaded"));
    }

    #[test]
    fn apply_save_prefab_action_writes_sibling_and_refreshes() {
        let dir = TempDir::new("save_prefab");
        let mut loaded = load_scene(&box_glb_path()).expect("real Box.glb must load");
        loaded.source_path = dir.path.join("Box.glb");
        let mut state = test_editor_state();
        state.asset_dir_text = dir.path.to_string_lossy().into_owned();

        let target = apply_save_prefab_action(&mut state, &loaded, 0).expect("save prefab");
        assert_eq!(target, dir.path.join("Box_Prefab.dabiprefab"));
        assert_eq!(
            state.prefab_status.as_deref(),
            Some(format!("Saved prefab: {}", target.display()).as_str())
        );
        let saved = dabi_scene::load_prefab(&target).expect("saved prefab loads");
        assert_eq!(saved.template.nodes.len(), 2);
        assert_eq!(saved.template.meshes.len(), 1);
        assert!(
            state
                .asset_entries
                .iter()
                .any(|entry| entry.file_name == "Box_Prefab.dabiprefab"),
            "refresh_assets must list the new prefab: {:?}",
            state.asset_entries
        );

        // Out-of-range root: Err recorded in load_error.
        let error = apply_save_prefab_action(&mut state, &loaded, 99).expect_err("bad root");
        assert!(error.contains("out of range"), "{error}");
        assert_eq!(state.load_error.as_deref(), Some(error.as_str()));
    }

    #[test]
    fn list_asset_files_includes_dabiprefab_case_insensitive() {
        let dir = TempDir::new("list_prefab");
        for name in ["a.dabiprefab", "B.DABIPREFAB", "c.glb", "d.txt"] {
            std::fs::write(dir.path.join(name), b"x").expect("write fixture");
        }
        std::fs::create_dir(dir.path.join("e.dabiprefab")).expect("prefab-named dir");
        let entries = list_asset_files(&dir.path);
        let names: Vec<&str> = entries.iter().map(|e| e.file_name.as_str()).collect();
        assert_eq!(names, vec!["B.DABIPREFAB", "a.dabiprefab", "c.glb"]);
        // The glb-only filter still excludes prefabs.
        let glb_names: Vec<String> = list_glb_assets(&dir.path)
            .into_iter()
            .map(|entry| entry.file_name)
            .collect();
        assert_eq!(glb_names, vec!["c.glb"]);
        assert!(is_prefab_asset(Path::new("x.DABIPREFAB")));
        assert!(!is_prefab_asset(Path::new("x.glb")));
    }

    #[test]
    fn assets_tab_draws_with_dabiprefab_entry_without_click() {
        // Draw-only proof (no click injection, same convention as the
        // other tab draw tests): a `.dabiprefab` entry lists and the
        // tab draws; the scene is untouched until a real click.
        let dir = TempDir::new("draw_prefab");
        let prefab_path = dir.path.join("crate.dabiprefab");
        dabi_scene::save_prefab(&prefab_path, &synthetic_prefab()).expect("write prefab");
        let mut state = test_editor_state();
        state.asset_dir_text = dir.path.to_string_lossy().into_owned();
        refresh_assets(&mut state);
        assert!(
            state
                .asset_entries
                .iter()
                .any(|entry| entry.file_name == "crate.dabiprefab")
        );
        state.dock_state = egui_dock::DockState::new(vec![EditorTab::Assets]);
        let mut loaded_slot = Some(load_scene(&box_glb_path()).expect("real Box.glb must load"));
        let nodes_before = loaded_slot.as_ref().expect("loaded").scene.nodes.len();
        draw_one_frame(&mut state, &mut loaded_slot);
        assert_eq!(
            loaded_slot.as_ref().expect("loaded").scene.nodes.len(),
            nodes_before,
            "draw alone must not instantiate (no click)"
        );
        assert_eq!(state.load_error, None);
    }

    /// Box scene + the synthetic two-node crate prefab instantiated
    /// through the journal: returns `(state, doc, root, child)`
    /// where the instance root and its `lid` child were appended
    /// after Box's two nodes (root 2, child 3 for the real Box).
    fn instantiated_crate_doc() -> (EditorState, SceneDocument, usize, usize) {
        let mut state = test_editor_state();
        let mut doc = SceneDocument {
            loaded: Some(load_scene(&box_glb_path()).expect("real Box.glb must load")),
        };
        try_instantiate_prefab(&mut state, &mut doc, Ok(synthetic_prefab()));
        let root = state.selected_node.expect("instantiate selects its root");
        let child = doc.loaded.as_ref().expect("doc").scene.nodes[root].children[0];
        (state, doc, root, child)
    }

    #[test]
    fn prefab_override_set_command_roundtrip_live_and_stored() {
        let (mut state, mut doc, root, child) = instantiated_crate_doc();
        let scene = &doc.loaded.as_ref().expect("doc").scene;
        assert_eq!(scene.nodes[root].prefab_source, Some(0));
        assert_eq!(scene.nodes[root].prefab_overrides.len(), 0);
        assert_eq!(scene.nodes[child].translation, [0.0; 3]);

        let before = PrefabOverride {
            path: vec![0],
            value: PrefabOverrideValue::Translation([0.0, 0.0, 0.0]),
        };
        let receipt =
            execute_add_prefab_override(&mut state.journal, &mut doc, root, 0, before.clone())
                .expect("add override");
        assert_eq!(receipt.label, "add prefab override");
        assert_eq!(
            receipt.command_names,
            vec!["editor.add_prefab_override".to_owned()]
        );
        assert_eq!(
            doc.loaded.as_ref().expect("doc").scene.nodes[root]
                .prefab_overrides
                .len(),
            1
        );

        let after = PrefabOverride {
            path: vec![0],
            value: PrefabOverrideValue::Translation([9.0, 1.0, 0.0]),
        };
        let receipt = execute_set_prefab_override(
            &mut state.journal,
            &mut doc,
            root,
            0,
            before.clone(),
            after.clone(),
        )
        .expect("set override");
        assert_eq!(receipt.label, "edit prefab override");
        assert_eq!(
            receipt.command_names,
            vec!["editor.set_prefab_override".to_owned()]
        );
        let scene = &doc.loaded.as_ref().expect("doc").scene;
        assert_eq!(
            scene.nodes[child].translation,
            [9.0, 1.0, 0.0],
            "descendant node live value follows the override"
        );
        assert_eq!(
            scene.nodes[root].prefab_overrides[0], after,
            "stored override entry follows too"
        );

        assert!(state.apply_undo(&mut doc));
        let scene = &doc.loaded.as_ref().expect("doc").scene;
        assert_eq!(
            scene.nodes[child].translation, [0.0; 3],
            "undo restores node"
        );
        assert_eq!(
            scene.nodes[root].prefab_overrides[0], before,
            "undo restores the stored entry"
        );
        assert!(state.apply_redo(&mut doc));
        let scene = &doc.loaded.as_ref().expect("doc").scene;
        assert_eq!(scene.nodes[child].translation, [9.0, 1.0, 0.0]);
        assert_eq!(scene.nodes[root].prefab_overrides[0], after);
    }

    #[test]
    fn prefab_override_add_remove_roundtrip_len_and_no_revert() {
        let (mut state, mut doc, root, child) = instantiated_crate_doc();
        let base = PrefabOverride {
            path: vec![0],
            value: PrefabOverrideValue::Translation([0.0; 3]),
        };
        execute_add_prefab_override(&mut state.journal, &mut doc, root, 0, base.clone())
            .expect("add");
        let moved = PrefabOverride {
            path: vec![0],
            value: PrefabOverrideValue::Translation([5.0, 0.0, 0.0]),
        };
        execute_set_prefab_override(&mut state.journal, &mut doc, root, 0, base, moved.clone())
            .expect("set");

        let receipt =
            execute_remove_prefab_override(&mut state.journal, &mut doc, root, 0, moved.clone())
                .expect("remove");
        assert_eq!(receipt.label, "remove prefab override");
        assert_eq!(
            receipt.command_names,
            vec!["editor.remove_prefab_override".to_owned()]
        );
        let scene = &doc.loaded.as_ref().expect("doc").scene;
        assert_eq!(scene.nodes[root].prefab_overrides.len(), 0, "slot removed");
        assert_eq!(
            scene.nodes[child].translation,
            [5.0, 0.0, 0.0],
            "documented v1: removing an override does NOT revert the descendant"
        );

        assert!(state.apply_undo(&mut doc), "undo the removal");
        let scene = &doc.loaded.as_ref().expect("doc").scene;
        assert_eq!(
            scene.nodes[root].prefab_overrides.len(),
            1,
            "entry re-inserted"
        );
        assert_eq!(scene.nodes[root].prefab_overrides[0], moved);
        assert_eq!(scene.nodes[child].translation, [5.0, 0.0, 0.0]);

        assert!(state.apply_redo(&mut doc), "redo the removal");
        assert_eq!(
            doc.loaded.as_ref().expect("doc").scene.nodes[root]
                .prefab_overrides
                .len(),
            0
        );
        assert!(state.apply_undo(&mut doc), "undo removal again");
        assert!(state.apply_undo(&mut doc), "undo the set");
        let scene = &doc.loaded.as_ref().expect("doc").scene;
        assert_eq!(scene.nodes[child].translation, [0.0; 3]);
        assert!(state.apply_undo(&mut doc), "undo the add");
        assert_eq!(
            doc.loaded.as_ref().expect("doc").scene.nodes[root]
                .prefab_overrides
                .len(),
            0
        );
    }

    #[test]
    fn prefab_override_commands_tolerant_oob_and_unresolved_path() {
        let (mut state, mut doc, root, child) = instantiated_crate_doc();
        let some_override = PrefabOverride {
            path: vec![0],
            value: PrefabOverrideValue::Translation([1.0, 0.0, 0.0]),
        };
        // Missing root / bad slot index: every command is an Ok no-op.
        execute_set_prefab_override(
            &mut state.journal,
            &mut doc,
            99,
            0,
            some_override.clone(),
            some_override.clone(),
        )
        .expect("set on missing root is tolerant");
        execute_set_prefab_override(
            &mut state.journal,
            &mut doc,
            root,
            9,
            some_override.clone(),
            some_override.clone(),
        )
        .expect("set on bad slot is tolerant");
        execute_add_prefab_override(&mut state.journal, &mut doc, 99, 0, some_override.clone())
            .expect("add on missing root is tolerant");
        execute_remove_prefab_override(&mut state.journal, &mut doc, 99, 0, some_override.clone())
            .expect("remove on missing root is tolerant");
        execute_remove_prefab_override(&mut state.journal, &mut doc, root, 9, some_override)
            .expect("remove on bad slot is tolerant");
        let scene = &doc.loaded.as_ref().expect("doc").scene;
        assert_eq!(scene.nodes[root].prefab_overrides.len(), 0);
        assert_eq!(scene.nodes[child].translation, [0.0; 3]);
        // Undo/redo replays of the tolerant entries are also Ok.
        for _ in 0..5 {
            assert!(state.apply_undo(&mut doc));
        }
        for _ in 0..5 {
            assert!(state.apply_redo(&mut doc));
        }

        // Unresolved descendant path: the stored entry still
        // updates, no node is written (documented).
        let unresolved_before = PrefabOverride {
            path: vec![7],
            value: PrefabOverrideValue::Translation([3.0, 0.0, 0.0]),
        };
        execute_add_prefab_override(
            &mut state.journal,
            &mut doc,
            root,
            0,
            unresolved_before.clone(),
        )
        .expect("add unresolved-path override");
        let unresolved_after = PrefabOverride {
            path: vec![7],
            value: PrefabOverrideValue::Translation([4.0, 0.0, 0.0]),
        };
        execute_set_prefab_override(
            &mut state.journal,
            &mut doc,
            root,
            0,
            unresolved_before.clone(),
            unresolved_after.clone(),
        )
        .expect("set unresolved-path override");
        let scene = &doc.loaded.as_ref().expect("doc").scene;
        assert_eq!(scene.nodes[root].prefab_overrides[0], unresolved_after);
        assert_eq!(
            scene.nodes[child].translation, [0.0; 3],
            "no node written for an unresolved path"
        );
        assert!(state.apply_undo(&mut doc));
        assert_eq!(
            doc.loaded.as_ref().expect("doc").scene.nodes[root].prefab_overrides[0],
            unresolved_before
        );

        // No scene loaded at all: tolerant no-op successes.
        let mut empty = SceneDocument::default();
        let mut journal = CommandJournal::new(DEFAULT_JOURNAL_LIMIT);
        let tolerant = PrefabOverride {
            path: vec![],
            value: PrefabOverrideValue::Scale([2.0; 3]),
        };
        execute_set_prefab_override(
            &mut journal,
            &mut empty,
            0,
            0,
            tolerant.clone(),
            tolerant.clone(),
        )
        .expect("set with no scene");
        execute_add_prefab_override(&mut journal, &mut empty, 0, 0, tolerant.clone())
            .expect("add with no scene");
        execute_remove_prefab_override(&mut journal, &mut empty, 0, 0, tolerant)
            .expect("remove with no scene");
        assert!(empty.loaded.is_none());
    }

    #[test]
    fn prefab_override_kinds_apply_by_kind() {
        let (mut state, mut doc, root, child) = instantiated_crate_doc();
        let identity = [0.0, 0.0, 0.0, 1.0];
        let yaw45 = euler_degrees_to_quat([0.0, 45.0, 0.0]);
        let rotation_before = PrefabOverride {
            path: vec![],
            value: PrefabOverrideValue::Rotation(identity),
        };
        let scale_before = PrefabOverride {
            path: vec![0],
            value: PrefabOverrideValue::Scale([1.0; 3]),
        };
        execute_add_prefab_override(
            &mut state.journal,
            &mut doc,
            root,
            0,
            rotation_before.clone(),
        )
        .expect("add rotation");
        execute_add_prefab_override(&mut state.journal, &mut doc, root, 1, scale_before.clone())
            .expect("add scale");

        let rotation_after = PrefabOverride {
            path: vec![],
            value: PrefabOverrideValue::Rotation(yaw45),
        };
        execute_set_prefab_override(
            &mut state.journal,
            &mut doc,
            root,
            0,
            rotation_before.clone(),
            rotation_after.clone(),
        )
        .expect("set rotation");
        let scale_after = PrefabOverride {
            path: vec![0],
            value: PrefabOverrideValue::Scale([2.0, 0.5, 3.0]),
        };
        execute_set_prefab_override(
            &mut state.journal,
            &mut doc,
            root,
            1,
            scale_before.clone(),
            scale_after.clone(),
        )
        .expect("set scale");

        let scene = &doc.loaded.as_ref().expect("doc").scene;
        assert_eq!(scene.nodes[root].rotation_xyzw, yaw45, "root-path rotation");
        assert_eq!(scene.nodes[root].prefab_overrides[0], rotation_after);
        assert_eq!(
            scene.nodes[child].scale,
            [2.0, 0.5, 3.0],
            "child-path scale"
        );
        assert_eq!(scene.nodes[child].prefab_overrides.len(), 0);
        assert_eq!(scene.nodes[root].prefab_overrides[1], scale_after);

        assert!(state.apply_undo(&mut doc));
        assert!(state.apply_undo(&mut doc));
        let scene = &doc.loaded.as_ref().expect("doc").scene;
        assert_eq!(scene.nodes[root].rotation_xyzw, identity);
        assert_eq!(scene.nodes[child].scale, [1.0; 3]);
        assert_eq!(scene.nodes[root].prefab_overrides[0], rotation_before);
        assert_eq!(scene.nodes[root].prefab_overrides[1], scale_before);
    }

    #[test]
    fn find_path_from_root_cases_and_instance_root() {
        // 0 (instance root) -> [1, 4]; 1 -> [2]; 4 -> [5]; 3 unrelated.
        let mut root_node = node_helper("root", vec![1, 4]);
        root_node.prefab_source = Some(0);
        let scene = CanonicalScene {
            nodes: vec![
                root_node,
                node_helper("a", vec![2]),
                node_helper("b", vec![]),
                node_helper("stray", vec![]),
                node_helper("c", vec![5]),
                node_helper("d", vec![]),
            ],
            ..CanonicalScene::default()
        };
        assert_eq!(
            find_path_from_root(&scene, 0, 0),
            Some(vec![]),
            "root itself"
        );
        assert_eq!(
            find_path_from_root(&scene, 0, 1),
            Some(vec![0]),
            "direct child"
        );
        assert_eq!(
            find_path_from_root(&scene, 0, 2),
            Some(vec![0, 0]),
            "deep left"
        );
        assert_eq!(
            find_path_from_root(&scene, 0, 5),
            Some(vec![1, 0]),
            "deep right"
        );
        assert_eq!(find_path_from_root(&scene, 0, 3), None, "non-descendant");
        assert_eq!(find_path_from_root(&scene, 3, 2), None, "wrong root");
        assert_eq!(
            find_path_from_root(&scene, 99, 2),
            None,
            "root out of range"
        );
        assert_eq!(
            find_path_from_root(&scene, 0, 99),
            None,
            "node out of range"
        );
        assert_eq!(
            find_prefab_instance_root(&scene, 5),
            Some((0, vec![1, 0])),
            "descendant resolves to its instance root + path"
        );
        assert_eq!(find_prefab_instance_root(&scene, 0), Some((0, vec![])));
        assert_eq!(find_prefab_instance_root(&scene, 3), None);
        assert_eq!(find_prefab_instance_root(&scene, 99), None);
        assert_eq!(prefab_override_path_label(&[]), "(root)");
        assert_eq!(prefab_override_path_label(&[1, 0]), "1.0");
        assert_eq!(
            prefab_override_kind_label(&PrefabOverrideValue::Translation([0.0; 3])),
            "Translation"
        );
        assert_eq!(
            prefab_override_kind_label(&PrefabOverrideValue::Rotation([0.0; 4])),
            "Rotation"
        );
        assert_eq!(
            prefab_override_kind_label(&PrefabOverrideValue::Scale([1.0; 3])),
            "Scale"
        );

        // Shared child: first parent (lowest index) wins, like
        // `parent_map` — the second parent cannot resolve it.
        let shared = CanonicalScene {
            nodes: vec![
                node_helper("p0", vec![2]),
                node_helper("p1", vec![2]),
                node_helper("shared", vec![]),
            ],
            ..CanonicalScene::default()
        };
        assert_eq!(find_path_from_root(&shared, 0, 2), Some(vec![0]));
        assert_eq!(find_path_from_root(&shared, 1, 2), None);

        // Cycle: the ancestor walk terminates with None.
        let cyclic = CanonicalScene {
            nodes: vec![
                node_helper("x", vec![1]),
                node_helper("y", vec![0]),
                node_helper("z", vec![]),
            ],
            ..CanonicalScene::default()
        };
        assert_eq!(find_path_from_root(&cyclic, 0, 1), Some(vec![0]));
        assert_eq!(find_path_from_root(&cyclic, 2, 0), None);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn override_edit_session_finish_records_once() {
        // Direct instantiation (fresh journal) with one stored
        // translation override on the child, then the pure
        // session lifecycle mirroring the Inspector draw: sliders
        // edit a draft, the caller live-applies it to the child,
        // the stored entry changes only on finish.
        let mut loaded = load_scene(&box_glb_path()).expect("real Box.glb must load");
        let stored_zero = PrefabOverride {
            path: vec![0],
            value: PrefabOverrideValue::Translation([0.0; 3]),
        };
        let root = dabi_scene::instantiate_prefab(
            &mut loaded.scene,
            &synthetic_prefab(),
            std::slice::from_ref(&stored_zero),
        )
        .expect("instantiate with override");
        let child = loaded.scene.nodes[root].children[0];
        let mut doc = SceneDocument {
            loaded: Some(loaded),
        };
        let mut journal = CommandJournal::new(DEFAULT_JOURNAL_LIMIT);
        let mut load_error: Option<String> = None;
        let mut session: Option<OverrideEditSession> = None;
        let frame_start = stored_zero.clone();

        // Idle frame: no session, nothing recorded.
        assert!(!update_override_edit_session(
            &mut session,
            &mut journal,
            &mut doc,
            root,
            0,
            &frame_start,
            stored_zero.value,
            InspectorEditSignals::default(),
            &mut load_error,
        ));
        assert_eq!(session, None);

        // Drag start (same-frame jump to [1,0,0]): the session
        // captures the frame-start override as `before` and the
        // edited draft; the stored entry is untouched while the
        // descendant already shows the live draft.
        let draft1 = PrefabOverrideValue::Translation([1.0, 0.0, 0.0]);
        live_apply_prefab_override_value(&mut doc, root, &[0], draft1);
        assert!(!update_override_edit_session(
            &mut session,
            &mut journal,
            &mut doc,
            root,
            0,
            &frame_start,
            draft1,
            InspectorEditSignals {
                drag_started: true,
                dragging: true,
                changed: true,
                has_focus: true,
                ..Default::default()
            },
            &mut load_error,
        ));
        assert_eq!(
            session,
            Some(OverrideEditSession {
                root,
                index: 0,
                before: frame_start.clone(),
                draft: draft1,
            })
        );
        assert_eq!(journal.undo_depth(), 0);
        let scene = &doc.loaded.as_ref().expect("doc").scene;
        assert_eq!(
            scene.nodes[child].translation,
            [1.0, 0.0, 0.0],
            "live-applied"
        );
        assert_eq!(
            scene.nodes[root].prefab_overrides[0], stored_zero,
            "stored entry untouched mid-drag"
        );

        // Mid-drag to [2,0,0]: draft syncs, still nothing recorded.
        let draft2 = PrefabOverrideValue::Translation([2.0, 0.0, 0.0]);
        live_apply_prefab_override_value(&mut doc, root, &[0], draft2);
        assert!(!update_override_edit_session(
            &mut session,
            &mut journal,
            &mut doc,
            root,
            0,
            &frame_start,
            draft2,
            InspectorEditSignals {
                dragging: true,
                changed: true,
                has_focus: true,
                ..Default::default()
            },
            &mut load_error,
        ));
        assert_eq!(journal.undo_depth(), 0);
        assert_eq!(session.as_ref().expect("active").draft, draft2);

        // Stop: exactly one journal entry; stored + descendant agree.
        assert!(update_override_edit_session(
            &mut session,
            &mut journal,
            &mut doc,
            root,
            0,
            &frame_start,
            draft2,
            InspectorEditSignals {
                drag_stopped: true,
                ..Default::default()
            },
            &mut load_error,
        ));
        assert_eq!(session, None);
        assert_eq!(journal.undo_depth(), 1, "one entry per drag");
        let scene = &doc.loaded.as_ref().expect("doc").scene;
        assert_eq!(
            scene.nodes[root].prefab_overrides[0].value,
            PrefabOverrideValue::Translation([2.0, 0.0, 0.0])
        );
        assert_eq!(scene.nodes[child].translation, [2.0, 0.0, 0.0]);

        // A repeated stop records nothing more (finish-once).
        assert!(!update_override_edit_session(
            &mut session,
            &mut journal,
            &mut doc,
            root,
            0,
            &frame_start,
            draft2,
            InspectorEditSignals {
                drag_stopped: true,
                ..Default::default()
            },
            &mut load_error,
        ));
        assert_eq!(journal.undo_depth(), 1);

        // No-net-change drag: starts and stops, records nothing.
        let frame_start2 =
            doc.loaded.as_ref().expect("doc").scene.nodes[root].prefab_overrides[0].clone();
        assert!(!update_override_edit_session(
            &mut session,
            &mut journal,
            &mut doc,
            root,
            0,
            &frame_start2,
            frame_start2.value,
            InspectorEditSignals {
                drag_started: true,
                dragging: true,
                changed: true,
                has_focus: true,
                ..Default::default()
            },
            &mut load_error,
        ));
        assert!(session.is_some());
        assert!(!update_override_edit_session(
            &mut session,
            &mut journal,
            &mut doc,
            root,
            0,
            &frame_start2,
            frame_start2.value,
            InspectorEditSignals {
                drag_stopped: true,
                ..Default::default()
            },
            &mut load_error,
        ));
        assert_eq!(session, None);
        assert_eq!(journal.undo_depth(), 1, "net-zero drag records nothing");

        // Session for a different slot: discarded, nothing recorded.
        session = Some(OverrideEditSession {
            root,
            index: 9,
            before: frame_start.clone(),
            draft: draft1,
        });
        assert!(!update_override_edit_session(
            &mut session,
            &mut journal,
            &mut doc,
            root,
            0,
            &frame_start,
            frame_start.value,
            InspectorEditSignals {
                drag_stopped: true,
                ..Default::default()
            },
            &mut load_error,
        ));
        assert_eq!(session, None);
        assert_eq!(journal.undo_depth(), 1);
        assert_eq!(load_error, None);

        // The one recorded entry spans stored-zero -> draft2.
        assert!(journal.undo(&mut doc).expect("undo").is_some());
        let scene = &doc.loaded.as_ref().expect("doc").scene;
        assert_eq!(scene.nodes[root].prefab_overrides[0], stored_zero);
        assert_eq!(scene.nodes[child].translation, [0.0; 3]);
        assert!(journal.redo(&mut doc).expect("redo").is_some());
        let scene = &doc.loaded.as_ref().expect("doc").scene;
        assert_eq!(scene.nodes[child].translation, [2.0, 0.0, 0.0]);
    }

    #[test]
    fn override_session_discarded_on_undo_redo_and_replace() {
        let (mut state, mut doc, root, _child) = instantiated_crate_doc();
        let fixture_session = OverrideEditSession {
            root,
            index: 0,
            before: PrefabOverride {
                path: vec![0],
                value: PrefabOverrideValue::Translation([0.0; 3]),
            },
            draft: PrefabOverrideValue::Translation([1.0, 0.0, 0.0]),
        };

        state.override_edit_session = Some(fixture_session.clone());
        assert!(state.apply_undo(&mut doc), "undoes the instantiation");
        assert_eq!(
            state.override_edit_session, None,
            "undo discards the session"
        );

        state.override_edit_session = Some(fixture_session.clone());
        assert!(state.apply_redo(&mut doc), "redo re-instantiates");
        assert_eq!(
            state.override_edit_session, None,
            "redo discards the session"
        );

        state.override_edit_session = Some(fixture_session);
        try_replace_model(
            &mut state,
            &mut doc,
            Ok(load_scene(&box_glb_path()).expect("real Box.glb must load")),
        );
        assert_eq!(
            state.override_edit_session, None,
            "scene replacement discards the session"
        );
    }

    #[test]
    fn inspector_draws_instance_root_overrides_and_pie_discards_session() {
        // Draw-only proof (no click simulation, same convention as
        // the other Inspector draw tests): with the instance root
        // selected the override section renders (stored row +
        // sliders + add capture) and records nothing; a descendant
        // selection renders the add capture only; PIE discards a
        // stale override session like the other sessions.
        let (mut state, mut doc, root, child) = instantiated_crate_doc();
        let zero = PrefabOverride {
            path: vec![0],
            value: PrefabOverrideValue::Translation([0.0; 3]),
        };
        execute_add_prefab_override(&mut state.journal, &mut doc, root, 0, zero.clone())
            .expect("add");
        let moved = PrefabOverride {
            path: vec![0],
            value: PrefabOverrideValue::Translation([1.0, 0.0, 0.0]),
        };
        execute_set_prefab_override(&mut state.journal, &mut doc, root, 0, zero, moved.clone())
            .expect("set");
        let depth_before = state.journal.undo_depth();
        assert_eq!(depth_before, 3, "instantiate + add + set");

        state.dock_state = egui_dock::DockState::new(vec![EditorTab::Inspector]);
        state.selected_node = Some(root);
        let mut slot = doc.loaded.take();
        draw_one_frame(&mut state, &mut slot);
        draw_one_frame(&mut state, &mut slot);
        state.selected_node = Some(child);
        draw_one_frame(&mut state, &mut slot);
        state.selected_node = Some(root);
        state.override_edit_session = Some(OverrideEditSession {
            root,
            index: 0,
            before: moved.clone(),
            draft: moved.value,
        });
        state.pie_active = true;
        draw_one_frame(&mut state, &mut slot);
        doc.loaded = slot;

        assert_eq!(
            state.override_edit_session, None,
            "PIE discards the override session"
        );
        assert_eq!(
            state.journal.undo_depth(),
            depth_before,
            "draws journal nothing"
        );
        let scene = &doc.loaded.as_ref().expect("doc").scene;
        assert_eq!(scene.nodes[root].prefab_overrides.len(), 1);
        assert_eq!(scene.nodes[root].prefab_overrides[0], moved);
        assert_eq!(scene.nodes[child].translation, [1.0, 0.0, 0.0]);
        assert_eq!(state.load_error, None);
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
                assert!(
                    summary.contains("project=none "),
                    "model-path smoke must report project=none: {summary}"
                );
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
