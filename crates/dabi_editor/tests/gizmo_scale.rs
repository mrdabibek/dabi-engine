//! Headless tests for the viewport gizmo **scale** mode
//! (Ctrl+drag on a gizmo axis, centre handle for uniform):
//! the pure drag math ([`gizmo_scale_after_drag`] /
//! [`gizmo_scale_factor`]), the modifier selection
//! ([`GizmoMode::for_modifiers`] /
//! [`viewport_drag_mode_with_ctrl`]), and the session/journal
//! path ([`apply_gizmo_scale_drag`] + [`finish_viewport_drag`])
//! mirroring the inline translate/rotate gizmo tests in
//! `src/lib.rs`. No GUI: everything here drives the same public
//! entry points the Viewport tab's shared cores expose.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use dabi_asset_types::{CanonicalScene, MeshData, NodeData};
use dabi_editor::{
    EditorState, GIZMO_SCALE_DRAG_SENSITIVITY, GizmoMode, LoadedScene, SCALE_EDIT_MAX,
    SCALE_EDIT_MIN, SceneDocument, SessionKind, ViewportDragMode, apply_gizmo_scale_drag,
    apply_viewport_drag, finish_viewport_drag, gizmo_scale_after_drag, gizmo_scale_factor,
    viewport_drag_mode, viewport_drag_mode_with_ctrl,
};

/// A one-node loaded scene whose node references mesh 0 and
/// carries `scale` (mesh data is empty: the scale cores only need
/// the node lookup, and the fit-centre freeze tolerates empty
/// bounds).
fn loaded_with_scale(scale: [f32; 3]) -> LoadedScene {
    LoadedScene {
        scene: CanonicalScene {
            nodes: vec![NodeData {
                name: "only-node".to_owned(),
                scale,
                mesh: Some(0),
                ..NodeData::default()
            }],
            meshes: vec![MeshData::default()],
            ..CanonicalScene::default()
        },
        mesh_index: 0,
        base_color: [1.0, 1.0, 1.0, 1.0],
        source_path: PathBuf::from("synthetic.glb"),
    }
}

/// Wrap a `loaded`+`scene` clone pair (the separate-scene pattern
/// the inline gizmo tests use) as a document whose scene is the
/// mutated clone, for `finish_viewport_drag` / undo / redo.
fn doc_with_scene(loaded: &LoadedScene, scene: &CanonicalScene) -> SceneDocument {
    let mut loaded = loaded.clone();
    loaded.scene = scene.clone();
    SceneDocument {
        loaded: Some(loaded),
    }
}

fn node_scale(doc: &SceneDocument) -> [f32; 3] {
    doc.loaded.as_ref().expect("doc").scene.nodes[0].scale
}

/// Fresh state backed by a unique, nonexistent temp settings
/// path (pid + counter; no directory is created — loading a
/// missing settings file yields empty recents). Tests must never
/// read the developer's real config via the production
/// constructors (both route through the env-derived default
/// settings path).
fn test_editor_state() -> EditorState {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    EditorState::new_with_settings_path(
        std::env::temp_dir()
            .join(format!(
                "dabi-editor-gizmo-tests-{}-{n}",
                std::process::id()
            ))
            .join("settings.json"),
    )
}

#[test]
fn gizmo_mode_for_modifiers_selects_scale_on_ctrl() {
    // The existing translate/rotate split (plain = translate,
    // Shift = rotate) extended with Ctrl = scale; Ctrl wins when
    // both Shift and Ctrl are held (documented precedence).
    assert_eq!(GizmoMode::for_modifiers(false, false), GizmoMode::Translate);
    assert_eq!(GizmoMode::for_modifiers(true, false), GizmoMode::Rotate);
    assert_eq!(GizmoMode::for_modifiers(false, true), GizmoMode::Scale);
    assert_eq!(
        GizmoMode::for_modifiers(true, true),
        GizmoMode::Scale,
        "Ctrl takes precedence over Shift"
    );
    assert_eq!(GizmoMode::default(), GizmoMode::Translate);
}

#[test]
fn viewport_drag_mode_with_ctrl_precedence() {
    // Ctrl splits an active gizmo drag into Scale, gizmo+Ctrl
    // beats Alt+drag, and Ctrl without a gizmo drag still orbits
    // (or Alt-translates) exactly as before.
    assert_eq!(
        viewport_drag_mode_with_ctrl(false, false, true, true),
        ViewportDragMode::Scale
    );
    assert_eq!(
        viewport_drag_mode_with_ctrl(true, false, true, true),
        ViewportDragMode::Scale,
        "gizmo scale beats Alt+drag"
    );
    assert_eq!(
        viewport_drag_mode_with_ctrl(true, true, true, true),
        ViewportDragMode::Scale,
        "Ctrl wins over Shift when both are held"
    );
    assert_eq!(
        viewport_drag_mode_with_ctrl(false, false, true, false),
        ViewportDragMode::Orbit,
        "Ctrl alone (no gizmo) must not scale"
    );
    assert_eq!(
        viewport_drag_mode_with_ctrl(true, false, true, false),
        ViewportDragMode::Translate,
        "Alt+drag stays translate without a gizmo axis"
    );
    // The pre-existing 3-arg precedence fn is unchanged.
    assert_eq!(
        viewport_drag_mode(false, true, true),
        ViewportDragMode::Rotate
    );
    assert_eq!(
        viewport_drag_mode(false, false, true),
        ViewportDragMode::Gizmo
    );
    assert_eq!(
        viewport_drag_mode(true, false, false),
        ViewportDragMode::Translate
    );
    assert_eq!(
        viewport_drag_mode(false, false, false),
        ViewportDragMode::Orbit
    );
}

#[test]
fn gizmo_scale_factor_is_exponential_and_zero_is_one() {
    assert_eq!(gizmo_scale_factor(0.0), 1.0);
    // 100pt * 0.01 = 1.0 exponent.
    let grown = gizmo_scale_factor(100.0);
    assert!((grown - core::f32::consts::E).abs() < 1e-6, "{grown}");
    let shrunk = gizmo_scale_factor(-100.0);
    assert!(
        (shrunk - core::f32::consts::E.recip()).abs() < 1e-6,
        "{shrunk}"
    );
    assert_eq!(
        GIZMO_SCALE_DRAG_SENSITIVITY, 0.01,
        "documented 1%-per-point sensitivity"
    );
    // Non-finite deltas never produce a NaN/inf factor.
    assert_eq!(gizmo_scale_factor(f32::NAN), 1.0);
    assert_eq!(gizmo_scale_factor(f32::INFINITY), 1.0);
    assert_eq!(gizmo_scale_factor(f32::NEG_INFINITY), 1.0);
}

#[test]
fn gizmo_scale_after_drag_scales_only_the_dragged_axis() {
    let before = [1.0, 2.0, 3.0];
    // +100pt along X: factor e, Y/Z bit-identical.
    let after = gizmo_scale_after_drag(before, Some(0), 100.0);
    assert!((after[0] - core::f32::consts::E).abs() < 1e-6, "{after:?}");
    assert_eq!(after[1].to_bits(), 2.0f32.to_bits(), "Y must be untouched");
    assert_eq!(after[2].to_bits(), 3.0f32.to_bits(), "Z must be untouched");
    // -100pt along Y: factor 1/e on Y only.
    let after_y = gizmo_scale_after_drag(before, Some(1), -100.0);
    assert_eq!(after_y[0].to_bits(), 1.0f32.to_bits());
    assert!(
        (after_y[1] - 2.0 / core::f32::consts::E).abs() < 1e-6,
        "{after_y:?}"
    );
    assert_eq!(after_y[2].to_bits(), 3.0f32.to_bits());
    // Out-of-range axis: defensive no-op.
    assert_eq!(
        gizmo_scale_after_drag(before, Some(3), 100.0).map(f32::to_bits),
        before.map(f32::to_bits)
    );
}

#[test]
fn gizmo_scale_after_drag_uniform_scales_all_equally() {
    // Centre-handle drag (axis None), +10pt: every component by
    // the same factor e^0.1.
    let after = gizmo_scale_after_drag([1.0, 2.0, 3.0], None, 10.0);
    let factor = (10.0 * GIZMO_SCALE_DRAG_SENSITIVITY).exp();
    for (component, base) in after.iter().zip([1.0, 2.0, 3.0]) {
        assert!(
            (component - base * factor).abs() < 1e-6,
            "{after:?} vs factor {factor}"
        );
    }
    let ratios: Vec<f32> = after
        .iter()
        .zip([1.0, 2.0, 3.0])
        .map(|(a, b)| a / b)
        .collect();
    assert!(
        (ratios[0] - ratios[1]).abs() < 1e-6 && (ratios[1] - ratios[2]).abs() < 1e-6,
        "uniform drag must scale all components equally: {ratios:?}"
    );
}

#[test]
fn gizmo_scale_after_drag_clamps_to_inspector_range() {
    // The clamp is the Inspector scale range (0.01..=5.0), not an
    // ad-hoc gizmo range: edits can neither degenerate the matrix
    // nor run away, and never go negative.
    assert_eq!(SCALE_EDIT_MIN, 0.01);
    assert_eq!(SCALE_EDIT_MAX, 5.0);
    let grown = gizmo_scale_after_drag([1.0, 1.0, 1.0], Some(0), 100_000.0);
    assert_eq!(grown[0], SCALE_EDIT_MAX);
    let shrunk = gizmo_scale_after_drag([1.0, 1.0, 1.0], Some(2), -100_000.0);
    assert_eq!(shrunk[2], SCALE_EDIT_MIN);
    assert!(grown[0] > 0.0 && shrunk[2] > 0.0, "scale stays positive");
    // Uniform clamping hits every component.
    let uniform = gizmo_scale_after_drag([1.0, 2.0, 3.0], None, 100_000.0);
    assert_eq!(uniform, [SCALE_EDIT_MAX; 3]);
    // A dragged negative imported component clamps into range on
    // edit (mirroring the Inspector's preserve-until-edited rule)…
    let fixed = gizmo_scale_after_drag([-2.0, 1.0, 1.0], Some(0), 10.0);
    assert_eq!(fixed[0], SCALE_EDIT_MIN);
    // …while an out-of-range component that was NOT dragged is
    // preserved bit-identical.
    let preserved = gizmo_scale_after_drag([10.0, 1.0, 1.0], Some(1), 10.0);
    assert_eq!(preserved[0].to_bits(), 10.0f32.to_bits());
}

#[test]
fn gizmo_scale_after_drag_zero_delta_is_bit_identical() {
    // Even for an imported out-of-range scale: a net-zero drag
    // must not silently clamp/rewrite the value.
    let before = [10.0, -2.0, 0.0];
    for axis in [Some(0), Some(1), Some(2), None] {
        assert_eq!(
            gizmo_scale_after_drag(before, axis, 0.0).map(f32::to_bits),
            before.map(f32::to_bits),
            "zero delta on {axis:?} must be a no-op"
        );
        assert_eq!(
            gizmo_scale_after_drag(before, axis, f32::NAN).map(f32::to_bits),
            before.map(f32::to_bits),
            "NaN delta on {axis:?} must be a no-op"
        );
    }
}

#[test]
fn gizmo_scale_drag_applies_axis_only_and_records_one_undoable_entry() {
    // Two Ctrl+drag frames along +X through the public wrapper:
    // X scales by e^(100*0.01), Y/Z/translation bit-identical,
    // nothing journaled mid-drag, exactly one entry on finish,
    // undo restores the exact pre-drag scale, redo reapplies.
    let loaded = loaded_with_scale([1.0, 2.0, 3.0]);
    let mut scene = loaded.scene.clone();
    let mut state = test_editor_state();
    assert!(apply_gizmo_scale_drag(
        &mut state,
        &mut scene,
        &loaded,
        false,
        Some(0),
        50.0,
    ));
    assert!(apply_gizmo_scale_drag(
        &mut state,
        &mut scene,
        &loaded,
        false,
        Some(0),
        50.0,
    ));
    match state.viewport_drag.expect("scale session").kind {
        SessionKind::Scale {
            axis,
            before_scale,
            acc_delta_px,
        } => {
            assert_eq!(axis, Some(0));
            assert_eq!(before_scale, [1.0, 2.0, 3.0]);
            assert_eq!(acc_delta_px, 100.0);
        }
        other => panic!("expected a scale session, got {other:?}"),
    }
    let scaled = scene.nodes[0].scale;
    assert!(
        (scaled[0] - core::f32::consts::E).abs() < 1e-6,
        "X must be e^1 after 100pt, got {scaled:?}"
    );
    assert_eq!(scaled[1].to_bits(), 2.0f32.to_bits(), "Y untouched");
    assert_eq!(scaled[2].to_bits(), 3.0f32.to_bits(), "Z untouched");
    assert_eq!(
        scene.nodes[0].translation.map(f32::to_bits),
        [0.0_f32, 0.0, 0.0].map(f32::to_bits),
        "scaling must not write translation"
    );
    assert_eq!(state.journal.undo_depth(), 0, "nothing mid-drag");

    let mut doc = doc_with_scene(&loaded, &scene);
    assert!(finish_viewport_drag(&mut state, &mut doc));
    assert_eq!(state.viewport_drag, None);
    assert_eq!(state.journal.undo_depth(), 1);
    assert_eq!(node_scale(&doc), scaled);
    assert!(state.apply_undo(&mut doc));
    assert_eq!(
        node_scale(&doc),
        [1.0, 2.0, 3.0],
        "undo restores the exact pre-drag scale"
    );
    assert!(state.apply_redo(&mut doc));
    assert_eq!(node_scale(&doc), scaled);
}

#[test]
fn gizmo_scale_uniform_drag_records_one_entry_and_restores() {
    // Centre-handle drag (axis None): all components share the
    // factor, one journal entry, exact undo.
    let loaded = loaded_with_scale([1.0, 1.0, 1.0]);
    let mut scene = loaded.scene.clone();
    let mut state = test_editor_state();
    assert!(apply_gizmo_scale_drag(
        &mut state, &mut scene, &loaded, false, None, 10.0,
    ));
    assert!(apply_gizmo_scale_drag(
        &mut state, &mut scene, &loaded, false, None, 10.0,
    ));
    let factor = (20.0 * GIZMO_SCALE_DRAG_SENSITIVITY).exp();
    let scaled = scene.nodes[0].scale;
    for component in scaled {
        assert!((component - factor).abs() < 1e-6, "{scaled:?}");
    }
    let mut doc = doc_with_scene(&loaded, &scene);
    assert!(finish_viewport_drag(&mut state, &mut doc));
    assert_eq!(state.journal.undo_depth(), 1);
    assert!(state.apply_undo(&mut doc));
    assert_eq!(node_scale(&doc), [1.0, 1.0, 1.0]);
}

#[test]
fn gizmo_scale_net_zero_and_zero_delta_record_nothing() {
    let loaded = loaded_with_scale([1.0, 2.0, 3.0]);

    // Zero-delta frame: session exists, scale bit-identical,
    // finish records nothing.
    let mut scene = loaded.scene.clone();
    let mut state = test_editor_state();
    assert!(apply_gizmo_scale_drag(
        &mut state,
        &mut scene,
        &loaded,
        false,
        Some(1),
        0.0,
    ));
    assert_eq!(scene.nodes[0].scale, [1.0, 2.0, 3.0]);
    let mut doc = doc_with_scene(&loaded, &scene);
    assert!(!finish_viewport_drag(&mut state, &mut doc));
    assert_eq!(state.journal.undo_depth(), 0);

    // Drag out and back to the exact start: net-zero, no entry.
    let mut scene2 = loaded.scene.clone();
    let mut state2 = test_editor_state();
    assert!(apply_gizmo_scale_drag(
        &mut state2,
        &mut scene2,
        &loaded,
        false,
        Some(0),
        50.0,
    ));
    assert!(apply_gizmo_scale_drag(
        &mut state2,
        &mut scene2,
        &loaded,
        false,
        Some(0),
        -50.0,
    ));
    assert_eq!(scene2.nodes[0].scale, [1.0, 2.0, 3.0]);
    let mut doc2 = doc_with_scene(&loaded, &scene2);
    assert!(!finish_viewport_drag(&mut state2, &mut doc2));
    assert_eq!(state2.journal.undo_depth(), 0);
}

#[test]
fn gizmo_scale_pie_guard_and_mode_locks() {
    let loaded = loaded_with_scale([1.0, 2.0, 3.0]);

    // PIE guard mirrors translate/rotate: ignored entirely.
    let mut scene = loaded.scene.clone();
    let mut state = test_editor_state();
    assert!(!apply_gizmo_scale_drag(
        &mut state,
        &mut scene,
        &loaded,
        true,
        Some(0),
        50.0,
    ));
    assert_eq!(state.viewport_drag, None, "PIE must not start a session");
    assert_eq!(scene.nodes[0].scale, [1.0, 2.0, 3.0]);
    // Out-of-range axis: refused, no session.
    assert!(!apply_gizmo_scale_drag(
        &mut state,
        &mut scene,
        &loaded,
        false,
        Some(3),
        50.0,
    ));
    assert_eq!(state.viewport_drag, None);

    // Mode lock both directions: an Alt+drag translate session
    // refuses scale applies, and a scale session refuses
    // Alt+drag applies, each untouched.
    let mut scene_t = loaded.scene.clone();
    let mut state_t = test_editor_state();
    assert!(apply_viewport_drag(
        &mut state_t,
        &mut scene_t,
        &loaded,
        false,
        10.0,
        0.0,
    ));
    let translate_session = state_t.viewport_drag;
    assert!(!apply_gizmo_scale_drag(
        &mut state_t,
        &mut scene_t,
        &loaded,
        false,
        Some(0),
        50.0,
    ));
    assert_eq!(state_t.viewport_drag, translate_session);
    assert_eq!(scene_t.nodes[0].scale, [1.0, 2.0, 3.0]);

    let mut scene_s = loaded.scene.clone();
    let mut state_s = test_editor_state();
    assert!(apply_gizmo_scale_drag(
        &mut state_s,
        &mut scene_s,
        &loaded,
        false,
        Some(0),
        50.0,
    ));
    let scale_session = state_s.viewport_drag;
    assert!(!apply_viewport_drag(
        &mut state_s,
        &mut scene_s,
        &loaded,
        false,
        10.0,
        0.0,
    ));
    assert_eq!(state_s.viewport_drag, scale_session);
    // A different axis (or the centre handle) also refuses: the
    // axis is latched at creation, mirroring rotate.
    assert!(!apply_gizmo_scale_drag(
        &mut state_s,
        &mut scene_s,
        &loaded,
        false,
        Some(1),
        50.0,
    ));
    assert!(!apply_gizmo_scale_drag(
        &mut state_s,
        &mut scene_s,
        &loaded,
        false,
        None,
        50.0,
    ));
    assert_eq!(state_s.viewport_drag, scale_session);
    assert_eq!(scene_s.nodes[0].scale[1].to_bits(), 2.0f32.to_bits());
    assert_eq!(scene_s.nodes[0].scale[2].to_bits(), 3.0f32.to_bits());
}

#[test]
fn gizmo_scale_drag_clamps_through_the_session_core() {
    // Session-level clamp: an absurd drag pins the dragged
    // component at the Inspector maximum and the journal entry
    // roundtrips back to the exact original.
    let loaded = loaded_with_scale([1.0, 1.0, 1.0]);
    let mut scene = loaded.scene.clone();
    let mut state = test_editor_state();
    assert!(apply_gizmo_scale_drag(
        &mut state,
        &mut scene,
        &loaded,
        false,
        Some(2),
        100_000.0,
    ));
    assert_eq!(scene.nodes[0].scale, [1.0, 1.0, SCALE_EDIT_MAX]);
    let mut doc = doc_with_scene(&loaded, &scene);
    assert!(finish_viewport_drag(&mut state, &mut doc));
    assert_eq!(state.journal.undo_depth(), 1);
    assert!(state.apply_undo(&mut doc));
    assert_eq!(node_scale(&doc), [1.0, 1.0, 1.0]);
}
