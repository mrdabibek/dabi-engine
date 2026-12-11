//! Integration tests for `dabi_input`: action maps, chords, axes,
//! context switching, focus loss, and rebinding rules.

use dabi_input::{
    Control, InputError, InputEvent, InputMap, InputState, KeyCode, MouseButton, axis_with_deadzone,
};

fn assert_axis(actual: f32, expected: f32) {
    assert!(
        (actual - expected).abs() < 1e-6,
        "expected axis {expected}, got {actual}"
    );
}

/// Map with an active "gameplay" context and a "menu" context.
fn base_map() -> (InputMap, dabi_input::ContextId, dabi_input::ContextId) {
    let mut map = InputMap::new();
    let gameplay = map.add_context("gameplay").expect("gameplay context");
    let menu = map.add_context("menu").expect("menu context");
    map.set_active_context("gameplay").expect("activate");
    (map, gameplay, menu)
}

#[test]
fn bind_press_lifecycle_across_frames() {
    let (mut map, gameplay, _menu) = base_map();
    let jump = map
        .bind(gameplay, "jump", Control::Key(KeyCode::Space))
        .expect("bind jump");
    let mut state = InputState::new(map);

    assert!(!state.is_down("jump"));
    state.feed(InputEvent::KeyPressed(KeyCode::Space));
    assert!(state.is_down("jump"));
    assert!(state.just_pressed("jump"));
    assert!(!state.just_released("jump"));
    assert!(state.is_down_by_id(jump));
    assert!(state.just_pressed_by_id(jump));

    // Next frame: edge cleared, held state persists.
    state.begin_frame();
    assert!(state.is_down("jump"));
    assert!(!state.just_pressed("jump"));

    state.feed(InputEvent::KeyReleased(KeyCode::Space));
    assert!(!state.is_down("jump"));
    assert!(state.just_released("jump"));
    assert!(!state.just_pressed("jump"));

    state.begin_frame();
    assert!(!state.just_released("jump"));
}

#[test]
fn repeat_press_does_not_retrigger_and_stray_release_is_noop() {
    let (mut map, gameplay, _menu) = base_map();
    map.bind(gameplay, "jump", Control::Key(KeyCode::Space))
        .expect("bind");
    let mut state = InputState::new(map);

    // Releasing a key that was never held: nothing happens.
    state.feed(InputEvent::KeyReleased(KeyCode::Space));
    assert!(!state.is_down("jump"));
    assert!(!state.just_pressed("jump"));
    assert!(!state.just_released("jump"));

    state.feed(InputEvent::KeyPressed(KeyCode::Space));
    state.begin_frame();
    // OS key-repeat style extra press while held: no new edge.
    state.feed(InputEvent::KeyPressed(KeyCode::Space));
    assert!(state.is_down("jump"));
    assert!(!state.just_pressed("jump"), "repeat must not retrigger");
}

#[test]
fn press_and_release_same_frame_records_both_edges() {
    let (mut map, gameplay, _menu) = base_map();
    map.bind(gameplay, "jump", Control::Key(KeyCode::Space))
        .expect("bind");
    let mut state = InputState::new(map);

    state.feed(InputEvent::KeyPressed(KeyCode::Space));
    state.feed(InputEvent::KeyReleased(KeyCode::Space));
    assert!(!state.is_down("jump"));
    assert!(state.just_pressed("jump"));
    assert!(state.just_released("jump"));
}

#[test]
fn mouse_binding_works_like_keys() {
    let (mut map, gameplay, _menu) = base_map();
    map.bind(gameplay, "fire", Control::Mouse(MouseButton::Left))
        .expect("bind");
    let mut state = InputState::new(map);

    state.feed(InputEvent::MousePressed(MouseButton::Left));
    assert!(state.is_down("fire"));
    assert!(state.just_pressed("fire"));
    state.feed(InputEvent::MouseReleased(MouseButton::Left));
    assert!(!state.is_down("fire"));
    assert!(state.just_released("fire"));
}

#[test]
fn chord_requires_all_controls() {
    let (mut map, gameplay, _menu) = base_map();
    map.bind_chord(
        gameplay,
        "save",
        &[Control::Key(KeyCode::Ctrl), Control::Key(KeyCode::S)],
    )
    .expect("chord");
    let mut state = InputState::new(map);

    state.feed(InputEvent::KeyPressed(KeyCode::Ctrl));
    assert!(!state.is_down("save"), "partial chord must be false");
    assert!(!state.just_pressed("save"));

    state.feed(InputEvent::KeyPressed(KeyCode::S));
    assert!(state.is_down("save"));
    assert!(state.just_pressed("save"));

    state.begin_frame();
    state.feed(InputEvent::KeyReleased(KeyCode::S));
    assert!(!state.is_down("save"));
    assert!(state.just_released("save"), "releasing one breaks chord");

    // Re-completing within a later frame fires a fresh press edge.
    state.begin_frame();
    state.feed(InputEvent::KeyPressed(KeyCode::S));
    assert!(state.is_down("save"));
    assert!(state.just_pressed("save"));
}

#[test]
fn chord_needs_at_least_two_distinct_controls() {
    let (mut map, gameplay, _menu) = base_map();
    let one = map.bind_chord(gameplay, "bad", &[Control::Key(KeyCode::A)]);
    assert_eq!(one, Err(InputError::InvalidChord));
    let dup = map.bind_chord(
        gameplay,
        "bad",
        &[Control::Key(KeyCode::A), Control::Key(KeyCode::A)],
    );
    assert_eq!(dup, Err(InputError::InvalidChord));
    let empty = map.bind_chord(gameplay, "bad", &[]);
    assert_eq!(empty, Err(InputError::InvalidChord));
}

#[test]
fn axis_pair_yields_minus_one_zero_one_and_both_pressed_cancels() {
    let (mut map, gameplay, _menu) = base_map();
    map.bind_axis(
        gameplay,
        "move_x",
        Control::Key(KeyCode::A),
        Control::Key(KeyCode::D),
        0.25,
    )
    .expect("axis");
    let mut state = InputState::new(map);

    assert_axis(state.axis("move_x"), 0.0);
    state.feed(InputEvent::KeyPressed(KeyCode::D));
    assert_axis(state.axis("move_x"), 1.0);
    state.feed(InputEvent::KeyPressed(KeyCode::A));
    assert_axis(state.axis("move_x"), 0.0);
    state.feed(InputEvent::KeyReleased(KeyCode::D));
    assert_axis(state.axis("move_x"), -1.0);
    state.feed(InputEvent::KeyReleased(KeyCode::A));
    assert_axis(state.axis("move_x"), 0.0);

    // Stored deadzone is retrievable but does not alter digital value.
    assert_eq!(state.axis_deadzone("move_x"), Some(0.25));
    assert_axis(axis_with_deadzone(0.5, 0.25), 1.0 / 3.0);
}

#[test]
fn rebinding_same_action_is_idempotent_and_adds_controls() {
    let (mut map, gameplay, _menu) = base_map();
    let first = map
        .bind(gameplay, "jump", Control::Key(KeyCode::Space))
        .expect("first");
    let again = map
        .bind(gameplay, "jump", Control::Key(KeyCode::Space))
        .expect("again");
    assert_eq!(first, again, "same action name returns existing id");

    let added = map
        .bind(gameplay, "jump", Control::Key(KeyCode::W))
        .expect("add W");
    assert_eq!(first, added);

    let mut state = InputState::new(map);
    state.feed(InputEvent::KeyPressed(KeyCode::W));
    assert!(state.is_down("jump"), "either bound control triggers");
}

#[test]
fn binding_conflict_is_error_then_unbind_allows_rebind() {
    let (mut map, gameplay, _menu) = base_map();
    map.bind(gameplay, "jump", Control::Key(KeyCode::Space))
        .expect("bind jump");

    let conflict = map.bind(gameplay, "fire", Control::Key(KeyCode::Space));
    assert_eq!(
        conflict,
        Err(InputError::BindingConflict {
            control: Control::Key(KeyCode::Space),
            existing_action: "jump".to_owned(),
        })
    );

    // Failed bind must not have created/mutated "fire".
    assert_eq!(map.action_id(gameplay, "fire"), None);

    assert!(map.unbind(gameplay, "jump", Control::Key(KeyCode::Space)));
    assert!(!map.unbind(gameplay, "jump", Control::Key(KeyCode::Space)));
    assert!(!map.unbind(gameplay, "missing", Control::Key(KeyCode::Space)));

    let fire = map
        .bind(gameplay, "fire", Control::Key(KeyCode::Space))
        .expect("rebind after unbind");

    let mut state = InputState::new(map);
    state.feed(InputEvent::KeyPressed(KeyCode::Space));
    assert!(!state.is_down("jump"));
    assert!(state.is_down("fire"));
    assert!(state.is_down_by_id(fire));
}

#[test]
fn axis_pole_conflicts_with_action_binding() {
    let (mut map, gameplay, _menu) = base_map();
    map.bind(gameplay, "left", Control::Key(KeyCode::A))
        .expect("bind");
    let conflict = map.bind_axis(
        gameplay,
        "move_x",
        Control::Key(KeyCode::A),
        Control::Key(KeyCode::D),
        0.1,
    );
    assert!(matches!(
        conflict,
        Err(InputError::BindingConflict {
            control: Control::Key(KeyCode::A),
            ..
        })
    ));
    assert_eq!(map.axis_id(gameplay, "move_x"), None);
}

#[test]
fn context_switch_hides_and_restores_held_actions_without_edge() {
    let (mut map, gameplay, menu) = base_map();
    map.bind(gameplay, "forward", Control::Key(KeyCode::W))
        .expect("bind gameplay");
    map.bind(menu, "confirm", Control::Key(KeyCode::W))
        .expect("same key in another context is allowed");
    let mut state = InputState::new(map);

    state.feed(InputEvent::KeyPressed(KeyCode::W));
    assert!(state.is_down("forward"));

    state.begin_frame();
    state.set_active_context("menu").expect("switch to menu");
    // Held globally, and "confirm" in menu is bound to the same key.
    assert!(!state.is_down("forward"), "inactive context not queryable");
    assert!(state.is_down("confirm"));

    state.set_active_context("gameplay").expect("switch back");
    assert!(state.is_down("forward"), "true while still held");
    assert!(
        !state.just_pressed("forward"),
        "switching creates no press edge"
    );
    assert!(state.control_down(Control::Key(KeyCode::W)));
}

#[test]
fn no_active_context_queries_are_false_but_held_is_tracked() {
    let mut map = InputMap::new();
    let gameplay = map.add_context("gameplay").expect("context");
    map.bind(gameplay, "jump", Control::Key(KeyCode::Space))
        .expect("bind");
    // Deliberately no set_active_context call.
    let mut state = InputState::new(map);
    state.feed(InputEvent::KeyPressed(KeyCode::Space));
    assert!(!state.is_down("jump"));
    assert!(!state.just_pressed("jump"));

    state.set_active_context("gameplay").expect("activate");
    assert!(state.is_down("jump"), "held tracked globally");
    assert!(!state.just_pressed("jump"), "no edge while inactive");
}

#[test]
fn focus_lost_clears_held_and_marks_just_released() {
    let (mut map, gameplay, _menu) = base_map();
    map.bind(gameplay, "jump", Control::Key(KeyCode::Space))
        .expect("bind");
    map.bind(gameplay, "fire", Control::Mouse(MouseButton::Left))
        .expect("bind");
    let mut state = InputState::new(map);

    state.feed(InputEvent::KeyPressed(KeyCode::Space));
    state.feed(InputEvent::MousePressed(MouseButton::Left));
    state.begin_frame();
    assert!(state.is_down("jump") && state.is_down("fire"));

    state.feed(InputEvent::FocusLost);
    assert!(!state.is_down("jump"));
    assert!(!state.is_down("fire"));
    assert!(state.just_released("jump"));
    assert!(state.just_released("fire"));
    assert!(!state.control_down(Control::Key(KeyCode::Space)));
    assert!(!state.control_down(Control::Mouse(MouseButton::Left)));

    state.begin_frame();
    assert!(!state.just_released("jump"));

    // FocusLost with nothing held is a no-op (no spurious edges).
    state.feed(InputEvent::FocusLost);
    assert!(!state.just_released("jump"));
}

#[test]
fn unknown_action_and_axis_queries_are_lenient() {
    let (map, _gameplay, _menu) = base_map();
    let state = InputState::new(map);
    assert!(!state.is_down("nope"));
    assert!(!state.just_pressed("nope"));
    assert!(!state.just_released("nope"));
    assert_axis(state.axis("nope"), 0.0);
    assert_eq!(state.axis_deadzone("nope"), None);
    assert!(!state.is_down_by_id(dabi_input::ActionId(999)));
    assert_axis(state.axis_by_id(dabi_input::AxisId(999)), 0.0);
}

#[test]
fn duplicate_context_and_unknown_context_are_errors() {
    let (mut map, _gameplay, _menu) = base_map();
    assert_eq!(
        map.add_context("gameplay"),
        Err(InputError::DuplicateContext("gameplay".to_owned()))
    );
    assert_eq!(
        map.set_active_context("missing"),
        Err(InputError::UnknownContext("missing".to_owned()))
    );
    let bad = map.bind(
        dabi_input::ContextId(999),
        "jump",
        Control::Key(KeyCode::Space),
    );
    assert!(matches!(bad, Err(InputError::UnknownContext(_))));
}

#[test]
fn unbind_action_removes_action_and_id_is_never_reused() {
    let (mut map, gameplay, _menu) = base_map();
    let jump = map
        .bind(gameplay, "jump", Control::Key(KeyCode::Space))
        .expect("jump");
    assert!(map.unbind_action(gameplay, "jump"));
    assert!(!map.unbind_action(gameplay, "jump"), "already gone");
    assert_eq!(map.action_id(gameplay, "jump"), None);

    // The freed control can be rebound, but to a fresh id.
    let fire = map
        .bind(gameplay, "fire", Control::Key(KeyCode::Space))
        .expect("fire");
    assert_ne!(jump, fire);
    assert_eq!(fire.get(), jump.get() + 1);

    let mut state = InputState::new(map);
    state.feed(InputEvent::KeyPressed(KeyCode::Space));
    assert!(!state.is_down_by_id(jump), "removed id is invalidated");
    assert!(!state.is_down("jump"));
    assert!(state.is_down("fire"));
}

#[test]
fn unbind_removes_control_from_chord_and_drops_small_chord() {
    let (mut map, gameplay, _menu) = base_map();
    map.bind_chord(
        gameplay,
        "save",
        &[
            Control::Key(KeyCode::Ctrl),
            Control::Key(KeyCode::S),
            Control::Key(KeyCode::D),
        ],
    )
    .expect("chord");
    assert!(map.unbind(gameplay, "save", Control::Key(KeyCode::D)));

    let mut state = InputState::new(map);
    state.feed(InputEvent::KeyPressed(KeyCode::Ctrl));
    state.feed(InputEvent::KeyPressed(KeyCode::S));
    assert!(state.is_down("save"), "remaining Ctrl+S chord completes");

    // Removing another member drops the chord below two -> action up.
    assert!(
        state
            .map_mut()
            .unbind(gameplay, "save", Control::Key(KeyCode::S))
    );
    assert!(!state.is_down("save"));
}

#[test]
fn bind_axis_rebind_replaces_poles_and_unbind_axis_frees_them() {
    let (mut map, gameplay, _menu) = base_map();
    let axis = map
        .bind_axis(
            gameplay,
            "move_x",
            Control::Key(KeyCode::A),
            Control::Key(KeyCode::D),
            0.1,
        )
        .expect("axis");
    let rebound = map
        .bind_axis(
            gameplay,
            "move_x",
            Control::Key(KeyCode::ArrowLeft),
            Control::Key(KeyCode::ArrowRight),
            0.2,
        )
        .expect("rebind axis");
    assert_eq!(axis, rebound);

    let mut state = InputState::new(map);
    state.feed(InputEvent::KeyPressed(KeyCode::ArrowRight));
    assert_axis(state.axis("move_x"), 1.0);
    assert_eq!(state.axis_deadzone("move_x"), Some(0.2));

    assert!(state.map_mut().unbind_axis(gameplay, "move_x"));
    assert_axis(state.axis("move_x"), 0.0);
    assert_axis(state.axis_by_id(axis), 0.0);
    // Old pole is free for an action now.
    state
        .map_mut()
        .bind(gameplay, "strafe", Control::Key(KeyCode::D))
        .expect("rebind freed pole");
}
