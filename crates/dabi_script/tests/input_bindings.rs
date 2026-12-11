//! Integration tests for the host-fed input snapshot bindings
//! (`dabi.input_down` / `dabi.input_axis` / `dabi.input_just_pressed`).
//!
//! Expected log strings are Lua `tostring` renderings measured on
//! this host (mlua 0.12.3 / Luau 0.748), matching the existing
//! suites: booleans render `true`/`false`, `0.0` renders `0`, `1.0`
//! renders `1`, `-0.5` renders `-0.5`.

use dabi_input::{Control, InputEvent, InputMap, InputState, KeyCode};
use dabi_script::{InputSnapshot, ScriptHost};

fn logs_after(host: &mut ScriptHost, name: &str, source: &str) -> Vec<String> {
    host.run(name, source).expect("input chunk must run");
    host.take_logs()
}

#[test]
fn no_snapshot_set_reads_false_and_zero() {
    let mut host = ScriptHost::new().expect("host");
    let logs = logs_after(
        &mut host,
        "no-snapshot",
        r#"
            dabi.log(tostring(dabi.input_down("jump")))
            dabi.log(tostring(dabi.input_axis("move_x")))
            dabi.log(tostring(dabi.input_just_pressed("jump")))
        "#,
    );
    assert_eq!(logs, ["false", "0", "false"]);
}

#[test]
fn from_input_state_captures_down_edge_and_axis_per_frame() {
    let mut map = InputMap::new();
    let ctx = map.add_context("game").expect("context");
    map.set_active_context("game").expect("activate");
    map.bind(ctx, "jump", Control::Key(KeyCode::Space))
        .expect("bind jump");
    map.bind_axis(
        ctx,
        "move_x",
        Control::Key(KeyCode::A),
        Control::Key(KeyCode::D),
        0.0,
    )
    .expect("bind move_x");
    let mut state = InputState::new(map);

    let mut host = ScriptHost::new().expect("host");

    // Frame 1: press Space (jump edge) and hold D (+1 on move_x).
    state.begin_frame();
    state.feed(InputEvent::KeyPressed(KeyCode::Space));
    state.feed(InputEvent::KeyPressed(KeyCode::D));
    let snapshot = InputSnapshot::from_input_state(&state, &["jump"], &["move_x"]);
    assert!(snapshot.is_down("jump"));
    assert!(snapshot.just_pressed("jump"));
    assert_eq!(snapshot.axis("move_x"), 1.0);
    host.set_input_snapshot(snapshot);
    let logs = logs_after(
        &mut host,
        "frame1",
        r#"
            dabi.log(tostring(dabi.input_down("jump")))
            dabi.log(tostring(dabi.input_just_pressed("jump")))
            dabi.log(tostring(dabi.input_axis("move_x")))
            dabi.log(tostring(dabi.input_down("fire")))
            dabi.log(tostring(dabi.input_axis("nope")))
        "#,
    );
    assert_eq!(logs, ["true", "true", "1", "false", "0"]);

    // Frame 2: begin_frame cleared the edge; both controls still held.
    state.begin_frame();
    let snapshot = InputSnapshot::from_input_state(&state, &["jump"], &["move_x"]);
    assert!(snapshot.is_down("jump"));
    assert!(!snapshot.just_pressed("jump"));
    host.set_input_snapshot(snapshot);
    let logs = logs_after(
        &mut host,
        "frame2",
        r#"
            dabi.log(tostring(dabi.input_down("jump")))
            dabi.log(tostring(dabi.input_just_pressed("jump")))
            dabi.log(tostring(dabi.input_axis("move_x")))
        "#,
    );
    assert_eq!(logs, ["true", "false", "1"]);
}

#[test]
fn unlisted_actions_read_false_even_when_state_is_down() {
    // The caller controls the script-visible surface: an action that
    // was not listed at snapshot-build time is absent, however down
    // it is in the live state.
    let mut map = InputMap::new();
    let ctx = map.add_context("game").expect("context");
    map.set_active_context("game").expect("activate");
    map.bind(ctx, "jump", Control::Key(KeyCode::Space))
        .expect("bind jump");
    let mut state = InputState::new(map);
    state.begin_frame();
    state.feed(InputEvent::KeyPressed(KeyCode::Space));
    assert!(state.is_down("jump"));

    let snapshot = InputSnapshot::from_input_state(&state, &[], &[]);
    assert!(!snapshot.is_down("jump"));

    let mut host = ScriptHost::new().expect("host");
    host.set_input_snapshot(snapshot);
    let logs = logs_after(
        &mut host,
        "unlisted",
        r#"dabi.log(tostring(dabi.input_down("jump")))"#,
    );
    assert_eq!(logs, ["false"]);
}

#[test]
fn direct_snapshot_builder_exact_values_and_unknowns() {
    let mut snapshot = InputSnapshot::new();
    snapshot.set_down("jump", true);
    snapshot.set_axis("move_x", -0.5);
    snapshot.set_just_pressed("jump", true);
    // Clearing an edge removes it again.
    snapshot.set_just_pressed("fire", true);
    snapshot.set_just_pressed("fire", false);
    assert!(snapshot.is_down("jump"));
    assert_eq!(snapshot.axis("move_x"), -0.5);
    assert!(snapshot.just_pressed("jump"));
    assert!(!snapshot.just_pressed("fire"));
    assert!(!snapshot.is_down("nope"));
    assert_eq!(snapshot.axis("nope"), 0.0);
    assert!(!snapshot.just_pressed("nope"));

    let mut host = ScriptHost::new().expect("host");
    host.set_input_snapshot(snapshot);
    let logs = logs_after(
        &mut host,
        "builder",
        r#"
            dabi.log(tostring(dabi.input_down("jump")))
            dabi.log(tostring(dabi.input_axis("move_x")))
            dabi.log(tostring(dabi.input_just_pressed("jump")))
            dabi.log(tostring(dabi.input_down("nope")))
            dabi.log(tostring(dabi.input_axis("nope")))
            dabi.log(tostring(dabi.input_just_pressed("nope")))
        "#,
    );
    assert_eq!(logs, ["true", "-0.5", "true", "false", "0", "false"]);
}

#[test]
fn snapshot_replacement_is_wholesale() {
    let mut host = ScriptHost::new().expect("host");

    let mut a = InputSnapshot::new();
    a.set_down("jump", true);
    a.set_axis("move_x", 1.0);
    host.set_input_snapshot(a);
    let logs = logs_after(
        &mut host,
        "snap-a",
        r#"
            dabi.log(tostring(dabi.input_down("jump")))
            dabi.log(tostring(dabi.input_axis("move_x")))
        "#,
    );
    assert_eq!(logs, ["true", "1"]);

    host.set_input_snapshot(InputSnapshot::new());
    let logs = logs_after(
        &mut host,
        "snap-b",
        r#"
            dabi.log(tostring(dabi.input_down("jump")))
            dabi.log(tostring(dabi.input_axis("move_x")))
        "#,
    );
    assert_eq!(logs, ["false", "0"]);
}

#[test]
fn nan_axis_is_stored_as_zero() {
    let mut snapshot = InputSnapshot::new();
    snapshot.set_axis("x", f32::NAN);
    snapshot.set_axis("y", f32::INFINITY);
    assert_eq!(snapshot.axis("x"), 0.0);
    assert_eq!(snapshot.axis("y"), 0.0);

    let mut host = ScriptHost::new().expect("host");
    host.set_input_snapshot(snapshot);
    let logs = logs_after(
        &mut host,
        "nan-axis",
        r#"
            dabi.log(tostring(dabi.input_axis("x") == 0))
            dabi.log(tostring(dabi.input_axis("x")))
        "#,
    );
    assert_eq!(logs, ["true", "0"]);
}
