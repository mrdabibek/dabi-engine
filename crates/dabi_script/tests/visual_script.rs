//! Integration tests for visual scripting v1 (`visual` module):
//! Luau codegen goldens, host-execution proof through the same
//! wrapper-chunk entity bridge the editor uses for PIE scripts,
//! and graph validation failures. Like the editor bridge, each
//! wrapper chunk builds a *fresh* entity table from Rust-held
//! state, calls the generated `on_start`/`on_update` global, and
//! logs the mutated fields back for Rust to parse into the next
//! call's state. (A table retained as a global from an earlier
//! chunk does not observe callback mutations made from a later
//! chunk under the sandbox environment — measured while writing
//! these tests, and exactly why the editor bridge is shaped as a
//! per-call fresh table plus log read-back.)

use dabi_script::{
    Axis, CondExpr, MAX_VISUAL_NESTING_DEPTH, ScalarExpr, VNode, Vec3Expr, VisualGraph,
    VisualScriptError, generate_visual,
};

fn generate_ok(nodes: Vec<VNode>) -> String {
    VisualGraph::new(nodes)
        .generate()
        .expect("test graph must generate")
}

fn generate_err_text(nodes: Vec<VNode>) -> String {
    match VisualGraph::new(nodes).generate() {
        Ok(source) => panic!("invalid graph unexpectedly generated:\n{source}"),
        Err(error) => error.to_string(),
    }
}

fn run_ok(host: &mut dabi_script::ScriptHost, name: &str, source: &str) {
    host.run(name, source)
        .unwrap_or_else(|e| panic!("chunk {name} failed: {e}"));
}

const LOG_POSITION: &str = "dabi.log(tostring(__dabi_entity.position.x) .. \",\" \
.. tostring(__dabi_entity.position.y) .. \",\" .. tostring(__dabi_entity.position.z))";

const LOG_POSITION_X_AND_SCALE_X: &str = "dabi.log(tostring(__dabi_entity.position.x) \
.. \",\" .. tostring(__dabi_entity.scale.x))";

/// One editor-style wrapper call: build a fresh entity table (in
/// the bridge shape: `position`/`scale` xyz, `rotation` xyzw
/// identity) from the Rust-held `position`/`scale`, invoke `call`
/// (e.g. `on_start(__dabi_entity)`), then run `read_back` (a
/// `dabi.log(...)` statement, or empty) against the mutated table
/// in the same chunk. Returns every log line the chunk produced.
fn wrap_call(
    host: &mut dabi_script::ScriptHost,
    name: &str,
    position: [f32; 3],
    scale: [f32; 3],
    call: &str,
    read_back: &str,
) -> Vec<String> {
    let source = format!(
        "__dabi_entity = {{ position = {{ x = {}, y = {}, z = {} }}, \
         rotation = {{ x = 0, y = 0, z = 0, w = 1 }}, \
         scale = {{ x = {}, y = {}, z = {} }} }}\n{call}\n{read_back}\n",
        position[0], position[1], position[2], scale[0], scale[1], scale[2],
    );
    run_ok(host, name, &source);
    host.take_logs()
}

fn parse_numbers(line: &str) -> Vec<f32> {
    line.split(',')
        .map(|token| token.parse::<f32>().expect("read-back number"))
        .collect()
}

#[test]
fn golden_on_start_set_position_and_log() {
    let source = generate_ok(vec![
        VNode::EventOnStart,
        VNode::SetPosition {
            value: Vec3Expr::Const([1.0, 2.0, 3.0]),
        },
        VNode::Log {
            message: "hello".to_string(),
        },
    ]);
    let expected = r#"function on_start(entity)
    entity.position.x = 1
    entity.position.y = 2
    entity.position.z = 3
    dabi.log("hello")
end
"#;
    assert_eq!(source, expected);
    assert!(!source.contains("on_update"), "absent event is omitted");
}

#[test]
fn golden_on_update_add_to_position() {
    let source = generate_ok(vec![
        VNode::EventOnUpdate,
        VNode::AddToPosition {
            delta: Vec3Expr::Const([0.5, 0.0, 0.0]),
        },
    ]);
    let expected = r"local _dabi_elapsed = 0
function on_update(entity, dt)
    _dabi_elapsed = _dabi_elapsed + dt
    entity.position.x = entity.position.x + 0.5
    entity.position.y = entity.position.y + 0
    entity.position.z = entity.position.z + 0
end
";
    assert_eq!(source, expected);
    assert!(!source.contains("on_start"), "absent event is omitted");
}

#[test]
fn golden_conditional_nesting_and_set_scale() {
    let source = generate_ok(vec![
        VNode::EventOnUpdate,
        VNode::Conditional {
            condition: CondExpr::Greater {
                left: ScalarExpr::Mul(Box::new(ScalarExpr::Const(2.0)), Box::new(ScalarExpr::Dt)),
                right: ScalarExpr::PositionComponent(Axis::X),
            },
            then: vec![
                VNode::SetScale {
                    value: Vec3Expr::Const([2.0, 2.0, 2.0]),
                },
                VNode::Conditional {
                    condition: CondExpr::Greater {
                        left: ScalarExpr::Elapsed,
                        right: ScalarExpr::Const(1.5),
                    },
                    then: vec![VNode::Log {
                        message: "deep".to_string(),
                    }],
                    else_: vec![],
                },
            ],
            else_: vec![],
        },
    ]);
    let expected = r#"local _dabi_elapsed = 0
function on_update(entity, dt)
    _dabi_elapsed = _dabi_elapsed + dt
    if (2 * dt) > entity.position.x then
        entity.scale.x = 2
        entity.scale.y = 2
        entity.scale.z = 2
        if _dabi_elapsed > 1.5 then
            dabi.log("deep")
        end
    end
end
"#;
    assert_eq!(source, expected);
}

#[test]
fn golden_string_escaping() {
    // Quote, newline, tab, backslash, a C0 control (decimal-escaped
    // as \001) and non-ASCII text (emitted raw UTF-8).
    let message = "say \"hi\"\n\tback\\slash\u{1}héllo 🦀";
    let source = generate_ok(vec![
        VNode::EventOnStart,
        VNode::Log {
            message: message.to_string(),
        },
    ]);
    let expected = r#"function on_start(entity)
    dabi.log("say \"hi\"\n\tback\\slash\001héllo 🦀")
end
"#;
    assert_eq!(source, expected);
}

#[test]
fn execution_start_then_updates_mutate_entity() {
    let source = generate_ok(vec![
        VNode::EventOnStart,
        VNode::SetPosition {
            value: Vec3Expr::Const([1.0, 2.0, 3.0]),
        },
        VNode::Log {
            message: "started".to_string(),
        },
        VNode::EventOnUpdate,
        VNode::AddToPosition {
            delta: Vec3Expr::Const([0.5, 0.0, 0.0]),
        },
    ]);
    let mut host = dabi_script::ScriptHost::new().expect("host");
    run_ok(&mut host, "visual-generated", &source);

    // on_start through an editor-style wrapper: log lines are the
    // graph's own "started" plus the position read-back.
    let logs = wrap_call(
        &mut host,
        "wrap-start",
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        "on_start(__dabi_entity)",
        LOG_POSITION,
    );
    assert_eq!(logs, ["started", "1,2,3"]);
    let mut position = parse_numbers(&logs[1])
        .try_into()
        .unwrap_or_else(|v: Vec<f32>| panic!("expected 3 position numbers, got {v:?}"));

    // Three on_update ticks (dt value is irrelevant to the constant
    // delta): x advances 1 -> 1.5 -> 2 -> 2.5, y/z untouched. Each
    // tick feeds the parsed read-back into the next fresh table,
    // exactly like the editor session TRS loop.
    for (index, expected) in ["1.5,2,3", "2,2,3", "2.5,2,3"].iter().enumerate() {
        let name = format!("wrap-update-{index}");
        let logs = wrap_call(
            &mut host,
            &name,
            position,
            [1.0, 1.0, 1.0],
            "on_update(__dabi_entity, 0.1)",
            LOG_POSITION,
        );
        assert_eq!(logs, [*expected], "after update tick {}", index + 1);
        position = parse_numbers(&logs[0])
            .try_into()
            .unwrap_or_else(|v: Vec<f32>| panic!("expected 3 position numbers, got {v:?}"));
    }
    assert_eq!(position, [2.5, 2.0, 3.0]);
}

#[test]
fn execution_conditional_uses_accumulated_elapsed() {
    let source = generate_ok(vec![
        VNode::EventOnUpdate,
        VNode::Conditional {
            condition: CondExpr::Greater {
                left: ScalarExpr::Elapsed,
                right: ScalarExpr::Const(0.15),
            },
            then: vec![
                VNode::AddToPosition {
                    delta: Vec3Expr::Const([1.0, 0.0, 0.0]),
                },
                VNode::SetScale {
                    value: Vec3Expr::Const([2.0, 2.0, 2.0]),
                },
            ],
            else_: vec![],
        },
    ]);
    let mut host = dabi_script::ScriptHost::new().expect("host");
    run_ok(&mut host, "visual-elapsed", &source);

    // dt = 0.1 per tick: elapsed is 0.1 (no branch), 0.2 (branch),
    // 0.3 (branch) — so x goes 0 -> 0 -> 1 -> 2 and scale.x becomes 2.
    // The accumulator is the generated chunk's upvalue, so it
    // persists across wrapper chunks even though each call passes a
    // fresh entity table.
    let mut position = [0.0_f32, 0.0, 0.0];
    let mut scale = [1.0_f32, 1.0, 1.0];
    for (index, expected) in ["0,1", "1,2", "2,2"].iter().enumerate() {
        let name = format!("wrap-tick-{index}");
        let logs = wrap_call(
            &mut host,
            &name,
            position,
            scale,
            "on_update(__dabi_entity, 0.1)",
            LOG_POSITION_X_AND_SCALE_X,
        );
        assert_eq!(logs, [*expected], "after tick {}", index + 1);
        let numbers = parse_numbers(&logs[0]);
        position[0] = numbers[0];
        scale[0] = numbers[1];
    }
    assert_eq!(position, [2.0, 0.0, 0.0]);
    assert_eq!(scale, [2.0, 1.0, 1.0]);
}

#[test]
fn execution_log_message_roundtrips_through_host() {
    let message = "say \"hi\"\n\tback\\slash\u{1}\u{1f}héllo 🦀";
    let source = generate_ok(vec![
        VNode::EventOnStart,
        VNode::Log {
            message: message.to_string(),
        },
    ]);
    let mut host = dabi_script::ScriptHost::new().expect("host");
    run_ok(&mut host, "visual-log", &source);
    let logs = wrap_call(
        &mut host,
        "wrap-log",
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        "on_start(__dabi_entity)",
        "",
    );
    // The escaped literal decodes in Luau to the exact Rust string.
    assert_eq!(logs, [message.to_string()]);
}

#[test]
fn validation_duplicate_events_rejected() {
    for nodes in [
        vec![VNode::EventOnStart, VNode::EventOnStart],
        vec![VNode::EventOnUpdate, VNode::EventOnUpdate],
        vec![
            VNode::EventOnStart,
            VNode::EventOnUpdate,
            VNode::EventOnStart,
        ],
    ] {
        let text = generate_err_text(nodes);
        assert!(text.contains("duplicate"), "error text: {text}");
    }
}

#[test]
fn validation_action_before_event_rejected() {
    let text = generate_err_text(vec![
        VNode::SetPosition {
            value: Vec3Expr::Const([0.0, 0.0, 0.0]),
        },
        VNode::EventOnStart,
    ]);
    assert!(text.contains("before any event"), "error text: {text}");

    let text = generate_err_text(vec![VNode::Conditional {
        condition: CondExpr::Greater {
            left: ScalarExpr::Const(1.0),
            right: ScalarExpr::Const(0.0),
        },
        then: vec![VNode::Log {
            message: "x".to_string(),
        }],
        else_: vec![],
    }]);
    assert!(text.contains("before any event"), "error text: {text}");
}

#[test]
fn validation_event_inside_conditional_rejected() {
    let text = generate_err_text(vec![
        VNode::EventOnUpdate,
        VNode::Conditional {
            condition: CondExpr::Greater {
                left: ScalarExpr::Const(1.0),
                right: ScalarExpr::Const(0.0),
            },
            then: vec![VNode::EventOnStart],
            else_: vec![],
        },
    ]);
    assert!(text.contains("top level"), "error text: {text}");
}

#[test]
fn validation_empty_graph_rejected() {
    let graph = VisualGraph::new(vec![]);
    match graph.validate() {
        Err(VisualScriptError::Invalid(message)) => {
            assert!(message.contains("empty"), "message: {message}");
        }
        other => panic!("empty graph must be rejected, got {other:?}"),
    }
    let text = generate_err_text(vec![]);
    assert!(text.contains("empty"), "error text: {text}");
}

#[test]
fn validation_non_finite_constants_rejected() {
    let text = generate_err_text(vec![
        VNode::EventOnStart,
        VNode::SetPosition {
            value: Vec3Expr::Const([f32::NAN, 0.0, 0.0]),
        },
    ]);
    assert!(text.contains("finite"), "error text: {text}");

    let text = generate_err_text(vec![
        VNode::EventOnUpdate,
        VNode::Conditional {
            condition: CondExpr::Greater {
                left: ScalarExpr::Add(
                    Box::new(ScalarExpr::Const(f32::INFINITY)),
                    Box::new(ScalarExpr::Const(1.0)),
                ),
                right: ScalarExpr::Const(0.0),
            },
            then: vec![],
            else_: vec![],
        },
    ]);
    assert!(text.contains("finite"), "error text: {text}");

    let text = generate_err_text(vec![
        VNode::EventOnStart,
        VNode::SetScale {
            value: Vec3Expr::Add(
                Box::new(Vec3Expr::Const([0.0, 0.0, 0.0])),
                Box::new(Vec3Expr::Const([f32::NEG_INFINITY, 0.0, 0.0])),
            ),
        },
    ]);
    assert!(text.contains("finite"), "error text: {text}");
}

fn nested_conditional(depth: usize) -> VNode {
    let mut node = VNode::Log {
        message: "leaf".to_string(),
    };
    for _ in 0..depth {
        node = VNode::Conditional {
            condition: CondExpr::Greater {
                left: ScalarExpr::Const(1.0),
                right: ScalarExpr::Const(0.0),
            },
            then: vec![node],
            else_: vec![],
        };
    }
    node
}

#[test]
fn validation_nesting_depth_cap() {
    // Exactly at the cap generates; one deeper is rejected.
    let ok = VisualGraph::new(vec![
        VNode::EventOnStart,
        nested_conditional(MAX_VISUAL_NESTING_DEPTH),
    ]);
    assert!(
        ok.generate()
            .expect("at-cap graph generates")
            .contains("\"leaf\"")
    );

    let text = generate_err_text(vec![
        VNode::EventOnStart,
        nested_conditional(MAX_VISUAL_NESTING_DEPTH + 1),
    ]);
    assert!(text.contains("nesting"), "error text: {text}");
}

#[test]
fn validation_time_reads_rejected_outside_on_update() {
    for expr in [ScalarExpr::Elapsed, ScalarExpr::Dt] {
        let text = generate_err_text(vec![
            VNode::EventOnStart,
            VNode::Conditional {
                condition: CondExpr::Greater {
                    left: expr,
                    right: ScalarExpr::Const(0.0),
                },
                then: vec![],
                else_: vec![],
            },
        ]);
        assert!(text.contains("on_update"), "error text: {text}");
    }
    // The same reads are legal inside on_update (also covered by
    // the goldens above).
    assert!(
        VisualGraph::new(vec![
            VNode::EventOnUpdate,
            VNode::Conditional {
                condition: CondExpr::Greater {
                    left: ScalarExpr::Elapsed,
                    right: ScalarExpr::Dt,
                },
                then: vec![],
                else_: vec![],
            },
        ])
        .validate()
        .is_ok()
    );
}

#[test]
fn determinism_generate_twice_identical() {
    let graph = VisualGraph::new(vec![
        VNode::EventOnUpdate,
        VNode::AddToPosition {
            delta: Vec3Expr::Add(
                Box::new(Vec3Expr::Position),
                Box::new(Vec3Expr::Const([0.25, 0.0, 0.0])),
            ),
        },
        VNode::EventOnStart,
        VNode::SetScale {
            value: Vec3Expr::Const([1.0, 1.0, 1.0]),
        },
    ]);
    let first = graph.generate().expect("first generate");
    let second = graph.generate().expect("second generate");
    assert_eq!(first, second);
    assert_eq!(generate_visual(&graph).expect("free fn generate"), first);
    assert!(graph.validate().is_ok());
}

fn nested_repeat(depth: usize) -> VNode {
    let mut node = VNode::Log {
        message: "leaf".to_string(),
    };
    for _ in 0..depth {
        node = VNode::Repeat {
            times: 1,
            body: vec![node],
        };
    }
    node
}

fn nested_else_conditional(depth: usize) -> VNode {
    let mut node = VNode::Log {
        message: "leaf".to_string(),
    };
    for _ in 0..depth {
        node = VNode::Conditional {
            condition: CondExpr::Greater {
                left: ScalarExpr::Const(1.0),
                right: ScalarExpr::Const(0.0),
            },
            then: vec![],
            else_: vec![node],
        };
    }
    node
}

#[test]
fn golden_conditional_else_branch() {
    let source = generate_ok(vec![
        VNode::EventOnUpdate,
        VNode::Conditional {
            condition: CondExpr::Greater {
                left: ScalarExpr::Elapsed,
                right: ScalarExpr::Const(0.15),
            },
            then: vec![VNode::SetPosition {
                value: Vec3Expr::Const([9.0, 9.0, 9.0]),
            }],
            else_: vec![VNode::Log {
                message: "early".to_string(),
            }],
        },
    ]);
    let expected = r#"local _dabi_elapsed = 0
function on_update(entity, dt)
    _dabi_elapsed = _dabi_elapsed + dt
    if _dabi_elapsed > 0.15 then
        entity.position.x = 9
        entity.position.y = 9
        entity.position.z = 9
    else
        dabi.log("early")
    end
end
"#;
    assert_eq!(source, expected);
}

#[test]
fn execution_conditional_else_takes_both_paths() {
    let source = generate_ok(vec![
        VNode::EventOnUpdate,
        VNode::Conditional {
            condition: CondExpr::Greater {
                left: ScalarExpr::Elapsed,
                right: ScalarExpr::Const(0.15),
            },
            then: vec![VNode::SetPosition {
                value: Vec3Expr::Const([9.0, 9.0, 9.0]),
            }],
            else_: vec![VNode::Log {
                message: "early".to_string(),
            }],
        },
    ]);
    let mut host = dabi_script::ScriptHost::new().expect("host");
    run_ok(&mut host, "visual-else", &source);

    // dt = 0.1 per tick: tick 1 accumulates elapsed 0.1 (else path:
    // logs "early", position untouched), ticks 2-3 accumulate
    // 0.2/0.3 (then path: position set to 9,9,9, no other log).
    // Each tick feeds the parsed read-back into the next fresh
    // table, exactly like the editor session TRS loop.
    let mut position = [0.0_f32, 0.0, 0.0];
    let expected_logs: [&[&str]; 3] = [&["early", "0,0,0"], &["9,9,9"], &["9,9,9"]];
    for (index, expected) in expected_logs.iter().enumerate() {
        let name = format!("wrap-else-tick-{index}");
        let logs = wrap_call(
            &mut host,
            &name,
            position,
            [1.0, 1.0, 1.0],
            "on_update(__dabi_entity, 0.1)",
            LOG_POSITION,
        );
        assert_eq!(logs, *expected, "after tick {}", index + 1);
        position = parse_numbers(&logs[logs.len() - 1])
            .try_into()
            .unwrap_or_else(|v: Vec<f32>| panic!("expected 3 position numbers, got {v:?}"));
    }
    assert_eq!(position, [9.0, 9.0, 9.0]);
}

#[test]
fn golden_repeat_counted_loop() {
    let source = generate_ok(vec![
        VNode::EventOnUpdate,
        VNode::Repeat {
            times: 3,
            body: vec![
                VNode::AddToPosition {
                    delta: Vec3Expr::Const([0.5, 0.0, 0.0]),
                },
                VNode::Log {
                    message: "step".to_string(),
                },
            ],
        },
    ]);
    let expected = r#"local _dabi_elapsed = 0
function on_update(entity, dt)
    _dabi_elapsed = _dabi_elapsed + dt
    for _i = 1, 3 do
        entity.position.x = entity.position.x + 0.5
        entity.position.y = entity.position.y + 0
        entity.position.z = entity.position.z + 0
        dabi.log("step")
    end
end
"#;
    assert_eq!(source, expected);
}

#[test]
fn execution_repeat_adds_per_iteration_and_logs() {
    let source = generate_ok(vec![
        VNode::EventOnUpdate,
        VNode::Repeat {
            times: 3,
            body: vec![
                VNode::AddToPosition {
                    delta: Vec3Expr::Const([0.5, 0.0, 0.0]),
                },
                VNode::Log {
                    message: "step".to_string(),
                },
            ],
        },
    ]);
    let mut host = dabi_script::ScriptHost::new().expect("host");
    run_ok(&mut host, "visual-repeat", &source);

    // One on_update call runs the body 3 times: x advances by
    // 3 * 0.5 = 1.5 and "step" is logged once per iteration.
    let mut position = [0.0_f32, 0.0, 0.0];
    for (index, expected) in ["1.5,0,0", "3,0,0"].iter().enumerate() {
        let name = format!("wrap-repeat-{index}");
        let logs = wrap_call(
            &mut host,
            &name,
            position,
            [1.0, 1.0, 1.0],
            "on_update(__dabi_entity, 0.1)",
            LOG_POSITION,
        );
        assert_eq!(
            logs,
            ["step", "step", "step", *expected],
            "after repeat call {}",
            index + 1
        );
        position = parse_numbers(&logs[3])
            .try_into()
            .unwrap_or_else(|v: Vec<f32>| panic!("expected 3 position numbers, got {v:?}"));
    }
    assert_eq!(position, [3.0, 0.0, 0.0]);
}

#[test]
fn golden_repeat_inside_else_indent() {
    let source = generate_ok(vec![
        VNode::EventOnUpdate,
        VNode::Conditional {
            condition: CondExpr::Greater {
                left: ScalarExpr::Elapsed,
                right: ScalarExpr::Const(0.15),
            },
            then: vec![VNode::SetPosition {
                value: Vec3Expr::Const([9.0, 9.0, 9.0]),
            }],
            else_: vec![VNode::Repeat {
                times: 2,
                body: vec![VNode::Log {
                    message: "early-step".to_string(),
                }],
            }],
        },
    ]);
    let expected = r#"local _dabi_elapsed = 0
function on_update(entity, dt)
    _dabi_elapsed = _dabi_elapsed + dt
    if _dabi_elapsed > 0.15 then
        entity.position.x = 9
        entity.position.y = 9
        entity.position.z = 9
    else
        for _i = 1, 2 do
            dabi.log("early-step")
        end
    end
end
"#;
    assert_eq!(source, expected);
}

#[test]
fn validation_repeat_zero_times_rejected() {
    let text = generate_err_text(vec![
        VNode::EventOnStart,
        VNode::Repeat {
            times: 0,
            body: vec![VNode::Log {
                message: "x".to_string(),
            }],
        },
    ]);
    assert!(text.contains("repeat"), "error text: {text}");
    assert!(text.contains("at least 1"), "error text: {text}");

    // Zero is rejected anywhere in the tree, not only at the top.
    let text = generate_err_text(vec![
        VNode::EventOnUpdate,
        VNode::Conditional {
            condition: CondExpr::Greater {
                left: ScalarExpr::Const(1.0),
                right: ScalarExpr::Const(0.0),
            },
            then: vec![],
            else_: vec![VNode::Repeat {
                times: 0,
                body: vec![],
            }],
        },
    ]);
    assert!(text.contains("repeat"), "error text: {text}");
}

#[test]
fn validation_event_inside_repeat_and_else_rejected() {
    let text = generate_err_text(vec![
        VNode::EventOnUpdate,
        VNode::Repeat {
            times: 2,
            body: vec![VNode::EventOnStart],
        },
    ]);
    assert!(text.contains("top level"), "error text: {text}");

    let text = generate_err_text(vec![
        VNode::EventOnUpdate,
        VNode::Conditional {
            condition: CondExpr::Greater {
                left: ScalarExpr::Const(1.0),
                right: ScalarExpr::Const(0.0),
            },
            then: vec![],
            else_: vec![VNode::EventOnUpdate],
        },
    ]);
    assert!(text.contains("top level"), "error text: {text}");

    // Nested inside both a conditional and a repeat still rejects.
    let text = generate_err_text(vec![
        VNode::EventOnStart,
        VNode::Conditional {
            condition: CondExpr::Greater {
                left: ScalarExpr::Const(1.0),
                right: ScalarExpr::Const(0.0),
            },
            then: vec![VNode::Repeat {
                times: 1,
                body: vec![VNode::EventOnUpdate],
            }],
            else_: vec![],
        },
    ]);
    assert!(text.contains("top level"), "error text: {text}");
}

#[test]
fn validation_repeat_and_else_nesting_depth_cap() {
    // Repeat chains: exactly at the cap generates, one deeper errs.
    let ok = VisualGraph::new(vec![
        VNode::EventOnStart,
        nested_repeat(MAX_VISUAL_NESTING_DEPTH),
    ]);
    assert!(
        ok.generate()
            .expect("at-cap repeat graph generates")
            .contains("\"leaf\"")
    );
    let text = generate_err_text(vec![
        VNode::EventOnStart,
        nested_repeat(MAX_VISUAL_NESTING_DEPTH + 1),
    ]);
    assert!(text.contains("nesting"), "error text: {text}");

    // Else-branch chains count toward the same cap.
    let ok = VisualGraph::new(vec![
        VNode::EventOnStart,
        nested_else_conditional(MAX_VISUAL_NESTING_DEPTH),
    ]);
    assert!(
        ok.generate()
            .expect("at-cap else graph generates")
            .contains("\"leaf\"")
    );
    let text = generate_err_text(vec![
        VNode::EventOnStart,
        nested_else_conditional(MAX_VISUAL_NESTING_DEPTH + 1),
    ]);
    assert!(text.contains("nesting"), "error text: {text}");

    // Conditional and repeat levels add together.
    let wrap_in_conditional = |body: VNode| VNode::Conditional {
        condition: CondExpr::Greater {
            left: ScalarExpr::Const(1.0),
            right: ScalarExpr::Const(0.0),
        },
        then: vec![body],
        else_: vec![],
    };
    assert!(
        VisualGraph::new(vec![
            VNode::EventOnStart,
            wrap_in_conditional(nested_repeat(MAX_VISUAL_NESTING_DEPTH - 1)),
        ])
        .validate()
        .is_ok()
    );
    let text = generate_err_text(vec![
        VNode::EventOnStart,
        wrap_in_conditional(nested_repeat(MAX_VISUAL_NESTING_DEPTH)),
    ]);
    assert!(text.contains("nesting"), "error text: {text}");
}

#[test]
fn validation_time_reads_in_repeat_and_else_follow_event_context() {
    for expr in [ScalarExpr::Elapsed, ScalarExpr::Dt] {
        // Inside a repeat within on_update the same reads are legal.
        assert!(
            VisualGraph::new(vec![
                VNode::EventOnUpdate,
                VNode::Repeat {
                    times: 2,
                    body: vec![VNode::Conditional {
                        condition: CondExpr::Greater {
                            left: expr.clone(),
                            right: ScalarExpr::Const(0.0),
                        },
                        then: vec![VNode::Log {
                            message: "x".to_string(),
                        }],
                        else_: vec![],
                    }],
                },
            ])
            .validate()
            .is_ok()
        );
        // Inside a repeat within on_start they are rejected.
        let text = generate_err_text(vec![
            VNode::EventOnStart,
            VNode::Repeat {
                times: 2,
                body: vec![VNode::Conditional {
                    condition: CondExpr::Greater {
                        left: expr,
                        right: ScalarExpr::Const(0.0),
                    },
                    then: vec![VNode::Log {
                        message: "x".to_string(),
                    }],
                    else_: vec![],
                }],
            },
        ]);
        assert!(text.contains("on_update"), "error text: {text}");
    }

    // Else branches follow the same rule in both contexts.
    let else_with_elapsed = |event: bool| {
        vec![
            if event {
                VNode::EventOnUpdate
            } else {
                VNode::EventOnStart
            },
            VNode::Conditional {
                condition: CondExpr::Greater {
                    left: ScalarExpr::Const(1.0),
                    right: ScalarExpr::Const(0.0),
                },
                then: vec![],
                else_: vec![VNode::Conditional {
                    condition: CondExpr::Greater {
                        left: ScalarExpr::Elapsed,
                        right: ScalarExpr::Const(0.0),
                    },
                    then: vec![VNode::Log {
                        message: "x".to_string(),
                    }],
                    else_: vec![],
                }],
            },
        ]
    };
    assert!(VisualGraph::new(else_with_elapsed(true)).validate().is_ok());
    let text = generate_err_text(else_with_elapsed(false));
    assert!(text.contains("on_update"), "error text: {text}");
}

#[test]
fn determinism_else_repeat_generate_twice_identical() {
    let graph = VisualGraph::new(vec![
        VNode::EventOnStart,
        VNode::SetScale {
            value: Vec3Expr::Const([1.0, 1.0, 1.0]),
        },
        VNode::EventOnUpdate,
        VNode::Conditional {
            condition: CondExpr::Greater {
                left: ScalarExpr::Elapsed,
                right: ScalarExpr::Const(0.15),
            },
            then: vec![VNode::Repeat {
                times: 2,
                body: vec![VNode::AddToPosition {
                    delta: Vec3Expr::Const([0.25, 0.0, 0.0]),
                }],
            }],
            else_: vec![VNode::Log {
                message: "early".to_string(),
            }],
        },
    ]);
    let first = graph.generate().expect("first generate");
    let second = graph.generate().expect("second generate");
    assert_eq!(first, second);
    assert_eq!(generate_visual(&graph).expect("free fn generate"), first);
    assert!(first.contains("    else\n"));
    assert!(first.contains("        for _i = 1, 2 do\n"));
    assert!(graph.validate().is_ok());
}
