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

// ---------------------------------------------------------------------------
// RepeatWhile / SetRotation / Vec3Expr::Scale slice (appended additive
// tests; the 25 tests above are unchanged).
//
// Note on constructing rotation values below: `QuatExpr` is defined
// in `dabi_script`'s `visual` module but is not (yet) re-exported at
// the crate root — `src/lib.rs` is outside this slice's allowed
// files, so the type cannot be named from an integration test. The
// tests therefore build its values through the documented `From`
// conversions (`[f32; 4]` for a constant xyzw quat, an
// `(x, y, z)` scalar triple for Euler degrees), which produce
// exactly `QuatExpr::Const` / `QuatExpr::EulerDegrees`. Adding
// `QuatExpr` to the crate-root `pub use visual::{...}` list in
// `lib.rs` (one line) makes the direct variant spellings nameable.
// ---------------------------------------------------------------------------

const LOG_ROTATION: &str = "dabi.log(tostring(__dabi_entity.rotation.x) \
.. \",\" .. tostring(__dabi_entity.rotation.y) .. \",\" \
.. tostring(__dabi_entity.rotation.z) .. \",\" .. tostring(__dabi_entity.rotation.w))";

fn nested_repeat_while(depth: usize) -> VNode {
    let mut node = VNode::Log {
        message: "leaf".to_string(),
    };
    for _ in 0..depth {
        node = VNode::RepeatWhile {
            condition: CondExpr::Greater {
                left: ScalarExpr::Const(1.0),
                right: ScalarExpr::Const(0.0),
            },
            body: vec![node],
            max_iterations: 1,
        };
    }
    node
}

#[test]
fn golden_repeat_while_counter_and_condition() {
    let graph = VisualGraph::new(vec![
        VNode::EventOnStart,
        VNode::RepeatWhile {
            // `1 > position.x`, i.e. the only v1 comparison shape
            // spelling "while x < 1".
            condition: CondExpr::Greater {
                left: ScalarExpr::Const(1.0),
                right: ScalarExpr::PositionComponent(Axis::X),
            },
            body: vec![
                VNode::AddToPosition {
                    delta: Vec3Expr::Const([0.25, 0.0, 0.0]),
                },
                VNode::Log {
                    message: "step".to_string(),
                },
            ],
            max_iterations: 10,
        },
    ]);
    let source = graph.generate().expect("test graph must generate");
    let expected = r#"function on_start(entity)
    local _dabi_rep_0 = 0
    while 1 > entity.position.x and _dabi_rep_0 < 10 do
        entity.position.x = entity.position.x + 0.25
        entity.position.y = entity.position.y + 0
        entity.position.z = entity.position.z + 0
        dabi.log("step")
        _dabi_rep_0 = _dabi_rep_0 + 1
    end
end
"#;
    assert_eq!(source, expected);
    // Counter naming restarts deterministically per generate call.
    assert_eq!(graph.generate().expect("second generate"), source);
}

#[test]
fn golden_repeat_while_nested_counter_names() {
    let source = generate_ok(vec![
        VNode::EventOnStart,
        VNode::RepeatWhile {
            condition: CondExpr::Greater {
                left: ScalarExpr::Const(1.0),
                right: ScalarExpr::PositionComponent(Axis::X),
            },
            body: vec![
                VNode::RepeatWhile {
                    condition: CondExpr::Greater {
                        left: ScalarExpr::Const(1.0),
                        right: ScalarExpr::Const(0.0),
                    },
                    body: vec![VNode::Log {
                        message: "inner".to_string(),
                    }],
                    max_iterations: 2,
                },
                VNode::Log {
                    message: "outer".to_string(),
                },
            ],
            max_iterations: 5,
        },
    ]);
    // Emission-order indices: outer occurrence is _0, the nested
    // one (emitted inside the outer body) is _1.
    let expected = r#"function on_start(entity)
    local _dabi_rep_0 = 0
    while 1 > entity.position.x and _dabi_rep_0 < 5 do
        local _dabi_rep_1 = 0
        while 1 > 0 and _dabi_rep_1 < 2 do
            dabi.log("inner")
            _dabi_rep_1 = _dabi_rep_1 + 1
        end
        dabi.log("outer")
        _dabi_rep_0 = _dabi_rep_0 + 1
    end
end
"#;
    assert_eq!(source, expected);
}

#[test]
fn golden_set_rotation_const_normalized() {
    let source = generate_ok(vec![
        VNode::EventOnStart,
        VNode::SetRotation {
            value: [1.0, 1.0, 1.0, 1.0].into(),
        },
    ]);
    // [1, 1, 1, 1] normalised in Rust at codegen: length 2, so
    // every emitted component is 0.5.
    let expected = r"function on_start(entity)
    entity.rotation.x = 0.5
    entity.rotation.y = 0.5
    entity.rotation.z = 0.5
    entity.rotation.w = 0.5
end
";
    assert_eq!(source, expected);
    assert!(
        !source.contains("_dabi_euler_to_quat"),
        "constant rotations emit no Euler helper"
    );
    assert!(
        !source.contains("_dabi_rot"),
        "constant rotations emit no Euler temporary"
    );
}

#[test]
fn golden_set_rotation_euler_helper_emitted_once() {
    let source = generate_ok(vec![
        VNode::EventOnStart,
        VNode::SetRotation {
            value: (
                ScalarExpr::Const(0.0),
                ScalarExpr::Const(90.0),
                ScalarExpr::Const(0.0),
            )
                .into(),
        },
        VNode::SetRotation {
            value: (
                ScalarExpr::Const(90.0),
                ScalarExpr::Const(0.0),
                ScalarExpr::Const(0.0),
            )
                .into(),
        },
    ]);
    let expected = r"local function _dabi_euler_to_quat(x_deg, y_deg, z_deg)
    local hx = math.rad(x_deg) * 0.5
    local hy = math.rad(y_deg) * 0.5
    local hz = math.rad(z_deg) * 0.5
    local sx = math.sin(hx)
    local cx = math.cos(hx)
    local sy = math.sin(hy)
    local cy = math.cos(hy)
    local sz = math.sin(hz)
    local cz = math.cos(hz)
    return {
        x = sx * cy * cz - cx * sy * sz,
        y = cx * sy * cz + sx * cy * sz,
        z = cx * cy * sz - sx * sy * cz,
        w = cx * cy * cz + sx * sy * sz,
    }
end
function on_start(entity)
    local _dabi_rot_0 = _dabi_euler_to_quat(0, 90, 0)
    entity.rotation.x = _dabi_rot_0.x
    entity.rotation.y = _dabi_rot_0.y
    entity.rotation.z = _dabi_rot_0.z
    entity.rotation.w = _dabi_rot_0.w
    local _dabi_rot_1 = _dabi_euler_to_quat(90, 0, 0)
    entity.rotation.x = _dabi_rot_1.x
    entity.rotation.y = _dabi_rot_1.y
    entity.rotation.z = _dabi_rot_1.z
    entity.rotation.w = _dabi_rot_1.w
end
";
    assert_eq!(source, expected);
    assert_eq!(
        source.matches("local function _dabi_euler_to_quat").count(),
        1,
        "helper is emitted exactly once even for two Euler nodes"
    );
}

#[test]
fn golden_scale_by_dt() {
    let source = generate_ok(vec![
        VNode::EventOnUpdate,
        VNode::AddToPosition {
            delta: Vec3Expr::Scale {
                value: Box::new(Vec3Expr::Const([1.0, 0.0, 0.0])),
                scalar: Box::new(ScalarExpr::Dt),
            },
        },
    ]);
    let expected = r"local _dabi_elapsed = 0
function on_update(entity, dt)
    _dabi_elapsed = _dabi_elapsed + dt
    entity.position.x = entity.position.x + (1 * dt)
    entity.position.y = entity.position.y + (0 * dt)
    entity.position.z = entity.position.z + (0 * dt)
end
";
    assert_eq!(source, expected);
}

#[test]
fn execution_repeat_while_counts_to_condition() {
    let source = generate_ok(vec![
        VNode::EventOnStart,
        VNode::RepeatWhile {
            // `1 > position.x`: iterate while x < 1.
            condition: CondExpr::Greater {
                left: ScalarExpr::Const(1.0),
                right: ScalarExpr::PositionComponent(Axis::X),
            },
            body: vec![
                VNode::AddToPosition {
                    delta: Vec3Expr::Const([0.25, 0.0, 0.0]),
                },
                VNode::Log {
                    message: "step".to_string(),
                },
            ],
            max_iterations: 10,
        },
    ]);
    let mut host = dabi_script::ScriptHost::new().expect("host");
    run_ok(&mut host, "visual-repeatwhile", &source);

    // The condition is re-evaluated against the live position:
    // x goes 0 -> 0.25 -> 0.5 -> 0.75 -> 1.0, so the body runs
    // exactly 4 times (well under the cap of 10) and stops when
    // `1 > x` first fails at x == 1.
    let logs = wrap_call(
        &mut host,
        "wrap-repeatwhile",
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        "on_start(__dabi_entity)",
        LOG_POSITION,
    );
    assert_eq!(logs, ["step", "step", "step", "step", "1,0,0"]);
    let position: [f32; 3] = parse_numbers(&logs[4])
        .try_into()
        .unwrap_or_else(|v: Vec<f32>| panic!("expected 3 position numbers, got {v:?}"));
    assert_eq!(position, [1.0, 0.0, 0.0]);
}

#[test]
fn execution_repeat_while_cap_terminates_infinite_condition() {
    let source = generate_ok(vec![
        VNode::EventOnStart,
        VNode::RepeatWhile {
            // Always true: only the generated cap can stop this.
            condition: CondExpr::Greater {
                left: ScalarExpr::Const(1.0),
                right: ScalarExpr::Const(0.0),
            },
            body: vec![
                VNode::AddToPosition {
                    delta: Vec3Expr::Const([1.0, 0.0, 0.0]),
                },
                VNode::Log {
                    message: "tick".to_string(),
                },
            ],
            max_iterations: 3,
        },
    ]);
    let mut host = dabi_script::ScriptHost::new().expect("host");
    run_ok(&mut host, "visual-repeatwhile-cap", &source);

    // Exactly max_iterations (3) executions: 3 logs, x == 3, and
    // the call returns (a missing cap would hang/error the host).
    let logs = wrap_call(
        &mut host,
        "wrap-repeatwhile-cap",
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        "on_start(__dabi_entity)",
        LOG_POSITION,
    );
    assert_eq!(logs, ["tick", "tick", "tick", "3,0,0"]);
}

#[test]
fn execution_nested_repeat_while_counter_resets_per_outer_entry() {
    let source = generate_ok(vec![
        VNode::EventOnStart,
        VNode::RepeatWhile {
            // `2 > position.x`: two outer iterations.
            condition: CondExpr::Greater {
                left: ScalarExpr::Const(2.0),
                right: ScalarExpr::PositionComponent(Axis::X),
            },
            body: vec![
                VNode::RepeatWhile {
                    // Always true, capped at 2: the inner counter
                    // must reset on the second outer entry or the
                    // inner body would run 0 times there.
                    condition: CondExpr::Greater {
                        left: ScalarExpr::Const(1.0),
                        right: ScalarExpr::Const(0.0),
                    },
                    body: vec![
                        VNode::AddToPosition {
                            delta: Vec3Expr::Const([0.0, 1.0, 0.0]),
                        },
                        VNode::Log {
                            message: "i".to_string(),
                        },
                    ],
                    max_iterations: 2,
                },
                VNode::AddToPosition {
                    delta: Vec3Expr::Const([1.0, 0.0, 0.0]),
                },
                VNode::Log {
                    message: "o".to_string(),
                },
            ],
            max_iterations: 10,
        },
    ]);
    let mut host = dabi_script::ScriptHost::new().expect("host");
    run_ok(&mut host, "visual-repeatwhile-nested", &source);

    let logs = wrap_call(
        &mut host,
        "wrap-repeatwhile-nested",
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        "on_start(__dabi_entity)",
        LOG_POSITION,
    );
    assert_eq!(logs, ["i", "i", "o", "i", "i", "o", "2,4,0"]);
}

#[test]
fn execution_set_rotation_euler_yaw90() {
    let source = generate_ok(vec![
        VNode::EventOnStart,
        VNode::SetRotation {
            value: (
                ScalarExpr::Const(0.0),
                ScalarExpr::Const(90.0),
                ScalarExpr::Const(0.0),
            )
                .into(),
        },
    ]);
    let mut host = dabi_script::ScriptHost::new().expect("host");
    run_ok(&mut host, "visual-setrotation-euler", &source);

    let logs = wrap_call(
        &mut host,
        "wrap-setrotation-euler",
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        "on_start(__dabi_entity)",
        LOG_ROTATION,
    );
    assert_eq!(logs.len(), 1, "only the rotation read-back logs");
    let rotation = parse_numbers(&logs[0]);
    assert_eq!(rotation.len(), 4, "expected xyzw, got {rotation:?}");
    // Half-angle 45 degrees about y: (0, sin45, 0, cos45).
    let sin45 = std::f64::consts::FRAC_PI_4.sin();
    let cos45 = std::f64::consts::FRAC_PI_4.cos();
    let expected = [0.0, sin45, 0.0, cos45];
    for (component, want) in rotation.iter().zip(expected.iter()) {
        assert!(
            (f64::from(*component) - want).abs() < 1e-6,
            "rotation {rotation:?}: {component} differs from {want} by more than 1e-6"
        );
    }
    let length = rotation
        .iter()
        .map(|value| f64::from(*value) * f64::from(*value))
        .sum::<f64>()
        .sqrt();
    assert!((length - 1.0).abs() < 1e-6, "unit length, got {length}");
}

#[test]
fn execution_set_rotation_const_normalizes_through_host() {
    let source = generate_ok(vec![
        VNode::EventOnStart,
        VNode::SetRotation {
            value: [0.0, 0.0, 0.0, 2.0].into(),
        },
    ]);
    let mut host = dabi_script::ScriptHost::new().expect("host");
    run_ok(&mut host, "visual-setrotation-const", &source);

    let logs = wrap_call(
        &mut host,
        "wrap-setrotation-const",
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        "on_start(__dabi_entity)",
        LOG_ROTATION,
    );
    assert_eq!(logs, ["0,0,0,1"]);
}

#[test]
fn execution_dt_scaled_add_to_position() {
    let source = generate_ok(vec![
        VNode::EventOnUpdate,
        VNode::AddToPosition {
            delta: Vec3Expr::Scale {
                value: Box::new(Vec3Expr::Const([1.0, 0.0, 0.0])),
                scalar: Box::new(ScalarExpr::Dt),
            },
        },
    ]);
    let mut host = dabi_script::ScriptHost::new().expect("host");
    run_ok(&mut host, "visual-dt-scale", &source);

    // dt = 0.1 per tick, delta (1, 0, 0) * dt: x advances by 0.1
    // per tick, 0.3 after three ticks (tolerance covers the
    // f32 read-back round-trip; Luau accumulates in f64).
    let mut position = [0.0_f32, 0.0, 0.0];
    for index in 0..3 {
        let name = format!("wrap-dt-scale-{index}");
        let logs = wrap_call(
            &mut host,
            &name,
            position,
            [1.0, 1.0, 1.0],
            "on_update(__dabi_entity, 0.1)",
            LOG_POSITION,
        );
        assert_eq!(logs.len(), 1, "tick {}", index + 1);
        position = parse_numbers(&logs[0])
            .try_into()
            .unwrap_or_else(|v: Vec<f32>| panic!("expected 3 position numbers, got {v:?}"));
        assert_eq!(position[1], 0.0, "y untouched after tick {}", index + 1);
        assert_eq!(position[2], 0.0, "z untouched after tick {}", index + 1);
    }
    assert!(
        (f64::from(position[0]) - 0.3).abs() < 1e-6,
        "x should be 0.3 after 3 ticks of dt=0.1, got {}",
        position[0]
    );
}

#[test]
fn validation_repeat_while_zero_max_rejected() {
    let text = generate_err_text(vec![
        VNode::EventOnStart,
        VNode::RepeatWhile {
            condition: CondExpr::Greater {
                left: ScalarExpr::Const(1.0),
                right: ScalarExpr::Const(0.0),
            },
            body: vec![VNode::Log {
                message: "x".to_string(),
            }],
            max_iterations: 0,
        },
    ]);
    assert!(text.contains("max_iterations"), "error text: {text}");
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
            else_: vec![VNode::RepeatWhile {
                condition: CondExpr::Greater {
                    left: ScalarExpr::Const(1.0),
                    right: ScalarExpr::Const(0.0),
                },
                body: vec![],
                max_iterations: 0,
            }],
        },
    ]);
    assert!(text.contains("max_iterations"), "error text: {text}");
}

#[test]
fn validation_event_inside_repeat_while_rejected() {
    let text = generate_err_text(vec![
        VNode::EventOnStart,
        VNode::RepeatWhile {
            condition: CondExpr::Greater {
                left: ScalarExpr::Const(1.0),
                right: ScalarExpr::Const(0.0),
            },
            body: vec![VNode::EventOnUpdate],
            max_iterations: 2,
        },
    ]);
    assert!(text.contains("top level"), "error text: {text}");

    // Nested inside a repeat body within a repeat-while likewise.
    let text = generate_err_text(vec![
        VNode::EventOnUpdate,
        VNode::RepeatWhile {
            condition: CondExpr::Greater {
                left: ScalarExpr::Const(1.0),
                right: ScalarExpr::Const(0.0),
            },
            body: vec![VNode::Repeat {
                times: 1,
                body: vec![VNode::EventOnStart],
            }],
            max_iterations: 2,
        },
    ]);
    assert!(text.contains("top level"), "error text: {text}");
}

#[test]
fn validation_repeat_while_nesting_depth_cap() {
    // Repeat-while chains: exactly at the cap generates, one
    // deeper is rejected (repeat-while counts as a level).
    let ok = VisualGraph::new(vec![
        VNode::EventOnStart,
        nested_repeat_while(MAX_VISUAL_NESTING_DEPTH),
    ]);
    assert!(
        ok.generate()
            .expect("at-cap repeat-while graph generates")
            .contains("\"leaf\"")
    );
    let text = generate_err_text(vec![
        VNode::EventOnStart,
        nested_repeat_while(MAX_VISUAL_NESTING_DEPTH + 1),
    ]);
    assert!(text.contains("nesting"), "error text: {text}");

    // Repeat-while levels add together with conditional levels.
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
            wrap_in_conditional(nested_repeat_while(MAX_VISUAL_NESTING_DEPTH - 1)),
        ])
        .validate()
        .is_ok()
    );
    let text = generate_err_text(vec![
        VNode::EventOnStart,
        wrap_in_conditional(nested_repeat_while(MAX_VISUAL_NESTING_DEPTH)),
    ]);
    assert!(text.contains("nesting"), "error text: {text}");
}

#[test]
fn validation_repeat_while_and_scale_time_reads_follow_event_context() {
    // Time reads in the repeat-while *condition* follow the
    // enclosing event, exactly as in a repeat body.
    for expr in [ScalarExpr::Elapsed, ScalarExpr::Dt] {
        let text = generate_err_text(vec![
            VNode::EventOnStart,
            VNode::RepeatWhile {
                condition: CondExpr::Greater {
                    left: expr.clone(),
                    right: ScalarExpr::Const(0.0),
                },
                body: vec![VNode::Log {
                    message: "x".to_string(),
                }],
                max_iterations: 2,
            },
        ]);
        assert!(text.contains("on_update"), "error text: {text}");

        assert!(
            VisualGraph::new(vec![
                VNode::EventOnUpdate,
                VNode::RepeatWhile {
                    condition: CondExpr::Greater {
                        left: expr,
                        right: ScalarExpr::Const(0.0),
                    },
                    body: vec![VNode::Log {
                        message: "x".to_string(),
                    }],
                    max_iterations: 2,
                },
            ])
            .validate()
            .is_ok()
        );
    }

    // `Dt` inside a `Vec3Expr::Scale` scalar is walked: rejected
    // in `on_start` (both at statement level and inside a
    // repeat-while body), accepted in `on_update`.
    let dt_scaled = || VNode::AddToPosition {
        delta: Vec3Expr::Scale {
            value: Box::new(Vec3Expr::Const([1.0, 0.0, 0.0])),
            scalar: Box::new(ScalarExpr::Dt),
        },
    };
    let text = generate_err_text(vec![VNode::EventOnStart, dt_scaled()]);
    assert!(text.contains("on_update"), "error text: {text}");

    let text = generate_err_text(vec![
        VNode::EventOnStart,
        VNode::RepeatWhile {
            condition: CondExpr::Greater {
                left: ScalarExpr::Const(1.0),
                right: ScalarExpr::Const(0.0),
            },
            body: vec![dt_scaled()],
            max_iterations: 2,
        },
    ]);
    assert!(text.contains("on_update"), "error text: {text}");

    assert!(
        VisualGraph::new(vec![
            VNode::EventOnUpdate,
            VNode::RepeatWhile {
                condition: CondExpr::Greater {
                    left: ScalarExpr::Dt,
                    right: ScalarExpr::Const(0.0),
                },
                body: vec![dt_scaled()],
                max_iterations: 2,
            },
        ])
        .validate()
        .is_ok()
    );
}

#[test]
fn validation_quaternion_const_rejected_when_zero_or_nonfinite() {
    let text = generate_err_text(vec![
        VNode::EventOnStart,
        VNode::SetRotation {
            value: [0.0, 0.0, 0.0, 0.0].into(),
        },
    ]);
    assert!(text.contains("quaternion"), "error text: {text}");
    assert!(text.contains("zero"), "error text: {text}");

    for components in [
        [f32::NAN, 0.0, 0.0, 1.0],
        [0.0, f32::NEG_INFINITY, 0.0, 1.0],
    ] {
        let text = generate_err_text(vec![
            VNode::EventOnStart,
            VNode::SetRotation {
                value: components.into(),
            },
        ]);
        assert!(text.contains("finite"), "error text: {text}");
    }
}

#[test]
fn validation_euler_angles_validated_as_scalars() {
    // A non-finite Euler constant fails through the shared scalar
    // validation (same "finite" rejection as `ScalarExpr::Const`).
    let text = generate_err_text(vec![
        VNode::EventOnStart,
        VNode::SetRotation {
            value: (
                ScalarExpr::Const(f32::NAN),
                ScalarExpr::Const(0.0),
                ScalarExpr::Const(0.0),
            )
                .into(),
        },
    ]);
    assert!(text.contains("finite"), "error text: {text}");

    // Euler angles follow the enclosing event context for time
    // reads: `Dt` in `on_start` is rejected, `Elapsed` in
    // `on_update` is accepted.
    let text = generate_err_text(vec![
        VNode::EventOnStart,
        VNode::SetRotation {
            value: (
                ScalarExpr::Const(0.0),
                ScalarExpr::Dt,
                ScalarExpr::Const(0.0),
            )
                .into(),
        },
    ]);
    assert!(text.contains("on_update"), "error text: {text}");

    assert!(
        VisualGraph::new(vec![
            VNode::EventOnUpdate,
            VNode::SetRotation {
                value: (
                    ScalarExpr::Const(0.0),
                    ScalarExpr::Const(0.0),
                    ScalarExpr::Elapsed,
                )
                    .into(),
            },
        ])
        .validate()
        .is_ok()
    );
}

// ---------------------------------------------------------------------------
// AddRotation slice (appended additive tests; the 42 tests above are
// unchanged). Semantics under test: `q_new = q_delta ⊗ q_current`
// (world/parent-frame premultiply, Hamilton product in xyzw matching
// the glam/`dabi_math` `Quat * Quat` convention), renormalised by
// the emitted `_dabi_quat_mul` helper.
// ---------------------------------------------------------------------------

/// Like `wrap_call`, but seeds `entity.rotation` from the Rust-held
/// xyzw value so relative-rotation ticks can accumulate through
/// live entity state exactly like the editor session TRS loop.
fn wrap_call_with_rotation(
    host: &mut dabi_script::ScriptHost,
    name: &str,
    rotation: [f32; 4],
    call: &str,
    read_back: &str,
) -> Vec<String> {
    let source = format!(
        "__dabi_entity = {{ position = {{ x = 0, y = 0, z = 0 }}, \
         rotation = {{ x = {}, y = {}, z = {}, w = {} }}, \
         scale = {{ x = 1, y = 1, z = 1 }} }}\n{call}\n{read_back}\n",
        rotation[0], rotation[1], rotation[2], rotation[3],
    );
    run_ok(host, name, &source);
    host.take_logs()
}

fn parse_rotation(line: &str) -> [f32; 4] {
    parse_numbers(line)
        .try_into()
        .unwrap_or_else(|v: Vec<f32>| panic!("expected 4 rotation numbers, got {v:?}"))
}

fn assert_rotation_close(rotation: [f32; 4], expected: [f64; 4], tol: f64, context: &str) {
    for (component, want) in rotation.iter().zip(expected.iter()) {
        assert!(
            (f64::from(*component) - want).abs() < tol,
            "{context}: rotation {rotation:?}: {component} differs from {want} by more than {tol}"
        );
    }
}

#[test]
fn golden_add_rotation_const_identity_delta() {
    let source = generate_ok(vec![
        VNode::EventOnStart,
        VNode::AddRotation {
            delta: [0.0, 0.0, 0.0, 1.0].into(),
        },
    ]);
    let expected = r"local function _dabi_quat_mul(ax, ay, az, aw, bx, by, bz, bw)
    local x = aw * bx + ax * bw + ay * bz - az * by
    local y = aw * by - ax * bz + ay * bw + az * bx
    local z = aw * bz + ax * by - ay * bx + az * bw
    local w = aw * bw - ax * bx - ay * by - az * bz
    local len = math.sqrt(x * x + y * y + z * z + w * w)
    if len == 0 then
        return { x = bx, y = by, z = bz, w = bw }
    end
    local inv = 1 / len
    return {
        x = x * inv,
        y = y * inv,
        z = z * inv,
        w = w * inv,
    }
end
function on_start(entity)
    local _dabi_rotadd_0 = _dabi_quat_mul(0, 0, 0, 1, entity.rotation.x, entity.rotation.y, entity.rotation.z, entity.rotation.w)
    entity.rotation.x = _dabi_rotadd_0.x
    entity.rotation.y = _dabi_rotadd_0.y
    entity.rotation.z = _dabi_rotadd_0.z
    entity.rotation.w = _dabi_rotadd_0.w
end
";
    assert_eq!(source, expected);
    assert_eq!(
        source.matches("local function _dabi_quat_mul").count(),
        1,
        "multiply helper is emitted exactly once"
    );
    assert!(
        !source.contains("_dabi_euler_to_quat"),
        "constant deltas emit no Euler helper"
    );
}

#[test]
fn golden_add_rotation_euler_delta_both_helpers_once() {
    let source = generate_ok(vec![
        VNode::EventOnStart,
        VNode::AddRotation {
            delta: (
                ScalarExpr::Const(0.0),
                ScalarExpr::Const(90.0),
                ScalarExpr::Const(0.0),
            )
                .into(),
        },
        VNode::AddRotation {
            delta: (
                ScalarExpr::Const(90.0),
                ScalarExpr::Const(0.0),
                ScalarExpr::Const(0.0),
            )
                .into(),
        },
    ]);
    let expected = r"local function _dabi_euler_to_quat(x_deg, y_deg, z_deg)
    local hx = math.rad(x_deg) * 0.5
    local hy = math.rad(y_deg) * 0.5
    local hz = math.rad(z_deg) * 0.5
    local sx = math.sin(hx)
    local cx = math.cos(hx)
    local sy = math.sin(hy)
    local cy = math.cos(hy)
    local sz = math.sin(hz)
    local cz = math.cos(hz)
    return {
        x = sx * cy * cz - cx * sy * sz,
        y = cx * sy * cz + sx * cy * sz,
        z = cx * cy * sz - sx * sy * cz,
        w = cx * cy * cz + sx * sy * sz,
    }
end
local function _dabi_quat_mul(ax, ay, az, aw, bx, by, bz, bw)
    local x = aw * bx + ax * bw + ay * bz - az * by
    local y = aw * by - ax * bz + ay * bw + az * bx
    local z = aw * bz + ax * by - ay * bx + az * bw
    local w = aw * bw - ax * bx - ay * by - az * bz
    local len = math.sqrt(x * x + y * y + z * z + w * w)
    if len == 0 then
        return { x = bx, y = by, z = bz, w = bw }
    end
    local inv = 1 / len
    return {
        x = x * inv,
        y = y * inv,
        z = z * inv,
        w = w * inv,
    }
end
function on_start(entity)
    local _dabi_rot_0 = _dabi_euler_to_quat(0, 90, 0)
    local _dabi_rotadd_0 = _dabi_quat_mul(_dabi_rot_0.x, _dabi_rot_0.y, _dabi_rot_0.z, _dabi_rot_0.w, entity.rotation.x, entity.rotation.y, entity.rotation.z, entity.rotation.w)
    entity.rotation.x = _dabi_rotadd_0.x
    entity.rotation.y = _dabi_rotadd_0.y
    entity.rotation.z = _dabi_rotadd_0.z
    entity.rotation.w = _dabi_rotadd_0.w
    local _dabi_rot_1 = _dabi_euler_to_quat(90, 0, 0)
    local _dabi_rotadd_1 = _dabi_quat_mul(_dabi_rot_1.x, _dabi_rot_1.y, _dabi_rot_1.z, _dabi_rot_1.w, entity.rotation.x, entity.rotation.y, entity.rotation.z, entity.rotation.w)
    entity.rotation.x = _dabi_rotadd_1.x
    entity.rotation.y = _dabi_rotadd_1.y
    entity.rotation.z = _dabi_rotadd_1.z
    entity.rotation.w = _dabi_rotadd_1.w
end
";
    assert_eq!(source, expected);
    assert_eq!(
        source.matches("local function _dabi_euler_to_quat").count(),
        1,
        "Euler helper is emitted exactly once"
    );
    assert_eq!(
        source.matches("local function _dabi_quat_mul").count(),
        1,
        "multiply helper is emitted exactly once"
    );
}

#[test]
fn determinism_add_rotation_generate_twice_identical() {
    // Nested bodies included: the pre-scan must still find the
    // Euler delta (and the AddRotation) in the conditional branch.
    let graph = VisualGraph::new(vec![
        VNode::EventOnUpdate,
        VNode::Conditional {
            condition: CondExpr::Greater {
                left: ScalarExpr::Elapsed,
                right: ScalarExpr::Const(0.15),
            },
            then: vec![VNode::AddRotation {
                delta: (
                    ScalarExpr::Const(0.0),
                    ScalarExpr::Const(90.0),
                    ScalarExpr::Const(0.0),
                )
                    .into(),
            }],
            else_: vec![VNode::AddRotation {
                delta: [0.0, 0.0, 0.0, 2.0].into(),
            }],
        },
    ]);
    let first = graph.generate().expect("first generate");
    let second = graph.generate().expect("second generate");
    assert_eq!(first, second);
    assert_eq!(generate_visual(&graph).expect("free fn generate"), first);
    assert_eq!(
        first.matches("local function _dabi_euler_to_quat").count(),
        1,
        "nested Euler delta still emits the Euler helper exactly once"
    );
    assert_eq!(
        first.matches("local function _dabi_quat_mul").count(),
        1,
        "nested AddRotation still emits the multiply helper exactly once"
    );
    assert!(graph.validate().is_ok());
}

#[test]
fn execution_add_rotation_yaw90_then_yaw180_accumulates() {
    let source = generate_ok(vec![
        VNode::EventOnUpdate,
        VNode::AddRotation {
            delta: (
                ScalarExpr::Const(0.0),
                ScalarExpr::Const(90.0),
                ScalarExpr::Const(0.0),
            )
                .into(),
        },
    ]);
    let mut host = dabi_script::ScriptHost::new().expect("host");
    run_ok(&mut host, "visual-addrotation-yaw", &source);

    // Deltas accumulate through the live entity state fed back into
    // each fresh wrapper table (identity at the start): tick 1
    // applies yaw 90 to identity -> (0, sin45, 0, cos45); tick 2
    // premultiplies yaw 90 again -> yaw 180 -> (0, 1, 0, 0).
    let mut rotation = [0.0_f32, 0.0, 0.0, 1.0];
    let sin45 = std::f64::consts::FRAC_PI_4.sin();
    let cos45 = std::f64::consts::FRAC_PI_4.cos();
    let expected_steps: [[f64; 4]; 2] = [[0.0, sin45, 0.0, cos45], [0.0, 1.0, 0.0, 0.0]];
    for (index, expected) in expected_steps.iter().enumerate() {
        let name = format!("wrap-addrotation-yaw-{index}");
        let logs = wrap_call_with_rotation(
            &mut host,
            &name,
            rotation,
            "on_update(__dabi_entity, 0.1)",
            LOG_ROTATION,
        );
        assert_eq!(logs.len(), 1, "only the rotation read-back logs");
        rotation = parse_rotation(&logs[0]);
        assert_rotation_close(rotation, *expected, 1e-6, "after yaw tick");
    }
    assert_rotation_close(rotation, [0.0, 1.0, 0.0, 0.0], 1e-6, "yaw 180");
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn execution_add_rotation_mixed_axis_world_premultiply_order() {
    // `dabi_math` is a non-wasm dependency of this crate, so this
    // oracle test is gated to the host profile (the generated code
    // itself is pure Luau, exercised on every other test here).
    use dabi_math::{Quat, Vec3};

    let source = generate_ok(vec![
        VNode::EventOnUpdate,
        VNode::Conditional {
            // Tick 1 (elapsed 0.1) takes the else/yaw branch; tick 2
            // (elapsed 0.2) takes the then/pitch branch.
            condition: CondExpr::Greater {
                left: ScalarExpr::Elapsed,
                right: ScalarExpr::Const(0.15),
            },
            then: vec![VNode::AddRotation {
                delta: (
                    ScalarExpr::Const(90.0),
                    ScalarExpr::Const(0.0),
                    ScalarExpr::Const(0.0),
                )
                    .into(),
            }],
            else_: vec![VNode::AddRotation {
                delta: (
                    ScalarExpr::Const(0.0),
                    ScalarExpr::Const(90.0),
                    ScalarExpr::Const(0.0),
                )
                    .into(),
            }],
        },
    ]);
    let mut host = dabi_script::ScriptHost::new().expect("host");
    run_ok(&mut host, "visual-addrotation-mixed", &source);

    let mut rotation = [0.0_f32, 0.0, 0.0, 1.0];
    // Tick 1: yaw 90 onto identity.
    let logs = wrap_call_with_rotation(
        &mut host,
        "wrap-addrotation-mixed-0",
        rotation,
        "on_update(__dabi_entity, 0.1)",
        LOG_ROTATION,
    );
    rotation = parse_rotation(&logs[0]);
    let sin45 = std::f64::consts::FRAC_PI_4.sin();
    assert_rotation_close(rotation, [0.0, sin45, 0.0, sin45], 1e-6, "after yaw tick");

    // Tick 2: pitch 90 premultiplied (world frame) onto the yaw:
    // q_new = qx90 ⊗ qy90 in glam/`dabi_math` `Quat` order. The
    // postmultiply order qy90 ⊗ qx90 would give z = -0.5 instead
    // of +0.5, so this pins the premultiply convention against
    // the glam oracle. (cos45 == sin45, used above as well.)
    let logs = wrap_call_with_rotation(
        &mut host,
        "wrap-addrotation-mixed-1",
        rotation,
        "on_update(__dabi_entity, 0.1)",
        LOG_ROTATION,
    );
    rotation = parse_rotation(&logs[0]);
    let pitch_quat = Quat::from_axis_angle(Vec3::X, std::f32::consts::FRAC_PI_2);
    let yaw_quat = Quat::from_axis_angle(Vec3::Y, std::f32::consts::FRAC_PI_2);
    let expected = pitch_quat * yaw_quat;
    let expected_components = [
        f64::from(expected.x),
        f64::from(expected.y),
        f64::from(expected.z),
        f64::from(expected.w),
    ];
    // Oracle sanity pin: qx90 ⊗ qy90 == (0.5, 0.5, 0.5, 0.5).
    assert_rotation_close(
        [expected.x, expected.y, expected.z, expected.w],
        [0.5, 0.5, 0.5, 0.5],
        1e-6,
        "glam premultiply oracle",
    );
    assert_rotation_close(rotation, expected_components, 1e-5, "qx90 premultiplied");
    assert!(
        (f64::from(rotation[2]) - (-0.5)).abs() > 0.9,
        "postmultiply order would give z = -0.5, got {rotation:?}"
    );
}

#[test]
fn execution_add_rotation_const_delta_normalized_leaves_rotation_unchanged() {
    let source = generate_ok(vec![
        VNode::EventOnUpdate,
        VNode::AddRotation {
            // Normalised to the identity at codegen, so applying it
            // must leave any current rotation unchanged.
            delta: [0.0, 0.0, 0.0, 2.0].into(),
        },
    ]);
    let mut host = dabi_script::ScriptHost::new().expect("host");
    run_ok(&mut host, "visual-addrotation-normalized", &source);

    let start = [0.5_f32, 0.5, 0.5, 0.5];
    let logs = wrap_call_with_rotation(
        &mut host,
        "wrap-addrotation-normalized",
        start,
        "on_update(__dabi_entity, 0.1)",
        LOG_ROTATION,
    );
    assert_eq!(logs.len(), 1, "only the rotation read-back logs");
    let rotation = parse_rotation(&logs[0]);
    assert_rotation_close(rotation, [0.5, 0.5, 0.5, 0.5], 1e-6, "identity delta");
}

#[test]
fn validation_add_rotation_rules() {
    // Zero-length constant delta: same rejection as SetRotation.
    let text = generate_err_text(vec![
        VNode::EventOnStart,
        VNode::AddRotation {
            delta: [0.0, 0.0, 0.0, 0.0].into(),
        },
    ]);
    assert!(text.contains("quaternion"), "error text: {text}");
    assert!(text.contains("zero"), "error text: {text}");

    // Non-finite constant delta.
    let text = generate_err_text(vec![
        VNode::EventOnUpdate,
        VNode::AddRotation {
            delta: [f32::NAN, 0.0, 0.0, 1.0].into(),
        },
    ]);
    assert!(text.contains("finite"), "error text: {text}");

    // Non-finite Euler scalar in the delta (shared scalar walk).
    let text = generate_err_text(vec![
        VNode::EventOnUpdate,
        VNode::AddRotation {
            delta: (
                ScalarExpr::Const(f32::NAN),
                ScalarExpr::Const(0.0),
                ScalarExpr::Const(0.0),
            )
                .into(),
        },
    ]);
    assert!(text.contains("finite"), "error text: {text}");

    // `Dt` inside an Euler delta in on_start: rejected through the
    // scalar walk, at statement level and nested in a conditional.
    let text = generate_err_text(vec![
        VNode::EventOnStart,
        VNode::AddRotation {
            delta: (
                ScalarExpr::Const(0.0),
                ScalarExpr::Dt,
                ScalarExpr::Const(0.0),
            )
                .into(),
        },
    ]);
    assert!(text.contains("on_update"), "error text: {text}");

    let text = generate_err_text(vec![
        VNode::EventOnStart,
        VNode::Conditional {
            condition: CondExpr::Greater {
                left: ScalarExpr::Const(1.0),
                right: ScalarExpr::Const(0.0),
            },
            then: vec![VNode::AddRotation {
                delta: (
                    ScalarExpr::Const(0.0),
                    ScalarExpr::Const(0.0),
                    ScalarExpr::Elapsed,
                )
                    .into(),
            }],
            else_: vec![],
        },
    ]);
    assert!(text.contains("on_update"), "error text: {text}");
}

#[test]
fn validation_add_rotation_nested_accepted_in_on_update() {
    // Nested in a conditional in on_update: accepted (and the
    // generated chunk carries both helpers exactly once).
    let nested_conditional = VisualGraph::new(vec![
        VNode::EventOnUpdate,
        VNode::Conditional {
            condition: CondExpr::Greater {
                left: ScalarExpr::Const(1.0),
                right: ScalarExpr::Const(0.0),
            },
            then: vec![VNode::AddRotation {
                delta: (
                    ScalarExpr::Const(0.0),
                    ScalarExpr::Const(90.0),
                    ScalarExpr::Const(0.0),
                )
                    .into(),
            }],
            else_: vec![VNode::AddRotation {
                delta: [0.0, 0.0, 0.0, 1.0].into(),
            }],
        },
    ]);
    assert!(nested_conditional.validate().is_ok());
    let generated = nested_conditional
        .generate()
        .expect("nested graph generates");
    assert_eq!(
        generated
            .matches("local function _dabi_euler_to_quat")
            .count(),
        1
    );
    assert_eq!(
        generated.matches("local function _dabi_quat_mul").count(),
        1
    );

    // Nested in a repeat-while in on_update: accepted, including a
    // time read in the Euler delta.
    let nested_repeat_while = VisualGraph::new(vec![
        VNode::EventOnUpdate,
        VNode::RepeatWhile {
            condition: CondExpr::Greater {
                left: ScalarExpr::Const(1.0),
                right: ScalarExpr::PositionComponent(Axis::X),
            },
            body: vec![VNode::AddRotation {
                delta: (
                    ScalarExpr::Const(0.0),
                    ScalarExpr::Elapsed,
                    ScalarExpr::Const(0.0),
                )
                    .into(),
            }],
            max_iterations: 2,
        },
    ]);
    assert!(nested_repeat_while.validate().is_ok());
    assert!(
        nested_repeat_while
            .generate()
            .expect("repeat-while graph generates")
            .contains("_dabi_quat_mul")
    );

    // A constant-delta AddRotation is legal in on_start too (the
    // node itself is not update-only; only time reads are).
    assert!(
        VisualGraph::new(vec![
            VNode::EventOnStart,
            VNode::AddRotation {
                delta: [0.0, 0.0, 0.0, 1.0].into(),
            },
        ])
        .validate()
        .is_ok()
    );
}
