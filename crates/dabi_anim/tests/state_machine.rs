//! Animation state machine ([`AnimStateMachine`]): construction
//! validation mirrors `BlendTree1D::new`'s `Option` style, tick
//! semantics (one transition per tick, declaration-order priority,
//! scaled clip time, per-tick events) are pinned exactly, and the
//! integration test drives [`posed_local_matrices`] +
//! [`world_transforms`] from tick output the way a caller would.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use dabi_anim::{
    AnimState, AnimStateMachine, AnimTick, AnimTransition, FadeInfo, TransitionCond, clip_duration,
    posed_local_matrices, state_machine_locals, world_transforms,
};
use dabi_asset_types::{
    AnimChannel, AnimClip, AnimOutputs, AnimPath, AnimSampler, CanonicalScene, Interpolation,
    NodeData,
};

fn state(name: &str, clip: usize, speed: f32) -> AnimState {
    AnimState {
        name: name.to_owned(),
        clip,
        speed,
    }
}

fn transition(from: usize, to: usize, cond: TransitionCond) -> AnimTransition {
    AnimTransition {
        from,
        to,
        cond,
        fade_seconds: 0.0,
    }
}

fn params(entries: &[(&str, f32)]) -> BTreeMap<String, f32> {
    entries
        .iter()
        .map(|(name, value)| ((*name).to_owned(), *value))
        .collect()
}

/// Two states, both directions on the `go` event: ideal for pinning
/// per-tick event semantics.
fn idle_run_machine() -> AnimStateMachine {
    AnimStateMachine::new(
        vec![state("idle", 0, 1.0), state("run", 1, 1.0)],
        vec![
            transition(0, 1, TransitionCond::Event("go".to_owned())),
            transition(1, 0, TransitionCond::Event("go".to_owned())),
        ],
    )
    .expect("fixture machine is valid")
}

// --- Scene/clip fixture (minimal copy of the blend1d test setup) ---

fn node(name: &str, translation: [f32; 3], children: Vec<usize>) -> NodeData {
    NodeData {
        name: name.to_owned(),
        translation,
        children,
        ..NodeData::default()
    }
}

fn two_node_scene() -> CanonicalScene {
    CanonicalScene {
        nodes: vec![
            node("root", [100.0, 0.0, 0.0], vec![1]),
            node("leaf", [0.0, 5.0, 0.0], Vec::new()),
        ],
        ..CanonicalScene::default()
    }
}

fn translation_sampler(times: Vec<f32>, outputs: Vec<[f32; 3]>) -> AnimSampler {
    AnimSampler {
        times,
        interpolation: Interpolation::Linear,
        outputs: AnimOutputs::Translation(outputs),
    }
}

fn translation_clip(name: &str, sampler: AnimSampler) -> AnimClip {
    AnimClip {
        name: name.to_owned(),
        samplers: vec![sampler],
        channels: vec![AnimChannel {
            target_node: 0,
            path: AnimPath::Translation,
            sampler: 0,
        }],
    }
}

/// Clip 0: node 0 translates (0,0,0) -> (2,0,0) over [0, 1]s.
/// Clip 1: node 0 constant at (4,2,-2).
fn fixture_clips() -> Vec<AnimClip> {
    vec![
        translation_clip(
            "walk",
            translation_sampler(vec![0.0, 1.0], vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
        ),
        translation_clip(
            "jump",
            translation_sampler(vec![0.0], vec![[4.0, 2.0, -2.0]]),
        ),
    ]
}

fn world_translation(
    scene: &CanonicalScene,
    clip: &AnimClip,
    time: f32,
    node_idx: usize,
) -> [f32; 3] {
    let locals = posed_local_matrices(scene, clip, time);
    let worlds = world_transforms(scene, &locals);
    let cols = worlds[node_idx].to_cols_array();
    [cols[12], cols[13], cols[14]]
}

#[test]
fn construction_validation_table() {
    let two_states = || vec![state("a", 0, 1.0), state("b", 1, 1.0)];

    // Valid baseline: starts in state 0 at time 0, accessors echo input.
    let machine =
        AnimStateMachine::new(two_states(), vec![transition(0, 1, TransitionCond::Always)])
            .expect("two states + one Always transition is valid");
    assert_eq!(machine.current_state(), 0);
    assert_eq!(machine.state_time(), 0.0);
    assert_eq!(machine.state_name(), "a");
    assert_eq!(machine.states().len(), 2);
    assert_eq!(machine.states()[1].name, "b");
    assert_eq!(machine.transitions().len(), 1);
    assert_eq!(machine.transitions()[0].to, 1);

    // Empty state list.
    assert_eq!(AnimStateMachine::new(Vec::new(), Vec::new()), None);

    // Duplicate names.
    assert_eq!(
        AnimStateMachine::new(vec![state("a", 0, 1.0), state("a", 1, 1.0)], Vec::new()),
        None,
        "duplicate state names"
    );

    // Speed must be finite and > 0 (0, negative, NaN, infinities).
    for speed in [0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(
            AnimStateMachine::new(vec![state("a", 0, speed)], Vec::new()),
            None,
            "speed {speed}"
        );
    }
    assert_eq!(
        AnimStateMachine::new(vec![state("a", 0, 1.0), state("b", 1, 0.0)], Vec::new()),
        None,
        "bad speed on a later state also rejects"
    );

    // Transition endpoints must be in range.
    for bad in [
        transition(2, 1, TransitionCond::Always),
        transition(0, 2, TransitionCond::Always),
        transition(99, 0, TransitionCond::Always),
    ] {
        assert_eq!(
            AnimStateMachine::new(two_states(), vec![bad]),
            None,
            "out-of-range transition endpoint"
        );
    }

    // Self-transitions are rejected (no restart semantics in v1).
    for edge in [(0, 0), (1, 1)] {
        assert_eq!(
            AnimStateMachine::new(
                two_states(),
                vec![transition(edge.0, edge.1, TransitionCond::Always)],
            ),
            None,
            "from == to == {}",
            edge.0
        );
    }

    // Non-finite parameter thresholds and negative/non-finite
    // AfterSeconds durations reject too.
    for cond in [
        TransitionCond::ParamGreater {
            param: "p".to_owned(),
            threshold: f32::NAN,
        },
        TransitionCond::ParamLess {
            param: "p".to_owned(),
            threshold: f32::INFINITY,
        },
        TransitionCond::AfterSeconds(-0.5),
        TransitionCond::AfterSeconds(f32::NAN),
        TransitionCond::AfterSeconds(f32::INFINITY),
    ] {
        assert_eq!(
            AnimStateMachine::new(two_states(), vec![transition(0, 1, cond)]),
            None,
            "invalid condition rejected"
        );
    }

    // NOT construction errors, by design: unknown/dynamic parameter
    // names, and clip indices (validated per tick against the
    // caller's clip list — the machine owns no clips, like
    // `BlendTree1D`).
    assert!(
        AnimStateMachine::new(
            two_states(),
            vec![transition(
                0,
                1,
                TransitionCond::ParamGreater {
                    param: "no_such_param".to_owned(),
                    threshold: 1.0,
                },
            )],
        )
        .is_some(),
        "unknown parameter names are not a construction error"
    );
    assert!(
        AnimStateMachine::new(vec![state("a", 999, 1.0)], Vec::new()).is_some(),
        "clip indices are resolved at tick time, not construction"
    );
    assert!(
        AnimStateMachine::new(two_states(), Vec::new()).is_some(),
        "an empty transition list is valid"
    );
}

#[test]
fn no_transition_advances_by_scaled_time() {
    let mut machine =
        AnimStateMachine::new(vec![state("only", 0, 2.0)], Vec::new()).expect("valid machine");
    let empty: BTreeMap<String, f32> = BTreeMap::new();

    // dt * speed accumulates in clip time: 0.25*2 = 0.5 per tick.
    assert_eq!(
        machine.tick(1, 0.25, &[], &empty),
        Some(AnimTick {
            state: 0,
            clip: 0,
            time: 0.5,
            fade: None,
        })
    );
    assert_eq!(
        machine.tick(1, 0.25, &[], &empty),
        Some(AnimTick {
            state: 0,
            clip: 0,
            time: 1.0,
            fade: None,
        })
    );
    assert_eq!(
        machine.tick(1, 0.5, &[], &empty),
        Some(AnimTick {
            state: 0,
            clip: 0,
            time: 2.0,
            fade: None,
        })
    );
    // dt = 0 advances nothing but is a successful tick.
    assert_eq!(
        machine.tick(1, 0.0, &[], &empty),
        Some(AnimTick {
            state: 0,
            clip: 0,
            time: 2.0,
            fade: None,
        })
    );
    assert_eq!(machine.state_time(), 2.0);
    assert_eq!(machine.current_state(), 0);
    assert_eq!(machine.state_name(), "only");
}

#[test]
fn event_fires_only_when_passed_on_that_tick() {
    let mut machine = idle_run_machine();
    let empty: BTreeMap<String, f32> = BTreeMap::new();

    // No event: stay in idle, time advances.
    assert_eq!(
        machine.tick(2, 0.5, &[], &empty),
        Some(AnimTick {
            state: 0,
            clip: 0,
            time: 0.5,
            fade: None,
        })
    );
    // Event present (with dt = 0): fire to run, time resets then
    // advances by 0.
    assert_eq!(
        machine.tick(2, 0.0, &["go"], &empty),
        Some(AnimTick {
            state: 1,
            clip: 1,
            time: 0.0,
            fade: None,
        })
    );
    // The machine stored no queue: without the event passed again,
    // the run->idle edge on the same event name does not fire.
    assert_eq!(
        machine.tick(2, 0.25, &[], &empty),
        Some(AnimTick {
            state: 1,
            clip: 1,
            time: 0.25,
            fade: None,
        })
    );
    // An unrelated event does not fire it either.
    assert_eq!(
        machine.tick(2, 0.0, &["other"], &empty),
        Some(AnimTick {
            state: 1,
            clip: 1,
            time: 0.25,
            fade: None,
        })
    );
    // Passing it again on a later tick is a new occurrence: fires back.
    assert_eq!(
        machine.tick(2, 0.0, &["go"], &empty),
        Some(AnimTick {
            state: 0,
            clip: 0,
            time: 0.0,
            fade: None,
        })
    );
}

#[test]
fn param_greater_is_strict_and_missing_or_nan_never_fires() {
    let mut machine = AnimStateMachine::new(
        vec![state("a", 0, 1.0), state("b", 1, 1.0)],
        vec![transition(
            0,
            1,
            TransitionCond::ParamGreater {
                param: "speed".to_owned(),
                threshold: 2.0,
            },
        )],
    )
    .expect("valid machine");

    for (label, map) in [
        ("missing parameter", params(&[])),
        ("exactly at threshold (strict >)", params(&[("speed", 2.0)])),
        ("NaN value", params(&[("speed", f32::NAN)])),
        ("below threshold", params(&[("speed", 1.5)])),
    ] {
        assert_eq!(
            machine.tick(2, 0.0, &[], &map),
            Some(AnimTick {
                state: 0,
                clip: 0,
                time: 0.0,
                fade: None,
            }),
            "{label} must not fire"
        );
    }
    assert_eq!(
        machine.tick(2, 0.0, &[], &params(&[("speed", 2.5)])),
        Some(AnimTick {
            state: 1,
            clip: 1,
            time: 0.0,
            fade: None,
        }),
        "strictly greater fires"
    );
}

#[test]
fn param_less_is_strict_and_missing_never_fires() {
    let mut machine = AnimStateMachine::new(
        vec![state("a", 0, 1.0), state("b", 1, 1.0)],
        vec![transition(
            0,
            1,
            TransitionCond::ParamLess {
                param: "health".to_owned(),
                threshold: 0.5,
            },
        )],
    )
    .expect("valid machine");

    for (label, map) in [
        ("missing parameter", params(&[])),
        (
            "exactly at threshold (strict <)",
            params(&[("health", 0.5)]),
        ),
        ("above threshold", params(&[("health", 0.75)])),
    ] {
        assert_eq!(
            machine.tick(2, 0.0, &[], &map),
            Some(AnimTick {
                state: 0,
                clip: 0,
                time: 0.0,
                fade: None,
            }),
            "{label} must not fire"
        );
    }
    assert_eq!(
        machine.tick(2, 0.0, &[], &params(&[("health", 0.25)])),
        Some(AnimTick {
            state: 1,
            clip: 1,
            time: 0.0,
            fade: None,
        }),
        "strictly less fires"
    );
}

#[test]
fn after_seconds_compares_scaled_time_and_fires_at_equality() {
    // Speed 2.0 in state a: AfterSeconds(1.0) compares against
    // scaled clip time, so it is reached after 0.5s of wall-clock
    // advance (two dt=0.25 ticks) and fires on the tick that
    // *starts* at scaled time 1.0 (the `>=` boundary, unlike the
    // strict parameter comparisons).
    let mut machine = AnimStateMachine::new(
        vec![state("a", 0, 2.0), state("b", 1, 1.0)],
        vec![transition(0, 1, TransitionCond::AfterSeconds(1.0))],
    )
    .expect("valid machine");
    let empty: BTreeMap<String, f32> = BTreeMap::new();

    // Tick 1: evaluated at scaled 0.0 (no fire), advances to 0.5.
    assert_eq!(
        machine.tick(2, 0.25, &[], &empty),
        Some(AnimTick {
            state: 0,
            clip: 0,
            time: 0.5,
            fade: None,
        })
    );
    // Tick 2: evaluated at 0.5 (no fire), advances to 1.0.
    assert_eq!(
        machine.tick(2, 0.25, &[], &empty),
        Some(AnimTick {
            state: 0,
            clip: 0,
            time: 1.0,
            fade: None,
        })
    );
    // Tick 3: evaluated at exactly 1.0 -> fires (>=). New state b
    // (speed 1.0) advances by this tick's dt: 0.25.
    assert_eq!(
        machine.tick(2, 0.25, &[], &empty),
        Some(AnimTick {
            state: 1,
            clip: 1,
            time: 0.25,
            fade: None,
        })
    );
}

#[test]
fn first_declared_matching_transition_wins_and_only_one_fires_per_tick() {
    let empty: BTreeMap<String, f32> = BTreeMap::new();
    let pace = params(&[("pace", 2.0)]);

    // a->b (ParamGreater, satisfied) declared before a->c (Always,
    // also satisfied): b wins. b->a (Always) must NOT chain in the
    // same tick even though it is satisfied in the new state.
    let mut machine = AnimStateMachine::new(
        vec![state("a", 0, 1.0), state("b", 1, 1.0), state("c", 2, 1.0)],
        vec![
            transition(
                0,
                1,
                TransitionCond::ParamGreater {
                    param: "pace".to_owned(),
                    threshold: 1.0,
                },
            ),
            transition(0, 2, TransitionCond::Always),
            transition(1, 0, TransitionCond::Always),
        ],
    )
    .expect("valid machine");
    assert_eq!(
        machine.tick(3, 0.0, &[], &pace),
        Some(AnimTick {
            state: 1,
            clip: 1,
            time: 0.0,
            fade: None,
        }),
        "first declared match wins; no same-tick chaining to a"
    );
    // Next tick the b->a Always edge fires on its own.
    assert_eq!(
        machine.tick(3, 0.0, &[], &empty),
        Some(AnimTick {
            state: 0,
            clip: 0,
            time: 0.0,
            fade: None,
        })
    );

    // Reversed declaration order: Always first beats ParamGreater.
    let mut reversed = AnimStateMachine::new(
        vec![state("a", 0, 1.0), state("b", 1, 1.0), state("c", 2, 1.0)],
        vec![
            transition(0, 2, TransitionCond::Always),
            transition(
                0,
                1,
                TransitionCond::ParamGreater {
                    param: "pace".to_owned(),
                    threshold: 1.0,
                },
            ),
        ],
    )
    .expect("valid machine");
    assert_eq!(
        reversed.tick(3, 0.0, &[], &pace),
        Some(AnimTick {
            state: 2,
            clip: 2,
            time: 0.0,
            fade: None,
        }),
        "declaration order is the priority order"
    );
}

#[test]
fn always_is_the_fallback_reached_after_conditioned_edges() {
    let empty: BTreeMap<String, f32> = BTreeMap::new();
    let build = || {
        AnimStateMachine::new(
            vec![state("a", 0, 1.0), state("b", 1, 1.0), state("c", 2, 1.0)],
            vec![
                transition(0, 1, TransitionCond::Event("go".to_owned())),
                transition(0, 2, TransitionCond::Always),
            ],
        )
        .expect("valid machine")
    };

    // Without the event, evaluation passes the Event edge and
    // reaches Always in the same tick.
    let mut machine = build();
    assert_eq!(
        machine.tick(3, 0.0, &[], &empty),
        Some(AnimTick {
            state: 2,
            clip: 2,
            time: 0.0,
            fade: None,
        })
    );

    // With the event, the earlier conditioned edge wins.
    let mut machine = build();
    assert_eq!(
        machine.tick(3, 0.0, &["go"], &empty),
        Some(AnimTick {
            state: 1,
            clip: 1,
            time: 0.0,
            fade: None,
        })
    );
}

#[test]
fn transition_discards_remainder_and_advances_by_destination_speed() {
    let mut machine = AnimStateMachine::new(
        vec![state("a", 0, 1.0), state("b", 1, 3.0)],
        vec![transition(0, 1, TransitionCond::Event("go".to_owned()))],
    )
    .expect("valid machine");
    let empty: BTreeMap<String, f32> = BTreeMap::new();

    assert_eq!(
        machine.tick(2, 0.75, &[], &empty),
        Some(AnimTick {
            state: 0,
            clip: 0,
            time: 0.75,
            fade: None,
        })
    );
    // Fires: the accumulated 0.75 is discarded (no carry-over), and
    // this tick's dt advances the *new* state at speed 3.0:
    // 0.5 * 3.0 = 1.5 (not 0.75 + anything, not 0.5 * old speed 1.0).
    assert_eq!(
        machine.tick(2, 0.5, &["go"], &empty),
        Some(AnimTick {
            state: 1,
            clip: 1,
            time: 1.5,
            fade: None,
        })
    );
    assert_eq!(machine.state_time(), 1.5);
    assert_eq!(machine.state_name(), "b");
}

#[test]
fn clip_out_of_range_returns_none_and_leaves_machine_unchanged() {
    let empty: BTreeMap<String, f32> = BTreeMap::new();

    // Current state's clip out of range: None, no advance, no move.
    let mut machine =
        AnimStateMachine::new(vec![state("a", 5, 1.0)], Vec::new()).expect("valid machine");
    assert_eq!(machine.tick(2, 0.5, &[], &empty), None);
    assert_eq!(machine.current_state(), 0);
    assert_eq!(machine.state_time(), 0.0);
    // With a clip list that covers the index the same tick succeeds.
    assert_eq!(
        machine.tick(6, 0.5, &[], &empty),
        Some(AnimTick {
            state: 0,
            clip: 5,
            time: 0.5,
            fade: None,
        })
    );

    // Destination clip out of range: the fired transition is rolled
    // back, not consumed — state and accumulated time are unchanged,
    // and re-passing the event with a covering clip list fires it.
    let mut machine = AnimStateMachine::new(
        vec![state("a", 0, 1.0), state("b", 9, 1.0)],
        vec![transition(0, 1, TransitionCond::Event("go".to_owned()))],
    )
    .expect("valid machine");
    assert_eq!(
        machine.tick(2, 0.5, &[], &empty),
        Some(AnimTick {
            state: 0,
            clip: 0,
            time: 0.5,
            fade: None,
        })
    );
    assert_eq!(machine.tick(2, 0.5, &["go"], &empty), None);
    assert_eq!(machine.current_state(), 0);
    assert_eq!(
        machine.state_time(),
        0.5,
        "rolled-back tick must not advance"
    );
    assert_eq!(
        machine.tick(10, 0.5, &["go"], &empty),
        Some(AnimTick {
            state: 1,
            clip: 9,
            time: 0.5,
            fade: None,
        })
    );
}

#[test]
fn invalid_dt_returns_none_and_does_not_advance() {
    let mut machine = idle_run_machine();
    let empty: BTreeMap<String, f32> = BTreeMap::new();

    assert_eq!(
        machine.tick(2, 0.5, &["go"], &empty),
        Some(AnimTick {
            state: 1,
            clip: 1,
            time: 0.5,
            fade: None,
        })
    );
    for dt in [f32::NAN, -0.25, f32::INFINITY, f32::NEG_INFINITY] {
        // Even an event that would fire another transition must not
        // be consumed by an invalid-dt tick.
        assert_eq!(machine.tick(2, dt, &["go"], &empty), None, "dt {dt}");
        assert_eq!(machine.current_state(), 1);
        assert_eq!(machine.state_time(), 0.5);
    }
    // A valid tick afterwards behaves as if the bad ticks never ran.
    assert_eq!(
        machine.tick(2, 0.25, &[], &empty),
        Some(AnimTick {
            state: 1,
            clip: 1,
            time: 0.75,
            fade: None,
        })
    );
}

#[test]
fn reset_returns_to_state_zero_at_time_zero() {
    let mut machine = idle_run_machine();
    let empty: BTreeMap<String, f32> = BTreeMap::new();

    // Reset on a fresh machine is harmless.
    machine.reset();
    assert_eq!(machine.current_state(), 0);
    assert_eq!(machine.state_time(), 0.0);

    assert_eq!(
        machine.tick(2, 0.5, &["go"], &empty),
        Some(AnimTick {
            state: 1,
            clip: 1,
            time: 0.5,
            fade: None,
        })
    );
    machine.reset();
    assert_eq!(machine.current_state(), 0);
    assert_eq!(machine.state_time(), 0.0);
    assert_eq!(machine.state_name(), "idle");

    // Post-reset ticks start accumulating from the initial state.
    assert_eq!(
        machine.tick(2, 0.25, &[], &empty),
        Some(AnimTick {
            state: 0,
            clip: 0,
            time: 0.25,
            fade: None,
        })
    );
}

#[test]
fn same_tick_script_twice_gives_the_identical_trace() {
    fn run_script() -> Vec<AnimTick> {
        let mut machine = AnimStateMachine::new(
            vec![
                state("idle", 0, 1.0),
                state("run", 1, 2.0),
                state("jump", 2, 0.5),
            ],
            vec![
                transition(0, 1, TransitionCond::Event("go".to_owned())),
                transition(
                    1,
                    2,
                    TransitionCond::ParamGreater {
                        param: "pace".to_owned(),
                        threshold: 3.0,
                    },
                ),
                transition(2, 0, TransitionCond::AfterSeconds(1.0)),
            ],
        )
        .expect("valid machine");
        let steps: Vec<(f32, Vec<&str>, BTreeMap<String, f32>)> = vec![
            (0.5, vec![], params(&[])),
            (0.5, vec!["go"], params(&[])),
            (0.25, vec![], params(&[("pace", 3.0)])),
            (0.25, vec![], params(&[("pace", 4.0)])),
            (1.0, vec![], params(&[])),
            (0.75, vec![], params(&[])),
            (0.5, vec![], params(&[])),
        ];
        steps
            .iter()
            .map(|(dt, events, map)| {
                machine
                    .tick(3, *dt, events, map)
                    .expect("script ticks are all valid")
            })
            .collect()
    }

    let expected = vec![
        // idle: advance 0.5 * 1.0.
        AnimTick {
            state: 0,
            clip: 0,
            time: 0.5,
            fade: None,
        },
        // go fires; run advances 0.5 * 2.0.
        AnimTick {
            state: 1,
            clip: 1,
            time: 1.0,
            fade: None,
        },
        // pace == 3.0 strict: no fire; run advances 0.25 * 2.0.
        AnimTick {
            state: 1,
            clip: 1,
            time: 1.5,
            fade: None,
        },
        // pace > 3.0 fires; jump advances 0.25 * 0.5.
        AnimTick {
            state: 2,
            clip: 2,
            time: 0.125,
            fade: None,
        },
        // jump: 0.125 < 1.0, advance 1.0 * 0.5.
        AnimTick {
            state: 2,
            clip: 2,
            time: 0.625,
            fade: None,
        },
        // jump: 0.625 < 1.0, advance 0.75 * 0.5 -> exactly 1.0.
        AnimTick {
            state: 2,
            clip: 2,
            time: 1.0,
            fade: None,
        },
        // AfterSeconds(1.0) fires at equality; idle advances 0.5 * 1.0.
        AnimTick {
            state: 0,
            clip: 0,
            time: 0.5,
            fade: None,
        },
    ];

    let first = run_script();
    let second = run_script();
    assert_eq!(first, expected, "pinned trace");
    assert_eq!(second, first, "deterministic repeat");
}

#[test]
fn integration_pose_changes_after_event_transition() {
    let scene = two_node_scene();
    let clips = fixture_clips();
    let mut machine = AnimStateMachine::new(
        vec![state("idle", 0, 1.0), state("run", 1, 1.0)],
        vec![transition(0, 1, TransitionCond::Event("go".to_owned()))],
    )
    .expect("valid machine");
    let empty: BTreeMap<String, f32> = BTreeMap::new();

    // Pre-transition: clip 0 at scaled time 0.5 -> node 0 world
    // translation (1, 0, 0) (halfway along (0,0,0)->(2,0,0); node 0
    // is the root, so world == local).
    let tick = machine
        .tick(clips.len(), 0.5, &[], &empty)
        .expect("valid tick");
    assert_eq!(
        tick,
        AnimTick {
            state: 0,
            clip: 0,
            time: 0.5,
            fade: None,
        }
    );
    let pre = world_translation(&scene, &clips[tick.clip], tick.time, 0);
    assert_eq!(pre, [1.0, 0.0, 0.0], "pre-transition world translation");

    // Event tick (dt = 0): hard cut to clip 1 at time 0 -> (4, 2, -2).
    let tick = machine
        .tick(clips.len(), 0.0, &["go"], &empty)
        .expect("valid tick");
    assert_eq!(
        tick,
        AnimTick {
            state: 1,
            clip: 1,
            time: 0.0,
            fade: None,
        }
    );
    let post = world_translation(&scene, &clips[tick.clip], tick.time, 0);
    assert_eq!(post, [4.0, 2.0, -2.0], "post-transition world translation");
    assert_ne!(pre, post, "the pose must change across the transition");
}

#[test]
fn time_beyond_clip_duration_holds_the_end_pose_when_sampled() {
    // The machine does not wrap: its time grows past the clip
    // duration (`AnimClip` has no loop flag), and the sampler clamps
    // to the end pose — so posing at the machine's time equals
    // posing at the duration.
    let scene = two_node_scene();
    let clips = fixture_clips();
    assert_eq!(clip_duration(&clips[0]), 1.0);

    let mut machine =
        AnimStateMachine::new(vec![state("idle", 0, 1.0)], Vec::new()).expect("valid machine");
    let empty: BTreeMap<String, f32> = BTreeMap::new();
    let tick = machine.tick(1, 2.0, &[], &empty).expect("valid tick");
    assert_eq!(tick.time, 2.0, "machine time is not clamped to duration");

    let at_machine_time = posed_local_matrices(&scene, &clips[tick.clip], tick.time);
    let at_duration = posed_local_matrices(&scene, &clips[0], clip_duration(&clips[0]));
    assert_eq!(
        at_machine_time, at_duration,
        "sampler clamps past-the-end times to the end pose"
    );
    assert_eq!(
        world_translation(&scene, &clips[tick.clip], tick.time, 0),
        [2.0, 0.0, 0.0],
        "end pose of clip 0"
    );
}

// --- Crossfade (fade_seconds) tests ---------------------------------

fn transition_fade(
    from: usize,
    to: usize,
    cond: TransitionCond,
    fade_seconds: f32,
) -> AnimTransition {
    AnimTransition {
        from,
        to,
        cond,
        fade_seconds,
    }
}

fn constant_clip(name: &str, translation: [f32; 3]) -> AnimClip {
    translation_clip(name, translation_sampler(vec![0.0], vec![translation]))
}

/// Node-0 translation of the fade-aware pose for `tick` (node 0 is
/// the root of `two_node_scene`, so its local translation is the
/// value the clips drive).
fn tick_translation(scene: &CanonicalScene, clips: &[AnimClip], tick: &AnimTick) -> [f32; 3] {
    let locals = state_machine_locals(scene, clips, tick).expect("valid tick/clips");
    let cols = locals[0].to_cols_array();
    [cols[12], cols[13], cols[14]]
}

#[test]
fn fade_seconds_validation_mirrors_other_durations() {
    let two_states = || vec![state("a", 0, 1.0), state("b", 1, 1.0)];

    // Negative and non-finite fade durations reject construction,
    // exactly like AfterSeconds durations.
    for fade in [-1.0, -0.25, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(
            AnimStateMachine::new(
                two_states(),
                vec![transition_fade(0, 1, TransitionCond::Always, fade)],
            ),
            None,
            "fade_seconds {fade}"
        );
    }

    // 0.0 (hard cut) and positive durations are valid and echoed
    // back through the transitions accessor.
    for fade in [0.0, 0.25, 1.0] {
        let machine = AnimStateMachine::new(
            two_states(),
            vec![transition_fade(0, 1, TransitionCond::Always, fade)],
        )
        .expect("valid fade_seconds");
        assert_eq!(machine.transitions()[0].fade_seconds, fade);
    }
}

#[test]
fn fade_progression_weights_include_transition_dt_then_none() {
    let empty: BTreeMap<String, f32> = BTreeMap::new();
    let mut machine = AnimStateMachine::new(
        vec![state("a", 0, 1.0), state("b", 1, 1.0)],
        vec![transition_fade(
            0,
            1,
            TransitionCond::Event("go".to_owned()),
            1.0,
        )],
    )
    .expect("valid machine");

    // Pre-transition tick: no fade, scaled time 0.5 in state a.
    assert_eq!(
        machine.tick(2, 0.5, &[], &empty),
        Some(AnimTick {
            state: 0,
            clip: 0,
            time: 0.5,
            fade: None,
        })
    );
    // dt = 0.25 against fade = 1.0, transition tick inclusive:
    // weights 0.25, 0.5, 0.75, 1.0, then None. from_time stays at
    // the pre-transition accumulated 0.5 throughout.
    for (step, (time, weight)) in [(0.25, 0.25), (0.5, 0.5), (0.75, 0.75), (1.0, 1.0)]
        .iter()
        .copied()
        .enumerate()
    {
        let events: &[&str] = if step == 0 { &["go"] } else { &[] };
        assert_eq!(
            machine.tick(2, 0.25, events, &empty),
            Some(AnimTick {
                state: 1,
                clip: 1,
                time,
                fade: Some(FadeInfo {
                    from_clip: 0,
                    from_time: 0.5,
                    weight,
                }),
            }),
            "weight {weight}"
        );
    }
    assert_eq!(
        machine.tick(2, 0.25, &[], &empty),
        Some(AnimTick {
            state: 1,
            clip: 1,
            time: 1.25,
            fade: None,
        }),
        "the tick after weight 1.0 carries no fade"
    );

    // dt = 0 on the transition tick: weight 0.0 (pure from-pose),
    // then the fade advances normally from the next tick.
    let mut machine = AnimStateMachine::new(
        vec![state("a", 0, 1.0), state("b", 1, 1.0)],
        vec![transition_fade(
            0,
            1,
            TransitionCond::Event("go".to_owned()),
            1.0,
        )],
    )
    .expect("valid machine");
    assert_eq!(
        machine.tick(2, 0.5, &[], &empty),
        Some(AnimTick {
            state: 0,
            clip: 0,
            time: 0.5,
            fade: None,
        })
    );
    assert_eq!(
        machine.tick(2, 0.0, &["go"], &empty),
        Some(AnimTick {
            state: 1,
            clip: 1,
            time: 0.0,
            fade: Some(FadeInfo {
                from_clip: 0,
                from_time: 0.5,
                weight: 0.0,
            }),
        }),
        "dt = 0 transition tick has weight 0.0"
    );
    assert_eq!(
        machine.tick(2, 0.25, &[], &empty),
        Some(AnimTick {
            state: 1,
            clip: 1,
            time: 0.25,
            fade: Some(FadeInfo {
                from_clip: 0,
                from_time: 0.5,
                weight: 0.25,
            }),
        })
    );
}

#[test]
fn fade_clock_is_wall_dt_not_scaled_time() {
    // Source speed 2.0, destination speed 3.0: scaled times move
    // at those rates, but the fade weight only accumulates raw dt,
    // so a 1.0s fade takes 1.0s of wall-clock ticks either way.
    let empty: BTreeMap<String, f32> = BTreeMap::new();
    let mut machine = AnimStateMachine::new(
        vec![state("a", 0, 2.0), state("b", 1, 3.0)],
        vec![transition_fade(
            0,
            1,
            TransitionCond::Event("go".to_owned()),
            1.0,
        )],
    )
    .expect("valid machine");

    // Pre-transition: scaled time 0.5 * 2.0 = 1.0 (the frozen
    // from_time the fade will carry).
    assert_eq!(
        machine.tick(2, 0.5, &[], &empty),
        Some(AnimTick {
            state: 0,
            clip: 0,
            time: 1.0,
            fade: None,
        })
    );
    // Transition tick: destination scaled time 0.25 * 3.0 = 0.75,
    // but wall-dt weight is only 0.25 / 1.0.
    assert_eq!(
        machine.tick(2, 0.25, &["go"], &empty),
        Some(AnimTick {
            state: 1,
            clip: 1,
            time: 0.75,
            fade: Some(FadeInfo {
                from_clip: 0,
                from_time: 1.0,
                weight: 0.25,
            }),
        })
    );
    assert_eq!(
        machine.tick(2, 0.25, &[], &empty),
        Some(AnimTick {
            state: 1,
            clip: 1,
            time: 1.5,
            fade: Some(FadeInfo {
                from_clip: 0,
                from_time: 1.0,
                weight: 0.5,
            }),
        })
    );
    // A dt = 0.5 tick completes the 1.0s wall-clock fade.
    assert_eq!(
        machine.tick(2, 0.5, &[], &empty),
        Some(AnimTick {
            state: 1,
            clip: 1,
            time: 3.0,
            fade: Some(FadeInfo {
                from_clip: 0,
                from_time: 1.0,
                weight: 1.0,
            }),
        })
    );
    assert_eq!(
        machine.tick(2, 0.25, &[], &empty),
        Some(AnimTick {
            state: 1,
            clip: 1,
            time: 3.75,
            fade: None,
        })
    );
}

#[test]
fn fade_pose_midpoint_blends_constant_translations() {
    let scene = two_node_scene();
    let clips = vec![
        constant_clip("still", [0.0, 0.0, 0.0]),
        constant_clip("shifted", [2.0, 0.0, 0.0]),
    ];
    let empty: BTreeMap<String, f32> = BTreeMap::new();
    let mut machine = AnimStateMachine::new(
        vec![state("a", 0, 1.0), state("b", 1, 1.0)],
        vec![transition_fade(
            0,
            1,
            TransitionCond::Event("go".to_owned()),
            1.0,
        )],
    )
    .expect("valid machine");

    let pre = machine.tick(2, 0.5, &[], &empty).expect("valid tick");
    assert_eq!(tick_translation(&scene, &clips, &pre), [0.0, 0.0, 0.0]);

    // Transition tick with dt = 0.5 of a 1.0s fade: weight 0.5, so
    // the blended translation is the exact midpoint (1, 0, 0).
    let tick = machine.tick(2, 0.5, &["go"], &empty).expect("valid tick");
    assert_eq!(
        tick.fade,
        Some(FadeInfo {
            from_clip: 0,
            from_time: 0.5,
            weight: 0.5,
        })
    );
    let measured = tick_translation(&scene, &clips, &tick);
    assert_eq!(measured, [1.0, 0.0, 0.0], "closed-form midpoint lerp");
}

#[test]
fn fade_from_pose_is_frozen_during_fade() {
    // From-clip moves (0,0,0) -> (2,0,0) over [0, 1]s; frozen at
    // from_time = 0.5 its pose is (1,0,0) for the whole fade, so
    // the blend toward the constant (4,0,0) destination moves only
    // through the weight: 1.75, 2.5, 3.25, 4.0 at w = .25,.5,.75,1.
    // (An advancing from-pose would give different values.)
    let scene = two_node_scene();
    let clips = vec![
        translation_clip(
            "walk",
            translation_sampler(vec![0.0, 1.0], vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
        ),
        constant_clip("land", [4.0, 0.0, 0.0]),
    ];
    let empty: BTreeMap<String, f32> = BTreeMap::new();
    let mut machine = AnimStateMachine::new(
        vec![state("a", 0, 1.0), state("b", 1, 1.0)],
        vec![transition_fade(
            0,
            1,
            TransitionCond::Event("go".to_owned()),
            1.0,
        )],
    )
    .expect("valid machine");

    assert_eq!(
        machine.tick(2, 0.5, &[], &empty),
        Some(AnimTick {
            state: 0,
            clip: 0,
            time: 0.5,
            fade: None,
        })
    );
    for (step, (weight, expected_x)) in [(0.25, 1.75), (0.5, 2.5), (0.75, 3.25), (1.0, 4.0)]
        .iter()
        .copied()
        .enumerate()
    {
        let events: &[&str] = if step == 0 { &["go"] } else { &[] };
        let tick = machine.tick(2, 0.25, events, &empty).expect("valid tick");
        assert_eq!(
            tick.fade,
            Some(FadeInfo {
                from_clip: 0,
                from_time: 0.5,
                weight,
            }),
            "from_time must stay frozen at 0.5"
        );
        assert_eq!(
            tick_translation(&scene, &clips, &tick),
            [expected_x, 0.0, 0.0],
            "lerp of frozen (1,0,0) toward (4,0,0) at weight {weight}"
        );
    }
}

#[test]
fn chained_transition_during_fade_replaces_fade() {
    let empty: BTreeMap<String, f32> = BTreeMap::new();
    // a -(go, fade 1.0)-> b -(next, fade 1.0)-> c. The b->c
    // transition fires at weight 0.5 of the a->b fade: the new
    // fade's from-pose is b at its current scaled time (0.5), the
    // clip-0 from-pose is discarded, and the weight restarts from
    // this tick's dt (no three-way blend).
    let mut machine = AnimStateMachine::new(
        vec![state("a", 0, 1.0), state("b", 1, 1.0), state("c", 2, 1.0)],
        vec![
            transition_fade(0, 1, TransitionCond::Event("go".to_owned()), 1.0),
            transition_fade(1, 2, TransitionCond::Event("next".to_owned()), 1.0),
        ],
    )
    .expect("valid machine");

    assert_eq!(
        machine.tick(3, 0.5, &[], &empty),
        Some(AnimTick {
            state: 0,
            clip: 0,
            time: 0.5,
            fade: None,
        })
    );
    assert_eq!(
        machine.tick(3, 0.25, &["go"], &empty),
        Some(AnimTick {
            state: 1,
            clip: 1,
            time: 0.25,
            fade: Some(FadeInfo {
                from_clip: 0,
                from_time: 0.5,
                weight: 0.25,
            }),
        })
    );
    assert_eq!(
        machine.tick(3, 0.25, &[], &empty),
        Some(AnimTick {
            state: 1,
            clip: 1,
            time: 0.5,
            fade: Some(FadeInfo {
                from_clip: 0,
                from_time: 0.5,
                weight: 0.5,
            }),
        })
    );
    // Chained transition mid-fade: replacement, weight reset.
    assert_eq!(
        machine.tick(3, 0.25, &["next"], &empty),
        Some(AnimTick {
            state: 2,
            clip: 2,
            time: 0.25,
            fade: Some(FadeInfo {
                from_clip: 1,
                from_time: 0.5,
                weight: 0.25,
            }),
        }),
        "new from is the state being left (b at scaled 0.5); weight restarts"
    );
    for (time, weight) in [(0.5, 0.5), (0.75, 0.75), (1.0, 1.0)] {
        assert_eq!(
            machine.tick(3, 0.25, &[], &empty),
            Some(AnimTick {
                state: 2,
                clip: 2,
                time,
                fade: Some(FadeInfo {
                    from_clip: 1,
                    from_time: 0.5,
                    weight,
                }),
            })
        );
    }
    assert_eq!(
        machine.tick(3, 0.25, &[], &empty),
        Some(AnimTick {
            state: 2,
            clip: 2,
            time: 1.25,
            fade: None,
        })
    );
}

#[test]
fn chained_hard_cut_transition_clears_running_fade() {
    // A hard-cut (fade 0.0) transition firing mid-fade clears the
    // running fade instead of replacing it.
    let empty: BTreeMap<String, f32> = BTreeMap::new();
    let mut machine = AnimStateMachine::new(
        vec![state("a", 0, 1.0), state("b", 1, 1.0)],
        vec![
            transition_fade(0, 1, TransitionCond::Event("go".to_owned()), 1.0),
            transition_fade(1, 0, TransitionCond::Event("back".to_owned()), 0.0),
        ],
    )
    .expect("valid machine");
    assert_eq!(
        machine.tick(2, 0.5, &[], &empty),
        Some(AnimTick {
            state: 0,
            clip: 0,
            time: 0.5,
            fade: None,
        })
    );
    assert_eq!(
        machine.tick(2, 0.25, &["go"], &empty),
        Some(AnimTick {
            state: 1,
            clip: 1,
            time: 0.25,
            fade: Some(FadeInfo {
                from_clip: 0,
                from_time: 0.5,
                weight: 0.25,
            }),
        })
    );
    assert_eq!(
        machine.tick(2, 0.25, &["back"], &empty),
        Some(AnimTick {
            state: 0,
            clip: 0,
            time: 0.25,
            fade: None,
        }),
        "hard-cut chained transition clears the fade"
    );
    assert_eq!(
        machine.tick(2, 0.25, &[], &empty),
        Some(AnimTick {
            state: 0,
            clip: 0,
            time: 0.5,
            fade: None,
        })
    );
}

#[test]
fn reset_clears_fade() {
    let empty: BTreeMap<String, f32> = BTreeMap::new();
    let mut machine = AnimStateMachine::new(
        vec![state("a", 0, 1.0), state("b", 1, 1.0)],
        vec![transition_fade(
            0,
            1,
            TransitionCond::Event("go".to_owned()),
            1.0,
        )],
    )
    .expect("valid machine");

    assert_eq!(
        machine.tick(2, 0.5, &["go"], &empty),
        Some(AnimTick {
            state: 1,
            clip: 1,
            time: 0.5,
            fade: Some(FadeInfo {
                from_clip: 0,
                from_time: 0.0,
                weight: 0.5,
            }),
        })
    );
    machine.reset();
    assert_eq!(machine.current_state(), 0);
    assert_eq!(machine.state_time(), 0.0);
    // Post-reset ticks start in state a with no fade carried over.
    assert_eq!(
        machine.tick(2, 0.25, &[], &empty),
        Some(AnimTick {
            state: 0,
            clip: 0,
            time: 0.25,
            fade: None,
        })
    );
    assert_eq!(
        machine.tick(2, 0.25, &[], &empty),
        Some(AnimTick {
            state: 0,
            clip: 0,
            time: 0.5,
            fade: None,
        })
    );
}

#[test]
fn fade_destination_oob_rolls_back_and_starts_no_fade() {
    let empty: BTreeMap<String, f32> = BTreeMap::new();
    let mut machine = AnimStateMachine::new(
        vec![state("a", 0, 1.0), state("b", 9, 1.0)],
        vec![transition_fade(
            0,
            1,
            TransitionCond::Event("go".to_owned()),
            1.0,
        )],
    )
    .expect("valid machine");

    assert_eq!(
        machine.tick(2, 0.5, &[], &empty),
        Some(AnimTick {
            state: 0,
            clip: 0,
            time: 0.5,
            fade: None,
        })
    );
    // Destination clip 9 is out of range for clips_len = 2: the
    // tick fails and rolls back — no state move, no time advance,
    // and crucially no fade started.
    assert_eq!(machine.tick(2, 0.25, &["go"], &empty), None);
    assert_eq!(machine.current_state(), 0);
    assert_eq!(machine.state_time(), 0.5);
    assert_eq!(
        machine.tick(2, 0.25, &[], &empty),
        Some(AnimTick {
            state: 0,
            clip: 0,
            time: 0.75,
            fade: None,
        }),
        "the rolled-back tick must not have started a fade"
    );
    // Retrying with a covering clip list fires the transition;
    // from_time is the accumulated 0.75, proving the failed tick
    // neither consumed the transition nor reset the clock.
    assert_eq!(
        machine.tick(10, 0.25, &["go"], &empty),
        Some(AnimTick {
            state: 1,
            clip: 9,
            time: 0.25,
            fade: Some(FadeInfo {
                from_clip: 0,
                from_time: 0.75,
                weight: 0.25,
            }),
        })
    );
}

#[test]
fn invalid_dt_does_not_advance_fade() {
    let empty: BTreeMap<String, f32> = BTreeMap::new();
    let mut machine = AnimStateMachine::new(
        vec![state("a", 0, 1.0), state("b", 1, 1.0)],
        vec![transition_fade(
            0,
            1,
            TransitionCond::Event("go".to_owned()),
            1.0,
        )],
    )
    .expect("valid machine");

    assert_eq!(
        machine.tick(2, 0.5, &[], &empty),
        Some(AnimTick {
            state: 0,
            clip: 0,
            time: 0.5,
            fade: None,
        })
    );
    assert_eq!(
        machine.tick(2, 0.25, &["go"], &empty),
        Some(AnimTick {
            state: 1,
            clip: 1,
            time: 0.25,
            fade: Some(FadeInfo {
                from_clip: 0,
                from_time: 0.5,
                weight: 0.25,
            }),
        })
    );
    for dt in [f32::NAN, -0.25, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(machine.tick(2, dt, &[], &empty), None, "dt {dt}");
        assert_eq!(machine.current_state(), 1);
        assert_eq!(machine.state_time(), 0.25);
    }
    // The fade resumes exactly where it left off: the invalid
    // ticks added no elapsed wall-clock time.
    for (time, weight) in [(0.5, 0.5), (0.75, 0.75), (1.0, 1.0)] {
        assert_eq!(
            machine.tick(2, 0.25, &[], &empty),
            Some(AnimTick {
                state: 1,
                clip: 1,
                time,
                fade: Some(FadeInfo {
                    from_clip: 0,
                    from_time: 0.5,
                    weight,
                }),
            }),
            "weight {weight} after invalid-dt ticks"
        );
    }
    assert_eq!(
        machine.tick(2, 0.25, &[], &empty),
        Some(AnimTick {
            state: 1,
            clip: 1,
            time: 1.25,
            fade: None,
        })
    );
}

#[test]
fn fade_tick_sequence_is_deterministic() {
    fn run_script() -> Vec<AnimTick> {
        let empty: BTreeMap<String, f32> = BTreeMap::new();
        let mut machine = AnimStateMachine::new(
            vec![state("a", 0, 1.0), state("b", 1, 2.0)],
            vec![transition_fade(
                0,
                1,
                TransitionCond::Event("go".to_owned()),
                1.0,
            )],
        )
        .expect("valid machine");
        let steps: Vec<(f32, Vec<&str>)> = vec![
            (0.5, vec![]),
            (0.25, vec!["go"]),
            (0.25, vec![]),
            (0.25, vec![]),
            (0.25, vec![]),
            (0.25, vec![]),
        ];
        steps
            .iter()
            .map(|(dt, events)| machine.tick(2, *dt, events, &empty).expect("valid tick"))
            .collect()
    }

    let first = run_script();
    let second = run_script();
    assert_eq!(second, first, "deterministic repeat");
    let weights: Vec<Option<f32>> = first
        .iter()
        .map(|tick| tick.fade.map(|fade| fade.weight))
        .collect();
    assert_eq!(
        weights,
        vec![None, Some(0.25), Some(0.5), Some(0.75), Some(1.0), None],
        "pinned weight sequence"
    );
}

#[test]
fn state_machine_locals_no_fade_passthrough_and_invalid_clips() {
    let scene = two_node_scene();
    let clips = fixture_clips();
    let empty: BTreeMap<String, f32> = BTreeMap::new();
    let mut machine = AnimStateMachine::new(
        vec![state("idle", 0, 1.0), state("run", 1, 1.0)],
        vec![transition_fade(
            0,
            1,
            TransitionCond::Event("go".to_owned()),
            1.0,
        )],
    )
    .expect("valid machine");

    // No-fade tick: the helper is exactly the single-clip sample.
    let pre = machine.tick(2, 0.5, &[], &empty).expect("valid tick");
    assert_eq!(pre.fade, None);
    assert_eq!(
        state_machine_locals(&scene, &clips, &pre),
        Some(posed_local_matrices(&scene, &clips[pre.clip], pre.time))
    );

    // Out-of-range destination clip on a hand-built tick.
    assert_eq!(
        state_machine_locals(
            &scene,
            &clips,
            &AnimTick {
                state: 0,
                clip: 99,
                time: 0.0,
                fade: None,
            },
        ),
        None
    );
    // Out-of-range from-clip on a fading hand-built tick.
    assert_eq!(
        state_machine_locals(
            &scene,
            &clips,
            &AnimTick {
                state: 1,
                clip: 1,
                time: 0.0,
                fade: Some(FadeInfo {
                    from_clip: 99,
                    from_time: 0.0,
                    weight: 0.5,
                }),
            },
        ),
        None
    );
    // Non-finite fade weight.
    assert_eq!(
        state_machine_locals(
            &scene,
            &clips,
            &AnimTick {
                state: 1,
                clip: 1,
                time: 0.0,
                fade: Some(FadeInfo {
                    from_clip: 0,
                    from_time: 0.0,
                    weight: f32::NAN,
                }),
            },
        ),
        None
    );
    // Weight 0.0 is the pure from-pose (fixture clip 0 at 0.5s ->
    // (1, 0, 0)); an out-of-range finite weight on a hand-built
    // tick clamps to the pure destination pose (4, 2, -2).
    let locals = state_machine_locals(
        &scene,
        &clips,
        &AnimTick {
            state: 1,
            clip: 1,
            time: 0.0,
            fade: Some(FadeInfo {
                from_clip: 0,
                from_time: 0.5,
                weight: 0.0,
            }),
        },
    )
    .expect("weight 0.0 tick");
    let cols = locals[0].to_cols_array();
    assert_eq!([cols[12], cols[13], cols[14]], [1.0, 0.0, 0.0]);
    let tick = AnimTick {
        state: 1,
        clip: 1,
        time: 0.0,
        fade: Some(FadeInfo {
            from_clip: 0,
            from_time: 0.5,
            weight: 2.0,
        }),
    };
    assert_eq!(
        tick_translation(&scene, &clips, &tick),
        [4.0, 2.0, -2.0],
        "finite out-of-range weight clamps to [0, 1]"
    );
}
