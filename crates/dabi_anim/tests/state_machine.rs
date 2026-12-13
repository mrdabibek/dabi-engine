//! Animation state machine ([`AnimStateMachine`]): construction
//! validation mirrors `BlendTree1D::new`'s `Option` style, tick
//! semantics (one transition per tick, declaration-order priority,
//! scaled clip time, per-tick events) are pinned exactly, and the
//! integration test drives [`posed_local_matrices`] +
//! [`world_transforms`] from tick output the way a caller would.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use dabi_anim::{
    AnimState, AnimStateMachine, AnimTick, AnimTransition, TransitionCond, clip_duration,
    posed_local_matrices, world_transforms,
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
    AnimTransition { from, to, cond }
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
        })
    );
    assert_eq!(
        machine.tick(1, 0.25, &[], &empty),
        Some(AnimTick {
            state: 0,
            clip: 0,
            time: 1.0,
        })
    );
    assert_eq!(
        machine.tick(1, 0.5, &[], &empty),
        Some(AnimTick {
            state: 0,
            clip: 0,
            time: 2.0,
        })
    );
    // dt = 0 advances nothing but is a successful tick.
    assert_eq!(
        machine.tick(1, 0.0, &[], &empty),
        Some(AnimTick {
            state: 0,
            clip: 0,
            time: 2.0,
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
        })
    );
    // An unrelated event does not fire it either.
    assert_eq!(
        machine.tick(2, 0.0, &["other"], &empty),
        Some(AnimTick {
            state: 1,
            clip: 1,
            time: 0.25,
        })
    );
    // Passing it again on a later tick is a new occurrence: fires back.
    assert_eq!(
        machine.tick(2, 0.0, &["go"], &empty),
        Some(AnimTick {
            state: 0,
            clip: 0,
            time: 0.0,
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
        })
    );
    // Tick 2: evaluated at 0.5 (no fire), advances to 1.0.
    assert_eq!(
        machine.tick(2, 0.25, &[], &empty),
        Some(AnimTick {
            state: 0,
            clip: 0,
            time: 1.0,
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
        },
        // go fires; run advances 0.5 * 2.0.
        AnimTick {
            state: 1,
            clip: 1,
            time: 1.0,
        },
        // pace == 3.0 strict: no fire; run advances 0.25 * 2.0.
        AnimTick {
            state: 1,
            clip: 1,
            time: 1.5,
        },
        // pace > 3.0 fires; jump advances 0.25 * 0.5.
        AnimTick {
            state: 2,
            clip: 2,
            time: 0.125,
        },
        // jump: 0.125 < 1.0, advance 1.0 * 0.5.
        AnimTick {
            state: 2,
            clip: 2,
            time: 0.625,
        },
        // jump: 0.625 < 1.0, advance 0.75 * 0.5 -> exactly 1.0.
        AnimTick {
            state: 2,
            clip: 2,
            time: 1.0,
        },
        // AfterSeconds(1.0) fires at equality; idle advances 0.5 * 1.0.
        AnimTick {
            state: 0,
            clip: 0,
            time: 0.5,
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
