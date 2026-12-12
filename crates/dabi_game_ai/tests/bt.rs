//! Behaviour-tree semantics pinned through the public API: memoryful
//! composites, reset propagation, decorator truth tables, the `Repeat`
//! per-tick cap, `Parallel` success-on-all, blackboard typing, and a
//! 200-tick guard scenario (patrol / chase / patrol) built from steering
//! and perception helpers.

use dabi_game_ai::{
    ActionNode, Blackboard, BtContext, BtNode, ConditionNode, Inverter, Parallel,
    REPEAT_MAX_ITERATIONS_PER_TICK, Repeat, Selector, Sequence, Status, Steering, visible_to,
};
use dabi_math::Vec3;
use std::cell::Cell;
use std::rc::Rc;

fn counter() -> Rc<Cell<usize>> {
    Rc::new(Cell::new(0))
}

/// An action leaf returning `script[call]` clamped to the last entry, so
/// scripts read as "what the nth call returns" across ticks and resets.
fn scripted(script: &[Status], calls: &Rc<Cell<usize>>) -> Box<dyn BtNode> {
    assert!(!script.is_empty(), "scripted leaf needs a non-empty script");
    let calls = calls.clone();
    let script = script.to_vec();
    Box::new(ActionNode::new(
        move |_bb: &mut Blackboard, _ctx: &BtContext| {
            let call = calls.get();
            calls.set(call + 1);
            script[call.min(script.len() - 1)]
        },
    ))
}

fn boxed<N: BtNode + 'static>(node: N) -> Box<dyn BtNode> {
    Box::new(node)
}

fn tick(node: &mut dyn BtNode, bb: &mut Blackboard, dt: f32) -> Status {
    let mut ctx = BtContext::new(dt);
    node.tick(bb, &mut ctx)
}

/// A leaf that records its own `reset` calls, for pinning propagation.
struct ProbeNode {
    status: Status,
    calls: Rc<Cell<usize>>,
    resets: Rc<Cell<usize>>,
}

impl BtNode for ProbeNode {
    fn tick(&mut self, _bb: &mut Blackboard, _ctx: &mut BtContext) -> Status {
        self.calls.set(self.calls.get() + 1);
        self.status
    }

    fn reset(&mut self) {
        self.resets.set(self.resets.get() + 1);
    }
}

#[test]
fn sequence_resumes_running_child_without_reticking_earlier_children() {
    let first_calls = counter();
    let second_calls = counter();
    let mut seq = Sequence::new(vec![
        scripted(&[Status::Success], &first_calls),
        scripted(
            &[Status::Running, Status::Running, Status::Success],
            &second_calls,
        ),
    ]);
    let mut bb = Blackboard::new();

    assert_eq!(tick(&mut seq, &mut bb, 0.1), Status::Running);
    assert_eq!((first_calls.get(), second_calls.get()), (1, 1));
    assert_eq!(tick(&mut seq, &mut bb, 0.1), Status::Running);
    assert_eq!(
        (first_calls.get(), second_calls.get()),
        (1, 2),
        "running child resumes; the succeeded sibling is not re-ticked"
    );
    assert_eq!(tick(&mut seq, &mut bb, 0.1), Status::Success);
    assert_eq!((first_calls.get(), second_calls.get()), (1, 3));

    // Completion reset the sequence: the next tick starts from child one.
    assert_eq!(tick(&mut seq, &mut bb, 0.1), Status::Success);
    assert_eq!((first_calls.get(), second_calls.get()), (2, 4));
}

#[test]
fn sequence_restarts_from_first_child_after_failure() {
    let first_calls = counter();
    let second_calls = counter();
    let mut seq = Sequence::new(vec![
        scripted(&[Status::Success], &first_calls),
        scripted(&[Status::Failure, Status::Success], &second_calls),
    ]);
    let mut bb = Blackboard::new();

    assert_eq!(tick(&mut seq, &mut bb, 0.1), Status::Failure);
    assert_eq!((first_calls.get(), second_calls.get()), (1, 1));
    assert_eq!(tick(&mut seq, &mut bb, 0.1), Status::Success);
    assert_eq!(
        (first_calls.get(), second_calls.get()),
        (2, 2),
        "after failure the next tick re-runs from the first child"
    );
}

#[test]
fn selector_resumes_running_child_without_reticking_earlier_children() {
    let first_calls = counter();
    let second_calls = counter();
    let mut selector = Selector::new(vec![
        scripted(&[Status::Failure], &first_calls),
        scripted(
            &[Status::Running, Status::Running, Status::Success],
            &second_calls,
        ),
    ]);
    let mut bb = Blackboard::new();

    assert_eq!(tick(&mut selector, &mut bb, 0.1), Status::Running);
    assert_eq!((first_calls.get(), second_calls.get()), (1, 1));
    assert_eq!(tick(&mut selector, &mut bb, 0.1), Status::Running);
    assert_eq!(
        (first_calls.get(), second_calls.get()),
        (1, 2),
        "running child resumes; the failed sibling is not re-ticked"
    );
    assert_eq!(tick(&mut selector, &mut bb, 0.1), Status::Success);
    assert_eq!((first_calls.get(), second_calls.get()), (1, 3));

    // Completion reset the selector: next tick tries the first child again.
    assert_eq!(tick(&mut selector, &mut bb, 0.1), Status::Success);
    assert_eq!((first_calls.get(), second_calls.get()), (2, 4));
}

#[test]
fn selector_fails_only_after_every_child_fails_then_restarts() {
    let first_calls = counter();
    let second_calls = counter();
    let mut selector = Selector::new(vec![
        scripted(&[Status::Failure], &first_calls),
        scripted(&[Status::Failure, Status::Success], &second_calls),
    ]);
    let mut bb = Blackboard::new();

    assert_eq!(tick(&mut selector, &mut bb, 0.1), Status::Failure);
    assert_eq!((first_calls.get(), second_calls.get()), (1, 1));
    assert_eq!(tick(&mut selector, &mut bb, 0.1), Status::Success);
    assert_eq!((first_calls.get(), second_calls.get()), (2, 2));
}

#[test]
fn explicit_reset_restarts_running_composite_and_propagates_to_children() {
    let probe_calls = counter();
    let probe_resets = counter();
    let probe = ProbeNode {
        status: Status::Success,
        calls: probe_calls.clone(),
        resets: probe_resets.clone(),
    };
    let second_calls = counter();
    let mut seq = Sequence::new(vec![
        boxed(probe),
        scripted(&[Status::Running], &second_calls),
    ]);
    let mut bb = Blackboard::new();

    assert_eq!(tick(&mut seq, &mut bb, 0.1), Status::Running);
    assert_eq!((probe_calls.get(), second_calls.get()), (1, 1));
    assert_eq!(probe_resets.get(), 0, "no reset while the sequence runs");

    seq.reset();
    assert_eq!(probe_resets.get(), 1, "reset propagates to children");

    assert_eq!(tick(&mut seq, &mut bb, 0.1), Status::Running);
    assert_eq!(
        (probe_calls.get(), second_calls.get()),
        (2, 2),
        "after reset the sequence restarts from the first child"
    );
}

#[test]
fn terminal_status_resets_children_before_returning() {
    let probe_calls = counter();
    let probe_resets = counter();
    let probe = ProbeNode {
        status: Status::Success,
        calls: probe_calls.clone(),
        resets: probe_resets.clone(),
    };
    let mut seq = Sequence::new(vec![boxed(probe), scripted(&[Status::Failure], &counter())]);
    let mut bb = Blackboard::new();

    assert_eq!(tick(&mut seq, &mut bb, 0.1), Status::Failure);
    assert_eq!(probe_calls.get(), 1);
    assert_eq!(
        probe_resets.get(),
        1,
        "a terminal composite resets its children for the next activation"
    );
}

#[test]
fn inverter_truth_table_and_terminal_reset() {
    let mut bb = Blackboard::new();
    let cases = [
        (Status::Success, Status::Failure),
        (Status::Failure, Status::Success),
        (Status::Running, Status::Running),
    ];
    for (child_status, expected) in cases {
        let calls = counter();
        let mut inverter = Inverter::new(scripted(&[child_status], &calls));
        assert_eq!(tick(&mut inverter, &mut bb, 0.1), expected);
        assert_eq!(calls.get(), 1);
    }

    // Terminal results reset the child; Running does not.
    let resets = counter();
    let mut inverter = Inverter::new(boxed(ProbeNode {
        status: Status::Success,
        calls: counter(),
        resets: resets.clone(),
    }));
    assert_eq!(tick(&mut inverter, &mut bb, 0.1), Status::Failure);
    assert_eq!(resets.get(), 1);

    let resets = counter();
    let mut inverter = Inverter::new(boxed(ProbeNode {
        status: Status::Running,
        calls: counter(),
        resets: resets.clone(),
    }));
    assert_eq!(tick(&mut inverter, &mut bb, 0.1), Status::Running);
    assert_eq!(resets.get(), 0, "running child keeps its activation");
}

#[test]
fn repeat_two_succeeds_after_exactly_two_tight_loop_successes() {
    let calls = counter();
    let mut repeat = Repeat::new(scripted(&[Status::Success], &calls), Some(2));
    let mut bb = Blackboard::new();

    assert_eq!(tick(&mut repeat, &mut bb, 0.1), Status::Success);
    assert_eq!(
        calls.get(),
        2,
        "repeat re-ticks within the same frame until the count is reached"
    );
    assert_eq!(repeat.successes(), 0, "streak resets on completion");
    assert_eq!(repeat.max_times(), Some(2));
}

#[test]
fn repeat_failure_propagates_immediately() {
    let calls = counter();
    let mut repeat = Repeat::new(
        scripted(&[Status::Success, Status::Failure], &calls),
        Some(3),
    );
    let mut bb = Blackboard::new();

    assert_eq!(tick(&mut repeat, &mut bb, 0.1), Status::Failure);
    assert_eq!(calls.get(), 2, "failure stops the loop at once");
    assert_eq!(repeat.successes(), 0);
}

#[test]
fn repeat_running_child_resets_the_success_streak() {
    let calls = counter();
    // Success, Running, Success, Success: with the streak reset by the
    // Running result, the repeat needs both post-running successes
    // (4 calls in total) instead of finishing on call 3.
    let mut repeat = Repeat::new(
        scripted(
            &[
                Status::Success,
                Status::Running,
                Status::Success,
                Status::Success,
            ],
            &calls,
        ),
        Some(2),
    );
    let mut bb = Blackboard::new();

    assert_eq!(tick(&mut repeat, &mut bb, 0.1), Status::Running);
    assert_eq!(calls.get(), 2);
    assert_eq!(repeat.successes(), 0, "Running zeroes the streak");
    assert_eq!(tick(&mut repeat, &mut bb, 0.1), Status::Success);
    assert_eq!(calls.get(), 4);
}

#[test]
fn repeat_forever_is_capped_per_tick_with_streak_preserved() {
    let calls = counter();
    let mut repeat = Repeat::forever(scripted(&[Status::Success], &calls));
    let mut bb = Blackboard::new();

    assert_eq!(tick(&mut repeat, &mut bb, 0.1), Status::Running);
    assert_eq!(
        calls.get(),
        REPEAT_MAX_ITERATIONS_PER_TICK,
        "an instantly-succeeding forever child cannot loop a frame forever"
    );
    assert_eq!(
        repeat.successes(),
        u32::try_from(REPEAT_MAX_ITERATIONS_PER_TICK).unwrap_or(0),
        "cap expiry preserves the streak for the next tick"
    );
    assert_eq!(tick(&mut repeat, &mut bb, 0.1), Status::Running);
    assert_eq!(calls.get(), 2 * REPEAT_MAX_ITERATIONS_PER_TICK);
}

#[test]
fn repeat_finite_limit_above_cap_completes_across_ticks() {
    let calls = counter();
    let limit = u32::try_from(REPEAT_MAX_ITERATIONS_PER_TICK).unwrap_or(0) + 6;
    let mut repeat = Repeat::new(scripted(&[Status::Success], &calls), Some(limit));
    let mut bb = Blackboard::new();

    assert_eq!(tick(&mut repeat, &mut bb, 0.1), Status::Running);
    assert_eq!(calls.get(), REPEAT_MAX_ITERATIONS_PER_TICK);
    assert_eq!(tick(&mut repeat, &mut bb, 0.1), Status::Success);
    assert_eq!(
        calls.get(),
        REPEAT_MAX_ITERATIONS_PER_TICK + 6,
        "the preserved streak carries the repeat to its limit next tick"
    );
}

#[test]
fn repeat_zero_succeeds_without_ticking_child() {
    let calls = counter();
    let mut repeat = Repeat::new(scripted(&[Status::Failure], &calls), Some(0));
    let mut bb = Blackboard::new();

    assert_eq!(tick(&mut repeat, &mut bb, 0.1), Status::Success);
    assert_eq!(calls.get(), 0);
}

#[test]
fn parallel_success_on_all_remembers_succeeded_children() {
    let fast_calls = counter();
    let slow_calls = counter();
    let mut parallel = Parallel::new(vec![
        scripted(&[Status::Success], &fast_calls),
        scripted(&[Status::Running, Status::Success], &slow_calls),
    ]);
    let mut bb = Blackboard::new();

    assert_eq!(
        tick(&mut parallel, &mut bb, 0.1),
        Status::Running,
        "one running child keeps the parallel running"
    );
    assert_eq!((fast_calls.get(), slow_calls.get()), (1, 1));
    assert_eq!(tick(&mut parallel, &mut bb, 0.1), Status::Success);
    assert_eq!(
        (fast_calls.get(), slow_calls.get()),
        (1, 2),
        "the already-succeeded child is not re-ticked"
    );
    // Terminal reset clears the remembered statuses for the next activation.
    assert_eq!(tick(&mut parallel, &mut bb, 0.1), Status::Success);
    assert_eq!((fast_calls.get(), slow_calls.get()), (2, 3));
}

#[test]
fn parallel_failure_still_ticks_later_children_that_frame() {
    let running_calls = counter();
    let failing_calls = counter();
    let later_calls = counter();
    let mut parallel = Parallel::new(vec![
        scripted(&[Status::Running], &running_calls),
        scripted(&[Status::Failure], &failing_calls),
        scripted(&[Status::Success], &later_calls),
    ]);
    let mut bb = Blackboard::new();

    assert_eq!(tick(&mut parallel, &mut bb, 0.1), Status::Failure);
    assert_eq!(
        (running_calls.get(), failing_calls.get(), later_calls.get()),
        (1, 1, 1),
        "children after the failure are still ticked once this frame"
    );
    assert_eq!(tick(&mut parallel, &mut bb, 0.1), Status::Failure);
    assert_eq!(
        (running_calls.get(), failing_calls.get(), later_calls.get()),
        (2, 2, 2),
        "failure reset the parallel, so every child ticks again fresh"
    );
}

#[test]
fn empty_composites_have_vacuous_statuses() {
    let mut bb = Blackboard::new();
    let mut seq = Sequence::new(vec![]);
    assert_eq!(tick(&mut seq, &mut bb, 0.1), Status::Success);
    let mut selector = Selector::new(vec![]);
    assert_eq!(tick(&mut selector, &mut bb, 0.1), Status::Failure);
    let mut parallel = Parallel::new(vec![]);
    assert_eq!(tick(&mut parallel, &mut bb, 0.1), Status::Success);
    assert_eq!(
        (
            seq.child_count(),
            selector.child_count(),
            parallel.child_count()
        ),
        (0, 0, 0)
    );
    assert!(seq.is_empty() && selector.is_empty() && parallel.is_empty());
}

#[test]
fn blackboard_typed_gets_mismatch_overwrite_and_remove() {
    let mut bb = Blackboard::new();
    assert_eq!(bb.get_bool("missing"), None);
    assert_eq!(bb.get_int("missing"), None);
    assert_eq!(bb.get_f32("missing"), None);
    assert_eq!(bb.get_vec3("missing"), None);

    bb.set_int("hp", 7);
    assert_eq!(bb.get_int("hp"), Some(7));
    assert_eq!(bb.get_bool("hp"), None, "mismatched variant reads as None");
    assert_eq!(bb.get_f32("hp").map(f32::to_bits), None);
    assert_eq!(bb.get_vec3("hp"), None);
    assert!(matches!(bb.get("hp"), Some(dabi_game_ai::BbValue::Int(7))));

    bb.set_bool("hp", true);
    assert_eq!(bb.get_bool("hp"), Some(true));
    assert_eq!(bb.get_int("hp"), None, "overwrite replaces the variant");

    bb.set_f32("speed", 2.5);
    assert_eq!(
        bb.get_f32("speed").map(f32::to_bits),
        Some(2.5_f32.to_bits())
    );
    bb.set_vec3("pos", Vec3::new(1.0, 2.0, 3.0));
    assert_eq!(bb.get_vec3("pos"), Some(Vec3::new(1.0, 2.0, 3.0)));
    assert_eq!(bb.len(), 3);

    assert!(bb.remove("hp"));
    assert!(!bb.remove("hp"));
    assert!(!bb.contains("hp"));
    bb.clear();
    assert!(bb.is_empty());
    assert_eq!(bb.len(), 0);
}

#[test]
fn condition_node_reads_the_blackboard_each_tick() {
    let mut bb = Blackboard::new();
    let condition = ConditionNode::new(|bb: &Blackboard, _ctx: &BtContext| {
        bb.get_bool("ready").unwrap_or(false)
    });
    let mut inverter = Inverter::new(boxed(condition));
    let mut ctx = BtContext::new(0.1);

    assert_eq!(inverter.tick(&mut bb, &mut ctx), Status::Success);
    bb.set_bool("ready", true);
    assert_eq!(inverter.tick(&mut bb, &mut ctx), Status::Failure);
}

/// One full 200-tick guard run: patrols a square, chases a visible enemy,
/// then resumes patrol. Returns (positions, statuses, visibility flags),
/// each recorded after (for positions/statuses) or before (visibility)
/// that tick's tree tick.
fn run_guard_scenario() -> (Vec<Vec3>, Vec<Status>, Vec<bool>) {
    let steering = Steering::new(4.0, 40.0);
    let waypoints = [
        Vec3::new(6.0, 0.0, 0.0),
        Vec3::new(6.0, 0.0, 6.0),
        Vec3::new(0.0, 0.0, 6.0),
        Vec3::new(0.0, 0.0, 0.0),
    ];

    // Chase: fails the moment the enemy is no longer visible (a running
    // memoryful branch is not pre-empted by its condition, so the action
    // itself must check), succeeds on reaching the enemy, else seeks it.
    let chase = {
        ActionNode::new(move |bb: &mut Blackboard, ctx: &BtContext| {
            if !bb.get_bool("enemy_visible").unwrap_or(false) {
                return Status::Failure;
            }
            let (Some(pos), Some(vel), Some(enemy)) = (
                bb.get_vec3("pos"),
                bb.get_vec3("vel"),
                bb.get_vec3("enemy_pos"),
            ) else {
                return Status::Failure;
            };
            if (enemy - pos).length() <= 0.6 {
                bb.set_vec3("vel", Vec3::ZERO);
                return Status::Success;
            }
            let desired = steering.seek(pos, enemy);
            let (new_pos, new_vel) = steering.integrate(pos, vel, desired, ctx.dt);
            bb.set_vec3("pos", new_pos);
            bb.set_vec3("vel", new_vel);
            Status::Running
        })
    };

    // Patrol: advances the blackboard waypoint index within reach, then
    // seeks the current waypoint. Never completes on its own. It fails
    // while the enemy is visible: a memoryful selector resumes the
    // running patrol branch without re-trying the chase branch, so the
    // patrol action itself must yield (the selector then fails that tick
    // and starts the chase branch fresh on the next one).
    let patrol = {
        ActionNode::new(move |bb: &mut Blackboard, ctx: &BtContext| {
            if bb.get_bool("enemy_visible").unwrap_or(false) {
                return Status::Failure;
            }
            let (Some(pos), Some(vel)) = (bb.get_vec3("pos"), bb.get_vec3("vel")) else {
                return Status::Failure;
            };
            let raw = bb.get_int("patrol_idx").unwrap_or(0);
            let mut index = usize::try_from(raw).unwrap_or(0) % waypoints.len();
            let mut target = waypoints[index];
            if (target - pos).length() <= 0.35 {
                index = (index + 1) % waypoints.len();
                bb.set_int("patrol_idx", i64::try_from(index).unwrap_or(0));
                target = waypoints[index];
            }
            let desired = steering.seek(pos, target);
            let (new_pos, new_vel) = steering.integrate(pos, vel, desired, ctx.dt);
            bb.set_vec3("pos", new_pos);
            bb.set_vec3("vel", new_vel);
            Status::Running
        })
    };

    let enemy_seen = ConditionNode::new(|bb: &Blackboard, _ctx: &BtContext| {
        bb.get_bool("enemy_visible").unwrap_or(false)
    });
    let chase_branch = Sequence::new(vec![boxed(enemy_seen), boxed(chase)]);
    let mut tree = Selector::new(vec![boxed(chase_branch), boxed(patrol)]);

    let mut bb = Blackboard::new();
    bb.set_vec3("pos", Vec3::ZERO);
    bb.set_vec3("vel", Vec3::ZERO);
    bb.set_int("patrol_idx", 0);
    bb.set_bool("enemy_visible", false);
    bb.set_vec3("enemy_pos", Vec3::new(100.0, 0.0, 100.0));

    let mut ctx = BtContext::new(0.05);
    let mut positions = Vec::with_capacity(200);
    let mut statuses = Vec::with_capacity(200);
    let mut visibility = Vec::with_capacity(200);
    for tick_index in 0..200_usize {
        // Scripted enemy: far away, then present at (14, 0, 0) for ticks
        // 60..130, then gone again. Visibility is decided by the crate's
        // perception helper and handed to the tree through the blackboard.
        let enemy = if (60..130).contains(&tick_index) {
            Vec3::new(14.0, 0.0, 0.0)
        } else {
            Vec3::new(100.0, 0.0, 100.0)
        };
        bb.set_vec3("enemy_pos", enemy);
        let pos = bb.get_vec3("pos").expect("guard position is seeded");
        let seen = visible_to(pos, Vec3::X, enemy, 25.0, -0.5);
        bb.set_bool("enemy_visible", seen);
        visibility.push(seen);
        statuses.push(tree.tick(&mut bb, &mut ctx));
        positions.push(bb.get_vec3("pos").expect("guard position persists"));
    }
    (positions, statuses, visibility)
}

fn path_length(trace: &[Vec3]) -> f32 {
    trace
        .windows(2)
        .map(|pair| (pair[1] - pair[0]).length())
        .sum()
}

#[test]
fn guard_scenario_patrols_chases_then_patrols_again_deterministically() {
    let (positions, statuses, visibility) = run_guard_scenario();
    let enemy = Vec3::new(14.0, 0.0, 0.0);

    // The scripted visibility schedule reached the tree as intended.
    assert!(
        visibility[..60].iter().all(|seen| !seen),
        "enemy far away: never visible while patrolling (observed {:?})",
        &visibility[55..60]
    );
    assert!(
        visibility[60..130].iter().all(|seen| *seen),
        "enemy inside the wide forward cone for the whole chase phase"
    );
    assert!(visibility[130..].iter().all(|seen| !seen));

    // Phase A: patrol covers ground without reaching the enemy.
    let patrol_distance = path_length(&positions[..60]);
    assert!(
        patrol_distance > 2.0,
        "patrol phase must cover ground, travelled {patrol_distance}"
    );
    assert_ne!(positions[59], Vec3::ZERO);

    // Phase B: the guard closes on the enemy and ends the phase on top of
    // it (chase succeeds and holds position while the enemy stays).
    let distance_at_chase_start = (positions[59] - enemy).length();
    let distance_at_chase_end = (positions[129] - enemy).length();
    assert!(
        distance_at_chase_end < distance_at_chase_start - 5.0,
        "chase must close most of the gap: {distance_at_chase_start} -> {distance_at_chase_end}"
    );
    assert!(
        distance_at_chase_end <= 0.75,
        "guard reaches the enemy by the end of the chase phase: {distance_at_chase_end}"
    );

    // Phase C: with the enemy gone, patrol resumes — the guard leaves the
    // enemy position and heads back west toward the waypoint square.
    let final_distance = (positions[199] - enemy).length();
    assert!(
        positions[199].x < positions[129].x - 1.0,
        "patrol resumes westward after the enemy vanishes: {:?} -> {:?}",
        positions[129],
        positions[199]
    );
    assert!(
        final_distance > 5.0,
        "guard has left the enemy behind by the end: {final_distance}"
    );
    assert!(
        path_length(&positions[130..]) > 2.0,
        "resumed patrol covers ground again"
    );

    // Full determinism: a second identical run reproduces the trace
    // bit-for-bit, statuses included.
    let (positions2, statuses2, visibility2) = run_guard_scenario();
    assert_eq!(positions, positions2);
    assert_eq!(statuses, statuses2);
    assert_eq!(visibility, visibility2);
    for (a, b) in positions.iter().zip(&positions2) {
        assert_eq!(
            (a.x.to_bits(), a.y.to_bits(), a.z.to_bits()),
            (b.x.to_bits(), b.y.to_bits(), b.z.to_bits()),
            "position traces must be bit-identical"
        );
    }
}
