//! Integration tests for fixed + spherical joints (ADR-0009 joints
//! slice), through the `dabi_physics` facade only.
//!
//! Tolerances below were measured against Rapier 0.36.1
//! (`enhanced-determinism`) on this host; the `println!` output of
//! each test records the measured values behind them. Determinism
//! claims are same-host only.

use dabi_physics::{
    BodyDesc, BodyId, BodyKind, ColliderShape, JointDesc, JointId, JointKind, PhysicsError,
    PhysicsWorld,
};

/// Fixed ground whose top face is at `y = -1` (centre `-2`, half-height 1),
/// same pattern as `tests/physics_drop.rs`.
fn ground_desc() -> BodyDesc {
    BodyDesc {
        position: [0.0, -2.0, 0.0],
        kind: BodyKind::Static,
        shape: ColliderShape::Cuboid {
            half_extents: [10.0, 1.0, 10.0],
        },
        ..Default::default()
    }
}

fn ball_desc(position: [f32; 3], radius: f32) -> BodyDesc {
    BodyDesc {
        position,
        shape: ColliderShape::Ball { radius },
        ..Default::default()
    }
}

fn joint_desc(
    body_a: BodyId,
    body_b: BodyId,
    kind: JointKind,
    anchor_a: [f32; 3],
    anchor_b: [f32; 3],
) -> JointDesc {
    JointDesc {
        body_a,
        body_b,
        kind,
        anchor_a,
        anchor_b,
        collide_connected: false,
    }
}

/// Pendulum scene: ground (top `y = -1`), tiny static anchor cuboid at
/// `(0, 3, 0)`, dynamic ball `r = 0.5` at `(2, 3, 0)`, spherical joint
/// with `anchor_a = [0, 0, 0]` (anchor-body centre) and
/// `anchor_b = [-2, 0, 0]` (ball-local point 2 m left of its centre), so
/// both anchor world points coincide at `(0, 3, 0)` at spawn and the
/// ball centre orbits the anchor at radius 2.
fn pendulum_world() -> (PhysicsWorld, BodyId, BodyId, JointId) {
    let mut world = PhysicsWorld::new();
    world.spawn_body(&ground_desc()).expect("ground spawns");
    let anchor = world
        .spawn_body(&BodyDesc {
            position: [0.0, 3.0, 0.0],
            kind: BodyKind::Static,
            shape: ColliderShape::Cuboid {
                half_extents: [0.05, 0.05, 0.05],
            },
            ..Default::default()
        })
        .expect("anchor body spawns");
    let ball = world
        .spawn_body(&ball_desc([2.0, 3.0, 0.0], 0.5))
        .expect("ball spawns");
    let joint = world
        .spawn_joint(&joint_desc(
            anchor,
            ball,
            JointKind::Spherical,
            [0.0, 0.0, 0.0],
            [-2.0, 0.0, 0.0],
        ))
        .expect("pendulum joint spawns");
    (world, anchor, ball, joint)
}

fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// (a) Fixed joint welds two falling balls: after landing, the relative
/// offset is still the spawn offset and both rest on the ground.
///
/// Anchor geometry (measured Rapier semantics, load-bearing): a fixed
/// joint locks the two *local frames* together, so the frames must
/// coincide in world space at spawn for a slack-free weld. With ball A
/// at `(0, 3, 0)` and ball B at `(1.5, 3, 0)` that means
/// `anchor_a = [0, 0, 0]` (A's centre) and `anchor_b = [-1.5, 0, 0]`
/// (the point of B coinciding with A's centre). The next test pins
/// what the naive centre-to-centre anchors do instead.
#[test]
fn fixed_joint_pair_falls_and_lands_together() {
    let mut world = PhysicsWorld::new();
    world.spawn_body(&ground_desc()).expect("ground spawns");
    let a = world
        .spawn_body(&ball_desc([0.0, 3.0, 0.0], 0.5))
        .expect("ball A spawns");
    let b = world
        .spawn_body(&ball_desc([1.5, 3.0, 0.0], 0.5))
        .expect("ball B spawns");
    // collide_connected: false here also covers (g): spawn acceptance
    // with contacts between the connected bodies disabled.
    let joint = world
        .spawn_joint(&joint_desc(
            a,
            b,
            JointKind::Fixed,
            [0.0, 0.0, 0.0],
            [-1.5, 0.0, 0.0],
        ))
        .expect("fixed joint spawns");
    assert_eq!(world.joint_count(), 1);
    assert_eq!(joint, JointId(0));

    for _ in 0..120 {
        world.step_fixed();
    }
    let pos_a = world.body_position(a).expect("ball A is live");
    let pos_b = world.body_position(b).expect("ball B is live");
    let relative = [
        pos_b[0] - pos_a[0],
        pos_b[1] - pos_a[1],
        pos_b[2] - pos_a[2],
    ];
    let deviation = [relative[0] - 1.5, relative[1], relative[2]];
    println!(
        "fixed pair: pos_a={pos_a:?} pos_b={pos_b:?} relative={relative:?} deviation={deviation:?}"
    );
    for (axis, dev) in deviation.iter().enumerate() {
        assert!(
            dev.abs() <= 0.05,
            "fixed joint relative offset drifted on axis {axis}: deviation {dev} (relative {relative:?})"
        );
    }
    for (name, pos) in [("A", pos_a), ("B", pos_b)] {
        assert!(
            (pos[1] - (-0.5)).abs() <= 0.06,
            "ball {name} did not ground at y ~= -0.5 +- 0.06, got {}",
            pos[1]
        );
    }
}

/// (a2) Measured semantics tripwire: fixed anchors at *both centres*
/// (`[0, 0, 0]` / `[0, 0, 0]`) weld the frames, not the spawn offset —
/// the solver pulls the centres together until they coincide. Measured
/// on this host: both balls end at `[0.75, -0.50007, 0]` (the spawn
/// midpoint x, grounded), i.e. relative offset `(0, 0, 0)`, deviation
/// `-1.5` on x from the spawn offset. Pinned so an upstream semantics
/// change fails loudly here instead of silently changing welds.
#[test]
fn fixed_joint_centre_anchors_merge_centres() {
    let mut world = PhysicsWorld::new();
    world.spawn_body(&ground_desc()).expect("ground spawns");
    let a = world
        .spawn_body(&ball_desc([0.0, 3.0, 0.0], 0.5))
        .expect("ball A spawns");
    let b = world
        .spawn_body(&ball_desc([1.5, 3.0, 0.0], 0.5))
        .expect("ball B spawns");
    world
        .spawn_joint(&joint_desc(
            a,
            b,
            JointKind::Fixed,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ))
        .expect("fixed joint spawns");
    for _ in 0..120 {
        world.step_fixed();
    }
    let pos_a = world.body_position(a).expect("ball A is live");
    let pos_b = world.body_position(b).expect("ball B is live");
    println!("fixed centre-merge: pos_a={pos_a:?} pos_b={pos_b:?}");
    let gap = distance(pos_a, pos_b);
    assert!(
        gap <= 0.05,
        "centre-anchored fixed joint must merge centres (gap <= 0.05), got gap {gap}"
    );
    for (name, pos) in [("A", pos_a), ("B", pos_b)] {
        assert!(
            (pos[1] - (-0.5)).abs() <= 0.06 && (pos[0] - 0.75).abs() <= 0.06,
            "ball {name} must rest at the merged midpoint ~(0.75, -0.5, 0), got {pos:?}"
        );
    }
}

/// (b) Spherical pendulum: the ball stays ~2 m from the anchor, swings
/// down through the bottom, and crosses to negative x.
#[test]
fn spherical_pendulum_swings_through_bottom() {
    let (mut world, _anchor, ball, joint) = pendulum_world();
    assert_eq!(world.joint_count(), 1);
    assert_eq!(joint, JointId(0));

    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut dist_at_240 = 0.0_f32;
    let mut y_at_240 = 0.0_f32;
    for step in 1..=600 {
        world.step_fixed();
        if step % 60 == 0 {
            let pos = world.body_position(ball).expect("ball is live");
            println!("pendulum step {step}: pos={pos:?}");
            min_x = min_x.min(pos[0]);
            max_x = max_x.max(pos[0]);
        }
        if step == 240 {
            let pos = world.body_position(ball).expect("ball is live");
            dist_at_240 = distance(pos, [0.0, 3.0, 0.0]);
            y_at_240 = pos[1];
        }
    }
    println!("pendulum: dist@240={dist_at_240} y@240={y_at_240} min_x={min_x} max_x={max_x}");
    assert!(
        (dist_at_240 - 2.0).abs() <= 0.1,
        "ball-anchor distance at step 240 must be 2 +- 0.1, got {dist_at_240}"
    );
    assert!(
        y_at_240 < 2.5,
        "ball must have swung down by step 240 (y < 2.5), got {y_at_240}"
    );
    assert!(
        min_x < 0.0 && max_x > 0.0,
        "ball x must change sign over 600 steps (swing through bottom), got min_x={min_x} max_x={max_x}"
    );
}

/// (c) Removing the pendulum joint mid-flight releases the ball to fall
/// freely to the ground.
#[test]
fn removing_joint_mid_flight_releases_ball() {
    let (mut world, _anchor, ball, joint) = pendulum_world();
    for _ in 0..60 {
        world.step_fixed();
    }
    let before = world.body_position(ball).expect("ball is live");
    world.remove_joint(joint).expect("joint removal succeeds");
    assert_eq!(world.joint_count(), 0);
    for _ in 0..120 {
        world.step_fixed();
    }
    let after = world.body_position(ball).expect("ball is live");
    println!("release: before-remove pos={before:?} after-fall pos={after:?}");
    assert!(
        (after[1] - (-0.5)).abs() <= 0.06,
        "released ball must ground at y ~= -0.5 +- 0.06, got {}",
        after[1]
    );
}

/// (d) Despawning a joint endpoint cascades: joint count drops to 0,
/// the joint id is unknown afterwards, and the surviving body keeps
/// simulating.
#[test]
fn despawn_body_cascades_joint_removal() {
    let (mut world, anchor, ball, joint) = pendulum_world();
    assert_eq!(world.joint_count(), 1);
    let ball_before = world.body_position(ball).expect("ball is live");

    world.despawn_body(anchor).expect("anchor despawn succeeds");
    assert_eq!(
        world.joint_count(),
        0,
        "despawn must cascade-remove the attached joint"
    );
    assert!(matches!(
        world.remove_joint(joint),
        Err(PhysicsError::UnknownJoint(id)) if id == joint
    ));

    for _ in 0..30 {
        world.step_fixed();
    }
    let ball_after = world.body_position(ball).expect("ball survives despawn");
    println!("despawn cascade: ball before={ball_before:?} after 30 steps={ball_after:?}");
    assert!(
        ball_after[1] < ball_before[1] - 0.1 && ball_after[1] > -0.5,
        "surviving ball must still be falling (airborne) after cascade, before={ball_before:?} after={ball_after:?}"
    );
    assert_eq!(world.body_count(), 2, "ground + ball remain");
}

/// (e) Joint validation errors, id lifecycle, and count tracking.
#[test]
fn joint_validation_and_unknown_id_errors() {
    let mut world = PhysicsWorld::new();
    let a = world
        .spawn_body(&ball_desc([0.0, 3.0, 0.0], 0.5))
        .expect("ball A spawns");
    let b = world
        .spawn_body(&ball_desc([3.0, 3.0, 0.0], 0.5))
        .expect("ball B spawns");

    // Self-joint: exact documented payload.
    let self_joint = world.spawn_joint(&joint_desc(
        a,
        a,
        JointKind::Fixed,
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ));
    assert!(matches!(
        self_joint,
        Err(PhysicsError::InvalidJoint("body cannot joint to itself"))
    ));
    assert_eq!(world.joint_count(), 0, "failed spawn must not leak a joint");

    // Unknown endpoint bodies, either side.
    let missing = BodyId(999);
    assert!(matches!(
        world.spawn_joint(&joint_desc(
            missing,
            b,
            JointKind::Fixed,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        )),
        Err(PhysicsError::UnknownBody(BodyId(999)))
    ));
    assert!(matches!(
        world.spawn_joint(&joint_desc(
            a,
            missing,
            JointKind::Spherical,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        )),
        Err(PhysicsError::UnknownBody(BodyId(999)))
    ));

    // Non-finite anchors, either side.
    assert!(matches!(
        world.spawn_joint(&joint_desc(
            a,
            b,
            JointKind::Fixed,
            [f32::NAN, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        )),
        Err(PhysicsError::InvalidJoint(_))
    ));
    assert!(matches!(
        world.spawn_joint(&joint_desc(
            a,
            b,
            JointKind::Spherical,
            [0.0, 0.0, 0.0],
            [0.0, f32::INFINITY, 0.0],
        )),
        Err(PhysicsError::InvalidJoint(_))
    ));
    assert_eq!(world.joint_count(), 0, "failed spawns must not leak joints");

    // Happy path + Display + count, remove, double-remove, never reused.
    let first = world
        .spawn_joint(&joint_desc(
            a,
            b,
            JointKind::Fixed,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ))
        .expect("joint spawns");
    assert_eq!(format!("{first}"), format!("JointId({})", first.0));
    assert_eq!(world.joint_count(), 1);
    world.remove_joint(first).expect("first remove succeeds");
    assert_eq!(world.joint_count(), 0);
    assert!(matches!(
        world.remove_joint(first),
        Err(PhysicsError::UnknownJoint(id)) if id == first
    ));
    assert!(matches!(
        world.remove_joint(JointId(999)),
        Err(PhysicsError::UnknownJoint(JointId(999)))
    ));
    let second = world
        .spawn_joint(&joint_desc(
            a,
            b,
            JointKind::Spherical,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ))
        .expect("second joint spawns");
    assert_ne!(
        second, first,
        "removed joint ids must never be reused within a world"
    );
    assert_eq!(world.joint_count(), 1);
}

/// (f) Pendulum determinism: two fresh worlds, 300 steps, final pose
/// and velocity bit-identical (same-host claim only).
#[test]
fn pendulum_replay_bit_identical() {
    fn run() -> ([u32; 3], [u32; 3]) {
        let (mut world, _anchor, ball, _joint) = pendulum_world();
        for _ in 0..300 {
            world.step_fixed();
        }
        (
            world
                .body_position(ball)
                .expect("ball is live")
                .map(f32::to_bits),
            world
                .body_linear_velocity(ball)
                .expect("ball is live")
                .map(f32::to_bits),
        )
    }
    let run_a = run();
    let run_b = run();
    println!("pendulum replay bits A: {run_a:?}");
    assert_eq!(
        run_a, run_b,
        "pendulum replay divergence: fresh worlds must be bit-identical (same host)"
    );
    // Non-triviality: the ball is not still at its spawn pose.
    let final_pos = run_a.0.map(f32::from_bits);
    assert!(
        distance(final_pos, [2.0, 3.0, 0.0]) > 0.5,
        "replay scene must actually move the ball, final pos {final_pos:?}"
    );
}
