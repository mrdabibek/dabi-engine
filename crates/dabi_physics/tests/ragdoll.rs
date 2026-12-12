//! Integration tests for physics-only ragdolls v1
//! (`PhysicsWorld::spawn_ragdoll`, ADR-0009 follow-up), through the
//! `dabi_physics` facade only.
//!
//! Design under test (crate-level Ragdolls section): a tree of
//! dynamic cuboid segment bodies linked by spherical joints whose
//! anchors are the midpoint of the parent→child centre segment
//! (`local_offset / 2` in the parent body, `-local_offset / 2` in
//! the child body), so the anchor world points coincide at spawn.
//! No skeleton/mesh binding, muscle actuation, or joint limits in
//! v1. Tolerances below are measured against Rapier 0.36.1
//! (`enhanced-determinism`) on this host; the `println!` output of
//! each test records the measured values behind them. Determinism
//! claims are same-host only.

use dabi_physics::{
    BodyDesc, BodyKind, ColliderShape, PhysicsError, PhysicsWorld, RagdollBoneDesc, RagdollId,
    RagdollSpec,
};

fn step_n(world: &mut PhysicsWorld, steps: usize) {
    for _ in 0..steps {
        world.step_fixed();
    }
}

/// Static ground whose top face is at `y = 0` (centre `-1`,
/// half-height 1), same pattern as `tests/vehicle.rs`.
fn ground_desc() -> BodyDesc {
    BodyDesc {
        position: [0.0, -1.0, 0.0],
        kind: BodyKind::Static,
        shape: ColliderShape::Cuboid {
            half_extents: [20.0, 1.0, 20.0],
        },
        ..Default::default()
    }
}

fn bone(
    parent: Option<usize>,
    local_offset: [f32; 3],
    half_extents: [f32; 3],
    mass: f32,
) -> RagdollBoneDesc {
    RagdollBoneDesc {
        parent,
        local_offset,
        half_extents,
        mass,
    }
}

/// Vertical 3-bone chain: pelvis (root), thigh, shin. Segment
/// sizes sum to the offsets, so the segments touch end to end and
/// each midpoint anchor sits at the shared face. Lowest point
/// (shin bottom) is `0.98` m below the root centre.
fn chain_spec(root_position: [f32; 3]) -> RagdollSpec {
    RagdollSpec {
        root_position,
        bones: vec![
            bone(None, [0.0, 0.0, 0.0], [0.16, 0.14, 0.11], 12.0),
            bone(Some(0), [0.0, -0.35, 0.0], [0.09, 0.21, 0.09], 6.0),
            bone(Some(1), [0.0, -0.42, 0.0], [0.08, 0.21, 0.08], 4.0),
        ],
        ..Default::default()
    }
}

/// 7-bone tree: pelvis root with a torso/head branch and two leg
/// chains, all segments touching end to end along their offsets.
/// Lowest points (shin bottoms) are `0.98` m below the root centre.
fn tree_spec(root_position: [f32; 3]) -> RagdollSpec {
    RagdollSpec {
        root_position,
        bones: vec![
            bone(None, [0.0, 0.0, 0.0], [0.18, 0.14, 0.12], 12.0), // 0 pelvis
            bone(Some(0), [0.0, 0.40, 0.0], [0.17, 0.26, 0.12], 14.0), // 1 torso
            bone(Some(0), [-0.11, -0.35, 0.0], [0.09, 0.21, 0.09], 6.0), // 2 thigh L
            bone(Some(2), [0.0, -0.42, 0.0], [0.08, 0.21, 0.08], 4.0), // 3 shin L
            bone(Some(0), [0.11, -0.35, 0.0], [0.09, 0.21, 0.09], 6.0), // 4 thigh R
            bone(Some(4), [0.0, -0.42, 0.0], [0.08, 0.21, 0.08], 4.0), // 5 shin R
            bone(Some(1), [0.0, 0.38, 0.0], [0.12, 0.12, 0.12], 5.0), // 6 head
        ],
        ..Default::default()
    }
}

fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn horizontal_distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dz = a[2] - b[2];
    (dx * dx + dz * dz).sqrt()
}

/// Max per-step displacement of any bone over `steps` steps;
/// returns the tracking maximum and leaves the world stepped.
fn max_step_displacement(world: &mut PhysicsWorld, ragdoll: RagdollId, steps: usize) -> f32 {
    let mut previous = world.ragdoll_positions(ragdoll).expect("ragdoll is live");
    let mut max_step = 0.0_f32;
    for _ in 0..steps {
        world.step_fixed();
        let positions = world.ragdoll_positions(ragdoll).expect("ragdoll is live");
        for (prev, now) in previous.iter().zip(&positions) {
            max_step = max_step.max(distance(*prev, *now));
        }
        previous = positions;
    }
    max_step
}

/// (a) Validation: invalid specs spawn nothing and return
/// `InvalidDesc`; unknown ragdoll ids fail loudly on every entry
/// point (mirrors `tests/vehicle.rs` (g)).
#[test]
fn ragdoll_invalid_specs_and_unknown_ids_error() {
    let mut world = PhysicsWorld::new();
    let valid = chain_spec([0.0, 2.0, 0.0]);

    let mut no_bones = valid.clone();
    no_bones.bones.clear();
    let mut two_roots = valid.clone();
    two_roots.bones[1].parent = None;
    let mut self_parent = valid.clone();
    self_parent.bones[1].parent = Some(1);
    let mut forward_parent = valid.clone();
    forward_parent.bones[2].parent = Some(5);
    let mut zero_extent = valid.clone();
    zero_extent.bones[1].half_extents = [0.09, 0.0, 0.09];
    let mut nan_offset = valid.clone();
    nan_offset.bones[2].local_offset = [f32::NAN, -0.42, 0.0];
    let mut nan_root = valid.clone();
    nan_root.root_position = [0.0, f32::INFINITY, 0.0];
    let mut zero_mass = valid.clone();
    zero_mass.bones[0].mass = 0.0;
    let mut nan_mass = valid.clone();
    nan_mass.bones[0].mass = f32::NAN;

    let cases: Vec<(&str, RagdollSpec)> = vec![
        ("no bones", no_bones),
        ("two roots", two_roots),
        ("self parent (parent == index)", self_parent),
        ("forward parent (parent > index)", forward_parent),
        ("zero half-extent", zero_extent),
        ("NaN local_offset", nan_offset),
        ("non-finite root_position", nan_root),
        ("zero mass", zero_mass),
        ("NaN mass", nan_mass),
    ];
    for (name, spec) in &cases {
        let result = world.spawn_ragdoll(spec);
        assert!(
            matches!(result, Err(PhysicsError::InvalidDesc(_))),
            "{name} must be InvalidDesc, got {result:?}"
        );
        assert_eq!(
            world.ragdoll_count(),
            0,
            "{name}: failed spawn leaked a ragdoll"
        );
        assert_eq!(world.body_count(), 0, "{name}: failed spawn leaked a body");
        assert_eq!(
            world.joint_count(),
            0,
            "{name}: failed spawn leaked a joint"
        );
    }

    // Unknown-id errors on every ragdoll entry point.
    let missing = RagdollId(999);
    assert!(matches!(
        world.ragdoll_bodies(missing),
        Err(PhysicsError::UnknownRagdoll(RagdollId(999)))
    ));
    assert!(matches!(
        world.ragdoll_positions(missing),
        Err(PhysicsError::UnknownRagdoll(RagdollId(999)))
    ));
    assert!(matches!(
        world.apply_ragdoll_impulse(missing, 0, [0.0, 1.0, 0.0]),
        Err(PhysicsError::UnknownRagdoll(RagdollId(999)))
    ));
    assert!(matches!(
        world.remove_ragdoll(missing),
        Err(PhysicsError::UnknownRagdoll(RagdollId(999)))
    ));

    // A valid spawn still works after the failures (atomicity).
    let ragdoll = world.spawn_ragdoll(&valid).expect("valid ragdoll spawns");
    assert_eq!(world.ragdoll_count(), 1);
    assert_eq!(world.body_count(), 3);
    assert_eq!(format!("{ragdoll}"), format!("RagdollId({})", ragdoll.0));

    // Impulse argument validation on the live ragdoll.
    assert!(matches!(
        world.apply_ragdoll_impulse(ragdoll, 0, [f32::NAN, 0.0, 0.0]),
        Err(PhysicsError::InvalidDesc(_))
    ));
    assert!(matches!(
        world.apply_ragdoll_impulse(ragdoll, 999, [0.0, 1.0, 0.0]),
        Err(PhysicsError::InvalidDesc(_))
    ));
}

/// (b) Spawn placement: bone counts, ordinary body/joint counts,
/// and rotated-root placement. Root rotation is +90° about Z, so
/// the chain's `-Y` offsets rotate to `+X`:
/// bone centres `(1, 2, 3)`, `(1.35, 2, 3)`, `(1.77, 2, 3)`
/// before any step (measured exactly in the test run).
#[test]
fn ragdoll_spawn_counts_and_rotated_placement() {
    let mut world = PhysicsWorld::new();
    let half_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
    let mut spec = chain_spec([1.0, 2.0, 3.0]);
    spec.root_rotation_xyzw = [0.0, 0.0, half_sqrt2, half_sqrt2];
    let ragdoll = world.spawn_ragdoll(&spec).expect("ragdoll spawns");

    assert_eq!(world.ragdoll_count(), 1);
    assert_eq!(world.body_count(), 3);
    assert_eq!(
        world.joint_count(),
        2,
        "one spherical joint per non-root bone"
    );

    let bodies = world.ragdoll_bodies(ragdoll).expect("ragdoll is live");
    assert_eq!(bodies.len(), 3);
    assert_ne!(bodies[0], bodies[1]);
    assert_ne!(bodies[1], bodies[2]);

    let positions = world.ragdoll_positions(ragdoll).expect("ragdoll is live");
    println!("rotated spawn positions: {positions:?}");
    let expected = [[1.0, 2.0, 3.0], [1.35, 2.0, 3.0], [1.77, 2.0, 3.0]];
    for (index, (got, want)) in positions.iter().zip(&expected).enumerate() {
        for axis in 0..3 {
            assert!(
                (got[axis] - want[axis]).abs() <= 1.0e-4,
                "bone {index} axis {axis}: got {}, want {} (positions {positions:?})",
                got[axis],
                want[axis]
            );
        }
        // Facade bodies agree with the ragdoll shortcut.
        let via_body = world.body_position(bodies[index]).expect("bone is live");
        assert_eq!(*got, via_body, "bone {index} shortcut/body mismatch");
    }
}

/// (c) Settle: the vertical chain dropped from a small height
/// collapses onto flat ground (top `y = 0`) and rests finite with
/// bounded late motion. Measured on this host after 240 steps:
/// centres `y = [0.160, 0.127, 0.084]` (lying flat, lowest centre
/// at the shin's `0.08` half-width), max bone speed `1.2e-6` m/s,
/// max per-step displacement over the last 60 steps `3.3e-8` m.
/// Assertion bands keep wide margins over those values.
#[test]
fn ragdoll_chain_settles_on_flat_ground() {
    let mut world = PhysicsWorld::new();
    world.spawn_body(&ground_desc()).expect("ground spawns");
    let ragdoll = world
        .spawn_ragdoll(&chain_spec([0.0, 1.5, 0.0]))
        .expect("ragdoll spawns");
    step_n(&mut world, 180);
    let late_max_step = max_step_displacement(&mut world, ragdoll, 60);

    let positions = world.ragdoll_positions(ragdoll).expect("ragdoll is live");
    let bodies = world.ragdoll_bodies(ragdoll).expect("ragdoll is live");
    let mut max_speed = 0.0_f32;
    for body in bodies {
        let velocity = world.body_linear_velocity(*body).expect("bone is live");
        assert!(
            velocity.iter().all(|c| c.is_finite()),
            "settled bone velocity must be finite, got {velocity:?} for {body}"
        );
        let speed =
            (velocity[0] * velocity[0] + velocity[1] * velocity[1] + velocity[2] * velocity[2])
                .sqrt();
        max_speed = max_speed.max(speed);
    }
    let min_y = positions.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
    println!(
        "chain settle @240: positions={positions:?} min_y={min_y} max_speed={max_speed} late_max_step={late_max_step}"
    );
    for position in &positions {
        assert!(
            position.iter().all(|c| c.is_finite()),
            "settled bone position must be finite, got {positions:?}"
        );
    }
    assert!(
        min_y > -0.5,
        "no bone centre may tunnel below the ground, min_y = {min_y}"
    );
    assert!(
        min_y < 0.6,
        "chain must be grounded after 240 steps, min_y = {min_y}"
    );
    assert!(
        max_speed < 0.1,
        "settled bones must be slow, max |v| = {max_speed}"
    );
    assert!(
        late_max_step < 0.02,
        "settled bones must barely move per step, late max step = {late_max_step}"
    );
}

/// (d) Tree case: the 7-bone tree dropped upright collapses onto
/// the ground. Assertions are the modest stable ones (finite,
/// grounded, quiet late motion, shins separated) — a free
/// spherical-joint tree has no standing balance to assert.
/// Measured on this host after 240 steps: `min_y = 0.085`,
/// shin-centre horizontal separation `0.704` m (leg centre-line
/// length `0.35 + 0.42 = 0.77` m, so ~0.91× a leg length — the
/// legs splay as the pelvis drops between them), max pairwise
/// bone distance `0.925` m, late max per-step displacement
/// `0.0023` m. Thresholds sit at roughly half the measured
/// separations / an order of magnitude over the measured motion.
#[test]
fn ragdoll_tree_collapses_and_settles() {
    let mut world = PhysicsWorld::new();
    world.spawn_body(&ground_desc()).expect("ground spawns");
    let ragdoll = world
        .spawn_ragdoll(&tree_spec([0.0, 1.6, 0.0]))
        .expect("ragdoll spawns");
    assert_eq!(world.body_count(), 8, "ground + 7 bone bodies");
    assert_eq!(world.joint_count(), 6, "one joint per non-root bone");
    step_n(&mut world, 180);
    let late_max_step = max_step_displacement(&mut world, ragdoll, 60);

    let positions = world.ragdoll_positions(ragdoll).expect("ragdoll is live");
    let min_y = positions.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
    let shin3d = distance(positions[3], positions[5]);
    let shin_horizontal = horizontal_distance(positions[3], positions[5]);
    let mut spread = 0.0_f32;
    for a in &positions {
        for b in &positions {
            spread = spread.max(distance(*a, *b));
        }
    }
    println!(
        "tree settle @240: positions={positions:?} min_y={min_y} shin3d={shin3d} shin_horizontal={shin_horizontal} spread={spread} late_max_step={late_max_step}"
    );
    for position in &positions {
        assert!(
            position.iter().all(|c| c.is_finite()),
            "settled bone position must be finite, got {positions:?}"
        );
    }
    assert!(
        min_y > -0.5 && min_y < 0.6,
        "tree must rest on the ground without tunnelling, min_y = {min_y}"
    );
    assert!(
        late_max_step < 0.02,
        "settled bones must barely move per step, late max step = {late_max_step}"
    );
    assert!(
        spread > 0.7,
        "collapsed tree must still sprawl (max pairwise bone distance > 0.7), got {spread}"
    );
    assert!(
        shin_horizontal > 0.35,
        "shin bones must splay apart horizontally (> 0.35, measured 0.704), got {shin_horizontal}"
    );
}

/// (e) Impulse response: after settling, an upward centre impulse
/// on the end bone (shin, bone 2, mass 4 kg) lifts that bone
/// promptly while the root moves comparatively little; the chain
/// then settles finite again. Measured on this host: max end-bone
/// rise `0.478` m within 30 steps, root `y` at max rise unchanged
/// to `1.5e-6` m, root displacement at 30 steps `0.012` m
/// (the impulse whips the shin up around the thigh joint while
/// the grounded pelvis/thigh barely respond in the first 0.5 s).
#[test]
fn ragdoll_impulse_lifts_end_bone_and_resettles() {
    let mut world = PhysicsWorld::new();
    world.spawn_body(&ground_desc()).expect("ground spawns");
    let ragdoll = world
        .spawn_ragdoll(&chain_spec([0.0, 1.5, 0.0]))
        .expect("ragdoll spawns");
    step_n(&mut world, 240);

    let settled = world.ragdoll_positions(ragdoll).expect("ragdoll is live");
    let root_before = settled[0];
    let end_before = settled[2];

    // 20 kg·m/s upward on the 4 kg shin (~5 m/s if unconstrained).
    world
        .apply_ragdoll_impulse(ragdoll, 2, [0.0, 20.0, 0.0])
        .expect("impulse applies");

    let mut max_end_rise = 0.0_f32;
    let mut root_y_at_max_rise = root_before[1];
    for _ in 0..30 {
        world.step_fixed();
        let positions = world.ragdoll_positions(ragdoll).expect("ragdoll is live");
        let rise = positions[2][1] - end_before[1];
        if rise > max_end_rise {
            max_end_rise = rise;
            root_y_at_max_rise = positions[0][1];
        }
    }
    let after = world.ragdoll_positions(ragdoll).expect("ragdoll is live");
    let root_move = distance(after[0], root_before);
    println!(
        "impulse: settled={settled:?} max_end_rise(30 steps)={max_end_rise} root_y_at_max_rise={root_y_at_max_rise} root_move@30={root_move} positions@30={after:?}"
    );
    assert!(
        max_end_rise > 0.25,
        "end bone must rise > 0.25 m within 30 steps of the impulse (measured 0.478), got {max_end_rise}"
    );
    assert!(
        (root_y_at_max_rise - root_before[1]).abs() < max_end_rise,
        "root must move comparatively less than the end bone at max rise (root_y {} vs before {}, rise {})",
        root_y_at_max_rise,
        root_before[1],
        max_end_rise
    );

    step_n(&mut world, 240);
    let resettled = world.ragdoll_positions(ragdoll).expect("ragdoll is live");
    let min_y = resettled.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
    println!("impulse resettle @+240: positions={resettled:?} min_y={min_y}");
    for position in &resettled {
        assert!(
            position.iter().all(|c| c.is_finite()),
            "resettled bone position must be finite, got {resettled:?}"
        );
    }
    assert!(
        min_y > -0.5 && min_y < 0.6,
        "chain must resettle on the ground, min_y = {min_y}"
    );
}

/// (f) Removal lifecycle: `remove_ragdoll` despawns every bone and
/// joint; separately, despawning the root bone cascades the
/// ragdoll record away while surviving bones keep simulating
/// (mirrors the vehicle chassis cascade in `tests/vehicle.rs`).
#[test]
fn ragdoll_remove_and_root_despawn_cascade() {
    let mut world = PhysicsWorld::new();
    world.spawn_body(&ground_desc()).expect("ground spawns");
    let ragdoll = world
        .spawn_ragdoll(&tree_spec([0.0, 1.6, 0.0]))
        .expect("ragdoll spawns");
    let bodies = world
        .ragdoll_bodies(ragdoll)
        .expect("ragdoll is live")
        .to_vec();
    assert_eq!(world.body_count(), 8);
    assert_eq!(world.joint_count(), 6);

    world.remove_ragdoll(ragdoll).expect("remove succeeds");
    assert_eq!(world.ragdoll_count(), 0);
    assert_eq!(world.body_count(), 1, "only the ground remains");
    assert_eq!(world.joint_count(), 0);
    assert!(matches!(
        world.ragdoll_positions(ragdoll),
        Err(PhysicsError::UnknownRagdoll(id)) if id == ragdoll
    ));
    assert!(matches!(
        world.ragdoll_bodies(ragdoll),
        Err(PhysicsError::UnknownRagdoll(id)) if id == ragdoll
    ));
    assert!(matches!(
        world.remove_ragdoll(ragdoll),
        Err(PhysicsError::UnknownRagdoll(id)) if id == ragdoll
    ));
    for body in &bodies {
        assert!(matches!(
            world.body_position(*body),
            Err(PhysicsError::UnknownBody(id)) if id == *body
        ));
    }

    // Ids are never reused; root despawn cascades the record.
    let second = world
        .spawn_ragdoll(&tree_spec([0.0, 1.6, 0.0]))
        .expect("second ragdoll spawns");
    assert_ne!(second, ragdoll, "ragdoll ids must never be reused");
    let second_bodies = world
        .ragdoll_bodies(second)
        .expect("ragdoll is live")
        .to_vec();
    let root_body = second_bodies[0];
    world
        .despawn_body(root_body)
        .expect("root despawn succeeds");
    assert_eq!(
        world.ragdoll_count(),
        0,
        "root despawn must cascade the record"
    );
    assert_eq!(world.body_count(), 7, "ground + 6 surviving bone bodies");
    assert_eq!(
        world.joint_count(),
        3,
        "pelvis joints (torso, thigh L, thigh R) cascade; shin/head joints survive"
    );
    assert!(matches!(
        world.ragdoll_positions(second),
        Err(PhysicsError::UnknownRagdoll(id)) if id == second
    ));
    assert!(matches!(
        world.body_position(root_body),
        Err(PhysicsError::UnknownBody(id)) if id == root_body
    ));
    // Surviving bones are ordinary live bodies and keep simulating.
    let survivor = second_bodies[3];
    assert!(world.body_position(survivor).is_ok());
    step_n(&mut world, 30);
    let survivor_pos = world.body_position(survivor).expect("survivor still live");
    assert!(
        survivor_pos.iter().all(|c| c.is_finite()),
        "surviving bone must stay finite after cascade, got {survivor_pos:?}"
    );
}

/// (g) Same-host determinism: identical spec + settle + impulse
/// script in two fresh worlds reproduces bit-identical bone
/// positions.
#[test]
fn ragdoll_replay_bit_identical() {
    fn run() -> Vec<[u32; 3]> {
        let mut world = PhysicsWorld::new();
        world.spawn_body(&ground_desc()).expect("ground spawns");
        let ragdoll = world
            .spawn_ragdoll(&chain_spec([0.0, 1.5, 0.0]))
            .expect("ragdoll spawns");
        step_n(&mut world, 240);
        world
            .apply_ragdoll_impulse(ragdoll, 2, [0.0, 20.0, 0.0])
            .expect("impulse applies");
        step_n(&mut world, 120);
        world
            .ragdoll_positions(ragdoll)
            .expect("ragdoll is live")
            .iter()
            .map(|p| p.map(f32::to_bits))
            .collect()
    }
    let run_a = run();
    let run_b = run();
    println!("ragdoll replay bits A: {run_a:?}");
    assert_eq!(
        run_a, run_b,
        "fresh worlds with identical ragdoll inputs must be bit-identical (same host)"
    );
    // Non-triviality: the chain actually left its spawn pose.
    let final_root = run_a[0].map(f32::from_bits);
    assert!(
        distance(final_root, [0.0, 1.5, 0.0]) > 0.5,
        "replay scene must move the root from spawn, final root {final_root:?}"
    );
}
