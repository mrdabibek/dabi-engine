//! Integration tests for the static heightfield collider slice
//! (`PhysicsWorld::spawn_heightfield`, ADR-0009 follow-up).
//!
//! The orientation mapping pinned here is the facade contract from
//! `crates/dabi_physics/src/lib.rs` (row -> Z, col -> X, height ->
//! Y multiplied by `scale[1]`), verified against the parry3d 0.31.1
//! sources cited there and against the `dabi_render` terrain
//! convention (vertex `(col, row)` at `x = (col/res - 0.5)*size`,
//! `z = (row/res - 0.5)*size`). Measured settle/roll outcomes are
//! recorded in each test's comment; determinism claims are
//! same-host only.

use dabi_ecs::World as EcsWorld;
use dabi_math::{Quat, Transform3, Vec3};
use dabi_physics::{
    BodyDesc, BodyId, ColliderShape, HeightfieldDesc, PhysicsBody, PhysicsError, PhysicsWorld,
};

fn bits3(values: [f32; 3]) -> [u32; 3] {
    values.map(f32::to_bits)
}

fn ball_desc(position: [f32; 3], radius: f32) -> BodyDesc {
    BodyDesc {
        position,
        shape: ColliderShape::Ball { radius },
        ..Default::default()
    }
}

fn step_n(world: &mut PhysicsWorld, steps: usize) {
    for _ in 0..steps {
        world.step_fixed();
    }
}

/// Flat 5x5 grid, all heights 0, centred at the origin.
fn flat_desc() -> HeightfieldDesc {
    HeightfieldDesc {
        heights: vec![0.0; 25],
        rows: 5,
        cols: 5,
        scale: [10.0, 1.0, 10.0],
        position: [0.0, 0.0, 0.0],
        rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
    }
}

/// Ramp rising only along +X: every row is `0, 0.25, ..., 2.0` by
/// column (9 cols). Surface height at world `x` (identity pose,
/// `scale = [20, 1, 10]`) is `2 * (x/20 + 0.5) = x/10 + 1`.
fn ramp_along_x_desc() -> HeightfieldDesc {
    let by_col = [0.0_f32, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0];
    let mut heights = Vec::with_capacity(5 * 9);
    for _row in 0..5 {
        heights.extend_from_slice(&by_col);
    }
    HeightfieldDesc {
        heights,
        rows: 5,
        cols: 9,
        scale: [20.0, 1.0, 10.0],
        position: [0.0, 0.0, 0.0],
        rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
    }
}

/// Ramp rising only along +Z: height depends only on the row
/// (9 rows, `0, 0.25, ..., 2.0`), flat along X. Surface height at
/// world `z` (identity pose, `scale = [10, 1, 20]`) is
/// `2 * (z/20 + 0.5) = z/10 + 1`.
fn ramp_along_z_desc() -> HeightfieldDesc {
    let by_row = [0.0_f32, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0];
    let mut heights = Vec::with_capacity(9 * 5);
    for &row_height in &by_row {
        heights.extend_from_slice(&[row_height; 5]);
    }
    HeightfieldDesc {
        heights,
        rows: 9,
        cols: 5,
        scale: [10.0, 1.0, 20.0],
        position: [0.0, 0.0, 0.0],
        rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
    }
}

/// (a) Flat heightfield (5x5, all zero, scale `[10, 1, 10]` at
/// `y = 0`): a ball dropped from `y = 3` (r = 0.5) settles on the
/// surface plane at centre height ~= radius, with negligible
/// horizontal drift. Measured on this host after 180 steps:
/// `position = [0.0, 0.49993005, 0.0]`, velocity exactly zero
/// (sleeping).
#[test]
fn flat_heightfield_ball_settles_at_radius_height() {
    let mut world = PhysicsWorld::new();
    let terrain = world
        .spawn_heightfield(&flat_desc())
        .expect("flat heightfield spawns");
    assert_eq!(world.body_count(), 1);
    let ball = world
        .spawn_body(&ball_desc([0.0, 3.0, 0.0], 0.5))
        .expect("ball spawns");
    step_n(&mut world, 180);

    let position = world.body_position(ball).expect("ball is live");
    let velocity = world.body_linear_velocity(ball).expect("ball is live");
    println!("flat settle: position={position:?} velocity={velocity:?}");
    assert!(
        (position[1] - 0.5).abs() <= 0.06,
        "ball centre must settle at y ~= 0.5 +- 0.06 (radius above the y=0 plane), got {}",
        position[1]
    );
    assert!(
        position[0].abs() < 0.05 && position[2].abs() < 0.05,
        "ball must not drift horizontally on a flat field, got {position:?}"
    );
    assert!(
        velocity[1].abs() < 0.5,
        "ball still moving vertically at settle, vy = {}",
        velocity[1]
    );
    // The static terrain body itself never moves.
    assert_eq!(
        bits3(world.body_position(terrain).expect("terrain is live")),
        bits3([0.0, 0.0, 0.0])
    );
}

/// (b) Slope along X: heights ramp `0 -> 2` with the column index
/// only (`scale[1] = 1`, so grid heights are world heights). A ball
/// released above the high (+X) side rolls downhill toward -X:
/// after 300 steps it is metres downhill of its start and still on
/// the field (`y > 0`). Measured on this host: start
/// `[4.0, 2.4, 0.0]` -> `[-4.5503116, 1.0456387, 0.027098486]`
/// (surface at that x is `y = 0.545`, centre = surface + radius),
/// velocity `[-3.388, -0.420, 0.083]`.
#[test]
fn slope_along_x_ball_rolls_downhill_minus_x() {
    let mut world = PhysicsWorld::new();
    world
        .spawn_heightfield(&ramp_along_x_desc())
        .expect("x-ramp heightfield spawns");
    // Surface at x = 4 is y = 1.4; release the centre 1.0 m above it.
    let start = [4.0_f32, 2.4_f32, 0.0_f32];
    let ball = world
        .spawn_body(&ball_desc(start, 0.5))
        .expect("ball spawns");
    step_n(&mut world, 300);

    let position = world.body_position(ball).expect("ball is live");
    let velocity = world.body_linear_velocity(ball).expect("ball is live");
    println!("x-slope roll: start={start:?} position={position:?} velocity={velocity:?}");
    assert!(
        position[0] < start[0] - 1.0,
        "ball must roll downhill (-X) by more than 1 m in 300 steps, got x {} from {}",
        position[0],
        start[0]
    );
    assert!(
        position[1] > 0.0,
        "ball must still be on the heightfield (y > 0), got {}",
        position[1]
    );
    assert!(
        position[2].abs() < 0.5,
        "x-ramp is flat along Z, ball must not drift sideways in z, got {}",
        position[2]
    );
}

/// (c) Orientation pin: heights ramp along ROWS only (flat along
/// columns). Under the documented mapping (row -> Z) the high side
/// is +Z and the ball rolls along -Z. If the facade transposed the
/// grid, this same ramp would slope along X instead and the ball
/// would roll in -X with `z` unmoved — this test is the spec that
/// forbids that. Measured on this host: start
/// `[0.0, 2.4, 4.0]` -> `[0.056819208, 1.0456873, -4.5498714]`,
/// the mirror image of the X-ramp outcome above, confirming the
/// row axis maps to Z (and not to X).
#[test]
fn slope_along_rows_ball_rolls_downhill_minus_z() {
    let mut world = PhysicsWorld::new();
    world
        .spawn_heightfield(&ramp_along_z_desc())
        .expect("row-ramp heightfield spawns");
    // Surface at z = 4 is y = 1.4; release the centre 1.0 m above it.
    let start = [0.0_f32, 2.4_f32, 4.0_f32];
    let ball = world
        .spawn_body(&ball_desc(start, 0.5))
        .expect("ball spawns");
    step_n(&mut world, 300);

    let position = world.body_position(ball).expect("ball is live");
    let velocity = world.body_linear_velocity(ball).expect("ball is live");
    println!("row-slope roll: start={start:?} position={position:?} velocity={velocity:?}");
    assert!(
        position[2] < start[2] - 1.0,
        "row ramp must slope along Z: ball must roll toward -Z by > 1 m, got z {} from {}",
        position[2],
        start[2]
    );
    assert!(
        position[1] > 0.0,
        "ball must still be on the heightfield (y > 0), got {}",
        position[1]
    );
    assert!(
        position[0].abs() < 0.5,
        "row ramp is flat along X, ball must not drift sideways in x, got {}",
        position[0]
    );
}

/// Scale semantics pin: `scale[1]` multiplies the grid heights
/// (Parry scales assembled vertices componentwise). A flat grid of
/// height `1.0` with `scale = [10, 2, 10]` is a plane at world
/// `y = 2`, so the ball settles at `y ~= 2.5` (measured
/// `y = 2.4999294` after 180 steps on this host).
#[test]
fn scale_y_multiplies_grid_heights() {
    let mut world = PhysicsWorld::new();
    let desc = HeightfieldDesc {
        heights: vec![1.0; 25],
        rows: 5,
        cols: 5,
        scale: [10.0, 2.0, 10.0],
        ..Default::default()
    };
    world
        .spawn_heightfield(&desc)
        .expect("scaled heightfield spawns");
    let ball = world
        .spawn_body(&ball_desc([0.0, 5.0, 0.0], 0.5))
        .expect("ball spawns");
    step_n(&mut world, 180);

    let position = world.body_position(ball).expect("ball is live");
    println!("scale_y settle: position={position:?}");
    assert!(
        (position[1] - 2.5).abs() <= 0.06,
        "surface must be at y = 1.0 * scale_y(2) = 2, centre ~= 2.5 +- 0.06, got {}",
        position[1]
    );
}

/// (d) Validation: every documented failure path returns
/// `InvalidDesc` and spawns nothing; a valid spawn then despawns
/// cleanly (count goes 0 -> 1 -> 0, second despawn errors).
#[test]
fn invalid_heightfield_descriptions_error_and_despawn_lifecycle() {
    let mut world = PhysicsWorld::new();
    let valid = flat_desc();

    let mut mismatch = valid.clone();
    mismatch.heights = vec![0.0; 24];
    let mut one_row = valid.clone();
    one_row.rows = 1;
    one_row.heights = vec![0.0; 5];
    let mut one_col = valid.clone();
    one_col.cols = 1;
    one_col.heights = vec![0.0; 5];
    let mut nan_height = valid.clone();
    nan_height.heights[7] = f32::NAN;
    let mut infinite_height = valid.clone();
    infinite_height.heights[0] = f32::INFINITY;
    let mut zero_scale = valid.clone();
    zero_scale.scale = [0.0, 1.0, 10.0];
    let mut negative_scale = valid.clone();
    negative_scale.scale = [10.0, -1.0, 10.0];
    let mut nan_scale = valid.clone();
    nan_scale.scale = [10.0, 1.0, f32::NAN];
    let mut nan_position = valid.clone();
    nan_position.position = [0.0, f32::NAN, 0.0];
    let mut zero_quat = valid.clone();
    zero_quat.rotation_xyzw = [0.0, 0.0, 0.0, 0.0];

    let cases: [(&str, HeightfieldDesc); 10] = [
        ("length mismatch", mismatch),
        ("rows < 2", one_row),
        ("cols < 2", one_col),
        ("NaN height", nan_height),
        ("infinite height", infinite_height),
        ("zero scale component", zero_scale),
        ("negative scale component", negative_scale),
        ("NaN scale component", nan_scale),
        ("NaN position", nan_position),
        ("zero quaternion", zero_quat),
    ];
    for (name, desc) in &cases {
        let result = world.spawn_heightfield(desc);
        assert!(
            matches!(result, Err(PhysicsError::InvalidDesc(_))),
            "{name} must be InvalidDesc, got {result:?}"
        );
        assert_eq!(world.body_count(), 0, "{name}: failed spawn leaked a body");
    }

    // Default desc is valid by construction and round-trips despawn.
    let default_id = world
        .spawn_heightfield(&HeightfieldDesc::default())
        .expect("default heightfield spawns");
    assert_eq!(world.body_count(), 1);
    world.despawn_body(default_id).expect("despawn succeeds");
    assert_eq!(world.body_count(), 0);
    assert!(matches!(
        world.despawn_body(default_id),
        Err(PhysicsError::UnknownBody(id)) if id == default_id
    ));

    let terrain = world
        .spawn_heightfield(&valid)
        .expect("valid heightfield spawns");
    assert_eq!(world.body_count(), 1);
    world.despawn_body(terrain).expect("despawn succeeds");
    assert_eq!(world.body_count(), 0);
    assert!(matches!(
        world.body_position(terrain),
        Err(PhysicsError::UnknownBody(id)) if id == terrain
    ));
}

/// (e) Same-host determinism: the flat drop run twice in fresh
/// worlds reproduces bit-identical final poses and velocities.
fn flat_drop_scene_bits() -> ([u32; 3], [u32; 3]) {
    let mut world = PhysicsWorld::new();
    world
        .spawn_heightfield(&flat_desc())
        .expect("flat heightfield spawns");
    let ball = world
        .spawn_body(&ball_desc([0.0, 3.0, 0.0], 0.5))
        .expect("ball spawns");
    step_n(&mut world, 180);
    (
        bits3(world.body_position(ball).expect("ball is live")),
        bits3(world.body_linear_velocity(ball).expect("ball is live")),
    )
}

#[test]
fn flat_drop_twice_is_bit_identical() {
    let run_a = flat_drop_scene_bits();
    let run_b = flat_drop_scene_bits();
    assert_eq!(
        run_a, run_b,
        "fresh worlds with identical inputs must be bit-identical (same host)"
    );
}

/// (f) ECS sync: a heightfield body id works with the `PhysicsBody`
/// component like any other body; after stepping and syncing, the
/// entity's `Transform3` carries the static pose verbatim (position
/// bits unchanged, rotation is the normalized spawn quaternion).
#[test]
fn heightfield_body_syncs_to_ecs_static_pose_unchanged() {
    let mut physics = PhysicsWorld::new();
    let desc = HeightfieldDesc {
        position: [1.0, 0.5, -2.0],
        // Non-unit on purpose: spawn normalizes (2, 2) -> (sqrt(.5), sqrt(.5)).
        rotation_xyzw: [0.0, 2.0, 0.0, 2.0],
        ..flat_desc()
    };
    let terrain: BodyId = physics
        .spawn_heightfield(&desc)
        .expect("heightfield spawns");
    let ball = physics
        .spawn_body(&ball_desc([1.0, 3.0, -2.0], 0.5))
        .expect("ball spawns");

    let mut ecs = EcsWorld::new();
    let entity = ecs.spawn();
    ecs.insert(
        entity,
        Transform3 {
            translation: Vec3::new(9.0, 9.0, 9.0),
            rotation: Quat::IDENTITY,
            scale: Vec3::new(2.0, 3.0, 4.0),
        },
    )
    .expect("transform inserts");
    ecs.insert(entity, PhysicsBody { id: terrain })
        .expect("physics body inserts");

    step_n(&mut physics, 120);
    physics.sync_to_ecs(&mut ecs);

    let transform = ecs
        .get::<Transform3>(entity)
        .expect("transform still present");
    println!(
        "ecs heightfield sync: translation={:?} rotation={:?}",
        transform.translation, transform.rotation
    );
    assert_eq!(
        bits3(transform.translation.to_array()),
        bits3(desc.position),
        "sync must write the static terrain position verbatim"
    );
    assert_eq!(
        bits3(physics.body_position(terrain).expect("terrain is live")),
        bits3(desc.position),
        "stepped static terrain pose must be unchanged"
    );
    let expected_y = 0.5_f32.sqrt();
    assert!(
        transform.rotation.y.abs() > 0.0
            && (transform.rotation.y - expected_y).abs() <= 1e-4
            && (transform.rotation.w - expected_y).abs() <= 1e-4
            && transform.rotation.x.abs() <= 1e-4
            && transform.rotation.z.abs() <= 1e-4,
        "sync must write the normalized spawn rotation, got {:?}",
        transform.rotation
    );
    assert_eq!(
        bits3(transform.scale.to_array()),
        bits3([2.0, 3.0, 4.0]),
        "scale must be preserved verbatim by sync"
    );
    // Sanity: the ball really landed on the (rotated, flat) terrain:
    // identity-height plane at the body position height y = 0.5.
    let ball_position = physics.body_position(ball).expect("ball is live");
    assert!(
        (ball_position[1] - 1.0).abs() <= 0.15,
        "ball should rest on the heightfield plane at y = 0.5 + r = 1.0, got {ball_position:?}"
    );

    // The rotation getter agrees with the synced transform.
    let rotation = physics
        .body_rotation_xyzw(terrain)
        .expect("terrain is live");
    assert!(
        (rotation[1] - expected_y).abs() <= 1e-4
            && (rotation[3] - expected_y).abs() <= 1e-4
            && rotation[0].abs() <= 1e-4
            && rotation[2].abs() <= 1e-4,
        "body_rotation_xyzw must report the normalized spawn rotation, got {rotation:?}"
    );
}
