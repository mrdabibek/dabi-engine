//! Integration tests for the `dabi_physics` facade (ADR-0009 slice 1).
//!
//! Values pinned here were measured against Rapier 0.36.1 with the
//! `enhanced-determinism` feature on this host (see test comments);
//! the probe scene in `docs/research/rapier-physics-probe.md` settled
//! the same way (`y = -0.500070`). Determinism claims are same-host
//! only.

use dabi_ecs::World as EcsWorld;
use dabi_math::{Quat, Transform3, Vec3};
use dabi_physics::{
    BodyDesc, BodyId, BodyKind, ColliderShape, PhysicsBody, PhysicsError, PhysicsWorld,
};

/// Fixed ground whose top face is at `y = -1` (centre `-2`, half-height 1).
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

fn ball_desc(position: [f32; 3], radius: f32, linear_velocity: [f32; 3]) -> BodyDesc {
    BodyDesc {
        position,
        shape: ColliderShape::Ball { radius },
        linear_velocity,
        ..Default::default()
    }
}

fn bits3(values: [f32; 3]) -> [u32; 3] {
    values.map(f32::to_bits)
}

/// (a) Cuboid drop via the facade: static ground + falling ball settles
/// on the ground top (`y = -1`) plus radius (`0.5`).
/// Probe anchor: final `y = -0.500070`, `vy = 0`; through the facade
/// measured `position = [0.0, -0.5000699, 0.0]`, `velocity = [0, 0, 0]`.
#[test]
fn cuboid_drop_settles_on_static_ground() {
    let mut world = PhysicsWorld::new();
    world.spawn_body(&ground_desc()).expect("ground spawns");
    let ball = world
        .spawn_body(&ball_desc([0.0, 5.0, 0.0], 0.5, [0.0, 0.0, 0.0]))
        .expect("ball spawns");
    for _ in 0..120 {
        world.step_fixed();
    }
    let position = world.body_position(ball).expect("ball is live");
    let velocity = world.body_linear_velocity(ball).expect("ball is live");
    println!("drop settle: position={position:?} velocity={velocity:?}");
    assert!(
        (position[1] - (-0.5)).abs() <= 0.15,
        "ball did not settle at y ~= -0.5 +- 0.15, got {}",
        position[1]
    );
    assert!(
        position[2].abs() <= 1e-4,
        "ball drifted in z, got {}",
        position[2]
    );
    assert!(
        velocity[1].abs() < 0.5,
        "ball still moving vertically at settle, vy = {}",
        velocity[1]
    );
}

/// (b) ECS sync roundtrip: spawn from an entity transform, step, sync
/// back; `Transform3` pose follows Rapier, `scale` is preserved
/// verbatim, and the changed tick is stamped at the current tick.
#[test]
fn ecs_sync_roundtrip_updates_transform_and_stamps_tick() {
    let mut physics = PhysicsWorld::new();
    physics.spawn_body(&ground_desc()).expect("ground spawns");

    let mut ecs = EcsWorld::new();
    let entity = ecs.spawn();
    let scale = Vec3::new(2.0, 3.0, 4.0);
    ecs.insert(
        entity,
        Transform3 {
            translation: Vec3::new(0.0, 5.0, 0.0),
            rotation: Quat::IDENTITY,
            scale,
        },
    )
    .expect("transform inserts");

    let ball = physics
        .spawn_body(&ball_desc([0.0, 5.0, 0.0], 0.5, [0.0, 0.0, 0.0]))
        .expect("ball spawns");
    ecs.insert(entity, PhysicsBody { id: ball })
        .expect("physics body inserts");

    // Move the tick past the insert stamps so was_changed can only be
    // satisfied by the sync itself (for_each2_mut stamps current tick).
    ecs.advance_tick();
    let tick = ecs.tick();

    for _ in 0..120 {
        physics.step_fixed();
    }
    physics.sync_to_ecs(&mut ecs);

    let transform = ecs
        .get::<Transform3>(entity)
        .expect("transform still present");
    println!("ecs sync: translation={:?}", transform.translation);
    assert!(
        (transform.translation.y - (-0.5)).abs() <= 0.15,
        "synced y ~= -0.5 +- 0.15 expected, got {}",
        transform.translation.y
    );
    assert!(
        transform.translation.z.abs() <= 1e-4,
        "synced z drifted, got {}",
        transform.translation.z
    );
    assert_eq!(
        bits3(transform.scale.to_array()),
        bits3([2.0, 3.0, 4.0]),
        "scale must be preserved verbatim by sync"
    );
    assert!(
        transform.rotation.x.abs() <= 1e-4
            && transform.rotation.y.abs() <= 1e-4
            && transform.rotation.z.abs() <= 1e-4
            && (transform.rotation.w - 1.0).abs() <= 1e-4,
        "straight fall keeps identity rotation, got {:?}",
        transform.rotation
    );
    assert!(
        ecs.was_changed::<Transform3>(entity, tick),
        "sync must stamp Transform3 changed at current tick {tick}"
    );
    assert!(
        !ecs.was_changed::<Transform3>(entity, 0),
        "changed stamp must move off the insert tick 0"
    );
}

/// Runs the multi-body awake replay scene once and returns final
/// (position, velocity) bit patterns for its three balls, in spawn
/// order. Balls start at staggered heights with different horizontal
/// velocities, so they fall, land, and collide awake — deliberately
/// stronger than the probe's single sleeping ball.
fn replay_scene_bits() -> Vec<[u32; 6]> {
    let mut world = PhysicsWorld::new();
    world.spawn_body(&ground_desc()).expect("ground spawns");
    let balls = [
        ball_desc([-3.0, 4.0, 0.0], 0.5, [3.0, 0.0, 0.4]),
        ball_desc([0.0, 6.0, 0.5], 0.5, [-2.0, 0.0, -0.3]),
        ball_desc([3.0, 8.0, -0.5], 0.5, [1.0, 0.0, -0.6]),
    ];
    let ids: Vec<BodyId> = balls
        .iter()
        .map(|desc| world.spawn_body(desc).expect("ball spawns"))
        .collect();
    for _ in 0..180 {
        world.step_fixed();
    }
    let mut bits = Vec::with_capacity(ids.len());
    for (index, id) in ids.iter().enumerate() {
        let position = world.body_position(*id).expect("ball is live");
        let velocity = world.body_linear_velocity(*id).expect("ball is live");
        println!("replay ball {index}: position={position:?} velocity={velocity:?}");
        let mut entry = [0_u32; 6];
        entry[..3].copy_from_slice(&bits3(position));
        entry[3..].copy_from_slice(&bits3(velocity));
        bits.push(entry);
    }
    bits
}

/// (c) Same-host replay determinism: two fresh facade worlds with
/// identical inputs produce bit-identical final poses+velocities
/// over all components.
#[test]
fn awake_replay_determinism_bit_identical() {
    let run_a = replay_scene_bits();
    let run_b = replay_scene_bits();
    assert_eq!(
        run_a, run_b,
        "replay divergence: fresh worlds must be bit-identical (same host)"
    );
    // Non-triviality: every ball actually fell from its spawn height.
    let spawn_heights = [4.0_f32, 6.0, 8.0];
    for (index, entry) in run_a.iter().enumerate() {
        let final_y = f32::from_bits(entry[1]);
        assert!(
            final_y < spawn_heights[index] - 0.1,
            "ball {index} never fell: final y {final_y} vs spawn {}",
            spawn_heights[index]
        );
    }
    // Awake at capture (not a sleeping-ball replay): measured final
    // velocities were vx ~= +2.07, -1.42, +0.71 m/s for balls 0/1/2.
    let any_awake = run_a.iter().any(|entry| {
        let vx = f32::from_bits(entry[3]);
        let vy = f32::from_bits(entry[4]);
        let vz = f32::from_bits(entry[5]);
        vx * vx + vy * vy + vz * vz > 0.01
    });
    assert!(any_awake, "replay scene must still be awake at step 180");
    println!("replay bits run A: {run_a:?}");
}

/// Builds the CCD tunnel scene: gravity-free world, thin static wall
/// at `x = 0` (half-extents `[0.05, 5, 5]`), one fast ball
/// (`r = 0.1`, `vx = +120 m/s` from `x = -5`) with the given CCD flag,
/// stepped for one simulated second (60 fixed steps).
///
/// Mechanism (measured in Rapier 0.36.1 sources): the default CCD
/// tier auto-sweeps fast dynamic bodies against fixed colliders even
/// with `ccd_enabled = false`; only the world-global
/// `max_ccd_substeps = 0` disables CCD entirely. The facade maps
/// `ccd: false` (no CCD body in the world) to that global off state
/// and `ccd: true` to gate-on plus the bullet upgrade, so the two
/// variants below must differ exactly as asserted.
fn ccd_tunnel_final_x(ccd: bool) -> f32 {
    let mut world = PhysicsWorld::with_gravity(0.0);
    world
        .spawn_body(&BodyDesc {
            position: [0.0, 0.0, 0.0],
            kind: BodyKind::Static,
            shape: ColliderShape::Cuboid {
                half_extents: [0.05, 5.0, 5.0],
            },
            ..Default::default()
        })
        .expect("wall spawns");
    let ball = world
        .spawn_body(&BodyDesc {
            position: [-5.0, 0.0, 0.0],
            shape: ColliderShape::Ball { radius: 0.1 },
            linear_velocity: [120.0, 0.0, 0.0],
            ccd,
            ..Default::default()
        })
        .expect("ball spawns");
    for _ in 0..60 {
        world.step_fixed();
    }
    let x = world.body_position(ball).expect("ball is live")[0];
    println!("ccd tunnel (ccd={ccd}): final x = {x}");
    x
}

/// (d, off) With `ccd: false` the fast ball tunnels through the thin
/// wall. Measured on this host: final `x = 115.0` exactly
/// (unimpeded `120 m/s` for 1 s from `x = -5`).
#[test]
fn ccd_disabled_ball_tunnels_thin_wall() {
    let x = ccd_tunnel_final_x(false);
    assert!(
        x > 2.0,
        "ccd:false ball must tunnel past the wall (x > 2), got {x}"
    );
}

/// (d, on) With `ccd: true` the same ball is stopped by the wall and
/// rests against its near face. Measured on this host: final
/// `x = -0.14999905` (contact at
/// `-(0.05 wall half + 0.1 radius) = -0.15`).
#[test]
fn ccd_enabled_ball_blocked_by_thin_wall() {
    let x = ccd_tunnel_final_x(true);
    assert!(
        x < 0.0 && x > -1.0,
        "ccd:true ball must be blocked on the near side (-1 < x < 0), got {x}"
    );
}

/// (e) Validation and unknown-id errors: every documented failure
/// path returns the typed error instead of spawning/mutating.
#[test]
fn invalid_descriptions_and_unknown_ids_error() {
    let mut world = PhysicsWorld::new();

    let zero_half = world.spawn_body(&BodyDesc {
        shape: ColliderShape::Cuboid {
            half_extents: [0.0, 1.0, 1.0],
        },
        ..Default::default()
    });
    assert!(
        matches!(zero_half, Err(PhysicsError::InvalidDesc(_))),
        "zero half-extent must be InvalidDesc, got {zero_half:?}"
    );

    let nan_position = world.spawn_body(&ball_desc([f32::NAN, 0.0, 0.0], 0.5, [0.0, 0.0, 0.0]));
    assert!(
        matches!(nan_position, Err(PhysicsError::InvalidDesc(_))),
        "NaN position must be InvalidDesc, got {nan_position:?}"
    );

    let zero_quat = world.spawn_body(&BodyDesc {
        rotation_xyzw: [0.0, 0.0, 0.0, 0.0],
        ..Default::default()
    });
    assert!(
        matches!(zero_quat, Err(PhysicsError::InvalidDesc(_))),
        "zero quaternion must be InvalidDesc, got {zero_quat:?}"
    );

    let infinite_quat = world.spawn_body(&BodyDesc {
        rotation_xyzw: [0.0, 0.0, 0.0, f32::INFINITY],
        ..Default::default()
    });
    assert!(
        matches!(infinite_quat, Err(PhysicsError::InvalidDesc(_))),
        "infinite quaternion must be InvalidDesc, got {infinite_quat:?}"
    );

    let negative_radius = world.spawn_body(&ball_desc([0.0, 0.0, 0.0], -0.5, [0.0, 0.0, 0.0]));
    assert!(
        matches!(negative_radius, Err(PhysicsError::InvalidDesc(_))),
        "negative radius must be InvalidDesc, got {negative_radius:?}"
    );
    assert_eq!(world.body_count(), 0, "failed spawns must not leak bodies");

    let missing = BodyId(999);
    assert!(matches!(
        world.body_position(missing),
        Err(PhysicsError::UnknownBody(BodyId(999)))
    ));
    assert!(matches!(
        world.body_rotation_xyzw(missing),
        Err(PhysicsError::UnknownBody(BodyId(999)))
    ));
    assert!(matches!(
        world.body_linear_velocity(missing),
        Err(PhysicsError::UnknownBody(BodyId(999)))
    ));
    assert!(matches!(
        world.despawn_body(missing),
        Err(PhysicsError::UnknownBody(BodyId(999)))
    ));
    assert!(matches!(
        world.set_body_position(missing, [0.0, 0.0, 0.0]),
        Err(PhysicsError::UnknownBody(BodyId(999)))
    ));
    assert!(matches!(
        world.set_linear_velocity(missing, [0.0, 0.0, 0.0]),
        Err(PhysicsError::UnknownBody(BodyId(999)))
    ));

    // Setter validation on a live body: NaN rejected, pose untouched.
    let ball = world
        .spawn_body(&ball_desc([0.0, 5.0, 0.0], 0.5, [0.0, 0.0, 0.0]))
        .expect("ball spawns");
    assert!(matches!(
        world.set_body_position(ball, [f32::NAN, 0.0, 0.0]),
        Err(PhysicsError::InvalidDesc(_))
    ));
    assert!(matches!(
        world.set_linear_velocity(ball, [0.0, f32::INFINITY, 0.0]),
        Err(PhysicsError::InvalidDesc(_))
    ));
    assert_eq!(
        bits3(world.body_position(ball).expect("ball is live")),
        bits3([0.0, 5.0, 0.0]),
        "rejected teleport must not move the body"
    );
}

/// (e) Despawn lifecycle: after despawn every operation on the id
/// errors, including a second despawn; ids are never reused.
#[test]
fn despawn_then_operations_error() {
    let mut world = PhysicsWorld::new();
    let ball = world
        .spawn_body(&ball_desc([0.0, 5.0, 0.0], 0.5, [0.0, 0.0, 0.0]))
        .expect("ball spawns");
    assert_eq!(world.body_count(), 1);
    world.despawn_body(ball).expect("first despawn succeeds");
    assert_eq!(world.body_count(), 0);
    assert!(matches!(
        world.body_position(ball),
        Err(PhysicsError::UnknownBody(id)) if id == ball
    ));
    assert!(matches!(
        world.despawn_body(ball),
        Err(PhysicsError::UnknownBody(id)) if id == ball
    ));
    let replacement = world
        .spawn_body(&ball_desc([0.0, 5.0, 0.0], 0.5, [0.0, 0.0, 0.0]))
        .expect("replacement spawns");
    assert_ne!(
        replacement, ball,
        "despawned ids must never be reused within a world"
    );
}

/// (f) A static body does not move under stepping with a falling
/// ball above it: position and rotation stay bit-identical.
#[test]
fn static_body_position_unchanged_after_steps() {
    let mut world = PhysicsWorld::new();
    let ground = world.spawn_body(&ground_desc()).expect("ground spawns");
    let before_position = bits3(world.body_position(ground).expect("ground is live"));
    let before_rotation = world
        .body_rotation_xyzw(ground)
        .expect("ground is live")
        .map(f32::to_bits);
    world
        .spawn_body(&ball_desc([0.0, 5.0, 0.0], 0.5, [0.0, 0.0, 0.0]))
        .expect("ball spawns");
    for _ in 0..120 {
        world.step_fixed();
    }
    assert_eq!(
        bits3(world.body_position(ground).expect("ground is live")),
        before_position,
        "static ground moved during stepping"
    );
    assert_eq!(
        world
            .body_rotation_xyzw(ground)
            .expect("ground is live")
            .map(f32::to_bits),
        before_rotation,
        "static ground rotated during stepping"
    );
}

/// Teleport/velocity setters round-trip through the getters,
/// including waking a resting body (position changes exactly, then
/// the next step integrates the new velocity).
#[test]
fn teleport_and_velocity_setters_roundtrip() {
    let mut world = PhysicsWorld::with_gravity(0.0);
    let ball = world
        .spawn_body(&ball_desc([0.0, 5.0, 0.0], 0.5, [0.0, 0.0, 0.0]))
        .expect("ball spawns");
    world
        .set_body_position(ball, [1.0, 2.0, 3.0])
        .expect("teleport succeeds");
    assert_eq!(
        bits3(world.body_position(ball).expect("ball is live")),
        bits3([1.0, 2.0, 3.0])
    );
    world
        .set_linear_velocity(ball, [1.0, -2.0, 3.0])
        .expect("velocity set succeeds");
    assert_eq!(
        bits3(world.body_linear_velocity(ball).expect("ball is live")),
        bits3([1.0, -2.0, 3.0])
    );
    world.step_fixed();
    let position = world.body_position(ball).expect("ball is live");
    let expected = [1.0 + 1.0 / 60.0, 2.0 - 2.0 / 60.0, 3.0 + 3.0 / 60.0];
    for (actual, want) in position.iter().zip(expected.iter()) {
        assert!(
            (actual - want).abs() <= 1e-4,
            "one gravity-free step must integrate velocity: got {position:?}, want ~{expected:?}"
        );
    }
}

/// `with_gravity` is infallible by signature; non-finite gravity is
/// a documented panic (fail loud on engine configuration mistakes).
#[test]
#[should_panic(expected = "gravity_y must be finite")]
fn with_gravity_non_finite_panics() {
    let _world = PhysicsWorld::with_gravity(f32::NAN);
}
