//! Integration tests for [`PhysicsWorld::raycast`] (the facade's
//! single-ray query, added for runtime audio occlusion).
//!
//! Worlds are stepped once after spawning, per the documented
//! broad-phase caveat (query state reflects the last step).

use dabi_physics::{BodyDesc, BodyId, BodyKind, ColliderShape, PhysicsError, PhysicsWorld};

/// Static wall cuboid centred at `position` with the given
/// half-extents.
fn wall_desc(position: [f32; 3], half_extents: [f32; 3]) -> BodyDesc {
    BodyDesc {
        position,
        kind: BodyKind::Static,
        shape: ColliderShape::Cuboid { half_extents },
        ..Default::default()
    }
}

/// World with one static wall at x = 2.5 (faces at x = 2.25 / 2.75),
/// stepped once so the query broad-phase sees it.
fn world_with_wall() -> (PhysicsWorld, BodyId) {
    let mut world = PhysicsWorld::new();
    let wall = world
        .spawn_body(&wall_desc([2.5, 1.0, 0.0], [0.25, 2.0, 2.0]))
        .expect("wall spawns");
    world.step_fixed();
    (world, wall)
}

#[test]
fn raycast_hits_wall_with_point_distance_and_body() {
    let (world, wall) = world_with_wall();
    let hit = world
        .raycast([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], 10.0, None)
        .expect("valid ray")
        .expect("wall is hit");
    println!("raycast hit: {hit:?}");
    assert_eq!(hit.body, wall);
    assert!(
        (hit.distance - 2.25).abs() <= 1e-4,
        "distance {}",
        hit.distance
    );
    assert!((hit.point[0] - 2.25).abs() <= 1e-4, "point {hit:?}");
    assert!((hit.point[1] - 1.0).abs() <= 1e-4, "point {hit:?}");
    assert!(hit.point[2].abs() <= 1e-4, "point {hit:?}");
}

#[test]
fn raycast_direction_is_normalized_to_true_distance() {
    let (world, wall) = world_with_wall();
    // Non-unit direction: distance must still be meters along +X.
    let hit = world
        .raycast([0.0, 1.0, 0.0], [7.0, 0.0, 0.0], 10.0, None)
        .expect("valid ray")
        .expect("wall is hit");
    assert_eq!(hit.body, wall);
    assert!(
        (hit.distance - 2.25).abs() <= 1e-4,
        "distance {}",
        hit.distance
    );
}

#[test]
fn raycast_miss_and_short_max_dist_return_none() {
    let (world, _wall) = world_with_wall();
    // Pointing away from the wall.
    assert!(
        world
            .raycast([0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], 10.0, None)
            .expect("valid ray")
            .is_none()
    );
    // Wall face at 2.25 m, limit 2.0 m.
    assert!(
        world
            .raycast([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], 2.0, None)
            .expect("valid ray")
            .is_none()
    );
    // Zero range never hits.
    assert!(
        world
            .raycast([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], 0.0, None)
            .expect("valid ray")
            .is_none()
    );
}

#[test]
fn raycast_exclude_skips_the_named_body() {
    let mut world = PhysicsWorld::new();
    let near = world
        .spawn_body(&wall_desc([2.5, 1.0, 0.0], [0.25, 2.0, 2.0]))
        .expect("near wall spawns");
    let far = world
        .spawn_body(&wall_desc([5.0, 1.0, 0.0], [0.25, 2.0, 2.0]))
        .expect("far wall spawns");
    world.step_fixed();

    let hit = world
        .raycast([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], 20.0, Some(near))
        .expect("valid ray")
        .expect("far wall is hit once near is excluded");
    assert_eq!(hit.body, far);
    assert!(
        (hit.distance - 4.75).abs() <= 1e-4,
        "distance {}",
        hit.distance
    );
}

#[test]
fn raycast_rejects_invalid_inputs() {
    let (world, _wall) = world_with_wall();
    assert!(matches!(
        world.raycast([0.0, 1.0, 0.0], [0.0, 0.0, 0.0], 10.0, None),
        Err(PhysicsError::InvalidDesc(_))
    ));
    assert!(matches!(
        world.raycast([f32::NAN, 1.0, 0.0], [1.0, 0.0, 0.0], 10.0, None),
        Err(PhysicsError::InvalidDesc(_))
    ));
    assert!(matches!(
        world.raycast([0.0, 1.0, 0.0], [f32::INFINITY, 0.0, 0.0], 10.0, None),
        Err(PhysicsError::InvalidDesc(_))
    ));
    assert!(matches!(
        world.raycast([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], -1.0, None),
        Err(PhysicsError::InvalidDesc(_))
    ));
    assert!(matches!(
        world.raycast([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], f32::NAN, None),
        Err(PhysicsError::InvalidDesc(_))
    ));
    assert!(matches!(
        world.raycast([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], 10.0, Some(BodyId(999))),
        Err(PhysicsError::UnknownBody(BodyId(999)))
    ));
}
