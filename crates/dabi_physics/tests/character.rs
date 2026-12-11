//! Integration tests for the kinematic character controller slice.
//!
//! Measured values (rest heights, blocked positions, slope outcomes)
//! are pinned from runs against Rapier 0.36.1 on this host; see each
//! test's comment. Determinism claims are same-host only. Every loop
//! follows upstream's character-controller pattern: `step_fixed`
//! first (populates the broad/narrow phases the controller queries),
//! then `move_character`, then `step_fixed` again.

use dabi_ecs::World as EcsWorld;
use dabi_math::{Quat, Transform3, Vec3};
use dabi_physics::{
    BodyDesc, BodyId, BodyKind, CharacterDesc, CharacterMove, ColliderShape, FIXED_DT, PhysicsBody,
    PhysicsError, PhysicsWorld,
};

const DT: f32 = FIXED_DT;
const HALF_HEIGHT: f32 = 0.5;
const RADIUS: f32 = 0.3;
const SKIN: f32 = 0.01;
/// Ground top face at y = -1 (centre -2, half-height 1).
const GROUND_TOP: f32 = -1.0;
/// Capsule centre height when resting on the ground:
/// `top + half_height + radius + skin` = -1 + 0.5 + 0.3 + 0.01.
const REST_Y: f32 = GROUND_TOP + HALF_HEIGHT + RADIUS + SKIN;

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

fn character_desc(position: [f32; 3]) -> CharacterDesc {
    CharacterDesc {
        position,
        half_height: HALF_HEIGHT,
        radius: RADIUS,
        ..Default::default()
    }
}

fn bits3(values: [f32; 3]) -> [u32; 3] {
    values.map(f32::to_bits)
}

/// One controller iteration in upstream order: query state is fresh
/// from the previous `step_fixed` (or the priming step), then the
/// world steps again so dynamic neighbours see the new pose.
fn move_and_step(world: &mut PhysicsWorld, id: BodyId, desired: [f32; 3]) -> CharacterMove {
    let movement = world
        .move_character(id, desired, DT)
        .expect("character move succeeds");
    world.step_fixed();
    movement
}

/// (a) Flat-ground walk: grounded right away, rests at the computed
/// centre height, and advances in 60 steps at 3 m/s. Measured on
/// this host: first move actual `[0.050000962, 8.886784e-5,
/// -9.565777e-7]`, pos `[-1.9499991, -0.18991111, -9.565777e-7]`
/// (rest centre `-0.19`); after 60 moves `x = 0.6010121`,
/// `y = -0.19001004` (2.601 m travelled — per-move ground-contact
/// losses eat the rest of the nominal 3 m).
#[test]
fn walk_on_flat_ground_is_grounded_at_rest_height() {
    let mut world = PhysicsWorld::new();
    world.spawn_body(&ground_desc()).expect("ground spawns");
    let character = world
        .spawn_character(&character_desc([-2.0, REST_Y, 0.0]))
        .expect("character spawns");
    assert!(
        !world
            .character_grounded(character)
            .expect("character is known"),
        "never-moved character must report grounded=false"
    );
    world.step_fixed();

    let first = world
        .move_character(character, [3.0 * DT, -0.02, 0.0], DT)
        .expect("first move succeeds");
    let after_first = world.body_position(character).expect("character is live");
    println!(
        "walk first move: actual={:?} grounded={} hit_wall={} hit_ceiling={} pos={after_first:?}",
        first.actual_translation, first.grounded, first.hit_wall, first.hit_ceiling
    );
    assert!(first.grounded, "first resting move must be grounded");
    assert!(
        (after_first[1] - REST_Y).abs() <= 0.05,
        "rest centre y must be within 0.05 of {REST_Y}, got {}",
        after_first[1]
    );

    let mut last = first;
    for _ in 0..59 {
        last = move_and_step(&mut world, character, [3.0 * DT, -0.02, 0.0]);
    }
    let position = world.body_position(character).expect("character is live");
    println!("walk final: pos={position:?} last={last:?}");
    assert!(last.grounded, "walking character stays grounded");
    assert!(
        (position[1] - REST_Y).abs() <= 0.05,
        "walk centre y must stay within 0.05 of {REST_Y}, got {}",
        position[1]
    );
    assert!(
        position[0] > 0.5,
        "60 steps at 3 m/s from x=-2 must advance past x=0.5, got {}",
        position[0]
    );
    assert!(
        world
            .character_grounded(character)
            .expect("character is known"),
        "cached grounded must match the last move"
    );
}

/// (b) Fall + land: gravity integrated by the test loop into the
/// desired translation; lands grounded at the rest height. Measured
/// final after 120 steps: `y = -0.19102682` (last actual
/// `[0.0, -0.00010000758, 0.0]`, grounded) — the centre creeps
/// ~1e-4 below the geometric rest centre `-0.19` under repeated
/// downward presses.
#[test]
fn fall_and_land_settles_grounded() {
    let mut world = PhysicsWorld::new();
    world.spawn_body(&ground_desc()).expect("ground spawns");
    let character = world
        .spawn_character(&character_desc([0.0, REST_Y + 3.0, 0.0]))
        .expect("character spawns");
    world.step_fixed();

    let mut velocity_y = 0.0_f32;
    let mut last = CharacterMove {
        translation: [0.0; 3],
        grounded: false,
        hit_wall: false,
        hit_ceiling: false,
        actual_translation: [0.0; 3],
    };
    for step in 0..120 {
        velocity_y -= 9.81 * DT;
        last = move_and_step(&mut world, character, [0.0, velocity_y * DT, 0.0]);
        if last.grounded {
            velocity_y = 0.0;
        }
        if step % 30 == 0 || step == 119 {
            let pos = world.body_position(character).expect("character is live");
            println!(
                "fall step {step}: pos={pos:?} vel_y={velocity_y} grounded={}",
                last.grounded
            );
        }
    }
    let position = world.body_position(character).expect("character is live");
    println!("fall final: pos={position:?} last={last:?}");
    assert!(last.grounded, "landed character must be grounded");
    assert!(
        (position[1] - REST_Y).abs() <= 0.05,
        "landed centre y within 0.05 of {REST_Y}, got {}",
        position[1]
    );
}

/// (c) Wall block: repeated +x moves stop at the wall face minus
/// radius minus skin, with `hit_wall` on the blocked moves. Measured
/// final centre `x = 1.1899931` (geometric `1.5 - 0.3 - 0.01 = 1.19`),
/// `y = -0.19001539`, grounded, `hit_wall` true on the final move.
#[test]
fn wall_blocks_horizontal_walk() {
    let mut world = PhysicsWorld::new();
    world.spawn_body(&ground_desc()).expect("ground spawns");
    // Wall left face at x = 2 - 0.5 = 1.5, buried through the ground.
    world
        .spawn_body(&BodyDesc {
            position: [2.0, 0.5, 0.0],
            kind: BodyKind::Static,
            shape: ColliderShape::Cuboid {
                half_extents: [0.5, 2.0, 5.0],
            },
            ..Default::default()
        })
        .expect("wall spawns");
    let character = world
        .spawn_character(&character_desc([0.0, REST_Y, 0.0]))
        .expect("character spawns");
    world.step_fixed();

    let mut any_wall = false;
    let mut last = CharacterMove {
        translation: [0.0; 3],
        grounded: false,
        hit_wall: false,
        hit_ceiling: false,
        actual_translation: [0.0; 3],
    };
    for step in 0..60 {
        last = move_and_step(&mut world, character, [3.0 * DT, -0.02, 0.0]);
        any_wall |= last.hit_wall;
        if step % 15 == 0 {
            let pos = world.body_position(character).expect("character is live");
            println!("wall step {step}: pos={pos:?} hit_wall={}", last.hit_wall);
        }
    }
    let position = world.body_position(character).expect("character is live");
    println!("wall final: pos={position:?} any_hit_wall={any_wall} last={last:?}");
    let expected_x = 1.5 - RADIUS - SKIN;
    assert!(
        position[0] < expected_x + 0.05 && position[0] > expected_x - 0.1,
        "centre x must stop at wall face - radius - skin ~= {expected_x}, got {}",
        position[0]
    );
    assert!(any_wall, "hit_wall must be observed while blocked");
    assert!(last.hit_wall, "final blocked move must report hit_wall");
    assert!(last.grounded, "blocked walker stays grounded on the floor");
}

/// (f) Ceiling hit: repeated upward moves cap below the ceiling
/// bottom and report `hit_ceiling`. Measured final centre
/// `y = 1.1899091` (geometric `2 - 0.8 - 0.01 = 1.19`),
/// `hit_ceiling` true on the final move, grounded false in the air.
#[test]
fn ceiling_caps_upward_move() {
    let mut world = PhysicsWorld::new();
    world.spawn_body(&ground_desc()).expect("ground spawns");
    // Ceiling bottom face at y = 3 - 1 = 2.
    world
        .spawn_body(&BodyDesc {
            position: [0.0, 3.0, 0.0],
            kind: BodyKind::Static,
            shape: ColliderShape::Cuboid {
                half_extents: [10.0, 1.0, 10.0],
            },
            ..Default::default()
        })
        .expect("ceiling spawns");
    let character = world
        .spawn_character(&character_desc([0.0, REST_Y, 0.0]))
        .expect("character spawns");
    world.step_fixed();

    let mut any_ceiling = false;
    let mut last = CharacterMove {
        translation: [0.0; 3],
        grounded: false,
        hit_wall: false,
        hit_ceiling: false,
        actual_translation: [0.0; 3],
    };
    for _ in 0..30 {
        last = move_and_step(&mut world, character, [0.0, 0.2, 0.0]);
        any_ceiling |= last.hit_ceiling;
    }
    let position = world.body_position(character).expect("character is live");
    println!("ceiling final: pos={position:?} any_hit_ceiling={any_ceiling} last={last:?}");
    let expected_y = 2.0 - HALF_HEIGHT - RADIUS - SKIN;
    assert!(
        position[1] < expected_y + 0.05 && position[1] > expected_y - 0.1,
        "centre y must cap at ceiling bottom - (half_height+radius) - skin ~= {expected_y}, got {}",
        position[1]
    );
    assert!(any_ceiling, "hit_ceiling must be observed");
    assert!(
        last.hit_ceiling,
        "final capped move must report hit_ceiling"
    );
}

/// Builds a world with a 30° ramp (thin slab rotated about Z through
/// the origin) and a character resting on it at the slab's midline.
/// Rest placement: the capsule's bottom cap sphere centre sits at
/// `top_point + normal * (radius + skin)`; the body centre is one
/// `half_height` above that along Y.
fn slope_scenario(
    max_slope_climb_deg: f32,
    min_slope_slide_deg: f32,
) -> (PhysicsWorld, BodyId, [f32; 3]) {
    let theta = 30.0_f32.to_radians();
    let (sin_theta, cos_theta) = theta.sin_cos();
    let half_thick = 0.5_f32;
    let rotation = {
        let half_angle = (theta / 2.0).sin_cos();
        [0.0, 0.0, half_angle.0, half_angle.1]
    };
    let mut world = PhysicsWorld::new();
    world
        .spawn_body(&BodyDesc {
            position: [0.0, 0.0, 0.0],
            rotation_xyzw: rotation,
            kind: BodyKind::Static,
            shape: ColliderShape::Cuboid {
                half_extents: [5.0, half_thick, 5.0],
            },
            ..Default::default()
        })
        .expect("ramp spawns");
    let top_point = [-sin_theta * half_thick, cos_theta * half_thick, 0.0];
    let normal = [-sin_theta, cos_theta, 0.0];
    let cap_centre = [
        top_point[0] + normal[0] * (RADIUS + SKIN),
        top_point[1] + normal[1] * (RADIUS + SKIN),
        0.0,
    ];
    let centre = [cap_centre[0], cap_centre[1] + HALF_HEIGHT, 0.0];
    let character = world
        .spawn_character(&CharacterDesc {
            position: centre,
            max_slope_climb: max_slope_climb_deg,
            min_slope_slide: min_slope_slide_deg,
            ..character_desc(centre)
        })
        .expect("character spawns");
    world.step_fixed();
    (world, character, centre)
}

/// (d1) Standing on a 30° slope with climb limit 60° (degrees):
/// grounded, and pressing down does not slide away (non-slip slope:
/// 30° < `min_slope_slide` 45°). Measured: start
/// `[-0.405, 1.2014806, 0.0]`, after 10 downward presses
/// `[-0.40550095, 1.1911018, -0.0023835541]` (drift ~0.011, mostly
/// settling onto the slope), grounded throughout.
#[test]
fn slope_30deg_standing_grounded_and_non_slipping() {
    let (mut world, character, start) = slope_scenario(60.0, 45.0);
    let mut last = move_and_step(&mut world, character, [0.0, -0.02, 0.0]);
    println!(
        "slope stand first: start={start:?} pos={:?} last={last:?}",
        world.body_position(character).expect("character is live")
    );
    assert!(last.grounded, "standing on 30deg slope must be grounded");
    for _ in 0..9 {
        last = move_and_step(&mut world, character, [0.0, -0.02, 0.0]);
    }
    let position = world.body_position(character).expect("character is live");
    println!("slope stand final: pos={position:?} last={last:?}");
    assert!(last.grounded, "still grounded after pressing down");
    let drift = ((position[0] - start[0]).powi(2) + (position[1] - start[1]).powi(2)).sqrt();
    assert!(
        drift < 0.1,
        "non-slip slope must not slide away under downward press, drift {drift}"
    );
}

/// (d2) Slope steeper than this character's limits (30° slope,
/// 20°/20° limits): zero input neither slides nor moves the
/// character — Rapier's shape-cast loop never runs with no desired
/// translation, so there is no gravity-driven slide in v1 (pinned
/// measured behaviour). Grounded still reports true: Rapier's
/// grounded test uses only `normal · up >= 1e-3` (< 89.94°), not
/// `max_slope_climb` (see crate docs). Measured: start
/// `[-0.405, 1.2014806, 0.0]`, after 10 zero moves
/// `[-0.405, 1.201478, 0.0]` with actual translation exactly
/// `[0.0, 0.0, 0.0]`, grounded true, no wall/ceiling hits.
#[test]
fn slope_too_steep_zero_input_stays_put() {
    let (mut world, character, start) = slope_scenario(20.0, 20.0);
    let mut last = move_and_step(&mut world, character, [0.0, 0.0, 0.0]);
    for _ in 0..9 {
        last = move_and_step(&mut world, character, [0.0, 0.0, 0.0]);
    }
    let position = world.body_position(character).expect("character is live");
    println!("slope zero-input final: start={start:?} pos={position:?} last={last:?}");
    assert!(
        (position[0] - start[0]).abs() <= 0.01 && (position[1] - start[1]).abs() <= 0.01,
        "zero input on a steep slope must not move the character (no spontaneous slide)"
    );
    assert!(
        last.grounded,
        "grounded uses only the 89.94deg normal test in Rapier, so a resting steep-slope contact still reports grounded"
    );
}

/// (d3) Same too-steep slope, pushing horizontally into it: the
/// slope is classified as a wall (30° >= `max_slope_climb` 20°),
/// climbing progress stops, and `hit_wall` is observed. Measured
/// after 30 pushes of `+0.05` x: from `[-0.405, 1.2014806, 0.0]` to
/// `[-0.40051425, 1.2040783, -0.00072138896]` (progress ~0.005),
/// `hit_wall` and grounded true on the final move.
#[test]
fn slope_too_steep_push_is_blocked_as_wall() {
    let (mut world, character, start) = slope_scenario(20.0, 20.0);
    let mut any_wall = false;
    let mut last = CharacterMove {
        translation: [0.0; 3],
        grounded: false,
        hit_wall: false,
        hit_ceiling: false,
        actual_translation: [0.0; 3],
    };
    for _ in 0..30 {
        last = move_and_step(&mut world, character, [0.05, 0.0, 0.0]);
        any_wall |= last.hit_wall;
    }
    let position = world.body_position(character).expect("character is live");
    println!(
        "slope push final: start={start:?} pos={position:?} any_hit_wall={any_wall} last={last:?}"
    );
    assert!(
        any_wall,
        "pushing into an unclimbable slope must report hit_wall"
    );
    assert!(
        position[0] - start[0] < 0.2 && position[1] - start[1] < 0.1,
        "unclimbable slope must block progress: start {start:?}, got {position:?}"
    );
}

/// (g) Invalid character descriptions are rejected before spawning,
/// including degrees-range checks on the slope angles.
#[test]
fn character_invalid_descs_error() {
    let mut world = PhysicsWorld::new();
    world.spawn_body(&ground_desc()).expect("ground spawns");
    world
        .spawn_body(&BodyDesc {
            shape: ColliderShape::Ball { radius: 0.5 },
            ..Default::default()
        })
        .expect("ball spawns");
    let base_count = world.body_count();

    let invalid_cases: Vec<CharacterDesc> = vec![
        CharacterDesc {
            radius: 0.0,
            ..Default::default()
        },
        CharacterDesc {
            position: [f32::NAN, 0.0, 0.0],
            ..Default::default()
        },
        CharacterDesc {
            half_height: -0.1,
            ..Default::default()
        },
        CharacterDesc {
            half_height: f32::NAN,
            ..Default::default()
        },
        CharacterDesc {
            skin_width: -0.01,
            ..Default::default()
        },
        CharacterDesc {
            max_slope_climb: 91.0,
            ..Default::default()
        },
        CharacterDesc {
            max_slope_climb: -1.0,
            ..Default::default()
        },
        CharacterDesc {
            min_slope_slide: 90.5,
            ..Default::default()
        },
        CharacterDesc {
            snap_to_ground_distance: Some(-1.0),
            ..Default::default()
        },
        CharacterDesc {
            snap_to_ground_distance: Some(f32::INFINITY),
            ..Default::default()
        },
        CharacterDesc {
            rotation_xyzw: [0.0, 0.0, 0.0, 0.0],
            ..Default::default()
        },
    ];
    for (index, desc) in invalid_cases.iter().enumerate() {
        let result = world.spawn_character(desc);
        assert!(
            matches!(result, Err(PhysicsError::InvalidDesc(_))),
            "invalid desc {index} must be InvalidDesc, got {result:?}"
        );
    }
    assert_eq!(
        world.body_count(),
        base_count,
        "failed spawns leak no bodies"
    );

    // Boundary values are valid: half_height 0 (sphere-like) and
    // 90-degree slope limits.
    let _edge = world
        .spawn_character(&CharacterDesc {
            half_height: 0.0,
            max_slope_climb: 90.0,
            min_slope_slide: 0.0,
            snap_to_ground_distance: None,
            ..Default::default()
        })
        .expect("boundary character desc spawns");
}

/// (g) Unknown-id, non-character, and bad-argument errors on the
/// character API; despawned characters report `UnknownBody` again.
#[test]
fn character_id_and_argument_errors() {
    let mut world = PhysicsWorld::new();
    let ground = world.spawn_body(&ground_desc()).expect("ground spawns");
    let ball = world
        .spawn_body(&BodyDesc {
            shape: ColliderShape::Ball { radius: 0.5 },
            ..Default::default()
        })
        .expect("ball spawns");
    let edge = world
        .spawn_character(&CharacterDesc::default())
        .expect("character spawns");

    // Unknown id vs non-character id are distinct errors.
    let missing = BodyId(999);
    assert!(matches!(
        world.move_character(missing, [0.0; 3], DT),
        Err(PhysicsError::UnknownBody(BodyId(999)))
    ));
    assert!(matches!(
        world.character_grounded(missing),
        Err(PhysicsError::UnknownBody(BodyId(999)))
    ));
    for body in [ball, ground] {
        assert!(matches!(
            world.move_character(body, [0.0; 3], DT),
            Err(PhysicsError::NotCharacter(id)) if id == body
        ));
        assert!(matches!(
            world.character_grounded(body),
            Err(PhysicsError::NotCharacter(id)) if id == body
        ));
    }

    // Argument validation on a real character.
    assert!(matches!(
        world.move_character(edge, [f32::NAN, 0.0, 0.0], DT),
        Err(PhysicsError::InvalidDesc(_))
    ));
    for bad_dt in [0.0, -DT, f32::NAN, f32::INFINITY] {
        assert!(matches!(
            world.move_character(edge, [0.0; 3], bad_dt),
            Err(PhysicsError::InvalidDesc(_))
        ));
    }

    // Despawned character: operations report UnknownBody again.
    world.despawn_body(edge).expect("despawn succeeds");
    assert!(matches!(
        world.move_character(edge, [0.0; 3], DT),
        Err(PhysicsError::UnknownBody(id)) if id == edge
    ));
    assert!(matches!(
        world.character_grounded(edge),
        Err(PhysicsError::UnknownBody(id)) if id == edge
    ));
}

/// (h) ECS sync: a character entity's `Transform3` follows the
/// character body through `sync_to_ecs`, scale preserved.
#[test]
fn character_entity_syncs_to_ecs_transform() {
    let mut physics = PhysicsWorld::new();
    physics.spawn_body(&ground_desc()).expect("ground spawns");
    let character = physics
        .spawn_character(&character_desc([0.0, REST_Y, 0.0]))
        .expect("character spawns");

    let mut ecs = EcsWorld::new();
    let entity = ecs.spawn();
    let scale = Vec3::new(2.0, 3.0, 4.0);
    ecs.insert(
        entity,
        Transform3 {
            translation: Vec3::new(0.0, REST_Y, 0.0),
            rotation: Quat::IDENTITY,
            scale,
        },
    )
    .expect("transform inserts");
    ecs.insert(entity, PhysicsBody { id: character })
        .expect("physics body inserts");
    ecs.advance_tick();
    let tick = ecs.tick();

    physics.step_fixed();
    for _ in 0..30 {
        move_and_step(&mut physics, character, [3.0 * DT, -0.02, 0.0]);
    }
    physics.sync_to_ecs(&mut ecs);

    let transform = ecs
        .get::<Transform3>(entity)
        .expect("transform still present");
    let position = physics.body_position(character).expect("character is live");
    println!(
        "ecs character sync: transform={:?} body={position:?}",
        transform.translation
    );
    assert_eq!(
        bits3(transform.translation.to_array()),
        bits3(position),
        "synced Transform3 must copy the character body pose exactly"
    );
    assert_eq!(
        bits3(transform.scale.to_array()),
        bits3([2.0, 3.0, 4.0]),
        "scale must be preserved verbatim"
    );
    assert!(
        position[0] > 1.0,
        "character actually walked before sync, x = {}",
        position[0]
    );
    assert!(
        ecs.was_changed::<Transform3>(entity, tick),
        "sync must stamp Transform3 changed at tick {tick}"
    );
}

/// The determinism walk scene: fresh world, ground, character walks
/// 60 steps. Returns final position bits + last grounded flag.
fn walk_scenario_bits() -> ([u32; 3], bool) {
    let mut world = PhysicsWorld::new();
    world.spawn_body(&ground_desc()).expect("ground spawns");
    let character = world
        .spawn_character(&character_desc([-2.0, REST_Y, 0.0]))
        .expect("character spawns");
    world.step_fixed();
    let mut last_grounded = false;
    for _ in 0..60 {
        let movement = move_and_step(&mut world, character, [3.0 * DT, -0.02, 0.0]);
        last_grounded = movement.grounded;
    }
    (
        bits3(world.body_position(character).expect("character is live")),
        last_grounded,
    )
}

/// (i) Determinism: the walk scenario in two fresh worlds ends
/// bit-identical (same host only).
#[test]
fn character_walk_determinism_bit_identical() {
    let run_a = walk_scenario_bits();
    let run_b = walk_scenario_bits();
    println!("walk determinism A: {run_a:?}");
    assert_eq!(run_a, run_b, "fresh walk worlds must be bit-identical");
    assert!(run_a.1, "determinism walk ends grounded");
    let final_x = f32::from_bits(run_a.0[0]);
    assert!(final_x > 0.5, "walk actually advanced, final x = {final_x}");
}
