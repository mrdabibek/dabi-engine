//! Integration tests for the public `dabi_ecs` API.

use dabi_ecs::{CommandBuffer, EcsError, Entity, World};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Position {
    x: i32,
    y: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Velocity {
    x: i32,
    y: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Health {
    hp: i32,
}

fn spawn_with_position_velocity(world: &mut World, x: i32) -> Entity {
    let entity = world.spawn();
    world
        .insert(entity, Position { x, y: 0 })
        .expect("insert position on fresh entity");
    world
        .insert(entity, Velocity { x: 1, y: 0 })
        .expect("insert velocity on fresh entity");
    entity
}

#[test]
fn spawn_insert_get_contains_and_counts() {
    let mut world = World::new();
    let entity = world.spawn();
    assert!(world.is_alive(entity));
    assert_eq!(world.entity_count(), 1);
    assert!(!world.contains::<Position>(entity));
    assert_eq!(world.get::<Position>(entity), None);

    world
        .insert(entity, Position { x: 3, y: 4 })
        .expect("insert on live entity");
    assert!(world.contains::<Position>(entity));
    assert_eq!(
        world.get::<Position>(entity),
        Some(&Position { x: 3, y: 4 })
    );
    assert_eq!(world.get::<Velocity>(entity), None);

    let other = world.spawn();
    assert_ne!(entity, other);
    assert_eq!(world.entity_count(), 2);
}

#[test]
fn stale_entity_after_despawn() {
    let mut world = World::new();
    let entity = spawn_with_position_velocity(&mut world, 5);
    world.despawn(entity).expect("despawn live entity");

    assert!(!world.is_alive(entity));
    assert_eq!(world.get::<Position>(entity), None);
    assert_eq!(world.get_mut::<Position>(entity), None);
    assert!(!world.contains::<Position>(entity));
    assert_eq!(world.entity_count(), 0);

    let insert_error = world
        .insert(entity, Health { hp: 1 })
        .expect_err("insert on stale entity must fail");
    assert_eq!(insert_error, EcsError::StaleEntity(entity));

    let despawn_error = world.despawn(entity).expect_err("double despawn must fail");
    assert_eq!(despawn_error, EcsError::StaleEntity(entity));

    let remove_error = world
        .remove_component::<Position>(entity)
        .expect_err("remove on stale entity must fail");
    assert_eq!(remove_error, EcsError::StaleEntity(entity));
}

#[test]
fn generation_reuse_recycles_index_with_bumped_generation() {
    let mut world = World::new();
    let first = world.spawn();
    let second = world.spawn();
    let third = world.spawn();

    world.despawn(second).expect("despawn middle entity");
    let reused = world.spawn();

    assert_eq!(reused.index(), second.index());
    assert_eq!(reused.generation(), second.generation() + 1);
    assert!(world.is_alive(reused));
    assert!(!world.is_alive(second), "old handle must stay stale");
    assert!(world.is_alive(first));
    assert!(world.is_alive(third));
    assert_eq!(world.entity_count(), 3);
}

#[test]
fn insert_migration_preserves_other_components() {
    let mut world = World::new();
    let entity = world.spawn();
    world
        .insert(entity, Position { x: 9, y: 9 })
        .expect("insert position");
    let after_position = world.archetype_count();
    assert!(after_position >= 2, "empty plus Position archetypes");

    world
        .insert(entity, Velocity { x: 2, y: 3 })
        .expect("insert velocity migrates entity");
    assert_eq!(
        world.get::<Position>(entity),
        Some(&Position { x: 9, y: 9 }),
        "position must survive migration to the Position+Velocity archetype"
    );
    assert_eq!(
        world.get::<Velocity>(entity),
        Some(&Velocity { x: 2, y: 3 })
    );
    assert!(world.archetype_count() > after_position);
}

#[test]
fn remove_component_migrates_back_and_returns_value() {
    let mut world = World::new();
    let entity = spawn_with_position_velocity(&mut world, 7);

    let removed = world
        .remove_component::<Velocity>(entity)
        .expect("remove existing velocity");
    assert_eq!(removed, Velocity { x: 1, y: 0 });
    assert!(!world.contains::<Velocity>(entity));
    assert_eq!(
        world.get::<Position>(entity),
        Some(&Position { x: 7, y: 0 }),
        "position must survive migration back"
    );

    let missing = world
        .remove_component::<Velocity>(entity)
        .expect_err("removing an absent component must fail");
    assert!(matches!(
        missing,
        EcsError::MissingComponent { entity: e, .. } if e == entity
    ));
}

#[test]
fn despawn_middle_entity_swap_remove_keeps_remaining_exact() {
    let mut world = World::new();
    let first = spawn_with_position_velocity(&mut world, 10);
    let middle = spawn_with_position_velocity(&mut world, 20);
    let last = spawn_with_position_velocity(&mut world, 30);

    world.despawn(middle).expect("despawn middle entity");

    // The last row was swap-removed into the middle row; both remaining
    // entities must still resolve to their own components.
    assert_eq!(
        world.get::<Position>(first),
        Some(&Position { x: 10, y: 0 })
    );
    assert_eq!(world.get::<Position>(last), Some(&Position { x: 30, y: 0 }));

    let mut xs = Vec::new();
    let visited = world.for_each2::<Position, Velocity>(|pos, vel| {
        xs.push(pos.x);
        assert_eq!(vel.x, 1);
    });
    assert_eq!(visited, 2);
    xs.sort_unstable();
    assert_eq!(xs, vec![10, 30]);
    assert_eq!(world.entity_count(), 2);
}

#[test]
fn query2_visits_only_entities_with_both_components() {
    let mut world = World::new();
    let position_only = world.spawn();
    world
        .insert(position_only, Position { x: 1, y: 0 })
        .expect("insert position");
    let velocity_only = world.spawn();
    world
        .insert(velocity_only, Velocity { x: 1, y: 0 })
        .expect("insert velocity");
    let both = spawn_with_position_velocity(&mut world, 100);
    let both_and_health = spawn_with_position_velocity(&mut world, 200);
    world
        .insert(both_and_health, Health { hp: 5 })
        .expect("insert health");

    let mut seen = Vec::new();
    let visited = world.for_each2::<Position, Velocity>(|pos, _vel| {
        seen.push(pos.x);
    });
    assert_eq!(visited, 2);
    seen.sort_unstable();
    assert_eq!(seen, vec![100, 200]);

    let pair_count = world.iter2::<Position, Velocity>().count();
    assert_eq!(pair_count, 2);
    assert!(world.is_alive(both));
}

#[test]
fn for_each2_mut_integrates_and_marks_both_changed() {
    let mut world = World::new();
    let entity = spawn_with_position_velocity(&mut world, 0);
    world.advance_tick();
    let tick = world.tick();

    let visited = world.for_each2_mut::<Position, Velocity>(|pos, vel| {
        pos.x += vel.x;
        pos.y += vel.y;
    });
    assert_eq!(visited, 1);
    assert_eq!(
        world.get::<Position>(entity),
        Some(&Position { x: 1, y: 0 })
    );
    assert!(world.was_changed::<Position>(entity, tick));
    assert!(
        world.was_changed::<Velocity>(entity, tick),
        "for_each2_mut marks both mutable components"
    );
}

#[test]
fn for_each2_marks_only_first_component_changed() {
    let mut world = World::new();
    let entity = spawn_with_position_velocity(&mut world, 0);
    world.advance_tick();
    let tick = world.tick();

    let visited = world.for_each2::<Position, Velocity>(|pos, vel| {
        pos.x += vel.x;
    });
    assert_eq!(visited, 1);
    assert!(world.was_changed::<Position>(entity, tick));
    assert!(
        !world.was_changed::<Velocity>(entity, tick),
        "shared component must not be marked by for_each2"
    );
}

#[test]
fn change_ticks_insert_and_get_mut_exact_semantics() {
    let mut world = World::new();
    let entity = world.spawn();
    assert_eq!(world.tick(), 0);

    world
        .insert(entity, Position { x: 1, y: 1 })
        .expect("insert at tick 0");
    assert!(world.was_added::<Position>(entity, 0));
    assert!(!world.was_added::<Position>(entity, 1));
    assert!(world.was_changed::<Position>(entity, 0));
    assert!(!world.was_changed::<Position>(entity, 1));

    world.advance_tick();
    assert_eq!(world.tick(), 1);
    if let Some(pos) = world.get_mut::<Position>(entity) {
        pos.x = 42;
    } else {
        panic!("position must exist after insert");
    }
    assert!(world.was_changed::<Position>(entity, 1));
    assert!(
        !world.was_changed::<Position>(entity, 0),
        "exact-tick semantics: changed stamp moved to tick 1"
    );
    assert!(
        world.was_added::<Position>(entity, 0),
        "get_mut must not move the added stamp"
    );
    assert!(!world.was_added::<Position>(entity, 1));

    // Replacing via insert restamps both added and changed.
    world.advance_tick();
    world
        .insert(entity, Position { x: 2, y: 2 })
        .expect("replace position at tick 2");
    assert!(world.was_added::<Position>(entity, 2));
    assert!(world.was_changed::<Position>(entity, 2));
    assert_eq!(
        world.get::<Position>(entity),
        Some(&Position { x: 2, y: 2 })
    );

    // Ticks are false for missing components and stale entities.
    assert!(!world.was_added::<Velocity>(entity, 2));
    assert!(!world.was_changed::<Velocity>(entity, 2));
    world.despawn(entity).expect("despawn for stale tick check");
    assert!(!world.was_changed::<Position>(entity, 2));
}

#[test]
fn command_buffer_is_deferred_fifo_and_applies() {
    let mut world = World::new();
    let first = spawn_with_position_velocity(&mut world, 1);
    let second = spawn_with_position_velocity(&mut world, 2);

    let mut buffer = CommandBuffer::new();
    buffer.insert(first, Health { hp: 10 });
    buffer.remove::<Velocity>(first);
    buffer.despawn(second);
    assert_eq!(buffer.len(), 3);

    // Nothing has happened yet.
    assert!(!world.contains::<Health>(first));
    assert!(world.contains::<Velocity>(first));
    assert!(world.is_alive(second));

    let errors = buffer.apply(&mut world);
    assert!(errors.is_empty(), "unexpected errors: {errors:?}");
    assert!(buffer.is_empty());

    // FIFO observable: insert Health then remove Velocity both landed.
    assert_eq!(world.get::<Health>(first), Some(&Health { hp: 10 }));
    assert!(!world.contains::<Velocity>(first));
    assert_eq!(world.get::<Position>(first), Some(&Position { x: 1, y: 0 }));
    assert!(!world.is_alive(second));
}

#[test]
fn command_buffer_fifo_order_despawn_then_insert_fails_and_continues() {
    let mut world = World::new();
    let doomed = spawn_with_position_velocity(&mut world, 1);
    let survivor = spawn_with_position_velocity(&mut world, 2);

    let mut buffer = CommandBuffer::new();
    buffer.despawn(doomed);
    buffer.insert(doomed, Health { hp: 1 });
    buffer.insert(survivor, Health { hp: 99 });

    let errors = buffer.apply(&mut world);
    assert_eq!(errors.len(), 1, "later insert on despawned entity fails");
    assert_eq!(errors[0], EcsError::StaleEntity(doomed));
    assert!(!world.is_alive(doomed));
    assert_eq!(
        world.get::<Health>(survivor),
        Some(&Health { hp: 99 }),
        "replay continues past failed operations"
    );
}

#[test]
fn empty_world_query_visits_zero() {
    let mut world = World::new();
    assert_eq!(world.entity_count(), 0);
    assert_eq!(world.iter2::<Position, Velocity>().count(), 0);
    let mut calls = 0_usize;
    let visited = world.for_each2_mut::<Position, Velocity>(|_pos, _vel| {
        calls += 1;
    });
    assert_eq!(visited, 0);
    assert_eq!(calls, 0);
    let visited_shared = world.for_each2::<Position, Velocity>(|_pos, _vel| {
        calls += 1;
    });
    assert_eq!(visited_shared, 0);
}

#[test]
fn nil_entity_is_never_alive() {
    let mut world = World::new();
    assert!(!world.is_alive(Entity::NIL));
    assert_eq!(world.get::<Position>(Entity::NIL), None);
    assert!(!world.contains::<Position>(Entity::NIL));
    assert_eq!(
        world.despawn(Entity::NIL),
        Err(EcsError::StaleEntity(Entity::NIL))
    );
}

#[test]
fn packed_handle_roundtrips_through_public_api() {
    let mut world = World::new();
    let entity = world.spawn();
    let decoded = Entity::from_packed(entity.to_packed());
    assert_eq!(decoded, entity);
    assert!(world.is_alive(decoded));
    assert_eq!(entity.index(), 0);
    assert_eq!(entity.generation(), 1, "first generation is 1");
}
