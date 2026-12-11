//! 100k-entity transform/velocity integration benchmark.
//!
//! Uses only the public ECS API. Setup (spawning and inserting components
//! for every entity) happens outside the timed region; the timed body is a
//! single `for_each2_mut` pass adding `velocity * dt` to each translation.
//! Run with e.g. `cargo bench -p dabi_ecs --bench ecs_transform_velocity`
//! (add `-- --quick` or `--sample-size 10` for a faster, noisier run).

use criterion::{Criterion, criterion_group, criterion_main};
use dabi_ecs::World;

struct Transform {
    translation: [f32; 3],
}

struct Velocity {
    velocity: [f32; 3],
}

const ENTITY_COUNT: usize = 100_000;
const DT: f32 = 0.016;

fn bench_integrate_100k(criterion: &mut Criterion) {
    let mut world = World::new();
    for _ in 0..ENTITY_COUNT {
        let entity = world.spawn();
        world
            .insert(
                entity,
                Transform {
                    translation: [0.0, 0.0, 0.0],
                },
            )
            .expect("insert transform on fresh entity");
        world
            .insert(
                entity,
                Velocity {
                    velocity: [1.0, 0.5, -0.25],
                },
            )
            .expect("insert velocity on fresh entity");
    }
    assert_eq!(world.entity_count(), ENTITY_COUNT);

    criterion.bench_function("integrate_100k", |bencher| {
        bencher.iter(|| {
            let dt = std::hint::black_box(DT);
            world.for_each2_mut::<Transform, Velocity>(|transform, velocity| {
                transform.translation[0] += velocity.velocity[0] * dt;
                transform.translation[1] += velocity.velocity[1] * dt;
                transform.translation[2] += velocity.velocity[2] * dt;
            })
        });
    });
}

fn bench_spawn_despawn_churn(criterion: &mut Criterion) {
    const CHURN_COUNT: usize = 1_000;
    let mut world = World::new();
    let mut entities: Vec<dabi_ecs::Entity> = Vec::with_capacity(CHURN_COUNT);

    criterion.bench_function("spawn_despawn_churn_1k", |bencher| {
        bencher.iter(|| {
            entities.clear();
            for _ in 0..CHURN_COUNT {
                let entity = world.spawn();
                world
                    .insert(
                        entity,
                        Transform {
                            translation: [0.0, 0.0, 0.0],
                        },
                    )
                    .expect("insert transform on fresh entity");
                world
                    .insert(
                        entity,
                        Velocity {
                            velocity: [1.0, 1.0, 1.0],
                        },
                    )
                    .expect("insert velocity on fresh entity");
                entities.push(entity);
            }
            for entity in entities.iter().copied() {
                world
                    .despawn(entity)
                    .expect("despawn freshly spawned entity");
            }
        });
    });
}

criterion_group!(benches, bench_integrate_100k, bench_spawn_despawn_churn);
criterion_main!(benches);
