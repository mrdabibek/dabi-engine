//! Snapshot codec benchmark: 32-entity player-state snapshots through the
//! public `dabi_net` snapshot API (`encode_snapshot`, `decode_snapshot`,
//! `encode_delta`, `decode_delta`, and the one-baseline `SnapshotDeltas`
//! tracker built on the free functions).
//!
//! Setup mirrors the unit tests in `crates/dabi_net/src/snapshot.rs`
//! (the `entity(packed, base)` helper): every entity carries translation,
//! rotation quaternion, and scale — the v1 wire record has no velocity or
//! health fields, so those are represented by the translation/rotation/
//! scale triple. The current tick moves every fourth entity (8 of 32), so
//! the delta against the previous tick carries 8 changed records.
//!
//! All setup (building snapshots, pre-encoding wire bytes, seeding tracker
//! baselines for `iter_batched`) happens outside the timed region.
//! Run with e.g.
//! `cargo bench -p dabi_net --bench snapshot_codec -- --quick`.

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use dabi_net::{
    EntitySnapshot, Snapshot, SnapshotDeltas, decode_delta, decode_snapshot, encode_delta,
    encode_snapshot, encode_snapshot_any,
};

const ENTITY_COUNT: usize = 32;
const BASELINE_TICK: u32 = 100;
const CURRENT_TICK: u32 = 101;

/// One entity record, mirroring the snapshot unit tests' helper.
fn entity(packed: u64, base: f32) -> EntitySnapshot {
    EntitySnapshot {
        entity: packed,
        translation: [base, base + 0.25, -base],
        rotation_xyzw: [0.0, 0.5, -0.5, 1.0],
        scale: [1.0, 2.0, 3.0],
    }
}

/// Deterministic per-index base value (exact in `f32`: indices are < 256).
fn base_for(index: usize) -> f32 {
    let small = u8::try_from(index).expect("bench index fits u8");
    f32::from(small) * 0.5 + 1.0
}

/// The 32-entity fixture snapshots: `current` moves every fourth entity
/// (translation offset) and drops none/adds none, tick one past baseline.
fn fixture() -> (Snapshot, Snapshot) {
    let baseline_entities: Vec<EntitySnapshot> = (0..ENTITY_COUNT)
        .map(|index| {
            let packed = u64::try_from(index).expect("bench index fits u64") + 1;
            entity(packed, base_for(index))
        })
        .collect();
    let baseline = Snapshot {
        tick: BASELINE_TICK,
        entities: baseline_entities,
    };
    let current_entities: Vec<EntitySnapshot> = baseline
        .entities
        .iter()
        .enumerate()
        .map(|(index, existing)| {
            if index % 4 == 0 {
                let mut moved = *existing;
                moved.translation[0] += 10.0;
                moved.translation[2] -= 2.5;
                moved
            } else {
                *existing
            }
        })
        .collect();
    let current = Snapshot {
        tick: CURRENT_TICK,
        entities: current_entities,
    };
    (baseline, current)
}

fn bench_snapshot_codec(criterion: &mut Criterion) {
    let (baseline, current) = fixture();
    let encoded_snapshot = encode_snapshot(&current).expect("encode fixture snapshot");
    let encoded_delta = encode_delta(&current, &baseline).expect("encode fixture delta");
    let encoded_delta_any =
        encode_snapshot_any(&current, Some(&baseline)).expect("encode fixture delta-any");
    let encoded_baseline_any =
        encode_snapshot_any(&baseline, None).expect("encode fixture baseline-any");

    // Sanity outside the timed region: fixtures round-trip before timing.
    assert_eq!(
        decode_snapshot(&encoded_snapshot)
            .expect("fixture snapshot decodes")
            .entities
            .len(),
        ENTITY_COUNT
    );
    assert_eq!(
        decode_delta(&encoded_delta, &baseline)
            .expect("fixture delta decodes")
            .entities
            .len(),
        ENTITY_COUNT
    );

    let mut group = criterion.benchmark_group("snapshot_codec");

    group.bench_function("snapshot_encode_32", |bencher| {
        bencher.iter(|| {
            std::hint::black_box(
                encode_snapshot(std::hint::black_box(&current)).expect("bench encode snapshot"),
            )
        });
    });

    group.bench_function("snapshot_decode_32", |bencher| {
        bencher.iter(|| {
            std::hint::black_box(
                decode_snapshot(std::hint::black_box(&encoded_snapshot))
                    .expect("bench decode snapshot"),
            )
        });
    });

    group.bench_function("delta_encode_32", |bencher| {
        bencher.iter(|| {
            std::hint::black_box(
                encode_delta(
                    std::hint::black_box(&current),
                    std::hint::black_box(&baseline),
                )
                .expect("bench encode delta"),
            )
        });
    });

    // `decode_delta` is the apply step: upserts the changed records onto a
    // clone of the baseline and returns the reconstructed full snapshot.
    group.bench_function("delta_decode_apply_32", |bencher| {
        bencher.iter(|| {
            std::hint::black_box(
                decode_delta(
                    std::hint::black_box(&encoded_delta),
                    std::hint::black_box(&baseline),
                )
                .expect("bench decode delta"),
            )
        });
    });

    // Tracker encode: setup seeds a fresh sender tracker with the baseline
    // tick (a full encode, untimed via `iter_batched`), then the timed
    // region is the single delta `encode_next` for the current tick.
    group.bench_function("snapshot_deltas_encode_next_32", |bencher| {
        bencher.iter_batched(
            || {
                let mut sender = SnapshotDeltas::new();
                sender.encode_next(&baseline).expect("seed sender baseline");
                sender
            },
            |mut sender| {
                std::hint::black_box(
                    sender
                        .encode_next(std::hint::black_box(&current))
                        .expect("bench tracker encode_next"),
                )
            },
            BatchSize::PerIteration,
        );
    });

    // Tracker decode: setup seeds a fresh receiver tracker by decoding the
    // baseline full snapshot (untimed), then the timed region is the single
    // delta `decode_next` of the current tick.
    group.bench_function("snapshot_deltas_decode_next_32", |bencher| {
        bencher.iter_batched(
            || {
                let mut receiver = SnapshotDeltas::new();
                receiver
                    .decode_next(&encoded_baseline_any)
                    .expect("seed receiver baseline");
                receiver
            },
            |mut receiver| {
                std::hint::black_box(
                    receiver
                        .decode_next(std::hint::black_box(&encoded_delta_any))
                        .expect("bench tracker decode_next"),
                )
            },
            BatchSize::PerIteration,
        );
    });

    group.finish();
}

criterion_group!(benches, bench_snapshot_codec);
criterion_main!(benches);
