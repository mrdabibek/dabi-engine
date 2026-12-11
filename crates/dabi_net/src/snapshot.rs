//! Transform snapshot codec (ADR-0014 Decision 5, first replication slice).
//!
//! A [`Snapshot`] is a full (non-delta) transform dump for one server tick:
//! every replicated entity's packed id plus its translation, rotation, and
//! scale. [`encode_snapshot`]/[`decode_snapshot`] (v1 full format) are
//! unchanged for arena back-compat. [`encode_delta`]/[`decode_delta`]
//! encode only the changes against a baseline snapshot the receiver is
//! known to hold (ADR-0014 Decision 5 ack-baseline sketch).
//!
//! Full wire layout (all integers little-endian, floats IEEE-754 LE via
//! `to_le_bytes`):
//!
//! | offset | size | field |
//! |--------|------|-------|
//! | 0 | 4 | snapshot tick `u32` |
//! | 4 | 4 | entity count `u32` (≤ [`MAX_SNAPSHOT_ENTITIES`]) |
//! | 8 | 48 × count | per entity (see below) |
//!
//! Per entity (48 bytes):
//!
//! | offset (relative) | size | field |
//! |-------------------|------|-------|
//! | 0 | 8 | packed entity id `u64` (`dabi_ecs::Entity::to_packed`) |
//! | 8 | 12 | translation `[f32; 3]` (x, y, z) |
//! | 20 | 16 | rotation quaternion `[f32; 4]` (x, y, z, w) |
//! | 36 | 12 | scale `[f32; 3]` (x, y, z) |
//!
//! Decoding is strict and total: a buffer shorter than the header, shorter
//! than `8 + count × 48`, or with a count above [`MAX_SNAPSHOT_ENTITIES`]
//! is rejected, and any trailing bytes after the last entity are rejected
//! with [`NetError::InvalidSnapshot`] (documented strictness — an encoder
//! bug that appends garbage must not be silently tolerated). Non-finite
//! transform values (NaN or ±∞) are rejected on encode and on decode.
//!
//! # Delta format (against a baseline snapshot)
//!
//! Entities are matched by packed id, never by list position. `tick` is the
//! server tick of the FULL state being encoded; `baseline_tick` is the tick
//! of the baseline snapshot the delta applies to on the receiver. Layout:
//!
//! | offset | size | field |
//! |--------|------|-------|
//! | 0 | 4 | `tick` `u32` (full-state tick) |
//! | 4 | 4 | `baseline_tick` `u32` |
//! | 8 | 4 | changed count `u32` |
//! | 12 | 4 | removed count `u32` |
//! | 16 | `48 × changed_count` | changed entity records (same 48B layout) |
//! | `16 + 48×changed_count` | `8 × removed_count` | removed packed ids `u64` |
//!
//! Section order is fixed: header, changed records, removed ids. A changed
//! record is present for every entity in the full snapshot whose packed id
//! is absent from the baseline or whose 10 `f32` components differ by bits
//! (`to_bits`, so `-0.0` vs `0.0` counts as a change). Removed ids are the
//! baseline ids absent from the full snapshot, in baseline order. Equal
//! ticks are allowed: identical states at the same tick encode to an empty
//! delta (`16` bytes, both counts zero). `baseline.tick > full.tick` is an
//! error (`"baseline newer than snapshot"`).
//!
//! [`decode_delta`] is equally strict: the wire `baseline_tick` must equal
//! the supplied baseline's tick (`"baseline mismatch"`), counts are capped
//! at [`MAX_SNAPSHOT_ENTITIES`] including the reconstructed total
//! (survivors + added), lengths must match exactly (truncated/trailing
//! rejected), a removed id unknown to the baseline, duplicated changed or
//! removed ids, an id in both lists, duplicate ids inside the baseline, or
//! any non-finite wire value is rejected. On success entities are upserted
//! onto a clone of the baseline and sorted by packed id (canonical order;
//! full snapshots preserve sender order instead).
//!
//! # Kind-prefixed migration path (`*_any`)
//!
//! The bare full format has no magic, so a bare [16-byte] delta header
//! cannot be sniffed apart from a full header out-of-band. This module
//! therefore adds a separate kind-prefixed pair as the migration path:
//! [`encode_snapshot_any`] prepends one kind byte
//! ([`SNAPSHOT_KIND_FULL`] = 0 or [`SNAPSHOT_KIND_DELTA`] = 1) to the
//! bare payload and [`decode_snapshot_any`] dispatches on it (full ignores
//! any baseline; delta requires `Some(baseline)`). The v1
//! [`encode_snapshot`]/[`decode_snapshot`] pair stays prefix-free and
//! unchanged this slice; adopting `*_any` in `samples/arena_mp` (snapshot
//! packets on the unreliable lane carrying the kind byte) is the follow-up.
//! [`snapshot_kind_of`] reads the kind byte of an any-prefixed buffer.
//!
//! # Baseline tracker and resync policy
//!
//! [`SnapshotDeltas`] is a purely local, one-baseline tracker (no ack
//! channel in v1: snapshots travel the unreliable lane). The sender side
//! stores the last *encoded* snapshot as its baseline and mirrors the
//! receiver rule: the receiver stores the last *successfully decoded*
//! snapshot. If a delta packet is lost the two baselines diverge, the next
//! delta fails on the receiver with a baseline-mismatch error (surfaced,
//! baseline left untouched), and recovery is bounded by forced full
//! resyncs: `encode_next` emits a full snapshot whenever there is no
//! baseline, the baseline tick is not strictly older than the full tick,
//! the delta would not be smaller than the full payload, or
//! [`FULL_RESYNC_INTERVAL`] (60) ticks have elapsed since the last forced
//! full or 60 delta encodes have been emitted since it — whichever comes
//! first. A full decode always resynchronises the receiver regardless of
//! its stale baseline. Use one tracker instance per direction (a sender
//! instance for `encode_next`, a receiver instance for `decode_next`).
//!
//! Limitations (v1, honest): no bit-packing or quantization (unchanged
//! entities cost nothing, changed entities cost the full 48B record), the
//! tracker keeps exactly one snapshot clone per instance, and loss
//! recovery is bounded by the resync interval above rather than by an
//! explicit resync request (there is no feedback channel this slice).

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::codec::NetError;

/// Maximum number of entities in one snapshot.
pub const MAX_SNAPSHOT_ENTITIES: usize = 4096;
/// Snapshot header size: tick `u32` + count `u32`.
pub const SNAPSHOT_HEADER_LEN: usize = 8;
/// Bytes per encoded entity: packed `u64` + 10 × `f32` (3T + 4R + 3S).
pub const SNAPSHOT_ENTITY_LEN: usize = 48;
/// Delta header size: `tick` + `baseline_tick` + `changed_count` + `removed_count`.
pub const SNAPSHOT_DELTA_HEADER_LEN: usize = 16;
/// Bytes per removed id in a delta: one packed `u64`.
pub const SNAPSHOT_REMOVED_ID_LEN: usize = 8;
/// Kind byte prefixing a full payload in the `*_any` migration format.
pub const SNAPSHOT_KIND_FULL: u8 = 0;
/// Kind byte prefixing a delta payload in the `*_any` migration format.
pub const SNAPSHOT_KIND_DELTA: u8 = 1;
/// Forced-full resync bound for [`SnapshotDeltas`]: a full snapshot is
/// emitted once 60 ticks have elapsed since the last forced full, or once
/// 60 encodes have passed since it, whichever comes first (see the module
/// docs). This bounds loss recovery when no feedback channel exists.
pub const FULL_RESYNC_INTERVAL: u32 = 60;

/// One entity's replicated transform in a [`Snapshot`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EntitySnapshot {
    /// Packed entity id (`dabi_ecs::Entity::to_packed` on the server).
    pub entity: u64,
    /// Translation `[x, y, z]` in meters.
    pub translation: [f32; 3],
    /// Rotation quaternion `[x, y, z, w]`.
    pub rotation_xyzw: [f32; 4],
    /// Scale `[x, y, z]`.
    pub scale: [f32; 3],
}

/// A full transform snapshot for one server tick.
#[derive(Debug, Clone, PartialEq)]
pub struct Snapshot {
    /// Server tick this snapshot was built at.
    pub tick: u32,
    /// Replicated entities, in sender order (decode preserves it).
    pub entities: Vec<EntitySnapshot>,
}

fn finite3(values: [f32; 3], what: &'static str) -> Result<(), NetError> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(NetError::InvalidSnapshot(what))
    }
}

fn finite4(values: [f32; 4], what: &'static str) -> Result<(), NetError> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(NetError::InvalidSnapshot(what))
    }
}

fn validate_entity(entity: &EntitySnapshot) -> Result<(), NetError> {
    finite3(
        entity.translation,
        "translation contains a non-finite value",
    )?;
    finite4(entity.rotation_xyzw, "rotation contains a non-finite value")?;
    finite3(entity.scale, "scale contains a non-finite value")?;
    Ok(())
}

/// Validate a snapshot's entity list for delta matching: count cap, finite
/// components, and unique packed ids (delta matching is by id, so a
/// duplicate id is ambiguous and rejected). Returns the id set.
fn validate_unique_finite(
    entities: &[EntitySnapshot],
    duplicate_message: &'static str,
) -> Result<HashSet<u64>, NetError> {
    if entities.len() > MAX_SNAPSHOT_ENTITIES {
        return Err(NetError::InvalidSnapshot(
            "entity count exceeds MAX_SNAPSHOT_ENTITIES",
        ));
    }
    let mut ids = HashSet::with_capacity(entities.len());
    for entity in entities {
        validate_entity(entity)?;
        if !ids.insert(entity.entity) {
            return Err(NetError::InvalidSnapshot(duplicate_message));
        }
    }
    Ok(ids)
}

/// Bit-exact component equality (10 × `f32::to_bits`): `-0.0` vs `0.0` and
/// different NaN payloads count as changes even though `==` would not.
fn entity_bits_eq(a: &EntitySnapshot, b: &EntitySnapshot) -> bool {
    a.translation
        .iter()
        .zip(&b.translation)
        .all(|(x, y)| x.to_bits() == y.to_bits())
        && a.rotation_xyzw
            .iter()
            .zip(&b.rotation_xyzw)
            .all(|(x, y)| x.to_bits() == y.to_bits())
        && a.scale
            .iter()
            .zip(&b.scale)
            .all(|(x, y)| x.to_bits() == y.to_bits())
}

fn push_entity_record(out: &mut Vec<u8>, entity: &EntitySnapshot) {
    out.extend_from_slice(&entity.entity.to_le_bytes());
    for value in entity.translation {
        out.extend_from_slice(&value.to_le_bytes());
    }
    for value in entity.rotation_xyzw {
        out.extend_from_slice(&value.to_le_bytes());
    }
    for value in entity.scale {
        out.extend_from_slice(&value.to_le_bytes());
    }
}

fn read_entity_record(bytes: &[u8], offset: usize) -> Result<EntitySnapshot, NetError> {
    let entity = EntitySnapshot {
        entity: read_u64(bytes, offset)?,
        translation: [
            read_f32(bytes, offset + 8)?,
            read_f32(bytes, offset + 12)?,
            read_f32(bytes, offset + 16)?,
        ],
        rotation_xyzw: [
            read_f32(bytes, offset + 20)?,
            read_f32(bytes, offset + 24)?,
            read_f32(bytes, offset + 28)?,
            read_f32(bytes, offset + 32)?,
        ],
        scale: [
            read_f32(bytes, offset + 36)?,
            read_f32(bytes, offset + 40)?,
            read_f32(bytes, offset + 44)?,
        ],
    };
    validate_entity(&entity)?;
    Ok(entity)
}

fn count_u32(count: usize) -> Result<u32, NetError> {
    u32::try_from(count)
        .map_err(|_| NetError::InvalidSnapshot("entity count exceeds MAX_SNAPSHOT_ENTITIES"))
}

/// Encode `snap` into its wire bytes (`8 + 48 × count` bytes).
///
/// # Errors
/// * [`NetError::InvalidSnapshot`] when `entities.len() >
///   MAX_SNAPSHOT_ENTITIES`, or any transform component is non-finite
///   (NaN or ±∞).
pub fn encode_snapshot(snap: &Snapshot) -> Result<Vec<u8>, NetError> {
    let count = u32::try_from(snap.entities.len())
        .map_err(|_| NetError::InvalidSnapshot("entity count exceeds MAX_SNAPSHOT_ENTITIES"))?;
    if snap.entities.len() > MAX_SNAPSHOT_ENTITIES {
        return Err(NetError::InvalidSnapshot(
            "entity count exceeds MAX_SNAPSHOT_ENTITIES",
        ));
    }
    for entity in &snap.entities {
        validate_entity(entity)?;
    }
    let mut out =
        Vec::with_capacity(SNAPSHOT_HEADER_LEN + snap.entities.len() * SNAPSHOT_ENTITY_LEN);
    out.extend_from_slice(&snap.tick.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    for entity in &snap.entities {
        push_entity_record(&mut out, entity);
    }
    Ok(out)
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32, NetError> {
    let slice = bytes.get(offset..offset + 4).ok_or(NetError::Truncated)?;
    let mut arr = [0u8; 4];
    arr.copy_from_slice(slice);
    Ok(u32::from_le_bytes(arr))
}

fn read_u64(bytes: &[u8], offset: usize) -> Result<u64, NetError> {
    let slice = bytes.get(offset..offset + 8).ok_or(NetError::Truncated)?;
    let mut arr = [0u8; 8];
    arr.copy_from_slice(slice);
    Ok(u64::from_le_bytes(arr))
}

fn read_f32(bytes: &[u8], offset: usize) -> Result<f32, NetError> {
    let slice = bytes.get(offset..offset + 4).ok_or(NetError::Truncated)?;
    let mut arr = [0u8; 4];
    arr.copy_from_slice(slice);
    Ok(f32::from_le_bytes(arr))
}

/// Decode snapshot wire bytes produced by [`encode_snapshot`].
///
/// Strict bounds: shorter than the 8-byte header or shorter than
/// `8 + count × 48` total is [`NetError::Truncated`]; a count above
/// [`MAX_SNAPSHOT_ENTITIES`], any non-finite transform value, or any
/// trailing bytes after the last entity is
/// [`NetError::InvalidSnapshot`].
pub fn decode_snapshot(bytes: &[u8]) -> Result<Snapshot, NetError> {
    if bytes.len() < SNAPSHOT_HEADER_LEN {
        return Err(NetError::Truncated);
    }
    let tick = read_u32(bytes, 0)?;
    let count_raw = read_u32(bytes, 4)?;
    let count = usize::try_from(count_raw)
        .map_err(|_| NetError::InvalidSnapshot("entity count exceeds MAX_SNAPSHOT_ENTITIES"))?;
    if count > MAX_SNAPSHOT_ENTITIES {
        return Err(NetError::InvalidSnapshot(
            "entity count exceeds MAX_SNAPSHOT_ENTITIES",
        ));
    }
    let expected = count
        .checked_mul(SNAPSHOT_ENTITY_LEN)
        .and_then(|body| body.checked_add(SNAPSHOT_HEADER_LEN))
        .ok_or(NetError::InvalidSnapshot("snapshot length overflow"))?;
    if bytes.len() < expected {
        return Err(NetError::Truncated);
    }
    if bytes.len() > expected {
        return Err(NetError::InvalidSnapshot(
            "trailing bytes after snapshot entities",
        ));
    }
    let mut entities = Vec::with_capacity(count);
    let mut offset = SNAPSHOT_HEADER_LEN;
    for _ in 0..count {
        entities.push(read_entity_record(bytes, offset)?);
        offset += SNAPSHOT_ENTITY_LEN;
    }
    Ok(Snapshot { tick, entities })
}

/// Encode `full` as a delta against `baseline` (see the module docs for the
/// byte layout: 16-byte header, changed records, removed ids).
///
/// Changed = entities in `full` whose packed id is absent from `baseline`
/// or whose components differ by bits; removed = baseline ids absent from
/// `full`. Equal ticks are allowed (identical states yield an empty delta).
///
/// # Errors
/// [`NetError::InvalidSnapshot`] when `baseline.tick > full.tick`
/// (`"baseline newer than snapshot"`), either snapshot exceeds
/// [`MAX_SNAPSHOT_ENTITIES`], either contains a duplicate packed id or a
/// non-finite component.
pub fn encode_delta(full: &Snapshot, baseline: &Snapshot) -> Result<Vec<u8>, NetError> {
    if baseline.tick > full.tick {
        return Err(NetError::InvalidSnapshot("baseline newer than snapshot"));
    }
    let full_ids =
        validate_unique_finite(&full.entities, "snapshot contains a duplicate entity id")?;
    validate_unique_finite(
        &baseline.entities,
        "baseline contains a duplicate entity id",
    )?;
    let baseline_by_id: HashMap<u64, &EntitySnapshot> = baseline
        .entities
        .iter()
        .map(|entity| (entity.entity, entity))
        .collect();

    let mut changed: Vec<&EntitySnapshot> = Vec::new();
    for entity in &full.entities {
        let is_changed = match baseline_by_id.get(&entity.entity) {
            None => true,
            Some(previous) => !entity_bits_eq(entity, previous),
        };
        if is_changed {
            changed.push(entity);
        }
    }
    let removed: Vec<u64> = baseline
        .entities
        .iter()
        .map(|entity| entity.entity)
        .filter(|id| !full_ids.contains(id))
        .collect();

    let changed_count = count_u32(changed.len())?;
    let removed_count = count_u32(removed.len())?;
    let capacity = SNAPSHOT_DELTA_HEADER_LEN
        + changed.len() * SNAPSHOT_ENTITY_LEN
        + removed.len() * SNAPSHOT_REMOVED_ID_LEN;
    let mut out = Vec::with_capacity(capacity);
    out.extend_from_slice(&full.tick.to_le_bytes());
    out.extend_from_slice(&baseline.tick.to_le_bytes());
    out.extend_from_slice(&changed_count.to_le_bytes());
    out.extend_from_slice(&removed_count.to_le_bytes());
    for entity in changed {
        push_entity_record(&mut out, entity);
    }
    for id in removed {
        out.extend_from_slice(&id.to_le_bytes());
    }
    Ok(out)
}

/// Decode delta wire bytes from [`encode_delta`] against `baseline`,
/// reconstructing the full snapshot at the delta's tick. Result entities
/// are sorted by packed id (canonical; differs from sender order for full
/// snapshots — see the module docs).
///
/// Strict bounds mirror [`decode_snapshot`]: shorter than the 16-byte
/// header or than `16 + 48×changed + 8×removed` is
/// [`NetError::Truncated`]; a count above [`MAX_SNAPSHOT_ENTITIES`]
/// (including the reconstructed survivors + added total), trailing bytes,
/// or any non-finite wire value is [`NetError::InvalidSnapshot`].
///
/// # Errors
/// [`NetError::InvalidSnapshot`] with `"baseline mismatch"` when the wire
/// baseline tick differs from `baseline.tick`,
/// `"baseline newer than snapshot"` when the delta tick is older than the
/// baseline, or a rule-naming message for an unknown/duplicate removed or
/// changed id, an id present in both lists, a duplicate/non-finite/over-cap
/// baseline, or a non-finite changed record.
/// Parsed changed-records / removed-ids sections of a delta.
struct DeltaSections {
    changed: Vec<EntitySnapshot>,
    changed_ids: HashSet<u64>,
    removed_ids: Vec<u64>,
}

/// Parse the changed-records and removed-ids sections of a length-checked
/// delta (section order: changed records, then removed ids).
fn read_delta_sections(
    bytes: &[u8],
    baseline_ids: &HashSet<u64>,
    changed_count: usize,
    removed_count: usize,
) -> Result<DeltaSections, NetError> {
    let mut changed: Vec<EntitySnapshot> = Vec::with_capacity(changed_count);
    let mut offset = SNAPSHOT_DELTA_HEADER_LEN;
    for _ in 0..changed_count {
        changed.push(read_entity_record(bytes, offset)?);
        offset += SNAPSHOT_ENTITY_LEN;
    }
    let mut changed_ids: HashSet<u64> = HashSet::with_capacity(changed_count);
    for entity in &changed {
        if !changed_ids.insert(entity.entity) {
            return Err(NetError::InvalidSnapshot(
                "duplicate entity id in delta changed records",
            ));
        }
    }

    let mut removed_ids: Vec<u64> = Vec::with_capacity(removed_count);
    let mut removed_set: HashSet<u64> = HashSet::with_capacity(removed_count);
    for _ in 0..removed_count {
        let id = read_u64(bytes, offset)?;
        offset += SNAPSHOT_REMOVED_ID_LEN;
        if !baseline_ids.contains(&id) {
            return Err(NetError::InvalidSnapshot(
                "removed entity id not in baseline",
            ));
        }
        if !removed_set.insert(id) {
            return Err(NetError::InvalidSnapshot(
                "duplicate entity id in delta removed list",
            ));
        }
        removed_ids.push(id);
    }
    if changed_ids.iter().any(|id| removed_set.contains(id)) {
        return Err(NetError::InvalidSnapshot(
            "entity id in both changed and removed lists",
        ));
    }
    Ok(DeltaSections {
        changed,
        changed_ids,
        removed_ids,
    })
}

pub fn decode_delta(bytes: &[u8], baseline: &Snapshot) -> Result<Snapshot, NetError> {
    if bytes.len() < SNAPSHOT_DELTA_HEADER_LEN {
        return Err(NetError::Truncated);
    }
    let tick = read_u32(bytes, 0)?;
    let baseline_tick = read_u32(bytes, 4)?;
    if baseline_tick != baseline.tick {
        return Err(NetError::InvalidSnapshot("baseline mismatch"));
    }
    if tick < baseline_tick {
        return Err(NetError::InvalidSnapshot("baseline newer than snapshot"));
    }
    let changed_count = usize::try_from(read_u32(bytes, 8)?)
        .map_err(|_| NetError::InvalidSnapshot("entity count exceeds MAX_SNAPSHOT_ENTITIES"))?;
    let removed_count = usize::try_from(read_u32(bytes, 12)?)
        .map_err(|_| NetError::InvalidSnapshot("entity count exceeds MAX_SNAPSHOT_ENTITIES"))?;
    if changed_count > MAX_SNAPSHOT_ENTITIES || removed_count > MAX_SNAPSHOT_ENTITIES {
        return Err(NetError::InvalidSnapshot(
            "entity count exceeds MAX_SNAPSHOT_ENTITIES",
        ));
    }
    let expected = changed_count
        .checked_mul(SNAPSHOT_ENTITY_LEN)
        .and_then(|body| {
            removed_count
                .checked_mul(SNAPSHOT_REMOVED_ID_LEN)
                .and_then(|removed| body.checked_add(removed))
        })
        .and_then(|body| body.checked_add(SNAPSHOT_DELTA_HEADER_LEN))
        .ok_or(NetError::InvalidSnapshot("delta length overflow"))?;
    if bytes.len() < expected {
        return Err(NetError::Truncated);
    }
    if bytes.len() > expected {
        return Err(NetError::InvalidSnapshot("trailing bytes after delta"));
    }

    let baseline_ids = validate_unique_finite(
        &baseline.entities,
        "baseline contains a duplicate entity id",
    )?;
    let DeltaSections {
        changed,
        changed_ids,
        removed_ids,
    } = read_delta_sections(bytes, &baseline_ids, changed_count, removed_count)?;

    // Reconstructed-total cap: baseline survivors plus genuinely new ids.
    let survivors = baseline
        .entities
        .len()
        .checked_sub(removed_ids.len())
        .ok_or(NetError::InvalidSnapshot(
            "removed count exceeds baseline entities",
        ))?;
    let added = changed_ids.difference(&baseline_ids).count();
    let total = survivors
        .checked_add(added)
        .ok_or(NetError::InvalidSnapshot(
            "entity count exceeds MAX_SNAPSHOT_ENTITIES",
        ))?;
    if total > MAX_SNAPSHOT_ENTITIES {
        return Err(NetError::InvalidSnapshot(
            "entity count exceeds MAX_SNAPSHOT_ENTITIES",
        ));
    }

    let mut by_id: BTreeMap<u64, EntitySnapshot> = baseline
        .entities
        .iter()
        .map(|entity| (entity.entity, *entity))
        .collect();
    for id in &removed_ids {
        by_id.remove(id);
    }
    for entity in changed {
        by_id.insert(entity.entity, entity);
    }
    Ok(Snapshot {
        tick,
        entities: by_id.into_values().collect(),
    })
}

/// Encode `full` in the kind-prefixed `*_any` migration format: one kind
/// byte ([`SNAPSHOT_KIND_FULL`]/[`SNAPSHOT_KIND_DELTA`]) + the bare payload.
///
/// With `baseline = Some(..)` the payload is always a delta (use
/// [`SnapshotDeltas`] for size-based full/delta choice); with `None` it is
/// always a full snapshot. The result is one byte longer than the bare
/// [`encode_snapshot`]/[`encode_delta`] payload.
///
/// # Errors
/// Propagates [`encode_snapshot`]/[`encode_delta`] validation failures.
pub fn encode_snapshot_any(
    full: &Snapshot,
    baseline: Option<&Snapshot>,
) -> Result<Vec<u8>, NetError> {
    let (kind, payload) = match baseline {
        Some(baseline) => (SNAPSHOT_KIND_DELTA, encode_delta(full, baseline)?),
        None => (SNAPSHOT_KIND_FULL, encode_snapshot(full)?),
    };
    let mut out = Vec::with_capacity(payload.len() + 1);
    out.push(kind);
    out.extend_from_slice(&payload);
    Ok(out)
}

/// Decode kind-prefixed `*_any` bytes from [`encode_snapshot_any`].
///
/// `SNAPSHOT_KIND_FULL` ignores `baseline` entirely (this is what makes a
/// forced full resync recover a receiver whose baseline went stale);
/// `SNAPSHOT_KIND_DELTA` requires `Some(baseline)`.
///
/// # Errors
/// [`NetError::Truncated`] for empty input or a truncated payload;
/// [`NetError::InvalidSnapshot`] with `"unknown snapshot kind"` for a kind
/// byte other than 0/1, `"delta snapshot requires a baseline"` for a delta
/// without one, or any [`decode_snapshot`]/[`decode_delta`] failure.
pub fn decode_snapshot_any(
    bytes: &[u8],
    baseline: Option<&Snapshot>,
) -> Result<Snapshot, NetError> {
    let Some((&kind, payload)) = bytes.split_first() else {
        return Err(NetError::Truncated);
    };
    match kind {
        SNAPSHOT_KIND_FULL => decode_snapshot(payload),
        SNAPSHOT_KIND_DELTA => match baseline {
            Some(baseline) => decode_delta(payload, baseline),
            None => Err(NetError::InvalidSnapshot(
                "delta snapshot requires a baseline",
            )),
        },
        _ => Err(NetError::InvalidSnapshot("unknown snapshot kind")),
    }
}

/// Kind byte of an `*_any`-prefixed snapshot buffer
/// ([`SNAPSHOT_KIND_FULL`]/[`SNAPSHOT_KIND_DELTA`]), or `None` when the
/// buffer is empty or its first byte is neither. Sniffs the kind byte only;
/// payload validity is [`decode_snapshot_any`]'s job. Bare v1
/// [`encode_snapshot`] output has no kind byte and must not be passed here.
#[must_use]
pub fn snapshot_kind_of(bytes: &[u8]) -> Option<u8> {
    match bytes.first() {
        Some(&kind) if kind == SNAPSHOT_KIND_FULL || kind == SNAPSHOT_KIND_DELTA => Some(kind),
        _ => None,
    }
}

/// Whether an `*_any`-prefixed buffer is a delta
/// (`snapshot_kind_of(bytes) == Some(SNAPSHOT_KIND_DELTA)`).
#[must_use]
pub fn is_delta(bytes: &[u8]) -> bool {
    snapshot_kind_of(bytes) == Some(SNAPSHOT_KIND_DELTA)
}

/// One encoded snapshot returned by [`SnapshotDeltas::encode_next`]: the
/// kind-prefixed wire bytes plus their decoded kind and tick, so callers
/// (and tests) can observe the full/delta choice without re-sniffing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeltaEncoded {
    /// Kind-prefixed wire bytes (see [`encode_snapshot_any`]).
    pub bytes: Vec<u8>,
    /// [`SNAPSHOT_KIND_FULL`] or [`SNAPSHOT_KIND_DELTA`].
    pub kind: u8,
    /// Tick of the encoded full snapshot.
    pub tick: u32,
}

impl DeltaEncoded {
    /// Whether this encoding is a delta against the tracker's baseline.
    #[must_use]
    pub fn is_delta(&self) -> bool {
        self.kind == SNAPSHOT_KIND_DELTA
    }

    /// Whether this encoding is a full snapshot.
    #[must_use]
    pub fn is_full(&self) -> bool {
        self.kind == SNAPSHOT_KIND_FULL
    }
}

/// Local one-baseline delta tracker (see the module docs for the sender /
/// receiver mirroring rules and the forced-full resync policy). Holds
/// exactly one snapshot clone.
///
/// # Errors
/// [`SnapshotDeltas::encode_next`] propagates [`NetError::InvalidSnapshot`]
/// from encoding validation (over-cap, duplicate id, non-finite) and never
/// advances the baseline on failure. [`SnapshotDeltas::decode_next`]
/// propagates [`decode_snapshot_any`] failures (including baseline
/// mismatch after a lost delta) and leaves the baseline untouched then.
#[derive(Debug, Clone, PartialEq)]
pub struct SnapshotDeltas {
    baseline: Option<Snapshot>,
    encodes_since_full: u32,
    last_full_tick: Option<u32>,
}

impl Default for SnapshotDeltas {
    fn default() -> Self {
        Self::new()
    }
}

impl SnapshotDeltas {
    /// Empty tracker: no baseline (first encode is a full snapshot, first
    /// delta decode fails until a full arrives).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            baseline: None,
            encodes_since_full: 0,
            last_full_tick: None,
        }
    }

    /// The current baseline snapshot (`None` before the first successful
    /// encode/decode).
    #[must_use]
    pub fn baseline(&self) -> Option<&Snapshot> {
        self.baseline.as_ref()
    }

    /// Tick of the current baseline, if any.
    #[must_use]
    pub fn baseline_tick(&self) -> Option<u32> {
        self.baseline.as_ref().map(|baseline| baseline.tick)
    }

    /// Forget the baseline and resync counters (next encode is a full
    /// snapshot; next delta decode requires a full first).
    pub fn reset(&mut self) {
        self.baseline = None;
        self.encodes_since_full = 0;
        self.last_full_tick = None;
    }

    /// Encode `full`, choosing a delta against the stored baseline only
    /// when it is strictly older-ticked and strictly smaller than the full
    /// payload; otherwise a full snapshot. The resync policy in the module
    /// docs forces a full at least every [`FULL_RESYNC_INTERVAL`] ticks /
    /// encodes. On success the stored baseline becomes a clone of `full`.
    pub fn encode_next(&mut self, full: &Snapshot) -> Result<DeltaEncoded, NetError> {
        let mut force_full = self.encodes_since_full >= FULL_RESYNC_INTERVAL;
        if let Some(last_full_tick) = self.last_full_tick
            && full.tick >= last_full_tick
            && full.tick - last_full_tick >= FULL_RESYNC_INTERVAL
        {
            force_full = true;
        }

        let (kind, payload) = if force_full {
            (SNAPSHOT_KIND_FULL, encode_snapshot(full)?)
        } else {
            match self.baseline.as_ref() {
                Some(baseline) if baseline.tick < full.tick => {
                    let delta = encode_delta(full, baseline)?;
                    let full_len = SNAPSHOT_HEADER_LEN + full.entities.len() * SNAPSHOT_ENTITY_LEN;
                    if delta.len() < full_len {
                        (SNAPSHOT_KIND_DELTA, delta)
                    } else {
                        (SNAPSHOT_KIND_FULL, encode_snapshot(full)?)
                    }
                }
                _ => (SNAPSHOT_KIND_FULL, encode_snapshot(full)?),
            }
        };

        if kind == SNAPSHOT_KIND_FULL {
            self.last_full_tick = Some(full.tick);
            self.encodes_since_full = 0;
        } else {
            self.encodes_since_full = self.encodes_since_full.saturating_add(1);
        }
        self.baseline = Some(full.clone());

        let mut bytes = Vec::with_capacity(payload.len() + 1);
        bytes.push(kind);
        bytes.extend_from_slice(&payload);
        Ok(DeltaEncoded {
            bytes,
            kind,
            tick: full.tick,
        })
    }

    /// Decode one `*_any` buffer against the stored baseline. On success
    /// the stored baseline becomes a clone of the decoded snapshot; on
    /// failure it is left untouched (the caller surfaces the error and
    /// waits for the sender's next forced full — see the module docs).
    pub fn decode_next(&mut self, bytes: &[u8]) -> Result<Snapshot, NetError> {
        let decoded = decode_snapshot_any(bytes, self.baseline.as_ref())?;
        self.baseline = Some(decoded.clone());
        Ok(decoded)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entity(packed: u64, base: f32) -> EntitySnapshot {
        EntitySnapshot {
            entity: packed,
            translation: [base, base + 0.25, -base],
            rotation_xyzw: [0.0, 0.5, -0.5, 1.0],
            scale: [1.0, 2.0, 3.0],
        }
    }

    fn assert_bits_eq(a: &Snapshot, b: &Snapshot) {
        assert_eq!(a.tick, b.tick);
        assert_eq!(a.entities.len(), b.entities.len());
        for (ea, eb) in a.entities.iter().zip(b.entities.iter()) {
            assert_eq!(ea.entity, eb.entity);
            for (x, y) in ea.translation.iter().zip(eb.translation.iter()) {
                assert_eq!(x.to_bits(), y.to_bits(), "translation bits");
            }
            for (x, y) in ea.rotation_xyzw.iter().zip(eb.rotation_xyzw.iter()) {
                assert_eq!(x.to_bits(), y.to_bits(), "rotation bits");
            }
            for (x, y) in ea.scale.iter().zip(eb.scale.iter()) {
                assert_eq!(x.to_bits(), y.to_bits(), "scale bits");
            }
        }
    }

    #[test]
    fn snapshot_roundtrip_three_entities_exact_bits() {
        let snap = Snapshot {
            tick: 0xAABB_CCDD,
            entities: vec![
                entity(0x0000_0001_0000_0000, 1.5),
                entity(0x0000_0002_FFFF_FFFF, -2.75),
                EntitySnapshot {
                    entity: 0,
                    translation: [0.0, -0.0, f32::MIN_POSITIVE],
                    rotation_xyzw: [f32::MAX, -1.0, 0.125, 42.0],
                    scale: [0.5, 0.25, 1.0],
                },
            ],
        };
        let encoded = encode_snapshot(&snap).expect("encode");
        assert_eq!(encoded.len(), 8 + 3 * 48);
        // Header pins layout before the per-entity table.
        assert_eq!(&encoded[0..4], &snap.tick.to_le_bytes());
        assert_eq!(&encoded[4..8], &3u32.to_le_bytes());
        assert_eq!(&encoded[8..16], &snap.entities[0].entity.to_le_bytes());
        let decoded = decode_snapshot(&encoded).expect("decode");
        assert_bits_eq(&snap, &decoded);
    }

    #[test]
    fn snapshot_empty_roundtrips() {
        let snap = Snapshot {
            tick: 7,
            entities: Vec::new(),
        };
        let encoded = encode_snapshot(&snap).expect("encode empty");
        assert_eq!(encoded.len(), SNAPSHOT_HEADER_LEN);
        assert_bits_eq(&snap, &decode_snapshot(&encoded).expect("decode empty"));
    }

    #[test]
    fn snapshot_encode_rejects_count_over_cap_and_non_finite() {
        let over = Snapshot {
            tick: 1,
            entities: vec![entity(1, 0.0); MAX_SNAPSHOT_ENTITIES + 1],
        };
        assert!(matches!(
            encode_snapshot(&over),
            Err(NetError::InvalidSnapshot(
                "entity count exceeds MAX_SNAPSHOT_ENTITIES"
            ))
        ));

        for bad in [
            EntitySnapshot {
                translation: [f32::NAN, 0.0, 0.0],
                ..entity(9, 0.0)
            },
            EntitySnapshot {
                rotation_xyzw: [0.0, f32::NAN, 0.0, 1.0],
                ..entity(9, 0.0)
            },
            EntitySnapshot {
                scale: [1.0, 1.0, f32::INFINITY],
                ..entity(9, 0.0)
            },
        ] {
            let snap = Snapshot {
                tick: 2,
                entities: vec![bad],
            };
            assert!(
                matches!(encode_snapshot(&snap), Err(NetError::InvalidSnapshot(_))),
                "non-finite must Err: {snap:?}"
            );
        }
    }

    #[test]
    fn snapshot_decode_malformed_table() {
        let good_snap = Snapshot {
            tick: 3,
            entities: vec![entity(11, 0.5), entity(12, 1.5)],
        };
        let good = encode_snapshot(&good_snap).expect("encode");

        // Truncated: empty, mid-header, and one byte short of the body.
        for truncated in [
            &[][..],
            &good[..SNAPSHOT_HEADER_LEN - 1],
            &good[..good.len() - 1],
        ] {
            assert!(
                matches!(decode_snapshot(truncated), Err(NetError::Truncated)),
                "truncated len {} must Err(Truncated)",
                truncated.len()
            );
        }

        // Bad count: header claims MAX + 1 entities (body would also be
        // short, but the cap check fires first and is InvalidSnapshot).
        let over_cap_count = u32::try_from(MAX_SNAPSHOT_ENTITIES + 1).expect("count fits u32");
        let mut bad_count = Vec::new();
        bad_count.extend_from_slice(&9u32.to_le_bytes());
        bad_count.extend_from_slice(&over_cap_count.to_le_bytes());
        assert!(matches!(
            decode_snapshot(&bad_count),
            Err(NetError::InvalidSnapshot(
                "entity count exceeds MAX_SNAPSHOT_ENTITIES"
            ))
        ));

        // Trailing bytes: one extra byte past the last entity is strict-Err.
        let mut trailing = good.clone();
        trailing.push(0xFF);
        assert!(matches!(
            decode_snapshot(&trailing),
            Err(NetError::InvalidSnapshot(
                "trailing bytes after snapshot entities"
            ))
        ));

        // Non-finite on the wire: patch entity 0's first translation f32
        // with NaN bits.
        let mut nan_wire = good.clone();
        nan_wire[8 + 8..8 + 12].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(matches!(
            decode_snapshot(&nan_wire),
            Err(NetError::InvalidSnapshot(_))
        ));

        // Untruncated, untrailing buffer still decodes exactly.
        assert_bits_eq(&good_snap, &decode_snapshot(&good).expect("decode good"));
    }

    // ---- delta codec (ack-baseline) ----

    #[allow(clippy::cast_precision_loss)] // small test ticks, exact in f32
    fn tick_as_f32(tick: u32) -> f32 {
        tick as f32
    }

    /// Baseline ids {30, 10, 20} at tick 10 (deliberately unsorted);
    /// full changes 20, keeps 10, adds 40, removes 30 at tick 11.
    fn delta_fixture() -> (Snapshot, Snapshot) {
        let baseline = Snapshot {
            tick: 10,
            entities: vec![entity(30, 3.0), entity(10, 1.0), entity(20, 2.0)],
        };
        let full = Snapshot {
            tick: 11,
            entities: vec![entity(20, 99.0), entity(10, 1.0), entity(40, 4.0)],
        };
        (baseline, full)
    }

    fn moving_snapshot(tick: u32, moving: f32) -> Snapshot {
        Snapshot {
            tick,
            entities: vec![entity(10, moving), entity(20, 2.0), entity(30, 3.0)],
        }
    }

    #[test]
    fn delta_roundtrip_change_add_remove_sorted() {
        let (baseline, full) = delta_fixture();
        let delta = encode_delta(&full, &baseline).expect("encode delta");
        // Header pins layout: tick, baseline_tick, changed=2, removed=1.
        assert_eq!(&delta[0..4], &11u32.to_le_bytes());
        assert_eq!(&delta[4..8], &10u32.to_le_bytes());
        assert_eq!(&delta[8..12], &2u32.to_le_bytes());
        assert_eq!(&delta[12..16], &1u32.to_le_bytes());
        assert_eq!(delta.len(), 16 + 2 * 48 + 8);
        let full_len = encode_snapshot(&full).expect("encode full").len();
        assert_eq!(full_len, 8 + 3 * 48);
        assert!(
            delta.len() < full_len,
            "delta {} !< full {full_len}",
            delta.len()
        );

        // Expected reconstruction is sorted by packed id: 10 kept, 20 changed, 40 added.
        let expected = Snapshot {
            tick: 11,
            entities: vec![entity(10, 1.0), entity(20, 99.0), entity(40, 4.0)],
        };
        let decoded = decode_delta(&delta, &baseline).expect("decode delta");
        assert_bits_eq(&expected, &decoded);
        let ids: Vec<u64> = decoded.entities.iter().map(|e| e.entity).collect();
        assert_eq!(ids, vec![10, 20, 40]);
    }

    #[test]
    fn delta_equal_tick_identical_is_empty() {
        let baseline = Snapshot {
            tick: 5,
            entities: vec![entity(1, 1.0), entity(2, 2.0)],
        };
        let full = baseline.clone();
        let delta = encode_delta(&full, &baseline).expect("encode equal-tick delta");
        assert_eq!(delta.len(), SNAPSHOT_DELTA_HEADER_LEN);
        assert_eq!(&delta[8..12], &0u32.to_le_bytes());
        assert_eq!(&delta[12..16], &0u32.to_le_bytes());
        assert_bits_eq(&full, &decode_delta(&delta, &baseline).expect("decode"));
    }

    #[test]
    fn delta_baseline_newer_than_snapshot_err() {
        let (baseline, mut full) = delta_fixture();
        full.tick = 9; // baseline tick is 10
        assert!(matches!(
            encode_delta(&full, &baseline),
            Err(NetError::InvalidSnapshot("baseline newer than snapshot"))
        ));
    }

    #[test]
    fn delta_decode_baseline_mismatch_err() {
        let (baseline, full) = delta_fixture();
        let delta = encode_delta(&full, &baseline).expect("encode delta");
        let mut wrong_baseline = baseline.clone();
        wrong_baseline.tick = 9; // wire field says 10
        assert!(matches!(
            decode_delta(&delta, &wrong_baseline),
            Err(NetError::InvalidSnapshot("baseline mismatch"))
        ));
    }

    #[test]
    fn delta_encode_rejects_non_finite_and_duplicate_ids() {
        let (baseline, _full) = delta_fixture();
        let nan_full = Snapshot {
            tick: 11,
            entities: vec![EntitySnapshot {
                translation: [f32::NAN, 0.0, 0.0],
                ..entity(10, 1.0)
            }],
        };
        assert!(matches!(
            encode_delta(&nan_full, &baseline),
            Err(NetError::InvalidSnapshot(_))
        ));
        let dup_full = Snapshot {
            tick: 11,
            entities: vec![entity(10, 1.0), entity(10, 2.0)],
        };
        assert!(matches!(
            encode_delta(&dup_full, &baseline),
            Err(NetError::InvalidSnapshot(
                "snapshot contains a duplicate entity id"
            ))
        ));
        let mut dup_baseline = baseline.clone();
        dup_baseline.entities.push(entity(10, 7.0));
        let ok_full = Snapshot {
            tick: 11,
            entities: vec![entity(10, 1.0)],
        };
        assert!(matches!(
            encode_delta(&ok_full, &dup_baseline),
            Err(NetError::InvalidSnapshot(
                "baseline contains a duplicate entity id"
            ))
        ));
    }

    #[test]
    fn delta_decode_malformed_table() {
        let (baseline, full) = delta_fixture();
        let good = encode_delta(&full, &baseline).expect("encode delta");

        for truncated in [
            &[][..],
            &good[..SNAPSHOT_DELTA_HEADER_LEN - 1],
            &good[..good.len() - 1],
        ] {
            assert!(
                matches!(decode_delta(truncated, &baseline), Err(NetError::Truncated)),
                "truncated len {} must Err(Truncated)",
                truncated.len()
            );
        }

        let mut trailing = good.clone();
        trailing.push(0xFF);
        assert!(matches!(
            decode_delta(&trailing, &baseline),
            Err(NetError::InvalidSnapshot("trailing bytes after delta"))
        ));

        let over_cap = u32::try_from(MAX_SNAPSHOT_ENTITIES + 1).expect("count fits u32");
        let mut bad_changed = good.clone();
        bad_changed[8..12].copy_from_slice(&over_cap.to_le_bytes());
        assert!(matches!(
            decode_delta(&bad_changed, &baseline),
            Err(NetError::InvalidSnapshot(
                "entity count exceeds MAX_SNAPSHOT_ENTITIES"
            ))
        ));
        let mut bad_removed = good.clone();
        bad_removed[12..16].copy_from_slice(&over_cap.to_le_bytes());
        assert!(matches!(
            decode_delta(&bad_removed, &baseline),
            Err(NetError::InvalidSnapshot(
                "entity count exceeds MAX_SNAPSHOT_ENTITIES"
            ))
        ));

        // NaN in the first changed record's translation.
        let mut nan_wire = good.clone();
        let nan_at = SNAPSHOT_DELTA_HEADER_LEN + 8;
        nan_wire[nan_at..nan_at + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(matches!(
            decode_delta(&nan_wire, &baseline),
            Err(NetError::InvalidSnapshot(_))
        ));

        // Removed id unknown to the baseline (removed section starts after
        // the two changed records).
        let removed_at = SNAPSHOT_DELTA_HEADER_LEN + 2 * SNAPSHOT_ENTITY_LEN;
        let mut unknown_removed = good.clone();
        unknown_removed[removed_at..removed_at + 8].copy_from_slice(&999u64.to_le_bytes());
        assert!(matches!(
            decode_delta(&unknown_removed, &baseline),
            Err(NetError::InvalidSnapshot(
                "removed entity id not in baseline"
            ))
        ));

        // Duplicate changed record id (second record id := first record id).
        let mut dup_changed = good.clone();
        dup_changed[SNAPSHOT_DELTA_HEADER_LEN + SNAPSHOT_ENTITY_LEN
            ..SNAPSHOT_DELTA_HEADER_LEN + SNAPSHOT_ENTITY_LEN + 8]
            .copy_from_slice(&good[SNAPSHOT_DELTA_HEADER_LEN..SNAPSHOT_DELTA_HEADER_LEN + 8]);
        assert!(matches!(
            decode_delta(&dup_changed, &baseline),
            Err(NetError::InvalidSnapshot(
                "duplicate entity id in delta changed records"
            ))
        ));

        // Id in both lists: first changed record id := removed id 30.
        let mut both = good.clone();
        both[SNAPSHOT_DELTA_HEADER_LEN..SNAPSHOT_DELTA_HEADER_LEN + 8]
            .copy_from_slice(&30u64.to_le_bytes());
        assert!(matches!(
            decode_delta(&both, &baseline),
            Err(NetError::InvalidSnapshot(
                "entity id in both changed and removed lists"
            ))
        ));

        // Duplicate ids inside the supplied baseline.
        let mut dup_baseline = baseline.clone();
        dup_baseline.entities.push(entity(10, 7.0));
        assert!(matches!(
            decode_delta(&good, &dup_baseline),
            Err(NetError::InvalidSnapshot(
                "baseline contains a duplicate entity id"
            ))
        ));

        // Unmutated delta still decodes.
        assert!(decode_delta(&good, &baseline).is_ok());
    }

    #[test]
    fn delta_decode_reconstructed_total_over_cap_err() {
        // MAX baseline survivors + 1 added id exceeds the entity cap.
        let max_count = u64::try_from(MAX_SNAPSHOT_ENTITIES).expect("count fits u64");
        let big_baseline = Snapshot {
            tick: 10,
            entities: (0..max_count).map(|id| entity(id, 0.0)).collect(),
        };
        let mut over_total = Vec::new();
        over_total.extend_from_slice(&11u32.to_le_bytes());
        over_total.extend_from_slice(&10u32.to_le_bytes());
        over_total.extend_from_slice(&1u32.to_le_bytes());
        over_total.extend_from_slice(&0u32.to_le_bytes());
        let one = Snapshot {
            tick: 11,
            entities: vec![entity(9999, 1.0)],
        };
        over_total.extend_from_slice(&encode_snapshot(&one).expect("encode one")[8..]);
        assert!(matches!(
            decode_delta(&over_total, &big_baseline),
            Err(NetError::InvalidSnapshot(
                "entity count exceeds MAX_SNAPSHOT_ENTITIES"
            ))
        ));
    }

    #[test]
    fn delta_arena_like_eight_entities_one_moving_size_win() {
        let ids = [1u64, 2, 3, 4, 5, 6, 7, 8];
        let bases = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let baseline = Snapshot {
            tick: 100,
            entities: ids
                .iter()
                .zip(bases)
                .map(|(&id, b)| entity(id, b))
                .collect(),
        };
        let mut full = baseline.clone();
        full.tick = 101;
        full.entities[3] = entity(4, 99.0); // only entity 4 moved

        let full_len = encode_snapshot(&full).expect("encode full").len();
        assert_eq!(full_len, 392);
        let delta = encode_delta(&full, &baseline).expect("encode delta");
        assert_eq!(delta.len(), 64); // 16 header + 1 changed record
        assert!(delta.len() < full_len);
        assert_bits_eq(
            &full,
            &decode_delta(&delta, &baseline).expect("decode delta"),
        );

        let full_any = encode_snapshot_any(&full, None).expect("full any");
        let delta_any = encode_snapshot_any(&full, Some(&baseline)).expect("delta any");
        assert_eq!(full_any.len(), 393);
        assert_eq!(delta_any.len(), 65);
        assert!(delta_any.len() < full_any.len());
    }

    #[test]
    fn snapshot_any_roundtrips_and_kind_bytes() {
        let (baseline, _fixture_full) = delta_fixture();
        let full = Snapshot {
            tick: 20,
            entities: vec![entity(30, 3.5), entity(10, 9.0)],
        };

        // Full kind (0): ignores any baseline, preserves sender order.
        let full_any = encode_snapshot_any(&full, None).expect("encode full any");
        assert_eq!(full_any[0], SNAPSHOT_KIND_FULL);
        assert_eq!(snapshot_kind_of(&full_any), Some(SNAPSHOT_KIND_FULL));
        assert!(!is_delta(&full_any));
        assert_eq!(
            full_any.len(),
            1 + encode_snapshot(&full).expect("bare full").len()
        );
        assert_bits_eq(
            &full,
            &decode_snapshot_any(&full_any, None).expect("decode full"),
        );
        assert_bits_eq(
            &full,
            &decode_snapshot_any(&full_any, Some(&baseline)).expect("full ignores baseline"),
        );

        // Delta kind (1): requires the baseline it was encoded against.
        let delta_full = Snapshot {
            tick: 11,
            entities: vec![entity(10, 1.0), entity(20, 42.0), entity(30, 3.0)],
        };
        let delta_any =
            encode_snapshot_any(&delta_full, Some(&baseline)).expect("encode delta any");
        assert_eq!(delta_any[0], SNAPSHOT_KIND_DELTA);
        assert_eq!(snapshot_kind_of(&delta_any), Some(SNAPSHOT_KIND_DELTA));
        assert!(is_delta(&delta_any));
        assert_bits_eq(
            &delta_full,
            &decode_snapshot_any(&delta_any, Some(&baseline)).expect("decode delta any"),
        );
        assert!(matches!(
            decode_snapshot_any(&delta_any, None),
            Err(NetError::InvalidSnapshot(
                "delta snapshot requires a baseline"
            ))
        ));

        // Baseline-newer propagates from encode_delta.
        let mut newer = baseline.clone();
        newer.tick = 99;
        assert!(matches!(
            encode_snapshot_any(&full, Some(&newer)),
            Err(NetError::InvalidSnapshot("baseline newer than snapshot"))
        ));

        // Unknown kind / empty sniffs.
        let mut bad_kind = full_any.clone();
        bad_kind[0] = 2;
        assert_eq!(snapshot_kind_of(&bad_kind), None);
        assert!(!is_delta(&bad_kind));
        assert!(matches!(
            decode_snapshot_any(&bad_kind, None),
            Err(NetError::InvalidSnapshot("unknown snapshot kind"))
        ));
        assert_eq!(snapshot_kind_of(&[]), None);
        assert!(matches!(
            decode_snapshot_any(&[], None),
            Err(NetError::Truncated)
        ));
        // Bare v1 bytes carry no kind byte: sniffing them is a documented
        // misuse (here the tick low byte 20 is neither kind, so None).
        let bare = encode_snapshot(&full).expect("bare");
        assert_eq!(snapshot_kind_of(&bare), None);
    }

    #[test]
    fn tracker_sequence_of_five_advances_and_decodes() {
        let mut sender = SnapshotDeltas::new();
        let mut receiver = SnapshotDeltas::new();
        assert_eq!(sender.baseline_tick(), None);
        for step in 0..5u32 {
            let tick = 100 + step;
            let snap = moving_snapshot(tick, tick_as_f32(step));
            let encoded = sender.encode_next(&snap).expect("encode_next");
            assert_eq!(encoded.tick, tick);
            if step == 0 {
                assert!(encoded.is_full());
                assert_eq!(encoded.kind, SNAPSHOT_KIND_FULL);
            } else {
                assert!(encoded.is_delta(), "tick {tick} must be a delta");
                assert_eq!(encoded.kind, SNAPSHOT_KIND_DELTA);
            }
            assert_eq!(snapshot_kind_of(&encoded.bytes), Some(encoded.kind));
            assert_eq!(is_delta(&encoded.bytes), encoded.is_delta());
            let decoded = receiver.decode_next(&encoded.bytes).expect("decode_next");
            assert_bits_eq(&snap, &decoded);
            assert_eq!(receiver.baseline_tick(), Some(tick));
        }
        assert_eq!(sender.baseline_tick(), Some(104));
    }

    #[test]
    fn tracker_forces_full_within_61_encodes() {
        let mut sender = SnapshotDeltas::new();
        let mut receiver = SnapshotDeltas::new();
        let mut full_ticks: Vec<u32> = Vec::new();
        // 61 encodes at ticks 0..=60: kinds are full, delta x59, full (the
        // tick-span criterion fires 60 ticks after the tick-0 full).
        for tick in 0..=60u32 {
            let snap = moving_snapshot(tick, tick_as_f32(tick));
            let encoded = sender.encode_next(&snap).expect("encode_next");
            let expect_full = tick == 0 || tick == FULL_RESYNC_INTERVAL;
            assert_eq!(
                encoded.is_full(),
                expect_full,
                "tick {tick} kind {}",
                encoded.kind
            );
            assert_eq!(snapshot_kind_of(&encoded.bytes), Some(encoded.kind));
            if encoded.is_full() {
                full_ticks.push(tick);
            }
            let decoded = receiver.decode_next(&encoded.bytes).expect("decode_next");
            assert_bits_eq(&snap, &decoded);
        }
        assert_eq!(full_ticks, vec![0, FULL_RESYNC_INTERVAL]);
    }

    #[test]
    fn tracker_lost_delta_mismatch_then_forced_full_recovers() {
        let mut sender = SnapshotDeltas::new();
        let mut receiver = SnapshotDeltas::new();

        // Tick 10: full, decoded by both sides.
        let snap10 = moving_snapshot(10, tick_as_f32(10));
        let enc10 = sender.encode_next(&snap10).expect("encode 10");
        assert!(enc10.is_full());
        assert_bits_eq(
            &snap10,
            &receiver.decode_next(&enc10.bytes).expect("decode 10"),
        );

        // Tick 11: delta, LOST in transit (receiver never decodes it).
        let snap11 = moving_snapshot(11, tick_as_f32(11));
        let enc11 = sender.encode_next(&snap11).expect("encode 11");
        assert!(enc11.is_delta());

        // Tick 12: delta against sender baseline (11) vs receiver (10) -> Err,
        // and the receiver baseline is left untouched.
        let snap12 = moving_snapshot(12, tick_as_f32(12));
        let enc12 = sender.encode_next(&snap12).expect("encode 12");
        assert!(enc12.is_delta());
        assert!(matches!(
            receiver.decode_next(&enc12.bytes),
            Err(NetError::InvalidSnapshot("baseline mismatch"))
        ));
        assert_eq!(receiver.baseline_tick(), Some(10));

        // Every further delta mismatches until the forced full resync at
        // tick 70 (60 ticks after the tick-10 full; 61 encodes total).
        for tick in 13..=70u32 {
            let snap = moving_snapshot(tick, tick_as_f32(tick));
            let encoded = sender.encode_next(&snap).expect("encode_next");
            if tick < 70 {
                assert!(encoded.is_delta(), "tick {tick} must still be a delta");
                assert!(matches!(
                    receiver.decode_next(&encoded.bytes),
                    Err(NetError::InvalidSnapshot("baseline mismatch"))
                ));
            } else {
                assert!(encoded.is_full(), "tick 70 must be the forced full");
                let decoded = receiver.decode_next(&encoded.bytes).expect("full resync");
                assert_bits_eq(&snap, &decoded);
                assert_eq!(receiver.baseline_tick(), Some(70));
            }
        }
    }
}
