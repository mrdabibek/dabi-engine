//! Transform snapshot codec (ADR-0014 Decision 5, first replication slice).
//!
//! A [`Snapshot`] is a full (non-delta) transform dump for one server tick:
//! every replicated entity's packed id plus its translation, rotation, and
//! scale. Delta compression against an acked baseline is a later slice (see
//! the ADR-0014 replication sketch); this codec deliberately encodes the
//! whole snapshot every time so the wire format can be verified exactly.
//!
//! Wire layout (all integers little-endian, floats IEEE-754 LE via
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

use crate::codec::NetError;

/// Maximum number of entities in one snapshot.
pub const MAX_SNAPSHOT_ENTITIES: usize = 4096;
/// Snapshot header size: tick `u32` + count `u32`.
pub const SNAPSHOT_HEADER_LEN: usize = 8;
/// Bytes per encoded entity: packed `u64` + 10 × `f32` (3T + 4R + 3S).
pub const SNAPSHOT_ENTITY_LEN: usize = 48;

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
        entities.push(entity);
        offset += SNAPSHOT_ENTITY_LEN;
    }
    Ok(Snapshot { tick, entities })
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
}
