//! Generational entity handles.
//!
//! Phase-0 duplication note: `dabi_core` is concurrently defining its own
//! generational handles with an API that is not yet stable for this crate to
//! depend on. This module therefore implements identical semantics
//! self-contained inside `dabi_ecs` (packed `u64`, generation starting at 1,
//! generation 0 skipped on wrap) so this slice has no cross-agent race. The
//! duplication is deliberate and is to be unified once the `dabi_core` handle
//! API settles (see ADR-0002 strategy coverage by the architecture slice).

/// An ephemeral runtime entity handle: a slot `index` plus a `generation`.
///
/// The generation is bumped every time the slot is despawned, so a handle
/// captured before despawn can never accidentally alias a later entity that
/// reuses the same index. Generation 0 is reserved as invalid and is skipped
/// on wrap, meaning a forged/stale handle with generation 0 never validates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Entity {
    index: u32,
    generation: u32,
}

impl Entity {
    /// The invalid null handle. It is never alive, and `index()` is
    /// `u32::MAX` with generation 0.
    pub const NIL: Self = Self {
        index: u32::MAX,
        generation: 0,
    };

    /// Crate-internal constructor used when allocating/reusing a slot.
    pub(crate) const fn new(index: u32, generation: u32) -> Self {
        Self { index, generation }
    }

    /// Slot index of this handle.
    pub const fn index(&self) -> u32 {
        self.index
    }

    /// Generation of this handle. Live handles always have generation >= 1.
    pub const fn generation(&self) -> u32 {
        self.generation
    }

    /// Pack into a `u64`: generation in the high 32 bits, index in the low
    /// 32 bits (`(generation << 32) | index`).
    pub const fn to_packed(&self) -> u64 {
        ((self.generation as u64) << 32) | (self.index as u64)
    }

    /// Unpack a handle previously produced by [`Entity::to_packed`].
    ///
    /// This is a total function: any `u64` decodes to some handle. Decoding
    /// does not validate liveness; a decoded handle may be stale or forged
    /// and will simply fail [`crate::World::is_alive`].
    pub fn from_packed(packed: u64) -> Self {
        // Both halves are masked/shifted from a `u64`, so the `u32`
        // conversions below always succeed in practice; the fallback to
        // `u32::MAX` (the `NIL` index) is a defensive, unreachable default
        // that keeps this function total without panicking.
        let generation = u32::try_from(packed >> 32).unwrap_or(u32::MAX);
        let index = u32::try_from(packed & 0xFFFF_FFFF).unwrap_or(u32::MAX);
        Self { index, generation }
    }
}

/// Next generation after `current`, skipping the reserved invalid 0 on wrap.
/// `next_generation(u32::MAX)` is 1, and `next_generation(0)` is 1.
pub(crate) const fn next_generation(current: u32) -> u32 {
    let next = current.wrapping_add(1);
    if next == 0 { 1 } else { next }
}

#[cfg(test)]
mod tests {
    use super::{Entity, next_generation};

    #[test]
    fn packed_roundtrip() {
        let entity = Entity::new(42, 7);
        assert_eq!(Entity::from_packed(entity.to_packed()), entity);
        assert_eq!(entity.to_packed(), (7_u64 << 32) | 0x2a);
    }

    #[test]
    fn nil_roundtrip_and_shape() {
        assert_eq!(Entity::from_packed(Entity::NIL.to_packed()), Entity::NIL);
        assert_eq!(Entity::NIL.index(), u32::MAX);
        assert_eq!(Entity::NIL.generation(), 0);
    }

    #[test]
    fn generation_wrap_skips_zero() {
        assert_eq!(next_generation(1), 2);
        assert_eq!(next_generation(u32::MAX), 1);
        assert_eq!(next_generation(0), 1);
        assert_eq!(next_generation(u32::MAX - 1), u32::MAX);
    }
}
