//! Dabi Engine core (Tier 0): foundational utilities.
//!
//! Phase 0 slice: generational handles — [`GenerationalId`] and [`Store`].
//!
//! A `GenerationalId` is an ephemeral runtime handle: an index into a
//! [`Store`] slot paired with the generation of the value that occupied
//! that slot. Removing a value and later reusing its slot advances the
//! generation, so a stale handle copied before the removal no longer
//! resolves to the new occupant. These IDs are deliberately distinct from
//! stable persisted UUIDs; [`GenerationalId::pack`] and
//! [`GenerationalId::from_packed`] provide an explicit `u64` conversion
//! for callers that need to transport a handle across a boundary of their
//! own design.
//!
//! # Generation wrap policy
//!
//! Generations start at `1`. Generation `0` is reserved and is never
//! issued: [`GenerationalId::NIL`] carries generation `0`, and a
//! fabricated ID with generation `0` is rejected as
//! [`HandleError::InvalidId`]. When a freed slot is reused, its generation
//! advances with `wrapping_add(1)`; if that wraps `u32::MAX` to `0`, it
//! skips straight to `1`. The issued sequence for one slot is therefore
//! `1, 2, .., u32::MAX, 1, 2, ..`. After `u32::MAX` reuses of the same
//! slot the generation repeats, so an ancient handle could in principle
//! alias a future occupant again; that is the inherent limit of a `u32`
//! generation and is accepted for Phase 0 runtime handles.

#![forbid(unsafe_code)]

/// An ephemeral generational handle into a [`Store`] slot.
///
/// The packed representation is `(generation as u64) << 32 | index as u64`.
/// Generation `0` is reserved and never issued by [`Store`]; see the crate
/// documentation for the full wrap policy.
///
/// # Example
///
/// ```
/// use dabi_core::GenerationalId;
///
/// let id = GenerationalId::from_packed(0x0000_0002_0000_0007);
/// assert_eq!(id.index(), 7);
/// assert_eq!(id.generation(), 2);
/// assert_eq!(id.pack(), 0x0000_0002_0000_0007);
/// assert_eq!(GenerationalId::from_packed(id.pack()), id);
/// ```
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct GenerationalId {
    index: u32,
    generation: u32,
}

impl GenerationalId {
    /// The reserved "no handle" value: index `u32::MAX`, generation `0`.
    ///
    /// [`Store`] never issues this ID: fresh slots are numbered
    /// `0, 1, 2, ..` and the index `u32::MAX` is never assigned.
    pub const NIL: Self = Self {
        index: u32::MAX,
        generation: 0,
    };

    /// The slot index this handle refers to.
    #[must_use]
    pub const fn index(self) -> u32 {
        self.index
    }

    /// The generation of the occupant this handle refers to.
    ///
    /// IDs issued by [`Store`] always have a non-zero generation.
    #[must_use]
    pub const fn generation(self) -> u32 {
        self.generation
    }

    /// Pack this handle as `(generation as u64) << 32 | index as u64`.
    #[must_use]
    #[allow(
        clippy::cast_lossless,
        reason = "`From<u32> for u64` is not usable in a const fn"
    )]
    pub const fn pack(self) -> u64 {
        ((self.generation as u64) << 32) | (self.index as u64)
    }

    /// Reconstruct a handle from its packed `u64` form.
    ///
    /// This performs no validation: any `u64` splits into an index and a
    /// generation. [`Store::try_get`] and [`Store::try_get_mut`] reject
    /// reserved or mismatched handles with a [`HandleError`].
    #[must_use]
    #[allow(
        clippy::cast_possible_truncation,
        reason = "both halves are masked to 32 bits before conversion"
    )]
    pub const fn from_packed(packed: u64) -> Self {
        Self {
            index: (packed & 0xFFFF_FFFF) as u32,
            generation: ((packed >> 32) & 0xFFFF_FFFF) as u32,
        }
    }
}

impl Default for GenerationalId {
    /// The default handle is [`GenerationalId::NIL`], matching the
    /// generation-`0` reserved value.
    fn default() -> Self {
        Self::NIL
    }
}

/// Advance a slot generation for reuse.
///
/// Uses `wrapping_add(1)` and skips `0` after a wrap, so the sequence is
/// `1, 2, .., u32::MAX, 1, 2, ..`. A stored generation of `0` (never
/// produced by [`Store::insert`]) also advances to `1`.
const fn next_generation(generation: u32) -> u32 {
    let next = generation.wrapping_add(1);
    if next == 0 { 1 } else { next }
}

/// Error returned by [`Store::try_get`] and [`Store::try_get_mut`] when a
/// [`GenerationalId`] does not resolve to a live value.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum HandleError {
    /// The ID can never have been issued by this store: its index is the
    /// reserved `u32::MAX`, its generation is the reserved `0`, or its
    /// index is out of bounds for the store's current capacity.
    #[error(
        "invalid generational id (index={index}, generation={generation}): \
         reserved index/generation or index out of bounds"
    )]
    InvalidId {
        /// The slot index carried by the rejected handle.
        index: u32,
        /// The generation carried by the rejected handle.
        generation: u32,
    },
    /// The ID names an in-bounds slot, but that slot is vacant (the value
    /// was removed) or now holds a different generation (the slot was
    /// reused). `slot_generation` is the generation currently stored in
    /// the slot: the last occupant's generation if vacant, the new
    /// occupant's generation if reused.
    #[error(
        "stale generational id (index={index}, generation={generation}): \
         slot generation is {slot_generation} or the slot is vacant"
    )]
    StaleHandle {
        /// The slot index carried by the rejected handle.
        index: u32,
        /// The generation carried by the rejected handle.
        generation: u32,
        /// The generation currently stored in the addressed slot.
        slot_generation: u32,
    },
}

/// Internal slab slot: the generation of the current (or most recent)
/// occupant plus its value while occupied.
#[derive(Debug)]
struct Slot<T> {
    generation: u32,
    value: Option<T>,
}

/// A slab store of values addressed by [`GenerationalId`] handles.
///
/// Slots are allocated in index order; removing a value pushes its index
/// onto a free list and the most recently freed slot (last-in, first-out)
/// is reused first by the next [`insert`](Store::insert), with its
/// generation advanced per the crate-level wrap policy. [`len`](Store::len)
/// counts live values only; [`capacity`](Store::capacity) counts allocated
/// slots, live and vacant.
///
/// # Example
///
/// ```
/// use dabi_core::Store;
///
/// let mut store = Store::new();
/// let id = store.insert(42);
/// assert_eq!(store.get(id), Some(&42));
/// assert_eq!(store.remove(id), Some(42));
/// assert_eq!(store.get(id), None);
/// ```
#[derive(Debug, Default)]
pub struct Store<T> {
    slots: Vec<Slot<T>>,
    free_list: Vec<u32>,
    len: usize,
}

impl<T> Store<T> {
    /// Create an empty store with no allocated slots.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            slots: Vec::new(),
            free_list: Vec::new(),
            len: 0,
        }
    }

    /// Insert `value`, reusing the most recently freed slot if one is
    /// available and allocating a fresh slot otherwise.
    ///
    /// A fresh slot starts at generation `1`; a reused slot advances its
    /// generation via the wrap policy documented at the crate root.
    ///
    /// # Panics
    ///
    /// Panics if the `u32` index space is exhausted (the store already
    /// holds `u32::MAX` slots, with index `u32::MAX` reserved for
    /// [`GenerationalId::NIL`]), or if the private free list is found to
    /// name a slot that does not exist — an invariant that the public API
    /// cannot break.
    pub fn insert(&mut self, value: T) -> GenerationalId {
        if let Some(index) = self.free_list.pop() {
            let slot_index = usize::try_from(index).unwrap_or(usize::MAX);
            let Some(slot) = self.slots.get_mut(slot_index) else {
                panic!("free-list invariant violated: index {index} has no slot");
            };
            let generation = next_generation(slot.generation);
            slot.generation = generation;
            slot.value = Some(value);
            self.len += 1;
            return GenerationalId { index, generation };
        }

        let index = match u32::try_from(self.slots.len()) {
            Ok(index) if index != u32::MAX => index,
            _ => panic!("GenerationalId index space exhausted: store already holds u32::MAX slots"),
        };
        self.slots.push(Slot {
            generation: 1,
            value: Some(value),
        });
        self.len += 1;
        GenerationalId {
            index,
            generation: 1,
        }
    }

    /// Resolve `id` to its slot index, or report why it does not resolve.
    ///
    /// This is the single validation path behind every lookup: reserved
    /// index/generation `u32::MAX`/`0` and out-of-bounds indices are
    /// [`HandleError::InvalidId`]; vacant slots and generation mismatches
    /// on in-bounds slots are [`HandleError::StaleHandle`].
    fn validate(&self, id: GenerationalId) -> Result<usize, HandleError> {
        if id.generation == 0 || id.index == u32::MAX {
            return Err(HandleError::InvalidId {
                index: id.index,
                generation: id.generation,
            });
        }
        let index = usize::try_from(id.index).unwrap_or(usize::MAX);
        if index >= self.slots.len() {
            return Err(HandleError::InvalidId {
                index: id.index,
                generation: id.generation,
            });
        }
        let Some(slot) = self.slots.get(index) else {
            return Err(HandleError::InvalidId {
                index: id.index,
                generation: id.generation,
            });
        };
        if slot.value.is_none() || slot.generation != id.generation {
            return Err(HandleError::StaleHandle {
                index: id.index,
                generation: id.generation,
                slot_generation: slot.generation,
            });
        }
        Ok(index)
    }

    /// Look up the value for `id`, returning `None` for an invalid or
    /// stale handle.
    #[must_use]
    pub fn get(&self, id: GenerationalId) -> Option<&T> {
        self.try_get(id).ok()
    }

    /// Look up the value for `id` mutably, returning `None` for an
    /// invalid or stale handle.
    pub fn get_mut(&mut self, id: GenerationalId) -> Option<&mut T> {
        self.try_get_mut(id).ok()
    }

    /// Look up the value for `id`, distinguishing invalid handles from
    /// stale ones.
    pub fn try_get(&self, id: GenerationalId) -> Result<&T, HandleError> {
        let index = self.validate(id)?;
        let slot = self.slots.get(index).ok_or(HandleError::InvalidId {
            index: id.index,
            generation: id.generation,
        })?;
        slot.value.as_ref().ok_or(HandleError::StaleHandle {
            index: id.index,
            generation: id.generation,
            slot_generation: slot.generation,
        })
    }

    /// Look up the value for `id` mutably, distinguishing invalid handles
    /// from stale ones.
    pub fn try_get_mut(&mut self, id: GenerationalId) -> Result<&mut T, HandleError> {
        let index = self.validate(id)?;
        let slot = self.slots.get_mut(index).ok_or(HandleError::InvalidId {
            index: id.index,
            generation: id.generation,
        })?;
        slot.value.as_mut().ok_or(HandleError::StaleHandle {
            index: id.index,
            generation: id.generation,
            slot_generation: slot.generation,
        })
    }

    /// Remove and return the value for `id`, freeing its slot for reuse.
    ///
    /// Returns `None` — leaving the store unchanged — for an invalid or
    /// stale handle, including a handle that was already removed.
    pub fn remove(&mut self, id: GenerationalId) -> Option<T> {
        let index = self.validate(id).ok()?;
        let value = {
            let slot = self.slots.get_mut(index)?;
            slot.value.take()?
        };
        self.free_list.push(id.index);
        self.len -= 1;
        Some(value)
    }

    /// Whether `id` currently resolves to a live value in this store.
    #[must_use]
    pub fn contains(&self, id: GenerationalId) -> bool {
        self.validate(id).is_ok()
    }

    /// The number of live values currently stored.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether the store currently holds no live values.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The number of allocated slots, live and vacant.
    ///
    /// [`insert`](Store::insert) grows this only when no vacant slot is
    /// available for reuse; [`remove`](Store::remove) never shrinks it.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Iterate over the live `(id, &value)` pairs in slot-index order.
    pub fn iter(&self) -> impl Iterator<Item = (GenerationalId, &T)> + '_ {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(slot_index, slot)| {
                let value = slot.value.as_ref()?;
                let index = u32::try_from(slot_index).ok()?;
                Some((
                    GenerationalId {
                        index,
                        generation: slot.generation,
                    },
                    value,
                ))
            })
    }
}

#[cfg(test)]
mod tests {
    use super::{GenerationalId, HandleError, Store, next_generation};

    #[test]
    fn packed_roundtrip_including_nil_and_zero() {
        for packed in [
            0_u64,
            1,
            u64::from(u32::MAX),
            0x0000_0001_0000_0000,
            0x0000_0002_0000_0007,
            0xFFFF_FFFF_FFFF_FFFF,
            0x0102_0304_A0B0_C0D0,
        ] {
            let id = GenerationalId::from_packed(packed);
            assert_eq!(id.pack(), packed);
            assert_eq!(GenerationalId::from_packed(id.pack()), id);
        }

        let nil = GenerationalId::NIL;
        assert_eq!(nil.index(), u32::MAX);
        assert_eq!(nil.generation(), 0);
        assert_eq!(nil.pack(), u64::from(u32::MAX));
        assert_eq!(GenerationalId::from_packed(nil.pack()), nil);
    }

    #[test]
    fn packed_layout_is_generation_high_index_low() {
        let id = GenerationalId::from_packed(0x0102_0304_A0B0_C0D0);
        assert_eq!(id.generation(), 0x0102_0304);
        assert_eq!(id.index(), 0xA0B0_C0D0);
        assert_eq!(id.pack(), 0x0102_0304_A0B0_C0D0);
    }

    #[test]
    fn nil_is_the_default_handle() {
        assert_eq!(GenerationalId::default(), GenerationalId::NIL);
    }

    #[test]
    fn next_generation_advances_and_wraps_skipping_zero() {
        assert_eq!(next_generation(0), 1);
        assert_eq!(next_generation(1), 2);
        assert_eq!(next_generation(41), 42);
        assert_eq!(next_generation(u32::MAX - 1), u32::MAX);
        assert_eq!(next_generation(u32::MAX), 1);
    }

    #[test]
    fn store_roundtrip_and_stale_after_reuse() {
        let mut store: Store<&str> = Store::new();
        let first = store.insert("first");
        assert_eq!(first.index(), 0);
        assert_eq!(first.generation(), 1);
        assert_eq!(store.get(first), Some(&"first"));

        assert_eq!(store.remove(first), Some("first"));
        assert_eq!(store.get(first), None);

        let second = store.insert("second");
        assert_eq!(second.index(), first.index());
        assert_eq!(second.generation(), first.generation() + 1);
        assert_eq!(store.get(first), None);
        assert_eq!(store.get(second), Some(&"second"));
        assert_eq!(
            store.try_get(first),
            Err(HandleError::StaleHandle {
                index: 0,
                generation: 1,
                slot_generation: 2,
            })
        );
    }

    #[test]
    fn invalid_ids_are_distinguished_from_stale_ids() {
        let mut store: Store<i32> = Store::new();
        let live = store.insert(7);

        // Out-of-bounds index on an existing store.
        let fabricated = GenerationalId::from_packed((1_u64 << 32) | 0x3E7);
        assert_eq!(
            store.try_get(fabricated),
            Err(HandleError::InvalidId {
                index: 999,
                generation: 1,
            })
        );
        // Reserved NIL and generation-0 handles.
        assert_eq!(
            store.try_get(GenerationalId::NIL),
            Err(HandleError::InvalidId {
                index: u32::MAX,
                generation: 0,
            })
        );
        assert_eq!(
            store.try_get(GenerationalId::from_packed(0)),
            Err(HandleError::InvalidId {
                index: 0,
                generation: 0,
            })
        );
        // Reserved index with a non-zero generation is still invalid.
        let reserved_index = GenerationalId::from_packed((5_u64 << 32) | u64::from(u32::MAX));
        assert_eq!(
            store.try_get_mut(reserved_index),
            Err(HandleError::InvalidId {
                index: u32::MAX,
                generation: 5,
            })
        );

        // The live handle is unaffected by all of the above.
        assert_eq!(store.try_get(live), Ok(&7));
    }
}
