//! Integration tests for `GenerationalId` and `Store`, exercising only
//! the public API of `dabi_core`.

use dabi_core::{GenerationalId, HandleError, Store};

#[test]
fn insert_get_remove_roundtrip() {
    let mut store: Store<String> = Store::new();
    assert!(store.is_empty());
    assert_eq!(store.len(), 0);
    assert_eq!(store.capacity(), 0);

    let alpha = store.insert("alpha".to_owned());
    let beta = store.insert("beta".to_owned());
    assert_eq!(alpha.index(), 0);
    assert_eq!(alpha.generation(), 1);
    assert_eq!(beta.index(), 1);
    assert_eq!(beta.generation(), 1);
    assert_eq!(store.len(), 2);
    assert!(!store.is_empty());
    assert_eq!(store.capacity(), 2);
    assert!(store.contains(alpha));
    assert!(store.contains(beta));

    assert_eq!(store.get(alpha).map(String::as_str), Some("alpha"));
    if let Some(value) = store.get_mut(beta) {
        value.push_str("-mutated");
    }
    assert_eq!(store.get(beta).map(String::as_str), Some("beta-mutated"));

    assert_eq!(store.remove(alpha), Some("alpha".to_owned()));
    assert_eq!(store.get(alpha), None);
    assert!(!store.contains(alpha));
    assert_eq!(store.len(), 1);
    // Removal frees the slot but never shrinks capacity.
    assert_eq!(store.capacity(), 2);
    assert_eq!(store.get(beta).map(String::as_str), Some("beta-mutated"));
}

#[test]
fn stale_handle_after_remove_and_reuse() {
    let mut store: Store<&str> = Store::new();
    let old = store.insert("old");
    assert_eq!(store.remove(old), Some("old"));

    // While the slot is vacant the removed handle is already stale.
    assert_eq!(store.get(old), None);
    assert_eq!(
        store.try_get(old),
        Err(HandleError::StaleHandle {
            index: old.index(),
            generation: old.generation(),
            slot_generation: old.generation(),
        })
    );

    let new = store.insert("new");
    // The freed slot is reused, at exactly one generation past the old ID.
    assert_eq!(new.index(), old.index());
    assert_eq!(new.generation(), old.generation() + 1);
    assert_eq!(new.generation(), 2);

    // The old handle stays stale and now mismatches the new occupant.
    assert_eq!(store.get(old), None);
    assert_eq!(store.get_mut(old), None);
    assert!(!store.contains(old));
    assert_eq!(store.remove(old), None);
    assert_eq!(
        store.try_get(old),
        Err(HandleError::StaleHandle {
            index: 0,
            generation: 1,
            slot_generation: 2,
        })
    );
    assert_eq!(
        store.try_get_mut(old),
        Err(HandleError::StaleHandle {
            index: 0,
            generation: 1,
            slot_generation: 2,
        })
    );

    // The new handle resolves normally and is not disturbed by stale use.
    assert_eq!(store.get(new), Some(&"new"));
    assert_eq!(store.try_get(new), Ok(&"new"));
    assert_eq!(store.len(), 1);
}

#[test]
fn double_remove_returns_none() {
    let mut store: Store<i32> = Store::new();
    let id = store.insert(99);

    assert_eq!(store.remove(id), Some(99));
    assert_eq!(store.remove(id), None);
    assert_eq!(store.remove(id), None);
    assert_eq!(store.len(), 0);
    assert!(store.is_empty());
    assert_eq!(store.capacity(), 1);
}

#[test]
fn fabricated_out_of_bounds_id_returns_none() {
    let mut store: Store<i32> = Store::new();
    let live = store.insert(1);

    // Index 999, generation 1: never issued by this store.
    let fabricated = GenerationalId::from_packed((1_u64 << 32) | 0x3E7);
    assert_eq!(fabricated.index(), 999);
    assert_eq!(fabricated.generation(), 1);

    assert_eq!(store.get(fabricated), None);
    assert_eq!(store.get_mut(fabricated), None);
    assert!(!store.contains(fabricated));
    assert_eq!(store.remove(fabricated), None);
    assert_eq!(
        store.try_get(fabricated),
        Err(HandleError::InvalidId {
            index: 999,
            generation: 1,
        })
    );
    assert_eq!(
        store.try_get_mut(fabricated),
        Err(HandleError::InvalidId {
            index: 999,
            generation: 1,
        })
    );

    // Failed lookups leave the store untouched.
    assert_eq!(store.get(live), Some(&1));
    assert_eq!(store.len(), 1);
}

#[test]
fn nil_and_generation_zero_are_invalid() {
    let mut store: Store<i32> = Store::new();
    let live = store.insert(3);

    assert_eq!(GenerationalId::NIL.index(), u32::MAX);
    assert_eq!(GenerationalId::NIL.generation(), 0);
    assert_eq!(store.get(GenerationalId::NIL), None);
    assert_eq!(store.remove(GenerationalId::NIL), None);
    assert_eq!(
        store.try_get(GenerationalId::NIL),
        Err(HandleError::InvalidId {
            index: u32::MAX,
            generation: 0,
        })
    );

    // A packed 0 is index 0 / generation 0: generation 0 is never issued.
    let zero = GenerationalId::from_packed(0);
    assert_eq!(zero.index(), 0);
    assert_eq!(zero.generation(), 0);
    assert_eq!(
        store.try_get(zero),
        Err(HandleError::InvalidId {
            index: 0,
            generation: 0,
        })
    );

    // The reserved index stays invalid even with a plausible generation.
    let reserved_index =
        GenerationalId::from_packed((u64::from(live.generation()) << 32) | u64::from(u32::MAX));
    assert_eq!(
        store.try_get(reserved_index),
        Err(HandleError::InvalidId {
            index: u32::MAX,
            generation: 1,
        })
    );

    assert_eq!(store.get(live), Some(&3));
}

#[test]
fn packed_roundtrip_including_nil() {
    let mut store: Store<i32> = Store::new();
    let ids: Vec<GenerationalId> = (0..3).map(|value| store.insert(value)).collect();

    for id in &ids {
        assert_eq!(GenerationalId::from_packed(id.pack()), *id);
        assert_eq!(
            id.pack(),
            (u64::from(id.generation()) << 32) | u64::from(id.index())
        );
        // A packed-then-unpacked handle resolves to the same value.
        let restored = GenerationalId::from_packed(id.pack());
        assert_eq!(store.get(restored), store.get(*id));
    }

    assert_eq!(GenerationalId::NIL.pack(), u64::from(u32::MAX));
    assert_eq!(
        GenerationalId::from_packed(GenerationalId::NIL.pack()),
        GenerationalId::NIL
    );

    // Packing preserves the exact generation-high/index-low layout.
    let known = GenerationalId::from_packed(0x0000_0042_0000_002A);
    assert_eq!(known.generation(), 0x42);
    assert_eq!(known.index(), 0x2A);
    assert_eq!(known.pack(), 0x0000_0042_0000_002A);
}

#[test]
fn iter_yields_only_live_entries_in_index_order() {
    let mut store: Store<&str> = Store::new();
    assert_eq!(store.iter().count(), 0);

    let first = store.insert("first");
    let second = store.insert("second");
    let third = store.insert("third");
    assert_eq!(store.remove(second), Some("second"));

    let collected: Vec<(GenerationalId, &str)> =
        store.iter().map(|(id, value)| (id, *value)).collect();
    assert_eq!(collected, vec![(first, "first"), (third, "third")]);
    assert_eq!(store.iter().count(), store.len());

    // After reuse, the new entry appears at its slot's index position.
    let replacement = store.insert("replacement");
    assert_eq!(replacement.index(), second.index());
    let collected: Vec<(GenerationalId, &str)> =
        store.iter().map(|(id, value)| (id, *value)).collect();
    assert_eq!(
        collected,
        vec![
            (first, "first"),
            (replacement, "replacement"),
            (third, "third"),
        ]
    );
}

#[test]
fn freed_slots_are_reused_last_in_first_out() {
    let mut store: Store<i32> = Store::new();
    let first = store.insert(10);
    let second = store.insert(20);
    let third = store.insert(30);

    assert_eq!(store.remove(first), Some(10));
    assert_eq!(store.remove(third), Some(30));

    // Most recently freed slot (third's) is reused first, then first's.
    let fourth = store.insert(40);
    assert_eq!(fourth.index(), third.index());
    assert_eq!(fourth.generation(), third.generation() + 1);
    let fifth = store.insert(50);
    assert_eq!(fifth.index(), first.index());
    assert_eq!(fifth.generation(), first.generation() + 1);

    // No fresh slot was allocated while free slots existed.
    assert_eq!(store.capacity(), 3);
    assert_eq!(store.len(), 3);
    assert_eq!(store.get(second), Some(&20));

    // The next insert, with no free slot, allocates a fresh index.
    let sixth = store.insert(60);
    assert_eq!(sixth.index(), 3);
    assert_eq!(sixth.generation(), 1);
    assert_eq!(store.capacity(), 4);
}

#[test]
fn generation_advances_on_every_reuse_cycle() {
    let mut store: Store<i32> = Store::new();
    let mut current = store.insert(0);
    assert_eq!(current.generation(), 1);

    let mut retired = Vec::new();
    for value in 1..=5_i32 {
        assert_eq!(store.remove(current), Some(value - 1));
        retired.push(current);
        let next = store.insert(value);
        assert_eq!(next.index(), current.index());
        assert_eq!(next.generation(), current.generation() + 1);
        // Every retired handle from earlier cycles stays stale.
        for stale in &retired {
            assert_eq!(store.get(*stale), None);
        }
        current = next;
    }
    assert_eq!(current.generation(), 6);
    assert_eq!(store.get(current), Some(&5));
    assert_eq!(store.len(), 1);
    assert_eq!(store.capacity(), 1);
}

#[test]
fn empty_store_rejects_every_handle() {
    let mut store: Store<i32> = Store::new();
    let fabricated = GenerationalId::from_packed(1_u64 << 32);

    assert_eq!(store.get(fabricated), None);
    assert_eq!(store.get_mut(fabricated), None);
    assert!(!store.contains(fabricated));
    assert_eq!(store.remove(fabricated), None);
    assert_eq!(
        store.try_get(fabricated),
        Err(HandleError::InvalidId {
            index: 0,
            generation: 1,
        })
    );
    assert_eq!(store.iter().count(), 0);
    assert_eq!(store.len(), 0);
    assert!(store.is_empty());
}
