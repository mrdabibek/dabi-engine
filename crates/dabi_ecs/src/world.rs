//! Archetype storage and the `World` registry.
//!
//! Storage layout (Phase 0):
//! - Each archetype is keyed by a sorted component signature `Vec<TypeId>`.
//!   Columns are stored in a `Vec<Column>` parallel to that signature:
//!   `columns[i]` holds the values of type `signature[i]`. A column is
//!   `Vec<Box<dyn Any>>` plus parallel `added_ticks` / `changed_ticks`
//!   vectors, one entry per row in the archetype's `entities` vector.
//!   Columns are a `Vec` parallel to the signature rather than a
//!   `HashMap<TypeId, _>`: the signature doubles as the column index
//!   (binary-searched), and two distinct columns can be borrowed mutably
//!   at once with `split_at_mut`, which a `HashMap` cannot offer safely.
//! - Archetypes are looked up by signature through a
//!   `HashMap<Vec<TypeId>, usize>` from signature to archetype position.
//!   Archetypes persist once created, even when they become empty, so
//!   archetype positions (and therefore `Location`s) stay stable.
//! - The entity registry keeps `generations` and `locations` parallel to
//!   the entity index (sparse-to-dense lookup by index), plus a
//!   `free_indices` stack of reusable slots.
//!
//! Row removal inside an archetype uses `swap_remove` consistently across
//! the entity vector, every column, and both tick vectors; the entity
//! moved into the vacated row has its `Location` row rewritten.
//!
//! `World` is single-threaded in this slice: columns hold
//! `Box<dyn Any>`, which is not `Send`/`Sync`, so the world intentionally
//! does not implement either trait. Threading is a later scheduler concern.

use crate::component::Component;
use crate::entity::{Entity, next_generation};
use crate::error::EcsError;
use std::any::{Any, TypeId};
use std::collections::HashMap;

/// One erased component column: values plus parallel change ticks.
struct Column {
    values: Vec<Box<dyn Any>>,
    added_ticks: Vec<u32>,
    changed_ticks: Vec<u32>,
}

impl Column {
    fn new() -> Self {
        Self {
            values: Vec::new(),
            added_ticks: Vec::new(),
            changed_ticks: Vec::new(),
        }
    }

    fn push(&mut self, value: Box<dyn Any>, added_tick: u32, changed_tick: u32) {
        self.values.push(value);
        self.added_ticks.push(added_tick);
        self.changed_ticks.push(changed_tick);
    }

    fn swap_remove(&mut self, row: usize) -> (Box<dyn Any>, u32, u32) {
        (
            self.values.swap_remove(row),
            self.added_ticks.swap_remove(row),
            self.changed_ticks.swap_remove(row),
        )
    }
}

/// A dense set of entities sharing exactly the same component signature.
struct Archetype {
    /// Sorted component types of every row in this archetype.
    signature: Vec<TypeId>,
    /// Row -> entity handle. Parallel to every column.
    entities: Vec<Entity>,
    /// `columns[i]` stores `signature[i]` values, one per row.
    columns: Vec<Column>,
}

/// Where an entity index currently lives: archetype position plus row.
#[derive(Clone, Copy, Debug)]
struct Location {
    archetype: usize,
    row: usize,
}

/// One cell lifted out of an archetype row during migration/despawn.
struct RemovedCell {
    type_id: TypeId,
    value: Box<dyn Any>,
    added_tick: u32,
    changed_tick: u32,
}

/// A row lifted out of an archetype during migration/despawn.
struct RemovedRow {
    cells: Vec<RemovedCell>,
}

/// The world: entity registry plus all archetypes, and the change tick.
pub struct World {
    /// Current generation per entity index; parallel to `locations`.
    generations: Vec<u32>,
    /// Stack of despawned indices available for reuse (LIFO).
    free_indices: Vec<u32>,
    /// Dense location per entity index; `None` when the slot is not alive.
    locations: Vec<Option<Location>>,
    /// All archetypes ever created, in creation order. Index 0 is the
    /// empty signature archetype created by `World::new`.
    archetypes: Vec<Archetype>,
    /// Signature -> archetype position.
    archetype_index: HashMap<Vec<TypeId>, usize>,
    /// Current change tick. Starts at 0; see `advance_tick`.
    tick: u32,
}

impl Default for World {
    fn default() -> Self {
        Self::new()
    }
}

fn index_usize(index: u32) -> usize {
    usize::try_from(index).unwrap_or(usize::MAX)
}

fn column_pos(signature: &[TypeId], type_id: TypeId) -> Option<usize> {
    signature.binary_search(&type_id).ok()
}

/// Split two distinct entries out of a slice mutably. Returns `None` when
/// `i == j` (the two entries would alias) or an index is out of bounds.
fn split_two_mut<T>(slice: &mut [T], i: usize, j: usize) -> Option<(&mut T, &mut T)> {
    if i == j || i >= slice.len() || j >= slice.len() {
        return None;
    }
    if i < j {
        let (left, right) = slice.split_at_mut(j);
        Some((left.get_mut(i)?, right.get_mut(0)?))
    } else {
        let (left, right) = slice.split_at_mut(i);
        Some((right.get_mut(0)?, left.get_mut(j)?))
    }
}

impl World {
    /// Create an empty world at tick 0, containing only the empty
    /// archetype that `spawn` places entities into.
    pub fn new() -> Self {
        let mut archetype_index = HashMap::new();
        archetype_index.insert(Vec::new(), 0);
        Self {
            generations: Vec::new(),
            free_indices: Vec::new(),
            locations: Vec::new(),
            archetypes: vec![Archetype {
                signature: Vec::new(),
                entities: Vec::new(),
                columns: Vec::new(),
            }],
            archetype_index,
            tick: 0,
        }
    }

    /// Current change tick. Starts at 0 and only moves via `advance_tick`.
    pub const fn tick(&self) -> u32 {
        self.tick
    }

    /// Advance the change tick by 1 (wrapping). The scheduler will call
    /// this once per frame/step later; in this slice advancement is manual.
    /// Wrapping past `u32::MAX` reuses tick 0 and old stamps, so long-lived
    /// worlds must not rely on tick equality across a wrap.
    pub fn advance_tick(&mut self) {
        self.tick = self.tick.wrapping_add(1);
    }

    /// Whether `entity` currently refers to a live entity: not `NIL`, slot
    /// in range, generation matches, and a location is recorded.
    pub fn is_alive(&self, entity: Entity) -> bool {
        self.location_of(entity).is_some()
    }

    /// Number of live entities across all archetypes.
    pub fn entity_count(&self) -> usize {
        self.archetypes.iter().map(|arch| arch.entities.len()).sum()
    }

    /// Number of archetypes created so far, including the empty archetype
    /// and archetypes that have become empty (archetypes are never deleted
    /// in this slice). For tests and diagnostics.
    pub fn archetype_count(&self) -> usize {
        self.archetypes.len()
    }

    /// Allocate an entity in the empty archetype and return its handle.
    /// Reuses the most recently freed index when one is available, with the
    /// (already bumped) generation stored for that slot; otherwise appends
    /// a new slot with generation 1.
    ///
    /// # Panics
    /// Panics only if more than `u32::MAX` slots have ever been allocated,
    /// which cannot be represented in a packed handle.
    pub fn spawn(&mut self) -> Entity {
        let (index, generation) = if let Some(index) = self.free_indices.pop() {
            let generation = self
                .generations
                .get(index_usize(index))
                .copied()
                .unwrap_or(1);
            (index, generation)
        } else {
            let index = u32::try_from(self.generations.len())
                .expect("entity index overflow beyond u32::MAX slots");
            self.generations.push(1);
            self.locations.push(None);
            (index, 1)
        };
        let entity = Entity::new(index, generation);
        let archetype = self.empty_archetype();
        let row = {
            let arch = &mut self.archetypes[archetype];
            let row = arch.entities.len();
            arch.entities.push(entity);
            row
        };
        if let Some(slot) = self.locations.get_mut(index_usize(index)) {
            *slot = Some(Location { archetype, row });
        }
        entity
    }

    /// Remove an entity, its components, and bump its slot generation so
    /// existing handles to it become stale. The freed index becomes
    /// available for reuse by the next `spawn`.
    pub fn despawn(&mut self, entity: Entity) -> Result<(), EcsError> {
        let location = self.validate(entity)?;
        self.remove_row_and_fix(location);
        let slot = index_usize(entity.index());
        if let Some(generation) = self.generations.get_mut(slot) {
            *generation = next_generation(*generation);
        }
        if let Some(location_slot) = self.locations.get_mut(slot) {
            *location_slot = None;
        }
        self.free_indices.push(entity.index());
        Ok(())
    }

    /// Insert (or replace) a component on an alive entity.
    ///
    /// If the entity's archetype already contains `T`, the stored value is
    /// replaced in place. Otherwise the entity's whole row migrates to the
    /// archetype for the new signature (old signature plus `T`, sorted),
    /// preserving every other component value and its added/changed ticks.
    /// In both cases the inserted component's added and changed ticks are
    /// set to the current tick.
    pub fn insert<T: Component>(&mut self, entity: Entity, value: T) -> Result<(), EcsError> {
        let location = self.validate(entity)?;
        let type_id = TypeId::of::<T>();
        let tick = self.tick;

        let existing_pos = self
            .archetypes
            .get(location.archetype)
            .and_then(|arch| column_pos(&arch.signature, type_id));
        if let Some(pos) = existing_pos {
            if let Some(arch) = self.archetypes.get_mut(location.archetype)
                && let Some(column) = arch.columns.get_mut(pos)
            {
                if let Some(slot) = column.values.get_mut(location.row) {
                    *slot = Box::new(value);
                }
                if let Some(added) = column.added_ticks.get_mut(location.row) {
                    *added = tick;
                }
                if let Some(changed) = column.changed_ticks.get_mut(location.row) {
                    *changed = tick;
                }
            }
            return Ok(());
        }

        // Migration: build the new signature, lift the row out of the old
        // archetype, and push it into the target archetype.
        let mut new_signature = self
            .archetypes
            .get(location.archetype)
            .map_or_else(Vec::new, |arch| arch.signature.clone());
        match new_signature.binary_search(&type_id) {
            Ok(_) => {}
            Err(pos) => new_signature.insert(pos, type_id),
        }
        let target = self.get_or_create_archetype(new_signature);
        let removed = self.remove_row_and_fix(location);
        let new_location = self.push_row_to_archetype(
            target,
            entity,
            removed.cells,
            Some((type_id, Box::new(value), tick, tick)),
        );
        if let Some(slot) = self.locations.get_mut(index_usize(entity.index())) {
            *slot = Some(new_location);
        }
        Ok(())
    }

    /// Remove a component from an alive entity and return it, migrating
    /// the row back to the archetype without `T`. All other components and
    /// their ticks are preserved.
    pub fn remove_component<T: Component>(&mut self, entity: Entity) -> Result<T, EcsError> {
        let location = self.validate(entity)?;
        let type_id = TypeId::of::<T>();
        let missing = || EcsError::MissingComponent {
            entity,
            component: std::any::type_name::<T>(),
        };
        let pos = self
            .archetypes
            .get(location.archetype)
            .and_then(|arch| column_pos(&arch.signature, type_id))
            .ok_or_else(missing)?;
        // The column at `type_id` only ever stores `T` (constructed solely
        // by `insert::<T>`), so this downcast check is an invariant guard:
        // if it somehow failed we bail out before mutating any structure.
        let is_t = self
            .archetypes
            .get(location.archetype)
            .and_then(|arch| arch.columns.get(pos))
            .and_then(|column| column.values.get(location.row))
            .is_some_and(|boxed| boxed.is::<T>());
        if !is_t {
            return Err(missing());
        }

        let mut new_signature = self
            .archetypes
            .get(location.archetype)
            .map_or_else(Vec::new, |arch| arch.signature.clone());
        new_signature.remove(pos);
        let target = self.get_or_create_archetype(new_signature);
        let mut removed = self.remove_row_and_fix(location);

        let cell_pos = removed
            .cells
            .iter()
            .position(|cell| cell.type_id == type_id)
            .ok_or_else(missing)?;
        let cell = removed.cells.swap_remove(cell_pos);
        // Guaranteed by the `is::<T>()` guard above; the `Err` arm is
        // unreachable but keeps this free of `unwrap`/`expect`. If it were
        // ever hit, the entity has already migrated without `T`, so bail
        // out with the missing-component error rather than panicking.
        let value = match cell.value.downcast::<T>() {
            Ok(boxed) => *boxed,
            Err(_) => return Err(missing()),
        };

        let new_location = self.push_row_to_archetype(target, entity, removed.cells, None);
        if let Some(slot) = self.locations.get_mut(index_usize(entity.index())) {
            *slot = Some(new_location);
        }
        Ok(value)
    }

    /// Borrow a component, or `None` if the entity is stale/dead or does
    /// not have a component of type `T`.
    pub fn get<T: Component>(&self, entity: Entity) -> Option<&T> {
        let location = self.location_of(entity)?;
        let arch = self.archetypes.get(location.archetype)?;
        let pos = column_pos(&arch.signature, TypeId::of::<T>())?;
        let column = arch.columns.get(pos)?;
        column.values.get(location.row)?.downcast_ref::<T>()
    }

    /// Mutably borrow a component, or `None` if stale/missing. A successful
    /// borrow stamps the component's changed tick with the current tick.
    /// The added tick is left unchanged.
    pub fn get_mut<T: Component>(&mut self, entity: Entity) -> Option<&mut T> {
        let location = self.location_of(entity)?;
        let tick = self.tick;
        let arch = self.archetypes.get_mut(location.archetype)?;
        let pos = column_pos(&arch.signature, TypeId::of::<T>())?;
        let column = arch.columns.get_mut(pos)?;
        if let Some(changed) = column.changed_ticks.get_mut(location.row) {
            *changed = tick;
        }
        column.values.get_mut(location.row)?.downcast_mut::<T>()
    }

    /// Whether an alive entity currently has a component of type `T`.
    pub fn contains<T: Component>(&self, entity: Entity) -> bool {
        let Some(location) = self.location_of(entity) else {
            return false;
        };
        self.archetypes
            .get(location.archetype)
            .is_some_and(|arch| column_pos(&arch.signature, TypeId::of::<T>()).is_some())
    }

    /// Exact-tick change query: `true` iff the entity is alive, has a
    /// component of type `T`, and that component's added tick equals
    /// `tick` exactly. This is an equality test against a stored stamp,
    /// not a "since tick" comparison: if a component was added at tick 3,
    /// then `was_added::<T>(entity, 3)` is `true` and every other tick
    /// (including earlier ones) is `false`. Returns `false` for stale
    /// entities and for entities missing `T`.
    pub fn was_added<T: Component>(&self, entity: Entity, tick: u32) -> bool {
        self.tick_matches::<T>(entity, tick, true)
    }

    /// Exact-tick change query, like [`World::was_added`] but testing the
    /// changed tick: `true` iff the entity is alive, has `T`, and `T`'s
    /// changed tick equals `tick` exactly. `insert` and `get_mut` (and the
    /// `for_each2` family, for its mutable component(s)) stamp the changed
    /// tick; plain reads via `get` never do.
    pub fn was_changed<T: Component>(&self, entity: Entity, tick: u32) -> bool {
        self.tick_matches::<T>(entity, tick, false)
    }

    /// Iterate `(A, B)` pairs for every entity that has both components,
    /// in archetype creation order and row order within each archetype.
    /// Entities missing either component are skipped. `A` and `B` may be
    /// the same type (both borrows are shared).
    pub fn iter2<'a, A: Component, B: Component>(
        &'a self,
    ) -> impl Iterator<Item = (&'a A, &'a B)> + 'a {
        let type_a = TypeId::of::<A>();
        let type_b = TypeId::of::<B>();
        let mut iterators: Vec<Box<dyn Iterator<Item = (&'a A, &'a B)> + 'a>> = Vec::new();
        for arch in &self.archetypes {
            let (Some(pos_a), Some(pos_b)) = (
                column_pos(&arch.signature, type_a),
                column_pos(&arch.signature, type_b),
            ) else {
                continue;
            };
            let (Some(column_a), Some(column_b)) =
                (arch.columns.get(pos_a), arch.columns.get(pos_b))
            else {
                continue;
            };
            let iter = column_a
                .values
                .iter()
                .zip(column_b.values.iter())
                .filter_map(
                    |(a, b)| match (a.downcast_ref::<A>(), b.downcast_ref::<B>()) {
                        (Some(a), Some(b)) => Some((a, b)),
                        _ => None,
                    },
                );
            iterators.push(Box::new(iter));
        }
        iterators.into_iter().flatten()
    }

    /// Call `f` for every entity having both `A` and `B`, with `A` mutable
    /// and `B` shared. Returns the number of entities visited.
    ///
    /// Changed-tick granularity is coarse: after visiting an archetype,
    /// every row's `A` changed tick in that archetype is set to the current
    /// tick (all rows of a matching archetype are visited, so this is
    /// exact at archetype granularity). `B` ticks are not touched.
    /// `A` and `B` must be distinct types; with `A == B` (where a shared
    /// and a mutable borrow of the same value would alias) nothing is
    /// visited and 0 is returned.
    pub fn for_each2<A: Component, B: Component>(
        &mut self,
        mut f: impl FnMut(&mut A, &B),
    ) -> usize {
        self.for_each2_inner::<A, B>(false, |a, b| f(a, b))
    }

    /// Call `f` for every entity having both `A` and `B`, both mutable.
    /// This is the form hot systems should use, e.g. integrating velocity
    /// into a transform. Returns the number of entities visited.
    ///
    /// Both `A` and `B` changed ticks are stamped with the current tick
    /// for every visited archetype (coarse, archetype-granular; see
    /// [`World::for_each2`]). `A` and `B` must be distinct types; with
    /// `A == B` nothing is visited and 0 is returned, since two `&mut`
    /// borrows of the same value cannot exist.
    pub fn for_each2_mut<A: Component, B: Component>(
        &mut self,
        f: impl FnMut(&mut A, &mut B),
    ) -> usize {
        self.for_each2_inner::<A, B>(true, f)
    }

    fn for_each2_inner<A: Component, B: Component>(
        &mut self,
        mark_b_changed: bool,
        mut f: impl FnMut(&mut A, &mut B),
    ) -> usize {
        let type_a = TypeId::of::<A>();
        let type_b = TypeId::of::<B>();
        if type_a == type_b {
            return 0;
        }
        let tick = self.tick;
        let mut visited = 0_usize;
        for arch in &mut self.archetypes {
            let (Some(pos_a), Some(pos_b)) = (
                column_pos(&arch.signature, type_a),
                column_pos(&arch.signature, type_b),
            ) else {
                continue;
            };
            let Some((column_a, column_b)) = split_two_mut(&mut arch.columns, pos_a, pos_b) else {
                continue;
            };
            for (a_box, b_box) in column_a.values.iter_mut().zip(column_b.values.iter_mut()) {
                if let (Some(a), Some(b)) = (a_box.downcast_mut::<A>(), b_box.downcast_mut::<B>()) {
                    f(a, b);
                    visited += 1;
                }
            }
            column_a.changed_ticks.fill(tick);
            if mark_b_changed {
                column_b.changed_ticks.fill(tick);
            }
        }
        visited
    }

    fn tick_matches<T: Component>(&self, entity: Entity, tick: u32, added: bool) -> bool {
        let Some(location) = self.location_of(entity) else {
            return false;
        };
        let Some(arch) = self.archetypes.get(location.archetype) else {
            return false;
        };
        let Some(pos) = column_pos(&arch.signature, TypeId::of::<T>()) else {
            return false;
        };
        let Some(column) = arch.columns.get(pos) else {
            return false;
        };
        let stamps = if added {
            &column.added_ticks
        } else {
            &column.changed_ticks
        };
        stamps.get(location.row).is_some_and(|&stamp| stamp == tick)
    }

    fn location_of(&self, entity: Entity) -> Option<Location> {
        if entity == Entity::NIL {
            return None;
        }
        let slot = index_usize(entity.index());
        // Out-of-range slot: `?` returns `None`. In-range but mismatched
        // generation: stale handle.
        if self.generations.get(slot).copied()? != entity.generation() {
            return None;
        }
        self.locations.get(slot).copied().flatten()
    }

    fn validate(&self, entity: Entity) -> Result<Location, EcsError> {
        self.location_of(entity)
            .ok_or(EcsError::StaleEntity(entity))
    }

    fn empty_archetype(&self) -> usize {
        self.archetype_index
            .get(&Vec::<TypeId>::new())
            .copied()
            .unwrap_or(0)
    }

    fn get_or_create_archetype(&mut self, signature: Vec<TypeId>) -> usize {
        if let Some(&idx) = self.archetype_index.get(&signature) {
            return idx;
        }
        let idx = self.archetypes.len();
        let columns = signature.iter().map(|_| Column::new()).collect();
        self.archetypes.push(Archetype {
            signature: signature.clone(),
            entities: Vec::new(),
            columns,
        });
        self.archetype_index.insert(signature, idx);
        idx
    }

    /// Lift row `location` out of its archetype (`swap_remove` everywhere)
    /// and rewrite the location of the entity swapped into the vacated row.
    fn remove_row_and_fix(&mut self, location: Location) -> RemovedRow {
        let removed = {
            let arch = &mut self.archetypes[location.archetype];
            arch.entities.swap_remove(location.row);
            let mut cells = Vec::with_capacity(arch.signature.len());
            for (column, &type_id) in arch.columns.iter_mut().zip(arch.signature.iter()) {
                let (value, added_tick, changed_tick) = column.swap_remove(location.row);
                cells.push(RemovedCell {
                    type_id,
                    value,
                    added_tick,
                    changed_tick,
                });
            }
            let moved = arch.entities.get(location.row).copied();
            (RemovedRow { cells }, moved)
        };
        let (removed_row, moved) = removed;
        if let Some(moved_entity) = moved
            && let Some(slot) = self.locations.get_mut(index_usize(moved_entity.index()))
        {
            *slot = Some(location);
        }
        removed_row
    }

    /// Append a lifted row (plus an optional extra cell, e.g. a freshly
    /// inserted component) to a target archetype. Returns its new location.
    /// Every cell's `TypeId` must be present in the target signature; that
    /// holds by construction for both migration directions.
    fn push_row_to_archetype(
        &mut self,
        target: usize,
        entity: Entity,
        cells: Vec<RemovedCell>,
        extra: Option<(TypeId, Box<dyn Any>, u32, u32)>,
    ) -> Location {
        let row = self
            .archetypes
            .get(target)
            .map_or(0, |arch| arch.entities.len());
        for cell in cells {
            let arch = &mut self.archetypes[target];
            if let Some(pos) = column_pos(&arch.signature, cell.type_id)
                && let Some(column) = arch.columns.get_mut(pos)
            {
                column.push(cell.value, cell.added_tick, cell.changed_tick);
            }
        }
        if let Some((type_id, value, added_tick, changed_tick)) = extra {
            let arch = &mut self.archetypes[target];
            if let Some(pos) = column_pos(&arch.signature, type_id)
                && let Some(column) = arch.columns.get_mut(pos)
            {
                column.push(value, added_tick, changed_tick);
            }
        }
        if let Some(arch) = self.archetypes.get_mut(target) {
            arch.entities.push(entity);
        }
        Location {
            archetype: target,
            row,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::split_two_mut;

    #[test]
    fn split_two_mut_disjoint_and_alias() {
        let mut data = vec![1_u32, 2, 3, 4];
        let (a, b) = split_two_mut(&mut data, 0, 3).expect("distinct indices");
        *a += 10;
        *b += 10;
        assert_eq!(data, vec![11, 2, 3, 14]);

        let mut data = vec![1_u32, 2, 3, 4];
        let (a, b) = split_two_mut(&mut data, 2, 1).expect("distinct indices reversed");
        *a += 10;
        *b += 10;
        assert_eq!(data, vec![1, 12, 13, 4]);

        let mut data = vec![1_u32, 2, 3, 4];
        assert!(split_two_mut(&mut data, 1, 1).is_none());
        assert!(split_two_mut(&mut data, 0, 9).is_none());
    }
}
