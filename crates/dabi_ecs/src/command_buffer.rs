//! Deferred structural commands.
//!
//! A `CommandBuffer` queues `insert` / `remove` / `despawn` operations
//! against entity handles that already exist at queue time, and replays
//! them against a `World` in FIFO order on `apply`. Validity is judged at
//! apply time, not queue time: an operation queued for an entity that an
//! earlier operation in the same buffer despawns will fail with
//! `EcsError::StaleEntity`. Failures do not abort the replay; `apply`
//! executes every queued operation and returns the errors of the failed
//! ones, in the order they failed.
//!
//! Limitation (honest, Phase 0): deferred *spawn* is unsupported. Spawning
//! through a buffer would require reserving an entity id at queue time so
//! later queued operations could refer to it, and the world has no reserve
//! API yet. Queue spawns by spawning immediately on the world, or not at
//! all; this buffer deliberately has no `spawn` method rather than a
//! half-working one.

use crate::component::Component;
use crate::entity::Entity;
use crate::error::EcsError;
use crate::world::World;

/// One queued world mutation.
type Operation = Box<dyn FnOnce(&mut World) -> Result<(), EcsError>>;

/// A FIFO queue of deferred world mutations. See the module documentation
/// for ordering, error, and deferred-spawn semantics.
pub struct CommandBuffer {
    ops: Vec<Operation>,
}

impl Default for CommandBuffer {
    fn default() -> Self {
        Self::new()
    }
}

impl CommandBuffer {
    /// Create an empty buffer.
    pub fn new() -> Self {
        Self { ops: Vec::new() }
    }

    /// Number of queued (not yet applied) operations.
    pub fn len(&self) -> usize {
        self.ops.len()
    }

    /// Whether no operations are queued.
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// Drop all queued operations without applying them.
    pub fn clear(&mut self) {
        self.ops.clear();
    }

    /// Queue an `insert` of `component` onto `entity`, executed on `apply`.
    pub fn insert<T: Component>(&mut self, entity: Entity, component: T) {
        self.ops
            .push(Box::new(move |world| world.insert(entity, component)));
    }

    /// Queue a `remove_component::<T>` on `entity`, executed on `apply`.
    /// The removed value is dropped when the operation runs.
    pub fn remove<T: Component>(&mut self, entity: Entity) {
        self.ops.push(Box::new(move |world| {
            world.remove_component::<T>(entity).map(|_| ())
        }));
    }

    /// Queue a `despawn` of `entity`, executed on `apply`.
    pub fn despawn(&mut self, entity: Entity) {
        self.ops.push(Box::new(move |world| world.despawn(entity)));
    }

    /// Execute every queued operation in FIFO order against `world`,
    /// emptying the buffer. Returns the errors of failed operations in
    /// the order they failed; successful operations are applied
    /// regardless of earlier failures.
    pub fn apply(&mut self, world: &mut World) -> Vec<EcsError> {
        let ops = std::mem::take(&mut self.ops);
        let mut errors = Vec::new();
        for op in ops {
            if let Err(error) = op(world) {
                errors.push(error);
            }
        }
        errors
    }
}
