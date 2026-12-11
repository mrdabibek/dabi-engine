//! Dabi Engine ECS (Tier 1): a minimal, real archetype ECS.
//!
//! Phase 0 slice. Entities are generational handles ([`Entity`]); storage
//! is dense archetypes keyed by sorted component signatures, with column
//! vectors parallel to each archetype's entity rows (`Vec<Box<dyn Any>>`
//! values plus added/changed tick vectors — see the `world` module for the
//! exact layout). Inserting/removing a component migrates the entity's row
//! to another archetype, preserving all other components. Change ticks are
//! stamped per component row on `insert`/`get_mut`/query mutation and are
//! queried with exact-tick equality via `was_added`/`was_changed`;
//! [`World::advance_tick`] moves the tick (a scheduler will drive it
//! later). Structural changes can be deferred through [`CommandBuffer`],
//! which replays queued operations FIFO and collects errors; deferred
//! spawn is documented there as unsupported in this slice.
//!
//! `Entity` is deliberately duplicated inside this crate instead of
//! depending on `dabi_core` handles: the `dabi_core` handle API is being
//! defined concurrently (Agent 1) and was not stable to depend on when
//! this slice was built. The semantics here match the intended contract
//! (packed `u64`, generation starts at 1, 0 skipped on wrap) so the two
//! can be unified later without behaviour changes. See the `entity`
//! module documentation.
//!
//! The `World` is single-threaded in this slice: erased columns are not
//! `Send`/`Sync`, so neither is the world. Safe Rust only
//! (`#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

mod command_buffer;
mod component;
mod entity;
mod error;
mod world;

pub use command_buffer::CommandBuffer;
pub use component::Component;
pub use entity::Entity;
pub use error::EcsError;
pub use world::World;
