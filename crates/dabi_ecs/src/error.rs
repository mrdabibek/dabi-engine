//! Errors returned by fallible `World` operations.

use crate::entity::Entity;
use thiserror::Error;

/// Errors from `World` operations. Only variants that are actually produced
/// by this slice are defined; for example there is no `DuplicateComponent`
/// because `insert` replaces an existing component of the same type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum EcsError {
    /// The handle is `Entity::NIL`, was never spawned, has been despawned,
    /// or its generation no longer matches the slot's current generation.
    #[error("stale entity handle: {0:?}")]
    StaleEntity(Entity),
    /// The entity is alive but does not have a component of the named type.
    /// `component` is the `std::any::type_name` of the requested type.
    #[error("entity {entity:?} does not have component {component}")]
    MissingComponent {
        /// Handle that lacks the component.
        entity: Entity,
        /// Human-readable name of the requested component type.
        component: &'static str,
    },
}
