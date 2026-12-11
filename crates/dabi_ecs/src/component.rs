//! Component marker trait.

/// Marker trait for types that can be stored as components in a [`crate::World`].
///
/// Design choice (Phase 0): this trait is blanket-implemented for every
/// `'static` type (`impl<T: 'static> Component for T`). Any `'static` type
/// can therefore be used directly as a component without boilerplate, and
/// the trait exists as the bound in the public API so a future explicit
/// registration scheme can replace the blanket impl without changing call
/// sites. Non-`'static` types are rejected by the existing `'static` bound
/// on the underlying storage (`Box<dyn Any>`).
pub trait Component: 'static {}

impl<T: 'static> Component for T {}
