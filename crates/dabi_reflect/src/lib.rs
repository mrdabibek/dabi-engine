//! Dabi Engine reflection (Tier 1): runtime type/field registry.
//!
//! A minimal but real registry for reflection-driven tooling (the editor
//! Inspector is the intended future consumer; it is not built here).
//! Types are registered manually with [`field`] helpers — there is no
//! derive/proc-macro in this slice, no `serde` integration, and values
//! are a closed set ([`ValueKind`]/[`RefValue`]): `f32`, `i32`, `bool`,
//! `string`, `vec3`, `vec4`, `quat`. There are no nested-struct or enum
//! values yet.
//!
//! Registration validates names (empty type/field names, duplicate
//! fields within a type, duplicate type names) and leaves the registry
//! unchanged on failure. Field access is type-erased: values pass as
//! `&dyn Any` / `&mut dyn Any`, and each field's getter/setter downcasts
//! to the concrete type captured at registration, reporting
//! [`ReflectError::WrongType`] on mismatch. Sets are kind-checked
//! against the declared [`ValueKind`] ([`ReflectError::TypeMismatch`]),
//! both in the [`field`] helper and in [`TypeRegistry::set_field`], so
//! manually constructed [`FieldInfo`]s are checked too. Gets validate
//! the returned value's kind against the declared kind the same way.
//!
//! Types are stored behind [`Arc`] in a `BTreeMap`, so
//! [`TypeRegistry::type_names`] is deterministically sorted and a
//! cloned `Arc<TypeInfo>` (see [`TypeRegistry::get_arc`]) stays valid
//! after further registrations.
//!
//! # Example
//!
//! ```
//! use dabi_reflect::{field, RefValue, ReflectError, TypeInfo, TypeRegistry, ValueKind};
//!
//! struct Point {
//!     x: f32,
//! }
//!
//! let mut registry = TypeRegistry::new();
//! registry
//!     .register(
//!         TypeInfo::new("Point").with_field(field(
//!             "x",
//!             ValueKind::F32,
//!             |p: &Point| RefValue::F32(p.x),
//!             |p: &mut Point, v: &RefValue| match v {
//!                 RefValue::F32(x) => {
//!                     p.x = *x;
//!                     Ok(())
//!                 }
//!                 other => Err(ReflectError::TypeMismatch {
//!                     field: "x".to_string(),
//!                     expected: ValueKind::F32,
//!                     actual: other.kind(),
//!                 }),
//!             },
//!         )),
//!     )
//!     .unwrap();
//!
//! let mut point = Point { x: 1.5 };
//! let erased: &mut dyn std::any::Any = &mut point;
//! registry
//!     .set_field("Point", erased, "x", &RefValue::F32(2.5))
//!     .unwrap();
//! assert_eq!(point.x, 2.5);
//! ```

#![forbid(unsafe_code)]

use std::any::{Any, TypeId, type_name};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;

/// Closed set of reflected value kinds (v1).
///
/// Adding a kind is a breaking change for exhaustive matches downstream;
/// Inspector-style consumers switch on this to pick an editor widget.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ValueKind {
    /// 32-bit float scalar.
    F32,
    /// 32-bit signed integer scalar.
    I32,
    /// Boolean flag.
    Bool,
    /// Owned string.
    String,
    /// 3-component float vector (`[x, y, z]`), meters in 3D.
    Vec3,
    /// 4-component float vector (`[x, y, z, w]`), e.g. an RGBA color
    /// factor in the editor's material inspector.
    Vec4,
    /// Quaternion (`[x, y, z, w]`).
    Quat,
}

impl ValueKind {
    /// Stable lowercase tag: `"f32"`, `"i32"`, `"bool"`, `"string"`,
    /// `"vec3"`, `"vec4"`, `"quat"`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::I32 => "i32",
            Self::Bool => "bool",
            Self::String => "string",
            Self::Vec3 => "vec3",
            Self::Vec4 => "vec4",
            Self::Quat => "quat",
        }
    }
}

impl fmt::Display for ValueKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A reflected field value (closed set matching [`ValueKind`]).
#[derive(Clone, Debug, PartialEq)]
pub enum RefValue {
    /// 32-bit float scalar.
    F32(f32),
    /// 32-bit signed integer scalar.
    I32(i32),
    /// Boolean flag.
    Bool(bool),
    /// Owned string.
    String(String),
    /// 3-component float vector (`[x, y, z]`).
    Vec3([f32; 3]),
    /// 4-component float vector (`[x, y, z, w]`).
    Vec4([f32; 4]),
    /// Quaternion (`[x, y, z, w]`).
    Quat([f32; 4]),
}

impl RefValue {
    /// The [`ValueKind`] of this value.
    #[must_use]
    pub const fn kind(&self) -> ValueKind {
        match self {
            Self::F32(_) => ValueKind::F32,
            Self::I32(_) => ValueKind::I32,
            Self::Bool(_) => ValueKind::Bool,
            Self::String(_) => ValueKind::String,
            Self::Vec3(_) => ValueKind::Vec3,
            Self::Vec4(_) => ValueKind::Vec4,
            Self::Quat(_) => ValueKind::Quat,
        }
    }
}

/// Errors from registration and from erased field access.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum ReflectError {
    /// A type with this name is already registered.
    #[error("duplicate type registration: {0:?}")]
    DuplicateType(String),
    /// Empty type name or empty field name (payload is the offending
    /// name, i.e. empty).
    #[error("invalid empty name: {0:?}")]
    InvalidName(String),
    /// Two fields with the same name on one type.
    #[error("duplicate field {field:?} on type {type_name:?}")]
    DuplicateField {
        /// Registered type name.
        type_name: String,
        /// Duplicated field name.
        field: String,
    },
    /// No type with this name is registered.
    #[error("unknown type: {0:?}")]
    UnknownType(String),
    /// The type has no field with this name.
    #[error("unknown field {field:?} on type {type_name:?}")]
    UnknownField {
        /// Registered type name that was looked up.
        type_name: String,
        /// Field name that was not found.
        field: String,
    },
    /// The erased value is not the concrete type the field was
    /// registered for. `expected` is `std::any::type_name::<T>()` of
    /// the registered concrete type; `actual` is the `Debug` of the
    /// erased value's `TypeId` (`dyn Any` exposes no type *name*).
    #[error("wrong concrete type: expected {expected}, actual {actual}")]
    WrongType {
        /// `type_name::<T>()` of the type the field expects.
        expected: String,
        /// `Debug` of the actual erased value's `TypeId`.
        actual: String,
    },
    /// The supplied/returned [`RefValue`] kind differs from the
    /// field's declared [`ValueKind`].
    #[error("type mismatch for field {field:?}: expected {expected}, actual {actual}")]
    TypeMismatch {
        /// Field whose kind mismatched.
        field: String,
        /// Declared field kind.
        expected: ValueKind,
        /// Kind of the supplied/returned value.
        actual: ValueKind,
    },
}

fn wrong_type<T: 'static>(actual: TypeId) -> ReflectError {
    ReflectError::WrongType {
        expected: type_name::<T>().to_string(),
        actual: format!("{actual:?}"),
    }
}

/// Erased field getter: read a [`RefValue`] from a concrete value
/// passed as `&dyn Any`.
pub type FieldGetter = dyn Fn(&dyn Any) -> Result<RefValue, ReflectError> + Send + Sync;

/// Erased field setter: write a [`RefValue`] into a concrete value
/// passed as `&mut dyn Any`.
pub type FieldSetter = dyn Fn(&mut dyn Any, &RefValue) -> Result<(), ReflectError> + Send + Sync;

/// One reflected field: its name/declared kind plus erased accessors.
///
/// Construct with [`field`] for the checked path. The fields are
/// public so a custom accessor can be supplied, but hand-built
/// accessors bypass the getter's returned-kind check in [`field`]
/// (the registry still kind-checks sets and get results by declared
/// kind — see crate docs).
pub struct FieldInfo {
    /// Field name (must be non-empty and unique within its type;
    /// enforced at [`TypeRegistry::register`], not here).
    pub name: String,
    /// Declared kind of values this field holds.
    pub kind: ValueKind,
    /// Read the field from an erased `&dyn Any` concrete value.
    pub get: Box<FieldGetter>,
    /// Write the field on an erased `&mut dyn Any` concrete value.
    pub set: Box<FieldSetter>,
}

impl fmt::Debug for FieldInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FieldInfo")
            .field("name", &self.name)
            .field("kind", &self.kind)
            .finish_non_exhaustive()
    }
}

/// Build a [`FieldInfo`] for field `name` of concrete type `T`.
///
/// The getter closure is called only after the erased value downcasts
/// to `T`; on failure the error is [`ReflectError::WrongType`] with
/// `expected = type_name::<T>()`. The returned value's kind is also
/// checked against `kind` ([`ReflectError::TypeMismatch`]).
///
/// The setter closure is called only after `value.kind() == kind`
/// holds (else [`ReflectError::TypeMismatch`]) and the erased value
/// downcasts to `T` (else [`ReflectError::WrongType`]).
pub fn field<T: 'static>(
    name: &str,
    kind: ValueKind,
    get: impl Fn(&T) -> RefValue + Send + Sync + 'static,
    set: impl Fn(&mut T, &RefValue) -> Result<(), ReflectError> + Send + Sync + 'static,
) -> FieldInfo {
    let get_name = name.to_string();
    let set_name = name.to_string();
    FieldInfo {
        name: name.to_string(),
        kind,
        get: Box::new(move |value: &dyn Any| {
            let typed = value
                .downcast_ref::<T>()
                .ok_or_else(|| wrong_type::<T>(value.type_id()))?;
            let reflected = get(typed);
            let actual = reflected.kind();
            if actual != kind {
                return Err(ReflectError::TypeMismatch {
                    field: get_name.clone(),
                    expected: kind,
                    actual,
                });
            }
            Ok(reflected)
        }),
        set: Box::new(move |value: &mut dyn Any, new_value: &RefValue| {
            let actual = new_value.kind();
            if actual != kind {
                return Err(ReflectError::TypeMismatch {
                    field: set_name.clone(),
                    expected: kind,
                    actual,
                });
            }
            let actual_id = Any::type_id(&*value);
            let typed = value
                .downcast_mut::<T>()
                .ok_or_else(|| wrong_type::<T>(actual_id))?;
            set(typed, new_value)
        }),
    }
}

/// Reflection metadata for one registered type.
#[derive(Debug)]
pub struct TypeInfo {
    /// Registered (unique, non-empty) type name.
    pub name: String,
    /// Fields in declaration order.
    pub fields: Vec<FieldInfo>,
}

impl TypeInfo {
    /// A type with no fields yet; add fields with [`Self::with_field`]
    /// (or push to `fields` directly). Nothing is validated until
    /// [`TypeRegistry::register`].
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            fields: Vec::new(),
        }
    }

    /// Builder: append `f` (no validation until registration).
    ///
    /// Named `with_field` rather than `field` because Rust cannot
    /// overload the lookup accessor [`Self::field`].
    #[must_use]
    pub fn with_field(mut self, f: FieldInfo) -> Self {
        self.fields.push(f);
        self
    }

    /// Look up a field by name.
    #[must_use]
    pub fn field(&self, name: &str) -> Option<&FieldInfo> {
        self.fields.iter().find(|f| f.name == name)
    }

    /// Field names in declaration order.
    #[must_use]
    pub fn field_names(&self) -> Vec<&str> {
        self.fields.iter().map(|f| f.name.as_str()).collect()
    }
}

/// Registry of reflected types, keyed by name.
///
/// Backed by a `BTreeMap<String, Arc<TypeInfo>>`, so
/// [`Self::type_names`] is sorted deterministically and a cloned
/// `Arc` from [`Self::get_arc`] remains valid for the lifetime of the
/// clone regardless of later registrations.
#[derive(Debug, Default)]
pub struct TypeRegistry {
    types: BTreeMap<String, Arc<TypeInfo>>,
}

impl TypeRegistry {
    /// An empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Validate and register `info`.
    ///
    /// Fails (leaving the registry unchanged) on: empty type name or
    /// empty field name ([`ReflectError::InvalidName`]), a field name
    /// repeated within `info` ([`ReflectError::DuplicateField`], first
    /// repeat in declaration order), or an already-registered type
    /// name ([`ReflectError::DuplicateType`]). A type with zero fields
    /// is allowed.
    pub fn register(&mut self, info: TypeInfo) -> Result<(), ReflectError> {
        if info.name.is_empty() {
            return Err(ReflectError::InvalidName(info.name.clone()));
        }
        let mut seen: BTreeSet<&str> = BTreeSet::new();
        for f in &info.fields {
            if f.name.is_empty() {
                return Err(ReflectError::InvalidName(f.name.clone()));
            }
            if !seen.insert(f.name.as_str()) {
                return Err(ReflectError::DuplicateField {
                    type_name: info.name.clone(),
                    field: f.name.clone(),
                });
            }
        }
        if self.types.contains_key(&info.name) {
            return Err(ReflectError::DuplicateType(info.name.clone()));
        }
        let key = info.name.clone();
        self.types.insert(key, Arc::new(info));
        Ok(())
    }

    /// The registered type named `type_name`, if any.
    #[must_use]
    pub fn get(&self, type_name: &str) -> Option<&TypeInfo> {
        self.types.get(type_name).map(Arc::as_ref)
    }

    /// A shared `Arc` handle to the registered type named
    /// `type_name`, if any. The handle stays valid after further
    /// registrations on this registry.
    #[must_use]
    pub fn get_arc(&self, type_name: &str) -> Option<Arc<TypeInfo>> {
        self.types.get(type_name).cloned()
    }

    /// Registered type names, sorted (`BTreeMap` iteration order).
    #[must_use]
    pub fn type_names(&self) -> Vec<&str> {
        self.types.keys().map(String::as_str).collect()
    }

    /// Number of registered types.
    #[must_use]
    pub fn len(&self) -> usize {
        self.types.len()
    }

    /// Whether no types are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.types.is_empty()
    }

    fn lookup_field<'a>(
        &'a self,
        type_name: &str,
        field_name: &str,
    ) -> Result<&'a FieldInfo, ReflectError> {
        let info = self
            .get(type_name)
            .ok_or_else(|| ReflectError::UnknownType(type_name.to_string()))?;
        info.field(field_name)
            .ok_or_else(|| ReflectError::UnknownField {
                type_name: type_name.to_string(),
                field: field_name.to_string(),
            })
    }

    /// Read `field_name` from erased `value` as registered under
    /// `type_name`. The returned value's kind is checked against the
    /// field's declared kind.
    pub fn get_field(
        &self,
        type_name: &str,
        value: &dyn Any,
        field_name: &str,
    ) -> Result<RefValue, ReflectError> {
        let field = self.lookup_field(type_name, field_name)?;
        let reflected = (field.get)(value)?;
        let actual = reflected.kind();
        if actual != field.kind {
            return Err(ReflectError::TypeMismatch {
                field: field_name.to_string(),
                expected: field.kind,
                actual,
            });
        }
        Ok(reflected)
    }

    /// Write `field_name` on erased `value` as registered under
    /// `type_name`. `new_value.kind()` must equal the field's declared
    /// kind (checked here, before the field's own setter runs).
    pub fn set_field(
        &self,
        type_name: &str,
        value: &mut dyn Any,
        field_name: &str,
        new_value: &RefValue,
    ) -> Result<(), ReflectError> {
        let field = self.lookup_field(type_name, field_name)?;
        let actual = new_value.kind();
        if actual != field.kind {
            return Err(ReflectError::TypeMismatch {
                field: field_name.to_string(),
                expected: field.kind,
                actual,
            });
        }
        (field.set)(value, new_value)
    }
}

#[cfg(test)]
mod tests {
    use super::{RefValue, ReflectError, TypeRegistry, ValueKind};

    #[test]
    fn value_kind_tags_and_display() {
        let cases = [
            (ValueKind::F32, "f32"),
            (ValueKind::I32, "i32"),
            (ValueKind::Bool, "bool"),
            (ValueKind::String, "string"),
            (ValueKind::Vec3, "vec3"),
            (ValueKind::Quat, "quat"),
        ];
        for (kind, tag) in cases {
            assert_eq!(kind.as_str(), tag);
            assert_eq!(kind.to_string(), tag);
        }
    }

    #[test]
    fn ref_value_reports_its_kind() {
        assert_eq!(RefValue::F32(1.5).kind(), ValueKind::F32);
        assert_eq!(RefValue::I32(-2).kind(), ValueKind::I32);
        assert_eq!(RefValue::Bool(true).kind(), ValueKind::Bool);
        assert_eq!(RefValue::String("a".to_string()).kind(), ValueKind::String);
        assert_eq!(RefValue::Vec3([1.0, 2.0, 3.0]).kind(), ValueKind::Vec3);
        assert_eq!(RefValue::Quat([0.0, 0.0, 0.0, 1.0]).kind(), ValueKind::Quat);
    }

    #[test]
    fn empty_registry_behaviour() {
        let registry = TypeRegistry::new();
        assert!(registry.is_empty());
        assert_eq!(registry.len(), 0);
        assert_eq!(registry.type_names(), Vec::<&str>::new());
        assert!(registry.get("Nope").is_none());
        assert!(registry.get_arc("Nope").is_none());

        let value = 42_i32;
        let erased: &dyn std::any::Any = &value;
        assert!(matches!(
            registry.get_field("Nope", erased, "x"),
            Err(ReflectError::UnknownType(name)) if name == "Nope"
        ));
    }

    #[test]
    fn error_messages_name_the_offender() {
        assert!(
            ReflectError::DuplicateType("A".to_string())
                .to_string()
                .contains('A')
        );
        assert!(
            ReflectError::UnknownType("B".to_string())
                .to_string()
                .contains('B')
        );
        assert!(
            ReflectError::TypeMismatch {
                field: "yaw".to_string(),
                expected: ValueKind::F32,
                actual: ValueKind::Bool,
            }
            .to_string()
            .contains("yaw")
        );
    }
}
