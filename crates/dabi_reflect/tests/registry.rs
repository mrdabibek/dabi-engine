//! Integration tests for the Tier-1 reflection registry: manual
//! registration of a sample `TransformLike`, erased get/set
//! roundtrips, and registration/access error semantics.

use std::any::Any;
use std::sync::Arc;

use dabi_reflect::{RefValue, ReflectError, TypeInfo, TypeRegistry, ValueKind, field};

#[derive(Debug, PartialEq)]
struct TransformLike {
    translation: [f32; 3],
    rotation: [f32; 4],
    yaw: f32,
    layer: i32,
    label: String,
    visible: bool,
}

#[derive(Debug)]
struct OtherStruct {
    x: f32,
}

fn sample() -> TransformLike {
    TransformLike {
        translation: [1.0, 2.0, 3.0],
        rotation: [0.0, 0.0, 0.0, 1.0],
        yaw: 0.5,
        layer: 7,
        label: "hero".to_string(),
        visible: true,
    }
}

fn mismatch(field_name: &str, expected: ValueKind, other: &RefValue) -> ReflectError {
    ReflectError::TypeMismatch {
        field: field_name.to_string(),
        expected,
        actual: other.kind(),
    }
}

fn transform_type() -> TypeInfo {
    TypeInfo::new("TransformLike")
        .with_field(field(
            "translation",
            ValueKind::Vec3,
            |t: &TransformLike| RefValue::Vec3(t.translation),
            |t: &mut TransformLike, v: &RefValue| match v {
                RefValue::Vec3(a) => {
                    t.translation = *a;
                    Ok(())
                }
                other => Err(mismatch("translation", ValueKind::Vec3, other)),
            },
        ))
        .with_field(field(
            "rotation",
            ValueKind::Quat,
            |t: &TransformLike| RefValue::Quat(t.rotation),
            |t: &mut TransformLike, v: &RefValue| match v {
                RefValue::Quat(a) => {
                    t.rotation = *a;
                    Ok(())
                }
                other => Err(mismatch("rotation", ValueKind::Quat, other)),
            },
        ))
        .with_field(field(
            "yaw",
            ValueKind::F32,
            |t: &TransformLike| RefValue::F32(t.yaw),
            |t: &mut TransformLike, v: &RefValue| match v {
                RefValue::F32(x) => {
                    t.yaw = *x;
                    Ok(())
                }
                other => Err(mismatch("yaw", ValueKind::F32, other)),
            },
        ))
        .with_field(field(
            "layer",
            ValueKind::I32,
            |t: &TransformLike| RefValue::I32(t.layer),
            |t: &mut TransformLike, v: &RefValue| match v {
                RefValue::I32(x) => {
                    t.layer = *x;
                    Ok(())
                }
                other => Err(mismatch("layer", ValueKind::I32, other)),
            },
        ))
        .with_field(field(
            "label",
            ValueKind::String,
            |t: &TransformLike| RefValue::String(t.label.clone()),
            |t: &mut TransformLike, v: &RefValue| match v {
                RefValue::String(s) => {
                    t.label.clone_from(s);
                    Ok(())
                }
                other => Err(mismatch("label", ValueKind::String, other)),
            },
        ))
        .with_field(field(
            "visible",
            ValueKind::Bool,
            |t: &TransformLike| RefValue::Bool(t.visible),
            |t: &mut TransformLike, v: &RefValue| match v {
                RefValue::Bool(b) => {
                    t.visible = *b;
                    Ok(())
                }
                other => Err(mismatch("visible", ValueKind::Bool, other)),
            },
        ))
}

fn registry_with_transform() -> TypeRegistry {
    let mut registry = TypeRegistry::new();
    registry.register(transform_type()).unwrap();
    registry
}

fn bits(x: f32) -> u32 {
    x.to_bits()
}

/// Erased-access helper: reads `yaw` without knowing the concrete type.
fn read_yaw(registry: &TypeRegistry, value: &dyn Any) -> Result<f32, ReflectError> {
    match registry.get_field("TransformLike", value, "yaw")? {
        RefValue::F32(yaw) => Ok(yaw),
        other => Err(ReflectError::TypeMismatch {
            field: "yaw".to_string(),
            expected: ValueKind::F32,
            actual: other.kind(),
        }),
    }
}

#[test]
fn type_info_lookup_and_declaration_order() {
    let info = transform_type();
    assert_eq!(
        info.field_names(),
        [
            "translation",
            "rotation",
            "yaw",
            "layer",
            "label",
            "visible"
        ]
    );
    assert_eq!(info.field("yaw").unwrap().kind, ValueKind::F32);
    assert_eq!(info.field("rotation").unwrap().kind, ValueKind::Quat);
    assert!(info.field("scale").is_none());
}

#[test]
fn get_set_roundtrips_exact_values_for_every_kind() {
    let registry = registry_with_transform();
    let mut t = sample();

    // Vec3
    assert_eq!(
        registry.get_field("TransformLike", &t, "translation"),
        Ok(RefValue::Vec3([1.0, 2.0, 3.0]))
    );
    registry
        .set_field(
            "TransformLike",
            &mut t,
            "translation",
            &RefValue::Vec3([-4.5, 0.25, 9.75]),
        )
        .unwrap();
    assert_eq!(t.translation.map(bits), [-4.5_f32, 0.25, 9.75].map(bits));

    // Quat
    assert_eq!(
        registry.get_field("TransformLike", &t, "rotation"),
        Ok(RefValue::Quat([0.0, 0.0, 0.0, 1.0]))
    );
    registry
        .set_field(
            "TransformLike",
            &mut t,
            "rotation",
            &RefValue::Quat([0.5, -0.5, 0.5, -0.5]),
        )
        .unwrap();
    assert_eq!(t.rotation.map(bits), [0.5_f32, -0.5, 0.5, -0.5].map(bits));

    // F32
    assert_eq!(
        registry.get_field("TransformLike", &t, "yaw"),
        Ok(RefValue::F32(0.5))
    );
    registry
        .set_field("TransformLike", &mut t, "yaw", &RefValue::F32(-1.25))
        .unwrap();
    assert_eq!(bits(t.yaw), bits(-1.25));

    // I32
    assert_eq!(
        registry.get_field("TransformLike", &t, "layer"),
        Ok(RefValue::I32(7))
    );
    registry
        .set_field("TransformLike", &mut t, "layer", &RefValue::I32(-3))
        .unwrap();
    assert_eq!(t.layer, -3);

    // String
    assert_eq!(
        registry.get_field("TransformLike", &t, "label"),
        Ok(RefValue::String("hero".to_string()))
    );
    registry
        .set_field(
            "TransformLike",
            &mut t,
            "label",
            &RefValue::String("enemy-base".to_string()),
        )
        .unwrap();
    assert_eq!(t.label, "enemy-base");

    // Bool
    assert_eq!(
        registry.get_field("TransformLike", &t, "visible"),
        Ok(RefValue::Bool(true))
    );
    registry
        .set_field("TransformLike", &mut t, "visible", &RefValue::Bool(false))
        .unwrap();
    assert!(!t.visible);

    // Final exact state.
    assert_eq!(
        t,
        TransformLike {
            translation: [-4.5, 0.25, 9.75],
            rotation: [0.5, -0.5, 0.5, -0.5],
            yaw: -1.25,
            layer: -3,
            label: "enemy-base".to_string(),
            visible: false,
        }
    );
}

#[test]
fn quat_field_roundtrip() {
    let registry = registry_with_transform();
    let mut t = sample();
    registry
        .set_field(
            "TransformLike",
            &mut t,
            "rotation",
            &RefValue::Quat([0.0, 1.0, 0.0, 0.0]),
        )
        .unwrap();
    assert_eq!(
        registry.get_field("TransformLike", &t, "rotation"),
        Ok(RefValue::Quat([0.0, 1.0, 0.0, 0.0]))
    );
}

#[test]
fn set_with_wrong_refvalue_kind_is_type_mismatch_with_pinned_fields() {
    let registry = registry_with_transform();
    let mut t = sample();
    let err = registry
        .set_field("TransformLike", &mut t, "translation", &RefValue::F32(1.0))
        .unwrap_err();
    assert!(
        matches!(
            &err,
            ReflectError::TypeMismatch { field, expected, actual }
            if field == "translation" && *expected == ValueKind::Vec3 && *actual == ValueKind::F32
        ),
        "unexpected error: {err:?}"
    );
    // The failed set must not have modified the value.
    assert_eq!(t, sample());
}

#[test]
fn get_and_set_on_wrong_concrete_type_is_wrong_type() {
    let registry = registry_with_transform();
    let other = OtherStruct { x: 3.0 };

    let err = registry
        .get_field("TransformLike", &other, "yaw")
        .unwrap_err();
    match &err {
        ReflectError::WrongType { expected, actual } => {
            assert!(
                expected.contains("TransformLike"),
                "expected should name the registered type, got {expected:?}"
            );
            assert!(!actual.is_empty(), "actual TypeId debug must be present");
        }
        other_err => panic!("expected WrongType, got {other_err:?}"),
    }

    let mut other_mut = OtherStruct { x: 3.0 };
    let err = registry
        .set_field("TransformLike", &mut other_mut, "yaw", &RefValue::F32(1.0))
        .unwrap_err();
    assert!(
        matches!(
            &err,
            ReflectError::WrongType { expected, .. } if expected.contains("TransformLike")
        ),
        "unexpected error: {err:?}"
    );
    assert_eq!(bits(other_mut.x), bits(3.0));
}

#[test]
fn unknown_type_and_field_errors_are_pinned() {
    let registry = registry_with_transform();
    let mut t = sample();

    assert!(matches!(
        registry.get_field("Nope", &t, "yaw"),
        Err(ReflectError::UnknownType(name)) if name == "Nope"
    ));
    assert!(matches!(
        registry.set_field("Nope", &mut t, "yaw", &RefValue::F32(1.0)),
        Err(ReflectError::UnknownType(name)) if name == "Nope"
    ));
    assert!(matches!(
        registry.get_field("TransformLike", &t, "scale"),
        Err(ReflectError::UnknownField { type_name, field }) if type_name == "TransformLike" && field == "scale"
    ));
    assert!(matches!(
        registry.set_field("TransformLike", &mut t, "scale", &RefValue::F32(1.0)),
        Err(ReflectError::UnknownField { type_name, field }) if type_name == "TransformLike" && field == "scale"
    ));
    assert_eq!(t, sample());
}

#[test]
fn erased_access_via_dyn_any_helper() {
    let registry = registry_with_transform();
    let t = sample();
    let erased: &dyn Any = &t;
    assert_eq!(read_yaw(&registry, erased).unwrap().to_bits(), bits(0.5));

    let erased_other: &dyn Any = &OtherStruct { x: 9.0 };
    assert!(matches!(
        read_yaw(&registry, erased_other),
        Err(ReflectError::WrongType { .. })
    ));
}

#[test]
fn registering_two_types_with_same_name_fails_and_keeps_original() {
    let mut registry = registry_with_transform();
    let err = registry.register(transform_type()).unwrap_err();
    assert!(
        matches!(&err, ReflectError::DuplicateType(name) if name == "TransformLike"),
        "unexpected error: {err:?}"
    );
    assert_eq!(registry.len(), 1);
    // Original registration still fully usable.
    let t = sample();
    assert_eq!(
        registry.get_field("TransformLike", &t, "yaw"),
        Ok(RefValue::F32(0.5))
    );
}

#[test]
fn duplicate_field_within_a_type_fails_and_registers_nothing() {
    let mut registry = TypeRegistry::new();
    let dup = TypeInfo::new("Bad")
        .with_field(field(
            "yaw",
            ValueKind::F32,
            |t: &TransformLike| RefValue::F32(t.yaw),
            |_t: &mut TransformLike, _v: &RefValue| Ok(()),
        ))
        .with_field(field(
            "yaw",
            ValueKind::F32,
            |t: &TransformLike| RefValue::F32(t.yaw),
            |_t: &mut TransformLike, _v: &RefValue| Ok(()),
        ));
    let err = registry.register(dup).unwrap_err();
    assert!(
        matches!(
            &err,
            ReflectError::DuplicateField { type_name, field } if type_name == "Bad" && field == "yaw"
        ),
        "unexpected error: {err:?}"
    );
    assert!(registry.is_empty());
    assert!(registry.get("Bad").is_none());
}

#[test]
fn empty_type_and_field_names_fail() {
    let mut registry = TypeRegistry::new();

    let err = registry.register(TypeInfo::new("")).unwrap_err();
    assert!(
        matches!(&err, ReflectError::InvalidName(name) if name.is_empty()),
        "unexpected error: {err:?}"
    );

    let empty_field = TypeInfo::new("Bad").with_field(field(
        "",
        ValueKind::F32,
        |t: &TransformLike| RefValue::F32(t.yaw),
        |_t: &mut TransformLike, _v: &RefValue| Ok(()),
    ));
    let err = registry.register(empty_field).unwrap_err();
    assert!(
        matches!(&err, ReflectError::InvalidName(name) if name.is_empty()),
        "unexpected error: {err:?}"
    );

    assert!(registry.is_empty());
}

#[test]
fn type_names_are_sorted_regardless_of_registration_order() {
    let mut registry = TypeRegistry::new();
    registry.register(TypeInfo::new("Zeta")).unwrap();
    registry.register(TypeInfo::new("Alpha")).unwrap();
    registry.register(TypeInfo::new("TransformLike")).unwrap();
    assert_eq!(registry.type_names(), ["Alpha", "TransformLike", "Zeta"]);
    assert_eq!(registry.len(), 3);
    assert!(!registry.is_empty());
    assert_eq!(registry.get("Alpha").unwrap().name, "Alpha");
    assert!(registry.get("Missing").is_none());
}

#[test]
fn cloned_arc_stays_valid_after_more_registrations() {
    let mut registry = registry_with_transform();
    let arc: Arc<TypeInfo> = registry.get_arc("TransformLike").unwrap();
    assert_eq!(Arc::strong_count(&arc), 2);

    registry.register(TypeInfo::new("Later")).unwrap();
    assert_eq!(registry.len(), 2);

    // The held Arc is unaffected and still reflects the original type.
    assert_eq!(Arc::strong_count(&arc), 2);
    assert_eq!(arc.name, "TransformLike");
    assert_eq!(
        arc.field_names(),
        [
            "translation",
            "rotation",
            "yaw",
            "layer",
            "label",
            "visible"
        ]
    );
    let t = sample();
    let yaw_field = arc.field("yaw").unwrap();
    assert_eq!((yaw_field.get)(&t), Ok(RefValue::F32(0.5)));
}
