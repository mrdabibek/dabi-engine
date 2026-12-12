//! Headless tests for the registry-driven Inspector rows
//! (`dabi_reflect`): the editor registers its editable property
//! types at init, the selected-node/material sections iterate
//! `inspector_rows_for_type`, and registering a custom type at
//! runtime adds rows. No GPU/window is involved: the field-row
//! logic is factored into `inspector_rows_for_type` +
//! `inspector_widget_for_kind`.

use std::sync::atomic::{AtomicU64, Ordering};

use dabi_asset_types::{MaterialData, NodeData};
use dabi_editor::{
    EditorState, INSPECTOR_MATERIAL_TYPE, INSPECTOR_NODE_TYPE, InspectorWidgetKind,
    editor_reflect_registry, inspector_rows_for_type, inspector_widget_for_kind,
    register_editor_reflect_types,
};
use dabi_reflect::{RefValue, ReflectError, TypeInfo, TypeRegistry, ValueKind, field};

/// Test-only custom type registered at runtime (task requirement):
/// registering it must add Inspector rows for its fields.
struct CustomProbe {
    health: f32,
    title: String,
    active: bool,
    level: i32,
}

fn mismatch(field: &str, expected: ValueKind, actual: ValueKind) -> ReflectError {
    ReflectError::TypeMismatch {
        field: field.to_string(),
        expected,
        actual,
    }
}

fn register_custom_probe(registry: &mut TypeRegistry) -> Result<(), ReflectError> {
    registry.register(
        TypeInfo::new("CustomProbe")
            .with_field(field(
                "health",
                ValueKind::F32,
                |probe: &CustomProbe| RefValue::F32(probe.health),
                |probe: &mut CustomProbe, value: &RefValue| match value {
                    RefValue::F32(health) => {
                        probe.health = *health;
                        Ok(())
                    }
                    other => Err(mismatch("health", ValueKind::F32, other.kind())),
                },
            ))
            .with_field(field(
                "title",
                ValueKind::String,
                |probe: &CustomProbe| RefValue::String(probe.title.clone()),
                |probe: &mut CustomProbe, value: &RefValue| match value {
                    RefValue::String(title) => {
                        probe.title.clone_from(title);
                        Ok(())
                    }
                    other => Err(mismatch("title", ValueKind::String, other.kind())),
                },
            ))
            .with_field(field(
                "active",
                ValueKind::Bool,
                |probe: &CustomProbe| RefValue::Bool(probe.active),
                |probe: &mut CustomProbe, value: &RefValue| match value {
                    RefValue::Bool(active) => {
                        probe.active = *active;
                        Ok(())
                    }
                    other => Err(mismatch("active", ValueKind::Bool, other.kind())),
                },
            ))
            .with_field(field(
                "level",
                ValueKind::I32,
                |probe: &CustomProbe| RefValue::I32(probe.level),
                |probe: &mut CustomProbe, value: &RefValue| match value {
                    RefValue::I32(level) => {
                        probe.level = *level;
                        Ok(())
                    }
                    other => Err(mismatch("level", ValueKind::I32, other.kind())),
                },
            )),
    )
}

/// Fresh state backed by a unique, nonexistent temp settings
/// path (pid + counter; no directory is created — loading a
/// missing settings file yields empty recents). Tests must never
/// read the developer's real config via the production
/// constructors (both route through the env-derived default
/// settings path).
fn test_editor_state() -> EditorState {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    EditorState::new_with_settings_path(
        std::env::temp_dir()
            .join(format!(
                "dabi-editor-reflect-tests-{}-{n}",
                std::process::id()
            ))
            .join("settings.json"),
    )
}

#[test]
fn editor_state_registers_node_and_material_types_at_init() {
    let state = test_editor_state();
    // `type_names()` is BTreeMap-sorted (registration order is
    // NodeData then MaterialData; sorted order is the reverse).
    assert_eq!(
        state.reflect_registry.type_names(),
        vec![INSPECTOR_MATERIAL_TYPE, INSPECTOR_NODE_TYPE]
    );
    // A standalone registry built by the same init helper matches.
    let registry = editor_reflect_registry();
    assert_eq!(
        registry.type_names(),
        vec![INSPECTOR_MATERIAL_TYPE, INSPECTOR_NODE_TYPE]
    );
    assert_eq!(registry.len(), 2);
}

#[test]
fn node_rows_cover_transform_fields_with_kinds_and_widgets() {
    let registry = editor_reflect_registry();
    let rows = inspector_rows_for_type(&registry, INSPECTOR_NODE_TYPE);
    let descriptions: Vec<(&str, ValueKind, InspectorWidgetKind)> = rows
        .iter()
        .map(|row| (row.label.as_str(), row.kind, row.widget))
        .collect();
    assert_eq!(
        descriptions,
        vec![
            ("name", ValueKind::String, InspectorWidgetKind::TextEdit),
            (
                "translation",
                ValueKind::Vec3,
                InspectorWidgetKind::Vec3DragValues
            ),
            (
                "rotation_xyzw",
                ValueKind::Quat,
                InspectorWidgetKind::QuatDragValues
            ),
            (
                "scale",
                ValueKind::Vec3,
                InspectorWidgetKind::Vec3DragValues
            ),
        ]
    );
    assert!(
        rows.iter().all(|row| row.type_name == INSPECTOR_NODE_TYPE),
        "every row names its registered type: {rows:?}"
    );
}

#[test]
fn material_rows_cover_name_and_base_color_fields() {
    let registry = editor_reflect_registry();
    let rows = inspector_rows_for_type(&registry, INSPECTOR_MATERIAL_TYPE);
    let descriptions: Vec<(&str, ValueKind, InspectorWidgetKind)> = rows
        .iter()
        .map(|row| (row.label.as_str(), row.kind, row.widget))
        .collect();
    assert_eq!(
        descriptions,
        vec![
            ("name", ValueKind::String, InspectorWidgetKind::TextEdit),
            (
                "base_color_factor",
                ValueKind::Vec4,
                InspectorWidgetKind::Vec4DragValues
            ),
        ]
    );
}

#[test]
fn widget_mapping_covers_every_value_kind() {
    assert_eq!(
        inspector_widget_for_kind(ValueKind::F32),
        InspectorWidgetKind::DragValue
    );
    assert_eq!(
        inspector_widget_for_kind(ValueKind::I32),
        InspectorWidgetKind::IntDragValue
    );
    assert_eq!(
        inspector_widget_for_kind(ValueKind::Bool),
        InspectorWidgetKind::Checkbox
    );
    assert_eq!(
        inspector_widget_for_kind(ValueKind::String),
        InspectorWidgetKind::TextEdit
    );
    assert_eq!(
        inspector_widget_for_kind(ValueKind::Vec3),
        InspectorWidgetKind::Vec3DragValues
    );
    assert_eq!(
        inspector_widget_for_kind(ValueKind::Vec4),
        InspectorWidgetKind::Vec4DragValues
    );
    assert_eq!(
        inspector_widget_for_kind(ValueKind::Quat),
        InspectorWidgetKind::QuatDragValues
    );
}

#[test]
fn runtime_custom_registration_adds_inspector_rows() {
    // Fresh registry: no CustomProbe rows yet.
    let mut registry = TypeRegistry::new();
    assert_eq!(inspector_rows_for_type(&registry, "CustomProbe").len(), 0);
    assert_eq!(inspector_rows_for_type(&registry, "NoSuchType").len(), 0);

    register_custom_probe(&mut registry).expect("custom probe registration must succeed");

    let rows = inspector_rows_for_type(&registry, "CustomProbe");
    let descriptions: Vec<(&str, ValueKind, InspectorWidgetKind)> = rows
        .iter()
        .map(|row| (row.label.as_str(), row.kind, row.widget))
        .collect();
    assert_eq!(
        descriptions,
        vec![
            ("health", ValueKind::F32, InspectorWidgetKind::DragValue),
            ("title", ValueKind::String, InspectorWidgetKind::TextEdit),
            ("active", ValueKind::Bool, InspectorWidgetKind::Checkbox),
            ("level", ValueKind::I32, InspectorWidgetKind::IntDragValue),
        ]
    );

    // Same mutation through a live EditorState's registry: the
    // custom rows appear and the built-in NodeData rows are
    // unchanged.
    let mut state = test_editor_state();
    let node_rows_before = inspector_rows_for_type(&state.reflect_registry, INSPECTOR_NODE_TYPE);
    register_custom_probe(&mut state.reflect_registry)
        .expect("custom probe registration into editor state must succeed");
    assert_eq!(
        inspector_rows_for_type(&state.reflect_registry, "CustomProbe").len(),
        4
    );
    assert_eq!(
        inspector_rows_for_type(&state.reflect_registry, INSPECTOR_NODE_TYPE),
        node_rows_before
    );
}

#[test]
fn registered_editor_fields_get_and_set_the_underlying_scene_data() {
    let registry = editor_reflect_registry();

    let mut node = NodeData {
        name: "hero".to_string(),
        translation: [1.0, 2.0, 3.0],
        rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
        scale: [1.0, 1.0, 1.0],
        ..NodeData::default()
    };
    let erased: &mut dyn std::any::Any = &mut node;
    assert_eq!(
        registry
            .get_field(INSPECTOR_NODE_TYPE, erased, "name")
            .expect("name get"),
        RefValue::String("hero".to_string())
    );
    assert_eq!(
        registry
            .get_field(INSPECTOR_NODE_TYPE, erased, "translation")
            .expect("translation get"),
        RefValue::Vec3([1.0, 2.0, 3.0])
    );
    registry
        .set_field(
            INSPECTOR_NODE_TYPE,
            erased,
            "translation",
            &RefValue::Vec3([4.0, 5.0, 6.0]),
        )
        .expect("translation set");
    registry
        .set_field(
            INSPECTOR_NODE_TYPE,
            erased,
            "rotation_xyzw",
            &RefValue::Quat([0.5, -0.5, 0.5, -0.5]),
        )
        .expect("rotation set");
    registry
        .set_field(
            INSPECTOR_NODE_TYPE,
            erased,
            "scale",
            &RefValue::Vec3([2.0, 3.0, 4.0]),
        )
        .expect("scale set");
    registry
        .set_field(
            INSPECTOR_NODE_TYPE,
            erased,
            "name",
            &RefValue::String("renamed".to_string()),
        )
        .expect("name set");
    assert_eq!(node.translation, [4.0, 5.0, 6.0]);
    assert_eq!(node.rotation_xyzw, [0.5, -0.5, 0.5, -0.5]);
    assert_eq!(node.scale, [2.0, 3.0, 4.0]);
    assert_eq!(node.name, "renamed");

    let mut material = MaterialData {
        name: "mat".to_string(),
        base_color_factor: [1.0, 1.0, 1.0, 1.0],
        ..MaterialData::default()
    };
    let erased_material: &mut dyn std::any::Any = &mut material;
    assert_eq!(
        registry
            .get_field(
                INSPECTOR_MATERIAL_TYPE,
                erased_material,
                "base_color_factor"
            )
            .expect("base_color_factor get"),
        RefValue::Vec4([1.0, 1.0, 1.0, 1.0])
    );
    registry
        .set_field(
            INSPECTOR_MATERIAL_TYPE,
            erased_material,
            "base_color_factor",
            &RefValue::Vec4([0.25, 0.5, 0.75, 1.0]),
        )
        .expect("base_color_factor set");
    assert_eq!(material.base_color_factor, [0.25, 0.5, 0.75, 1.0]);
}

#[test]
fn duplicate_editor_registration_is_rejected_and_rows_unchanged() {
    let mut registry = editor_reflect_registry();
    let rows_before = inspector_rows_for_type(&registry, INSPECTOR_NODE_TYPE);
    let error = register_editor_reflect_types(&mut registry)
        .expect_err("re-registering the same types must fail");
    assert_eq!(
        error,
        ReflectError::DuplicateType(INSPECTOR_NODE_TYPE.to_string())
    );
    assert_eq!(
        inspector_rows_for_type(&registry, INSPECTOR_NODE_TYPE),
        rows_before
    );
    assert_eq!(registry.len(), 2);
}
