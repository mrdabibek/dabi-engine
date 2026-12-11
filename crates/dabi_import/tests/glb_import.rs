//! Integration tests for the GLB importer.
//!
//! Every fixture here is a REAL GLB binary assembled byte-by-byte in this
//! file (12-byte header, JSON chunk padded with spaces, BIN chunk padded
//! with zeros), then parsed exclusively through `dabi_import::import_glb`.

use dabi_asset_types::CanonicalScene;
use dabi_import::{ImportError, import_glb};

const POSITIONS: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
const NORMALS: [[f32; 3]; 3] = [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]];

fn f32le(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| f32::to_le_bytes(*value))
        .collect()
}

fn u16le(values: &[u16]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| u16::to_le_bytes(*value))
        .collect()
}

fn u32le(values: &[u32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| u32::to_le_bytes(*value))
        .collect()
}

fn flatten(points: &[[f32; 3]]) -> Vec<f32> {
    points
        .iter()
        .flat_map(|point| point.iter().copied())
        .collect()
}

/// Assembles a GLB container: header + padded JSON chunk + optional padded
/// BIN chunk, with a correct total-length field.
fn assemble(json: &str, bin: Option<&[u8]>) -> Vec<u8> {
    let mut json_chunk = json.as_bytes().to_vec();
    while !json_chunk.len().is_multiple_of(4) {
        json_chunk.push(b' ');
    }
    let bin_chunk: Vec<u8> = match bin {
        Some(data) => {
            let mut padded = data.to_vec();
            while !padded.len().is_multiple_of(4) {
                padded.push(0);
            }
            padded
        }
        None => Vec::new(),
    };
    let total = if bin.is_some() {
        12 + 8 + json_chunk.len() + 8 + bin_chunk.len()
    } else {
        12 + 8 + json_chunk.len()
    };
    let total_u32 = u32::try_from(total).expect("test GLB fits in u32 length");
    let json_len = u32::try_from(json_chunk.len()).expect("test JSON chunk fits in u32");
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&0x4654_6C67_u32.to_le_bytes()); // 'glTF'
    out.extend_from_slice(&2_u32.to_le_bytes()); // version
    out.extend_from_slice(&total_u32.to_le_bytes());
    out.extend_from_slice(&json_len.to_le_bytes());
    out.extend_from_slice(&0x4E4F_534A_u32.to_le_bytes()); // 'JSON'
    out.extend_from_slice(&json_chunk);
    if bin.is_some() {
        let bin_len = u32::try_from(bin_chunk.len()).expect("test BIN chunk fits in u32");
        out.extend_from_slice(&bin_len.to_le_bytes());
        out.extend_from_slice(&0x004E_4942_u32.to_le_bytes()); // 'BIN\0'
        out.extend_from_slice(&bin_chunk);
    }
    out
}

fn set_u32(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

/// JSON for a single triangle mesh. When `interleaved` is set, positions and
/// normals share one bufferView with `byteStride` 24 (12-byte normal offset).
fn triangle_json(index_component_type: u32, index_byte_length: usize, interleaved: bool) -> String {
    let buffer_length = 72 + index_byte_length;
    let views = if interleaved {
        format!(
            "[{{\"buffer\":0,\"byteOffset\":0,\"byteLength\":72,\"byteStride\":24}},\
             {{\"buffer\":0,\"byteOffset\":72,\"byteLength\":{index_byte_length}}}]"
        )
    } else {
        format!(
            "[{{\"buffer\":0,\"byteOffset\":0,\"byteLength\":36}},\
             {{\"buffer\":0,\"byteOffset\":36,\"byteLength\":36}},\
             {{\"buffer\":0,\"byteOffset\":72,\"byteLength\":{index_byte_length}}}]"
        )
    };
    let (normal_accessor, index_view) = if interleaved {
        (
            "{\"bufferView\":0,\"byteOffset\":12,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"}",
            1,
        )
    } else {
        (
            "{\"bufferView\":1,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"}",
            2,
        )
    };
    let accessors = format!(
        "[{{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"}},\
         {normal_accessor},\
         {{\"bufferView\":{index_view},\"componentType\":{index_component_type},\"count\":3,\"type\":\"SCALAR\"}}]"
    );
    format!(
        "{{\"asset\":{{\"version\":\"2.0\"}},\
         \"buffers\":[{{\"byteLength\":{buffer_length}}}],\
         \"bufferViews\":{views},\
         \"accessors\":{accessors},\
         \"meshes\":[{{\"name\":\"Tri\",\"primitives\":[{{\"attributes\":{{\"POSITION\":0,\"NORMAL\":1}},\"indices\":2,\"mode\":4,\"material\":0}}]}}],\
         \"materials\":[{{\"name\":\"Mat\",\"pbrMetallicRoughness\":{{\"baseColorFactor\":[1.0,0.5,0.25,1.0]}}}}],\
         \"nodes\":[{{\"name\":\"Root\",\"mesh\":0,\"children\":[]}}]}}"
    )
}

fn triangle_bin_u16() -> Vec<u8> {
    let mut bin = f32le(&flatten(&POSITIONS));
    bin.extend_from_slice(&f32le(&flatten(&NORMALS)));
    bin.extend_from_slice(&u16le(&[0, 1, 2]));
    bin
}

fn triangle_bin_u32() -> Vec<u8> {
    let mut bin = f32le(&flatten(&POSITIONS));
    bin.extend_from_slice(&f32le(&flatten(&NORMALS)));
    bin.extend_from_slice(&u32le(&[0, 1, 2]));
    bin
}

fn interleaved_bin() -> Vec<u8> {
    let mut values = Vec::with_capacity(18);
    for (position, normal) in POSITIONS.iter().zip(NORMALS.iter()) {
        values.extend_from_slice(position);
        values.extend_from_slice(normal);
    }
    let mut bin = f32le(&values);
    bin.extend_from_slice(&u16le(&[0, 1, 2]));
    bin
}

fn basic_glb() -> Vec<u8> {
    assemble(&triangle_json(5123, 6, false), Some(&triangle_bin_u16()))
}

#[test]
fn single_triangle_u16_indices_imports() {
    let outcome = import_glb(&basic_glb()).expect("basic triangle GLB must import");
    let scene = &outcome.scene;
    assert_eq!(scene.name, "glb_import");
    assert_eq!(scene.mesh_count(), 1);
    assert_eq!(scene.node_count(), 1);
    assert_eq!(scene.materials.len(), 1);
    assert_eq!(scene.materials[0].name, "Mat");
    assert_eq!(scene.materials[0].base_color_factor, [1.0, 0.5, 0.25, 1.0]);

    let mesh = &scene.meshes[0];
    assert_eq!(mesh.name, "Tri");
    assert_eq!(mesh.positions, POSITIONS.to_vec());
    assert_eq!(mesh.normals, NORMALS.to_vec());
    assert_eq!(mesh.indices, vec![0, 1, 2]);
    assert_eq!(mesh.triangle_count(), 1);
    assert_eq!(mesh.bounds_min, [0.0, 0.0, 0.0]);
    assert_eq!(mesh.bounds_max, [1.0, 1.0, 0.0]);

    let node = &scene.nodes[0];
    assert_eq!(node.name, "Root");
    assert_eq!(node.mesh, Some(0));
    assert_eq!(node.translation, [0.0, 0.0, 0.0]);
    assert_eq!(node.rotation_xyzw, [0.0, 0.0, 0.0, 1.0]);
    assert_eq!(node.scale, [1.0, 1.0, 1.0]);

    assert_eq!(outcome.report.mesh_count, 1);
    assert_eq!(outcome.report.node_count, 1);
    assert_eq!(outcome.report.triangle_count, 1);
    assert_eq!(outcome.report.vertex_count, 3);
    assert!(
        outcome.report.diagnostics.is_empty(),
        "diagnostics: {:?}",
        outcome.report.diagnostics
    );
}

#[test]
fn u32_indices_variant_imports() {
    let glb = assemble(&triangle_json(5125, 12, false), Some(&triangle_bin_u32()));
    let outcome = import_glb(&glb).expect("u32-index triangle must import");
    assert_eq!(outcome.scene.meshes[0].indices, vec![0, 1, 2]);
    assert_eq!(outcome.scene.meshes[0].positions, POSITIONS.to_vec());
    assert_eq!(outcome.report.triangle_count, 1);
}

#[test]
fn interleaved_stride_variant_imports() {
    let glb = assemble(&triangle_json(5123, 6, true), Some(&interleaved_bin()));
    let outcome = import_glb(&glb).expect("interleaved triangle must import");
    let mesh = &outcome.scene.meshes[0];
    assert_eq!(mesh.positions, POSITIONS.to_vec(), "strided positions");
    assert_eq!(mesh.normals, NORMALS.to_vec(), "strided normals");
    assert_eq!(mesh.indices, vec![0, 1, 2]);
    assert_eq!(mesh.bounds_max, [1.0, 1.0, 0.0]);
}

#[test]
fn bad_magic_is_rejected() {
    let mut glb = basic_glb();
    glb[0] = b'X';
    assert!(
        matches!(import_glb(&glb), Err(ImportError::BadMagic)),
        "bad magic must produce BadMagic"
    );
}

#[test]
fn unsupported_version_is_rejected() {
    let mut glb = basic_glb();
    set_u32(&mut glb, 4, 1);
    assert!(matches!(
        import_glb(&glb),
        Err(ImportError::UnsupportedVersion(1))
    ));
}

#[test]
fn truncated_length_mismatch_is_rejected() {
    // Header declares more bytes than the input holds.
    let mut glb = basic_glb();
    let declared = u32::from_le_bytes(glb[8..12].try_into().expect("header length field"));
    set_u32(&mut glb, 8, declared + 8);
    assert!(matches!(
        import_glb(&glb),
        Err(ImportError::Truncated { .. })
    ));

    // Physically truncated input: header length no longer matches either.
    let mut short = basic_glb();
    short.truncate(short.len() - 4);
    assert!(matches!(
        import_glb(&short),
        Err(ImportError::Truncated { .. })
    ));

    // Shorter than a header.
    assert!(matches!(
        import_glb(&[0x67, 0x6C]),
        Err(ImportError::Truncated { .. })
    ));
}

#[test]
fn required_extension_is_rejected() {
    let json = triangle_json(5123, 6, false).replacen(
        "\"asset\"",
        "\"extensionsRequired\":[\"KHR_draco_mesh_compression\"],\"asset\"",
        1,
    );
    let glb = assemble(&json, Some(&triangle_bin_u16()));
    assert!(matches!(
        import_glb(&glb),
        Err(ImportError::UnsupportedRequiredExtension(ref name))
            if name == "KHR_draco_mesh_compression"
    ));
}

#[test]
fn accessor_out_of_bounds_is_rejected() {
    // Shrink the POSITION bufferView so 3 vec3 positions no longer fit.
    let json = triangle_json(5123, 6, false).replace(
        "\"byteOffset\":0,\"byteLength\":36",
        "\"byteOffset\":0,\"byteLength\":12",
    );
    let glb = assemble(&json, Some(&triangle_bin_u16()));
    assert!(matches!(
        import_glb(&glb),
        Err(ImportError::AccessorOutOfBounds { accessor: 0, .. })
    ));
}

#[test]
fn non_finite_position_is_rejected() {
    let mut bin = triangle_bin_u16();
    bin[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
    let glb = assemble(&triangle_json(5123, 6, false), Some(&bin));
    assert!(matches!(
        import_glb(&glb),
        Err(ImportError::InvalidAccessor("non-finite position"))
    ));
}

#[test]
fn missing_bin_chunk_is_rejected() {
    // JSON references buffer 0 accessors, but there is no BIN chunk.
    let glb = assemble(&triangle_json(5123, 6, false), None);
    assert!(matches!(
        import_glb(&glb),
        Err(ImportError::MissingChunk("BIN"))
    ));
}

#[test]
fn node_child_out_of_bounds_is_rejected() {
    let json = triangle_json(5123, 6, false).replace("\"children\":[]", "\"children\":[5]");
    let glb = assemble(&json, Some(&triangle_bin_u16()));
    match import_glb(&glb) {
        Err(ImportError::InvalidJson(message)) => {
            assert!(message.contains("child index 5 out of bounds"), "{message}");
        }
        other => panic!("expected InvalidJson child error, got {other:?}"),
    }
}

#[test]
fn unsupported_mode_skips_primitive_and_omits_mesh() {
    // Documented decision: non-triangle primitives are skipped with a
    // diagnostic; a mesh left with no usable primitives is omitted, and a
    // referencing node gets mesh=None plus a diagnostic.
    let json = triangle_json(5123, 6, false).replace("\"mode\":4", "\"mode\":1");
    let glb = assemble(&json, Some(&triangle_bin_u16()));
    let outcome = import_glb(&glb).expect("unsupported-mode GLB still imports (mesh omitted)");
    assert_eq!(outcome.scene.mesh_count(), 0);
    assert_eq!(outcome.scene.node_count(), 1);
    assert_eq!(outcome.scene.nodes[0].mesh, None);
    assert!(
        outcome
            .report
            .diagnostics
            .iter()
            .any(|d| d.contains("unsupported mode 1"))
    );
    assert!(
        outcome
            .report
            .diagnostics
            .iter()
            .any(|d| d.contains("omitted: no usable primitives"))
    );
    assert!(
        outcome
            .report
            .diagnostics
            .iter()
            .any(|d| d.contains("references omitted mesh 0"))
    );
}

#[test]
fn missing_normals_use_zero_normals_with_diagnostic() {
    let json = triangle_json(5123, 6, false).replace(",\"NORMAL\":1", "");
    let glb = assemble(&json, Some(&triangle_bin_u16()));
    let outcome = import_glb(&glb).expect("missing-normals GLB must import");
    let mesh = &outcome.scene.meshes[0];
    assert_eq!(mesh.normals, vec![[0.0, 0.0, 0.0]; 3]);
    assert!(
        outcome
            .report
            .diagnostics
            .iter()
            .any(|d| d.contains("missing normals"))
    );
}

#[test]
fn unsupported_component_type_is_rejected() {
    let json = triangle_json(5123, 6, false).replacen(
        "\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"",
        "\"componentType\":5121,\"count\":3,\"type\":\"VEC3\"",
        1,
    );
    let glb = assemble(&json, Some(&triangle_bin_u16()));
    assert!(matches!(
        import_glb(&glb),
        Err(ImportError::UnsupportedComponentType(5121))
    ));
}

#[test]
fn malformed_base_color_falls_back_with_diagnostic() {
    let json = triangle_json(5123, 6, false).replace(
        "\"baseColorFactor\":[1.0,0.5,0.25,1.0]",
        "\"baseColorFactor\":[1.0,2.0]",
    );
    let glb = assemble(&json, Some(&triangle_bin_u16()));
    let outcome = import_glb(&glb).expect("malformed baseColorFactor must not fail the import");
    assert_eq!(
        outcome.scene.materials[0].base_color_factor,
        [1.0, 1.0, 1.0, 1.0]
    );
    assert!(
        outcome
            .report
            .diagnostics
            .iter()
            .any(|d| d.contains("baseColorFactor is malformed"))
    );
}

#[test]
fn invalid_json_is_rejected() {
    let glb = assemble("this is not json", None);
    assert!(matches!(import_glb(&glb), Err(ImportError::InvalidJson(_))));
}

#[test]
fn missing_indices_is_rejected() {
    // Documented Phase 1 limitation: non-indexed primitives are unsupported.
    let json = triangle_json(5123, 6, false).replace(",\"indices\":2", "");
    let glb = assemble(&json, Some(&triangle_bin_u16()));
    assert!(matches!(
        import_glb(&glb),
        Err(ImportError::InvalidAccessor(
            "missing indices for triangle primitive"
        ))
    ));
}

#[test]
fn multiple_primitives_merge_with_rebased_indices() {
    let primitive =
        "{\"attributes\":{\"POSITION\":0,\"NORMAL\":1},\"indices\":2,\"mode\":4,\"material\":0}";
    let replacement = format!("\"mode\":4,\"material\":0}},{primitive}]");
    let json = triangle_json(5123, 6, false).replace("\"mode\":4,\"material\":0}]", &replacement);
    let glb = assemble(&json, Some(&triangle_bin_u16()));
    let outcome = import_glb(&glb).expect("two-primitive mesh must import");
    let mesh = &outcome.scene.meshes[0];
    assert_eq!(mesh.vertex_count(), 6);
    assert_eq!(
        mesh.indices,
        vec![0, 1, 2, 3, 4, 5],
        "second primitive rebased"
    );
    assert_eq!(outcome.report.triangle_count, 2);
    assert!(
        outcome
            .report
            .diagnostics
            .iter()
            .any(|d| d.contains("merged into a single canonical mesh"))
    );
}

#[test]
fn node_transform_fields_import() {
    let json = triangle_json(5123, 6, false).replace(
        "\"name\":\"Root\",\"mesh\":0",
        "\"name\":\"Root\",\"translation\":[1.0,2.0,3.0],\"rotation\":[0.0,0.0,1.0,0.0],\"scale\":[2.0,3.0,4.0],\"mesh\":0",
    );
    let glb = assemble(&json, Some(&triangle_bin_u16()));
    let outcome = import_glb(&glb).expect("node TRS GLB must import");
    let node = &outcome.scene.nodes[0];
    assert_eq!(node.translation, [1.0, 2.0, 3.0]);
    assert_eq!(node.rotation_xyzw, [0.0, 0.0, 1.0, 0.0]);
    assert_eq!(node.scale, [2.0, 3.0, 4.0]);
}

#[test]
fn canonical_scene_serde_roundtrip() {
    let outcome = import_glb(&basic_glb()).expect("basic triangle GLB must import");
    let text = serde_json::to_string(&outcome.scene).expect("scene must serialize");
    let parsed: CanonicalScene =
        serde_json::from_str(&text).expect("serialized scene must deserialize");
    assert_eq!(parsed, outcome.scene);
}
