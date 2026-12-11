//! Integration tests for the GLB importer.
//!
//! Every fixture here is a REAL GLB binary assembled byte-by-byte in this
//! file (12-byte header, JSON chunk padded with spaces, BIN chunk padded
//! with zeros), then parsed exclusively through `dabi_import::import_glb`.

use dabi_asset_types::{
    AnimChannel, AnimOutputs, AnimPath, CanonicalScene, ColorSpace, Interpolation, TextureSource,
};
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
    // This fixture's material omits metallicFactor/roughnessFactor:
    // glTF imports take the glTF spec defaults (1.0, 1.0), NOT
    // MaterialData's canonical serde defaults (0.0, 1.0) — the latter
    // exist only for hand-authored legacy JSON (see MaterialData docs
    // in dabi_asset_types).
    assert_eq!(scene.materials[0].metallic_factor, 1.0);
    assert_eq!(scene.materials[0].roughness_factor, 1.0);

    let mesh = &scene.meshes[0];
    assert_eq!(mesh.name, "Tri");
    assert_eq!(mesh.positions, POSITIONS.to_vec());
    assert_eq!(mesh.normals, NORMALS.to_vec());
    assert_eq!(mesh.indices, vec![0, 1, 2]);
    assert_eq!(mesh.triangle_count(), 1);
    assert_eq!(mesh.bounds_min, [0.0, 0.0, 0.0]);
    assert_eq!(mesh.bounds_max, [1.0, 1.0, 0.0]);
    // No TEXCOORD_0 in this fixture: uvs stays empty, and the
    // primitive's material 0 is bound (ADR-0005).
    assert_eq!(mesh.uvs.len(), 0);
    assert!(!mesh.has_uvs());
    assert_eq!(mesh.material, Some(0));
    assert_eq!(scene.textures.len(), 0);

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
    // 5120 (i8) is outside every supported set. (5121/u8 now resolves at
    // the accessor-layout level for normalized TEXCOORD_0 only; using it
    // for POSITION is covered by the UV suite below instead.)
    let json = triangle_json(5123, 6, false).replacen(
        "\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"",
        "\"componentType\":5120,\"count\":3,\"type\":\"VEC3\"",
        1,
    );
    let glb = assemble(&json, Some(&triangle_bin_u16()));
    assert!(matches!(
        import_glb(&glb),
        Err(ImportError::UnsupportedComponentType(5120))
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
fn metallic_and_roughness_factors_import_verbatim_when_present() {
    let json = triangle_json(5123, 6, false).replace(
        "\"baseColorFactor\":[1.0,0.5,0.25,1.0]",
        "\"baseColorFactor\":[1.0,0.5,0.25,1.0],\"metallicFactor\":0.25,\"roughnessFactor\":0.6",
    );
    let glb = assemble(&json, Some(&triangle_bin_u16()));
    let outcome = import_glb(&glb).expect("valid PBR factors must import");
    assert_eq!(outcome.scene.materials[0].metallic_factor, 0.25);
    assert_eq!(outcome.scene.materials[0].roughness_factor, 0.6);
    assert!(
        !outcome
            .report
            .diagnostics
            .iter()
            .any(|d| d.contains("metallicFactor") || d.contains("roughnessFactor")),
        "valid factors must not diagnose: {:?}",
        outcome.report.diagnostics
    );
}

#[test]
fn malformed_metallic_roughness_fall_back_to_gltf_defaults() {
    // Non-number metallic + out-of-range roughness: both take the
    // glTF default 1.0 with per-field diagnostics (mirroring the
    // baseColorFactor malformed policy).
    let json = triangle_json(5123, 6, false).replace(
        "\"baseColorFactor\":[1.0,0.5,0.25,1.0]",
        "\"baseColorFactor\":[1.0,0.5,0.25,1.0],\"metallicFactor\":\"shiny\",\"roughnessFactor\":2.0",
    );
    let glb = assemble(&json, Some(&triangle_bin_u16()));
    let outcome = import_glb(&glb).expect("malformed PBR factors must not fail the import");
    assert_eq!(outcome.scene.materials[0].metallic_factor, 1.0);
    assert_eq!(outcome.scene.materials[0].roughness_factor, 1.0);
    assert!(
        outcome
            .report
            .diagnostics
            .iter()
            .any(|d| d.contains("metallicFactor is malformed")),
        "diagnostics: {:?}",
        outcome.report.diagnostics
    );
    assert!(
        outcome
            .report
            .diagnostics
            .iter()
            .any(|d| d.contains("roughnessFactor is malformed")),
        "diagnostics: {:?}",
        outcome.report.diagnostics
    );

    // Mixed: valid metallic is kept verbatim while a negative
    // roughness falls back on its own. (Non-finite JSON numbers
    // cannot be spelled in JSON text, so non-finite coverage is the
    // same code path via the `is_finite` filter — serde_json parses
    // no NaN/Infinity literals.)
    let json = triangle_json(5123, 6, false).replace(
        "\"baseColorFactor\":[1.0,0.5,0.25,1.0]",
        "\"baseColorFactor\":[1.0,0.5,0.25,1.0],\"metallicFactor\":0.5,\"roughnessFactor\":-0.25",
    );
    let glb = assemble(&json, Some(&triangle_bin_u16()));
    let outcome = import_glb(&glb).expect("mixed PBR factors must import");
    assert_eq!(outcome.scene.materials[0].metallic_factor, 0.5);
    assert_eq!(outcome.scene.materials[0].roughness_factor, 1.0);
    assert!(
        outcome
            .report
            .diagnostics
            .iter()
            .any(|d| d.contains("roughnessFactor is malformed")),
        "diagnostics: {:?}",
        outcome.report.diagnostics
    );
}

#[test]
fn invalid_json_is_rejected() {
    let glb = assemble("this is not json", None);
    assert!(matches!(import_glb(&glb), Err(ImportError::InvalidJson(_))));
}

#[test]
fn missing_indices_get_sequential_indices() {
    // Non-indexed primitives (e.g. Khronos Fox) synthesize 0..count indices.
    let json = triangle_json(5123, 6, false).replace(",\"indices\":2", "");
    let glb = assemble(&json, Some(&triangle_bin_u16()));
    let outcome = import_glb(&glb).expect("non-indexed triangle must import");
    assert_eq!(outcome.scene.meshes[0].indices, vec![0, 1, 2]);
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
    // Neither primitive has TEXCOORD_0 and both name material 0.
    assert_eq!(mesh.uvs.len(), 0);
    assert!(!mesh.has_uvs());
    assert_eq!(mesh.material, Some(0));
    assert!(
        outcome
            .report
            .diagnostics
            .iter()
            .any(|d| d.contains("merged into a single canonical mesh"))
    );
    assert!(
        !outcome
            .report
            .diagnostics
            .iter()
            .any(|d| d.contains("differing materials")),
        "diagnostics: {:?}",
        outcome.report.diagnostics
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

// ---------------------------------------------------------------------------
// Phase 2 UV/texture slice (ADR-0005) fixtures.
//
// Flexible segmented builder: BIN segments are laid out back-to-back, one
// bufferView per segment (indices 0.. in segment order), and accessors /
// meshes / materials / extra top-level arrays are supplied as raw JSON.
// ---------------------------------------------------------------------------

fn view_json(offset: usize, length: usize) -> String {
    format!(r#"{{"buffer":0,"byteOffset":{offset},"byteLength":{length}}}"#)
}

fn view_json_stride(offset: usize, length: usize, stride: usize) -> String {
    format!(r#"{{"buffer":0,"byteOffset":{offset},"byteLength":{length},"byteStride":{stride}}}"#)
}

fn accessor_json(view: usize, component_type: u32, count: usize, ty: &str) -> String {
    format!(
        r#"{{"bufferView":{view},"componentType":{component_type},"count":{count},"type":"{ty}"}}"#
    )
}

/// Concatenates BIN segments, returning the bytes plus one bufferView
/// JSON string per segment (in order).
fn segment_views(segments: &[&[u8]]) -> (Vec<u8>, Vec<String>) {
    let mut bin = Vec::new();
    let mut views = Vec::new();
    for segment in segments {
        views.push(view_json(bin.len(), segment.len()));
        bin.extend_from_slice(segment);
    }
    (bin, views)
}

fn make_glb(
    buffer_views: &[String],
    accessors: &[String],
    meshes: &str,
    materials: &str,
    extra_top: &str,
    bin: &[u8],
) -> Vec<u8> {
    let json = format!(
        r#"{{"asset":{{"version":"2.0"}}{extra_top},"buffers":[{{"byteLength":{}}}] ,"bufferViews":[{}],"accessors":[{}],"meshes":{meshes},"materials":{materials},"nodes":[{{"name":"Root","mesh":0,"children":[]}}]}}"#,
        bin.len(),
        buffer_views.join(","),
        accessors.join(","),
    );
    assemble(&json, Some(bin))
}

fn primitive_json(attributes: &str, indices_accessor: usize, material: usize) -> String {
    format!(
        r#"{{"attributes":{attributes},"indices":{indices_accessor},"mode":4,"material":{material}}}"#
    )
}

/// One named material whose `pbrMetallicRoughness` gains `pbr_extra`
/// fields (e.g. a `,baseColorTexture` fragment).
fn one_material_json(name: &str, pbr_extra: &str) -> String {
    format!(
        r#"[{{"name":"{name}","pbrMetallicRoughness":{{"baseColorFactor":[1.0,0.5,0.25,1.0]{pbr_extra}}}}}]"#
    )
}

const UVS_F32: [[f32; 2]; 3] = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];

fn uv_f32_bytes() -> Vec<u8> {
    f32le(
        &UVS_F32
            .iter()
            .flat_map(|uv| uv.iter().copied())
            .collect::<Vec<_>>(),
    )
}

/// Triangle GLB with a `TEXCOORD_0` accessor (index 2, view 2) over
/// caller-supplied UV bytes/component/count; positions/normals are the
/// shared triangle, indices are accessor 3 (u16).
fn triangle_with_uv_glb(uv_bytes: &[u8], uv_component_type: u32, uv_count: usize) -> Vec<u8> {
    let pos = f32le(&flatten(&POSITIONS));
    let nor = f32le(&flatten(&NORMALS));
    let idx = u16le(&[0, 1, 2]);
    let (bin, views) = segment_views(&[&pos, &nor, uv_bytes, &idx]);
    let accessors = vec![
        accessor_json(0, 5126, 3, "VEC3"),
        accessor_json(1, 5126, 3, "VEC3"),
        accessor_json(2, uv_component_type, uv_count, "VEC2"),
        accessor_json(3, 5123, 3, "SCALAR"),
    ];
    let meshes = format!(
        r#"[{{"name":"Tri","primitives":[{}]}}]"#,
        primitive_json(r#"{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2}"#, 3, 0)
    );
    make_glb(
        &views,
        &accessors,
        &meshes,
        &one_material_json("Mat", ""),
        "",
        &bin,
    )
}

/// Triangle GLB with one embedded `bufferView` image (view 3) and one
/// texture referencing it; `image_extra` is appended inside the image
/// object (e.g. `,"mimeType":"image/png","name":"Red"`), `pbr_extra`
/// inside the single material's `pbrMetallicRoughness`.
fn textured_triangle_glb(
    image_bytes: &[u8],
    image_length: usize,
    image_extra: &str,
    pbr_extra: &str,
) -> Vec<u8> {
    let pos = f32le(&flatten(&POSITIONS));
    let nor = f32le(&flatten(&NORMALS));
    let idx = u16le(&[0, 1, 2]);
    let image_offset = pos.len() + nor.len() + idx.len();
    let mut bin = Vec::new();
    bin.extend_from_slice(&pos);
    bin.extend_from_slice(&nor);
    bin.extend_from_slice(&idx);
    bin.extend_from_slice(image_bytes);
    let views = vec![
        view_json(0, pos.len()),
        view_json(pos.len(), nor.len()),
        view_json(pos.len() + nor.len(), idx.len()),
        view_json(image_offset, image_length),
    ];
    let accessors = vec![
        accessor_json(0, 5126, 3, "VEC3"),
        accessor_json(1, 5126, 3, "VEC3"),
        accessor_json(2, 5123, 3, "SCALAR"),
    ];
    let meshes = format!(
        r#"[{{"name":"Tri","primitives":[{}]}}]"#,
        primitive_json(r#"{"POSITION":0,"NORMAL":1}"#, 2, 0)
    );
    let extra_top =
        format!(r#","images":[{{"bufferView":3{image_extra}}}],"textures":[{{"source":0}}]"#);
    make_glb(
        &views,
        &accessors,
        &meshes,
        &one_material_json("Mat", pbr_extra),
        &extra_top,
        &bin,
    )
}

#[test]
fn triangle_with_f32_texcoord_imports_exact_uvs() {
    let glb = triangle_with_uv_glb(&uv_f32_bytes(), 5126, 3);
    let outcome = import_glb(&glb).expect("f32 TEXCOORD_0 triangle must import");
    let mesh = &outcome.scene.meshes[0];
    assert!(mesh.has_uvs());
    assert_eq!(mesh.uvs, UVS_F32.to_vec());
    assert_eq!(mesh.positions, POSITIONS.to_vec());
    assert_eq!(mesh.material, Some(0));
    assert!(
        outcome.report.diagnostics.is_empty(),
        "diagnostics: {:?}",
        outcome.report.diagnostics
    );
}

#[test]
fn strided_f32_texcoord_imports() {
    // UVs interleaved with 8 bytes of padding per vertex (byteStride 16).
    let pos = f32le(&flatten(&POSITIONS));
    let nor = f32le(&flatten(&NORMALS));
    let idx = u16le(&[0, 1, 2]);
    let mut uv_blob = Vec::new();
    for uv in UVS_F32 {
        uv_blob.extend_from_slice(&f32le(&uv));
        uv_blob.extend_from_slice(&[0xEE; 8]);
    }
    let mut bin = Vec::new();
    bin.extend_from_slice(&pos);
    bin.extend_from_slice(&nor);
    bin.extend_from_slice(&idx);
    let uv_offset = bin.len();
    bin.extend_from_slice(&uv_blob);
    let views = vec![
        view_json(0, pos.len()),
        view_json(pos.len(), nor.len()),
        view_json(pos.len() + nor.len(), idx.len()),
        view_json_stride(uv_offset, uv_blob.len(), 16),
    ];
    let accessors = vec![
        accessor_json(0, 5126, 3, "VEC3"),
        accessor_json(1, 5126, 3, "VEC3"),
        accessor_json(2, 5123, 3, "SCALAR"),
        accessor_json(3, 5126, 3, "VEC2"),
    ];
    let meshes = format!(
        r#"[{{"name":"Tri","primitives":[{}]}}]"#,
        primitive_json(r#"{"POSITION":0,"NORMAL":1,"TEXCOORD_0":3}"#, 2, 0)
    );
    let glb = make_glb(
        &views,
        &accessors,
        &meshes,
        &one_material_json("Mat", ""),
        "",
        &bin,
    );
    let outcome = import_glb(&glb).expect("strided TEXCOORD_0 must import");
    assert_eq!(outcome.scene.meshes[0].uvs, UVS_F32.to_vec());
}

#[test]
fn u16_normalized_texcoord_converts_by_65535() {
    let uv_bytes = u16le(&[0, 65535, 65535, 0, 0, 0]);
    let glb = triangle_with_uv_glb(&uv_bytes, 5123, 3);
    let outcome = import_glb(&glb).expect("u16 normalized TEXCOORD_0 must import");
    assert_eq!(
        outcome.scene.meshes[0].uvs,
        vec![[0.0, 1.0], [1.0, 0.0], [0.0, 0.0]]
    );
}

#[test]
fn u8_normalized_texcoord_converts_by_255() {
    let uv_bytes = vec![0_u8, 255, 255, 0, 128, 255];
    let glb = triangle_with_uv_glb(&uv_bytes, 5121, 3);
    let outcome = import_glb(&glb).expect("u8 normalized TEXCOORD_0 must import");
    assert_eq!(
        outcome.scene.meshes[0].uvs,
        vec![[0.0, 1.0], [1.0, 0.0], [128.0 / 255.0, 1.0]]
    );
}

#[test]
fn uv_count_mismatch_is_rejected() {
    // Accessor declares 2 UVs for 3 positions: hard error, no truncation.
    let uv_bytes = f32le(&[0.0, 0.0, 1.0, 0.0]);
    let glb = triangle_with_uv_glb(&uv_bytes, 5126, 2);
    assert!(matches!(
        import_glb(&glb),
        Err(ImportError::InvalidAccessor(
            "uv count does not match position count"
        ))
    ));
}

#[test]
fn non_finite_uv_is_rejected() {
    let uv_bytes = f32le(&[0.0, 0.0, 1.0, f32::INFINITY, 0.0, 1.0]);
    let glb = triangle_with_uv_glb(&uv_bytes, 5126, 3);
    assert!(matches!(
        import_glb(&glb),
        Err(ImportError::InvalidAccessor("non-finite uv"))
    ));
}

#[test]
fn unsupported_uv_component_type_is_rejected() {
    // u32 UVs are not a supported TEXCOORD_0 component type.
    let uv_bytes = u32le(&[0, 0, 1, 0, 0, 1]);
    let glb = triangle_with_uv_glb(&uv_bytes, 5125, 3);
    assert!(matches!(
        import_glb(&glb),
        Err(ImportError::UnsupportedComponentType(5125))
    ));
}

#[test]
fn embedded_png_image_binds_through_texture_and_material() {
    // PNG magic + arbitrary payload bytes (never decoded by the importer).
    let image_bytes = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 9, 8, 7, 6];
    let glb = textured_triangle_glb(
        &image_bytes,
        image_bytes.len(),
        r#","mimeType":"image/png","name":"RedTex""#,
        r#","baseColorTexture":{"index":0}"#,
    );
    let outcome = import_glb(&glb).expect("embedded PNG texture GLB must import");
    let scene = &outcome.scene;
    assert_eq!(scene.textures.len(), 1);
    let texture = &scene.textures[0];
    assert_eq!(texture.name, "RedTex");
    assert_eq!(
        texture.source,
        TextureSource::Embedded {
            bytes: image_bytes,
            mime: Some("image/png".to_owned()),
        }
    );
    assert_eq!(texture.width, None);
    assert_eq!(texture.height, None);
    assert_eq!(texture.color_space, ColorSpace::SRgb);
    assert_eq!(scene.materials[0].base_color_texture, Some(0));
    assert_eq!(scene.meshes[0].material, Some(0));
    assert!(
        outcome.report.diagnostics.is_empty(),
        "diagnostics: {:?}",
        outcome.report.diagnostics
    );
}

#[test]
fn missing_mime_type_sniffs_jpeg_magic() {
    let image_bytes = vec![0xFF, 0xD8, 0xFF, 0xE0, 0, 1, 2, 3];
    let glb = textured_triangle_glb(
        &image_bytes,
        image_bytes.len(),
        "",
        r#","baseColorTexture":{"index":0}"#,
    );
    let outcome = import_glb(&glb).expect("JPEG-sniffed texture GLB must import");
    assert_eq!(
        outcome.scene.textures[0].source,
        TextureSource::Embedded {
            bytes: image_bytes,
            mime: Some("image/jpeg".to_owned()),
        }
    );
    assert_eq!(outcome.scene.textures[0].name, "");
    assert_eq!(outcome.scene.materials[0].base_color_texture, Some(0));
    assert!(
        !outcome
            .report
            .diagnostics
            .iter()
            .any(|d| d.contains("mimeType")),
        "diagnostics: {:?}",
        outcome.report.diagnostics
    );
}

#[test]
fn texcoord_one_diagnoses_but_still_binds() {
    let image_bytes = vec![0x89, b'P', b'N', b'G', 1, 2, 3, 4];
    let glb = textured_triangle_glb(
        &image_bytes,
        image_bytes.len(),
        r#","mimeType":"image/png""#,
        r#","baseColorTexture":{"index":0,"texCoord":1}"#,
    );
    let outcome = import_glb(&glb).expect("texCoord 1 GLB must import");
    assert_eq!(outcome.scene.materials[0].base_color_texture, Some(0));
    assert!(
        outcome
            .report
            .diagnostics
            .iter()
            .any(|d| d.contains("texCoord 1")),
        "diagnostics: {:?}",
        outcome.report.diagnostics
    );
}

#[test]
fn base_color_texture_index_out_of_bounds_diagnoses_and_binds_none() {
    let image_bytes = vec![0x89, b'P', b'N', b'G', 1, 2, 3, 4];
    let glb = textured_triangle_glb(
        &image_bytes,
        image_bytes.len(),
        r#","mimeType":"image/png""#,
        r#","baseColorTexture":{"index":7}"#,
    );
    let outcome = import_glb(&glb).expect("OOB texture index GLB must import");
    assert_eq!(outcome.scene.textures.len(), 1);
    assert_eq!(outcome.scene.materials[0].base_color_texture, None);
    assert!(
        outcome
            .report
            .diagnostics
            .iter()
            .any(|d| d.contains("baseColorTexture index 7 out of bounds")),
        "diagnostics: {:?}",
        outcome.report.diagnostics
    );
}

#[test]
fn image_buffer_view_out_of_bounds_is_rejected() {
    let image_bytes = vec![0x89, b'P', b'N', b'G', 1, 2, 3, 4];
    // Declared image length runs 64 bytes past the end of the buffer.
    let glb = textured_triangle_glb(
        &image_bytes,
        image_bytes.len() + 64,
        r#","mimeType":"image/png""#,
        r#","baseColorTexture":{"index":0}"#,
    );
    assert!(matches!(
        import_glb(&glb),
        Err(ImportError::InvalidAccessor(
            "image bufferView out of bounds"
        ))
    ));
}

/// Two-triangle mesh: distinct positions/normals/UVs per primitive,
/// shared u16 index accessor [0,1,2]. `second_has_uvs` /
/// `second_material` select the second primitive's attributes/material.
fn two_primitive_glb(second_has_uvs: bool, second_material: usize) -> Vec<u8> {
    let positions2 = [[2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [2.0, 1.0, 0.0]];
    let second_uvs = [[0.25, 0.25], [0.75, 0.25], [0.25, 0.75]];
    let pos1 = f32le(&flatten(&POSITIONS));
    let pos2 = f32le(&flatten(&positions2));
    let nor = f32le(&flatten(&NORMALS));
    let uv1 = uv_f32_bytes();
    let second_uv_bytes = f32le(
        &second_uvs
            .iter()
            .flat_map(|uv| uv.iter().copied())
            .collect::<Vec<_>>(),
    );
    let idx = u16le(&[0, 1, 2]);
    // Views: 0 pos1, 1 pos2, 2 nor, 3 uv1, 4 second_uv_bytes, 5 idx.
    let (bin, views) = segment_views(&[&pos1, &pos2, &nor, &uv1, &second_uv_bytes, &idx]);
    let accessors = vec![
        accessor_json(0, 5126, 3, "VEC3"),
        accessor_json(1, 5126, 3, "VEC3"),
        accessor_json(2, 5126, 3, "VEC3"),
        accessor_json(3, 5126, 3, "VEC2"),
        accessor_json(4, 5126, 3, "VEC2"),
        accessor_json(5, 5123, 3, "SCALAR"),
    ];
    let second_attributes = if second_has_uvs {
        r#"{"POSITION":1,"NORMAL":2,"TEXCOORD_0":4}"#
    } else {
        r#"{"POSITION":1,"NORMAL":2}"#
    };
    let meshes = format!(
        r#"[{{"name":"Two","primitives":[{},{}]}}]"#,
        primitive_json(r#"{"POSITION":0,"NORMAL":2,"TEXCOORD_0":3}"#, 5, 0),
        primitive_json(second_attributes, 5, second_material),
    );
    let materials = r#"[{"name":"Mat0","pbrMetallicRoughness":{"baseColorFactor":[1.0,0.0,0.0,1.0]}},{"name":"Mat1","pbrMetallicRoughness":{"baseColorFactor":[0.0,1.0,0.0,1.0]}}]"#;
    make_glb(&views, &accessors, &meshes, materials, "", &bin)
}

#[test]
fn multi_primitive_merge_rebases_uvs_and_binds_first_material() {
    let glb = two_primitive_glb(true, 1);
    let outcome = import_glb(&glb).expect("two-primitive UV mesh must import");
    let mesh = &outcome.scene.meshes[0];
    let positions2 = [[2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [2.0, 1.0, 0.0]];
    let uvs2 = [[0.25, 0.25], [0.75, 0.25], [0.25, 0.75]];
    let mut expected_positions = POSITIONS.to_vec();
    expected_positions.extend_from_slice(&positions2);
    assert_eq!(mesh.positions, expected_positions);
    let mut expected_uvs = UVS_F32.to_vec();
    expected_uvs.extend_from_slice(&uvs2);
    assert_eq!(mesh.uvs, expected_uvs, "UVs merged in primitive order");
    assert_eq!(
        mesh.indices,
        vec![0, 1, 2, 3, 4, 5],
        "second primitive rebased"
    );
    assert_eq!(mesh.material, Some(0), "first primitive's material wins");
    assert!(
        outcome
            .report
            .diagnostics
            .iter()
            .any(|d| d.contains("differing materials")),
        "diagnostics: {:?}",
        outcome.report.diagnostics
    );
    assert!(
        outcome
            .report
            .diagnostics
            .iter()
            .any(|d| d.contains("merged into a single canonical mesh")),
        "diagnostics: {:?}",
        outcome.report.diagnostics
    );
}

#[test]
fn multi_primitive_missing_uvs_fill_zero_with_one_diagnostic() {
    let glb = two_primitive_glb(false, 0);
    let outcome = import_glb(&glb).expect("partial-UV merged mesh must import");
    let mesh = &outcome.scene.meshes[0];
    let mut expected_uvs = UVS_F32.to_vec();
    expected_uvs.extend_from_slice(&[[0.0, 0.0]; 3]);
    assert_eq!(mesh.uvs, expected_uvs);
    assert_eq!(mesh.material, Some(0));
    let mentions: Vec<&String> = outcome
        .report
        .diagnostics
        .iter()
        .filter(|d| d.contains("without TEXCOORD_0"))
        .collect();
    assert_eq!(
        mentions.len(),
        1,
        "diagnostics: {:?}",
        outcome.report.diagnostics
    );
    assert!(
        !outcome
            .report
            .diagnostics
            .iter()
            .any(|d| d.contains("differing materials")),
        "diagnostics: {:?}",
        outcome.report.diagnostics
    );
}

#[test]
fn canonical_scene_serde_roundtrip() {
    let outcome = import_glb(&basic_glb()).expect("basic triangle GLB must import");
    let text = serde_json::to_string(&outcome.scene).expect("scene must serialize");
    let parsed: CanonicalScene =
        serde_json::from_str(&text).expect("serialized scene must deserialize");
    assert_eq!(parsed, outcome.scene);
}

// ---------------------------------------------------------------------------
// Phase 2 animation slice (ADR-0005) fixtures.
//
// Segmented builder reused from the UV/texture slice: the shared
// triangle (accessors 0/1/2, views 0/1/2) plus a times segment
// (accessor 3) and an output segment (accessor 4) appended to the BIN.
// `animations_json` is a complete `animations` array value.
// ---------------------------------------------------------------------------

fn animated_triangle_glb(
    times: &[f32],
    output_type: &str,
    output_count: usize,
    output_bytes: &[u8],
    animations_json: &str,
) -> Vec<u8> {
    let pos = f32le(&flatten(&POSITIONS));
    let nor = f32le(&flatten(&NORMALS));
    let idx = u16le(&[0, 1, 2]);
    let times_bytes = f32le(times);
    let (bin, views) = segment_views(&[&pos, &nor, &idx, &times_bytes, output_bytes]);
    let accessors = vec![
        accessor_json(0, 5126, 3, "VEC3"),
        accessor_json(1, 5126, 3, "VEC3"),
        accessor_json(2, 5123, 3, "SCALAR"),
        accessor_json(3, 5126, times.len(), "SCALAR"),
        accessor_json(4, 5126, output_count, output_type),
    ];
    let meshes = format!(
        r#"[{{"name":"Tri","primitives":[{}]}}]"#,
        primitive_json(r#"{"POSITION":0,"NORMAL":1}"#, 2, 0)
    );
    let extra_top = format!(r#","animations":{animations_json}"#);
    make_glb(
        &views,
        &accessors,
        &meshes,
        &one_material_json("Mat", ""),
        &extra_top,
        &bin,
    )
}

/// One clip ("Walk"), one sampler (input 3, output 4), one channel to
/// `node`/`path`; `interpolation: None` omits the field (LINEAR).
fn single_channel_animation(interpolation: Option<&str>, path: &str, node: usize) -> String {
    let interpolation_fragment = match interpolation {
        Some(text) => format!(r#","interpolation":"{text}""#),
        None => String::new(),
    };
    format!(
        r#"[{{"name":"Walk","channels":[{{"sampler":0,"target":{{"node":{node},"path":"{path}"}}}}],"samplers":[{{"input":3,"output":4{interpolation_fragment}}}]}}]"#
    )
}

#[test]
fn linear_translation_animation_imports_exact_clip() {
    let outputs = [[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
    let glb = animated_triangle_glb(
        &[0.0, 1.0, 2.0],
        "VEC3",
        3,
        &f32le(&flatten(&outputs)),
        &single_channel_animation(None, "translation", 0),
    );
    let outcome = import_glb(&glb).expect("LINEAR translation animation must import");
    assert_eq!(outcome.scene.animations.len(), 1);
    let clip = &outcome.scene.animations[0];
    assert_eq!(clip.name, "Walk");
    assert_eq!(
        clip.channels,
        vec![AnimChannel {
            target_node: 0,
            path: AnimPath::Translation,
            sampler: 0,
        }]
    );
    assert_eq!(clip.samplers.len(), 1);
    let sampler = &clip.samplers[0];
    assert_eq!(sampler.times, vec![0.0, 1.0, 2.0]);
    // Absent interpolation defaults to LINEAR.
    assert_eq!(sampler.interpolation, Interpolation::Linear);
    assert_eq!(sampler.outputs, AnimOutputs::Translation(outputs.to_vec()));
    assert!(
        outcome.report.diagnostics.is_empty(),
        "diagnostics: {:?}",
        outcome.report.diagnostics
    );
}

#[test]
fn step_rotation_animation_imports_exact_clip() {
    let half = std::f32::consts::FRAC_1_SQRT_2;
    let outputs = [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, half, half]];
    let output_bytes = f32le(&outputs.iter().flatten().copied().collect::<Vec<_>>());
    let glb = animated_triangle_glb(
        &[0.0, 1.0],
        "VEC4",
        2,
        &output_bytes,
        &single_channel_animation(Some("STEP"), "rotation", 0),
    );
    let outcome = import_glb(&glb).expect("STEP rotation animation must import");
    let clip = &outcome.scene.animations[0];
    assert_eq!(
        clip.channels,
        vec![AnimChannel {
            target_node: 0,
            path: AnimPath::Rotation,
            sampler: 0,
        }]
    );
    assert_eq!(clip.samplers[0].interpolation, Interpolation::Step);
    assert_eq!(clip.samplers[0].times, vec![0.0, 1.0]);
    assert_eq!(
        clip.samplers[0].outputs,
        AnimOutputs::Rotation(outputs.to_vec())
    );
    assert!(
        outcome.report.diagnostics.is_empty(),
        "diagnostics: {:?}",
        outcome.report.diagnostics
    );
}

#[test]
fn cubicspline_scale_animation_stores_triples_verbatim() {
    // 2 keyframes × (in-tangent, value, out-tangent) = 6 VEC3 outputs,
    // stored in declaration order without evaluation.
    let outputs = [
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        [2.0, 2.0, 2.0],
        [3.0, 3.0, 3.0],
        [4.0, 4.0, 4.0],
        [5.0, 5.0, 5.0],
    ];
    let glb = animated_triangle_glb(
        &[0.0, 0.5],
        "VEC3",
        6,
        &f32le(&flatten(&outputs)),
        &single_channel_animation(Some("CUBICSPLINE"), "scale", 0),
    );
    let outcome = import_glb(&glb).expect("CUBICSPLINE scale animation must import");
    let clip = &outcome.scene.animations[0];
    assert_eq!(
        clip.channels,
        vec![AnimChannel {
            target_node: 0,
            path: AnimPath::Scale,
            sampler: 0,
        }]
    );
    assert_eq!(clip.samplers[0].interpolation, Interpolation::CubicSpline);
    assert_eq!(clip.samplers[0].times, vec![0.0, 0.5]);
    assert_eq!(
        clip.samplers[0].outputs,
        AnimOutputs::Scale(outputs.to_vec())
    );
    assert!(
        outcome.report.diagnostics.is_empty(),
        "diagnostics: {:?}",
        outcome.report.diagnostics
    );
}

#[test]
fn non_ascending_animation_times_are_rejected() {
    let outputs = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
    let glb = animated_triangle_glb(
        &[0.0, 2.0, 1.0],
        "VEC3",
        3,
        &f32le(&flatten(&outputs)),
        &single_channel_animation(None, "translation", 0),
    );
    assert!(matches!(
        import_glb(&glb),
        Err(ImportError::InvalidAccessor(
            "animation times must be finite and non-decreasing"
        ))
    ));
}

#[test]
fn empty_animation_times_are_rejected() {
    let glb = animated_triangle_glb(
        &[],
        "VEC3",
        0,
        &[],
        &single_channel_animation(None, "translation", 0),
    );
    assert!(matches!(
        import_glb(&glb),
        Err(ImportError::InvalidAccessor(
            "animation times must be finite and non-decreasing"
        ))
    ));
}

#[test]
fn animation_output_count_mismatch_is_rejected() {
    // 3 times but only 2 translation outputs (LINEAR).
    let outputs = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
    let glb = animated_triangle_glb(
        &[0.0, 1.0, 2.0],
        "VEC3",
        2,
        &f32le(&flatten(&outputs)),
        &single_channel_animation(None, "translation", 0),
    );
    assert!(matches!(
        import_glb(&glb),
        Err(ImportError::InvalidAccessor(
            "animation sampler output count does not match input count"
        ))
    ));
}

#[test]
fn unknown_animation_interpolation_is_rejected() {
    let outputs = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
    let glb = animated_triangle_glb(
        &[0.0, 1.0],
        "VEC3",
        2,
        &f32le(&flatten(&outputs)),
        &single_channel_animation(Some("SMOOTH"), "translation", 0),
    );
    assert!(matches!(
        import_glb(&glb),
        Err(ImportError::InvalidAccessor(
            "unsupported animation interpolation"
        ))
    ));
}

#[test]
fn unknown_animation_path_is_rejected() {
    let outputs = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
    let glb = animated_triangle_glb(
        &[0.0, 1.0],
        "VEC3",
        2,
        &f32le(&flatten(&outputs)),
        &single_channel_animation(None, "bogus", 0),
    );
    assert!(matches!(
        import_glb(&glb),
        Err(ImportError::InvalidAccessor(
            "unknown animation channel path"
        ))
    ));
}

#[test]
fn weights_channel_is_skipped_with_aggregate_diagnostic() {
    // Morph targets are not imported, so the channel is dropped (one
    // aggregate diagnostic) while its flattened weights sampler is
    // still stored verbatim and the clip imports successfully.
    let weights = [0.25, 0.75, 0.5, 0.5];
    let glb = animated_triangle_glb(
        &[0.0, 1.0],
        "SCALAR",
        4,
        &f32le(&weights),
        &single_channel_animation(None, "weights", 0),
    );
    let outcome = import_glb(&glb).expect("weights-only animation must still import");
    assert_eq!(outcome.scene.animations.len(), 1);
    let clip = &outcome.scene.animations[0];
    assert!(clip.channels.is_empty(), "weights channel must be skipped");
    assert_eq!(clip.samplers.len(), 1);
    assert_eq!(
        clip.samplers[0].outputs,
        AnimOutputs::Weights(weights.to_vec())
    );
    assert!(
        outcome
            .report
            .diagnostics
            .iter()
            .any(|d| d.contains("weights channel(s) skipped")),
        "diagnostics: {:?}",
        outcome.report.diagnostics
    );
    assert!(
        !outcome
            .report
            .diagnostics
            .iter()
            .any(|d| d.contains("animations are not imported")),
        "diagnostics: {:?}",
        outcome.report.diagnostics
    );
}

#[test]
fn animation_target_node_out_of_bounds_is_rejected() {
    // The fixture scene has exactly one node (index 0).
    let outputs = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
    let glb = animated_triangle_glb(
        &[0.0, 1.0],
        "VEC3",
        2,
        &f32le(&flatten(&outputs)),
        &single_channel_animation(None, "translation", 7),
    );
    assert!(matches!(
        import_glb(&glb),
        Err(ImportError::InvalidAccessor(
            "animation channel target node out of bounds"
        ))
    ));
}

#[test]
fn animation_channel_sampler_out_of_bounds_is_rejected() {
    let outputs = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
    let animations = r#"[{"name":"Walk","channels":[{"sampler":5,"target":{"node":0,"path":"translation"}}],"samplers":[{"input":3,"output":4}]}]"#;
    let glb = animated_triangle_glb(
        &[0.0, 1.0],
        "VEC3",
        2,
        &f32le(&flatten(&outputs)),
        animations,
    );
    assert!(matches!(
        import_glb(&glb),
        Err(ImportError::InvalidAccessor(
            "animation channel sampler index out of bounds"
        ))
    ));
}

#[test]
fn non_unit_rotation_keyframes_are_kept_with_diagnostic() {
    // Decided policy: never silently normalize. The length-2
    // quaternion is stored as-is; the unit one raises no diagnostic.
    let outputs = [[0.0, 0.0, 0.0, 2.0], [0.0, 0.0, 0.0, 1.0]];
    let output_bytes = f32le(&outputs.iter().flatten().copied().collect::<Vec<_>>());
    let glb = animated_triangle_glb(
        &[0.0, 1.0],
        "VEC4",
        2,
        &output_bytes,
        &single_channel_animation(None, "rotation", 0),
    );
    let outcome = import_glb(&glb).expect("non-unit rotation animation must import");
    assert_eq!(
        outcome.scene.animations[0].samplers[0].outputs,
        AnimOutputs::Rotation(outputs.to_vec())
    );
    let mentions: Vec<&String> = outcome
        .report
        .diagnostics
        .iter()
        .filter(|d| d.contains("non-unit rotation keyframes"))
        .collect();
    assert_eq!(
        mentions.len(),
        1,
        "diagnostics: {:?}",
        outcome.report.diagnostics
    );
}

#[test]
fn zero_length_rotation_keyframe_is_rejected() {
    let outputs = [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
    let output_bytes = f32le(&outputs.iter().flatten().copied().collect::<Vec<_>>());
    let glb = animated_triangle_glb(
        &[0.0, 1.0],
        "VEC4",
        2,
        &output_bytes,
        &single_channel_animation(None, "rotation", 0),
    );
    assert!(matches!(
        import_glb(&glb),
        Err(ImportError::InvalidAccessor(
            "animation rotation keyframe is zero-length"
        ))
    ));
}

#[test]
fn duplicate_animation_channel_keeps_first_with_diagnostic() {
    let outputs = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
    let animations = r#"[{"name":"Walk","channels":[{"sampler":0,"target":{"node":0,"path":"translation"}},{"sampler":1,"target":{"node":0,"path":"translation"}}],"samplers":[{"input":3,"output":4},{"input":3,"output":4}]}]"#;
    let glb = animated_triangle_glb(
        &[0.0, 1.0],
        "VEC3",
        2,
        &f32le(&flatten(&outputs)),
        animations,
    );
    let outcome = import_glb(&glb).expect("duplicate-channel animation must import");
    let clip = &outcome.scene.animations[0];
    assert_eq!(
        clip.channels,
        vec![AnimChannel {
            target_node: 0,
            path: AnimPath::Translation,
            sampler: 0,
        }],
        "first (node, path) channel wins"
    );
    assert_eq!(clip.samplers.len(), 2, "all declared samplers are stored");
    assert!(
        outcome
            .report
            .diagnostics
            .iter()
            .any(|d| d.contains("duplicate (node 0, translation)")),
        "diagnostics: {:?}",
        outcome.report.diagnostics
    );
}

#[test]
fn animation_channel_without_target_node_is_skipped_with_diagnostic() {
    let outputs = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
    let animations = r#"[{"name":"Walk","channels":[{"sampler":0,"target":{"path":"translation"}}],"samplers":[{"input":3,"output":4}]}]"#;
    let glb = animated_triangle_glb(
        &[0.0, 1.0],
        "VEC3",
        2,
        &f32le(&flatten(&outputs)),
        animations,
    );
    let outcome = import_glb(&glb).expect("node-less channel animation must import");
    let clip = &outcome.scene.animations[0];
    assert!(
        clip.channels.is_empty(),
        "node-less channel must be skipped"
    );
    // The skipped channel still types its (stored) sampler.
    assert_eq!(
        clip.samplers[0].outputs,
        AnimOutputs::Translation(outputs.to_vec())
    );
    assert!(
        outcome
            .report
            .diagnostics
            .iter()
            .any(|d| d.contains("target node missing; channel skipped")),
        "diagnostics: {:?}",
        outcome.report.diagnostics
    );
}

#[test]
fn unreferenced_sampler_is_stored_with_inferred_output_type() {
    // No channels at all: the VEC3 sampler is still stored, typed by
    // the documented inference default (VEC3 -> Translation).
    let outputs = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
    let animations = r#"[{"name":"Idle","channels":[],"samplers":[{"input":3,"output":4}]}]"#;
    let glb = animated_triangle_glb(
        &[0.0, 1.0],
        "VEC3",
        2,
        &f32le(&flatten(&outputs)),
        animations,
    );
    let outcome = import_glb(&glb).expect("channel-less animation must import");
    let clip = &outcome.scene.animations[0];
    assert_eq!(clip.name, "Idle");
    assert_eq!(clip.channels, Vec::<AnimChannel>::new());
    assert_eq!(clip.samplers.len(), 1);
    assert_eq!(
        clip.samplers[0].outputs,
        AnimOutputs::Translation(outputs.to_vec())
    );
    assert!(
        outcome.report.diagnostics.is_empty(),
        "diagnostics: {:?}",
        outcome.report.diagnostics
    );
}

// ---------------------------------------------------------------------------
// Phase 2 skin slice (ADR-0005) fixtures.
//
// Segmented builder: accessors 0/1/2 are the shared triangle
// positions/normals/indices; accessor 3 is JOINTS_0, 4 is WEIGHTS_0 and
// 5 is the MAT4 inverse-bind accessor. `skins_json`/`attributes_json`/
// `nodes_json` are complete JSON values supplied by each test.
// ---------------------------------------------------------------------------

const IBM_A: [f32; 16] = [
    1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
];
const IBM_B: [f32; 16] = [
    32.0, 31.0, 30.0, 29.0, 28.0, 27.0, 26.0, 25.0, 24.0, 23.0, 22.0, 21.0, 20.0, 19.0, 18.0, 17.0,
];
const IDENTITY_MAT4: [f32; 16] = [
    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
];
const SKIN_NODES_JSON: &str =
    r#"[{"name":"Root","children":[1]},{"name":"Joint1"},{"name":"MeshNode","mesh":0,"skin":0}]"#;
const SKIN_ATTRIBUTES_JSON: &str = r#"{"POSITION":0,"NORMAL":1,"JOINTS_0":3,"WEIGHTS_0":4}"#;
const SKIN_JSON: &str = r#"[{"name":"Skin","joints":[0,1],"inverseBindMatrices":5,"skeleton":0}]"#;

fn ibm_values() -> Vec<f32> {
    let mut values = IBM_A.to_vec();
    values.extend_from_slice(&IBM_B);
    values
}

fn joints_u8_bytes() -> Vec<u8> {
    [0_u8, 1, 0, 0].repeat(3)
}

fn weights_f32_bytes() -> Vec<u8> {
    f32le(&[0.7, 0.3, 0.0, 0.0, 0.7, 0.3, 0.0, 0.0, 0.7, 0.3, 0.0, 0.0])
}

#[allow(clippy::too_many_arguments)]
fn skinned_triangle_glb(
    joints: (&[u8], u32, usize),
    weights: (&[u8], u32, usize),
    ibm_values: &[f32],
    ibm_count: usize,
    skins_json: &str,
    attributes_json: &str,
    nodes_json: &str,
) -> Vec<u8> {
    let pos = f32le(&flatten(&POSITIONS));
    let nor = f32le(&flatten(&NORMALS));
    let idx = u16le(&[0, 1, 2]);
    let ibm_bytes = f32le(ibm_values);
    let (bin, views) = segment_views(&[&pos, &nor, &idx, joints.0, weights.0, &ibm_bytes]);
    let accessors = [
        accessor_json(0, 5126, 3, "VEC3"),
        accessor_json(1, 5126, 3, "VEC3"),
        accessor_json(2, 5123, 3, "SCALAR"),
        accessor_json(3, joints.1, joints.2, "VEC4"),
        accessor_json(4, weights.1, weights.2, "VEC4"),
        accessor_json(5, 5126, ibm_count, "MAT4"),
    ];
    let meshes = format!(
        r#"[{{"name":"Tri","primitives":[{}]}}]"#,
        primitive_json(attributes_json, 2, 0)
    );
    let json = format!(
        r#"{{"asset":{{"version":"2.0"}},"buffers":[{{"byteLength":{}}}] ,"bufferViews":[{}],"accessors":[{}],"meshes":{meshes},"materials":{materials},"skins":{skins_json},"nodes":{nodes_json}}}"#,
        bin.len(),
        views.join(","),
        accessors.join(","),
        materials = one_material_json("Mat", ""),
    );
    assemble(&json, Some(&bin))
}

#[test]
fn skinned_triangle_imports_skin_and_joint_attributes() {
    // (a) u8 JOINTS_0 + f32 WEIGHTS_0, two distinct IBMs stored verbatim
    // in glTF MAT4 accessor order (column-major, no transposition).
    let glb = skinned_triangle_glb(
        (&joints_u8_bytes(), 5121, 3),
        (&weights_f32_bytes(), 5126, 3),
        &ibm_values(),
        2,
        SKIN_JSON,
        SKIN_ATTRIBUTES_JSON,
        SKIN_NODES_JSON,
    );
    let outcome = import_glb(&glb).expect("skinned triangle GLB must import");
    let scene = &outcome.scene;
    assert_eq!(scene.skins.len(), 1);
    assert_eq!(scene.skin_count(), 1);
    let skin = &scene.skins[0];
    assert_eq!(skin.name, "Skin");
    assert_eq!(skin.joints, vec![0, 1]);
    assert_eq!(skin.skeleton, Some(0));
    // Full 16-float equality with the input order pins verbatim storage.
    assert_eq!(skin.inverse_bind_matrices, vec![IBM_A, IBM_B]);
    assert_eq!(skin.inverse_bind_matrices[0][1], 2.0);
    let mesh = &scene.meshes[0];
    assert_eq!(mesh.joint_indices, vec![[0, 1, 0, 0]; 3]);
    assert_eq!(mesh.joint_weights, vec![[0.7, 0.3, 0.0, 0.0]; 3]);
    assert!(mesh.has_skinning());
    // The validated node skin index is stored on the node (not dropped):
    // the skinned mesh node references skin 0.
    let skinned_node = scene
        .nodes
        .iter()
        .find(|node| node.mesh == Some(0))
        .expect("a node must reference the skinned mesh");
    assert_eq!(skinned_node.skin, Some(0));
    assert!(
        outcome.report.diagnostics.is_empty(),
        "diagnostics: {:?}",
        outcome.report.diagnostics
    );
}

#[test]
fn ushort_joints_variant_imports() {
    // (b) JOINTS_0 as u16 VEC4 widens to the same [u16; 4] indices.
    let joints = u16le(&[0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0]);
    let glb = skinned_triangle_glb(
        (&joints, 5123, 3),
        (&weights_f32_bytes(), 5126, 3),
        &ibm_values(),
        2,
        SKIN_JSON,
        SKIN_ATTRIBUTES_JSON,
        SKIN_NODES_JSON,
    );
    let outcome = import_glb(&glb).expect("u16 JOINTS_0 GLB must import");
    assert_eq!(outcome.scene.meshes[0].joint_indices, vec![[0, 1, 0, 0]; 3]);
    assert!(outcome.scene.meshes[0].has_skinning());
}

#[test]
fn normalized_weights_convert_by_component_max() {
    // (c) u8 WEIGHTS_0: 255 -> 1.0, 128 -> 128/255 (~0.502).
    let weights_u8 = vec![255_u8, 0, 0, 0, 128, 127, 0, 0, 0, 255, 0, 0];
    let glb = skinned_triangle_glb(
        (&joints_u8_bytes(), 5121, 3),
        (&weights_u8, 5121, 3),
        &ibm_values(),
        2,
        SKIN_JSON,
        SKIN_ATTRIBUTES_JSON,
        SKIN_NODES_JSON,
    );
    let outcome = import_glb(&glb).expect("u8 WEIGHTS_0 GLB must import");
    assert_eq!(
        outcome.scene.meshes[0].joint_weights,
        vec![
            [1.0, 0.0, 0.0, 0.0],
            [128.0 / 255.0, 127.0 / 255.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ]
    );
    assert!(
        outcome.report.diagnostics.is_empty(),
        "diagnostics: {:?}",
        outcome.report.diagnostics
    );

    // u16 WEIGHTS_0 divides by 65535 the same way.
    let weights_u16 = u16le(&[65535, 0, 0, 0, 32768, 32767, 0, 0, 0, 65535, 0, 0]);
    let glb = skinned_triangle_glb(
        (&joints_u8_bytes(), 5121, 3),
        (&weights_u16, 5123, 3),
        &ibm_values(),
        2,
        SKIN_JSON,
        SKIN_ATTRIBUTES_JSON,
        SKIN_NODES_JSON,
    );
    let outcome = import_glb(&glb).expect("u16 WEIGHTS_0 GLB must import");
    assert_eq!(
        outcome.scene.meshes[0].joint_weights[1],
        [32768.0 / 65535.0, 32767.0 / 65535.0, 0.0, 0.0]
    );
}

#[test]
fn joints_without_weights_is_rejected() {
    // (d) JOINTS_0 without WEIGHTS_0 (and vice versa) is a hard error.
    let glb = skinned_triangle_glb(
        (&joints_u8_bytes(), 5121, 3),
        (&weights_f32_bytes(), 5126, 3),
        &ibm_values(),
        2,
        SKIN_JSON,
        r#"{"POSITION":0,"NORMAL":1,"JOINTS_0":3}"#,
        SKIN_NODES_JSON,
    );
    assert!(matches!(
        import_glb(&glb),
        Err(ImportError::InvalidAccessor(
            "JOINTS_0 and WEIGHTS_0 must both be present or both absent"
        ))
    ));

    let glb = skinned_triangle_glb(
        (&joints_u8_bytes(), 5121, 3),
        (&weights_f32_bytes(), 5126, 3),
        &ibm_values(),
        2,
        SKIN_JSON,
        r#"{"POSITION":0,"NORMAL":1,"WEIGHTS_0":4}"#,
        SKIN_NODES_JSON,
    );
    assert!(matches!(
        import_glb(&glb),
        Err(ImportError::InvalidAccessor(
            "JOINTS_0 and WEIGHTS_0 must both be present or both absent"
        ))
    ));
}

#[test]
fn joint_index_out_of_range_for_skin_is_rejected() {
    // (e) Joint index 2 against a 2-joint skin, on a node carrying both
    // mesh and skin 0.
    let joints = [0_u8, 2, 0, 0].repeat(3);
    let glb = skinned_triangle_glb(
        (&joints, 5121, 3),
        (&weights_f32_bytes(), 5126, 3),
        &ibm_values(),
        2,
        SKIN_JSON,
        SKIN_ATTRIBUTES_JSON,
        SKIN_NODES_JSON,
    );
    assert!(matches!(
        import_glb(&glb),
        Err(ImportError::InvalidAccessor(
            "joint index out of range for skin"
        ))
    ));
}

#[test]
fn inverse_bind_matrix_count_mismatch_is_rejected() {
    // (f) One IBM for two joints.
    let glb = skinned_triangle_glb(
        (&joints_u8_bytes(), 5121, 3),
        (&weights_f32_bytes(), 5126, 3),
        &IBM_A,
        1,
        SKIN_JSON,
        SKIN_ATTRIBUTES_JSON,
        SKIN_NODES_JSON,
    );
    assert!(matches!(
        import_glb(&glb),
        Err(ImportError::InvalidAccessor(
            "skin inverse bind matrices count does not match joints count"
        ))
    ));
}

#[test]
fn weights_not_summing_to_one_are_kept_with_one_diagnostic() {
    // (g) Weights summing to 0.5 import verbatim with ONE aggregate
    // diagnostic for the mesh.
    let weights = f32le(&[0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0]);
    let glb = skinned_triangle_glb(
        (&joints_u8_bytes(), 5121, 3),
        (&weights, 5126, 3),
        &ibm_values(),
        2,
        SKIN_JSON,
        SKIN_ATTRIBUTES_JSON,
        SKIN_NODES_JSON,
    );
    let outcome = import_glb(&glb).expect("sum-0.5 weights GLB must import");
    assert_eq!(
        outcome.scene.meshes[0].joint_weights,
        vec![[0.5, 0.0, 0.0, 0.0]; 3],
        "weights stored verbatim, never renormalized"
    );
    let mentions: Vec<&String> = outcome
        .report
        .diagnostics
        .iter()
        .filter(|d| d.contains("joint weights do not sum to 1"))
        .collect();
    assert_eq!(
        mentions.len(),
        1,
        "diagnostics: {:?}",
        outcome.report.diagnostics
    );
}

#[test]
fn skin_joint_and_skeleton_node_out_of_bounds_are_rejected() {
    // (h) Skin joint node 99 in a 3-node scene.
    let glb = skinned_triangle_glb(
        (&joints_u8_bytes(), 5121, 3),
        (&weights_f32_bytes(), 5126, 3),
        &ibm_values(),
        2,
        r#"[{"name":"Skin","joints":[0,99],"inverseBindMatrices":5,"skeleton":0}]"#,
        SKIN_ATTRIBUTES_JSON,
        SKIN_NODES_JSON,
    );
    assert!(matches!(
        import_glb(&glb),
        Err(ImportError::InvalidAccessor(
            "skin joint node out of bounds"
        ))
    ));

    // Skeleton root node 99 is rejected the same way.
    let glb = skinned_triangle_glb(
        (&joints_u8_bytes(), 5121, 3),
        (&weights_f32_bytes(), 5126, 3),
        &ibm_values(),
        2,
        r#"[{"name":"Skin","joints":[0,1],"inverseBindMatrices":5,"skeleton":99}]"#,
        SKIN_ATTRIBUTES_JSON,
        SKIN_NODES_JSON,
    );
    assert!(matches!(
        import_glb(&glb),
        Err(ImportError::InvalidAccessor(
            "skin skeleton node out of bounds"
        ))
    ));
}

#[test]
fn non_finite_inverse_bind_matrix_is_rejected() {
    // (i) NaN inside an inverse bind matrix.
    let mut values = ibm_values();
    values[0] = f32::NAN;
    let glb = skinned_triangle_glb(
        (&joints_u8_bytes(), 5121, 3),
        (&weights_f32_bytes(), 5126, 3),
        &values,
        2,
        SKIN_JSON,
        SKIN_ATTRIBUTES_JSON,
        SKIN_NODES_JSON,
    );
    assert!(matches!(
        import_glb(&glb),
        Err(ImportError::InvalidAccessor(
            "non-finite inverse bind matrix"
        ))
    ));
}

#[test]
fn absent_inverse_bind_matrices_default_to_identity() {
    // glTF §5.28.1: an absent inverseBindMatrices accessor means a 4x4
    // identity matrix per joint.
    let glb = skinned_triangle_glb(
        (&joints_u8_bytes(), 5121, 3),
        (&weights_f32_bytes(), 5126, 3),
        &ibm_values(),
        2,
        r#"[{"name":"Skin","joints":[0,1],"skeleton":0}]"#,
        SKIN_ATTRIBUTES_JSON,
        SKIN_NODES_JSON,
    );
    let outcome = import_glb(&glb).expect("skin without IBM accessor must import");
    assert_eq!(
        outcome.scene.skins[0].inverse_bind_matrices,
        vec![IDENTITY_MAT4, IDENTITY_MAT4]
    );
}

#[test]
fn node_skin_out_of_bounds_is_rejected_at_node_parse() {
    let nodes = r#"[{"name":"Root","children":[1]},{"name":"Joint1"},{"name":"MeshNode","mesh":0,"skin":9}]"#;
    let glb = skinned_triangle_glb(
        (&joints_u8_bytes(), 5121, 3),
        (&weights_f32_bytes(), 5126, 3),
        &ibm_values(),
        2,
        SKIN_JSON,
        SKIN_ATTRIBUTES_JSON,
        nodes,
    );
    match import_glb(&glb) {
        Err(ImportError::InvalidJson(message)) => {
            assert!(message.contains("skin index 9 out of bounds"), "{message}");
        }
        other => panic!("expected InvalidJson skin error, got {other:?}"),
    }
}

#[test]
fn negative_joint_weight_is_rejected() {
    let weights = f32le(&[
        -0.25, 1.25, 0.0, 0.0, -0.25, 1.25, 0.0, 0.0, -0.25, 1.25, 0.0, 0.0,
    ]);
    let glb = skinned_triangle_glb(
        (&joints_u8_bytes(), 5121, 3),
        (&weights, 5126, 3),
        &ibm_values(),
        2,
        SKIN_JSON,
        SKIN_ATTRIBUTES_JSON,
        SKIN_NODES_JSON,
    );
    assert!(matches!(
        import_glb(&glb),
        Err(ImportError::InvalidAccessor("negative joint weight"))
    ));
}

#[test]
fn merged_primitive_without_skinning_fills_zero_joints() {
    // Second usable primitive carries no JOINTS_0/WEIGHTS_0: its vertices
    // are zero-filled (mirroring the UV rule) with one diagnostic.
    let positions2 = [[2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [2.0, 1.0, 0.0]];
    let pos1 = f32le(&flatten(&POSITIONS));
    let pos2 = f32le(&flatten(&positions2));
    let nor = f32le(&flatten(&NORMALS));
    let idx = u16le(&[0, 1, 2]);
    let joints = joints_u8_bytes();
    let weights = weights_f32_bytes();
    let ibm_bytes = f32le(&ibm_values());
    // Views/accessors: 0 pos1, 1 pos2, 2 nor, 3 idx, 4 joints, 5 weights, 6 ibm.
    let (bin, views) = segment_views(&[&pos1, &pos2, &nor, &idx, &joints, &weights, &ibm_bytes]);
    let accessors = [
        accessor_json(0, 5126, 3, "VEC3"),
        accessor_json(1, 5126, 3, "VEC3"),
        accessor_json(2, 5126, 3, "VEC3"),
        accessor_json(3, 5123, 3, "SCALAR"),
        accessor_json(4, 5121, 3, "VEC4"),
        accessor_json(5, 5126, 3, "VEC4"),
        accessor_json(6, 5126, 2, "MAT4"),
    ];
    let meshes = format!(
        r#"[{{"name":"Two","primitives":[{},{}]}}]"#,
        primitive_json(
            r#"{"POSITION":0,"NORMAL":2,"JOINTS_0":4,"WEIGHTS_0":5}"#,
            3,
            0
        ),
        primitive_json(r#"{"POSITION":1,"NORMAL":2}"#, 3, 0),
    );
    let json = format!(
        r#"{{"asset":{{"version":"2.0"}},"buffers":[{{"byteLength":{}}}] ,"bufferViews":[{}],"accessors":[{}],"meshes":{meshes},"materials":{materials},"skins":[{{"name":"Skin","joints":[0,1],"inverseBindMatrices":6,"skeleton":0}}],"nodes":{SKIN_NODES_JSON}}}"#,
        bin.len(),
        views.join(","),
        accessors.join(","),
        materials = one_material_json("Mat", ""),
    );
    let glb = assemble(&json, Some(&bin));
    let outcome = import_glb(&glb).expect("merged partially-skinned mesh must import");
    let mesh = &outcome.scene.meshes[0];
    assert_eq!(mesh.vertex_count(), 6);
    assert_eq!(mesh.indices, vec![0, 1, 2, 3, 4, 5]);
    assert!(mesh.has_skinning());
    let mut expected_joints = vec![[0, 1, 0, 0]; 3];
    expected_joints.extend_from_slice(&[[0, 0, 0, 0]; 3]);
    assert_eq!(mesh.joint_indices, expected_joints);
    let mut expected_weights = vec![[0.7, 0.3, 0.0, 0.0]; 3];
    expected_weights.extend_from_slice(&[[0.0, 0.0, 0.0, 0.0]; 3]);
    assert_eq!(mesh.joint_weights, expected_weights);
    assert_eq!(
        outcome.scene.skins[0].inverse_bind_matrices,
        vec![IBM_A, IBM_B]
    );
    let mentions: Vec<&String> = outcome
        .report
        .diagnostics
        .iter()
        .filter(|d| d.contains("without JOINTS_0/WEIGHTS_0"))
        .collect();
    assert_eq!(
        mentions.len(),
        1,
        "diagnostics: {:?}",
        outcome.report.diagnostics
    );
}
