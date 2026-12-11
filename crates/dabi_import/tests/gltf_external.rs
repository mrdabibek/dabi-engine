//! Integration tests for the external glTF (`.gltf` + `.bin`) importer.
//!
//! Fixtures are real files written into a unique temp directory (the
//! importer is a filesystem API, so synthetic byte strings alone cannot
//! exercise it): a `model.gltf` JSON document declaring one triangle
//! buffer plus the referenced buffer file(s), parsed exclusively through
//! `dabi_import::import_gltf`. The expected geometry values are the same
//! synthetic triangle asserted by the GLB suite (`glb_import.rs`).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use dabi_asset_types::{
    AnimChannel, AnimOutputs, AnimPath, ColorSpace, Interpolation, TextureSource,
};
use dabi_import::{
    GLTF_IMPORTED_SCENE_NAME, ImportError, MAX_GLTF_JSON_BYTES, import_glb, import_gltf,
};

const POSITIONS: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
const NORMALS: [[f32; 3]; 3] = [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]];
/// 36 (positions) + 36 (normals) + 6 (u16 indices) bytes.
const TRIANGLE_BYTE_LENGTH: usize = 72 + 6;

/// A unique temp directory, removed best-effort on drop (same style as
/// the scene roundtrip tests; no `tempfile` dependency in this slice).
struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock is after the Unix epoch")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "dabi_gltf_test_{label}_{}_{nanos}_{n}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).expect("create unique temp dir for test");
        Self { path }
    }

    fn file(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }

    /// Writes `bytes` at `name` under the temp dir, creating parent
    /// directories (for the nested-subdirectory control case).
    fn write(&self, name: &str, bytes: &[u8]) {
        let path = self.file(name);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("create parent dirs for test file");
        }
        std::fs::write(&path, bytes).expect("write test file");
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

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

fn flatten(points: &[[f32; 3]]) -> Vec<f32> {
    points
        .iter()
        .flat_map(|point| point.iter().copied())
        .collect()
}

fn triangle_bin() -> Vec<u8> {
    let mut bin = f32le(&flatten(&POSITIONS));
    bin.extend_from_slice(&f32le(&flatten(&NORMALS)));
    bin.extend_from_slice(&u16le(&[0, 1, 2]));
    assert_eq!(bin.len(), TRIANGLE_BYTE_LENGTH);
    bin
}

fn quoted(value: &str) -> String {
    serde_json::to_string(value).expect("test uri must serialize as JSON")
}

/// One `buffers[i]` entry declaring `uri` with the given `byteLength`.
fn uri_buffer_entry(uri: &str, byte_length: usize) -> String {
    format!("{{\"uri\":{},\"byteLength\":{byte_length}}}", quoted(uri))
}

/// glTF JSON for a single triangle mesh, with the given raw `buffers`
/// array contents. Mirrors the GLB suite's `triangle_json` structure.
fn triangle_gltf(buffers_entry: &str) -> String {
    format!(
        "{{\"asset\":{{\"version\":\"2.0\"}},\
         \"buffers\":[{buffers_entry}],\
         \"bufferViews\":[{{\"buffer\":0,\"byteOffset\":0,\"byteLength\":36}},\
         {{\"buffer\":0,\"byteOffset\":36,\"byteLength\":36}},\
         {{\"buffer\":0,\"byteOffset\":72,\"byteLength\":6}}],\
         \"accessors\":[{{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"}},\
         {{\"bufferView\":1,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"}},\
         {{\"bufferView\":2,\"componentType\":5123,\"count\":3,\"type\":\"SCALAR\"}}],\
         \"meshes\":[{{\"name\":\"Tri\",\"primitives\":[{{\"attributes\":{{\"POSITION\":0,\"NORMAL\":1}},\"indices\":2,\"mode\":4,\"material\":0}}]}}],\
         \"materials\":[{{\"name\":\"Mat\",\"pbrMetallicRoughness\":{{\"baseColorFactor\":[1.0,0.5,0.25,1.0]}}}}],\
         \"nodes\":[{{\"name\":\"Root\",\"mesh\":0,\"children\":[]}}]}}"
    )
}

/// Writes `model.gltf` with `json` and imports it from the temp dir.
fn import_written(dir: &TempDir, json: &str) -> Result<dabi_import::ImportOutcome, ImportError> {
    dir.write("model.gltf", json.as_bytes());
    import_gltf(&dir.file("model.gltf"))
}

#[test]
fn external_triangle_imports_like_glb_equivalent() {
    let dir = TempDir::new("basic");
    dir.write("model.bin", &triangle_bin());
    let json = triangle_gltf(&uri_buffer_entry("model.bin", TRIANGLE_BYTE_LENGTH));

    let outcome = import_written(&dir, &json).expect("external triangle glTF must import");
    let scene = &outcome.scene;
    assert_eq!(scene.name, GLTF_IMPORTED_SCENE_NAME);
    assert_eq!(scene.mesh_count(), 1);
    assert_eq!(scene.node_count(), 1);
    assert_eq!(scene.materials.len(), 1);
    assert_eq!(scene.materials[0].name, "Mat");
    assert_eq!(scene.materials[0].base_color_factor, [1.0, 0.5, 0.25, 1.0]);

    // Same counts/bounds/geometry as the GLB suite's synthetic triangle.
    let mesh = &scene.meshes[0];
    assert_eq!(mesh.name, "Tri");
    assert_eq!(mesh.positions, POSITIONS.to_vec());
    assert_eq!(mesh.normals, NORMALS.to_vec());
    assert_eq!(mesh.indices, vec![0, 1, 2]);
    assert_eq!(mesh.triangle_count(), 1);
    assert_eq!(mesh.bounds_min, [0.0, 0.0, 0.0]);
    assert_eq!(mesh.bounds_max, [1.0, 1.0, 0.0]);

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
fn nested_subdir_buffer_imports() {
    // Positive control: a plain relative subpath under the .gltf
    // directory is accepted.
    let dir = TempDir::new("nested");
    dir.write("meshes/a.bin", &triangle_bin());
    let json = triangle_gltf(&uri_buffer_entry("meshes/a.bin", TRIANGLE_BYTE_LENGTH));

    let outcome = import_written(&dir, &json).expect("nested-subdir buffer uri must import");
    assert_eq!(outcome.scene.meshes[0].positions, POSITIONS.to_vec());
    assert_eq!(outcome.report.triangle_count, 1);
}

#[test]
fn unsafe_buffer_uris_are_rejected() {
    // Security cases (spec §6.6): traversal, absolute paths, Windows
    // drive/backslash paths, remote schemes, data URIs, and
    // percent-encoded tricks must all be hard errors, never resolved.
    let dir = TempDir::new("security");
    dir.write("model.bin", &triangle_bin());
    let cases = [
        "../escape.bin",
        "/abs/path.bin",
        "sub/../../escape.bin",
        "C:\\win.bin",
        "https://evil/x.bin",
        "data:application/octet-stream;base64,AAAA",
        "mod%2e%2e/escape.bin",
    ];
    for uri in cases {
        let json = triangle_gltf(&uri_buffer_entry(uri, TRIANGLE_BYTE_LENGTH));
        let result = import_written(&dir, &json);
        assert!(
            matches!(
                result,
                Err(ImportError::UnsupportedBufferUri { buffer: 0, uri: ref rejected, .. })
                    if rejected == uri
            ),
            "uri {uri:?} must be rejected as UnsupportedBufferUri, got {result:?}"
        );
    }
}

#[test]
fn missing_buffer_file_is_err() {
    let dir = TempDir::new("missing_buffer");
    // No model.bin is written.
    let json = triangle_gltf(&uri_buffer_entry("missing.bin", TRIANGLE_BYTE_LENGTH));
    match import_written(&dir, &json) {
        Err(ImportError::Io { path, .. }) => {
            assert!(path.ends_with("missing.bin"), "io path: {path}");
        }
        other => panic!("expected Io error for missing buffer file, got {other:?}"),
    }
}

#[test]
fn missing_gltf_file_is_err() {
    let dir = TempDir::new("missing_gltf");
    match import_gltf(&dir.file("nope.gltf")) {
        Err(ImportError::Io { path, .. }) => {
            assert!(path.ends_with("nope.gltf"), "io path: {path}");
        }
        other => panic!("expected Io error for missing .gltf file, got {other:?}"),
    }
}

#[test]
fn missing_buffer_uri_is_err() {
    let dir = TempDir::new("missing_uri");
    dir.write("model.bin", &triangle_bin());
    let json = triangle_gltf(&format!("{{\"byteLength\":{TRIANGLE_BYTE_LENGTH}}}"));
    match import_written(&dir, &json) {
        Err(ImportError::ExternalBufferRequired { buffer: 0 }) => {}
        other => panic!("expected ExternalBufferRequired, got {other:?}"),
    }
}

#[test]
fn required_extension_in_gltf_is_err() {
    let dir = TempDir::new("extensions");
    dir.write("model.bin", &triangle_bin());
    let json = triangle_gltf(&uri_buffer_entry("model.bin", TRIANGLE_BYTE_LENGTH)).replacen(
        "\"asset\"",
        "\"extensionsRequired\":[\"KHR_draco_mesh_compression\"],\"asset\"",
        1,
    );
    match import_written(&dir, &json) {
        Err(ImportError::UnsupportedRequiredExtension(name)) => {
            assert_eq!(name, "KHR_draco_mesh_compression");
        }
        other => panic!("expected UnsupportedRequiredExtension, got {other:?}"),
    }
}

#[test]
fn uri_image_recorded_external_and_never_read() {
    let dir = TempDir::new("images");
    dir.write("model.bin", &triangle_bin());
    // `textures/red.png` is deliberately NOT written: if the importer
    // tried to resolve or read the image file, this import would fail.
    // Success therefore proves the uri image is recorded, never read.
    let json = triangle_gltf(&uri_buffer_entry("model.bin", TRIANGLE_BYTE_LENGTH)).replacen(
        "\"asset\"",
        "\"images\":[{\"uri\":\"textures/red.png\",\"mimeType\":\"image/png\",\"name\":\"Red\"}],\
         \"textures\":[{\"source\":0}],\"asset\"",
        1,
    );
    let outcome = import_written(&dir, &json).expect("uri image must not block the import");
    assert_eq!(outcome.scene.meshes[0].positions, POSITIONS.to_vec());
    assert_eq!(outcome.report.triangle_count, 1);
    assert_eq!(outcome.scene.textures.len(), 1);
    assert_eq!(outcome.scene.textures[0].name, "Red");
    assert_eq!(
        outcome.scene.textures[0].source,
        TextureSource::External {
            relative_path: "textures/red.png".to_owned(),
        }
    );
    assert_eq!(outcome.scene.textures[0].color_space, ColorSpace::SRgb);
    // The old Phase 2 "images not imported" diagnostic is gone: the
    // image is imported (as an external reference) with no diagnostic.
    assert!(
        !outcome
            .report
            .diagnostics
            .iter()
            .any(|d| d.contains("image")),
        "diagnostics: {:?}",
        outcome.report.diagnostics
    );
    assert!(
        outcome.report.diagnostics.is_empty(),
        "diagnostics: {:?}",
        outcome.report.diagnostics
    );
}

#[test]
fn traversal_image_uri_is_rejected() {
    let dir = TempDir::new("image_traversal");
    dir.write("model.bin", &triangle_bin());
    let json = triangle_gltf(&uri_buffer_entry("model.bin", TRIANGLE_BYTE_LENGTH)).replacen(
        "\"asset\"",
        "\"images\":[{\"uri\":\"../x.png\"}],\"textures\":[{\"source\":0}],\"asset\"",
        1,
    );
    match import_written(&dir, &json) {
        Err(ImportError::UnsupportedImageUri {
            image: 0,
            uri,
            reason,
        }) => {
            assert_eq!(uri, "../x.png");
            assert_ne!(reason, "");
        }
        other => panic!("expected UnsupportedImageUri, got {other:?}"),
    }
}

#[test]
fn buffer_view_image_in_external_buffer_imports_embedded() {
    let dir = TempDir::new("image_buffer_view");
    // PNG magic + arbitrary payload appended after the triangle bytes in
    // the same external buffer file.
    let image_bytes = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 5, 4, 3];
    let mut bin = triangle_bin();
    bin.extend_from_slice(&image_bytes);
    dir.write("model.bin", &bin);
    let image_view = format!(
        ",{{\"buffer\":0,\"byteOffset\":{},\"byteLength\":{}}}",
        TRIANGLE_BYTE_LENGTH,
        image_bytes.len()
    );
    let json = triangle_gltf(&uri_buffer_entry("model.bin", bin.len()))
        .replace(
            "{\"buffer\":0,\"byteOffset\":72,\"byteLength\":6}]",
            &format!("{{\"buffer\":0,\"byteOffset\":72,\"byteLength\":6}}{image_view}]"),
        )
        .replace(
            "\"baseColorFactor\":[1.0,0.5,0.25,1.0]",
            "\"baseColorFactor\":[1.0,0.5,0.25,1.0],\"baseColorTexture\":{\"index\":0}",
        )
        .replacen(
            "\"asset\"",
            "\"images\":[{\"bufferView\":3,\"mimeType\":\"image/png\",\"name\":\"Emb\"}],\"textures\":[{\"source\":0}],\"asset\"",
            1,
        );
    let outcome =
        import_written(&dir, &json).expect("bufferView image in external buffer must import");
    assert_eq!(
        outcome.scene.textures[0].source,
        TextureSource::Embedded {
            bytes: image_bytes,
            mime: Some("image/png".to_owned()),
        }
    );
    assert_eq!(outcome.scene.textures[0].name, "Emb");
    assert_eq!(outcome.scene.materials[0].base_color_texture, Some(0));
    assert_eq!(outcome.scene.meshes[0].material, Some(0));
    assert!(
        outcome.report.diagnostics.is_empty(),
        "diagnostics: {:?}",
        outcome.report.diagnostics
    );
}

#[test]
fn buffer_byte_length_above_file_size_is_err() {
    let dir = TempDir::new("short_buffer");
    dir.write("model.bin", &triangle_bin());
    let json = triangle_gltf(&uri_buffer_entry("model.bin", 999));
    match import_written(&dir, &json) {
        Err(ImportError::Truncated {
            expected: 999,
            actual: TRIANGLE_BYTE_LENGTH,
        }) => {}
        other => panic!("expected Truncated for short buffer file, got {other:?}"),
    }
}

#[test]
fn buffer_file_longer_than_declared_uses_declared_length() {
    let dir = TempDir::new("long_buffer");
    let mut bin = triangle_bin();
    bin.extend_from_slice(&[0xAB; 16]);
    dir.write("model.bin", &bin);
    let json = triangle_gltf(&uri_buffer_entry("model.bin", TRIANGLE_BYTE_LENGTH));
    let outcome = import_written(&dir, &json)
        .expect("oversized buffer file must import (declared bytes used)");
    assert_eq!(outcome.scene.meshes[0].positions, POSITIONS.to_vec());
    assert_eq!(outcome.scene.meshes[0].indices, vec![0, 1, 2]);
}

#[test]
fn oversized_gltf_json_is_err() {
    let dir = TempDir::new("oversized");
    let size = usize::try_from(MAX_GLTF_JSON_BYTES).expect("cap fits in usize") + 1;
    dir.write("model.gltf", &vec![b' '; size]);
    match import_gltf(&dir.file("model.gltf")) {
        Err(ImportError::InputTooLarge {
            kind: "glTF JSON",
            size: reported,
            max: MAX_GLTF_JSON_BYTES,
        }) => {
            assert_eq!(reported, MAX_GLTF_JSON_BYTES + 1);
        }
        other => panic!("expected InputTooLarge, got {other:?}"),
    }
}

/// Assembles a GLB container (header + padded JSON + padded BIN), the
/// same byte layout as the GLB suite's `assemble` helper.
fn assemble_glb(json: &str, bin: &[u8]) -> Vec<u8> {
    let mut json_chunk = json.as_bytes().to_vec();
    while !json_chunk.len().is_multiple_of(4) {
        json_chunk.push(b' ');
    }
    let mut bin_chunk = bin.to_vec();
    while !bin_chunk.len().is_multiple_of(4) {
        bin_chunk.push(0);
    }
    let total = 12 + 8 + json_chunk.len() + 8 + bin_chunk.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&0x4654_6C67_u32.to_le_bytes());
    out.extend_from_slice(&2_u32.to_le_bytes());
    let total_u32 = u32::try_from(total).expect("test GLB fits in u32 length");
    out.extend_from_slice(&total_u32.to_le_bytes());
    let json_len = u32::try_from(json_chunk.len()).expect("test JSON chunk fits in u32");
    out.extend_from_slice(&json_len.to_le_bytes());
    out.extend_from_slice(&0x4E4F_534A_u32.to_le_bytes());
    out.extend_from_slice(&json_chunk);
    let bin_len = u32::try_from(bin_chunk.len()).expect("test BIN chunk fits in u32");
    out.extend_from_slice(&bin_len.to_le_bytes());
    out.extend_from_slice(&0x004E_4942_u32.to_le_bytes());
    out.extend_from_slice(&bin_chunk);
    out
}

#[test]
fn glb_buffer_uri_is_ignored_with_diagnostic() {
    // A `uri` on buffer 0 inside a GLB is invalid per spec; the Phase 1
    // behavior (BIN chunk wins) is preserved, plus a diagnostic. The
    // same JSON otherwise imports cleanly.
    let json = triangle_gltf(&uri_buffer_entry("external.bin", TRIANGLE_BYTE_LENGTH));
    let glb = assemble_glb(&json, &triangle_bin());
    let outcome = import_glb(&glb).expect("GLB with buffer uri must still import from BIN");
    assert_eq!(outcome.scene.meshes[0].positions, POSITIONS.to_vec());
    assert!(
        outcome
            .report
            .diagnostics
            .iter()
            .any(|d| d.contains("uri ignored")),
        "diagnostics: {:?}",
        outcome.report.diagnostics
    );
}

#[test]
fn animation_in_external_buffer_imports() {
    // Animation accessors resolve through the same BufferSet machinery
    // as GLB: times (SCALAR f32) and translation outputs (VEC3 f32)
    // live in the external .bin after the triangle bytes.
    let dir = TempDir::new("animation");
    let times = [0.0, 1.0];
    let translations = [[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]];
    let mut bin = triangle_bin();
    bin.extend_from_slice(&f32le(&times));
    bin.extend_from_slice(&f32le(&flatten(&translations)));
    dir.write("model.bin", &bin);
    let times_offset = TRIANGLE_BYTE_LENGTH;
    let outputs_offset = times_offset + times.len() * 4;
    let json = format!(
        "{{\"asset\":{{\"version\":\"2.0\"}},\
         \"buffers\":[{{\"uri\":\"model.bin\",\"byteLength\":{}}}],\
         \"bufferViews\":[{{\"buffer\":0,\"byteOffset\":0,\"byteLength\":36}},\
         {{\"buffer\":0,\"byteOffset\":36,\"byteLength\":36}},\
         {{\"buffer\":0,\"byteOffset\":72,\"byteLength\":6}},\
         {{\"buffer\":0,\"byteOffset\":{times_offset},\"byteLength\":8}},\
         {{\"buffer\":0,\"byteOffset\":{outputs_offset},\"byteLength\":24}}],\
         \"accessors\":[{{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"}},\
         {{\"bufferView\":1,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"}},\
         {{\"bufferView\":2,\"componentType\":5123,\"count\":3,\"type\":\"SCALAR\"}},\
         {{\"bufferView\":3,\"componentType\":5126,\"count\":2,\"type\":\"SCALAR\"}},\
         {{\"bufferView\":4,\"componentType\":5126,\"count\":2,\"type\":\"VEC3\"}}],\
         \"meshes\":[{{\"name\":\"Tri\",\"primitives\":[{{\"attributes\":{{\"POSITION\":0,\"NORMAL\":1}},\"indices\":2,\"mode\":4,\"material\":0}}]}}],\
         \"materials\":[{{\"name\":\"Mat\",\"pbrMetallicRoughness\":{{\"baseColorFactor\":[1.0,0.5,0.25,1.0]}}}}],\
         \"nodes\":[{{\"name\":\"Root\",\"mesh\":0,\"children\":[]}}],\
         \"animations\":[{{\"name\":\"ExtWalk\",\"channels\":[{{\"sampler\":0,\"target\":{{\"node\":0,\"path\":\"translation\"}}}}],\"samplers\":[{{\"input\":3,\"output\":4}}]}}]}}",
        bin.len()
    );
    let outcome = import_written(&dir, &json).expect("external animation glTF must import");
    assert_eq!(outcome.scene.animations.len(), 1);
    let clip = &outcome.scene.animations[0];
    assert_eq!(clip.name, "ExtWalk");
    assert_eq!(
        clip.channels,
        vec![AnimChannel {
            target_node: 0,
            path: AnimPath::Translation,
            sampler: 0,
        }]
    );
    assert_eq!(clip.samplers.len(), 1);
    assert_eq!(clip.samplers[0].times, times.to_vec());
    assert_eq!(clip.samplers[0].interpolation, Interpolation::Linear);
    assert_eq!(
        clip.samplers[0].outputs,
        AnimOutputs::Translation(translations.to_vec())
    );
    assert!(
        outcome.report.diagnostics.is_empty(),
        "diagnostics: {:?}",
        outcome.report.diagnostics
    );
}

#[test]
fn absolute_gltf_path_imports_from_its_directory() {
    // import_gltf takes a caller-supplied path; resolving relative to
    // that path's parent (here an absolute temp path) must work.
    let dir = TempDir::new("abspath");
    dir.write("model.bin", &triangle_bin());
    let json = triangle_gltf(&uri_buffer_entry("model.bin", TRIANGLE_BYTE_LENGTH));
    dir.write("model.gltf", json.as_bytes());
    let path: &Path = &dir.file("model.gltf");
    assert!(path.is_absolute());
    let outcome = import_gltf(path).expect("absolute .gltf path must import");
    assert_eq!(outcome.report.vertex_count, 3);
}
