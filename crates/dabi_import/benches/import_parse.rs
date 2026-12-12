//! Import-parser parse throughput benchmarks (`import_parse` bench group).
//!
//! Each case times one full importer call on bytes/text preloaded once at
//! compile time (`include_bytes!` / `include_str!`); the parse itself is the
//! timed region and its outcome is `black_box`ed so the work cannot be
//! optimized away. Before any timing, each fixture is imported once and its
//! canonical counts are asserted against the exact values pinned by the
//! integration tests in `crates/dabi_import/tests/` (a drifted fixture or a
//! broken importer fails loudly here instead of producing a silent number).
//! Per-case `Throughput::Bytes` (actual fixture length) makes criterion
//! report MiB/s alongside the median time.
//!
//! Fixture inventory (all in-repo, never downloaded):
//!
//! | case | source | bytes | pinned counts (from tests) |
//! |------|--------|-------|----------------------------|
//! | `glb_box` | `fixtures/glb/Box.glb` (Khronos sample asset) | 1,664 | 1 mesh, 24 verts, 12 tris (`real_glb_fixture.rs`) |
//! | `glb_fox` | `fixtures/glb/Fox.glb` (Khronos, skinned) | 162,852 | 1 mesh, 1,728 verts (`real_skin_fixture.rs`) |
//! | `glb_box_animated` | `fixtures/glb/BoxAnimated.glb` (Khronos) | 11,944 | 2 meshes, 1 animation (`real_anim_fixture.rs`) |
//! | `fbx_cube` | `fixtures/fbx/cube.fbx` (Blender-generated, in-tree) | 15,164 | 1 mesh, 24 verts, 12 tris (`fbx_import.rs`) |
//! | `fbx_textured_cube` | `fixtures/fbx/textured_cube.fbx` (Blender-generated) | 19,180 | 1 mesh, 1 texture (630-byte embedded PNG), 12 tris (`fbx_import.rs`) |
//! | `fbx_skinned_cube` | `fixtures/fbx/skinned_cube.fbx` (Blender-generated) | 21,932 | 1 mesh, 1 skin (`fbx_import.rs`) |
//! | `obj_triangle` | `fixtures/obj/triangle.obj` (hand-written) | 214 | 1 mesh, 3 verts, 1 tri (`obj_import.rs`) |
//! | `usda_cube_inline` | inline `CUBE_USDA` string, copied verbatim from `tests/usda.rs` | 1,181 | 1 mesh, 8 verts, 12 tris (`usda.rs`) |
//!
//! WAV is deliberately not benched: `import_wav` is header-only validation
//! and the repo ships no `.wav` fixture to time it against.
//!
//! Run with e.g.
//! `cargo bench -p dabi_import --bench import_parse -- --quick`
//! (quick mode gives rough estimates only; drop `--quick` for reportable
//! numbers).

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
#[cfg(not(target_family = "wasm"))]
use dabi_asset_types::TextureSource;
#[cfg(not(target_family = "wasm"))]
use dabi_import::import_fbx;
use dabi_import::{import_glb, import_obj, import_usda};

/// Khronos `Box` sample GLB (see `fixtures/MANIFEST.md` for provenance).
const BOX_GLB: &[u8] = include_bytes!("../../../fixtures/glb/Box.glb");
/// Khronos `Fox` sample GLB: skinned, 1,728 vertices, 3 animation clips.
const FOX_GLB: &[u8] = include_bytes!("../../../fixtures/glb/Fox.glb");
/// Khronos `BoxAnimated` sample GLB: 2 meshes, 1 animation clip.
const BOX_ANIMATED_GLB: &[u8] = include_bytes!("../../../fixtures/glb/BoxAnimated.glb");
/// Blender-generated FBX cube fixture (see `fixtures/fbx/MANIFEST.md`).
#[cfg(not(target_family = "wasm"))]
const CUBE_FBX: &[u8] = include_bytes!("../../../fixtures/fbx/cube.fbx");
/// Blender-generated FBX cube fixture with an embedded PNG texture.
#[cfg(not(target_family = "wasm"))]
const TEXTURED_CUBE_FBX: &[u8] = include_bytes!("../../../fixtures/fbx/textured_cube.fbx");
/// Blender-generated skinned FBX cube fixture.
#[cfg(not(target_family = "wasm"))]
const SKINNED_CUBE_FBX: &[u8] = include_bytes!("../../../fixtures/fbx/skinned_cube.fbx");
/// Hand-written OBJ triangle fixture (214 bytes).
const TRIANGLE_OBJ: &str = include_str!("../../../fixtures/obj/triangle.obj");

/// Inline USDA cube (1,181 bytes), copied verbatim from the `CUBE_USDA`
/// constant in `crates/dabi_import/tests/usda.rs` — there is no `.usda`
/// file fixture in the repo.
const CUBE_USDA: &str = r#"#usda 1.0
(
    defaultPrim = "World"
    upAxis = "Y"
    metersPerUnit = 1
)
def Xform "World"
{
    double3 xformOp:translate = (1, 2, 3)
    float3 xformOp:rotateXYZ = (0, 0, 0)
    float3 xformOp:scale = (1, 1, 1)
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ", "xformOp:scale"]

    def Mesh "Cube"
    {
        float3[] points = [
            (-1, -1, -1), (1e0, -1, -1),
            (1, 1, -1), (-1, 1, -1),
            (-1, -1, 1), (1, -1, 1),
            (1, 1, 1), (-1, 1, 1)
        ]
        int[] faceVertexCounts = [4, 4,
            4, 4, 4, 4]
        int[] faceVertexIndices = [
            0, 1, 2, 3,
            4, 5, 6, 7,
            0, 4, 5, 1,
            3, 2, 6, 7,
            0, 3, 7, 4,
            1, 5, 6, 2
        ]
        normal3f[] normals = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (-1, 0, 0), (0, -1, 0), (0, 0, -1), (1, 1, 0), (0, 1, 1)] (
            interpolation = "vertex"
        )
        float2[] primvars:st = [(0, 0), (1, 0), (1, 1), (0, 1), (0.25, 0.75), (0.5, 0.5), (0.75, 0.25), (1, 0.5)] (
            interpolation = "vertex"
        )
        uniform token[] extent = [(-1, -1, -1), (1, 1, 1)]
    }
}
"#;

/// Fixture byte length for `Throughput::Bytes` (no lossy cast).
fn throughput_bytes(len: usize) -> Throughput {
    Throughput::Bytes(u64::try_from(len).expect("fixture length fits u64"))
}

fn bench_glb(criterion: &mut Criterion) {
    // Pre-timing sanity, pinned to the integration-test counts: a fixture
    // or importer regression must fail here, not time garbage.
    let box_outcome = import_glb(BOX_GLB).expect("Box.glb fixture must import");
    assert_eq!(box_outcome.report.mesh_count, 1);
    assert_eq!(box_outcome.report.vertex_count, 24);
    assert_eq!(box_outcome.report.triangle_count, 12);

    let fox_outcome = import_glb(FOX_GLB).expect("Fox.glb fixture must import");
    assert_eq!(fox_outcome.report.mesh_count, 1);
    assert_eq!(fox_outcome.report.vertex_count, 1728);

    let animated_outcome =
        import_glb(BOX_ANIMATED_GLB).expect("BoxAnimated.glb fixture must import");
    assert_eq!(animated_outcome.report.mesh_count, 2);
    assert_eq!(animated_outcome.scene.animation_count(), 1);

    let mut group = criterion.benchmark_group("import_parse/glb_box");
    group.throughput(throughput_bytes(BOX_GLB.len()));
    group.bench_function("import_glb", |bencher| {
        bencher.iter(|| std::hint::black_box(import_glb(std::hint::black_box(BOX_GLB))));
    });
    group.finish();

    let mut group = criterion.benchmark_group("import_parse/glb_fox");
    group.throughput(throughput_bytes(FOX_GLB.len()));
    group.bench_function("import_glb", |bencher| {
        bencher.iter(|| std::hint::black_box(import_glb(std::hint::black_box(FOX_GLB))));
    });
    group.finish();

    let mut group = criterion.benchmark_group("import_parse/glb_box_animated");
    group.throughput(throughput_bytes(BOX_ANIMATED_GLB.len()));
    group.bench_function("import_glb", |bencher| {
        bencher.iter(|| std::hint::black_box(import_glb(std::hint::black_box(BOX_ANIMATED_GLB))));
    });
    group.finish();
}

/// FBX cases exist only on non-wasm targets: there `import_fbx` is the
/// documented wasm stub error (ADR-0013), so timing/asserting it would be
/// meaningless. The stub keeps the group registration compiling everywhere.
#[cfg(not(target_family = "wasm"))]
fn bench_fbx(criterion: &mut Criterion) {
    let cube_outcome = import_fbx(CUBE_FBX).expect("cube.fbx fixture must import");
    assert_eq!(cube_outcome.report.mesh_count, 1);
    assert_eq!(cube_outcome.report.vertex_count, 24);
    assert_eq!(cube_outcome.report.triangle_count, 12);

    // Mirrors `textured_cube_fixture_imports_embedded_texture` in
    // `tests/fbx_import.rs`: 1 mesh / 2 nodes / 12 tris, one `ProbeMat`
    // material bound to the single embedded 630-byte PNG texture.
    let textured_outcome =
        import_fbx(TEXTURED_CUBE_FBX).expect("textured_cube.fbx fixture must import");
    assert_eq!(textured_outcome.report.mesh_count, 1);
    assert_eq!(textured_outcome.report.node_count, 2);
    assert_eq!(textured_outcome.report.triangle_count, 12);
    assert_eq!(textured_outcome.scene.meshes[0].material, Some(0));
    assert_eq!(textured_outcome.scene.textures.len(), 1);
    assert_eq!(textured_outcome.scene.materials.len(), 1);
    assert_eq!(textured_outcome.scene.materials[0].name, "ProbeMat");
    assert_eq!(
        textured_outcome.scene.materials[0].base_color_texture,
        Some(0)
    );
    match &textured_outcome.scene.textures[0].source {
        TextureSource::Embedded { bytes, mime } => {
            assert_eq!(bytes.len(), 630, "embedded PNG content length");
            assert!(
                bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]),
                "embedded texture must start with the PNG magic prefix"
            );
            assert_eq!(mime.as_deref(), Some("image/png"));
        }
        TextureSource::External { relative_path } => {
            panic!("textured fixture texture must be embedded, got external path {relative_path:?}")
        }
    }

    let skinned_outcome =
        import_fbx(SKINNED_CUBE_FBX).expect("skinned_cube.fbx fixture must import");
    assert_eq!(skinned_outcome.report.mesh_count, 1);
    assert_eq!(skinned_outcome.scene.skin_count(), 1);

    let mut group = criterion.benchmark_group("import_parse/fbx_cube");
    group.throughput(throughput_bytes(CUBE_FBX.len()));
    group.bench_function("import_fbx", |bencher| {
        bencher.iter(|| std::hint::black_box(import_fbx(std::hint::black_box(CUBE_FBX))));
    });
    group.finish();

    let mut group = criterion.benchmark_group("import_parse/fbx_textured_cube");
    group.throughput(throughput_bytes(TEXTURED_CUBE_FBX.len()));
    group.bench_function("import_fbx", |bencher| {
        bencher.iter(|| std::hint::black_box(import_fbx(std::hint::black_box(TEXTURED_CUBE_FBX))));
    });
    group.finish();

    let mut group = criterion.benchmark_group("import_parse/fbx_skinned_cube");
    group.throughput(throughput_bytes(SKINNED_CUBE_FBX.len()));
    group.bench_function("import_fbx", |bencher| {
        bencher.iter(|| std::hint::black_box(import_fbx(std::hint::black_box(SKINNED_CUBE_FBX))));
    });
    group.finish();
}

#[cfg(target_family = "wasm")]
fn bench_fbx(_criterion: &mut Criterion) {}

fn bench_obj_usda(criterion: &mut Criterion) {
    let obj_outcome = import_obj(TRIANGLE_OBJ, None).expect("triangle.obj fixture must import");
    assert_eq!(obj_outcome.report.mesh_count, 1);
    assert_eq!(obj_outcome.report.vertex_count, 3);
    assert_eq!(obj_outcome.report.triangle_count, 1);

    let usda_outcome = import_usda(CUBE_USDA).expect("inline cube USDA must import");
    assert_eq!(usda_outcome.report.mesh_count, 1);
    assert_eq!(usda_outcome.report.vertex_count, 8);
    assert_eq!(usda_outcome.report.triangle_count, 12);

    let mut group = criterion.benchmark_group("import_parse/obj_triangle");
    group.throughput(throughput_bytes(TRIANGLE_OBJ.len()));
    group.bench_function("import_obj", |bencher| {
        bencher.iter(|| std::hint::black_box(import_obj(std::hint::black_box(TRIANGLE_OBJ), None)));
    });
    group.finish();

    let mut group = criterion.benchmark_group("import_parse/usda_cube_inline");
    group.throughput(throughput_bytes(CUBE_USDA.len()));
    group.bench_function("import_usda", |bencher| {
        bencher.iter(|| std::hint::black_box(import_usda(std::hint::black_box(CUBE_USDA))));
    });
    group.finish();
}

fn bench_import_parse(criterion: &mut Criterion) {
    bench_glb(criterion);
    bench_fbx(criterion);
    bench_obj_usda(criterion);
}

criterion_group!(benches, bench_import_parse);
criterion_main!(benches);
