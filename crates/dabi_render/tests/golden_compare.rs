//! Automated golden-image comparison (Phase 1 gate leftover).
//!
//! Renders the synthetic triangle exactly as `render_probe` does and compares
//! the PPM bytes against the committed baseline
//! `fixtures/golden/triangle_identity_256.ppm`.
//!
//! The comparison is adapter-gated: pixel-exact baselines are only valid for
//! the adapter/driver that produced them (RTX 3070 / Vulkan on the lead host,
//! see `fixtures/golden/MANIFEST.md`). On any other adapter the test records
//! a skip instead of failing — cross-driver variation is expected and must
//! get its own baseline, never a regenerated-this-one (spec §12.2).

use dabi_asset_types::MeshData;
use dabi_math::Mat4;
use dabi_platform::PlatformError;
use dabi_render::OffscreenRenderer;

const GOLDEN: &[u8] = include_bytes!("../../../fixtures/golden/triangle_identity_256.ppm");

fn synthetic_triangle() -> MeshData {
    MeshData {
        name: "test triangle".to_owned(),
        positions: vec![[-0.8, -0.8, 0.0], [0.8, -0.8, 0.0], [0.0, 0.8, 0.0]],
        normals: vec![[0.0, 0.0, 1.0]; 3],
        indices: vec![0, 1, 2],
        bounds_min: [-0.8, -0.8, 0.0],
        bounds_max: [0.8, 0.8, 0.0],
        uvs: Vec::new(),
        material: None,
        joint_indices: Vec::new(),
        joint_weights: Vec::new(),
    }
}

#[test]
fn triangle_matches_golden_baseline_on_reference_adapter() {
    let gpu = match pollster::block_on(dabi_platform::request_headless_device()) {
        Ok(gpu) => gpu,
        Err(PlatformError::NoAdapter) => {
            eprintln!("skipping golden comparison: no adapter available");
            return;
        }
        Err(e) => {
            eprintln!("skipping golden comparison: device request failed: {e}");
            return;
        }
    };
    let adapter = &gpu.report().adapter_name;
    if !adapter.contains("RTX 3070") {
        eprintln!(
            "skipping golden comparison: baseline is RTX 3070-specific, adapter is {adapter}"
        );
        return;
    }
    let renderer = OffscreenRenderer::new(&gpu);
    let image = renderer
        .render_mesh(
            &synthetic_triangle(),
            Mat4::IDENTITY,
            [1.0, 1.0, 1.0, 1.0],
            256,
            256,
        )
        .expect("triangle render must succeed");
    assert_eq!(
        image.to_ppm_bytes().as_slice(),
        GOLDEN,
        "rendered triangle must match fixtures/golden/triangle_identity_256.ppm byte-for-byte \
         on the reference adapter (see fixtures/golden/MANIFEST.md)"
    );
}
