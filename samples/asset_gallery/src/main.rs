//! Asset Gallery sample (Tier-6 application binary).
//!
//! End-to-end Phase 1 evidence path: bytes of a real `.glb` file ->
//! `dabi_import::import_glb` -> canonical `MeshData` -> bounds-fit MVP ->
//! `dabi_render` offscreen render + readback -> PPM image.
//!
//! Usage (from the workspace root):
//! `cargo run -p asset_gallery -- [input.glb] [output.ppm]`
//! Defaults: `fixtures/glb/Box.glb`, `/tmp/opencode/asset_gallery_box.ppm`.

use std::process::ExitCode;

use dabi_asset_types::MeshData;
use dabi_math::{EulerRot, Mat4, Quat, Vec3};

/// Fit an arbitrary mesh into view: centre it, rotate YXZ (0.7, 0.5 rad),
/// scale its largest extent to ~1.4 NDC units, place it in front of a
/// perspective camera. Pure function — unit-tested below.
fn fit_mvp(mesh: &MeshData, aspect: f32) -> Mat4 {
    let center = Vec3::from(mesh.bounds_min).lerp(Vec3::from(mesh.bounds_max), 0.5);
    let extent = Vec3::from(mesh.bounds_max) - Vec3::from(mesh.bounds_min);
    let max_extent = extent.x.max(extent.y).max(extent.z).max(1e-6);
    let scale = 1.4 / max_extent;
    let rotation = Quat::from_euler(EulerRot::YXZ, 0.7, 0.5, 0.0);
    let model = Mat4::from_scale_rotation_translation(Vec3::splat(scale), rotation, Vec3::ZERO)
        * Mat4::from_translation(-center);
    let view = Mat4::from_translation(Vec3::new(0.0, 0.0, -2.4));
    let proj = dabi_math::perspective_rh(45f32.to_radians(), aspect, 0.1, 10.0);
    proj * view * model
}

fn run(input: &str, output: &str) -> Result<(), String> {
    let bytes = std::fs::read(input).map_err(|e| format!("read {input}: {e}"))?;
    let outcome = dabi_import::import_glb(&bytes).map_err(|e| format!("import: {e}"))?;
    let report = &outcome.report;
    println!(
        "import: meshes={} nodes={} vertices={} triangles={}",
        report.mesh_count, report.node_count, report.vertex_count, report.triangle_count
    );
    for d in &report.diagnostics {
        println!("diagnostic: {d}");
    }
    let mesh = outcome
        .scene
        .meshes
        .first()
        .ok_or_else(|| "import produced no meshes".to_string())?;
    let base_color = outcome
        .scene
        .materials
        .first()
        .map_or([1.0, 1.0, 1.0, 1.0], |m| m.base_color_factor);
    println!(
        "render: mesh '{}' bounds {:?} .. {:?} base_color {:?}",
        mesh.name, mesh.bounds_min, mesh.bounds_max, base_color
    );

    let gpu = pollster::block_on(dabi_platform::request_headless_device())
        .map_err(|e| format!("gpu device: {e}"))?;
    println!("adapter: {}", gpu.report().summary());
    let renderer = dabi_render::OffscreenRenderer::new(&gpu);
    let image = renderer
        .render_mesh(mesh, fit_mvp(mesh, 1.0), base_color, 256, 256)
        .map_err(|e| format!("render: {e}"))?;
    let clear = [63_u8, 97, 153, 255];
    let stats = image.non_clear_pixel_count(clear);
    println!(
        "render: 256x256 non_clear_pixels={} center={:?}",
        stats,
        image.pixel(128, 128)
    );
    std::fs::write(output, image.to_ppm_bytes()).map_err(|e| format!("write {output}: {e}"))?;
    println!(
        "wrote {output} ({} bytes)",
        image.width * image.height * 3 + 15
    );
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let input = args.first().map_or("fixtures/glb/Box.glb", String::as_str);
    let output = args
        .get(1)
        .map_or("/tmp/opencode/asset_gallery_box.ppm", String::as_str);
    match run(input, output) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("asset_gallery: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::fit_mvp;
    use dabi_asset_types::MeshData;
    use dabi_math::Vec4;

    #[test]
    fn fit_mvp_projects_mesh_centre_inside_ndc() {
        // Unit-cube mesh exactly like the Box fixture bounds.
        let mut min = [f32::MAX; 3];
        let mut max = [f32::MIN; 3];
        for x in [-0.5f32, 0.5] {
            for y in [-0.5f32, 0.5] {
                for z in [-0.5f32, 0.5] {
                    for (i, v) in [x, y, z].iter().enumerate() {
                        min[i] = min[i].min(*v);
                        max[i] = max[i].max(*v);
                    }
                }
            }
        }
        let mesh = MeshData {
            name: "cube".into(),
            positions: vec![[0.0, 0.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]],
            indices: vec![0],
            bounds_min: min,
            bounds_max: max,
        };
        let mvp = fit_mvp(&mesh, 1.0);
        let clip = mvp * Vec4::new(0.0, 0.0, 0.0, 1.0);
        assert!(clip.w > 0.0, "centre must be in front of camera");
        let ndc = clip.truncate() / clip.w;
        assert!(
            (-1.05..=1.05).contains(&ndc.x) && (-1.05..=1.05).contains(&ndc.y),
            "centre NDC must be near origin, got {ndc}"
        );
        // Corners stay reasonably in frame too (fitted, not exact).
        let corner = mvp * Vec4::new(0.5, 0.5, 0.5, 1.0);
        let cn = corner.truncate() / corner.w;
        assert!(cn.x.abs() < 1.6 && cn.y.abs() < 1.6, "corner NDC {cn}");
    }
}
