//! Manual offscreen-render probe for `dabi_render`.
//!
//! Renders one synthetic triangle (identity `MVP`, white base color,
//! 256x256) to an offscreen `Rgba8UnormSrgb` target, reads it back,
//! writes a binary PPM, and prints the adapter plus the number of
//! non-clear pixels. The clear pixel is learned from an empty-mesh
//! render, so the count does not depend on guessing the GPU's sRGB
//! encoding of [`dabi_render::CLEAR_COLOR`].
//!
//! Usage: `render_probe [output.ppm]`
//! Default output: `/tmp/opencode/dabi_render_probe.ppm`.
//!
//! The mesh is built directly as [`MeshData`] (positions in the XY
//! plane, `z = 0`, normals `+Z`, indices `[0, 1, 2]`), **not** loaded
//! from GLB: the tier rules forbid a `dabi_render` dependency on
//! `dabi_import` (same tier), so a GLB end-to-end example belongs in a
//! later samples crate that may depend on both tiers.

#![forbid(unsafe_code)]

use std::process::ExitCode;

use dabi_asset_types::MeshData;
use dabi_render::{Mat4, OffscreenRenderer};

const DEFAULT_OUTPUT: &str = "/tmp/opencode/dabi_render_probe.ppm";
const USAGE: &str = "usage: render_probe [output.ppm]";

fn synthetic_triangle() -> MeshData {
    MeshData {
        name: "render_probe triangle".to_owned(),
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

fn run(output_path: &str) -> ExitCode {
    let device = match pollster::block_on(dabi_platform::request_headless_device()) {
        Ok(device) => device,
        Err(error) => {
            eprintln!("render_probe: headless device request failed: {error}");
            return ExitCode::FAILURE;
        }
    };
    println!("render_probe: adapter: {}", device.report().summary());

    let renderer = OffscreenRenderer::new(&device);

    // Learn the exact clear bytes from an empty (clear-only) render.
    let clear_image = match renderer.render_mesh(
        &MeshData::default(),
        Mat4::IDENTITY,
        [1.0, 1.0, 1.0, 1.0],
        256,
        256,
    ) {
        Ok(image) => image,
        Err(error) => {
            eprintln!("render_probe: clear render failed: {error}");
            return ExitCode::FAILURE;
        }
    };
    let Some(clear) = clear_image.pixel(0, 0) else {
        eprintln!("render_probe: clear image has no pixel (0, 0)");
        return ExitCode::FAILURE;
    };
    if clear_image.non_clear_pixel_count(clear) != 0 {
        eprintln!("render_probe: empty-mesh render is not uniformly clear");
        return ExitCode::FAILURE;
    }

    let image = match renderer.render_mesh(
        &synthetic_triangle(),
        Mat4::IDENTITY,
        [1.0, 1.0, 1.0, 1.0],
        256,
        256,
    ) {
        Ok(image) => image,
        Err(error) => {
            eprintln!("render_probe: triangle render failed: {error}");
            return ExitCode::FAILURE;
        }
    };

    if let Err(error) = std::fs::write(output_path, image.to_ppm_bytes()) {
        eprintln!("render_probe: writing {output_path} failed: {error}");
        return ExitCode::FAILURE;
    }

    let non_clear = image.non_clear_pixel_count(clear);
    let center = image.pixel(128, 128);
    println!(
        "render_probe: wrote {output_path} ({}x{}) non_clear_pixels={non_clear} clear={clear:?} center={center:?}",
        image.width, image.height
    );
    if non_clear == 0 || center == Some(clear) {
        eprintln!("render_probe: triangle did not draw over the clear color");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [] => run(DEFAULT_OUTPUT),
        [arg] if arg == "--help" || arg == "-h" => {
            println!("{USAGE}");
            ExitCode::SUCCESS
        }
        [path] => run(path),
        _ => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}
