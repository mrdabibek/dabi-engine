//! Integration + unit tests for GPU instancing, CPU frustum culling and
//! automatic LOD selection (`LodChain` / `InstancedSet` /
//! `cull_and_bucket` / `render_instanced_offscreen`).
//!
//! The LOD selection, chain validation, cull/bucket correctness and
//! determinism tests are pure CPU and always run without an adapter.
//! GPU tests follow the crate's adapter-gated pattern: when
//! `dabi_platform::request_headless_device` returns
//! `PlatformError::NoAdapter` they print a skip message and return; any
//! other device-request error is a real failure.
//!
//! Pixel expectations: the instanced shader uses the same fixed
//! lambert-lite directional term as the crate's lambert shader
//! (`diffuse = max(dot(n, normalize(0.3, 0.7, 0.6)), 0.25)`) multiplied
//! by the per-instance linear tint, written to an `Rgba8UnormSrgb`
//! target. For a `+Z` quad facing the camera, `diffuse` is about `0.619`
//! (sRGB-encoded to about `206`), so a pure red tint produces pixels
//! with `R ≈ 206`, `G = B = 0`; pure green/blue similarly light one
//! channel only. Measured counts/stats for each GPU test are printed
//! via `eprintln!`.

#![forbid(unsafe_code)]

use std::sync::Arc;

use dabi_asset_types::MeshData;
use dabi_math::{Mat4, Transform3, Vec3, perspective_rh};
use dabi_platform::{GpuDevice, PlatformError};
use dabi_render::{
    INSTANCED_WGSL, Instance, InstancedSet, LodChain, LodLevel, MAX_LOD_LEVELS, RenderError,
    RenderStats, RenderedImage, cull_and_bucket, render_instanced_offscreen, select_lod,
};

const WIDTH: u32 = 64;
const HEIGHT: u32 = 64;

/// 10x10 grid column/row coordinates for the 100-instance GPU test.
/// The first column sits at x = -3.0, well outside the left frustum
/// plane (~-2.071 at z = 0), so 90 of 100 instances are visible.
const GRID_X: [f32; 10] = [-3.0, -1.6, -1.2, -0.8, -0.4, 0.0, 0.4, 0.8, 1.2, 1.6];
const GRID_Y: [f32; 10] = [-1.8, -1.4, -1.0, -0.6, -0.2, 0.2, 0.6, 1.0, 1.4, 1.8];

// ---------------------------------------------------------------------
// Fixtures / helpers
// ---------------------------------------------------------------------

fn quad_mesh_bounds(name: &str, min: [f32; 3], max: [f32; 3]) -> MeshData {
    MeshData {
        name: name.to_owned(),
        positions: vec![
            [min[0], min[1], 0.0],
            [max[0], min[1], 0.0],
            [max[0], max[1], 0.0],
            [min[0], max[1], 0.0],
        ],
        normals: vec![[0.0, 0.0, 1.0]; 4],
        indices: vec![0, 1, 2, 0, 2, 3],
        bounds_min: min,
        bounds_max: max,
        uvs: Vec::new(),
        material: None,
        joint_indices: Vec::new(),
        joint_weights: Vec::new(),
    }
}

/// Front-facing square in the `z = 0` plane spanning `[-half, half]` on
/// X/Y with normals `+Z` (toward a camera on `+Z`).
fn quad_mesh(name: &str, half: f32) -> MeshData {
    quad_mesh_bounds(name, [-half, -half, 0.0], [half, half, 0.0])
}

fn lod_level(max_distance: f32, half: f32) -> LodLevel {
    LodLevel::new(max_distance, quad_mesh("lod mesh", half))
}

fn single_level_chain(mesh: MeshData) -> LodChain {
    LodChain::new(vec![LodLevel::new(100.0, mesh)]).expect("valid single-level chain")
}

/// Camera at `(0, 0, 5)` looking at the origin, 45 degree vertical FOV,
/// aspect 1, near/far `0.1..10.0` (`perspective_rh`, matching the
/// clustered tests).
fn camera() -> (Mat4, Vec3) {
    let eye = Vec3::new(0.0, 0.0, 5.0);
    let view = Transform3::looking_at(eye, Vec3::ZERO, Vec3::Y)
        .to_matrix()
        .inverse();
    let proj = perspective_rh(45.0_f32.to_radians(), 1.0, 0.1, 10.0);
    (proj * view, eye)
}

fn translate(x: f32, y: f32, z: f32) -> Mat4 {
    Mat4::from_translation(Vec3::new(x, y, z))
}

/// Projects a world point to a pixel in a `width`x`height` image under
/// `view_proj` (NDC y-up -> pixel row 0 at the top).
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
fn project_pixel(view_proj: &Mat4, point: [f32; 3], width: u32, height: u32) -> (u32, u32) {
    let clip = *view_proj * Vec3::from_array(point).extend(1.0);
    assert!(clip.w > 0.0, "sample point {point:?} must be in front");
    let ndc = clip.truncate() / clip.w;
    let x = (((ndc.x * 0.5 + 0.5) * width as f32).clamp(0.0, (width - 1) as f32)) as u32;
    let y = (((0.5 - ndc.y * 0.5) * height as f32).clamp(0.0, (height - 1) as f32)) as u32;
    (x, y)
}

/// Counts pixels that are close to a pure red/green/blue tint (one
/// channel strongly lit, the other two at zero; the dark-blue clear is
/// never counted because its R/G channels are non-zero).
fn tint_channel_counts(image: &RenderedImage) -> (usize, usize, usize) {
    let mut red = 0_usize;
    let mut green = 0_usize;
    let mut blue = 0_usize;
    for pixel in image.rgba.as_chunks::<4>().0 {
        let [r, g, b, _a] = *pixel;
        if r > 128 && g < 8 && b < 8 {
            red += 1;
        }
        if g > 128 && r < 8 && b < 8 {
            green += 1;
        }
        if b > 128 && r < 8 && g < 8 {
            blue += 1;
        }
    }
    (red, green, blue)
}

/// `None` means "no adapter on this machine; skip the GPU tests".
fn request_gpu() -> Option<GpuDevice> {
    match pollster::block_on(dabi_platform::request_headless_device()) {
        Ok(device) => Some(device),
        Err(PlatformError::NoAdapter) => {
            eprintln!("skipping GPU instancing test: no adapter available");
            None
        }
        Err(error) => panic!("headless device request failed unexpectedly: {error}"),
    }
}

/// Calls [`render_instanced_offscreen`]; if the error looks like a
/// device-loss failure it retries exactly once and logs the retry.
fn render_with_retry(
    gpu: &GpuDevice,
    set: &InstancedSet,
    view_proj: Mat4,
    camera_pos: [f32; 3],
    width: u32,
    height: u32,
) -> Result<(RenderedImage, RenderStats), RenderError> {
    match render_instanced_offscreen(
        gpu.device(),
        gpu.queue(),
        set,
        view_proj,
        camera_pos,
        width,
        height,
    ) {
        Ok(result) => Ok(result),
        Err(error) if error.to_string().to_ascii_lowercase().contains("lost") => {
            eprintln!("GPU device lost during instanced render ({error}); retrying once");
            render_instanced_offscreen(
                gpu.device(),
                gpu.queue(),
                set,
                view_proj,
                camera_pos,
                width,
                height,
            )
        }
        Err(error) => Err(error),
    }
}

/// Learns the GPU's exact clear bytes for this target via an empty
/// instanced set (also verifies the empty-set stats shape).
fn render_clear_pixel(gpu: &GpuDevice, chain: &LodChain, view_proj: Mat4, eye: Vec3) -> [u8; 4] {
    let set = InstancedSet::new(chain.clone(), Vec::new());
    let (image, stats) = render_with_retry(gpu, &set, view_proj, eye.to_array(), WIDTH, HEIGHT)
        .expect("empty instanced clear render");
    assert_eq!(stats.instances_total, 0);
    assert_eq!(stats.instances_drawn, 0);
    assert_eq!(stats.draw_calls, 0);
    image.pixel(0, 0).expect("clear pixel (0, 0)")
}

// ---------------------------------------------------------------------
// Pure CPU tests: LOD chain construction, validation, selection
// ---------------------------------------------------------------------

#[test]
fn lod_chain_accepts_one_to_max_levels_and_unions_bounds() {
    assert_eq!(MAX_LOD_LEVELS, 4);

    let single = LodChain::new(vec![LodLevel::new(5.0, quad_mesh("one", 0.5))]).expect("1 level");
    assert_eq!(single.len(), 1);
    assert!(!single.is_empty());
    assert_eq!(single.levels().len(), 1);
    assert_eq!(single.levels()[0].max_distance, 5.0);
    assert_eq!(single.levels()[0].mesh.indices, vec![0, 1, 2, 0, 2, 3]);
    assert_eq!(single.local_bounds(), ([-0.5, -0.5, 0.0], [0.5, 0.5, 0.0]));

    // Public fields accept an explicit Arc too.
    let levels = vec![
        LodLevel {
            max_distance: 1.0,
            mesh: Arc::new(quad_mesh_bounds("a", [-1.0, -1.0, 0.0], [1.0, 1.0, 0.0])),
        },
        LodLevel::new(
            2.0,
            quad_mesh_bounds("b", [1.0, -1.0, 0.0], [3.0, 1.0, 0.0]),
        ),
        LodLevel::new(3.0, quad_mesh("c", 0.25)),
        LodLevel::new(4.0, quad_mesh("d", 0.25)),
    ];
    let four = LodChain::new(levels).expect("4 levels");
    assert_eq!(four.len(), 4);
    assert_eq!(four.levels().len(), 4);
    assert_eq!(four.local_bounds(), ([-1.0, -1.0, 0.0], [3.0, 1.0, 0.0]));
    let center = four.local_center();
    assert!((center.x - 1.0).abs() < 1e-6, "union center x: {center}");
    assert!(center.y.abs() < 1e-6, "union center y: {center}");
    assert!(center.z.abs() < 1e-6, "union center z: {center}");
    assert!(four.validate().is_ok());
}

#[test]
fn lod_chain_rejects_invalid_level_counts() {
    let empty = LodChain::new(Vec::new());
    assert!(
        matches!(empty, Err(RenderError::InvalidInstancing(_))),
        "empty chain must be rejected, got {empty:?}"
    );

    let too_many: Vec<LodLevel> = (0..=MAX_LOD_LEVELS)
        .map(|index| {
            #[allow(clippy::cast_precision_loss)]
            let max_distance = index as f32 + 1.0;
            lod_level(max_distance, 0.25)
        })
        .collect();
    assert_eq!(too_many.len(), MAX_LOD_LEVELS + 1);
    let result = LodChain::new(too_many);
    assert!(
        matches!(result, Err(RenderError::InvalidInstancing(_))),
        "5 levels must be rejected, got {result:?}"
    );
}

#[test]
fn lod_chain_rejects_invalid_max_distances() {
    for bad in [0.0_f32, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let result = LodChain::new(vec![LodLevel::new(bad, quad_mesh("bad", 0.5))]);
        assert!(
            matches!(result, Err(RenderError::InvalidInstancing(_))),
            "max_distance {bad} must be rejected, got {result:?}"
        );
    }

    for (first, second) in [(5.0_f32, 5.0_f32), (5.0, 4.0)] {
        let result = LodChain::new(vec![lod_level(first, 0.25), lod_level(second, 0.25)]);
        assert!(
            matches!(result, Err(RenderError::InvalidInstancing(_))),
            "non-increasing [{first}, {second}] must be rejected, got {result:?}"
        );
    }

    assert!(LodChain::new(vec![lod_level(5.0, 0.25), lod_level(5.001, 0.25)]).is_ok());
}

#[test]
fn lod_chain_rejects_invalid_lod_meshes() {
    // Empty mesh (no positions / no indices).
    let result = LodChain::new(vec![LodLevel::new(5.0, MeshData::default())]);
    assert!(
        matches!(result, Err(RenderError::InvalidInstancing(_))),
        "empty mesh must be rejected, got {result:?}"
    );

    let mut no_indices = quad_mesh("no indices", 0.5);
    no_indices.indices.clear();
    let result = LodChain::new(vec![LodLevel::new(5.0, no_indices)]);
    assert!(
        matches!(result, Err(RenderError::InvalidInstancing(_))),
        "mesh without indices must be rejected, got {result:?}"
    );

    let mut nan_bounds = quad_mesh("nan bounds", 0.5);
    nan_bounds.bounds_max[0] = f32::NAN;
    let result = LodChain::new(vec![LodLevel::new(5.0, nan_bounds)]);
    assert!(
        matches!(result, Err(RenderError::InvalidInstancing(_))),
        "NaN bounds must be rejected, got {result:?}"
    );

    let mut infinite_bounds = quad_mesh("inf bounds", 0.5);
    infinite_bounds.bounds_min[2] = f32::NEG_INFINITY;
    let result = LodChain::new(vec![LodLevel::new(5.0, infinite_bounds)]);
    assert!(
        matches!(result, Err(RenderError::InvalidInstancing(_))),
        "infinite bounds must be rejected, got {result:?}"
    );

    let mut inverted_bounds = quad_mesh("inverted bounds", 0.5);
    inverted_bounds.bounds_min[1] = 1.0;
    inverted_bounds.bounds_max[1] = -1.0;
    let result = LodChain::new(vec![LodLevel::new(5.0, inverted_bounds)]);
    assert!(
        matches!(result, Err(RenderError::InvalidInstancing(_))),
        "inverted bounds must be rejected, got {result:?}"
    );

    // Structurally malformed meshes surface as InvalidMesh.
    let mut partial_triangle = quad_mesh("partial index triple", 0.5);
    partial_triangle.indices = vec![0, 1];
    let result = LodChain::new(vec![LodLevel::new(5.0, partial_triangle)]);
    assert!(
        matches!(result, Err(RenderError::InvalidMesh(_))),
        "partial index triple must be rejected as InvalidMesh, got {result:?}"
    );

    let mut nan_position = quad_mesh("nan position", 0.5);
    nan_position.positions[0][0] = f32::NAN;
    let result = LodChain::new(vec![LodLevel::new(5.0, nan_position)]);
    assert!(
        matches!(result, Err(RenderError::InvalidMesh(_))),
        "NaN position must be rejected as InvalidMesh, got {result:?}"
    );
}

#[test]
fn select_lod_pins_boundaries_and_special_values() {
    let chain = LodChain::new(vec![
        lod_level(5.0, 0.2),
        lod_level(10.0, 0.2),
        lod_level(20.0, 0.2),
    ])
    .expect("valid 3-level chain");

    let cases: [(f32, usize); 14] = [
        (0.0, 0),
        (-1.0, 0),
        (f32::NAN, 0),
        (f32::NEG_INFINITY, 0),
        (0.0001, 0),
        (4.9999, 0),
        (5.0, 0), // equality selects this level
        (5.0001, 1),
        (9.9999, 1),
        (10.0, 1), // equality selects this level
        (10.0001, 2),
        (20.0, 2),    // equality selects the last level
        (20.0001, 2), // beyond last -> last
        (f32::INFINITY, 2),
    ];
    for (distance, expected) in cases {
        assert_eq!(
            chain.select_lod(distance),
            expected,
            "chain.select_lod({distance})"
        );
        assert_eq!(
            select_lod(&chain, distance),
            expected,
            "select_lod(&chain, {distance})"
        );
    }

    let one = LodChain::new(vec![lod_level(5.0, 0.2)]).expect("1-level chain");
    for distance in [0.0_f32, -3.0, f32::NAN, 5.0, 100.0, f32::INFINITY] {
        assert_eq!(select_lod(&one, distance), 0, "single-level {distance}");
    }
}

#[test]
fn instance_defaults_and_instanced_set_validation() {
    let default = Instance::default();
    assert_eq!(default.transform, Mat4::IDENTITY);
    assert_eq!(default.tint, [1.0, 1.0, 1.0, 1.0]);

    let chain = single_level_chain(quad_mesh("validate quad", 0.5));
    let valid = InstancedSet::new(chain.clone(), vec![default]);
    assert!(valid.validate().is_ok());

    let mut bad_transform = Mat4::IDENTITY;
    bad_transform.w_axis.x = f32::NAN;
    let set = InstancedSet::new(chain.clone(), vec![Instance::new(bad_transform, [1.0; 4])]);
    assert!(
        matches!(set.validate(), Err(RenderError::InvalidInstancing(_))),
        "non-finite transform must fail validation"
    );

    for bad_tint in [
        [f32::NAN, 1.0, 1.0, 1.0],
        [1.0, f32::INFINITY, 1.0, 1.0],
        [1.0, 1.0, f32::NEG_INFINITY, 1.0],
    ] {
        let set = InstancedSet::new(chain.clone(), vec![Instance::new(Mat4::IDENTITY, bad_tint)]);
        assert!(
            matches!(set.validate(), Err(RenderError::InvalidInstancing(_))),
            "non-finite tint {bad_tint:?} must fail validation"
        );
    }

    // The error Display for the new variant is informative (mirrors the
    // crate's error-display expectations).
    let text = RenderError::InvalidInstancing("bad input").to_string();
    assert!(text.contains("bad input"), "unexpected display: {text}");
}

// ---------------------------------------------------------------------
// Pure CPU tests: frustum culling + LOD bucketing
// ---------------------------------------------------------------------

#[test]
fn cull_identity_instance_at_origin_is_visible() {
    let (view_proj, eye) = camera();
    let chain = single_level_chain(quad_mesh("origin quad", 0.5));
    let set = InstancedSet::new(chain.clone(), vec![Instance::default()]);
    let culled = cull_and_bucket(&set, &view_proj, eye.to_array());

    assert_eq!(culled.buckets.len(), 1);
    assert_eq!(culled.instances_total, 1);
    assert_eq!(culled.instances_visible, 1);
    assert!(!culled.is_empty());
    assert_eq!(culled.bucket(0), Some(&[Instance::default()][..]));
    assert_eq!(culled.bucket(1), None);
    assert_eq!(culled.buckets[0].len(), 1);
}

#[test]
fn cull_instance_behind_camera_is_culled() {
    let (view_proj, eye) = camera();
    let chain = single_level_chain(quad_mesh("behind quad", 0.5));
    let instance = Instance::new(translate(0.0, 0.0, 10.0), [1.0; 4]);
    let set = InstancedSet::new(chain, vec![instance]);
    let culled = cull_and_bucket(&set, &view_proj, eye.to_array());

    assert_eq!(culled.instances_total, 1);
    assert_eq!(culled.instances_visible, 0);
    assert!(culled.is_empty());
    assert_eq!(culled.buckets, vec![Vec::<Instance>::new()]);
}

#[test]
fn cull_instance_beyond_far_plane_is_culled() {
    let (view_proj, eye) = camera();
    // Camera at z = 5 looks toward -Z; world z = -20 is 25 m away,
    // well beyond the far plane at 10 m.
    let chain = single_level_chain(quad_mesh("far quad", 0.5));
    let instance = Instance::new(translate(0.0, 0.0, -20.0), [1.0; 4]);
    let set = InstancedSet::new(chain, vec![instance]);
    let culled = cull_and_bucket(&set, &view_proj, eye.to_array());

    assert_eq!(culled.instances_total, 1);
    assert_eq!(culled.instances_visible, 0);
    assert!(culled.is_empty());
}

#[test]
fn cull_side_planes_cull_all_four_directions() {
    let (view_proj, eye) = camera();
    let chain = single_level_chain(quad_mesh("side quad", 0.2));
    let offsets = [
        (-10.0_f32, 0.0_f32, 0.0_f32),
        (10.0, 0.0, 0.0),
        (0.0, 10.0, 0.0),
        (0.0, -10.0, 0.0),
    ];
    for (x, y, z) in offsets {
        let set = InstancedSet::new(
            chain.clone(),
            vec![Instance::new(translate(x, y, z), [1.0; 4])],
        );
        let culled = cull_and_bucket(&set, &view_proj, eye.to_array());
        assert_eq!(
            culled.instances_visible, 0,
            "instance at ({x}, {y}, {z}) must be culled by a side plane"
        );
    }

    // Just inside the frustum edge stays visible.
    let set = InstancedSet::new(
        chain,
        vec![Instance::new(translate(1.9, 0.0, 0.0), [1.0; 4])],
    );
    let culled = cull_and_bucket(&set, &view_proj, eye.to_array());
    assert_eq!(culled.instances_visible, 1);
}

#[test]
fn cull_partially_visible_large_object_is_kept_conservatively() {
    let (view_proj, eye) = camera();

    // Huge quad covering the camera frustum on every side: corners are
    // outside the side planes individually but no single plane has all
    // eight corners outside.
    let huge_chain = single_level_chain(quad_mesh("huge quad", 100.0));
    let set = InstancedSet::new(huge_chain, vec![Instance::default()]);
    let culled = cull_and_bucket(&set, &view_proj, eye.to_array());
    assert_eq!(
        culled.instances_visible, 1,
        "huge object spanning the frustum must be kept"
    );

    // Small object straddling the right frustum plane (visible half
    // width at z = 0 is about 2.071).
    let chain = single_level_chain(quad_mesh("straddle quad", 0.5));
    let straddling = Instance::new(translate(2.3, 0.0, 0.0), [1.0; 4]);
    let set = InstancedSet::new(chain.clone(), vec![straddling]);
    let culled = cull_and_bucket(&set, &view_proj, eye.to_array());
    assert_eq!(
        culled.instances_visible, 1,
        "box straddling a side plane must be kept conservatively"
    );

    // Entirely past the right plane is culled.
    let outside = Instance::new(translate(3.0, 0.0, 0.0), [1.0; 4]);
    let set = InstancedSet::new(chain, vec![outside]);
    let culled = cull_and_bucket(&set, &view_proj, eye.to_array());
    assert_eq!(culled.instances_visible, 0);
}

#[test]
fn cull_uses_transformed_mesh_bounds() {
    let (view_proj, eye) = camera();
    let chain = single_level_chain(quad_mesh("scaled quad", 0.5));

    // Untransformed-scale instance at x = 3 spans [2.5, 3.5] on X,
    // entirely right of the frustum (visible edge ~2.071).
    let unscaled = Instance::new(translate(3.0, 0.0, 0.0), [1.0; 4]);
    let set = InstancedSet::new(chain.clone(), vec![unscaled]);
    let culled = cull_and_bucket(&set, &view_proj, eye.to_array());
    assert_eq!(culled.instances_visible, 0);

    // Scaling X by 5 expands the transformed bounds to [0.5, 5.5],
    // which straddles the right frustum plane -> kept.
    let scaled_transform = Mat4::from_translation(Vec3::new(3.0, 0.0, 0.0))
        * Mat4::from_scale(Vec3::new(5.0, 1.0, 1.0));
    let scaled = Instance::new(scaled_transform, [1.0; 4]);
    let set = InstancedSet::new(chain, vec![scaled]);
    let culled = cull_and_bucket(&set, &view_proj, eye.to_array());
    assert_eq!(
        culled.instances_visible, 1,
        "the transformed AABB straddles the frustum edge and must be kept"
    );
}

#[test]
fn cull_lod_buckets_follow_distance_boundaries() {
    let (view_proj, eye) = camera();
    let chain = LodChain::new(vec![
        lod_level(6.0, 0.2),
        lod_level(8.0, 0.2),
        lod_level(10.0, 0.2),
    ])
    .expect("valid 3-level chain");

    // Camera at z = 5: distances are 5 - z.
    let instances = vec![
        // distance 5.0 -> level 0
        Instance::new(translate(0.0, 0.0, 0.0), [1.0, 0.0, 0.0, 1.0]),
        // distance 6.0 exactly (boundary) -> level 0
        Instance::new(translate(0.0, 0.0, -1.0), [0.9, 0.1, 0.0, 1.0]),
        // distance 6.001 -> level 1
        Instance::new(translate(0.0, 0.0, -1.001), [0.0, 0.9, 0.1, 1.0]),
        // distance 8.0 exactly (boundary) -> level 1
        Instance::new(translate(0.0, 0.0, -3.0), [0.0, 0.1, 0.9, 1.0]),
        // distance 8.001 -> level 2
        Instance::new(translate(0.0, 0.0, -3.001), [0.1, 0.0, 0.9, 1.0]),
        // distance 9.0 -> level 2
        Instance::new(translate(0.0, 0.0, -4.0), [0.9, 0.0, 0.1, 1.0]),
    ];
    let set = InstancedSet::new(chain, instances);
    let culled = cull_and_bucket(&set, &view_proj, eye.to_array());

    assert_eq!(culled.instances_total, 6);
    assert_eq!(culled.instances_visible, 6);
    assert_eq!(culled.buckets.len(), 3);
    assert_eq!(culled.buckets[0].len(), 2, "boundary at 6.0 stays level 0");
    assert_eq!(culled.buckets[1].len(), 2, "boundary at 8.0 stays level 1");
    assert_eq!(
        culled.buckets[2].len(),
        2,
        "distances beyond 8.0 use level 2"
    );

    assert_eq!(culled.buckets[0][0].tint, [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(culled.buckets[0][1].tint, [0.9, 0.1, 0.0, 1.0]);
    assert_eq!(culled.buckets[1][0].tint, [0.0, 0.9, 0.1, 1.0]);
    assert_eq!(culled.buckets[1][1].tint, [0.0, 0.1, 0.9, 1.0]);
    assert_eq!(culled.buckets[2][0].tint, [0.1, 0.0, 0.9, 1.0]);
    assert_eq!(culled.buckets[2][1].tint, [0.9, 0.0, 0.1, 1.0]);
}

#[test]
fn cull_lod_distance_uses_union_bounds_center() {
    let (view_proj, eye) = camera();
    // Level 0 mesh bounds centered at local x = 2; level 1 centered at
    // the origin. Union bounds span x in [-0.5, 2.5], so the union
    // center is x = 1. From camera (0, 0, 5) the distance to (1, 0, 0)
    // is sqrt(26) ~= 5.099 > 5.05, selecting level 1; an origin-based
    // rule would measure 5.0 <= 5.05 and wrongly pick level 0.
    let chain = LodChain::new(vec![
        LodLevel::new(
            5.05,
            quad_mesh_bounds("shifted lod0", [1.5, -0.5, 0.0], [2.5, 0.5, 0.0]),
        ),
        LodLevel::new(20.0, quad_mesh("centered lod1", 0.5)),
    ])
    .expect("valid shifted chain");
    let center = chain.local_center();
    assert!((center.x - 1.0).abs() < 1e-6, "union center x: {center}");

    let set = InstancedSet::new(chain, vec![Instance::default()]);
    let culled = cull_and_bucket(&set, &view_proj, eye.to_array());
    assert_eq!(culled.instances_visible, 1);
    assert_eq!(culled.buckets[0].len(), 0);
    assert_eq!(culled.buckets[1].len(), 1);
}

#[test]
fn cull_and_bucket_empty_instances_returns_empty_buckets() {
    let (view_proj, eye) = camera();
    let chain = LodChain::new(vec![lod_level(6.0, 0.3), lod_level(20.0, 0.6)]).unwrap();
    let set = InstancedSet::new(chain, Vec::new());
    let culled = cull_and_bucket(&set, &view_proj, eye.to_array());

    assert_eq!(culled.instances_total, 0);
    assert_eq!(culled.instances_visible, 0);
    assert!(culled.is_empty());
    assert_eq!(culled.buckets.len(), 2);
    assert_eq!(culled.buckets[0].len(), 0);
    assert_eq!(culled.buckets[1].len(), 0);
}

#[test]
fn cull_and_bucket_is_deterministic_and_preserves_order() {
    let (view_proj, eye) = camera();
    let chain = LodChain::new(vec![lod_level(6.0, 0.3), lod_level(100.0, 0.6)]).unwrap();
    let set = InstancedSet::new(
        chain,
        vec![
            Instance::new(translate(0.5, 0.0, 0.0), [1.0, 0.0, 0.0, 1.0]),
            Instance::new(translate(-0.5, 0.5, 0.0), [0.0, 1.0, 0.0, 1.0]),
            Instance::new(translate(0.0, 0.0, -2.0), [0.0, 0.0, 1.0, 1.0]),
            Instance::new(translate(0.0, 0.0, 10.0), [1.0, 1.0, 0.0, 1.0]),
            Instance::new(translate(10.0, 0.0, 0.0), [1.0, 0.0, 1.0, 1.0]),
        ],
    );

    let first = cull_and_bucket(&set, &view_proj, eye.to_array());
    let second = cull_and_bucket(&set, &view_proj, eye.to_array());
    assert_eq!(first, second, "pure cull/bucket must be deterministic");
    assert_eq!(first.instances_total, 5);
    assert_eq!(first.instances_visible, 3);
    assert_eq!(first.buckets[0].len(), 2);
    assert_eq!(first.buckets[1].len(), 1);
    assert_eq!(first.buckets[0][0].tint, [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(first.buckets[0][1].tint, [0.0, 1.0, 0.0, 1.0]);
    assert_eq!(first.buckets[1][0].tint, [0.0, 0.0, 1.0, 1.0]);
}

#[test]
fn instanced_wgsl_declares_instance_attributes_and_lighting() {
    assert!(INSTANCED_WGSL.contains("struct Uniforms"));
    assert!(INSTANCED_WGSL.contains("view_proj: mat4x4<f32>"));
    assert!(INSTANCED_WGSL.contains("@location(0) position: vec3<f32>"));
    assert!(INSTANCED_WGSL.contains("@location(1) normal: vec3<f32>"));
    assert!(INSTANCED_WGSL.contains("@location(2) model_0: vec4<f32>"));
    assert!(INSTANCED_WGSL.contains("@location(3) model_1: vec4<f32>"));
    assert!(INSTANCED_WGSL.contains("@location(4) model_2: vec4<f32>"));
    assert!(INSTANCED_WGSL.contains("@location(5) model_3: vec4<f32>"));
    assert!(INSTANCED_WGSL.contains("@location(6) tint: vec4<f32>"));
    assert!(INSTANCED_WGSL.contains("mat4x4<f32>(input.model_0"));
    assert!(INSTANCED_WGSL.contains("let light_dir = normalize(vec3<f32>(0.3, 0.7, 0.6));"));
    assert!(INSTANCED_WGSL.contains("max(dot(n, light_dir), 0.25)"));
}

// ---------------------------------------------------------------------
// GPU tests (adapter-gated)
// ---------------------------------------------------------------------

#[test]
fn gpu_three_instances_cull_behind_camera_and_apply_tints() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    let (view_proj, eye) = camera();
    let chain = single_level_chain(quad_mesh("instance quad", 0.5));
    let clear = render_clear_pixel(&gpu, &chain, view_proj, eye);

    let set = InstancedSet::new(
        chain,
        vec![
            // Left, red tint.
            Instance::new(translate(-1.2, 0.0, 0.0), [1.0, 0.0, 0.0, 1.0]),
            // Right, green tint.
            Instance::new(translate(1.2, 0.0, 0.0), [0.0, 1.0, 0.0, 1.0]),
            // Behind the camera (camera is at z = 5 looking -Z), blue.
            Instance::new(translate(0.0, 0.0, 10.0), [0.0, 0.0, 1.0, 1.0]),
        ],
    );
    let (image, stats) = render_with_retry(&gpu, &set, view_proj, eye.to_array(), WIDTH, HEIGHT)
        .expect("three-instance render");
    eprintln!("3-instance stats: {stats:?}");

    assert_eq!(stats.instances_total, 3);
    assert_eq!(stats.instances_drawn, 2);
    assert_eq!(stats.per_lod_drawn, vec![2]);
    assert_eq!(stats.draw_calls, 1);

    let (red, green, blue) = tint_channel_counts(&image);
    eprintln!("3-instance tint pixels: red={red} green={green} blue={blue}");
    assert!(red > 0, "left red-tinted instance must draw red pixels");
    assert!(
        green > 0,
        "right green-tinted instance must draw green pixels"
    );
    assert_eq!(
        blue, 0,
        "behind-camera blue-tinted instance must not draw any pixel"
    );

    let width_usize = usize::try_from(WIDTH).expect("width fits usize");
    let half_width = width_usize / 2;
    let mut red_left = 0_usize;
    let mut red_right = 0_usize;
    let mut green_left = 0_usize;
    let mut green_right = 0_usize;
    for (index, pixel) in image.rgba.as_chunks::<4>().0.iter().enumerate() {
        let [r, g, b, _a] = *pixel;
        let x = index % width_usize;
        if r > 128 && g < 8 && b < 8 {
            if x < half_width {
                red_left += 1;
            } else {
                red_right += 1;
            }
        }
        if g > 128 && r < 8 && b < 8 {
            if x < half_width {
                green_left += 1;
            } else {
                green_right += 1;
            }
        }
    }
    assert_eq!(red_right, 0, "red instance appears only in the left half");
    assert_eq!(
        green_left, 0,
        "green instance appears only in the right half"
    );
    assert!(red_left > 0 && green_right > 0);
    assert_eq!(image.pixel(0, 0), Some(clear), "corner stays clear");
    assert_eq!(
        image.pixel(WIDTH / 2, HEIGHT / 2),
        Some(clear),
        "gap between left and right instances stays clear"
    );
}

#[test]
fn gpu_per_instance_tint_changes_pixels() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    let (view_proj, eye) = camera();
    let chain = single_level_chain(quad_mesh("tint quad", 0.5));
    let left_transform = translate(-1.2, 0.0, 0.0);
    let right_transform = translate(1.2, 0.0, 0.0);

    let colored = InstancedSet::new(
        chain.clone(),
        vec![
            Instance::new(left_transform, [1.0, 0.0, 0.0, 1.0]),
            Instance::new(right_transform, [0.0, 1.0, 0.0, 1.0]),
        ],
    );
    let white = InstancedSet::new(
        chain,
        vec![
            Instance::new(left_transform, [1.0, 1.0, 1.0, 1.0]),
            Instance::new(right_transform, [1.0, 1.0, 1.0, 1.0]),
        ],
    );

    let (colored_image, colored_stats) =
        render_with_retry(&gpu, &colored, view_proj, eye.to_array(), WIDTH, HEIGHT)
            .expect("colored tint render");
    let (white_image, white_stats) =
        render_with_retry(&gpu, &white, view_proj, eye.to_array(), WIDTH, HEIGHT)
            .expect("white tint render");
    assert_eq!(colored_stats.per_lod_drawn, vec![2]);
    assert_eq!(white_stats.per_lod_drawn, vec![2]);

    let (left_x, left_y) = project_pixel(&view_proj, [-1.2, 0.0, 0.0], WIDTH, HEIGHT);
    let (right_x, right_y) = project_pixel(&view_proj, [1.2, 0.0, 0.0], WIDTH, HEIGHT);
    let left_colored = colored_image.pixel(left_x, left_y).expect("left pixel");
    let right_colored = colored_image.pixel(right_x, right_y).expect("right pixel");
    let left_white = white_image.pixel(left_x, left_y).expect("left pixel");
    let right_white = white_image.pixel(right_x, right_y).expect("right pixel");
    eprintln!(
        "tint pixels: colored left={left_colored:?} right={right_colored:?}; \
         white left={left_white:?} right={right_white:?}"
    );

    assert!(
        left_colored[0] > 180 && left_colored[1] < 8 && left_colored[2] < 8,
        "left instance must be red: {left_colored:?}"
    );
    assert!(
        right_colored[1] > 180 && right_colored[0] < 8 && right_colored[2] < 8,
        "right instance must be green: {right_colored:?}"
    );
    assert!(
        left_white[0] > 180 && left_white[1] > 180 && left_white[2] > 180,
        "white-tinted left instance must light all channels: {left_white:?}"
    );
    assert!(
        right_white[0] > 180 && right_white[1] > 180 && right_white[2] > 180,
        "white-tinted right instance must light all channels: {right_white:?}"
    );
    assert_ne!(left_colored, left_white);
    assert_ne!(right_colored, right_white);
}

#[test]
fn gpu_lod_selection_switches_geometry_and_reports_buckets() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    let (view_proj, eye) = camera();
    // Level 0 (distance <= 6): small quad (half 0.3). Level 1: larger
    // quad (half 1.0), so pixel coverage proves which mesh was drawn.
    let chain = LodChain::new(vec![
        LodLevel::new(6.0, quad_mesh("lod0 small", 0.3)),
        LodLevel::new(100.0, quad_mesh("lod1 large", 1.0)),
    ])
    .expect("valid 2-level chain");
    let clear = render_clear_pixel(&gpu, &chain, view_proj, eye);
    let white = [1.0, 1.0, 1.0, 1.0];

    // Near instance at origin: distance 5.0 <= 6.0 -> LOD 0.
    let near_set = InstancedSet::new(chain.clone(), vec![Instance::new(Mat4::IDENTITY, white)]);
    let (near_image, near_stats) =
        render_with_retry(&gpu, &near_set, view_proj, eye.to_array(), WIDTH, HEIGHT)
            .expect("near LOD render");
    let near_pixels = near_image.non_clear_pixel_count(clear);
    eprintln!("near LOD0 stats: {near_stats:?}, non-clear pixels={near_pixels}");
    assert_eq!(near_stats.instances_total, 1);
    assert_eq!(near_stats.instances_drawn, 1);
    assert_eq!(near_stats.per_lod_drawn, vec![1, 0]);
    assert_eq!(near_stats.draw_calls, 1);
    assert!(near_pixels > 0, "near LOD0 mesh must cover pixels");

    // Far instance at z = -2: distance 7.0 > 6.0 -> LOD 1.
    let far_set = InstancedSet::new(
        chain.clone(),
        vec![Instance::new(translate(0.0, 0.0, -2.0), white)],
    );
    let (far_image, far_stats) =
        render_with_retry(&gpu, &far_set, view_proj, eye.to_array(), WIDTH, HEIGHT)
            .expect("far LOD render");
    let far_pixels = far_image.non_clear_pixel_count(clear);
    eprintln!("far LOD1 stats: {far_stats:?}, non-clear pixels={far_pixels}");
    assert_eq!(far_stats.instances_total, 1);
    assert_eq!(far_stats.instances_drawn, 1);
    assert_eq!(far_stats.per_lod_drawn, vec![0, 1]);
    assert_eq!(far_stats.draw_calls, 1);
    assert!(
        far_pixels > near_pixels * 2,
        "LOD1 larger mesh must cover much more than LOD0: near={near_pixels}, far={far_pixels}"
    );

    // Mixed set: one instance per LOD -> two instanced draw calls.
    let mixed_set = InstancedSet::new(
        chain,
        vec![
            Instance::new(translate(-1.0, 0.0, 0.0), [1.0, 0.0, 0.0, 1.0]),
            Instance::new(translate(1.0, 0.0, -2.0), [0.0, 1.0, 0.0, 1.0]),
        ],
    );
    let (mixed_image, mixed_stats) =
        render_with_retry(&gpu, &mixed_set, view_proj, eye.to_array(), WIDTH, HEIGHT)
            .expect("mixed LOD render");
    eprintln!("mixed LOD stats: {mixed_stats:?}");
    assert_eq!(mixed_stats.instances_total, 2);
    assert_eq!(mixed_stats.instances_drawn, 2);
    assert_eq!(mixed_stats.per_lod_drawn, vec![1, 1]);
    assert_eq!(mixed_stats.draw_calls, 2);
    let (red, green, _blue) = tint_channel_counts(&mixed_image);
    eprintln!("mixed LOD tint pixels: red={red} green={green}");
    assert!(
        red > 0 && green > 0,
        "near LOD0 red and far LOD1 green must both be drawn"
    );
}

#[test]
fn gpu_hundred_instance_grid_mostly_visible_matches_pure_cull() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    let (view_proj, eye) = camera();
    let chain = single_level_chain(quad_mesh("grid quad", 0.15));
    let clear = render_clear_pixel(&gpu, &chain, view_proj, eye);

    let mut instances = Vec::with_capacity(100);
    for &y in &GRID_Y {
        for &x in &GRID_X {
            instances.push(Instance::new(translate(x, y, 0.0), [1.0, 1.0, 1.0, 1.0]));
        }
    }
    assert_eq!(instances.len(), 100);
    let set = InstancedSet::new(chain, instances);

    let culled = cull_and_bucket(&set, &view_proj, eye.to_array());
    let expected_total = u32::try_from(culled.instances_total).expect("total fits u32");
    let expected_drawn = u32::try_from(culled.instances_visible).expect("drawn fits u32");
    let expected_per_lod: Vec<u32> = culled
        .buckets
        .iter()
        .map(|bucket| u32::try_from(bucket.len()).expect("bucket fits u32"))
        .collect();
    let expected_draw_calls =
        u32::try_from(culled.buckets.iter().filter(|b| !b.is_empty()).count())
            .expect("draw calls fit u32");
    assert_eq!(expected_total, 100);
    assert_eq!(expected_drawn, 90, "10 far-left column instances culled");
    assert_eq!(expected_per_lod, vec![90]);
    assert_eq!(expected_draw_calls, 1);

    let (image, stats) = render_with_retry(&gpu, &set, view_proj, eye.to_array(), WIDTH, HEIGHT)
        .expect("100-instance grid render");
    eprintln!("grid stats: {stats:?}");
    assert_eq!(stats.instances_total, expected_total);
    assert_eq!(stats.instances_drawn, expected_drawn);
    assert_eq!(stats.per_lod_drawn, expected_per_lod);
    assert_eq!(stats.draw_calls, expected_draw_calls);

    let non_clear = image.non_clear_pixel_count(clear);
    eprintln!("grid non-clear pixels: {non_clear}");
    assert!(
        non_clear > 1000,
        "90 visible small quads must cover a substantial pixel area, got {non_clear}"
    );
    // Sample the center of one visible grid instance (x = 0.0, y = 0.2).
    let (sample_x, sample_y) = project_pixel(&view_proj, [0.0, 0.2, 0.0], WIDTH, HEIGHT);
    assert_ne!(
        image.pixel(sample_x, sample_y),
        Some(clear),
        "visible grid instance must draw"
    );
}

#[test]
fn gpu_empty_instanced_set_renders_clear_with_zero_draw_calls() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    let (view_proj, eye) = camera();
    let chain = LodChain::new(vec![lod_level(6.0, 0.3), lod_level(100.0, 1.0)])
        .expect("valid 2-level chain");
    let set = InstancedSet::new(chain, Vec::new());
    let (image, stats) = render_with_retry(&gpu, &set, view_proj, eye.to_array(), WIDTH, HEIGHT)
        .expect("empty set render");
    eprintln!("empty set stats: {stats:?}");
    assert_eq!(stats.instances_total, 0);
    assert_eq!(stats.instances_drawn, 0);
    assert_eq!(stats.per_lod_drawn, vec![0, 0]);
    assert_eq!(stats.draw_calls, 0);

    let clear = image.pixel(0, 0).expect("corner pixel");
    assert_eq!(image.non_clear_pixel_count(clear), 0);
    for pixel in image.rgba.as_chunks::<4>().0 {
        assert_eq!(*pixel, clear, "empty set must render a uniform clear");
    }
}

#[test]
fn gpu_instanced_render_is_byte_deterministic() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    let (view_proj, eye) = camera();
    let chain = LodChain::new(vec![lod_level(6.0, 0.25), lod_level(100.0, 0.6)])
        .expect("valid 2-level chain");
    let set = InstancedSet::new(
        chain,
        vec![
            Instance::new(translate(-1.4, 0.6, 0.0), [1.0, 0.3, 0.2, 1.0]),
            Instance::new(translate(0.8, -0.5, 0.0), [0.2, 0.9, 0.4, 1.0]),
            Instance::new(translate(0.0, 0.0, -2.0), [0.4, 0.5, 1.0, 1.0]),
            Instance::new(translate(0.0, 0.0, 10.0), [1.0, 0.0, 1.0, 1.0]),
        ],
    );
    let (first_image, first_stats) =
        render_with_retry(&gpu, &set, view_proj, eye.to_array(), WIDTH, HEIGHT)
            .expect("first deterministic render");
    let (second_image, second_stats) =
        render_with_retry(&gpu, &set, view_proj, eye.to_array(), WIDTH, HEIGHT)
            .expect("second deterministic render");
    eprintln!("determinism stats: {first_stats:?}");
    assert_eq!(first_stats, second_stats);
    assert_eq!(first_image, second_image);
    assert_eq!(first_image.rgba, second_image.rgba);
    assert_eq!(first_stats.instances_total, 4);
    assert_eq!(
        first_stats.instances_drawn, 3,
        "behind-camera instance culled"
    );
    assert_eq!(first_stats.per_lod_drawn, vec![2, 1]);
    assert_eq!(first_stats.draw_calls, 2);
}

#[test]
fn gpu_invalid_instanced_inputs_rejected() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    let (view_proj, eye) = camera();
    let chain = single_level_chain(quad_mesh("validation quad", 0.5));
    let valid_set = InstancedSet::new(chain.clone(), vec![Instance::default()]);

    // Non-finite view_proj.
    let mut bad_view = view_proj;
    bad_view.w_axis.w = f32::NAN;
    let result = render_instanced_offscreen(
        gpu.device(),
        gpu.queue(),
        &valid_set,
        bad_view,
        eye.to_array(),
        WIDTH,
        HEIGHT,
    );
    assert!(
        matches!(result, Err(RenderError::InvalidInstancing(_))),
        "NaN view_proj must be rejected, got {result:?}"
    );

    // Non-finite camera_pos.
    let result = render_instanced_offscreen(
        gpu.device(),
        gpu.queue(),
        &valid_set,
        view_proj,
        [f32::NAN, 0.0, 5.0],
        WIDTH,
        HEIGHT,
    );
    assert!(
        matches!(result, Err(RenderError::InvalidInstancing(_))),
        "NaN camera_pos must be rejected, got {result:?}"
    );

    // Non-finite instance transform / tint.
    let mut bad_transform = Mat4::IDENTITY;
    bad_transform.w_axis.x = f32::NAN;
    let bad_transform_set =
        InstancedSet::new(chain.clone(), vec![Instance::new(bad_transform, [1.0; 4])]);
    let result = render_instanced_offscreen(
        gpu.device(),
        gpu.queue(),
        &bad_transform_set,
        view_proj,
        eye.to_array(),
        WIDTH,
        HEIGHT,
    );
    assert!(
        matches!(result, Err(RenderError::InvalidInstancing(_))),
        "NaN instance transform must be rejected, got {result:?}"
    );

    let bad_tint_set = InstancedSet::new(
        chain,
        vec![Instance::new(
            Mat4::IDENTITY,
            [1.0, f32::INFINITY, 1.0, 1.0],
        )],
    );
    let result = render_instanced_offscreen(
        gpu.device(),
        gpu.queue(),
        &bad_tint_set,
        view_proj,
        eye.to_array(),
        WIDTH,
        HEIGHT,
    );
    assert!(
        matches!(result, Err(RenderError::InvalidInstancing(_))),
        "infinite instance tint must be rejected, got {result:?}"
    );

    // Zero target width is rejected before any GPU work.
    let result = render_instanced_offscreen(
        gpu.device(),
        gpu.queue(),
        &valid_set,
        view_proj,
        eye.to_array(),
        0,
        HEIGHT,
    );
    assert!(
        matches!(
            result,
            Err(RenderError::InvalidSize {
                width: 0,
                height: HEIGHT
            })
        ),
        "zero width must be rejected, got {result:?}"
    );
}
