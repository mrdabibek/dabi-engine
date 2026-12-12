//! Headless tests for the drivable PIE vehicle slice
//! (`dabi_editor` PIE vehicle): the pure key mapping, spawn /
//! replace / remove lifecycle over the existing PIE ground,
//! settle + throttle drive + brake through the factored PIE step
//! (`handle_pie_requests` + `step_pie`, exactly like the in-crate
//! PIE tests drive physics/scripts headless), the extra vehicle
//! viewport draw, and stop-discards semantics. No window/GPU.

use dabi_asset_types::{CanonicalScene, MeshData, NodeData};
use dabi_editor::{
    EditorState, LoadedScene, PIE_VEHICLE_REST_HEIGHT_M, PieWorld, SceneDocument,
    handle_pie_requests, pie_viewport_mesh_draws, step_pie, vehicle_controls_from_keys,
};
use dabi_physics::VehicleControls;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// Unique temp directory per test (pid + label + counter +
/// nanos), removed on drop (mirrors `script_attach.rs`).
struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let unique = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "dabi-pie-vehicle-{label}-{}-{unique}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn state(&self) -> EditorState {
        EditorState::new_with_settings_path(self.path.join("settings.toml"))
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn node(name: &str, translation: [f32; 3], mesh: Option<usize>) -> NodeData {
    NodeData {
        name: name.to_owned(),
        translation,
        rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
        scale: [1.0; 3],
        mesh,
        ..NodeData::default()
    }
}

fn loaded_with(nodes: Vec<NodeData>) -> LoadedScene {
    LoadedScene {
        scene: CanonicalScene {
            nodes,
            meshes: vec![MeshData {
                name: "cube".to_owned(),
                positions: vec![[0.0; 3]],
                normals: vec![[0.0, 0.0, 1.0]],
                indices: vec![0],
                bounds_min: [-0.5; 3],
                bounds_max: [0.5; 3],
                ..MeshData::default()
            }],
            ..CanonicalScene::default()
        },
        mesh_index: 0,
        base_color: [1.0, 1.0, 1.0, 1.0],
        source_path: PathBuf::from("synthetic.glb"),
    }
}

/// One mesh node at `[0, 3, 0]`: `build_pie` puts the PIE ground
/// top at the world-bounds minimum Y (`2.5`) with the ball proxy
/// resting at centre `[0, 3, 0]`, and the vehicle lane offset to
/// `x = 3.5` (see `vehicle_spawn_xz`).
const GROUND_TOP_Y: f32 = 2.5;
const REST_Y: f32 = GROUND_TOP_Y + PIE_VEHICLE_REST_HEIGHT_M;

fn one_mesh_doc() -> SceneDocument {
    SceneDocument {
        loaded: Some(loaded_with(vec![node("primary", [0.0, 3.0, 0.0], Some(0))])),
    }
}

fn start_pie(state: &mut EditorState, pie: &mut Option<PieWorld>, doc: &SceneDocument) {
    state.pie_wants_start = true;
    handle_pie_requests(state, pie, &doc.loaded);
}

fn stop_pie(state: &mut EditorState, pie: &mut Option<PieWorld>, doc: &SceneDocument) {
    state.pie_wants_stop = true;
    handle_pie_requests(state, pie, &doc.loaded);
}

/// Set desired vehicle controls through the same `EditorState`
/// field the egui wiring writes, then sync into the `PieWorld`
/// exactly like the windowed frame-start flow.
fn set_controls(
    state: &mut EditorState,
    pie: &mut Option<PieWorld>,
    doc: &SceneDocument,
    controls: VehicleControls,
) {
    state.pie_vehicle_controls = controls;
    handle_pie_requests(state, pie, &doc.loaded);
}

fn spawn_via_flags(state: &mut EditorState, pie: &mut Option<PieWorld>, doc: &SceneDocument) {
    state.pie_vehicle_wants_spawn = true;
    handle_pie_requests(state, pie, &doc.loaded);
}

fn step_n(pie: &mut PieWorld, steps: usize) {
    for _ in 0..steps {
        step_pie(pie, 1.0 / 60.0);
    }
}

fn vehicle_id(pie: &PieWorld) -> dabi_physics::VehicleId {
    pie.vehicle.expect("vehicle is live in the PIE session")
}

/// Held-key tuple for `vehicle_controls_from_keys`: (w, a, s, d, space).
type Keys = (bool, bool, bool, bool, bool);

fn vehicle_position(pie: &PieWorld) -> [f32; 3] {
    pie.physics
        .vehicle_position(vehicle_id(pie))
        .expect("vehicle is live")
}

#[test]
fn key_mapping_wasd_space() {
    let zero = VehicleControls {
        throttle: 0.0,
        steer: 0.0,
        brake: 0.0,
    };
    // (w, a, s, d, space) -> controls
    let cases: [(Keys, VehicleControls); 10] = [
        ((false, false, false, false, false), zero),
        (
            (true, false, false, false, false),
            VehicleControls {
                throttle: 1.0,
                ..zero
            },
        ),
        (
            (false, false, true, false, false),
            VehicleControls {
                throttle: -1.0,
                ..zero
            },
        ),
        (
            (false, true, false, false, false),
            VehicleControls { steer: 1.0, ..zero },
        ),
        (
            (false, false, false, true, false),
            VehicleControls {
                steer: -1.0,
                ..zero
            },
        ),
        (
            (false, false, false, false, true),
            VehicleControls { brake: 1.0, ..zero },
        ),
        (
            (true, true, false, false, false),
            VehicleControls {
                throttle: 1.0,
                steer: 1.0,
                brake: 0.0,
            },
        ),
        // Opposing poles cancel.
        ((true, false, true, false, false), zero),
        ((false, true, false, true, false), zero),
        (
            (true, false, false, true, true),
            VehicleControls {
                throttle: 1.0,
                steer: -1.0,
                brake: 1.0,
            },
        ),
    ];
    for ((w, a, s, d, space), expected) in cases {
        assert_eq!(
            vehicle_controls_from_keys(w, a, s, d, space),
            expected,
            "keys w={w} a={a} s={s} d={d} space={space}"
        );
    }
}

#[test]
fn spawn_replace_remove_lifecycle_over_existing_pie_ground() {
    let dir = TempDir::new("lifecycle");
    let mut state = dir.state();
    let doc = one_mesh_doc();
    let mut pie: Option<PieWorld> = None;
    start_pie(&mut state, &mut pie, &doc);

    let pie_ref = pie.as_ref().expect("pie");
    // build_pie already spawns the ground (top at the mesh
    // world-bounds minimum Y) — spawn must not add another.
    assert!(pie_ref.vehicle_ground_ensured);
    assert!((pie_ref.ground_top_y - GROUND_TOP_Y).abs() < 1e-6);
    assert_eq!(
        pie_ref.physics.body_count(),
        2,
        "pre-spawn bodies: ground + mesh ball"
    );
    assert_eq!(pie_ref.physics.vehicle_count(), 0);
    assert!(!state.pie_vehicle_live);

    spawn_via_flags(&mut state, &mut pie, &doc);
    let pie_ref = pie.as_ref().expect("pie");
    let first = vehicle_id(pie_ref);
    assert_eq!(pie_ref.physics.vehicle_count(), 1);
    assert_eq!(
        pie_ref.physics.body_count(),
        3,
        "spawn adds only the chassis body (no extra ground)"
    );
    assert!(state.pie_vehicle_live);
    assert!(!state.pie_vehicle_wants_spawn, "flag consumed");
    let position = vehicle_position(pie_ref);
    println!("pie vehicle spawn: position={position:?}");
    // Lane: ground centre x=0 offset by ball radius 0.5 + 3.0.
    assert!((position[0] - 3.5).abs() < 0.05, "spawn x: {position:?}");
    assert!(position[2].abs() < 0.05, "spawn z: {position:?}");
    assert!(
        (position[1] - (REST_Y + 0.5)).abs() < 0.05,
        "spawn y must be rest height + drop above ground top: {position:?}"
    );

    // Second spawn replaces: still one vehicle/body, new id.
    spawn_via_flags(&mut state, &mut pie, &doc);
    let pie_ref = pie.as_ref().expect("pie");
    assert_eq!(pie_ref.physics.vehicle_count(), 1);
    assert_eq!(pie_ref.physics.body_count(), 3);
    assert_ne!(
        vehicle_id(pie_ref),
        first,
        "replacement spawn gets a fresh (never reused) id"
    );

    // Remove via flags.
    state.pie_vehicle_wants_remove = true;
    handle_pie_requests(&mut state, &mut pie, &doc.loaded);
    let pie_ref = pie.as_ref().expect("pie");
    assert!(pie_ref.vehicle.is_none());
    assert_eq!(pie_ref.physics.vehicle_count(), 0);
    assert_eq!(pie_ref.physics.body_count(), 2);
    assert!(!state.pie_vehicle_live);

    // Direct PieWorld API: spawn/remove report honestly.
    let pie_mut = pie.as_mut().expect("pie");
    let direct = pie_mut.spawn_vehicle_on_pie().expect("direct spawn");
    assert_eq!(pie_mut.physics.vehicle_count(), 1);
    assert!(pie_mut.remove_vehicle_from_pie());
    assert!(
        !pie_mut.remove_vehicle_from_pie(),
        "second remove is a no-op"
    );
    assert_eq!(pie_mut.physics.vehicle_count(), 0);
    let _ = direct;
}

#[test]
fn drive_settle_throttle_brake_and_vehicle_draw() {
    let dir = TempDir::new("drive");
    let mut state = dir.state();
    let doc = one_mesh_doc();
    let mut pie: Option<PieWorld> = None;
    start_pie(&mut state, &mut pie, &doc);
    spawn_via_flags(&mut state, &mut pie, &doc);
    assert!(pie.as_ref().expect("pie").vehicle.is_some());

    // Settle with zero controls (2 s of fixed steps).
    step_n(pie.as_mut().expect("pie"), 120);
    let settled = vehicle_position(pie.as_ref().expect("pie"));
    println!("pie vehicle settled: {settled:?}");
    assert!(
        (settled[1] - REST_Y).abs() <= 0.15,
        "settled y ~= rest {REST_Y} +- 0.15, got {}",
        settled[1]
    );

    // Hold W (throttle) for 2.5 s through the egui-field path.
    set_controls(
        &mut state,
        &mut pie,
        &doc,
        vehicle_controls_from_keys(true, false, false, false, false),
    );
    step_n(pie.as_mut().expect("pie"), 150);
    let pie_ref = pie.as_ref().expect("pie");
    let driven = vehicle_position(pie_ref);
    let speed = pie_ref
        .physics
        .vehicle_forward_speed(vehicle_id(pie_ref))
        .expect("vehicle is live");
    let distance = ((driven[0] - settled[0]).powi(2) + (driven[2] - settled[2]).powi(2)).sqrt();
    println!(
        "pie vehicle driven: settled={settled:?} driven={driven:?} distance={distance} forward_speed={speed}"
    );
    assert!(
        driven[2] < settled[2] - 5.0,
        "W must drive forward (-Z) more than 5 m, got z {} from {}",
        driven[2],
        settled[2]
    );
    assert!(speed > 3.0, "forward speed after 2.5 s throttle: {speed}");
    assert!(
        (driven[1] - REST_Y).abs() <= 0.4,
        "driving vehicle must stay grounded near rest {REST_Y} +- 0.4, got {}",
        driven[1]
    );

    // The vehicle is visible in the PIE draw list: one extra
    // entry (node_index None) whose world tracks the chassis.
    let loaded = doc.loaded.as_ref().expect("loaded");
    let draws = pie_viewport_mesh_draws(&loaded.scene, loaded, pie_ref, None, 0.0, 0.0, 0.0, 1.0);
    assert_eq!(draws.len(), 2, "primary mesh draw + vehicle draw");
    let vehicle_draw = draws
        .iter()
        .find(|draw| draw.node_index.is_none())
        .expect("vehicle draw (no document node)");
    let world_translation = vehicle_draw.world.to_scale_rotation_translation().2;
    assert!(
        (world_translation.x - driven[0]).abs() < 1e-3
            && (world_translation.y - driven[1]).abs() < 1e-3
            && (world_translation.z - driven[2]).abs() < 1e-3,
        "vehicle draw world must track chassis {driven:?}, got {world_translation:?}"
    );
    let recomposed = vehicle_draw.fit_mvp * vehicle_draw.world;
    assert!(
        recomposed
            .to_cols_array()
            .iter()
            .zip(vehicle_draw.mvp.to_cols_array())
            .all(|(a, b)| (a - b).abs() < 1e-4),
        "vehicle draw must keep mvp == fit_mvp * world"
    );

    // Space brake to a stop (throttle off, 4 s).
    set_controls(
        &mut state,
        &mut pie,
        &doc,
        vehicle_controls_from_keys(false, false, false, false, true),
    );
    step_n(pie.as_mut().expect("pie"), 240);
    assert_braked_to_stop(pie.as_ref().expect("pie"));
}

/// Assert the post-brake state: stopped, at rest height, and
/// still on the PIE ground (half-extent 50).
fn assert_braked_to_stop(pie: &PieWorld) {
    let stopped = vehicle_position(pie);
    let speed_after = pie
        .physics
        .vehicle_forward_speed(vehicle_id(pie))
        .expect("vehicle is live");
    let velocity = pie
        .physics
        .vehicle_linear_velocity(vehicle_id(pie))
        .expect("vehicle is live");
    let velocity_mag =
        (velocity[0] * velocity[0] + velocity[1] * velocity[1] + velocity[2] * velocity[2]).sqrt();
    println!(
        "pie vehicle braked: position={stopped:?} forward_speed={speed_after} |v|={velocity_mag}"
    );
    assert!(
        speed_after.abs() < 0.3,
        "Space brake must stop the vehicle, forward speed = {speed_after}"
    );
    assert!(velocity_mag < 0.5, "|v| after brake: {velocity_mag}");
    assert!(
        (stopped[1] - REST_Y).abs() <= 0.4,
        "braked vehicle stays at rest height, got {}",
        stopped[1]
    );
    assert!(
        stopped[2] > -45.0,
        "braked stop must stay on the PIE ground (half-extent 50), got {}",
        stopped[2]
    );
}

#[test]
fn keys_without_vehicle_are_a_noop() {
    let dir = TempDir::new("no-vehicle");
    let mut state = dir.state();
    let doc = one_mesh_doc();
    let mut pie: Option<PieWorld> = None;
    start_pie(&mut state, &mut pie, &doc);

    set_controls(
        &mut state,
        &mut pie,
        &doc,
        vehicle_controls_from_keys(true, true, false, false, true),
    );
    step_n(pie.as_mut().expect("pie"), 60);

    let pie_ref = pie.as_ref().expect("pie");
    assert_eq!(pie_ref.physics.vehicle_count(), 0);
    assert_eq!(pie_ref.physics.body_count(), 2, "physics unchanged");
    let world = pie_ref.pie_mesh_world();
    let translation = world.to_scale_rotation_translation().2;
    assert!(
        translation.x.is_finite() && translation.y.is_finite() && translation.z.is_finite(),
        "mesh proxy stays finite with keys held and no vehicle: {translation:?}"
    );
}

#[test]
fn stop_discards_vehicle_and_leaves_document_bits_exact() {
    let dir = TempDir::new("stop");
    let mut state = dir.state();
    let doc = one_mesh_doc();

    let bits_before: Vec<([u32; 3], [u32; 4], [u32; 3])> = doc
        .loaded
        .as_ref()
        .expect("loaded")
        .scene
        .nodes
        .iter()
        .map(|node| {
            (
                node.translation.map(f32::to_bits),
                node.rotation_xyzw.map(f32::to_bits),
                node.scale.map(f32::to_bits),
            )
        })
        .collect();
    let node_count_before = doc.loaded.as_ref().expect("loaded").scene.nodes.len();

    let mut pie: Option<PieWorld> = None;
    start_pie(&mut state, &mut pie, &doc);
    spawn_via_flags(&mut state, &mut pie, &doc);
    set_controls(
        &mut state,
        &mut pie,
        &doc,
        vehicle_controls_from_keys(true, false, false, false, false),
    );
    step_n(pie.as_mut().expect("pie"), 60);
    assert_eq!(
        pie.as_ref().expect("pie").physics.vehicle_count(),
        1,
        "sanity: vehicle was live before stop"
    );

    stop_pie(&mut state, &mut pie, &doc);
    assert!(
        pie.is_none() && !state.pie_active,
        "stop drops the PieWorld"
    );
    assert!(
        !state.pie_vehicle_live
            && !state.pie_vehicle_wants_spawn
            && !state.pie_vehicle_wants_remove,
        "vehicle mirror/flags clear on stop"
    );
    assert_eq!(
        state.pie_vehicle_controls,
        VehicleControls::default(),
        "vehicle controls clear on stop"
    );

    let loaded = doc.loaded.as_ref().expect("loaded");
    assert_eq!(
        loaded.scene.nodes.len(),
        node_count_before,
        "vehicle spawn adds no document node"
    );
    let bits_after: Vec<([u32; 3], [u32; 4], [u32; 3])> = loaded
        .scene
        .nodes
        .iter()
        .map(|node| {
            (
                node.translation.map(f32::to_bits),
                node.rotation_xyzw.map(f32::to_bits),
                node.scale.map(f32::to_bits),
            )
        })
        .collect();
    assert_eq!(
        bits_before, bits_after,
        "canonical document must be bit-identical after PIE stop"
    );
}
