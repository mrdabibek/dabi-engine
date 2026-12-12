//! Integration tests for the AI-game-builder sample.
//!
//! The stub provider is in-sample and scripted (no network, no
//! LLM); the runner, catalog, approvals, journal executor, and
//! scaffold writes are the real `dabi_ai_protocol` /
//! `dabi_commands` / `dabi_scene` paths.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use ai_game_builder::{
    ApprovalChoice, BuilderConfig, ProviderScript, USER_REQUEST, run_builder, starter_scene,
};
use dabi_ai_protocol::{RunnerLimits, ToolRisk};

/// Unique temp directory, removed best-effort on drop (same pattern
/// as `dabi_scene`'s own tests; no `tempfile` dependency).
struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos());
        let path = std::env::temp_dir().join(format!(
            "dabi_ai_builder_{tag}_{}_{nanos}_{n}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).expect("temp dir must be creatable");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn bits3(values: [f32; 3]) -> [u32; 3] {
    values.map(f32::to_bits)
}

fn node_names(report_scene: &dabi_asset_types::CanonicalScene) -> Vec<&str> {
    report_scene
        .nodes
        .iter()
        .map(|node| node.name.as_str())
        .collect()
}

/// Happy path: the scripted stub stages the arena plan, the
/// approver consents to the mutation tier, the journal applies all
/// four operations, and the scaffold reloads byte-for-byte equal.
#[test]
fn happy_path_applies_arena_mutations_and_writes_valid_scaffold() {
    let dir = TempDir::new("happy");
    let out = dir.path.join("arena_project");
    let report = run_builder(&BuilderConfig::new(&out)).expect("happy builder run completes");

    println!(
        "happy: outcome={} applied={} revision={} events={} requests={} nodes={} meshes={}",
        report.outcome,
        report.applied_mutations,
        report.journal_revision,
        report.event_count,
        report.provider_requests,
        report.final_scene.node_count(),
        report.final_scene.mesh_count()
    );
    assert_eq!(report.request, USER_REQUEST);
    assert_eq!(
        USER_REQUEST,
        "build a tiny shooter arena scene: ground cube and two target cubes"
    );
    assert_eq!(report.outcome, "Completed");
    assert_eq!(
        report.applied_mutations, 4,
        "3 add_node + 1 set_translation"
    );
    assert_eq!(report.journal_revision, 1, "one journal transaction");
    assert_eq!(
        report.provider_requests, 3,
        "plan round, apply round, empty round"
    );
    assert_eq!(
        report.executed_calls.len(),
        2,
        "scene.plan + transaction.apply"
    );
    assert_eq!(
        report.approver_consulted,
        [
            ("call-1".to_owned(), ToolRisk::StageOnly),
            ("call-2".to_owned(), ToolRisk::LocalMutation),
        ]
    );

    let scene = &report.final_scene;
    assert_eq!(scene.name, "main");
    assert_eq!(
        scene.mesh_count(),
        1,
        "all arena nodes share the starter cube mesh"
    );
    assert_eq!(scene.node_count(), 4);
    assert_eq!(
        node_names(scene),
        ["StarterCube", "Ground", "TargetA", "TargetB"]
    );
    let ground = &scene.nodes[1];
    assert_eq!(ground.mesh, Some(0));
    assert_eq!(bits3(ground.translation), bits3([0.0, -0.25, 0.0]));
    assert_eq!(bits3(ground.scale), bits3([12.0, 0.5, 12.0]));
    assert_eq!(bits3(scene.nodes[2].translation), bits3([-2.0, 1.0, -3.0]));
    assert_eq!(bits3(scene.nodes[3].translation), bits3([2.0, 1.0, -3.0]));
    assert_eq!(
        bits3(scene.nodes[0].translation),
        bits3([0.0, 1.0, 0.0]),
        "set_translation moved the starter cube"
    );

    // Scaffold on disk: canonical manifest + scene, reload-equal.
    assert!(report.manifest_path.is_file());
    assert!(report.scene_path.is_file());
    let (manifest, start_scene) =
        dabi_scene::load_project_manifest(&out).expect("written manifest must load canonically");
    assert_eq!(manifest.name, "arena_project");
    assert_eq!(start_scene, report.scene_path);
    let reloaded = dabi_scene::load_scene(&report.scene_path).expect("written scene loads");
    assert_eq!(reloaded, *scene);
}

/// Stub script flow: the executor received exactly the documented
/// subset arguments, in order.
#[test]
fn stub_script_executor_received_documented_subset_args() {
    let dir = TempDir::new("subset");
    let out = dir.path.join("subset_project");
    let report = run_builder(&BuilderConfig::new(&out)).expect("builder run completes");

    assert_eq!(report.executed_calls.len(), 2);
    let plan = &report.executed_calls[0];
    assert_eq!(plan.id, "call-1");
    assert_eq!(plan.tool, "scene.plan");
    let operations = plan.arguments["operations"]
        .as_array()
        .expect("scene.plan arguments carry an operations array");
    assert_eq!(operations.len(), 4);
    let op_names: Vec<&str> = operations
        .iter()
        .map(|op| op["op"].as_str().expect("op string"))
        .collect();
    assert_eq!(
        op_names,
        ["add_node", "add_node", "add_node", "set_translation"]
    );
    let added: Vec<&str> = operations[..3]
        .iter()
        .map(|op| op["name"].as_str().expect("add_node name"))
        .collect();
    assert_eq!(added, ["Ground", "TargetA", "TargetB"]);
    assert!(
        operations[..3].iter().all(|op| op["mesh"] == "cube"),
        "every add_node uses the documented cube token"
    );

    let apply = &report.executed_calls[1];
    assert_eq!(apply.id, "call-2");
    assert_eq!(apply.tool, "transaction.apply");
    assert_eq!(apply.arguments["plan_id"], "plan-1");
    assert_eq!(apply.arguments["base_revision"], 0);
}

/// Determinism: two runs into same-named directories produce
/// byte-identical manifest and scene files.
#[test]
fn two_runs_produce_byte_identical_scaffold() {
    let a_root = TempDir::new("determinism_a");
    let b_root = TempDir::new("determinism_b");
    let out_a = a_root.path.join("project");
    let out_b = b_root.path.join("project");

    let report_a = run_builder(&BuilderConfig::new(&out_a)).expect("first run completes");
    let report_b = run_builder(&BuilderConfig::new(&out_b)).expect("second run completes");
    assert_eq!(report_a.final_scene, report_b.final_scene);
    assert_eq!(report_a.applied_mutations, report_b.applied_mutations);

    for (path_a, path_b) in [
        (&report_a.manifest_path, &report_b.manifest_path),
        (&report_a.scene_path, &report_b.scene_path),
    ] {
        let bytes_a = std::fs::read(path_a).expect("read first scaffold file");
        let bytes_b = std::fs::read(path_b).expect("read second scaffold file");
        assert_eq!(
            bytes_a,
            bytes_b,
            "{} must be byte-identical across runs",
            path_a.display()
        );
    }
}

/// Reject path: a reject-all approver means the executor is never
/// called, zero mutations are applied, and the written scene is
/// exactly the starter scene.
#[test]
fn reject_all_applies_nothing_and_scene_is_starter() {
    let dir = TempDir::new("reject");
    let out = dir.path.join("reject_project");
    let mut config = BuilderConfig::new(&out);
    config.approver = ApprovalChoice::RejectAll;
    let report = run_builder(&config).expect("rejected run still completes");

    assert_eq!(report.outcome, "Completed");
    assert_eq!(report.applied_mutations, 0);
    assert_eq!(report.executed_calls.len(), 0, "executor never called");
    assert_eq!(
        report.approver_consulted.len(),
        2,
        "plan + apply both consulted"
    );
    assert_eq!(report.final_scene, starter_scene());
    assert_eq!(report.journal_revision, 0);

    let reloaded = dabi_scene::load_scene(&report.scene_path).expect("written scene loads");
    assert_eq!(reloaded, starter_scene());
}

/// Budget exhaustion: one iteration is spent staging the plan, so
/// the apply round never happens; the run fails and no scaffold is
/// written (atomicity: write only after a completed run).
#[test]
fn budget_exhaustion_writes_no_scaffold() {
    let dir = TempDir::new("budget");
    let out = dir.path.join("budget_project");
    let mut config = BuilderConfig::new(&out);
    config.limits = RunnerLimits {
        max_iterations: 1,
        ..config.limits
    };
    let error = run_builder(&config).expect_err("budget-exhausted run must fail");
    println!("budget: error={error}");
    assert!(
        error.contains("budget") && error.contains("iterations"),
        "error must name the budget gate: {error}"
    );
    assert!(
        !out.join("scenes/main.dabiscene").exists(),
        "no scene file may be written on budget failure"
    );
    assert!(
        !out.join("budget_project.dabiproject").exists(),
        "no manifest may be written on budget failure"
    );
}

/// Malformed provider turn: a transport failure propagates as
/// `Err` (no panic) and nothing is written.
#[test]
fn malformed_provider_turn_errors_without_panic_or_files() {
    let dir = TempDir::new("malformed");
    let out = dir.path.join("malformed_project");
    let mut config = BuilderConfig::new(&out);
    config.script = ProviderScript::Malformed;
    let error = run_builder(&config).expect_err("malformed provider turn must fail");
    println!("malformed: error={error}");
    assert!(
        error.contains("malformed"),
        "error must name the transport failure: {error}"
    );
    assert!(!out.join("scenes/main.dabiscene").exists());
    assert!(!out.join("malformed_project.dabiproject").exists());
}

/// Catalog validation: an unknown-tool proposal aborts the run as
/// `Err` before execution, and nothing is written.
#[test]
fn unknown_tool_proposal_errors_without_files() {
    let dir = TempDir::new("unknown");
    let out = dir.path.join("unknown_project");
    let mut config = BuilderConfig::new(&out);
    config.script = ProviderScript::UnknownTool;
    let error = run_builder(&config).expect_err("unknown tool proposal must fail");
    println!("unknown: error={error}");
    assert!(
        error.contains("unknown tool"),
        "error must name the catalog validation failure: {error}"
    );
    assert!(!out.join("scenes/main.dabiscene").exists());
}

/// Non-empty target (mirroring `dabi new`): refused before the AI
/// run, existing content untouched.
#[test]
fn nonempty_target_is_refused_and_left_untouched() {
    let dir = TempDir::new("nonempty");
    let out = dir.path.join("occupied_project");
    std::fs::create_dir_all(&out).expect("create occupied dir");
    let sentinel = out.join("keep.txt");
    std::fs::write(&sentinel, "keep me").expect("write sentinel");

    let error = run_builder(&BuilderConfig::new(&out)).expect_err("non-empty target must fail");
    assert!(
        error.contains("not empty"),
        "error must name the non-empty guard: {error}"
    );
    assert_eq!(
        std::fs::read_to_string(&sentinel).expect("sentinel still readable"),
        "keep me"
    );
    assert!(!out.join("scenes/main.dabiscene").exists());
}
