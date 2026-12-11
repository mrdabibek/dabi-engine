//! Integration tests for the `doctor` / `inspect` / `new` CLI slice:
//! argument parsing, `run_inspect` over the real repo fixtures,
//! `run_new` scaffolding, and the compiled binary's exit codes.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use dabi_cli::{
    CliCommand, InspectSummary, UsageError, parse_args, render_inspect_human, run_inspect, run_new,
};

fn strings(parts: &[&str]) -> Vec<String> {
    parts.iter().map(|part| (*part).to_owned()).collect()
}

fn fixture(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures")
        .join(rel)
}

fn temp_dir(tag: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("dabi_cli_it_{tag}_{}_{n}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn run_bin(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_dabi_cli"))
        .args(args)
        .output()
        .expect("run dabi_cli binary")
}

fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

// -- Argument parsing table --

#[test]
fn parse_inspect_and_new_variants() {
    assert_eq!(
        parse_args(&strings(&["inspect", "a.glb"])),
        Ok(CliCommand::Inspect {
            path: PathBuf::from("a.glb"),
            json: false
        })
    );
    assert_eq!(
        parse_args(&strings(&["inspect", "a.glb", "--json"])),
        Ok(CliCommand::Inspect {
            path: PathBuf::from("a.glb"),
            json: true
        })
    );
    assert_eq!(
        parse_args(&strings(&["new", "my-game"])),
        Ok(CliCommand::New {
            dir: PathBuf::from("my-game")
        })
    );
    assert_eq!(
        parse_args(&strings(&["doctor", "--json"])),
        Ok(CliCommand::Doctor {
            json: true,
            strict: false,
            project: None
        })
    );
}

#[test]
fn parse_usage_errors_are_exit2() {
    let cases: Vec<(Vec<String>, UsageError)> = vec![
        (strings(&["inspect"]), UsageError::MissingArgument("<path>")),
        (strings(&["new"]), UsageError::MissingArgument("<dir>")),
        (
            strings(&["inspect", "a.glb", "--bogus"]),
            UsageError::UnknownFlag("--bogus".to_owned()),
        ),
        (
            strings(&["new", "--bogus", "x"]),
            UsageError::UnknownFlag("--bogus".to_owned()),
        ),
    ];
    for (args, expected) in cases {
        assert_eq!(parse_args(&args), Err(expected), "args: {args:?}");
        // The binary maps every usage error to exit 2.
        let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
        let output = run_bin(&arg_refs);
        assert_eq!(output.status.code(), Some(2), "args: {args:?}");
        assert!(stderr(&output).contains("Usage:"), "{}", stderr(&output));
    }
}

// -- Inspect over real fixtures --

#[test]
fn inspect_fixtures_counts() {
    let bx = run_inspect(&fixture("glb/Box.glb")).expect("Box.glb");
    assert_eq!(bx.format, "glb");
    assert_eq!(bx.meshes, 1);
    assert_eq!(bx.triangles, 12);

    let fox = run_inspect(&fixture("glb/Fox.glb")).expect("Fox.glb");
    assert_eq!(fox.skins, 1);
    assert_eq!(fox.animations, 3);

    let cube = run_inspect(&fixture("fbx/cube.fbx")).expect("cube.fbx");
    assert_eq!(cube.format, "fbx");
    assert_eq!(cube.meshes, 1);

    let tri = run_inspect(&fixture("obj/triangle.obj")).expect("triangle.obj");
    assert_eq!(tri.format, "obj");
    assert_eq!(tri.meshes, 1);
    assert_eq!(tri.triangles, 1);

    let animated = run_inspect(&fixture("glb/BoxAnimated.glb")).expect("BoxAnimated.glb");
    assert_eq!(animated.animations, 1);
}

#[test]
fn inspect_human_and_json_roundtrip() {
    let summary = run_inspect(&fixture("glb/Box.glb")).expect("Box.glb");
    let human = render_inspect_human(&summary);
    assert!(human.contains("format: glb"), "{human}");
    assert!(human.contains("meshes: 1"), "{human}");
    assert!(human.contains("triangles: 12"), "{human}");

    let json = summary.to_json_pretty();
    let back: InspectSummary = serde_json::from_str(&json).expect("JSON parses back");
    assert_eq!(back, summary);
    assert_eq!(back.path, summary.path);
    assert_eq!(back.triangles, 12);
}

#[test]
fn inspect_obj_sibling_mtl_is_picked_up() {
    let dir = temp_dir("inspect_mtl");
    let obj_path = dir.join("tri.obj");
    std::fs::write(
        &obj_path,
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 1\nvn 0 0 1\nvn 0 0 1\nf 1//1 2//2 3//3\n",
    )
    .expect("write obj");
    // Without a sibling MTL there are no materials; the sibling
    // `<stem>.mtl` is passed explicitly and contributes one.
    let bare = run_inspect(&obj_path).expect("obj without mtl");
    assert_eq!(bare.materials, 0);
    std::fs::write(obj_path.with_extension("mtl"), "newmtl red\nKd 1 0 0\n").expect("write mtl");
    let with_mtl = run_inspect(&obj_path).expect("obj with sibling mtl");
    assert_eq!(with_mtl.materials, 1);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn inspect_unknown_extension_and_missing_file_err() {
    let dir = temp_dir("inspect_errs");
    let xyz = dir.join("thing.xyz");
    std::fs::write(&xyz, b"nope").expect("write xyz");
    let error = run_inspect(&xyz).expect_err("xyz must err");
    assert!(error.contains("unsupported inspect format"), "{error}");

    let missing = dir.join("missing.glb");
    let error = run_inspect(&missing).expect_err("missing glb must err");
    assert!(error.contains("missing.glb"), "{error}");
    let _ = std::fs::remove_dir_all(&dir);
}

// -- New project scaffolding --

#[test]
fn new_scaffolds_project_and_rejects_second_run() {
    let base = temp_dir("new_it");
    let dir = base.join("game1");
    let created = run_new(&dir).expect("run_new creates");
    assert_eq!(created, dir);
    assert!(dir.join("game1.dabiproject").is_file());
    assert!(dir.join("scenes/main.dabiscene").is_file());

    let manifest: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir.join("game1.dabiproject")).expect("manifest read"),
    )
    .expect("manifest parses");
    assert_eq!(manifest["name"], "game1");
    assert_eq!(manifest["format_version"], 1);
    assert_eq!(manifest["start_scene"], "scenes/main.dabiscene");

    let scene =
        dabi_scene::load_scene(&dir.join("scenes/main.dabiscene")).expect("main.dabiscene loads");
    assert_eq!(scene.name, "main");

    // `.dabiscene` inspect is deliberately unsupported in this slice.
    let error = run_inspect(&dir.join("scenes/main.dabiscene")).expect_err("dabiscene err");
    assert!(
        error.contains("unsupported inspect format: dabiscene"),
        "{error}"
    );

    let error = run_new(&dir).expect_err("second run_new must err");
    assert_eq!(error, "target directory exists and is not empty");
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn new_creates_nested_directory() {
    let base = temp_dir("new_nested_it");
    let nested = base.join("a/b/c");
    run_new(&nested).expect("nested run_new");
    assert!(nested.join("c.dabiproject").is_file());
    assert!(nested.join("scenes/main.dabiscene").is_file());
    let _ = std::fs::remove_dir_all(&base);
}

// -- Binary behaviour: output + exit codes --

#[test]
fn binary_help_and_version_exit0() {
    let help = run_bin(&["--help"]);
    assert_eq!(help.status.code(), Some(0));
    let text = stdout(&help);
    assert!(text.contains("doctor"), "{text}");
    assert!(text.contains("inspect"), "{text}");
    assert!(text.contains("new"), "{text}");

    let version = run_bin(&["--version"]);
    assert_eq!(version.status.code(), Some(0));
    assert!(stdout(&version).contains("dabi"), "{}", stdout(&version));
}

#[test]
fn binary_inspect_human_and_json_exit0() {
    let box_path = fixture("glb/Box.glb");
    let box_arg = box_path.to_string_lossy().into_owned();
    let human = run_bin(&["inspect", &box_arg]);
    assert_eq!(human.status.code(), Some(0), "{}", stderr(&human));
    assert!(
        stdout(&human).contains("triangles: 12"),
        "{}",
        stdout(&human)
    );

    let cube_path = fixture("fbx/cube.fbx");
    let cube_arg = cube_path.to_string_lossy().into_owned();
    let json_out = run_bin(&["inspect", &cube_arg, "--json"]);
    assert_eq!(json_out.status.code(), Some(0), "{}", stderr(&json_out));
    let parsed: InspectSummary =
        serde_json::from_str(&stdout(&json_out)).expect("binary JSON parses");
    assert_eq!(parsed.format, "fbx");
    assert_eq!(parsed.meshes, 1);
}

#[test]
fn binary_inspect_missing_file_exit1() {
    let output = run_bin(&["inspect", "/nonexistent/dabi_missing.glb"]);
    assert_eq!(output.status.code(), Some(1));
    assert!(stderr(&output).contains("dabi:"), "{}", stderr(&output));
    assert!(
        stderr(&output).contains("dabi_missing.glb"),
        "{}",
        stderr(&output)
    );
}

#[test]
fn binary_new_creates_and_second_run_exit1() {
    let base = temp_dir("new_bin_it");
    let dir = base.join("binproj");
    let dir_arg = dir.to_string_lossy().into_owned();
    let output = run_bin(&["new", &dir_arg]);
    assert_eq!(output.status.code(), Some(0), "{}", stderr(&output));
    let text = stdout(&output);
    assert!(text.contains("created project"), "{text}");
    assert!(text.contains("binproj.dabiproject"), "{text}");
    assert!(text.contains("scenes/main.dabiscene"), "{text}");
    assert!(dir.join("binproj.dabiproject").is_file());

    let again = run_bin(&["new", &dir_arg]);
    assert_eq!(again.status.code(), Some(1));
    assert!(stderr(&again).contains("not empty"), "{}", stderr(&again));
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn binary_doctor_json_still_works() {
    // Doctor exit code depends on the host (0 or 1 are both legitimate
    // non-usage outcomes); the JSON shape is the regression contract.
    let output = run_bin(&["doctor", "--json"]);
    assert!(
        output.status.code() == Some(0) || output.status.code() == Some(1),
        "unexpected doctor exit {:?}: {}",
        output.status.code(),
        stderr(&output)
    );
    let parsed: serde_json::Value =
        serde_json::from_str(&stdout(&output)).expect("doctor JSON parses");
    let checks = parsed["checks"].as_array().expect("checks array");
    let names: Vec<&str> = checks
        .iter()
        .filter_map(|check| check["name"].as_str())
        .collect();
    for expected in [
        "rustc",
        "cargo",
        "blender",
        "gpu",
        "git",
        "android-sdk",
        "android-target",
        "java",
        "project",
    ] {
        assert!(names.contains(&expected), "missing {expected} in {names:?}");
    }
}
