//! Integration tests for the `doctor` / `inspect` / `new` CLI slice:
//! argument parsing, `run_inspect` over the real repo fixtures,
//! `run_new` scaffolding, and the compiled binary's exit codes.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use dabi_asset_types::{BodyKindData, ColorSpace, ShapeData, TextureData, TextureSource};
use dabi_cli::{
    CliCommand, CookSummary, ExportTarget, FormatsReport, ImportSummary, InspectSummary,
    NewOptions, ProjectTemplate, UsageError, ValidateReport, parse_args, render_cook_human,
    render_import_human, render_inspect_human, render_new_human, render_new_human_with_template,
    render_validate_human, run_cook, run_export, run_import, run_inspect, run_new, run_new_opts,
    run_validate, starter_scene, template_implies_terrain, template_scene,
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
            dir: PathBuf::from("my-game"),
            terrain: false,
            template: ProjectTemplate::Empty
        })
    );
    assert_eq!(
        parse_args(&strings(&["new", "my-game", "--terrain"])),
        Ok(CliCommand::New {
            dir: PathBuf::from("my-game"),
            terrain: true,
            template: ProjectTemplate::Empty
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

/// Hand-built minimal WAV: s16 mono 22050 Hz, 11025 frames of
/// zero samples (0.5 s). Header-only import never decodes, so zero
/// samples are a faithful fixture.
fn tiny_wav_bytes() -> Vec<u8> {
    let mut fmt = Vec::new();
    fmt.extend_from_slice(&1u16.to_le_bytes()); // PCM
    fmt.extend_from_slice(&1u16.to_le_bytes()); // channels
    fmt.extend_from_slice(&22050u32.to_le_bytes()); // sample rate
    fmt.extend_from_slice(&44100u32.to_le_bytes()); // byte rate
    fmt.extend_from_slice(&2u16.to_le_bytes()); // block align
    fmt.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    let data = vec![0u8; 22050]; // 11025 s16 frames

    let mut chunks = Vec::new();
    for (id, body) in [(b"fmt " as &[u8], &fmt), (b"data" as &[u8], &data)] {
        chunks.extend_from_slice(id);
        let size = u32::try_from(body.len()).expect("tiny wav chunk fits u32");
        chunks.extend_from_slice(&size.to_le_bytes());
        chunks.extend_from_slice(body);
        if body.len() % 2 == 1 {
            chunks.push(0);
        }
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    let riff_size = u32::try_from(4 + chunks.len()).expect("tiny wav fits u32");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(&chunks);
    out
}

#[test]
fn inspect_wav_summary_fields_and_human() {
    let dir = temp_dir("inspect_wav");
    let wav_path = dir.join("tone.wav");
    std::fs::write(&wav_path, tiny_wav_bytes()).expect("write wav");

    let summary = run_inspect(&wav_path).expect("wav inspects");
    assert_eq!(summary.format, "wav");
    assert_eq!(summary.meshes, 0);
    assert_eq!(summary.nodes, 0);
    assert_eq!(summary.vertices, 0);
    assert_eq!(summary.triangles, 0);
    assert_eq!(summary.materials, 0);
    assert_eq!(summary.textures, 0);
    assert_eq!(summary.animations, 0);
    assert_eq!(summary.skins, 0);
    assert_eq!(summary.audios, 1);
    assert_eq!(summary.audio_sample_rate, Some(22050));
    assert_eq!(summary.audio_channels, Some(1));
    let duration = summary.audio_duration_secs.expect("duration derived");
    assert!((duration - 0.5).abs() < 1e-6, "duration {duration}");
    assert_eq!(summary.diagnostics, Vec::<String>::new());

    let human = render_inspect_human(&summary);
    assert!(human.contains("audios: 1"), "{human}");
    assert!(human.contains("audio_sample_rate: 22050"), "{human}");
    assert!(human.contains("audio_channels: 1"), "{human}");
    assert!(human.contains("audio_duration_secs: 0.5"), "{human}");

    let json = summary.to_json_pretty();
    assert!(json.contains("\"audios\": 1"), "{json}");
    let back: InspectSummary = serde_json::from_str(&json).expect("JSON parses back");
    assert_eq!(back, summary);

    // Mesh summaries keep the legacy line set (no audio lines).
    let box_summary = run_inspect(&fixture("glb/Box.glb")).expect("Box.glb");
    assert_eq!(box_summary.audios, 0);
    assert!(!render_inspect_human(&box_summary).contains("audio_"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn inspect_summary_legacy_json_loads_with_audio_defaults() {
    // JSON written before the audio fields existed.
    let old_json = r#"{"path":"x.glb","format":"glb","meshes":1,"nodes":1,"vertices":3,"triangles":1,"materials":0,"textures":0,"animations":0,"skins":0,"diagnostics":[]}"#;
    let summary: InspectSummary =
        serde_json::from_str(old_json).expect("legacy summary JSON must load");
    assert_eq!(summary.audios, 0);
    assert_eq!(summary.audio_sample_rate, None);
    assert_eq!(summary.audio_channels, None);
    assert_eq!(summary.audio_duration_secs, None);
    // Pack fields added later likewise default for legacy JSON.
    assert_eq!(summary.pack_entries, 0);
    assert_eq!(summary.pack_total_bytes, 0);
    assert_eq!(summary.pack_scene_key, None);
    assert_eq!(summary.pack_project, None);
    assert_eq!(summary.pack_target, None);
    assert!(!summary.pack_manifest_present);
    assert_eq!(summary.pack_entries_detail.len(), 0);
}

/// Hand-built minimal 2x2 solid-red PNG (same fixture bytes as
/// `tests/export.rs`): `dabi_cook` decodes it during the mobile
/// export below, proving the packed texture is real KTX2.
const TINY_PNG_2X2_RED: [u8; 73] = [
    137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 2, 0, 0, 0, 2, 8, 2, 0,
    0, 0, 253, 212, 154, 115, 0, 0, 0, 16, 73, 68, 65, 84, 120, 156, 99, 248, 207, 192, 0, 68, 12,
    16, 10, 0, 31, 238, 3, 253, 139, 95, 20, 212, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130,
];

#[test]
fn inspect_exported_desktop_pak_lists_scene_and_manifest() {
    let base = temp_dir("inspect_pak_desktop");
    let project = base.join("gamepack");
    run_new(&project).expect("run_new scaffolds");
    run_export(&project, ExportTarget::Desktop, None, false, None).expect("desktop export");
    let pak_path = project.join("dist/assets.dabipak");

    // The plaintext sibling mirrors the manifest entry bytes.
    let manifest: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(project.join("dist/export.json")).expect("export.json reads"),
    )
    .expect("export.json parses");
    let scene_key_hex = manifest["scene_key"].as_str().expect("scene_key string");

    let summary = run_inspect(&pak_path).expect("exported pak inspects");
    assert_eq!(summary.format, "dabipak");
    // Honest zeros: inspect lists the pack, it does not decode it.
    assert_eq!(summary.meshes, 0);
    assert_eq!(summary.nodes, 0);
    assert_eq!(summary.audios, 0);
    assert_eq!(summary.pack_entries, 2);
    assert_eq!(
        summary.pack_total_bytes,
        std::fs::metadata(&pak_path).expect("pak metadata").len()
    );
    assert!(summary.pack_manifest_present);
    assert_eq!(summary.pack_project.as_deref(), Some("gamepack"));
    assert_eq!(summary.pack_target.as_deref(), Some("desktop"));
    assert_eq!(summary.pack_scene_key.as_deref(), Some(scene_key_hex));
    assert_eq!(summary.pack_entries_detail.len(), 2);
    let scene_entry = summary
        .pack_entries_detail
        .iter()
        .find(|entry| entry.key == scene_key_hex)
        .expect("scene entry listed");
    assert_eq!(scene_entry.kind, "scene");
    let manifest_entry = summary
        .pack_entries_detail
        .iter()
        .find(|entry| entry.key != scene_key_hex)
        .expect("manifest entry listed");
    assert_eq!(manifest_entry.kind, "manifest");
    assert!(scene_entry.bytes > 0 && manifest_entry.bytes > 0);

    let human = render_inspect_human(&summary);
    assert!(human.contains("format: dabipak"), "{human}");
    assert!(human.contains("pack_entries: 2"), "{human}");
    assert!(human.contains("pack_manifest_present: true"), "{human}");
    assert!(human.contains("pack_project: gamepack"), "{human}");
    assert!(human.contains("pack_target: desktop"), "{human}");
    assert!(human.contains(scene_key_hex), "{human}");
    assert!(human.contains("scene"), "{human}");
    assert!(human.contains("manifest"), "{human}");

    let json = summary.to_json_pretty();
    let value: serde_json::Value = serde_json::from_str(&json).expect("pack JSON parses");
    assert_eq!(value["format"], "dabipak");
    assert_eq!(value["pack_entries"], 2);
    assert_eq!(value["pack_scene_key"], scene_key_hex);
    assert_eq!(
        value["pack_entries_detail"]
            .as_array()
            .expect("detail array")
            .len(),
        2
    );
    let back: InspectSummary = serde_json::from_str(&json).expect("pack JSON parses back");
    assert_eq!(back, summary);

    // Non-pack summaries keep their exact legacy line set (no pack lines).
    let box_summary = run_inspect(&fixture("glb/Box.glb")).expect("Box.glb");
    let box_human = render_inspect_human(&box_summary);
    assert!(!box_human.contains("pack_"), "{box_human}");
    assert_eq!(box_summary.pack_entries, 0);
    assert!(!box_summary.pack_manifest_present);

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn inspect_exported_mobile_pak_classifies_texture_entry() {
    let base = temp_dir("inspect_pak_mobile");
    let project = base.join("gamepack2");
    run_new(&project).expect("run_new scaffolds");

    let mut scene = starter_scene();
    scene.textures.push(TextureData {
        name: "red".to_owned(),
        source: TextureSource::Embedded {
            bytes: TINY_PNG_2X2_RED.to_vec(),
            mime: Some("image/png".to_owned()),
        },
        width: Some(2),
        height: Some(2),
        color_space: ColorSpace::SRgb,
    });
    dabi_scene::save_scene(&project.join("scenes/main.dabiscene"), &scene)
        .expect("scene with texture saves");

    let out_dir = base.join("bundle");
    run_export(&project, ExportTarget::Mobile, Some(&out_dir), false, None).expect("mobile export");
    let summary = run_inspect(&out_dir.join("assets.dabipak")).expect("mobile pak inspects");
    assert_eq!(summary.pack_target.as_deref(), Some("mobile"));
    assert_eq!(summary.pack_entries, 3);
    let kinds: Vec<&str> = summary
        .pack_entries_detail
        .iter()
        .map(|entry| entry.kind.as_str())
        .collect();
    assert!(kinds.contains(&"scene"), "{kinds:?}");
    assert!(kinds.contains(&"manifest"), "{kinds:?}");
    assert!(kinds.contains(&"texture"), "{kinds:?}");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn inspect_corrupt_pak_err_prefix() {
    let dir = temp_dir("inspect_pak_junk");
    let path = dir.join("junk.dabipak");
    std::fs::write(&path, b"garbage bytes, not a pack").expect("junk writes");
    let error = run_inspect(&path).expect_err("garbage pack must err");
    assert!(
        error.contains(&format!("failed to open pack {}", path.display())),
        "{error}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn binary_inspect_pak_exit0_and_corrupt_exit1() {
    let base = temp_dir("inspect_pak_bin");
    let project = base.join("binpack");
    run_new(&project).expect("run_new scaffolds");
    run_export(&project, ExportTarget::Desktop, None, false, None).expect("desktop export");
    let pak_arg = project
        .join("dist/assets.dabipak")
        .to_string_lossy()
        .into_owned();

    let human = run_bin(&["inspect", &pak_arg]);
    assert_eq!(human.status.code(), Some(0), "{}", stderr(&human));
    assert!(
        stdout(&human).contains("pack_entries: 2"),
        "{}",
        stdout(&human)
    );

    let json_out = run_bin(&["inspect", &pak_arg, "--json"]);
    assert_eq!(json_out.status.code(), Some(0), "{}", stderr(&json_out));
    let parsed: InspectSummary =
        serde_json::from_str(&stdout(&json_out)).expect("binary pak JSON parses");
    assert_eq!(parsed.format, "dabipak");
    assert_eq!(parsed.pack_entries, 2);
    assert!(parsed.pack_manifest_present);

    let junk = base.join("junk.dabipak");
    std::fs::write(&junk, b"not a pack").expect("junk writes");
    let junk_arg = junk.to_string_lossy().into_owned();
    let failed = run_bin(&["inspect", &junk_arg]);
    assert_eq!(failed.status.code(), Some(1));
    assert!(
        stderr(&failed).contains("failed to open pack"),
        "{}",
        stderr(&failed)
    );
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn inspect_unknown_extension_and_missing_file_err() {
    let dir = temp_dir("inspect_errs");
    let bogus = dir.join("thing.bogus");
    std::fs::write(&bogus, b"nope").expect("write bogus");
    let error = run_inspect(&bogus).expect_err("bogus extension must err");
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

#[test]
fn parse_new_terrain_flag_and_usage_errors() {
    // `--terrain` is accepted before or after the positional, and
    // repeating the boolean flag is idempotent (mirrors `--bundle`).
    for args in [
        &["new", "game", "--terrain"][..],
        &["new", "--terrain", "game"][..],
        &["new", "--terrain", "game", "--terrain"][..],
    ] {
        assert_eq!(
            parse_args(&strings(args)),
            Ok(CliCommand::New {
                dir: PathBuf::from("game"),
                terrain: true,
                template: ProjectTemplate::Empty
            }),
            "args: {args:?}"
        );
    }
    let cases: Vec<(Vec<String>, UsageError)> = vec![
        (
            strings(&["new", "--terrain"]),
            UsageError::MissingArgument("<dir>"),
        ),
        (
            strings(&["new", "game", "extra"]),
            UsageError::UnexpectedArgument("extra".to_owned()),
        ),
        (
            strings(&["new", "game", "--bogus"]),
            UsageError::UnknownFlag("--bogus".to_owned()),
        ),
        (
            strings(&["new", "game", "--terrain=true"]),
            UsageError::UnknownFlag("--terrain=true".to_owned()),
        ),
    ];
    for (args, expected) in cases {
        assert_eq!(parse_args(&args), Err(expected), "args: {args:?}");
    }
}

#[test]
fn new_terrain_scaffolds_default_terrain_and_keeps_starter_meshes() {
    let base = temp_dir("new_terrain_it");
    let dir = base.join("terraproj");
    let created = run_new_opts(
        &dir,
        &NewOptions {
            terrain: true,
            template: ProjectTemplate::Empty,
        },
    )
    .expect("run_new_opts with terrain creates");
    assert_eq!(created, dir);

    let scene_path = dir.join("scenes/main.dabiscene");
    let envelope =
        dabi_scene::load_scene_file_envelope(&scene_path).expect("terrain scene envelope loads");
    // Exact default spec (render defaults, used verbatim).
    let spec = envelope.terrain.expect("terrain spec present");
    assert_eq!(spec, dabi_scene_types::TerrainSpec::default());
    assert_eq!(spec.size, 32.0);
    assert_eq!(spec.resolution, 32);
    assert_eq!(spec.seed, 1);
    assert_eq!(spec.octaves, 4);
    assert_eq!(spec.base_height, 0.0);
    assert_eq!(spec.amplitude, 4.0);
    assert_eq!(spec.base_color, [0.4, 0.8, 0.3, 1.0]);

    // Starter meshes coexist with the terrain spec, unchanged.
    assert_eq!(envelope.scene, starter_scene());
    assert_eq!(envelope.scene.meshes.len(), 1);
    assert_eq!(envelope.scene.meshes[0].name, "StarterCube");
    let scene = dabi_scene::load_scene(&scene_path).expect("scene-only load works");
    assert_eq!(scene, starter_scene());

    let human = render_new_human(&dir, true);
    assert!(human.contains("terrain: default TerrainSpec"), "{human}");
    assert!(human.contains("terraproj.dabiproject"), "{human}");
    assert!(human.contains("scenes/main.dabiscene"), "{human}");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn new_without_terrain_scene_is_byte_identical_to_pre_change_save_scene() {
    let base = temp_dir("new_plain_it");
    let dir = base.join("plainproj");
    run_new(&dir).expect("run_new creates");

    let scene_path = dir.join("scenes/main.dabiscene");
    let envelope =
        dabi_scene::load_scene_file_envelope(&scene_path).expect("plain scene envelope loads");
    assert_eq!(envelope.terrain, None);
    assert_eq!(envelope.scene, starter_scene());
    let text = std::fs::read_to_string(&scene_path).expect("scene text reads");
    assert!(!text.contains("\"terrain\""), "{text}");

    // Byte-identical guarantee: the pre-change scaffold wrote via
    // `dabi_scene::save_scene`; its output for the same starter
    // scene must match the new envelope-aware no-terrain output
    // byte for byte.
    let expected_path = base.join("expected.dabiscene");
    dabi_scene::save_scene(&expected_path, &starter_scene()).expect("save_scene writes");
    let expected = std::fs::read(&expected_path).expect("expected bytes read");
    let actual = std::fs::read(&scene_path).expect("actual bytes read");
    assert_eq!(actual, expected);

    let human = render_new_human(&dir, false);
    assert_eq!(
        human,
        format!(
            "created project {} (plainproj.dabiproject, scenes/main.dabiscene)",
            dir.display()
        )
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn parse_new_template_variants() {
    // Every valid name, space and `=` forms, before or after the
    // positional.
    for (name, template) in [
        ("empty", ProjectTemplate::Empty),
        ("platformer", ProjectTemplate::Platformer),
        ("action", ProjectTemplate::Action),
        ("multiplayer", ProjectTemplate::Multiplayer),
    ] {
        for args in [
            strings(&["new", "game", "--template", name]),
            strings(&["new", "--template", name, "game"]),
            strings(&["new", "game", &format!("--template={name}")]),
        ] {
            assert_eq!(
                parse_args(&args),
                Ok(CliCommand::New {
                    dir: PathBuf::from("game"),
                    terrain: false,
                    template
                }),
                "args: {args:?}"
            );
        }
        assert_eq!(template.as_str(), name);
    }
    // Combined with --terrain, in either order.
    assert_eq!(
        parse_args(&strings(&[
            "new",
            "--terrain",
            "game",
            "--template",
            "action"
        ])),
        Ok(CliCommand::New {
            dir: PathBuf::from("game"),
            terrain: true,
            template: ProjectTemplate::Action
        })
    );
    // Duplicate --template: last wins (mirrors --target).
    assert_eq!(
        parse_args(&strings(&[
            "new",
            "game",
            "--template",
            "platformer",
            "--template",
            "action"
        ])),
        Ok(CliCommand::New {
            dir: PathBuf::from("game"),
            terrain: false,
            template: ProjectTemplate::Action
        })
    );
    assert_eq!(
        parse_args(&strings(&[
            "new",
            "game",
            "--template=action",
            "--template",
            "empty"
        ])),
        Ok(CliCommand::New {
            dir: PathBuf::from("game"),
            terrain: false,
            template: ProjectTemplate::Empty
        })
    );
}

#[test]
fn parse_new_template_errors() {
    let cases: Vec<(Vec<String>, UsageError)> = vec![
        (
            strings(&["new", "game", "--template", "bogus"]),
            UsageError::InvalidFlagValue("--template", "bogus".to_owned()),
        ),
        (
            strings(&["new", "game", "--template=bogus"]),
            UsageError::InvalidFlagValue("--template", "bogus".to_owned()),
        ),
        // Mobile is rejected: it is an export target, not scene
        // content (see ProjectTemplate docs).
        (
            strings(&["new", "game", "--template", "mobile"]),
            UsageError::InvalidFlagValue("--template", "mobile".to_owned()),
        ),
        (
            strings(&["new", "game", "--template", "Platformer"]),
            UsageError::InvalidFlagValue("--template", "Platformer".to_owned()),
        ),
        (
            strings(&["new", "game", "--template="]),
            UsageError::InvalidFlagValue("--template", String::new()),
        ),
        (
            strings(&["new", "game", "--template"]),
            UsageError::MissingFlagValue("--template"),
        ),
        (
            strings(&["new", "--template", "action"]),
            UsageError::MissingArgument("<dir>"),
        ),
    ];
    for (args, expected) in cases {
        assert_eq!(parse_args(&args), Err(expected), "args: {args:?}");
    }
    // The invalid-template message lists the valid names.
    let message = UsageError::InvalidFlagValue("--template", "bogus".to_owned()).to_string();
    assert!(message.contains("--template"), "{message}");
    assert!(message.contains("\"bogus\""), "{message}");
    assert!(
        message.contains("empty, platformer, action, multiplayer"),
        "{message}"
    );
}

#[test]
fn template_platformer_and_action_contents_counts_bounds_and_bodies() {
    let starter = starter_scene();
    // Empty is exactly today's starter scene.
    assert_eq!(template_scene(ProjectTemplate::Empty), starter);

    // Platformer: starter + ground + 2 platforms, static bodies.
    let plat = template_scene(ProjectTemplate::Platformer);
    let mesh_names: Vec<&str> = plat.meshes.iter().map(|mesh| mesh.name.as_str()).collect();
    assert_eq!(
        mesh_names,
        ["StarterCube", "Ground", "Platform1", "Platform2"]
    );
    assert_eq!(plat.meshes[0], starter.meshes[0]);
    let node_names: Vec<&str> = plat.nodes.iter().map(|node| node.name.as_str()).collect();
    assert_eq!(
        node_names,
        ["StarterCube", "Ground", "Platform1", "Platform2"]
    );
    let translations: Vec<[f32; 3]> = plat.nodes.iter().map(|node| node.translation).collect();
    assert_eq!(
        translations,
        [
            [0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [-3.0, 1.5, -2.0],
            [3.0, 2.5, 2.0]
        ]
    );
    // Mesh bounds (centred on origin; node translation places them).
    assert_eq!(plat.meshes[1].bounds_min, [-8.0, -0.5, -4.0]);
    assert_eq!(plat.meshes[1].bounds_max, [8.0, 0.5, 4.0]);
    assert_eq!(plat.meshes[2].bounds_min, [-1.5, -0.25, -1.0]);
    assert_eq!(plat.meshes[2].bounds_max, [1.5, 0.25, 1.0]);
    assert_eq!(plat.meshes[2].triangle_count(), 12);
    assert_eq!(plat.meshes[3].bounds_min, plat.meshes[2].bounds_min);
    assert_eq!(plat.meshes[3].bounds_max, plat.meshes[2].bounds_max);
    // Ground top (world) meets the starter cube bottom exactly.
    assert_eq!(starter.meshes[0].bounds_min, [-0.5, -0.5, -0.5]);
    assert_eq!(
        plat.nodes[1].translation[1] + plat.meshes[1].bounds_max[1],
        -0.5
    );
    // One static cuboid body per added mesh, half extents matching.
    assert_eq!(plat.bodies.len(), 3);
    for (body, (node, half)) in plat.bodies.iter().zip([
        (1_usize, [8.0, 0.5, 4.0]),
        (2_usize, [1.5, 0.25, 1.0]),
        (3_usize, [1.5, 0.25, 1.0]),
    ]) {
        assert_eq!(body.node, node);
        assert_eq!(body.kind, BodyKindData::Static);
        assert_eq!(body.shape, ShapeData::Cuboid { half_extents: half });
        assert!(!body.ccd);
        assert_eq!(plat.meshes[node].bounds_max, half);
        assert_eq!(plat.nodes[node].mesh, Some(node));
    }

    // Action: starter + 3 unit prop cubes, no bodies.
    let action = template_scene(ProjectTemplate::Action);
    let mesh_names: Vec<&str> = action
        .meshes
        .iter()
        .map(|mesh| mesh.name.as_str())
        .collect();
    assert_eq!(
        mesh_names,
        ["StarterCube", "PropCube1", "PropCube2", "PropCube3"]
    );
    let translations: Vec<[f32; 3]> = action.nodes.iter().map(|node| node.translation).collect();
    assert_eq!(
        translations,
        [
            [0.0, 0.0, 0.0],
            [3.0, 0.5, -2.0],
            [-4.0, 0.5, 1.0],
            [0.0, 0.5, 5.0]
        ]
    );
    for mesh in &action.meshes[1..] {
        assert_eq!(mesh.bounds_min, [-0.5, -0.5, -0.5]);
        assert_eq!(mesh.bounds_max, [0.5, 0.5, 0.5]);
        assert_eq!(mesh.triangle_count(), 12);
    }
    assert_eq!(action.bodies, [] as [dabi_asset_types::BodyDef; 0]);
}

#[test]
fn template_multiplayer_contents_and_terrain_implication() {
    let starter = starter_scene();
    // Multiplayer: starter mesh only, 4 mesh-less spawn markers.
    let multi = template_scene(ProjectTemplate::Multiplayer);
    assert_eq!(multi.meshes.len(), 1);
    assert_eq!(multi.meshes[0], starter.meshes[0]);
    assert_eq!(multi.nodes.len(), 5);
    let spawns: Vec<(&str, [f32; 3])> = multi.nodes[1..]
        .iter()
        .map(|node| (node.name.as_str(), node.translation))
        .collect();
    assert_eq!(
        spawns,
        [
            ("Spawn1", [0.0, 0.0, -6.0]),
            ("Spawn2", [6.0, 0.0, 0.0]),
            ("Spawn3", [0.0, 0.0, 6.0]),
            ("Spawn4", [-6.0, 0.0, 0.0]),
        ]
    );
    assert!(multi.nodes[1..].iter().all(|node| node.mesh.is_none()));
    assert_eq!(multi.bodies, [] as [dabi_asset_types::BodyDef; 0]);

    // Terrain implication matrix (pure).
    for (template, implies) in [
        (ProjectTemplate::Empty, false),
        (ProjectTemplate::Platformer, false),
        (ProjectTemplate::Action, true),
        (ProjectTemplate::Multiplayer, false),
    ] {
        assert_eq!(template.implies_terrain(), implies, "{template:?}");
        assert_eq!(template_implies_terrain(template), implies);
        assert_eq!(template.effective_terrain(false), implies);
        assert!(template.effective_terrain(true));
        assert_eq!(
            NewOptions {
                terrain: false,
                template
            }
            .effective_terrain(),
            implies
        );
        assert!(
            NewOptions {
                terrain: true,
                template
            }
            .effective_terrain()
        );
    }
}

#[test]
fn new_template_scaffolds_terrain_matrix_and_byte_identity_defaults() {
    let base = temp_dir("new_tpl_matrix");
    let default_dir = NewOptions::default();

    // Default via run_new vs explicit --template empty: same bytes.
    let plain_dir = base.join("plainx");
    run_new(&plain_dir).expect("plain scaffold");
    let plain_bytes = std::fs::read(plain_dir.join("scenes/main.dabiscene")).expect("plain reads");

    for (name, opts, terrain_some) in [
        (
            "emptyx",
            NewOptions {
                terrain: false,
                template: ProjectTemplate::Empty,
            },
            false,
        ),
        (
            "emptyt",
            NewOptions {
                terrain: true,
                template: ProjectTemplate::Empty,
            },
            true,
        ),
        (
            "platx",
            NewOptions {
                terrain: false,
                template: ProjectTemplate::Platformer,
            },
            false,
        ),
        (
            "platt",
            NewOptions {
                terrain: true,
                template: ProjectTemplate::Platformer,
            },
            true,
        ),
        (
            "actx",
            NewOptions {
                terrain: false,
                template: ProjectTemplate::Action,
            },
            true,
        ),
        (
            "actt",
            NewOptions {
                terrain: true,
                template: ProjectTemplate::Action,
            },
            true,
        ),
        (
            "multx",
            NewOptions {
                terrain: false,
                template: ProjectTemplate::Multiplayer,
            },
            false,
        ),
        (
            "multt",
            NewOptions {
                terrain: true,
                template: ProjectTemplate::Multiplayer,
            },
            true,
        ),
    ] {
        let dir = base.join(name);
        run_new_opts(&dir, &opts).expect("template scaffold");
        let envelope = dabi_scene::load_scene_file_envelope(&dir.join("scenes/main.dabiscene"))
            .expect("template envelope loads");
        assert_eq!(
            envelope.terrain,
            terrain_some.then_some(dabi_scene_types::TerrainSpec::default()),
            "dir {name}"
        );
        assert_eq!(envelope.scene, template_scene(opts.template), "dir {name}");
        assert!(!envelope.scene.meshes.is_empty(), "dir {name}");
        if opts.template == ProjectTemplate::Empty && !opts.terrain {
            let bytes = std::fs::read(dir.join("scenes/main.dabiscene")).expect("empty bytes read");
            assert_eq!(
                bytes, plain_bytes,
                "--template empty must equal no-flag bytes"
            );
            assert_eq!(opts, default_dir);
        }
    }

    // Action with and without --terrain: identical scene bytes
    // (terrain implied either way, deterministic content).
    let action_implied_bytes =
        std::fs::read(base.join("actx/scenes/main.dabiscene")).expect("act reads");
    let action_flag_bytes =
        std::fs::read(base.join("actt/scenes/main.dabiscene")).expect("actt reads");
    assert_eq!(action_implied_bytes, action_flag_bytes);

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn render_new_template_notes_only_for_nondefault() {
    let dir = Path::new("someproj");
    let historical_plain = format!(
        "created project {} (someproj.dabiproject, scenes/main.dabiscene)",
        dir.display()
    );
    let historical_terrain = format!(
        "created project {} (someproj.dabiproject, scenes/main.dabiscene, terrain: default TerrainSpec)",
        dir.display()
    );
    // Empty template keeps the historical lines exactly.
    assert_eq!(
        render_new_human_with_template(dir, false, ProjectTemplate::Empty),
        historical_plain
    );
    assert_eq!(render_new_human(dir, false), historical_plain);
    assert_eq!(
        render_new_human_with_template(dir, true, ProjectTemplate::Empty),
        historical_terrain
    );
    assert_eq!(render_new_human(dir, true), historical_terrain);

    let plat = render_new_human_with_template(dir, false, ProjectTemplate::Platformer);
    assert_eq!(
        plat,
        format!(
            "created project {} (someproj.dabiproject, scenes/main.dabiscene, template: platformer)",
            dir.display()
        )
    );
    assert!(!plat.contains("terrain"));

    let action = render_new_human_with_template(dir, true, ProjectTemplate::Action);
    assert!(
        action.contains(", template: action, terrain: default TerrainSpec"),
        "{action}"
    );
    let multi = render_new_human_with_template(dir, false, ProjectTemplate::Multiplayer);
    assert!(multi.contains(", template: multiplayer"), "{multi}");
    assert!(!multi.contains("terrain"));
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
fn binary_new_terrain_flag_scaffolds_terrain_project() {
    // Tag deliberately avoids the word for the plain-output assert.
    let base = temp_dir("new_bin_flag");
    let dir = base.join("flagproj");
    let dir_arg = dir.to_string_lossy().into_owned();

    let plain_arg = base.join("plainproj").to_string_lossy().into_owned();
    let plain = run_bin(&["new", &plain_arg]);
    assert_eq!(plain.status.code(), Some(0), "{}", stderr(&plain));
    let plain_text = stdout(&plain);
    assert!(plain_text.contains("created project"), "{plain_text}");
    assert!(!plain_text.contains("terrain"), "{plain_text}");

    let output = run_bin(&["new", &dir_arg, "--terrain"]);
    assert_eq!(output.status.code(), Some(0), "{}", stderr(&output));
    let text = stdout(&output);
    assert!(text.contains("created project"), "{text}");
    assert!(text.contains("flagproj.dabiproject"), "{text}");
    assert!(text.contains("scenes/main.dabiscene"), "{text}");
    assert!(text.contains("terrain: default TerrainSpec"), "{text}");

    let envelope = dabi_scene::load_scene_file_envelope(&dir.join("scenes/main.dabiscene"))
        .expect("binary terrain scene loads");
    assert_eq!(
        envelope.terrain,
        Some(dabi_scene_types::TerrainSpec::default())
    );
    assert_eq!(envelope.scene, starter_scene());

    for args in [
        &["new", &dir_arg, "--bogus"][..],
        &["new", &dir_arg, "extra"][..],
    ] {
        let usage = run_bin(args);
        assert_eq!(usage.status.code(), Some(2), "args: {args:?}");
        assert!(stderr(&usage).contains("Usage:"), "{}", stderr(&usage));
        assert!(stderr(&usage).contains("[--terrain]"), "{}", stderr(&usage));
    }

    let help = run_bin(&["--help"]);
    assert_eq!(help.status.code(), Some(0));
    assert!(
        stdout(&help).contains("dabi new <dir> [--terrain]"),
        "{}",
        stdout(&help)
    );
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn binary_new_template_scaffolds_and_unknown_template_exit2() {
    // Tag deliberately avoids the word for the plain-output assert.
    let base = temp_dir("new_tpl_bin");

    // Plain (no flag) vs explicit --template empty: same scene bytes.
    let plain_dir = base.join("plainbin");
    let plain_arg = plain_dir.to_string_lossy().into_owned();
    let plain = run_bin(&["new", &plain_arg]);
    assert_eq!(plain.status.code(), Some(0), "{}", stderr(&plain));
    assert!(!stdout(&plain).contains("template:"));
    assert!(!stdout(&plain).contains("terrain"));

    let empty_dir = base.join("emptybin");
    let empty_arg = empty_dir.to_string_lossy().into_owned();
    let empty_out = run_bin(&["new", &empty_arg, "--template", "empty"]);
    assert_eq!(empty_out.status.code(), Some(0), "{}", stderr(&empty_out));
    assert!(!stdout(&empty_out).contains("template:"));
    assert_eq!(
        std::fs::read(empty_dir.join("scenes/main.dabiscene")).expect("empty scene reads"),
        std::fs::read(plain_dir.join("scenes/main.dabiscene")).expect("plain scene reads")
    );

    // Platformer: exit 0, template note, no terrain note.
    let plat_dir = base.join("platbin");
    let plat_arg = plat_dir.to_string_lossy().into_owned();
    let plat = run_bin(&["new", &plat_arg, "--template", "platformer"]);
    assert_eq!(plat.status.code(), Some(0), "{}", stderr(&plat));
    let plat_text = stdout(&plat);
    assert!(plat_text.contains(", template: platformer"), "{plat_text}");
    assert!(!plat_text.contains("terrain: default"), "{plat_text}");
    let plat_env = dabi_scene::load_scene_file_envelope(&plat_dir.join("scenes/main.dabiscene"))
        .expect("platformer scene loads");
    assert_eq!(plat_env.terrain, None);
    assert_eq!(plat_env.scene, template_scene(ProjectTemplate::Platformer));
    assert_eq!(plat_env.scene.meshes.len(), 4);
    assert_eq!(plat_env.scene.bodies.len(), 3);

    // Action (via = form): implies terrain in output and envelope.
    let act_dir = base.join("actbin");
    let act_arg = act_dir.to_string_lossy().into_owned();
    let act = run_bin(&["new", &act_arg, "--template=action"]);
    assert_eq!(act.status.code(), Some(0), "{}", stderr(&act));
    let act_text = stdout(&act);
    assert!(act_text.contains(", template: action"), "{act_text}");
    assert!(
        act_text.contains("terrain: default TerrainSpec"),
        "{act_text}"
    );
    let act_env = dabi_scene::load_scene_file_envelope(&act_dir.join("scenes/main.dabiscene"))
        .expect("action scene loads");
    assert_eq!(
        act_env.terrain,
        Some(dabi_scene_types::TerrainSpec::default())
    );
    assert_eq!(act_env.scene, template_scene(ProjectTemplate::Action));

    // Unknown / mobile / missing-value templates: exit 2, the
    // valid names are listed, and no project is created.
    for (label, extra) in [
        ("bogusbin", &["--template", "bogus"][..]),
        ("mobilebin", &["--template", "mobile"][..]),
        ("missingbin", &["--template"][..]),
    ] {
        let dir = base.join(label);
        let dir_arg = dir.to_string_lossy().into_owned();
        let mut args = vec!["new", dir_arg.as_str()];
        args.extend_from_slice(extra);
        let usage = run_bin(&args);
        assert_eq!(usage.status.code(), Some(2), "args: {args:?}");
        let err_text = stderr(&usage);
        assert!(err_text.contains("--template"), "{err_text}");
        assert!(err_text.contains("Usage:"), "{err_text}");
        assert!(err_text.contains("[--template <name>]"), "{err_text}");
        assert!(!dir.exists(), "no scaffold on usage error: {label}");
    }
    let bogus = run_bin(&[
        "new",
        &base.join("bogusbin2").to_string_lossy(),
        "--template",
        "bogus",
    ]);
    assert_eq!(bogus.status.code(), Some(2));
    assert!(
        stderr(&bogus).contains("empty, platformer, action, multiplayer"),
        "{}",
        stderr(&bogus)
    );
    let mobile = run_bin(&[
        "new",
        &base.join("mobilebin2").to_string_lossy(),
        "--template",
        "mobile",
    ]);
    assert_eq!(mobile.status.code(), Some(2));
    assert!(
        stderr(&mobile).contains("mobile template"),
        "{}",
        stderr(&mobile)
    );

    let help = run_bin(&["--help"]);
    assert_eq!(help.status.code(), Some(0));
    assert!(
        stdout(&help).contains("dabi new <dir> [--terrain] [--template <name>]"),
        "{}",
        stdout(&help)
    );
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

// -- Binary `run`: save-flag forwarding to a fake runtime --

#[cfg(unix)]
fn write_run_fake_runtime(dir: &Path, argv_file: &Path) -> PathBuf {
    use std::os::unix::fs::PermissionsExt as _;
    let script = dir.join("fake_runtime_bin");
    std::fs::write(
        &script,
        format!(
            "#!/bin/sh\nprintf '%s\\n' \"$@\" > '{}'\nexit 7\n",
            argv_file.display()
        ),
    )
    .expect("write fake runtime script");
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755))
        .expect("mark fake runtime executable");
    script
}

#[cfg(unix)]
#[test]
fn binary_run_forwards_save_flags_to_fake_runtime() {
    let dir = temp_dir("run_bin_save");
    let scene = dir.join("scene.glb");
    std::fs::write(&scene, b"fake scene").expect("write scene file");
    let argv_file = dir.join("argv.txt");
    let script = write_run_fake_runtime(&dir, &argv_file);
    let scene_arg = scene.to_string_lossy().into_owned();
    let script_arg = script.to_string_lossy().into_owned();

    // With both save flags: argv is scene, then the forwarded flags;
    // the binary prints the save line and propagates exit code 7.
    let output = run_bin(&[
        "run",
        &scene_arg,
        "--runtime-bin",
        &script_arg,
        "--save-slot",
        "hero",
        "--slot-dir",
        "out/saves",
    ]);
    assert_eq!(output.status.code(), Some(7), "{}", stderr(&output));
    assert!(
        stdout(&output).contains("save-on-exit: slot=hero dir=out/saves"),
        "{}",
        stdout(&output)
    );
    let recorded = std::fs::read_to_string(&argv_file).expect("argv file written by script");
    let argv: Vec<&str> = recorded.lines().collect();
    assert_eq!(
        argv,
        vec![
            scene.display().to_string().as_str(),
            "--save-slot",
            "hero",
            "--slot-dir",
            "out/saves"
        ]
    );

    // Without flags: argv byte-identical to the legacy form and no
    // save line on stdout.
    let plain = run_bin(&["run", &scene_arg, "--runtime-bin", &script_arg]);
    assert_eq!(plain.status.code(), Some(7), "{}", stderr(&plain));
    assert!(
        !stdout(&plain).contains("save-on-exit"),
        "{}",
        stdout(&plain)
    );
    let recorded = std::fs::read_to_string(&argv_file).expect("argv file rewritten by script");
    let argv: Vec<&str> = recorded.lines().collect();
    assert_eq!(argv, vec![scene.display().to_string().as_str()]);

    // Slot only: no --slot-dir forwarded (the runtime defaults it),
    // and the announcement names the runtime default.
    let slot_only = run_bin(&[
        "run",
        &scene_arg,
        "--runtime-bin",
        &script_arg,
        "--save-slot",
        "hero",
    ]);
    assert_eq!(slot_only.status.code(), Some(7), "{}", stderr(&slot_only));
    assert!(
        stdout(&slot_only).contains("save-on-exit: slot=hero dir=saves (runtime default)"),
        "{}",
        stdout(&slot_only)
    );
    let recorded = std::fs::read_to_string(&argv_file).expect("argv file rewritten by script");
    let argv: Vec<&str> = recorded.lines().collect();
    assert_eq!(
        argv,
        vec![scene.display().to_string().as_str(), "--save-slot", "hero"]
    );
    let _ = std::fs::remove_dir_all(&dir);
}

// -- Binary `validate` / `formats` / `open` --

#[test]
fn binary_validate_project_scene_and_pak_exit_codes() {
    let base = temp_dir("validate_bin");
    let project = base.join("binval");
    run_new(&project).expect("run_new scaffolds");

    // Project dir: exit 0, human report on stdout.
    let project_arg = project.to_string_lossy().into_owned();
    let ok = run_bin(&["validate", &project_arg]);
    assert_eq!(ok.status.code(), Some(0), "{}", stderr(&ok));
    let text = stdout(&ok);
    assert!(text.contains("kind: project"), "{text}");
    assert!(text.contains("valid: true"), "{text}");
    assert!(text.contains("project: binval"), "{text}");

    // Same target as JSON: parses back to the same report.
    let json_out = run_bin(&["validate", &project_arg, "--json"]);
    assert_eq!(json_out.status.code(), Some(0), "{}", stderr(&json_out));
    let parsed: ValidateReport =
        serde_json::from_str(&stdout(&json_out)).expect("validate JSON parses");
    assert!(parsed.valid);
    assert_eq!(parsed, run_validate(&project));

    // Exported pak validates (manifest-guided scene resolve).
    run_export(&project, ExportTarget::Desktop, None, false, None).expect("export");
    let pak_arg = project
        .join("dist/assets.dabipak")
        .to_string_lossy()
        .into_owned();
    let pak_out = run_bin(&["validate", &pak_arg]);
    assert_eq!(pak_out.status.code(), Some(0), "{}", stderr(&pak_out));
    assert!(
        stdout(&pak_out).contains("kind: pak"),
        "{}",
        stdout(&pak_out)
    );
    assert!(
        stdout(&pak_out).contains("pack_target: desktop"),
        "{}",
        stdout(&pak_out)
    );

    // Corrupt scene: report on stdout with the error, exit 1.
    let junk = base.join("junk.dabiscene");
    std::fs::write(&junk, b"not a scene").expect("junk scene writes");
    let junk_arg = junk.to_string_lossy().into_owned();
    let bad = run_bin(&["validate", &junk_arg]);
    assert_eq!(bad.status.code(), Some(1));
    assert!(stdout(&bad).contains("valid: false"), "{}", stdout(&bad));
    assert!(stdout(&bad).contains("error: load "), "{}", stdout(&bad));
    // The library rendering agrees with the binary's human output.
    assert!(render_validate_human(&run_validate(&junk)).contains("valid: false"));

    // Missing path: exit 1, structured not-found error.
    let missing = run_bin(&["validate", "/nonexistent/dabi_missing_proj"]);
    assert_eq!(missing.status.code(), Some(1));
    assert!(
        stdout(&missing).contains("validate target not found"),
        "{}",
        stdout(&missing)
    );

    // Usage errors exit 2 with usage on stderr.
    for args in [
        &["validate"][..],
        &["validate", &project_arg, "extra"][..],
        &["validate", &project_arg, "--bogus"][..],
    ] {
        let usage = run_bin(args);
        assert_eq!(usage.status.code(), Some(2), "args: {args:?}");
        assert!(stderr(&usage).contains("Usage:"), "{}", stderr(&usage));
        assert!(
            stderr(&usage).contains("dabi validate <path>"),
            "{}",
            stderr(&usage)
        );
    }
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn binary_formats_listing_and_json_exit0() {
    let human = run_bin(&["formats"]);
    assert_eq!(human.status.code(), Some(0), "{}", stderr(&human));
    let text = stdout(&human);
    assert!(text.contains("format: glb (import;"), "{text}");
    assert!(text.contains("format: usda (import;"), "{text}");
    assert!(text.contains("binary USD"), "{text}");
    assert!(text.contains("format: dabipak (export;"), "{text}");
    assert!(text.contains("format: ktx2/bc7 (cook;"), "{text}");
    assert!(text.contains("format: ktx2/astc4x4 (cook;"), "{text}");
    assert!(text.contains("external textures are rejected"), "{text}");

    let json_out = run_bin(&["formats", "--json"]);
    assert_eq!(json_out.status.code(), Some(0), "{}", stderr(&json_out));
    let parsed: FormatsReport =
        serde_json::from_str(&stdout(&json_out)).expect("formats JSON parses");
    assert!(parsed.formats.len() >= 12, "{}", stdout(&json_out));
    assert!(
        parsed
            .formats
            .iter()
            .any(|info| info.format == "fbx" && info.category == "import")
    );

    for args in [&["formats", "extra"][..], &["formats", "--bogus"][..]] {
        let usage = run_bin(args);
        assert_eq!(usage.status.code(), Some(2), "args: {args:?}");
        assert!(stderr(&usage).contains("Usage:"), "{}", stderr(&usage));
        assert!(
            stderr(&usage).contains("dabi formats"),
            "{}",
            stderr(&usage)
        );
    }

    // --help advertises the new commands.
    let help = run_bin(&["--help"]);
    assert_eq!(help.status.code(), Some(0));
    let help_text = stdout(&help);
    assert!(help_text.contains("dabi validate <path>"), "{help_text}");
    assert!(help_text.contains("dabi formats"), "{help_text}");
    assert!(help_text.contains("dabi open <project>"), "{help_text}");
}

/// Fake editor script recording argv (cfg(unix)); exits `exit_code`.
#[cfg(unix)]
fn write_fake_editor(dir: &Path, argv_file: &Path, exit_code: i32) -> PathBuf {
    use std::os::unix::fs::PermissionsExt as _;
    let script = dir.join("fake_editor_bin");
    std::fs::write(
        &script,
        format!(
            "#!/bin/sh\nprintf '%s\\n' \"$@\" > '{}'\nexit {exit_code}\n",
            argv_file.display()
        ),
    )
    .expect("write fake editor script");
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755))
        .expect("mark fake editor executable");
    script
}

#[cfg(unix)]
#[test]
fn binary_open_fake_editor_via_flag_and_env() {
    let dir = temp_dir("open_bin");
    let project = dir.join("openproj");
    run_new(&project).expect("run_new scaffolds");
    let argv_file = dir.join("argv.txt");
    let script = write_fake_editor(&dir, &argv_file, 3);
    let project_arg = project.to_string_lossy().into_owned();
    let script_arg = script.to_string_lossy().into_owned();

    // Explicit --editor-bin: argv is --project <dir>, the child's
    // exit code (3) propagates, and the summary line names them.
    let output = run_bin(&["open", &project_arg, "--editor-bin", &script_arg]);
    assert_eq!(output.status.code(), Some(3), "{}", stderr(&output));
    let text = stdout(&output);
    assert!(text.contains("mode: project"), "{text}");
    assert!(text.contains("exit_code: 3"), "{text}");
    assert!(text.contains(&project_arg), "{text}");
    let recorded = std::fs::read_to_string(&argv_file).expect("argv file written by script");
    let argv: Vec<&str> = recorded.lines().collect();
    assert_eq!(argv, vec!["--project", project_arg.as_str()]);

    // $DABI_EDITOR_BIN pin (no flag): same argv recorded.
    let env_out = Command::new(env!("CARGO_BIN_EXE_dabi_cli"))
        .args(["open", &project_arg])
        .env("DABI_EDITOR_BIN", &script_arg)
        .output()
        .expect("run dabi_cli binary with editor env pin");
    assert_eq!(env_out.status.code(), Some(3), "{}", stderr(&env_out));
    let recorded = std::fs::read_to_string(&argv_file).expect("argv file rewritten by script");
    let argv: Vec<&str> = recorded.lines().collect();
    assert_eq!(argv, vec!["--project", project_arg.as_str()]);

    // A file target launches with --model <file>.
    let model_arg = project.join("scenes/main.dabiscene");
    let model_str = model_arg.to_string_lossy().into_owned();
    let model_out = run_bin(&["open", &model_str, "--editor-bin", &script_arg]);
    assert_eq!(model_out.status.code(), Some(3), "{}", stderr(&model_out));
    assert!(
        stdout(&model_out).contains("mode: model"),
        "{}",
        stdout(&model_out)
    );
    let recorded = std::fs::read_to_string(&argv_file).expect("argv file rewritten by script");
    let argv: Vec<&str> = recorded.lines().collect();
    assert_eq!(argv, vec!["--model", model_str.as_str()]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn binary_open_missing_editor_and_target_exit1() {
    let dir = temp_dir("open_bin_errs");
    let project = dir.join("errproj");
    run_new(&project).expect("run_new scaffolds");
    let project_arg = project.to_string_lossy().into_owned();

    // Explicit missing editor binary: loud error, exit 1, no fake
    // success (the error names the flag and the path).
    let missing_bin = dir.join("no-such-editor");
    let missing_bin_arg = missing_bin.to_string_lossy().into_owned();
    let output = run_bin(&["open", &project_arg, "--editor-bin", &missing_bin_arg]);
    assert_eq!(output.status.code(), Some(1));
    assert!(
        stderr(&output).contains("--editor-bin"),
        "{}",
        stderr(&output)
    );
    assert!(
        stderr(&output).contains("editor binary not found"),
        "{}",
        stderr(&output)
    );

    // Missing target: exit 1 naming it (checked before locating).
    let missing_target = run_bin(&["open", "/nonexistent/dabi_missing_proj"]);
    assert_eq!(missing_target.status.code(), Some(1));
    assert!(
        stderr(&missing_target).contains("target not found"),
        "{}",
        stderr(&missing_target)
    );

    // Usage errors exit 2.
    for args in [
        &["open"][..],
        &["open", &project_arg, "--editor-bin"][..],
        &["open", &project_arg, "--bogus"][..],
    ] {
        let usage = run_bin(args);
        assert_eq!(usage.status.code(), Some(2), "args: {args:?}");
        assert!(stderr(&usage).contains("Usage:"), "{}", stderr(&usage));
        assert!(
            stderr(&usage).contains("dabi open <project>"),
            "{}",
            stderr(&usage)
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn binary_run_save_flag_usage_errors_exit2() {
    // Parse fails before any scene/runtime check, so the scene path
    // need not exist; every case must exit 2 with usage on stderr.
    for args in [
        &["run", "scene.glb", "--slot-dir", "out"][..],
        &["run", "scene.glb", "--slot-dir=out"][..],
        &["run", "scene.glb", "--save-slot"][..],
        &["run", "scene.glb", "--save-slot", ""][..],
        &["run", "scene.glb", "--save-slot="][..],
        &["run", "scene.glb", "--save-slot", "hero", "--slot-dir"][..],
    ] {
        let output = run_bin(args);
        assert_eq!(output.status.code(), Some(2), "args: {args:?}");
        assert!(stderr(&output).contains("Usage:"), "{}", stderr(&output));
        assert!(
            stderr(&output).contains("--save-slot"),
            "{}",
            stderr(&output)
        );
    }
}

// -- Import / cook commands --

/// `KTX2` file identifier (`«KTX 20»` + `\xBB\r\n\x1A\n` framing).
/// (The tiny-PNG fixture above, `TINY_PNG_2X2_RED`, is reused.)
const KTX2_MAGIC: [u8; 12] = [
    0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A,
];

#[test]
fn import_box_glb_writes_envelope_collision_and_force() {
    let base = temp_dir("import_box");
    let project = base.join("importproj");
    run_new(&project).expect("run_new scaffolds");
    let asset = fixture("glb/Box.glb");

    let summary: ImportSummary =
        run_import(&asset, &project, None, false).expect("Box.glb imports into project");
    assert_eq!(summary.format, "glb");
    assert_eq!(summary.project, "importproj");
    assert_eq!(summary.meshes, 1);
    assert_eq!(summary.triangles, 12);
    let written = project.join("scenes/Box.dabiscene");
    assert_eq!(summary.written_scene, written.display().to_string());
    assert!(written.is_file(), "written scene must exist");
    assert!(summary.bytes > 0);
    assert_eq!(
        summary.bytes,
        u64::try_from(std::fs::read(&written).expect("written scene reads").len())
            .expect("scene length fits u64")
    );
    let envelope = dabi_scene::load_scene_file_envelope(&written).expect("envelope loads");
    assert_eq!(envelope.format_version, 1);
    assert_eq!(envelope.scene.meshes.len(), 1);
    assert!(envelope.terrain.is_none());

    let human = render_import_human(&summary);
    assert!(human.contains("format: glb"), "{human}");
    assert!(human.contains("meshes: 1"), "{human}");
    assert!(human.contains("written_scene:"), "{human}");

    // JSON shape + round-trip through the derived Deserialize.
    let json: serde_json::Value =
        serde_json::from_str(&summary.to_json_pretty()).expect("import JSON parses");
    assert_eq!(json["format"], "glb");
    assert_eq!(json["meshes"], 1);
    assert_eq!(json["triangles"], 12);
    assert_eq!(json["written_scene"], written.display().to_string());
    assert!(json["bytes"].as_u64().expect("bytes number") > 0);
    let back: ImportSummary =
        serde_json::from_str(&summary.to_json_pretty()).expect("import JSON parses back");
    assert_eq!(back, summary);

    // Collision: refused without --force, byte-identical file kept.
    let before = std::fs::read(&written).expect("scene reads before collision");
    let error = run_import(&asset, &project, None, false)
        .expect_err("second import without force must refuse overwrite");
    assert!(error.contains("refusing to overwrite"), "{error}");
    assert!(error.contains("--force"), "{error}");
    assert!(error.contains("Box.dabiscene"), "{error}");
    assert_eq!(
        std::fs::read(&written).expect("scene reads after refusal"),
        before,
        "refused overwrite must not touch the existing scene"
    );

    // --force overwrites (deterministic bytes: same import, same file).
    let forced = run_import(&asset, &project, None, true).expect("forced import overwrites");
    assert_eq!(forced.meshes, 1);
    assert_eq!(
        std::fs::read(&written).expect("scene reads after force"),
        before
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn import_out_scene_traversal_rejected_and_nested_ok() {
    let base = temp_dir("import_traversal");
    let project = base.join("travproj");
    run_new(&project).expect("run_new scaffolds");
    let asset = fixture("glb/Box.glb");

    for bad in [
        "../escape.dabiscene",
        "sub/../../escape.dabiscene",
        "/tmp/evil.dabiscene",
    ] {
        let error = run_import(&asset, &project, Some(Path::new(bad)), false)
            .expect_err("escaping --out-scene must be rejected");
        assert!(
            error.contains("escape") || error.contains("relative"),
            "{bad}: {error}"
        );
        assert!(
            !project.join("escape.dabiscene").exists(),
            "no file may be written for {bad}"
        );
    }
    let dot_error = run_import(&asset, &project, Some(Path::new(".")), false)
        .expect_err("bare . --out-scene must be rejected");
    assert!(dot_error.contains("--out-scene"), "{dot_error}");

    // A nested relative path under scenes/ is created with parents.
    let summary = run_import(
        &asset,
        &project,
        Some(Path::new("sub/dir/custom.dabiscene")),
        false,
    )
    .expect("nested --out-scene imports");
    let written = project.join("scenes/sub/dir/custom.dabiscene");
    assert_eq!(summary.written_scene, written.display().to_string());
    assert!(written.is_file());
    let envelope = dabi_scene::load_scene_file_envelope(&written).expect("nested loads");
    assert_eq!(envelope.scene.meshes.len(), 1);

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn import_wav_rejected_missing_project_and_missing_asset() {
    let base = temp_dir("import_rejects");
    let project = base.join("rejproj");
    run_new(&project).expect("run_new scaffolds");
    let asset = fixture("glb/Box.glb");

    // wav: rejected with the documented message before any write.
    let wav = base.join("tone.wav");
    std::fs::write(&wav, b"RIFF....WAVE").expect("wav fixture writes");
    let error = run_import(&wav, &project, None, false).expect_err("wav import must be rejected");
    assert!(
        error.contains("audio import into scene not supported by dabi import"),
        "{error}"
    );
    assert!(!project.join("scenes/tone.dabiscene").exists());

    // Missing loadable manifest: error names the project path.
    let manifestless = base.join("bareproj");
    std::fs::create_dir_all(&manifestless).expect("bare project dir");
    let error = run_import(&asset, &manifestless, None, false)
        .expect_err("project without manifest must err");
    assert!(error.contains("load project manifest"), "{error}");
    assert!(
        error.contains(&manifestless.display().to_string()),
        "{error}"
    );

    // Missing asset file in a valid project: read error, no scene.
    let missing = base.join("missing.glb");
    let error = run_import(&missing, &project, None, false).expect_err("missing asset must err");
    assert!(error.contains("failed to read"), "{error}");
    assert!(error.contains("missing.glb"), "{error}");
    assert!(!project.join("scenes/missing.dabiscene").exists());

    // Unsupported extension: typed CLI error, no scene.
    let bin = base.join("model.bin");
    std::fs::write(&bin, b"nope").expect("bin fixture writes");
    let error = run_import(&bin, &project, None, false).expect_err("bin must be unsupported");
    assert!(error.contains("unsupported import format: bin"), "{error}");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn cook_tiny_png_happy_targets_overwrite_and_parent() {
    let base = temp_dir("cook_png");
    let input = base.join("red.png");
    std::fs::write(&input, TINY_PNG_2X2_RED).expect("tiny png writes");
    let out = base.join("red.ktx2");

    let summary: CookSummary =
        run_cook(&input, &out, ExportTarget::Desktop, false).expect("tiny png cooks (desktop)");
    assert_eq!(summary.target, ExportTarget::Desktop);
    assert_eq!(summary.width, 2);
    assert_eq!(summary.height, 2);
    assert!(summary.bytes > 0);
    assert_eq!(summary.key.len(), 64, "cook key is 64 hex chars");
    assert!(
        summary
            .key
            .chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
        "cook key must be lowercase hex: {}",
        summary.key
    );
    let blob = std::fs::read(&out).expect("ktx2 reads");
    assert_eq!(
        summary.bytes,
        u64::try_from(blob.len()).expect("blob fits u64")
    );
    assert_eq!(summary.out, out.display().to_string());
    assert!(
        blob.starts_with(&KTX2_MAGIC),
        "ktx2 must start with the KTX2 identifier, got {:?}",
        &blob[..blob.len().min(12)]
    );

    let human = render_cook_human(&summary);
    assert!(human.contains("target: desktop"), "{human}");
    assert!(human.contains(&format!("key: {}", summary.key)), "{human}");

    // JSON shape + round-trip.
    let json: serde_json::Value =
        serde_json::from_str(&summary.to_json_pretty()).expect("cook JSON parses");
    assert_eq!(json["target"], "desktop");
    assert_eq!(json["key"], summary.key);
    assert_eq!(json["bytes"], summary.bytes);
    assert_eq!(json["width"], 2);
    let back: CookSummary =
        serde_json::from_str(&summary.to_json_pretty()).expect("cook JSON parses back");
    assert_eq!(back, summary);

    // Mobile: different target folds into a different cook key.
    let mobile_out = base.join("red_mobile.ktx2");
    let mobile = run_cook(&input, &mobile_out, ExportTarget::Mobile, false)
        .expect("tiny png cooks (mobile)");
    assert_eq!(mobile.target, ExportTarget::Mobile);
    assert_ne!(
        mobile.key, summary.key,
        "target must fold into the cook key"
    );
    assert!(
        std::fs::read(&mobile_out)
            .expect("mobile ktx2 reads")
            .starts_with(&KTX2_MAGIC)
    );

    // Overwrite refused without force (file untouched), then forced.
    let error = run_cook(&input, &out, ExportTarget::Desktop, false)
        .expect_err("existing --out must refuse overwrite");
    assert!(error.contains("refusing to overwrite"), "{error}");
    assert!(error.contains("--force"), "{error}");
    assert_eq!(std::fs::read(&out).expect("ktx2 reads"), blob);
    let forced =
        run_cook(&input, &out, ExportTarget::Desktop, true).expect("forced cook overwrites");
    assert_eq!(forced.key, summary.key);
    assert_eq!(std::fs::read(&out).expect("ktx2 reads"), blob);

    // Parent directory must exist (never created).
    let nested_out = base.join("nope/red.ktx2");
    let error = run_cook(&input, &nested_out, ExportTarget::Desktop, false)
        .expect_err("missing parent must err");
    assert!(error.contains("output directory does not exist"), "{error}");
    assert!(!nested_out.exists());

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn cook_garbage_and_missing_input_err_without_output() {
    let base = temp_dir("cook_garbage");
    let garbage = base.join("garbage.png");
    std::fs::write(&garbage, b"this is not an image").expect("garbage writes");
    let out = base.join("garbage.ktx2");
    let error = run_cook(&garbage, &out, ExportTarget::Desktop, false)
        .expect_err("garbage image must fail the cook decode");
    assert!(error.contains("cook texture"), "{error}");
    assert!(!out.exists(), "failed cook must not leave an output file");

    let missing = base.join("missing.png");
    let error =
        run_cook(&missing, &out, ExportTarget::Desktop, false).expect_err("missing input must err");
    assert!(error.contains("failed to read"), "{error}");
    assert!(!out.exists());

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn binary_import_exit_codes() {
    let base = temp_dir("import_bin");
    let project = base.join("binproj");
    run_new(&project).expect("run_new scaffolds");
    let asset = fixture("glb/Box.glb");
    let asset_arg = asset.to_string_lossy().into_owned();
    let project_arg = project.to_string_lossy().into_owned();

    // Happy path exit 0, human + JSON shapes.
    let output = run_bin(&["import", &asset_arg, "--project", &project_arg]);
    assert_eq!(output.status.code(), Some(0), "{}", stderr(&output));
    let text = stdout(&output);
    assert!(text.contains("format: glb"), "{text}");
    assert!(text.contains("meshes: 1"), "{text}");
    assert!(text.contains("written_scene:"), "{text}");
    assert!(project.join("scenes/Box.dabiscene").is_file());

    let json_out = run_bin(&[
        "import",
        &asset_arg,
        "--project",
        &project_arg,
        "--json",
        "--force",
    ]);
    assert_eq!(json_out.status.code(), Some(0), "{}", stderr(&json_out));
    let json: serde_json::Value =
        serde_json::from_str(&stdout(&json_out)).expect("import --json parses");
    assert_eq!(json["meshes"], 1);
    assert_eq!(json["format"], "glb");

    // Runtime failures exit 1: collision, traversal, wav, missing asset.
    let collision = run_bin(&["import", &asset_arg, "--project", &project_arg]);
    assert_eq!(collision.status.code(), Some(1));
    assert!(
        stderr(&collision).contains("refusing to overwrite"),
        "{}",
        stderr(&collision)
    );

    let traversal = run_bin(&[
        "import",
        &asset_arg,
        "--project",
        &project_arg,
        "--out-scene",
        "../escape.dabiscene",
    ]);
    assert_eq!(traversal.status.code(), Some(1));
    assert!(
        stderr(&traversal).contains("escape"),
        "{}",
        stderr(&traversal)
    );

    let wav_arg = base.join("tone.wav");
    std::fs::write(&wav_arg, b"RIFF....WAVE").expect("wav writes");
    let wav_out = run_bin(&[
        "import",
        &wav_arg.to_string_lossy(),
        "--project",
        &project_arg,
    ]);
    assert_eq!(wav_out.status.code(), Some(1));
    assert!(
        stderr(&wav_out).contains("audio import into scene not supported by dabi import"),
        "{}",
        stderr(&wav_out)
    );

    let missing_out = run_bin(&[
        "import",
        "/nonexistent/missing.glb",
        "--project",
        &project_arg,
    ]);
    assert_eq!(missing_out.status.code(), Some(1));
    assert!(
        stderr(&missing_out).contains("failed to read"),
        "{}",
        stderr(&missing_out)
    );

    // Usage errors exit 2: missing positional, missing --project.
    for args in [
        &["import"][..],
        &["import", &asset_arg][..],
        &["import", &asset_arg, "--project"][..],
        &["import", &asset_arg, "--project", &project_arg, "--bogus"][..],
    ] {
        let usage = run_bin(args);
        assert_eq!(usage.status.code(), Some(2), "args: {args:?}");
        assert!(stderr(&usage).contains("Usage:"), "{}", stderr(&usage));
        assert!(
            stderr(&usage).contains("dabi import <asset-file>"),
            "{}",
            stderr(&usage)
        );
    }

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn binary_cook_exit_codes() {
    let base = temp_dir("cook_bin");
    let input = base.join("red.png");
    std::fs::write(&input, TINY_PNG_2X2_RED).expect("tiny png writes");
    let input_arg = input.to_string_lossy().into_owned();
    let out = base.join("red.ktx2");
    let out_arg = out.to_string_lossy().into_owned();

    // Happy path exit 0, human shape.
    let output = run_bin(&["cook", &input_arg, "--out", &out_arg]);
    assert_eq!(output.status.code(), Some(0), "{}", stderr(&output));
    let text = stdout(&output);
    assert!(text.contains("target: desktop"), "{text}");
    assert!(text.contains("key:"), "{text}");
    assert!(
        std::fs::read(&out)
            .expect("ktx2 reads")
            .starts_with(&KTX2_MAGIC)
    );

    // JSON + mobile target.
    let mobile_out = base.join("red_mobile.ktx2");
    let mobile_arg = mobile_out.to_string_lossy().into_owned();
    let json_out = run_bin(&[
        "cook",
        &input_arg,
        "--out",
        &mobile_arg,
        "--target",
        "mobile",
        "--json",
    ]);
    assert_eq!(json_out.status.code(), Some(0), "{}", stderr(&json_out));
    let json: serde_json::Value =
        serde_json::from_str(&stdout(&json_out)).expect("cook --json parses");
    assert_eq!(json["target"], "mobile");
    assert_eq!(json["width"], 2);
    assert_eq!(json["key"].as_str().expect("key string").len(), 64);

    // Runtime failures exit 1: overwrite refusal, garbage input.
    let collision = run_bin(&["cook", &input_arg, "--out", &out_arg]);
    assert_eq!(collision.status.code(), Some(1));
    assert!(
        stderr(&collision).contains("refusing to overwrite"),
        "{}",
        stderr(&collision)
    );

    let garbage = base.join("garbage.png");
    std::fs::write(&garbage, b"not an image").expect("garbage writes");
    let garbage_out = run_bin(&[
        "cook",
        &garbage.to_string_lossy(),
        "--out",
        &base.join("garbage.ktx2").to_string_lossy(),
    ]);
    assert_eq!(garbage_out.status.code(), Some(1));
    assert!(
        stderr(&garbage_out).contains("cook texture"),
        "{}",
        stderr(&garbage_out)
    );

    // Forced overwrite exits 0 again.
    let forced = run_bin(&["cook", &input_arg, "--out", &out_arg, "--force"]);
    assert_eq!(forced.status.code(), Some(0), "{}", stderr(&forced));

    // Usage errors exit 2: missing positional, missing --out, bad target.
    for args in [
        &["cook"][..],
        &["cook", &input_arg][..],
        &["cook", &input_arg, "--out"][..],
        &["cook", &input_arg, "--out", &out_arg, "--target", "bogus"][..],
        &["cook", &input_arg, "--out", &out_arg, "--bogus"][..],
    ] {
        let usage = run_bin(args);
        assert_eq!(usage.status.code(), Some(2), "args: {args:?}");
        assert!(stderr(&usage).contains("Usage:"), "{}", stderr(&usage));
        assert!(
            stderr(&usage).contains("dabi cook <texture-file>"),
            "{}",
            stderr(&usage)
        );
    }

    let _ = std::fs::remove_dir_all(&base);
}
