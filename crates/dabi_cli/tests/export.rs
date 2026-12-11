//! Integration tests for the `export` slice: `run_new` + `run_export`
//! (desktop starter bundle, mobile texture bundle, external-texture
//! rejection) and the compiled binary's export exit codes.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use dabi_asset_types::{ColorSpace, TextureData, TextureSource};
use dabi_assets::{CookKey, PackReader};
use dabi_cli::{CliCommand, ExportTarget, parse_args, run_export, run_new, starter_scene};

/// Hand-built minimal 2x2 solid-red PNG (RGB, 8-bit): the standard
/// PNG signature + IHDR + zlib IDAT + IEND chunks, generated once so
/// the test needs no `image` dependency in the CLI crate. `dabi_cook`
/// decodes it in the mobile-texture test below, which proves the
/// bytes are a real decodable PNG.
const TINY_PNG_2X2_RED: [u8; 73] = [
    137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 2, 0, 0, 0, 2, 8, 2, 0,
    0, 0, 253, 212, 154, 115, 0, 0, 0, 16, 73, 68, 65, 84, 120, 156, 99, 248, 207, 192, 0, 68, 12,
    16, 10, 0, 31, 238, 3, 253, 139, 95, 20, 212, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130,
];

/// `KTX2` file identifier (`«KTX 20»` + `\xBB\r\n\x1A\n` framing).
const KTX2_MAGIC: [u8; 12] = [
    0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A,
];

fn strings(parts: &[&str]) -> Vec<String> {
    parts.iter().map(|part| (*part).to_owned()).collect()
}

fn temp_dir(tag: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir =
        std::env::temp_dir().join(format!("dabi_cli_export_{tag}_{}_{n}", std::process::id()));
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

/// The documented manifest-entry key for `target`.
fn manifest_key(target: &str) -> CookKey {
    CookKey::compute(b"dabi-export-manifest", "dabi_export", "1", "", 1, target)
}

/// Opens the pack at `pak_path` and returns `(reader_bytes, reader)`
/// helpers via the owned bytes.
fn open_pack(pak_path: &Path) -> Vec<u8> {
    std::fs::read(pak_path).expect("pak file reads")
}

#[test]
fn parse_export_binary_usage_errors_exit2() {
    assert_eq!(
        parse_args(&strings(&["export", "p", "--target", "mobile"])),
        Ok(CliCommand::Export {
            project: PathBuf::from("p"),
            target: ExportTarget::Mobile,
            out: None
        })
    );
    for args in [
        &["export"][..],
        &["export", "p", "--target", "bogus"][..],
        &["export", "p", "--target"][..],
        &["export", "p", "--bogus"][..],
    ] {
        let output = run_bin(args);
        assert_eq!(output.status.code(), Some(2), "args: {args:?}");
        assert!(stderr(&output).contains("Usage:"), "{}", stderr(&output));
    }
}

#[test]
fn export_starter_project_desktop_writes_scene_and_manifest() {
    let base = temp_dir("starter_desktop");
    let project = base.join("game1");
    run_new(&project).expect("run_new scaffolds");

    let summary = run_export(&project, ExportTarget::Desktop, None).expect("desktop export");
    assert_eq!(summary.project, "game1");
    assert_eq!(summary.target, ExportTarget::Desktop);
    assert_eq!(summary.entry_count, 2);
    let pak_path = project.join("dist").join("assets.dabipak");
    assert_eq!(summary.out_dir, project.join("dist"));
    assert_eq!(summary.pak_path, pak_path);
    assert!(
        pak_path.is_file(),
        "pak must exist at {}",
        pak_path.display()
    );
    assert!(project.join("dist").join("export.json").is_file());

    let bytes = open_pack(&pak_path);
    assert_eq!(
        summary.total_bytes,
        u64::try_from(bytes.len()).expect("pack length fits")
    );
    let reader = PackReader::open(&bytes).expect("pack opens");
    assert_eq!(reader.len(), 2, "scene + manifest entries");
    assert!(!reader.is_empty());

    // Manifest entry: documented key, plaintext bytes identical.
    let manifest_payload = reader
        .get(&manifest_key("desktop"))
        .expect("manifest entry reads")
        .expect("manifest entry present for desktop key");
    let plaintext = std::fs::read(project.join("dist").join("export.json"))
        .expect("plaintext export.json reads");
    assert_eq!(manifest_payload, plaintext.as_slice());

    let manifest: serde_json::Value =
        serde_json::from_slice(manifest_payload).expect("manifest entry parses");
    assert_eq!(manifest["project"], "game1");
    assert_eq!(manifest["target"], "desktop");
    assert_eq!(manifest["format_version"], 1);
    assert_eq!(
        manifest["textures"],
        serde_json::json!([]),
        "starter scene has no textures: {manifest}"
    );
    let scene_key_hex = manifest["scene_key"].as_str().expect("scene_key string");
    let scene_key = CookKey::from_hex(scene_key_hex).expect("scene_key is a cook key");
    let scene_payload = reader
        .get(&scene_key)
        .expect("scene entry reads")
        .expect("scene entry present under manifest scene_key");
    let scene_file: dabi_scene_types::SceneFile =
        serde_json::from_slice(scene_payload).expect("scene entry parses as SceneFile");
    assert_eq!(scene_file.format_version, 1);
    assert_eq!(scene_file.scene.meshes.len(), 1);

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn export_project_with_embedded_texture_mobile_writes_ktx2() {
    let base = temp_dir("texture_mobile");
    let project = base.join("game2");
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
    let scene_path = project.join("scenes/main.dabiscene");
    dabi_scene::save_scene(&scene_path, &scene).expect("scene with texture saves");

    let out_dir = base.join("bundle");
    let summary =
        run_export(&project, ExportTarget::Mobile, Some(&out_dir)).expect("mobile export");
    assert_eq!(summary.target, ExportTarget::Mobile);
    assert_eq!(summary.out_dir, out_dir);
    assert!(summary.entry_count >= 3, "scene + texture + manifest");
    assert_eq!(summary.entry_count, 3);

    let pak_path = out_dir.join("assets.dabipak");
    let bytes = open_pack(&pak_path);
    let reader = PackReader::open(&bytes).expect("pack opens");
    assert_eq!(reader.len(), 3);

    let manifest_payload = reader
        .get(&manifest_key("mobile"))
        .expect("manifest entry reads")
        .expect("manifest entry present for mobile key");
    let manifest: serde_json::Value =
        serde_json::from_slice(manifest_payload).expect("manifest entry parses");
    assert_eq!(manifest["target"], "mobile");
    let textures = manifest["textures"].as_array().expect("textures array");
    assert_eq!(textures.len(), 1);
    assert_eq!(textures[0]["source_index"], 0);
    let texture_bytes = textures[0]["bytes"].as_u64().expect("texture byte count");
    assert!(texture_bytes > 0);
    let texture_key =
        CookKey::from_hex(textures[0]["key"].as_str().expect("texture key")).expect("key parses");
    let texture_payload = reader
        .get(&texture_key)
        .expect("texture entry reads")
        .expect("texture entry present");
    assert_eq!(texture_payload.len() as u64, texture_bytes);
    assert!(
        texture_payload.starts_with(&KTX2_MAGIC),
        "texture entry must start with the KTX2 identifier, got {:?}",
        &texture_payload[..texture_payload.len().min(12)]
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn export_external_texture_is_rejected() {
    let base = temp_dir("external_texture");
    let project = base.join("game3");
    run_new(&project).expect("run_new scaffolds");

    let mut scene = starter_scene();
    scene.textures.push(TextureData {
        name: "missing".to_owned(),
        source: TextureSource::External {
            relative_path: "textures/missing.png".to_owned(),
        },
        width: None,
        height: None,
        color_space: ColorSpace::Unknown,
    });
    let scene_path = project.join("scenes/main.dabiscene");
    dabi_scene::save_scene(&scene_path, &scene).expect("scene with external texture saves");

    let error = run_export(&project, ExportTarget::Desktop, None)
        .expect_err("external texture must block export");
    assert_eq!(
        error,
        "external texture not cookable: textures/missing.png (texture 0)"
    );
    assert!(
        !project.join("dist/assets.dabipak").exists(),
        "no pack may be written when a texture blocks the export"
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn binary_export_starter_project_exit0_and_missing_project_exit1() {
    let base = temp_dir("binary_export");
    let project = base.join("binproj");
    run_new(&project).expect("run_new scaffolds");
    let project_arg = project.to_string_lossy().into_owned();

    let output = run_bin(&["export", &project_arg]);
    assert_eq!(output.status.code(), Some(0), "{}", stderr(&output));
    let text = stdout(&output);
    assert!(text.contains("project: binproj"), "{text}");
    assert!(text.contains("target: desktop"), "{text}");
    assert!(text.contains("assets.dabipak"), "{text}");
    assert!(text.contains("entries: 2"), "{text}");
    assert!(project.join("dist/assets.dabipak").is_file());

    let mobile_out = base.join("mobile_bundle");
    let mobile_arg = mobile_out.to_string_lossy().into_owned();
    let output = run_bin(&[
        "export",
        &project_arg,
        "--target",
        "mobile",
        "--out",
        &mobile_arg,
    ]);
    assert_eq!(output.status.code(), Some(0), "{}", stderr(&output));
    assert!(
        stdout(&output).contains("target: mobile"),
        "{}",
        stdout(&output)
    );
    assert!(mobile_out.join("assets.dabipak").is_file());
    assert!(mobile_out.join("export.json").is_file());

    let missing = run_bin(&["export", "/nonexistent/dabi_missing_project"]);
    assert_eq!(missing.status.code(), Some(1));
    assert!(stderr(&missing).contains("dabi:"), "{}", stderr(&missing));

    let _ = std::fs::remove_dir_all(&base);
}
