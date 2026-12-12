//! Integration tests for the `export` slice: `run_new` + `run_export`
//! (desktop starter bundle, mobile texture bundle, external-texture
//! rejection) and the compiled binary's export exit codes.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use dabi_asset_types::{AudioData, AudioSource, ColorSpace, TextureData, TextureSource};
use dabi_assets::{CookKey, PackReader};
use dabi_cli::{
    CliCommand, ExportOptions, ExportTarget, parse_args, render_export_human, run_export,
    run_export_opts, run_new, starter_scene,
};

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

/// Hand-built minimal WAV (s16 mono 22050 Hz, 11025 frames of zero
/// samples): export stores audio verbatim and never decodes, so the
/// sample content is irrelevant — only the exact bytes matter.
fn tiny_wav_bytes() -> Vec<u8> {
    let mut fmt = Vec::new();
    fmt.extend_from_slice(&1u16.to_le_bytes());
    fmt.extend_from_slice(&1u16.to_le_bytes());
    fmt.extend_from_slice(&22050u32.to_le_bytes());
    fmt.extend_from_slice(&44100u32.to_le_bytes());
    fmt.extend_from_slice(&2u16.to_le_bytes());
    fmt.extend_from_slice(&16u16.to_le_bytes());
    let data = vec![0u8; 22050];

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
            out: None,
            bundle: false,
            build_release: false,
            runtime_bin: None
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

    let summary =
        run_export(&project, ExportTarget::Desktop, None, false, None).expect("desktop export");
    assert_eq!(summary.project, "game1");
    assert_eq!(summary.target, ExportTarget::Desktop);
    assert_eq!(summary.entry_count, 2);
    // Non-bundle exports copy no runtime binary.
    assert_eq!(summary.bundle_binary, None);
    assert_eq!(summary.bundle_bytes, 0);
    assert!(!render_export_human(&summary).contains("binary:"));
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
    assert_eq!(
        manifest["audios"],
        serde_json::json!([]),
        "starter scene has no audios: {manifest}"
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
    let summary = run_export(&project, ExportTarget::Mobile, Some(&out_dir), false, None)
        .expect("mobile export");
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

    let error = run_export(&project, ExportTarget::Desktop, None, false, None)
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
fn export_project_with_embedded_audio_passthrough_verbatim() {
    let base = temp_dir("audio_passthrough");
    let project = base.join("game_audio");
    run_new(&project).expect("run_new scaffolds");

    let wav = tiny_wav_bytes();
    let mut scene = starter_scene();
    scene.audios.push(AudioData {
        name: "tone".to_owned(),
        source: AudioSource::Embedded {
            bytes: wav.clone(),
            mime: Some("audio/wav".to_owned()),
        },
        sample_rate: Some(22050),
        channels: Some(1),
        duration_secs: Some(0.5),
    });
    let scene_path = project.join("scenes/main.dabiscene");
    dabi_scene::save_scene(&scene_path, &scene).expect("scene with audio saves");

    let out_dir = base.join("bundle");
    let summary = run_export(&project, ExportTarget::Desktop, Some(&out_dir), false, None)
        .expect("audio export");
    assert_eq!(summary.entry_count, 3, "scene + audio + manifest");

    let pak_path = out_dir.join("assets.dabipak");
    let bytes = open_pack(&pak_path);
    let reader = PackReader::open(&bytes).expect("pack opens");
    assert_eq!(reader.len(), 3);

    let manifest_payload = reader
        .get(&manifest_key("desktop"))
        .expect("manifest entry reads")
        .expect("manifest entry present for desktop key");
    let manifest: serde_json::Value =
        serde_json::from_slice(manifest_payload).expect("manifest entry parses");
    let audios = manifest["audios"].as_array().expect("audios array");
    assert_eq!(audios.len(), 1);
    assert_eq!(audios[0]["source_index"], 0);
    assert_eq!(
        audios[0]["bytes"].as_u64().expect("audio byte count"),
        u64::try_from(wav.len()).expect("wav length fits u64")
    );
    let audio_key =
        CookKey::from_hex(audios[0]["key"].as_str().expect("audio key")).expect("key parses");
    // The documented passthrough key scheme.
    assert_eq!(
        audio_key,
        CookKey::compute(
            &wav,
            "dabi_audio_passthrough",
            "1",
            "format=source",
            1,
            "desktop"
        )
    );
    let audio_payload = reader
        .get(&audio_key)
        .expect("audio entry reads")
        .expect("audio entry present");
    assert_eq!(
        audio_payload,
        wav.as_slice(),
        "audio entry must be the source bytes verbatim"
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn export_external_audio_is_rejected_before_writing() {
    let base = temp_dir("external_audio");
    let project = base.join("game_ext_audio");
    run_new(&project).expect("run_new scaffolds");

    let mut scene = starter_scene();
    scene.audios.push(AudioData {
        name: "missing".to_owned(),
        source: AudioSource::External {
            relative_path: "audio/missing.wav".to_owned(),
        },
        sample_rate: None,
        channels: None,
        duration_secs: None,
    });
    let scene_path = project.join("scenes/main.dabiscene");
    dabi_scene::save_scene(&scene_path, &scene).expect("scene with external audio saves");

    let out_dir = base.join("bundle");
    let error = run_export(&project, ExportTarget::Desktop, Some(&out_dir), false, None)
        .expect_err("external audio must block export");
    assert_eq!(
        error,
        "external audio not cookable: audio/missing.wav (audio 0)"
    );
    assert!(
        !out_dir.join("assets.dabipak").exists(),
        "no pack may be written when audio blocks the export"
    );
    let out_empty_or_absent = !out_dir.exists()
        || std::fs::read_dir(&out_dir)
            .expect("out dir reads")
            .next()
            .is_none();
    assert!(out_empty_or_absent, "out dir must be absent or empty");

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

/// Bundled binary file name for the host platform (`dabi_runtime`,
/// `.exe` on Windows).
fn bundled_binary_name() -> &'static str {
    if cfg!(windows) {
        "dabi_runtime.exe"
    } else {
        "dabi_runtime"
    }
}

#[test]
fn export_bundle_copies_fake_runtime_binary_next_to_pak() {
    let base = temp_dir("bundle_fake_runtime");
    let project = base.join("bundleproj");
    run_new(&project).expect("run_new scaffolds");

    // Fake runtime binary: arbitrary bytes standing in for the real
    // `dabi_runtime` executable (explicitly a test double file; the
    // copy/bytes/summary behaviour is what is under test here).
    let fake_bytes: &[u8] = b"FAKE-DABI-RUNTIME-BYTES\x00\x01\x02";
    let fake_bin = base.join("fake_dabi_runtime");
    std::fs::write(&fake_bin, fake_bytes).expect("fake runtime writes");

    let out_dir = base.join("dist_bundle");
    let summary = run_export(
        &project,
        ExportTarget::Desktop,
        Some(&out_dir),
        true,
        Some(&fake_bin),
    )
    .expect("bundle export with fake runtime");

    let expected_binary = out_dir.join(bundled_binary_name());
    assert_eq!(summary.bundle_binary, Some(expected_binary.clone()));
    assert_eq!(
        summary.bundle_bytes,
        u64::try_from(fake_bytes.len()).expect("fake length fits u64")
    );
    assert!(expected_binary.is_file(), "copied binary must exist");
    assert_eq!(
        std::fs::read(&expected_binary).expect("copied binary reads"),
        fake_bytes,
        "copied binary bytes must equal the source bytes"
    );
    assert!(out_dir.join("assets.dabipak").is_file(), "pak must exist");
    assert!(
        out_dir.join("export.json").is_file(),
        "export.json must exist"
    );
    let human = render_export_human(&summary);
    assert!(
        human.contains(&format!(
            "binary: {} ({} bytes)",
            expected_binary.display(),
            fake_bytes.len()
        )),
        "{human}"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let mode = std::fs::metadata(&expected_binary)
            .expect("copied binary metadata")
            .permissions()
            .mode();
        assert_eq!(mode & 0o777, 0o755, "copied binary must be 0o755");
    }

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn export_bundle_locate_failure_writes_nothing() {
    let base = temp_dir("bundle_locate_fail");
    let project = base.join("bundlefailproj");
    run_new(&project).expect("run_new scaffolds");

    let missing_bin = base.join("nope").join("dabi_runtime");
    let out_dir = base.join("dist_missing");
    let error = run_export(
        &project,
        ExportTarget::Desktop,
        Some(&out_dir),
        true,
        Some(&missing_bin),
    )
    .expect_err("missing explicit runtime binary must block bundle export");
    assert!(error.contains("dabi_runtime"), "{error}");
    assert!(!missing_bin.exists(), "fixture sanity: bin really missing");
    assert!(
        !out_dir.join("assets.dabipak").exists(),
        "no pak may be written when runtime locate fails"
    );
    assert!(
        !out_dir.join("export.json").exists(),
        "no export.json may be written when runtime locate fails"
    );
    assert!(
        !out_dir.exists(),
        "out dir must not be created when runtime locate fails (fail fast)"
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn export_opts_explicit_runtime_bin_beats_build_release_public_path() {
    // Public-path precedence pin: explicit --runtime-bin wins over
    // --build-release, so the real cargo builder must NOT run here
    // (this test stays fast/hermetic — no real cargo build). The
    // builder-called case is unit-tested with a stub in lib tests.
    let base = temp_dir("opts_explicit_beats_build");
    let project = base.join("optsproj");
    run_new(&project).expect("run_new scaffolds");

    let fake_bytes: &[u8] = b"PUBLIC-OPTS-PINNED-RUNTIME";
    let fake_bin = base.join("fake_dabi_runtime");
    std::fs::write(&fake_bin, fake_bytes).expect("fake runtime writes");

    let out_dir = base.join("dist_opts");
    let summary = run_export_opts(
        &project,
        ExportTarget::Desktop,
        Some(&out_dir),
        &ExportOptions {
            bundle: true,
            build_release: true,
            runtime_bin: Some(fake_bin),
        },
    )
    .expect("opts bundle export with explicit runtime pin");

    let expected_binary = out_dir.join(bundled_binary_name());
    assert_eq!(summary.bundle_binary, Some(expected_binary.clone()));
    assert_eq!(
        std::fs::read(&expected_binary).expect("copied binary reads"),
        fake_bytes,
        "explicit pin bytes must be copied (build skipped)"
    );
    assert!(out_dir.join("assets.dabipak").is_file());

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn export_opts_build_release_without_bundle_is_noop_public_path() {
    // --build-release without --bundle: documented no-op on the
    // public path too (no bundle binary, no build attempted).
    let base = temp_dir("opts_build_no_bundle");
    let project = base.join("noopproj");
    run_new(&project).expect("run_new scaffolds");

    let out_dir = base.join("dist_noop");
    let summary = run_export_opts(
        &project,
        ExportTarget::Desktop,
        Some(&out_dir),
        &ExportOptions {
            bundle: false,
            build_release: true,
            runtime_bin: None,
        },
    )
    .expect("opts export with build_release but no bundle");

    assert_eq!(summary.bundle_binary, None);
    assert_eq!(summary.bundle_bytes, 0);
    assert!(out_dir.join("assets.dabipak").is_file());

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn binary_export_bundle_build_release_with_explicit_pin_exit0() {
    // Binary wiring for --build-release: with an explicit
    // --runtime-bin pin the build step is skipped (precedence), so
    // this exercises parse -> opts -> bundle copy with no real
    // cargo build. Exit 1 would mean the build ran and failed.
    let base = temp_dir("binary_build_release_pin");
    let project = base.join("binbuildproj");
    run_new(&project).expect("run_new scaffolds");
    let project_arg = project.to_string_lossy().into_owned();

    let fake_bytes: &[u8] = b"BINARY-PINNED-RUNTIME";
    let fake_bin = base.join("fake_dabi_runtime");
    std::fs::write(&fake_bin, fake_bytes).expect("fake runtime writes");
    let fake_arg = fake_bin.to_string_lossy().into_owned();

    let out_dir = base.join("dist_binbuild");
    let out_arg = out_dir.to_string_lossy().into_owned();
    let output = run_bin(&[
        "export",
        &project_arg,
        "--bundle",
        "--build-release",
        "--runtime-bin",
        &fake_arg,
        "--out",
        &out_arg,
    ]);
    assert_eq!(output.status.code(), Some(0), "{}", stderr(&output));
    let expected_binary = out_dir.join(bundled_binary_name());
    assert_eq!(
        std::fs::read(&expected_binary).expect("copied binary reads"),
        fake_bytes
    );
    assert!(
        stdout(&output).contains(&format!("binary: {}", expected_binary.display())),
        "{}",
        stdout(&output)
    );

    let _ = std::fs::remove_dir_all(&base);
}

/// Regression (web terrain probe): export must preserve a persisted
/// `TerrainSpec` in the packed scene payload. Export previously
/// loaded via the envelope-blind `dabi_scene::load_scene` and
/// re-serialized with `terrain: None`, so terrain-only scenes
/// reached the web loader mesh-less ("no meshes" fallback). The
/// end-to-end gate is `tools/build_web.sh --verify` (terrain phase);
/// this test pins the writer side directly.
#[test]
fn export_preserves_terrain_spec_in_packed_scene() {
    let base = temp_dir("terrain_export");
    let project = base.join("game_terrain");
    run_new(&project).expect("run_new scaffolds");

    let scene_path = project.join("scenes/main.dabiscene");
    let mut envelope = dabi_scene_types::SceneFile::new(starter_scene());
    envelope.terrain = Some(dabi_scene_types::TerrainSpec {
        size: 48.0,
        resolution: 24,
        seed: 4242,
        octaves: 3,
        base_height: 1.5,
        amplitude: 2.5,
        base_color: [0.1, 0.9, 0.3, 0.75],
    });
    dabi_scene::save_scene_file(&scene_path, &envelope).expect("terrain scene saves");

    let summary =
        run_export(&project, ExportTarget::Desktop, None, false, None).expect("desktop export");
    assert_eq!(summary.entry_count, 2, "scene + manifest entries");
    let pak_path = project.join("dist").join("assets.dabipak");
    let bytes = open_pack(&pak_path);
    let reader = PackReader::open(&bytes).expect("pack opens");

    let manifest_payload = reader
        .get(&manifest_key("desktop"))
        .expect("manifest entry reads")
        .expect("manifest entry present for desktop key");
    let manifest: serde_json::Value =
        serde_json::from_slice(manifest_payload).expect("manifest entry parses");
    let scene_key = CookKey::from_hex(manifest["scene_key"].as_str().expect("scene_key string"))
        .expect("scene_key parses");
    let scene_payload = reader
        .get(&scene_key)
        .expect("scene entry reads")
        .expect("scene entry present under manifest scene_key");
    let raw = String::from_utf8(scene_payload.to_vec()).expect("packed scene is utf8");
    assert!(
        raw.contains("\"terrain\""),
        "packed scene JSON must carry the terrain key: {raw}"
    );
    let packed: dabi_scene_types::SceneFile =
        serde_json::from_slice(scene_payload).expect("packed scene parses as SceneFile");
    assert_eq!(
        packed.terrain, envelope.terrain,
        "terrain spec must survive export into the pak verbatim"
    );
    assert_eq!(packed.scene.meshes.len(), 1, "starter mesh still present");

    let _ = std::fs::remove_dir_all(&base);
}
