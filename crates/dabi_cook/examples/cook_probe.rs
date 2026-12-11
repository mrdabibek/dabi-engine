//! Probe: cook one image file to a `KTX2` blob (sRGB, desktop,
//! mipmaps on, max dimension 4096, uncompressed unless `--bc7` or
//! `--astc`).
//!
//! Usage: `cook_probe <input.png> [output.ktx2] [--bc7|--astc]` —
//! the flag may appear anywhere after the program name; `--bc7`
//! requests BC7 encoding at the default (Balanced) effort and
//! `--astc` requests ASTC 4x4 blocks at the default (Medium) preset
//! (the two flags are mutually exclusive). The output defaults to
//! `/tmp/opencode/fox_cook.ktx2` (or `..._bc7.ktx2` with `--bc7`,
//! `..._astc.ktx2` with `--astc`). Prints the stored format name.
//! Exits 2 on usage errors, 1 on any read/cook/write failure, 0 on
//! success.

use std::process::ExitCode;

use dabi_asset_types::{ColorSpace, TextureData, TextureSource};
use dabi_cook::{Compression, CookSettings, CookTarget, cook_texture};

fn main() -> ExitCode {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    let mut positional: Vec<&String> = Vec::new();
    let mut bc7 = false;
    let mut astc = false;
    for arg in &raw_args {
        if arg == "--bc7" {
            bc7 = true;
        } else if arg == "--astc" {
            astc = true;
        } else if arg.starts_with("--") {
            eprintln!("unknown flag {arg}");
            eprintln!("usage: cook_probe <input.png> [output.ktx2] [--bc7|--astc]");
            return ExitCode::from(2);
        } else {
            positional.push(arg);
        }
    }
    if bc7 && astc {
        eprintln!("--bc7 and --astc are mutually exclusive");
        eprintln!("usage: cook_probe <input.png> [output.ktx2] [--bc7|--astc]");
        return ExitCode::from(2);
    }
    let Some(input) = positional.first().copied() else {
        eprintln!("usage: cook_probe <input.png> [output.ktx2] [--bc7|--astc]");
        return ExitCode::from(2);
    };
    let default_output = if bc7 {
        "/tmp/opencode/fox_cook_bc7.ktx2"
    } else if astc {
        "/tmp/opencode/fox_cook_astc.ktx2"
    } else {
        "/tmp/opencode/fox_cook.ktx2"
    };
    let output = positional
        .get(1)
        .copied()
        .map_or(default_output, String::as_str);

    let bytes = match std::fs::read(input) {
        Ok(bytes) => bytes,
        Err(err) => {
            eprintln!("failed to read {input}: {err}");
            return ExitCode::FAILURE;
        }
    };
    let tex = TextureData {
        name: input.clone(),
        source: TextureSource::Embedded {
            bytes,
            mime: Some("image/png".to_owned()),
        },
        width: None,
        height: None,
        color_space: ColorSpace::SRgb,
    };
    let mut settings = CookSettings::default();
    if bc7 {
        settings.compression = Compression::Bc7;
    } else if astc {
        settings.compression = Compression::Astc4x4;
    }
    let cooked = match cook_texture(&tex, &settings, CookTarget::Desktop) {
        Ok(cooked) => cooked,
        Err(err) => {
            eprintln!("cook failed for {input}: {err}");
            return ExitCode::FAILURE;
        }
    };
    if let Err(err) = std::fs::write(output, &cooked.ktx2_bytes) {
        eprintln!("failed to write {output}: {err}");
        return ExitCode::FAILURE;
    }
    println!(
        "cooked {}x{} levels={} bytes={} format={} -> {}",
        cooked.width,
        cooked.height,
        cooked.mip_level_count,
        cooked.ktx2_bytes.len(),
        cooked.vk_format_name,
        output
    );
    ExitCode::SUCCESS
}
