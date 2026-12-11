//! Probe: cook one image file to a `KTX2` blob with Stage-1 defaults
//! (sRGB, desktop, mipmaps on, max dimension 4096).
//!
//! Usage: `cook_probe <input.png> [output.ktx2]` — the output defaults
//! to `/tmp/opencode/fox_cook.ktx2`. Exits 2 on usage errors, 1 on any
//! read/cook/write failure, 0 on success.

use std::process::ExitCode;

use dabi_asset_types::{ColorSpace, TextureData, TextureSource};
use dabi_cook::{CookSettings, CookTarget, cook_texture};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let Some(input) = args.get(1) else {
        eprintln!("usage: cook_probe <input.png> [output.ktx2]");
        return ExitCode::from(2);
    };
    let output = args
        .get(2)
        .map_or("/tmp/opencode/fox_cook.ktx2", String::as_str);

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
    let cooked = match cook_texture(&tex, &CookSettings::default(), CookTarget::Desktop) {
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
