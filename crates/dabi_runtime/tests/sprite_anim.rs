//! Runtime sprite-animation proof: the (case-b, smallest honest)
//! wiring in `run_sprite_anim_headless_smoke` samples a
//! `dabi_render::SpriteAnimClip` by an explicit `t`, draws one
//! sprite quad from the procedural red/green atlas, and reads it
//! back — frame 0 vs frame 1 pixels differ, the same `t` is
//! deterministic, and a Loop period wraps pixel-equal to `t = 0`.
//! Headless only; GPU assertions follow the Ok-or-no-adapter
//! pattern of `terrain.rs` (only a missing adapter/device skips).

#![forbid(unsafe_code)]

use dabi_render::{SpriteAnimClip, SpriteAnimMode};
use dabi_runtime::{
    SPRITE_ANIM_DEMO_HEIGHT, SPRITE_ANIM_DEMO_WIDTH, SpriteAnimHeadlessFrame,
    run_sprite_anim_headless_smoke, sprite_anim_demo_clip, sprite_anim_demo_rgba8,
    sprite_anim_frame_at,
};

#[test]
fn sprite_anim_frame_at_delegates_to_clip_and_demo_atlas_halves() {
    let clip = sprite_anim_demo_clip();
    assert_eq!(clip.fps, 2.0);
    assert_eq!(clip.mode, SpriteAnimMode::Loop);
    assert_eq!(clip.frames.len(), 2);
    // Pure helper == clip.frame_at, at the 0.5 s frame boundary.
    assert_eq!(sprite_anim_frame_at(&clip, 0.0), Some([0.0, 0.0, 0.5, 1.0]));
    assert_eq!(sprite_anim_frame_at(&clip, 0.5), Some([0.5, 0.0, 0.5, 1.0]));
    // Loop period is 1.0 s: t=1.0 wraps back to frame 0.
    assert_eq!(sprite_anim_frame_at(&clip, 1.0), Some([0.0, 0.0, 0.5, 1.0]));
    assert_eq!(sprite_anim_frame_at(&clip, f32::NAN), None);

    // Demo atlas: left half red, right half green, exact length.
    let rgba = sprite_anim_demo_rgba8();
    assert_eq!(
        rgba.len(),
        (SPRITE_ANIM_DEMO_WIDTH * SPRITE_ANIM_DEMO_HEIGHT * 4) as usize
    );
    let px = |x: u32, y: u32| -> [u8; 4] {
        let i = ((y * SPRITE_ANIM_DEMO_WIDTH + x) * 4) as usize;
        [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]]
    };
    assert_eq!(px(0, 0), [255, 0, 0, 255]);
    assert_eq!(px(1, 1), [255, 0, 0, 255]);
    assert_eq!(px(2, 0), [0, 255, 0, 255]);
    assert_eq!(px(3, 1), [0, 255, 0, 255]);
}

#[test]
fn empty_or_invalid_clip_is_typed_error_without_panic() {
    // Validation runs before any device request, so these are
    // errors on every host (adapter or not).
    let empty = SpriteAnimClip {
        frames: Vec::new(),
        fps: 2.0,
        mode: SpriteAnimMode::Loop,
    };
    let error = run_sprite_anim_headless_smoke(&empty, 0.0)
        .expect_err("empty clip must be Err, not a panic");
    assert!(error.contains("sprite-anim:"), "error: {error}");

    let bad_fps = SpriteAnimClip {
        frames: vec![[0.0, 0.0, 0.5, 1.0]],
        fps: 0.0,
        mode: SpriteAnimMode::Loop,
    };
    let error = run_sprite_anim_headless_smoke(&bad_fps, 0.0)
        .expect_err("zero-fps clip must be Err, not a panic");
    assert!(error.contains("sprite-anim:"), "error: {error}");

    // Valid clip but non-finite t samples no frame: typed error too.
    let error = run_sprite_anim_headless_smoke(&sprite_anim_demo_clip(), f32::NAN)
        .expect_err("NaN t must be Err, not a panic");
    assert!(error.contains("sprite-anim:"), "error: {error}");
}

/// Ok-or-no-adapter: `None` means skip GPU assertions on this host.
fn smoke_or_skip(clip: &SpriteAnimClip, t: f32) -> Option<SpriteAnimHeadlessFrame> {
    match run_sprite_anim_headless_smoke(clip, t) {
        Ok(frame) => Some(frame),
        Err(error) => {
            let lower = error.to_lowercase();
            if lower.contains("adapter") || lower.contains("device") {
                eprintln!("skipping runtime sprite-anim GPU assertions: {error}");
                None
            } else {
                panic!("unexpected sprite-anim smoke failure: {error}");
            }
        }
    }
}

/// Centre pixel of the 64x64 identity-MVP smoke image.
fn centre(frame: &SpriteAnimHeadlessFrame) -> [u8; 4] {
    frame.image.pixel(32, 32).expect("centre pixel")
}

#[test]
fn frame0_vs_frame1_readbacks_differ_at_quad_centre() {
    let clip = sprite_anim_demo_clip();
    let (Some(at0), Some(at1)) = (smoke_or_skip(&clip, 0.0), smoke_or_skip(&clip, 0.5)) else {
        return;
    };
    assert_eq!(at0.frame_index, 0);
    assert_eq!(at0.uv_rect, [0.0, 0.0, 0.5, 1.0]);
    assert_eq!(at1.frame_index, 1);
    assert_eq!(at1.uv_rect, [0.5, 0.0, 0.5, 1.0]);
    let (c0, c1) = (centre(&at0), centre(&at1));
    let clear = at0.image.pixel(0, 0).expect("corner pixel");
    eprintln!(
        "runtime sprite-anim measured centre t=0: {c0:?}, t=0.5: {c1:?}, clear {clear:?}, \
         nonclear t=0: {}, t=0.5: {}",
        at0.image.non_clear_pixel_count(clear),
        at1.image.non_clear_pixel_count(clear)
    );
    assert!(
        c0[0] > 200 && c0[1] < 40 && c0[2] < 40,
        "frame 0 centre must be red-ish, got {c0:?}"
    );
    assert!(
        c1[1] > 200 && c1[0] < 40 && c1[2] < 40,
        "frame 1 centre must be green-ish, got {c1:?}"
    );
    assert_ne!(c0, c1, "changing t must change the rendered frame");
    assert!(at0.image.non_clear_pixel_count(clear) > 0);
    assert!(at1.image.non_clear_pixel_count(clear) > 0);
}

#[test]
fn same_t_twice_is_identical_readback() {
    let clip = sprite_anim_demo_clip();
    let (Some(first), Some(second)) = (smoke_or_skip(&clip, 0.5), smoke_or_skip(&clip, 0.5)) else {
        return;
    };
    assert_eq!(first.frame_index, second.frame_index);
    assert_eq!(first, second, "same t must render bit-identical readback");
}

#[test]
fn loop_mode_at_period_equals_t_zero_pixels() {
    let clip = sprite_anim_demo_clip();
    // 2 frames at 2 fps looping: period = len / fps = 1.0 s.
    let (Some(at0), Some(at_period)) = (smoke_or_skip(&clip, 0.0), smoke_or_skip(&clip, 1.0))
    else {
        return;
    };
    assert_eq!(at_period.frame_index, 0);
    assert_eq!(at_period.uv_rect, at0.uv_rect);
    assert_eq!(
        at_period.image.rgba, at0.image.rgba,
        "t = loop period must render pixel-equal to t = 0"
    );
    assert_eq!(centre(&at_period), centre(&at0));
}
