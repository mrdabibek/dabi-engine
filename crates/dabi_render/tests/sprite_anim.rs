//! Integration tests for sprite animation clips
//! (`SpriteAnimClip` / `SpriteAnimMode`).
//!
//! The index-math tests are pure CPU (no adapter needed). The GPU
//! test mirrors `sprites.rs`: when
//! `dabi_platform::request_headless_device` returns
//! `PlatformError::NoAdapter`, it prints a skip message and
//! returns; any other device-request error is a real failure.

#![forbid(unsafe_code)]

use dabi_platform::{GpuDevice, PlatformError};
use dabi_render::{RenderError, SpriteAnimClip, SpriteAnimMode, SpriteRenderer, SpriteTexture};

const F0: [f32; 4] = [0.0, 0.0, 0.5, 0.5];
const F1: [f32; 4] = [0.5, 0.0, 0.5, 0.5];
const F2: [f32; 4] = [0.0, 0.5, 0.5, 0.5];

/// Three-frame clip at 4 fps (frame duration exactly 0.25 s, a
/// binary fraction, so boundary times are exact in `f32`).
fn clip3(mode: SpriteAnimMode) -> SpriteAnimClip {
    SpriteAnimClip {
        frames: vec![F0, F1, F2],
        fps: 4.0,
        mode,
    }
}

fn index(clip: &SpriteAnimClip, t: f32) -> usize {
    clip.frame_index_at(t).expect("sampled frame index")
}

#[test]
fn once_boundaries_and_clamp() {
    let clip = clip3(SpriteAnimMode::Once);
    assert_eq!(index(&clip, 0.0), 0);
    // Just below the first boundary still frame 0; exactly on it, frame 1.
    assert_eq!(index(&clip, 0.2499), 0);
    assert_eq!(index(&clip, 0.25), 1);
    assert_eq!(index(&clip, 0.4999), 1);
    assert_eq!(index(&clip, 0.5), 2);
    // Once clamps at the last frame forever.
    assert_eq!(index(&clip, 0.75), 2);
    assert_eq!(index(&clip, 100.0), 2);
    assert_eq!(clip.frame_at(100.0), Some(F2));
}

#[test]
fn loop_wraps_at_boundaries_and_big_t() {
    let clip = clip3(SpriteAnimMode::Loop);
    assert_eq!(index(&clip, 0.0), 0);
    assert_eq!(index(&clip, 0.25), 1);
    assert_eq!(index(&clip, 0.5), 2);
    // Loop period is 3 steps = 0.75 s.
    assert_eq!(index(&clip, 0.75), 0);
    assert_eq!(index(&clip, 1.0), 1);
    assert_eq!(index(&clip, 1.5), 0);
    // Big t: 999.75 * 4 = 3999 steps (3999 % 3 == 0),
    // 1000.0 * 4 = 4000 steps (4000 % 3 == 1).
    assert_eq!(index(&clip, 999.75), 0);
    assert_eq!(index(&clip, 1000.0), 1);
    assert_eq!(clip.frame_at(0.75), Some(F0));
}

#[test]
fn pingpong_mirrors_at_turning_points() {
    // len 3: 0,1,2,1,0,1,2,1,0,... (period 4 steps, ends not duplicated).
    let clip = clip3(SpriteAnimMode::PingPong);
    let expected = [0_usize, 1, 2, 1, 0, 1, 2, 1, 0, 1];
    let times = [0.0_f32, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25];
    for (step, (want, t)) in expected.iter().zip(times).enumerate() {
        assert_eq!(index(&clip, t), *want, "pingpong len3 step {step}");
    }
    // len 2: period 2 steps: 0,1,0,1,...
    let clip2 = SpriteAnimClip {
        frames: vec![F0, F1],
        fps: 4.0,
        mode: SpriteAnimMode::PingPong,
    };
    let expected2 = [0_usize, 1, 0, 1, 0];
    let times2 = [0.0_f32, 0.25, 0.5, 0.75, 1.0];
    for (step, (want, t)) in expected2.iter().zip(times2).enumerate() {
        assert_eq!(index(&clip2, t), *want, "pingpong len2 step {step}");
    }
}

#[test]
fn single_frame_always_zero_all_modes() {
    for mode in [
        SpriteAnimMode::Once,
        SpriteAnimMode::Loop,
        SpriteAnimMode::PingPong,
    ] {
        let clip = SpriteAnimClip {
            frames: vec![F1],
            fps: 4.0,
            mode,
        };
        for t in [0.0, 0.25, 1.0, 100.0] {
            assert_eq!(index(&clip, t), 0, "mode {mode:?} t {t}");
            assert_eq!(clip.frame_at(t), Some(F1), "mode {mode:?} t {t}");
        }
    }
}

#[test]
fn zero_and_negative_t_is_first_frame() {
    for mode in [
        SpriteAnimMode::Once,
        SpriteAnimMode::Loop,
        SpriteAnimMode::PingPong,
    ] {
        let clip = clip3(mode);
        assert_eq!(index(&clip, 0.0), 0, "mode {mode:?}");
        assert_eq!(index(&clip, -0.0), 0, "mode {mode:?}");
        assert_eq!(index(&clip, -5.0), 0, "mode {mode:?}");
        assert_eq!(clip.frame_at(-1.0), Some(F0), "mode {mode:?}");
    }
}

#[test]
fn nonfinite_t_is_none() {
    for clip in [
        clip3(SpriteAnimMode::Once),
        SpriteAnimClip {
            frames: vec![F0],
            fps: 4.0,
            mode: SpriteAnimMode::Loop,
        },
    ] {
        for t in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(clip.frame_at(t), None, "t {t}");
            assert_eq!(clip.frame_index_at(t), None, "t {t}");
        }
    }
}

#[test]
fn empty_clip_samples_none_and_fails_validation() {
    let clip = SpriteAnimClip {
        frames: Vec::new(),
        fps: 4.0,
        mode: SpriteAnimMode::Loop,
    };
    assert_eq!(clip.frame_at(0.0), None);
    assert_eq!(clip.frame_index_at(1.0), None);
    assert!(matches!(
        clip.validate(),
        Err(RenderError::InvalidSpriteAnim(_))
    ));
    assert!(matches!(
        SpriteAnimClip::new(Vec::new(), 4.0, SpriteAnimMode::Loop),
        Err(RenderError::InvalidSpriteAnim(_))
    ));
}

#[test]
fn invalid_fps_samples_none_and_fails_validation() {
    for fps in [0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let clip = SpriteAnimClip {
            frames: vec![F0, F1],
            fps,
            mode: SpriteAnimMode::Loop,
        };
        assert_eq!(clip.frame_at(0.0), None, "fps {fps}");
        assert!(matches!(
            clip.validate(),
            Err(RenderError::InvalidSpriteAnim(_))
        ));
    }
}

#[test]
fn validate_and_new_reject_nonfinite_frame_components() {
    for bad_frame in [
        [f32::NAN, 0.0, 0.5, 1.0],
        [0.0, f32::INFINITY, 0.5, 1.0],
        [0.0, 0.0, 0.5, f32::NEG_INFINITY],
    ] {
        let clip = SpriteAnimClip {
            frames: vec![F0, bad_frame],
            fps: 4.0,
            mode: SpriteAnimMode::Once,
        };
        assert!(matches!(
            clip.validate(),
            Err(RenderError::InvalidSpriteAnim(_))
        ));
        assert!(matches!(
            SpriteAnimClip::new(vec![bad_frame], 4.0, SpriteAnimMode::Once),
            Err(RenderError::InvalidSpriteAnim(_))
        ));
    }
    // Finite rects are accepted (the sprite sampler clamps).
    let ok =
        SpriteAnimClip::new(vec![F0, F1, F2], 4.0, SpriteAnimMode::PingPong).expect("valid clip");
    assert!(ok.validate().is_ok());
    assert_eq!(ok.fps, 4.0);
    assert_eq!(ok.mode, SpriteAnimMode::PingPong);
}

#[test]
fn frame_at_returns_exact_offset_size_rects() {
    // Frames are SpriteDraw::uv_rect values: [offset_x, offset_y,
    // size_x, size_y], NOT min/max corners. Left half of an atlas
    // is [0,0,0.5,1]; right half [0.5,0,0.5,1].
    let clip = SpriteAnimClip {
        frames: vec![[0.0, 0.0, 0.5, 1.0], [0.5, 0.0, 0.5, 1.0]],
        fps: 2.0,
        mode: SpriteAnimMode::Loop,
    };
    assert_eq!(clip.frame_at(0.0), Some([0.0, 0.0, 0.5, 1.0]));
    assert_eq!(clip.frame_at(0.49), Some([0.0, 0.0, 0.5, 1.0]));
    assert_eq!(clip.frame_at(0.5), Some([0.5, 0.0, 0.5, 1.0]));
}

/// `None` means "no adapter on this machine; skip the GPU test".
fn request_gpu() -> Option<GpuDevice> {
    match pollster::block_on(dabi_platform::request_headless_device()) {
        Ok(device) => Some(device),
        Err(PlatformError::NoAdapter) => {
            eprintln!("skipping GPU sprite-anim test: no adapter available");
            None
        }
        Err(error) => panic!("headless device request failed unexpectedly: {error}"),
    }
}

#[test]
fn gpu_two_frames_two_times_change_center_pixel() {
    let Some(gpu) = request_gpu() else {
        return;
    };
    let renderer = SpriteRenderer::new(gpu.device(), gpu.queue());
    assert!(
        !renderer.shader_fallback_active(),
        "real sprite WGSL must not fall back to magenta"
    );
    // 4x2 atlas: left half red, right half green (every row alike).
    let mut rgba = Vec::new();
    for _row in 0..2 {
        rgba.extend_from_slice(&[255, 0, 0, 255, 255, 0, 0, 255]);
        rgba.extend_from_slice(&[0, 255, 0, 255, 0, 255, 0, 255]);
    }
    let texture = SpriteTexture::from_rgba8(gpu.device(), gpu.queue(), 4, 2, &rgba).expect("atlas");
    let clip = SpriteAnimClip {
        frames: vec![[0.0, 0.0, 0.5, 1.0], [0.5, 0.0, 0.5, 1.0]],
        fps: 2.0,
        mode: SpriteAnimMode::Loop,
    };
    // t=0.0 -> frame 0 (red); t=0.5 -> frame 1 (green).
    let uv0 = clip.frame_at(0.0).expect("frame 0 rect");
    let uv1 = clip.frame_at(0.5).expect("frame 1 rect");
    assert_ne!(uv0, uv1);
    let at0 = renderer
        .render_sprite(
            &texture,
            dabi_render::Mat4::IDENTITY,
            [1.0, 1.0, 1.0, 1.0],
            uv0,
            64,
            64,
        )
        .expect("frame 0 render");
    let at1 = renderer
        .render_sprite(
            &texture,
            dabi_render::Mat4::IDENTITY,
            [1.0, 1.0, 1.0, 1.0],
            uv1,
            64,
            64,
        )
        .expect("frame 1 render");
    let clear = at0.pixel(0, 0).expect("corner pixel");
    let c0 = at0.pixel(32, 32).expect("frame 0 centre");
    let c1 = at1.pixel(32, 32).expect("frame 1 centre");
    eprintln!("sprite-anim GPU measured centre t=0: {c0:?}, t=0.5: {c1:?}, clear {clear:?}");
    assert!(
        c0[0] > 200 && c0[1] < 40 && c0[2] < 40,
        "frame 0 centre must be red-ish, got {c0:?}"
    );
    assert!(
        c1[1] > 200 && c1[0] < 40 && c1[2] < 40,
        "frame 1 centre must be green-ish, got {c1:?}"
    );
    assert_ne!(c0, c1, "changing t must change the rendered frame");
    assert!(at0.non_clear_pixel_count(clear) > 0);
    assert!(at1.non_clear_pixel_count(clear) > 0);
}
