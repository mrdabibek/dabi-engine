//! Real-fixture animation test: Khronos `BoxAnimated.glb` (CC-BY-4.0, see
//! `fixtures/MANIFEST.md` for provenance/sha256) must import its animation
//! clip into `CanonicalScene.animations` with the exact channel wiring the
//! manifest records (python-parsed independently at acquisition time).

use dabi_asset_types::{AnimOutputs, AnimPath, Interpolation};
use dabi_import::import_glb;

const BOX_ANIMATED: &[u8] = include_bytes!("../../../fixtures/glb/BoxAnimated.glb");

fn approx(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-4
}

#[test]
fn box_animated_imports_one_clip_two_channels() {
    let outcome = import_glb(BOX_ANIMATED).expect("real animated GLB must import");
    let scene = &outcome.scene;
    assert_eq!(scene.animation_count(), 1);
    assert_eq!(scene.mesh_count(), 2);
    let clip = &scene.animations[0];
    assert_eq!(clip.channels.len(), 2);
    assert_eq!(clip.samplers.len(), 2);

    // Channel 0: node 2 rotation, sampler 0, LINEAR, times [1.25, 2.5].
    let ch0 = &clip.channels[0];
    assert_eq!(ch0.target_node, 2);
    assert_eq!(ch0.path, AnimPath::Rotation);
    assert_eq!(ch0.sampler, 0);
    let s0 = &clip.samplers[0];
    assert_eq!(s0.interpolation, Interpolation::Linear);
    assert_eq!(s0.times.len(), 2);
    assert!(approx(s0.times[0], 1.25) && approx(s0.times[1], 2.5));
    let AnimOutputs::Rotation(rots) = &s0.outputs else {
        panic!("sampler 0 must be rotation outputs");
    };
    assert_eq!(rots.len(), 2);
    assert!(
        approx(rots[0][3], -1.0),
        "first key is -identity quat, got {:?}",
        rots[0]
    );
    assert!(
        approx(rots[1][0], 1.0),
        "second key rotates about X, got {:?}",
        rots[1]
    );

    // Channel 1: node 0 translation, sampler 1, LINEAR, 4 keys.
    let ch1 = &clip.channels[1];
    assert_eq!(ch1.target_node, 0);
    assert_eq!(ch1.path, AnimPath::Translation);
    assert_eq!(ch1.sampler, 1);
    let s1 = &clip.samplers[1];
    assert_eq!(s1.times.len(), 4);
    assert!(approx(s1.times[0], 0.0) && approx(s1.times[3], 3.708_33));
    let AnimOutputs::Translation(trans) = &s1.outputs else {
        panic!("sampler 1 must be translation outputs");
    };
    assert_eq!(trans.len(), 4);
    // The box rises (y peaks mid-clip) and settles back near the start.
    assert!(
        trans[1][1] > trans[0][1] + 0.5,
        "mid key must be raised: {trans:?}"
    );
}
