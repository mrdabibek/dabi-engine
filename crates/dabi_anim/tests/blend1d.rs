//! 1D blend-tree sampling ([`blended_local_matrices`]): pure ends
//! bit-match the single-clip [`posed_local_matrices`] sample, the
//! midpoint matches closed-form TRS lerp/slerp, construction sorts
//! and rejects bad thresholds, and non-finite parameters /
//! out-of-range clip indices return `None`.

#![forbid(unsafe_code)]

use dabi_anim::{BlendEntry, BlendTree1D, blended_local_matrices, posed_local_matrices};
use dabi_asset_types::{
    AnimChannel, AnimClip, AnimOutputs, AnimPath, AnimSampler, CanonicalScene, Interpolation,
    NodeData,
};
use dabi_math::{Mat4, Vec3};

const EPS: f32 = 1e-5;

fn node(name: &str, translation: [f32; 3], children: Vec<usize>) -> NodeData {
    NodeData {
        name: name.to_owned(),
        translation,
        children,
        ..NodeData::default()
    }
}

/// Two nodes: node 0 (animated by the fixture clips, children [1])
/// and node 1 (base translation (0,5,0); animated only by clip 1 in
/// the missing-track case).
fn two_node_scene() -> CanonicalScene {
    CanonicalScene {
        nodes: vec![
            node("root", [100.0, 0.0, 0.0], vec![1]),
            node("leaf", [0.0, 5.0, 0.0], Vec::new()),
        ],
        ..CanonicalScene::default()
    }
}

fn sampler(times: Vec<f32>, outputs: AnimOutputs) -> AnimSampler {
    AnimSampler {
        times,
        interpolation: Interpolation::Linear,
        outputs,
    }
}

fn constant_translation(value: [f32; 3]) -> AnimSampler {
    sampler(vec![0.0], AnimOutputs::Translation(vec![value]))
}

fn constant_rotation(value: [f32; 4]) -> AnimSampler {
    sampler(vec![0.0], AnimOutputs::Rotation(vec![value]))
}

fn constant_scale(value: [f32; 3]) -> AnimSampler {
    sampler(vec![0.0], AnimOutputs::Scale(vec![value]))
}

/// Clip 0: node 0 at T(0,0,0), identity rotation, scale (1,1,1)
/// (all constant single keys).
fn clip0() -> AnimClip {
    AnimClip {
        name: "low".to_owned(),
        samplers: vec![
            constant_translation([0.0, 0.0, 0.0]),
            constant_rotation([0.0, 0.0, 0.0, 1.0]),
            constant_scale([1.0, 1.0, 1.0]),
        ],
        channels: vec![
            AnimChannel {
                target_node: 0,
                path: AnimPath::Translation,
                sampler: 0,
            },
            AnimChannel {
                target_node: 0,
                path: AnimPath::Rotation,
                sampler: 1,
            },
            AnimChannel {
                target_node: 0,
                path: AnimPath::Scale,
                sampler: 2,
            },
        ],
    }
}

/// Clip 1: node 0 at T(4,2,-2), +90deg about Y, scale (3,1,2)
/// (all constant single keys), plus node 1 translation (0,9,0).
fn clip1() -> AnimClip {
    let s = core::f32::consts::FRAC_1_SQRT_2;
    AnimClip {
        name: "high".to_owned(),
        samplers: vec![
            constant_translation([4.0, 2.0, -2.0]),
            constant_rotation([0.0, s, 0.0, s]),
            constant_scale([3.0, 1.0, 2.0]),
            constant_translation([0.0, 9.0, 0.0]),
        ],
        channels: vec![
            AnimChannel {
                target_node: 0,
                path: AnimPath::Translation,
                sampler: 0,
            },
            AnimChannel {
                target_node: 0,
                path: AnimPath::Rotation,
                sampler: 1,
            },
            AnimChannel {
                target_node: 0,
                path: AnimPath::Scale,
                sampler: 2,
            },
            AnimChannel {
                target_node: 1,
                path: AnimPath::Translation,
                sampler: 3,
            },
        ],
    }
}

fn fixture_clips() -> Vec<AnimClip> {
    vec![clip0(), clip1()]
}

/// Tree over the fixture clips: clip 0 pure at parameter 0.0,
/// clip 1 pure at parameter 2.0 (midpoint parameter 1.0).
fn fixture_tree() -> BlendTree1D {
    BlendTree1D::new(vec![
        BlendEntry {
            threshold: 0.0,
            clip: 0,
        },
        BlendEntry {
            threshold: 2.0,
            clip: 1,
        },
    ])
    .expect("fixture tree is valid")
}

fn bits(matrix: Mat4) -> [u32; 16] {
    matrix.to_cols_array().map(f32::to_bits)
}

fn assert_bit_equal(actual: &[Mat4], expected: &[Mat4], what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: length mismatch");
    for (index, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_eq!(bits(*a), bits(*e), "{what}: node {index} must bit-match");
    }
}

fn assert_vec3_near(actual: Vec3, expected: [f32; 3], what: &str) {
    let diff = (actual - Vec3::from(expected)).length();
    assert!(
        diff <= EPS,
        "{what}: actual {actual:?}, expected {expected:?}, |diff| {diff} > {EPS}"
    );
}

#[test]
fn ends_are_pure_and_bit_equal_to_single_clip_samples() {
    let scene = two_node_scene();
    let clips = fixture_clips();
    let tree = fixture_tree();
    let time = 0.35;

    // Below / at the first threshold: pure clip 0.
    let expected0 = posed_local_matrices(&scene, &clips[0], time);
    for parameter in [-10.0, 0.0] {
        let actual = blended_local_matrices(&scene, &clips, &tree, parameter, time)
            .expect("finite parameter, valid clips");
        assert_bit_equal(&actual, &expected0, "below/at first threshold");
    }

    // At / above the last threshold: pure clip 1.
    let expected1 = posed_local_matrices(&scene, &clips[1], time);
    for parameter in [2.0, 99.0] {
        let actual = blended_local_matrices(&scene, &clips, &tree, parameter, time)
            .expect("finite parameter, valid clips");
        assert_bit_equal(&actual, &expected1, "at/above last threshold");
    }
}

#[test]
fn midpoint_translation_rotation_scale_match_closed_form() {
    let scene = two_node_scene();
    let clips = fixture_clips();
    let tree = fixture_tree();

    // Midpoint parameter 1.0 of [0.0, 2.0] => w = 0.5.
    let blended = blended_local_matrices(&scene, &clips, &tree, 1.0, 0.0).expect("midpoint blend");
    assert_eq!(blended.len(), 2, "locals parallel to scene.nodes");

    // Translation: lerp((0,0,0), (4,2,-2), 0.5) == (2,1,-1), read
    // straight out of the matrix translation column.
    let cols = blended[0].to_cols_array();
    assert_vec3_near(
        Vec3::new(cols[12], cols[13], cols[14]),
        [2.0, 1.0, -1.0],
        "midpoint translation",
    );

    // Decomposed rotation: slerp halfway from identity to +90deg
    // about Y is +45deg about Y (maps +X to (cos45, 0, -sin45)).
    let (scale, rotation, translation) = blended[0].to_scale_rotation_translation();
    let cos45 = core::f32::consts::FRAC_1_SQRT_2;
    assert_vec3_near(
        rotation * Vec3::X,
        [cos45, 0.0, -cos45],
        "midpoint rotation maps +X (+45deg about Y)",
    );
    // Halfway: the angle between the midpoint and each endpoint
    // quaternion is equal (dot with identity and with the +90degY
    // endpoint both equal cos(22.5deg)).
    let s = cos45;
    let halfway_dot = (core::f32::consts::FRAC_PI_8).cos();
    assert!(
        (rotation.dot(dabi_math::Quat::IDENTITY) - halfway_dot).abs() <= EPS,
        "midpoint dot identity = {} (expected cos22.5 = {halfway_dot})",
        rotation.dot(dabi_math::Quat::IDENTITY)
    );
    let endpoint90 = dabi_math::Quat::from_xyzw(0.0, s, 0.0, s);
    assert!(
        (rotation.dot(endpoint90) - halfway_dot).abs() <= EPS,
        "midpoint dot +90degY endpoint = {} (expected cos22.5 = {halfway_dot})",
        rotation.dot(endpoint90)
    );

    // Scale: lerp((1,1,1), (3,1,2), 0.5) == (2,1,1.5).
    assert_vec3_near(scale, [2.0, 1.0, 1.5], "midpoint scale");
    assert_vec3_near(
        translation,
        [2.0, 1.0, -1.0],
        "midpoint decomposed translation",
    );
}

#[test]
fn quarter_parameter_gives_quarter_weight() {
    let scene = two_node_scene();
    let clips = fixture_clips();
    let tree = fixture_tree();

    // Parameter 0.5 of [0.0, 2.0] => w = 0.25:
    // translation lerp((0,0,0), (4,2,-2), 0.25) == (1, 0.5, -0.5).
    let blended = blended_local_matrices(&scene, &clips, &tree, 0.5, 0.0).expect("quarter blend");
    let (_, _, translation) = blended[0].to_scale_rotation_translation();
    assert_vec3_near(translation, [1.0, 0.5, -0.5], "quarter-weight translation");
}

#[test]
fn both_clips_sample_at_the_same_time() {
    let scene = two_node_scene();
    // Time-varying clips: A moves 0 -> 2 on X over [0,1];
    // B moves 4 -> 8 on X over [0,1].
    let moving = |from: f32, to: f32| AnimClip {
        name: String::new(),
        samplers: vec![sampler(
            vec![0.0, 1.0],
            AnimOutputs::Translation(vec![[from, 0.0, 0.0], [to, 0.0, 0.0]]),
        )],
        channels: vec![AnimChannel {
            target_node: 0,
            path: AnimPath::Translation,
            sampler: 0,
        }],
    };
    let clips = vec![moving(0.0, 2.0), moving(4.0, 8.0)];
    let tree = fixture_tree();

    // At time 0.5: A = 1, B = 6; midpoint blend = 3.5.
    let at_half = blended_local_matrices(&scene, &clips, &tree, 1.0, 0.5).expect("blend at t=0.5");
    let (_, _, translation) = at_half[0].to_scale_rotation_translation();
    assert_vec3_near(translation, [3.5, 0.0, 0.0], "same-time blend at t=0.5");

    // At time 0.0: A = 0, B = 4; midpoint blend = 2.0.
    let at_zero = blended_local_matrices(&scene, &clips, &tree, 1.0, 0.0).expect("blend at t=0");
    let (_, _, translation) = at_zero[0].to_scale_rotation_translation();
    assert_vec3_near(translation, [2.0, 0.0, 0.0], "same-time blend at t=0");
}

#[test]
fn missing_track_blends_against_base_pose() {
    let scene = two_node_scene();
    let clips = fixture_clips();
    let tree = fixture_tree();

    // Node 1: clip 0 has no channel (base (0,5,0)); clip 1 sets
    // (0,9,0). Midpoint = (0,7,0).
    let blended = blended_local_matrices(&scene, &clips, &tree, 1.0, 0.0).expect("midpoint blend");
    let (_, _, translation) = blended[1].to_scale_rotation_translation();
    assert_vec3_near(translation, [0.0, 7.0, 0.0], "node1 midpoint vs base pose");
}

#[test]
fn single_entry_tree_is_always_pure() {
    let scene = two_node_scene();
    let clips = fixture_clips();
    let tree = BlendTree1D::new(vec![BlendEntry {
        threshold: 0.5,
        clip: 1,
    }])
    .expect("single entry is valid");
    assert_eq!(tree.len(), 1);
    assert!(!tree.is_empty());

    let expected = posed_local_matrices(&scene, &clips[1], 0.25);
    for parameter in [-3.0, 0.5, 42.0] {
        let actual = blended_local_matrices(&scene, &clips, &tree, parameter, 0.25)
            .expect("single-entry blend");
        assert_bit_equal(&actual, &expected, "single-entry tree");
    }
}

#[test]
fn identical_clip_twice_is_bit_exact_at_any_parameter() {
    let scene = two_node_scene();
    let clips = fixture_clips();
    let tree = BlendTree1D::new(vec![
        BlendEntry {
            threshold: 0.0,
            clip: 1,
        },
        BlendEntry {
            threshold: 1.0,
            clip: 1,
        },
    ])
    .expect("same clip at two thresholds is valid");

    let expected = posed_local_matrices(&scene, &clips[1], 0.75);
    for parameter in [-1.0, 0.37, 1.0, 5.0] {
        let actual = blended_local_matrices(&scene, &clips, &tree, parameter, 0.75)
            .expect("identical-clip blend");
        assert_bit_equal(&actual, &expected, "identical clips");
    }
}

#[test]
fn non_finite_parameter_and_out_of_range_clip_return_none() {
    let scene = two_node_scene();
    let clips = fixture_clips();
    let tree = fixture_tree();

    for parameter in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(
            blended_local_matrices(&scene, &clips, &tree, parameter, 0.0),
            None,
            "non-finite parameter {parameter} must be None"
        );
    }

    // A tree naming a clip past the end of the list: sampling a
    // region that needs that clip fails with None, while the pure
    // clip-0 region (which never resolves it) still succeeds.
    let bad_tree = BlendTree1D::new(vec![
        BlendEntry {
            threshold: 0.0,
            clip: 0,
        },
        BlendEntry {
            threshold: 1.0,
            clip: 99,
        },
    ])
    .expect("indices are resolved at sample time, not construction");
    assert_eq!(
        blended_local_matrices(&scene, &clips, &bad_tree, 0.5, 0.0),
        None,
        "mid-blend needs the out-of-range clip"
    );
    assert_eq!(
        blended_local_matrices(&scene, &clips, &bad_tree, 1.0, 0.0),
        None,
        "pure end at the out-of-range clip"
    );
    let pure = blended_local_matrices(&scene, &clips, &bad_tree, -1.0, 0.0)
        .expect("pure clip-0 region does not resolve clip 99");
    assert_bit_equal(
        &pure,
        &posed_local_matrices(&scene, &clips[0], 0.0),
        "pure end before the out-of-range entry",
    );

    // Empty clip list: nothing resolves.
    assert_eq!(
        blended_local_matrices(&scene, &[], &tree, 0.0, 0.0),
        None,
        "empty clip list"
    );
}

#[test]
fn construction_sorts_thresholds_and_rejects_bad_ones() {
    // Unsorted input is stored in ascending threshold order and
    // blends identically to the pre-sorted tree.
    let scene = two_node_scene();
    let clips = fixture_clips();
    let unsorted = BlendTree1D::new(vec![
        BlendEntry {
            threshold: 2.0,
            clip: 1,
        },
        BlendEntry {
            threshold: 0.0,
            clip: 0,
        },
    ])
    .expect("unsorted distinct thresholds are valid");
    let thresholds: Vec<f32> = unsorted
        .entries()
        .iter()
        .map(|entry| entry.threshold)
        .collect();
    assert_eq!(thresholds, vec![0.0, 2.0], "entries sorted by threshold");
    assert_eq!(unsorted.entries()[0].clip, 0);
    assert_eq!(unsorted.entries()[1].clip, 1);

    let from_unsorted = blended_local_matrices(&scene, &clips, &unsorted, 1.0, 0.0).expect("blend");
    let from_sorted =
        blended_local_matrices(&scene, &clips, &fixture_tree(), 1.0, 0.0).expect("blend");
    assert_bit_equal(
        &from_unsorted,
        &from_sorted,
        "sorted == unsorted construction",
    );

    // Rejected: empty, duplicate thresholds (adjacent and after
    // sorting non-adjacent input), non-finite thresholds.
    assert_eq!(BlendTree1D::new(Vec::new()), None, "empty entries");
    assert_eq!(
        BlendTree1D::new(vec![
            BlendEntry {
                threshold: 1.0,
                clip: 0,
            },
            BlendEntry {
                threshold: 1.0,
                clip: 1,
            },
        ]),
        None,
        "duplicate thresholds"
    );
    assert_eq!(
        BlendTree1D::new(vec![
            BlendEntry {
                threshold: 2.0,
                clip: 0,
            },
            BlendEntry {
                threshold: 1.0,
                clip: 1,
            },
            BlendEntry {
                threshold: 2.0,
                clip: 1,
            },
        ]),
        None,
        "duplicate thresholds after sorting"
    );
    for threshold in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(
            BlendTree1D::new(vec![BlendEntry { threshold, clip: 0 }]),
            None,
            "non-finite threshold {threshold}"
        );
    }
}

#[test]
fn interior_threshold_is_pure_and_output_is_deterministic() {
    let scene = two_node_scene();
    let clips = fixture_clips();
    // Three entries: exact hit on the middle threshold is pure.
    let tree = BlendTree1D::new(vec![
        BlendEntry {
            threshold: 0.0,
            clip: 0,
        },
        BlendEntry {
            threshold: 1.0,
            clip: 1,
        },
        BlendEntry {
            threshold: 2.0,
            clip: 0,
        },
    ])
    .expect("three distinct thresholds are valid");

    let at_middle = blended_local_matrices(&scene, &clips, &tree, 1.0, 0.0)
        .expect("blend at interior threshold");
    assert_bit_equal(
        &at_middle,
        &posed_local_matrices(&scene, &clips[1], 0.0),
        "exact interior threshold",
    );

    // Same inputs twice -> bit-identical outputs, mid-blend included.
    let first = blended_local_matrices(&scene, &clips, &tree, 0.3, 0.6).expect("blend");
    let second = blended_local_matrices(&scene, &clips, &tree, 0.3, 0.6).expect("blend");
    assert_bit_equal(&first, &second, "deterministic repeat");
}

#[test]
fn empty_scene_blends_to_empty() {
    let scene = CanonicalScene::default();
    let clips = fixture_clips();
    let tree = fixture_tree();
    let blended =
        blended_local_matrices(&scene, &clips, &tree, 1.0, 0.0).expect("empty scene still blends");
    assert!(blended.is_empty(), "no nodes -> no locals");
}
