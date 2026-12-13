//! Pose retargeting + root motion ([`retarget_locals`],
//! [`root_motion_delta`], [`root_motion_yaw_delta`]): a translating
//! root gives the exact sampler-lerp delta, a rotation-only clip
//! gives a zero root delta, same-skeleton retargeting is a
//! bit-exact pass-through, rotation deltas transfer onto a
//! differently-offset rest skeleton (world quaternions match the
//! source pose, end swings toward -Z, destination bone lengths
//! preserved, not source positions), the root translation delta
//! applies 1:1 while non-root translations/scales stay at rest,
//! unmatched/unnamed nodes keep their rest bits, and invalid
//! inputs return `None` with deterministic repeats.

#![forbid(unsafe_code)]

use dabi_anim::{
    node_local_matrix, posed_local_matrices, retarget_locals, root_motion_delta,
    root_motion_yaw_delta, trs_matrix, world_transforms,
};
use dabi_asset_types::{
    AnimChannel, AnimClip, AnimOutputs, AnimPath, AnimSampler, CanonicalScene, Interpolation,
    NodeData,
};
use dabi_math::{Mat4, Quat, Vec3};

const IDENT: [f32; 4] = [0.0, 0.0, 0.0, 1.0];

fn quat_y90() -> [f32; 4] {
    let s = core::f32::consts::FRAC_1_SQRT_2;
    [0.0, s, 0.0, s]
}

fn quat_y_neg90() -> [f32; 4] {
    let s = core::f32::consts::FRAC_1_SQRT_2;
    [0.0, -s, 0.0, s]
}

fn quat_x90() -> [f32; 4] {
    let s = core::f32::consts::FRAC_1_SQRT_2;
    [s, 0.0, 0.0, s]
}

fn node(
    name: &str,
    translation: [f32; 3],
    rotation_xyzw: [f32; 4],
    scale: [f32; 3],
    children: Vec<usize>,
) -> NodeData {
    NodeData {
        name: name.to_owned(),
        translation,
        rotation_xyzw,
        scale,
        children,
        ..NodeData::default()
    }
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

fn assert_close(actual: f32, expected: f32, eps: f32, what: &str) {
    assert!(
        (actual - expected).abs() <= eps,
        "{what}: actual {actual}, expected {expected}, eps {eps}"
    );
}

fn assert_vec_near(actual: Vec3, expected: [f32; 3], eps: f32, what: &str) {
    let diff = (actual - Vec3::from(expected)).length();
    assert!(
        diff <= eps,
        "{what}: actual {actual:?}, expected {expected:?}, |diff| {diff} > {eps}"
    );
}

/// World positions (matrix origins) of every node under `locals`.
fn positions(scene: &CanonicalScene, locals: &[Mat4]) -> Vec<Vec3> {
    world_transforms(scene, locals)
        .iter()
        .map(|world| world.transform_point3(Vec3::ZERO))
        .collect()
}

/// World quaternion (decomposed) of node `index` under `locals`.
fn world_rotation(scene: &CanonicalScene, locals: &[Mat4], index: usize) -> Quat {
    world_transforms(scene, locals)[index]
        .to_scale_rotation_translation()
        .1
}

fn static_locals(scene: &CanonicalScene) -> Vec<Mat4> {
    scene.nodes.iter().map(node_local_matrix).collect()
}

fn sampler(times: Vec<f32>, outputs: AnimOutputs) -> AnimSampler {
    AnimSampler {
        times,
        interpolation: Interpolation::Linear,
        outputs,
    }
}

fn channel(target_node: usize, path: AnimPath, sampler_index: usize) -> AnimChannel {
    AnimChannel {
        target_node,
        path,
        sampler: sampler_index,
    }
}

/// Root at the origin with one child at +Y; the clip translates the
/// root 0 -> 3 on X over [0, 1] (linear).
fn translating_fixture() -> (CanonicalScene, AnimClip) {
    let scene = CanonicalScene {
        nodes: vec![
            node("root", [0.0; 3], IDENT, [1.0; 3], vec![1]),
            node("child", [0.0, 2.0, 0.0], IDENT, [1.0; 3], Vec::new()),
        ],
        ..CanonicalScene::default()
    };
    let clip = AnimClip {
        name: "translate".to_owned(),
        samplers: vec![sampler(
            vec![0.0, 1.0],
            AnimOutputs::Translation(vec![[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]]),
        )],
        channels: vec![channel(0, AnimPath::Translation, 0)],
    };
    (scene, clip)
}

#[test]
fn root_motion_delta_is_exact_sampler_lerp_and_negates_when_reversed() {
    let (scene, clip) = translating_fixture();

    // x(t) = 3t exactly (f32 lerp of exact halves): x(0.25) = 0.75,
    // x(0.75) = 2.25, delta = 1.5 on X.
    let delta = root_motion_delta(&scene, &clip, 0.25, 0.75, 0).expect("root delta");
    assert_vec_near(delta, [1.5, 0.0, 0.0], 1e-6, "forward root delta");
    // The child rides the root translation through the hierarchy.
    let child_delta = root_motion_delta(&scene, &clip, 0.25, 0.75, 1).expect("child delta");
    assert_vec_near(
        child_delta,
        [1.5, 0.0, 0.0],
        1e-6,
        "child delta via hierarchy",
    );
    // Reversed interval negates; a zero-length interval is zero.
    let reversed = root_motion_delta(&scene, &clip, 0.75, 0.25, 0).expect("reversed delta");
    assert_vec_near(reversed, [-1.5, 0.0, 0.0], 1e-6, "reversed root delta");
    let zero = root_motion_delta(&scene, &clip, 0.3, 0.3, 0).expect("zero delta");
    assert_vec_near(zero, [0.0, 0.0, 0.0], 1e-6, "zero-length interval");
}

#[test]
fn root_motion_rotation_only_clip_has_zero_root_delta_and_invalid_inputs_are_none() {
    // Root rotation-only clip: the root origin never moves.
    let scene = CanonicalScene {
        nodes: vec![
            node("root", [5.0, 0.0, 0.0], IDENT, [1.0; 3], vec![1]),
            node("child", [1.0, 0.0, 0.0], IDENT, [1.0; 3], Vec::new()),
        ],
        ..CanonicalScene::default()
    };
    let clip = AnimClip {
        name: "turn".to_owned(),
        samplers: vec![sampler(
            vec![0.0, 1.0],
            AnimOutputs::Rotation(vec![IDENT, quat_y90()]),
        )],
        channels: vec![channel(0, AnimPath::Rotation, 0)],
    };
    let delta = root_motion_delta(&scene, &clip, 0.25, 0.75, 0).expect("rotation-only delta");
    assert_vec_near(delta, [0.0, 0.0, 0.0], 1e-6, "rotation-only root delta");

    // Out-of-range node, non-finite times, empty scene: None.
    assert_eq!(root_motion_delta(&scene, &clip, 0.0, 1.0, 99), None);
    assert_eq!(root_motion_delta(&scene, &clip, f32::NAN, 1.0, 0), None);
    assert_eq!(
        root_motion_delta(&scene, &clip, 0.0, f32::INFINITY, 0),
        None
    );
    assert_eq!(
        root_motion_delta(&CanonicalScene::default(), &clip, 0.0, 1.0, 0),
        None
    );
    assert_eq!(root_motion_yaw_delta(&scene, &clip, 0.0, 1.0, 99), None);
    assert_eq!(root_motion_yaw_delta(&scene, &clip, f32::NAN, 1.0, 0), None);
}

#[test]
fn root_motion_yaw_delta_tracks_y_rotation_ignores_pitch_and_rejects_vertical() {
    let scene = CanonicalScene {
        nodes: vec![node("root", [0.0; 3], IDENT, [1.0; 3], Vec::new())],
        ..CanonicalScene::default()
    };
    let turn_y = AnimClip {
        name: "yaw".to_owned(),
        samplers: vec![sampler(
            vec![0.0, 1.0],
            AnimOutputs::Rotation(vec![IDENT, quat_y90()]),
        )],
        channels: vec![channel(0, AnimPath::Rotation, 0)],
    };
    // Slerp: yaw(0.25) = 22.5deg, yaw(0.75) = 67.5deg, delta = 45deg.
    let yaw = root_motion_yaw_delta(&scene, &turn_y, 0.25, 0.75, 0).expect("yaw delta");
    assert_close(
        yaw,
        core::f32::consts::FRAC_PI_4,
        1e-5,
        "yaw delta 0.25->0.75",
    );
    let yaw_back = root_motion_yaw_delta(&scene, &turn_y, 0.75, 0.25, 0).expect("yaw back");
    assert_close(
        yaw_back,
        -core::f32::consts::FRAC_PI_4,
        1e-5,
        "yaw delta reversed",
    );

    // Pitch about X keeps the XZ heading at 0 (forward tilts up but
    // its horizontal projection still points down -Z for < 90deg).
    let pitch = AnimClip {
        name: "pitch".to_owned(),
        samplers: vec![sampler(
            vec![0.0, 1.0],
            AnimOutputs::Rotation(vec![IDENT, quat_x90()]),
        )],
        channels: vec![channel(0, AnimPath::Rotation, 0)],
    };
    let pitch_yaw = root_motion_yaw_delta(&scene, &pitch, 0.25, 0.75, 0).expect("pitch yaw");
    assert_close(pitch_yaw, 0.0, 1e-5, "pitch keeps yaw zero");

    // Looking straight up (+90deg about X maps -Z to +Y): no heading.
    let vertical = AnimClip {
        name: "vertical".to_owned(),
        samplers: vec![sampler(vec![0.0], AnimOutputs::Rotation(vec![quat_x90()]))],
        channels: vec![channel(0, AnimPath::Rotation, 0)],
    };
    assert_eq!(root_motion_yaw_delta(&scene, &vertical, 0.0, 0.0, 0), None);
    // The position delta on the same clip is still well-defined.
    let vertical_delta =
        root_motion_delta(&scene, &vertical, 0.0, 0.0, 0).expect("vertical position delta");
    assert_vec_near(
        vertical_delta,
        [0.0, 0.0, 0.0],
        1e-6,
        "vertical clip zero delta",
    );
}

/// Three-bone chain root -> arm -> hand, unit bones along +X.
fn three_bone_scene() -> CanonicalScene {
    CanonicalScene {
        nodes: vec![
            node("root", [0.0; 3], IDENT, [1.0; 3], vec![1]),
            node("arm", [1.0, 0.0, 0.0], IDENT, [1.0; 3], vec![2]),
            node("hand", [1.0, 0.0, 0.0], IDENT, [1.0; 3], Vec::new()),
        ],
        ..CanonicalScene::default()
    }
}

#[test]
fn retarget_identity_same_skeleton_is_bit_exact_for_rotation_and_root_translation_clip() {
    let scene = three_bone_scene();
    // Arm rotates identity -> +90degY; root translates 0 -> 3 on X.
    let clip = AnimClip {
        name: "posed".to_owned(),
        samplers: vec![
            sampler(
                vec![0.0, 1.0],
                AnimOutputs::Rotation(vec![IDENT, quat_y90()]),
            ),
            sampler(
                vec![0.0, 1.0],
                AnimOutputs::Translation(vec![[0.0; 3], [3.0, 0.0, 0.0]]),
            ),
        ],
        channels: vec![
            channel(1, AnimPath::Rotation, 0),
            channel(0, AnimPath::Translation, 1),
        ],
    };
    let posed = posed_local_matrices(&scene, &clip, 1.0);
    let out = retarget_locals(&scene, &posed, &scene).expect("identity retarget");
    assert_bit_equal(&out, &posed, "same-skeleton retarget pass-through");
}

/// Source skeleton (identity rests, arm posed +90degY) and a
/// destination skeleton whose rest differs by a -90degY offset on
/// the arm local, compensated by +90degY on the root local (so the
/// destination arm rest *world* quaternion is identity, like the
/// source's). Hand-built posed locals via `trs_matrix`.
fn rotation_transfer_fixture() -> (CanonicalScene, Vec<Mat4>, CanonicalScene) {
    let src_scene = three_bone_scene();
    let src_locals = vec![
        trs_matrix([0.0; 3], IDENT, [1.0; 3]),
        trs_matrix([1.0, 0.0, 0.0], quat_y90(), [1.0; 3]),
        trs_matrix([1.0, 0.0, 0.0], IDENT, [1.0; 3]),
    ];
    let dst_scene = CanonicalScene {
        nodes: vec![
            node("root", [0.0; 3], quat_y90(), [1.0; 3], vec![1]),
            node("arm", [1.0, 0.0, 0.0], quat_y_neg90(), [1.0; 3], vec![2]),
            node("hand", [1.0, 0.0, 0.0], IDENT, [1.0; 3], Vec::new()),
        ],
        ..CanonicalScene::default()
    };
    (src_scene, src_locals, dst_scene)
}

#[test]
fn retarget_rotation_transfer_matches_src_world_quats_and_swings_end_toward_negative_z() {
    let (src_scene, src_locals, dst_scene) = rotation_transfer_fixture();

    // Setup pins (computed from the fixture arithmetic):
    // - src posed hand: root I, arm at (1,0,0) rotY+90 (maps +X to
    //   -Z), hand at (1,0,-1); src posed arm/hand world quats rotY90.
    // - dst rest hand: root rotY+90 puts the arm at (0,0,-1), arm
    //   world quat rotY+90 * rotY-90 = I, hand at (1,0,-1).
    let src_pos = positions(&src_scene, &src_locals);
    assert_vec_near(src_pos[2], [1.0, 0.0, -1.0], 1e-5, "src posed hand");
    let dst_rest = static_locals(&dst_scene);
    let dst_rest_pos = positions(&dst_scene, &dst_rest);
    assert_vec_near(dst_rest_pos[2], [1.0, 0.0, -1.0], 1e-5, "dst rest hand");

    let out = retarget_locals(&src_scene, &src_locals, &dst_scene).expect("rotation retarget");

    // World quaternions land on the SOURCE POSED world quaternions
    // (delta = rotY+90 over identity rests, applied to dst rests
    // whose world quats are identity) — pin via a rotated vector
    // and |dot| so quat sign representation cannot flake the test.
    for index in [1_usize, 2_usize] {
        let dst_rot = world_rotation(&dst_scene, &out, index);
        let src_rot = world_rotation(&src_scene, &src_locals, index);
        assert_vec_near(
            dst_rot * Vec3::X,
            [0.0, 0.0, -1.0],
            1e-5,
            "world quat maps +X",
        );
        assert!(
            (dst_rot.dot(src_rot).abs() - 1.0).abs() <= 1e-5,
            "node {index} dst world quat == src posed world quat (up to sign)"
        );
    }

    // Bend direction: dst hand swings from rest (1,0,-1) to
    // (0,0,-2) — toward -Z (and -X), z strictly decreasing. Arm
    // lands at (0,0,-1) under the root's +90degY rest.
    let dst_pos = positions(&dst_scene, &out);
    assert_vec_near(dst_pos[1], [0.0, 0.0, -1.0], 1e-5, "dst retargeted arm");
    assert_vec_near(dst_pos[2], [0.0, 0.0, -2.0], 1e-5, "dst retargeted hand");
    assert!(
        dst_pos[2].z < dst_rest_pos[2].z - 0.5,
        "hand swings toward -Z: rest {}, retargeted {}",
        dst_rest_pos[2].z,
        dst_pos[2].z
    );
}

#[test]
fn retarget_root_translation_delta_applies_one_to_one_and_nonroots_keep_rest() {
    let src_scene = CanonicalScene {
        nodes: vec![
            node("root", [0.0; 3], IDENT, [1.0; 3], vec![1]),
            node("child", [0.0, 1.0, 0.0], IDENT, [1.0; 3], Vec::new()),
        ],
        ..CanonicalScene::default()
    };
    // Source pose: root translated +2 on X from rest; child local
    // translation changed to (0,5,0) — must NOT transfer.
    let src_locals = vec![
        trs_matrix([2.0, 0.0, 0.0], IDENT, [1.0; 3]),
        trs_matrix([0.0, 5.0, 0.0], IDENT, [1.0; 3]),
    ];
    let dst_scene = CanonicalScene {
        nodes: vec![
            node("root", [10.0, 0.0, 0.0], IDENT, [1.0; 3], vec![1]),
            node("child", [0.0, 1.0, 0.0], IDENT, [2.0; 3], Vec::new()),
        ],
        ..CanonicalScene::default()
    };
    let out = retarget_locals(&src_scene, &src_locals, &dst_scene).expect("root retarget");

    // Root: dst rest (10,0,0) + src delta ((2,0,0) - (0,0,0)) = (12,0,0).
    let (root_scale, _, root_translation) = out[0].to_scale_rotation_translation();
    assert_vec_near(
        root_translation,
        [12.0, 0.0, 0.0],
        1e-6,
        "dst root local translation",
    );
    assert_vec_near(root_scale, [1.0, 1.0, 1.0], 1e-6, "dst root local scale");
    // Child: rest local bit-for-bit (translation and scale 2 kept).
    let dst_rest = static_locals(&dst_scene);
    assert_eq!(
        bits(out[1]),
        bits(dst_rest[1]),
        "non-root local keeps rest bits"
    );
    let (child_scale, _, child_translation) = out[1].to_scale_rotation_translation();
    assert_vec_near(
        child_translation,
        [0.0, 1.0, 0.0],
        1e-6,
        "dst child local translation",
    );
    assert_vec_near(child_scale, [2.0, 2.0, 2.0], 1e-6, "dst child local scale");
    // World: child rides the retargeted root to (12,1,0).
    let pos = positions(&dst_scene, &out);
    assert_vec_near(pos[0], [12.0, 0.0, 0.0], 1e-6, "dst root world");
    assert_vec_near(pos[1], [12.0, 1.0, 0.0], 1e-6, "dst child world");
}

#[test]
fn retarget_unmatched_and_unnamed_keep_rest_bits_and_propagate_through_unmatched_parent() {
    // Source: root -> [arm, extra], plus an unnamed node. The posed
    // arm rotates +90degY; `extra` and the unnamed node are decoys.
    let src_scene = CanonicalScene {
        nodes: vec![
            node("root", [0.0; 3], IDENT, [1.0; 3], vec![1, 2]),
            node("arm", [1.0, 0.0, 0.0], IDENT, [1.0; 3], Vec::new()),
            node("extra", [9.0, 9.0, 9.0], IDENT, [1.0; 3], Vec::new()),
            node("", [5.0, 0.0, 0.0], quat_y90(), [1.0; 3], Vec::new()),
        ],
        ..CanonicalScene::default()
    };
    let src_locals = vec![
        trs_matrix([0.0; 3], IDENT, [1.0; 3]),
        trs_matrix([1.0, 0.0, 0.0], quat_y90(), [1.0; 3]),
        trs_matrix([9.0, 9.0, 9.0], quat_y90(), [1.0; 3]),
        trs_matrix([5.0, 0.0, 0.0], IDENT, [1.0; 3]),
    ];
    // Destination: root -> prop (unmatched) -> arm (matched), plus
    // an unnamed leaf. Prop rest rotation +90degY.
    let dst_scene = CanonicalScene {
        nodes: vec![
            node("root", [0.0; 3], IDENT, [1.0; 3], vec![1]),
            node("prop", [1.0, 0.0, 0.0], quat_y90(), [1.0; 3], vec![2]),
            node("arm", [1.0, 0.0, 0.0], IDENT, [1.0; 3], Vec::new()),
            node("", [7.0, 7.0, 7.0], quat_y90(), [2.0; 3], Vec::new()),
        ],
        ..CanonicalScene::default()
    };
    let dst_rest = static_locals(&dst_scene);
    let out = retarget_locals(&src_scene, &src_locals, &dst_scene).expect("unmatched retarget");
    assert_eq!(
        out.len(),
        dst_scene.nodes.len(),
        "output parallel to dst nodes"
    );

    // Unmatched prop and unnamed dst node keep rest bits exactly
    // (the unnamed dst node must NOT match the unnamed src node).
    assert_eq!(
        bits(out[1]),
        bits(dst_rest[1]),
        "unmatched prop keeps rest bits"
    );
    assert_eq!(
        bits(out[3]),
        bits(dst_rest[3]),
        "unnamed dst node keeps rest bits"
    );

    // The matched arm under the unmatched prop: delta rotY+90 over
    // dst rest world rotY+90 (root I * prop rotY90 * arm I) gives
    // desired world rotY180, converting against prop's retargeted
    // world (rotY+90). Arm world pos: prop at (1,0,0), plus its
    // rotY+90 applied to (1,0,0) = (0,0,-1) -> (1,0,-1).
    let arm_rot = world_rotation(&dst_scene, &out, 2);
    assert_vec_near(
        arm_rot * Vec3::X,
        [-1.0, 0.0, 0.0],
        1e-5,
        "arm world quat rotY180",
    );
    let pos = positions(&dst_scene, &out);
    assert_vec_near(
        pos[2],
        [1.0, 0.0, -1.0],
        1e-5,
        "arm world through unmatched parent",
    );
}

#[test]
fn retarget_preserves_dst_bone_lengths_not_src_positions() {
    let src_scene = three_bone_scene();
    let src_locals = vec![
        trs_matrix([0.0; 3], IDENT, [1.0; 3]),
        trs_matrix([1.0, 0.0, 0.0], quat_y90(), [1.0; 3]),
        trs_matrix([1.0, 0.0, 0.0], IDENT, [1.0; 3]),
    ];
    // Destination bones are 2 and 3 long (source bones are 1 and 1).
    let dst_scene = CanonicalScene {
        nodes: vec![
            node("root", [0.0; 3], IDENT, [1.0; 3], vec![1]),
            node("arm", [2.0, 0.0, 0.0], IDENT, [1.0; 3], vec![2]),
            node("hand", [3.0, 0.0, 0.0], IDENT, [1.0; 3], Vec::new()),
        ],
        ..CanonicalScene::default()
    };
    let out = retarget_locals(&src_scene, &src_locals, &dst_scene).expect("length retarget");

    // Direction swings like the source (mid rotY+90 sends +X to -Z)
    // but segment lengths stay the destination's 2 and 3: end at
    // (2,0,-3), NOT the source posed end (1,0,-1).
    let pos = positions(&dst_scene, &out);
    assert_vec_near(pos[1], [2.0, 0.0, 0.0], 1e-5, "dst arm world");
    assert_vec_near(pos[2], [2.0, 0.0, -3.0], 1e-5, "dst hand world");
    assert_close((pos[1] - pos[0]).length(), 2.0, 1e-5, "dst bone 1 length");
    assert_close((pos[2] - pos[1]).length(), 3.0, 1e-5, "dst bone 2 length");
    let src_end = positions(&src_scene, &src_locals)[2];
    assert!(
        (pos[2] - src_end).length() > 0.5,
        "dst end must differ from src end when bone lengths differ"
    );
    // Non-root local translations/scales are the destination rests.
    let (_, _, mid_translation) = out[1].to_scale_rotation_translation();
    assert_vec_near(
        mid_translation,
        [2.0, 0.0, 0.0],
        1e-6,
        "dst mid local translation",
    );
    let (_, _, hand_translation) = out[2].to_scale_rotation_translation();
    assert_vec_near(
        hand_translation,
        [3.0, 0.0, 0.0],
        1e-6,
        "dst hand local translation",
    );
}

#[test]
fn retarget_invalid_inputs_return_none() {
    let (src_scene, src_locals, dst_scene) = rotation_transfer_fixture();

    // Length mismatches in both directions.
    assert_eq!(
        retarget_locals(&src_scene, &src_locals[..2], &dst_scene),
        None,
        "short src_locals"
    );
    let mut long = src_locals.clone();
    long.push(Mat4::IDENTITY);
    assert_eq!(
        retarget_locals(&src_scene, &long, &dst_scene),
        None,
        "long src_locals"
    );

    // Non-finite source locals (NaN and infinite elements).
    let mut nan_locals = src_locals.clone();
    nan_locals[1] = trs_matrix([f32::NAN, 0.0, 0.0], IDENT, [1.0; 3]);
    assert_eq!(
        retarget_locals(&src_scene, &nan_locals, &dst_scene),
        None,
        "NaN src local"
    );
    let mut inf_locals = src_locals.clone();
    inf_locals[0] = trs_matrix([f32::INFINITY, 0.0, 0.0], IDENT, [1.0; 3]);
    assert_eq!(
        retarget_locals(&src_scene, &inf_locals, &dst_scene),
        None,
        "infinite src local"
    );

    // Zero name matches (and the empty-scene case).
    let alien_scene = CanonicalScene {
        nodes: vec![node("alien", [0.0; 3], IDENT, [1.0; 3], Vec::new())],
        ..CanonicalScene::default()
    };
    assert_eq!(
        retarget_locals(&src_scene, &src_locals, &alien_scene),
        None,
        "zero matches"
    );
    assert_eq!(
        retarget_locals(&CanonicalScene::default(), &[], &CanonicalScene::default()),
        None,
        "empty scenes have zero matches"
    );

    // Non-finite destination rest translation.
    let nan_dst = CanonicalScene {
        nodes: vec![node(
            "root",
            [f32::NAN, 0.0, 0.0],
            IDENT,
            [1.0; 3],
            Vec::new(),
        )],
        ..CanonicalScene::default()
    };
    assert_eq!(
        retarget_locals(&src_scene, &src_locals, &nan_dst),
        None,
        "NaN dst rest translation"
    );
}

#[test]
fn retarget_is_deterministic_and_leaves_source_locals_untouched() {
    let (src_scene, src_locals, dst_scene) = rotation_transfer_fixture();
    let before = src_locals.clone();
    let first = retarget_locals(&src_scene, &src_locals, &dst_scene).expect("first retarget");
    let second = retarget_locals(&src_scene, &src_locals, &dst_scene).expect("second retarget");
    assert_bit_equal(
        &first,
        &second,
        "identical inputs retarget deterministically",
    );
    assert_bit_equal(&src_locals, &before, "source locals untouched");
}
