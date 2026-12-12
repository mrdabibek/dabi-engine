//! Bit-exact equivalence of [`skin_matrices_with_worlds`] (the
//! pre-resolved-worlds hot-path core) against [`skin_matrices`]
//! (which resolves worlds internally via [`world_transforms`]).
//! Every comparison uses the full `f32` bit pattern of each matrix
//! element, so a regrouped float product fails even when the
//! matrices are numerically near-equal. Also covers the preserved
//! fallback semantics of the new entry point: short/empty worlds
//! slices, out-of-range joints, missing inverse-bind matrices, and
//! a singular mesh-node world all fall back exactly as in
//! [`skin_matrices`].

#![forbid(unsafe_code)]

use dabi_anim::{skin_matrices, skin_matrices_with_worlds, trs_matrix, world_transforms};
use dabi_asset_types::{CanonicalScene, NodeData, SkinData};
use dabi_math::{Mat4, Vec3};

fn node(children: Vec<usize>) -> NodeData {
    NodeData {
        children,
        ..NodeData::default()
    }
}

fn scene(nodes: Vec<NodeData>) -> CanonicalScene {
    CanonicalScene {
        nodes,
        ..CanonicalScene::default()
    }
}

/// Deterministic non-commuting locals (distinct translation, rotation
/// and scale per index mod 4, mirroring the `world_transforms`
/// tests), so multiplication order is observable.
fn varied_local(index: usize) -> Mat4 {
    let s = core::f32::consts::FRAC_1_SQRT_2;
    let (translation, rotation, scale) = match index % 4 {
        0 => ([1.0, 0.5, -1.0], [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0]),
        1 => ([0.0, 2.0, 0.25], [0.0, 0.0, s, s], [2.0, 1.0, 0.5]),
        2 => ([-1.0, 0.0, 3.0], [0.0, s, 0.0, s], [0.5, 2.0, 1.5]),
        _ => ([0.25, -0.5, 1.0], [s, 0.0, 0.0, s], [1.25, 0.75, 2.0]),
    };
    trs_matrix(translation, rotation, scale)
}

fn varied_locals(count: usize) -> Vec<Mat4> {
    (0..count).map(varied_local).collect()
}

fn chain(count: usize) -> CanonicalScene {
    scene(
        (0..count)
            .map(|index| {
                node(if index + 1 < count {
                    vec![index + 1]
                } else {
                    Vec::new()
                })
            })
            .collect(),
    )
}

/// Varied inverse-bind matrices (translations, rotations, scales)
/// for `count` joints.
fn varied_ibms(count: usize) -> Vec<[f32; 16]> {
    (0..count)
        .map(|index| {
            let translation = match index % 4 {
                0 => [-1.0, 0.0, 0.25],
                1 => [-2.0, 0.5, 0.25],
                2 => [-3.0, 1.0, 0.25],
                _ => [-4.0, 1.5, 0.25],
            };
            let offset = Mat4::from_translation(Vec3::from(translation));
            (offset * varied_local(index + 1)).to_cols_array()
        })
        .collect()
}

fn skin(joints: Vec<usize>, ibm_count: usize) -> SkinData {
    SkinData {
        name: "test skin".to_owned(),
        joints,
        inverse_bind_matrices: varied_ibms(ibm_count),
        skeleton: None,
    }
}

fn bits(matrix: Mat4) -> [u32; 16] {
    matrix.to_cols_array().map(f32::to_bits)
}

fn assert_bit_exact(actual: &[Mat4], expected: &[Mat4], what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: length mismatch");
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(bits(*a), bits(*e), "{what}: joint {index} must bit-match");
    }
}

/// The core equivalence: `skin_matrices_with_worlds` fed with
/// `world_transforms(scene, locals)` must reproduce `skin_matrices`
/// bit-for-bit.
fn assert_equivalent(
    scene: &CanonicalScene,
    skin: &SkinData,
    locals: &[Mat4],
    mesh_node_world: Mat4,
    what: &str,
) {
    let worlds = world_transforms(scene, locals);
    let expected = skin_matrices(scene, skin, locals, mesh_node_world);
    let actual = skin_matrices_with_worlds(skin, &worlds, mesh_node_world);
    assert_bit_exact(&actual, &expected, what);
}

/// Manual per-joint expectation in the documented operation order
/// (`mesh_inverse * joint_world * inverse_bind`), for checking the
/// fallback rows identity-by-identity.
fn expected_row(
    mesh_inverse: Mat4,
    joint_world: Mat4,
    skin: &SkinData,
    joint_index: usize,
) -> Mat4 {
    let inverse_bind = skin
        .inverse_bind_matrices
        .get(joint_index)
        .map_or(Mat4::IDENTITY, Mat4::from_cols_array);
    mesh_inverse * joint_world * inverse_bind
}

#[test]
fn two_joint_chain_bit_exact() {
    // root -> joint0 -> joint1, bind-style exact IBMs.
    let scene = chain(3);
    let skin = skin(vec![1, 2], 2);
    let locals = varied_locals(3);
    let mesh_world = Mat4::from_translation(Vec3::new(10.0, 0.0, 0.0));
    assert_equivalent(&scene, &skin, &locals, mesh_world, "two-joint chain");
    // Identity mesh world as well.
    assert_equivalent(
        &scene,
        &skin,
        &locals,
        Mat4::IDENTITY,
        "two-joint chain (I)",
    );
}

#[test]
fn non_commuting_scales_bit_exact() {
    // Four-node chain, every node a joint, non-uniform scales and
    // mixed rotations in the locals, the IBMs and the mesh world:
    // any regrouping of the products changes the bits.
    let scene = chain(4);
    let skin = skin(vec![0, 1, 2, 3], 4);
    let locals = varied_locals(4);
    let mesh_world = varied_local(2) * varied_local(1);
    assert_equivalent(&scene, &skin, &locals, mesh_world, "non-commuting scales");

    // Missing locals entries (truncated slice) resolve identically
    // through both entry points.
    assert_equivalent(
        &scene,
        &skin,
        &varied_locals(2),
        mesh_world,
        "truncated locals",
    );
    assert_equivalent(&scene, &skin, &[], mesh_world, "empty locals");
}

#[test]
fn empty_joints_bit_exact() {
    let scene = chain(3);
    let skin = skin(Vec::new(), 0);
    let locals = varied_locals(3);
    let worlds = world_transforms(&scene, &locals);
    let actual = skin_matrices_with_worlds(&skin, &worlds, Mat4::IDENTITY);
    let expected = skin_matrices(&scene, &skin, &locals, Mat4::IDENTITY);
    assert!(actual.is_empty(), "empty joints must give an empty result");
    assert_bit_exact(&actual, &expected, "empty joints");
    // No worlds at all must not panic either.
    assert_eq!(
        skin_matrices_with_worlds(&skin, &[], Mat4::IDENTITY),
        Vec::<Mat4>::new()
    );
}

#[test]
fn out_of_range_joint_and_missing_ibm_bit_exact() {
    let scene = chain(3);
    // Joint 99 is out of range; joints 1 and 0 run past the single
    // IBM entry (missing IBM -> identity).
    let skin = skin(vec![99, 1, 0], 1);
    let locals = varied_locals(3);
    let mesh_world = varied_local(3);
    assert_equivalent(
        &scene,
        &skin,
        &locals,
        mesh_world,
        "oob joint + missing IBM",
    );

    // The out-of-range row is mesh_inverse * IDENTITY * IBM[0].
    let worlds = world_transforms(&scene, &locals);
    let mesh_inverse = mesh_world.try_inverse().unwrap_or(Mat4::IDENTITY);
    let actual = skin_matrices_with_worlds(&skin, &worlds, mesh_world);
    assert_eq!(
        bits(actual[0]),
        bits(expected_row(mesh_inverse, Mat4::IDENTITY, &skin, 0)),
        "out-of-range joint row must be the identity-world fallback"
    );
}

#[test]
fn short_and_empty_worlds_fall_back_to_identity() {
    let scene = chain(3);
    let skin = skin(vec![0, 1, 2, 99], 4);
    let locals = varied_locals(3);
    let mesh_world = varied_local(0);
    let mesh_inverse = mesh_world.try_inverse().unwrap_or(Mat4::IDENTITY);

    // Empty worlds slice == empty locals through `skin_matrices`:
    // every joint world is the identity fallback, bit-for-bit.
    let from_empty_worlds = skin_matrices_with_worlds(&skin, &[], mesh_world);
    let from_empty_locals = skin_matrices(&scene, &skin, &[], mesh_world);
    assert_bit_exact(
        &from_empty_worlds,
        &from_empty_locals,
        "empty worlds vs empty locals",
    );
    for (index, matrix) in from_empty_worlds.iter().enumerate() {
        assert_eq!(
            bits(*matrix),
            bits(expected_row(mesh_inverse, Mat4::IDENTITY, &skin, index)),
            "empty-worlds joint {index} must be the identity-world row"
        );
    }

    // Truncated worlds: joint 0 resolves normally, joints 1+ fall
    // back to the identity world, exactly per-joint.
    let full_worlds = world_transforms(&scene, &locals);
    let truncated = skin_matrices_with_worlds(&skin, &full_worlds[..1], mesh_world);
    let expected: Vec<Mat4> = (0..skin.joints.len())
        .map(|index| {
            let joint_world = full_worlds
                .get(skin.joints[index])
                .filter(|_| index == 0)
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            expected_row(mesh_inverse, joint_world, &skin, index)
        })
        .collect();
    assert_bit_exact(&truncated, &expected, "truncated worlds slice");
    // Over-long worlds past the node count are simply never read
    // for in-range joints: equivalence with the full slice holds.
    let mut over_long = full_worlds.clone();
    over_long.push(varied_local(1));
    let from_over_long = skin_matrices_with_worlds(&skin, &over_long, mesh_world);
    let from_full = skin_matrices_with_worlds(&skin, &full_worlds, mesh_world);
    assert_bit_exact(&from_over_long, &from_full, "over-long worlds slice");
}

#[test]
fn singular_mesh_world_bit_exact() {
    // A singular (zero) mesh-node world falls back to the identity
    // inverse in both entry points.
    let scene = chain(3);
    let skin = skin(vec![1, 2], 2);
    let locals = varied_locals(3);
    assert_equivalent(&scene, &skin, &locals, Mat4::ZERO, "singular mesh world");

    let worlds = world_transforms(&scene, &locals);
    let actual = skin_matrices_with_worlds(&skin, &worlds, Mat4::ZERO);
    for (index, matrix) in actual.iter().enumerate() {
        let joint_world = worlds[skin.joints[index]];
        assert_eq!(
            bits(*matrix),
            bits(expected_row(Mat4::IDENTITY, joint_world, &skin, index)),
            "singular-world joint {index} must use the identity inverse"
        );
    }
}

#[test]
fn empty_scene_bit_exact() {
    let scene = CanonicalScene::default();
    let skin = skin(vec![0, 99], 2);
    let locals = varied_locals(2);
    assert_equivalent(&scene, &skin, &locals, Mat4::IDENTITY, "empty scene");
    // Empty worlds on an empty scene: identity-world fallback rows.
    let actual = skin_matrices_with_worlds(&skin, &[], Mat4::IDENTITY);
    for (index, matrix) in actual.iter().enumerate() {
        assert_eq!(
            bits(*matrix),
            bits(expected_row(Mat4::IDENTITY, Mat4::IDENTITY, &skin, index)),
            "empty-scene joint {index} must be the identity-world row"
        );
    }
}
