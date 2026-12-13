//! Applying two-bone IK to poses ([`apply_two_bone_ik`]): a
//! reachable target lands the end joint on the solved position
//! with segment lengths preserved, an already-solved straight
//! chain is a bit-exact no-op, an unreachable target lands at the
//! clamped reach toward the target, a bent starting pose on an
//! offset root still solves, invalid chains/inputs return `None`
//! with locals bit-unchanged (atomicity), and identical inputs
//! give bit-identical outputs.

#![forbid(unsafe_code)]

use dabi_anim::{
    BoneChain, apply_two_bone_ik, node_local_matrix, solve_two_bone_ik, trs_matrix,
    world_transforms,
};
use dabi_asset_types::{CanonicalScene, NodeData};
use dabi_math::{Mat4, Vec3};

fn node(name: &str, translation: [f32; 3], children: Vec<usize>) -> NodeData {
    NodeData {
        name: name.to_owned(),
        translation,
        children,
        ..NodeData::default()
    }
}

/// Three-node chain: node 0 at the origin, node 1 at +X, node 2 at
/// +X from node 1 (all identity rotations, unit scales): worlds
/// (0,0,0), (1,0,0), (2,0,0), segment lengths 1 and 1.
fn chain_scene() -> CanonicalScene {
    CanonicalScene {
        nodes: vec![
            node("root", [0.0, 0.0, 0.0], vec![1]),
            node("mid", [1.0, 0.0, 0.0], vec![2]),
            node("end", [1.0, 0.0, 0.0], Vec::new()),
        ],
        ..CanonicalScene::default()
    }
}

fn static_locals(scene: &CanonicalScene) -> Vec<Mat4> {
    scene.nodes.iter().map(node_local_matrix).collect()
}

/// World positions (matrix origins) of every node under `locals`.
fn positions(scene: &CanonicalScene, locals: &[Mat4]) -> Vec<Vec3> {
    world_transforms(scene, locals)
        .iter()
        .map(|world| world.transform_point3(Vec3::ZERO))
        .collect()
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

fn assert_vec_near(actual: Vec3, expected: Vec3, eps: f32, what: &str) {
    let diff = (actual - expected).length();
    assert!(
        diff <= eps,
        "{what}: actual {actual:?}, expected {expected:?}, |diff| {diff} > {eps}"
    );
}

/// The two segment lengths of the solved chain must stay 1 and 1.
fn assert_chain_lengths(pos: &[Vec3], eps: f32) {
    assert_close((pos[1] - pos[0]).length(), 1.0, eps, "|mid - root|");
    assert_close((pos[2] - pos[1]).length(), 1.0, eps, "|end - mid|");
}

#[test]
fn straight_reach_places_end_on_target_and_preserves_lengths() {
    let scene = chain_scene();
    let chain = BoneChain {
        root: 0,
        mid: 1,
        end: 2,
    };
    let before_positions = positions(&scene, &static_locals(&scene));
    assert_vec_near(
        before_positions[2],
        Vec3::new(2.0, 0.0, 0.0),
        1e-6,
        "start end",
    );

    let target = Vec3::new(1.2, 0.8, 0.0);
    let pole = Vec3::new(0.0, 1.0, 0.0);
    let mut locals = static_locals(&scene);
    let end_local_before = locals[2];
    assert_eq!(
        apply_two_bone_ik(&scene, &mut locals, chain, target, pole),
        Some(()),
        "reachable target applies"
    );

    let pos = positions(&scene, &locals);
    assert_vec_near(pos[2], target, 1e-4, "end lands on target");
    assert_chain_lengths(&pos, 1e-4);
    assert_vec_near(pos[0], Vec3::ZERO, 1e-6, "root world position unmoved");

    // The posed mid must match the pure solver's mid for the same
    // inputs (root at the origin, unit segment lengths).
    let (solver_mid, solver_end) =
        solve_two_bone_ik(Vec3::ZERO, pole, target, 1.0, 1.0).expect("solver solves");
    assert_vec_near(pos[1], solver_mid, 1e-4, "posed mid == solver mid");
    assert_vec_near(pos[2], solver_end, 1e-4, "posed end == solver end");
    assert!(pos[1].y > 0.0, "mid bends toward the +Y pole: {pos:?}");

    // Only rotations changed: local translations/scales are the
    // inputs', and the end node's local is never rewritten.
    let (root_scale, _r, root_translation) = locals[0].to_scale_rotation_translation();
    let (mid_scale, _r, mid_translation) = locals[1].to_scale_rotation_translation();
    assert_vec_near(root_translation, Vec3::ZERO, 1e-5, "root local translation");
    assert_vec_near(mid_translation, Vec3::X, 1e-5, "mid local translation");
    assert_vec_near(root_scale, Vec3::ONE, 1e-5, "root local scale");
    assert_vec_near(mid_scale, Vec3::ONE, 1e-5, "mid local scale");
    assert_eq!(
        bits(locals[2]),
        bits(end_local_before),
        "end local untouched"
    );
}

#[test]
fn already_at_target_on_straight_chain_is_bit_exact_noop() {
    let scene = chain_scene();
    let chain = BoneChain {
        root: 0,
        mid: 1,
        end: 2,
    };
    let mut locals = static_locals(&scene);
    let before = locals.clone();
    // Target is the current end world position (2,0,0); the chain
    // is straight and fully extended, so the solver's solution is
    // the current pose and both arcs are the identity.
    assert_eq!(
        apply_two_bone_ik(
            &scene,
            &mut locals,
            chain,
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ),
        Some(())
    );
    assert_bit_equal(&locals, &before, "already-solved pose");
    let pos = positions(&scene, &locals);
    assert_vec_near(
        pos[2],
        Vec3::new(2.0, 0.0, 0.0),
        1e-6,
        "end still at target",
    );
}

#[test]
fn unreachable_target_lands_at_clamped_reach_toward_target() {
    let scene = chain_scene();
    let chain = BoneChain {
        root: 0,
        mid: 1,
        end: 2,
    };
    let pole = Vec3::new(0.0, 1.0, 0.0);

    // Diagonal unreachable target (4,4,0), distance ~5.66 > reach
    // 2: end clamps to distance 2 along the direction, i.e.
    // (sqrt(2), sqrt(2), 0), mid collinear at (sqrt(2)/2, ...).
    let target = Vec3::new(4.0, 4.0, 0.0);
    let mut locals = static_locals(&scene);
    assert_eq!(
        apply_two_bone_ik(&scene, &mut locals, chain, target, pole),
        Some(())
    );
    let pos = positions(&scene, &locals);
    let clamped = Vec3::new(core::f32::consts::SQRT_2, core::f32::consts::SQRT_2, 0.0);
    assert_vec_near(pos[2], clamped, 1e-4, "end at clamped reach toward target");
    assert_close(
        (pos[2] - pos[0]).length(),
        2.0,
        1e-4,
        "|end - root| == len1 + len2",
    );
    assert_vec_near(
        pos[1],
        clamped * 0.5,
        1e-4,
        "mid collinear at half the clamped reach",
    );
    let direction = (target - pos[0]).normalize();
    assert_close(
        (pos[2] - pos[0]).dot(direction),
        2.0,
        1e-4,
        "end lies along the root-to-target direction",
    );
    assert_chain_lengths(&pos, 1e-4);

    // Straight-ahead unreachable target (3,0,0) beyond the
    // already-extended start pose: end stays at (2,0,0).
    let mut locals = static_locals(&scene);
    assert_eq!(
        apply_two_bone_ik(&scene, &mut locals, chain, Vec3::new(3.0, 0.0, 0.0), pole,),
        Some(())
    );
    let pos = positions(&scene, &locals);
    assert_vec_near(
        pos[2],
        Vec3::new(2.0, 0.0, 0.0),
        1e-4,
        "straight unreachable end at reach",
    );
    assert_close(
        (pos[2] - pos[0]).length(),
        2.0,
        1e-4,
        "|end - root| == len1 + len2",
    );
}

#[test]
fn bent_starting_pose_on_offset_root_reaches_target() {
    // Root at (1,0,0); mid local +90deg about Z, so the end starts
    // at (2,1,0) with both segment lengths 1. Target (1,2,0) is
    // straight above the root at exactly full reach.
    let scene = CanonicalScene {
        nodes: vec![
            node("root", [1.0, 0.0, 0.0], vec![1]),
            node("mid", [1.0, 0.0, 0.0], vec![2]),
            node("end", [1.0, 0.0, 0.0], Vec::new()),
        ],
        ..CanonicalScene::default()
    };
    let s = core::f32::consts::FRAC_1_SQRT_2;
    let ident = [0.0, 0.0, 0.0, 1.0];
    let mut locals = vec![
        trs_matrix([1.0, 0.0, 0.0], ident, [1.0; 3]),
        trs_matrix([1.0, 0.0, 0.0], [0.0, 0.0, s, s], [1.0; 3]),
        trs_matrix([1.0, 0.0, 0.0], ident, [1.0; 3]),
    ];
    let start = positions(&scene, &locals);
    assert_vec_near(start[0], Vec3::new(1.0, 0.0, 0.0), 1e-6, "start root");
    assert_vec_near(start[2], Vec3::new(2.0, 1.0, 0.0), 1e-5, "start end (bent)");

    let target = Vec3::new(1.0, 2.0, 0.0);
    let pole = Vec3::new(0.0, 2.0, 0.0);
    let chain = BoneChain {
        root: 0,
        mid: 1,
        end: 2,
    };
    assert_eq!(
        apply_two_bone_ik(&scene, &mut locals, chain, target, pole),
        Some(())
    );
    let pos = positions(&scene, &locals);
    // The posed joints must match the pure solver for the
    // lengths measured from this start pose (len2 is a hair under
    // 1 in f32, which moves the solver's mid off (1,1,0) by
    // ~3e-4 through the law-of-cosines height — pin the solver
    // agreement, not the idealized point).
    let len1 = (start[1] - start[0]).length();
    let len2 = (start[2] - start[1]).length();
    let (solver_mid, solver_end) =
        solve_two_bone_ik(start[0], pole, target, len1, len2).expect("solver solves");
    assert_vec_near(pos[2], target, 1e-4, "end reaches target from bent start");
    assert_vec_near(pos[2], solver_end, 1e-4, "posed end == solver end");
    assert_vec_near(pos[0], Vec3::new(1.0, 0.0, 0.0), 1e-6, "root world unmoved");
    assert_vec_near(pos[1], solver_mid, 1e-4, "posed mid == solver mid");
    assert_chain_lengths(&pos, 1e-4);
}

#[test]
fn invalid_chains_return_none_without_mutating_locals() {
    let scene = chain_scene();
    let target = Vec3::new(1.2, 0.8, 0.0);
    let pole = Vec3::new(0.0, 1.0, 0.0);

    // Equal indices (every pairing) and distinct-but-out-of-range.
    for chain in [
        BoneChain {
            root: 0,
            mid: 0,
            end: 2,
        },
        BoneChain {
            root: 0,
            mid: 1,
            end: 1,
        },
        BoneChain {
            root: 0,
            mid: 0,
            end: 0,
        },
        BoneChain {
            root: 0,
            mid: 1,
            end: 99,
        },
        BoneChain {
            root: 99,
            mid: 1,
            end: 2,
        },
        BoneChain {
            root: 0,
            mid: 99,
            end: 2,
        },
    ] {
        let mut locals = static_locals(&scene);
        let before = locals.clone();
        assert_eq!(
            apply_two_bone_ik(&scene, &mut locals, chain, target, pole),
            None,
            "chain {chain:?} must be rejected"
        );
        assert_bit_equal(&locals, &before, "rejected chain leaves locals untouched");
    }

    // Short locals (not parallel to scene.nodes) are rejected.
    {
        let mut short = static_locals(&scene)[..2].to_vec();
        let before = short.clone();
        let chain = BoneChain {
            root: 0,
            mid: 1,
            end: 2,
        };
        assert_eq!(
            apply_two_bone_ik(&scene, &mut short, chain, target, pole),
            None,
            "short locals must be rejected"
        );
        assert_bit_equal(&short, &before, "short-locals failure untouched");
    }
}

#[test]
fn invalid_inputs_and_degenerate_poses_return_none_without_mutating_locals() {
    let scene = chain_scene();
    let target = Vec3::new(1.2, 0.8, 0.0);
    let pole = Vec3::new(0.0, 1.0, 0.0);

    // Non-finite target / pole: the solver declines; locals must
    // be bit-unchanged (solve happens before any write).
    for (bad_target, bad_pole) in [
        (Vec3::new(f32::NAN, 0.0, 0.0), pole),
        (target, Vec3::new(0.0, f32::NAN, 0.0)),
        (Vec3::new(f32::INFINITY, 0.0, 0.0), pole),
    ] {
        let mut locals = static_locals(&scene);
        let before = locals.clone();
        let chain = BoneChain {
            root: 0,
            mid: 1,
            end: 2,
        };
        assert_eq!(
            apply_two_bone_ik(&scene, &mut locals, chain, bad_target, bad_pole),
            None,
            "non-finite input must be rejected"
        );
        assert_bit_equal(&locals, &before, "solver-None failure untouched");
    }

    // Degenerate current pose: mid coincides with root (len1 = 0).
    {
        let flat = CanonicalScene {
            nodes: vec![
                node("root", [0.0, 0.0, 0.0], vec![1]),
                node("mid", [0.0, 0.0, 0.0], vec![2]),
                node("end", [1.0, 0.0, 0.0], Vec::new()),
            ],
            ..CanonicalScene::default()
        };
        let mut locals = static_locals(&flat);
        let before = locals.clone();
        assert_eq!(
            apply_two_bone_ik(
                &flat,
                &mut locals,
                BoneChain {
                    root: 0,
                    mid: 1,
                    end: 2,
                },
                target,
                pole,
            ),
            None,
            "zero-length segment must be rejected"
        );
        assert_bit_equal(&locals, &before, "degenerate-length failure untouched");
    }
}

#[test]
fn non_chain_hierarchies_return_none_without_mutating_locals() {
    let target = Vec3::new(1.2, 0.8, 0.0);
    let pole = Vec3::new(0.0, 1.0, 0.0);
    let chain = BoneChain {
        root: 0,
        mid: 1,
        end: 2,
    };

    // End's scene parent is root, skipping mid: rejected per the
    // parent → child → grandchild precondition.
    let skipping = CanonicalScene {
        nodes: vec![
            node("root", [0.0, 0.0, 0.0], vec![1, 2]),
            node("mid", [1.0, 0.0, 0.0], Vec::new()),
            node("end", [1.0, 0.0, 0.0], Vec::new()),
        ],
        ..CanonicalScene::default()
    };
    let mut locals = static_locals(&skipping);
    let before = locals.clone();
    assert_eq!(
        apply_two_bone_ik(&skipping, &mut locals, chain, target, pole),
        None,
        "end skipping mid must be rejected"
    );
    assert_bit_equal(&locals, &before, "skipping-chain failure untouched");

    // Mid is not a child of root at all (separate tree root).
    let disjoint = CanonicalScene {
        nodes: vec![
            node("root", [0.0, 0.0, 0.0], Vec::new()),
            node("mid", [1.0, 0.0, 0.0], vec![2]),
            node("end", [1.0, 0.0, 0.0], Vec::new()),
        ],
        ..CanonicalScene::default()
    };
    let mut locals = static_locals(&disjoint);
    let before = locals.clone();
    assert_eq!(
        apply_two_bone_ik(&disjoint, &mut locals, chain, target, pole),
        None,
        "mid not under root must be rejected"
    );
    assert_bit_equal(&locals, &before, "disjoint-chain failure untouched");
}

#[test]
fn identical_inputs_are_deterministic_bit_for_bit() {
    let scene = chain_scene();
    let chain = BoneChain {
        root: 0,
        mid: 1,
        end: 2,
    };
    let target = Vec3::new(1.2, 0.8, 0.0);
    let pole = Vec3::new(0.0, 1.0, 0.0);
    let mut locals_a = static_locals(&scene);
    let mut locals_b = static_locals(&scene);
    assert_eq!(
        apply_two_bone_ik(&scene, &mut locals_a, chain, target, pole),
        Some(())
    );
    assert_eq!(
        apply_two_bone_ik(&scene, &mut locals_b, chain, target, pole),
        Some(())
    );
    assert_bit_equal(&locals_a, &locals_b, "identical inputs");
}
