//! N-bone FABRIK (`solve_fabrik_positions` / `apply_fabrik_chain`):
//! reachable and unreachable chains, the collinear-seed rule, the
//! two-point aim case, invalid inputs, best-so-far non-convergence,
//! posed-chain agreement with the pure solver (including beyond
//! three bones), already-solved no-op, failure atomicity, and
//! bit-determinism. Position/length guarantees are asserted to
//! float tolerance; determinism and atomicity to raw `f32` bits.

#![forbid(unsafe_code)]

use dabi_anim::{
    FABRIK_TOLERANCE, apply_fabrik_chain, node_local_matrix, solve_fabrik_positions,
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

/// Straight `count`-node chain along +X: node 0 at the origin, every
/// other node at +X from its parent (identity rotations, unit
/// scales), so worlds are (0,0,0), (1,0,0), … and every segment
/// length is 1.
fn chain_scene(count: usize) -> CanonicalScene {
    let nodes = (0..count)
        .map(|index| {
            let translation = if index == 0 {
                [0.0, 0.0, 0.0]
            } else {
                [1.0, 0.0, 0.0]
            };
            let children = if index + 1 < count {
                vec![index + 1]
            } else {
                Vec::new()
            };
            node(&format!("joint{index}"), translation, children)
        })
        .collect();
    CanonicalScene {
        nodes,
        ..CanonicalScene::default()
    }
}

fn straight_rest(count: usize) -> Vec<Vec3> {
    let mut point = Vec3::ZERO;
    let mut rest = vec![point];
    for _ in 1..count {
        point += Vec3::X;
        rest.push(point);
    }
    rest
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

fn vec_bits(value: Vec3) -> [u32; 3] {
    [value.x.to_bits(), value.y.to_bits(), value.z.to_bits()]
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

fn assert_positions_match(actual: &[Vec3], expected: &[Vec3], eps: f32, what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: length mismatch");
    for (index, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_vec_near(*a, *e, eps, &format!("{what}: joint {index}"));
    }
}

/// Every segment of a straight-rest fixture must stay length 1.
fn assert_unit_segments(pos: &[Vec3], eps: f32) {
    for (index, pair) in pos.windows(2).enumerate() {
        assert_close(
            (pair[1] - pair[0]).length(),
            1.0,
            eps,
            &format!("segment {index} length"),
        );
    }
}

#[test]
fn reachable_chain_ends_on_target_with_lengths_preserved_and_root_pinned() {
    // Five points / four unit segments along +X; target (2,2,0) is
    // off the rest line at distance sqrt(8) < 4 from the root.
    let rest = straight_rest(5);
    let target = Vec3::new(2.0, 2.0, 0.0);
    let solved = solve_fabrik_positions(&rest, target, 100).expect("reachable chain solves");
    assert_eq!(solved.len(), rest.len());
    assert_vec_near(solved[4], target, FABRIK_TOLERANCE, "end on target");
    assert_unit_segments(&solved, 1e-4);
    assert_eq!(
        vec_bits(solved[0]),
        vec_bits(rest[0]),
        "root pinned bit-exactly"
    );
    // Bend emerges toward the target side (+Y): every intermediate
    // joint sits strictly above the rest line (measured: the first
    // joint only ~0.015, FABRIK bends mostly downstream).
    assert!(solved[1].y > 0.0, "joint 1 bends +Y: {solved:?}");
    assert!(solved[2].y > 0.0, "joint 2 bends +Y: {solved:?}");
    assert!(solved[3].y > 1.0, "joint 3 bends strongly +Y: {solved:?}");
    for joint in &solved {
        assert_close(joint.z, 0.0, 1e-5, "chain stays in the XY plane");
    }
}

#[test]
fn unreachable_target_stretches_straight_at_exact_segment_positions() {
    // Total length 3; target (6,6,0) is far beyond reach, so the
    // chain lays out straight along the (1,1,0)/sqrt(2) direction.
    let rest = straight_rest(4);
    let target = Vec3::new(6.0, 6.0, 0.0);
    let solved = solve_fabrik_positions(&rest, target, 100).expect("unreachable chain solves");
    let s = core::f32::consts::FRAC_1_SQRT_2;
    let expected = [
        Vec3::ZERO,
        Vec3::new(s, s, 0.0),
        Vec3::new(2.0 * s, 2.0 * s, 0.0),
        Vec3::new(3.0 * s, 3.0 * s, 0.0),
    ];
    assert_positions_match(&solved, &expected, 1e-5, "straight stretch");
    assert_unit_segments(&solved, 1e-5);
    assert_close(
        (solved[3] - solved[0]).length(),
        3.0,
        1e-5,
        "end at full reach (total length)",
    );
}

#[test]
fn collinear_rest_off_axis_target_bends_toward_target_without_seed() {
    // Rest points are collinear along +X, but the root-to-target
    // line is diagonal, so no seed applies: the first backward
    // pass itself displaces the end off the rest line and the
    // chain bends toward the target side.
    let rest = straight_rest(4);
    let target = Vec3::new(1.5, 1.5, 0.0);
    let solved = solve_fabrik_positions(&rest, target, 100).expect("collinear rest solves");
    assert_vec_near(solved[3], target, FABRIK_TOLERANCE, "end on target");
    assert_unit_segments(&solved, 1e-4);
    assert_eq!(vec_bits(solved[0]), vec_bits(rest[0]), "root pinned");
    // Measured FABRIK shape: the first joint stays near the rest
    // line (slightly below it), the bend lands downstream.
    assert!(solved[2].y > 0.4, "joint 2 bends toward +Y: {solved:?}");
    assert!(
        solved[2].y > solved[1].y,
        "bend grows downstream: {solved:?}"
    );
}

#[test]
fn collinear_rest_on_axis_target_bends_via_perpendicular_seed() {
    // Rest points and target are all on the +X axis, inside reach:
    // undisturbed FABRIK would orbit on the axis forever, so the
    // documented seed offsets intermediates along the fallback
    // perpendicular of +X, which is +Y (least-aligned-axis tie
    // broken +X, +Y, +Z). The solved chain bends +Y and still ends
    // on the target.
    let rest = straight_rest(4);
    let target = Vec3::new(1.5, 0.0, 0.0);
    let solved = solve_fabrik_positions(&rest, target, 100).expect("seeded chain solves");
    assert_vec_near(solved[3], target, FABRIK_TOLERANCE, "end on target");
    assert_unit_segments(&solved, 1e-4);
    assert_eq!(vec_bits(solved[0]), vec_bits(rest[0]), "root pinned");
    assert!(solved[1].y > 0.1, "joint 1 seeded toward +Y: {solved:?}");
    assert!(solved[2].y > 0.5, "joint 2 bends toward +Y: {solved:?}");
    for joint in &solved {
        assert_close(joint.z, 0.0, 1e-5, "seed bend stays in the XY plane");
    }
}

#[test]
fn target_on_root_with_collinear_rest_folds_via_seed() {
    // Target == root: the root-to-target direction is undefined, so
    // collinearity is judged against the rest axis and the same
    // perpendicular seed folds the chain back onto the root.
    let rest = straight_rest(4);
    let solved = solve_fabrik_positions(&rest, Vec3::ZERO, 100).expect("fold-to-root solves");
    assert_vec_near(solved[3], Vec3::ZERO, FABRIK_TOLERANCE, "end folds to root");
    assert_unit_segments(&solved, 1e-4);
    assert_eq!(vec_bits(solved[0]), vec_bits(rest[0]), "root pinned");
}

#[test]
fn two_point_chain_aims_its_single_segment() {
    // One segment of length 2. A target one segment length from
    // the root is landed on exactly; a closer target cannot be
    // landed on by rotation alone, so the segment aims at it and
    // the end stops at length 2 along that direction.
    let rest = [Vec3::ZERO, Vec3::new(2.0, 0.0, 0.0)];
    let on_reach = solve_fabrik_positions(&rest, Vec3::new(0.0, 2.0, 0.0), 10)
        .expect("at-reach two-point solves");
    assert_vec_near(
        on_reach[1],
        Vec3::new(0.0, 2.0, 0.0),
        1e-5,
        "end on target at reach",
    );
    let closer = solve_fabrik_positions(&rest, Vec3::new(0.0, 1.0, 0.0), 10)
        .expect("closer two-point solves");
    assert_vec_near(
        closer[1],
        Vec3::new(0.0, 2.0, 0.0),
        1e-5,
        "end aimed at segment length toward target",
    );
    assert_close(
        (closer[1] - closer[0]).length(),
        2.0,
        1e-5,
        "segment length kept",
    );
}

#[test]
fn already_at_target_returns_rest_positions_unchanged() {
    let rest = straight_rest(4);
    let solved = solve_fabrik_positions(&rest, Vec3::new(3.0, 0.0, 0.0), 100)
        .expect("already-there chain solves");
    assert_eq!(solved.len(), rest.len());
    for (actual, expected) in solved.iter().zip(&rest) {
        assert_eq!(
            vec_bits(*actual),
            vec_bits(*expected),
            "rest returned bit-exact"
        );
    }
}

#[test]
fn exhausted_budget_returns_best_so_far_not_none() {
    // One iteration cannot converge this chain, but the contract is
    // Some(best-so-far): segment lengths and the pinned root hold,
    // and the end error is no worse than the rest pose's.
    let rest = straight_rest(5);
    let target = Vec3::new(2.0, 2.0, 0.0);
    let initial_error = (rest[4] - target).length();
    let solved = solve_fabrik_positions(&rest, target, 1).expect("best-so-far is Some");
    assert_eq!(vec_bits(solved[0]), vec_bits(rest[0]), "root pinned");
    assert_unit_segments(&solved, 1e-4);
    let error = (solved[4] - target).length();
    assert!(
        error.is_finite() && error <= initial_error,
        "best-so-far error {error} must not exceed rest error {initial_error}"
    );
}

#[test]
fn invalid_solver_inputs_return_none() {
    let rest = straight_rest(4);
    let target = Vec3::new(1.5, 1.5, 0.0);
    assert_eq!(solve_fabrik_positions(&[], target, 10), None, "empty rest");
    assert_eq!(
        solve_fabrik_positions(&[Vec3::ZERO], target, 10),
        None,
        "single rest point"
    );
    assert_eq!(
        solve_fabrik_positions(&rest, target, 0),
        None,
        "zero budget"
    );
    // Zero-length segment (consecutive points coincide).
    let flat = [Vec3::ZERO, Vec3::X, Vec3::X, Vec3::new(2.0, 0.0, 0.0)];
    assert_eq!(
        solve_fabrik_positions(&flat, target, 10),
        None,
        "zero segment"
    );
    // Non-finite rest point / target.
    assert_eq!(
        solve_fabrik_positions(&[Vec3::ZERO, Vec3::new(f32::NAN, 0.0, 0.0)], target, 10),
        None,
        "NaN rest point"
    );
    assert_eq!(
        solve_fabrik_positions(&rest, Vec3::new(0.0, f32::INFINITY, 0.0), 10),
        None,
        "infinite target"
    );
    assert_eq!(
        solve_fabrik_positions(&rest, Vec3::new(f32::NAN, 0.0, 0.0), 10),
        None,
        "NaN target"
    );
}

#[test]
fn identical_solver_inputs_are_deterministic_bit_for_bit() {
    let rest = straight_rest(5);
    let target = Vec3::new(2.0, 2.0, 0.0);
    let solved_a = solve_fabrik_positions(&rest, target, 100).expect("solves");
    let solved_b = solve_fabrik_positions(&rest, target, 100).expect("solves");
    assert_eq!(solved_a.len(), solved_b.len());
    for (a, b) in solved_a.iter().zip(&solved_b) {
        assert_eq!(vec_bits(*a), vec_bits(*b), "solved joint must bit-match");
    }
}

#[test]
fn apply_reachable_four_node_chain_matches_solver() {
    let scene = chain_scene(4);
    let chain = [0, 1, 2, 3];
    let target = Vec3::new(1.0, 1.8, 0.0);
    let mut locals = static_locals(&scene);
    let end_local_before = locals[3];
    let rest = positions(&scene, &locals);
    let solver = solve_fabrik_positions(&rest, target, 100).expect("solver solves");
    assert_eq!(
        apply_fabrik_chain(&scene, &mut locals, &chain, target, 100),
        Some(()),
        "reachable target applies"
    );
    let pos = positions(&scene, &locals);
    assert_vec_near(pos[3], target, 1e-4, "end lands on target");
    assert_positions_match(&pos, &solver, 1e-4, "posed == solver");
    assert_unit_segments(&pos, 1e-4);
    assert_vec_near(pos[0], Vec3::ZERO, 1e-6, "root world position unmoved");
    assert!(pos[1].y > 0.0, "joint 1 bends toward target side: {pos:?}");
    assert!(pos[2].y > 0.5, "joint 2 bends toward target side: {pos:?}");
    assert_eq!(
        bits(locals[3]),
        bits(end_local_before),
        "end local untouched"
    );
    // Rotation-only: every bone local keeps its translation/scale.
    let expected_translations = [Vec3::ZERO, Vec3::X, Vec3::X, Vec3::X];
    for (index, local) in locals.iter().enumerate() {
        let (scale, _rotation, translation) = local.to_scale_rotation_translation();
        assert_vec_near(
            translation,
            expected_translations[index],
            1e-5,
            &format!("node {index} local translation unchanged"),
        );
        assert_vec_near(scale, Vec3::ONE, 1e-5, &format!("node {index} local scale"));
    }
}

#[test]
fn apply_unreachable_target_lands_at_straight_clamped_reach() {
    let scene = chain_scene(4);
    let chain = [0, 1, 2, 3];
    let target = Vec3::new(6.0, 6.0, 0.0);
    let mut locals = static_locals(&scene);
    let rest = positions(&scene, &locals);
    let solver = solve_fabrik_positions(&rest, target, 100).expect("solver solves");
    assert_eq!(
        apply_fabrik_chain(&scene, &mut locals, &chain, target, 100),
        Some(())
    );
    let pos = positions(&scene, &locals);
    let s = core::f32::consts::FRAC_1_SQRT_2;
    assert_vec_near(
        pos[3],
        Vec3::new(3.0 * s, 3.0 * s, 0.0),
        1e-4,
        "end at clamped straight reach",
    );
    assert_positions_match(&pos, &solver, 1e-4, "posed == solver (unreachable)");
    assert_unit_segments(&pos, 1e-4);
    assert_close(
        (pos[3] - pos[0]).length(),
        3.0,
        1e-4,
        "|end - root| == total length",
    );
}

#[test]
fn apply_long_chain_matches_solver_beyond_three_bones() {
    // Seven nodes / six segments: the carried-arc write-back must
    // stay exact well past the two-bone case.
    let scene = chain_scene(7);
    let chain = [0, 1, 2, 3, 4, 5, 6];
    let target = Vec3::new(2.0, 3.0, 0.0);
    let mut locals = static_locals(&scene);
    let rest = positions(&scene, &locals);
    let solver = solve_fabrik_positions(&rest, target, 100).expect("solver solves");
    assert_eq!(
        apply_fabrik_chain(&scene, &mut locals, &chain, target, 100),
        Some(())
    );
    let pos = positions(&scene, &locals);
    assert_vec_near(pos[6], target, 1e-4, "long-chain end lands on target");
    assert_positions_match(&pos, &solver, 1e-4, "posed == solver (long chain)");
    assert_unit_segments(&pos, 1e-4);
    assert!(pos[5].y > 2.0, "last intermediate bends +Y: {pos:?}");

    // Twelve nodes / eleven segments: posed-vs-solver agreement
    // must not degrade with chain length (measured ~2e-6).
    let scene12 = chain_scene(12);
    let chain12: Vec<usize> = (0..12).collect();
    let target12 = Vec3::new(4.0, 5.0, 0.0);
    let mut locals12 = static_locals(&scene12);
    let rest12 = positions(&scene12, &locals12);
    let solver12 = solve_fabrik_positions(&rest12, target12, 200).expect("solver solves");
    assert_eq!(
        apply_fabrik_chain(&scene12, &mut locals12, &chain12, target12, 200),
        Some(())
    );
    let pos12 = positions(&scene12, &locals12);
    assert_vec_near(pos12[11], target12, 1e-4, "12-node end lands on target");
    assert_positions_match(&pos12, &solver12, 1e-4, "posed == solver (12-node chain)");
    assert_unit_segments(&pos12, 1e-4);
}

#[test]
fn apply_collinear_on_axis_target_bends_via_seed_end_to_end() {
    let scene = chain_scene(4);
    let chain = [0, 1, 2, 3];
    let target = Vec3::new(1.5, 0.0, 0.0);
    let mut locals = static_locals(&scene);
    assert_eq!(
        apply_fabrik_chain(&scene, &mut locals, &chain, target, 100),
        Some(())
    );
    let pos = positions(&scene, &locals);
    assert_vec_near(pos[3], target, 1e-4, "end lands on on-axis target");
    assert_unit_segments(&pos, 1e-4);
    assert!(pos[1].y > 0.1, "joint 1 bends seeded +Y: {pos:?}");
    assert!(pos[2].y > 0.5, "joint 2 bends seeded +Y: {pos:?}");
}

#[test]
fn apply_already_at_target_is_bit_exact_noop() {
    let scene = chain_scene(4);
    let chain = [0, 1, 2, 3];
    let mut locals = static_locals(&scene);
    let before = locals.clone();
    assert_eq!(
        apply_fabrik_chain(&scene, &mut locals, &chain, Vec3::new(3.0, 0.0, 0.0), 100),
        Some(())
    );
    assert_bit_equal(&locals, &before, "already-solved pose");
}

#[test]
fn apply_two_node_chain_aims_segment() {
    let scene = chain_scene(4);
    let chain = [0, 1];
    // Target exactly one segment length (1) from the root: the end
    // joint lands on it.
    let mut locals = static_locals(&scene);
    let end_local_before = locals[1];
    assert_eq!(
        apply_fabrik_chain(&scene, &mut locals, &chain, Vec3::new(0.0, 1.0, 0.0), 100),
        Some(())
    );
    let pos = positions(&scene, &locals);
    assert_vec_near(
        pos[1],
        Vec3::new(0.0, 1.0, 0.0),
        1e-4,
        "end lands on at-reach target",
    );
    assert_eq!(
        bits(locals[1]),
        bits(end_local_before),
        "end local untouched"
    );
    // Closer target: rotation-only aiming stops the end at segment
    // length along the root-to-target direction.
    let mut locals = static_locals(&scene);
    assert_eq!(
        apply_fabrik_chain(&scene, &mut locals, &chain, Vec3::new(0.0, 0.5, 0.0), 100),
        Some(())
    );
    let pos = positions(&scene, &locals);
    assert_vec_near(
        pos[1],
        Vec3::new(0.0, 1.0, 0.0),
        1e-4,
        "end aimed at segment length toward closer target",
    );
    assert_close((pos[1] - pos[0]).length(), 1.0, 1e-4, "segment length kept");
}

#[test]
fn invalid_chains_and_locals_return_none_without_mutating_locals() {
    let scene = chain_scene(4);
    let target = Vec3::new(1.0, 1.8, 0.0);
    let cases: Vec<Vec<usize>> = vec![
        vec![],
        vec![0],
        vec![0, 0, 1],
        vec![0, 1, 1],
        vec![0, 1, 99],
        vec![99, 100],
        vec![0, 2, 3],
        vec![1, 0],
        vec![3, 2, 1, 0],
    ];
    for chain in &cases {
        let mut locals = static_locals(&scene);
        let before = locals.clone();
        assert_eq!(
            apply_fabrik_chain(&scene, &mut locals, chain, target, 100),
            None,
            "chain {chain:?} must be rejected"
        );
        assert_bit_equal(&locals, &before, "rejected chain leaves locals untouched");
    }

    // Locals not parallel to scene.nodes (short or long) rejected.
    // The chain below is otherwise valid.
    let short: Vec<Mat4> = static_locals(&scene)[..3].to_vec();
    let short_before = short.clone();
    let mut short = short;
    assert_eq!(
        apply_fabrik_chain(&scene, &mut short, &[0, 1, 2, 3], target, 100),
        None,
        "short locals must be rejected"
    );
    assert_bit_equal(&short, &short_before, "short-locals failure untouched");

    let mut long = static_locals(&scene);
    long.push(Mat4::IDENTITY);
    let long_before = long.clone();
    assert_eq!(
        apply_fabrik_chain(&scene, &mut long, &[0, 1, 2, 3], target, 100),
        None,
        "long locals must be rejected"
    );
    assert_bit_equal(&long, &long_before, "long-locals failure untouched");

    // Zero iteration budget rejected.
    let mut locals = static_locals(&scene);
    let before = locals.clone();
    assert_eq!(
        apply_fabrik_chain(&scene, &mut locals, &[0, 1, 2, 3], target, 0),
        None,
        "zero iteration budget must be rejected"
    );
    assert_bit_equal(&locals, &before, "zero-budget failure untouched");

    // Hierarchy that is not a chain: node 1 is a separate root.
    let disjoint = CanonicalScene {
        nodes: vec![
            node("root", [0.0, 0.0, 0.0], Vec::new()),
            node("mid", [1.0, 0.0, 0.0], vec![2]),
            node("sub", [1.0, 0.0, 0.0], vec![3]),
            node("end", [1.0, 0.0, 0.0], Vec::new()),
        ],
        ..CanonicalScene::default()
    };
    let mut locals = static_locals(&disjoint);
    let before = locals.clone();
    assert_eq!(
        apply_fabrik_chain(&disjoint, &mut locals, &[0, 1, 2, 3], target, 100),
        None,
        "disjoint chain must be rejected"
    );
    assert_bit_equal(&locals, &before, "disjoint-chain failure untouched");
}

#[test]
fn non_finite_target_and_degenerate_pose_return_none_without_mutating_locals() {
    let scene = chain_scene(4);
    let chain = [0, 1, 2, 3];
    for bad_target in [
        Vec3::new(f32::NAN, 0.0, 0.0),
        Vec3::new(0.0, f32::INFINITY, 0.0),
    ] {
        let mut locals = static_locals(&scene);
        let before = locals.clone();
        assert_eq!(
            apply_fabrik_chain(&scene, &mut locals, &chain, bad_target, 100),
            None,
            "non-finite target must be rejected"
        );
        assert_bit_equal(&locals, &before, "solver-None failure untouched");
    }

    // Degenerate current pose: joint 1 coincides with the root
    // (zero-length first segment) — the solver declines.
    let flat = CanonicalScene {
        nodes: vec![
            node("root", [0.0, 0.0, 0.0], vec![1]),
            node("joint1", [0.0, 0.0, 0.0], vec![2]),
            node("joint2", [1.0, 0.0, 0.0], vec![3]),
            node("end", [1.0, 0.0, 0.0], Vec::new()),
        ],
        ..CanonicalScene::default()
    };
    let mut locals = static_locals(&flat);
    let before = locals.clone();
    assert_eq!(
        apply_fabrik_chain(&flat, &mut locals, &chain, Vec3::new(1.0, 1.8, 0.0), 100),
        None,
        "zero-length segment must be rejected"
    );
    assert_bit_equal(&locals, &before, "degenerate-length failure untouched");
}

#[test]
fn identical_apply_inputs_are_deterministic_bit_for_bit() {
    let scene = chain_scene(4);
    let chain = [0, 1, 2, 3];
    let target = Vec3::new(1.0, 1.8, 0.0);
    let mut locals_a = static_locals(&scene);
    let mut locals_b = static_locals(&scene);
    assert_eq!(
        apply_fabrik_chain(&scene, &mut locals_a, &chain, target, 100),
        Some(())
    );
    assert_eq!(
        apply_fabrik_chain(&scene, &mut locals_b, &chain, target, 100),
        Some(())
    );
    assert_bit_equal(&locals_a, &locals_b, "identical inputs");
}
