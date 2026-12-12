//! Analytic two-bone IK (`solve_two_bone_ik` / `two_bone_angles`):
//! reachable, reach-clamped (extended/folded), degenerate-pole and
//! degenerate-direction cases, invalid inputs, angle values, and
//! bit-determinism. Length/position guarantees are asserted to
//! float tolerance; determinism is asserted on raw `f32` bits.

#![forbid(unsafe_code)]

use dabi_anim::{solve_two_bone_ik, two_bone_angles};
use dabi_math::Vec3;

const EPS: f32 = 1e-5;

fn assert_close(actual: f32, expected: f32, eps: f32, what: &str) {
    assert!(
        (actual - expected).abs() <= eps,
        "{what}: actual {actual}, expected {expected}, eps {eps}"
    );
}

fn assert_vec_close(actual: Vec3, expected: Vec3, eps: f32, what: &str) {
    let diff = (actual - expected).length();
    assert!(
        diff <= eps,
        "{what}: actual {actual:?}, expected {expected:?}, |diff| {diff} > {eps}"
    );
}

/// The two segment lengths must hold to float tolerance.
fn assert_chain(root: Vec3, mid: Vec3, end: Vec3, len1: f32, len2: f32, eps: f32) {
    assert_close((mid - root).length(), len1, eps, "|mid - root|");
    assert_close((end - mid).length(), len2, eps, "|end - mid|");
}

#[test]
fn reachable_interior_case_bends_toward_pole_in_plane() {
    // 3-4-5 triangle: root at the origin, target 5 along +X, pole
    // on +Y. Law of cosines: along = (9 - 16 + 25) / (2 * 5) = 1.8,
    // height = sqrt(9 - 1.8^2) = 2.4, so mid = (1.8, 2.4, 0).
    let root = Vec3::ZERO;
    let target = Vec3::new(5.0, 0.0, 0.0);
    let pole = Vec3::new(0.0, 5.0, 0.0);
    let (mid, end) =
        solve_two_bone_ik(root, pole, target, 3.0, 4.0).expect("reachable case solves");
    assert_vec_close(mid, Vec3::new(1.8, 2.4, 0.0), EPS, "mid joint");
    assert_vec_close(end, target, EPS, "end equals target");
    assert_chain(root, mid, end, 3.0, 4.0, EPS);
    assert!(mid.y > 0.0, "mid bends toward the +Y pole: {mid:?}");
    assert_close(mid.z, 0.0, EPS, "mid stays in the XY plane");

    // Translation invariance: the same shape away from the origin.
    let root = Vec3::new(1.0, -2.0, 3.0);
    let (mid, end) = solve_two_bone_ik(
        root,
        root + Vec3::new(0.0, 5.0, 0.0),
        root + Vec3::new(5.0, 0.0, 0.0),
        3.0,
        4.0,
    )
    .expect("translated case solves");
    assert_vec_close(mid, root + Vec3::new(1.8, 2.4, 0.0), EPS, "translated mid");
    assert_chain(root, mid, end, 3.0, 4.0, EPS);
}

#[test]
fn beyond_reach_extends_straight_and_boundary_is_exact() {
    // Target past reach (10 > 2 + 3): end clamped to len1 + len2
    // along the direction, mid collinear on the segment.
    let root = Vec3::ZERO;
    let (mid, end) = solve_two_bone_ik(
        root,
        Vec3::new(0.0, 5.0, 0.0),
        Vec3::new(10.0, 0.0, 0.0),
        2.0,
        3.0,
    )
    .expect("extended case solves");
    assert_vec_close(mid, Vec3::new(2.0, 0.0, 0.0), 1e-6, "extended mid");
    assert_vec_close(end, Vec3::new(5.0, 0.0, 0.0), 1e-6, "extended end at reach");
    assert_chain(root, mid, end, 2.0, 3.0, EPS);
    assert_close(mid.y, 0.0, 1e-6, "extended mid collinear (y)");
    assert_close(mid.z, 0.0, 1e-6, "extended mid collinear (z)");

    // Exactly at reach: the same straight solution.
    let (mid, end) = solve_two_bone_ik(
        root,
        Vec3::new(0.0, 5.0, 0.0),
        Vec3::new(5.0, 0.0, 0.0),
        2.0,
        3.0,
    )
    .expect("at-reach case solves");
    assert_vec_close(mid, Vec3::new(2.0, 0.0, 0.0), 1e-6, "at-reach mid");
    assert_vec_close(end, Vec3::new(5.0, 0.0, 0.0), 1e-6, "at-reach end");
}

#[test]
fn closer_than_min_distance_folds_flat() {
    let root = Vec3::ZERO;
    let pole = Vec3::new(0.0, 5.0, 0.0);
    // len1 > len2, target at 0.5 < |2 - 1|: end clamped to the
    // minimum distance 1 along +X; mid folds past the end.
    let (mid, end) =
        solve_two_bone_ik(root, pole, Vec3::new(0.5, 0.0, 0.0), 2.0, 1.0).expect("fold solves");
    assert_vec_close(
        mid,
        Vec3::new(2.0, 0.0, 0.0),
        1e-6,
        "folded mid (len1 > len2)",
    );
    assert_vec_close(
        end,
        Vec3::new(1.0, 0.0, 0.0),
        1e-6,
        "folded end at min distance",
    );
    assert_close(
        (end - root).length(),
        1.0,
        1e-6,
        "folded end distance == |len1 - len2|",
    );
    assert_chain(root, mid, end, 2.0, 1.0, EPS);

    // len2 > len1: mid folds opposite the direction from the root.
    let (mid, end) =
        solve_two_bone_ik(root, pole, Vec3::new(0.5, 0.0, 0.0), 1.0, 2.0).expect("fold solves");
    assert_vec_close(
        mid,
        Vec3::new(-1.0, 0.0, 0.0),
        1e-6,
        "folded mid (len2 > len1)",
    );
    assert_vec_close(
        end,
        Vec3::new(1.0, 0.0, 0.0),
        1e-6,
        "folded end at min distance",
    );
    assert_chain(root, mid, end, 1.0, 2.0, EPS);

    // Exactly at the minimum distance: the same folded solution.
    let (mid, end) =
        solve_two_bone_ik(root, pole, Vec3::new(1.0, 0.0, 0.0), 2.0, 1.0).expect("boundary solves");
    assert_vec_close(mid, Vec3::new(2.0, 0.0, 0.0), 1e-6, "min-distance mid");
    assert_vec_close(end, Vec3::new(1.0, 0.0, 0.0), 1e-6, "min-distance end");
}

#[test]
fn root_equals_target_equal_lengths_points_mid_at_pole() {
    // Zero direction + equal lengths: end stays on the root, mid
    // sits len1 from the root toward the pole.
    let root = Vec3::ZERO;
    let (mid, end) = solve_two_bone_ik(root, Vec3::new(0.0, 5.0, 0.0), root, 2.0, 2.0)
        .expect("degenerate solves");
    assert_vec_close(mid, Vec3::new(0.0, 2.0, 0.0), 1e-6, "mid toward pole");
    assert_vec_close(end, root, 1e-6, "end on root");
    assert_chain(root, mid, end, 2.0, 2.0, EPS);
}

#[test]
fn root_equals_target_without_pole_direction_falls_back_to_x() {
    let root = Vec3::ZERO;
    // Pole also on the root: fallback direction +X.
    let (mid, end) = solve_two_bone_ik(root, root, root, 2.0, 2.0).expect("degenerate solves");
    assert_vec_close(mid, Vec3::new(2.0, 0.0, 0.0), 1e-6, "mid along +X fallback");
    assert_vec_close(end, root, 1e-6, "end on root");
    assert_chain(root, mid, end, 2.0, 2.0, EPS);

    // Unequal lengths fold along the pole direction (+Y here).
    let (mid, end) =
        solve_two_bone_ik(root, Vec3::new(0.0, 5.0, 0.0), root, 2.0, 1.0).expect("fold solves");
    assert_vec_close(
        mid,
        Vec3::new(0.0, 2.0, 0.0),
        1e-6,
        "folded mid along pole direction",
    );
    assert_vec_close(
        end,
        Vec3::new(0.0, 1.0, 0.0),
        1e-6,
        "folded end at min distance",
    );
    assert_chain(root, mid, end, 2.0, 1.0, EPS);
}

#[test]
fn pole_on_axis_uses_documented_fallback_perpendicular() {
    let root = Vec3::ZERO;
    // Direction +X, pole on the +X axis: least-aligned axis ties
    // +Y/+Z at alignment 0; the documented order picks +Y, so the
    // bend matches the explicit +Y pole (mid = (1.8, 2.4, 0)).
    let (mid, end) = solve_two_bone_ik(
        root,
        Vec3::new(10.0, 0.0, 0.0),
        Vec3::new(5.0, 0.0, 0.0),
        3.0,
        4.0,
    )
    .expect("on-axis pole solves");
    assert_vec_close(
        mid,
        Vec3::new(1.8, 2.4, 0.0),
        EPS,
        "fallback bend +Y for +X direction",
    );
    assert_chain(root, mid, end, 3.0, 4.0, EPS);

    // Direction +Y, pole on the +Y axis: least-aligned axis ties
    // +X/+Z at 0; +X wins, so mid = (2.4, 1.8, 0).
    let target = Vec3::new(0.0, 5.0, 0.0);
    let (mid, end) =
        solve_two_bone_ik(root, Vec3::new(0.0, 10.0, 0.0), target, 3.0, 4.0).expect("solves");
    assert_vec_close(
        mid,
        Vec3::new(2.4, 1.8, 0.0),
        EPS,
        "fallback bend +X for +Y direction",
    );
    assert_vec_close(end, target, EPS, "end equals target");
    assert_chain(root, mid, end, 3.0, 4.0, EPS);

    // Pole == root with a normal direction: same fallback.
    let (mid, end) = solve_two_bone_ik(root, root, Vec3::new(5.0, 0.0, 0.0), 3.0, 4.0)
        .expect("root pole solves");
    assert_vec_close(
        mid,
        Vec3::new(1.8, 2.4, 0.0),
        EPS,
        "fallback bend for pole == root",
    );
    assert_chain(root, mid, end, 3.0, 4.0, EPS);
}

#[test]
fn pole_behind_bends_mid_toward_pole_side() {
    let root = Vec3::ZERO;
    let target = Vec3::new(5.0, 0.0, 0.0);
    // Pole behind the root and below the axis: its perpendicular
    // component points -Y, so the mid must bend -Y.
    let pole = Vec3::new(-3.0, -5.0, 0.0);
    let (mid, end) = solve_two_bone_ik(root, pole, target, 3.0, 4.0).expect("solves");
    assert_vec_close(mid, Vec3::new(1.8, -2.4, 0.0), EPS, "mid on the pole side");
    assert_chain(root, mid, end, 3.0, 4.0, EPS);

    let direction = Vec3::X;
    let pole_offset = pole - root;
    let pole_perpendicular = pole_offset - direction * pole_offset.dot(direction);
    let pole_perpendicular_unit = pole_perpendicular / pole_perpendicular.length();
    let mid_offset = mid - root;
    let mid_perpendicular = mid_offset - direction * mid_offset.dot(direction);
    assert!(
        mid_perpendicular.dot(pole_perpendicular_unit) > 0.0,
        "mid perpendicular component agrees with pole side: mid {mid:?}"
    );
}

#[test]
fn invalid_inputs_return_none() {
    let root = Vec3::ZERO;
    let pole = Vec3::new(0.0, 5.0, 0.0);
    let target = Vec3::new(5.0, 0.0, 0.0);
    // Bad lengths: zero, negative, NaN, infinite (either segment).
    for (len1, len2) in [
        (0.0, 1.0),
        (1.0, 0.0),
        (-1.0, 1.0),
        (1.0, -0.5),
        (f32::NAN, 1.0),
        (1.0, f32::NAN),
        (f32::INFINITY, 1.0),
        (1.0, f32::INFINITY),
    ] {
        assert_eq!(
            solve_two_bone_ik(root, pole, target, len1, len2),
            None,
            "lengths ({len1}, {len2}) must be rejected"
        );
    }
    // Non-finite positions (each point, each component kind).
    assert_eq!(
        solve_two_bone_ik(Vec3::new(f32::NAN, 0.0, 0.0), pole, target, 1.0, 1.0),
        None,
        "NaN root"
    );
    assert_eq!(
        solve_two_bone_ik(root, pole, Vec3::new(0.0, f32::INFINITY, 0.0), 1.0, 1.0),
        None,
        "infinite target"
    );
    assert_eq!(
        solve_two_bone_ik(root, Vec3::new(0.0, 0.0, f32::NAN), target, 1.0, 1.0),
        None,
        "NaN pole"
    );
    assert_eq!(
        solve_two_bone_ik(
            root,
            Vec3::new(f32::NEG_INFINITY, 0.0, 0.0),
            target,
            1.0,
            1.0
        ),
        None,
        "infinite pole"
    );
}

#[test]
fn angles_known_triangle_clamping_and_consistency() {
    // 3-4-5: angle at root acos((9 + 25 - 16) / (2*3*5)) = acos(0.6);
    // interior angle at mid acos((9 + 16 - 25) / (2*3*4)) = acos(0).
    let (at_root, at_mid) = two_bone_angles(3.0, 4.0, 5.0).expect("3-4-5 angles");
    assert_close(at_root, 0.6_f32.acos(), 1e-6, "angle at root (3-4-5)");
    assert_close(
        at_mid,
        core::f32::consts::FRAC_PI_2,
        1e-6,
        "angle at mid (3-4-5)",
    );

    // Consistency with positions: the mid's height above the
    // root-to-target axis is len1 * sin(angle_at_root) = 3 * 0.8.
    let root = Vec3::ZERO;
    let (mid, _) = solve_two_bone_ik(
        root,
        Vec3::new(0.0, 5.0, 0.0),
        Vec3::new(5.0, 0.0, 0.0),
        3.0,
        4.0,
    )
    .expect("solves");
    let height = (mid - root - Vec3::X * (mid - root).dot(Vec3::X)).length();
    assert_close(
        height,
        3.0 * at_root.sin(),
        EPS,
        "height == len1 * sin(angle_at_root)",
    );

    // Clamped beyond reach (dist 100 -> 7): straight chain.
    let (at_root, at_mid) = two_bone_angles(3.0, 4.0, 100.0).expect("clamped angles");
    assert_close(at_root, 0.0, 1e-6, "extended angle at root");
    assert_close(at_mid, core::f32::consts::PI, 1e-6, "extended angle at mid");

    // Clamped to the fold band edge.
    let (at_root, at_mid) = two_bone_angles(2.0, 1.0, 0.5).expect("fold angles (len1 > len2)");
    assert_close(at_root, 0.0, 1e-6, "folded angle at root (len1 > len2)");
    assert_close(at_mid, 0.0, 1e-6, "folded angle at mid (len1 > len2)");
    let (at_root, at_mid) = two_bone_angles(1.0, 2.0, 0.5).expect("fold angles (len2 > len1)");
    assert_close(
        at_root,
        core::f32::consts::PI,
        1e-6,
        "folded angle at root (len2 > len1)",
    );
    assert_close(at_mid, 0.0, 1e-6, "folded angle at mid (len2 > len1)");

    // dist == 0 with unequal lengths clamps to the fold band edge.
    let (at_root, at_mid) = two_bone_angles(2.0, 1.0, 0.0).expect("zero dist folds");
    assert_close(at_root, 0.0, 1e-6, "zero-dist angle at root");
    assert_close(at_mid, 0.0, 1e-6, "zero-dist angle at mid");

    // Invalid: bad lengths, bad dist, and the undefined equal-length
    // zero-distance angle at the root.
    for (len1, len2, dist) in [
        (0.0, 1.0, 1.0),
        (1.0, 0.0, 1.0),
        (-1.0, 1.0, 1.0),
        (1.0, -1.0, 1.0),
        (f32::NAN, 1.0, 1.0),
        (1.0, f32::INFINITY, 1.0),
        (1.0, 1.0, f32::NAN),
        (1.0, 1.0, f32::INFINITY),
        (1.0, 1.0, -1.0),
        (2.0, 2.0, 0.0),
    ] {
        assert_eq!(
            two_bone_angles(len1, len2, dist),
            None,
            "angles ({len1}, {len2}, {dist}) must be rejected"
        );
    }
}

#[test]
fn identical_inputs_give_bit_identical_outputs() {
    let root = Vec3::new(0.3, -1.7, 2.9);
    let pole = Vec3::new(-2.0, 3.0, 1.0);
    let target = Vec3::new(4.1, 0.2, -0.6);
    let (mid_a, end_a) = solve_two_bone_ik(root, pole, target, 2.7, 3.9).expect("solves");
    let (mid_b, end_b) = solve_two_bone_ik(root, pole, target, 2.7, 3.9).expect("solves");
    let bits = |v: Vec3| [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()];
    assert_eq!(bits(mid_a), bits(mid_b), "mid must be bit-identical");
    assert_eq!(bits(end_a), bits(end_b), "end must be bit-identical");
    // The messy interior case still satisfies the chain exactly.
    assert_vec_close(end_a, target, 1e-4, "end equals target (messy case)");
    assert_chain(root, mid_a, end_a, 2.7, 3.9, 1e-4);

    let angles_a = two_bone_angles(2.7, 3.9, 5.504_545).expect("angles");
    let angles_b = two_bone_angles(2.7, 3.9, 5.504_545).expect("angles");
    assert_eq!(
        [angles_a.0.to_bits(), angles_a.1.to_bits()],
        [angles_b.0.to_bits(), angles_b.1.to_bits()],
        "angles must be bit-identical"
    );
}
