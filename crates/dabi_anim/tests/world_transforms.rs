//! Bit-exact equivalence of [`world_transforms`] (the batch resolver)
//! against the single-node [`world_from_locals`] walk it replaces in
//! hot loops. Every case compares the full `f32` bit pattern of each
//! node's world matrix, so a regrouped float product (different
//! association order) fails even when the matrices are numerically
//! near-equal.

#![forbid(unsafe_code)]

use dabi_anim::{trs_matrix, world_from_locals, world_transforms};
use dabi_asset_types::{CanonicalScene, NodeData};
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
/// and scale per index mod 4), so multiplication order is observable.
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

fn bits(matrix: Mat4) -> [u32; 16] {
    matrix.to_cols_array().map(f32::to_bits)
}

/// `world_transforms` must match `world_from_locals` bit-for-bit on
/// every node; returns the batch result for further spot checks.
fn assert_matches_per_node(scene: &CanonicalScene, locals: &[Mat4]) -> Vec<Mat4> {
    let worlds = world_transforms(scene, locals);
    assert_eq!(
        worlds.len(),
        scene.nodes.len(),
        "batch result must be parallel to scene.nodes"
    );
    for (index, world) in worlds.iter().enumerate() {
        let expected = world_from_locals(scene, locals, index);
        assert_eq!(
            bits(*world),
            bits(expected),
            "node {index} world must bit-match the per-node walk"
        );
    }
    worlds
}

#[test]
fn empty_scene_and_single_node_match() {
    assert_eq!(
        world_transforms(&CanonicalScene::default(), &[]),
        Vec::new()
    );
    // Extra locals past the node count are ignored.
    assert_eq!(
        world_transforms(&CanonicalScene::default(), &varied_locals(2)),
        Vec::new()
    );

    let single = scene(vec![node(Vec::new())]);
    let locals = varied_locals(1);
    let worlds = assert_matches_per_node(&single, &locals);
    assert_eq!(bits(worlds[0]), bits(Mat4::IDENTITY * locals[0]));
    // Out-of-range single-node query keeps the identity fallback.
    assert_eq!(world_from_locals(&single, &locals, 99), Mat4::IDENTITY);
    assert_eq!(world_from_locals(&single, &[], 0), Mat4::IDENTITY);
}

#[test]
fn flat_roots_match_per_node() {
    let flat = scene(vec![
        node(Vec::new()),
        node(Vec::new()),
        node(Vec::new()),
        node(Vec::new()),
    ]);
    assert_matches_per_node(&flat, &varied_locals(4));
}

#[test]
fn three_level_nesting_matches_per_node() {
    let nested = scene(vec![
        node(vec![1, 2]),
        node(vec![3]),
        node(vec![4, 5]),
        node(Vec::new()),
        node(Vec::new()),
        node(Vec::new()),
        node(vec![7]),
        node(Vec::new()),
    ]);
    assert_matches_per_node(&nested, &varied_locals(8));
}

#[test]
fn missing_parent_missing_local_and_oob_child_match() {
    // Node 2 is listed by no parent (a root in the middle of the
    // scene); node 0 also lists out-of-range child 999, which the
    // parent map ignores.
    let isolated = scene(vec![node(vec![1, 999]), node(Vec::new()), node(Vec::new())]);
    assert_matches_per_node(&isolated, &varied_locals(3));

    // Duplicate parentage: node 2 is listed under both 0 and 1; the
    // first parent in node order (0) wins, as today.
    let duplicate = scene(vec![node(vec![2]), node(vec![2]), node(Vec::new())]);
    assert_matches_per_node(&duplicate, &varied_locals(3));

    // Missing locals entries contribute identity and are skipped in
    // the fold exactly as the per-node walk skips them: a chain with
    // a truncated, empty, and over-long locals slice.
    let chain = scene(vec![node(vec![1]), node(vec![2]), node(Vec::new())]);
    assert_matches_per_node(&chain, &varied_locals(1));
    assert_matches_per_node(&chain, &[]);
    assert_matches_per_node(&chain, &varied_locals(5));
}

#[test]
fn cycles_match_per_node() {
    // Self-loop: the local applies exactly once.
    let self_loop = scene(vec![node(vec![0])]);
    let worlds = assert_matches_per_node(&self_loop, &varied_locals(1));
    assert_eq!(bits(worlds[0]), bits(Mat4::IDENTITY * varied_local(0)));

    // Two-node cycle with pure translations (the inline-test case):
    // each local included exactly once, both origins land at (1,2,0).
    let two_cycle = scene(vec![node(vec![1]), node(vec![0])]);
    let translations = vec![
        Mat4::from_translation(Vec3::new(1.0, 0.0, 0.0)),
        Mat4::from_translation(Vec3::new(0.0, 2.0, 0.0)),
    ];
    let worlds = assert_matches_per_node(&two_cycle, &translations);
    for world in &worlds {
        let cols = world.to_cols_array();
        assert_eq!([cols[12], cols[13], cols[14]], [1.0, 2.0, 0.0]);
    }

    // Three-node cycle with non-commuting locals: each member's
    // world is a different rotation of the same cycle product, and
    // all three must bit-match the per-node walk.
    // parent(0)=1, parent(1)=2, parent(2)=0.
    let three_cycle = scene(vec![node(vec![2]), node(vec![0]), node(vec![1])]);
    assert_matches_per_node(&three_cycle, &varied_locals(3));

    // A tree node feeding the cycle (node 3's parent is cycle node 0).
    let feeding = scene(vec![
        node(vec![2, 3]),
        node(vec![0]),
        node(vec![1]),
        node(Vec::new()),
    ]);
    assert_matches_per_node(&feeding, &varied_locals(4));

    // Same shape with the tree node first in the scene, so the walk
    // discovers the cycle from the tree side:
    // parent(0)=1, parent(1)=2, parent(2)=3, parent(3)=1.
    let tree_first = scene(vec![
        node(Vec::new()),
        node(vec![3, 0]),
        node(vec![1]),
        node(vec![2]),
    ]);
    assert_matches_per_node(&tree_first, &varied_locals(4));
}

#[test]
fn deep_chain_matches_per_node() {
    let depth = 64_usize;
    let chain = scene(
        (0..depth)
            .map(|index| {
                node(if index + 1 < depth {
                    vec![index + 1]
                } else {
                    Vec::new()
                })
            })
            .collect(),
    );
    assert_matches_per_node(&chain, &varied_locals(depth));
}
