//! Real-fixture skin test: Khronos `Fox.glb` (CC0/CC-BY, see
//! `fixtures/MANIFEST.md`) — 1 skin / 24 joints, `u16` `JOINTS_0` + `f32`
//! `WEIGHTS_0`, non-indexed primitive without `NORMAL`, 3 animation clips,
//! 1 embedded PNG texture.

use dabi_import::import_glb;

const FOX: &[u8] = include_bytes!("../../../fixtures/glb/Fox.glb");

#[test]
fn fox_imports_skin_joints_weights_and_animations() {
    let outcome = import_glb(FOX).expect("real skinned GLB must import");
    let scene = &outcome.scene;

    // Skin: 1 skin, 24 joints (nodes 2..=25), skeleton node 2, IBMs present.
    assert_eq!(scene.skin_count(), 1);
    let skin = &scene.skins[0];
    assert_eq!(skin.joints.len(), 24);
    assert_eq!(skin.joints[0], 2);
    assert_eq!(skin.joints[23], 25);
    assert_eq!(skin.skeleton, Some(2));
    assert_eq!(skin.inverse_bind_matrices.len(), 24);
    // First inverse bind matrix decodes to identity (column-major storage).
    assert_eq!(skin.inverse_bind_matrices[0][0], 1.0);
    assert_eq!(skin.inverse_bind_matrices[0][5], 1.0);
    assert_eq!(skin.inverse_bind_matrices[0][10], 1.0);
    assert_eq!(skin.inverse_bind_matrices[0][15], 1.0);

    // Mesh: 1728 vertices, skinned, zero normals (source has no NORMAL),
    // sequential indices (source is non-indexed), first material bound.
    assert_eq!(scene.mesh_count(), 1);
    let mesh = &scene.meshes[0];
    assert!(mesh.has_skinning());
    assert_eq!(mesh.vertex_count(), 1728);
    assert_eq!(mesh.joint_indices.len(), 1728);
    assert_eq!(mesh.joint_weights.len(), 1728);
    assert_eq!(mesh.indices.len(), 1728);
    assert_eq!(mesh.indices[0], 0);
    assert_eq!(mesh.indices[1727], 1727);
    assert_eq!(mesh.normals[0], [0.0, 0.0, 0.0]);
    assert_eq!(mesh.material, Some(0));
    for w in &mesh.joint_weights {
        let sum: f32 = w.iter().sum();
        assert!(
            (sum - 1.0).abs() < 1e-3,
            "weights must sum to ~1, got {sum}"
        );
    }
    for j in &mesh.joint_indices {
        for v in j {
            assert!(*v < 24, "joint index {v} must be < 24");
        }
    }

    // Texture: 1 embedded PNG (magic bytes), material binds it.
    assert_eq!(scene.texture_count(), 1);
    assert!(scene.materials[0].base_color_texture.is_some());

    // Animations: Survey / Walk / Run clips all present.
    assert_eq!(scene.animation_count(), 3);
    let names: Vec<&str> = scene.animations.iter().map(|c| c.name.as_str()).collect();
    assert!(names.contains(&"Survey"), "clips: {names:?}");
    assert!(names.contains(&"Walk"), "clips: {names:?}");
    assert!(names.contains(&"Run"), "clips: {names:?}");
}
