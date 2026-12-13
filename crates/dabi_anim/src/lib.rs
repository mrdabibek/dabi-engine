//! Dabi Engine animation sampling (Tier 3): sampler evaluation, posed
//! local/world matrices, skin matrices. Extracted from the editor shell.
//! See `PROGRESS.md`.
//!
//! Pure animation math over the canonical asset types
//! (`dabi_asset_types`): `LINEAR`/`STEP`/`CUBICSPLINE` (glTF Hermite)
//! sampler evaluation for translation/scale/rotation/weights, the
//! defensive `T * R * S` composition from raw components or a
//! [`NodeData`], root-first hierarchy world matrices from per-node
//! locals (cycle- and out-of-range-safe), posed locals for a clip at
//! a time, and per-joint skin matrices. Malformed input never panics:
//! empty/count-mismatched samplers sample to `None`, zero-length or
//! non-finite quaternions fall back to the identity rotation, cyclic
//! or out-of-range hierarchy walks terminate with each distinct
//! ancestor applied once (out-of-range node: identity), and a
//! singular mesh-node world in [`skin_matrices`] /
//! [`skin_matrices_with_worlds`] falls back to the identity inverse.
//! Morph `Weights` channels are sampled by
//! [`sample_weights`] but not evaluated by [`posed_local_matrices`]
//! (morph evaluation deferred, as in the editor viewport that this
//! math was extracted from unchanged).
//!
//! Analytic two-bone IK ([`solve_two_bone_ik`], [`two_bone_angles`])
//! solves the two interior joint positions for a
//! root/target/pole triple by the law of cosines (reach-clamped;
//! see those functions for the degenerate-input rules), and
//! [`apply_two_bone_ik`] applies a solution to posed locals along
//! a parent-child chain (rotation-only; see its docs for limits).

#![forbid(unsafe_code)]

use dabi_asset_types::{
    AnimClip, AnimOutputs, AnimPath, AnimSampler, CanonicalScene, Interpolation, NodeData, SkinData,
};
use dabi_math::{Mat4, Quat, Transform3, Vec3};

/// The local `T * R * S` matrix of one node (scale first, then
/// rotation, then translation), via
/// [`Transform3::to_matrix`](dabi_math::Transform3::to_matrix).
///
/// The stored quaternion `(x, y, z, w)` is normalized defensively
/// (glTF importers emit unit quaternions, but a slightly drifted one
/// must not scale the view). A zero-length, near-zero
/// (`length² ≤ 1e-12`), or non-finite quaternion falls back to the
/// identity rotation instead of normalizing garbage — documented
/// and unit-tested.
#[must_use]
pub fn node_local_matrix(node: &NodeData) -> Mat4 {
    trs_matrix(node.translation, node.rotation_xyzw, node.scale)
}

/// Build the local `T * R * S` matrix from raw TRS components: the
/// stored quaternion `(x, y, z, w)` is normalized defensively (see
/// [`node_local_matrix`]); a zero-length/near-zero/non-finite
/// quaternion falls back to the identity rotation. Shared by the
/// static pose and the animated ([`posed_local_matrices`]) path so
/// both normalize identically.
#[must_use]
pub fn trs_matrix(translation: [f32; 3], rotation_xyzw: [f32; 4], scale: [f32; 3]) -> Mat4 {
    let raw = Quat::from_xyzw(
        rotation_xyzw[0],
        rotation_xyzw[1],
        rotation_xyzw[2],
        rotation_xyzw[3],
    );
    let length_squared = raw.length_squared();
    let rotation = if length_squared.is_finite() && length_squared > 1e-12 {
        raw.normalize()
    } else {
        Quat::IDENTITY
    };
    Transform3 {
        translation: Vec3::from(translation),
        rotation,
        scale: Vec3::from(scale),
    }
    .to_matrix()
}

/// Index of the first node (in scene node order) referencing
/// `mesh_index`, or `None` when no node does. This first-match rule
/// is the viewport's documented mesh-node selection: a mesh bound by
/// several nodes renders through the first one only.
#[must_use]
pub fn find_mesh_node(scene: &CanonicalScene, mesh_index: usize) -> Option<usize> {
    scene
        .nodes
        .iter()
        .position(|node| node.mesh == Some(mesh_index))
}

/// World matrix of `node_idx`: the root-first composition of the
/// local matrices along its ancestor chain,
/// `world = local(root) * … * local(node)` (column-vector
/// convention: the node's own local applies first to its points).
///
/// Parent map: built by scanning parents in node-index order; the
/// **first** parent wins for a child listed under several parents
/// (later parents are ignored). Out-of-range child indices are
/// ignored.
///
/// Cycles never loop or panic: the ancestor walk stops just before
/// revisiting a node already on the chain, so that last distinct
/// ancestor is treated as the root of the remainder (its local
/// matrix is topmost, included exactly once) and all ancestry beyond
/// the repeat is omitted. A self-loop therefore contributes its
/// local matrix exactly once.
///
/// An out-of-range `node_idx` yields [`Mat4::IDENTITY`] (documented
/// fallback: the viewport stays renderable with the mesh-local fit).
#[must_use]
pub fn node_world_matrix(scene: &CanonicalScene, node_idx: usize) -> Mat4 {
    if scene.nodes.get(node_idx).is_none() {
        return Mat4::IDENTITY;
    }
    let locals: Vec<Mat4> = scene.nodes.iter().map(node_local_matrix).collect();
    world_from_locals(scene, &locals, node_idx)
}

/// Parent map of `scene`: `parent_of[child]` is the **first** parent
/// in node-index order listing that child (later parents ignored);
/// out-of-range child indices are ignored. Roots map to `None`.
#[must_use]
pub fn parent_map(scene: &CanonicalScene) -> Vec<Option<usize>> {
    let mut parent_of: Vec<Option<usize>> = vec![None; scene.nodes.len()];
    for (parent_idx, node) in scene.nodes.iter().enumerate() {
        for &child in &node.children {
            if let Some(slot) = parent_of.get_mut(child)
                && slot.is_none()
            {
                *slot = Some(parent_idx);
            }
        }
    }
    parent_of
}

/// Resolution state for the shared iterative world-matrix walk
/// behind [`world_transforms`] and [`world_from_locals`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum ResolveState {
    Unvisited,
    InStack,
    Done,
}

/// Resolve the world matrices for the component reachable by walking
/// parents from `start`, marking every resolved node `Done` in
/// `worlds`. `stack` is scratch space (node-first order, cleared on
/// entry and exit). The walk is iterative (a heap stack, never
/// recursion), so arbitrarily deep chains cannot overflow the call
/// stack.
///
/// Semantics are exactly the former per-node ancestor walk: the
/// root-first fold starts from identity at the topmost ancestor and
/// multiplies each present local in chain order (a missing `locals`
/// entry contributes no multiplication). For a cycle, each cycle
/// member's world folds the whole cycle in its own chain order
/// (starting from its predecessor in the cycle): reusing a neighbour
/// member's already-folded world would regroup the floating-point
/// products and duplicate/drop a local, so cycle members are folded
/// individually. Tree nodes feeding a cycle (or a `Done` node, or a
/// root) then fold onto their parent's resolved world, which is the
/// same left-to-right product the per-node walk computed.
fn resolve_from(
    start: usize,
    parent_of: &[Option<usize>],
    locals: &[Mat4],
    states: &mut [ResolveState],
    worlds: &mut [Mat4],
    stack: &mut Vec<usize>,
) {
    stack.clear();
    let mut current = start;
    loop {
        states[current] = ResolveState::InStack;
        stack.push(current);
        let Some(parent) = parent_of[current] else {
            // Root reached: fold from identity at the topmost node.
            let mut parent_world = Mat4::IDENTITY;
            for &idx in stack.iter().rev() {
                let mut world = parent_world;
                if let Some(local) = locals.get(idx) {
                    world *= *local;
                }
                worlds[idx] = world;
                states[idx] = ResolveState::Done;
                parent_world = world;
            }
            break;
        };
        match states[parent] {
            ResolveState::Done => {
                let mut parent_world = worlds[parent];
                for &idx in stack.iter().rev() {
                    let mut world = parent_world;
                    if let Some(local) = locals.get(idx) {
                        world *= *local;
                    }
                    worlds[idx] = world;
                    states[idx] = ResolveState::Done;
                    parent_world = world;
                }
                break;
            }
            ResolveState::InStack => {
                // `parent` is on the current stack (only nodes of
                // this walk are ever `InStack`); `stack[pos..]` is
                // the cycle in parent-following order.
                let pos = stack.iter().position(|&idx| idx == parent).unwrap_or(0);
                let cycle_len = stack.len() - pos;
                for offset in 0..cycle_len {
                    let node = stack[pos + offset];
                    let mut world = Mat4::IDENTITY;
                    for step in 0..cycle_len {
                        let idx = stack[pos + (offset + cycle_len - 1 - step) % cycle_len];
                        if let Some(local) = locals.get(idx) {
                            world *= *local;
                        }
                    }
                    worlds[node] = world;
                    states[node] = ResolveState::Done;
                }
                let mut parent_world = worlds[stack[pos]];
                for &idx in stack[..pos].iter().rev() {
                    let mut world = parent_world;
                    if let Some(local) = locals.get(idx) {
                        world *= *local;
                    }
                    worlds[idx] = world;
                    states[idx] = ResolveState::Done;
                    parent_world = world;
                }
                break;
            }
            ResolveState::Unvisited => {
                current = parent;
            }
        }
    }
    stack.clear();
}

/// World matrix of every node from per-node local matrices
/// (`locals` parallel to `scene.nodes`; a missing entry contributes
/// identity), returned parallel to `scene.nodes` (empty for an empty
/// scene): each entry is the same root-first composition
/// [`world_from_locals`] computes for that node — first parent in
/// node order wins, out-of-range child indices are ignored, and a
/// cycle stops just before revisiting a node so each distinct
/// ancestor's local applies exactly once. The parent map is built
/// once and the resolution is iterative (no recursion, so deep
/// chains are depth-safe): acyclic hierarchies cost one local
/// application per node in total, which is the linear-time path for
/// hot loops (scene-to-draw conversion, skinning) instead of
/// calling [`world_from_locals`] per node.
#[must_use]
pub fn world_transforms(scene: &CanonicalScene, locals: &[Mat4]) -> Vec<Mat4> {
    let parent_of = parent_map(scene);
    let mut worlds = vec![Mat4::IDENTITY; parent_of.len()];
    if worlds.is_empty() {
        return worlds;
    }
    let mut states = vec![ResolveState::Unvisited; parent_of.len()];
    let mut stack: Vec<usize> = Vec::new();
    for start in 0..parent_of.len() {
        if states[start] == ResolveState::Unvisited {
            resolve_from(
                start,
                &parent_of,
                locals,
                &mut states,
                &mut worlds,
                &mut stack,
            );
        }
    }
    worlds
}

/// World matrix of `node` from per-node local matrices (`locals`
/// parallel to `scene.nodes`; a missing entry contributes identity):
/// the root-first composition along the ancestor chain, with the
/// same cycle rule as [`node_world_matrix`] (the walk stops just
/// before revisiting a node, so each distinct ancestor's local
/// applies exactly once) and the same out-of-range `node` identity
/// fallback. Shared by the static and posed paths.
///
/// This single-node API builds the parent map once per call and
/// resolves only `node`'s ancestor component (through the shared
/// [`world_transforms`] resolution). Hot loops over many nodes must
/// use [`world_transforms`] once and index the result instead of
/// calling this per node.
#[must_use]
pub fn world_from_locals(scene: &CanonicalScene, locals: &[Mat4], node: usize) -> Mat4 {
    if scene.nodes.get(node).is_none() {
        return Mat4::IDENTITY;
    }
    let parent_of = parent_map(scene);
    let mut worlds = vec![Mat4::IDENTITY; parent_of.len()];
    let mut states = vec![ResolveState::Unvisited; parent_of.len()];
    let mut stack: Vec<usize> = Vec::new();
    resolve_from(
        node,
        &parent_of,
        locals,
        &mut states,
        &mut worlds,
        &mut stack,
    );
    worlds[node]
}

/// Locate the keyframe segment containing `t`: returns
/// `(segment_start, fraction)` with `fraction` in `[0, 1]`, where
/// `t` is clamped to `[times.first(), times.last()]` first (so
/// out-of-range times sample the end values). A single-key sampler
/// yields `(0, 0.0)`. Empty `times`, a non-finite `t`, or a reversed
/// (`first > last`) range yield `None`. Linear scan (v1; key counts
/// are small — documented cost, revisit if clips grow huge).
/// `times` is assumed ascending (importer-validated).
fn find_segment(times: &[f32], t: f32) -> Option<(usize, f32)> {
    let first = *times.first()?;
    let last = *times.last()?;
    if !t.is_finite()
        || first
            .partial_cmp(&last)
            .is_none_or(|order| order == core::cmp::Ordering::Greater)
    {
        return None;
    }
    if times.len() == 1 {
        return Some((0, 0.0));
    }
    let clamped = t.clamp(first, last);
    for (index, pair) in times.windows(2).enumerate() {
        if clamped < pair[1] {
            let dt = pair[1] - pair[0];
            let fraction = if dt > 0.0 {
                ((clamped - pair[0]) / dt).clamp(0.0, 1.0)
            } else {
                0.0
            };
            return Some((index, fraction));
        }
    }
    // `clamped == last` (or a non-finite interior key): the endpoint
    // of the final segment.
    Some((times.len() - 2, 1.0))
}

/// Cubic Hermite component (glTF §3.11.2 / Appendix C): with
/// `dt = t1 - t0` and normalized `u`, the value is
/// `(2u³-3u²+1)·v0 + dt·(u³-2u²+u)·m0 + (-2u³+3u²)·v1 + dt·(u³-u²)·m1`,
/// where `m0` is key `k`'s out-tangent and `m1` key `k+1`'s
/// in-tangent (tangents are per-second slopes, scaled here by `dt`).
fn hermite_component(v0: f32, m0: f32, v1: f32, m1: f32, dt: f32, u: f32) -> f32 {
    let u2 = u * u;
    let u3 = u2 * u;
    let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
    let h10 = u3 - 2.0 * u2 + u;
    let h01 = -2.0 * u3 + 3.0 * u2;
    let h11 = u3 - u2;
    h00 * v0 + dt * h10 * m0 + h01 * v1 + dt * h11 * m1
}

/// Sample a flat component list: `flat` holds `comps` components per
/// key (`3 × comps` per key for `CubicSpline`, laid out as
/// in-tangent/value/out-tangent triples per glTF). Returns `None`
/// on a count mismatch, empty `times`, or a bad segment (see
/// [`find_segment`]).
fn sample_flat(
    times: &[f32],
    interpolation: Interpolation,
    flat: &[f32],
    comps: usize,
    t: f32,
) -> Option<Vec<f32>> {
    let (index, fraction) = find_segment(times, t)?;
    let keys = times.len();
    let expected = match interpolation {
        Interpolation::CubicSpline => keys.checked_mul(3)?.checked_mul(comps)?,
        Interpolation::Step | Interpolation::Linear => keys.checked_mul(comps)?,
    };
    if comps == 0 || flat.len() != expected {
        return None;
    }
    let key_at = |key: usize| -> &[f32] {
        // Indexing is in range by the validation above (flat length
        // was checked against comps × keys for this interpolation).
        &flat[key * comps..(key + 1) * comps]
    };
    match interpolation {
        Interpolation::Step => {
            // `fraction == 1.0` only at the clamped final time.
            let key = if fraction >= 1.0 {
                (index + 1).min(keys - 1)
            } else {
                index
            };
            Some(key_at(key).to_vec())
        }
        Interpolation::Linear => {
            if keys == 1 {
                return Some(key_at(0).to_vec());
            }
            let a = key_at(index);
            let b = key_at(index + 1);
            Some(
                a.iter()
                    .zip(b)
                    .map(|(&x, &y)| x + (y - x) * fraction)
                    .collect(),
            )
        }
        Interpolation::CubicSpline => {
            if keys == 1 {
                // Value entry of the single in/value/out triple.
                return Some(flat[comps..2 * comps].to_vec());
            }
            let dt = times[index + 1] - times[index];
            let triple = |key: usize| -> (&[f32], &[f32], &[f32]) {
                let base = key * 3 * comps;
                (
                    &flat[base..base + comps],
                    &flat[base + comps..base + 2 * comps],
                    &flat[base + 2 * comps..base + 3 * comps],
                )
            };
            let (_, v0, m0) = triple(index);
            let (m1, v1, _) = triple(index + 1);
            Some(
                (0..comps)
                    .map(|c| hermite_component(v0[c], m0[c], v1[c], m1[c], dt, fraction))
                    .collect(),
            )
        }
    }
}

/// Normalize an `(x, y, z, w)` quaternion defensively: `None` for a
/// zero-length, near-zero (`length² ≤ 1e-12`), or non-finite input
/// (same rule as [`node_local_matrix`]).
fn normalized_quat(xyzw: [f32; 4]) -> Option<Quat> {
    let quat = Quat::from_xyzw(xyzw[0], xyzw[1], xyzw[2], xyzw[3]);
    let length_squared = quat.length_squared();
    if length_squared.is_finite() && length_squared > 1e-12 {
        Some(quat.normalize())
    } else {
        None
    }
}

/// Flatten `[[f32; 3]]` keyframes into the component layout
/// [`sample_flat`] consumes.
fn flatten3(values: &[[f32; 3]]) -> Vec<f32> {
    values.iter().flatten().copied().collect()
}

/// Sample a translation sampler at `time` (seconds, clamped to the
/// key range). `None` when `times` is empty, the outputs variant is
/// not [`AnimOutputs::Translation`], or the output count does not
/// match `times` (`times.len()` entries, `3 ×` for `CubicSpline`) —
/// the importer validates, but the editor stays robust on its own.
/// `LINEAR` lerps per component, `STEP` holds the segment's first
/// key, `CUBICSPLINE` applies the glTF Hermite formula.
#[must_use]
pub fn sample_translation(sampler: &AnimSampler, time: f32) -> Option<[f32; 3]> {
    let AnimOutputs::Translation(outputs) = &sampler.outputs else {
        return None;
    };
    let flat = flatten3(outputs);
    let translated = sample_flat(&sampler.times, sampler.interpolation, &flat, 3, time)?;
    Some([translated[0], translated[1], translated[2]])
}

/// Sample a scale sampler at `time`; same rules as
/// [`sample_translation`] (variant [`AnimOutputs::Scale`]).
#[must_use]
pub fn sample_scale(sampler: &AnimSampler, time: f32) -> Option<[f32; 3]> {
    let AnimOutputs::Scale(outputs) = &sampler.outputs else {
        return None;
    };
    let flat = flatten3(outputs);
    let scaled = sample_flat(&sampler.times, sampler.interpolation, &flat, 3, time)?;
    Some([scaled[0], scaled[1], scaled[2]])
}

/// Sample a rotation sampler at `time`, returning `(x, y, z, w)`.
/// `LINEAR` slerps between the normalized endpoint quaternions
/// (`Quat::slerp`, shortest arc; a non-normalizable endpoint yields
/// `None`), `STEP` holds the segment's key verbatim (pose
/// application normalizes it via [`trs_matrix`]), and
/// `CUBICSPLINE` Hermite-interpolates per component then
/// normalizes (`None` on a zero-length/non-finite result). Same
/// empty/count/variant `None` rules as [`sample_translation`]
/// (variant [`AnimOutputs::Rotation`]).
#[must_use]
pub fn sample_rotation(sampler: &AnimSampler, time: f32) -> Option<[f32; 4]> {
    let AnimOutputs::Rotation(outputs) = &sampler.outputs else {
        return None;
    };
    match sampler.interpolation {
        Interpolation::Linear => {
            let (index, fraction) = find_segment(&sampler.times, time)?;
            if outputs.len() != sampler.times.len() {
                return None;
            }
            let a = normalized_quat(outputs[index])?;
            if sampler.times.len() == 1 {
                return Some([a.x, a.y, a.z, a.w]);
            }
            let b = normalized_quat(outputs[index + 1])?;
            let slerped = a.slerp(b, fraction);
            Some([slerped.x, slerped.y, slerped.z, slerped.w])
        }
        Interpolation::Step => {
            let (index, fraction) = find_segment(&sampler.times, time)?;
            if outputs.len() != sampler.times.len() {
                return None;
            }
            let key = if fraction >= 1.0 {
                (index + 1).min(outputs.len() - 1)
            } else {
                index
            };
            Some(outputs[key])
        }
        Interpolation::CubicSpline => {
            let flat: Vec<f32> = outputs.iter().flatten().copied().collect();
            let hermite = sample_flat(&sampler.times, Interpolation::CubicSpline, &flat, 4, time)?;
            let quat = normalized_quat([hermite[0], hermite[1], hermite[2], hermite[3]])?;
            Some([quat.x, quat.y, quat.z, quat.w])
        }
    }
}

/// Sample a morph-weights sampler at `time`. The component count
/// per key is derived from the flat outputs (`len / times.len()`,
/// or `len / (3 × times.len())` for `CubicSpline`); a non-multiple
/// or empty output yields `None`, as do the usual empty-times and
/// wrong-variant ([`AnimOutputs::Weights`]) cases. Interpolation
/// matches [`sample_translation`]. Note: pose application does not
/// evaluate weights channels yet (morphs deferred) — this sampler
/// is provided for completeness/testing.
#[must_use]
pub fn sample_weights(sampler: &AnimSampler, time: f32) -> Option<Vec<f32>> {
    let AnimOutputs::Weights(outputs) = &sampler.outputs else {
        return None;
    };
    let keys = sampler.times.len();
    if keys == 0 || outputs.is_empty() {
        return None;
    }
    let divisor = match sampler.interpolation {
        Interpolation::CubicSpline => keys.checked_mul(3)?,
        Interpolation::Step | Interpolation::Linear => keys,
    };
    if outputs.len() % divisor != 0 {
        return None;
    }
    let comps = outputs.len() / divisor;
    sample_flat(&sampler.times, sampler.interpolation, outputs, comps, time)
}

/// Clip duration in seconds: the maximum last-key time across its
/// samplers (`0.0` for a clip with no sampler times).
#[must_use]
pub fn clip_duration(clip: &AnimClip) -> f32 {
    let mut duration = 0.0_f32;
    for sampler in &clip.samplers {
        if let Some(&last) = sampler.times.last() {
            duration = duration.max(last);
        }
    }
    duration
}

/// Per-node local matrices of `scene` with `clip` sampled at
/// `time` applied: each node's base TRS (from its [`NodeData`]) has
/// every channel component overwritten by that channel's sampled
/// value, in channel order (a later channel for the same
/// `(node, path)` overwrites an earlier one; glTF forbids
/// duplicates and the importer dedups first-wins, so this only
/// matters for hand-built clips). Channels targeting an
/// out-of-range node or sampler are skipped, as are `Weights`
/// channels (morph evaluation deferred) and channels whose sampler
/// samples to `None` (wrong outputs variant/count — the base
/// component is kept). This function itself does not evaluate
/// skinning: joint nodes pose as plain hierarchy nodes, and
/// [`skin_matrices`] turns the resulting locals into the GPU joint
/// matrices a skinned mesh (e.g. Fox) is drawn with.
#[must_use]
pub fn posed_local_matrices(scene: &CanonicalScene, clip: &AnimClip, time: f32) -> Vec<Mat4> {
    let mut translations: Vec<[f32; 3]> = scene.nodes.iter().map(|node| node.translation).collect();
    let mut rotations: Vec<[f32; 4]> = scene.nodes.iter().map(|node| node.rotation_xyzw).collect();
    let mut scales: Vec<[f32; 3]> = scene.nodes.iter().map(|node| node.scale).collect();
    for channel in &clip.channels {
        let Some(sampler) = clip.samplers.get(channel.sampler) else {
            continue;
        };
        match channel.path {
            AnimPath::Translation => {
                if let (Some(slot), Some(value)) = (
                    translations.get_mut(channel.target_node),
                    sample_translation(sampler, time),
                ) {
                    *slot = value;
                }
            }
            AnimPath::Rotation => {
                if let (Some(slot), Some(value)) = (
                    rotations.get_mut(channel.target_node),
                    sample_rotation(sampler, time),
                ) {
                    *slot = value;
                }
            }
            AnimPath::Scale => {
                if let (Some(slot), Some(value)) = (
                    scales.get_mut(channel.target_node),
                    sample_scale(sampler, time),
                ) {
                    *slot = value;
                }
            }
            AnimPath::Weights => {
                // Morph weights are not evaluated in this slice.
            }
        }
    }
    translations
        .iter()
        .zip(&rotations)
        .zip(&scales)
        .map(|((translation, rotation), scale)| trs_matrix(*translation, *rotation, *scale))
        .collect()
}

/// Per-joint skin matrices for `skin` under the pose `pose_locals`
/// (per-node local matrices parallel to `scene.nodes`, as produced
/// by [`posed_local_matrices`] or the static [`node_local_matrix`]
/// chain), in the standard glTF mesh-node space:
///
/// `skin_matrix[j] = mesh_node_world⁻¹ · joint_world[j] · IBM[j]`
///
/// where `IBM[j]` is `skin.inverse_bind_matrices[j]` interpreted
/// column-major via [`Mat4::from_cols_array`] (the importer stores
/// glTF MAT4 accessors verbatim column-major), `joint_world` is
/// [`world_transforms`] over `pose_locals` (resolved once for all
/// joints, composing the root-first ancestor chain). At the bind pose
/// (`pose_locals` = static locals and `mesh_node_world` = the mesh
/// node's bind world) every factor cancels to the identity for a
/// well-formed skin, so skinned-at-rest reproduces the unskinned
/// bind-pose vertices (verified on Fox in the tests below).
///
/// This is the single-shot entry point: it resolves all worlds via
/// one [`world_transforms`] call and then delegates to
/// [`skin_matrices_with_worlds`]. Hot loops skinning many mesh
/// entries of one conversion must instead resolve the worlds once
/// per conversion and call [`skin_matrices_with_worlds`] per entry,
/// so the conversion costs one world resolution instead of one per
/// skinned entry.
///
/// Defensive rules (malformed input never panics): a missing/short
/// `inverse_bind_matrices` entry contributes the identity IBM; an
/// out-of-range joint node contributes the identity world matrix
/// (the [`world_from_locals`] fallback); a singular
/// `mesh_node_world` (no inverse) falls back to the identity inverse
/// — callers pass `Mat4::IDENTITY` as `mesh_node_world` when no mesh
/// node is found, which likewise yields the identity inverse.
#[must_use]
pub fn skin_matrices(
    scene: &CanonicalScene,
    skin: &SkinData,
    pose_locals: &[Mat4],
    mesh_node_world: Mat4,
) -> Vec<Mat4> {
    let worlds = world_transforms(scene, pose_locals);
    skin_matrices_with_worlds(skin, &worlds, mesh_node_world)
}

/// Per-joint skin matrices for `skin` from pre-resolved per-node
/// world matrices — the hot-path core of [`skin_matrices`]:
///
/// `skin_matrix[j] = mesh_node_world⁻¹ · joint_world[j] · IBM[j]`
///
/// `worlds` is parallel to the scene's nodes (`worlds[i]` is node
/// `i`'s world, exactly as [`world_transforms`] returns it for the
/// pose being skinned), so a conversion loop resolves the worlds
/// once and reuses them for every skinned entry instead of paying
/// one [`world_transforms`] per entry. Passing
/// `world_transforms(scene, pose_locals)` here reproduces
/// [`skin_matrices`]`(scene, skin, pose_locals, mesh_node_world)`
/// bit-for-bit (unit-tested). The `scene` argument of
/// [`skin_matrices`] is not needed here: with the worlds supplied,
/// nothing else in the computation reads the scene.
///
/// Defensive rules (malformed input never panics), identical to
/// [`skin_matrices`]: a missing/short `inverse_bind_matrices`
/// entry contributes the identity IBM; a joint node whose index is
/// out of range for `worlds` (including a short or empty `worlds`
/// slice) contributes the identity world matrix; a singular
/// `mesh_node_world` (no inverse) falls back to the identity
/// inverse.
#[must_use]
pub fn skin_matrices_with_worlds(
    skin: &SkinData,
    worlds: &[Mat4],
    mesh_node_world: Mat4,
) -> Vec<Mat4> {
    let mesh_inverse = mesh_node_world.try_inverse().unwrap_or(Mat4::IDENTITY);
    skin.joints
        .iter()
        .enumerate()
        .map(|(joint_index, &joint_node)| {
            let inverse_bind = skin
                .inverse_bind_matrices
                .get(joint_index)
                .map_or(Mat4::IDENTITY, Mat4::from_cols_array);
            let joint_world = worlds.get(joint_node).copied().unwrap_or(Mat4::IDENTITY);
            mesh_inverse * joint_world * inverse_bind
        })
        .collect()
}

/// One entry of a [`BlendTree1D`]: the clip at index `clip` (into the
/// caller-supplied clip list passed to [`blended_local_matrices`])
/// reaches full weight at `parameter == threshold`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlendEntry {
    /// Blend-parameter value at which this entry's clip is pure.
    pub threshold: f32,
    /// Index into the caller's clip list.
    pub clip: usize,
}

/// A 1D blend tree (v1): a threshold-sorted list of clips blended by
/// one scalar parameter. Construct via [`BlendTree1D::new`], which
/// sorts entries by threshold and validates them; sampled via
/// [`blended_local_matrices`].
#[derive(Debug, Clone, PartialEq)]
pub struct BlendTree1D {
    entries: Vec<BlendEntry>,
}

impl BlendTree1D {
    /// Build a blend tree from `entries`, sorted ascending by
    /// threshold. Returns `None` when `entries` is empty, any
    /// threshold is non-finite, or any two thresholds are equal
    /// (thresholds must be strictly increasing after sorting) —
    /// mirroring this crate's sampler validation, which reports bad
    /// input as `None` rather than erroring or panicking. Clip
    /// indices are not resolved here (the clip list belongs to the
    /// caller); an out-of-range index is caught at sample time.
    #[must_use]
    pub fn new(mut entries: Vec<BlendEntry>) -> Option<Self> {
        if entries.is_empty() || entries.iter().any(|entry| !entry.threshold.is_finite()) {
            return None;
        }
        entries.sort_by(|a, b| a.threshold.total_cmp(&b.threshold));
        if entries
            .windows(2)
            .any(|pair| pair[0].threshold >= pair[1].threshold)
        {
            return None;
        }
        Some(Self { entries })
    }

    /// The tree's entries in ascending threshold order.
    #[must_use]
    pub fn entries(&self) -> &[BlendEntry] {
        &self.entries
    }

    /// Number of entries in the tree.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True when the tree has no entries. (A tree built by
    /// [`BlendTree1D::new`] always has at least one; this exists for
    /// `len` API completeness.)
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Blend two per-node local matrices at weight `weight` on `b`
/// (`0.0` = pure `a`, `1.0` = pure `b`): each matrix is decomposed
/// with [`Mat4::to_scale_rotation_translation`], translation and
/// scale lerp linearly, rotation slerps via [`Quat::slerp`]
/// (shortest arc), and the result is recomposed as `T * R * S`.
///
/// Sound for the poses this crate produces: every local from
/// [`posed_local_matrices`] / [`node_local_matrix`] is
/// TRS-generated (`trs_matrix`), so the decomposition is exact up
/// to floating-point round-trip. A sheared matrix (not producible
/// by those paths) would lose its shear, per the `dabi_math`
/// decomposition caveat; a determinant-sign flip between the two
/// poses puts the sign on `scale.x`, so that component lerps
/// through zero.
fn blend_local_pair(a: Mat4, b: Mat4, weight: f32) -> Mat4 {
    let (scale_a, rotation_a, translation_a) = a.to_scale_rotation_translation();
    let (scale_b, rotation_b, translation_b) = b.to_scale_rotation_translation();
    Transform3 {
        translation: translation_a.lerp(translation_b, weight),
        rotation: rotation_a.slerp(rotation_b, weight),
        scale: scale_a.lerp(scale_b, weight),
    }
    .to_matrix()
}

/// Per-node local matrices of `scene` sampled through the 1D blend
/// tree `tree` at blend `parameter` and playback `time`: the
/// blended counterpart of [`posed_local_matrices`], returning a
/// `Vec<Mat4>` parallel to `scene.nodes`.
///
/// Same-time sampling (v1): both neighbouring clips are sampled at
/// the *same* caller-supplied `time` via [`posed_local_matrices`]
/// (each clip clamps to its own key range exactly as a single-clip
/// sample does); per-clip time offset/speed synchronization is a
/// follow-up, not part of this slice. Entries resolve against one
/// clip list whose clips target `scene`'s nodes, so both poses are
/// parallel to `scene.nodes`; a node a clip does not animate keeps
/// its base pose in that clip's sample (existing
/// [`posed_local_matrices`] semantics), and blending two such poses
/// remains well-defined. `Weights` channels stay unevaluated, as in
/// [`posed_local_matrices`].
///
/// | `parameter` region | Result |
/// | --- | --- |
/// | `<=` first threshold | pure first clip (bit-identical to its single-clip sample) |
/// | between thresholds `t0 < p < t1` | `(1-w) · pose(t0)` + `w · pose(t1)`, `w = (p-t0)/(t1-t0)`, translation/scale lerp, rotation slerp |
/// | exactly on a threshold | pure clip at that threshold (bit-identical) |
/// | `>=` last threshold | pure last clip (bit-identical) |
/// | single-entry tree | always that clip, pure |
/// | both neighbours name the same clip index | that clip, pure, at any weight (bit-identical) |
///
/// Returns `None` (mirroring the samplers' non-finite/empty rules)
/// when `parameter` is non-finite (NaN or infinite — even for a
/// single-entry tree), when the tree's entries are empty (not
/// constructible via [`BlendTree1D::new`], handled defensively),
/// or when a clip index that must be sampled is out of range for
/// `clips`. A non-finite `time` is not special-cased: it flows into
/// [`posed_local_matrices`], where every channel samples to `None`
/// and the base poses blend.
#[must_use]
pub fn blended_local_matrices(
    scene: &CanonicalScene,
    clips: &[AnimClip],
    tree: &BlendTree1D,
    parameter: f32,
    time: f32,
) -> Option<Vec<Mat4>> {
    if !parameter.is_finite() {
        return None;
    }
    let entries = tree.entries();
    let first = entries.first()?;
    let last = entries.last()?;
    // Pure ends (and the single-entry tree): return the clip's own
    // sample untouched, so the result is bit-identical to sampling
    // that clip alone.
    if parameter <= first.threshold {
        return Some(posed_local_matrices(scene, clips.get(first.clip)?, time));
    }
    if parameter >= last.threshold {
        return Some(posed_local_matrices(scene, clips.get(last.clip)?, time));
    }
    let segment = entries
        .windows(2)
        .position(|pair| parameter >= pair[0].threshold && parameter <= pair[1].threshold)?;
    let (a, b) = (&entries[segment], &entries[segment + 1]);
    let clip_a = clips.get(a.clip)?;
    let clip_b = clips.get(b.clip)?;
    if a.clip == b.clip {
        return Some(posed_local_matrices(scene, clip_a, time));
    }
    let weight = ((parameter - a.threshold) / (b.threshold - a.threshold)).clamp(0.0, 1.0);
    let locals_a = posed_local_matrices(scene, clip_a, time);
    if weight <= 0.0 {
        return Some(locals_a);
    }
    let locals_b = posed_local_matrices(scene, clip_b, time);
    if weight >= 1.0 {
        return Some(locals_b);
    }
    Some(
        locals_a
            .iter()
            .zip(&locals_b)
            .map(|(&local_a, &local_b)| blend_local_pair(local_a, local_b, weight))
            .collect(),
    )
}

use std::collections::{BTreeMap, BTreeSet};

// ---------------------------------------------------------------------
// Animation state machine (v1: pure state logic, hard transitions)
// ---------------------------------------------------------------------

/// One state of an [`AnimStateMachine`]: a clip by index into the
/// caller's clip list (validated at tick time, never at construction —
/// the machine does not own clips, exactly like [`BlendEntry`]), a
/// unique name, and a playback `speed` multiplier.
///
/// `speed` must be finite and strictly positive (validated by
/// [`AnimStateMachine::new`]): negative speeds (reverse playback) are
/// a follow-up, not part of v1.
#[derive(Debug, Clone, PartialEq)]
pub struct AnimState {
    /// State name, unique within the machine.
    pub name: String,
    /// Index into the caller's clip list.
    pub clip: usize,
    /// Playback speed multiplier (finite, `> 0.0`).
    pub speed: f32,
}

/// Condition of an [`AnimTransition`], evaluated against the
/// per-tick inputs of [`AnimStateMachine::tick`].
#[derive(Debug, Clone, PartialEq)]
pub enum TransitionCond {
    /// Fires when `name` appears in this tick's `events` slice.
    /// Events are per-tick only: the caller passes the events for
    /// this tick and the machine stores no queue, so the same event
    /// passed again on a later tick is a new occurrence.
    Event(String),
    /// Fires when the named parameter is present and strictly
    /// greater than `threshold` (`value == threshold` does not
    /// fire; a missing or non-finite parameter value never fires).
    ParamGreater {
        /// Parameter name looked up in the per-tick parameter map.
        param: String,
        /// Strict lower bound.
        threshold: f32,
    },
    /// Fires when the named parameter is present and strictly
    /// less than `threshold` (mirrors [`TransitionCond::ParamGreater`]).
    ParamLess {
        /// Parameter name looked up in the per-tick parameter map.
        param: String,
        /// Strict upper bound.
        threshold: f32,
    },
    /// Fires when the *scaled* (clip-time) time spent in the current
    /// state reaches the duration (`state_time >= seconds`, unlike
    /// the strict parameter comparisons). With `speed == 2.0` an
    /// `AfterSeconds(1.0)` fires after `0.5` wall-clock seconds.
    AfterSeconds(f32),
    /// Unconditional: fires whenever evaluation reaches it in
    /// declaration order (typical use: a fallback declared after
    /// the conditioned transitions out of a state).
    Always,
}

/// One directed edge of an [`AnimStateMachine`]: from state index
/// `from` to state index `to` when `cond` holds. Declaration order
/// in the machine's transition list is the priority order — there
/// is no separate priority field in v1.
#[derive(Debug, Clone, PartialEq)]
pub struct AnimTransition {
    /// Index of the source state.
    pub from: usize,
    /// Index of the destination state.
    pub to: usize,
    /// Firing condition.
    pub cond: TransitionCond,
}

/// Output of one successful [`AnimStateMachine::tick`]: the
/// (possibly just-entered) state index, its clip index into the
/// caller's clip list, and the scaled clip time to sample that clip
/// at (feed straight into [`posed_local_matrices`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnimTick {
    /// State index after this tick.
    pub state: usize,
    /// Clip index of `state`.
    pub clip: usize,
    /// Scaled clip time in the current state.
    pub time: f32,
}

/// Whether `cond` holds for a tick starting in a state that has
/// already accumulated `state_time` scaled seconds, given this
/// tick's events and parameters.
fn transition_cond_matches(
    cond: &TransitionCond,
    state_time: f32,
    events: &[&str],
    params: &BTreeMap<String, f32>,
) -> bool {
    match cond {
        TransitionCond::Event(name) => events.iter().any(|event| event == name),
        TransitionCond::ParamGreater { param, threshold } => {
            params.get(param).is_some_and(|value| value > threshold)
        }
        TransitionCond::ParamLess { param, threshold } => {
            params.get(param).is_some_and(|value| value < threshold)
        }
        TransitionCond::AfterSeconds(seconds) => state_time >= *seconds,
        TransitionCond::Always => true,
    }
}

/// A hard-cut animation state machine (v1): pure state logic over
/// caller-owned clips, with no crossfade/blending on transitions
/// (crossfade is a follow-up). Construct via
/// [`AnimStateMachine::new`], drive via [`AnimStateMachine::tick`],
/// and sample the returned clip/time with
/// [`posed_local_matrices`] — the same caller-owns-the-clip-list
/// split as [`BlendTree1D`].
///
/// Semantics, pinned by `crates/dabi_anim/tests/state_machine.rs`:
///
/// | Aspect | Rule |
/// | --- | --- |
/// | Initial state | state `0` at scaled time `0.0` |
/// | Evaluation order | transitions out of the current state, in declaration order, at tick start against the accumulated `state_time` and this tick's events/parameters |
/// | Transitions per tick | at most one (no chaining within a tick) |
/// | On transition | `state_time` resets to `0` (no carry-over of overshoot), then this tick's `dt` advances the *new* state by `dt * new_speed` |
/// | `state_time` | scaled clip time: `Σ dt * speed` since entering the state; [`TransitionCond::AfterSeconds`] compares against it |
/// | Events | per-tick slice only; the machine stores no queue |
/// | Parameters | missing or non-finite values never fire `ParamGreater`/`ParamLess`; unknown parameter names are not a construction error (parameters are dynamic) |
/// | No wrap | returned time may exceed the clip duration; samplers clamp to the end pose ([`AnimClip`] carries no loop flag — duration is derived via [`clip_duration`]) |
/// | `None` ticks | invalid `dt`, an out-of-range clip index for the state that would be returned, or a non-finite advanced time: `tick` returns `None` and leaves the machine completely unchanged |
///
/// Non-goals (v1): crossfade/blend on transition, per-state blend
/// trees, normalized exit-time conditions (exit time as a fraction
/// of clip duration), any-state transitions, negative/reverse speed,
/// and entry/exit hooks.
#[derive(Debug, Clone, PartialEq)]
pub struct AnimStateMachine {
    states: Vec<AnimState>,
    transitions: Vec<AnimTransition>,
    current: usize,
    state_time: f32,
}

impl AnimStateMachine {
    /// Build a machine from `states` and `transitions`, starting in
    /// state `0` at scaled time `0.0`. Returns `None` (mirroring
    /// [`BlendTree1D::new`]) when `states` is empty, two states
    /// share a name, any `speed` is non-finite or `<= 0.0`, any
    /// transition endpoint is out of range, a transition has
    /// `from == to` (self-transitions are rejected in v1 rather
    /// than given restart semantics), a parameter threshold is
    /// non-finite, or an `AfterSeconds` duration is negative or
    /// non-finite. Clip indices and parameter names are *not*
    /// validated here: the clip list belongs to the caller (clip
    /// indices are checked per tick against `clips_len`) and
    /// parameters are dynamic per-tick values.
    #[must_use]
    pub fn new(states: Vec<AnimState>, transitions: Vec<AnimTransition>) -> Option<Self> {
        if states.is_empty()
            || states
                .iter()
                .any(|state| !state.speed.is_finite() || state.speed <= 0.0)
        {
            return None;
        }
        let mut names = BTreeSet::new();
        if states.iter().any(|state| !names.insert(&state.name)) {
            return None;
        }
        let valid_cond = |cond: &TransitionCond| match cond {
            TransitionCond::Event(_) | TransitionCond::Always => true,
            TransitionCond::ParamGreater { threshold, .. }
            | TransitionCond::ParamLess { threshold, .. } => threshold.is_finite(),
            TransitionCond::AfterSeconds(seconds) => seconds.is_finite() && *seconds >= 0.0,
        };
        if transitions.iter().any(|transition| {
            transition.from >= states.len()
                || transition.to >= states.len()
                || transition.from == transition.to
                || !valid_cond(&transition.cond)
        }) {
            return None;
        }
        Some(Self {
            states,
            transitions,
            current: 0,
            state_time: 0.0,
        })
    }

    /// The machine's states, in declaration order.
    #[must_use]
    pub fn states(&self) -> &[AnimState] {
        &self.states
    }

    /// The machine's transitions, in declaration (priority) order.
    #[must_use]
    pub fn transitions(&self) -> &[AnimTransition] {
        &self.transitions
    }

    /// Index of the current state.
    #[must_use]
    pub fn current_state(&self) -> usize {
        self.current
    }

    /// Scaled clip time accumulated in the current state.
    #[must_use]
    pub fn state_time(&self) -> f32 {
        self.state_time
    }

    /// Name of the current state (`""` only if the machine somehow
    /// lost its state list; construction guarantees state `0`
    /// exists and tick only moves along validated edges).
    #[must_use]
    pub fn state_name(&self) -> &str {
        self.states
            .get(self.current)
            .map_or("", |state| state.name.as_str())
    }

    /// Back to state `0` at scaled time `0.0`.
    pub fn reset(&mut self) {
        self.current = 0;
        self.state_time = 0.0;
    }

    /// Advance the machine by one tick and return the state/clip/time
    /// to sample.
    ///
    /// Order of operations (see the type-level semantics table):
    /// validate `dt`, evaluate the transitions out of the current
    /// state in declaration order against the accumulated
    /// `state_time` and this tick's `events`/`params` (at most one
    /// fires), reset `state_time` to `0` on a transition, advance
    /// by `dt * speed` of the resulting state, and return it. The
    /// caller passes events for *this tick only* and owns the
    /// parameter map; the machine stores neither.
    ///
    /// Returns `None` — leaving the machine completely unchanged —
    /// when `dt` is non-finite or negative, when the clip index of
    /// the state that would be returned is `>= clips_len` (a fired
    /// transition to an out-of-range clip is rolled back, not
    /// consumed), or when the advanced time would be non-finite.
    /// The returned time is not wrapped or clamped to the clip
    /// duration: sampling clamps per-clip key ranges, so a time
    /// past the end holds the end pose.
    #[must_use]
    pub fn tick(
        &mut self,
        clips_len: usize,
        dt: f32,
        events: &[&str],
        params: &BTreeMap<String, f32>,
    ) -> Option<AnimTick> {
        if !dt.is_finite() || dt < 0.0 {
            return None;
        }
        // `current` is in range by construction and only ever moves
        // along validated edges; the `?` is defensive, not control
        // flow for reachable states.
        self.states.get(self.current)?;
        let fired_to = self
            .transitions
            .iter()
            .filter(|transition| transition.from == self.current)
            .find(|transition| {
                transition_cond_matches(&transition.cond, self.state_time, events, params)
            })
            .map(|transition| transition.to);
        let next = fired_to.unwrap_or(self.current);
        let next_state = self.states.get(next)?;
        if next_state.clip >= clips_len {
            return None;
        }
        let base = if fired_to.is_some() {
            0.0
        } else {
            self.state_time
        };
        let new_time = base + dt * next_state.speed;
        if !new_time.is_finite() {
            return None;
        }
        self.current = next;
        self.state_time = new_time;
        Some(AnimTick {
            state: next,
            clip: next_state.clip,
            time: new_time,
        })
    }
}

/// Whether every component of `value` is finite (IK input guard).
fn ik_vec3_is_finite(value: Vec3) -> bool {
    value.x.is_finite() && value.y.is_finite() && value.z.is_finite()
}

/// Deterministic unit vector perpendicular to the (unit) `direction`:
/// the coordinate axis least aligned with `direction` (smallest
/// `|dot(axis, direction)|`, ties broken in `+X`, `+Y`, `+Z` order),
/// orthogonalized against `direction` and normalized. The
/// orthogonalized length is at least `sqrt(2/3)` for a unit
/// `direction`, so the normalization never divides by ~0.
fn ik_fallback_perpendicular(direction: Vec3) -> Vec3 {
    let mut axis = Vec3::X;
    let mut best_alignment = direction.dot(axis).abs();
    for candidate in [Vec3::Y, Vec3::Z] {
        let alignment = direction.dot(candidate).abs();
        if alignment < best_alignment {
            axis = candidate;
            best_alignment = alignment;
        }
    }
    let perpendicular = axis - direction * axis.dot(direction);
    perpendicular / perpendicular.length()
}

/// Interior joint angles, in radians, of a two-bone chain with
/// segment lengths `len1`/`len2` whose end sits `dist` from the
/// root: `(angle_at_root, angle_at_mid)` — the angle at the root
/// between the first segment and the root-to-end line, and the
/// interior angle at the mid joint between the two segments
/// (`0` = folded flat back onto the first segment, `π` = fully
/// extended straight).
///
/// Pure law of cosines on the `(len1, len2, dist)` triangle
/// (`angle_at_root = acos((len1² + dist² − len2²) / (2·len1·dist))`,
/// `angle_at_mid = acos((len1² + len2² − dist²) / (2·len1·len2))`,
/// arguments clamped to `[-1, 1]`). `dist` is clamped into the
/// reachable band `[|len1 − len2|, len1 + len2]` first, exactly as
/// [`solve_two_bone_ik`] clamps the target distance, so the two
/// functions always describe the same triangle. Useful when
/// applying a solved position pair to a pose (follow-up wiring;
/// this slice is the pure solver).
///
/// Returns `None` for a non-positive or non-finite segment length,
/// a negative or non-finite `dist`, a non-finite length sum, or a
/// clamped `dist` of `0` (equal segment lengths with the end on
/// the root: the angle at the root is undefined there).
#[must_use]
pub fn two_bone_angles(len1: f32, len2: f32, dist: f32) -> Option<(f32, f32)> {
    if !len1.is_finite()
        || !len2.is_finite()
        || !dist.is_finite()
        || len1 <= 0.0
        || len2 <= 0.0
        || dist < 0.0
    {
        return None;
    }
    let max_dist = len1 + len2;
    if !max_dist.is_finite() {
        return None;
    }
    let clamped = dist.clamp((len1 - len2).abs(), max_dist);
    if clamped <= 0.0 {
        return None;
    }
    let at_root = ((len1 * len1 + clamped * clamped - len2 * len2) / (2.0 * len1 * clamped))
        .clamp(-1.0, 1.0)
        .acos();
    let at_mid = ((len1 * len1 + len2 * len2 - clamped * clamped) / (2.0 * len1 * len2))
        .clamp(-1.0, 1.0)
        .acos();
    if at_root.is_finite() && at_mid.is_finite() {
        Some((at_root, at_mid))
    } else {
        None
    }
}

/// Solve analytic two-bone IK: given the `root` joint position, a
/// `mid_hint_pole` position whose side of the root-to-target line
/// the mid joint should bend toward, a `target` position, and the
/// two segment lengths, return the `(mid, end)` joint positions.
///
/// Math (law of cosines in the plane spanned by the root-to-target
/// direction and the pole direction): with `d` the clamped
/// root-to-target distance (below),
/// `along = (len1² − len2² + d²) / (2d)` is the mid joint's offset
/// along the root-to-end direction and
/// `height = sqrt(len1² − along²)` (a negative radicand, reachable
/// only through float rounding at the band edges, clamps to `0`)
/// its perpendicular offset toward the pole side — the normalized
/// component of `pole − root` perpendicular to the direction. The
/// returned positions satisfy `|mid − root| = len1` and
/// `|end − mid| = len2` to float tolerance, with `end` on the
/// clamped root-to-target ray. The function is pure and
/// deterministic: identical inputs give bit-identical outputs.
///
/// Reach clamp: the target distance is clamped to
/// `[|len1 − len2|, len1 + len2]` along the root-to-target
/// direction, so `end` lands at the clamped distance toward the
/// target and never beyond reach:
///
/// - distance `≥ len1 + len2`: fully extended straight — `mid` is
///   on the root-to-end segment and `end` is at `len1 + len2`.
/// - distance `≤ |len1 − len2|`: folded flat — `end` is at
///   `|len1 − len2|` along the direction and `mid` is placed by
///   the law of cosines (the height is `0` at the band edge, so
///   the chain is collinear: past `end` when `len1 > len2`,
///   opposite the direction when `len2 > len1`).
/// - inside the band: `end` equals `target` (to float tolerance).
///
/// Degenerate rules (all deterministic, all unit-tested):
///
/// - `root == target` (zero direction): the direction is
///   `normalize(pole − root)` when that is nonzero, else `+X`.
///   Unequal lengths fold along that direction (`end` at
///   `|len1 − len2|`). Equal lengths clamp to `d = 0`: `end` is
///   the root and `mid` sits `len1` from the root toward the pole
///   (along `+X` when the pole also coincides with the root).
/// - Pole on the root-to-target axis (perpendicular component
///   length `≤ 1e-6 · |pole − root|`), including `pole == root`:
///   the bend direction is the deterministic fallback
///   perpendicular — the coordinate axis least aligned
///   with the direction (ties in `+X`, `+Y`, `+Z` order),
///   orthogonalized and normalized.
///
/// Returns `None` for any non-finite component of `root`,
/// `mid_hint_pole`, or `target`; for a non-positive or non-finite
/// `len1`/`len2`; or when a computed distance (`len1 + len2`,
/// `|target − root|`, `|pole − root|`) or a result position is
/// non-finite (overflow at extreme scales).
///
/// Non-goals (v1): chains longer than two bones, joint limits,
/// collision/self-collision avoidance, and applying the solution
/// to a pose/scene (follow-up wiring; [`two_bone_angles`]
/// provides the joint angles that wiring needs).
#[must_use]
pub fn solve_two_bone_ik(
    root: Vec3,
    mid_hint_pole: Vec3,
    target: Vec3,
    len1: f32,
    len2: f32,
) -> Option<(Vec3, Vec3)> {
    if !ik_vec3_is_finite(root)
        || !ik_vec3_is_finite(mid_hint_pole)
        || !ik_vec3_is_finite(target)
        || !len1.is_finite()
        || !len2.is_finite()
        || len1 <= 0.0
        || len2 <= 0.0
    {
        return None;
    }
    let max_dist = len1 + len2;
    if !max_dist.is_finite() {
        return None;
    }
    let offset = target - root;
    let raw_dist = offset.length();
    let pole_offset = mid_hint_pole - root;
    let pole_len = pole_offset.length();
    if !raw_dist.is_finite() || !pole_len.is_finite() {
        return None;
    }
    // Direction root -> end: toward the target, or (zero-length
    // root-to-target offset) toward the pole, else +X.
    let direction = if raw_dist > 0.0 {
        offset / raw_dist
    } else if pole_len > 0.0 {
        pole_offset / pole_len
    } else {
        Vec3::X
    };
    let dist = raw_dist.clamp((len1 - len2).abs(), max_dist);
    let end = root + direction * dist;
    if dist == 0.0 {
        // Equal lengths with the end on the root: any mid at
        // distance len1 works; point it at the pole (else +X).
        let mid_direction = if pole_len > 0.0 {
            pole_offset / pole_len
        } else {
            Vec3::X
        };
        let mid = root + mid_direction * len1;
        if ik_vec3_is_finite(mid) && ik_vec3_is_finite(end) {
            return Some((mid, end));
        }
        return None;
    }
    let pole_perpendicular = pole_offset - direction * pole_offset.dot(direction);
    let pole_perpendicular_len = pole_perpendicular.length();
    let bend = if pole_perpendicular_len.is_finite() && pole_perpendicular_len > 1e-6 * pole_len {
        pole_perpendicular / pole_perpendicular_len
    } else {
        ik_fallback_perpendicular(direction)
    };
    let along = (len1 * len1 - len2 * len2 + dist * dist) / (2.0 * dist);
    let height = (len1 * len1 - along * along).max(0.0).sqrt();
    let mid = root + direction * along + bend * height;
    if ik_vec3_is_finite(mid) && ik_vec3_is_finite(end) {
        Some((mid, end))
    } else {
        None
    }
}

/// A three-node chain for [`apply_two_bone_ik`]: node indices into
/// `scene.nodes` (and into the parallel pose-local slice), ordered
/// root → mid → end. The chain is valid only when the indices are
/// distinct and in range and the scene hierarchy really is
/// root → mid → end (mid's scene parent is root, end's scene parent
/// is mid); see [`apply_two_bone_ik`] for the full precondition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoneChain {
    /// Index of the chain-root joint node.
    pub root: usize,
    /// Index of the middle joint node.
    pub mid: usize,
    /// Index of the end-effector joint node.
    pub end: usize,
}

/// Shortest-arc unit rotation taking unit vector `from` onto unit
/// vector `to` (the minimal rotation in the plane they span).
///
/// Built from the unnormalized quaternion `(from × to, 1 + from·to)`,
/// normalized defensively. When the cross product vanishes
/// (`length² ≤ 1e-12`, the crate's near-zero rule): colinear-same
/// directions (`dot ≥ 0`) give the exact identity, and opposite
/// directions give a half-turn about
/// [`ik_fallback_perpendicular`]`(from)` — the deterministic
/// axis least aligned with `from` (ties in `+X`, `+Y`, `+Z` order),
/// the same fallback the solver uses for its bend direction.
/// Returns `None` for a non-finite input or a degenerate
/// normalization.
fn ik_rotation_arc(from: Vec3, to: Vec3) -> Option<Quat> {
    if !ik_vec3_is_finite(from) || !ik_vec3_is_finite(to) {
        return None;
    }
    let from = from.normalize();
    let to = to.normalize();
    if !ik_vec3_is_finite(from) || !ik_vec3_is_finite(to) {
        return None;
    }
    let dot = from.dot(to);
    let axis = from.cross(to);
    if axis.length_squared() > 1e-12 {
        ik_normalized_quat(Quat::from_xyzw(axis.x, axis.y, axis.z, 1.0 + dot))
    } else if dot >= 0.0 {
        Some(Quat::IDENTITY)
    } else {
        Some(Quat::from_axis_angle(
            ik_fallback_perpendicular(from),
            core::f32::consts::PI,
        ))
    }
}

/// Normalize a quaternion defensively: `None` for a zero-length,
/// near-zero (`length² ≤ 1e-12`), or non-finite input (same rule as
/// [`normalized_quat`]).
fn ik_normalized_quat(quat: Quat) -> Option<Quat> {
    let length_squared = quat.length_squared();
    if length_squared.is_finite() && length_squared > 1e-12 {
        Some(quat.normalize())
    } else {
        None
    }
}

/// Apply analytic two-bone IK to a posed skeleton: rotate the
/// `root` and `mid` joint locals of `chain` (in place, in the
/// per-node local matrices `locals` parallel to `scene.nodes`, as
/// produced by [`posed_local_matrices`]) so the `end` joint lands
/// on [`solve_two_bone_ik`]'s solution for `target`/`pole` — the
/// end position itself when reachable, the reach-clamped position
/// along the root-to-target direction otherwise. Returns
/// `Some(())` when the pose was updated, `None` (with `locals`
/// untouched, see *Atomicity*) when the request is invalid or the
/// solver declines.
///
/// # Algorithm
///
/// 1. Resolve current worlds with [`world_transforms`]. Segment
///    lengths are measured from the **current** pose,
///    `len1 = |mid − root|` and `len2 = |end − mid|` in world space
///    (not from the bind pose in `scene.nodes`), so IK tracks
///    whatever pose the caller passes in; a degenerate
///    zero-length segment yields `None`.
/// 2. Solve in world space:
///    `(new_mid, new_end) = solve_two_bone_ik(root, pole, target,
///    len1, len2)?` (reach-clamped exactly as the solver documents).
/// 3. Per-bone rigid rotation update, root → mid, keeping every
///    local translation and scale unchanged (rotations only, so
///    both segment lengths are preserved rigidly and the root
///    joint's world position cannot move — its local translation
///    and its parent chain are untouched):
///    - root bone: `arc_root` is the shortest-arc rotation taking
///      the current world direction `root → mid` onto
///      `root → new_mid` (`ik_rotation_arc`); the desired root
///      world quaternion is `arc_root * current_root_world_quat`,
///      and the new local quaternion is
///      `parent_world_quat⁻¹ * desired`, where the parent world
///      quaternion comes from the (unchanged) world of root's
///      scene parent, or the identity for a scene root.
///    - mid bone: applying `arc_root` rigidly carries the subtree,
///      so the post-root-adjustment `mid → end` direction is
///      `arc_root` applied to the current one; `arc_mid` is the
///      shortest arc from that direction onto
///      `new_mid → new_end`. The desired mid world quaternion is
///      `arc_mid * arc_root * current_mid_world_quat` and the new
///      local quaternion is `new_root_world_quat⁻¹ * desired`
///      (the updated parent world, since root is processed first).
///      Each new local is recomposed as
///      `Transform3 { translation: <unchanged>, rotation: <new
///      normalized local quat>, scale: <unchanged> }` from the
///      decomposed current local ([`Mat4::to_scale_rotation_translation`]).
///      The `end` node's local is never written: its world position
///      is fully determined by the mid rotation above. A bone whose
///      arc is the exact identity is left bit-untouched (its desired
///      world rotation equals its current one), which makes applying
///      IK to an already-solved straight chain a bit-exact no-op.
/// 4. Costs one [`parent_map`] + [`world_transforms`] resolution
///    (linear in the node count); the parent map is shared with
///    the world resolution, not rebuilt per bone.
///
/// # Preconditions (all validated, all failures return `None`)
///
/// - `chain.root`, `chain.mid`, `chain.end` are pairwise distinct
///   and in range for both `scene.nodes` and `locals` (`locals`
///   must be parallel to `scene.nodes`, as everywhere in this
///   crate; a short `locals` is rejected rather than treated as
///   identity filler).
/// - The chain really is a hierarchy chain in `scene`: mid's
///   parent (per [`parent_map`], first parent in node order wins)
///   is root and end's parent is mid. A chain that skips a joint
///   (end's parent is root), has mid elsewhere, or names non-chain
///   nodes returns `None`.
/// - Both current segment lengths are positive and finite, the
///   current locals decompose to finite normalized quaternions,
///   and [`solve_two_bone_ik`] accepts the inputs (finite
///   `target`/`pole`, sane lengths).
///
/// # Known v1 limits
///
/// - **Uniform-scale assumption.** Directions are corrected in
///   world space but applied as pure rotations. That is exact
///   only when the scale along (and above) the chain is uniform
///   (or the identity): a non-uniform parent scale shears the
///   composed world matrices, `to_scale_rotation_translation`
///   drops the shear, and the end effector then lands near — not
///   on — the solved position. Lengths are still measured in
///   world space from the current pose, they just stop being
///   rotation-invariant. Skinning-grade chains with uniform or
///   unit scale are unaffected.
/// - **Twist ambiguity.** Each bone gets the *shortest-arc*
///   rotation taking its current direction to the solved
///   direction, which does not preserve twist about the bone
///   axis: a bone may roll en route, and downstream orientation
///   (e.g. an end-effector frame or a skinned hand) inherits that
///   roll. The pole controls only where the mid joint bends, not
///   bone twist. Preserving a reference twist is follow-up work.
/// - No joint limits, collision avoidance, or chains longer than
///   two bones (the solver's non-goals, inherited here).
///
/// # Atomicity
///
/// Every validation, the solve, and both new locals are computed
/// before anything is written; on any `None` return `locals` is
/// bit-for-bit unchanged (unit-tested on the invalid-chain,
/// degenerate-length, and solver-`None` paths). The function is
/// pure and deterministic: identical inputs give bit-identical
/// outputs.
#[must_use]
pub fn apply_two_bone_ik(
    scene: &CanonicalScene,
    locals: &mut [Mat4],
    chain: BoneChain,
    target: Vec3,
    pole: Vec3,
) -> Option<()> {
    // Validation first: distinct, in-range indices for both the
    // scene and the parallel locals slice.
    if chain.root == chain.mid || chain.mid == chain.end || chain.root == chain.end {
        return None;
    }
    let node_count = scene.nodes.len();
    if chain.root >= node_count
        || chain.mid >= node_count
        || chain.end >= node_count
        || chain.root >= locals.len()
        || chain.mid >= locals.len()
        || chain.end >= locals.len()
    {
        return None;
    }
    // The chain must be a real parent → child → grandchild chain
    // in the scene hierarchy (first-parent-wins, as everywhere).
    let parent_of = parent_map(scene);
    if parent_of[chain.mid] != Some(chain.root) || parent_of[chain.end] != Some(chain.mid) {
        return None;
    }
    let worlds = world_transforms(scene, locals);
    let position = |index: usize| worlds[index].transform_point3(Vec3::ZERO);
    let root_pos = position(chain.root);
    let mid_pos = position(chain.mid);
    let end_pos = position(chain.end);
    // Lengths from the current pose (world space), per the docs.
    let len1 = (mid_pos - root_pos).length();
    let len2 = (end_pos - mid_pos).length();
    if !len1.is_finite() || !len2.is_finite() || len1 <= 0.0 || len2 <= 0.0 {
        return None;
    }
    let (new_mid_pos, new_end_pos) = solve_two_bone_ik(root_pos, pole, target, len1, len2)?;

    let dir_root_cur = (mid_pos - root_pos).normalize();
    let dir_root_new = (new_mid_pos - root_pos).normalize();
    let arc_root = ik_rotation_arc(dir_root_cur, dir_root_new)?;
    // The root rotation rigidly carries the subtree: the mid
    // segment's direction after the root adjustment is `arc_root`
    // applied to its current direction.
    let mid_after_root = root_pos + arc_root * (mid_pos - root_pos);
    let end_after_root = root_pos + arc_root * (end_pos - root_pos);
    let dir_mid_cur = (end_after_root - mid_after_root).normalize();
    let dir_mid_new = (new_end_pos - new_mid_pos).normalize();
    let arc_mid = ik_rotation_arc(dir_mid_cur, dir_mid_new)?;

    // World quaternions from the current worlds, composed with the
    // arcs; the root's scene parent is above the chain, so its
    // world is unaffected by the update.
    let world_quat =
        |index: usize| ik_normalized_quat(worlds[index].to_scale_rotation_translation().1);
    let root_world_quat = world_quat(chain.root)?;
    let mid_world_quat = world_quat(chain.mid)?;
    let root_parent_world_quat = match parent_of[chain.root] {
        Some(parent) => world_quat(parent)?,
        None => Quat::IDENTITY,
    };
    let root_world_quat_new = ik_normalized_quat(arc_root * root_world_quat)?;
    let root_local_quat_new =
        ik_normalized_quat(root_parent_world_quat.conjugate() * root_world_quat_new)?;
    let mid_world_quat_new = ik_normalized_quat(arc_mid * arc_root * mid_world_quat)?;
    let mid_local_quat_new =
        ik_normalized_quat(root_world_quat_new.conjugate() * mid_world_quat_new)?;

    // Recompose with unchanged local translation/scale. Both new
    // locals exist before either is written (atomicity).
    let (root_scale, _root_rotation, root_translation) =
        locals[chain.root].to_scale_rotation_translation();
    let (mid_scale, _mid_rotation, mid_translation) =
        locals[chain.mid].to_scale_rotation_translation();
    let new_root_local = Transform3 {
        translation: root_translation,
        rotation: root_local_quat_new,
        scale: root_scale,
    }
    .to_matrix();
    let new_mid_local = Transform3 {
        translation: mid_translation,
        rotation: mid_local_quat_new,
        scale: mid_scale,
    }
    .to_matrix();

    // An exact-identity arc provably leaves that bone's world
    // rotation unchanged, so skip the write: the local stays
    // bit-identical to the caller's (already-solved poses are a
    // bit-exact no-op). The end node's local is never rewritten.
    let is_identity = |quat: Quat| {
        quat.x.to_bits() == 0
            && quat.y.to_bits() == 0
            && quat.z.to_bits() == 0
            && quat.w.to_bits() == 1.0f32.to_bits()
    };
    if !is_identity(arc_root) {
        locals[chain.root] = new_root_local;
    }
    if !is_identity(arc_mid) {
        locals[chain.mid] = new_mid_local;
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trs_node(
        name: &str,
        translation: [f32; 3],
        rotation_xyzw: [f32; 4],
        scale: [f32; 3],
        mesh: Option<usize>,
        children: Vec<usize>,
    ) -> NodeData {
        NodeData {
            prefab_source: None,
            prefab_overrides: Vec::new(),
            name: name.to_owned(),
            translation,
            rotation_xyzw,
            scale,
            mesh,
            skin: None,
            children,
        }
    }

    /// Unit quaternion for +90° about +Y (`(x, y, z, w)`).
    fn quat_y_90() -> [f32; 4] {
        let s = core::f32::consts::FRAC_1_SQRT_2;
        [0.0, s, 0.0, s]
    }

    fn assert_vec3_near(actual: Vec3, expected: [f32; 3], eps: f32, what: &str) {
        let expected = Vec3::from(expected);
        let diff = (actual - expected).length();
        assert!(
            diff <= eps,
            "{what}: actual {actual:?}, expected {expected:?}, |diff| {diff} > {eps}"
        );
    }

    fn translation_sampler(
        times: Vec<f32>,
        interpolation: Interpolation,
        outputs: Vec<[f32; 3]>,
    ) -> AnimSampler {
        AnimSampler {
            times,
            interpolation,
            outputs: AnimOutputs::Translation(outputs),
        }
    }

    fn assert_arr3_near(actual: [f32; 3], expected: [f32; 3], eps: f32, what: &str) {
        for (a, e) in actual.iter().zip(expected) {
            assert!(
                (a - e).abs() <= eps,
                "{what}: actual {actual:?}, expected {expected:?}"
            );
        }
    }

    fn assert_mat_near(actual: Mat4, expected: Mat4, eps: f32, what: &str) {
        for (idx, (a, e)) in actual
            .to_cols_array()
            .iter()
            .zip(expected.to_cols_array())
            .enumerate()
        {
            assert!(
                (a - e).abs() <= eps,
                "{what} element {idx}: {a} vs {e} (actual {actual:?} expected {expected:?})"
            );
        }
    }

    /// Root T(2,0,0) -> joint T(0,3,0) with the exact inverse-bind
    /// T(-2,-3,0): at the bind pose world*IBM cancels to identity.
    fn skin_test_scene() -> (CanonicalScene, SkinData) {
        let scene = CanonicalScene {
            nodes: vec![
                trs_node(
                    "root",
                    [2.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                    [1.0; 3],
                    None,
                    vec![1],
                ),
                trs_node(
                    "joint",
                    [0.0, 3.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                    [1.0; 3],
                    None,
                    Vec::new(),
                ),
            ],
            ..CanonicalScene::default()
        };
        let skin = SkinData {
            name: "test skin".to_owned(),
            joints: vec![1],
            inverse_bind_matrices: vec![
                Mat4::from_translation(Vec3::new(-2.0, -3.0, 0.0)).to_cols_array(),
            ],
            skeleton: Some(0),
        };
        (scene, skin)
    }

    #[test]
    fn node_local_matrix_applies_trs_and_normalizes_quat() {
        // Default node is the identity transform.
        assert_eq!(node_local_matrix(&NodeData::default()), Mat4::IDENTITY);

        // T*R*S order with a *non-unit* (2x-scaled) +90°Z quaternion:
        // (1,1,1) --scale (2,3,4)--> (2,3,4) --rotZ90--> (-3,2,4)
        // --translate (5,-2,7)--> (2,0,11). Normalization means the
        // 2x quat scale must not leak into the result.
        let s2 = 2.0 * core::f32::consts::FRAC_1_SQRT_2;
        let node = trs_node(
            "trs",
            [5.0, -2.0, 7.0],
            [0.0, 0.0, s2, s2],
            [2.0, 3.0, 4.0],
            None,
            Vec::new(),
        );
        assert_vec3_near(
            node_local_matrix(&node).transform_point3(Vec3::ONE),
            [2.0, 0.0, 11.0],
            1e-5,
            "local T*R*S with normalized quat",
        );

        // Zero quaternion: documented identity-rotation fallback.
        let zero_quat = trs_node(
            "zero",
            [1.0, 2.0, 3.0],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            None,
            Vec::new(),
        );
        assert_vec3_near(
            node_local_matrix(&zero_quat).transform_point3(Vec3::X),
            [2.0, 2.0, 3.0],
            1e-6,
            "zero quat falls back to identity rotation",
        );

        // Non-finite quaternion: same identity fallback, no NaN spread.
        let nan_quat = trs_node(
            "nan",
            [0.0, 0.0, 0.0],
            [f32::NAN, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            None,
            Vec::new(),
        );
        assert_vec3_near(
            node_local_matrix(&nan_quat).transform_point3(Vec3::X),
            [1.0, 0.0, 0.0],
            1e-6,
            "NaN quat falls back to identity rotation",
        );
    }

    #[test]
    fn find_mesh_node_returns_first_match_or_none() {
        let scene = CanonicalScene {
            nodes: vec![
                trs_node(
                    "plain",
                    [0.0; 3],
                    [0.0, 0.0, 0.0, 1.0],
                    [1.0; 3],
                    None,
                    Vec::new(),
                ),
                trs_node(
                    "m0a",
                    [0.0; 3],
                    [0.0, 0.0, 0.0, 1.0],
                    [1.0; 3],
                    Some(0),
                    Vec::new(),
                ),
                trs_node(
                    "m0b",
                    [0.0; 3],
                    [0.0, 0.0, 0.0, 1.0],
                    [1.0; 3],
                    Some(0),
                    Vec::new(),
                ),
                trs_node(
                    "m1",
                    [0.0; 3],
                    [0.0, 0.0, 0.0, 1.0],
                    [1.0; 3],
                    Some(1),
                    Vec::new(),
                ),
            ],
            ..CanonicalScene::default()
        };
        assert_eq!(find_mesh_node(&scene, 0), Some(1));
        assert_eq!(find_mesh_node(&scene, 1), Some(3));
        assert_eq!(find_mesh_node(&scene, 99), None);
        assert_eq!(find_mesh_node(&CanonicalScene::default(), 0), None);
    }

    #[test]
    fn node_world_matrix_composes_root_first() {
        // root T(10,0,0) -> child T(0,2,0): origin lands at (10,2,0).
        let scene = CanonicalScene {
            nodes: vec![
                trs_node(
                    "root",
                    [10.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                    [1.0; 3],
                    None,
                    vec![1],
                ),
                trs_node(
                    "child",
                    [0.0, 2.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                    [1.0; 3],
                    Some(0),
                    Vec::new(),
                ),
            ],
            ..CanonicalScene::default()
        };
        let world = node_world_matrix(&scene, 1);
        assert_vec3_near(
            world.transform_point3(Vec3::ZERO),
            [10.0, 2.0, 0.0],
            1e-6,
            "chain world origin",
        );
        assert_vec3_near(
            world.transform_point3(Vec3::ONE),
            [11.0, 3.0, 1.0],
            1e-6,
            "chain world unit point",
        );
        // The root's own world is just its local matrix.
        assert_vec3_near(
            node_world_matrix(&scene, 0).transform_point3(Vec3::ZERO),
            [10.0, 0.0, 0.0],
            1e-6,
            "root world origin",
        );
    }

    #[test]
    fn node_world_matrix_parent_rotation_rotates_child_offset() {
        // Parent +90°Y maps +X to -Z, so child T(1,0,0) lands at -Z.
        let scene = CanonicalScene {
            nodes: vec![
                trs_node("root", [0.0; 3], quat_y_90(), [1.0; 3], None, vec![1]),
                trs_node(
                    "child",
                    [1.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                    [1.0; 3],
                    Some(0),
                    Vec::new(),
                ),
            ],
            ..CanonicalScene::default()
        };
        let world = node_world_matrix(&scene, 1);
        assert_vec3_near(
            world.transform_point3(Vec3::ZERO),
            [0.0, 0.0, -1.0],
            1e-5,
            "rotated child offset (origin)",
        );
        assert_vec3_near(
            world.transform_point3(Vec3::X),
            [0.0, 0.0, -2.0],
            1e-5,
            "rotated child offset (point X)",
        );
    }

    #[test]
    fn node_world_matrix_first_parent_wins() {
        // Node 2 is listed under both node 0 (T x=10) and node 1
        // (T y=20); the first parent in node order (0) wins.
        let scene = CanonicalScene {
            nodes: vec![
                trs_node(
                    "p0",
                    [10.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                    [1.0; 3],
                    None,
                    vec![2],
                ),
                trs_node(
                    "p1",
                    [0.0, 20.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                    [1.0; 3],
                    None,
                    vec![2],
                ),
                trs_node(
                    "leaf",
                    [0.0, 0.0, 1.0],
                    [0.0, 0.0, 0.0, 1.0],
                    [1.0; 3],
                    Some(0),
                    Vec::new(),
                ),
            ],
            ..CanonicalScene::default()
        };
        assert_vec3_near(
            node_world_matrix(&scene, 2).transform_point3(Vec3::ZERO),
            [10.0, 0.0, 1.0],
            1e-6,
            "first parent wins",
        );
    }

    #[test]
    fn node_world_matrix_cycle_self_loop_and_oob_terminate() {
        // Two-node cycle 0 <-> 1: each local is included exactly
        // once (the repeat stops the walk; a duplicated round would
        // double the offsets to (2,4,0)).
        let cyclic = CanonicalScene {
            nodes: vec![
                trs_node(
                    "a",
                    [1.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                    [1.0; 3],
                    None,
                    vec![1],
                ),
                trs_node(
                    "b",
                    [0.0, 2.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                    [1.0; 3],
                    Some(0),
                    vec![0],
                ),
            ],
            ..CanonicalScene::default()
        };
        for idx in [0, 1] {
            assert_vec3_near(
                node_world_matrix(&cyclic, idx).transform_point3(Vec3::ZERO),
                [1.0, 2.0, 0.0],
                1e-6,
                "cycle includes each local once",
            );
        }

        // Self-loop: local applied exactly once.
        let self_loop = CanonicalScene {
            nodes: vec![trs_node(
                "self",
                [3.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [1.0; 3],
                Some(0),
                vec![0],
            )],
            ..CanonicalScene::default()
        };
        assert_vec3_near(
            node_world_matrix(&self_loop, 0).transform_point3(Vec3::ZERO),
            [3.0, 0.0, 0.0],
            1e-6,
            "self-loop local applied once",
        );

        // Out-of-range index: documented identity fallback.
        assert_eq!(node_world_matrix(&cyclic, 99), Mat4::IDENTITY);
        assert_eq!(
            node_world_matrix(&CanonicalScene::default(), 0),
            Mat4::IDENTITY
        );
    }

    #[test]
    fn sampler_linear_translation_clamps_ends_and_single_key() {
        let sampler = translation_sampler(
            vec![1.0, 3.0],
            Interpolation::Linear,
            vec![[0.0, 0.0, 0.0], [4.0, 2.0, -1.0]],
        );
        assert_arr3_near(
            sample_translation(&sampler, 2.0).expect("midpoint"),
            [2.0, 1.0, -0.5],
            1e-6,
            "linear midpoint",
        );
        // Clamped to the key range at both ends.
        assert_eq!(sample_translation(&sampler, -5.0), Some([0.0, 0.0, 0.0]));
        assert_eq!(sample_translation(&sampler, 99.0), Some([4.0, 2.0, -1.0]));
        assert_eq!(sample_translation(&sampler, 1.0), Some([0.0, 0.0, 0.0]));
        assert_eq!(sample_translation(&sampler, 3.0), Some([4.0, 2.0, -1.0]));

        let single = translation_sampler(vec![2.0], Interpolation::Linear, vec![[1.0, 2.0, 3.0]]);
        assert_eq!(sample_translation(&single, 0.0), Some([1.0, 2.0, 3.0]));
        assert_eq!(sample_translation(&single, 8.0), Some([1.0, 2.0, 3.0]));

        let empty = translation_sampler(vec![], Interpolation::Linear, vec![]);
        assert_eq!(sample_translation(&empty, 0.0), None);
        assert_eq!(sample_translation(&sampler, f32::NAN), None);
    }

    #[test]
    fn sampler_step_holds_segment_key_until_next() {
        let sampler = translation_sampler(
            vec![0.0, 1.0, 2.0],
            Interpolation::Step,
            vec![[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0]],
        );
        assert_eq!(sample_translation(&sampler, 0.0), Some([0.0, 0.0, 0.0]));
        assert_eq!(sample_translation(&sampler, 0.999), Some([0.0, 0.0, 0.0]));
        assert_eq!(sample_translation(&sampler, 1.0), Some([10.0, 0.0, 0.0]));
        assert_eq!(sample_translation(&sampler, 1.5), Some([10.0, 0.0, 0.0]));
        assert_eq!(sample_translation(&sampler, 2.0), Some([20.0, 0.0, 0.0]));
        assert_eq!(sample_translation(&sampler, 50.0), Some([20.0, 0.0, 0.0]));
    }

    #[test]
    fn sampler_cubic_hermite_zero_and_out_tangent_cases() {
        // Two keys, values 0 -> 2 on X, zero tangents: the Hermite
        // midpoint is smoothstep(0.5) * (v0 + v1) = 1.0.
        let zero_tangents = translation_sampler(
            vec![0.0, 1.0],
            Interpolation::CubicSpline,
            vec![
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0], // key0 in/val/out
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [0.0, 0.0, 0.0], // key1 in/val/out
            ],
        );
        let mid = sample_translation(&zero_tangents, 0.5).expect("cubic midpoint");
        assert!((mid[0] - 1.0).abs() < 1e-6, "cubic midpoint {mid:?} != 1.0");
        assert_eq!(
            sample_translation(&zero_tangents, 0.0),
            Some([0.0, 0.0, 0.0])
        );
        assert_eq!(
            sample_translation(&zero_tangents, 1.0),
            Some([2.0, 0.0, 0.0])
        );
        assert_eq!(
            sample_translation(&zero_tangents, -3.0),
            Some([0.0, 0.0, 0.0])
        );
        assert_eq!(
            sample_translation(&zero_tangents, 9.0),
            Some([2.0, 0.0, 0.0])
        );

        // Out-tangent of key0 = 2 (per second), dt = 1, u = 0.5:
        // h10(0.5) = 0.125, so x = 0.5*0 + 1*0.125*2 + 0.5*2 + 0 = 1.25.
        let out_tangent = translation_sampler(
            vec![0.0, 1.0],
            Interpolation::CubicSpline,
            vec![
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ],
        );
        let mid = sample_translation(&out_tangent, 0.5).expect("cubic out-tangent midpoint");
        assert!(
            (mid[0] - 1.25).abs() < 1e-6,
            "cubic out-tangent midpoint {mid:?} != 1.25"
        );
    }

    #[test]
    fn sampler_rotation_slerp_step_and_cubic() {
        let s45 = core::f32::consts::FRAC_1_SQRT_2;
        // LINEAR: identity -> 180 deg about X; midpoint is 90 deg
        // about X: (sin45, 0, 0, cos45).
        let linear = AnimSampler {
            times: vec![0.0, 1.0],
            interpolation: Interpolation::Linear,
            outputs: AnimOutputs::Rotation(vec![[0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0]]),
        };
        let mid = sample_rotation(&linear, 0.5).expect("slerp midpoint");
        assert!((mid[0] - s45).abs() < 1e-5, "slerp mid x {mid:?}");
        assert!(
            mid[1].abs() < 1e-6 && mid[2].abs() < 1e-6,
            "slerp mid yz {mid:?}"
        );
        assert!((mid[3] - s45).abs() < 1e-5, "slerp mid w {mid:?}");
        assert_eq!(sample_rotation(&linear, 0.0), Some([0.0, 0.0, 0.0, 1.0]));

        // STEP holds the key verbatim.
        let step = AnimSampler {
            interpolation: Interpolation::Step,
            ..linear.clone()
        };
        assert_eq!(sample_rotation(&step, 0.9), Some([0.0, 0.0, 0.0, 1.0]));
        assert_eq!(sample_rotation(&step, 1.0), Some([1.0, 0.0, 0.0, 0.0]));

        // CUBICSPLINE: Hermite then normalize. Values (0,0,0,2) ->
        // (0,0,0,4) with zero tangents give (0,0,0,3) at the
        // midpoint, normalized to identity.
        let cubic = AnimSampler {
            times: vec![0.0, 1.0],
            interpolation: Interpolation::CubicSpline,
            outputs: AnimOutputs::Rotation(vec![
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 2.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 4.0],
                [0.0, 0.0, 0.0, 0.0],
            ]),
        };
        let mid = sample_rotation(&cubic, 0.5).expect("cubic rotation midpoint");
        assert!(
            (mid[3] - 1.0).abs() < 1e-6,
            "cubic rotation normalized {mid:?}"
        );

        // All-zero cubic values normalize to zero length -> None.
        let zero = AnimSampler {
            outputs: AnimOutputs::Rotation(vec![[0.0; 4]; 6]),
            ..cubic.clone()
        };
        assert_eq!(sample_rotation(&zero, 0.5), None);
    }

    #[test]
    fn sampler_weights_linear_step_cubic() {
        let linear = AnimSampler {
            times: vec![0.0, 2.0],
            interpolation: Interpolation::Linear,
            outputs: AnimOutputs::Weights(vec![0.0, 10.0, 2.0, 20.0]),
        };
        assert_eq!(sample_weights(&linear, 1.0), Some(vec![1.0, 15.0]));
        let step = AnimSampler {
            interpolation: Interpolation::Step,
            ..linear.clone()
        };
        assert_eq!(sample_weights(&step, 1.5), Some(vec![0.0, 10.0]));
        assert_eq!(sample_weights(&step, 2.0), Some(vec![2.0, 20.0]));
        // Cubic, 2 components/key, zero tangents: midpoint averages.
        let cubic = AnimSampler {
            times: vec![0.0, 1.0],
            interpolation: Interpolation::CubicSpline,
            outputs: AnimOutputs::Weights(vec![
                0.0, 0.0, 0.0, 10.0, 0.0, 0.0, // key0 in/val/out
                0.0, 0.0, 2.0, 20.0, 0.0, 0.0, // key1 in/val/out
            ]),
        };
        assert_eq!(sample_weights(&cubic, 0.5), Some(vec![1.0, 15.0]));
    }

    #[test]
    fn samplers_reject_variant_and_count_mismatches() {
        let rotation_sampler = AnimSampler {
            times: vec![0.0, 1.0],
            interpolation: Interpolation::Linear,
            outputs: AnimOutputs::Rotation(vec![[0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0]]),
        };
        // Wrong outputs variant for the requested sampler shape.
        assert_eq!(sample_translation(&rotation_sampler, 0.5), None);
        assert_eq!(sample_scale(&rotation_sampler, 0.5), None);
        assert_eq!(sample_weights(&rotation_sampler, 0.5), None);
        let translation = translation_sampler(
            vec![0.0, 1.0],
            Interpolation::Linear,
            vec![[0.0; 3], [1.0; 3]],
        );
        assert_eq!(sample_rotation(&translation, 0.5), None);

        // Count mismatch: 2 times but 1 output.
        let short = translation_sampler(vec![0.0, 1.0], Interpolation::Linear, vec![[0.0; 3]]);
        assert_eq!(sample_translation(&short, 0.5), None);
        // Cubic count mismatch: 2 times need 6 outputs, got 2.
        let short_cubic = translation_sampler(
            vec![0.0, 1.0],
            Interpolation::CubicSpline,
            vec![[0.0; 3], [1.0; 3]],
        );
        assert_eq!(sample_translation(&short_cubic, 0.5), None);
        // Weights count not a multiple of the key count.
        let weights = AnimSampler {
            times: vec![0.0, 1.0],
            interpolation: Interpolation::Linear,
            outputs: AnimOutputs::Weights(vec![1.0, 2.0, 3.0]),
        };
        assert_eq!(sample_weights(&weights, 0.5), None);
        // Scale sampling works on a Scale variant (same shape).
        let scale_sampler = AnimSampler {
            times: vec![0.0, 1.0],
            interpolation: Interpolation::Linear,
            outputs: AnimOutputs::Scale(vec![[1.0; 3], [3.0; 3]]),
        };
        assert_eq!(sample_scale(&scale_sampler, 0.5), Some([2.0, 2.0, 2.0]));
    }

    #[test]
    fn skin_matrices_identity_at_bind_and_track_joint_motion() {
        let (scene, skin) = skin_test_scene();
        let locals: Vec<Mat4> = scene.nodes.iter().map(node_local_matrix).collect();

        // Bind pose + identity mesh world: world * IBM == I.
        let mats = skin_matrices(&scene, &skin, &locals, Mat4::IDENTITY);
        assert_eq!(mats.len(), 1);
        assert_mat_near(mats[0], Mat4::IDENTITY, 1e-6, "bind-pose skin matrix");

        // Joint local moves +1y (3 -> 4): skin becomes T(0,1,0).
        let mut moved = locals.clone();
        moved[1] = Mat4::from_translation(Vec3::new(0.0, 4.0, 0.0));
        let mats = skin_matrices(&scene, &skin, &moved, Mat4::IDENTITY);
        assert_mat_near(
            mats[0],
            Mat4::from_translation(Vec3::new(0.0, 1.0, 0.0)),
            1e-6,
            "joint moved +1y skin matrix",
        );
        assert_vec3_near(
            mats[0].transform_point3(Vec3::ZERO),
            [0.0, 1.0, 0.0],
            1e-6,
            "joint moved +1y origin",
        );

        // Mesh-node world factor: bind pose with mesh_world
        // T(10,0,0) leaves only its inverse, T(-10,0,0).
        let mats = skin_matrices(
            &scene,
            &skin,
            &locals,
            Mat4::from_translation(Vec3::new(10.0, 0.0, 0.0)),
        );
        assert_mat_near(
            mats[0],
            Mat4::from_translation(Vec3::new(-10.0, 0.0, 0.0)),
            1e-6,
            "mesh-world inverse factor",
        );
    }

    #[test]
    fn skin_matrices_fallbacks_for_missing_ibm_oob_joint_and_singular_world() {
        let (scene, _skin) = skin_test_scene();
        // No IBM entries at all + out-of-range and in-range joints,
        // empty pose locals: identity world * identity IBM == I.
        let skin = SkinData {
            name: String::new(),
            joints: vec![99, 0],
            inverse_bind_matrices: Vec::new(),
            skeleton: None,
        };
        let mats = skin_matrices(&scene, &skin, &[], Mat4::IDENTITY);
        assert_eq!(mats.len(), 2);
        assert_mat_near(mats[0], Mat4::IDENTITY, 1e-6, "oob joint fallback");
        assert_mat_near(mats[1], Mat4::IDENTITY, 1e-6, "missing IBM fallback");

        // Singular mesh world: documented identity-inverse fallback,
        // so the bind pose still cancels to identity.
        let (scene2, skin2) = skin_test_scene();
        let locals: Vec<Mat4> = scene2.nodes.iter().map(node_local_matrix).collect();
        let mats = skin_matrices(&scene2, &skin2, &locals, Mat4::ZERO);
        assert_mat_near(
            mats[0],
            Mat4::IDENTITY,
            1e-6,
            "singular mesh world fallback",
        );
    }
}
