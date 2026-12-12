//! Distance + field-of-view perception over plain positions.
//!
//! [`visible_to`] answers one target; [`perceive`] filters a caller-supplied
//! `(id, position)` list and returns the visible ids sorted by distance
//! (ties broken by id), so results are reproducible regardless of input
//! order.

use crate::is_finite_vec;
use dabi_math::Vec3;

/// An observer's position and facing direction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Observer {
    /// Observer position in world space.
    pub position: Vec3,
    /// Facing direction (need not be normalized; see [`visible_to`] for the
    /// zero-length fallback).
    pub forward: Vec3,
}

impl Observer {
    /// Creates an observer at `position` facing `forward`.
    #[must_use]
    pub const fn new(position: Vec3, forward: Vec3) -> Self {
        Self { position, forward }
    }
}

/// Perception range limits for [`perceive`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PerceptionParams {
    /// Maximum sight distance (inclusive boundary). Negative or non-finite
    /// values see nothing.
    pub view_distance: f32,
    /// Cosine of half the field-of-view angle: a target is in-cone when the
    /// cosine of its angle from `forward` is `>=` this value. Callers
    /// compute it as `(half_fov_radians).cos()` — e.g. a 90-degree total
    /// FOV gives `0.7071`. Values are clamped to `[-1.0, 1.0]` (see
    /// [`visible_to`]); `1.0` means dead-ahead only, `-1.0` means all
    /// directions.
    pub cos_half_fov: f32,
}

impl PerceptionParams {
    /// Creates params from a view distance and a cosine-of-half-FOV.
    #[must_use]
    pub const fn new(view_distance: f32, cos_half_fov: f32) -> Self {
        Self {
            view_distance,
            cos_half_fov,
        }
    }
}

/// True when `target_pos` is within `view_distance` of `observer_pos` and
/// within the field-of-view cone around `observer_forward`.
///
/// * Distance boundary is inclusive: `distance == view_distance` is visible.
/// * Angle boundary is inclusive: the target's direction cosine must be
///   `>= cos_fov_half` (clamped into `[-1.0, 1.0]` before comparison).
/// * A zero-length (or non-finite) `observer_forward` cannot define a cone,
///   so the test degrades to distance-only: everything in range is visible.
/// * A target exactly at `observer_pos` is visible when in range (its
///   direction is undefined, but it is *here*).
/// * Non-finite positions, a non-finite or negative `view_distance`, or a
///   non-finite `cos_fov_half` see nothing.
#[must_use]
pub fn visible_to(
    observer_pos: Vec3,
    observer_forward: Vec3,
    target_pos: Vec3,
    view_distance: f32,
    cos_fov_half: f32,
) -> bool {
    if !is_finite_vec(observer_pos)
        || !is_finite_vec(target_pos)
        || !view_distance.is_finite()
        || view_distance < 0.0
        || !cos_fov_half.is_finite()
    {
        return false;
    }
    let offset = target_pos - observer_pos;
    let distance_squared = offset.length_squared();
    if !distance_squared.is_finite() || distance_squared > view_distance * view_distance {
        return false;
    }
    if distance_squared == 0.0 {
        return true;
    }
    // Degenerate forward: distance-only fallback (documented above).
    if !is_finite_vec(observer_forward) || observer_forward.length_squared() == 0.0 {
        return true;
    }
    let forward_length = observer_forward.length();
    let distance = distance_squared.sqrt();
    if !forward_length.is_finite() || forward_length == 0.0 || !distance.is_finite() {
        return true;
    }
    let cos_threshold = cos_fov_half.clamp(-1.0, 1.0);
    let dot = observer_forward.dot(offset);
    let cos_angle = dot / (forward_length * distance);
    cos_angle >= cos_threshold
}

/// Returns the ids from `targets` visible to `observer` under `params`,
/// sorted by distance ascending with ties broken by id ascending.
///
/// The sort is total (`f32::total_cmp` on squared distance), so equal-distance
/// targets always appear in id order and the output is independent of input
/// order. Each input entry is evaluated independently: duplicate ids in the
/// input are preserved in the output (callers are expected to pass unique
/// ids). Visibility follows [`visible_to`] exactly.
#[must_use]
pub fn perceive(
    observer: Observer,
    targets: &[(u32, Vec3)],
    params: &PerceptionParams,
) -> Vec<u32> {
    let mut seen: Vec<(f32, u32)> = targets
        .iter()
        .filter(|(_, pos)| {
            visible_to(
                observer.position,
                observer.forward,
                *pos,
                params.view_distance,
                params.cos_half_fov,
            )
        })
        .map(|(id, pos)| ((*pos - observer.position).length_squared(), *id))
        .collect();
    seen.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    seen.into_iter().map(|(_, id)| id).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const ORIGIN: Vec3 = Vec3::ZERO;

    #[test]
    fn target_in_front_inside_range_is_visible() {
        assert!(visible_to(
            ORIGIN,
            Vec3::X,
            Vec3::new(5.0, 0.0, 0.0),
            10.0,
            0.5
        ));
    }

    #[test]
    fn target_behind_observer_is_not_visible() {
        assert!(!visible_to(
            ORIGIN,
            Vec3::X,
            Vec3::new(-5.0, 0.0, 0.0),
            10.0,
            0.5
        ));
    }

    #[test]
    fn distance_boundary_is_inclusive_and_beyond_is_not() {
        assert!(visible_to(
            ORIGIN,
            Vec3::X,
            Vec3::new(10.0, 0.0, 0.0),
            10.0,
            0.5
        ));
        assert!(!visible_to(
            ORIGIN,
            Vec3::X,
            Vec3::new(11.0, 0.0, 0.0),
            10.0,
            0.5
        ));
    }

    #[test]
    fn angle_boundary_is_inclusive() {
        // Perpendicular target: direction cosine exactly 0.
        assert!(visible_to(
            ORIGIN,
            Vec3::X,
            Vec3::new(0.0, 5.0, 0.0),
            10.0,
            0.0
        ));
        assert!(!visible_to(
            ORIGIN,
            Vec3::X,
            Vec3::new(0.0, 5.0, 0.0),
            10.0,
            0.001
        ));
        // Dead ahead against cos == 1.0.
        assert!(visible_to(
            ORIGIN,
            Vec3::X,
            Vec3::new(5.0, 0.0, 0.0),
            10.0,
            1.0
        ));
    }

    #[test]
    fn zero_forward_falls_back_to_distance_only() {
        assert!(visible_to(
            ORIGIN,
            Vec3::ZERO,
            Vec3::new(-5.0, 0.0, 0.0),
            10.0,
            1.0
        ));
        assert!(!visible_to(
            ORIGIN,
            Vec3::ZERO,
            Vec3::new(-50.0, 0.0, 0.0),
            10.0,
            1.0
        ));
    }

    #[test]
    fn forward_magnitude_does_not_matter() {
        assert!(visible_to(
            ORIGIN,
            Vec3::new(10.0, 0.0, 0.0),
            Vec3::new(5.0, 0.0, 0.0),
            10.0,
            0.5
        ));
        assert!(!visible_to(
            ORIGIN,
            Vec3::new(0.01, 0.0, 0.0),
            Vec3::new(-5.0, 0.0, 0.0),
            10.0,
            0.5
        ));
    }

    #[test]
    fn target_at_observer_position_is_visible() {
        assert!(visible_to(ORIGIN, Vec3::X, ORIGIN, 10.0, 1.0));
    }

    #[test]
    fn invalid_inputs_see_nothing() {
        assert!(!visible_to(
            ORIGIN,
            Vec3::X,
            Vec3::new(5.0, 0.0, 0.0),
            -1.0,
            0.5
        ));
        assert!(!visible_to(
            ORIGIN,
            Vec3::X,
            Vec3::new(5.0, 0.0, 0.0),
            f32::NAN,
            0.5
        ));
        assert!(!visible_to(
            ORIGIN,
            Vec3::X,
            Vec3::new(5.0, 0.0, 0.0),
            10.0,
            f32::NAN
        ));
        assert!(!visible_to(
            ORIGIN,
            Vec3::X,
            Vec3::splat(f32::INFINITY),
            10.0,
            0.5
        ));
    }

    #[test]
    fn cos_threshold_is_clamped() {
        // cos 2.0 clamps to 1.0: dead ahead passes, off-axis fails.
        assert!(visible_to(
            ORIGIN,
            Vec3::X,
            Vec3::new(5.0, 0.0, 0.0),
            10.0,
            2.0
        ));
        assert!(!visible_to(
            ORIGIN,
            Vec3::X,
            Vec3::new(5.0, 5.0, 0.0),
            10.0,
            2.0
        ));
        // cos -2.0 clamps to -1.0: even behind passes.
        assert!(visible_to(
            ORIGIN,
            Vec3::X,
            Vec3::new(-5.0, 0.0, 0.0),
            10.0,
            -2.0
        ));
    }

    #[test]
    fn perceive_filters_and_sorts_by_distance_then_id() {
        let observer = Observer::new(ORIGIN, Vec3::X);
        let params = PerceptionParams::new(10.0, -1.0);
        let targets = [
            (9_u32, Vec3::new(2.0, 0.0, 0.0)),
            (3_u32, Vec3::new(0.0, 2.0, 0.0)),
            (5_u32, Vec3::new(1.0, 0.0, 0.0)),
            (8_u32, Vec3::new(50.0, 0.0, 0.0)),
        ];
        // Distances: id5=1, id3=2, id9=2 (tie -> id order), id8 out of range.
        assert_eq!(perceive(observer, &targets, &params), vec![5, 3, 9]);
    }

    #[test]
    fn perceive_respects_fov_and_is_input_order_independent() {
        let observer = Observer::new(ORIGIN, Vec3::X);
        let params = PerceptionParams::new(10.0, 0.5);
        let targets = [
            (1_u32, Vec3::new(3.0, 0.0, 0.0)),
            (2_u32, Vec3::new(-3.0, 0.0, 0.0)),
            (3_u32, Vec3::new(1.0, 0.0, 0.0)),
        ];
        let reversed = [targets[2], targets[1], targets[0]];
        assert_eq!(perceive(observer, &targets, &params), vec![3, 1]);
        assert_eq!(
            perceive(observer, &targets, &params),
            perceive(observer, &reversed, &params)
        );
    }

    #[test]
    fn perceive_with_invalid_params_sees_nothing() {
        let observer = Observer::new(ORIGIN, Vec3::X);
        let params = PerceptionParams::new(-1.0, 0.5);
        assert_eq!(
            perceive(observer, &[(1, Vec3::X)], &params),
            Vec::<u32>::new()
        );
        assert_eq!(
            perceive(observer, &[], &PerceptionParams::new(10.0, 0.5)),
            Vec::<u32>::new()
        );
    }
}
