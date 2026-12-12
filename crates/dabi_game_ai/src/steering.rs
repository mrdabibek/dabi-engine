//! Steering behaviours as pure `Vec3` math.
//!
//! Every behaviour returns a *desired velocity* (not a force); [`integrate`]
//! turns a desired velocity into the next `(position, velocity)` under
//! `max_force` / `max_speed` clamps. [`Steering`] bundles those limits so
//! callers can keep one limits handle per agent, while the free functions
//! take limits explicitly. All functions are pure except [`wander`], whose
//! only effect is advancing the caller-owned [`WanderState`].
//!
//! Guard semantics (uniform across this module): a non-finite or
//! non-positive speed limit yields a zero desired velocity; non-finite
//! input vectors yield zero desired velocity (never `NaN` propagation).
//! [`integrate`] instead leaves the `(position, velocity)` state unchanged
//! on invalid input — see its docs.

use crate::is_finite_vec;
use dabi_math::Vec3;
use std::f32::consts::TAU;

/// Seeded deterministic RNG state for [`wander`].
///
/// Handwritten xorshift32 (the same generator family as
/// `dabi_net`'s packet-simulation RNG): `x ^= x<<13; x ^= x>>17; x ^= x<<5`.
/// Seed `0` is remapped to `0x9E37_79B9` because xorshift is stuck at zero.
/// The state is caller-owned — pass the same seed sequence in and wander
/// outputs reproduce bit-for-bit; different seeds diverge.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WanderState {
    state: u32,
}

impl WanderState {
    /// New state for `seed` (`0` maps to the golden-gamma constant
    /// `0x9E37_79B9`, documented on the type).
    #[must_use]
    pub const fn new(seed: u32) -> Self {
        Self {
            state: if seed == 0 { 0x9E37_79B9 } else { seed },
        }
    }

    /// The current raw state (the value the next draw starts from).
    #[must_use]
    pub const fn state(&self) -> u32 {
        self.state
    }

    /// Next 32-bit xorshift32 output; also advances the state.
    pub fn next_u32(&mut self) -> u32 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.state = x;
        x
    }

    /// Next draw in `[0.0, 1.0)`, from the top 24 bits of [`Self::next_u32`].
    #[allow(
        clippy::cast_precision_loss,
        reason = "24-bit integers are exact in f32"
    )]
    fn next_unit(&mut self) -> f32 {
        ((self.next_u32() >> 8) as f32) * (1.0 / 16_777_216.0)
    }
}

/// Limits-carrying steering handle: `max_speed` caps every desired velocity
/// and the integrated velocity; `max_force` caps acceleration in
/// [`Steering::integrate`]. Non-finite or non-positive limits behave as
/// zero (see the module guard semantics).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Steering {
    /// Maximum desired / integrated speed, in meters per second.
    pub max_speed: f32,
    /// Maximum acceleration applied by [`Steering::integrate`], in
    /// meters per second squared.
    pub max_force: f32,
}

impl Steering {
    /// Creates a steering handle with the given limits.
    #[must_use]
    pub const fn new(max_speed: f32, max_force: f32) -> Self {
        Self {
            max_speed,
            max_force,
        }
    }

    /// Desired velocity straight at `target` at [`Self::max_speed`]; zero
    /// when already there. See [`seek`].
    #[must_use]
    pub fn seek(&self, pos: Vec3, target: Vec3) -> Vec3 {
        seek(pos, target, self.max_speed)
    }

    /// Desired velocity directly away from `threat` at [`Self::max_speed`].
    /// See [`flee`].
    #[must_use]
    pub fn flee(&self, pos: Vec3, threat: Vec3) -> Vec3 {
        flee(pos, threat, self.max_speed)
    }

    /// Desired velocity toward `target`, slowing linearly inside
    /// `slow_radius`. See [`arrive`].
    #[must_use]
    pub fn arrive(&self, pos: Vec3, target: Vec3, slow_radius: f32) -> Vec3 {
        arrive(pos, target, self.max_speed, slow_radius)
    }

    /// Desired velocity away from `neighbors` within `radius`. See
    /// [`separation`].
    #[must_use]
    pub fn separation(&self, pos: Vec3, neighbors: &[Vec3], radius: f32) -> Vec3 {
        separation(pos, neighbors, radius, self.max_speed)
    }

    /// Desired velocity toward the target's predicted position. See
    /// [`pursuit`].
    #[must_use]
    pub fn pursuit(&self, pos: Vec3, target_pos: Vec3, target_vel: Vec3) -> Vec3 {
        pursuit(pos, self.max_speed, target_pos, target_vel)
    }

    /// Planar wander around `heading`, advancing `state` by one draw. See
    /// [`wander`].
    #[must_use]
    pub fn wander(&self, heading: Vec3, state: &mut WanderState) -> Vec3 {
        wander(heading, self.max_speed, state)
    }

    /// One clamped integration step under this handle's limits. See
    /// [`integrate`].
    #[must_use]
    pub fn integrate(&self, pos: Vec3, vel: Vec3, desired: Vec3, dt: f32) -> (Vec3, Vec3) {
        integrate(pos, vel, desired, dt, self.max_force, self.max_speed)
    }
}

/// Desired velocity from `pos` straight toward `target` at `max_speed`.
///
/// Zero when `pos == target`, when `max_speed` is non-finite or `<= 0`, or
/// when either position is non-finite.
#[must_use]
pub fn seek(pos: Vec3, target: Vec3, max_speed: f32) -> Vec3 {
    velocity_towards(target - pos, sanitized_speed(max_speed))
}

/// Desired velocity from `pos` directly away from `threat` at `max_speed`.
///
/// Zero when `pos == threat`, when `max_speed` is non-finite or `<= 0`, or
/// when either position is non-finite.
#[must_use]
pub fn flee(pos: Vec3, threat: Vec3, max_speed: f32) -> Vec3 {
    velocity_towards(pos - threat, sanitized_speed(max_speed))
}

/// Desired velocity toward `target` that slows down inside `slow_radius`:
/// at or beyond `slow_radius` the speed is `max_speed`; inside, the speed
/// scales linearly as `max_speed * (distance / slow_radius)`, reaching zero
/// at the target. A non-finite or non-positive `slow_radius` disables the
/// slowdown (pure [`seek`] behaviour).
///
/// Boundary: `distance == slow_radius` yields full `max_speed`.
#[must_use]
pub fn arrive(pos: Vec3, target: Vec3, max_speed: f32, slow_radius: f32) -> Vec3 {
    let speed = sanitized_speed(max_speed);
    let offset = target - pos;
    if speed == 0.0 || !is_finite_vec(offset) {
        return Vec3::ZERO;
    }
    let distance_squared = offset.length_squared();
    if !distance_squared.is_finite() || distance_squared == 0.0 {
        return Vec3::ZERO;
    }
    let distance = distance_squared.sqrt();
    let velocity_speed = if slow_radius.is_finite() && slow_radius > 0.0 && distance < slow_radius {
        speed * (distance / slow_radius)
    } else {
        speed
    };
    velocity_towards(offset, velocity_speed)
}

/// Desired velocity pushing `pos` away from every neighbor in `neighbors`
/// that is closer than `radius`.
///
/// Each in-range neighbor contributes a unit push away from itself weighted
/// by `(radius - distance) / radius` (closer neighbours push harder); the
/// summed direction, normalized, at `max_speed` is the result. Details:
///
/// * A neighbor at exactly `radius` contributes zero weight (boundary is
///   excluded by the strict `<`, which agrees with the zero weight).
/// * A coincident neighbor (`distance == 0`) is skipped — it has no push
///   direction. Non-finite neighbors are skipped too.
/// * Opposing neighbours can cancel exactly; a zero sum yields zero.
/// * `radius <= 0` or non-finite, or an invalid `max_speed`, yields zero.
#[must_use]
pub fn separation(pos: Vec3, neighbors: &[Vec3], radius: f32, max_speed: f32) -> Vec3 {
    let speed = sanitized_speed(max_speed);
    if speed == 0.0 || !is_finite_vec(pos) || !radius.is_finite() || radius <= 0.0 {
        return Vec3::ZERO;
    }
    let mut sum = Vec3::ZERO;
    for neighbor in neighbors {
        if !is_finite_vec(*neighbor) {
            continue;
        }
        let offset = pos - *neighbor;
        let distance_squared = offset.length_squared();
        if !distance_squared.is_finite() || distance_squared == 0.0 {
            continue;
        }
        let distance = distance_squared.sqrt();
        if distance < radius {
            let weight = (radius - distance) / radius;
            sum += (offset / distance) * weight;
        }
    }
    velocity_towards(sum, speed)
}

/// Desired velocity toward a moving target's predicted position.
///
/// The prediction is `target_pos + target_vel * t` with
/// `t = distance(pos, target_pos) / max_speed` (the pursuer's time-to-reach
/// at full speed), clamped to be non-negative and finite. A non-finite
/// `target_vel` is treated as zero velocity (straight seek of the current
/// position). No arbitrary horizon cap is applied in v1 — with a valid
/// finite speed the formula above is the whole contract.
#[must_use]
pub fn pursuit(pos: Vec3, max_speed: f32, target_pos: Vec3, target_vel: Vec3) -> Vec3 {
    let speed = sanitized_speed(max_speed);
    if speed == 0.0 || !is_finite_vec(pos) || !is_finite_vec(target_pos) {
        return Vec3::ZERO;
    }
    let to_target = target_pos - pos;
    let distance_squared = to_target.length_squared();
    let distance = if distance_squared.is_finite() {
        distance_squared.sqrt()
    } else {
        0.0
    };
    let mut t = distance / speed;
    if !t.is_finite() || t < 0.0 {
        t = 0.0;
    }
    let effective_vel = if is_finite_vec(target_vel) {
        target_vel
    } else {
        Vec3::ZERO
    };
    seek(pos, target_pos + effective_vel * t, speed)
}

/// Planar (XZ) wander: a desired velocity at `max_speed` whose direction is
/// the current `heading` perturbed by one point on the unit circle around
/// it.
///
/// The heading is flattened to the XZ plane and normalized; a zero-length
/// or non-finite flattened heading falls back to `-Z` (the engine forward).
/// One draw is consumed from `state` per call — unconditionally, even when
/// `max_speed` is invalid and zero is returned — so sequences stay aligned
/// regardless of caller speed changes. The candidate direction is
/// `heading_unit + (cos(angle), 0, sin(angle))` with
/// `angle = next_unit * 2π`, normalized; if that sum degenerates (near
/// zero), the unperturbed heading is returned at `max_speed`.
#[must_use]
pub fn wander(heading: Vec3, max_speed: f32, state: &mut WanderState) -> Vec3 {
    let unit = state.next_unit();
    let speed = sanitized_speed(max_speed);
    if speed == 0.0 {
        return Vec3::ZERO;
    }
    let flat = Vec3::new(heading.x, 0.0, heading.z);
    let forward = if is_finite_vec(flat) && flat.length_squared() > 0.0 {
        let flat_length = flat.length();
        if flat_length.is_finite() && flat_length > 0.0 {
            flat / flat_length
        } else {
            Vec3::NEG_Z
        }
    } else {
        Vec3::NEG_Z
    };
    let angle = unit * TAU;
    let displacement = Vec3::new(angle.cos(), 0.0, angle.sin());
    let candidate = forward + displacement;
    let candidate_squared = candidate.length_squared();
    if !candidate_squared.is_finite() || candidate_squared < 1e-12 {
        return forward * speed;
    }
    let candidate_length = candidate_squared.sqrt();
    (candidate / candidate_length) * speed
}

/// One integration step: accelerate `vel` toward `desired`, clamp, advance.
///
/// Semantics, in order:
///
/// 1. Guards: if `dt` is non-finite or `<= 0.0`, or any of `pos` / `vel` /
///    `desired` is non-finite, the state is returned unchanged `(pos, vel)`.
/// 2. Force: `force = desired - vel`, its length clamped to `max_force`
///    (a non-finite or non-positive `max_force` clamps to zero force, so
///    velocity is unchanged by this step apart from the speed clamp).
/// 3. `vel += force * dt`, then the new velocity's length is clamped to
///    `max_speed` (non-finite / non-positive clamps to zero velocity).
/// 4. `pos += vel * dt` using the clamped velocity.
///
/// Returns `(new_pos, new_vel)`.
#[must_use]
pub fn integrate(
    pos: Vec3,
    vel: Vec3,
    desired: Vec3,
    dt: f32,
    max_force: f32,
    max_speed: f32,
) -> (Vec3, Vec3) {
    if !dt.is_finite()
        || dt <= 0.0
        || !is_finite_vec(pos)
        || !is_finite_vec(vel)
        || !is_finite_vec(desired)
    {
        return (pos, vel);
    }

    let max_force = sanitized_limit(max_force);
    let mut force = desired - vel;
    let force_squared = force.length_squared();
    if !force_squared.is_finite() {
        return (pos, vel);
    }
    let force_length = force_squared.sqrt();
    if force_length > max_force && force_length > 0.0 {
        force = (force / force_length) * max_force;
    }

    let mut new_vel = vel + force * dt;
    if !is_finite_vec(new_vel) {
        return (pos, vel);
    }
    let speed_limit = sanitized_limit(max_speed);
    let vel_squared = new_vel.length_squared();
    if !vel_squared.is_finite() {
        return (pos, Vec3::ZERO);
    }
    let vel_length = vel_squared.sqrt();
    if vel_length > speed_limit && vel_length > 0.0 {
        new_vel = (new_vel / vel_length) * speed_limit;
    }

    (pos + new_vel * dt, new_vel)
}

/// A speed limit: the value itself when finite and positive, else zero.
fn sanitized_speed(max_speed: f32) -> f32 {
    sanitized_limit(max_speed)
}

/// A non-negative limit: the value itself when finite and positive, else
/// zero (never negative, never non-finite).
fn sanitized_limit(limit: f32) -> f32 {
    if limit.is_finite() && limit > 0.0 {
        limit
    } else {
        0.0
    }
}

/// `offset` normalized times `speed`; zero for a zero / non-finite offset
/// or a zero speed.
fn velocity_towards(offset: Vec3, speed: f32) -> Vec3 {
    if speed == 0.0 || !is_finite_vec(offset) {
        return Vec3::ZERO;
    }
    let length_squared = offset.length_squared();
    if !length_squared.is_finite() || length_squared == 0.0 {
        return Vec3::ZERO;
    }
    (offset / length_squared.sqrt()) * speed
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f32 = 1e-5;

    fn assert_vec_near(actual: Vec3, expected: Vec3, what: &str) {
        let diff = (actual - expected).length();
        assert!(
            diff <= EPS,
            "{what}: actual {actual:?}, expected {expected:?}, |diff| {diff} > {EPS}"
        );
    }

    fn assert_f32_near(actual: f32, expected: f32, what: &str) {
        let diff = (actual - expected).abs();
        assert!(
            diff <= EPS,
            "{what}: actual {actual}, expected {expected}, |diff| {diff} > {EPS}"
        );
    }

    #[test]
    fn seek_points_at_target_at_max_speed() {
        let desired = seek(Vec3::ZERO, Vec3::new(10.0, 0.0, 0.0), 5.0);
        assert_vec_near(desired, Vec3::new(5.0, 0.0, 0.0), "seek along +X");
        let diagonal = seek(Vec3::ZERO, Vec3::new(3.0, 0.0, 4.0), 10.0);
        assert_vec_near(diagonal, Vec3::new(6.0, 0.0, 8.0), "seek 3-4-5 diagonal");
        assert_f32_near(diagonal.length(), 10.0, "seek speed is max_speed");
    }

    #[test]
    fn seek_at_target_and_invalid_speed_are_zero() {
        assert_vec_near(
            seek(Vec3::ONE, Vec3::ONE, 5.0),
            Vec3::ZERO,
            "seek at target",
        );
        assert_vec_near(
            seek(Vec3::ZERO, Vec3::X, 0.0),
            Vec3::ZERO,
            "seek zero speed",
        );
        assert_vec_near(
            seek(Vec3::ZERO, Vec3::X, f32::NAN),
            Vec3::ZERO,
            "seek NaN speed",
        );
        assert_vec_near(
            seek(Vec3::ZERO, Vec3::splat(f32::INFINITY), 5.0),
            Vec3::ZERO,
            "seek non-finite target",
        );
    }

    #[test]
    fn flee_points_away_from_threat() {
        let desired = flee(Vec3::ZERO, Vec3::new(10.0, 0.0, 0.0), 5.0);
        assert_vec_near(desired, Vec3::new(-5.0, 0.0, 0.0), "flee along -X");
        assert_vec_near(
            flee(Vec3::ONE, Vec3::ONE, 5.0),
            Vec3::ZERO,
            "flee at threat position",
        );
    }

    #[test]
    fn arrive_slows_linearly_inside_radius_with_full_speed_at_boundary() {
        // Outside: full speed.
        assert_vec_near(
            arrive(Vec3::ZERO, Vec3::new(10.0, 0.0, 0.0), 10.0, 5.0),
            Vec3::new(10.0, 0.0, 0.0),
            "arrive outside slow radius",
        );
        // Boundary (distance == slow_radius): still full speed.
        assert_vec_near(
            arrive(Vec3::ZERO, Vec3::new(5.0, 0.0, 0.0), 10.0, 5.0),
            Vec3::new(10.0, 0.0, 0.0),
            "arrive at slow-radius boundary",
        );
        // Inside: half the radius -> half speed.
        assert_vec_near(
            arrive(Vec3::ZERO, Vec3::new(2.5, 0.0, 0.0), 10.0, 5.0),
            Vec3::new(5.0, 0.0, 0.0),
            "arrive halfway inside",
        );
        // At the target: zero.
        assert_vec_near(
            arrive(Vec3::ZERO, Vec3::ZERO, 10.0, 5.0),
            Vec3::ZERO,
            "arrive at target",
        );
    }

    #[test]
    fn arrive_invalid_slow_radius_behaves_like_seek() {
        assert_vec_near(
            arrive(Vec3::ZERO, Vec3::new(2.5, 0.0, 0.0), 10.0, 0.0),
            Vec3::new(10.0, 0.0, 0.0),
            "zero slow radius -> full speed",
        );
        assert_vec_near(
            arrive(Vec3::ZERO, Vec3::new(2.5, 0.0, 0.0), 10.0, f32::NAN),
            Vec3::new(10.0, 0.0, 0.0),
            "NaN slow radius -> full speed",
        );
    }

    #[test]
    fn separation_pushes_away_and_cancels_symmetrically() {
        // Single neighbor on +X: full-speed push along -X.
        assert_vec_near(
            separation(Vec3::ZERO, &[Vec3::new(2.0, 0.0, 0.0)], 4.0, 8.0),
            Vec3::new(-8.0, 0.0, 0.0),
            "single neighbor pushes away",
        );
        // Symmetric pair cancels exactly.
        assert_vec_near(
            separation(
                Vec3::ZERO,
                &[Vec3::new(1.0, 0.0, 0.0), Vec3::new(-1.0, 0.0, 0.0)],
                4.0,
                8.0,
            ),
            Vec3::ZERO,
            "symmetric neighbors cancel",
        );
    }

    #[test]
    fn separation_ignores_far_boundary_and_coincident_neighbors() {
        assert_vec_near(
            separation(Vec3::ZERO, &[Vec3::new(10.0, 0.0, 0.0)], 4.0, 8.0),
            Vec3::ZERO,
            "neighbor beyond radius",
        );
        assert_vec_near(
            separation(Vec3::ZERO, &[Vec3::new(4.0, 0.0, 0.0)], 4.0, 8.0),
            Vec3::ZERO,
            "neighbor exactly at radius has zero weight",
        );
        assert_vec_near(
            separation(Vec3::ZERO, &[Vec3::ZERO], 4.0, 8.0),
            Vec3::ZERO,
            "coincident neighbor has no direction",
        );
        assert_vec_near(
            separation(Vec3::ZERO, &[Vec3::X], 0.0, 8.0),
            Vec3::ZERO,
            "zero radius",
        );
        assert_vec_near(
            separation(Vec3::ZERO, &[], 4.0, 8.0),
            Vec3::ZERO,
            "no neighbors",
        );
    }

    #[test]
    fn pursuit_matches_closed_form_intercept_direction() {
        // distance = 50 (3-4-5), max_speed 10 -> t = 5 s.
        // target_vel (2,0,-2) -> predicted (30,0,40) + (10,0,-10) = (40,0,30).
        // Direction (0.8, 0, 0.6) at speed 10 -> (8, 0, 6).
        let desired = pursuit(
            Vec3::ZERO,
            10.0,
            Vec3::new(30.0, 0.0, 40.0),
            Vec3::new(2.0, 0.0, -2.0),
        );
        assert_vec_near(desired, Vec3::new(8.0, 0.0, 6.0), "pursuit intercept");
    }

    #[test]
    fn pursuit_of_stationary_target_is_seek() {
        assert_vec_near(
            pursuit(Vec3::ZERO, 5.0, Vec3::new(10.0, 0.0, 0.0), Vec3::ZERO),
            Vec3::new(5.0, 0.0, 0.0),
            "stationary pursuit",
        );
        assert_vec_near(
            pursuit(
                Vec3::ZERO,
                5.0,
                Vec3::new(10.0, 0.0, 0.0),
                Vec3::splat(f32::NAN),
            ),
            Vec3::new(5.0, 0.0, 0.0),
            "non-finite target velocity treated as zero",
        );
    }

    #[test]
    fn wander_is_deterministic_for_same_seed() {
        let mut a = WanderState::new(42);
        let mut b = WanderState::new(42);
        for _ in 0..8 {
            let va = wander(Vec3::NEG_Z, 3.0, &mut a);
            let vb = wander(Vec3::NEG_Z, 3.0, &mut b);
            assert_vec_near(va, vb, "same seed, same wander output");
            assert_f32_near(va.length(), 3.0, "wander runs at max_speed");
        }
    }

    #[test]
    fn wander_differs_for_different_seeds() {
        let mut a = WanderState::new(42);
        let mut b = WanderState::new(43);
        let mut any_differs = false;
        for _ in 0..8 {
            let va = wander(Vec3::NEG_Z, 3.0, &mut a);
            let vb = wander(Vec3::NEG_Z, 3.0, &mut b);
            if (va - vb).length() > EPS {
                any_differs = true;
            }
        }
        assert!(any_differs, "different seeds must diverge");
    }

    #[test]
    fn wander_seed_zero_remaps_and_matches_golden_seed() {
        assert_eq!(WanderState::new(0).state(), 0x9E37_79B9);
        let mut a = WanderState::new(0);
        let mut b = WanderState::new(0x9E37_79B9);
        for _ in 0..4 {
            assert_vec_near(
                wander(Vec3::X, 2.0, &mut a),
                wander(Vec3::X, 2.0, &mut b),
                "seed 0 == seed 0x9E3779B9 sequence",
            );
        }
    }

    #[test]
    fn wander_zero_heading_falls_back_to_forward_and_always_draws() {
        let mut state = WanderState::new(7);
        let before = state.state();
        let desired = wander(Vec3::ZERO, 4.0, &mut state);
        assert_f32_near(desired.length(), 4.0, "fallback heading still moves");
        assert_ne!(state.state(), before, "each call consumes one draw");
        let mut other = WanderState::new(7);
        assert_vec_near(
            wander(Vec3::ZERO, 4.0, &mut other),
            desired,
            "zero-heading fallback is deterministic",
        );
    }

    #[test]
    fn integrate_accelerates_and_advances() {
        // force = 10 <= max_force; vel 0 + 10*0.5 = 5 (== max_speed, no clamp).
        let (pos, vel) = integrate(
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::new(10.0, 0.0, 0.0),
            0.5,
            100.0,
            5.0,
        );
        assert_vec_near(vel, Vec3::new(5.0, 0.0, 0.0), "integrated velocity");
        assert_vec_near(pos, Vec3::new(2.5, 0.0, 0.0), "integrated position");
    }

    #[test]
    fn integrate_clamps_force_and_speed() {
        // Force clamp: desired 100 away, max_force 10, dt 1 -> vel 10.
        let (pos, vel) = integrate(
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::new(100.0, 0.0, 0.0),
            1.0,
            10.0,
            1000.0,
        );
        assert_vec_near(vel, Vec3::new(10.0, 0.0, 0.0), "force clamped");
        assert_vec_near(pos, Vec3::new(10.0, 0.0, 0.0), "force-clamp position");

        // Speed clamp: already at 100, desired 100, max_speed 5 -> vel 5.
        let (pos, vel) = integrate(
            Vec3::ZERO,
            Vec3::new(100.0, 0.0, 0.0),
            Vec3::new(100.0, 0.0, 0.0),
            0.1,
            1000.0,
            5.0,
        );
        assert_vec_near(vel, Vec3::new(5.0, 0.0, 0.0), "speed clamped");
        assert_vec_near(pos, Vec3::new(0.5, 0.0, 0.0), "speed-clamp position");
    }

    #[test]
    fn integrate_guards_leave_state_unchanged() {
        let pos = Vec3::new(1.0, 2.0, 3.0);
        let vel = Vec3::new(4.0, 0.0, 0.0);
        let desired = Vec3::new(10.0, 0.0, 0.0);
        for dt in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            let (p, v) = integrate(pos, vel, desired, dt, 100.0, 50.0);
            assert_vec_near(p, pos, "invalid dt keeps position");
            assert_vec_near(v, vel, "invalid dt keeps velocity");
        }
        let (p, v) = integrate(pos, vel, Vec3::splat(f32::NAN), 0.1, 100.0, 50.0);
        assert_vec_near(p, pos, "non-finite desired keeps position");
        assert_vec_near(v, vel, "non-finite desired keeps velocity");
    }

    #[test]
    fn integrate_zero_force_keeps_velocity_but_still_advances() {
        let (pos, vel) = integrate(
            Vec3::ZERO,
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(100.0, 0.0, 0.0),
            0.5,
            0.0,
            50.0,
        );
        assert_vec_near(vel, Vec3::new(2.0, 0.0, 0.0), "zero force, same velocity");
        assert_vec_near(pos, Vec3::new(1.0, 0.0, 0.0), "coasts at current velocity");
    }

    #[test]
    fn steering_handle_delegates_to_free_functions() {
        let agent = Steering::new(5.0, 20.0);
        assert_vec_near(
            agent.seek(Vec3::ZERO, Vec3::new(10.0, 0.0, 0.0)),
            Vec3::new(5.0, 0.0, 0.0),
            "handle seek",
        );
        let mut state = WanderState::new(3);
        let mut twin = WanderState::new(3);
        assert_vec_near(
            agent.wander(Vec3::NEG_Z, &mut state),
            wander(Vec3::NEG_Z, 5.0, &mut twin),
            "handle wander matches free wander",
        );
        let (pos, vel) = agent.integrate(Vec3::ZERO, Vec3::ZERO, Vec3::new(5.0, 0.0, 0.0), 0.5);
        assert_vec_near(vel, Vec3::new(2.5, 0.0, 0.0), "handle integrate velocity");
        assert_vec_near(pos, Vec3::new(1.25, 0.0, 0.0), "handle integrate position");
    }
}
