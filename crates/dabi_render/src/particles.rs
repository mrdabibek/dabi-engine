//! CPU particle system (v1): a caller-owned pool of [`Particle`]s
//! simulated on the CPU and rendered as camera-facing (billboarded)
//! sprite quads through the existing batched sprite path
//! ([`SpriteRenderer::draw_sprites`] / [`SpriteRenderer::render_sprites`]).
//!
//! Scope and semantics (v1, deliberately small):
//!
//! * Simulation is plain semi-implicit Euler on the caller's thread:
//!   `velocity += gravity * dt`, velocity is damped (see the `drag`
//!   field on [`ParticleSystem`] for the exponential model), then
//!   `position += velocity * dt` and `life -= dt`. Particles whose
//!   life runs out are removed with `swap_remove`, so **particle
//!   order is unstable across removals** (draw order changes).
//! * There are no size/colour curves: `size` is constant over a
//!   particle's life and its RGB tint is constant; only the tint
//!   *alpha* fades linearly with remaining life
//!   (`alpha *= life / max_life`, clamped to `0..=1`) at draw-build
//!   time.
//! * Emission ([`ParticleSystem::emit_burst`]) is deterministic for
//!   a given seed: a small private xorshift32 generator (same
//!   13/17/5 shift family and seed-0 remap as `dabi_net`'s
//!   `XorShift32`, reimplemented locally because `dabi_render` does
//!   not depend on `dabi_net`) drives the per-particle direction,
//!   speed, and lifetime jitter in a documented draw order.
//! * Rendering is billboards only: each particle becomes one
//!   [`SpriteDraw`] sampling the full texture (no atlas flipbook in
//!   v1), oriented by the caller-supplied camera right/up basis.
//! * Limitations: CPU simulation (no GPU compute), no per-particle
//!   rotation, no curves, the per-frame `Vec<SpriteDraw>` allocation
//!   in [`ParticleSystem::build_draws`], and the sprite batch's
//!   per-draw uniform-buffer upload (inherited from
//!   [`SpriteRenderer::draw_sprites`]).

use dabi_math::{Mat4, Vec3};

use crate::{RenderError, RenderedImage, SpriteDraw, SpriteRenderer, SpriteTexture};

/// One CPU-simulated particle.
///
/// All fields are public by design (v1 data bag): the caller
/// constructs a particle, hands it to
/// [`ParticleSystem::spawn`] (which validates it), and reads live
/// particles back through [`ParticleSystem::particles`]. A particle
/// is only guaranteed valid *inside* a system when it entered via
/// `spawn`/`emit_burst`; mutating a copy afterwards does not affect
/// the system. Fields are validated by `spawn` as documented there.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Particle {
    /// World-space position (meters, right-handed Y-up).
    pub position: [f32; 3],
    /// World-space velocity (meters/second).
    pub velocity: [f32; 3],
    /// Remaining life in seconds. Decremented by
    /// [`ParticleSystem::update`]; the particle is removed when it
    /// reaches `<= 0.0`. Must be `> 0.0` (and finite) at spawn.
    pub life: f32,
    /// Total lifetime in seconds the particle was spawned with;
    /// the draw-time alpha fade is `life / max_life`. Must be
    /// `> 0.0` (and finite) at spawn. A `life > max_life` particle
    /// is accepted; its fade ratio simply clamps to `1.0` until
    /// `life` decays to `max_life`.
    pub max_life: f32,
    /// Billboard quad edge length in world units (meters). Not
    /// scaled by remaining life in v1 (no size curves). Must be
    /// finite and `>= 0.0` at spawn (`0.0` is a degenerate,
    /// invisible quad that still counts as alive until it expires).
    pub size: f32,
    /// Linear-space RGBA tint multiplied with the sampled texel;
    /// the alpha component is additionally scaled by the linear
    /// life fade at draw-build time. Components must be finite at
    /// spawn; they are not otherwise clamped (values outside
    /// `0..=1` are the caller's HDR/negative-tint choice, exactly
    /// as with a sprite `tint`).
    pub color: [f32; 4],
}

/// A CPU particle pool plus the global acceleration/damping the
/// simulation applies to every particle.
///
/// Construct with [`ParticleSystem::new`] (Earth-like default
/// gravity `[0, -9.81, 0]`, no drag) or
/// [`ParticleSystem::with_gravity`], feed it with
/// [`ParticleSystem::spawn`] / [`ParticleSystem::emit_burst`],
/// advance it with [`ParticleSystem::update`], and turn it into
/// sprite draws with [`ParticleSystem::build_draws`] (or render
/// offscreen in one call with [`render_particles_offscreen`]).
#[derive(Debug, Clone, PartialEq)]
pub struct ParticleSystem {
    /// Live particles, in an order that is **unstable across
    /// removals**: expiry uses `swap_remove`, so the last particle
    /// moves into a dead particle's slot.
    particles: Vec<Particle>,
    /// Constant world-space acceleration (meters/second²) added to
    /// every particle's velocity in [`ParticleSystem::update`].
    /// Used verbatim: a non-finite component propagates into
    /// velocities/positions (such particles are then skipped at
    /// draw-build time but still expire by life). Default
    /// `[0.0, -9.81, 0.0]`.
    pub gravity: [f32; 3],
    /// Velocity damping rate in `1/seconds`, applied as exponential
    /// damping: each update multiplies velocity by
    /// `exp(-drag * dt)`, so `drag = 1.0` decays speed to `e^-1`
    /// after one second regardless of step size (frame-rate
    /// independent, unlike a per-step `1 - drag*dt` factor). The
    /// documented range is `0..=1`; the effective value used is
    /// `drag.max(0.0)` for finite input (negative drag — which
    /// would exponentially *accelerate* — clamps to no damping),
    /// and a non-finite `drag` is treated as `0.0`. Default `0.0`.
    pub drag: f32,
}

impl ParticleSystem {
    /// Creates an empty system with default gravity
    /// `[0.0, -9.81, 0.0]` and zero drag.
    #[must_use]
    pub fn new() -> Self {
        Self {
            particles: Vec::new(),
            gravity: [0.0, -9.81, 0.0],
            drag: 0.0,
        }
    }

    /// Creates an empty system with the given constant gravity
    /// (used verbatim, see the `gravity` field) and zero drag.
    #[must_use]
    pub fn with_gravity(gravity: [f32; 3]) -> Self {
        Self {
            gravity,
            ..Self::new()
        }
    }

    /// Adds `particle` to the system and returns whether it was
    /// accepted.
    ///
    /// Validation (documented decision): the particle is silently
    /// **not** added — and `false` returned — when any component of
    /// `position`/`velocity`/`color` or any of
    /// `life`/`max_life`/`size` is non-finite, when
    /// `life <= 0.0` or `max_life <= 0.0`, or when `size < 0.0`.
    /// Everything else is accepted verbatim (including
    /// `life > max_life` and out-of-`0..=1` colour components; see
    /// the field docs). Returning `bool` (rather than panicking)
    /// keeps a bad spawn from taking down a frame loop.
    pub fn spawn(&mut self, particle: Particle) -> bool {
        if !particle_is_spawnable(&particle) {
            return false;
        }
        self.particles.push(particle);
        true
    }

    /// Emits `count` particles at `origin` with deterministic,
    /// seeded random directions/speeds/lifetimes, returning how
    /// many were spawned.
    ///
    /// Burst parameters are validated as a group: non-finite
    /// `origin`/`color` components, a negative or non-finite
    /// `speed`, a non-positive or non-finite `life`, or a negative
    /// or non-finite `size` spawns **nothing** and returns `0`
    /// (as does `count == 0`). When the parameters are valid every
    /// generated particle passes [`Self::spawn`] validation by
    /// construction, so the return value is exactly `count`.
    ///
    /// Randomness (deterministic given `spread_seed`): a private
    /// xorshift32 generator (state transition
    /// `x ^= x << 13; x ^= x >> 17; x ^= x << 5`, seed `0` remapped
    /// to `0x9E37_79B9` because xorshift is stuck at zero — the same
    /// scheme as `dabi_net`'s `XorShift32`) is consumed per
    /// particle in this order:
    ///
    /// 1. direction: points sampled uniformly in the unit cube
    ///    `[-1, 1)^3` by rejection (accepted when
    ///    `0 < length_squared <= 1`), normalized to a unit vector;
    ///    up to 16 samples are tried and the `+Z` axis is the
    ///    documented fallback direction if all are rejected
    ///    (probability `(1 - π/6)^16 ≈ 10^-5` per particle, and
    ///    still fully deterministic for a given seed).
    /// 2. speed factor `0.5 + 0.5 * r` with `r` uniform in
    ///    `[0, 1)`; `velocity = direction * speed * factor`.
    /// 3. life factor `0.5 + 0.5 * r`; the particle's `life` **and**
    ///    `max_life` are both `life * factor`, so its alpha fade
    ///    starts at `1.0` and reaches `0` exactly at expiry.
    ///
    /// `position` is exactly `origin`, `size` is exactly the `size`
    /// parameter (no jitter), and `color` is exactly the `color`
    /// parameter. Random floats use the top 24 bits of each
    /// xorshift output scaled into `[0, 1)` (24-bit mantissa
    /// precision is exact in `f32`). The same seed and parameters
    /// therefore reproduce bit-identical particles every run on
    /// every platform (integer RNG; only the final `f32` arithmetic
    /// could in principle differ by last-bit rounding across
    /// compilers, which does not affect the seeded *sequence*).
    #[allow(clippy::too_many_arguments)] // burst parameter bundle (documented)
    pub fn emit_burst(
        &mut self,
        origin: [f32; 3],
        count: usize,
        speed: f32,
        spread_seed: u32,
        life: f32,
        size: f32,
        color: [f32; 4],
    ) -> usize {
        if count == 0
            || !origin.iter().all(|component| component.is_finite())
            || !speed.is_finite()
            || speed < 0.0
            || !life.is_finite()
            || life <= 0.0
            || !size.is_finite()
            || size < 0.0
            || !color.iter().all(|component| component.is_finite())
        {
            return 0;
        }
        let mut rng = ParticleRng::new(spread_seed);
        for _ in 0..count {
            let direction = random_unit_direction(&mut rng);
            let speed_factor = 0.5 + 0.5 * rng.next_f32();
            let life_factor = 0.5 + 0.5 * rng.next_f32();
            let particle_life = life * life_factor;
            self.particles.push(Particle {
                position: origin,
                velocity: (direction * (speed * speed_factor)).to_array(),
                life: particle_life,
                max_life: particle_life,
                size,
                color,
            });
        }
        count
    }

    /// Advances the simulation by `dt` seconds (semi-implicit
    /// Euler, per particle, in storage order):
    ///
    /// 1. `velocity += gravity * dt`
    /// 2. `velocity *= exp(-drag * dt)` (see the `drag` field)
    /// 3. `position += velocity * dt` (uses the *new* velocity)
    /// 4. `life -= dt`; particles with `life <= 0.0` are removed
    ///    via `swap_remove` (order unstable, documented on the
    ///    struct).
    ///
    /// `size` and `color` are unchanged (no curves in v1). A
    /// non-finite or non-positive `dt` is a documented no-op (the
    /// system is left bit-for-bit unchanged), so a bad frame delta
    /// cannot poison the pool. Long runs under gravity can overflow
    /// positions to non-finite values; those particles stay in the
    /// pool until their life expires but are skipped by
    /// [`Self::build_draws`].
    pub fn update(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let drag = if self.drag.is_finite() {
            self.drag.max(0.0)
        } else {
            0.0
        };
        let damp = (-drag * dt).exp();
        let gravity = Vec3::from_array(self.gravity);
        let mut index = self.particles.len();
        while index > 0 {
            index -= 1;
            let dead = {
                let particle = &mut self.particles[index];
                let mut velocity = Vec3::from_array(particle.velocity);
                velocity += gravity * dt;
                velocity *= damp;
                let mut position = Vec3::from_array(particle.position);
                position += velocity * dt;
                particle.velocity = velocity.to_array();
                particle.position = position.to_array();
                particle.life -= dt;
                particle.life <= 0.0
            };
            if dead {
                self.particles.swap_remove(index);
            }
        }
    }

    /// Number of live particles.
    #[must_use]
    pub fn alive_count(&self) -> usize {
        self.particles.len()
    }

    /// The live particles in storage order (unstable across
    /// removals — see the struct docs). Read-only in v1: use
    /// [`Self::spawn`] / [`Self::emit_burst`] to add particles.
    #[must_use]
    pub fn particles(&self) -> &[Particle] {
        &self.particles
    }

    /// Builds one billboarded [`SpriteDraw`] per live particle that
    /// has finite draw parameters, sampling `texture` in full
    /// (`uv_rect = [0, 0, 1, 1]`) for every particle.
    ///
    /// Billboard math per particle (the sprite quad spans
    /// `-0.5..=0.5` in its local XY, so a particle of size `s` at
    /// world position `p` covers the world-space corners
    /// `p ± right * (s/2) ± up * (s/2)`):
    ///
    /// ```text
    /// model = [ right*s | up*s | (right × up) | p ]   (columns)
    ///       = T(p) * R(right, up, right × up) * S(s, s, 1)
    /// mvp   = view_proj * model
    /// tint  = [r, g, b, a * clamp(life / max_life, 0, 1)]
    /// ```
    ///
    /// `right`/`up` are the caller's camera basis vectors, used
    /// **verbatim** (not normalized): they are expected to be an
    /// orthonormal pair for the quad to have exactly edge length
    /// `size` facing the camera; the third column
    /// (`right × up`, toward the viewer for a right-handed basis)
    /// is carried for completeness but the shader-generated quad
    /// has `z = 0`, so it does not affect the drawn corners. `size`
    /// is **not** scaled by remaining life in v1.
    ///
    /// Particles are silently skipped (no draw emitted) when their
    /// draw parameters are non-finite — position (reachable after
    /// long gravity runs overflow to infinity), colour, or size,
    /// or a non-positive `max_life`/`life` — and the whole call
    /// returns an empty vec when `camera_right`/`camera_up` contain
    /// a non-finite component. Under normal spawn/update use every
    /// live particle produces a draw, so
    /// `draws.len() == self.alive_count()`.
    ///
    /// Cost: one `Vec` allocation per call (sized to the live
    /// count). Draws are in storage order (unstable across
    /// removals); with the default `Replace` blend later draws win
    /// where quads overlap (no depth buffer — see
    /// [`SpriteRenderer::draw_sprites`]).
    #[must_use]
    pub fn build_draws<'a>(
        &'a self,
        texture: &'a SpriteTexture,
        view_proj: &Mat4,
        camera_right: [f32; 3],
        camera_up: [f32; 3],
    ) -> Vec<SpriteDraw<'a>> {
        let mut draws = Vec::with_capacity(self.particles.len());
        for particle in &self.particles {
            if let Some((mvp, tint)) =
                particle_draw_params(particle, view_proj, camera_right, camera_up)
            {
                draws.push(SpriteDraw {
                    texture,
                    mvp,
                    tint,
                    uv_rect: [0.0, 0.0, 1.0, 1.0],
                });
            }
        }
        draws
    }
}

impl Default for ParticleSystem {
    /// [`ParticleSystem::new`] (default gravity, zero drag, empty).
    fn default() -> Self {
        Self::new()
    }
}

/// Renders a [`ParticleSystem`] offscreen in one call: builds the
/// billboard draws via [`ParticleSystem::build_draws`] and renders
/// them through the renderer's batched sprite path
/// ([`SpriteRenderer::render_sprites`], one clear pass plus CPU
/// readback — the same tail every `render_*_offscreen` helper in
/// this crate uses).
///
/// `view_proj` is the world-to-clip matrix, `camera_right` /
/// `camera_up` the camera basis (see
/// [`ParticleSystem::build_draws`] for the exact math). An empty
/// system (or one whose particles are all skipped) yields a pure
/// [`CLEAR_COLOR`](crate::CLEAR_COLOR) image, because the batched
/// pass still records its clear. `width`/`height` are validated as
/// in [`SpriteRenderer::render_sprites`] ([`RenderError::InvalidSize`]).
///
/// # Errors
///
/// Propagates [`RenderError::InvalidSize`] for a zero or
/// over-limit target size, and [`RenderError::ReadbackFailed`] if
/// the GPU readback fails.
#[allow(clippy::too_many_arguments)] // render convenience bundle (documented)
pub fn render_particles_offscreen(
    renderer: &SpriteRenderer,
    system: &ParticleSystem,
    texture: &SpriteTexture,
    view_proj: &Mat4,
    camera_right: [f32; 3],
    camera_up: [f32; 3],
    width: u32,
    height: u32,
) -> Result<RenderedImage, RenderError> {
    let draws = system.build_draws(texture, view_proj, camera_right, camera_up);
    renderer.render_sprites(&draws, width, height)
}

/// Spawn validation for [`ParticleSystem::spawn`] (see its docs for
/// the exact predicate).
fn particle_is_spawnable(particle: &Particle) -> bool {
    particle.position.iter().all(|c| c.is_finite())
        && particle.velocity.iter().all(|c| c.is_finite())
        && particle.color.iter().all(|c| c.is_finite())
        && particle.life.is_finite()
        && particle.life > 0.0
        && particle.max_life.is_finite()
        && particle.max_life > 0.0
        && particle.size.is_finite()
        && particle.size >= 0.0
}

/// Per-particle draw parameters: `(mvp, tint)` for one billboard,
/// or `None` when the particle (or the camera basis) has
/// non-finite/unusable draw parameters. Factored out of
/// [`ParticleSystem::build_draws`] so the billboard math and the
/// non-finite skip are unit-testable without a GPU texture.
fn particle_draw_params(
    particle: &Particle,
    view_proj: &Mat4,
    camera_right: [f32; 3],
    camera_up: [f32; 3],
) -> Option<(Mat4, [f32; 4])> {
    let right = Vec3::from_array(camera_right);
    let up = Vec3::from_array(camera_up);
    let position = Vec3::from_array(particle.position);
    if !right.is_finite()
        || !up.is_finite()
        || !position.is_finite()
        || !particle.color.iter().all(|c| c.is_finite())
        || !particle.size.is_finite()
        || particle.size < 0.0
        || !particle.life.is_finite()
        || particle.life <= 0.0
        || !particle.max_life.is_finite()
        || particle.max_life <= 0.0
    {
        return None;
    }
    let size = particle.size;
    let fade = (particle.life / particle.max_life).clamp(0.0, 1.0);
    // Columns are (right*s, up*s, right×up, p): the rotation basis
    // scaled by S(s, s, 1) with the translation in the last column,
    // i.e. T(p) * R(right, up, right×up) * S(s, s, 1) with the scale
    // folded into the first two columns. The quad's local z is 0,
    // so the third column never moves a drawn corner.
    let model = Mat4::from_cols(
        (right * size).extend(0.0),
        (up * size).extend(0.0),
        right.cross(up).extend(0.0),
        position.extend(1.0),
    );
    let tint = [
        particle.color[0],
        particle.color[1],
        particle.color[2],
        particle.color[3] * fade,
    ];
    Some((*view_proj * model, tint))
}

/// Private deterministic RNG for [`ParticleSystem::emit_burst`]:
/// xorshift32 with the 13/17/5 shift triple, the same construction
/// as `dabi_net`'s `XorShift32` (reimplemented locally — this crate
/// must not depend on `dabi_net`; see the module docs). Seed `0`
/// remaps to `0x9E37_79B9` because xorshift is stuck at zero. Not a
/// cryptographic generator; determinism, not secrecy, is the point.
struct ParticleRng {
    state: u32,
}

impl ParticleRng {
    fn new(seed: u32) -> Self {
        Self {
            state: if seed == 0 { 0x9E37_79B9 } else { seed },
        }
    }

    fn next_u32(&mut self) -> u32 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.state = x;
        x
    }

    /// Next uniform float in `[0, 1)` from the top 24 bits of the
    /// next output (exactly representable in `f32`; the divisor is
    /// a power of two).
    #[allow(clippy::cast_precision_loss)] // 24-bit int -> f32 is exact
    fn next_f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 * (1.0 / 16_777_216.0)
    }
}

/// One random unit direction for [`ParticleSystem::emit_burst`]:
/// rejection-sample the unit cube (accepting
/// `0 < length_squared <= 1`) and normalize; after 16 rejected
/// samples return the documented `+Z` fallback.
fn random_unit_direction(rng: &mut ParticleRng) -> Vec3 {
    for _ in 0..16 {
        let candidate = Vec3::new(
            rng.next_f32() * 2.0 - 1.0,
            rng.next_f32() * 2.0 - 1.0,
            rng.next_f32() * 2.0 - 1.0,
        );
        let length_sq = candidate.length_squared();
        if length_sq > 0.0 && length_sq <= 1.0 {
            return candidate / length_sq.sqrt();
        }
    }
    Vec3::Z
}

#[cfg(test)]
mod tests {
    use super::{Particle, ParticleRng, ParticleSystem, particle_draw_params};
    use crate::Mat4;
    use dabi_math::Vec3;

    fn test_particle() -> Particle {
        Particle {
            position: [0.0, 0.0, 0.0],
            velocity: [0.0, 0.0, 0.0],
            life: 1.0,
            max_life: 1.0,
            size: 1.0,
            color: [1.0, 1.0, 1.0, 1.0],
        }
    }

    #[test]
    fn new_defaults_and_with_gravity() {
        let system = ParticleSystem::new();
        assert_eq!(system.gravity, [0.0, -9.81, 0.0]);
        assert_eq!(system.drag, 0.0);
        assert_eq!(system.alive_count(), 0);
        assert_eq!(ParticleSystem::default(), system);
        let custom = ParticleSystem::with_gravity([1.0, 2.0, 3.0]);
        assert_eq!(custom.gravity, [1.0, 2.0, 3.0]);
        assert_eq!(custom.drag, 0.0);
        assert_eq!(custom.alive_count(), 0);
    }

    #[test]
    fn spawn_validation_rejects_bad_particles() {
        let mut system = ParticleSystem::new();
        assert!(system.spawn(test_particle()), "valid particle must spawn");
        assert_eq!(system.alive_count(), 1);

        let mut bad = test_particle();
        bad.life = 0.0;
        assert!(!system.spawn(bad), "life 0 must be rejected");
        bad = test_particle();
        bad.life = -1.0;
        assert!(!system.spawn(bad), "negative life must be rejected");
        bad = test_particle();
        bad.max_life = 0.0;
        assert!(!system.spawn(bad), "max_life 0 must be rejected");
        bad = test_particle();
        bad.position = [f32::NAN, 0.0, 0.0];
        assert!(!system.spawn(bad), "NaN position must be rejected");
        bad = test_particle();
        bad.velocity = [f32::INFINITY, 0.0, 0.0];
        assert!(!system.spawn(bad), "infinite velocity must be rejected");
        bad = test_particle();
        bad.color = [1.0, f32::NAN, 1.0, 1.0];
        assert!(!system.spawn(bad), "NaN color must be rejected");
        bad = test_particle();
        bad.size = -0.5;
        assert!(!system.spawn(bad), "negative size must be rejected");
        bad = test_particle();
        bad.size = 0.0;
        assert!(system.spawn(bad), "zero size is accepted (degenerate quad)");
        assert_eq!(
            system.alive_count(),
            2,
            "only the two valid spawns may be stored"
        );
    }

    #[test]
    fn burst_is_deterministic_for_same_seed() {
        let mut a = ParticleSystem::new();
        let mut b = ParticleSystem::new();
        let spawned_a = a.emit_burst([1.0, 2.0, 3.0], 8, 4.0, 42, 2.0, 0.5, [1.0, 0.0, 0.0, 1.0]);
        let spawned_b = b.emit_burst([1.0, 2.0, 3.0], 8, 4.0, 42, 2.0, 0.5, [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(spawned_a, 8);
        assert_eq!(spawned_b, 8);
        assert_eq!(a.particles(), b.particles(), "same seed must reproduce");
        // Bit-exact first particle (the documented determinism claim).
        let (first_a, first_b) = (a.particles()[0], b.particles()[0]);
        for i in 0..3 {
            assert_eq!(
                first_a.velocity[i].to_bits(),
                first_b.velocity[i].to_bits(),
                "velocity[{i}] bits must match for the same seed"
            );
        }
        assert_eq!(first_a.life.to_bits(), first_b.life.to_bits());
        // A different seed produces a different first particle, and
        // seed 0 remaps to the golden-gamma constant.
        let mut c = ParticleSystem::new();
        c.emit_burst([1.0, 2.0, 3.0], 8, 4.0, 43, 2.0, 0.5, [1.0, 0.0, 0.0, 1.0]);
        assert_ne!(c.particles()[0].velocity, first_a.velocity);
        let mut zero_seed = ParticleSystem::new();
        let mut gamma_seed = ParticleSystem::new();
        zero_seed.emit_burst([0.0; 3], 4, 1.0, 0, 1.0, 1.0, [1.0; 4]);
        gamma_seed.emit_burst([0.0; 3], 4, 1.0, 0x9E37_79B9, 1.0, 1.0, [1.0; 4]);
        assert_eq!(zero_seed.particles(), gamma_seed.particles());
        // Every burst particle sits at the origin with jittered
        // speed/life inside the documented ranges.
        for particle in a.particles() {
            assert_eq!(particle.position, [1.0, 2.0, 3.0]);
            let speed = Vec3::from_array(particle.velocity).length();
            assert!(
                (2.0..=4.0).contains(&speed),
                "burst speed {speed} outside [0.5, 1] * 4.0"
            );
            assert!(
                (1.0..=2.0).contains(&particle.life),
                "burst life {} outside [0.5, 1] * 2.0",
                particle.life
            );
            assert_eq!(particle.max_life, particle.life);
            assert_eq!(particle.size, 0.5);
            assert_eq!(particle.color, [1.0, 0.0, 0.0, 1.0]);
        }
    }

    #[test]
    fn burst_rejects_invalid_parameters_as_a_group() {
        let mut system = ParticleSystem::new();
        assert_eq!(
            system.emit_burst([0.0; 3], 4, f32::NAN, 7, 1.0, 1.0, [1.0; 4]),
            0,
            "NaN speed must spawn nothing"
        );
        assert_eq!(
            system.emit_burst([0.0; 3], 4, 1.0, 7, 0.0, 1.0, [1.0; 4]),
            0,
            "life 0 must spawn nothing"
        );
        assert_eq!(
            system.emit_burst([f32::NAN, 0.0, 0.0], 4, 1.0, 7, 1.0, 1.0, [1.0; 4]),
            0,
            "NaN origin must spawn nothing"
        );
        assert_eq!(
            system.emit_burst([0.0; 3], 4, -1.0, 7, 1.0, 1.0, [1.0; 4]),
            0,
            "negative speed must spawn nothing"
        );
        assert_eq!(
            system.emit_burst([0.0; 3], 0, 1.0, 7, 1.0, 1.0, [1.0; 4]),
            0
        );
        assert_eq!(system.alive_count(), 0);
    }

    #[test]
    fn rng_matches_documented_xorshift_scheme() {
        // Seed 0 remaps; the first output for seed 1 is the
        // hand-computed xorshift32 step: 1 ^ (1<<13) = 8193;
        // 8193 ^ (8193>>17) = 8193; 8193 ^ (8193<<5) = 8193 ^ 262176
        // = 270369.
        let mut rng = ParticleRng::new(1);
        assert_eq!(rng.next_u32(), 270_369);
        let mut zero = ParticleRng::new(0);
        let mut gamma = ParticleRng::new(0x9E37_79B9);
        assert_eq!(zero.next_u32(), gamma.next_u32());
        // next_f32 stays in [0, 1).
        let mut rng = ParticleRng::new(123);
        for _ in 0..100 {
            let value = rng.next_f32();
            assert!(
                (0.0..1.0).contains(&value),
                "rng float {value} out of [0,1)"
            );
        }
    }

    #[test]
    fn update_matches_analytic_gravity_trajectory() {
        let mut system = ParticleSystem::with_gravity([0.0, -10.0, 0.0]);
        let mut particle = test_particle();
        particle.velocity = [0.0, 10.0, 0.0];
        particle.life = 5.0;
        particle.max_life = 5.0;
        assert!(system.spawn(particle));
        // Semi-implicit Euler with dt=0.1: velocity after step k is
        // 10-k, so after 5 steps vel_y=5 and pos_y=(9+8+7+6+5)*0.1=3.5.
        for _ in 0..5 {
            system.update(0.1);
        }
        let live = system.particles()[0];
        assert!(
            (live.velocity[1] - 5.0).abs() < 1e-4,
            "vel_y after 0.5s must be ~5, got {}",
            live.velocity[1]
        );
        assert!(
            (3.4..=3.6).contains(&live.position[1]),
            "pos_y after 0.5s must be ~3.5 (semi-implicit), got {}",
            live.position[1]
        );
        // After 1.0s total: vel_y ~ 0, pos_y ~ 4.5 (the discrete sum,
        // vs 5.0 for the continuous integral from below/above — the
        // range pins semi-implicit ordering).
        for _ in 0..5 {
            system.update(0.1);
        }
        let live = system.particles()[0];
        assert!(
            live.velocity[1].abs() < 1e-4,
            "vel_y after 1.0s must be ~0, got {}",
            live.velocity[1]
        );
        assert!(
            (4.4..=4.6).contains(&live.position[1]),
            "pos_y after 1.0s must be ~4.5, got {}",
            live.position[1]
        );
    }

    #[test]
    fn update_drag_decays_speed_monotonically_and_exponentially() {
        let mut system = ParticleSystem::with_gravity([0.0; 3]);
        system.drag = 1.0;
        let mut particle = test_particle();
        particle.velocity = [10.0, 0.0, 0.0];
        particle.life = 10.0;
        particle.max_life = 10.0;
        assert!(system.spawn(particle));
        let mut previous = 10.0_f32;
        for _ in 0..10 {
            system.update(0.1);
            let speed = Vec3::from_array(system.particles()[0].velocity).length();
            assert!(
                speed < previous,
                "drag must strictly decay speed: {speed} !< {previous}"
            );
            previous = speed;
        }
        // exp(-1.0 * 1.0s) * 10 ~= 3.679 (step-size independent).
        assert!(
            (3.6..=3.75).contains(&previous),
            "speed after 1s of drag=1 must be ~10/e, got {previous}"
        );
        assert!(
            (3.6..=3.75).contains(&(10.0 * (-1.0_f32).exp())),
            "sanity: 10 * e^-1 computation"
        );
    }

    #[test]
    fn update_expires_particles_at_max_life() {
        let mut system = ParticleSystem::with_gravity([0.0; 3]);
        let mut particle = test_particle();
        particle.life = 1.0;
        particle.max_life = 1.0;
        assert!(system.spawn(particle));
        system.update(0.5);
        assert_eq!(system.alive_count(), 1, "particle must survive half life");
        system.update(0.5);
        assert_eq!(system.alive_count(), 0, "particle must expire at max_life");
        assert_eq!(system.particles().len(), 0);
    }

    #[test]
    fn update_rejects_non_positive_or_non_finite_dt() {
        let mut system = ParticleSystem::new();
        assert!(system.spawn(test_particle()));
        let before = system.particles()[0];
        for dt in [0.0, -0.1, f32::NAN, f32::INFINITY] {
            system.update(dt);
            assert_eq!(
                system.particles()[0],
                before,
                "dt={dt} must be a documented no-op"
            );
        }
        assert_eq!(system.alive_count(), 1);
    }

    #[test]
    fn billboard_mvp_places_quad_corners_and_fades_alpha() {
        let mut particle = test_particle();
        particle.position = [1.0, 2.0, 3.0];
        particle.size = 2.0;
        particle.color = [1.0, 0.5, 0.25, 0.8];
        particle.life = 1.0;
        particle.max_life = 4.0;
        let (mvp, tint) =
            particle_draw_params(&particle, &Mat4::IDENTITY, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
                .expect("valid particle must produce draw params");
        // Identity view-proj: quad corner (+0.5, +0.5) lands at
        // pos + right*(size/2) + up*(size/2) = (2, 3, 3); the
        // opposite corner at (0, 1, 3). Size is NOT life-scaled.
        let corner = mvp.transform_point3(Vec3::new(0.5, 0.5, 0.0));
        assert!(
            (corner - Vec3::new(2.0, 3.0, 3.0)).length() < 1e-6,
            "top-right corner must be (2,3,3), got {corner}"
        );
        let corner = mvp.transform_point3(Vec3::new(-0.5, -0.5, 0.0));
        assert!(
            (corner - Vec3::new(0.0, 1.0, 3.0)).length() < 1e-6,
            "bottom-left corner must be (0,1,3), got {corner}"
        );
        let center = mvp.transform_point3(Vec3::ZERO);
        assert!(
            (center - Vec3::new(1.0, 2.0, 3.0)).length() < 1e-6,
            "centre must be the particle position, got {center}"
        );
        // RGB unchanged; alpha *= life/max_life = 0.8 * 0.25 = 0.2.
        assert!((tint[0] - 1.0).abs() < 1e-6);
        assert!((tint[1] - 0.5).abs() < 1e-6);
        assert!((tint[2] - 0.25).abs() < 1e-6);
        assert!(
            (tint[3] - 0.2).abs() < 1e-6,
            "faded alpha must be 0.2, got {}",
            tint[3]
        );
    }

    #[test]
    fn billboard_skips_non_finite_particles_and_basis() {
        // Directly-constructed invalid particles (spawn would reject
        // these; the draw-params guard covers overflowed/tampered
        // state that can reach build_draws via update()).
        let mut particle = test_particle();
        particle.position = [f32::NAN, 0.0, 0.0];
        assert!(
            particle_draw_params(&particle, &Mat4::IDENTITY, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
                .is_none(),
            "NaN position must be skipped"
        );
        let mut particle = test_particle();
        particle.position = [f32::INFINITY, 0.0, 0.0];
        assert!(
            particle_draw_params(&particle, &Mat4::IDENTITY, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
                .is_none(),
            "infinite position must be skipped"
        );
        let particle = test_particle();
        assert!(
            particle_draw_params(
                &particle,
                &Mat4::IDENTITY,
                [f32::NAN, 0.0, 0.0],
                [0.0, 1.0, 0.0]
            )
            .is_none(),
            "non-finite camera basis must skip every particle"
        );
    }
}
