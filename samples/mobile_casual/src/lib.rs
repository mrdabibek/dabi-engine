//! Mobile-casual sample (Tier-6 application library): a deterministic
//! headless "target rush" over a 2D field.
//!
//! # What it demonstrates
//!
//! * A fixed-step (60 Hz) casual game loop with no window, no
//!   rendering and no wall clock: targets spawn on a rectangular
//!   field from a seeded spawner, the avatar moves under scripted
//!   digital input, a held tap captures targets inside a radius,
//!   targets expire after a lifetime, and consecutive captures
//!   inside a combo window raise the score multiplier.
//! * `dabi_input` wiring: a feeder pushes abstract `InputEvent`s
//!   (`A`/`D`/`W`/`S`/`Space`) into a real [`InputState`] (context
//!   `casual`) every tick, and each tick the state is mapped to
//!   [`AvatarControls`] (`move_x = axis("move_x")`,
//!   `move_y = axis("move_y")`, `tap = is_down("tap")`). This mirrors
//!   `samples/vehicle_drive` (scripted segments + segment
//!   validation) and `samples/platformer_2d` (a per-tick synthetic
//!   bot driver). `dabi_input` v1 axes are digital (exactly
//!   `-1`/`0`/`+1`), so scripted moves are digital only.
//! * Determinism: a std-only LCG spawner (no RNG crate) plus pure
//!   `f32` arithmetic; the same seed and the same scripted inputs
//!   reproduce bit-identical reports on the same host (asserted in
//!   the tests). Cross-platform lockstep is not claimed.
//!
//! # Game rules (v1 defaults, see [`SimConfig`])
//!
//! * Field: [`SimConfig::field_width`] x [`SimConfig::field_height`]
//!   units (default 20 x 20), coordinates `0..=width` / `0..=height`,
//!   Y-up. The avatar starts at [`SimConfig::start_position`]
//!   (default the centre) and is clamped inside the field.
//! * Movement: velocity is `(move_x, move_y) * avatar_speed`
//!   (default 8 units/s; axes are independent, so diagonals are
//!   faster — arcade drive, no normalisation), integrated with the
//!   fixed step [`FIXED_DT`].
//! * Spawning: the first target spawns at tick 0; later targets
//!   spawn every [`spawn_interval_ticks`] ticks. Positions are
//!   uniform over the field: `x = next_unit() * width`,
//!   `y = next_unit() * height` with the in-sample [`LcgRng`].
//! * Difficulty ramp: `interval(tick) = max(min_ticks, base_ticks -
//!   floor(elapsed_secs * ramp_ticks_per_sec))` where
//!   `elapsed_secs = tick * FIXED_DT`. Defaults: base 90 ticks
//!   (1.5 s), ramp 3 ticks/s, floor 30 ticks (0.5 s), so the
//!   interval reaches the floor at 20 s nominally.
//! * Lifetime: a target spawned at tick `t` expires at the start of
//!   tick `t + target_lifetime_ticks` (default 300 ticks = 5 s) if
//!   not captured first; expiry is a miss (counted in
//!   [`SimReport::targets_expired`]).
//! * Capture: while the `tap` action is down, every live target
//!   with [`capture_check`] true (Euclidean distance from the
//!   avatar centre at most [`SimConfig::capture_radius`], default
//!   1.25 units, boundary inclusive) is captured that tick, in
//!   spawn order.
//! * Combo/score: a capture at tick `t` continues the combo when
//!   the previous capture was at most
//!   [`SimConfig::combo_window_ticks`] ago (default 180 ticks =
//!   3 s, boundary inclusive — see [`combo_update`]); otherwise the
//!   combo restarts at 1. Each capture scores
//!   `base_points * min(combo, max_multiplier)` (defaults
//!   10 x cap 8). [`SimReport::max_combo`] is the highest combo
//!   count reached (uncapped).
//!
//! # Step order (per tick, deterministic)
//!
//! 1. Feed the desired keys for this tick into the `InputState`.
//! 2. Spawn if due ([`TargetSpawner::next_target`]).
//! 3. Expire targets whose `expires_tick <= tick`.
//! 4. Move the avatar from the mapped axes and clamp to the field.
//! 5. If `tap` is down, capture every target in radius (see above).
//!
//! # Drivers
//!
//! [`run_simulation_with_config`] consumes an [`InputSegment`]
//! script at tick boundaries (mirroring `vehicle_drive`): segments
//! play in order, ticks past the end of the script run with neutral
//! input, and a script longer than the budget is truncated. The
//! demo binary instead uses [`bot_policy`]: a tiny homing bot that
//! emits the same digital directions plus a held tap toward the
//! nearest live target. The bot is a *demo driver*, not a player —
//! it exists so the default run deterministically captures targets
//! without a window, touch input or a hand-tuned open-loop path.
//!
//! # Limitations (honest)
//!
//! Headless sim only: no rendering, no window, no physical touch or
//! keyboard device (inputs are scripted abstract events, exactly
//! as a platform translation would feed them). One avatar, fixed
//! field, digital axes only.

#![forbid(unsafe_code)]

use dabi_input::{Control, InputEvent, InputMap, InputState, KeyCode};

/// Fixed simulation step (seconds): 60 ticks per simulated second.
pub const FIXED_DT: f32 = 1.0 / 60.0;
/// Seed of the default bot demo run.
pub const DEMO_SEED: u32 = 42;
/// Ticks in the default bot demo run (1200 ticks = 20 s).
pub const BOT_TICKS: u32 = 1200;
/// Bot deadband in field units: the bot only presses a direction
/// when the target is further than this along the axis. At the
/// default speed one tick moves the avatar `8/60 ≈ 0.133` units,
/// larger than the deadband, so the bot can overshoot the exact
/// target centre by up to a tick — irrelevant at the default
/// capture radius of 1.25 units.
const BOT_DEADBAND: f32 = 0.05;

// ---------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------

/// Everything tunable about one run. [`Default`] is the documented
/// v1 rule set (see the crate docs); tests build custom configs by
/// cloning the default and overriding fields, then rely on
/// [`SimConfig::validate`] rejecting nonsense with an `Err` (never
/// a panic), mirroring the sibling samples' validation style.
#[derive(Debug, Clone, PartialEq)]
pub struct SimConfig {
    /// Field width in units; `x` ranges over `0..=field_width`.
    pub field_width: f32,
    /// Field height in units; `y` ranges over `0..=field_height`.
    pub field_height: f32,
    /// Avatar start position (centre), inside the field.
    pub start_position: [f32; 2],
    /// Avatar speed at full digital deflection, units/second.
    pub avatar_speed: f32,
    /// Spawn interval at tick 0, in ticks.
    pub spawn_interval_base_ticks: u32,
    /// Spawn interval floor, in ticks (the ramp never goes below).
    pub spawn_interval_min_ticks: u32,
    /// Difficulty ramp: ticks shaved off the spawn interval per
    /// elapsed second (see [`spawn_interval_ticks`]).
    pub spawn_ramp_ticks_per_sec: f32,
    /// Target lifetime in ticks: a target spawned at tick `t`
    /// expires at the start of tick `t + target_lifetime_ticks`.
    pub target_lifetime_ticks: u32,
    /// Capture radius in units (Euclidean, boundary inclusive).
    pub capture_radius: f32,
    /// Combo window in ticks: a capture continues the combo when
    /// the previous capture was at most this many ticks ago.
    pub combo_window_ticks: u32,
    /// Base points per capture before the combo multiplier.
    pub base_points: u32,
    /// Cap on the scoring multiplier `min(combo, max_multiplier)`.
    pub max_multiplier: u32,
    /// Default run length in ticks. A `tick_budget` of `0` passed
    /// to the runners means "use this duration"; the value must be
    /// positive on a valid config.
    pub duration_ticks: u32,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            field_width: 20.0,
            field_height: 20.0,
            start_position: [10.0, 10.0],
            avatar_speed: 8.0,
            spawn_interval_base_ticks: 90,
            spawn_interval_min_ticks: 30,
            spawn_ramp_ticks_per_sec: 3.0,
            target_lifetime_ticks: 300,
            capture_radius: 1.25,
            combo_window_ticks: 180,
            base_points: 10,
            max_multiplier: 8,
            duration_ticks: BOT_TICKS,
        }
    }
}

impl SimConfig {
    /// Validate every field, returning the first problem found.
    ///
    /// # Errors
    /// `Err` (never panics) when: a field dimension is non-finite
    /// or `<= 0`; the start position is non-finite or outside the
    /// field; the avatar speed is non-finite or `<= 0`; the spawn
    /// base is `0`, the spawn floor is `0` or above the base, or
    /// the ramp is negative/non-finite; the lifetime or capture
    /// radius is `0`/non-finite; `base_points` or `max_multiplier`
    /// is `0`; or `duration_ticks` is `0` (the zero-duration case).
    pub fn validate(&self) -> Result<(), String> {
        if !self.field_width.is_finite() || self.field_width <= 0.0 {
            return Err(format!(
                "field_width must be finite and > 0, got {}",
                self.field_width
            ));
        }
        if !self.field_height.is_finite() || self.field_height <= 0.0 {
            return Err(format!(
                "field_height must be finite and > 0, got {}",
                self.field_height
            ));
        }
        if !self.start_position.iter().all(|c| c.is_finite())
            || self.start_position[0] < 0.0
            || self.start_position[0] > self.field_width
            || self.start_position[1] < 0.0
            || self.start_position[1] > self.field_height
        {
            return Err(format!(
                "start_position {:?} must be finite and inside the {}x{} field",
                self.start_position, self.field_width, self.field_height
            ));
        }
        if !self.avatar_speed.is_finite() || self.avatar_speed <= 0.0 {
            return Err(format!(
                "avatar_speed must be finite and > 0, got {}",
                self.avatar_speed
            ));
        }
        if self.spawn_interval_base_ticks == 0 {
            return Err("spawn_interval_base_ticks must be > 0, got 0".to_owned());
        }
        if self.spawn_interval_min_ticks == 0
            || self.spawn_interval_min_ticks > self.spawn_interval_base_ticks
        {
            return Err(format!(
                "spawn_interval_min_ticks must be in 1..=spawn_interval_base_ticks ({}), got {}",
                self.spawn_interval_base_ticks, self.spawn_interval_min_ticks
            ));
        }
        if !self.spawn_ramp_ticks_per_sec.is_finite() || self.spawn_ramp_ticks_per_sec < 0.0 {
            return Err(format!(
                "spawn_ramp_ticks_per_sec must be finite and >= 0, got {}",
                self.spawn_ramp_ticks_per_sec
            ));
        }
        if self.target_lifetime_ticks == 0 {
            return Err("target_lifetime_ticks must be > 0, got 0".to_owned());
        }
        if !self.capture_radius.is_finite() || self.capture_radius <= 0.0 {
            return Err(format!(
                "capture_radius must be finite and > 0, got {}",
                self.capture_radius
            ));
        }
        if self.base_points == 0 {
            return Err("base_points must be > 0, got 0".to_owned());
        }
        if self.max_multiplier == 0 {
            return Err("max_multiplier must be > 0, got 0".to_owned());
        }
        if self.duration_ticks == 0 {
            return Err("duration_ticks must be > 0 (zero-duration config is invalid)".to_owned());
        }
        Ok(())
    }
}

/// Effective run length for a `tick_budget` argument: `0` selects
/// the config's [`SimConfig::duration_ticks`], any other value is
/// used as-is.
fn effective_ticks(config: &SimConfig, tick_budget: u32) -> u32 {
    if tick_budget == 0 {
        config.duration_ticks
    } else {
        tick_budget
    }
}

// ---------------------------------------------------------------------
// Deterministic spawner (std-only LCG)
// ---------------------------------------------------------------------

/// Tiny deterministic PRNG: the Numerical Recipes LCG
/// `state = state * 1664525 + 1013904223 (mod 2^32)`. Integer-only
/// state, so the sequence is identical on every platform; only the
/// `f32` scaling in [`LcgRng::next_unit`] involves floats.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LcgRng {
    state: u32,
}

impl LcgRng {
    /// Create a generator from any `seed` (including `0`; the
    /// additive constant keeps the sequence moving).
    #[must_use]
    pub const fn new(seed: u32) -> Self {
        Self { state: seed }
    }

    /// Advance the state once and return it.
    pub fn next_u32(&mut self) -> u32 {
        self.state = self
            .state
            .wrapping_mul(1_664_525)
            .wrapping_add(1_013_904_223);
        self.state
    }

    /// Next value uniformly in `[0.0, 1.0)`: the top 24 bits of
    /// [`Self::next_u32`] divided by `2^24` (exact in `f32`).
    #[must_use]
    pub fn next_unit(&mut self) -> f32 {
        #[allow(
            clippy::cast_precision_loss,
            reason = "24-bit integers are exact in f32"
        )]
        let value = (self.next_u32() >> 8) as f32;
        value / 16_777_216.0
    }
}

/// One live target on the field.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Target {
    /// Sequential spawn id, starting at 1 per run.
    pub id: u64,
    /// Centre position in field units (inside the field).
    pub pos: [f32; 2],
    /// Tick at which the target spawned.
    pub spawn_tick: u32,
    /// Tick at whose start the target expires uncounted
    /// (`spawn_tick + target_lifetime_ticks`, saturating).
    pub expires_tick: u32,
}

/// Spawn interval in ticks at `tick` under `config`:
/// `max(min, base - floor(elapsed_secs * ramp))` with
/// `elapsed_secs = tick * FIXED_DT`. Pure function of the config
/// and tick; the spawner schedules the next spawn this many ticks
/// after the current one.
#[must_use]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the float-to-int cast saturates (NaN -> 0, +inf -> u32::MAX), which is the documented clamp for absurd ramp values"
)]
pub fn spawn_interval_ticks(config: &SimConfig, tick: u32) -> u32 {
    #[allow(
        clippy::cast_precision_loss,
        reason = "tick counts are far below 2^24 in any realistic run; the saturated result is clamped by the min/max below"
    )]
    let elapsed_secs = tick as f32 * FIXED_DT;
    let shrink = (elapsed_secs * config.spawn_ramp_ticks_per_sec).floor();
    let shrink_ticks = if shrink.is_nan() {
        0
    } else {
        shrink.max(0.0) as u32
    };
    config
        .spawn_interval_base_ticks
        .saturating_sub(shrink_ticks)
        .max(config.spawn_interval_min_ticks)
}

/// Deterministic target spawner: wraps an [`LcgRng`] plus the next
/// due spawn tick. [`TargetSpawner::next_target`] returns `Some`
/// exactly when called at a tick `>=` the due tick (the run loop
/// calls it every tick, so targets spawn on schedule).
#[derive(Debug, Clone)]
pub struct TargetSpawner {
    rng: LcgRng,
    next_spawn_tick: u32,
    next_id: u64,
}

impl TargetSpawner {
    /// Create a spawner for `seed`; the first target is due at
    /// tick 0.
    #[must_use]
    pub const fn new(seed: u32) -> Self {
        Self {
            rng: LcgRng::new(seed),
            next_spawn_tick: 0,
            next_id: 1,
        }
    }

    /// Tick at which the next target is due.
    #[must_use]
    pub const fn next_spawn_tick(&self) -> u32 {
        self.next_spawn_tick
    }

    /// Spawn the next target if one is due at `tick`, else `None`.
    /// The position draws `x` then `y` (in that order) from the
    /// LCG, scaled into the configured field, so every target lies
    /// inside `0..width` x `0..height`.
    pub fn next_target(&mut self, config: &SimConfig, tick: u32) -> Option<Target> {
        if tick < self.next_spawn_tick {
            return None;
        }
        let pos = [
            self.rng.next_unit() * config.field_width,
            self.rng.next_unit() * config.field_height,
        ];
        let target = Target {
            id: self.next_id,
            pos,
            spawn_tick: tick,
            expires_tick: tick.saturating_add(config.target_lifetime_ticks),
        };
        self.next_id = self.next_id.saturating_add(1);
        self.next_spawn_tick = tick.saturating_add(spawn_interval_ticks(config, tick));
        Some(target)
    }
}

// ---------------------------------------------------------------------
// Pure gameplay helpers
// ---------------------------------------------------------------------

/// Squared Euclidean distance between two field points.
fn dist_sq(a: [f32; 2], b: [f32; 2]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    dx * dx + dy * dy
}

/// True iff `pos` is within `radius` of `target` (Euclidean,
/// boundary inclusive: distance `== radius` captures). A negative
/// or non-finite radius captures nothing. Pure — unit-testable.
#[must_use]
pub fn capture_check(pos: [f32; 2], target: &Target, radius: f32) -> bool {
    if !radius.is_finite() || radius < 0.0 {
        return false;
    }
    let distance_sq = dist_sq(pos, target.pos);
    distance_sq.is_finite() && distance_sq <= radius * radius
}

/// Combo count after a capture at `tick`: continues
/// (`combo + 1`, at least 1) when the previous capture
/// (`last_capture_tick`) was at most `window_ticks` ago — the
/// boundary is inclusive — and restarts at 1 otherwise (including
/// the first capture ever). Ticks are assumed monotonic.
/// Pure — unit-testable.
#[must_use]
pub fn combo_update(
    combo: u32,
    last_capture_tick: Option<u32>,
    tick: u32,
    window_ticks: u32,
) -> u32 {
    match last_capture_tick {
        Some(last) if tick.saturating_sub(last) <= window_ticks => combo.saturating_add(1).max(1),
        _ => 1,
    }
}

/// Scoring multiplier for a combo count: `min(combo,
/// max_multiplier)`, clamped to at least 1 on both sides so a
/// degenerate input still yields a sane multiplier.
#[must_use]
pub fn combo_multiplier(combo: u32, max_multiplier: u32) -> u32 {
    combo.max(1).min(max_multiplier.max(1))
}

/// Points awarded for a capture at the given combo count:
/// `base_points * combo_multiplier(combo, max_multiplier)`
/// (saturating). Pure — unit-testable.
#[must_use]
pub fn capture_points(combo: u32, config: &SimConfig) -> u32 {
    config
        .base_points
        .saturating_mul(combo_multiplier(combo, config.max_multiplier))
}

// ---------------------------------------------------------------------
// Scripted input (mirrors vehicle_drive's segment approach)
// ---------------------------------------------------------------------

/// One scripted input segment, applied at tick boundaries.
/// `move_x`/`move_y` must be digital (`-1`/`0`/`+1`) to match the
/// `dabi_input` v1 axis semantics (validated by the runners);
/// `tap` is the held tap action for the whole segment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InputSegment {
    /// Segment length in fixed ticks (1/60 s each). Zero-length
    /// segments are skipped.
    pub duration_ticks: u32,
    /// `-1` left, `0` neutral, `+1` right.
    pub move_x: f32,
    /// `-1` down, `0` neutral, `+1` up (Y-up field).
    pub move_y: f32,
    /// `true` while the tap action is held.
    pub tap: bool,
}

/// Mapped avatar controls for one tick: the digital axes plus the
/// held-tap flag. This is both the output of
/// [`controls_from_input`] and the desired-input type the bot
/// policy emits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AvatarControls {
    /// `axis("move_x")`: -1/0/+1.
    pub move_x: f32,
    /// `axis("move_y")`: -1/0/+1 (W positive = up).
    pub move_y: f32,
    /// `is_down("tap")`.
    pub tap: bool,
}

impl AvatarControls {
    /// No movement, no tap.
    pub const NEUTRAL: Self = Self {
        move_x: 0.0,
        move_y: 0.0,
        tap: false,
    };
}

/// Input bindings for the casual context: axis `move_x`
/// (`A` negative / `D` positive), axis `move_y` (`S` negative /
/// `W` positive, Y-up field), action `tap` on `Space`.
///
/// # Errors
/// Propagates any `dabi_input` binding error (none expected on a
/// fresh map with distinct controls).
pub fn casual_map() -> Result<InputMap, String> {
    let mut map = InputMap::new();
    let ctx = map
        .add_context("casual")
        .map_err(|e| format!("add casual context: {e}"))?;
    map.bind_axis(
        ctx,
        "move_x",
        Control::Key(KeyCode::A),
        Control::Key(KeyCode::D),
        0.0,
    )
    .map_err(|e| format!("bind move_x axis: {e}"))?;
    map.bind_axis(
        ctx,
        "move_y",
        Control::Key(KeyCode::S),
        Control::Key(KeyCode::W),
        0.0,
    )
    .map_err(|e| format!("bind move_y axis: {e}"))?;
    map.bind(ctx, "tap", Control::Key(KeyCode::Space))
        .map_err(|e| format!("bind tap action: {e}"))?;
    map.set_active_context("casual")
        .map_err(|e| format!("activate casual context: {e}"))?;
    Ok(map)
}

/// Map the current input state to avatar controls (the wiring this
/// sample demonstrates): signed axes for movement, `tap` down
/// while `Space` is held.
#[must_use]
pub fn controls_from_input(input: &InputState) -> AvatarControls {
    AvatarControls {
        move_x: input.axis("move_x"),
        move_y: input.axis("move_y"),
        tap: input.is_down("tap"),
    }
}

/// Feed the held-key state realising `desired` (press wanted keys,
/// release the rest). Called once per tick; repeat presses are
/// no-ops in `dabi_input`, and the capture rule reads the held
/// (`is_down`) state rather than press edges.
fn apply_desired_keys(input: &mut InputState, desired: &AvatarControls) {
    let wanted = [
        (KeyCode::A, desired.move_x < -0.5),
        (KeyCode::D, desired.move_x > 0.5),
        (KeyCode::S, desired.move_y < -0.5),
        (KeyCode::W, desired.move_y > 0.5),
        (KeyCode::Space, desired.tap),
    ];
    for (key, held) in wanted {
        input.feed(if held {
            InputEvent::KeyPressed(key)
        } else {
            InputEvent::KeyReleased(key)
        });
    }
}

fn validate_segment(segment: &InputSegment) -> Result<(), String> {
    // Bit-exact on purpose: `dabi_input` v1 digital axes return the
    // exact constants -1.0/0.0/1.0, so segment values must match.
    let digital = |value: f32| {
        matches!(
            value.to_bits(),
            x if x == (-1.0_f32).to_bits() || x == 0.0_f32.to_bits() || x == 1.0_f32.to_bits()
        )
    };
    if !digital(segment.move_x) || !digital(segment.move_y) {
        return Err(format!(
            "segment move_x/move_y must be digital (-1/0/1) for dabi_input v1 axes, \
             got move_x={} move_y={}",
            segment.move_x, segment.move_y
        ));
    }
    Ok(())
}

/// Cursor over a script: yields each segment's controls for its
/// ticks, skipping zero-length segments, then neutral controls
/// forever (ticks past the script end run with no input).
struct ScriptCursor<'a> {
    segments: &'a [InputSegment],
    index: usize,
    remaining_in_segment: u32,
}

impl<'a> ScriptCursor<'a> {
    fn new(segments: &'a [InputSegment]) -> Self {
        Self {
            segments,
            index: 0,
            remaining_in_segment: segments.first().map_or(0, |s| s.duration_ticks),
        }
    }

    fn next_desired(&mut self) -> AvatarControls {
        while self.index < self.segments.len() && self.remaining_in_segment == 0 {
            self.index += 1;
            if self.index < self.segments.len() {
                self.remaining_in_segment = self.segments[self.index].duration_ticks;
            }
        }
        if self.index >= self.segments.len() {
            return AvatarControls::NEUTRAL;
        }
        let segment = &self.segments[self.index];
        self.remaining_in_segment -= 1;
        AvatarControls {
            move_x: segment.move_x,
            move_y: segment.move_y,
            tap: segment.tap,
        }
    }
}

// ---------------------------------------------------------------------
// Bot demo driver (documented demo driver, not a player)
// ---------------------------------------------------------------------

/// The bot demo driver's per-tick policy: move digitally toward
/// the nearest live target (ties broken by spawn order) and hold
/// `tap` while already inside the capture radius of that target.
/// With no live targets the bot idles (`NEUTRAL`). The direction
/// decision uses the pre-move position; the sim captures after the
/// move, so a target entered this tick is tapped next tick at the
/// latest — deterministic either way. Part of the *demo script*,
/// not of the sim rules.
#[must_use]
pub fn bot_policy(pos: [f32; 2], targets: &[Target], config: &SimConfig) -> AvatarControls {
    let Some(nearest) = targets
        .iter()
        .min_by(|a, b| dist_sq(pos, a.pos).total_cmp(&dist_sq(pos, b.pos)))
    else {
        return AvatarControls::NEUTRAL;
    };
    AvatarControls {
        move_x: axis_toward(nearest.pos[0] - pos[0]),
        move_y: axis_toward(nearest.pos[1] - pos[1]),
        tap: capture_check(pos, nearest, config.capture_radius),
    }
}

/// Digital direction toward a positive/negative delta, with the
/// bot deadband around zero.
fn axis_toward(delta: f32) -> f32 {
    if delta > BOT_DEADBAND {
        1.0
    } else if delta < -BOT_DEADBAND {
        -1.0
    } else {
        0.0
    }
}

// ---------------------------------------------------------------------
// Simulation core
// ---------------------------------------------------------------------

/// Outcome of one run (see the crate docs for the rules).
#[derive(Debug, Clone, PartialEq)]
pub struct SimReport {
    /// Total points scored (saturating sum of per-capture points).
    pub final_score: u32,
    /// Targets captured.
    pub targets_hit: u32,
    /// Targets that expired unclicked (misses).
    pub targets_expired: u32,
    /// Highest combo count reached during the run (uncapped).
    pub max_combo: u32,
    /// Avatar centre position after the final tick (field units).
    pub final_position: [f32; 2],
    /// Fixed ticks executed (the effective budget; see the
    /// `effective_ticks` behaviour in the runners' docs).
    pub ticks_run: u32,
    /// Simulated seconds: `ticks_run * FIXED_DT`.
    pub duration_secs: f32,
}

/// The deterministic sim state shared by the scripted and bot
/// drivers. One [`Self::step`] is one tick of the documented
/// step order.
struct SimState {
    config: SimConfig,
    input: InputState,
    spawner: TargetSpawner,
    targets: Vec<Target>,
    pos: [f32; 2],
    score: u32,
    targets_hit: u32,
    targets_expired: u32,
    combo: u32,
    max_combo: u32,
    last_capture_tick: Option<u32>,
}

impl SimState {
    fn new(config: &SimConfig, seed: u32) -> Result<Self, String> {
        config.validate()?;
        Ok(Self {
            config: config.clone(),
            input: InputState::new(casual_map()?),
            spawner: TargetSpawner::new(seed),
            targets: Vec::new(),
            pos: config.start_position,
            score: 0,
            targets_hit: 0,
            targets_expired: 0,
            combo: 0,
            max_combo: 0,
            last_capture_tick: None,
        })
    }

    fn step(&mut self, desired: &AvatarControls, tick: u32) -> Result<(), String> {
        self.input.begin_frame();
        apply_desired_keys(&mut self.input, desired);

        if let Some(target) = self.spawner.next_target(&self.config, tick) {
            self.targets.push(target);
        }

        let before = self.targets.len();
        self.targets.retain(|target| target.expires_tick > tick);
        let expired_now = u32::try_from(before - self.targets.len()).unwrap_or(u32::MAX);
        self.targets_expired = self.targets_expired.saturating_add(expired_now);

        let controls = controls_from_input(&self.input);
        let step_x = controls.move_x * self.config.avatar_speed * FIXED_DT;
        let step_y = controls.move_y * self.config.avatar_speed * FIXED_DT;
        self.pos[0] = (self.pos[0] + step_x).clamp(0.0, self.config.field_width);
        self.pos[1] = (self.pos[1] + step_y).clamp(0.0, self.config.field_height);
        if !self.pos.iter().all(|c| c.is_finite()) {
            return Err(format!(
                "avatar position non-finite at tick {tick}: {:?}",
                self.pos
            ));
        }

        if controls.tap {
            let radius = self.config.capture_radius;
            let mut kept: Vec<Target> = Vec::with_capacity(self.targets.len());
            let mut captured: Vec<Target> = Vec::new();
            for target in self.targets.drain(..) {
                if capture_check(self.pos, &target, radius) {
                    captured.push(target);
                } else {
                    kept.push(target);
                }
            }
            self.targets = kept;
            for _victim in &captured {
                self.combo = combo_update(
                    self.combo,
                    self.last_capture_tick,
                    tick,
                    self.config.combo_window_ticks,
                );
                self.last_capture_tick = Some(tick);
                if self.combo > self.max_combo {
                    self.max_combo = self.combo;
                }
                self.score = self
                    .score
                    .saturating_add(capture_points(self.combo, &self.config));
                self.targets_hit = self.targets_hit.saturating_add(1);
            }
        }
        Ok(())
    }

    fn report(&self, ticks_run: u32) -> SimReport {
        #[allow(
            clippy::cast_precision_loss,
            reason = "run lengths here are far below 2^24 ticks; duration is a display value, tick counts stay exact integers"
        )]
        let duration_secs = ticks_run as f32 * FIXED_DT;
        SimReport {
            final_score: self.score,
            targets_hit: self.targets_hit,
            targets_expired: self.targets_expired,
            max_combo: self.max_combo,
            final_position: self.pos,
            ticks_run,
            duration_secs,
        }
    }
}

/// Shared scripted runner: validate, then step `effective` ticks
/// under the segment script (neutral padding past the script end,
/// truncation past the budget).
fn execute_scripted(
    config: &SimConfig,
    seed: u32,
    script: &[InputSegment],
    tick_budget: u32,
) -> Result<SimReport, String> {
    config.validate()?;
    for segment in script {
        validate_segment(segment)?;
    }
    let ticks = effective_ticks(config, tick_budget);
    let mut state = SimState::new(config, seed)?;
    let mut cursor = ScriptCursor::new(script);
    for tick in 0..ticks {
        let desired = cursor.next_desired();
        state.step(&desired, tick)?;
    }
    Ok(state.report(ticks))
}

/// Run the sim under an explicit [`SimConfig`] and scripted
/// [`InputSegment`]s (see the crate docs for segment semantics).
/// `tick_budget == 0` selects `config.duration_ticks`; otherwise
/// the run lasts exactly `tick_budget` ticks.
///
/// # Errors
/// Returns `Err` (never panics) when the config fails
/// [`SimConfig::validate`] or any segment has a non-digital
/// `move_x`/`move_y`, or (defensively) if the avatar position ever
/// becomes non-finite.
pub fn run_simulation_with_config(
    config: &SimConfig,
    seed: u32,
    script: &[InputSegment],
    tick_budget: u32,
) -> Result<SimReport, String> {
    execute_scripted(config, seed, script, tick_budget)
}

/// Run the sim under [`SimConfig::default`] (the documented v1
/// rules) and a scripted [`InputSegment`] sequence.
/// `tick_budget == 0` selects the default duration (1200 ticks).
///
/// # Errors
/// Same `Err` cases as [`run_simulation_with_config`].
pub fn run_simulation(
    seed: u32,
    script: &[InputSegment],
    tick_budget: u32,
) -> Result<SimReport, String> {
    execute_scripted(&SimConfig::default(), seed, script, tick_budget)
}

/// Run the bot demo under a custom config/seed/budget: each tick
/// the [`bot_policy`] homing driver emits the digital directions
/// and held tap fed into the same `InputState` wiring the scripted
/// runner uses. `tick_budget == 0` selects
/// `config.duration_ticks`.
///
/// # Errors
/// Same `Err` cases as [`run_simulation_with_config`].
pub fn run_bot_demo_with_config(
    config: &SimConfig,
    seed: u32,
    tick_budget: u32,
) -> Result<SimReport, String> {
    config.validate()?;
    let ticks = effective_ticks(config, tick_budget);
    let mut state = SimState::new(config, seed)?;
    for tick in 0..ticks {
        let desired = bot_policy(state.pos, &state.targets, &state.config);
        state.step(&desired, tick)?;
    }
    Ok(state.report(ticks))
}

/// Run the default bot demo: [`SimConfig::default`], seed
/// [`DEMO_SEED`], [`BOT_TICKS`] ticks. Deterministic; two calls
/// produce bit-identical reports on the same host.
///
/// # Errors
/// Same `Err` cases as [`run_simulation_with_config`] (none
/// expected for the static defaults).
pub fn run_bot_demo() -> Result<SimReport, String> {
    run_bot_demo_with_config(&SimConfig::default(), DEMO_SEED, BOT_TICKS)
}
