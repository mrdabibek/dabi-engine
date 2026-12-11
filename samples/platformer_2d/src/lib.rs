//! Platformer 2D sample (Tier-6 application library): deterministic
//! tile-platformer simulation plus the pure pieces of the windowed
//! sprite view.
//!
//! This slice is a *simulation + sprite-view composition* proof. The
//! headless path ([`run_simulation`]) is fully verified: a fixed-step
//! (1/60 s), pure-`f32`, no-RNG, no-clock simulation of a player AABB
//! running and jumping across a tile level built from ASCII rows. The
//! `--window` binary path (see `main.rs`) draws the same sim with
//! `dabi_render`'s sprite pipeline; it compiles and shares the
//! verified sim, but was deliberately **not launched** on a desktop
//! during development (IMPLEMENTED-UNVERIFIED at runtime).
//!
//! # Physics: manual tile AABB (v1, not Rapier)
//!
//! Player-vs-tile collision is hand-written in-sample: the player is
//! an AABB (half extents [`PLAYER_HALF_X`] x [`PLAYER_HALF_Y`], centre
//! [`Player::pos`]) and each solid tile is the unit rect
//! `[tx, tx+1] x [ty, ty+1]`. Integration is **axis-separated**
//! (move X, resolve X overlaps, then move Y, resolve Y overlaps), the
//! standard tile-platformer scheme: it gives wall stops on X and
//! landing/ceiling resolution on Y without corner-case tunneling at
//! `SPEED * FIXED_DT = 0.1` tiles/step. Rapier 2D integration is a
//! later slice (the crate currently pins only `rapier3d`); this
//! manual solver is deliberately small and deterministic, at the
//! cost of no slopes, no one-way platforms, no moving platforms, and
//! no coyote-time/jump-buffering (see README limitations).
//!
//! # Coordinates and the ASCII flip
//!
//! World coordinates are Y-up, in tile units (1 tile = 1 unit): tile
//! `(tx, ty)` occupies `[tx, tx+1] x [ty, ty+1]`, so `ty = 0` is the
//! bottom row and larger `ty` is higher. Level strings are given
//! **top row first** (the way a level reads on screen), and
//! [`TileMap::from_ascii`] flips them internally: input row `r`
//! (0 = first/top) becomes `ty = height - 1 - r`. Storage is
//! row-major with `solid[ty * width + tx]`. Out-of-bounds solidity
//! (documented decision, pinned by tests): `ty >= height` is empty
//! open sky, `ty < 0` is a solid floor, and `tx` outside
//! `[0, width)` is a solid side wall — so the player can neither
//! leave the level sideways nor fall out of the bottom.
//!
//! # Input and the arrow-key workaround
//!
//! [`default_map`] binds context `"game"`: axis `move_x` (`A`
//! negative / `D` positive — `dabi_input`'s `bind_axis` takes exactly
//! one negative/one positive control pair), discrete actions
//! `move_left`/`move_right` (arrow keys), and action `jump` (Space
//! and `ArrowUp`; rebinding the same action name adds controls). The
//! arrows therefore cannot join the `move_x` axis binding, so
//! [`Sim::step`] sums them in-sample:
//! `axis = clamp(axis("move_x") + (right - left), -1, 1)` using the
//! named-action queries. This is a sample-local workaround for the
//! single-pair axis API, documented here rather than patched in
//! `dabi_input` (out of this slice's ownership).

#![forbid(unsafe_code)]

use dabi_input::{Control, InputEvent, InputMap, InputState, KeyCode};

/// Fixed simulation step (seconds): 60 steps per simulated second.
pub const FIXED_DT: f32 = 1.0 / 60.0;
/// Gravity in tiles/s^2 (negative = downward, Y-up world).
pub const GRAVITY: f32 = -30.0;
/// Horizontal run speed at full axis deflection, tiles/s.
pub const SPEED: f32 = 6.0;
/// Vertical velocity set by a grounded jump, tiles/s. With
/// [`GRAVITY`] the continuous jump apex is `v^2 / 2g = 2.4` tiles
/// (the discrete semi-implicit step lands slightly below that), so
/// platforms up to 2 tiles above the take-off surface are reachable.
pub const JUMP_VELOCITY: f32 = 12.0;
/// Player AABB half extents `[x, y]` in tiles. The player is
/// `0.6` wide by `0.9` tall — narrower than a tile, so it fits
/// 1-tile gaps and steps.
pub const PLAYER_HALF: [f32; 2] = [0.3, 0.45];
/// Terminal falling speed (tiles/s, negative); prevents tunneling
/// through one-tile floors at large fall heights.
const MAX_FALL_SPEED: f32 = -40.0;
/// Fixed steps in one [`run_simulation`] run (600 = 10 s).
pub const TOTAL_STEPS: u32 = 600;
/// Goal zone: `player.pos.x > GOAL_X` counts as reached (the goal
/// ledge spans tiles `tx = 11..=15`, so `x > 14` is on the ledge).
pub const GOAL_X: f32 = 14.0;

/// The demo level, ASCII rows **top first** (see the crate-level
/// flip note), 16x9. A staircase of single-tile steps climbs from
/// the floor (rows `ty = 0,1` solid) to a goal ledge at `ty = 6`:
/// each step is 1 tile higher than the previous and horizontally
/// adjacent, so every hop is well inside the 2.4-tile jump apex.
pub const LEVEL_ASCII: [&str; 9] = [
    "................",
    "................",
    "...........#####",
    ".........##.....",
    ".......##.......",
    ".....##.........",
    "...##...........",
    "################",
    "################",
];

/// Player spawn (centre, tile units) for the demo level: drops onto
/// the floor (top at `y = 2`) at the left edge.
pub const SPAWN: [f32; 2] = [1.5, 5.0];

/// A tile map in world coordinates (Y-up; `ty = 0` is the bottom
/// row). `solid` is row-major: `solid[ty * width + tx]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TileMap {
    /// Map width in tiles.
    pub width: usize,
    /// Map height in tiles.
    pub height: usize,
    /// Row-major solidity, length `width * height`.
    pub solid: Vec<bool>,
}

impl TileMap {
    /// Build a map from ASCII rows given **top first**: `'#'` is
    /// solid, `'.'` is empty. Row `r` (0 = top) maps to world
    /// `ty = height - 1 - r` (see crate docs for the flip).
    ///
    /// # Errors
    /// Returns `Err` (never panics) for: no rows, a zero-width first
    /// row, ragged rows (widths differ), or any character other
    /// than `'#'`/`'.'`.
    pub fn from_ascii(rows: &[&str]) -> Result<Self, String> {
        let Some(first) = rows.first() else {
            return Err("level has no rows".to_owned());
        };
        let width = first.chars().count();
        if width == 0 {
            return Err("level rows must be non-empty".to_owned());
        }
        let height = rows.len();
        let mut solid = vec![false; width * height];
        for (r, row) in rows.iter().enumerate() {
            if row.chars().count() != width {
                return Err(format!(
                    "ragged level row {r}: width {} != {width}",
                    row.chars().count()
                ));
            }
            let ty = height - 1 - r;
            for (tx, ch) in row.chars().enumerate() {
                let cell = match ch {
                    '#' => true,
                    '.' => false,
                    other => {
                        return Err(format!(
                            "invalid level character {other:?} at row {r}, column {tx} \
                             (want '#' or '.')"
                        ));
                    }
                };
                solid[ty * width + tx] = cell;
            }
        }
        Ok(Self {
            width,
            height,
            solid,
        })
    }

    /// Is tile `(tx, ty)` solid? Out-of-bounds rules (documented
    /// decision): above the map (`ty >= height`) is empty; below
    /// (`ty < 0`) is a solid floor; outside `[0, width)` on x is a
    /// solid side wall. The `ty` checks run first, so sky above a
    /// side wall reads empty.
    #[must_use]
    pub fn is_solid(&self, tx: i32, ty: i32) -> bool {
        let height = i32::try_from(self.height).unwrap_or(i32::MAX);
        if ty >= height {
            return false;
        }
        if ty < 0 {
            return true;
        }
        let width = i32::try_from(self.width).unwrap_or(i32::MAX);
        if tx < 0 || tx >= width {
            return true;
        }
        let index =
            usize::try_from(ty).unwrap_or(0) * self.width + usize::try_from(tx).unwrap_or(0);
        self.solid.get(index).copied().unwrap_or(false)
    }

    /// Alias of [`Self::is_solid`] (same out-of-bounds rules):
    /// the solidity of the tile containing tile coordinates
    /// `(tx, ty)`.
    #[must_use]
    pub fn tile_at(&self, tx: i32, ty: i32) -> bool {
        self.is_solid(tx, ty)
    }

    /// Solidity of the world-space tile containing point `(x, y)`
    /// (tile `(floor(x), floor(y))`).
    #[must_use]
    pub fn solid_at_point(&self, x: f32, y: f32) -> bool {
        self.is_solid(floor_to_i32(x), floor_to_i32(y))
    }
}

/// The player avatar: an axis-aligned box integrated by [`Sim`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Player {
    /// Centre position in tile units (world Y-up).
    pub pos: [f32; 2],
    /// Velocity in tiles/s. `vel[0]` is recomputed from input every
    /// step (arcade drive); `vel[1]` is gravity/jump owned.
    pub vel: [f32; 2],
    /// True when the last Y resolution landed the player on a tile
    /// top. Jump input only fires while grounded (previous step).
    pub grounded: bool,
}

/// The deterministic platformer simulation state.
#[derive(Debug, Clone)]
pub struct Sim {
    /// The level being simulated.
    pub map: TileMap,
    /// The player.
    pub player: Player,
    /// Simulated seconds elapsed (`steps * FIXED_DT`, accumulated
    /// in `f32` — deterministic for a fixed step count).
    pub time: f32,
}

impl Sim {
    /// Create a sim at `spawn` (player centre, tile units) with zero
    /// velocity, not grounded. The spawn point must not overlap a
    /// solid tile (the axis-separated resolver assumes a
    /// non-overlapping start).
    #[must_use]
    pub fn new(map: TileMap, spawn: [f32; 2]) -> Self {
        Self {
            map,
            player: Player {
                pos: spawn,
                vel: [0.0, 0.0],
                grounded: false,
            },
            time: 0.0,
        }
    }

    /// Advance one fixed step ([`FIXED_DT`]) under `input`.
    ///
    /// Order (deterministic, pure `f32`):
    /// 1. `vel.x = clamp(axis(move_x) + arrows) * SPEED` (see the
    ///    crate-level arrow workaround).
    /// 2. If grounded (previous step) and `just_pressed("jump")`,
    ///    `vel.y = JUMP_VELOCITY`.
    /// 3. `vel.y += GRAVITY * dt`, clamped to [`MAX_FALL_SPEED`].
    /// 4. Move X by `vel.x * dt`; if the AABB now strictly overlaps
    ///    any solid tile, push back to the nearest tile face and
    ///    zero `vel.x`.
    /// 5. Move Y by `vel.y * dt`; resolve similarly — landing from
    ///    above sets `grounded` and zeroes `vel.y`, hitting a
    ///    ceiling zeroes `vel.y` without grounding.
    ///
    /// Standing still re-lands every step (gravity pulls the player
    /// into the floor each step and the resolver pushes out), which
    /// is what keeps `grounded` continuously true on a surface.
    pub fn step(&mut self, input: &InputState) {
        self.time += FIXED_DT;
        let player = &mut self.player;

        let arrow_axis =
            f32::from(input.is_down("move_right")) - f32::from(input.is_down("move_left"));
        let axis = (input.axis("move_x") + arrow_axis).clamp(-1.0, 1.0);
        player.vel[0] = axis * SPEED;

        if player.grounded && input.just_pressed("jump") {
            player.vel[1] = JUMP_VELOCITY;
        }
        player.vel[1] = (player.vel[1] + GRAVITY * FIXED_DT).max(MAX_FALL_SPEED);

        // --- X axis: move, then resolve overlaps horizontally. ---
        player.pos[0] += player.vel[0] * FIXED_DT;
        if player.vel[0] != 0.0 {
            let hits = overlapping_solid_tiles(&self.map, player.pos);
            if !hits.is_empty() {
                if player.vel[0] > 0.0 {
                    let face = hits
                        .iter()
                        .map(|&(tx, _)| tile_to_f32(tx))
                        .fold(f32::INFINITY, f32::min);
                    player.pos[0] = face - PLAYER_HALF[0];
                } else {
                    let face = hits
                        .iter()
                        .map(|&(tx, _)| tile_to_f32(tx) + 1.0)
                        .fold(f32::NEG_INFINITY, f32::max);
                    player.pos[0] = face + PLAYER_HALF[0];
                }
                player.vel[0] = 0.0;
            }
        }

        // --- Y axis: move, then resolve overlaps vertically. ---
        player.pos[1] += player.vel[1] * FIXED_DT;
        player.grounded = false;
        if player.vel[1] != 0.0 {
            let hits = overlapping_solid_tiles(&self.map, player.pos);
            if !hits.is_empty() {
                if player.vel[1] < 0.0 {
                    let top = hits
                        .iter()
                        .map(|&(_, ty)| tile_to_f32(ty) + 1.0)
                        .fold(f32::NEG_INFINITY, f32::max);
                    player.pos[1] = top + PLAYER_HALF[1];
                    player.grounded = true;
                } else {
                    let bottom = hits
                        .iter()
                        .map(|&(_, ty)| tile_to_f32(ty))
                        .fold(f32::INFINITY, f32::min);
                    player.pos[1] = bottom - PLAYER_HALF[1];
                }
                player.vel[1] = 0.0;
            }
        }
    }
}

/// All solid tiles strictly overlapped by an AABB centred at `pos`
/// with extents [`PLAYER_HALF`]. "Strict" means merely touching a
/// tile face (resting contact) does not count as overlap, which is
/// what lets the player stand on a floor and slide along walls.
fn overlapping_solid_tiles(map: &TileMap, pos: [f32; 2]) -> Vec<(i32, i32)> {
    let min_x = pos[0] - PLAYER_HALF[0];
    let max_x = pos[0] + PLAYER_HALF[0];
    let min_y = pos[1] - PLAYER_HALF[1];
    let max_y = pos[1] + PLAYER_HALF[1];
    let mut hits = Vec::new();
    for ty in floor_to_i32(min_y)..=floor_to_i32(max_y) {
        for tx in floor_to_i32(min_x)..=floor_to_i32(max_x) {
            let (left, right) = (tile_to_f32(tx), tile_to_f32(tx) + 1.0);
            let (bottom, top) = (tile_to_f32(ty), tile_to_f32(ty) + 1.0);
            let overlaps = min_x < right && max_x > left && min_y < top && max_y > bottom;
            if overlaps && map.is_solid(tx, ty) {
                hits.push((tx, ty));
            }
        }
    }
    hits
}

/// `floor(value)` as an `i32` tile coordinate. Gameplay positions
/// are bounded to the level (plus one tile), so the saturating cast
/// never engages in practice; it exists to keep this helper total.
#[allow(clippy::cast_possible_truncation)]
fn floor_to_i32(value: f32) -> i32 {
    value.floor() as i32
}

/// Tile coordinate as `f32`. Levels here are at most tens of tiles,
/// far below 2^24, so the conversion is exact.
#[allow(clippy::cast_precision_loss)]
fn tile_to_f32(value: i32) -> f32 {
    value as f32
}

/// Non-negative size as `f32` (same exactness argument as
/// [`tile_to_f32`]).
#[allow(clippy::cast_precision_loss)]
fn size_to_f32(value: usize) -> f32 {
    value as f32
}

/// Build the sample's input map: context `"game"` (active) with
/// axis `move_x` (`A`/`D`), discrete arrow actions `move_left` /
/// `move_right`, and `jump` on Space + `ArrowUp` (see the crate-level
/// arrow workaround for why the arrows are actions, not axis poles).
///
/// # Panics
/// Panics only if a static binding against this fresh map fails —
/// impossible by construction (distinct controls, new context);
/// kept infallible-by-construction like the samples' other default
/// maps rather than threading a `Result` through every caller.
#[must_use]
pub fn default_map() -> InputMap {
    let mut map = InputMap::new();
    let ctx = map
        .add_context("game")
        .expect("fresh map: game context is new");
    map.bind_axis(
        ctx,
        "move_x",
        Control::Key(KeyCode::A),
        Control::Key(KeyCode::D),
        0.0,
    )
    .expect("fresh map: move_x poles are unbound");
    for (action, code) in [
        ("move_left", KeyCode::ArrowLeft),
        ("move_right", KeyCode::ArrowRight),
        ("jump", KeyCode::Space),
        ("jump", KeyCode::ArrowUp),
    ] {
        map.bind(ctx, action, Control::Key(code))
            .expect("fresh map: static bindings do not conflict");
    }
    map.set_active_context("game")
        .expect("game context was just created");
    map
}

/// Outcome of one [`run_simulation`] run.
#[derive(Debug, Clone, PartialEq)]
pub struct SimResult {
    /// Player centre recorded at spawn (step 0) and after every 60
    /// steps: indices are step counts `0, 60, …, 600` (11 entries).
    pub trajectory: Vec<[f32; 2]>,
    /// Player centre after the final step (same value as the last
    /// trajectory entry).
    pub final_pos: [f32; 2],
    /// Grounded state after the final step. A returned result is
    /// always grounded (an ungrounded ending is an `Err`).
    pub grounded: bool,
    /// True iff the player centre crossed `x > GOAL_X` at any point
    /// during the run.
    pub goal_reached: bool,
    /// Highest player-centre `y` observed at any step (including
    /// spawn), in tile units.
    pub trajectory_max_y: f32,
    /// Fixed steps executed (always [`TOTAL_STEPS`] on success).
    pub steps: u32,
}

/// Synthetic-driver probe: should the scripted runner jump this
/// step? True when grounded and either a wall tile blocks the body
/// just ahead (probed 0.6 tiles past the leading edge so the jump
/// starts early enough to clear the corner) or the support tile
/// ahead-below is missing (ledge edge / gap). Deterministic pure
/// function of sim state; part of the *script*, not of [`Sim::step`].
fn bot_wants_jump(sim: &Sim) -> bool {
    if !sim.player.grounded {
        return false;
    }
    let (px, py) = (sim.player.pos[0], sim.player.pos[1]);
    let probe_x = px + PLAYER_HALF[0] + 0.6;
    let wall_ahead = sim.map.solid_at_point(probe_x, py)
        || sim.map.solid_at_point(probe_x, py + PLAYER_HALF[1] * 0.8);
    let support_ahead = sim.map.solid_at_point(probe_x, py - PLAYER_HALF[1] - 0.05);
    wall_ahead || !support_ahead
}

/// Run the full deterministic headless simulation and return its
/// measured result. No clock, no RNG, no platform events: two calls
/// produce bit-identical trajectories (asserted in the tests).
///
/// Script (600 fixed steps): `D` is held from step 0 and the player
/// runs right; a synthetic bot driver ([`bot_wants_jump`]) presses
/// Space for exactly one frame whenever a wall or ledge edge lies
/// ahead while grounded, hopping up the [`LEVEL_ASCII`] staircase.
/// Once the goal zone (`x > GOAL_X`) is passed by a 0.5-tile margin,
/// `D` is released and the player settles on the goal ledge for the
/// remaining steps (so the final `x` sits unambiguously past the
/// goal line, not a rounding hair past it).
///
/// # Errors
/// Returns `Err` (never panics) if the level fails to parse, the
/// player was never grounded, the goal was never reached, or the
/// final position is non-finite / outside the level bounds.
pub fn run_simulation() -> Result<SimResult, String> {
    let map = TileMap::from_ascii(&LEVEL_ASCII)?;
    let mut sim = Sim::new(map, SPAWN);
    let mut input = InputState::new(default_map());

    let mut trajectory = vec![sim.player.pos];
    let mut ever_grounded = false;
    let mut goal_reached = false;
    let mut trajectory_max_y = sim.player.pos[1];
    let mut driving = true;
    let mut jump_held = false;

    for step in 0..TOTAL_STEPS {
        input.begin_frame();
        if step == 0 {
            input.feed(InputEvent::KeyPressed(KeyCode::D));
        }
        if driving && sim.player.pos[0] > GOAL_X + 0.5 {
            input.feed(InputEvent::KeyReleased(KeyCode::D));
            driving = false;
        }
        let want_jump = driving && bot_wants_jump(&sim);
        if want_jump && !jump_held {
            input.feed(InputEvent::KeyPressed(KeyCode::Space));
            jump_held = true;
        } else if !want_jump && jump_held {
            input.feed(InputEvent::KeyReleased(KeyCode::Space));
            jump_held = false;
        }

        sim.step(&input);

        ever_grounded |= sim.player.grounded;
        goal_reached |= sim.player.pos[0] > GOAL_X;
        trajectory_max_y = trajectory_max_y.max(sim.player.pos[1]);
        if (step + 1) % 60 == 0 {
            trajectory.push(sim.player.pos);
        }
    }

    let final_pos = sim.player.pos;
    let height = size_to_f32(sim.map.height);
    if !ever_grounded {
        return Err("player was never grounded during the run".to_owned());
    }
    if !goal_reached {
        return Err(format!(
            "goal zone never reached: final x={} (want > {GOAL_X})",
            final_pos[0]
        ));
    }
    if !final_pos.iter().all(|c| c.is_finite()) || final_pos[1] < 0.0 || final_pos[1] > height {
        return Err(format!(
            "final position {final_pos:?} outside level bounds (height {height})"
        ));
    }
    if !sim.player.grounded {
        return Err(format!(
            "player not grounded at end: final pos {final_pos:?}"
        ));
    }

    Ok(SimResult {
        trajectory,
        final_pos,
        grounded: sim.player.grounded,
        goal_reached,
        trajectory_max_y,
        steps: TOTAL_STEPS,
    })
}

/// Build a fresh demo sim (level + spawn) for the windowed view.
/// Same level/spawn as [`run_simulation`].
///
/// # Errors
/// Propagates the [`TileMap::from_ascii`] error for
/// [`LEVEL_ASCII`] (impossible by construction; kept fallible so
/// setup never panics).
pub fn demo_sim() -> Result<Sim, String> {
    Ok(Sim::new(TileMap::from_ascii(&LEVEL_ASCII)?, SPAWN))
}

#[cfg(test)]
mod tests {
    use super::{
        FIXED_DT, GOAL_X, LEVEL_ASCII, PLAYER_HALF, Sim, SimResult, TOTAL_STEPS, TileMap,
        default_map, run_simulation,
    };
    use dabi_input::{InputEvent, InputState, KeyCode};

    /// Bits of a position, for exact determinism comparison.
    fn bits(pos: [f32; 2]) -> [u32; 2] {
        pos.map(f32::to_bits)
    }

    fn make_input() -> InputState {
        InputState::new(default_map())
    }

    /// Flat-floor map, 8 wide 3 high: floor row `ty = 0` solid, so
    /// the resting centre height is `1 + PLAYER_HALF[1] = 1.45`.
    fn flat_map() -> TileMap {
        TileMap::from_ascii(&["........", "........", "########"]).expect("flat map parses")
    }

    /// Step with no input until grounded (bounded), asserting the
    /// settle actually happens.
    fn settle(sim: &mut Sim, input: &mut InputState) {
        for _ in 0..240 {
            input.begin_frame();
            sim.step(input);
            if sim.player.grounded {
                return;
            }
        }
        panic!("never grounded at {:?}", sim.player.pos);
    }

    #[test]
    fn ascii_parse_dims_flip_and_oob_rules() {
        // Top-first rows: "#." is the TOP row (ty=1), ".." the bottom.
        let map = TileMap::from_ascii(&["#.", ".."]).expect("parses");
        assert_eq!((map.width, map.height), (2, 2));
        assert!(map.is_solid(0, 1), "top-left '#' lands at ty=1 (flip)");
        assert!(!map.is_solid(1, 1));
        assert!(!map.is_solid(0, 0));
        assert!(!map.is_solid(1, 0));
        // Documented OOB: sky empty, under-map floor solid, sides solid.
        assert!(!map.is_solid(0, 2), "above the map is empty sky");
        assert!(!map.is_solid(99, 99), "sky wins over side wall above map");
        assert!(map.is_solid(0, -1), "below the map is solid floor");
        assert!(map.is_solid(-1, 0), "left of the map is a solid wall");
        assert!(map.is_solid(2, 1), "right of the map is a solid wall");
        assert!(
            map.tile_at(0, 1) && !map.tile_at(1, 0),
            "tile_at alias agrees"
        );
    }

    #[test]
    fn ascii_parse_rejects_ragged_empty_and_bad_chars() {
        assert!(TileMap::from_ascii(&[]).is_err(), "no rows is an error");
        assert!(
            TileMap::from_ascii(&[""]).is_err(),
            "zero width is an error"
        );
        assert!(
            TileMap::from_ascii(&["##", "#"]).is_err(),
            "ragged rows are an error"
        );
        assert!(
            TileMap::from_ascii(&["#x"]).is_err(),
            "unknown characters are an error"
        );
    }

    #[test]
    fn demo_level_is_16x9_with_staircase_and_goal_ledge() {
        let map = TileMap::from_ascii(&LEVEL_ASCII).expect("demo level parses");
        assert_eq!((map.width, map.height), (16, 9));
        // Floor rows ty=0,1 fully solid; goal ledge ty=6 tx=11..=15.
        assert!(map.is_solid(0, 0) && map.is_solid(15, 1));
        assert!(map.is_solid(11, 6) && map.is_solid(15, 6));
        assert!(!map.is_solid(10, 6), "ledge starts at tx=11");
        // Staircase steps ty=2..=5 at tx 3-4, 5-6, 7-8, 9-10.
        for (ty, tx) in [(2, 3), (3, 5), (4, 7), (5, 9)] {
            assert!(map.is_solid(tx, ty), "stair step ty={ty} tx={tx}");
            assert!(map.is_solid(tx + 1, ty), "stair step ty={ty} tx={}", tx + 1);
        }
        assert_eq!(GOAL_X, 14.0);
    }

    #[test]
    fn gravity_falls_to_floor_and_grounds() {
        let mut sim = Sim::new(flat_map(), [1.5, 2.5]);
        let mut input = make_input();
        settle(&mut sim, &mut input);
        let rest_y = 1.0 + PLAYER_HALF[1];
        assert!(sim.player.grounded);
        assert!(
            (sim.player.pos[1] - rest_y).abs() < 1e-4,
            "resting y={} want {rest_y} (floor top 1 + half 0.45)",
            sim.player.pos[1]
        );
        assert_eq!(sim.player.vel[1], 0.0, "landing zeroes vy");
        assert!(sim.time > FIXED_DT, "settle advanced sim time");
    }

    #[test]
    fn jump_arc_rises_over_a_tile_then_lands() {
        let mut sim = Sim::new(flat_map(), [1.5, 2.5]);
        let mut input = make_input();
        settle(&mut sim, &mut input);
        let ground_y = sim.player.pos[1];

        // One-frame Space press while grounded.
        input.begin_frame();
        input.feed(InputEvent::KeyPressed(KeyCode::Space));
        sim.step(&input);
        assert!(
            sim.player.vel[1] > 0.0,
            "jump step vy={} (want upward)",
            sim.player.vel[1]
        );
        input.begin_frame();
        input.feed(InputEvent::KeyReleased(KeyCode::Space));

        let mut max_y = sim.player.pos[1];
        let mut landed = false;
        for _ in 0..240 {
            input.begin_frame();
            sim.step(&input);
            max_y = max_y.max(sim.player.pos[1]);
            if sim.player.grounded {
                landed = true;
                break;
            }
        }
        assert!(landed, "player lands after the jump");
        assert!(
            max_y > ground_y + 1.0,
            "jump apex {max_y} must exceed one tile above ground {ground_y}"
        );
        assert!(
            (sim.player.pos[1] - ground_y).abs() < 1e-4,
            "lands back at ground height"
        );
    }

    #[test]
    fn no_double_jump_while_airborne() {
        let mut sim = Sim::new(flat_map(), [1.5, 2.5]);
        let mut input = make_input();
        settle(&mut sim, &mut input);
        input.begin_frame();
        input.feed(InputEvent::KeyPressed(KeyCode::Space));
        sim.step(&input);
        let vy_after_jump = sim.player.vel[1];
        // Release + re-press Space mid-air: just_pressed fires again
        // but the player is not grounded, so vy only gains gravity.
        input.begin_frame();
        input.feed(InputEvent::KeyReleased(KeyCode::Space));
        input.feed(InputEvent::KeyPressed(KeyCode::Space));
        assert!(input.just_pressed("jump"));
        sim.step(&input);
        assert!(
            sim.player.vel[1] < vy_after_jump,
            "airborne re-press must not re-boost: {} !< {vy_after_jump}",
            sim.player.vel[1]
        );
    }

    #[test]
    fn running_into_wall_stops_at_tile_face() {
        // Wall column tx=3 (ty=1,2) on a floor; player runs right.
        let map = TileMap::from_ascii(&["......", "...#..", "...#..", "######"])
            .expect("wall map parses");
        let mut sim = Sim::new(map, [1.5, 2.5]);
        let mut input = make_input();
        settle(&mut sim, &mut input);
        input.begin_frame();
        input.feed(InputEvent::KeyPressed(KeyCode::D));
        for _ in 0..240 {
            input.begin_frame();
            sim.step(&input);
        }
        let stop_x = 3.0 - PLAYER_HALF[0];
        assert!(sim.player.grounded, "still grounded against the wall");
        assert!(
            (sim.player.pos[0] - stop_x).abs() < 1e-4,
            "x={} want wall face stop {stop_x}",
            sim.player.pos[0]
        );
    }

    #[test]
    fn fall_through_pit_gap_lands_on_lower_floor() {
        // Upper floor (ty=1) has a 2-wide gap at tx=2,3 over ty=0.
        let map = TileMap::from_ascii(&[".....", "##..#", "#####"]).expect("pit map parses");
        let mut sim = Sim::new(map, [2.5, 2.5]);
        let mut input = make_input();
        settle(&mut sim, &mut input);
        let rest_y = 1.0 + PLAYER_HALF[1];
        assert!(
            (sim.player.pos[1] - rest_y).abs() < 1e-4,
            "y={} want lower-floor rest {rest_y}",
            sim.player.pos[1]
        );
    }

    #[test]
    fn arrow_keys_add_to_move_x_axis() {
        // ArrowRight alone (no A/D) drives right at full SPEED.
        let mut sim = Sim::new(flat_map(), [4.0, 2.5]);
        let mut input = make_input();
        settle(&mut sim, &mut input);
        let start_x = sim.player.pos[0];
        input.begin_frame();
        input.feed(InputEvent::KeyPressed(KeyCode::ArrowRight));
        sim.step(&input);
        assert!(
            sim.player.vel[0] > 0.0 && sim.player.pos[0] > start_x,
            "ArrowRight must move right (vel.x={}, x {} -> {})",
            sim.player.vel[0],
            start_x,
            sim.player.pos[0]
        );
        // ArrowLeft alone drives left.
        let mut sim = Sim::new(flat_map(), [4.0, 2.5]);
        let mut input = make_input();
        settle(&mut sim, &mut input);
        let start_x = sim.player.pos[0];
        input.begin_frame();
        input.feed(InputEvent::KeyPressed(KeyCode::ArrowLeft));
        sim.step(&input);
        assert!(
            sim.player.vel[0] < 0.0 && sim.player.pos[0] < start_x,
            "ArrowLeft must move left (vel.x={}, x {} -> {})",
            sim.player.vel[0],
            start_x,
            sim.player.pos[0]
        );
        // A+D cancel on the axis; adding ArrowRight sums then clamps.
        let mut input = make_input();
        input.feed(InputEvent::KeyPressed(KeyCode::A));
        input.feed(InputEvent::KeyPressed(KeyCode::D));
        assert_eq!(input.axis("move_x"), 0.0, "both poles held cancel");
        input.feed(InputEvent::KeyPressed(KeyCode::ArrowRight));
        let mut sim = Sim::new(flat_map(), [4.0, 2.5]);
        settle(&mut sim, &mut input);
        let start_x = sim.player.pos[0];
        sim.step(&input);
        assert!(
            sim.player.pos[0] > start_x,
            "arrow addition wins after axis cancellation"
        );
    }

    #[test]
    fn scripted_run_reaches_goal_grounded_on_ledge() {
        let result = run_simulation().expect("scripted run succeeds");
        assert_eq!(result.steps, TOTAL_STEPS);
        assert_eq!(result.trajectory.len(), 11, "spawn + every 60 of 600");
        assert_eq!(result.trajectory[0], super::SPAWN);
        assert!(result.goal_reached, "player crossed x > {GOAL_X}");
        assert!(result.grounded, "ends grounded on the goal ledge");
        assert!(
            result.final_pos[0] > GOAL_X && result.final_pos[0] < 16.0,
            "final x={} must be on the ledge past the goal line",
            result.final_pos[0]
        );
        // Ledge top is ty=6 -> 7.0; resting centre 7.45.
        assert!(
            (result.final_pos[1] - 7.45).abs() < 0.01,
            "final y={} want ledge rest 7.45",
            result.final_pos[1]
        );
        assert!(
            result.trajectory_max_y > 7.45,
            "stair-climb jumps peak above the ledge rest height (max {})",
            result.trajectory_max_y
        );
        assert_eq!(
            bits(result.final_pos),
            bits(*result.trajectory.last().expect("non-empty"))
        );
    }

    #[test]
    fn scripted_run_determinism_two_runs_bit_identical() {
        let first: SimResult = run_simulation().expect("first run");
        let second = run_simulation().expect("second run");
        assert_eq!(first.trajectory.len(), second.trajectory.len());
        for (index, (a, b)) in first
            .trajectory
            .iter()
            .zip(second.trajectory.iter())
            .enumerate()
        {
            assert_eq!(
                bits(*a),
                bits(*b),
                "trajectory[{index}] diverged: {a:?} vs {b:?}"
            );
        }
        assert_eq!(bits(first.final_pos), bits(second.final_pos));
        assert_eq!(
            first.trajectory_max_y.to_bits(),
            second.trajectory_max_y.to_bits()
        );
        assert_eq!(first.goal_reached, second.goal_reached);
        assert_eq!(first.grounded, second.grounded);
    }
}
