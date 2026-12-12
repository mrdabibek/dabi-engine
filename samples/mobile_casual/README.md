# mobile_casual — deterministic headless target rush

Deterministic headless slice of a casual "target rush" loop: targets
spawn on a 20×20 field from a seeded spawner, an avatar runs under
scripted digital input through the real `dabi_input` wiring, a held
tap captures targets inside a radius, targets expire after a
lifetime, and chaining captures inside a combo window raises the
score multiplier. No window, no rendering, no touch device, no wall
clock — fixed-step simulation only (60 Hz).

## Run

```sh
cargo run -q -p mobile_casual
cargo test -p mobile_casual
```

Expected output (measured values on this host):

```text
final_position=(16.6667, 15.7333)
final_score=1080 targets_hit=17 targets_expired=1 max_combo=17
ticks=1200 duration_secs=20.0000
SIM_OK score=1080 hits=17 expired=1 max_combo=17 ticks=1200
```

Exit code is 1 with the reason on stderr if any internal demo
expectation fails (fewer than 3 hits, zero score, non-finite final
position, or not the full 1200 ticks); 2 on a usage error
(`mobile_casual [demo]`, `-h` prints usage).

## What it demonstrates

- `dabi_input` wiring: a feeder pushes abstract `InputEvent`s
  (`A`/`D`/`W`/`S`/`Space`) into a real `InputState` (context
  `casual`) every tick, and each tick the state is mapped to
  `AvatarControls` (`move_x = axis("move_x")`, `move_y =
  axis("move_y")`, `tap = is_down("tap")`). `dabi_input` v1 axes
  are digital (exactly −1/0/+1), so scripted moves are digital
  only — the same constraint `vehicle_drive` documents.
- Determinism: a std-only LCG spawner (Numerical Recipes constants,
  in-sample — no RNG dependency) plus pure `f32` arithmetic. Two
  runs with the same seed and script reproduce bit-identical
  reports (asserted by tests). Cross-platform lockstep is not
  claimed; same-host bit-identity is pinned.
- No engine crates beyond `dabi_input` are needed: positions are
  plain `[f32; 2]` (as in `platformer_2d`'s sim), and there is no
  rendering/physics in this headless slice.

## Game rules (v1 defaults, `SimConfig::default`)

- Field 20×20 units, Y-up, avatar starts at the centre `(10, 10)`
  and is clamped inside the field. Speed 8 units/s at full
  deflection; axes are independent (diagonals are faster — arcade
  drive, no normalisation).
- Spawning: first target at tick 0, then every
  `max(30, 90 − floor(elapsed_secs × 3))` ticks (spawn-interval
  base 90 ticks = 1.5 s, ramp 3 ticks/s, floor 30 ticks = 0.5 s;
  the floor is reached at 20 s nominally). Positions are uniform
  in the field from the LCG.
- Lifetime 300 ticks (5 s): unclaimed targets expire at the start
  of tick `spawn + 300` and count as misses.
- Capture: while `tap` (Space) is held, every target within the
  capture radius 1.25 units (Euclidean, boundary inclusive) is
  captured that tick, in spawn order.
- Combo/score: a capture continues the combo when the previous
  capture was at most 180 ticks (3 s, inclusive) ago, otherwise
  the combo restarts at 1. Each capture scores
  `10 × min(combo, 8)`.

Step order per tick: feed keys → spawn if due → expire →
move/clamp → tap-capture. Full details in the `lib.rs` crate docs.

## Controls: bot driver vs manual play

There is **no windowed or touch input in v1** — this is a headless
simulation only (honest limit). The default run is driven by the
built-in demo bot (`bot_policy`): each tick it picks the nearest
live target, emits digital directions toward it (`A`/`D`/`W`/`S`
events, with a 0.05-unit deadband) and holds `tap` while already
inside the capture radius. The bot is a demo driver, not a player;
it exists so the default run deterministically captures targets
without a hand-tuned open-loop path. Library users can instead
drive [`run_simulation`] with an [`InputSegment`] script (segments
apply at tick boundaries; ticks past the script end run neutral,
longer scripts are truncated), exactly like `vehicle_drive`.

Measured default demo run (seed 42, 1200 ticks = 20 s): **score
1080, 17 hits, 1 expiry, max combo 17** — the multiplier is capped
at ×8, so scores above combo 8 are `10 × 8` per capture
(`10 × (1+2+…+8) + 9 × 80 = 1080`).

## Tests (`tests/sim.rs`, 12 tests)

- Determinism: two scripted runs (seed 7, 600 ticks) bit-identical
  (final position and duration by `to_bits`; counters equal).
- Spawner: same seed → identical 20-target sequence; all targets
  inside the field; `expires = spawn + lifetime`; a different
  seed gives a different first target; spawn-interval ramp shrinks
  90 → ~60 ticks at 10 s and floors at 30.
- Capture: avatar placed on the spawner's first target with tap
  held scores the base 10 points; the pure `capture_check` boundary
  is inclusive (distance == radius captures, just past does not).
- Expiry: on-target but never tapping → the target expires at its
  lifetime tick, 0 hits, score 0.
- Combo: pure `combo_update` window boundary (exactly 180 ticks
  continues, 181 resets), multiplier cap ×8; in-sim chaining
  (spawns every 30 ticks, tap held → 7 hits, max combo 7, score
  280) and in-sim reset (spawns every 200 ticks → max combo 1,
  score = hits × base).
- Bot demo end-to-end: 1200 ticks, hits ≥ 3 (measured 17), score
  > 0 (measured 1080), expiries bounded (measured 1), finite
  in-field final position, duration 20 s, second run identical.
- Parked/no-input: empty script over 1200 ticks → avatar never
  moves, targets expire (> 0), score/hits stay 0.
- Input mapping: `InputState` → `AvatarControls` per axis/action,
  including both-poles-cancel on the digital axes.
- Validation: zero-duration config, zero-width field and an analog
  (0.5) scripted move are all `Err`s, never panics.

## Limitations (honest)

Headless sim only: no rendering, no window, no physical
keyboard/touch device (inputs are scripted abstract events,
exactly as a platform translation would feed them). One avatar on
a fixed field, digital axes only, tap is a held action (capture
checks run every tick while held), and the demo bot is a trivial
nearest-target homing policy included so the default binary run
actually captures targets — it is not gameplay AI.
