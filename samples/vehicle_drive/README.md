# vehicle_drive — deterministic headless vehicle drive over rolling terrain

Deterministic headless slice for the `dabi_physics` raycast-vehicle
facade: one default-spec vehicle is spawned over a rolling
heightfield, driven by a fixed scripted course through the real
`dabi_input` action wiring, and braked to a stop. No window, no
rendering, no wall clock — fixed-step physics only.

## Run

```sh
cargo run -q -p vehicle_drive
cargo test -p vehicle_drive
```

Expected output (measured values on this host):

```text
final_position=(-28.1511, 0.9535, -12.6932)
final_velocity=(-0.000630, -0.061435, -0.003146) final_forward_speed=0.000325
max_speed=13.2395 heading_change_rad=1.7022 min_up_y=0.9949 stayed_upright=true min_clearance=0.9405 went_airborne=false airborne_ticks=0
DRIVE_OK ticks=585 distance_to_target=0.0003 target=(-28.1510, 0.0000, -12.6930)
```

Exit code is 1 with the reason on stderr if any hard course check
fails (not stopped, peak speed outside `(5, 26]`, flipped, clearance
≤ −0.5 m, or stopping > 3 m from the target); 2 on a usage error
(`vehicle_drive [drive]`, `-h` prints usage).

## What it demonstrates

- `dabi_physics` vehicle facade (`spawn_vehicle`,
  `set_vehicle_controls`, `vehicle_position`,
  `vehicle_forward_speed`, `step_fixed`) plus the static
  heightfield collider (`spawn_heightfield`).
- `dabi_input` wiring: a scripted driver feeds abstract
  `InputEvent`s into a real `InputState` (context `drive`) at each
  segment boundary, and every tick the active state is mapped to
  `VehicleControls` (`throttle = axis("drive")`, brake action →
  full brake; see the steer-sign note below). `dabi_input` v1 axes
  are digital (exactly −1/0/+1 for held keyboard poles), so course
  segments use digital control values only.
- Determinism: two `run_drive()` calls in fresh worlds reproduce
  bit-identical finals on the same host (asserted in the tests,
  mirroring `samples/arena_mp`). Cross-platform lockstep is not
  claimed.

## Ground choice

A heightfield sampled from the analytic function
`h(x, z) = 0.3·sin(0.15x)·cos(0.15z)` (amplitude 0.3 m, wavelength
≈ 42 m, max slope ≈ 0.045) on a 120 m × 120 m field at 1 m cells,
using the facade's grid convention (columns along X, rows along Z).
Rationale: it exercises suspension travel over real slopes while
staying gentle enough for a clean braked stop, and the analytic
function doubles as ground truth for clearance/airborne tracking —
no `dabi_render` dependency is needed for this headless slice.

## Course

Fixed-step script (60 Hz, 585 ticks ≈ 9.75 s, no feedback steering):
settle 120 ticks → accelerate straight (`-Z`) 120 → full left turn
45 → straighten 60 → full brake 240 → stopped at
`(-28.1511, 0.9535, -12.6932)`, within 0.0003 m of the pinned target
(tolerance 3 m). Heading change ≈ 1.70 rad (≈ 98°).

## Measured steer-sign discrepancy (read this)

The facade docs state `VehicleControls.steer = +1` is a left turn.
This sample originally measured the opposite (`+1` yawing toward
`+X`, right) when steering at driving speed, and compensated by
negating the steer axis in `controls_from_input`. The lead then
confirmed with a 20-tick forward-vector trace probe that the facade
sign was indeed inverted — its earlier "left" conclusion had
misread a >180-degree rotation's end state — fixed the facade so
`+1` yaws left immediately (forward.x < 0 within 20 ticks), and
this sample dropped the negation. Signs now agree end to end:
`A`/`+1` = left. The course outcome is unchanged (the double
negation cancels); tests still pin the same final position.

## Tests (`tests/drive.rs`, 5 tests)

- Course completion: braked stop (`|forward speed| < 0.1`, measured
  0.000325), stopped within 3 m of target, peak speed ∈ (5, 26]
  (measured 13.2395), upright (`min_up_y` 0.9949), heading change
  1.70 rad, forward then left displacement from the settle point.
- Determinism: two runs bit-identical (position, velocity, speeds).
- Ground following: min clearance 0.9405 m (never below ground
  − 0.5 m, no tunnelling), final clearance at suspension rest
  height above the analytic ground, never airborne on this gentle
  field.
- Parked: zero controls at a terrain crest; measured drift
  `[0.0, 0.0, 0.0005]` m in 3 s. (Bit-exact 0.0, measured on flat
  ground in the physics tests, is not available on the triangulated
  heightfield; the asserted bound is the physics test's 5 mm band.)
- Input mapping: `InputState` → `VehicleControls` per axis/action,
  including the measured steer-sign note above.

Note on `final_velocity.y = -0.061435`: this is the settled
suspension/gravity limit cycle documented in the physics facade
(the sampled position is bit-stable under it), not ongoing falling.

## Limitations (honest)

Headless physics only: no rendering, no window, no physical input
device (inputs are scripted abstract events, exactly as a keyboard
translation would feed them). One vehicle, default spec, gentle
terrain, scripted open-loop course (no feedback steering to a
target — the target is a regression pin, not a guidance goal).
Airborne/upright/heading are derived from the chassis position,
analytic ground height, and `vehicle_body` rotation; the facade
exposes no per-wheel suspension state, so "airborne" is a
clearance proxy (clearance > rest + 0.6 m), not a wheel-contact
query.
