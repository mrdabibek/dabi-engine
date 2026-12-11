# action_3d — headless gameplay composition proof

Deterministic, fixed-step (180 steps at 1/60 s) simulation composing
`dabi_ecs` + `dabi_physics` + `dabi_input` + `dabi_script` +
`dabi_math`. **Headless only**: no window, renderer, or camera —
a windowed third-person slice is future work.

## Run

```sh
cargo run -p action_3d            # or: --headless
cargo run -p action_3d -- --help
```

Exit codes: `0` sim checks passed, `1` sim check failed, `2` bad args.

Measured output (this host, Rapier 0.36.1 `enhanced-determinism`):

```
step 0 pos=(0.0000,2.0000,0.0000)
step 30 pos=(0.0000,0.7635,-2.0000)
step 60 pos=(0.0000,-0.5024,-3.9751)
step 90 pos=(1.9748,-0.5028,-5.9751)
step 120 pos=(3.9748,-0.5028,-7.9751)
step 150 pos=(3.9969,-0.5001,-7.9972)
step 180 pos=(3.9969,-0.5001,-7.9972)
script: action_3d sim start
script: script_marker_set=true
script: script_entities=1
script: script_marker=0,0,5
SIM_OK grounded=true final=(3.9969,-0.5001,-7.9972) steps=180
```

## Sim design

- **ECS world** (`dabi_ecs::World`): player entity with `Transform3`
  (spawn `(0,2,0)`, identity rotation, unit scale), `PhysicsBody`,
  and the sample-local `PlanarVelocity { x, z }` component; static
  ground/crate entities carry `Transform3` + `PhysicsBody` and are
  synced the same way.
- **Physics** (`PhysicsWorld`): static ground cuboid half
  `(20,1,20)` centred at `y=-2` (top `y=-1`), three static crate
  cuboids (half `0.5`) on the ground — at `(0,-0.5,3)`,
  `(-2.5,-0.5,-3)`, `(5.5,-0.5,-6)`, deliberately *off* the driven
  path so trajectory checks measure the controller + gravity, not
  collision blocking. Player: dynamic **ball** radius `0.5` spawned
  at `y=2` (drop-and-settle), resting centre `y=-0.5`.
- **Input** (`InputState`, context `"game"`): axes `move_x`
  (A/D) and `move_z` (S/W). The sim script feeds synthetic events:
  `W` pressed at step 0, `D` added at step 60 (diagonal), both
  released at step 120. One `begin_frame` per fixed step.
- **Velocity-drive controller**: each step the sample reads the
  body's current `vy`, then sets
  `[axis_x * SPEED, vy, -axis_z * SPEED]` (`SPEED = 4.0` m/s)
  *before* `step_fixed()`, then `sync_to_ecs` + `advance_tick`.
  Forward is `-Z`, so `W` (`move_z = +1`) drives `vz = -SPEED`.
  Axes are independent (no normalization), so the diagonal phase
  runs at `4·√2` m/s by design; releasing the keys brakes planar
  motion the next step (arcade, not friction-based).
- **Script** (`ScriptHost`): start chunk logs, spawns a marker and
  sets its translation; end chunk queries the script world and
  logs `script_entities=1` plus the marker readback. Logs land in
  `SimResult.script_logs`.

## Two-world boundary (honest v1 limitation)

The script world's ECS world lives on the script host's worker
thread and is **separate** from this sample's physics ECS world.
The script marker entity is *not* the physics player and is not
simulated by physics. Sharing one caller-owned `World` between
`ScriptHost` and physics is a future engine slice; this sample
does not fake same-world behaviour.

## Input binding limitation (v1, worked around in-sample)

`dabi_input` permits one owner (action *or* axis) per control per
context, so WASD cannot back both discrete `move_*` actions and
the `move_*` axes in one map (`BindingConflict`). WASD is bound
to the axes, which authoritatively drive the controller.

## Limitations

- Ball proxy, not a capsule character controller (no step-up,
  wall-slide tuning, or ground snap beyond Rapier contact).
- No jump, sprint, camera, rendering, window, or platform input;
  all input events are synthetic.
- Crates are off-path scenery for this slice (see above).
- Determinism is same-host only (inherited from the physics
  facade); two `run_simulation()` calls are bit-identical here
  (pinned by test).

## Tests

```sh
cargo test -p action_3d   # 5 tests: trajectory/phases, bit determinism,
                          #          script logs, arg parsing x2
```
