# platformer_2d — deterministic tile platformer + sprite view

First 2D sample (Phase 5): a fixed-step (1/60 s) tile-platformer
simulation with hand-written axis-separated AABB physics, plus a
windowed sprite view of the same sim via `dabi_render`'s sprite
pipeline. **Headless path VERIFIED** (tests + measured run below).
**Window path IMPLEMENTED-UNVERIFIED**: it compiles and shares the
verified sim, but was deliberately not launched on a desktop during
development/testing — no GUI was opened. Run it manually with
`cargo run -p platformer_2d -- --window` on a desktop to verify.

## Run

```sh
cargo run -p platformer_2d            # or: --headless
cargo run -p platformer_2d -- --window
cargo run -p platformer_2d -- --help
```

Exit codes: `0` sim checks passed, `1` sim check failed, `2` bad args.

Measured headless output (this host):

```
step 0 pos=(1.5000,5.0000)
step 60 pos=(7.4000,5.4500)
step 120 pos=(13.3000,7.4500)
step 180 pos=(14.5000,7.4500)
step 240 pos=(14.5000,7.4500)
step 300 pos=(14.5000,7.4500)
step 360 pos=(14.5000,7.4500)
step 420 pos=(14.5000,7.4500)
step 480 pos=(14.5000,7.4500)
step 540 pos=(14.5000,7.4500)
step 600 pos=(14.5000,7.4500)
SIM_OK goal_reached=true grounded=true final=(14.5000,7.4500) max_y=7.7500 steps=600
```

The player spawns at `(1.5, 5)`, drops to the floor, runs right
(`D` held), hops up the staircase (synthetic bot presses Space for
one frame when a wall/ledge lies ahead while grounded), crosses
the goal zone (`x > 14`), and settles grounded on the goal ledge
(rest centre `y = 7.45` = ledge top `7` + half height `0.45`).

## Level

ASCII rows are given **top first**; `TileMap::from_ascii` flips
them into world coordinates (`ty = 0` at the bottom, Y-up, tile
`(tx,ty)` = `[tx,tx+1] x [ty,ty+1]`):

```
................
................
...........#####
.........##.....
.......##.......
.....##.........
...##...........
################
################
```

16x9: solid floor rows `ty=0,1` (top at `y=2`), a staircase of
1-tile steps at `ty=2..5`, and a goal ledge at `ty=6` (`tx=11..15`).
Jump velocity 12 with gravity −30 gives a continuous apex of
`12² / (2·30) = 2.4` tiles, so every 1-tile step-up is comfortably
reachable. Out-of-bounds solidity (documented, test-pinned): sky
above the map is empty, below the map is a solid floor, and the
left/right edges are solid walls.

## Sim design

- **Player**: AABB, half extents `(0.3, 0.45)` tiles, centre
  position in tile units. `vel.x` is recomputed from input every
  step (arcade drive, no friction/coasting); `vel.y` is
  gravity/jump owned, clamped to −40 tiles/s.
- **Step order** (per `FIXED_DT`): horizontal velocity from input;
  grounded + `just_pressed("jump")` sets `vel.y = 12`; gravity
  integrates `vel.y`; move X and resolve tile overlaps (push to
  nearest face, zero `vel.x`); move Y and resolve (landing sets
  `grounded`, zeroes `vel.y`; ceilings zero `vel.y` only). Overlap
  is strict, so resting contact never counts as penetration and
  the player re-lands every step while standing (gravity pulls it
  into the floor each step, the resolver pushes out).
- **Determinism**: pure `f32`, no RNG, no clock. Two
  `run_simulation()` calls are bit-identical (pinned by test via
  `to_bits` on the whole trajectory).

## Input

`default_map()` (context `"game"`): axis `move_x` (`A`/`D`),
discrete actions `move_left`/`move_right` (arrow keys), and
`jump` on Space + `ArrowUp`. `dabi_input`'s `bind_axis` takes a
single negative/positive pair, so the arrows cannot join the axis;
`Sim::step` sums them in-sample
(`clamp(axis("move_x") + right − left, −1, 1)`), an arrow-workaround
documented in `lib.rs`. No engine edits were made for this slice.

## Window view (`--window`, IMPLEMENTED-UNVERIFIED)

`dabi_platform::run_windowed_full` drives the loop; winit events are
translated with `dabi_input::translate` into the same `InputState`
the headless sim uses. A fixed-step accumulator (wall-clock frame
dt clamped to 0.25 s, max 5 steps/frame, backlog dropped) steps the
sim before rendering; the input frame is closed with `begin_frame`
at draw end, after the steps consumed the edges.

**Batched GPU tile drawing:** every solid tile plus the player is
drawn as an individual GPU sprite through `dabi_render`'s batched
API (`draw_sprites`: one `LoadOp::Clear` pass per frame, one draw
per `SpriteDraw` — caller order, no texture sorting/atlas yet).
Two tiny 8x8 textures are generated in code (deterministic RGBA:
bordered brown tile with a bright top edge; bright yellow player
with a simple dark face — no asset files) and uploaded **once** on
the first frame, then reused for the whole session; there is no
per-frame texture upload. Per frame the draw list is rebuilt:
`build_draw_items` (pure data — one item per solid tile at the
tile centre, the topmost tiles of the goal columns gold-tinted
via the tint parameter, plus the player at its true 0.6x0.9 AABB
size) → `build_draws` (`cam_mvp * sprite_mvp(..)` per item). Both
`Vec`s allocate once per frame (v1; bounded by solid tiles + 1).
The player draws last, on top of the tiles.
`SpriteRenderer::new_for_format(device, queue, surface_format)` is
created lazily on the first frame. Camera: orthographic
(`dabi_math::orthographic_rh(-hw, hw, -hh, hh, -1, 1)` — near/far
bracket the `z=0` sprite plane so NDC z = 0; pinned by test),
view height 9 tiles, centre clamped to the map bounds and
following the player horizontally on narrower aspects; the camera
matrix (`proj * T(−cam)`) is composed per sprite with
`sprite_mvp(Transform2 { translation: centre, scale })`.

## Limitations

- **Manual tile physics, not Rapier 2D** (a later slice; the
  workspace pins only `rapier3d` today). No slopes, one-way or
  moving platforms, coyote time, or jump buffering; corners are
  handled by the axis-separated resolve only.
- No camera zoom/pixel-perfect options, no animation frames
  (player is one generated 8x8 face texture). Per frame the draw
  list allocates two `Vec`s (draw items + `SpriteDraw`s, bounded
  by solid tiles + 1) and the renderer still creates one uniform
  buffer + bind group per draw (46 draws/frame on this level —
  fine at this scene size, not a perf claim; no texture-atlas
  batching or sorting yet, draws follow caller order).
- Window runtime unverified (compile-only; see top of this file).
  The window loop requests a redraw every frame; the platform's
  FIFO present mode throttles it.
- Same-host determinism only as a claim (pure `f32` arithmetic is
  in practice portable, but only same-host bit-identity is pinned).

## Tests

```sh
cargo test -p platformer_2d   # 18 tests
# lib (11): ASCII parse/flip/OOB rules, ragged/empty/bad-char errors,
#   demo-level geometry, gravity settle, jump arc (+no double jump),
#   wall stop, pit fall, arrow-axis addition, scripted goal run,
#   two-run bit determinism
# bin (7): arg parsing x2, camera clamp/centre, camera-MVP NDC mapping
#   (incl. z=0 convention), tile texture pixels, player texture face
#   pixels, draw-items (tile count + player + goal tint)
cargo clippy -p platformer_2d --all-targets -- -D warnings
```
