# Sprite GPU test flake — dabi_runtime sprite_anim SIGSEGV

Date: 2026-12-12. Host: RTX 3070 / Mesa (PCI 10de:249d in logs). Scope:
test restructure only; no `src/` changes.

## Symptom (reported from prior rounds, not re-observed here)

`dabi_runtime --test sprite_anim` GPU smoke tests intermittently died
with SIGSEGV (signal 11) under heavy parallel load (many concurrent
cargo processes and other GPU/context-heavy test binaries). Logs showed
`MESA-EGL: driver (null)` / `failed to create dri2 screen`. Isolated
reruns and sequential full-suite runs passed. A driver-level crash
kills the process, so the Ok-or-no-adapter skip pattern in the tests
cannot catch it.

## Structure found

- `crates/dabi_runtime/tests/sprite_anim.rs` (before): 5 `#[test]` fns
  — 2 pure/CPU (`sprite_anim_frame_at_delegates_…`,
  `empty_or_invalid_clip_…`; the latter validates before any device
  request) and 3 GPU fns, each calling the smoke helper twice
  (6 device creations), run concurrently by the harness on separate
  threads (16-core host).
- `crates/dabi_render/tests/sprite_anim.rs`: 11 tests, exactly **1**
  GPU fn (`gpu_two_frames_two_times_change_center_pixel`) creating one
  device. Untouched: with one GPU fn there are no intra-binary
  parallel GPU scenarios to merge.
- Other GPU test files (counted by test fns calling a
  `request_gpu()`-style helper): `sprites.rs` 10, `pbr.rs` 9,
  `particles.rs` 2, `terrain.rs` 1, `golden_compare.rs` 1. The
  surface/format path is the same `request_headless_device()`
  (`Backends::all()`) everywhere; the helper itself is not
  sprite-specific. Per prior rounds only sprite_anim (runtime) was
  observed crashing.

## Reproduction attempts (this slice, timeboxed)

Pre-mitigation binary, 3 rounds × 3 concurrent processes of the same
test binary (9 processes, each running all 5 tests with its 3 GPU fns
in parallel threads): **9/9 exit 0**. The `MESA-EGL: driver (null)` /
dri2 warnings appeared in the passing logs too — they are routine
probe noise on this host, not by themselves the crash.

## Hypotheses, graded

| Claim | Grade | Evidence |
|---|---|---|
| MESA-EGL warnings alone cause the SIGSEGV | RULED OUT (as sufficient cause) | Present in 9/9 clean pre-mitigation concurrent runs |
| Concurrent wgpu context creation inside one test binary can crash the driver under sufficient external load | PLAUSIBLE, not confirmed | Reported 3+ times only under heavy multi-process load; not reproduced by self-parallel load here (9/9 clean). Weaker: `sprites.rs`/`pbr.rs` create devices in 10/9 parallel test fns and were not observed crashing, so intra-binary parallelism alone is not sufficient — extra load/timing/other binaries appear necessary |
| Reusing ONE device across scenarios would remove the risk | UNKNOWN | Untestable in this slice: `run_sprite_anim_headless_smoke(clip, t)` (`crates/dabi_runtime/src/lib.rs`) creates a fresh device per call and takes no device parameter; `src/` was out of scope. Re-implementing the smoke in the test against a shared `SpriteRenderer` would have dropped coverage of the runtime API under test |
| Merging to one sequential test removes *intra-binary* concurrent device creation | CONFIRMED by construction | One `#[test]` fn executes the 3 scenarios as sequential stages on one thread; the 2 remaining pure tests create no device |
| Cross-process concurrent GPU test runs remain a risk | CONFIRMED by construction | Nothing in-process can stop other binaries/processes running concurrently (post-mitigation 3×3 concurrent self-runs passed 9/9, which does not prove immunity) |

## Mitigation taken

`crates/dabi_runtime/tests/sprite_anim.rs`: the 3 GPU test fns became
one `#[test] sprite_anim_gpu_scenarios_sequential` with 3 stages;
assertions ported verbatim (centre-pixel red/green thresholds,
non-clear counts, bit-identical same-t readback, loop-period
pixel equality) with stage-prefixed assert messages
(`[frame0_vs_frame1]`, `[same_t_twice]`, `[loop_period]`) plus stage
markers printed before each stage. The 2 pure tests stay separate.
No `#[ignore]`, no env gates, no coverage removed. Test count for
this binary drops 5 → 3 (2 pure + 1 merged GPU).

Coverage mapping: `frame0_vs_frame1_readbacks_differ_at_quad_centre`
→ stage 1; `same_t_twice_is_identical_readback` → stage 2;
`loop_mode_at_period_equals_t_zero_pixels` → stage 3. Render
`sprite_anim.rs` unchanged (1 GPU fn; 11 tests).

## Verification (2026-12-12)

- `cargo test -p dabi_runtime --test sprite_anim`: 3 passed.
- Stress, merged binary: 5× sequential runs 5/5 exit 0; 3 rounds × 3
  concurrent self-runs 9/9 exit 0 (same repro shape as pre-mitigation).
- `cargo test -p dabi_runtime -p dabi_render --locked`: exit 0,
  234 passed, 0 failed, 1 ignored (pre-existing in dabi_runtime lib
  tests), 20 suites ok. Render sprite_anim: 11 passed.
- `cargo clippy -p dabi_runtime --test sprite_anim -- -D warnings`:
  clean. `rustfmt --check` clean on the touched file (unrelated
  pre-existing fmt diffs in other agents' dirty files not touched).

## Residual risk and recommendation

The merge removes only intra-binary parallel context creation. If the
crash needs cross-process load (plausible per the grading above),
remaining exposure is at the harness level. `cargo nextest --version`
on this host: command not found (2026-12-12). Recommendation for a
future slice: evaluate cargo-nextest (process-per-test isolation,
bounded concurrency) as the real fix for cross-binary GPU-test load;
do not adopt tooling changes in this slice. Honest status:
hypothesis PLAUSIBLE, mitigation IMPLEMENTED and stress-clean here,
flake NOT proven fixed — that claim needs the next heavy parallel
rounds to stay green.
