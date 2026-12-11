# ADR 0010 — Scripting: mlua + Luau (no-JIT default) behind a Tier-3 `dabi_script` facade

Status: **ACCEPTED** (2026-12-11, lead decision on G6 probe evidence:
mlua 0.12.3 + Luau 0.748 builds in 40.9 s, sandbox/memory/interrupt
probes pass verbatim; `luau-jit` builds in 57.3 s; piccolo rejected as
not-Luau; luau-rs wasm32 *check* passes but unprobed at runtime).
Pin (slice 1): `mlua = { version = "=0.12.3", features = ["luau", "vendored", "send"] }`
— no `luau-jit`, no `luau-vector4`. The `dabi_script` crate is created
by the slice defined below (no-empty-crates rule).
Evidence: `docs/research/luau-mlua-probe.md` (census + probes A/B/C/D +
filesystem-`require` finding, `/tmp/opencode/luau-probe/logs/`).
Scope/gates: spec §8 line 297 (typed bindings, deny ambient
file/network/process, cap resources, interrupt runaways, source-mapped
errors, hot reload migrates-or-retains, same behaviour PIE vs export),
spec §4 line 130 (Luau via mlua, validate web/mobile/JIT restrictions,
never assume identical builds), §4 tier DAG (`dabi_script` Tier 3).

## Context

- **mlua 0.12.3 is current, MIT, MSRV 1.88 ≤ workspace 1.100.1**, and
  bundles **Luau 0.748** as vendored C++ (`luau0-src 0.24.1+luau748`)
  compiled by `cc` at build time — no network in `build.rs`, offline
  after `cargo fetch`, but a C++ compiler is mandatory on build hosts
  (research §1–§2). `mlua-sys 0.14.0` is its FFI half; the `luau`
  feature always uses the vendored tree.
- **Upstream Luau is sandbox-shaped by design** (luau.org/sandbox,
  fetched 2026-12-11): no `io.`/`package.`, `os.` cut to
  `clock/date/difftime/time`, `debug.` cut to `info/traceback`, no
  `dofile`/`loadfile`, no bytecode loading. Probe A1 confirmed exactly
  this surface through mlua (`os=table` with 4 keys, `io=nil`,
  `package=nil`).
- **mlua's defaults are not Dabi's policy** — three probe-proven gaps:
  1. `Lua::new()` under Luau loads `StdLib::ALL_SAFE = u32::MAX`,
     including `os` and `debug` (research §4 source fact 1). Dabi must
     construct states with an explicit `StdLib` subset.
  2. `configure_luau()` unconditionally installs a **filesystem**
     `require` (`FsRequirer`). With chunks named `@<real path>`, guest
     `require("./…")` reads sibling `.luau` files from the host FS —
     probe A2b: `[at-existing-main-sibling] OK "FS_SECRET_VALUE"`.
     No flag disables this; the host must replace or nil it.
  3. Restricted profiles still expose `loadstring` (compiles new code
     in the caller's env) and `getfenv`/`setfenv` (upstream-documented
     isolation risk). Game scripts get neither.
- **Caps exist and work**: `set_memory_limit` produced
  `MemoryError("not enough memory")` on a 512 KiB budget; both
  `set_interrupt_oneshot`+watchdog-arm and deadline-in-`set_interrupt`
  stopped `while true do end` at ~100 ms with the VM reusable after
  (research §4 A3–A5). `sandbox(true)` readonly-library/globals-proxy
  semantics match the upstream model (A2).
- **JIT is real but narrow**: `luau-jit` builds/runs on x86_64 Linux
  (57.3 s), upstream scopes native codegen to x64/arm64 and warns it is
  unavailable on many platforms. Probe B proves link+run only — no
  coverage/perf claim. Mobile/web JIT is unprobed.
- **piccolo is not Luau** (probe C): plain-Lua VM, rejects `continue`,
  `+=`, type annotations, if-expressions, `buffer`/`bit32`; stale at
  0.3.3 (2024-06-16). Rejected as fallback (§Alternatives).
- **luau-rs (`luau = "=0.739.0"`) is a real pure-Rust Luau** (probe D):
  hello/`continue`/`+=`/`buffer` pass, `require=nil`/`loadstring=nil`
  by default, wasm32 *check* passes in 27.4 s. But upstream says
  "highly experimental and is not ready for production use", downloads
  are 1,641, and it trails Luau 0.748 at 0.739. Candidate later for a
  web/interpreter profile behind the same facade; not slice 1.
- **mlua on wasm32 failed on this host** (no emscripten/wasi sysroot:
  `climits`/`string.h` not found, exit 101) — a toolchain gap to probe,
  not a proven impossibility. Android/iOS targets are not installed;
  mobile is BLOCKED (§Consequences).
- **Hot reload is a host responsibility** (probe A6): mlua gives named
  recompilable chunks + a custom-`Require` trait; state migration,
  module identity, and retain-old-on-failure semantics must be owned
  by `dabi_script` (§Hot reload).
- **DAG fit**: `dabi_script` is Tier 3 — it may depend on Tier 1
  `dabi_ecs` (World/Entity), Tier 0 `dabi_math` (Transform3/Vec3), and
  Tier 2 contracts. It must not depend on editor/render/platform
  concretes. ECS today has **no Input component and no `dabi_input`
  crate** — the input binding in slice 1 reads a host-supplied snapshot
  struct (below), not a crate that doesn't exist.

## Decision (PROPOSED)

1. **Backend: mlua 0.12.3 + Luau 0.748, exact pin, no-JIT default.**
   `mlua = { version = "=0.12.3", features = ["luau", "vendored", "send"] }`
   in the new Tier-3 crate `dabi_script`. Exact `=` pin because 0.Y.Z
   mlua/Luau bumps change stdlib surface (cf. mlua 0.12.3 removing the
   `integer` lib at Luau 0.747, `stdlib.rs` deprecation note); every
   bump re-runs the slice's sandbox test-suite. Features deliberately
   **off**: `luau-jit` (opt-in native-desktop only, Decision 6),
   `luau-vector4` (default 3-wide `vector` ⇔ `dabi_math::Vec3`),
   `async`/`serde`/`macros`/`module`/`unsafe_new*` paths (no consumer
   yet; add per-slice with probe evidence, same rule as rapier slice 1).
   `send` is on because `Lua` handles cross the engine's job-adjacent
   seams and the watchdog `InterruptHandle` must be `Send` (probe A4).
   `#![forbid(unsafe_code)]` applies to `dabi_script` — all FFI unsafe
   stays inside mlua/mlua-sys; the facade adds none.

2. **VM construction policy (every game-script state, no exceptions):**
   - `Lua::new_with(StdLib::COROUTINE|TABLE|STRING|MATH|UTF8|BIT|BUFFER|VECTOR, LuaOptions::default())`
     — an explicit allowlist. `OS` and `DEBUG` are **off** for game
     scripts (upstream's cleaned `os.clock` etc. are not needed by
     gameplay; time comes from the engine tick binding, Decision 4).
     Trusted editor tooling may request a separate VM with
     `OS|DEBUG` added — never the same VM as game scripts (upstream:
     separate VMs for trusted/untrusted, research §8).
   - **Replace `require` before any guest code runs**: install
     `lua.create_require_function(VfsRequirer)` (Decision 5) or, for
     single-file scripts, set the global to `nil` (probe-verified:
     nilled `require` ⇒ "attempt to call a nil value"). The default
     `FsRequirer` must never survive into a game VM.
   - **Nil `loadstring`** for game scripts (prevents unregistered code
     compilation; hot reload goes through the registry, §Hot reload).
     Trusted tooling VMs may keep it.
   - Then `lua.sandbox(true)`. Bindings are installed **into the
     per-script env / module tables**, never by mutating builtin
     globals/libraries (sandbox makes those readonly anyway, and
     `getfenv` games must not reach trusted functions).
   - Chunk names are **`=dabi:<asset-id>`** (string-chunk convention),
     never `@<host path>`, both for the `require` activation rule
     (probe A2b) and to keep host paths out of exported builds. Source
     mapping uses the asset-id + stored line table.

3. **Resource caps (always on, host-owned):**
   - Memory: `lua.set_memory_limit(64 MiB)` per game VM at creation
     (proposal; probe proved the mechanism at 512 KiB with
     `MemoryError("not enough memory")`). 64 MiB is ~2 orders above a
     gameplay script's live set and far below host exhaustion; the
     slice test pins the *behaviour* (bomb ⇒ typed `ScriptError::
     MemoryLimit`, VM keeps serving other modules), not the exact
     number — tuning the number later is a config change, not an ADR.
     Bindings must additionally bound Rust-side allocations (a
     `string.rep` result crossing into Rust is counted by mlua's
     allocator only while it lives in-VM; conversion copies must be
     size-checked in the binding).
   - Time: per-callback deadline via `set_interrupt` (deadline checked
     in the callback; probe A5 shape — portable to single-threaded
     targets). Default budget: **100 ms wall per script callback**
     (probe-proven at 100 ms; a frame callback exceeding it errors
     with a source-mapped `ScriptError::TimeLimit` and the engine
     continues). The watchdog-thread form (`set_interrupt_oneshot` +
     `InterruptHandle::arm`, probe A4) is *also* implemented for
     native builds as the hard backstop for load/thrash phases, but
     callback-deadline is the contract every profile must satisfy.
   - Instruction counting: **not** a slice-1 feature. Luau has no
     line/count hook (upstream deliberately removed hook overhead,
     performance page); the interrupt guarantee ("eventually called")
     + wall-clock deadline is the cap. A future deterministic-mode
     instruction budget would need a bytecode-counting probe first.
   - Failure isolation: any cap/error in a module callback is caught
     at the Rust boundary, reported with chunk name + Luau traceback,
     and never poisons the VM (probe A4: VM evaluated fine after
     interrupt) or other modules' state.

4. **First binding slice (hand-written, concrete; codegen later).**
   Exactly these host bindings, all validated at runtime regardless of
   script `--!strict` annotations (research §8: types are advisory):
   - **Log/clock**: `dabi.log(fmt, ...)` → engine log sink (bounded
     length/args); `dabi.time()` → current simulation tick time as
     `number` seconds (engine-owned clock, not `os.clock`).
     Host `print` is *removed* for game scripts (Luau's stdout `print`
     bypasses log routing/caps); if retained for editor tooling VMs
     it routes to the same sink.
   - **ECS read/query** over `dabi_ecs::World` (mirroring real API):
     `dabi.spawn()` → `Entity` userdata (index+generation packed,
     stale ⇒ error on use, checked via `World::is_alive`);
     `dabi.despawn(e)`; `dabi.is_alive(e) -> boolean`;
     `dabi.transform(e) -> {position={x,y,z}, rotation={x,y,z,w}, scale={x,y,z}} | nil`
     and `dabi.set_transform(e, t)` reading/writing the `Transform3`
     component via `get`/`get_mut` (component-wise float conversion,
     `scale` preserved); `dabi.query_transform() -> iterator/function`
     over entities with `Transform3` (backed by a slice-local
     registry walk, since `World` exposes only `iter2`/`for_each2`
     pairs today — the binding must not pretend a generic query
     engine exists).
   - **Input poll**: `dabi.input(action_name: string) -> boolean`
     (pressed this tick) and `dabi.input_axis(name) -> number`,
     reading a host-supplied immutable `InputSnapshot` struct handed
     to `dabi_script` per tick. `dabi_input` (Tier 1) does not exist
     yet; the snapshot is a `dabi_script`-local trait
     (`trait InputSource`) so the future crate plugs in below without
     changing script API. No device handles cross into scripts.
   - **Module shape**: each script asset is a chunk returning a
     module table; lifecycle fns are looked up by name
     (`on_start`, `on_tick(dt)`, `on_stop` — optional, validated as
     functions if present). Signals/timers/physics/UI/network from
     spec §8 are **not** in slice 1 (no placeholder APIs).
   - **Type definitions**: slice 1 ships a hand-written `.d.luau`
     definition file for the above (`Entity`, `Transform3`-like
     tables, `dabi` module) so `--!strict` scripts type-check in the
     editor tooling. Generated bindings (from a schema) are a later
     slice once ≥2 binding families exist to generalise from;
     hand-writing the first family is the probe for that generator.

5. **Module loading = VFS `Require`, never the filesystem.** Implement
   mlua's `Require` trait over a host registry keyed by asset-id:
   `require("./sibling")` resolves asset-id-relatively inside the
   project bundle (`.dabipak` in exports, project VFS in PIE — same
   code path, spec §8 PIE/export parity), with `..` clamped at the
   bundle root (probe A2b traversal shape must fail closed), alias
   `@dabi/…` for engine-shipped modules registered by Rust, cycle
   detection, and cache-key = asset-id + source-hash. Absolute host
   paths and bare names (`require("socket")`) are errors, matching
   Luau's own require-by-string rules probed in A2b.

6. **JIT / platform profiles (honest, per spec §4):**
   - Default profile: interpreter (no codegen) on **all** targets.
   - `luau-jit` is a Cargo feature of `dabi_script`
     (`script-jit`), **off by default**, documented native-desktop
     (x86_64/arm64) only, enabling mlua's `luau-jit` feature. Enabling
     it must not change script semantics (same test-suite green with
     and without; perf measurement is a separate slice — probe B made
     no perf claim).
   - Web profile: **BLOCKED** pending prerequisites — (a) wasi-sdk/
     emscripten sysroot probe for mlua-on-wasm32 (failed here without
     one, research §9), or (b) luau-rs runtime probe (wasm execution +
     interrupt + caps + binding parity behind this same facade). The
     `dabi_script` facade trait (`trait ScriptBackend`) is shaped so
     (b) can land without breaking script code, but *no* wasm claim is
     shipped until one of (a)/(b) is VERIFIED. Per spec §4, an
     "interpreter or alternative supported profile" is provided by
     not shipping scripts on unsupported targets — never by silently
     changing the language (piccolo rejection, §Alternatives).
   - Mobile profile: **BLOCKED** (no Rust android/ios targets or
     device on the probe host). Interpreter-only, no-JIT, is the
     intended mobile shape; C++ cross-compile (NDK clang) + on-device
     sandbox tests are the gating probe.

7. **Licenses/tree hygiene:** mlua/mlua-sys/luau0-src are MIT —
   compatible with the dual-licensed engine; record in third-party
   notices. Build hosts for `dabi_script` need a C++ compiler (the
   `cc`-built Luau tree); minimal/export builders that must avoid C++
   use a profile without `dabi_script` (editor-only tooling), stated
   in `dabi_script` docs rather than hidden.

## Hot reload (owned by `dabi_script`, on mlua's primitive)

Probe A6 established: recompiling a named chunk is atomic w.r.t.
compile errors (old globals intact), but re-execution replaces module
tables and leaks globals — mlua provides no migration. Slice 1 policy:

- Module identity = asset-id (stable across edits/moves-as-rename via
  project manifest), version = source hash. Chunk name
  `=dabi:<asset-id>`.
- Reload protocol: (1) fetch new source via VFS, (2) compile +
  validate shape (returns table; lifecycle fns if present are
  functions; declared state schema matches), (3) snapshot old module
  state through its **declared state table** (only plain data —
  numbers/strings/booleans/nested tables; closures, userdata,
  coroutines in state are a validation error), (4) run optional
  `migrate(old_state) -> new_state` in the *new* chunk (deadline-capped
  like any callback), (5) atomic swap: install new module + migrated
  state, cancel old module's coroutines/timers (slice 1: coroutines
  created through engine helpers only), (6) on **any** failure in
  2–5, retain the old module untouched and surface a source-mapped
  diagnostic. No-migrate modules get an explicit reset (fresh state),
  never silent global carry-over: scripts run in a per-module env
  (sandbox proxy), so globals do not persist across reload by
  construction — migration is the *only* carry channel.
- PIE compiles from project VFS; export compiles the same registry
  from `.dabipak` at cook time (bytecode, if ever shipped, must be
  signed/encrypted per upstream guidance — slice 1 ships source chunks
  in the pak, sealed by pak hashes).
- `require` cache entries for a reloaded module (and its dependents,
  via the registry dependency edges recorded at load) are invalidated
  before dependents re-resolve; failed dependent reload falls back to
  the retained graph as a whole.

## Phase-4 first scripting slice (scoped; no fake scripting)

New Tier-3 crate `dabi_script` + workspace pin above. Exactly:

- **(a) Sandboxed hello + lifecycle (headless):** create VM per
  Decision 2; load `=dabi:hello` chunk in `--!strict` style calling
  `dabi.log("hello from luau")`; assert the log sink received it and
  stdout stayed clean. Call `on_start`/`on_tick(0.016)`/`on_stop`.
- **(b) ECS roundtrip:** spawn via binding, `set_transform` a known
  `Transform3`, read back via binding and via Rust `World::get`
  (component-wise equality, scale preserved), `query_transform`
  visits it; despawn ⇒ binding use errors as stale, Rust
  `is_alive == false`.
- **(c) Sandbox denial suite (the A1/A2 probes as permanent tests):**
  `os`/`io`/`debug`/`package` nil; `os.execute` shape errors;
  `require("socket")` and `require("../../../../etc/passwd")` fail
  closed; sibling `require` resolves only inside the VFS registry;
  `loadstring` nil; `collectgarbage("stop")` errors under sandbox;
  script cannot mutate `math.max` (readonly library); a second module
  cannot see the first module's env globals.
- **(d) Caps suite:** infinite-loop `on_tick` ⇒ `TimeLimit` error at
  ~100 ms (assert elapsed < 2 s and VM/module usable after);
  allocation bomb under the memory cap ⇒ `MemoryLimit` error;
  error in one module does not stop another module's `on_tick`.
- **(e) Hot-reload suite:** v1 module with declared state → mutate
  state → reload v2 with `migrate` → `on_tick` observes migrated
  state; reload with syntax error → old module still ticking;
  reload with invalid state shape → old retained + diagnostic;
  dependent module re-resolves after dependency reload.
- **(f) Input stub (trait-level, honest):** fake `InputSource` in
  tests feeding `dabi.input("jump")`; no `dabi_input` crate created.
- **Docs/ledger:** crate README (build needs C++ compiler; profiles),
  `.d.luau` definitions for slice-1 API, `PROGRESS.md` entry with
  VERIFIED/IMPLEMENTED-UNVERIFIED per item; workspace gate
  (fmt/clippy `-D warnings`/test/check `--locked`) green. The
  sandbox suite (c) must also pass with feature `script-jit` enabled
  on x86_64 before that feature is exposed.
- **Explicitly out of scope:** signals/timers/physics/UI/network/
  audio bindings, visual scripting IR, debugger/breakpoints,
  analyzer/LSP integration, bytecode shipping, luau-rs backend,
  wasm/mobile builds, `serde`/`async` mlua features, generic ECS
  query language beyond (b). Each arrives as its own slice.

## Alternatives considered

- **piccolo as primary or fallback — rejected.** It is a competent
  pure-Rust plain-Lua VM with excellent narrow defaults (probe C:
  no `os`/`io`/`require`/`loadstring` in `core()`, fuel-stepped
  execution), but it cannot parse Luau (`continue`, `+=`, types,
  `buffer`, `bit32` all fail verbatim) and is stale/pre-1.0. Using it
  would fork the scripting language per platform, violating spec §8
  PIE/export parity. Revisit only as a separately-scoped plain-Lua
  data-scripting ADR.
- **luau-rs (`luau = "=0.739.0"`) as primary — rejected for slice 1,
  kept as the named web-profile candidate.** It is the only probed
  pure-Rust Luau and its default surface is cleaner (`require=nil`,
  `loadstring=nil`), but upstream marks it experimental/not-ready,
  downloads are 1,641, it lags Luau by 9 releases, and its interrupt/
  memory-cap behaviour is unprobed. Decision 6 keeps the facade door
  open without betting slice 1 on it.
- **PUC Lua 5.4 / LuaJIT via mlua features — rejected.** Spec §8/§4 are
  Luau-first (typed dialect, `buffer`/`vector`/`bit32`, sandbox-shaped
  stdlib). Lua 5.4 would import the unsafe `io`/`os`/`package` surface
  mlua must then defend against, and LuaJIT's JIT story is
  x86-centric with its own mobile limits. mlua makes switching cheap
  at the *cargo-feature* level, so this stays revisitable — but the
  slice tests are written against Luau semantics.
- **Custom Rust VM / vendoring Luau C++ directly — rejected.** mlua
  already pins, builds, sandboxes (`luaL_sandbox`), and wraps Luau
  0.748 with memory/interrupt hooks we proved working; hand-rolling
  the FFI would re-spend the exact budget the probe just saved, for
  no measured gain.
- **`Lua::new()` defaults + post-hoc global deletion — rejected.**
  Probe A2 shows `require`/`loadstring` survive `StdLib` filtering
  (installed by `configure_luau`), and A2b shows the surviving
  `require` is a live filesystem loader. Explicit construction +
  replacement (Decision 2) is the only probed-safe order.

## Consequences and risks

- **C++ in the build graph:** `dabi_script` (and everything above it)
  needs a C++ compiler via `cc`. CI/export builders must provide one;
  this is a hard, documented requirement, not a surprise. Offline
  builds work after `cargo fetch` (vendored sources, no build-time
  network — research §2).
- **0.Y.Z churn:** mlua/Luau move fast (Luau 0.747 dropped a stdlib
  lib inside mlua 0.12.3's lifetime). Exact pin + suites (c)–(e) are
  the tripwire; bumps re-run the probe shapes.
- **Upstream trust:** Luau's sandbox safety is empirical (fuzzed C++),
  not proven (sandbox page). A Luau memory-safety CVE would be an
  engine CVE. Mitigations shipped in slice 1: memory cap + interrupt
  always on, no untrusted bytecode, per-module envs, deny-by-default
  globals, game/tooling VM separation.
- **Types are advisory:** `--!strict` + `.d.luau` catch authoring
  errors only in tooling; runtime validation in every binding is
  mandatory. Scripts may lie (`nonstrict`, `setfenv` games confined
  to their own env).
- **Web/mobile gap is explicit:** slice 1 ships native interpreter
  only. Web waits on the wasi-sysroot probe *or* the luau-rs runtime
  probe; mobile waits on targets/device. Neither gap may be papered
  over by claiming piccolo (different language) as cover.
- **Hot-reload state is opt-in data:** scripts that stash closures/
  coroutines/userdata in module state will fail validation on reload
  (by design — retained-old is the fallback, loudly reported).

## Revisit triggers

- Web export becomes a slice goal: run the wasi-sdk/emscripten
  mlua-on-wasm32 probe **or** the luau-rs runtime probe (execution,
  interrupt, caps, binding parity on the Decision-4 surface); then
  amend Decision 6 with the verified profile. Never both-assumed.
- Android/iOS targets land on CI: NDK/Xcode C++ cross-compile probe +
  on-device Decision-2/3 suite; only then may `script-jit` even be
  *considered* for arm64 mobile (executable-memory policy first).
- mlua/Luau bump (any): re-run census items that changed + slice
  suites (a)–(e) with/without `script-jit`; amend the pin here.
- Signals/timers/physics/UI bindings start: each new binding family
  joins Decision 4 hand-written-first, then the `.d.luau` generator
  question is re-opened with ≥2 families of evidence.
- A Luau/mlua security advisory: treat as engine security incident;
  the Decision-2 deny-list is the audit checklist.
