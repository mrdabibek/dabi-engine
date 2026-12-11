# Research — Luau scripting feasibility probe: mlua vs pure-Rust alternatives (Phase 4, Agent G6)

Retrieval date for every external claim: **2026-12-11** (unless stated).
Rule: versions/licenses/MSRV/features below are only what the crates.io API
(UA `dabi-engine-luau-probe/0.1`), `cargo search`, the registry
`Cargo.toml`/`Cargo.toml.orig`/`build/*.rs` after `cargo fetch`, registry
test/example sources, and the luau.org pages actually fetched on that date
returned. Compile+runtime probes ran in `/tmp/opencode/luau-probe/`
(probeA = mlua+Luau no-JIT, probeB = mlua+Luau JIT, probeC = piccolo,
probeD = `luau` crate / luau-rs; sources + `Cargo.lock`s + `logs/` retained;
`target/` dirs deleted afterwards — /tmp is a 7.6 GiB tmpfs, probe tree was
~1.4 GiB with targets). **No workspace code was changed by this probe.**

Scope anchors (read before probing):

- Spec §4 line 130: "Luau through `mlua` or compatible validated integration.
  Typed Dabi bindings, memory/instruction/time limits, hot reload. Validate
  web/mobile toolchain, C runtime and JIT restrictions; provide interpreter
  or alternative supported profile, never assume identical builds."
- Spec §8 line 297: "Luau-first gameplay SDK with typed generated bindings,
  entity/component queries, signals, timers, input, physics, UI and network
  APIs. … Deny ambient file/network/process access; cap resources, interrupt
  runaway code, isolate failures and show source-mapped errors. Hot reload
  migrates validated state or retains old implementation on failure. …
  Export uses the same gameplay behavior as PIE. No hidden interpreter or
  editor-only gameplay shortcuts."
- spec §4 tier DAG: `dabi_script` is Tier 3 (may depend on Tier 0/1/2 only).
  There is no `dabi_script` or `dabi_input` crate in the workspace yet
  (`crates/` listing verified 2026-12-11) — Tier-1 `dabi_ecs` does exist:
  `World::spawn/despawn/insert/get/get_mut/contains/was_added/was_changed/
  iter2/for_each2/for_each2_mut` (`crates/dabi_ecs/src/world.rs`),
  generational `Entity` (packed u64, gen from 1), and
  `dabi_math::Transform3 { translation, rotation: Quat, scale }` (glam f32,
  RH Y-up `-Z`). First-binding-slice design in ADR-0010 is written against
  exactly this surface.
- Host re-checked: `rustc 1.100.1 (20ddd0171 2026-11-25)`, `cargo 1.100.1`,
  Linux x86_64, gcc/g++ 16.2.1, clang present, **no `emcc`**. Stable
  toolchain has `wasm32-unknown-unknown` std installed; the 1.100.1
  toolchain does not. No Android/iOS targets installed, no installs
  performed (probe constraint).

**Verdict: GO (conditional)** — mlua 0.12.3 + Luau 0.748 (no JIT) builds in
40.9 s, prints, sandboxes (with two host-side overrides the probe proves are
mandatory: replace/nil the default filesystem `require`, and do not rely on
`Lua::new()` defaults for `os`/`debug`), enforces a memory cap, and
interrupts an infinite loop at a 100 ms watchdog with the VM still usable
afterwards (§4). JIT builds in 57.3 s and behaves identically on trivial
scripts, but proves nothing about native-codegen coverage or perf (§5).
`piccolo` is **not** a Luau interpreter — it is a plain-Lua VM and rejects
Luau syntax (§6), so it is not a fallback for Luau-first scripting. The
pure-Rust `luau` crate (luau-rs) *is* a Luau interpreter, passes a wasm32
type-check, and is the only probed candidate for a web/interpreter profile,
but its own README says "highly experimental and is not ready for
production use" (§7). Pin recommendation in ADR-0010.

## 1. Census (crates.io API + `cargo search`, 2026-12-11)

| Crate | Latest stable (date) | License | `rust_version` (API) | Downloads | Role / verdict |
|---|---|---|---|---|---|
| `mlua` | 0.12.3 (2026-11-22) | MIT | 1.88 | 10,132,532 | High-level bindings to Lua 5.5–5.1/LuaJIT/**Luau**. Primary candidate. `cargo search mlua` first hit. |
| `mlua-sys` | 0.14.0 (2026-11-22) | MIT | 1.88 | 8,561,239 | Low-level FFI bindings; pulled in by mlua. Its `build/` decides vendored-vs-system (§3). |
| `luau0-src` (via mlua-sys) | 0.24.1+luau748 (resolved) | MIT | — (edition 2024) | — | Vendored Luau C++ sources; `+luau748` ⇒ **Luau 0.748**. Built with `cc` (§3). |
| `luau` | 0.739.0 (2026-09-22) | MIT | 1.88 | 1,641 | luau-rs: pure-Rust port of the Luau VM/compiler ("Embedding API for the Luau runtime"). NOT an mlua sister crate — independent implementation, incompatible API. Self-described experimental (§7). |
| `rlua` | 0.20.1 (2024-07-20) | MIT | 1.75 | 827,788 | **Deprecated.** Registry README verbatim: "*rlua is now deprecated in favour of mlua*"; 0.20 is a thin wrapper re-exporting mlua. Do not adopt. |
| `piccolo` | 0.3.3 (2024-06-16) | MIT | none reported | 120,088 | Pure-Rust **Lua** (PUC-Rio-compatible) stackless VM. Stale (~2.5 y), pre-1.0 ("Expect *frequent* pre-1.0 API breakage", registry README). Not Luau (§6). |
| `piccolo-pane` | — | — | — | — | **Does not exist** (crates.io API 404: "crate `piccolo-pane` does not exist"). No such crate to evaluate. |
| `moonwave` | 1.4.2 (2026-06-02) | MPL-2.0 | none reported | 38,561 | **Documentation tooling only**, not a runtime: API description verbatim "Moonwave is a tool for generating documentation from comments in Lua source code." Features: `default = ["roblox"]`. Possibly useful later for generating `.d.luau` docs from comments; irrelevant to embedding. |
| `luau-sys` | — | — | — | — | **Does not exist** (API 404). The `-sys` crate for Luau inside mlua is `luau0-src` via `mlua-sys`. |

`cargo search luau` also surfaces `luau_lad_backend 0.2.0` (Bevy LAD
definition files) — a definitions-file backend, not a VM; not probed, not
needed for the embedding decision.

### mlua 0.12.3 features (registry `Cargo.toml.orig`, verbatim)

```text
lua51/lua52/lua53/lua54/lua55 = ["ffi/lua5x"]
luajit, luajit52
luau        = ["ffi/luau"]
luau-jit    = ["luau", "ffi/luau-codegen"]
luau-vector4= ["luau", "ffi/luau-vector4"]
vendored    = ["ffi/vendored"]
send, error-send, async, serde/serialize, macros, module, userdata-wrappers, anyhow
```

`mlua-sys 0.14.0` features (verbatim): `external`, `lua51`…`lua55`,
`luajit`, `luajit52`, `luau = ["luau0-src"]`, `luau-codegen = ["luau"]`,
`luau-vector4 = ["luau"]`, `module`, `vendored = ["lua-src", "luajit-src"]`.

Note the trap: **`vendored` in mlua-sys does not include Luau sources** —
it pulls the PUC Lua/LuaJIT `-src` crates. Luau sources come from the
`luau` feature itself (`luau0-src` build-dependency `version = "0.24.0"`,
resolved 0.24.1+luau748). Enabling `luau` therefore always uses the
vendored Luau C++ tree; there is no "system Luau" link path in this
feature shape. This matches spec §4's intent (validated, pinned C runtime)
but means every Luau build needs a C++ compiler (§3, §10).

### `luau` (luau-rs) 0.739.0 features (verbatim)

```text
default = []
classes = ["luau-common/classes"]
macros  = ["dep:inventory", "dep:luau-derive"]
time-trace, vector4 = ["luau-vm/vector4"]
```

Deps are exact-pinned (`=0.739.0`) across `luau-common/-syntax/-compiler/
-vm/-bytecode` — the crate version *is* the Luau version (0.739 vs mlua's
bundled 0.748: luau-rs trails upstream by 9 Luau releases at census date).

docs.rs: `mlua/0.12.3`, `luau/0.739.0`, `piccolo/0.3.3` all HTTP 200
(2026-12-11).

## 2. How mlua builds Luau (vendored? network at build time?)

Read from registry sources (`mlua-sys-0.14.0/build/main.rs`,
`build/main_inner.rs`, `build/find_vendored.rs`, `build/find_normal.rs`;
`luau0-src-0.24.1+luau748/src/lib.rs`):

- With `luau`: `main_inner.rs` takes the vendored path when
  `any(feature = "luau", feature = "vendored")`, and `find_vendored.rs`
  calls `luau0_src::Build::new().enable_codegen(cfg!(feature =
  "luau-codegen")).set_max_cstack_size(1000000)
  .set_vector_size(if cfg!(feature = "luau-vector4") { 4 } else { 3 })
  .build()`.
- `luau0-src` ships the Luau C++ tree (`luau/` dir) **inside the crate**
  and compiles it with the `cc` crate (`cc::Build`, `features =
  ["parallel"]`), one `compile()` per Luau lib (Ast, Compiler, VM, …),
  defining `LUAU_ENABLE_ASSERT` in dev builds and honouring
  `LUAU_CXXFLAGS`/`LUAU_INCLUDE_DIRS` env overrides.
  **No network access in `build.rs`** — no download/git/curl code exists
  in the three build files (grep-verified). The only network step is
  Cargo's normal crate fetch (`cargo fetch` downloaded `luau0-src`,
  `lua-src 551.1.1`, `luajit-src 210.7.5+63c8f1a` even though only Luau
  was enabled, because `vendored` was enabled in the probe manifest).
- Offline implication: once `Cargo.lock` + the registry cache are
  populated (or vendored via `cargo vendor`), Luau builds fully offline
  on any host with a C++ compiler. CI must provide `cc`/`c++` (or clang);
  a Rust-only toolchain cannot build `dabi_script`.
- `find_normal.rs` (non-vendored path) panics for wasm32 without
  `vendored`, but for Luau there is no non-vendored path — see §1.
- Vector width: default Luau vector is **3-wide** (`LUA_VECTOR_SIZE=3`),
  matching `dabi_math::Vec3`. `luau-vector4` would switch to 4-wide
  (`w` component) — ADR-0010 pins default (3) so script `vector` values
  convert component-wise to `Vec3` without surprises.
- mlua-sys emits `compile_error!` if zero or ≥2 Lua families are enabled
  (`build/main.rs`) — feature unification across the workspace must never
  enable e.g. `lua54` in one crate and `luau` in another.

## 3. (reserved — see §4/§5/§6/§7 for probes A/B/C/D)

## 4. Probe A — mlua + Luau, no JIT (`=0.12.3`, features `luau,vendored,send`)

Build: `cargo build` **40.85 s** (dev profile, clean target), exit 0.
Run wrapped in `timeout 10`. Full verbatim logs:
`/tmp/opencode/luau-probe/logs/runA.log`,
`runA-require.log`, `runA-require2.log`, `runA-require3.log`;
sources `/tmp/opencode/luau-probe/probeA/src/main.rs` (+ `bin/` probes).

API used was taken from registry source, not memory:
`Lua::new()` = `new_with(StdLib::ALL_SAFE, …)` (`state.rs:339-352`);
`Lua::set_memory_limit(usize) -> Result<usize>` (`state.rs:1186`);
`Lua::sandbox(bool)` Luau-only (`state.rs:688`);
`Lua::set_interrupt` / `set_interrupt_oneshot` + `InterruptHandle::arm()`
(`state.rs:867-930`, `luau/interrupt.rs`); `StdLib` flags
(`stdlib.rs`). Two source facts drive the whole sandbox policy:

1. For Luau, `StdLib::ALL_SAFE = StdLib(u32::MAX)` (`stdlib.rs`) — i.e.
   `Lua::new()` under `luau` loads **every** bit, including `OS` and
   `DEBUG`. `load_std_libs` (`state/raw.rs:1692`) skips `IO`/`PACKAGE`
   under `luau` (those constants don't exist for Luau; upstream Luau has
   no `io.`/`package.` at all), but `OS`→`luaopen_os` and
   `DEBUG`→`luaopen_debug` run. What actually lands in globals is
   upstream-Luau-cleaned (below), but Dabi must not rely on that accident:
   an explicit `StdLib` subset is required (ADR-0010).
2. `configure_luau()` (`luau/mod.rs`) runs for **every** Luau state,
   regardless of `StdLib` flags, and unconditionally installs:
   `collectgarbage` (mlua's gated reimplementation), `loadstring`
   (text-mode only), `_VERSION = "Luau 0.748"`, and
   **`require = create_require_function(FsRequirer::new())`** — a
   filesystem-backed module loader. `StdLib::PACKAGE` does not exist for
   Luau, so there is no flag to turn this off; the host must replace the
   global (or install a custom `Require` via
   `Lua::create_require_function`, `luau/require.rs`).

### A1 — default `Lua::new()`

```text
[hello] OK
[eval version] OK: "Luau 0.748"
[eval globals] OK: "os=table,io=nil,require=function,loadstring=function,debug=table,package=nil,coroutine=table,table=table,string=table,math=table,utf8=table,bit32=table,buffer=table,vector=table,print=function,collectgarbage=function,getfenv=function,setfenv=function"
[eval os-keys] OK: "clock,date,difftime,time"
[eval debug-keys] OK: "info,traceback"
[run os.execute] ERR: runtime error: [string "os.execute"]:1: attempt to call a nil value
[run try-io-open] ERR: runtime error: [string "try-io-open"]:1: attempt to index nil with 'open'
[run require-socket] ERR: runtime error: require is not supported in this context
[run require-rel] ERR: runtime error: require is not supported in this context
[run loadstring-evil] OK
[eval luau-syntax] OK: "3,4,1"
[eval luau-libs] OK: "42,15,1,4"
hello from luau
```

Notes: `print("hello from luau")` output appears at the end of the piped
log because Rust's `println!` is line-buffered differently from the C
`stdout` used by Luau's `print` when both go through `tee` — the string
itself is verbatim. `luau-syntax` exercised `--!strict`, a type
annotation, `+=`, `continue`, generalized iteration and `table.sort`;
`luau-libs` exercised `buffer.create/writeu32/readu32`, `bit32.band`,
`table.clone`, `string.rep`. All pass on Luau 0.748 via mlua.

### A2 — explicit restricted StdLib + `sandbox(true)`

Manifest: `COROUTINE|TABLE|STRING|MATH|UTF8|BIT|BUFFER` (no `OS`, no
`DEBUG`), then `lua.sandbox(true)`:

```text
[eval restricted-globals] OK: "os=nil,io=nil,require=function,loadstring=function,debug=nil,package=nil,coroutine=table,string=table,buffer=table"
[sandbox(true)] OK
[run sandbox-os-clock] OK            ; prints "os in sandbox\tnil"
[run sandbox-write-global] OK        ; prints "myvar\t123"
[eval sandbox-readback-var] OK: "123"
[run sandbox-require] ERR: runtime error: require is not supported in this context
[run sandbox-collectgarbage-stop] ERR: runtime error: [string "sandbox-collectgarbage-stop"]:1: collectgarbage called with invalid option
[run sandbox-collectgarbage-count] OK
[sandbox(false)] OK
[eval after-unsandbox-var] OK: "nil"
```

Findings: (a) restricted `StdLib` removes `os`/`debug` as intended, but
`require` and `loadstring` **survive** (see source fact 2 above).
(b) `sandbox(true)` still permits script global writes (they land in the
sandbox proxy env and are discarded by `sandbox(false)`, which restores
the real globals — the mlua doc example shape). (c) Under sandbox,
mlua's `collectgarbage` only accepts `"count"`; `"stop"` errors with
"invalid option" (`luau/mod.rs lua_collectgarbage`). (d) `loadstring`
still compiles and runs new code under sandbox (`return 41+1` → `42`) —
same privilege as the script itself, but it defeats any host-side
"only precompiled chunks may run" registry unless the host nils it.

### A2b — the default `require` is a filesystem loader (critical)

Follow-up bins (`require_probe.rs`, `require2.rs`, `require3.rs`):

- Chunk named `[string "..."]` (any non-`@` name, incl. a bare absolute
  path without `@`): every `require(...)` fails with
  `require is not supported in this context` (`find_current_file` in
  `luau/require.rs` walks the stack for a non-C caller; `FsRequirer::
  is_require_allowed` requires the chunk name to start with `"@"`,
  `luau/require/fs.rs:27,118`).
- Chunk named `@/tmp/opencode/luau-probe/require-test/main.luau` where
  that file **exists** and contains `require("./sub/secret")`:
  `[at-existing-main-sibling] OK "FS_SECRET_VALUE"` — the guest read a
  sibling `.luau` file from the host filesystem, relative-path
  navigation (`./`, `../`) included, with no Dabi-visible containment.
  `require("socket")` from the same chunk errors only on naming
  (`require path must start with a valid prefix: ./, ../, or @`), and
  `../../../../etc/passwd` fails only because no `passwd.luau` exists.
- Nil-ing the global before sandbox works:
  `[require-nilled+sandbox] ERR: … attempt to call a nil value`.

**This is the single most important probe result.** A host that names
script chunks `@<real-path>` (the natural choice for source-mapped PIE
errors) silently turns guest `require` into an ambient filesystem read
primitive over `*.luau`/`*.lua`, escaping any project-root policy.
ADR-0010 therefore mandates: replace `require` via
`Lua::create_require_function(custom VFS requirer)` (or nil it for
single-file scripts) *before* `sandbox(true)`, and name chunks
`=dabi:<asset-id>` (never `@<host path>`).

### A3 — memory cap

```text
[mem set_memory_limit(512KiB)] OK prev=0
[mem-bomb] ERR after 203.641µs: memory error: not enough memory | debug=MemoryError("not enough memory")
[mem reset 0] prev=524288
[eval mem-after-reset] OK: "3"
```

`set_memory_limit` is the total-live-bytes cap enforced by mlua's
allocator (`memory.rs`: allocation that would pass the limit fails);
`0` means unlimited and returning the previous limit makes
arm/reset symmetric. Caveat recorded: the cap counts Luau-VM allocations
only — Rust-side userdata/strings a binding allocates are outside this
counter, so bindings must bound their own conversions (ADR-0010).

### A4/A5 — runaway-loop interrupt (both mlua APIs)

```text
[watchdog] arm() -> true at ~100ms
[infinite] ERR after 100.304422ms: runtime error: interrupt: time limit exceeded (probe)
[eval after-interrupt] OK: "still alive 2"
[infinite2] ERR after 100.063632ms: runtime error: set_interrupt deadline exceeded
```

- A4 uses `set_interrupt_oneshot` + `InterruptHandle::arm()` from a
  watchdog thread (the documented mlua example shape). The infinite loop
  `while true do end` returns `Err` at ~100 ms instead of hanging
  (outer `timeout 10` never fired), and the same Lua state evaluates new
  code normally afterwards — interrupt is an error, not a poisoned VM.
- A5 uses `set_interrupt` with a deadline check inside the callback
  (called by the VM at loop iterations/function calls). Same result
  (~100 ms). A5 needs no extra thread, which matters for wasm (§9).

### A6 — hot-reload primitive (what mlua gives, what it doesn't)

```text
[reload v1] Ok(Ok(1))
[run mutate] OK
[reload v2] version=2 n=2 extra=None (extra lost => state migration is host job)
[reload bad] compile ERR (old globals untouched by failed compile): syntax error: [string "game/main"]:1: Incomplete statement: expected assignment or a function call
[eval reload-after-bad] OK: "M.version=2 counter=2"
```

Recompiling a same-named chunk and re-executing it replaces the module
table (`M.extra` set by gameplay between reloads is gone), while plain
globals (`counter`) silently persist and keep incrementing. A failed
compile leaves the previous globals untouched — atomicity of *compile*
is free, atomicity of *state* is entirely the host's problem. §8/ADR-0010
define the Dabi-owned migration policy on top of this primitive.

## 5. Probe B — mlua `luau-jit` feature (native codegen, x86_64 Linux)

Build: **57.3 s** (vs 40.9 s no-JIT), exit 0. Same probe binary as A
(markers renamed B), run under `timeout 10`, exit 0. Headlines verbatim:

```text
[hello] OK
[eval version] OK: "Luau 0.748"
[eval globals] OK: "os=table,io=nil,require=function,loadstring=function,debug=table,package=nil,..."
[memB-bomb] ERR after 552.584µs: memory error: not enough memory
[infinite] ERR after 100.225535ms: runtime error: interrupt: time limit exceeded (probe)
[reload v2] version=2 n=2 extra=None
```

Mechanics (source): `luau-jit = ["luau", "ffi/luau-codegen"]` →
`luau0_src::Build::enable_codegen(true)` compiles Luau's CodeGen lib;
mlua sets process-global fflags once (`luau/mod.rs init_jit_flags`:
`LuauCallFeedback`, `LuauEmitCallFeedback`, `LuauCIProto`,
`LuauPromoteProto`, `LuauVirtualBcBuilder`).

Honest limits of this probe: identical behaviour on trivial scripts
proves the JIT build *links and runs*, not that any function was actually
native-compiled (Luau JIT compiles *selected* functions; upstream
performance page, fetched 2026-12-11: "Luau has been updated to include
an optional JIT component for x64 and arm64 platforms… automated JIT
compilation decisions based on statistics/tracing are not performed",
and "JIT compilation is not available on many platforms Luau runs on").
No perf claim is made from probe B. JIT perf/coverage measurement
(e.g. a compute-loop bench with/without `luau-jit`, and whether
`@native`-style selection is needed) is a follow-up slice, not this
probe. Mobile/web JIT: native codegen needs executable memory; upstream
docs themselves scope JIT to x64/arm64 desktop-class platforms. Whether
Android/iOS/webviews permit it is **unprobed** (§9) — spec §4 forbids
assuming identical builds, so ADR-0010 makes no-JIT the default profile
and JIT an opt-in native-desktop feature.

## 6. Probe C — `piccolo = "=0.3.3"` (pure Rust, **plain Lua, not Luau**)

Build: 9.5 s first attempt failed on a probe-code type error
(`&[u8; 17]` vs `&[u8]` — recorded in `logs/buildC.log`, fixed);
rebuild 0.84 s incremental. Run under `timeout 10`, exit 0.
Sources: `/tmp/opencode/luau-probe/probeC/src/main.rs`.

What piccolo 0.3.3 actually is (registry README + stdlib sources):
"An experimental stackless Lua VM implemented in pure Rust…
*Pragmatically compatible with some version(s) of PUC-Rio Lua*" — its
`math` table even exposes Lua-5.4-style `maxinteger`/`mininteger`/
`tointeger`. The census hypothesis "pure Rust Luau interpreter" is
**false** for piccolo. Verbatim Luau-syntax results:

```text
[piccolo luau-continue] LOAD ERR: runtime error: parse error at line 1: expression is not a statement
[piccolo luau-type-annotation] LOAD ERR: runtime error: parse error at line 1: found "Colon", expected "grouped expression or name"
[piccolo luau-compound] LOAD ERR: runtime error: parse error at line 1: expression is not a statement
[piccolo luau-if-expr] LOAD ERR: runtime error: parse error at line 1: found "If", expected "grouped expression or name"
[piccolo luau-generalized-iter] EXEC ERR: runtime error: type error, expected function, found table
[piccolo luau-buffer] EXEC ERR: runtime error: type error, expected table, found nil
[piccolo luau-bit32] EXEC ERR: runtime error: type error, expected table, found nil
[piccolo plain-lua-hello] EXEC ERR: lua error: plain=42
```

Sandbox surface (host-side `Context::get_global` dump, trimmed — full
Debug output in `logs/runC.log`): `Lua::core()` installs **no** `os`,
`io`, `require`, `loadstring`, `debug`, `package`, `print`, `_G`,
`buffer`, `bit32`, or `utf8` (all `Nil`); `coroutine`/`string`/`math`/
`table` are present but minimal (`table` = only `pack`/`unpack` in the
dump). `Lua::full()` adds exactly one global — `print` — because in
0.3.3 `stdlib/io.rs` contains a single `set_global` call (for `print`,
82-line file); there is no `io.` table and no file I/O even in `full()`.
Fuel stepping works as documented: `[piccolo-step]
step(fuel=100k) finished_thread=false fuel_remaining=-28` — control
returns to the host, which may abandon the thread.

Verdict for Dabi: piccolo's defaults are admirably narrow and its
stackless/fuel design is genuinely interesting, but even an identical
hello-world needs host-composed `print`, `_G` does not exist, and **no
Luau script using `continue`, `+=`, type annotations, if-expressions,
generalized iteration, `buffer`, or `bit32` can run on it**. Adopting it
as the web/mobile profile would silently fork the scripting language
between PIE (Luau) and export (plain Lua) — exactly what spec §8 forbids
("Export uses the same gameplay behavior as PIE"). Rejected as a Luau
fallback; it remains a possible *separate* plain-Lua sandbox for
untrusted data scripts under its own future ADR, which is not proposed
now.

## 7. Probe D — `luau = "=0.739.0"` (luau-rs, pure-Rust Luau port)

Not in the original task list (task C named piccolo), probed because the
census showed `luau` is the only *actual* pure-Rust Luau implementation
and spec §4 requires an interpreter/alternative profile for
web/mobile. Build: **17.9 s** clean (70 crates in lockfile incl.
`jiff`, `lexical`, `strum`…), exit 0. Run exit 0. Verbatim:

```text
[hello] hello from luau-rs
[globals] os=table,io=nil,require=nil,loadstring=nil,debug=table,package=nil,print=function,buffer=table,bit32=table,vector=table
[luau-syntax continue/+=] 4
[os.execute] ERR: runtime error: osexec:1: attempt to call a nil value
[sandbox math.max writable?] false (false=sandbox readonly works)
```

Findings:

- Real Luau: `continue`/`+=` run, `buffer`/`bit32`/`vector` exist,
  `io`/`package` absent, and — unlike mlua — **`require=nil` and
  `loadstring=nil` by default**. No filesystem loader is installed
  behind the host's back. `os`/`debug` are present (cleaned upstream
  set, same as mlua default) and still need explicit-`StdLib`-style
  removal, which luau-rs's API expresses differently
  (`lua.sandbox(true)` reproduced the readonly-library behaviour).
- Its examples document a thread-based interrupt
  (`examples/execution_interrupt.rs`: `interrupt_handle()` +
  `InterruptMode::Requested` + `InterruptAction::Break` →
  `Err(Error::Interrupted)`); not re-probed at runtime here (hello +
  sandbox + syntax sufficed for the profile decision), so luau-rs
  interrupt behaviour is **IMPLEMENTED-UNVERIFIED** in this probe.
- **wasm32 check passes**: `cargo check --target wasm32-unknown-unknown`
  finished in 27.44 s, exit 0 (`logs/checkD-wasm32.log`). Check-only:
  no execution in a browser/Node was attempted.
- Maturity warning is upstream's own (registry README): "`luau-rs` is
  highly experimental and is not ready for production use. API and
  compatibility guarantees are incomplete." Downloads 1,641 total;
  version trails upstream Luau (0.739 vs 0.748).

Role assigned in ADR-0010: candidate for a future web/interpreter
profile **behind the same `dabi_script` facade**, gated on a dedicated
probe (wasm execution, interrupt, memory cap, binding parity). Not the
primary backend.

## 8. Luau language facts (luau.org, fetched 2026-12-11)

Pages actually opened: `https://luau.org/sandbox/`,
`https://luau.org/syntax/`, `https://luau.org/types/`,
`https://luau.org/library/`, `https://luau.org/performance/`,
`https://luau.org/compatibility/`. Load-bearing facts for binding design:

**Syntax vs Lua (syntax/compatibility pages).** Baseline is Lua 5.1 plus:
`continue` statement; compound assignments (`+= -= *= /= //= %= ^= ..=`);
type annotations (`local x: number`, `(a: number) -> string`, `T?`
unions, `::` casts, `type` aliases incl. `export type`); `const` bindings
(Luau's own syntax, *not* Lua 5.4 `<const>` — `<close>`/`<const>`
attributes are explicitly rejected upstream); if-then-else **expressions**;
generalized iteration (`for v in t`, `__iter` metamethod, superseding
`__pairs`/`__ipairs` which do not exist); backtick string interpolation;
floor division `//`; string escapes `\x \u \z`; binary/hex literals and
`_` separators; function attributes (`@name`, incl. native-codegen
selection). Explicitly **absent**: `goto`, `<close>` variables, bitwise
operators (use `bit32`), a 64-bit integer type (single `number` =
IEEE-754 double, exact to 2⁵³), yieldable metamethods, `__gc` finalizers
for tables/userdata from scripts, tail calls. There are no classes in the
language: OOP is tables + metatables (`__index` pointing at a table);
binding design must therefore present entities/components as host
userdata/tables with methods, not expect script-side class syntax.

**Types (types page).** Three inference modes by file header:
`--!nocheck` (off), `--!nonstrict` (**default**, forgiving `any`), and
`--!strict` (full inference, catches e.g. `number + string`). The type
system is structural and *gradual*: annotations are checked by the
analyzer, erased at runtime — the VM does not enforce them. Consequence
for Dabi (spec §8 "typed generated bindings"): `.d.luau` definition files
+ `--!strict` scripts give editor/analysis-time checking, but every host
binding must still validate argument types/JVM-side at runtime, because
`nonstrict`/`nocheck` scripts and dynamic tricks (`setfenv`, raw table
writes) bypass the checker. mlua probes above ran a `--!strict` chunk
successfully, but no analyzer (`luau-lsp`-style) is bundled by mlua —
static checking in Studio is a separate tooling slice; do not claim it
from this probe.

**Standard library available to guests (library page).** Globals:
`assert error gcinfo getfenv setfenv print pcall xpcall type typeof
next pairs ipairs unpack select tostring tonumber rawget rawset rawequal
rawlen getmetatable setmetatable newproxy*`. Libraries: `math` (incl.
Luau extensions `clamp sign round isnan isinf isfinite noise map lerp`),
`table` (incl. `create find clear freeze isfrozen clone move pack`),
`string` (incl. `split pack unpack packsize`), `coroutine` (incl.
`isyieldable close finally`), `bit32`, `utf8`, `buffer` (fixed-size,
**1 GiB max per buffer**, little-endian reads/writes, `readbits/
writebits`), `vector` (3-wide default; `create magnitude normalize
cross dot angle floor ceil abs sign clamp max min`, fields
`x/X y/Y z/Z`), reduced `os` (`clock date difftime time` only) and
reduced `debug` (`info traceback` only). `newproxy` accepts only
`nil/true/false`. Implementation limits worth knowing for diagnostics:
200 locals/upvalues per function, 255 registers, 20,000 Lua-call stack
depth (compatibility page).

**Upstream sandboxing model (sandbox page).** Luau-the-language is
designed to embed untrusted code: `io.`/`package.` removed entirely;
`os.` cleaned of `execute`/`exit`/file/env access; `debug.` cut to
`traceback`/`info`; `dofile`/`loadfile` removed; bytecode loading
denied (`loadstring` is text-only; embedders should encrypt/sign any
bytecode they ship, since the VM trusts compiler-produced bytecode);
`collectgarbage` reduced to `"count"`. Isolation inside one VM: all
libraries, the string metatable, and the global table are made
readonly at the VM level (writes including `rawset`/`setmetatable`
fail), and hosts give each script its own env table whose `__index`
points at the builtin globals — exactly the shape mlua's `sandbox(true)`
implements and probe A2 exercised. Upstream's explicit advice: *"to
achieve guaranteed isolation, it's advisable to load trusted and
untrusted code into separate VMs"*; `getfenv`/`setfenv` remain as a
known isolation risk Roblox keeps for compatibility (probe A2b:
`getfenv(1)` in sandbox returns a proxy env with `print` visible —
trusted bindings must never be reachable through a getfenv chain, so
Dabi installs bindings into the script env, not builtin globals).
Interrupts: the VM guarantees the host interrupt handler is called
"eventually" (any function call/loop iteration); Roblox's watchdog
limits Studio scripts to 10 s (configurable) and interrupts all scripts
1 s after shutdown. Memory: no limits by default upstream — the cap is
host-configured (mlua `set_memory_limit`, probe A3).

## 9. Web / mobile constraints (honest list)

Probed on this host (2026-12-11, `wasm32-unknown-unknown` std present on
the stable toolchain only):

- **mlua+Luau on wasm32: FAILED here, not proven impossible.**
  `cargo check --target wasm32-unknown-unknown` for probeA exits 101 in
  ~5 s: `cc` drives `clang++ --target=wasm32-unknown-unknown` which
  fails with `'climits' file not found` / `'string.h' file not found`
  for every Luau C++ TU (`logs/checkA-wasm32.log`). This host has no
  `emcc`/wasi-sdk sysroot (installs forbidden in this probe). A
  wasi-sdk/emscripten sysroot + `LUAU_CXXFLAGS` may fix it; that is a
  future probe, not an assumption. mlua-sys itself warns wasm32 needs
  `vendored` (`find_normal.rs`).
- **luau-rs on wasm32: type-check PASS** (27.44 s, §7). Execution in a
  browser, binding parity, and perf are unprobed.
- **JIT**: x64/arm64 only per upstream; not available on many platforms
  (performance page). Probe B proves desktop x86_64 builds+runs.
  Android/iOS/web executable-memory policy unverified — **no claim**.
  ADR-0010 default profile is no-JIT everywhere; `luau-jit` is an opt-in
  native-desktop feature only.
- **Threads/watchdog**: mlua's `InterruptHandle::arm()` runs the
  watchdog on a host thread (probe A4). Single-threaded targets (wasm)
  cannot do that; the deadline-in-callback form (`set_interrupt`,
  probe A5) is the portable shape and must be the wasm profile's
  mechanism. luau-rs's example interrupt is also thread-request based —
  its wasm story needs its own probe.
- **Mobile (Android/iOS)**: BLOCKED/unprobed. No `aarch64-apple-*` /
  `aarch64-linux-android` Rust targets installed on this host (NDK 28.2
  exists per PROGRESS.md audit, Rust android target does not; installs
  forbidden). Cross-compiling Luau C++ for Android NDK is plausible
  (`cc` + NDK clang) but entirely unverified; iOS tooling absent.
- **C++ toolchain**: any mlua/Luau build host needs a working C++
  compiler (`probeA/B` used gcc/g++ 16.2.1 via `cc`). Pure-Rust
  profiles (luau-rs/piccolo) do not — relevant for minimal CI/export
  builders, recorded as a consequence, not a blocker.

## 10. Hot-reload feasibility (research note)

Mechanism available (probe A6 + `luau/require.rs` source): mlua compiles
a named chunk (`lua.load(src).set_name(name)`, name convention
`@path` = file, `=name` = string chunk) and executes it against the
persistent globals/env; `Lua::create_require_function(R: Require)`
lets the host supply module resolution/caching (mlua owns a
`LOADER_CACHE` keyed by the requirer-provided cache key); the default
`FsRequirer` is just one `Require` impl.

What mlua does **not** provide: any notion of module identity by asset
id, dependency graph, versioning, state snapshot/migration, or
retain-old-on-failure beyond "failed compile doesn't execute". Probe A6
shows the failure modes concretely: naive re-exec loses module-table
state (`extra=None`), leaks plain globals across versions (`counter`
keeps counting), and would keep stale closures/coroutines alive in the
globals if the host doesn't own them.

What Dabi must own (spec §8: "migrates validated state or retains old
implementation on failure") — specified in ADR-0010 §Hot reload:
asset-id-keyed module registry over the VFS (never `FsRequirer`),
source-hash versioning, per-module declared state schema with a
`migrate(old_state, new_version)` contract (or explicit reset),
compile+type-shape validation of the new chunk *before* swap, atomic
retain-old on any failure, and coroutine/timer cleanup for the replaced
module. PIE and export must share this exact path (same registry, same
chunk naming `=dabi:<asset-id>`), differing only in where bytes come
from (project VFS vs `.dabipak`).

## 11. Risks / open items carried to ADR-0010

- mlua 0.12.x is 0.Y.Z: exact pin (`=0.12.3`) + probe-shaped tests are
  the tripwire on every bump (same policy as rapier/ufbx/egui slices).
- Luau is C++: sandbox safety rests on upstream's fuzzing claim
  (sandbox page: "not formally proven"); a future Luau CVE is an
  engine CVE. Mitigation: exact pin, memory cap + interrupt always on,
  no bytecode loading from untrusted sources, separate VM for trusted
  tooling vs game scripts (upstream advice, §8).
- `loadstring`/`getfenv`/`setfenv` remain reachable in mlua's restricted
  profile; ADR-0010 nils `loadstring` for game scripts and keeps
  bindings out of builtin globals.
- luau-rs fallback is immature (1,641 downloads, upstream "not ready
  for production"); wasm/mobile profile is BLOCKED until its own probe.
- Typed-bindings *generation* (spec §8) is not provided by mlua itself
  beyond `LuaUserData`/derive helpers; the first slice is hand-written
  with a codegen path defined in ADR-0010. No analyzer/lsp shipped in
  this probe.

**Status labels:** mlua+Luau no-JIT hello/sandbox/memory/interrupt/
hot-reload-primitive — VERIFIED (probe A, this host, x86_64 Linux).
mlua `luau-jit` builds+runs trivial scripts — VERIFIED (probe B);
JIT coverage/perf — PLANNED. piccolo-as-Luau — FAILED (not Luau, §6).
luau-rs hello/syntax/sandbox + wasm32 *check* — VERIFIED (probe D);
wasm *execution*, interrupt, binding parity — PLANNED/BLOCKED.
mlua on wasm32 — FAILED on this host (no sysroot), BLOCKED pending
wasi-sdk/emscripten probe. Android/iOS — BLOCKED (no targets/device).
