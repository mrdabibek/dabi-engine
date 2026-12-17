# Research — plugin host probe: feature-gated Wasmtime 51.0.1 host (`dabi_plugin`)

Date: **2026-12-17**. Host: Linux x86_64, `rustc 1.100.1
(20ddd0171 2026-11-25)`, `cargo 1.100.1 (3acc79c0c 2026-11-05)`,
workspace toolchain channel `stable` (`rust-toolchain.toml`).

Scope: ADR-0016 (`docs/adr/0016-plugin-abi.md`, status **PROPOSED** — this
slice does not flip it) sanctioned path: script-first remains the shipped
position; this slice adds the Tier-3 `dabi_plugin` crate with a pure host
contract (manifests, capabilities, bookkeeping) compiled by default and a
Wasmtime-backed host behind the off-by-default `wasm` Cargo feature. It
records tree evidence for the follow-up "Phase B host slice" without
claiming ADR acceptance or any Android/web plugin support.

**Verdict: VERIFIED (scoped, feature-gated).** Default
`cargo test -p dabi_plugin --locked` passes 10 contract tests with zero
Wasmtime code in the dependency graph; `cargo test -p dabi_plugin --features
wasm --locked` passes 22 tests (10 contract + 12 handcrafted-Wasm host tests)
against Wasmtime 51.0.1 with fuel, `StoreLimits` memory caps,
capability-gated host imports and poisoning after traps.

## 1. Pin and minimized Wasmtime feature set

- `cargo info wasmtime@51.0.1` (2026-12-17): version 51.0.1 (latest
  52.0.0-rc.1), license **Apache-2.0 WITH LLVM-exception**, rust-version
  **1.97.0** (≤ workspace 1.100), edition 2024. Matches ADR-0016's
  crates.io record.
- Root `Cargo.toml` pins exactly:
  `wasmtime = { version = "=51.0.1", default-features = false, features = ["cranelift", "runtime", "std"] }`.
- Why these three features: `runtime` provides `Store`/`Linker`/
  `StoreLimits`/fuel metering/guest execution; `cranelift` supplies the JIT
  compiler used by `Engine`; `std` is required by both. `cargo tree -e
  features -i wasmtime` confirms the enabled set is only `cranelift`,
  `runtime`, `std` plus implied `once_cell`,
  `wasmtime-jit-icache-coherence`, `wasmtime-unwinder`.
- Disabled default features (from the registry `Cargo.toml`): `anyhow`,
  `async`, `backtrace`, `cache`, `gc`, `gc-copying`, `gc-drc`, `gc-null`,
  `wat`, `profiling`, `parallel-compilation`, `pooling-allocator`,
  `demangle`, `addr2line`, `coredump`, `debug-builtins`, `component-model`,
  `component-model-async`, `threads`, `stack-switching`, `debug`,
  `compile-time-builtins`, `wit-parser`.
  Consequences: no WASI linker, no component model, no async/fibers, no
  rayon parallel compilation, no `wat` parser (tests hand-assemble Wasm
  bytes), no epoch-interruption machinery (fuel is the deterministic bound).
- `runtime` still pulls the `cc` build dependency and transitive packages
  (`cranelift-*`, `wasmparser`, `pulley-interpreter`, `rustix`, `memfd`,
  `object`, `gimli`, `postcard`, `anyhow` as a transitive crate, etc.) —
  see §2.

## 2. Dependency overhead and build time

Measured with `cargo tree -p dabi_plugin --locked -e normal --prefix none`
(unique lines after stripping duplicate markers):

| Configuration | Packages in `dabi_plugin` graph | Notes |
|---|---|---|
| default (`[]`) | 14 (crate + 13 external) | serde/serde_json/thiserror trees only; `grep wasmtime` finds nothing |
| `--features wasm` | 77 (crate + 76 external entries) | +63 package entries over default |

`Cargo.lock` delta from this slice: **+55 external package entries** (54
distinct crate names; `embedded-io` appears at two versions) plus the
`dabi_plugin` member. That includes 10 `wasmtime*` packages (Wasmtime 51.0.1
plus 9 internal/environ crates) and the Cranelift 0.138.1 codegen stack.
Wasmtime 51.0.1's own tree has 22 normal direct children plus 2 build
dependencies (`cc`, `wasmtime-internal-versioned-export-macros`, also a
normal dep).

Build wall times (debug profile, this host, no `cargo clean` used):

- Cold third-party compile + crate compile: **82 s** wall for the first
  `cargo test -p dabi_plugin --features wasm --locked` attempt, which
  compiled all dependencies and then failed on a borrow-checker error in
  `wasm.rs` (fixed: `on_load.as_ref()`, `&mut *store` reborrows).
- After the fix: **6 s** wall (4.89 s compiling/linking `dabi_plugin`,
  12 handcrafted-Wasm tests run in ~0.11 s; `test` profile). Later relinks
  after test edits: ~4 s wall.
- Clippy `--features wasm --all-targets`: clean; rustdoc both configs:
  ~2.5 s each.

No performance numbers are claimed beyond these build/test timings.

## 3. Crate API and v1 ABI contract

Always compiled (default feature set empty):

- `PluginManifest { name, version, capabilities: Vec<PluginCapability>,
  fuel_limit, memory_limit_bytes }` with `parse(&str) -> Result<Self,
  PluginError>`, `validate()`, `has_capability`.
  Validation: name non-empty `[a-z0-9_-]`; version semver-ish
  `MAJOR.MINOR.PATCH` with optional `-`/`+` alphanumeric suffix;
  capabilities from `log`, `state_read`, `state_write`, `commands`
  (duplicates collapse, unknown strings → `PluginError::UnknownCapability`);
  `fuel_limit > 0`; `memory_limit_bytes > 0`; unknown JSON fields rejected.
- `PluginCapability::{Log, StateRead, StateWrite, Commands}` with `ALL`,
  `as_str`, `parse`. `state_read`/`state_write` are reserved v1 names with
  no host import (declaring them currently grants nothing).
- `HostState` pure bookkeeping: `new`, `has_capability`, `set_tick`, `tick`,
  `commands`, `logs`, `denied_calls`, `note_denied`,
  `emit_command_bytes`, `push_log`, `drain`. Caps:
  `MAX_COMMANDS_PER_TICK = 64`, `MAX_LOGS_PER_TICK = 256`,
  `MAX_LOG_BYTES = 4096`; `emit_command` codes: `0` ok, `-1` capability
  denied (`denied_calls += 1`), `-2` invalid UTF-8, `-3` queue full.
- `PluginLog { level: i32, text: String }`, `TickOutput { tick, commands,
  logs, denied_calls, fuel_remaining: Option<u64> }`, `PluginError`
  (`thiserror`): `Manifest`, `UnknownCapability`, `FuelExhausted`,
  `MemoryLimit`, `Trap`, `ImportDenied`, `Instantiate`, `Compile`, `Export`,
  `Poisoned`.

`wasm` feature (`PluginHost`, `LoadedPlugin`, `PluginTickReport`):

```rust
impl PluginHost {
    pub fn new() -> Result<Self, PluginError>;
    pub fn instantiate(&self, manifest: &PluginManifest, wasm_bytes: &[u8])
        -> Result<LoadedPlugin, PluginError>;
}
impl LoadedPlugin {
    pub fn manifest(&self) -> &PluginManifest;
    pub fn memory_size_bytes(&self) -> usize;
    pub fn next_tick(&self) -> u64;
    pub fn is_poisoned(&self) -> bool;
    pub fn tick(&mut self) -> Result<TickOutput, PluginError>;
    pub fn run_ticks(&mut self, ticks: u32) -> Result<PluginTickReport, PluginError>;
}
pub struct PluginTickReport { pub ticks_run: u32, pub commands: Vec<String>,
    pub logs: Vec<PluginLog>, pub denied_calls: u32, pub fuel_remaining: Option<u64> }
```

### Host imports (complete v1 allowlist; anything else → `ImportDenied`)

| Import | Signature | Contract |
|---|---|---|
| `env.log` | `(level: i32, ptr: i32, len: i32) -> ()` | Requires capability `log`; denied → no-op + `denied_calls += 1`. `level` must be `0..=4` or host error/trap. Guest `memory[ptr..ptr+len]` bounds-checked (OOB → host error mapped to `PluginError::Trap`). Text decoded lossy UTF-8, truncated to 4096 bytes on a char boundary, at most 256 logs per tick. |
| `env.get_tick` | `() -> i64` | Always available; returns current tick index (same value passed to `on_tick`). |
| `env.emit_command` | `(ptr: i32, len: i32) -> i32` | Requires capability `commands`; denied → `-1` without reading memory + `denied_calls += 1`. Strict UTF-8 else `-2`; queue ≥ 64 → `-3`; success `0`. OOB pointer/length traps. |

### Guest exports and limits

- `memory` required; initial size (`minimum pages * page size`) tested
  against `memory_limit_bytes` before instantiation → `MemoryLimit` on
  exceed. Store limiter: `StoreLimitsBuilder::new().memory_size(limit)
  .instances(1).tables(4).memories(1).table_elements(1024).build()`.
  Growth beyond the limit makes `memory.grow` return `-1` to the guest
  (tick still succeeds, host-observed size stays within limit).
- `on_tick` required, signature `(i64) -> ()` (`Export` error if missing or
  mismatched). `on_load` optional `() -> ()`; runs once before the first
  `on_tick` with its own fresh `fuel_limit` budget; its output is included
  in the first `TickOutput`/report.
- Engine config: `consume_fuel(true)`, `memory_init_cow(false)` (per
  ADR-0016 COW caveat: deterministic instantiation/data-init fuel). Fuel is
  reset to `manifest.fuel_limit` before `on_load`, before every `on_tick`,
  and before instantiation (so a module `start` function is bounded too;
  start-section output is discarded). Out-of-fuel → `PluginError::FuelExhausted`.
- Any call error/trap marks the instance poisoned; later calls return
  `PluginError::Poisoned` (trapped store is never reused, per ADR-0016).
- Boundary: emitted commands are opaque strings queued for the host; this
  crate does not execute them and does not touch `dabi_commands` yet —
  journal submission/validation is the integration's job. No host state
  read beyond the tick, no filesystem/network/GPU/WASI/component-model/
  async/epochs.
- Optional example: `crates/dabi_plugin/examples/plugin_run.rs`
  (`required-features = ["wasm"]`) reads a manifest JSON, a `.wasm` file and
  a tick count, runs `run_ticks`, prints the report; not exercised by a
  checked-in fixture module.

## 4. Test evidence (hand-assembled core Wasm, no `wat` feature)

Commands run on 2026-12-17 from the workspace root:

- `cargo test -p dabi_plugin --locked` → **10 passed**, 0 failed
  (`tests/contract.rs`; `tests/wasm_host.rs` compiles to 0 tests without
  the feature). 0 unit tests, 0 doctests.
- `cargo test -p dabi_plugin --features wasm --locked` → **22 passed**, 0
  failed: 10 contract + **12** `tests/wasm_host.rs` tests (0.11 s test
  time). 0 unit tests, 0 doctests.
- `cargo clippy -p dabi_plugin --all-targets --locked -- -D warnings` and
  `... --features wasm --all-targets --locked -- -D warnings` → clean.
- `RUSTDOCFLAGS="-D warnings" cargo doc -p dabi_plugin --no-deps --locked`
  (default and `--features wasm`) → clean.
- `cargo check --workspace --locked` → exit 0 (3.87 s; unrelated
  pre-existing warnings in other crates, none in `dabi_plugin`).

Handcrafted modules (byte-builder in `tests/wasm_host.rs`: magic/version,
type, import, function, memory, export, code and data sections):

| Module / scenario | Test | Result |
|---|---|---|
| `env.log`/`env.get_tick`/`env.emit_command` imports; `memory` + `on_load` + `on_tick`; data `"hello"`, `"cmd:ping"`, `"loaded"`; `on_tick` checks `get_tick == param` else `unreachable` | `minimal_plugin_logs_and_emits_commands_per_tick` | first tick logs `loaded`+`hello`, command `cmd:ping`, tick 0; later ticks `hello` + command; `run_ticks(3)` = 3 ticks, 3 commands, 4 logs; `fuel_remaining > 0` |
| Same module twice on fresh instances/hosts, same fuel | `identical_module_and_fuel_replay_identically` | full `PluginTickReport` equal including `fuel_remaining` (fuel determinism with COW init disabled) |
| Same module with capability subsets `[]`, `["log"]`, `["commands"]` | `capability_denials_return_error_codes_without_trapping` | denials counted (3/2 first tick, 2/1 later), no commands/logs leak, no trap |
| `loop (void) br 0` | `infinite_loop_exhausts_fuel_then_instance_is_poisoned` | `Err(FuelExhausted)` with 5,000 fuel in < 5 s; next `tick` → `Err(Poisoned)` |
| `memory.grow` by 1 page (limit 3 pages) / by 1 page (limit 1 page) / by 10 pages (limit 2 pages) | `memory_growth_is_capped_by_manifest_limit` | sizes 131,072 / 65,536 / 65,536 bytes; refused growth is not a trap |
| Initial memory 2 pages, limit 1 page (65,536 B) | `initial_memory_over_limit_fails_with_memory_limit` | `Err(MemoryLimit)` with "exceeds" in message |
| No `on_tick`; no `memory` export; `on_tick` typed `() -> ()` | `missing_and_invalid_exports_are_typed_errors` | all `Err(Export)` naming the offending export |
| Imports `env.nope`, `wasi_snapshot_preview1.proc_exit` | `imports_outside_allowlist_are_denied` | `Err(ImportDenied)` with exact `module::name` |
| `env.log` with one `0xff` byte; `env.emit_command` with the same byte (return dropped) | `invalid_utf8_is_lossy_for_logs_and_strict_for_commands` | log text `"\u{fffd}"`; command rejected (`-2`), queue empty, no denial, tick healthy |
| `env.log` with `ptr = 65 536` on 1-page memory | `out_of_bounds_host_argument_traps_and_poisons` | `Err(Trap)` mentioning out-of-bounds; instance poisoned |
| `unreachable` in `on_tick` | `trap_poisons_instance_and_reports_message` | `Err(Trap)` mentioning `unreachable`; next tick `Err(Poisoned)` |
| Manually mutated manifest with `fuel_limit = 0`; `run_ticks(0)` | `instantiate_revalidates_manifest_and_zero_ticks_is_a_noop` | `Err(Manifest)`; zero-tick report has `ticks_run = 0`, `fuel_remaining = None` |

Default-feature contract tests (`tests/contract.rs`, 10 tests) cover manifest
parsing/validation for all four capabilities, unknown capability typing,
name/version rejection tables, duplicate collapse, unknown-field/malformed
JSON/zero-budget rejection, manual `validate`, `HostState` capability
denial codes (`-1`/`-2`/`-3`/`0`), 64-command queue cap, log truncation on a
multi-byte char boundary (4096-byte cap) and 256-log cap, and drain/reset
semantics.

## 5. Limits / unverified / blocked

- ADR-0016 remains **PROPOSED**; triggers 1 (named third-party untrusted
  plugin consumer), 2 (external review of the manifest sketch), 4 (Android
  AVD/device probe) and 5 (formal supply-chain audit) are not satisfied by
  this slice. No `dabi_commands` journal submission is wired yet (commands
  are opaque journal candidates); no plugin CLI subcommand exists.
- Only `x86_64-unknown-linux-gnu` was compiled/tested. Android/iOS targets
  were not probed; `wasm32-unknown-unknown` browser hosting is structurally
  unavailable with Wasmtime's `runtime` feature (ADR-0016 footnote).
- Fuel determinism is asserted on this host only; no cross-platform replay
  claim. Epoch interruption is deliberately not configured.
- Host-function OOB, invalid UTF-8, log/command caps and wrong import
  signatures are covered; a wrong `on_load` signature is implemented but
  not exercised by a test, and a module `start` function's fuel bound is
  implemented but not exercised by a guest test.
- `wasmtime` 51.0.1 is an exact pin; any bump requires re-probing feature
  names, license/MSRV and this suite. License notice integration into
  third-party notices/SBOM is an ADR-0001 gate artifact not created here.
- Wasmtime CVE/sandbox-escape risk is not provable by tests; this probe
  demonstrates API-level isolation/caps only.

## 6. Sources

- `crates/dabi_plugin/Cargo.toml`, `src/{lib,manifest,host,error,wasm}.rs`,
  `tests/{contract,wasm_host}.rs`, `examples/plugin_run.rs` (read/edited
  and executed 2026-12-17 in this tree).
- `docs/adr/0016-plugin-abi.md` (read fully 2026-12-17; addendum appended,
  status unchanged).
- `cargo info wasmtime@51.0.1` and registry source
  `wasmtime-51.0.1/Cargo.toml` + `src/{config.rs,runtime/{limits.rs,
  linker.rs,store.rs,memory.rs,trap.rs,func.rs}}` (inspected 2026-12-17
  for feature names and API signatures).
- `cargo tree`/`cargo test`/`cargo clippy`/`cargo doc` output captured in
  this session (commands in §4).
