# ADR 0016 — Plugin ABI: script-first now, Wasmtime (feature-gated) as the only sanctioned untrusted-code path, native `cdylib` loading rejected for third-party plugins

Status: **PROPOSED** (2026-12-12). Not accepted yet — a lead decision is
required before any plugin-host code lands. Numbering evidence:
`ls docs/adr/` on 2026-12-12 showed 0001–0015 only (no 0016 existed), so
0016 is the next free number at write time.
Scope/gates: master spec §4 line 130 ("Native Rust static plugins and
optional trusted dynamic plugins using a stable versioned C ABI or
equivalent boundary, not an unstable Rust ABI"; "Optional WASM plugin
host (evaluate Wasmtime native and a compatible browser strategy).
Explicit capability manifests, bounded memory, fuel/epoch interruption
where supported, no ambient filesystem/network/WASI permissions"),
§8 "Scripting, graphs and plugins" line 297 (typed bindings; deny
ambient file/network/process; cap resources; interrupt runaways;
native plugin boundary uses explicit versions/handles/lifetime/thread
rules; WASM plugins declare capabilities and resource budgets),
§13 Phase 4 gate line 440 ("plugin contracts and sandbox").
Prior ADRs: 0001 (pin stable deps after verifying; exact pins, license
record), 0010 (mlua/Luau sandbox, caps, wasm/mobile gaps), 0013 (web
target), 0014 (commands/journal compatibility is §5 below), 0015
(Apple targets absent on this host).

## Context

- **Dabi has no plugin system today.** No plugin crate, no dynamic
  loading, no capability manifest exists in the workspace (workspace
  `Cargo.toml` members list, 2026-12-12). Extensibility today is:
  (a) Luau gameplay scripts through Tier-3 `dabi_script`, and
  (b) compile-time Rust code in the tree. Master-spec Phase 4
  (line 440) asks for "plugin contracts and sandbox" in the gameplay
  slice — *contracts* are a design artefact; dynamic loading is not
  yet justified by any consumer.
- **The proven sandbox baseline is Luau.** ADR-0010 (ACCEPTED) +
  `crates/dabi_script/src/lib.rs` (verified 2026-12-12): VM built with
  an explicit `StdLib` allowlist, filesystem `require` replaced by a
  VFS require, `loadstring`/`getfenv`/`setfenv` nilled, memory cap
  `set_memory_limit(64 MiB)` per VM, 100 ms wall-clock deadline
  interrupt per run, host-owned failure isolation (a capped/erroring
  module does not poison the VM). Known honest gap carried from
  ADR-0010: the deadline is *wall-clock*, so the interruption point
  is not deterministic; instruction counting was explicitly not a
  slice-1 feature. Any plugin path must be compared against this
  baseline, not against an ideal.
- **Editor authoring mutations already have a journal.** Tier-2
  `dabi_commands` (verified `crates/dabi_commands/src/lib.rs`
  2026-12-12): `CommandJournal::execute` checks base revision,
  applies commands under a `CommandContext` carrying a `Permission`
  (mutating commands must call `ensure_write`), bumps revision,
  pushes undo, clears redo, returns a `TransactionReceipt`. Spec §5
  (line 200) generalises this to "human editor tools, AI, scripts
  with editor permission, CLI and plugins". Consequence: a plugin
  that can mutate the World directly bypasses undo/revision/audit by
  construction; a plugin that can only *submit typed commands*
  inherits the journal for free. (Note the honest v1 limit recorded
  in that crate: no staging copy, compensation-based atomicity, no
  file/GPU/external side-effect handling — plugins must not be given
  side-effecting host functions under this ADR.)
- **Determinism/headless is a stated engine goal** (spec: PIE/export
  parity line 297; deterministic lockstep only as explicit config +
  reproducibility test, §4 line 128). Plugin execution must be
  replayable headlessly: same inputs + same budgets ⇒ same command
  submissions, or the plugin's effects are untestable in CI.

### Options, with current verified facts (accessed 2026-12-12)

**A. Script-only (status quo Luau).** No new dependency. Caps proven
above. Gaps: performance ceiling of an interpreter; no-JIT is the
default on every target (ADR-0010); wasm profile is a stub returning
`UnsupportedPlatform` (`dabi_script` lib docs, "Wasm profile"
section) — so script-only does *not* cover the browser target today
either. Third-party binary/asset-importer workloads (native codecs,
heavy compute) cannot be expressed.

**B. WASM plugins hosted by Wasmtime.** Crates.io API (accessed
2026-12-12): `wasmtime` max stable **51.0.1** (published
2026-12-04; 52.0.0-rc.1 exists as a release candidate and is *not*
proposed for pinning), license **Apache-2.0 WITH LLVM-exception**,
MSRV 1.97.0 ≤ workspace 1.100.1, edition 2024. The 51.0.1
dependencies endpoint lists 58 direct dependencies (transitive graph
larger; `cc` is pulled by the default `runtime` feature) — a
material supply-chain addition under ADR-0001 policy (pin stable
after verifying with crates.io; record license in third-party
notices). Wasmtime docs (accessed 2026-12-12):
- *Sandbox*: WebAssembly must import all functionality; no raw
  syscalls; memory isolation between instances (wasmtime.dev/security).
  WASI is capability-based: a guest gets only the imports/descriptors
  the host grants. Dabi would grant *no* WASI filesystem/network/
  process imports — guests get Dabi host functions only.
- *Interruption*: **fuel is deterministic** (same program + same fuel
  ⇒ interrupted at the same location) but costs more overhead;
  **epochs are non-deterministic** (wall-time based; measured ~10%
  slowdown vs fuel's higher cost; docs quote up to 2–3× difference in
  some measurements) and do not interrupt host calls or bulk
  `memory.copy` mid-operation — hosts needing strict limits must
  also bound heap with a `ResourceLimiter` (wasmtime.dev interrupt
  guide + `Config` docs). Fuel caveat: with copy-on-write memory
  init (default), instantiation fuel varies by platform; disable
  `memory_init_cow` where cross-platform identical fuel matters.
- *Memory/resource caps*: `StoreLimitsBuilder` (`memory_size` per
  linear memory, `table_elements`, `instances`/`tables`/`memories`
  defaulting to 10,000 — Dabi must set small explicit values) via
  `Store::limiter` (docs.rs `wasmtime` API).
- *Platform tiers* (wasmtime.dev/stability-tiers, accessed
  2026-12-12): Tier 1 targets are `x86_64-unknown-linux-gnu`,
  `x86_64-apple-darwin`, `x86_64-pc-windows-msvc` only. Tier 2 adds
  `aarch64-unknown-linux-gnu` / `aarch64-apple-darwin` (among others).
  `aarch64-linux-android`, `x86_64-linux-android`, `aarch64-apple-ios`
  and `wasm32-wasip1` are **Tier 3** (best-effort; missing CI testing
  / dedicated maintainer). Footnote 4 on `wasm32-wasip1`: "Wasmtime's
  cranelift and winch features can be compiled to WebAssembly but not
  the `runtime` feature at this time. This means
  Wasmtime-compiled-to-wasm can itself compile wasm but **cannot
  execute wasm**." Cranelift/Winch also require a host OS supporting
  executable memory pages and have no 32-bit target support
  (wasmtime.dev/stability-platform-support).
  ⇒ A Wasmtime host **cannot run inside the `wasm32-unknown-unknown`
  browser build**. Browser plugin execution would need a different,
  separately-probed strategy (e.g. JS-hosted Wasm) or an explicit
  "no plugins in web exports" policy. Android is Tier-3/unprobed
  here and needs an AVD/device probe before any claim.

**C. Native `cdylib` plugins loaded in-process (`libloading`).**
Crates.io API (accessed 2026-12-12): `libloading` **0.9.1**
(published 2026-11-13), license **ISC**, MSRV 1.88.0 — tiny and
permissive; `cargo search libloading` on 2026-12-12 agrees (0.9.1).
The loader itself is not the problem; the loaded code is. In-process
native code shares the host address space: it can corrupt engine
memory, deadlock host locks, spin forever (no safe in-process
watchdog can preempt it), and touch filesystem/network/GPU directly.
No fuel/epoch/memory-cap mechanism exists for native code in-process.
This fails every criterion below except raw performance and
first-party convenience. It is exactly the "optional *trusted*
dynamic plugins" case in spec §4 — trust must be earned per-plugin
(first-party, signed, reviewed), not assumed for third-party code.

### Criteria comparison

| Criterion | A. Luau-only | B. Wasmtime host | C. Native cdylib in-process |
|---|---|---|---|
| Sandbox (compromised/buggy plugin) | Proven caps: 64 MiB VM mem, 100 ms interrupt, deny-by-default surface (ADR-0010). Empirical (fuzzed C++), not proven. | Memory-isolated guest; imports-only authority; `StoreLimits` + fuel/epoch bounds. Strongest available. Not a proof vs runtime CVEs. | **None.** Full process compromise by design. |
| Memory/time caps vs Luau baseline | Baseline itself. Wall-clock deadline ⇒ non-deterministic trap point. | Fuel ⇒ deterministic bound (stronger for replay); epochs ⇒ cheap but non-deterministic. `StoreLimits.memory_size` per-memory (set explicitly). | No enforceable caps in-process. |
| Determinism / headless replay | Interpreter semantics deterministic; *timeout point* is not (wall clock). | Fuel mode deterministic (modulo COW-init caveat above). Epoch mode explicitly non-deterministic — banned for headless/replay paths. | None (time, threads, host state all reachable). |
| Journal compatibility | Gameplay bindings today mutate via worker thread (runtime play, not editor authoring). Editor-authoring plugins must submit `dabi_commands` transactions — same rule proposed for B. | Guest gets `submit_command(envelope bytes)` host fn only; host validates schema/permissions/revision via `CommandJournal::execute`. No direct World access ⇒ undo/audit inherited. | Can bypass journal entirely (raw pointers). Unacceptable for editor plugins. |
| Platform coverage | Native desktop/Android (interpreter); **wasm is a stub today** (ADR-0010). | Tier 1: x86_64 Linux/macOS/Windows. Tier 2: aarch64 Linux/macOS. Tier 3: Android/iOS (unprobed). **Cannot execute guests on wasm32** (runtime feature unavailable). | Per-OS/arch `.so`/`.dll`/`.dylib` per plugin build; no wasm, no Android-store-friendly story; signing/notarisation per plugin. |
| Supply chain (ADR-0001) | No new deps. | New: wasmtime `=51.0.1`-class exact pin (proposal; re-verify at slice time), Apache-2.0 WITH LLVM-exception (permissive; record notice; engine code stays MIT OR Apache-2.0, dep is linked not relicensed). 58 direct deps + `cc` build. Fast release cadence (48→51 in Nov–Dec 2026 per crates.io dates) ⇒ exact pin + re-probe per bump, same discipline as mlua. | `libloading =0.9.1`, ISC, tiny. Supply-chain-cheap, security-expensive. |

## Decision (PROPOSED)

1. **Now (Phase A): script-first, no dynamic loading shipped.**
   Extensibility = Luau (`dabi_script`, ADR-0010) for gameplay and
   trusted tooling, plus *static first-party* Rust plugins
   (compile-time registration in the binary — importers, editor
   tools — trusted code, no ABI, no loading). No `cdylib` loading,
   no Wasmtime dependency, and no plugin crate is created until a
   trigger below fires (no-empty-crates rule). This ADR + a
   docs-only manifest sketch (trigger 2) are the Phase-4 "plugin
   contracts" artefact until then; Phase-4 gate wording must be
   reported as contracts+sandbox VERIFIED via Luau, dynamic plugin
   hosting PLANNED — not claimed as shipped.
2. **Sanctioned untrusted path (Phase B, when triggered): Wasmtime
   host behind an off-by-default Cargo feature** (e.g.
   `plugin-wasm` on a future Tier-3 host crate; exact tier/crate name
   decided by the slice ADR/probe, dependencies only on earlier
   tiers per ADR-0001 DAG). Non-negotiable slice properties:
   - Core-Wasm guests + explicit Dabi host imports. **No WASI**
     filesystem/network/process/entropy/clock imports (no ambient
     authority, spec §4); guests declare a capability manifest
     (requested host functions + memory/fuel budgets); the host
     rejects undeclared imports and missing/mismatched manifest
     versions before instantiation.
   - **Fuel-bounded execution for every headless/CI/replay path**
     (deterministic trap point; `memory_init_cow` disabled where
     cross-platform fuel identity is asserted). Epochs permitted
     only on interactive native paths where non-determinism is
     acceptable *and* heap is `StoreLimits`-bounded (bulk-copy
     caveat). A store's fuel resets per callback; a trapped store is
     discarded, never reused for accounting (docs.rs `Config` note).
   - `StoreLimits` set explicitly and small (memory per instance,
     instance/table/memory counts) — never the 10,000 defaults.
   - **Journal-only mutation**: the sole authoring capability is
     submitting serialised `dabi_commands` envelopes; the host runs
     revision/permission/schema validation and `execute`. Read
     access, if any, is snapshot data copied into guest memory.
     No host function performs file/GPU/network side effects in
     slice 1 (v1 journal atomicity does not cover them).
   - Feature-off builds (default, all wasm32 builds, minimal
     server/player builds) contain zero Wasmtime code. On
     `wasm32-unknown-unknown` the host feature must not compile in
     at all (Tier-3 footnote: runtime cannot execute guests there);
     web exports ship Luau-stub parity or no plugins — never a
     silently different plugin semantics.
   - Exact pin (`=51.0.1` at proposal time; re-verify latest stable
     + license + MSRV at slice time), `cargo` license/notice record,
     compile probe on x86_64 Linux first, Android AVD probe before
     any Android claim.
3. **Native dynamic loading (`cdylib` + `libloading`) is rejected
   for third-party/untrusted plugins in both phases.** Revisit only
   as: (a) first-party *static* plugins (already allowed in Phase A,
   no loading involved), or (b) a future separate ADR/probe for
   *out-of-process* native workers (IPC + OS sandbox + resource
   limits, modelled on the asset-import worker) — never in-process
   loading of untrusted code. Spec §4's "stable versioned C ABI"
   requirement applies to (b) if it ever happens; Rust-ABI dynamic
   plugins remain banned.

### Trigger conditions for Phase B (all must hold to start the slice)

1. A concrete untrusted-plugin consumer exists that Luau and static
   first-party Rust genuinely cannot serve (named importer/tool +
   named third-party author), not a speculative "plugins someday".
2. A docs-only manifest/contract sketch (capability names, budget
   fields, envelope versioning) is reviewed — the guest API is
   designed before the host is built.
3. Headless replay harness exists: same guest + same fuel + same
   inputs ⇒ identical submitted-command sequence (test asserts it).
4. Platform probes pass where claimed: x86_64 Linux compile+run
   (Tier 1), Android AVD/device memory-cap+trap test before any
   Android plugin claim; web explicitly out of Phase B scope.
5. Supply-chain review green: exact pin, license record
   (Apache-2.0 WITH LLVM-exception), transitive-dep audit.

If any trigger is unmet, the engine stays on Phase A. Phase B
completion does not auto-enable Phase C anything; native dynamic
loading needs its own future ADR.

## Alternatives considered

- **Native cdylib now (spec-literal reading):** rejected for
  untrusted plugins (see criterion table: no caps, no journal
  enforcement, no determinism). The spec's own qualifiers ("trusted",
  "stable versioned C ABI", §6.6 "no arbitrary plugin auto-loading")
  support the gated reading adopted here.
- **Wasmtime now, unconditional dependency:** rejected. It would put
  58+ direct deps and a `cc`-built runtime into every build
  (including wasm32/minimal profiles where it cannot work) before
  any consumer exists, violating the no-empty-crates / justify-by-
  slice rules. Feature-gated + trigger-gated instead.
- **Component-model/WASI-first guests:** deferred. WASI capability
  grants are the wrong default surface for Dabi plugins (filesystem/
  network temptations); plain core-Wasm + Dabi host imports is the
  smaller, auditable slice. Revisit only with a named consumer.
- **Luau forever, no binary plugins ever:** rejected as a permanent
  stance. Heavy native workloads (codecs, CAD tessellation — spec
  §6.6 worker isolation model) may eventually need real compute
  under sandbox; Phase B keeps that door open without opening it now.

## Consequences / deferred

- Phase 4 reports plugin *contracts + Luau sandbox* as the shipped
  artefact; dynamic plugin hosting stays PLANNED with triggers
  above. No UI/CLI/docs may claim plugin loading until Phase B
  slice evidence exists.
- Luau remains the only third-party-executable-code path shipped
  until Phase B; its known limits (wall-clock interrupt
  non-determinism, wasm stub) are inherited honestly by the plugin
  story — a future deterministic-instruction-budget for scripts
  (ADR-0010 revisit) would close the gap from the script side.
- Browser/Android plugin claims are blocked on Tier-3/probe
  evidence (Wasmtime-on-wasm32 impossibility is structural, not a
  missing flag). Apple plugin hosting additionally inherits
  ADR-0015's macOS-host block.
- Wasmtime churn (monthly majors in late 2026) is a standing cost
  once adopted: exact pin + probe/sandbox suite per bump, budgeted
  in the Phase B slice, not discovered later.
- Skills/AI-tool extensibility (spec §9) is *not* a plugin-ABI
  consumer under this ADR: skill scripts stay in their isolated-
  worker/WASM-if-supported pipeline; this ADR governs engine
  plugins only.

## Sources (accessed 2026-12-12)

- crates.io API `https://crates.io/api/v1/crates/wasmtime` and
  `/wasmtime/51.0.1` (version 51.0.1 stable max, 52.0.0-rc.1 max,
  license Apache-2.0 WITH LLVM-exception, MSRV 1.97.0, dates) and
  `https://crates.io/api/v1/crates/wasmtime/51.0.1/dependencies`
  (58 direct dependencies); `cargo search wasmtime` run locally
  2026-12-12 (shows 52.0.0-rc.1 as newest — hence stable pin taken
  from API `max_stable_version`, not search output).
- crates.io API `https://crates.io/api/v1/crates/libloading`
  (0.9.1, ISC, MSRV 1.88.0, 2026-11-13); `cargo search libloading`
  run locally 2026-12-12.
- Wasmtime docs: `https://docs.wasmtime.dev/stability-tiers.html`
  (Tier 1/2/3 targets; wasm32-wasip1 runtime footnote),
  `https://docs.wasmtime.dev/stability-platform-support.html`
  (executable memory, no 32-bit Cranelift, Pulley caveat),
  `https://docs.wasmtime.dev/examples-interrupting-wasm.html`
  (fuel deterministic vs epochs ~10% / 2–3× notes, COW fuel caveat),
  `https://docs.wasmtime.dev/security.html` (imports-only sandbox,
  memory isolation), docs.rs `wasmtime` `Config`/`Store`/
  `StoreLimitsBuilder` pages via wasmtime.dev API docs (fuel trap
  accounting, limiter defaults 10,000).
- Local files read 2026-12-12: master spec
  `/home/xz/Downloads/Dabi_Engine_MASTER_PROMPT_V2.md` §§4/5/8/13,
  `docs/adr/0001-tech-stack.md`, `docs/adr/0010-scripting-luau.md`,
  `docs/adr/0013-web-target.md`, `docs/adr/0014-networking-transport.md`,
  `docs/adr/0015-apple-platforms.md`, `crates/dabi_script/src/lib.rs`,
  `crates/dabi_commands/src/lib.rs`, workspace `Cargo.toml`.

## Follow-up slices

1. **Manifest sketch (docs-only, no code):** capability manifest
   fields, budget fields, envelope/host-import versioning rules for
   Phase B; reviewed against triggers 1–2. (`docs/research/` note.)
2. **Determinism probe (throwaway, `/tmp`):** Wasmtime 51.x fuel
   replay test — same module+fuel+inputs ⇒ identical host-call log
   on x86_64 Linux; `StoreLimits` trap test; record compile time +
   binary size delta. No workspace dependency yet.
3. **Android Tier-3 probe (only if Android plugins are claimed):**
   AVD/device fuel+memory-cap run; record result or explicit
   "Android: no plugins" policy.
4. **Phase B host slice (only when all triggers hold):** Tier-3
   `plugin-wasm`-feature host crate, exact pin, journal-only
   `submit_command`, sandbox/capability test suite mirroring the
   `dabi_script` suites, workspace gate green; amend this ADR's
   status with evidence.
5. **Out-of-process native worker ADR (only if a named consumer
   needs native compute):** IPC/OS-sandbox design probe; in-process
   `cdylib` loading stays rejected regardless.

## Implementation-status addendum (2026-12-17)

**Status unchanged: PROPOSED.** This addendum records tree evidence only;
acceptance is still a lead decision, and no UI/CLI claim of plugin hosting is
made.

- **Crate landed:** Tier-3 `crates/dabi_plugin` (workspace member count now
  30 crates + 7 samples) with `default = []` and off-by-default
  `wasm = ["dep:wasmtime"]`. Root `Cargo.toml` pins
  `wasmtime = { version = "=51.0.1", default-features = false, features =
  ["cranelift", "runtime", "std"] }` (`cargo info wasmtime@51.0.1`,
  2026-12-17: Apache-2.0 WITH LLVM-exception, MSRV 1.97.0). Default builds
  and the workspace default graph contain zero Wasmtime code.
- **Pure contract (always compiled):** `PluginManifest` JSON parse/validate
  (name `[a-z0-9_-]+`, semver-ish version, explicit capability list
  `log`/`state_read`/`state_write`/`commands`, non-zero fuel and memory
  limits), `HostState` queues/caps (`MAX_COMMANDS_PER_TICK = 64`,
  `MAX_LOGS_PER_TICK = 256`, `MAX_LOG_BYTES = 4096`) and typed `PluginError`.
- **Wasm host (`wasm` feature):** `PluginHost`/`LoadedPlugin` with fuel
  metering (`consume_fuel(true)`, `memory_init_cow(false)`), `StoreLimits`
  memory ceiling, import allowlist `env.log` / `env.get_tick` /
  `env.emit_command` (all other imports incl. WASI rejected with
  `ImportDenied`), required exports `memory` + `on_tick`,
  optional `on_load`, per-call fuel reset, out-of-fuel →
  `FuelExhausted`, traps poison the instance. No host state reads, no
  filesystem/network/GPU/WASI/component-model/async/epochs; emitted commands
  are opaque journal candidates not yet wired to `dabi_commands`.
- **Verified locally (2026-12-17):** `cargo test -p dabi_plugin --locked`
  10 tests; `cargo test -p dabi_plugin --features wasm --locked` 22 tests
  (10 contract + 12 handcrafted-Wasm host tests covering logs/commands,
  capability denial codes, deterministic replay including fuel, fuel
  exhaustion, memory growth/initial limit, missing/wrong exports, denied
  imports, invalid UTF-8, OOB trap, `unreachable` trap + poisoning); clippy
  `-D warnings` and rustdoc `-D warnings` clean in both feature configs;
  `cargo check --workspace --locked` exit 0. Handcrafted-core-Wasm test
  evidence and build timings: `docs/research/plugin-host-probe.md`.
- **Still unmet / unverified:** ADR triggers 1 (named third-party consumer),
  2 (external manifest-sketch review), 4 (Android AVD/device probe; Apple
  inherits ADR-0015), 5 (supply-chain/SBOM notice integration). Browser
  `wasm32` plugin host remains structurally unavailable with Wasmtime
  `runtime`. Cross-platform fuel identity, wrong `on_load` signature test,
  and module `start`-function fuel test were not exercised. `PROGRESS.md`
  and the coverage-matrix row 54 refresh are owned by the lead gate.
