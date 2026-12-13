//! Dabi Engine scripting facade (Tier 3): sandboxed Luau host, first slice.
//!
//! Backend: mlua 0.12.3 + vendored Luau 0.748, interpreter only (no JIT,
//! no 4-wide vector), per ADR-0010. Building this crate needs a C++
//! compiler (the `cc`-built Luau tree); there is no network at build time.
//!
//! # VM construction (security-critical order)
//!
//! Every host is built in exactly this order in [`ScriptHost::new`]:
//!
//! 1. `Lua::new_with(StdLib::COROUTINE | TABLE | STRING | MATH, …)` — an
//!    explicit allowlist. `OS`, `DEBUG`, `IO`, `PACKAGE`, `UTF8`, `BIT`,
//!    `BUFFER` and `VECTOR` are all off. (ADR-0010 Decision 2 allowed the
//!    extra four Luau libraries; this slice follows the narrower
//!    first-slice allowlist — they can be added per-slice later.)
//! 2. The `dabi` binding table and our VFS `require` function are installed
//!    as globals, and `loadstring`, `dofile`, `loadfile`, `print`,
//!    `getfenv` and `setfenv` are set to `nil`. This must happen before
//!    sandboxing: mlua's Luau setup unconditionally installs a
//!    filesystem-backed `require` and a text `loadstring` regardless of
//!    `StdLib` flags, and both survive sandboxing unless replaced/nilled
//!    first (probe A1/A2/A2b in `docs/research/luau-mlua-probe.md`).
//! 3. `lua.set_memory_limit(64 MiB)`.
//! 4. `lua.sandbox(true)` — last, so the globals above land in the real
//!    globals table that the sandbox environment proxies to.
//! 5. A deadline interrupt callback (`set_interrupt`, probe A5 shape):
//!    active only while [`ScriptHost::run`] executes, 100 ms per run.
//!
//! Measured global surface for scripts (pinned by
//! `tests/script_host.rs` suite (c)): `coroutine`, `table`, `string`,
//! `math` are tables; `os`, `io`, `debug`, `package`, `loadstring`,
//! `dofile`, `loadfile`, `print`, `getfenv`, `setfenv`, `utf8`, `bit32`,
//! `buffer`, `vector` are all `nil`; `require` is our VFS function;
//! base functions (`tostring`, `pairs`, `pcall`, …) and
//! `collectgarbage` (restricted to `"count"` by the sandbox) remain.
//! Chunks are named `=dabi:<chunk_name>` — never `@<host path>`, which
//! is what would activate mlua's filesystem require behaviour.
//!
//! # Threading model
//!
//! [`dabi_ecs::World`] is not `Send` (its erased columns are
//! `Box<dyn Any>`), and mlua's `send` feature requires every Lua
//! callback closure to be `Send`. Safe code cannot reconcile those two
//! facts with a world shared by closure capture. So the world (plus the
//! script-side transform-tracking list) lives on a dedicated worker
//! thread owned by the host: bindings send it small `Send` requests and
//! block on the reply. Rust callers reach the world through
//! [`ScriptHost::with_world`] / [`ScriptHost::with_world_mut`] instead
//! of borrowed `Ref`/`RefMut` accessors, which cannot be handed across
//! the thread boundary. Script execution itself is still
//! single-threaded per host: `run` takes `&mut self`, and all world
//! operations are serialized through the worker.
//!
//! # Bindings (`dabi` global table)
//!
//! - `dabi.log(msg) -> ()` — converts `msg` with Lua's `tostring`
//!   (falling back to a typed rendering if `tostring` itself errors)
//!   and appends the string to the host log buffer.
//! - `dabi.time() -> number` — the host-injected clock in seconds,
//!   set via [`ScriptHost::set_time`].
//! - `dabi.input_down(name) -> boolean`,
//!   `dabi.input_axis(name) -> number`,
//!   `dabi.input_just_pressed(name) -> boolean` — read the host-fed
//!   [`InputSnapshot`] (see "Input snapshot (v1)" below); unknown
//!   names read `false` / `0.0`.
//! - `dabi.spawn() -> integer` — spawns an empty entity; returns the
//!   packed `u64` handle as an integer bit pattern (< 2^63 while the
//!   generation stays below 2^31, which covers all realistic runs).
//! - `dabi.despawn(id) -> boolean` — `false` when stale/dead.
//! - `dabi.is_alive(id) -> boolean`.
//! - `dabi.set_translation(id, x, y, z) -> boolean` — inserts-or-replaces
//!   the entity's [`Transform3`](dabi_math::Transform3) translation, preserving any existing
//!   rotation/scale (identity rotation / unit scale for a fresh
//!   component); `false` when the entity is stale/dead.
//! - `dabi.get_translation(id) -> {x, y, z} | nil` — `nil` when stale
//!   or when the entity has no `Transform3`.
//! - `dabi.query_transforms() -> {{id, x, y, z}, …}` — a 1-based array
//!   over entities known to carry a `Transform3` through script
//!   bindings (`spawn` + `set_translation`). Order is tracking
//!   insertion order. Entities given a `Transform3` purely from Rust
//!   are not visible here in this slice: `dabi_ecs::World` exposes no
//!   entity-returning iteration to enumerate them by id.
//!
//! # Modules (`require`)
//!
//! `require(name)` resolves **only** against the host-registered module
//! table ([`ScriptHost::register_module`]); it never touches the host
//! filesystem. Names are normalized by stripping leading `./`
//! segments. Unknown names fail with a Lua error naming the requested
//! module. Successful loads are cached by (name, source text):
//! re-registering different source invalidates the cache entry, which
//! is this slice's hot-reload mechanism. Cyclic requires are an error.
//! Globals written by chunks persist across [`ScriptHost::run`] calls
//! on the same host (the sandbox environment is never reset); carrying
//! state across a reload is the caller's job, not the VM's.
//!
//! # Input snapshot (v1)
//!
//! Scripts cannot poll devices or a live `dabi_input::InputState` —
//! the sandbox is preserved by construction. Input reaches scripts
//! only as a plain-data [`InputSnapshot`] the Rust caller replaces
//! per frame via [`ScriptHost::set_input_snapshot`] (typically built
//! with [`InputSnapshot::from_input_state`] from the frame's
//! `InputState` after feeding its events, so `just_pressed` edges are
//! captured while they are current). The contract is frame-scoped on
//! the *caller's* side only: the host does not auto-expire or clear
//! the snapshot, so a stale snapshot keeps answering until replaced.
//! Actions/axes the caller did not put in the snapshot read
//! `false`/`0.0`, even if they are down in the live state — the
//! caller controls exactly which input surface scripts see. Note the
//! script ECS world is still separate from any Rust-side gameplay
//! world; the snapshot carries *values*, not world state.
//!
//! # Visual scripting (v1)
//!
//! [`VisualGraph`] is a small statement tree (event-headed linear
//! chains plus nested conditionals — deliberately not a free-form
//! dataflow graph yet) that compiles deterministically to a Luau
//! chunk for the editor script-attach contract:
//! [`generate_visual`] emits `on_start(entity)` /
//! `on_update(entity, dt)` globals mutating the bridge's
//! `entity.position` / `entity.scale` tables, with `dabi.log` for
//! log nodes and an accumulated `_dabi_elapsed` local for time
//! reads in `on_update`. Execution goes through this same host
//! (`run` + a wrapper chunk, exactly like the editor's PIE
//! bridge); codegen itself is pure Rust and also available on the
//! wasm profile, where running the chunk still reports
//! [`ScriptError::UnsupportedPlatform`]. See the `visual` module
//! docs for the node/expression algebra and limits.
//!
//! # Limitations (v1, deliberate)
//!
//! - No JIT, no `serde`/`async` bridges, no instruction counting.
//! - Memory cap counts Luau VM allocations only; host-side buffers
//!   (logs, module cache) are bounded by callers, not by the cap.
//! - Log buffer and tracked-entity list grow without bound until
//!   drained/pruned by despawns; a hostile script can grow them.
//! - Module reload is preload replacement only: no state migration,
//!   no dependency-graph invalidation, no retain-old-on-success-path
//!   beyond "a failed load does not poison the cache".
//! - A panic inside the world worker (an ECS internal invariant) kills
//!   the worker; subsequent bindings report failure values and
//!   `with_world` calls panic with a clear message.

#![forbid(unsafe_code)]

//! # Wasm profile (ADR-0013)
//!
//! The real mlua/Luau host (`host` module) needs a C++ sysroot this
//! toolchain does not have for `wasm32-unknown-unknown`, so on wasm
//! this crate exposes the same public API as a stub (`stub` module):
//! [`ScriptHost::new`] fails with
//! [`ScriptError::UnsupportedPlatform`], `run` likewise, and the
//! world accessors panic with a clear message if ever reached
//! (unreachable through `new`). Desktop/Android behavior is
//! unchanged. A pure-Rust Luau backend behind this facade is a
//! future ADR-0010 follow-up, never a silent substitution.

mod input;
mod visual;

#[cfg(not(target_family = "wasm"))]
mod host;
#[cfg(target_family = "wasm")]
mod stub;

pub use input::InputSnapshot;
pub use visual::{
    Axis, CondExpr, MAX_VISUAL_NESTING_DEPTH, QuatExpr, ScalarExpr, VNode, Vec3Expr, VisualGraph,
    VisualScriptError, generate_visual,
};

#[cfg(not(target_family = "wasm"))]
pub use host::{ScriptError, ScriptHost};
#[cfg(target_family = "wasm")]
pub use stub::{ScriptError, ScriptHost};
