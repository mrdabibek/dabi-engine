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
//! - `dabi.spawn() -> integer` — spawns an empty entity; returns the
//!   packed `u64` handle as an integer bit pattern (< 2^63 while the
//!   generation stays below 2^31, which covers all realistic runs).
//! - `dabi.despawn(id) -> boolean` — `false` when stale/dead.
//! - `dabi.is_alive(id) -> boolean`.
//! - `dabi.set_translation(id, x, y, z) -> boolean` — inserts-or-replaces
//!   the entity's [`Transform3`] translation, preserving any existing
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

use dabi_ecs::{Entity, World};
use dabi_math::{Quat, Transform3, Vec3};
use mlua::{Error as LuaError, Lua, LuaOptions, StdLib, Table, Value, VmState};
use std::any::Any;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, MutexGuard, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Per-run wall-clock budget enforced by the interrupt deadline.
const TIME_LIMIT_MS: u64 = 100;
/// Total live Luau-VM bytes budget per host (ADR-0010 proposal).
const MEMORY_LIMIT_BYTES: usize = 64 * 1024 * 1024;
/// Packed handle handed back when the world worker is unavailable:
/// generation 0, index `u32::MAX` (never alive).
const INVALID_ID: i64 = 4_294_967_295;

/// Errors reported by [`ScriptHost`]. Lua-side failures keep mlua's
/// rendered message (chunk name, line, reason) in the `Lua` variant.
#[derive(Debug, thiserror::Error)]
pub enum ScriptError {
    /// A chunk failed to load or run (including memory and interrupt
    /// failures, whose mlua texts are preserved verbatim).
    #[error("{0}")]
    Lua(String),
    /// Host construction failed (VM setup, sandbox, caps, worker).
    #[error("script host setup failed: {0}")]
    HostError(String),
}

fn host_error(e: &mlua::Error) -> ScriptError {
    ScriptError::HostError(e.to_string())
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Host-side state shared with Lua callbacks. Every field is `Send`
/// because mlua's `send` feature requires callback closures to be
/// `Send`; the ECS world deliberately does not live here (see the
/// crate docs on threading).
#[derive(Default)]
struct SharedState {
    clock_secs: f32,
    logs: Vec<String>,
    modules: HashMap<String, String>,
    cache: HashMap<String, (String, Value)>,
    loading: HashSet<String>,
}

/// A type-erased world read handed to the worker thread.
type WorldRead = Box<dyn FnOnce(&World) -> Box<dyn Any + Send> + Send>;
/// A type-erased world write handed to the worker thread.
type WorldWrite = Box<dyn FnOnce(&mut World) -> Box<dyn Any + Send> + Send>;
/// Reply channel for type-erased world calls.
type WorldReply = mpsc::Sender<Box<dyn Any + Send>>;

/// Requests sent to the world worker thread. Payloads are plain data
/// (`Send`); the world itself never crosses the thread boundary.
enum WorldRequest {
    Spawn(mpsc::Sender<u64>),
    Despawn(u64, mpsc::Sender<bool>),
    IsAlive(u64, mpsc::Sender<bool>),
    SetTranslation(u64, f32, f32, f32, mpsc::Sender<bool>),
    GetTranslation(u64, mpsc::Sender<Option<(f32, f32, f32)>>),
    QueryTransforms(mpsc::Sender<Vec<(u64, f32, f32, f32)>>),
    WithWorld(WorldRead, WorldReply),
    WithWorldMut(WorldWrite, WorldReply),
}

fn push_tracked(tracked: &mut Vec<Entity>, entity: Entity) {
    if !tracked.contains(&entity) {
        tracked.push(entity);
    }
}

/// Owns the ECS world for one host's lifetime. Exits when every sender
/// (the host's and the Lua bindings') is dropped.
fn world_worker_loop(rx: &mpsc::Receiver<WorldRequest>) {
    let mut world = World::new();
    let mut tracked: Vec<Entity> = Vec::new();
    while let Ok(request) = rx.recv() {
        match request {
            WorldRequest::Spawn(reply) => {
                let entity = world.spawn();
                push_tracked(&mut tracked, entity);
                let _ = reply.send(entity.to_packed());
            }
            WorldRequest::Despawn(packed, reply) => {
                let entity = Entity::from_packed(packed);
                let ok = world.despawn(entity).is_ok();
                if ok {
                    tracked.retain(|&e| e != entity);
                }
                let _ = reply.send(ok);
            }
            WorldRequest::IsAlive(packed, reply) => {
                let _ = reply.send(world.is_alive(Entity::from_packed(packed)));
            }
            WorldRequest::SetTranslation(packed, x, y, z, reply) => {
                let entity = Entity::from_packed(packed);
                let ok = if world.is_alive(entity) {
                    let existing = world.get::<Transform3>(entity).copied();
                    let transform = Transform3 {
                        translation: Vec3::new(x, y, z),
                        rotation: existing.map_or(Quat::IDENTITY, |t| t.rotation),
                        scale: existing.map_or(Vec3::ONE, |t| t.scale),
                    };
                    world.insert(entity, transform).is_ok()
                } else {
                    false
                };
                if ok {
                    push_tracked(&mut tracked, entity);
                }
                let _ = reply.send(ok);
            }
            WorldRequest::GetTranslation(packed, reply) => {
                let entity = Entity::from_packed(packed);
                let found = world
                    .get::<Transform3>(entity)
                    .map(|t| (t.translation.x, t.translation.y, t.translation.z));
                let _ = reply.send(found);
            }
            WorldRequest::QueryTransforms(reply) => {
                let entries: Vec<(u64, f32, f32, f32)> = tracked
                    .iter()
                    .filter_map(|&e| {
                        world.get::<Transform3>(e).map(|t| {
                            (
                                e.to_packed(),
                                t.translation.x,
                                t.translation.y,
                                t.translation.z,
                            )
                        })
                    })
                    .collect();
                let _ = reply.send(entries);
            }
            WorldRequest::WithWorld(f, reply) => {
                let _ = reply.send(f(&world));
            }
            WorldRequest::WithWorldMut(f, reply) => {
                let _ = reply.send(f(&mut world));
            }
        }
    }
}

/// Send one request to the world worker and wait for its reply.
/// `None` means the worker is gone (it panicked) — bindings then
/// report their failure value instead of hanging.
fn world_request<T>(
    tx: &mpsc::Sender<WorldRequest>,
    make: impl FnOnce(mpsc::Sender<T>) -> WorldRequest,
) -> Option<T> {
    let (reply_tx, reply_rx) = mpsc::channel();
    tx.send(make(reply_tx)).ok()?;
    reply_rx.recv().ok()
}

fn unbox_reply<R: Send + 'static>(reply: Box<dyn Any + Send>) -> R {
    *reply
        .downcast::<R>()
        .unwrap_or_else(|_| panic!("script world reply type mismatch (internal invariant)"))
}

fn packed_to_script(packed: u64) -> i64 {
    // Real ids fit: generation >= 1 occupies the high 32 bits, so the
    // packed value stays below 2^63 until generation reaches 2^31.
    i64::try_from(packed).unwrap_or(i64::MAX)
}

fn script_to_packed(id: i64) -> u64 {
    u64::try_from(id).unwrap_or(u64::MAX)
}

#[allow(clippy::cast_possible_truncation)] // script coordinates are f64; components are f32
fn coord(value: f64) -> f32 {
    value as f32
}

fn value_to_string(lua: &Lua, value: &Value) -> String {
    if let Ok(tostring) = lua.globals().get::<mlua::Function>("tostring")
        && let Ok(text) = tostring.call::<String>(value.clone())
    {
        return text;
    }
    match value {
        Value::Nil => "nil".to_string(),
        Value::Boolean(b) => b.to_string(),
        Value::Integer(i) => i.to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => s.to_string_lossy(),
        other => format!("<{}>", other.type_name()),
    }
}

fn install_dabi_bindings(
    lua: &Lua,
    shared: &Arc<Mutex<SharedState>>,
    world_tx: &mpsc::Sender<WorldRequest>,
) -> mlua::Result<()> {
    let dabi = lua.create_table_with_capacity(0, 8)?;

    let log_shared = Arc::clone(shared);
    dabi.set(
        "log",
        lua.create_function(move |lua: &Lua, msg: Value| -> mlua::Result<()> {
            let text = value_to_string(lua, &msg);
            lock(&log_shared).logs.push(text);
            Ok(())
        })?,
    )?;

    let time_shared = Arc::clone(shared);
    dabi.set(
        "time",
        lua.create_function(move |_: &Lua, ()| -> mlua::Result<f64> {
            Ok(f64::from(lock(&time_shared).clock_secs))
        })?,
    )?;

    install_world_bindings(lua, &dabi, world_tx)?;
    lua.globals().raw_set("dabi", dabi)
}

fn install_world_bindings(
    lua: &Lua,
    dabi: &Table,
    world_tx: &mpsc::Sender<WorldRequest>,
) -> mlua::Result<()> {
    let spawn_tx = world_tx.clone();
    dabi.set(
        "spawn",
        lua.create_function(move |_: &Lua, ()| -> mlua::Result<i64> {
            let packed = world_request(&spawn_tx, WorldRequest::Spawn).unwrap_or(0);
            // A dead worker must not hand out a plausible live id.
            if packed == 0 {
                Ok(INVALID_ID)
            } else {
                Ok(packed_to_script(packed))
            }
        })?,
    )?;

    let despawn_tx = world_tx.clone();
    dabi.set(
        "despawn",
        lua.create_function(move |_: &Lua, id: i64| -> mlua::Result<bool> {
            let packed = script_to_packed(id);
            Ok(world_request(&despawn_tx, move |reply| {
                WorldRequest::Despawn(packed, reply)
            })
            .unwrap_or(false))
        })?,
    )?;

    let alive_tx = world_tx.clone();
    dabi.set(
        "is_alive",
        lua.create_function(move |_: &Lua, id: i64| -> mlua::Result<bool> {
            let packed = script_to_packed(id);
            Ok(
                world_request(&alive_tx, move |reply| WorldRequest::IsAlive(packed, reply))
                    .unwrap_or(false),
            )
        })?,
    )?;

    let set_tx = world_tx.clone();
    dabi.set(
        "set_translation",
        lua.create_function(
            move |_: &Lua, (id, x, y, z): (i64, f64, f64, f64)| -> mlua::Result<bool> {
                let packed = script_to_packed(id);
                let (x, y, z) = (coord(x), coord(y), coord(z));
                Ok(world_request(&set_tx, move |reply| {
                    WorldRequest::SetTranslation(packed, x, y, z, reply)
                })
                .unwrap_or(false))
            },
        )?,
    )?;

    let get_tx = world_tx.clone();
    dabi.set(
        "get_translation",
        lua.create_function(move |lua: &Lua, id: i64| -> mlua::Result<Option<Table>> {
            let packed = script_to_packed(id);
            let found = world_request(&get_tx, move |reply| {
                WorldRequest::GetTranslation(packed, reply)
            })
            .flatten();
            match found {
                Some((x, y, z)) => {
                    let table = lua.create_table_with_capacity(0, 3)?;
                    table.set("x", f64::from(x))?;
                    table.set("y", f64::from(y))?;
                    table.set("z", f64::from(z))?;
                    Ok(Some(table))
                }
                None => Ok(None),
            }
        })?,
    )?;

    let query_tx = world_tx.clone();
    dabi.set(
        "query_transforms",
        lua.create_function(move |lua: &Lua, ()| -> mlua::Result<Table> {
            let entries =
                world_request(&query_tx, WorldRequest::QueryTransforms).unwrap_or_default();
            let array = lua.create_table_with_capacity(entries.len(), 0)?;
            for (index, (packed, x, y, z)) in entries.into_iter().enumerate() {
                let entry = lua.create_table_with_capacity(0, 4)?;
                entry.set("id", packed_to_script(packed))?;
                entry.set("x", f64::from(x))?;
                entry.set("y", f64::from(y))?;
                entry.set("z", f64::from(z))?;
                array.set(i64::try_from(index + 1).unwrap_or(i64::MAX), entry)?;
            }
            Ok(array)
        })?,
    )?;

    Ok(())
}

/// Normalize a module name for registry lookup: strip leading `./`
/// segments so `require("./foo")` and `require("foo")` agree. Nothing
/// else is interpreted — no filesystem paths, no `..` resolution, no
/// extensions — so traversal-shaped names simply miss the registry.
fn normalize_module_name(name: &str) -> String {
    let mut rest = name;
    while let Some(stripped) = rest.strip_prefix("./") {
        rest = stripped;
    }
    rest.to_string()
}

fn install_require(lua: &Lua, shared: &Arc<Mutex<SharedState>>) -> mlua::Result<()> {
    let require_shared = Arc::clone(shared);
    let require_fn =
        lua.create_function(move |lua: &Lua, requested: String| -> mlua::Result<Value> {
            let name = normalize_module_name(&requested);
            let source = {
                let mut state = lock(&require_shared);
                if state.loading.contains(&name) {
                    return Err(LuaError::runtime(format!(
                        "dabi require: circular require of module '{requested}'"
                    )));
                }
                if let Some(source) = state.modules.get(&name).cloned() {
                    if let Some((cached_source, value)) = state.cache.get(&name)
                        && *cached_source == source
                    {
                        return Ok(value.clone());
                    }
                    state.loading.insert(name.clone());
                    source
                } else {
                    return Err(LuaError::runtime(format!(
                        "dabi require: module not found: {requested}"
                    )));
                }
            };
            // Compile and run without holding the lock: the module may
            // call dabi bindings (and require) reentrantly.
            let result = lua
                .load(&source)
                .set_name(format!("=dabi-module:{name}"))
                .call::<Value>(());
            {
                let mut state = lock(&require_shared);
                state.loading.remove(&name);
                if let Ok(value) = &result {
                    state.cache.insert(name.clone(), (source, value.clone()));
                }
            }
            result
        })?;
    lua.globals().raw_set("require", require_fn)
}

/// A sandboxed Luau host: one Lua state (sandboxed, capped, deadline
/// interrupts) plus the world worker thread its bindings talk to.
///
/// `run` takes `&mut self`, so one host executes one chunk at a time.
/// Dropping the host closes the worker channel (once the Lua state's
/// binding clones are gone) and the worker thread exits.
pub struct ScriptHost {
    lua: Lua,
    shared: Arc<Mutex<SharedState>>,
    deadline: Arc<Mutex<Option<Instant>>>,
    world_tx: mpsc::Sender<WorldRequest>,
    // Kept alive (not joined) for the host's lifetime; dropping the
    // host drops this handle after the channel closes, detaching the
    // worker as it exits. Shutdown is asynchronous by design.
    _worker: JoinHandle<()>,
}

impl ScriptHost {
    /// Create a host: restricted stdlib, bindings + VFS `require`
    /// installed, dangerous globals nilled, 64 MiB memory cap,
    /// sandbox on, 100 ms-per-run interrupt deadline armed.
    ///
    /// # Errors
    /// Returns [`ScriptError::HostError`] if VM construction, binding
    /// installation, sandboxing, cap setup, or worker spawn fails.
    pub fn new() -> Result<Self, ScriptError> {
        let libs = StdLib::COROUTINE | StdLib::TABLE | StdLib::STRING | StdLib::MATH;
        let lua = Lua::new_with(libs, LuaOptions::default()).map_err(|e| host_error(&e))?;

        let (world_tx, world_rx) = mpsc::channel();
        let worker = std::thread::Builder::new()
            .name("dabi-script-world".to_string())
            .spawn(move || world_worker_loop(&world_rx))
            .map_err(|e| ScriptError::HostError(format!("world worker spawn: {e}")))?;

        let shared = Arc::new(Mutex::new(SharedState::default()));
        install_dabi_bindings(&lua, &shared, &world_tx).map_err(|e| host_error(&e))?;
        install_require(&lua, &shared).map_err(|e| host_error(&e))?;

        let globals = lua.globals();
        for name in [
            "loadstring",
            "dofile",
            "loadfile",
            "print",
            "getfenv",
            "setfenv",
        ] {
            globals
                .raw_set(name, mlua::Nil)
                .map_err(|e| host_error(&e))?;
        }

        lua.set_memory_limit(MEMORY_LIMIT_BYTES)
            .map_err(|e| host_error(&e))?;
        lua.sandbox(true).map_err(|e| host_error(&e))?;

        let deadline = Arc::new(Mutex::new(None));
        let deadline_cb = Arc::clone(&deadline);
        lua.set_interrupt(move |_: &Lua| {
            let exceeded = lock(&deadline_cb).is_some_and(|limit| Instant::now() >= limit);
            if exceeded {
                Err(LuaError::runtime("interrupt: time limit exceeded"))
            } else {
                Ok(VmState::Continue)
            }
        });

        Ok(Self {
            lua,
            shared,
            deadline,
            world_tx,
            _worker: worker,
        })
    }

    /// Run one chunk named `=dabi:<chunk_name>` under the memory cap
    /// and the 100 ms interrupt deadline. Globals persist between
    /// calls. A failed chunk never poisons the host: the next run
    /// starts clean (the VM unwinds the error).
    ///
    /// # Errors
    /// Returns [`ScriptError::Lua`] with mlua's rendered message
    /// (syntax errors, runtime errors, `not enough memory`, and
    /// `interrupt: time limit exceeded` included).
    pub fn run(&mut self, chunk_name: &str, source: &str) -> Result<(), ScriptError> {
        *lock(&self.deadline) = Some(Instant::now() + Duration::from_millis(TIME_LIMIT_MS));
        let result = self
            .lua
            .load(source)
            .set_name(format!("=dabi:{chunk_name}"))
            .exec();
        *lock(&self.deadline) = None;
        result.map_err(|e| ScriptError::Lua(e.to_string()))
    }

    /// Register (or replace) a VFS module source under `name`. Any
    /// cached load of that module is invalidated, so the next
    /// `require(name)` re-executes the new source (hot reload).
    pub fn register_module(&mut self, name: &str, source: &str) {
        let key = normalize_module_name(name);
        let mut state = lock(&self.shared);
        state.modules.insert(key.clone(), source.to_string());
        state.cache.remove(&key);
    }

    /// Set the clock reported by `dabi.time()`, in seconds.
    pub fn set_time(&mut self, t: f32) {
        lock(&self.shared).clock_secs = t;
    }

    /// Drain the `dabi.log` lines captured so far, oldest first.
    pub fn take_logs(&mut self) -> Vec<String> {
        std::mem::take(&mut lock(&self.shared).logs)
    }

    /// Run `f` against the ECS world on the worker thread and return
    /// its result. This replaces borrowed world accessors: the world
    /// is thread-owned (see crate docs), so no `Ref` can be handed
    /// out. `f` must be `'static + Send` and its result `Send`.
    ///
    /// # Panics
    /// Panics if the world worker has died (a panic inside it) or the
    /// reply cannot be recovered — both are internal invariants.
    pub fn with_world<R, F>(&self, f: F) -> R
    where
        F: FnOnce(&World) -> R + Send + 'static,
        R: Send + 'static,
    {
        let (reply_tx, reply_rx) = mpsc::channel::<Box<dyn Any + Send>>();
        let boxed: WorldRead =
            Box::new(move |world: &World| -> Box<dyn Any + Send> { Box::new(f(world)) });
        self.world_tx
            .send(WorldRequest::WithWorld(boxed, reply_tx))
            .expect("script world worker died");
        let reply = reply_rx
            .recv()
            .expect("script world worker died before replying");
        unbox_reply(reply)
    }

    /// Mutable counterpart of [`ScriptHost::with_world`]: run `f`
    /// against the world on the worker thread.
    ///
    /// # Panics
    /// Panics if the world worker has died or the reply cannot be
    /// recovered — both are internal invariants.
    pub fn with_world_mut<R, F>(&self, f: F) -> R
    where
        F: FnOnce(&mut World) -> R + Send + 'static,
        R: Send + 'static,
    {
        let (reply_tx, reply_rx) = mpsc::channel::<Box<dyn Any + Send>>();
        let boxed: WorldWrite =
            Box::new(move |world: &mut World| -> Box<dyn Any + Send> { Box::new(f(world)) });
        self.world_tx
            .send(WorldRequest::WithWorldMut(boxed, reply_tx))
            .expect("script world worker died");
        let reply = reply_rx
            .recv()
            .expect("script world worker died before replying");
        unbox_reply(reply)
    }
}
