//! Wasmtime-backed plugin host (`wasm` feature).
//!
//! Engine configuration: fuel consumption on, copy-on-write memory init off
//! (deterministic instantiation/data-segment fuel across platforms). No WASI
//! linker, no component model, no async, no epoch interruption.

use wasmtime::{
    Caller, Config, Engine, Extern, ExternType, Instance, Linker, Memory, Module, Store,
    StoreLimits, StoreLimitsBuilder, Trap, TypedFunc,
};

use crate::error::PluginError;
use crate::host::{EMIT_COMMAND_DENIED, HostState, PluginLog, TickOutput};
use crate::manifest::{PluginCapability, PluginManifest};

const HOST_MODULE: &str = "env";
const HOST_LOG: &str = "log";
const HOST_GET_TICK: &str = "get_tick";
const HOST_EMIT_COMMAND: &str = "emit_command";

/// Per-store data visible to host imports and the resource limiter.
struct StoreData {
    host: HostState,
    limits: StoreLimits,
}

/// Summary returned by `run_ticks`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginTickReport {
    /// Number of `on_tick` calls that completed.
    pub ticks_run: u32,
    /// Concatenated commands accepted across the run, in emission order.
    pub commands: Vec<String>,
    /// Concatenated logs across the run, in emission order.
    pub logs: Vec<PluginLog>,
    /// Total capability-denied host calls across the run.
    pub denied_calls: u32,
    /// Remaining fuel after the last completed tick (`None` only when
    /// `ticks_run == 0`).
    pub fuel_remaining: Option<u64>,
}

/// Wasmtime engine wrapper configured for deterministic fuel-bounded plugins.
pub struct PluginHost {
    engine: Engine,
}

impl PluginHost {
    /// Create the host engine with fuel metering enabled and copy-on-write
    /// memory initialization disabled.
    pub fn new() -> Result<Self, PluginError> {
        let mut config = Config::new();
        config.consume_fuel(true);
        config.memory_init_cow(false);
        let engine = Engine::new(&config)
            .map_err(|err| PluginError::Instantiate(format!("engine config failed: {err:#}")))?;
        Ok(Self { engine })
    }

    /// Validate `manifest`, compile `wasm_bytes`, enforce the v1 import/export
    /// contract and resource limits, and instantiate the plugin.
    ///
    /// The returned `LoadedPlugin` has not yet run `on_load`/`on_tick`; the
    /// first `tick()` runs the optional `on_load` once before `on_tick`.
    /// A module `start` section (if present) runs during instantiation under
    /// the manifest's fuel budget; its output is discarded.
    pub fn instantiate(
        &self,
        manifest: &PluginManifest,
        wasm_bytes: &[u8],
    ) -> Result<LoadedPlugin, PluginError> {
        manifest.validate()?;
        let module = Module::new(&self.engine, wasm_bytes)
            .map_err(|err| PluginError::Compile(format!("{err:#}")))?;
        validate_imports(&module)?;
        validate_module_surface(&module, manifest)?;

        let memory_limit = usize::try_from(manifest.memory_limit_bytes).unwrap_or(usize::MAX);
        let limits = StoreLimitsBuilder::new()
            .memory_size(memory_limit)
            .instances(1)
            .tables(4)
            .memories(1)
            .table_elements(1024)
            .build();
        let data = StoreData {
            host: HostState::new(&manifest.capabilities),
            limits,
        };
        let mut store = Store::new(&self.engine, data);
        store.limiter(|data| &mut data.limits);

        // A module `start` section runs during instantiation; give it the same
        // per-call budget so it cannot spin forever before the first tick.
        store
            .set_fuel(manifest.fuel_limit)
            .map_err(|err| PluginError::Instantiate(format!("fuel setup failed: {err:#}")))?;

        let mut linker: Linker<StoreData> = Linker::new(&self.engine);
        define_host_imports(&mut linker)?;
        let instance = match linker.instantiate(&mut store, &module) {
            Ok(instance) => instance,
            Err(err) => return Err(classify_instantiate_error(&err)),
        };
        // Outputs are tick-scoped; discard anything a `start` function emitted.
        store.data_mut().host.drain(None);

        let memory = instance
            .get_memory(&mut store, "memory")
            .ok_or_else(|| PluginError::Export("missing required export `memory`".to_owned()))?;
        let on_tick = resolve_on_tick(&mut store, &instance)?;
        let on_load = resolve_on_load(&mut store, &instance)?;

        Ok(LoadedPlugin {
            store,
            memory,
            on_tick,
            on_load,
            manifest: manifest.clone(),
            next_tick: 0,
            loaded: false,
            poisoned: false,
        })
    }
}

/// An instantiated plugin bound to its store and resolved exports.
pub struct LoadedPlugin {
    store: Store<StoreData>,
    memory: Memory,
    on_tick: TypedFunc<i64, ()>,
    on_load: Option<TypedFunc<(), ()>>,
    manifest: PluginManifest,
    next_tick: u64,
    loaded: bool,
    poisoned: bool,
}

impl LoadedPlugin {
    /// The validated manifest this instance was created from.
    #[must_use]
    pub fn manifest(&self) -> &PluginManifest {
        &self.manifest
    }

    /// Current linear-memory size in bytes (always `<= memory_limit_bytes`).
    #[must_use]
    pub fn memory_size_bytes(&self) -> usize {
        self.memory.data_size(&self.store)
    }

    /// Index that the next `tick()` will pass to `on_tick`.
    #[must_use]
    pub fn next_tick(&self) -> u64 {
        self.next_tick
    }

    /// Whether a previous call trapped/failed and the instance is unusable.
    #[must_use]
    pub fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    /// Run one tick: the optional `on_load` once (first call only, fresh fuel
    /// budget), then `on_tick(tick)` with a fresh `fuel_limit` budget.
    ///
    /// Returns the drained commands/logs/denied calls (the first tick's output
    /// also carries anything `on_load` emitted) and remaining fuel. Any error
    /// poisons the plugin; later calls return [`PluginError::Poisoned`].
    pub fn tick(&mut self) -> Result<TickOutput, PluginError> {
        if self.poisoned {
            return Err(PluginError::Poisoned);
        }
        if !self.loaded {
            if let Some(on_load) = self.on_load.as_ref() {
                if let Err(err) = self.store.set_fuel(self.manifest.fuel_limit) {
                    self.poisoned = true;
                    return Err(PluginError::Instantiate(format!(
                        "fuel setup failed: {err:#}"
                    )));
                }
                if let Err(err) = on_load.call(&mut self.store, ()) {
                    self.poisoned = true;
                    return Err(classify_call_error(&err));
                }
            }
            self.loaded = true;
        }
        let tick = self.next_tick;
        if let Err(err) = self.store.set_fuel(self.manifest.fuel_limit) {
            self.poisoned = true;
            return Err(PluginError::Instantiate(format!(
                "fuel setup failed: {err:#}"
            )));
        }
        self.store.data_mut().host.set_tick(tick);
        let tick_arg = i64::try_from(tick).unwrap_or(i64::MAX);
        if let Err(err) = self.on_tick.call(&mut self.store, tick_arg) {
            self.poisoned = true;
            return Err(classify_call_error(&err));
        }
        self.next_tick = self.next_tick.saturating_add(1);
        let fuel_remaining = self.store.get_fuel().ok();
        Ok(self.store.data_mut().host.drain(fuel_remaining))
    }

    /// Run `ticks` consecutive ticks and aggregate their outputs.
    ///
    /// Stops at the first error (the plugin is poisoned from then on); a run
    /// of zero ticks performs no guest call and reports no fuel reading.
    pub fn run_ticks(&mut self, ticks: u32) -> Result<PluginTickReport, PluginError> {
        let mut report = PluginTickReport {
            ticks_run: 0,
            commands: Vec::new(),
            logs: Vec::new(),
            denied_calls: 0,
            fuel_remaining: None,
        };
        for _ in 0..ticks {
            let output = self.tick()?;
            report.ticks_run += 1;
            report.commands.extend(output.commands);
            report.logs.extend(output.logs);
            report.denied_calls = report.denied_calls.saturating_add(output.denied_calls);
            report.fuel_remaining = output.fuel_remaining;
        }
        Ok(report)
    }
}

fn validate_imports(module: &Module) -> Result<(), PluginError> {
    for import in module.imports() {
        let allowed = import.module() == HOST_MODULE
            && matches!(import.name(), HOST_LOG | HOST_GET_TICK | HOST_EMIT_COMMAND)
            && matches!(import.ty(), ExternType::Func(_));
        if !allowed {
            return Err(PluginError::ImportDenied(format!(
                "{}::{}",
                import.module(),
                import.name()
            )));
        }
    }
    Ok(())
}

fn validate_module_surface(module: &Module, manifest: &PluginManifest) -> Result<(), PluginError> {
    let mut memory_ty = None;
    let mut has_on_tick = false;
    for export in module.exports() {
        match export.name() {
            "memory" => match export.ty() {
                ExternType::Memory(ty) => memory_ty = Some(ty),
                _ => {
                    return Err(PluginError::Export(
                        "export `memory` is not a linear memory".to_owned(),
                    ));
                }
            },
            "on_tick" => match export.ty() {
                ExternType::Func(_) => has_on_tick = true,
                _ => {
                    return Err(PluginError::Export(
                        "export `on_tick` is not a function".to_owned(),
                    ));
                }
            },
            _ => {}
        }
    }
    let memory_ty = memory_ty
        .ok_or_else(|| PluginError::Export("missing required export `memory`".to_owned()))?;
    let min_bytes = memory_ty.minimum().saturating_mul(memory_ty.page_size());
    if min_bytes > manifest.memory_limit_bytes {
        return Err(PluginError::MemoryLimit(format!(
            "initial memory {min_bytes} bytes exceeds manifest limit {} bytes",
            manifest.memory_limit_bytes
        )));
    }
    if !has_on_tick {
        return Err(PluginError::Export(
            "missing required export `on_tick`".to_owned(),
        ));
    }
    Ok(())
}

fn define_host_imports(linker: &mut Linker<StoreData>) -> Result<(), PluginError> {
    linker
        .func_wrap(
            HOST_MODULE,
            HOST_LOG,
            |mut caller: Caller<'_, StoreData>,
             level: i32,
             ptr: i32,
             len: i32|
             -> Result<(), wasmtime::Error> {
                if !caller.data().host.has_capability(PluginCapability::Log) {
                    caller.data_mut().host.note_denied();
                    return Ok(());
                }
                if !(0..=4).contains(&level) {
                    return Err(wasmtime::Error::msg(format!(
                        "env.log: invalid level {level} (expected 0..=4)"
                    )));
                }
                let bytes = read_guest_bytes(&mut caller, ptr, len, "env.log")?;
                let text = String::from_utf8_lossy(&bytes);
                caller.data_mut().host.push_log(level, &text);
                Ok(())
            },
        )
        .map_err(|err| PluginError::Instantiate(format!("define env.log failed: {err:#}")))?;
    linker
        .func_wrap(
            HOST_MODULE,
            HOST_GET_TICK,
            |caller: Caller<'_, StoreData>| -> i64 {
                let tick = caller.data().host.tick();
                i64::try_from(tick).unwrap_or(i64::MAX)
            },
        )
        .map_err(|err| PluginError::Instantiate(format!("define env.get_tick failed: {err:#}")))?;
    linker
        .func_wrap(
            HOST_MODULE,
            HOST_EMIT_COMMAND,
            |mut caller: Caller<'_, StoreData>,
             ptr: i32,
             len: i32|
             -> Result<i32, wasmtime::Error> {
                if !caller
                    .data()
                    .host
                    .has_capability(PluginCapability::Commands)
                {
                    caller.data_mut().host.note_denied();
                    return Ok(EMIT_COMMAND_DENIED);
                }
                let bytes = read_guest_bytes(&mut caller, ptr, len, "env.emit_command")?;
                Ok(caller.data_mut().host.emit_command_bytes(&bytes))
            },
        )
        .map_err(|err| {
            PluginError::Instantiate(format!("define env.emit_command failed: {err:#}"))
        })?;
    Ok(())
}

fn read_guest_bytes(
    caller: &mut Caller<'_, StoreData>,
    ptr: i32,
    len: i32,
    what: &str,
) -> Result<Vec<u8>, wasmtime::Error> {
    let start = usize::try_from(ptr)
        .map_err(|_| wasmtime::Error::msg(format!("{what}: negative pointer {ptr}")))?;
    let len = usize::try_from(len)
        .map_err(|_| wasmtime::Error::msg(format!("{what}: negative length {len}")))?;
    let Some(Extern::Memory(memory)) = caller.get_export("memory") else {
        return Err(wasmtime::Error::msg(format!(
            "{what}: guest has no exported memory"
        )));
    };
    let end = start
        .checked_add(len)
        .ok_or_else(|| wasmtime::Error::msg(format!("{what}: pointer+length overflow")))?;
    let data = memory.data(&*caller);
    if end > data.len() {
        return Err(wasmtime::Error::msg(format!(
            "{what}: out-of-bounds guest memory [{start}..{end}) of {} bytes",
            data.len()
        )));
    }
    Ok(data[start..end].to_vec())
}

fn resolve_on_tick(
    store: &mut Store<StoreData>,
    instance: &Instance,
) -> Result<TypedFunc<i64, ()>, PluginError> {
    let Some(Extern::Func(func)) = instance.get_export(&mut *store, "on_tick") else {
        return Err(PluginError::Export(
            "missing required function export `on_tick`".to_owned(),
        ));
    };
    func.typed::<i64, ()>(&*store).map_err(|err| {
        PluginError::Export(format!(
            "`on_tick` must have signature (i64) -> (): {err:#}"
        ))
    })
}

fn resolve_on_load(
    store: &mut Store<StoreData>,
    instance: &Instance,
) -> Result<Option<TypedFunc<(), ()>>, PluginError> {
    match instance.get_export(&mut *store, "on_load") {
        None => Ok(None),
        Some(Extern::Func(func)) => func.typed::<(), ()>(&*store).map(Some).map_err(|err| {
            PluginError::Export(format!("`on_load` must have signature () -> (): {err:#}"))
        }),
        Some(_) => Err(PluginError::Export(
            "export `on_load` is not a function".to_owned(),
        )),
    }
}

fn is_out_of_fuel(err: &wasmtime::Error) -> bool {
    matches!(err.downcast_ref::<Trap>(), Some(&Trap::OutOfFuel))
}

fn classify_instantiate_error(err: &wasmtime::Error) -> PluginError {
    if is_out_of_fuel(err) {
        return PluginError::FuelExhausted;
    }
    let message = format!("{err:#}");
    if message.contains("resource limit exceeded")
        || (message.contains("memory") && message.contains("limit"))
    {
        PluginError::MemoryLimit(message)
    } else {
        PluginError::Instantiate(message)
    }
}

fn classify_call_error(err: &wasmtime::Error) -> PluginError {
    if is_out_of_fuel(err) {
        PluginError::FuelExhausted
    } else {
        PluginError::Trap(format!("{err:#}"))
    }
}
