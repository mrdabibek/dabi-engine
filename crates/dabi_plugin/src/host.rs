//! Pure host bookkeeping shared by the Wasm backend and the default tests:
//! capability checks, log/command queues with per-tick caps and denial counts.

use crate::manifest::PluginCapability;

/// Maximum accepted commands per tick (`env.emit_command` returns
/// [`EMIT_COMMAND_QUEUE_FULL`] beyond this).
pub const MAX_COMMANDS_PER_TICK: usize = 64;
/// Maximum retained log entries per tick (further `env.log` calls are dropped).
pub const MAX_LOGS_PER_TICK: usize = 256;
/// Maximum bytes retained per log entry (longer text is truncated on a UTF-8
/// character boundary).
pub const MAX_LOG_BYTES: usize = 4096;

/// `env.emit_command` success.
pub const EMIT_COMMAND_OK: i32 = 0;
/// `env.emit_command` result when the `commands` capability is not declared;
/// the host increments its denied-call counter and no command is queued.
pub const EMIT_COMMAND_DENIED: i32 = -1;
/// `env.emit_command` result for non-UTF-8 command bytes.
pub const EMIT_COMMAND_INVALID_UTF8: i32 = -2;
/// `env.emit_command` result when [`MAX_COMMANDS_PER_TICK`] is reached.
pub const EMIT_COMMAND_QUEUE_FULL: i32 = -3;

/// One guest log line (`level` 0 = error, 1 = warn, 2 = info, 3 = debug,
/// 4 = trace; the Wasm `env.log` import traps on levels outside `0..=4`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginLog {
    /// Severity level `0..=4`.
    pub level: i32,
    /// UTF-8 (lossy-decoded) log text, capped at [`MAX_LOG_BYTES`] bytes.
    pub text: String,
}

/// Output drained after one plugin tick (or the first tick, which also carries
/// any `on_load` output).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TickOutput {
    /// Tick index passed to `on_tick` (starts at 0).
    pub tick: u64,
    /// Commands accepted during the call(s), in emission order.
    pub commands: Vec<String>,
    /// Logs recorded during the call(s), in emission order.
    pub logs: Vec<PluginLog>,
    /// Host calls denied because their capability was not declared.
    pub denied_calls: u32,
    /// Remaining fuel after the call on fuel-metered backends; `None` for
    /// pure bookkeeping drains.
    pub fuel_remaining: Option<u64>,
}

/// Pure host bookkeeping state: tick counter, declared capabilities and the
/// per-tick command/log queues with their caps.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HostState {
    tick: u64,
    capabilities: Vec<PluginCapability>,
    commands: Vec<String>,
    logs: Vec<PluginLog>,
    denied_calls: u32,
}

impl HostState {
    /// Create bookkeeping state that grants exactly the listed capabilities.
    #[must_use]
    pub fn new(capabilities: &[PluginCapability]) -> Self {
        Self {
            tick: 0,
            capabilities: capabilities.to_vec(),
            commands: Vec::new(),
            logs: Vec::new(),
            denied_calls: 0,
        }
    }

    /// Whether `capability` was declared.
    #[must_use]
    pub fn has_capability(&self, capability: PluginCapability) -> bool {
        self.capabilities.contains(&capability)
    }

    /// Set the current tick (called before `on_tick`).
    pub fn set_tick(&mut self, tick: u64) {
        self.tick = tick;
    }

    /// Current tick as last set by the host.
    #[must_use]
    pub fn tick(&self) -> u64 {
        self.tick
    }

    /// Queued commands for the current tick.
    #[must_use]
    pub fn commands(&self) -> &[String] {
        &self.commands
    }

    /// Logs recorded for the current tick.
    #[must_use]
    pub fn logs(&self) -> &[PluginLog] {
        &self.logs
    }

    /// Number of capability-denied host calls in the current tick.
    #[must_use]
    pub fn denied_calls(&self) -> u32 {
        self.denied_calls
    }

    /// Increment the denied-call counter (saturating).
    pub fn note_denied(&mut self) {
        self.denied_calls = self.denied_calls.saturating_add(1);
    }

    /// Apply the `env.emit_command` contract to raw guest bytes:
    ///
    /// - `-1` ([`EMIT_COMMAND_DENIED`]) when `commands` is not declared (and
    ///   the denied-call counter is incremented);
    /// - `-2` ([`EMIT_COMMAND_INVALID_UTF8`]) when the bytes are not UTF-8;
    /// - `-3` ([`EMIT_COMMAND_QUEUE_FULL`]) when [`MAX_COMMANDS_PER_TICK`] is
    ///   already queued;
    /// - `0` ([`EMIT_COMMAND_OK`]) when the command is queued.
    pub fn emit_command_bytes(&mut self, bytes: &[u8]) -> i32 {
        if !self.has_capability(PluginCapability::Commands) {
            self.note_denied();
            return EMIT_COMMAND_DENIED;
        }
        let Ok(text) = std::str::from_utf8(bytes) else {
            return EMIT_COMMAND_INVALID_UTF8;
        };
        if self.commands.len() >= MAX_COMMANDS_PER_TICK {
            return EMIT_COMMAND_QUEUE_FULL;
        }
        self.commands.push(text.to_owned());
        EMIT_COMMAND_OK
    }

    /// Record a log line, truncating to [`MAX_LOG_BYTES`] on a character
    /// boundary and dropping the entry once [`MAX_LOGS_PER_TICK`] is reached.
    pub fn push_log(&mut self, level: i32, text: &str) {
        if self.logs.len() >= MAX_LOGS_PER_TICK {
            return;
        }
        let mut text = text.to_owned();
        if text.len() > MAX_LOG_BYTES {
            let mut end = MAX_LOG_BYTES;
            while !text.is_char_boundary(end) {
                end -= 1;
            }
            text.truncate(end);
        }
        self.logs.push(PluginLog { level, text });
    }

    /// Drain the current tick's queues and denial counter, returning them with
    /// the current tick index; queues reset for the next call.
    pub fn drain(&mut self, fuel_remaining: Option<u64>) -> TickOutput {
        TickOutput {
            tick: self.tick,
            commands: std::mem::take(&mut self.commands),
            logs: std::mem::take(&mut self.logs),
            denied_calls: std::mem::take(&mut self.denied_calls),
            fuel_remaining,
        }
    }
}
