//! End-to-end Wasmtime host tests using hand-assembled core-Wasm modules
//! (no wat/WASI features enabled). Run with `--features wasm`.

#![cfg(feature = "wasm")]

use std::time::{Duration, Instant};

use dabi_plugin::{PluginError, PluginHost, PluginLog, PluginManifest, PluginTickReport};

const PAGE: u64 = 65_536;
const I32: u8 = 0x7f;
const I64: u8 = 0x7e;

fn manifest(capabilities: &[&str], fuel_limit: u64, memory_limit_bytes: u64) -> PluginManifest {
    let caps = capabilities
        .iter()
        .map(|cap| format!("\"{cap}\""))
        .collect::<Vec<_>>()
        .join(",");
    let json = format!(
        r#"{{"name":"wasm-test","version":"0.1.0","capabilities":[{caps}],"fuel_limit":{fuel_limit},"memory_limit_bytes":{memory_limit_bytes}}}"#
    );
    PluginManifest::parse(&json).expect("test manifest must parse")
}

fn uleb(mut value: u64) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let mut byte = u8::try_from(value & 0x7f).expect("7 bits fit in u8");
        value >>= 7;
        if value != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if value == 0 {
            break;
        }
    }
    out
}

fn sleb(mut value: i64) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let byte = u8::try_from(value & 0x7f).expect("7 bits fit in u8");
        value >>= 7;
        let done = (value == 0 && (byte & 0x40) == 0) || (value == -1 && (byte & 0x40) != 0);
        if done {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
    out
}

fn section(id: u8, content: &[u8]) -> Vec<u8> {
    let mut out = vec![id];
    out.extend(uleb(u64::try_from(content.len()).expect("usize to u64")));
    out.extend_from_slice(content);
    out
}

fn i32_const(value: i32) -> Vec<u8> {
    let mut out = vec![0x41];
    out.extend(sleb(i64::from(value)));
    out
}

fn local_get(index: u32) -> Vec<u8> {
    let mut out = vec![0x20];
    out.extend(uleb(u64::from(index)));
    out
}

fn call(index: u32) -> Vec<u8> {
    let mut out = vec![0x10];
    out.extend(uleb(u64::from(index)));
    out
}

#[derive(Default)]
struct WasmBuilder {
    types: Vec<(Vec<u8>, Vec<u8>)>,
    imports: Vec<(String, String, u32)>,
    funcs: Vec<(u32, Vec<u8>)>,
    memory_min_pages: u32,
    export_memory: bool,
    exports: Vec<(String, u8, u32)>,
    data: Vec<(u32, Vec<u8>)>,
}

impl WasmBuilder {
    fn new(memory_min_pages: u32) -> Self {
        Self {
            memory_min_pages,
            export_memory: true,
            ..Self::default()
        }
    }

    fn add_type(&mut self, params: &[u8], results: &[u8]) -> u32 {
        if let Some(index) = self
            .types
            .iter()
            .position(|(p, r)| p.as_slice() == params && r.as_slice() == results)
        {
            return u32::try_from(index).expect("type index");
        }
        let index = u32::try_from(self.types.len()).expect("type index");
        self.types.push((params.to_vec(), results.to_vec()));
        index
    }

    fn import_func(&mut self, module: &str, name: &str, ty: u32) -> u32 {
        let index = u32::try_from(self.imports.len()).expect("func index");
        self.imports.push((module.to_owned(), name.to_owned(), ty));
        index
    }

    fn defined_func(&mut self, ty: u32, body: Vec<u8>) -> u32 {
        let index = u32::try_from(self.imports.len() + self.funcs.len()).expect("func index");
        self.funcs.push((ty, body));
        index
    }

    fn export_func(&mut self, name: &str, index: u32) {
        self.exports.push((name.to_owned(), 0, index));
    }

    fn add_data(&mut self, offset: u32, bytes: &[u8]) {
        self.data.push((offset, bytes.to_vec()));
    }

    fn build(&self) -> Vec<u8> {
        let mut out = b"\0asm\x01\0\0\0".to_vec();

        let mut types = uleb(u64::try_from(self.types.len()).expect("usize to u64"));
        for (params, results) in &self.types {
            types.push(0x60);
            types.extend(uleb(u64::try_from(params.len()).expect("usize to u64")));
            types.extend_from_slice(params);
            types.extend(uleb(u64::try_from(results.len()).expect("usize to u64")));
            types.extend_from_slice(results);
        }
        out.extend(section(1, &types));

        if !self.imports.is_empty() {
            let mut imports = uleb(u64::try_from(self.imports.len()).expect("usize to u64"));
            for (module, name, ty) in &self.imports {
                imports.extend(uleb(u64::try_from(module.len()).expect("usize to u64")));
                imports.extend_from_slice(module.as_bytes());
                imports.extend(uleb(u64::try_from(name.len()).expect("usize to u64")));
                imports.extend_from_slice(name.as_bytes());
                imports.push(0x00); // function import
                imports.extend(uleb(u64::from(*ty)));
            }
            out.extend(section(2, &imports));
        }

        if !self.funcs.is_empty() {
            let mut funcs = uleb(u64::try_from(self.funcs.len()).expect("usize to u64"));
            for (ty, _) in &self.funcs {
                funcs.extend(uleb(u64::from(*ty)));
            }
            out.extend(section(3, &funcs));
        }

        let mut memory = uleb(1);
        memory.push(0x00); // limits: min only
        memory.extend(uleb(u64::from(self.memory_min_pages)));
        out.extend(section(5, &memory));

        let mut exports =
            uleb(u64::try_from(self.exports.len() + usize::from(self.export_memory)).expect("len"));
        for (name, kind, index) in &self.exports {
            exports.extend(uleb(u64::try_from(name.len()).expect("usize to u64")));
            exports.extend_from_slice(name.as_bytes());
            exports.push(*kind);
            exports.extend(uleb(u64::from(*index)));
        }
        if self.export_memory {
            exports.extend(uleb(6));
            exports.extend_from_slice(b"memory");
            exports.push(0x02);
            exports.extend(uleb(0));
        }
        out.extend(section(7, &exports));

        if !self.funcs.is_empty() {
            let mut code = uleb(u64::try_from(self.funcs.len()).expect("usize to u64"));
            for (_, body) in &self.funcs {
                let mut encoded = vec![0x00]; // zero local groups
                encoded.extend_from_slice(body);
                encoded.push(0x0b); // end
                code.extend(uleb(u64::try_from(encoded.len()).expect("usize to u64")));
                code.extend(encoded);
            }
            out.extend(section(10, &code));
        }

        if !self.data.is_empty() {
            let mut data = uleb(u64::try_from(self.data.len()).expect("usize to u64"));
            for (offset, bytes) in &self.data {
                data.extend(uleb(0)); // active segment, memory 0
                data.extend(i32_const(i32::try_from(*offset).expect("offset")));
                data.push(0x0b);
                data.extend(uleb(u64::try_from(bytes.len()).expect("usize to u64")));
                data.extend_from_slice(bytes);
            }
            out.extend(section(11, &data));
        }

        out
    }
}

/// Minimal plugin exercising `env.log`, `env.get_tick` (compares it with the
/// `on_tick` argument and traps on mismatch), `env.emit_command` and optional
/// `on_load` logging `"loaded"`.
fn minimal_module() -> Vec<u8> {
    let mut b = WasmBuilder::new(1);
    let t_log = b.add_type(&[I32, I32, I32], &[]);
    let t_tick = b.add_type(&[], &[I64]);
    let t_cmd = b.add_type(&[I32, I32], &[I32]);
    let t_on_tick = b.add_type(&[I64], &[]);
    let t_on_load = b.add_type(&[], &[]);
    let log = b.import_func("env", "log", t_log);
    let get_tick = b.import_func("env", "get_tick", t_tick);
    let emit_command = b.import_func("env", "emit_command", t_cmd);
    b.add_data(0, b"hello");
    b.add_data(16, b"cmd:ping");
    b.add_data(32, b"loaded");

    let mut on_load_body = Vec::new();
    on_load_body.extend(i32_const(2));
    on_load_body.extend(i32_const(32));
    on_load_body.extend(i32_const(6));
    on_load_body.extend(call(log));
    let on_load = b.defined_func(t_on_load, on_load_body);

    let mut on_tick_body = Vec::new();
    on_tick_body.extend(call(get_tick));
    on_tick_body.extend(local_get(0));
    on_tick_body.push(0x52); // i64.ne
    on_tick_body.extend([0x04, 0x40, 0x00, 0x0b]); // if (void) { unreachable }
    on_tick_body.extend(i32_const(2));
    on_tick_body.extend(i32_const(0));
    on_tick_body.extend(i32_const(5));
    on_tick_body.extend(call(log));
    on_tick_body.extend(i32_const(16));
    on_tick_body.extend(i32_const(8));
    on_tick_body.extend(call(emit_command));
    on_tick_body.push(0x1a); // drop
    let on_tick = b.defined_func(t_on_tick, on_tick_body);

    b.export_func("on_load", on_load);
    b.export_func("on_tick", on_tick);
    b.build()
}

/// Module with an empty `on_tick`; used to build missing-export, import and
/// wrong-signature variants.
fn plain_module(memory_min_pages: u32) -> WasmBuilder {
    let mut b = WasmBuilder::new(memory_min_pages);
    let t_on_tick = b.add_type(&[I64], &[]);
    let on_tick = b.defined_func(t_on_tick, Vec::new());
    b.export_func("on_tick", on_tick);
    b
}

fn spin_module() -> Vec<u8> {
    let mut b = WasmBuilder::new(1);
    let t_on_tick = b.add_type(&[I64], &[]);
    let mut body = Vec::new();
    body.extend([0x03, 0x40]); // loop (void)
    body.extend([0x0c, 0x00]); // br 0
    body.push(0x0b); // end loop
    let on_tick = b.defined_func(t_on_tick, body);
    b.export_func("on_tick", on_tick);
    b.build()
}

fn grow_module(pages: i32) -> Vec<u8> {
    let mut b = WasmBuilder::new(1);
    let t_on_tick = b.add_type(&[I64], &[]);
    let mut body = Vec::new();
    body.extend(i32_const(pages));
    body.extend([0x40, 0x00]); // memory.grow 0
    body.push(0x1a); // drop
    let on_tick = b.defined_func(t_on_tick, body);
    b.export_func("on_tick", on_tick);
    b.build()
}

fn trap_module() -> Vec<u8> {
    let mut b = WasmBuilder::new(1);
    let t_on_tick = b.add_type(&[I64], &[]);
    let on_tick = b.defined_func(t_on_tick, vec![0x00]); // unreachable
    b.export_func("on_tick", on_tick);
    b.build()
}

/// Logs one invalid-UTF-8 byte (lossy decode on `env.log`) and tries to emit
/// the same byte as a command (strict UTF-8: host returns -2, ignored here).
fn bad_utf8_module() -> Vec<u8> {
    let mut b = WasmBuilder::new(1);
    let t_log = b.add_type(&[I32, I32, I32], &[]);
    let t_cmd = b.add_type(&[I32, I32], &[I32]);
    let t_on_tick = b.add_type(&[I64], &[]);
    let log = b.import_func("env", "log", t_log);
    let emit_command = b.import_func("env", "emit_command", t_cmd);
    b.add_data(0, &[0xff]);
    let mut body = Vec::new();
    body.extend(i32_const(2));
    body.extend(i32_const(0));
    body.extend(i32_const(1));
    body.extend(call(log));
    body.extend(i32_const(0));
    body.extend(i32_const(1));
    body.extend(call(emit_command));
    body.push(0x1a); // drop: -2 is an error code, not a trap
    let on_tick = b.defined_func(t_on_tick, body);
    b.export_func("on_tick", on_tick);
    b.build()
}

/// Calls `env.log` with `ptr == memory size`, one byte out of bounds.
fn oob_log_module() -> Vec<u8> {
    let mut b = WasmBuilder::new(1);
    let t_log = b.add_type(&[I32, I32, I32], &[]);
    let t_on_tick = b.add_type(&[I64], &[]);
    let log = b.import_func("env", "log", t_log);
    let mut body = Vec::new();
    body.extend(i32_const(2));
    body.extend(i32_const(65_536));
    body.extend(i32_const(1));
    body.extend(call(log));
    let on_tick = b.defined_func(t_on_tick, body);
    b.export_func("on_tick", on_tick);
    b.build()
}

fn load(wasm_bytes: &[u8], manifest: &PluginManifest) -> dabi_plugin::LoadedPlugin {
    let host = PluginHost::new().expect("host engine");
    host.instantiate(manifest, wasm_bytes).expect("instantiate")
}

#[test]
fn minimal_plugin_logs_and_emits_commands_per_tick() {
    let m = manifest(&["log", "commands"], 200_000, PAGE);
    let mut plugin = load(&minimal_module(), &m);
    assert_eq!(plugin.memory_size_bytes(), 65_536);
    assert_eq!(plugin.next_tick(), 0);
    assert!(!plugin.is_poisoned());

    let first = plugin.tick().expect("tick 0");
    assert_eq!(first.tick, 0);
    assert_eq!(
        first.logs,
        vec![
            PluginLog {
                level: 2,
                text: "loaded".to_owned()
            },
            PluginLog {
                level: 2,
                text: "hello".to_owned()
            },
        ]
    );
    assert_eq!(first.commands, vec!["cmd:ping".to_owned()]);
    assert_eq!(first.denied_calls, 0);
    assert!(first.fuel_remaining.expect("fuel reading") > 0);
    assert_eq!(plugin.next_tick(), 1);

    let second = plugin.tick().expect("tick 1");
    assert_eq!(second.tick, 1);
    assert_eq!(
        second.logs,
        vec![PluginLog {
            level: 2,
            text: "hello".to_owned()
        }]
    );
    assert_eq!(second.commands, vec!["cmd:ping".to_owned()]);
    assert_eq!(second.denied_calls, 0);

    let mut fresh = load(&minimal_module(), &m);
    let report = fresh.run_ticks(3).expect("run 3 ticks");
    assert_eq!(report.ticks_run, 3);
    assert_eq!(report.commands.len(), 3);
    assert!(report.commands.iter().all(|c| c == "cmd:ping"));
    assert_eq!(report.logs.len(), 4); // on_load once + 3 ticks
    assert_eq!(report.logs[0].text, "loaded");
    assert!(report.logs[1..].iter().all(|l| l.text == "hello"));
    assert_eq!(report.denied_calls, 0);
    assert!(report.fuel_remaining.expect("fuel reading") > 0);
}

#[test]
fn identical_module_and_fuel_replay_identically() {
    let m = manifest(&["log", "commands"], 200_000, PAGE);
    let mut first = load(&minimal_module(), &m);
    let mut second = load(&minimal_module(), &m);
    let report_a = first.run_ticks(4).expect("run a");
    let report_b = second.run_ticks(4).expect("run b");
    assert_eq!(report_a, report_b);
    assert_eq!(report_a.ticks_run, 4);
    assert_eq!(report_a.commands.len(), 4);
    assert!(report_a.fuel_remaining.is_some());

    // A fresh host/engine produces the same report as well.
    let mut third = load(&minimal_module(), &m);
    let report_c = third.run_ticks(4).expect("run c");
    assert_eq!(report_a, report_c);
}

#[test]
fn capability_denials_return_error_codes_without_trapping() {
    // No capabilities: on_load log denied, on_tick log denied, emit denied.
    let none = manifest(&[], 200_000, PAGE);
    let mut plugin = load(&minimal_module(), &none);
    let first = plugin.tick().expect("tick with no capabilities");
    assert_eq!(first.logs.len(), 0);
    assert_eq!(first.commands.len(), 0);
    assert_eq!(first.denied_calls, 3);
    let second = plugin.tick().expect("second tick with no capabilities");
    assert_eq!(second.logs.len(), 0);
    assert_eq!(second.commands.len(), 0);
    assert_eq!(second.denied_calls, 2); // no on_load on later ticks

    // Log only: logs work, emit_command returns -1 and is counted denied.
    let log_only = manifest(&["log"], 200_000, PAGE);
    let mut plugin = load(&minimal_module(), &log_only);
    let first = plugin.tick().expect("tick log-only");
    assert_eq!(first.logs.len(), 2);
    assert_eq!(first.commands.len(), 0);
    assert_eq!(first.denied_calls, 1);
    let second = plugin.tick().expect("second tick log-only");
    assert_eq!(second.logs.len(), 1);
    assert_eq!(second.commands.len(), 0);
    assert_eq!(second.denied_calls, 1);

    // Commands only: command accepted, logs denied (on_load + on_tick).
    let commands_only = manifest(&["commands"], 200_000, PAGE);
    let mut plugin = load(&minimal_module(), &commands_only);
    let first = plugin.tick().expect("tick commands-only");
    assert_eq!(first.logs.len(), 0);
    assert_eq!(first.commands, vec!["cmd:ping".to_owned()]);
    assert_eq!(first.denied_calls, 2);
}

#[test]
fn infinite_loop_exhausts_fuel_then_instance_is_poisoned() {
    let m = manifest(&[], 5_000, PAGE);
    let mut plugin = load(&spin_module(), &m);
    let started = Instant::now();
    let error = plugin.tick().expect_err("infinite loop must exhaust fuel");
    let elapsed = started.elapsed();
    assert!(matches!(error, PluginError::FuelExhausted), "got {error:?}");
    assert!(
        elapsed < Duration::from_secs(5),
        "fuel bound took {elapsed:?}"
    );
    assert!(plugin.is_poisoned());
    let poison = plugin.tick().expect_err("poisoned instance refuses reuse");
    assert!(matches!(poison, PluginError::Poisoned), "got {poison:?}");
}

#[test]
fn memory_growth_is_capped_by_manifest_limit() {
    // Limit allows 3 pages; growing by 1 page succeeds (1 -> 2 pages).
    let roomy = manifest(&[], 200_000, 3 * PAGE);
    let mut plugin = load(&grow_module(1), &roomy);
    assert_eq!(plugin.memory_size_bytes(), 65_536);
    plugin.tick().expect("grow within limit");
    assert_eq!(plugin.memory_size_bytes(), 131_072);

    // Limit is exactly 1 page; memory.grow returns -1 to the guest and the
    // tick still completes without trapping.
    let tight = manifest(&[], 200_000, PAGE);
    let mut plugin = load(&grow_module(1), &tight);
    plugin.tick().expect("refused grow is not a trap");
    assert_eq!(plugin.memory_size_bytes(), 65_536);

    // Requesting far more than the limit is equally refused.
    let two_pages = manifest(&[], 200_000, 2 * PAGE);
    let mut plugin = load(&grow_module(10), &two_pages);
    plugin.tick().expect("oversized grow refused");
    assert_eq!(plugin.memory_size_bytes(), 65_536);
}

#[test]
fn initial_memory_over_limit_fails_with_memory_limit() {
    let module = plain_module(2).build();
    let m = manifest(&[], 200_000, PAGE);
    let host = PluginHost::new().unwrap();
    let error = host.instantiate(&m, &module).err().expect("must fail");
    assert!(
        matches!(error, PluginError::MemoryLimit(_)),
        "got {error:?}"
    );
    assert!(error.to_string().contains("exceeds"));
}

#[test]
fn missing_and_invalid_exports_are_typed_errors() {
    let m = manifest(&["log"], 200_000, PAGE);
    let host = PluginHost::new().unwrap();

    // Missing on_tick.
    let no_on_tick = WasmBuilder::new(1).build();
    let error = host.instantiate(&m, &no_on_tick).err().expect("fail");
    match error {
        PluginError::Export(message) => assert!(message.contains("on_tick"), "{message}"),
        other => panic!("expected Export, got {other:?}"),
    }

    // Missing memory export.
    let mut no_memory = plain_module(1);
    no_memory.export_memory = false;
    let error = host
        .instantiate(&m, &no_memory.build())
        .err()
        .expect("fail");
    match error {
        PluginError::Export(message) => assert!(message.contains("memory"), "{message}"),
        other => panic!("expected Export, got {other:?}"),
    }

    // Wrong on_tick signature: () -> () instead of (i64) -> ().
    let mut wrong_sig = WasmBuilder::new(1);
    let t = wrong_sig.add_type(&[], &[]);
    let func = wrong_sig.defined_func(t, Vec::new());
    wrong_sig.export_func("on_tick", func);
    let error = host
        .instantiate(&m, &wrong_sig.build())
        .err()
        .expect("fail");
    match error {
        PluginError::Export(message) => assert!(message.contains("on_tick"), "{message}"),
        other => panic!("expected Export, got {other:?}"),
    }
}

#[test]
fn imports_outside_allowlist_are_denied() {
    let m = manifest(&["log"], 200_000, PAGE);
    let host = PluginHost::new().unwrap();

    let mut unknown_env = plain_module(1);
    let t = unknown_env.add_type(&[], &[]);
    let _ = unknown_env.import_func("env", "nope", t);
    let error = host
        .instantiate(&m, &unknown_env.build())
        .err()
        .expect("unknown env import must fail");
    match error {
        PluginError::ImportDenied(name) => assert_eq!(name, "env::nope"),
        other => panic!("expected ImportDenied, got {other:?}"),
    }

    let mut wasi = plain_module(1);
    let t = wasi.add_type(&[I32], &[]);
    let _ = wasi.import_func("wasi_snapshot_preview1", "proc_exit", t);
    let error = host
        .instantiate(&m, &wasi.build())
        .err()
        .expect("WASI import must fail");
    match error {
        PluginError::ImportDenied(name) => {
            assert_eq!(name, "wasi_snapshot_preview1::proc_exit");
        }
        other => panic!("expected ImportDenied, got {other:?}"),
    }
}

#[test]
fn trap_poisons_instance_and_reports_message() {
    let m = manifest(&[], 200_000, PAGE);
    let mut plugin = load(&trap_module(), &m);
    let error = plugin.tick().expect_err("unreachable must trap");
    match error {
        PluginError::Trap(message) => {
            assert!(message.contains("unreachable"), "trap message: {message}");
        }
        other => panic!("expected Trap, got {other:?}"),
    }
    assert!(plugin.is_poisoned());
    assert!(matches!(plugin.tick(), Err(PluginError::Poisoned)));
}

#[test]
fn invalid_utf8_is_lossy_for_logs_and_strict_for_commands() {
    let m = manifest(&["log", "commands"], 200_000, PAGE);
    let mut plugin = load(&bad_utf8_module(), &m);
    let output = plugin.tick().expect("invalid UTF-8 is not a trap");
    assert_eq!(
        output.logs,
        vec![PluginLog {
            level: 2,
            text: "\u{fffd}".to_owned()
        }]
    );
    assert_eq!(output.commands.len(), 0);
    assert_eq!(output.denied_calls, 0);
    plugin.tick().expect("second tick still healthy");
}

#[test]
fn out_of_bounds_host_argument_traps_and_poisons() {
    let m = manifest(&["log"], 200_000, PAGE);
    let mut plugin = load(&oob_log_module(), &m);
    let error = plugin.tick().expect_err("out-of-bounds log must trap");
    match error {
        PluginError::Trap(message) => {
            assert!(message.contains("out-of-bounds"), "trap message: {message}");
        }
        other => panic!("expected Trap, got {other:?}"),
    }
    assert!(plugin.is_poisoned());
    assert!(matches!(plugin.tick(), Err(PluginError::Poisoned)));
}

#[test]
fn instantiate_revalidates_manifest_and_zero_ticks_is_a_noop() {
    let host = PluginHost::new().unwrap();
    let mut invalid = manifest(&["log"], 10, PAGE);
    invalid.fuel_limit = 0;
    let error = host
        .instantiate(&invalid, &plain_module(1).build())
        .err()
        .expect("zero fuel rejected");
    assert!(matches!(error, PluginError::Manifest(_)), "got {error:?}");

    let valid = manifest(&["log", "commands"], 200_000, PAGE);
    let mut plugin = host.instantiate(&valid, &minimal_module()).unwrap();
    let report = plugin.run_ticks(0).expect("zero ticks");
    assert_eq!(
        report,
        PluginTickReport {
            ticks_run: 0,
            commands: Vec::new(),
            logs: Vec::new(),
            denied_calls: 0,
            fuel_remaining: None,
        }
    );
    assert_eq!(plugin.next_tick(), 0);
}
