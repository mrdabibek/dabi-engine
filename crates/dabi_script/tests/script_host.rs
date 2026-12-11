//! Integration tests for the sandboxed Luau host (`dabi_script` slice 1).
//!
//! Suites (a)-(h) mirror the first-slice definition: hello/time,
//! ECS roundtrip, permanent sandbox denial, memory cap, interrupt
//! deadline, runtime-error isolation, hot reload via module
//! replacement, and the VFS require happy path. Error substrings and
//! the globals surface pinned here were measured against mlua 0.12.3 /
//! Luau 0.748 on this host.

use dabi_ecs::{Entity, World};
use dabi_math::{Quat, Transform3, Vec3};
use dabi_script::{ScriptError, ScriptHost};
use std::time::{Duration, Instant};

fn hello(host: &mut ScriptHost) {
    host.run("hello", r#"dabi.log("hello")"#)
        .expect("hello chunk must run");
    assert_eq!(host.take_logs(), ["hello"]);
}

fn run_err(host: &mut ScriptHost, name: &str, source: &str) -> String {
    match host.run(name, source) {
        Ok(()) => panic!("chunk {name} unexpectedly succeeded"),
        Err(ScriptError::Lua(message)) => message,
        Err(other) => panic!("chunk {name} failed with non-Lua error: {other}"),
    }
}

#[test]
fn a_hello_and_time() {
    let mut host = ScriptHost::new().expect("host");
    hello(&mut host);

    host.set_time(2.5);
    host.run("time", r"dabi.log(tostring(dabi.time()))")
        .expect("time chunk");
    assert_eq!(host.take_logs(), ["2.5"]);

    host.set_time(0.0);
    host.run("time-zero", r"dabi.log(tostring(dabi.time()))")
        .expect("time-zero chunk");
    assert_eq!(host.take_logs(), ["0"]);
    hello(&mut host);
}

#[test]
fn b_spawn_transform_roundtrip() {
    let mut host = ScriptHost::new().expect("host");

    host.run(
        "spawn-set",
        r"
            eid = dabi.spawn()
            dabi.log(tostring(eid))
            local ok = dabi.set_translation(eid, 1, 2, 3)
            dabi.log(tostring(ok))
        ",
    )
    .expect("spawn/set chunk");
    let logs = host.take_logs();
    assert_eq!(logs.len(), 2, "logs: {logs:?}");
    assert_eq!(logs[1], "true");
    let packed = u64::try_from(logs[0].parse::<i64>().expect("packed id logs as integer"))
        .expect("packed id is non-negative");
    let entity = Entity::from_packed(packed);

    // Rust side sees exactly the script-written transform.
    let transform = host.with_world(move |world: &World| world.get::<Transform3>(entity).copied());
    assert_eq!(
        transform,
        Some(Transform3 {
            translation: Vec3::new(1.0, 2.0, 3.0),
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        })
    );

    // Second chunk: query + readback through bindings (globals persist).
    host.run(
        "query-get",
        r"
            local qs = dabi.query_transforms()
            dabi.log(tostring(#qs))
            dabi.log(tostring(qs[1].id))
            dabi.log(tostring(qs[1].x) .. ',' .. tostring(qs[1].y) .. ',' .. tostring(qs[1].z))
            dabi.log(tostring(dabi.get_translation(eid).x))
        ",
    )
    .expect("query chunk");
    let logs = host.take_logs();
    assert_eq!(logs.len(), 4, "logs: {logs:?}");
    assert_eq!(logs[0], "1");
    assert_eq!(logs[1], packed.to_string());
    assert_eq!(logs[2], "1,2,3");
    assert_eq!(logs[3], "1");

    // Despawn: stale handling on both sides.
    host.run(
        "despawn",
        r"
            dabi.log(tostring(dabi.is_alive(eid)))
            dabi.log(tostring(dabi.despawn(eid)))
            dabi.log(tostring(dabi.is_alive(eid)))
            dabi.log(tostring(dabi.get_translation(eid)))
            dabi.log(tostring(dabi.despawn(eid)))
            dabi.log(tostring(dabi.set_translation(eid, 9, 9, 9)))
            local qs = dabi.query_transforms()
            dabi.log(tostring(#qs))
        ",
    )
    .expect("despawn chunk");
    assert_eq!(
        host.take_logs(),
        ["true", "true", "false", "nil", "false", "false", "0"]
    );
    let alive = host.with_world(move |world: &World| world.is_alive(entity));
    assert!(!alive);
}

#[test]
fn c_sandbox_denial_is_permanent() {
    let mut host = ScriptHost::new().expect("host");

    // Measured globals surface (see crate docs): deny-list is nil,
    // allowlisted libraries and our require/dabi are present.
    host.run(
        "globals",
        r"
            local names = {'os','io','debug','package','loadstring','dofile','loadfile','print','getfenv','setfenv','utf8','bit32','buffer','vector','coroutine','table','string','math','require','collectgarbage','dabi'}
            for _, n in ipairs(names) do
                dabi.log(n .. '=' .. type(_G[n]))
            end
        ",
    )
    .expect("globals chunk");
    let logs = host.take_logs();
    let expect: Vec<String> = [
        "os=nil",
        "io=nil",
        "debug=nil",
        "package=nil",
        "loadstring=nil",
        "dofile=nil",
        "loadfile=nil",
        "print=nil",
        "getfenv=nil",
        "setfenv=nil",
        "utf8=nil",
        "bit32=nil",
        "buffer=nil",
        "vector=nil",
        "coroutine=table",
        "table=table",
        "string=table",
        "math=table",
        "require=function",
        "collectgarbage=function",
        "dabi=table",
    ]
    .iter()
    .map(|s| (*s).to_string())
    .collect();
    assert_eq!(logs, expect);

    // Ambient-authority attempts each fail as a chunk error.
    for (name, source) in [
        ("os-execute", r#"os.execute("echo hi")"#),
        ("io-open", r#"io.open("/etc/passwd")"#),
        ("loadstring-call", r#"loadstring("return 1")"#),
        ("print-call", r#"print("escaped to stdout")"#),
        ("math-mutate", r"math.max = function(a, b) return 999 end"),
        ("collectgarbage-stop", r#"collectgarbage("stop")"#),
    ] {
        let message = run_err(&mut host, name, source);
        assert!(
            !message.is_empty(),
            "{name} error must carry a message, got {message:?}"
        );
    }

    // A real file with a secret exists on the host filesystem; guest
    // require paths pointing at it (absolute, relative, traversal)
    // must miss the VFS registry and never surface the secret.
    let secret = "FS_SECRET_VALUE_9f27d1";
    let dir = std::env::temp_dir();
    let path = dir.join(format!("dabi-script-secret-{}.luau", std::process::id()));
    std::fs::write(&path, format!("return {{ secret = {secret:?} }}"))
        .expect("write temp secret file");
    for (name, source) in [
        (
            "require-abs",
            format!(
                r"local m = require({:?}); dabi.log(tostring(m.secret))",
                path.display().to_string()
            ),
        ),
        (
            "require-relative",
            r#"local m = require("./secret"); dabi.log(tostring(m.secret))"#.to_string(),
        ),
        (
            "require-traversal",
            r#"local m = require("../../../etc/passwd"); dabi.log(tostring(m))"#.to_string(),
        ),
        (
            "require-json",
            r#"local m = require("secret.json"); dabi.log(tostring(m))"#.to_string(),
        ),
        (
            "require-socket",
            r#"local m = require("socket"); dabi.log(tostring(m))"#.to_string(),
        ),
    ] {
        let message = run_err(&mut host, name, &source);
        assert!(
            !message.contains(secret),
            "{name} leaked the filesystem secret: {message}"
        );
        assert!(
            host.take_logs().iter().all(|line| !line.contains(secret)),
            "{name} logged the filesystem secret"
        );
    }
    let _ = std::fs::remove_file(&path);

    // Unknown-module errors name what was asked for.
    let message = run_err(&mut host, "require-named", r#"require("secret.json")"#);
    assert!(
        message.contains("secret.json"),
        "require error must name the module, got: {message}"
    );

    hello(&mut host);
}

#[test]
fn d_memory_bomb_is_capped_and_host_survives() {
    let mut host = ScriptHost::new().expect("host");
    let message = run_err(
        &mut host,
        "membomb",
        // One 200 MB allocation against the 64 MiB cap: trips
        // immediately, independent of loop speed (per-entry bombs
        // lose to the 100 ms deadline in the debug build, and
        // identical rep() results intern to a single allocation —
        // both measured).
        r"local t = string.rep('x', 200000000)",
    );
    eprintln!("memory error: {message}");
    assert!(
        message.contains("not enough memory"),
        "memory error text pinned from mlua, got: {message}"
    );
    hello(&mut host);
}

#[test]
fn e_infinite_loop_interrupts_at_deadline() {
    let mut host = ScriptHost::new().expect("host");
    let started = Instant::now();
    let message = run_err(&mut host, "spin", "while true do end");
    let elapsed = started.elapsed();
    eprintln!("interrupt elapsed: {elapsed:?}");
    assert!(
        elapsed < Duration::from_secs(2),
        "interrupt must return promptly, took {elapsed:?}"
    );
    assert!(
        message.contains("interrupt: time limit exceeded"),
        "interrupt text pinned from the deadline callback, got: {message}"
    );
    // The VM is not poisoned by an interrupt error.
    hello(&mut host);
}

#[test]
fn f_runtime_error_is_isolated() {
    let mut host = ScriptHost::new().expect("host");
    let message = run_err(&mut host, "boom", r#"error("boom")"#);
    assert!(
        message.contains("boom"),
        "script error text preserved, got: {message}"
    );
    assert!(
        message.contains("dabi:boom"),
        "chunk name in error, got: {message}"
    );
    hello(&mut host);
}

#[test]
fn g_hot_reload_replaces_module_and_failure_is_retained() {
    let mut host = ScriptHost::new().expect("host");
    host.register_module("m", "return { v = 1 }");
    host.run(
        "load-m-v1",
        r"
            local m = require('m')
            dabi.log(tostring(m.v))
            m.v = 99
            local again = require('m')
            dabi.log(tostring(again.v))
        ",
    )
    .expect("v1 chunk");
    // Cached: the second require in the same host sees the mutation.
    assert_eq!(host.take_logs(), ["1", "99"]);

    host.register_module("m", "return { v = 2 }");
    host.run("load-m-v2", r"dabi.log(tostring(require('m').v))")
        .expect("v2 chunk");
    assert_eq!(host.take_logs(), ["2"]);

    // Broken reload: error surfaces, host keeps serving.
    host.register_module("m", "this is !!! not luau");
    let message = run_err(&mut host, "load-m-bad", r"local m = require('m')");
    assert!(
        message.contains("dabi-module:m"),
        "module chunk name in error, got: {message}"
    );
    hello(&mut host);

    // And a subsequent good reload works again.
    host.register_module("m", "return { v = 3 }");
    host.run("load-m-v3", r"dabi.log(tostring(require('m').v))")
        .expect("v3 chunk");
    assert_eq!(host.take_logs(), ["3"]);

    // Cycles are a clean error, not a hang or a stack overflow.
    host.register_module("ca", "return require('cb')");
    host.register_module("cb", "return require('ca')");
    let message = run_err(&mut host, "cycle", r"require('ca')");
    assert!(message.contains("circular"), "cycle text, got: {message}");
    hello(&mut host);
}

#[test]
fn h_vfs_module_happy_path() {
    let mut host = ScriptHost::new().expect("host");
    host.register_module(
        "mathx",
        r"
            local m = {}
            function m.double(x)
                return x * 2
            end
            return m
        ",
    );
    host.run(
        "use-mathx",
        r"
            local mathx = require('mathx')
            dabi.log(tostring(mathx.double(21)))
            local same = require('./mathx')
            dabi.log(tostring(same.double(21)))
        ",
    )
    .expect("mathx chunk");
    assert_eq!(host.take_logs(), ["42", "42"]);
}

#[test]
fn rust_side_world_edits_are_visible_to_get_translation() {
    // The worker owns one world: Rust edits via with_world_mut are
    // the same entities script bindings later read (here: an entity
    // spawned from Rust, given a transform from Rust, then read from
    // a chunk). query_transforms would not list it (see crate docs),
    // but direct get_translation by id must.
    let mut host = ScriptHost::new().expect("host");
    let entity = host.with_world_mut(|world: &mut World| {
        let entity = world.spawn();
        world
            .insert(
                entity,
                Transform3 {
                    translation: Vec3::new(4.0, 5.0, 6.0),
                    rotation: Quat::IDENTITY,
                    scale: Vec3::ONE,
                },
            )
            .expect("insert");
        entity
    });
    let packed = i64::try_from(entity.to_packed()).expect("packed fits i64 in tests");
    host.run(
        "read-rust-transform",
        &format!(
            r"
                local t = dabi.get_translation({packed})
                dabi.log(tostring(t.x) .. ',' .. tostring(t.y) .. ',' .. tostring(t.z))
                dabi.log(tostring(dabi.is_alive({packed})))
            "
        ),
    )
    .expect("read chunk");
    assert_eq!(host.take_logs(), ["4,5,6", "true"]);
}
