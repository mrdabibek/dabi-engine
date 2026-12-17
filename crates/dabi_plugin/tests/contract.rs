//! Default-feature contract tests: manifest parsing/validation, capability
//! parsing and pure host bookkeeping caps (no Wasmtime required).

use dabi_plugin::{
    EMIT_COMMAND_DENIED, EMIT_COMMAND_INVALID_UTF8, EMIT_COMMAND_OK, EMIT_COMMAND_QUEUE_FULL,
    HostState, MAX_COMMANDS_PER_TICK, MAX_LOG_BYTES, MAX_LOGS_PER_TICK, PluginCapability,
    PluginError, PluginLog, PluginManifest,
};

fn valid_json(capabilities: &str) -> String {
    format!(
        r#"{{"name":"demo-plugin","version":"1.2.3","capabilities":[{capabilities}],"fuel_limit":100000,"memory_limit_bytes":1048576}}"#
    )
}

#[test]
fn manifest_parses_and_validates_all_capabilities() {
    let json = valid_json(r#""log","state_read","state_write","commands""#);
    let manifest = PluginManifest::parse(&json).expect("valid manifest");
    assert_eq!(manifest.name, "demo-plugin");
    assert_eq!(manifest.version, "1.2.3");
    assert_eq!(
        manifest.capabilities,
        vec![
            PluginCapability::Log,
            PluginCapability::StateRead,
            PluginCapability::StateWrite,
            PluginCapability::Commands,
        ]
    );
    assert_eq!(manifest.fuel_limit, 100_000);
    assert_eq!(manifest.memory_limit_bytes, 1_048_576);
    for capability in PluginCapability::ALL {
        assert_eq!(
            PluginCapability::parse(capability.as_str()),
            Some(capability)
        );
        assert_eq!(
            capability,
            match capability {
                PluginCapability::Log => PluginCapability::parse("log").unwrap(),
                PluginCapability::StateRead => PluginCapability::parse("state_read").unwrap(),
                PluginCapability::StateWrite => PluginCapability::parse("state_write").unwrap(),
                PluginCapability::Commands => PluginCapability::parse("commands").unwrap(),
            }
        );
    }
    assert_eq!(PluginCapability::parse("Log"), None);
    assert_eq!(PluginCapability::parse("fs_read"), None);
    assert_eq!(PluginCapability::parse(""), None);
}

#[test]
fn manifest_response_capabilities_are_exact() {
    let manifest = PluginManifest::parse(&valid_json(r#""log""#)).unwrap();
    assert!(manifest.has_capability(PluginCapability::Log));
    assert!(!manifest.has_capability(PluginCapability::Commands));
    assert!(!manifest.has_capability(PluginCapability::StateRead));
    assert!(!manifest.has_capability(PluginCapability::StateWrite));

    let manifest = PluginManifest::parse(&valid_json("")).unwrap();
    assert_eq!(manifest.capabilities.len(), 0);
}

#[test]
fn manifest_duplicate_capabilities_collapse() {
    let manifest = PluginManifest::parse(&valid_json(r#""commands","log","commands""#)).unwrap();
    assert_eq!(
        manifest.capabilities,
        vec![PluginCapability::Commands, PluginCapability::Log]
    );
}

#[test]
fn manifest_unknown_capability_is_typed_error() {
    let error = PluginManifest::parse(&valid_json(r#""log","network""#)).unwrap_err();
    match error {
        PluginError::UnknownCapability(name) => assert_eq!(name, "network"),
        other => panic!("expected UnknownCapability, got {other:?}"),
    }
}

#[test]
fn manifest_rejects_invalid_identity_fields() {
    for name in ["", "Demo", "has space", "has/slash", "caf\u{e9}"] {
        let json = valid_json("").replace("demo-plugin", name);
        assert!(
            matches!(PluginManifest::parse(&json), Err(PluginError::Manifest(_))),
            "name {name:?} should be rejected"
        );
    }
    for version in [
        "", "1", "1.2", "1.2.3.4", "v1.2.3", "1.2.x", "1.2.3-", "1.2.3+",
    ] {
        let json = valid_json("").replace("1.2.3", version);
        assert!(
            matches!(PluginManifest::parse(&json), Err(PluginError::Manifest(_))),
            "version {version:?} should be rejected"
        );
    }
    for version in [
        "0.0.0",
        "1.2.3-beta.1",
        "1.2.3+build.5",
        "10.20.30-rc.1+sha",
    ] {
        let json = valid_json("").replace("1.2.3", version);
        assert!(
            PluginManifest::parse(&json).is_ok(),
            "version {version:?} should be accepted"
        );
    }
}

#[test]
fn manifest_rejects_zero_budgets_unknown_fields_and_malformed_json() {
    let zero_fuel = valid_json("").replace("100000", "0");
    assert!(matches!(
        PluginManifest::parse(&zero_fuel),
        Err(PluginError::Manifest(_))
    ));
    let zero_memory = valid_json("").replace("1048576", "0");
    assert!(matches!(
        PluginManifest::parse(&zero_memory),
        Err(PluginError::Manifest(_))
    ));
    let unknown_field = valid_json("").replace(
        r#""fuel_limit":100000"#,
        r#""fuel_limit":100000,"extra":true"#,
    );
    assert!(matches!(
        PluginManifest::parse(&unknown_field),
        Err(PluginError::Manifest(_))
    ));
    assert!(matches!(
        PluginManifest::parse("not json"),
        Err(PluginError::Manifest(_))
    ));
    assert!(matches!(
        PluginManifest::parse("{}"),
        Err(PluginError::Manifest(_))
    ));
}

#[test]
fn manifest_validate_catches_manual_construction() {
    let mut manifest = PluginManifest {
        name: "ok".to_owned(),
        version: "0.1.0".to_owned(),
        capabilities: vec![PluginCapability::Log],
        fuel_limit: 10,
        memory_limit_bytes: 10,
    };
    assert!(manifest.validate().is_ok());
    manifest.fuel_limit = 0;
    assert!(matches!(manifest.validate(), Err(PluginError::Manifest(_))));
}

#[test]
fn host_state_emit_command_capability_and_codes() {
    let mut denied = HostState::new(&[PluginCapability::Log]);
    assert_eq!(
        denied.emit_command_bytes(b"set_pos 1 2 3"),
        EMIT_COMMAND_DENIED
    );
    assert_eq!(denied.denied_calls(), 1);
    assert_eq!(denied.commands().len(), 0);
    assert_eq!(denied.emit_command_bytes(b"again"), EMIT_COMMAND_DENIED);
    assert_eq!(denied.denied_calls(), 2);
    assert_eq!(denied.commands().len(), 0);
    // A denied call does not inspect bytes (non-UTF-8 still reports denied).
    assert_eq!(
        denied.emit_command_bytes(&[0xff, 0xfe]),
        EMIT_COMMAND_DENIED
    );
    assert_eq!(denied.denied_calls(), 3);

    let mut allowed = HostState::new(&[PluginCapability::Commands]);
    assert_eq!(
        allowed.emit_command_bytes(&[0xff, 0xfe]),
        EMIT_COMMAND_INVALID_UTF8
    );
    assert_eq!(allowed.denied_calls(), 0);
    assert_eq!(allowed.commands().len(), 0);
    assert_eq!(
        allowed.emit_command_bytes("move 1 2".as_bytes()),
        EMIT_COMMAND_OK
    );
    assert_eq!(
        allowed.emit_command_bytes("undo".as_bytes()),
        EMIT_COMMAND_OK
    );
    assert_eq!(
        allowed.commands(),
        ["move 1 2".to_owned(), "undo".to_owned()]
    );
    assert_eq!(allowed.denied_calls(), 0);
}

#[test]
fn host_state_command_queue_cap() {
    let mut host = HostState::new(&[PluginCapability::Commands]);
    for index in 0..MAX_COMMANDS_PER_TICK {
        let command = format!("cmd-{index}");
        assert_eq!(host.emit_command_bytes(command.as_bytes()), EMIT_COMMAND_OK);
    }
    assert_eq!(host.commands().len(), MAX_COMMANDS_PER_TICK);
    assert_eq!(
        host.emit_command_bytes(b"overflow"),
        EMIT_COMMAND_QUEUE_FULL
    );
    assert_eq!(host.commands().len(), MAX_COMMANDS_PER_TICK);
    assert_eq!(host.denied_calls(), 0);
    let output = host.drain(Some(42));
    assert_eq!(output.commands.len(), MAX_COMMANDS_PER_TICK);
    assert_eq!(output.commands[0], "cmd-0");
    assert_eq!(output.fuel_remaining, Some(42));
    assert_eq!(host.commands().len(), 0);
    // Capacity resets for the next tick.
    assert_eq!(host.emit_command_bytes(b"fresh"), EMIT_COMMAND_OK);
    assert_eq!(host.commands(), ["fresh".to_owned()]);
}

#[test]
fn host_state_log_caps_truncation_and_drain() {
    let mut host = HostState::new(&[PluginCapability::Log]);
    let long_ascii = "a".repeat(MAX_LOG_BYTES + 100);
    host.push_log(2, &long_ascii);
    assert_eq!(host.logs().len(), 1);
    assert_eq!(host.logs()[0].level, 2);
    assert_eq!(host.logs()[0].text.len(), MAX_LOG_BYTES);

    // Multi-byte character at the cap boundary must be truncated on a char
    // boundary, never mid-codepoint (4096 % 3 == 1 -> 4095 bytes kept).
    let mut host = HostState::new(&[]);
    let multibyte = "\u{20ac}".repeat(MAX_LOG_BYTES); // 3 bytes each
    host.push_log(1, &multibyte);
    let kept = &host.logs()[0].text;
    assert!(kept.len() <= MAX_LOG_BYTES);
    assert_eq!(kept.len(), MAX_LOG_BYTES - 1);
    assert!(kept.chars().all(|c| c == '\u{20ac}'));

    let mut host = HostState::new(&[]);
    for index in 0..(MAX_LOGS_PER_TICK + 20) {
        host.push_log(0, &format!("line-{index}"));
    }
    assert_eq!(host.logs().len(), MAX_LOGS_PER_TICK);
    assert_eq!(
        host.logs()[0],
        PluginLog {
            level: 0,
            text: "line-0".to_owned()
        }
    );

    let mut host = HostState::new(&[PluginCapability::Log]);
    host.set_tick(7);
    assert_eq!(host.tick(), 7);
    host.push_log(3, "hello");
    host.note_denied();
    let output = host.drain(None);
    assert_eq!(output.tick, 7);
    assert_eq!(
        output.logs,
        vec![PluginLog {
            level: 3,
            text: "hello".to_owned()
        }]
    );
    assert_eq!(output.denied_calls, 1);
    assert_eq!(output.fuel_remaining, None);
    assert_eq!(host.logs().len(), 0);
    assert_eq!(host.denied_calls(), 0);
    assert_eq!(host.tick(), 7);
}
