//! CLI contract tests for the standalone `xtask` binary.

#![forbid(unsafe_code)]

use std::process::Command;

fn xtask(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_xtask"))
        .args(args)
        .output()
        .expect("run xtask binary")
}

#[test]
fn help_exits_zero_and_lists_check_command() {
    for flag in ["--help", "-h"] {
        let output = xtask(&[flag]);
        assert_eq!(output.status.code(), Some(0), "flag {flag}");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(stdout.contains("Usage:"), "flag {flag}: {stdout}");
        assert!(
            stdout.contains("check-architecture"),
            "flag {flag}: {stdout}"
        );
    }
}

#[test]
fn check_architecture_help_exits_zero() {
    let output = xtask(&["check-architecture", "--help"]);
    assert_eq!(output.status.code(), Some(0));
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("check-architecture"));
}

#[test]
fn missing_command_is_usage_error() {
    let output = xtask(&[]);
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("missing command"), "{stderr}");
}

#[test]
fn unknown_command_is_usage_error() {
    let output = xtask(&["nope"]);
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("unknown command: nope"), "{stderr}");
}

#[test]
fn unexpected_argument_is_usage_error() {
    let output = xtask(&["check-architecture", "--bogus"]);
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("unexpected argument"), "{stderr}");
}
