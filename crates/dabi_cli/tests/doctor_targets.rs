//! Pure-function tests for the doctor `targets` section (Apple/mobile
//! Rust target availability): no rustup, no network, no binary —
//! every case injects a fixture installed-targets list into
//! [`doctor_target_reports`] / [`doctor_targets_check`].

use dabi_cli::{
    CheckStatus, DOCTOR_TARGETS, DoctorTargetAvailability, DoctorTargetReport,
    doctor_target_reports, doctor_target_reports_unknown, doctor_targets_check,
    parse_installed_target_names,
};

fn names(parts: &[&str]) -> Vec<String> {
    parts.iter().map(|part| (*part).to_owned()).collect()
}

fn availability_of(reports: &[DoctorTargetReport], target: &str) -> DoctorTargetAvailability {
    reports
        .iter()
        .find(|report| report.target == target)
        .unwrap_or_else(|| panic!("{target} must be reported, not omitted"))
        .availability
}

#[test]
fn all_targets_installed_reports_installed_and_ok_check() {
    let installed = names(&DOCTOR_TARGETS);
    let reports = doctor_target_reports(&installed);
    assert_eq!(reports.len(), DOCTOR_TARGETS.len());
    for report in &reports {
        assert_eq!(
            report.availability,
            DoctorTargetAvailability::Installed,
            "{}",
            report.target
        );
        assert_eq!(report.availability.label(), "INSTALLED");
    }

    let check = doctor_targets_check(Ok(&installed));
    assert_eq!(check.name, "targets");
    assert_eq!(check.status, CheckStatus::Ok, "{}", check.detail);
    assert_eq!(check.remediation, None);
    for target in DOCTOR_TARGETS {
        assert!(
            check.detail.contains(&format!("{target}=INSTALLED")),
            "{}",
            check.detail
        );
    }
}

#[test]
fn none_installed_reports_every_target_not_installed() {
    let reports = doctor_target_reports(&[]);
    assert_eq!(reports.len(), DOCTOR_TARGETS.len());
    for target in DOCTOR_TARGETS {
        assert_eq!(
            availability_of(&reports, target),
            DoctorTargetAvailability::NotInstalled,
            "{target}"
        );
    }

    let check = doctor_targets_check(Ok(&[]));
    assert_eq!(check.status, CheckStatus::Warn, "{}", check.detail);
    for target in DOCTOR_TARGETS {
        assert!(
            check.detail.contains(&format!("{target}=NOT INSTALLED")),
            "{}",
            check.detail
        );
        let remediation = check.remediation.as_deref().expect("warn remediation");
        assert!(
            remediation.contains(&format!("rustup target add {target}")),
            "{remediation}"
        );
    }
}

#[test]
fn partial_apple_missing_targets_reported_not_installed_not_omitted() {
    // The current Linux host shape: wasm + Android present, every
    // Apple target absent. Apple entries must appear as
    // NOT INSTALLED, never be omitted or faked.
    let installed = names(&["wasm32-unknown-unknown", "aarch64-linux-android"]);
    let reports = doctor_target_reports(&installed);
    assert_eq!(reports.len(), DOCTOR_TARGETS.len());
    assert_eq!(
        availability_of(&reports, "wasm32-unknown-unknown"),
        DoctorTargetAvailability::Installed
    );
    assert_eq!(
        availability_of(&reports, "aarch64-linux-android"),
        DoctorTargetAvailability::Installed
    );
    for target in [
        "aarch64-apple-ios",
        "aarch64-apple-ios-sim",
        "aarch64-apple-darwin",
        "x86_64-apple-darwin",
    ] {
        assert_eq!(
            availability_of(&reports, target),
            DoctorTargetAvailability::NotInstalled,
            "{target} must be reported NOT INSTALLED when absent"
        );
    }

    let check = doctor_targets_check(Ok(&installed));
    assert_eq!(check.status, CheckStatus::Warn, "{}", check.detail);
    assert!(
        check.detail.contains("aarch64-apple-ios=NOT INSTALLED"),
        "{}",
        check.detail
    );
    assert!(
        check.detail.contains("wasm32-unknown-unknown=INSTALLED"),
        "{}",
        check.detail
    );
    assert!(
        !check.detail.contains("aarch64-apple-ios=INSTALLED;"),
        "{}",
        check.detail
    );
    let remediation = check.remediation.expect("warn carries remediation");
    assert!(
        remediation.contains("rustup target add aarch64-apple-ios"),
        "{remediation}"
    );
    assert!(
        remediation.contains("macOS host"),
        "Apple remediation names the macOS/Xcode requirement: {remediation}"
    );
    assert!(
        !remediation.contains("rustup target add wasm32-unknown-unknown"),
        "installed targets need no remediation: {remediation}"
    );
}

#[test]
fn garbage_and_similar_names_never_match() {
    let installed = names(&[
        "garbage",
        "",
        "aarch64-apple-ios-extra",
        "aarch64-apple-io",
        "wasm32-unknown-unknown ",
    ]);
    let reports = doctor_target_reports(&installed);
    // Trailing-whitespace exact triple still counts (trimmed)...
    assert_eq!(
        availability_of(&reports, "wasm32-unknown-unknown"),
        DoctorTargetAvailability::Installed
    );
    // ...but near-miss triples do not.
    assert_eq!(
        availability_of(&reports, "aarch64-apple-ios"),
        DoctorTargetAvailability::NotInstalled
    );
    assert_eq!(reports.len(), DOCTOR_TARGETS.len());
}

#[test]
fn duplicate_installed_entries_do_not_change_report() {
    let installed = names(&[
        "wasm32-unknown-unknown",
        "wasm32-unknown-unknown",
        "aarch64-apple-ios",
        "aarch64-apple-ios",
        "aarch64-apple-ios",
        "x86_64-unknown-linux-gnu",
        "x86_64-unknown-linux-gnu",
    ]);
    let reports = doctor_target_reports(&installed);
    assert_eq!(reports.len(), DOCTOR_TARGETS.len());
    assert_eq!(
        availability_of(&reports, "wasm32-unknown-unknown"),
        DoctorTargetAvailability::Installed
    );
    assert_eq!(
        availability_of(&reports, "aarch64-apple-ios"),
        DoctorTargetAvailability::Installed
    );
    assert_eq!(
        availability_of(&reports, "aarch64-apple-darwin"),
        DoctorTargetAvailability::NotInstalled
    );
}

#[test]
fn report_order_matches_doctor_targets_and_is_complete() {
    let reports = doctor_target_reports(&[]);
    let targets: Vec<&str> = reports.iter().map(|r| r.target.as_str()).collect();
    assert_eq!(targets, DOCTOR_TARGETS.to_vec());
}

#[test]
fn failed_probe_reports_unknown_with_error_never_faked_installed() {
    let reports = doctor_target_reports_unknown();
    assert_eq!(reports.len(), DOCTOR_TARGETS.len());
    for target in DOCTOR_TARGETS {
        assert_eq!(
            availability_of(&reports, target),
            DoctorTargetAvailability::Unknown,
            "{target}"
        );
    }

    let error = "failed to run `rustup target list --installed`: No such file or directory";
    let check = doctor_targets_check(Err(error));
    assert_eq!(check.name, "targets");
    // Mirrors android-target's missing-rustup semantics: warn, not fail.
    assert_eq!(check.status, CheckStatus::Warn, "{}", check.detail);
    assert!(check.detail.contains(error), "{}", check.detail);
    for target in DOCTOR_TARGETS {
        assert!(
            check.detail.contains(&format!("{target}=UNKNOWN")),
            "{}",
            check.detail
        );
        assert!(
            !check.detail.contains(&format!("{target}=INSTALLED")),
            "probe failure must never fake INSTALLED: {}",
            check.detail
        );
    }
    let remediation = check.remediation.expect("warn carries remediation");
    assert!(remediation.contains("rustup"), "{remediation}");
}

#[test]
fn parse_installed_target_names_trims_and_deduplicates() {
    let parsed = parse_installed_target_names(
        "  aarch64-linux-android \r\n\nwasm32-unknown-unknown\n\
         aarch64-linux-android\n\tx86_64-unknown-linux-gnu\t\n",
    );
    assert_eq!(
        parsed,
        names(&[
            "aarch64-linux-android",
            "wasm32-unknown-unknown",
            "x86_64-unknown-linux-gnu",
        ])
    );
    assert_eq!(parse_installed_target_names(""), Vec::<String>::new());
    assert_eq!(
        parse_installed_target_names(" \n\t\n"),
        Vec::<String>::new()
    );
}

#[test]
fn parse_then_report_matches_rustup_output_shape() {
    // Fixture in the exact shape of `rustup target list --installed`.
    let output = "aarch64-linux-android\nwasm32-unknown-unknown\n\
                  x86_64-linux-android\nx86_64-unknown-linux-gnu\n";
    let installed = parse_installed_target_names(output);
    let check = doctor_targets_check(Ok(&installed));
    assert_eq!(check.status, CheckStatus::Warn, "{}", check.detail);
    assert!(
        check.detail.contains("wasm32-unknown-unknown=INSTALLED"),
        "{}",
        check.detail
    );
    assert!(
        check.detail.contains("aarch64-apple-ios=NOT INSTALLED"),
        "{}",
        check.detail
    );
}

#[test]
fn availability_labels_and_serialization() {
    assert_eq!(DoctorTargetAvailability::Installed.label(), "INSTALLED");
    assert_eq!(
        DoctorTargetAvailability::NotInstalled.label(),
        "NOT INSTALLED"
    );
    assert_eq!(DoctorTargetAvailability::Unknown.label(), "UNKNOWN");
    let json = serde_json::to_string(&DoctorTargetAvailability::NotInstalled)
        .expect("availability serializes");
    assert_eq!(json, "\"not_installed\"");
}
