//! Integration test: headless enumeration must never panic and must
//! return `Ok` (the vector may be empty on a GPU-less CI machine).

#![forbid(unsafe_code)]

#[test]
fn enumerate_adapters_returns_ok() {
    let reports = dabi_platform::enumerate_adapters()
        .expect("enumerate_adapters must return Ok (empty is allowed without a GPU)");
    for report in &reports {
        assert!(
            !report.summary().is_empty(),
            "adapter summary must not be empty"
        );
    }
}
