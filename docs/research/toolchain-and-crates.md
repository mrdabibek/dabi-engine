# Research log — Toolchain and crates (Phase 0)

Retrieval date for every external claim: **2026-12-11** (unless stated).
Rule: no fabricated versions; anything not actually fetched/probed is marked
NOT VERIFIED. Local evidence was cheaply re-checked by this agent on
2026-12-11 (`uname`, `rustc`/`cargo --version`, `nproc`, `free -h`,
`Cargo.lock` grep, crates.io API).

## Summary table

| # | Claim | Source (URL) | Version | Compatibility evidence | Decision |
|---|---|---|---|---|---|
| 1 | Rust edition 2024 exists; release 1.85.0, RFC 3501 | https://doc.rust-lang.org/edition-guide/rust-2024/index.html — **fetched OK** 2026-12-11 (page returned the Rust 2024 chapter with RFC/release-version table) | Edition 2024 (release 1.85.0 per page) | Lead probe: edition 2024 compiled on rustc 1.100.1; root `Cargo.toml` uses edition 2024 + resolver 3 | Adopt edition 2024 (ADR 0001) |
| 2 | glam is a SIMD linear-algebra library; column-major, column-vector; `rh` camera (Y-up); serde-consistent; MSRV 1.85.0 | https://docs.rs/glam/0.34.3/glam/ — **fetched OK** 2026-12-11 (full crate docs returned) | 0.34.3 | crates.io API version object fetched 2026-12-11: edition 2024, rust_version 1.85.0, licence MIT OR Apache-2.0, features incl. `serde`; local `Cargo.lock` pins 0.34.3 | Adopt glam 0.34.3 behind own `dabi_math` types |
| 3 | glam 0.34.3 is the current stable crates.io version | https://crates.io/api/v1/crates/glam/0.34.3 and `/api/v1/crates/glam` — **fetched OK** 2026-12-11 | 0.34.3 (`max_stable_version`/`newest_version` re-checked) | Matches `Cargo.lock` | Pin 0.34.3 |
| 4 | thiserror derives `std::error::Error`; does not appear in public API | https://docs.rs/thiserror/2.0.21/thiserror/ — **fetched OK** 2026-12-11 | 2.0.21 | crates.io API re-check: max stable 2.0.21; `Cargo.lock` pins 2.0.21; stub warnings only (lead audit) | Adopt for library errors (spec §4) |
| 5 | Criterion is a statistics-driven micro-benchmarking library | https://docs.rs/criterion/0.8.2/criterion/ — **fetched OK** 2026-12-11 | 0.8.2 | crates.io API re-check: max stable 0.8.2; `Cargo.lock` pins 0.8.2; bench target declared in `dabi_ecs` | Adopt for ECS 100k gate (results not yet recorded) |
| 6 | serde 1.0.230 is current stable | https://crates.io/api/v1/crates/serde — **fetched OK** via API re-check 2026-12-11 (max stable 1.0.230); **`Cargo.lock` pins 1.0.230**; docs.rs serde page **NOT fetched** in this pass | 1.0.230 | Version verified; API compatibility **NOT VERIFIED** beyond pin (no consumer yet) | Pin in workspace; exercise later |
| 7 | Host toolchain | Local: `rustc 1.100.1`, `cargo 1.100.1`, kernel 7.3.6-arch1-1 x86_64, 16 cores, 15 GiB | — | Re-run locally 2026-12-11 by this agent; matches lead audit | Baseline for all Phase-0 gates |
| 8 | wgpu+winit, egui, rapier, mlua/Luau, cpal compatibility/versions | — | — | **NOT VERIFIED — not probed, no version claimed** | CANDIDATE-PLANNED (ADR 0001); probe before any dependency |

## Notes

- glam docs detail relied on: `Vec3` default 3D vector, `Vec3A`/`Mat3A`
  16-byte-aligned SIMD variants, column-major storage, angles in radians,
  `camera::rh` for right-handed Y-up view space, optional `serde` feature
  with SIMD/scalar-identical serialization.
- Edition-guide fetch returned the chapter landing page (RFC 3501, release
  1.85.0); deeper per-change pages were **not** fetched — NOT VERIFIED beyond
  the landing-page claim.
- Crates.io API crate-level `license` field returned null in this agent's
  re-check for all four crates; glam's *version* object did carry
  `MIT OR Apache-2.0`. Licence claims for serde/thiserror/criterion are
  therefore **NOT VERIFIED** in this pass (not needed for Phase-0 decisions).
- `anyhow` version/compatibility: **NOT VERIFIED** — not fetched/probed; the
  binaries-only rule is policy (spec §4), no binary exists yet.
