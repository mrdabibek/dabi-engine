# Security Policy — Dabi Engine

Product: `dabi_engine` (pre-1.0). This policy describes what is
supported, how to report a vulnerability, and — honestly — the
security limitations of the current code. Nothing here claims
protections the code does not have.

## Supported versions

| Version | Supported |
|---|---|
| `main` branch (pre-1.0) | Yes — security fixes land here |
| Any tagged release line | No release line is designated supported yet; there are no supported-version promises before 1.0 |

## Reporting a vulnerability

> **MAINTAINER TO FILL BEFORE PUBLIC RELEASE:** no private reporting
> channel is configured in this repository as of 2026-12-12 (verified:
> `git remote -v` prints nothing, so there is no configured private
> security contact, email address, or vulnerability-reporting URL in
> this checkout). The maintainer must fill in a private channel below
> before inviting public reports. Until then, do not invent an
> address, and do not post exploit details in a public issue.

<!-- TODO(maintainer): private security contact, e.g. a dedicated
     email address or a private vulnerability-reporting URL: ______ -->

Until that placeholder is filled, contact the maintainer through
whatever private channel you already have for this project, and keep
proof-of-concept material out of public threads. When you report,
include: affected component and commit, a minimal reproduction,
expected vs. actual behaviour, and the impact you can demonstrate.

No response-time SLA is promised by this document; a timeline should
be added here together with the private channel above.

## Threat model (as implemented today)

Treat files the engine opens as untrusted data, and treat code you
build or run (including Cargo build scripts in a checkout you open)
as trusted-code execution. In scope, with current limits:

- **Asset/scene import parsers** (`crates/dabi_import/`, packs in
  `crates/dabi_assets/`): input is treated as hostile — GLB import is
  bounds-checked with checked arithmetic and is documented to have
  "no input path [that] panics or unwraps" on untrusted input
  (`crates/dabi_import/src/lib.rs`). `.dabipak` reading does strict
  structural validation of untrusted bytes before handing out
  payloads (`crates/dabi_assets/src/pack.rs`). This is a design
  goal backed by tests, not a proof: parser bugs remain the most
  likely vulnerability class, so fuzzing/regression reports against
  these parsers are especially welcome.
- **Luau scripting sandbox** (`crates/dabi_script/`): scripts run
  under an explicit stdlib allowlist (`COROUTINE | TABLE | STRING |
  MATH`; `OS`/`IO`/`DEBUG`/`PACKAGE` etc. off), with `loadstring`,
  `dofile`, `loadfile`, `print`, `getfenv`, `setfenv` set to `nil`,
  `require` resolved only against host-registered modules (never the
  host filesystem), a 64 MiB VM memory cap, and a 100 ms interrupt
  deadline per run (see the crate docs in
  `crates/dabi_script/src/lib.rs`). Honest limits: the memory cap
  counts Luau VM allocations only — host-side buffers (logs, module
  cache) are bounded by callers, not by the cap, and can grow under a
  hostile script.
- **Networking is plaintext and LAN-grade** (`crates/dabi_net/`):
  custom UDP on trusted networks only. The opt-in `SessionToken` is
  an *admission gate only* — a plaintext shared secret compared once
  at hello, keyed by endpoint address — explicitly "neither
  authentication or encryption" (crate docs; also
  `docs/adr/0017-quic-transport.md`, PROPOSED). Anyone who observes
  traffic learns the secret, and UDP source spoofing bypasses it.
  There is no TLS/QUIC/crypto dependency in the workspace today
  (ADR-0017 records the grep evidence); an encrypted transport is a
  future, trigger-gated decision behind the `Transport` seam, not a
  shipped feature. Do not expose `dabi_net` sessions to untrusted
  networks expecting confidentiality or peer authentication.
- **Content authenticity: none.** `.dabipak` payloads carry per-entry
  SHA-256 checksums, but "no encryption or signing: checksums detect
  corruption, they do not authenticate packs against a malicious
  writer" (`crates/dabi_assets/src/pack.rs`). Scene/pack files are
  therefore integrity-checked against accidental corruption, not
  authenticated. Do not treat a pack or scene file from an untrusted
  source as proven-origin content.
- **Supply chain**: dependencies are pinned and `Cargo.lock` is
  committed; gate stages run with `--locked` (`tools/gate.sh`,
  `AGENTS.md`). Vulnerability auditing (`cargo audit`) and SBOM
  generation (`cargo sbom`) exist only as opt-in, default-OFF gate
  stages (`ONLY=audit`/`ONLY=sbom`, `GATE_AUDIT=1`/`GATE_SBOM=1`) —
  the default gate does **not** audit for known advisories, and if an
  explicitly requested audit/sbom tool is missing the gate FAILs
  loudly rather than passing silently. Pinning a dependency is not a
  guarantee it is vulnerability-free; run the audit stage before any
  release.

## Out of scope

- Attacks that already require local code execution on the victim
  machine (e.g. malicious Cargo build scripts in a cloned project).
- "Bypasses" of the plaintext `SessionToken` admission gate and
  unsigned-content limits documented above — these are known,
  documented v1 limitations, not vulnerabilities, unless you can
  demonstrate impact beyond them (confidentiality loss or spoofing
  on a trusted network you were promised protection on).
- Denial of service that needs only the documented unbounded host-side
  script buffers, unless it escapes the stated caps.
