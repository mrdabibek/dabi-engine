# ADR 0017 — QUIC (quinn): keep custom UDP primary now; QUIC behind the `Transport` seam as the named encrypted/browser future, with explicit flip triggers

Status: **PROPOSED** (2026-12-12). Amends ADR-0014 Decision 2; does
not supersede ADR-0014 (which remains PROPOSED overall — a lead
decision on both files is required). Numbering evidence:
`ls docs/adr/` on 2026-12-12 showed 0001–0015 plus this session's new
0016, so 0017 is the next free number at write time.
Scope/gates: master spec §8 line 301 (authoritative server, versioned
wire schema, bounded decoding, auth/session, replay/sequence
protection, rate limits; UDP/QUIC native + WebTransport/WebSocket
browser paths evaluated; snapshot/delta, interpolation/prediction/
reconciliation; headless server omits graphics/audio/AI deps; never
trust client authority), §13 Phase 8 gate line 444 (8-client sim,
150 ms RTT / 2% loss), line 457 (`samples/arena_mp`).
Prior ADRs: 0014 (custom UDP primary, `Transport` seam, QUIC future
option, PacketSim receipts), 0001 (dependency policy: pin stable
after verifying, license record), 0010/0013 (wasm constraints).

## Context

### Current state, verified from code (2026-12-12)

All claims below are from `crates/dabi_net/src/{lib,codec,reliable,transport}.rs`
(the lib docs state the same limits), read this session:

- **Wire/codec**: 20-byte versioned envelope (`PROTOCOL_VERSION = 1`),
  `MAX_PAYLOAD = 1200` B, `MAX_PACKET_LEN = 1220` B, bounded *total*
  decoder (truncated/oversized/bad-magic/bad-version/wrong-session
  dropped + counted, never `unwrap`ped), wrapping `u32` seq arithmetic.
  Payloads over the bound are rejected loud — **no fragmentation**.
- **Reliable lane** (`ReliableChannel`): reliable-*ordered* delivery —
  contiguous ack (highest in-order delivered seq) + 31 ack bits,
  piggybacked acks plus immediate ack-only packets, in-order delivery
  with reorder buffering, duplicate/stale dropping + counters,
  retransmit of unacked payloads after fixed `RTO_MS = 100`
  (caller-supplied tick time; note RTO < 150 ms sim RTT ⇒ spurious
  retransmits in the Phase-8 preset, harmless by dedup).
  Unreliable lane is newest-wins (stale seq dropped). **No congestion
  control**; unacked/reorder maps are bounded only by caller pacing
  (documented v1 limits, not hidden).
- **Simulation**: `PacketSim` — seeded xorshift32, simulated time, no
  wall clock/sleeps, Phase-8 preset (75 ms one-way, ±20 ms jitter,
  2% loss); `ReliableChannel<PacketSim<UdpTransport>>` is the intended
  stack and its loopback+sim E2E behaviour is test-verified in-crate.
  Drain-every-tick rule (burst-then-read loses datagrams to socket
  buffers even on loopback — ADR-0014 Probe A).
- **Snapshot/delta codec**: v1 full snapshots (48 B/entity) + delta-
  against-baseline encoding with forced-full resync; bounded decode.
- **Security — there is none, honestly labelled**: plaintext UDP for
  trusted networks (loopback/LAN/dev) only. The `u32` link session id
  rejects accidental cross-talk. The opt-in `SessionToken` is an
  *admission gate only*: a plaintext shared secret carried in the
  `Hello` payload, compared once at hello time per endpoint address
  (XOR-accumulate, no early exit on content; loop bound still depends
  on presented length), then never re-checked and not bound to the
  session afterwards — UDP source spoofing bypasses it, and anyone
  observing traffic learns the secret. `Debug` redacts it; `as_bytes`
  exposes it for the hello by design. Open (no gate) by default.
  The crate docs say verbatim: "neither is authentication or
  encryption". No TLS/QUIC/crypto dependency exists anywhere in the
  workspace (`Cargo.toml` / `crates/*/Cargo.toml` grep for
  rustls/quinn/openssl on 2026-12-12: no matches).
- **Real-WAN behaviour is NOT VERIFIED**; loopback + simulated-time
  behaviour is test-verified (crate docs). ADR-0014 Probe C already
  proved quinn loopback echo feasible (quinn 0.11.12 + rcgen
  self-signed, 2026-12-11 evidence) but explicitly did *not* verify
  datagram-mode behaviour under loss — that gap stands.

### QUIC facts, verified online (accessed 2026-12-12)

- **quinn**: crates.io API — `quinn` max stable **0.11.12**
  (published 2026-09-14), license **MIT OR Apache-2.0**, MSRV 1.85.
  Default features: `log`, `platform-verifier`, `runtime-tokio`,
  `rustls-ring`, `bloom`. Dependencies endpoint for 0.11.12 includes
  `tokio ^1.28.1`, `rustls ^0.23.5`, `quinn-proto ^0.11.18`,
  `quinn-udp ^0.5` — i.e. adopting quinn-default means adopting an
  async runtime + a TLS stack + a crypto provider in one step.
  (`cargo search quinn` locally 2026-12-12 agrees: 0.11.12 stable.)
- **rustls** (the TLS layer under quinn): crates.io API — max stable
  **0.23.49** (published 2026-12-11), license **Apache-2.0 OR ISC OR
  MIT**, MSRV 1.71. Provider choice is now an explicit decision:
  rustls 0.23.49's own default features select `aws_lc_rs`, while
  quinn's `rustls-ring` feature selects the `ring` provider. Dabi
  must pin provider + versions deliberately (`=`, per ADR-0001) and
  record licenses; "just add quinn" silently adds a crypto provider.
- **Datagrams exist and fit the snapshot shape**: quinn 0.11.12
  `Connection` (docs.rs, fetched 2026-12-12) provides
  `send_datagram` / `read_datagram` / `max_datagram_size` /
  `datagram_send_buffer_space`. Docs: datagrams "may be lost or
  delivered out of order, and data must both fit inside a single QUIC
  packet and be smaller than the maximum dictated by the peer";
  `max_datagram_size` returns `None` when unsupported/disabled and is
  "a little over a kilobyte at minimum" when the peer's limit is
  large. `send_datagram` may discard oldest queued datagrams to make
  space (aligned with newest-wins snapshots in principle);
  `send_datagram_wait` instead backpressures and prioritises *old*
  datagrams — the wrong default for snapshots. QUIC streams, by
  contrast, are ordered/reliable/flow-controlled (docs.rs + WebTransport
  README) — a natural home for the reliable-ordered lane. Datagram
  behaviour under loss/tick-rate load in *Dabi's* tick loop remains
  **NOT VERIFIED** until probed (trigger T4 below).
- **0-RTT**: quinn 0.11.12 `Connecting::into_0rtt` (docs.rs fetched
  2026-12-12) allows sending before handshake completion "at the cost
  of weakened cryptographic security"; docs warn 0-RTT data "is
  vulnerable to replay attacks, and should therefore never invoke
  non-idempotent operations", server may reject it, and 0.5-RTT must
  not carry data relying on client authentication. Reconnect-latency
  benefit for snapshots is real but replay risk makes 0-RTT a
  per-message-class decision, never a blanket transport flag.
- **Browser**: native quinn needs UDP sockets + an async runtime; a
  browser `wasm32` client cannot open UDP sockets. The browser path
  is the WebTransport API over HTTP/3/QUIC: MDN (accessed 2026-12-12)
  marks WebTransport and `WebTransportDatagramDuplexStream` as
  **Baseline 2026, "since March 2026, this feature works across the
  latest devices and browser versions"**, secure-context only, with
  datagrams explicitly described for "regular game state updates
  where each message supersedes the last". Rust side (crates.io API,
  accessed 2026-12-12): `web-transport` **0.14.1** (MIT OR Apache-2.0,
  2026-11-23) platform-selects `web-transport-quinn` **0.14.0**
  (native) vs `web-transport-wasm` (browser). None of this is probed
  in Dabi's ADR-0013 shell/headless Chromium yet.
- **Android**: quinn-over-UDP on Android is plausible (tokio + UDP)
  but is **UNVERIFIED in Dabi** — no claim is made here; an AVD/device
  probe is required before any Android QUIC statement (same evidence
  bar as ADR-0015's targets).
- Engine loop fit: Dabi's tick loop is synchronous (`dabi_jobs` pool;
  ADR-0014 Context). quinn's default `runtime-tokio` feature would
  introduce the workspace's first async runtime. Hosting quinn on a
  dedicated runtime thread behind the `Transport` seam is plausible
  but unprobed — it is a design decision, not a drop-in.

## Decision (PROPOSED)

**Keep custom UDP as the primary transport now. QUIC (quinn) stays a
named future implementation behind the existing `Transport` seam**
(ADR-0014 Decision 2), adopted slice-by-slice when the triggers below
fire — not now, and not never.

1. **Now**: `dabi_net` slice work continues on std UDP +
   `ReliableChannel` + `PacketSim` + snapshot/delta (ADR-0014 slice
   1 shape and gate). The plaintext/trusted-network limitation and
   the admission-only nature of `SessionToken` stay stated in crate
   docs and in any user-facing multiplayer copy. No TLS/QUIC/tokio
   dependency enters the workspace, the minimal headless server, or
   the wasm/Android builds under this ADR.
2. **Seam discipline (already partly true, now normative)**: all
   replication/gameplay code talks only to `Transport`
   send/recv/poll + connect operations. `ReliableChannel` and the
   snapshot codecs must remain transport-agnostic (they already sit
   over any `Transport` honouring explicit seq/ack fields — verified
   in crate docs). Any future change that hard-codes `UdpTransport`
   assumptions into replication code violates this ADR.
3. **When QUIC is adopted, the mapping is**: snapshots →
   `send_datagram` (newest-wins; never `send_datagram_wait`);
   reliable-ordered lane → one QUIC stream (or retained
   `ReliableChannel` over datagrams — chosen by the T4 probe, not
   assumed); admission/auth → TLS client authentication + cert
   verification (platform-verifier or pinned roots), *replacing*
   `SessionToken` for encrypted sessions (`SessionToken` may remain
   as a pre-TLS cross-talk filter only if labelled as such);
   0-RTT **off by default**, enable per message class only for
   idempotent/replay-safe requests with a written rationale
   (docs.rs replay warning is the requirement source).

### Adoption triggers (flip conditions — what must be true)

QUIC adoption slice starts only when **T1 or T2 fires**, and T3+T4
probes pass, and the supply-chain step is done:

- **T1 — Encrypted/authenticated sessions become slice-critical**
  (public/WAN play, account auth, anti-spoofing requirement).
  `SessionToken` is code-verified insufficient for this (plaintext,
  hello-only, spoofable) — staying on raw UDP past T1 without an
  alternative crypto design (ADR-0014 Decision 3: established
  mechanisms only, never homemade crypto) is not permitted by this ADR.
- **T2 — Browser multiplayer client becomes a slice goal** via
  WebTransport (MDN Baseline-2026 status makes this newly credible;
  still requires a Dabi headless-Chromium/WebTransport probe inside
  the ADR-0013 shell before any claim).
- **T3 — Runtime hosting proven**: quinn runs behind `Transport` on
  its own runtime thread (or an engine-wide async-runtime ADR lands)
  without stalling/bypassing the synchronous tick loop; measured,
  not asserted.
- **T4 — Datagram-under-loss probe passes**: quinn datagrams driven
  through the Phase-8 preset (150 ms RTT / 2% loss / ±20 ms jitter)
  asserting snapshot freshness (newest-wins, stale-drop, counters
  account for every send) at Dabi tick rates. This closes ADR-0014
  Probe C's explicit gap.
- **Supply chain**: quinn + rustls + provider (`ring` vs `aws-lc-rs`)
  chosen explicitly, exact-pinned (`=`), licenses recorded
  (quinn MIT OR Apache-2.0; rustls Apache-2.0 OR ISC OR MIT as of
  0.23.49), `cargo` audit clean — per ADR-0001.

Until then QUIC is **deferred, not rejected**: ADR-0014 Probe C
feasibility + the API facts above mean the flip is a probe-and-pin
exercise when triggered, not new research.

## Alternatives considered

- **Adopt quinn as primary now:** rejected. It forces tokio + rustls
  + a crypto provider + platform-verifier into the engine and the
  minimal headless server before any encrypted-session requirement
  exists; its stream-first API still needs the datagram probe (T4);
  and the browser cannot use native quinn sockets anyway, so the
  `Transport` seam is required regardless. Encryption "for free"
  still needs cert/identity policy Dabi has not designed (T1).
- **Never QUIC — extend custom UDP with homegrown encryption:**
  rejected. Spec §12.3 / ADR-0014 Decision 3: never homemade
  cryptography. A future encrypted transport is quinn/TLS (or
  renet-netcode-class connect tokens for admission only) behind the
  same seam — decided then, with the provider pin above.
- **WebTransport-only browser path + UDP native forever (no native
  QUIC):** viable shape and in fact the expected end-state *if* T2
  fires before T1; recorded here so a browser-first flip does not
  force a native-quinn commitment. Server side would be
  `web-transport-quinn` behind the same seam (unprobed).
- **renet/lightyear as the QUIC-era stack:** unchanged from ADR-0014
  Alternatives (renet deferred with its own triggers; lightyear
  rejected for Dabi's own ECS per ADR-0002). This ADR does not
  reopen them.

## Consequences / deferred

- Shipped multiplayer remains **plaintext, LAN/dev-grade** until a
  T1/T2 flip lands — a permanent doc/UI honesty duty (already in
  `dabi_net` crate docs), not a temporary embarrassment to hide.
  `SessionToken`-gated servers must never be described as
  "authenticated" or "secure".
- Dabi owns wire-format versioning/migration and the fixed-RTO,
  no-congestion-control, no-fragmentation limits until/unless QUIC
  (congestion control, streams, TLS) replaces parts of that duty.
  Congestion behaviour on real WANs remains NOT VERIFIED for the
  custom transport; PacketSim determinism is the CI evidence.
- When T1/T2 fires, expect a superseding/amending ADR with probe
  evidence (T3/T4 numbers, provider pin, cert policy) before any
  quinn dependency lands — this ADR is the trigger checklist, not
  the adoption approval.
- Performance claims for either transport on snapshot traffic are
  **UNMEASURED** in Dabi (no benchmark run for this ADR); per-packet
  QUIC crypto/header overhead vs raw UDP must be measured by the
  T4 probe slice, not quoted from general QUIC literature.

## Sources (accessed 2026-12-12)

- crates.io API `https://crates.io/api/v1/crates/quinn` (0.11.12
  stable max, MIT OR Apache-2.0, MSRV 1.85, default features) and
  `https://crates.io/api/v1/crates/quinn/0.11.12/dependencies`
  (tokio/rustls/quinn-proto/quinn-udp requirements);
  `cargo search quinn` run locally 2026-12-12.
- crates.io API `https://crates.io/api/v1/crates/rustls` (0.23.49
  stable max, Apache-2.0 OR ISC OR MIT, published 2026-12-11,
  default `aws_lc_rs` feature vs quinn `rustls-ring`).
- crates.io API `https://crates.io/api/v1/crates/web-transport`
  (0.14.1 stable) and `.../web-transport-quinn` (0.14.0 stable),
  both MIT OR Apache-2.0, 2026-11-23.
- docs.rs `https://docs.rs/quinn/0.11.12/quinn/struct.Connection.html`
  (datagram API + drop/queue semantics) and
  `https://docs.rs/quinn/0.11.12/quinn/struct.Connecting.html`
  (`into_0rtt` replay warnings), fetched 2026-12-12.
- MDN `https://developer.mozilla.org/en-US/docs/Web/API/WebTransport_API`
  and `.../WebTransportDatagramDuplexStream` (Baseline 2026, March
  2026, secure context, datagram use-case wording), accessed
  2026-12-12.
- Local files read 2026-12-12: master spec §8/§13,
  `docs/adr/0014-networking-transport.md` (incl. Probe C summary),
  `docs/adr/0001-tech-stack.md`, `docs/adr/0013-web-target.md`,
  `crates/dabi_net/src/lib.rs`, `codec.rs` constants via grep,
  `reliable.rs` header/RTO, `transport.rs` `SessionToken` docs,
  workspace `Cargo.toml` (no TLS deps; grep evidence above).

## Follow-up slices

1. **Datagram probe design note (docs-only):** T4 probe plan —
   quinn datagrams + streams through PacketSim-equivalent loss at
   the Phase-8 preset, freshness assertions, overhead measurement
   vs raw UDP loopback. No workspace dependency yet.
2. **Transport-seam audit (code-reading, then tiny fixes if needed):**
   confirm no replication code bypasses `Transport`; pin the
   `ReliableChannel`-over-any-transport contract with a conformance
   test using `FakeTransport` (already in-crate).
3. **T3 hosting spike (throwaway or feature-gated probe crate only
   when T1/T2 is near):** dedicated-runtime-thread quinn endpoint
   behind `Transport`; tick-loop latency measured; discard or
   promote by evidence.
4. **T2 browser probe (only when browser MP is a slice goal):**
   WebTransport in headless Chromium inside the ADR-0013 shell +
   `web-transport-wasm` client / `web-transport-quinn` server echo;
   Safari/Firefox matrix recorded honestly.
5. **Adoption ADR + slice (only when T1/T2 + T3/T4 + supply chain
   all green):** exact quinn/rustls/provider pins, cert policy,
   0-RTT per-class rationale, dual-transport conformance suite;
   amend ADR-0014/this ADR status with evidence.
