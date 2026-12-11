# ADR 0014 — Networking transport: custom UDP datagram transport in `dabi_net` (Tier 3) as the native primary, QUIC/WebTransport as a future option behind the same seam

Status: **PROPOSED** (2026-12-11, N5 probe evidence in
`docs/research/networking-probe.md`: crates.io census, std-UDP loopback
Probe A, deterministic packet-simulator Probe B, quinn loopback Probe C PASS,
renet/lightyear/naia/matchbox source skim). Not accepted yet — a lead
decision is required before any `dabi_net` code lands.
Scope/gates: spec §8 line 301 (authoritative server, versioned wire schema,
bounded packet decoding, auth/session, replay/sequence protection, rate
limits; UDP/QUIC native + WebTransport/WebSocket browser paths evaluated;
snapshot/delta replication, interpolation/prediction/reconciliation/lag
compensation; rollback opt-in; headless dedicated server omits
graphics/audio/AI deps; never trust client authority), §13 Phase 8 gate
line 444 (8-client automated simulation, 150 ms RTT / 2% loss, stated
divergence/latency metrics), §13 line 457 (`samples/arena_mp` eight-player
authoritative arena).
Prior ADRs: 0001 (tier DAG — `dabi_net` is Tier 3 in `ARCHITECTURE.md`),
0002 (own `dabi_ecs`, not Bevy ECS), 0013 (web target cooked-content
profile — browser networking must fit the same shell constraints).

## Context

- **Zero-dependency std UDP is loopback-viable, with one sharp edge**
  (Probe A, research §2): concurrent-drain one-way 1000/1000 lossless,
  in-order, 0 payload errors; but burst-send-then-drain delivered only
  221/1000 (first 221, in order) — default receive-buffer accounting drops
  the excess. The transport must poll/drain every tick. RTT ping-pong:
  100/100 samples, avg 14 µs (timer-quantised floor on this host).
- **The packet-simulator design is validated with numbers** (Probe B,
  research §3): seeded xorshift32 + simulated-time priority queue, 10k
  packets at 100 Hz, 75 ms one-way, 2% loss, ±20 ms jitter → lost 191–212
  (σ≈14 expected), delay 55–95 ms, mean 75.06–75.24 ms, MAE ≈10.2 ms,
  determinism verified (same seed → identical stats). Reorder events ≈33%
  of delivered packets at these parameters — stale-packet dropping by
  seq/tick is a correctness requirement, not polish.
- **QUIC works here but costs a runtime** (Probe C, research §4): quinn
  0.11.12 + rcgen 0.14.12 self-signed loopback echo PASS (7 ms in-app;
  23.7 s release compile+run, 19.6 s fetch). Default features pull tokio
  (`runtime-tokio`), `ring` 0.17.14 (cc-built), `rustls-platform-verifier`.
  `aws-lc-rs` is opt-in only and was not used. This proves feasibility, not
  datagram-mode behaviour under loss, and not any browser path.
- **Framework candidates split three ways** (research §5):
  - *renet 2.0.1* — alive, tiny core (bytes/log/octets), transport-customisable
    channels with ReliableOrdered/ReliableUnordered/Unreliable semantics,
    fragmentation, optional netcode auth/encryption. No replication, no
    claimed wasm support. NOT PROBED (compile/runtime).
  - *lightyear 0.31.0* — complete Bevy replication stack (transport /
    netcode connection / messages / replication / prediction / interpolation /
    inputs; wasm-via-WebTransport stated), MSRV 1.97.1, actively maintained —
    but its top crate mandates `bevy_app` + `bevy_ecs 0.20` and replicates a
    Bevy World through Bevy plugin schedules. Dabi's Tier-1 `dabi_ecs` is its
    own archetype ECS (ADR-0002); lightyear replication cannot sit on it
    without a parallel Bevy World or a fork.
  - *naia 0.25.0* — ECS-agnostic replication core (any `Copy+Eq+Hash` entity),
    native UDP + browser WebRTC stated, but low recent activity
    (server recent downloads 864) and derive/protocol machinery.
  - *matchbox_socket 0.15.0* is WebRTC peer-to-peer full-mesh + signalling,
    not a client-server/authoritative framework. *webrtc 0.21.3* is a heavy
    full stack. *turbulence 0.4.0* is stale (2022). `web-transport-quinn`
    0.14.0 (skim only) is the plausible server side of a future WebTransport
    browser path.
- **Dabi's engine loop today is synchronous** (`dabi_jobs` std-thread pool,
  `pollster::block_on` in platform setup per ADR-0013). No tokio runtime
  exists in the workspace; introducing one for networking would be an
  engine-wide async decision, not a crate-local one. The headless server
  (below) must stay free of render/platform deps, which also argues against
  dragging platform-verifier/crypto stacks into the minimal server binary
  before they are needed.

## Decision (PROPOSED)

### 1. Native primary transport: custom UDP datagram transport in `dabi_net` (Tier 3) over `std`

`dabi_net` implements a poll-driven datagram transport on a non-blocking
`std::net::UdpSocket`, driven from the engine tick (like renet's
`update(Duration)` shape, research §5.1):

- **Wire header (versioned, bounded decode):** magic + schema version,
  per-session sequence `u32`, ack `u32` + ack bitfield `u32`, session
  token `u32` (assigned at connect, see Decision 3), message/channel id
  `u8`, payload. A hard per-packet bound (slice constant, ≤1200 B class —
  final value set in the slice with MTU reasoning) and a hard per-message
  bound; every decoder path is total: truncated/oversized/bad-magic/
  bad-version/wrong-session packets are dropped and counted, never
  `unwrap`ped (AGENTS.md: `thiserror` in libraries).
- **Sequence/replay protection:** monotonic per-direction seq; receiver
  drops seq ≤ last-acked-window stale packets (the Probe B reorder reality)
  and duplicates; server tick in the snapshot payload governs application,
  not arrival order.
- **Channels:** unreliable-sequenced (snapshots/transforms — newest-wins)
  plus at least one reliable-ordered lane for spawn/despawn/chat-class
  messages (ack + resend within the transport, bounded memory per channel
  in the renet style). Fragmentation only if the slice proves a message
  class needs >MTU; otherwise oversize messages are rejected loud.
- **Rate limits:** per-client packet/byte budgets enforced server-side;
  excess is dropped + counted, connection eventually closed by policy
  (specific numbers are slice settings, not claimed here).
- **Drain rule (from Probe A evidence):** the socket is drained to
  `WouldBlock` every tick before tick logic consumes packets; tests must
  never blast-then-read.

This is deliberately *not* encryption: the native slice-1 transport is
plaintext UDP on trusted networks (loopback/LAN/dev), with the session
token providing accidental-cross-talk rejection only. Shipping encrypted
play is gated on Decision 4 — recorded honestly, not implied.

### 2. Transport seam: internal `Transport` trait, QUIC as future option

All replication/gameplay code talks to packet send/recv + connect/poll
operations, never to `UdpSocket` directly. Future implementations behind
the same seam, in order of expected need:

1. **QUIC via quinn** (0.11.x pinned at slice time) for encrypted native
   connections and reliable streams — Probe C proves it builds/runs here;
   adopted when (a) an async runtime decision exists for the engine or the
   server hosts quinn on its own runtime thread, and (b) datagram-mode
   behaviour under simulated loss is probed (NOT VERIFIED today).
2. **Browser:** wasm client transport over WebSocket first (widest
   compatibility) or WebTransport where available, server side via
   `web-transport-quinn` 0.14.0-class endpoint (§5.7, NOT PROBED) — inside
   the ADR-0013 cooked-content web shell constraints. No browser claim is
   made for slice 1.

UDP-custom is primary because it is the only option today that needs zero
new runtime/crypto dependencies, fits the synchronous tick loop and the
minimal headless server, is deterministically testable through PacketSim,
and matches the Tribes-style datagram model that naia/lightyear also build
their unreliable lanes on. Probe C passing does not overturn those
constraints; it de-risks the future QUIC step.

### 3. Auth/session sketch (requirements, not final crypto design)

- Connect handshake: client sends hello (protocol/schema version);
  server replies a fresh per-session token + server tick epoch, or rejects
  (version mismatch / full / rate-limited) with a typed reason. No
  client-supplied identity is trusted; the server assigns the client id.
- Session token rotates per connection and is required on every packet
  after handshake; replayed/stale-session packets are dropped + counted.
- Real authentication/encryption (account auth, encrypted sessions) is a
  named later decision reusing established mechanisms — netcode-style
  connect tokens (renet_netcode/renetcode, research §5.1) or QUIC/TLS
  (Decision 2) — **never homemade cryptography** (spec §12.3).
- The server is authoritative: client packets carry *inputs and requests*
  only; server-owned state (entity lifetime, positions of server-owned
  entities, inventory, scoring) is never set from client data. Delegated
  authority, if ever added, is an explicit server grant (naia model,
  research §5.3), not a default.

### 4. Packet simulation: deterministic, seeded, in-process (CI-native)

`PacketSim` wraps a transport endpoint pair in simulated time (Probe B
design, research §3): seeded xorshift32 (handwritten, no `rand` dep),
configurable one-way delay / loss % / jitter range, priority queue by
`deliver_at`, no wall clock or sleeping. Ship-state requirements:

- Same seed ⇒ bit-identical delivered/lost/reordered/delay statistics
  (Probe B determinism property) — asserted in tests.
- Phase-8-gate config preset: 75 ms one-way (150 ms RTT), 2% loss,
  ±20 ms jitter at 100 Hz simulated packet rate; expected ranges from
  Probe B (loss 191–212/10000 across probed seeds; delay mean ∈ [74,76] ms;
  MAE ∈ [9,11] ms; 55–95 ms min/max) become the assertion bands, tightened
  per-seed once the shipped sim exists.
- Counters exposed for metrics: sent, delivered, lost, reordered,
  duplicate, stale-dropped, oversize-dropped, per-client byte/packet rates.

### 5. Replication model sketch (no code in this ADR)

- **Stable wire ids:** session-scoped packed ids of the server world's
  entities. `dabi_ecs::Entity::to_packed()` already packs
  `(generation << 32) | index` into `u64` (`crates/dabi_ecs/src/entity.rs:48-50`);
  generation makes stale ids fail liveness on the server, and clients treat
  unknown/stale packed ids as protocol errors (counted, dropped). Packed
  runtime ids are **not** persistent/save ids — persistence across sessions
  needs the asset/scene UUID layer (Phase 2), explicitly separate.
- **Snapshot/delta:** server sends periodic snapshots (tick `u32`, bounded
  entity count, baseline tick) over the unreliable-sequenced lane. Each
  entity record: packed id + component bitmask (`u32`, bit *i* = replicated
  component type *i* from the shared registry in fixed order) + encoded
  values for changed components since the last *acked* baseline for that
  client (delta against ack bitfield, Tribes-style). Spawn/despawn and
  reliable state travel the reliable-ordered lane.
- **Interest management:** slice-1 scope is room/zone membership (client in
  the server's arena scene or not) — one interest set, no spatial grid yet;
  bandwidth budget = max bytes/client/tick enforced by dropping to
  baseline-only snapshots, never by exceeding the budget.
- **Client side:** interpolation buffer keyed by server tick (render at
  tick − delay), prediction/reconciliation and lag compensation are Phase-8
  follow-ons on top of this sketch — the slice below does not claim them.
  Rollback (spec §8 opt-in) remains out of scope until a deterministic
  subsystem + state-hash validation exists.

### 6. Authoritative server shape: headless `dabi_server`

A Tier-6 binary (amending the Tier-6 list in `ARCHITECTURE.md` when created,
alongside `dabi_editor`/`dabi_runtime`/`dabi_cli`) that links `dabi_ecs`,
`dabi_physics`, `dabi_script`, `dabi_net` and the scene/cook data path —
and **does not link** `dabi_render`, `dabi_platform` windowing, `dabi_audio`,
or editor/AI crates (spec §8: headless dedicated server omits graphics,
audio and AI-editor dependencies). Server loop: fixed tick, drain
transports → validate inputs → step ECS/physics/script → build per-client
snapshots → send. It must run with no display/audio device and no network
beyond its listen socket; the same binary logic, driven in-process, backs
the 8-client automated simulation (Phase 8 gate) and `samples/arena_mp`.

## First slice (acceptance shape)

Create **`dabi_net`** (Tier 3, `#![forbid(unsafe_code)]`, `thiserror`):

1. `UdpTransport` per Decision 1 (non-blocking std socket, drain-every-tick,
   bounded total decoder, seq + ack bitfield, session token, counters,
   rate-limit drop policy) behind the internal transport seam (Decision 2).
2. `PacketSim` per Decision 4 wrapping two in-process endpoints
   (seeded xorshift32, simulated-time priority queue).
3. Wire codec for sequenced snapshot *envelopes* only (header + tick +
   opaque bounded payload) — full component replication (Decision 5) is the
   next slice; this slice proves transport + simulation + drop accounting.
4. **Tests (the gate):**
   - Loopback UDP exchange (concurrent drain): 1000 sequenced packets,
     assert received == sent in order, 0 payload errors (Probe A property).
   - Lossy simulated exchange: 8 simulated clients × sequenced snapshots
     through PacketSim at the 150 ms / 2% / ±20 ms preset; assert per-seed
     exact loss counts (deterministic), delay bands from Probe B, and that
     drop-detection counters (lost/reordered/stale/duplicate) account for
     every sent packet (sent == delivered +lost, no silent paths).
   - Malformed-input tests: truncated, oversized, bad-magic, bad-version,
     wrong-session, replayed-seq packets each dropped + counted, no panic.
   - Burst test documenting the Probe A failure mode (blast-then-read loses
     to socket buffers) expressed as a *paced/drained* sender assertion, so
     the drain rule is regression-pinned.
5. Workspace gate green: `cargo fmt --all -- --check`,
   `cargo clippy --workspace --all-targets --locked -- -D warnings`,
   `cargo test --workspace --locked` (exact pins for any new dep — slice 1
   targets **zero new dependencies**).

Explicitly out of slice 1: encryption, QUIC transport, browser transport,
component-level delta encoding, prediction/reconciliation, rollback,
lobby/relay beyond connect/reject, NAT anything (research §6 NOT VERIFIED
list stands until each item earns its own probe).

## Alternatives considered

- **quinn/QUIC as the slice-1 primary:** Probe C passes cleanly (7 ms echo,
  23.7 s build), and QUIC would bring encryption + congestion control for
  free. Rejected *for slice 1*, not forever: it forces a tokio runtime +
  ring + platform-verifier into the engine and the minimal headless server
  before any engine async-runtime decision exists; its natural stream API
  mismatches newest-wins snapshot datagrams (datagram mode is NOT VERIFIED
  under loss/tick load); and the browser path cannot use native quinn
  sockets from wasm anyway, so the transport seam is needed regardless.
  Revisit trigger: encrypted-session requirement becomes slice-critical, or
  an engine async-runtime ADR lands.
- **Adopt renet 2.0.1 core (+ optionally renet_netcode) as `dabi_net`'s
  engine:** tiny deps, poll-shaped API, proven channel semantics — the
  strongest adopt-don't-build candidate. Deferred, not rejected: slice 1's
  own transport is small enough to build to the same semantics while owning
  the wire format (versioned schema is a spec §8 requirement), and renet
  runtime was NOT PROBED here. Revisit trigger: reliable-lane
  fragmentation/resend work grows beyond the slice estimate, or netcode
  connect-token auth is adopted (Decision 3 later step) — then renet_core/
  renetcode become the adopt target behind the same seam.
- **Adopt lightyear 0.31.0 as the replication layer:** rejected for Dabi's
  own ECS (mandatory `bevy_app`/`bevy_ecs 0.20`, Bevy-World replication,
  plugin-schedule API; research §5.2). Its prediction/interpolation/input
  designs remain reading reference. Revisit only if Dabi ever adopts Bevy
  (contrary to ADR-0002) or a bevy-free transport subcrate review succeeds.
- **naia 0.25.0 replication core:** ECS-agnostic on paper (fits
  `dabi_ecs::Entity`), but low recent activity and a derive/protocol stack
  to learn for a slice that needs only sequenced envelopes. Named plan-B if
  Decision 5's hand-rolled delta layer outgrows its sketch.
- **matchbox_socket / webrtc for native+server:** wrong shape (peer mesh)
  or wrong weight (full WebRTC stack) for an authoritative dedicated
  server; either remains a possible *browser-only* transport later.
- **turbulence:** stale since 2022; superseded by renet in the same niche.

## Consequences / deferred

- Slice 1 ships plaintext loopback/LAN-grade UDP with session-token
  cross-talk rejection only — **no confidentiality, no account auth** —
  until the Decision 3 later step lands. This is stated in the crate docs,
  not hidden.
- The wire format is ours: versioning/migration discipline (schema version
  field, reject-on-mismatch) is a permanent maintenance duty the QUIC/renet
  options would have outsourced.
- Congestion behaviour of the custom transport on real WANs, NAT traversal,
  and browser transports remain **NOT VERIFIED** (research §6) — each needs
  its own probe before any claim; the Phase 8 gate's 150 ms/2% simulation
  runs through PacketSim in-process (deterministic CI), with real-socket
  loopback as the secondary check.
- `dabi_server` creation amends the Tier-6 crate list in `ARCHITECTURE.md`
  at slice time; this ADR records the intent, the architecture doc is
  updated by the slice that creates the crate (no empty crates, AGENTS.md).
- renet/lightyear runtime behaviour stays NOT PROBED until a revisit
  trigger fires; this ADR must not be cited as runtime evidence for either.
