# Networking feasibility probe — Phase 8 transport census + /tmp compile/runtime probes

Status: **RESEARCH COMPLETE (probes executed in /tmp only, no workspace code changes)**.
Date: 2026-12-11. Host: `rustc 1.100.1 (20ddd0171 2026-11-25)`, `cargo 1.100.1`,
x86_64-unknown-linux-gnu; `cmake`, `cc`, `gcc`, `clang`, `openssl 4.1.0` present
(`which openssl` → `/usr/bin/openssl`; openssl fallback was *not* needed).
Scope: spec §8 Networking (master prompt line 301 — authoritative server,
versioned wire schema, bounded packet decoding, auth/session, replay/sequence
protection, rate limits; UDP/QUIC native + WebTransport/WebSocket browser
paths; snapshot/delta replication, interpolation/prediction/reconciliation/
lag compensation; rollback opt-in; headless dedicated server omits
graphics/audio/AI deps; never trust client authority) and §13 Phase 8 gate
(line 444 — 8-client automated simulation, 150 ms RTT / 2% loss metrics).
Scratch: `/tmp/opencode/net-probe/**` (`probe-udp`, `probe-quinn`,
`crates-src/` tarballs extracted from crates.io). Decision record:
`docs/adr/0014-networking-transport.md` (PROPOSED).

## 1. Crates.io census (API, snapshot 2026-12-11)

Method: `GET https://crates.io/api/v1/crates/<name>` with a descriptive
`User-Agent` (`dabi-net-probe/0.1 (research)`), plus `cargo search`, plus
registry `Cargo.toml`/README skim of downloaded `.crate` tarballs in
`/tmp/opencode/net-probe/crates-src/`. Versions below are **observed API
values**, not guessed. "Downloads" = total / recent as returned that day.

| Crate | Latest ver | License (version) | MSRV (`rust_version`) | Updated | Downloads tot/recent |
|---|---|---|---|---|---|
| `quinn` | 0.11.12 | MIT OR Apache-2.0 | 1.85 | 2026-09-14 | 489551071 / 188182563 |
| `quinn-proto` | 0.11.19 | MIT OR Apache-2.0 | 1.85 | 2026-09-30 | 500202638 / 191015817 |
| `quinn-udp` | 0.6.3 (0.5.16 resolved, §4) | MIT OR Apache-2.0 | 1.88.0 | 2026-09-30 | 495144232 / 190782971 |
| `renet` | 2.0.1 | MIT OR Apache-2.0 | — none declared | 2026-10-30 | 237700 / 64514 |
| `renet_netcode` | 2.0.1 | MIT OR Apache-2.0 | — none declared | 2026-10-30 | 93992 / 43663 |
| `renetcode` | 2.0.0 | MIT OR Apache-2.0 | — none declared | 2026-01-20 | 225514 / 60605 |
| `lightyear` | 0.31.0 | MIT OR Apache-2.0 | 1.97.1 | 2026-10-21 | 206968 / 80430* |
| `naia-shared` | 0.25.0 | MIT OR Apache-2.0 | — none declared | 2026-05-12 | 67010 / 1264 |
| `naia-server` | 0.25.0 | MIT OR Apache-2.0 | — none declared | 2026-05-12 | 48726 / 864 |
| `naia-client` | 0.25.0 | MIT OR Apache-2.0 | — none declared | 2026-05-12 | 61054 / 655 |
| `matchbox_socket` | 0.15.0 | MIT OR Apache-2.0 | — none declared | 2026-10-29 | 110606 / 24520 |
| `webrtc` | 0.21.3 | MIT/Apache-2.0 | — none declared | 2026-12-07 | 10984713 / 4553208 |
| `rcgen` | 0.14.12 | MIT OR Apache-2.0 | 1.88 | 2026-12-07 | 177877163 / 78895969 |
| `tokio` | 1.54.1 | MIT | 1.85 | 2026-10-21 | 1330089345 / 369849493 |
| `rustls` | 0.23.49 (latest stable; API max showed a `0.24.0-dev.3` prerelease) | Apache-2.0 OR ISC OR MIT | 1.71 | 2026-12-11 | 1247074487 / 340507350 |
| `aws-lc-rs` | 1.19.0 | ISC AND (Apache-2.0 OR ISC) | 1.71.0 | 2026-10-28 | 368789605 / 148133418 |
| `ring` | 0.17.14 | Apache-2.0 AND ISC | 1.66.0 | 2025-03-11 | 1012904020 / 283015648 |
| `turbulence` | 0.4.0 | MIT OR Apache-2.0 | — none declared | 2022-03-14 | 19499 / 774 |
| `web-transport-quinn` | 0.14.0 | MIT OR Apache-2.0 | — none declared | 2026-11-23 | 3285606 / 2230310 |

\* lightyear recent-downloads read 80430 on the final census pass (80480 on an
earlier same-day pass) — a moving API counter; either value is ~80k.

Negative results (verbatim API behaviour): `naia` (umbrella) → HTTP 404
(the game is split into `naia-shared`/`naia-server`/`naia-client` 0.25.0);
`turbolence` (task spelling) → HTTP 404 — the real crate is `turbulence`
0.4.0 (2022, see §5.6). `cargo search "game networking"` also surfaced
`game-networking-sockets` 0.3.0 (Valve GameNetworkingSockets bindings, native
C++ — not evaluated further: §11 browser/headless story would need its own
probe) and `quilkin` 0.10.0 (UDP proxy, not a transport library).

All candidates are license-compatible with the workspace MIT OR Apache-2.0
(`rustls`/`ring`/`aws-lc-rs` ISC components are permissive; a license audit
is still a slice gate, not done here).

## 2. Probe A — std-only loopback UDP (zero dependencies)

Scratch: `/tmp/opencode/net-probe/probe-udp/` (`src/probe_a.rs`, bin
`probe_a`, edition 2021, **no dependencies**). Two `std::net::UdpSocket`s on
`127.0.0.1:0`; payload = `u32` LE seq + 64-byte pattern `(seq+i) as u8`.
Two one-way phases of 1000 datagrams, then 100 ping-pong RTTs (echo thread).

Verbatim output, run 1 (release):

```
PROBE_A oneway_burst_no_drain: sent=1000 received=221 unique=221 losses=779 duplicates=0 reorder_events=0 payload_errors=0 send_elapsed_us=3867 missing_first20=[221, 222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240]
PROBE_A oneway_concurrent_drain: sent=1000 received=1000 unique=1000 losses=0 duplicates=0 reorder_events=0 payload_errors=0 send_elapsed_us=4021 missing_first20=[]
PROBE_A rtt: iterations=100 samples=100 failures=0 avg_us=14 min_us=14 max_us=22 p50_us=14
PROBE_A done
```

Run 2 (same binary) reproduced the burst loss exactly (`received=221`,
`send_elapsed_us=3740`/`3991`, RTT `avg_us=14 max_us=43`).

Claim, precisely scoped: (a) **Burst-then-drain loses data on loopback**:
sending 1000 datagrams before ever receiving delivered only the first 221 in
order, zero duplicates/reorder/payload errors — classic default socket
receive-buffer accounting dropping the excess, *not* wire loss. A `dabi_net`
transport must drain its socket every tick (and/or pace sends); a test that
blasts then reads will flake for buffer reasons, not network reasons.
(b) **Concurrent drain is lossless and in-order on loopback**: 1000/1000,
0 losses, 0 reorder events. (c) Ping-pong RTT measured `avg 14 µs` with a
hard 14 µs floor across 200 samples on this host — treat as "tens of µs
class, timer-quantised here", not a precision latency claim.
Conclusion: a zero-dependency `std` UDP baseline is viable for the native
transport and for CI loopback tests, provided the drain-every-tick rule is
in the design (ADR-0014).

## 3. Probe B — deterministic packet-simulator design validation (simulated time)

Scratch: same crate, `src/probe_b.rs` (bin `probe_b`). Handwritten xorshift32
(`x ^= x<<13; x ^= x>>17; x ^= x<<5`, no `rand` dependency); per packet, in
order: loss roll `next % 10000 < 200` (2%), then jitter `(next % 41) - 20` ms
(±20). Packets generated at 100 Hz simulated (10 ms interval), base one-way
delay 75 ms (= 150 ms RTT target), inserted into a `BinaryHeap<Reverse<_>>`
keyed by `deliver_at` (seq tie-break), then popped in delivery order.
Reorder event = delivered seq below the max seq already delivered.

Verbatim output (release):

```
PROBE_B seed=1: sent=10000 lost=196 delivered=9804 check_sum=10000 reordered=3203 delay_min_ms=55 delay_max_ms=95 delay_avg_ms=75.057 delay_mae_vs75_ms=10.133 jitter_max_abs_ms=20 base_ms=75 interval_ms=10 loss_pct_target=2 jitter_pm_ms=20
PROBE_B seed=42: sent=10000 lost=191 delivered=9809 check_sum=10000 reordered=3237 delay_min_ms=55 delay_max_ms=95 delay_avg_ms=75.143 delay_mae_vs75_ms=10.243 jitter_max_abs_ms=20 base_ms=75 interval_ms=10 loss_pct_target=2 jitter_pm_ms=20
PROBE_B seed=2654435769: sent=10000 lost=212 delivered=9788 check_sum=10000 reordered=3166 delay_min_ms=55 delay_max_ms=95 delay_avg_ms=75.139 delay_mae_vs75_ms=10.226 jitter_max_abs_ms=20 base_ms=75 interval_ms=10 loss_pct_target=2 jitter_pm_ms=20
PROBE_B determinism seed42_equal=true
PROBE_B note=simulated_time_priority_queue_xorshift32_sequential_loss_then_jitter
```

The fourth seed in the same run printed:
`PROBE_B seed=12345: sent=10000 lost=191 delivered=9809 check_sum=10000 reordered=3269 delay_min_ms=55 delay_max_ms=95 delay_avg_ms=75.239 delay_mae_vs75_ms=10.261 jitter_max_abs_ms=20 base_ms=75 interval_ms=10 loss_pct_target=2 jitter_pm_ms=20`.

Findings for ADR test thresholds:

- Loss lands at 191–212 / 10000 across seeds (binomial σ ≈ √10000·0.02·0.98
  ≈ 14), i.e. a CI assertion of "≈2% ± 0.5 pp" or exact-count-per-seed is
  sound; exact counts per fixed seed are reproducible (`determinism
  seed42_equal=true` — same seed twice gives identical lost/delivered/
  reordered/delay stats).
- Delay: min 55 / max 95 ms, mean 75.06–75.24 ms, mean absolute error vs the
  75 ms target ≈ 10.1–10.3 ms (uniform ±20 jitter has theoretical MAE 10 ms).
  A CI gate "MAE ∈ [9, 11] ms, mean ∈ [74, 76] ms" would hold for these seeds.
- **Reorder is the dominant effect at 100 Hz ± 20 ms jitter**: ~3200 of
  ~9800 delivered packets arrive below an already-delivered higher seq
  (~33%). This is arithmetically expected (next packet is only 10 ms behind
  with ±20 ms jitter each), and it is exactly why the receiver needs
  seq/ack-bitfield stale-drop logic and why snapshot application must key on
  server tick, not arrival order. The Phase-8 gate's 150 ms / 2% test must
  assert reorder handling, not just loss.

This validates the *design* (seeded RNG + simulated-time priority queue, no
wall clock, no sleep) for the future `dabi_net` PacketSim. It is a probe,
not the shipping implementation.

## 4. Probe C — quinn loopback echo (QUIC)

Scratch: `/tmp/opencode/net-probe/probe-quinn/`; pins exactly as censused:
`quinn =0.11.12`, `rcgen =0.14.12`, `rustls =0.23.49` (std+ring+tls12),
`tokio =1.54.1` (rt-multi-thread, macros, time). Pattern taken from the
fetched registry source of quinn 0.11.12, `examples/common/mod.rs`:
`rcgen::generate_simple_self_signed(vec!["localhost"])`,
`CertificateDer::from(cert.cert)`,
`PrivatePkcs8KeyDer::from(cert.signing_key.serialize_der())`,
`ServerConfig::with_single_cert(...)`,
`ClientConfig::with_root_certificates(Arc<RootCertStore>)`.
(No openssl fallback needed — rcgen exists and matches the example.)
Minimal bidi-stream echo: client sends `ping`, server replies `echo:ping`,
both `close(0, b"done")`.

Build-deps evidence from the fetched `quinn-0.11.12/Cargo.toml`: default
features = `log, platform-verifier, runtime-tokio, rustls-ring, bloom`.
So the **default crypto is `ring` 0.17.14** (cc-built asm/C; compiled clean
here with host `cc`); `aws-lc-rs` is an *opt-in* feature (`aws-lc-rs` →
`proto/aws-lc-rs`) whose `aws-lc-sys` build is the heavier native path —
not selected in this probe. Resolved tree (`cargo tree`, depth-1 + unique
names): `quinn 0.11.12`, `quinn-proto 0.11.19`, `quinn-udp 0.5.16` (quinn
0.11.12 pins udp `0.5`, hence not the census-latest 0.6.3), `ring 0.17.14`,
`rustls 0.23.49`, `rustls-platform-verifier 0.7.1`, `tokio 1.54.1`,
`rcgen 0.14.12`.

Verbatim output (release, `cargo run`):

```
PROBE_C server_listening=127.0.0.1:42550
PROBE_C client_connected=127.0.0.1:42550
PROBE_C server_connected=127.0.0.1:51655
PROBE_C server_read="ping" bytes=4
PROBE_C client_read_echo="echo:ping"
PROBE_C server_connection_closed_cleanly
PROBE_C PASS elapsed_ms=7
```

Timings (wall): `cargo fetch` 19.6 s (separate step); `cargo run --release`
compile+run **23.7 s** (`Finished release profile in 23.70s`, user 1m48s
parallel); in-app elapsed 7 ms. **Success criteria met**: connect, send
`ping`, receive echo, close cleanly, first try, no native-build failure.
Caveats recorded for the ADR: this proves QUIC *can* build/run here; it does
not prove datagram-mode behaviour under loss, congestion quality, or any
browser path (all NOT VERIFIED, §6). It also proves the cost shape: a tokio
runtime + ring + platform-verifier enter the binary.

## 5. Framework evaluation (source skim; runtime NOT PROBED for renet/lightyear/naia)

Method: crates.io `.crate` tarballs downloaded to `/tmp/opencode/net-probe/crates-src/`
and skimmed (`Cargo.toml`, `README.md`, `src/lib.rs` heads), plus the
crates.io dependencies API for direct-dep counts. **No compile or runtime
probe was run for renet/lightyear/naia/matchbox/webrtc** (timebox, per task);
claims below are "as stated in the shipped README/lib docs", attributed.

### 5.1 renet 2.0.1 — transport/channel library (no replication)

- API shape (README + `src/lib.rs` skim): `RenetServer`/`RenetClient` poll
  model — `update(Duration)`, `send_packets` driven by an external transport,
  message channels with `SendType::Unreliable | ReliableUnordered{resend_time}
  | ReliableOrdered{resend_time}`, per-channel `max_memory_usage_bytes`,
  packet fragmentation/reassembly, connection stats. Server/client events
  (`ClientConnected`/`ClientDisconnected`). The README states the
  transport/auth layer "can be customizable, you can write your own if
  necessary" — i.e. renet core is transport-agnostic over a packet socket;
  `renet_netcode` (on `renetcode` 2.0.0) supplies netcode.io-style auth +
  encryption with `ConnectToken`s, and a Steam transport exists upstream.
- Deps: core direct runtime deps are just `bytes`, `log`, `octets`
  (dependencies API: 4 incl. dev `env_logger`). `renet_netcode` adds
  `renetcode`. License MIT OR Apache-2.0. No MSRV declared. Updated
  2026-10-30, recent downloads ~64k — alive.
- Wasm: **no wasm support claimed/found** in the shipped README or sources
  (grep `wasm` over both crates: no hits); the netcode transport binds
  `std::net::UdpSocket`. A wasm transport would be ours to write.
- Verdict: the strongest *adoptable transport* candidate. Its channel/
  reliability model is exactly the layer `dabi_net` would otherwise hand-roll,
  and its poll-driven sync API fits a tick loop. But: no entity replication
  (we would build snapshot/delta ourselves anyway), netcode token-minting is
  an extra auth design to adopt or bypass (`ServerAuthentication::Unsecure`
  exists in the example), and its wire format becomes a dependency. Best
  used as (a) the design reference for our channel semantics and (b) a
  named revisit trigger if hand-rolled reliability grows (ADR-0014).

### 5.2 lightyear 0.31.0 — full Bevy replication framework (seriously evaluated, rejected for slice 1)

- API shape (README + `src/lib.rs` skim): genuinely the whole stack —
  IO (`lightyear_link`: transport-agnostic `Link` component; UDP, crossbeam
  local, WebTransport/WebSocket via `aeronet`), connection (`PeerId`,
  netcode.io secure connection layer, Steam), messages over reliability
  channels, and **replication** (`lightyear_replication`: replicate Bevy
  World state; `ReplicationSender`/`ReplicationReceiver` components),
  prediction with rollback, interpolation/frame-interpolation, inputs
  (native/Leafwing/BEI), deterministic replication feature. README states:
  "Compatible with wasm via WebTransport" and server-authoritative design.
  If Dabi were a Bevy app, this would very likely *be* the replication layer.
- Why not here: the top crate mandatorily depends on `bevy_app` and
  `bevy_ecs 0.20` (direct deps; 42 direct deps total) and its replication
  operates on Bevy `World`/components and Bevy plugin schedules
  (`ClientPlugins`/`ServerPlugins` added to a Bevy `App`). Dabi has its own
  Tier-1 `dabi_ecs` archetype ECS (erased columns, generational
  `Entity::to_packed() -> u64`, `crates/dabi_ecs/src/entity.rs:48`); adopting
  lightyear replication would mean either running a parallel Bevy World as
  the replicated state (two ECSs, sync between them) or forking its
  replication crates. MSRV 1.97.1 is fine for our 1.100.1 host, and it is
  actively maintained (2026-10-21, ~80k recent downloads, MIT OR Apache-2.0),
  but 0.31-for-Bevy-0.20 is a fast-moving target tied to Bevy's release cadence.
- Verdict: **reject as the replication layer for Dabi's own ECS**; keep as
  (a) design reference for prediction/interpolation/inputs and (b) revisit
  trigger if a future slice ever adopts Bevy (it will not, per ADR-0002's
  own-ECS decision) or if a future probe shows lightyear's transport-only
  subcrates (`lightyear_link`/`lightyear_transport`) usable without
  `bevy_ecs`. Runtime: NOT PROBED.

### 5.3 naia 0.25.0 — ECS-agnostic replication (credible plan-B, low activity)

- Shape (naia-shared README skim): server-authoritative entity replication +
  typed messages; shared `Protocol` (compile-time list of replicated
  components/messages/channels, handshake hash check), rooms for interest
  scoping, tick-advance API, authority delegation, Tribes-2-style internal
  model. README states the core is **ECS-agnostic** ("works with any entity
  type that is `Copy + Eq + Hash + Send + Sync`"; Bevy/macroquad adapters are
  separate optional crates) — uniquely compatible with `dabi_ecs::Entity` on
  paper. Transports stated: native UDP, browser WebRTC (`wbindgen` feature,
  `wasm32-unknown-unknown` via wasm-pack/trunk).
- Deps/activity: `naia-shared` direct deps include `bevy_ecs 0.18` *optional*,
  `zstd`, `blake3`, `naia-derive`, `parking_lot`; server adds `naia-server-socket`.
  Updated 2026-05-12 but recent downloads are low (shared 1264, server 864)
  — maintenance risk. License MIT OR Apache-2.0.
- Verdict: keep as named plan-B replication candidate if our snapshot/delta
  layer outgrows hand-rolling; not adopted now (activity + derive/protocol
  machinery for a slice-1 that only needs sequenced snapshots). NOT PROBED.

### 5.4 matchbox_socket 0.15.0 — what it actually is

WebRTC **peer-to-peer full-mesh** socket (README: "enable udp-like,
unordered, unreliable p2p connections in web browsers or native"; API:
`WebRtcSocket`, `WebRtcSocketBuilder`, signaller/peer events) plus a separate
signalling server in the matchbox project. It is *not* a client-server
replication framework and there is no authoritative-server topology in the
crate (peers mesh; a server would be just another peer behind a signaller).
For Dabi's browser path a dedicated server could in principle be a WebRTC
peer, but matchbox's mesh/signalling model buys nothing over a direct
WebRTC/WebTransport data transport to the server, and it pulls a WebRTC
implementation (native: `rtc-*` crates + `async-tungstenite` signaller;
34 direct deps). Verdict: not adopted; browser transport decided separately
in ADR-0014. NOT PROBED.

### 5.5 webrtc 0.21.3 — heavy full WebRTC stack

Full async WebRTC implementation (25 direct deps per API incl. DTLS/SRTP/RTP
family transitively). Updated 2026-12-07, MIT/Apache-2.0, no MSRV declared.
This is the browser/media-grade option (same class naia's browser WebRTC path
builds on) but it is a large dependency surface for what Dabi needs from a
browser link (one unreliable data channel to a dedicated server), and it
does nothing for the native path. Verdict: reject for slice 1; revisit only
if the browser path is specifically scoped to WebRTC-to-dedicated-server.
NOT PROBED.

### 5.6 turbulence 0.4.0 — stale transport-agnostic channels

Transport-agnostic multiplexing/optional-reliability over a user-supplied
unreliable transport (README), no congestion control by design. Last release
2022-03-14, 774 recent downloads, old deps (`bincode 1.3`, `thiserror 1.0`).
Verdict: reject (stale); renet covers the same niche actively.

### 5.7 QUIC/WebTransport browser angle (`web-transport-quinn` 0.14.0)

Census/skim only: wraps quinn to expose a WebTransport session API
(`ClientBuilder::with_system_roots`, ALPN `h3`); its README states the
normal dependency graph avoids ring/aws-lc-rs (uses `rind`/`rind-rustls`)
and that server-side WebTransport over HTTP/3 is the point. This is the
plausible *server side* of spec §8's WebTransport browser path, paired with a
wasm-side WebTransport client (JS API) we have not probed. Verdict: named
future option behind the same `dabi_net` transport seam; NOT PROBED.

## 6. NOT VERIFIED (explicit)

- NAT traversal / hole punching; relay behaviour; behaviour off loopback
  (real WAN loss/reorder/bandwidth) for every candidate.
- QUIC congestion-control quality, datagram-mode loss behaviour, and
  connection migration under a game tick load (Probe C was bidi streams,
  loopback, one message).
- Browser paths end-to-end (WebTransport JS, WebSocket, WebRTC datachannel):
  no browser was launched; wasm compile of any net crate was not attempted.
- Encryption/auth handshake design beyond this note's sketch (session
  tokens, replay windows, rate limits are specified as requirements in
  ADR-0014, not implemented or cryptographically reviewed). **No homemade
  crypto is proposed** — the ADR requires an established mechanism
  (netcode-style tokens / QUIC-TLS) chosen in the slice.
- renet/lightyear/naia/matchbox/webrtc compile, runtime, wasm, or perf —
  source skim only (§5).
- PacketSim in shipped form (Probe B validates the *design* in /tmp; the
  `dabi_net` implementation must re-prove its numbers in workspace tests).
- 8-client / 150 ms / 2% Phase-8 gate — by construction not yet runnable
  (no `dabi_net` crate exists); Probe B numbers are the proposed thresholds.

