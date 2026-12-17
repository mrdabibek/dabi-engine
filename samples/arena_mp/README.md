# arena_mp — 8-client authoritative arena simulation (headless)

Deterministic Phase-8 replication slice: an authoritative server
(ECS + physics) and 8 in-process clients exchange per-tick inputs and
10 Hz transform snapshots through the full `dabi_net` transport seam
on virtual time — no GUI, no sleeps. The binary also has a
real-socket mode (below): the same world, scripted inputs, delta
policy and reconciliation over loopback UDP (`UdpTransport`), paced
at wall-clock 60 Hz.

## Run

```sh
cargo run -q -p arena_mp
cargo test -p arena_mp
```

Expected output shape (measured values below):

```text
client 0 final=(x, y, z) divergence=0.xxxxxx snapshots=9x
... (8 lines)
SIM_OK max_divergence=0.xxxxxx steps=600 snapshot_bytes_sent=N full_bytes_baseline=M ratio_permille=R decode_errors=D
```

Exit code is 1 with the reason on stderr if the run fails any hard
check (not grounded, divergence > 0.5 m, < 50 applied snapshots
for any client, or snapshot bytes never beating the full
baseline).

## Real-socket mode (loopback UDP)

```sh
# Terminal 1: authoritative server (bounded: --ticks steps, or exits
# after --idle-timeout-ms without any client input — never hangs).
cargo run -q -p arena_mp -- server --port 7777 --ticks 600
# Terminal 2..: clients (same scripted inputs as the headless sim).
cargo run -q -p arena_mp -- client --server 127.0.0.1:7777 --id 1 --ticks 600

# Optional shared-secret admission gate (both ends must present the
# same secret; see the security note below). The secret is never
# printed; an empty --token value is a usage error (exit 2).
cargo run -q -p arena_mp -- server --port 7777 --ticks 600 --token arena-secret
cargo run -q -p arena_mp -- client --server 127.0.0.1:7777 --id 1 --ticks 600 --token arena-secret

# Optional distinct-client-id cap (0 = unlimited, the default; see
# the --max-clients section below). Non-numeric/empty values are a
# usage error (exit 2).
cargo run -q -p arena_mp -- server --port 7777 --ticks 600 --max-clients 2
```

The server binds one `UdpTransport` socket (session `REAL_NET_SESSION`),
does not step physics until the first input arrives, drains input
envelopes each tick (newest tick per client wins, keyed by the
packet's client id), steps the same ECS+physics world, and broadcasts
the same full/delta snapshots (10 Hz, forced full every 10 broadcasts,
plus one final snapshot on exit) to every client that has sent input.
A client binds an ephemeral socket, sends one scripted input per tick
with the same kinematic prediction as the headless clients, decodes
snapshots against its last applied baseline (learning its packed
entity id from the first snapshot's player-order entities), reconciles,
and drains a 500 ms settle window at the end. On exit it prints its
predicted final, the divergence against its last authoritative
snapshot, and the divergence against the in-process immediate-input
reference (`reference_server_final`) for the same tick count; exit 1
if either exceeds the headless threshold (0.5 m). Real-socket finals
are *not* bit-identical to the virtual run: which server tick consumes
a packet varies by 0–2 ticks of loopback/scheduling lag, so the
divergence is measured, not zero.

### Optional token gate (`--token`)

With `--token SECRET` on the server, admission uses the `dabi_net`
shared-secret gate (`UdpTransport::with_session_and_tokens` expected
side): an endpoint's packets are delivered only after it presents a
hello carrying the secret. A client given `--token SECRET` creates
its transport with that client token and sends exactly one hello
(`send_hello`) immediately after binding, *before* its first input —
the hello must precede inputs because the gate drops non-hello
packets from unadmitted endpoints. Hellos are consumed inside
`UdpTransport::poll_recv` (decode → session → hello → admission →
deliver) and never surface as data packets, so arena input parsing
is unaffected. With no token on either side no hello is sent and the
gate is open — behaviour identical to the pre-token mode (the
unmodified `tests/real_socket.rs` is the regression proof). A
tokenless client against a gated server is simply never admitted; a
token client against an open server is admitted (any hello is
accepted on an open gate). The server prints `token_gate=on|off` at
listen time and in its `SERVER_OK` summary appends the gate counters
`hellos_accepted`, `hellos_rejected`, `dropped_not_admitted` and
`admitted_peers`; the client prints its own `token_gate=on|off` in
`CLIENT_OK`. The secret itself is never printed on either side.

Security note (honest limits, mirroring the `dabi_net`
`SessionToken` docs): this is a **plaintext admission gate, not
authentication and not encryption**. The secret travels in plaintext
inside the hello datagram — anyone who can observe the traffic
learns it, and anyone who learns it can present it and be admitted.
Admission is per endpoint address and checked once, at hello time;
it is not re-checked per packet, so a third party able to spoof or
source-bind an admitted UDP address can hijack the flow at this
layer. Treat the token as a cross-talk filter (like the u32 link
session id, but opt-in and by endpoint) on trusted networks only;
real authentication needs a cryptographic handshake (e.g. the
recorded QUIC seam behind the `Transport` trait).

Measured (`tests/real_socket.rs`: threaded server on an ephemeral
port + clients 0 and 1, 120 ticks; repeated runs vary slightly):

```text
real_socket: ticks_run=120 inputs_received=[120, 120, 0, 0, 0, 0, 0, 0] snapshots_sent=[21, 21, 0, 0, 0, 0, 0, 0] dropped_inputs=0
real_socket client 0: snapshots_applied=21 decode_errors=0 divergence_client_vs_server=0.000047 divergence_client_vs_reference=0.000047 divergence_server_vs_reference=0.000000
real_socket client 1: snapshots_applied=21 decode_errors=0 divergence_client_vs_server=0.000000 divergence_client_vs_reference=0.323811 divergence_server_vs_reference=0.323811
```

All asserted divergences are below the headless sim's 0.5 m
threshold (`REAL_MAX_DIVERGENCE_M`); server-vs-reference (printed,
not asserted) additionally contains the input-consumption timing
difference. With `PredictionBuffer` reconciliation, the final
client-vs-server divergence shrinks to numerical zero in the measured run
(was 0.061084 / 0.112674 before the prediction slice); client-vs-reference
still reflects which server tick consumed each input. A separate-process smoke run (`server --port 17877
--ticks 120` + `client --id 1 --ticks 120`) measured
`divergence_vs_reference=0.163897`, `snapshots_applied=21`, and the
server exited cleanly on its tick bound; a server started with no
clients exits after `--idle-timeout-ms` with `ticks_run=0`.

Measured token-gate behaviour (`tests/token_socket.rs`: threaded
server on an ephemeral port, 120 ticks unless noted; repeated runs
vary slightly):

```text
matching:  hellos_accepted=2 hellos_rejected=0 dropped_not_admitted=0 admitted_peers=2 inputs_received=[120, 120, ...] (2 clients, 21 snapshots each, decode_errors=0, divergences 0.000–0.403 m)
wrong:     hellos_accepted=0 hellos_rejected=1 dropped_not_admitted=60 inputs_received=[0, ...] client snapshots_applied=0 (60 ticks, idle-bounded server ticks_run=0)
tokenless vs gated: hellos_accepted=0 hellos_rejected=0 dropped_not_admitted=60 inputs_received=[0, ...] client snapshots_applied=0 (no hello sent)
token vs open: hellos_accepted=1 hellos_rejected=0 dropped_not_admitted=0 inputs_received=[120, ...] (flows, divergence_client_vs_server=0.000000 in the measured run)
isolation: hellos_accepted=1 hellos_rejected=1 dropped_not_admitted=120 inputs_received=[120, 0, ...] good snapshots_applied=21, bad snapshots_applied=0
```

Measured separate-process CLI smoke (server `--port 17977 --ticks 120
--idle-timeout-ms 5000 --token arena-secret`; a wrong-token client ran
first against the same gated server, then the good client):

```text
client --id 1 --ticks 60 --token wrong:        snapshots_applied=0 divergence_vs_last_snapshot=none -> exit 1 ("real client divergence too large: vs_last_snapshot=inf")
client --id 0 --ticks 120 --token arena-secret: snapshots_applied=21 divergence_vs_last_snapshot=0.000000 divergence_vs_reference=0.328466 -> exit 0
SERVER_OK ticks_run=120 clients_seen=1 ... dropped_inputs=0 hellos_accepted=1 hellos_rejected=1 dropped_not_admitted=60 admitted_peers=1
--token "" on server and client: usage error, exit 2 (both)
```

The good-client line is from a post-prediction-slice run: with
`PredictionBuffer` reconciliation the final snapshot's ack clears pending
inputs and the client converges to the authoritative snapshot position
(`divergence_vs_last_snapshot=0.000000`; the earlier blend-only path
measured `0.169025`; `divergence_vs_reference` still reflects input
consumption timing and varies run to run).

Note the wrong-token client's kinematic prediction coincidentally
still tracks the reference (`divergence_vs_reference=0.026113` in the
measured run) — what fails it is having no authoritative snapshot at
all (`divergence_vs_last_snapshot=none` → `inf` → exit 1).

### Optional client cap (`--max-clients`)

`--max-clients N` on the server caps the number of *distinct payload
client ids* admitted over the server's lifetime (`0` = unlimited,
the default — behaviour unchanged). The server keys clients by the
`client_id` inside the input packet (`u8` on the wire, valid range
`0..8` here), not by endpoint address — so this matters even though
the token gate above is keyed by endpoint: one admitted endpoint
could otherwise present many ids. The first input from a new id is
admitted only while fewer than `N` distinct ids have been admitted;
further new ids are rejected — counted in the server outcome /
`SERVER_OK` line as `rejected_over_cap` (separate from
`dropped_inputs`, which counts decode drops), no peer/session state
is created for them, no snapshots are sent to them, and their inputs
do not refresh the idle timeout. Already-admitted ids always pass.
`--max-clients abc`, `--max-clients ""` and a missing value are usage
errors (exit 2); the server prints `max_clients=N` in its
`SERVER_LISTEN` line.

Interaction with the physics-start gate: `expected_clients` waits for
distinct *admitted* ids, so over-cap rejections never count toward
it — and `expected_clients > max_clients` (both > 0) is therefore a
bind-time config error (`expected_clients 3 exceeds max_clients 2
...`), while `expected == max` and `max = 0` with any expected count
bind fine. Layering vs the token gate: the `dabi_net` token gate
runs first inside `poll_recv`, so over-cap counting applies only to
inputs from endpoints the token gate already admitted.

Limit (v1, honest): the cap is **sticky for the server lifetime** —
there is no eviction/slot freeing, so a client that goes idle or
leaves does not free its slot for a later new id (the run is
tick-bounded; a restart is the way to reset the admitted set).
Admission is first-come-first-served by first input per id.

Measured (`tests/client_cap.rs`: threaded server on an ephemeral
port, 120 ticks; repeated runs vary slightly):

```text
enforced (max=2, expected=2): inputs_received=[120, 120, 0, ...] clients_seen=[0, 1] rejected_over_cap=96 dropped_inputs=0 snapshots_sent=[21, 21, 0, ...] (ids 0/1 converge < 0.5 m, id 2 snapshots_applied=0)
unlimited (max=0, expected=3): inputs_received=[120, 120, 120, ...] rejected_over_cap=0 (all three converge)
sticky (max=1): over-cap client inputs_sent=120, inputs_received[1]=0, rejected_over_cap=96 (still rejected late in the run)
token layering (gated, max=1): hellos_rejected=1 (bad-token id 0) hellos_accepted=2 admitted_peers=2 (good id 0 + good id 1 endpoints) but inputs_received=[120, 0, ...] clients_seen=[0] rejected_over_cap=96 (arena rejects id 1)
validation: expected=3 max=2 -> bind Err("expected_clients 3 exceeds max_clients 2 (physics gate counts distinct admitted ids)")
```

Measured separate-process CLI smoke (server `--port 17987 --ticks
120 --max-clients 1`; client 0 started first, client 1 joined while
the server was still running):

```text
SERVER_LISTEN addr=127.0.0.1:17987 ticks=120 token_gate=off max_clients=1
client --id 0 --ticks 120: snapshots_applied=21 divergence_vs_last_snapshot=0.168810 divergence_vs_reference=0.166018 -> exit 0
client --id 1 --ticks 120: snapshots_applied=0 divergence_vs_last_snapshot=none -> exit 1 ("real client divergence too large: vs_last_snapshot=inf")
SERVER_OK ticks_run=120 clients_seen=1 ... dropped_inputs=0 rejected_over_cap=94 ... (server client 0 inputs_received=119, client 1 inputs_received=0)
--max-clients abc / "" / missing value: usage error, exit 2 (all three)
```

## Architecture

```text
client i (predicted / rendered)
  │  InputPacket, unreliable latest-wins     ▲ Snapshot (full/delta), unreliable newest-tick-wins
  ▼                                          │
PacketSim<FakeTransport> ◀─ paired queues ─▶ PacketSim<FakeTransport> ⊥ server
```

- One `FakeTransport` pair per client (labelled in-memory transport
  from `dabi_net::test_support`), each endpoint wrapped in a
  `PacketSim` with the Phase-8 preset (75 ms one-way, ±20 ms jitter,
  2% loss; seeds `0x9E37 + i*1000` client-side, plus a fixed direction
  offset server-side). Delay/loss apply once per journey at the
  sender-side sim.
- Neither stream uses the reliable lane: inputs and snapshots are
  latest-wins state, superseded by the next tick's packet, so resends
  would only deliver state the receiver drops as stale. Staleness is
  enforced from payloads (newest input tick per client on the server;
  snapshot tick check on the client).
- Server: static ground (top `y=-1`), 8 dynamic ball players
  (r=0.5, rest centre `y=-0.5`) on a 4×2 grid. Per 60 Hz tick it drains
  inputs, velocity-drives each ball
  (`[axis_x*4, vy-preserved, -axis_z*4]`, jump sets `vy=6` once per
  consumed jump input for client 0 at tick 150), steps physics, syncs
  to ECS, and every 6 ticks broadcasts a transform `Snapshot`
  (packed entity ids) to all clients.
- Snapshot delta adoption: payloads are kind-prefixed `*_any`
  bytes on the same unreliable lane. Per client the server keeps
  the last-sent snapshot as baseline and sends a delta against it
  iff the delta is strictly smaller than the kind-prefixed full
  (393 B for 8 entities), otherwise a full; broadcast indices
  divisible by 10 are always forced fulls. The stateless
  `encode_snapshot_any`/`decode_snapshot_any` functions are used
  directly rather than the `SnapshotDeltas` tracker (whose fixed
  60-tick/encode resync bound would starve clients for most of
  this 100-broadcast run after a lost delta, and which has no
  broadcast-count forced-full hook). Clients decode against
  their last applied snapshot; a decode error (baseline mismatch
  after a lost delta) drops the snapshot, increments
  `decode_errors`, and leaves the baseline untouched until the
  next forced full — at most 9 further dropped broadcasts.
- Clients: scripted inputs (ticks 0–199 `+X`, 200–399 forward/−Z,
  400–599 idle); every tick's planar input is applied through the generic
  `dabi_net::PredictionBuffer` (`PredictionInput { axis_x, axis_z }`,
  `predict_arena_step`: `pos += [axis_x, 0, -axis_z] * SPEED * dt`,
  y untouched, `seq == client tick`, pending cap 128). Incoming snapshots
  reconcile via `PredictionBuffer::reconcile`: ack = snapshot tick, drop
  pending inputs with `seq <= ack`, replay the remaining pending inputs
  from the authoritative own position, adopt the replay only if it differs
  from the previous prediction by more than `PREDICTION_EPSILON`
  (1e-4 m; otherwise keep the previous prediction). `rendered` interpolates
  between the last two snapshots. The pure `reconcile_predicted`
  snap/blend helper and one-shot `apply_snapshot` wrapper are retained for
  callers/tests, but the client loops use the persistent buffer.
- Virtual clock: `now_ms = tick * 1000 / 60`; a 500 ms settle drain
  after tick 600 flushes in-flight snapshots (no physics steps).

`max_divergence` is `max_i |client_predicted_after_final_reconcile −
server_final|`. `snapshots_received` counts applied snapshots
(100 broadcasts; 2% sim loss plus delta-loss cascades between
forced fulls reduce it — measured 90–100 per client, see below).
`snapshot_bytes_sent` sums the kind-prefixed payload bytes
actually sent per client broadcast; `full_bytes_baseline` sums
the kind-prefixed full length (393 B) for the same broadcasts —
the no-delta cost on the same wire format.
`decode_errors` counts payloads dropped at decode (baseline
mismatch after a lost delta; packets lost inside `PacketSim`
never reach decode). `prediction_corrections[i]` counts reconciles
whose replayed state differed from the previous prediction beyond
`PREDICTION_EPSILON`; `prediction_replays[i]` counts total pending
inputs replayed from authoritative snapshot positions.

## Client prediction and reconciliation (`dabi_net::PredictionBuffer`)

The generic core lives in `crates/dabi_net/src/prediction.rs`
(`pub mod prediction` + crate-root re-exports) and is world-type agnostic:

```rust
let mut prediction: PredictionBuffer<S, C> = PredictionBuffer::new(initial_state, max_pending);
let (seq, predicted) = prediction.apply_local(command, &mut simulate)?; // Err(TooManyPending{..}) at cap
let outcome = prediction.reconcile(server_state, server_ack_seq, epsilon, &mut simulate, difference);
// outcome.state, outcome.replayed, outcome.acked, outcome.corrected, outcome.error_before
```

- `apply_local` runs `simulate(&state, &command)`, pushes `{ seq, command }`
  with monotonic seqs starting at 0, and refuses with
  `PredictionError::TooManyPending { pending, cap }` (no mutation, no silent
  eviction) when the pending queue is full.
- `reconcile` discards pending commands with `seq <= server_ack_seq`, replays
  the rest from `server_state`, compares the replay with the previous
  prediction via the caller's `difference` closure, and keeps the previous
  state when the difference is finite and `<= epsilon` (`corrected == false`)
  or adopts the replayed state otherwise (`corrected == true`). Duplicate /
  older acks are idempotent; an ack beyond every sent seq clears pending.
  `acknowledge(ack_seq)` trims/updates the ack watermark without replaying;
  `pending_count`, `pending`, `last_ack_seq`, `state`, `reset(state)` are
  exposed.
- Limits (v1, honest): replay needs a deterministic `simulate`; only the
  local predicted state is rolled back/replayed (remote entities keep their
  snapshot interpolation); there is no per-seq predicted-state history,
  no seq wrap-around window, and no input-ack wire field — `arena_mp`
  therefore uses the snapshot tick as ack (client seqs equal client ticks),
  so transient mispredictions around input-latency/phase changes are
  corrected when later snapshots arrive.

Measured on this host (headless, 600 ticks, before → after this slice):

- Before (snapshot apply only): `max_divergence = 0.023163` m.
- After (`PredictionBuffer` replay): `max_divergence = 0.000094` m,
  corrections per client `[20, 21, 21, 19, 20, 21, 20, 23]` (165 total),
  replayed pending inputs per client `[488, 472, 465, 458, 506, 494, 490, 493]`
  (3866 total). `tests/prediction.rs` also runs a 120-tick local loop with
  snapshots held back 2 ticks and one server-side bump: max divergence
  0.060000 m (the unknown bump only), 1 correction at tick 32 when the
  bumped snapshot arrives, 237 total replays, final divergence 0.00000000.

## Measured delta stats (this host)

```text
SIM_OK max_divergence=0.000094 steps=600 snapshot_bytes_sent=271712 full_bytes_baseline=314400 ratio_permille=864 decode_errors=16
```

Applied snapshots per client: 98, 93, 90, 92, 100, 99, 99, 99.
(Before the prediction slice the same delta stats reported
`max_divergence=0.023163`; delta bytes, applied snapshot counts, and
decode errors are unchanged.)
The whole saving (42688 B, ratio 0.864) comes from the idle
phase: from tick ~450 translations stop changing, but 3 of the
8 balls keep rolling in place, so their rotation changes every
broadcast and idle deltas carry 3 changed records (161 B), not
the 17 B of an empty delta: 8 clients × 23 non-forced idle
delta broadcasts × (393 − 161) B = 42688 B. While all balls
move (ticks 0–~440) a delta would cost 401 B > the 393 B full,
so size choice sends fulls and bytes never exceed the baseline.
(The physics facade exposes no angular-velocity/damping control
for the arena to stop the 3 perpetually rolling balls; that is
also why the ratio is 0.864 rather than lower.)

## Limitations (v1)

Transform-only snapshots with one-baseline delta compression
(no bitmask/packing/quantization, no ack feedback channel —
loss recovery is bounded by the 10-broadcast forced-full
interval, not by a resync request); the headless run's clients are
in-process on a fake transport over virtual time (the real-socket
mode above is wall-clock loopback with no simulated delay/loss,
and its server ticks only clients that connect — the other players
stay undriven); prediction is kinematic planar and does not model
contacts/gravity/jumps; snapshots carry no input-ack field so
reconciliation acknowledges with the snapshot tick (transient
mispredictions are corrected by later snapshots); prediction replay
rolls back/replays only the local player, remote entities remain
snapshot-interpolated, and the pending queue cap (128) refuses new
commands rather than silently dropping unacknowledged inputs;
no interest management; the optional `--token` gate is a plaintext
admission filter keyed by endpoint address, not authentication or
encryption (see the token-gate security note above); the optional
`--max-clients` cap is sticky for the server lifetime (no eviction
or slot freeing in v1 — see its section above).
See the `lib.rs` module docs for the full list.
