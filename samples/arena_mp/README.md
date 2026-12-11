# arena_mp — 8-client authoritative arena simulation (headless)

Deterministic Phase-8 replication slice: an authoritative server
(ECS + physics) and 8 in-process clients exchange per-tick inputs and
10 Hz transform snapshots through the full `dabi_net` transport seam
on virtual time — no real sockets, no GUI, no sleeps.

## Run

```sh
cargo run -q -p arena_mp
cargo test -p arena_mp
```

Expected output shape (measured values in the slice report):

```text
client 0 final=(x, y, z) divergence=0.xxxxxx snapshots=9x
... (8 lines)
SIM_OK max_divergence=0.xxxxxx steps=600
```

Exit code is 1 with the reason on stderr if the run fails any hard
check (not grounded, divergence > 0.5 m, or < 50 applied snapshots
for any client).

## Architecture

```text
client i (predicted / rendered)
  │  InputPacket, unreliable latest-wins     ▲ Snapshot, unreliable newest-tick-wins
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
  to ECS, and every 6 ticks broadcasts a full transform `Snapshot`
  (packed entity ids) to all clients.
- Clients: scripted inputs (ticks 0–199 `+X`, 200–399 forward/−Z,
  400–599 idle), kinematic planar prediction, snapshot reconciliation
  (snap if error > 0.25 m, else blend 10%), rendered interpolation
  between the last two snapshots.
- Virtual clock: `now_ms = tick * 1000 / 60`; a 500 ms settle drain
  after tick 600 flushes in-flight snapshots (no physics steps).

`max_divergence` is `max_i |client_predicted_after_final_reconcile −
server_final|`. `snapshots_received` counts applied snapshots
(100 broadcasts expected → ~98 after 2% loss).

## Limitations (v1)

Transform-only full snapshots (no delta compression); in-process
clients on a fake transport (not separate processes or real UDP);
prediction does not model contacts/gravity/jumps; no interest
management. See the `lib.rs` module docs for the full list.
