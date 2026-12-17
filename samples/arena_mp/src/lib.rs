//! Arena MP sample (Tier-6 application library): deterministic headless
//! 8-client authoritative arena simulation over the full `dabi_net`
//! transport seam (`PacketKind`/`Transport`/`PacketSim`/`FakeTransport`)
//! plus the `dabi_ecs` + `dabi_physics` server world.
//!
//! # Architecture (all in-process, virtual time, no real sockets)
//!
//! ```text
//! client i (ClientSim: predicted / rendered / buffers)
//!   │  InputPacket (unreliable, latest-wins)   ▲ Snapshot/full-or-delta (unreliable, newest tick wins)
//!   ▼                                          │
//! PacketSim<FakeTransport>  ◀── paired queues ──▶  PacketSim<FakeTransport>   (server endpoint i)
//!   client endpoint i                              server endpoint i ──▶ ECS World + PhysicsWorld
//! ```
//!
//! * One point-to-point [`FakeTransport`] pair per client, wrapped in a
//!   [`PacketSim`] on **each** endpoint with the Phase-8 preset
//!   (`SimConfig::default()`: 75 ms one-way, ±20 ms jitter, 2% loss).
//!   Delay/loss apply once per journey at the sender-side sim (see the
//!   `dabi_net::PacketSim` docs). Seeds are per client pair:
//!   client sim `0x9E37 + i * 1000`, server sim that base plus a fixed
//!   direction offset (`0x51F0`) so the two directions draw independent
//!   loss/jitter streams.
//! * **No `ReliableChannel` on either stream** (documented choice):
//!   inputs and snapshots are both latest-wins state streams — a lost
//!   input is superseded by the next tick's input 16 ms later, a lost
//!   snapshot by the next snapshot 100 ms later, and resending either
//!   would deliver *stale* state the receiver must drop anyway. Both
//!   streams therefore travel as `PacketKind::Unreliable` with explicit
//!   seqs (`send_with_seq`); staleness is additionally enforced from the
//!   payloads: the server keeps only the newest input tick per client,
//!   and a client drops any snapshot whose tick is not newer than the
//!   last applied one. The reliable-ordered lane remains available for
//!   future spawn/chat-class messages.
//! * `FakeTransport` is the labelled in-memory test/simulation transport
//!   from `dabi_net::test_support` (paired queues behind the real
//!   `Transport` seam) — deterministic, no sockets, no sleeps, no wall
//!   clock.
//!
//! # Real-socket mode (loopback UDP)
//!
//! [`UdpArenaServer`] + [`run_real_client`] run the same world, scripted
//! inputs, delta policy and reconciliation over real `UdpTransport`
//! sockets on 127.0.0.1 at wall-clock 60 Hz (no injected delay/loss),
//! bounded by a tick count and an idle timeout so neither side can
//! hang. The binary exposes `server`/`client` subcommands for this
//! mode (see `main.rs`); `tests/real_socket.rs` exercises two clients
//! against a threaded server on an ephemeral port and asserts final
//! divergence below the same `MAX_DIVERGENCE` the headless sim uses.
//! The only nondeterminism vs the virtual run is which server tick
//! consumes an input (0–2 ticks of loopback/scheduling lag), so
//! real-socket finals are close to, not bit-identical with, the
//! headless finals. The real-socket mode also supports the opt-in
//! `dabi_net` shared-secret admission gate
//! ([`RealServerConfig::expected_token`] / the `client_token` argument
//! of [`run_real_client`]): a token-carrying client sends one hello
//! right after binding, before any input, and the gate inside
//! `UdpTransport::poll_recv` (decode → session → hello → admission →
//! deliver) consumes hellos and drops non-hello packets from
//! unadmitted endpoints, so arena input parsing never sees a hello.
//! With no token on either side no hello is sent and the gate is open
//! — behaviour identical to the pre-token real-socket mode. The token
//! is a plaintext admission gate only, not authentication or
//! encryption (see the `dabi_net::SessionToken` docs).
//!
//! On top of that endpoint gate the server enforces an opt-in
//! distinct-client-id cap ([`RealServerConfig::max_clients`], the
//! `--max-clients` CLI flag): clients are keyed by the `client_id`
//! (`u8` on the wire, valid range `0..CLIENT_COUNT`) inside the input
//! payload, not by endpoint address, so in a tokenless/open transport
//! one endpoint could present many ids. The first input from a new id
//! is admitted only while fewer than `max_clients` distinct ids have
//! been admitted (`0` = unlimited, the default); further new ids are
//! rejected — counted in
//! [`RealServerOutcome::rejected_over_cap`], no session/peer state is
//! created for them, no snapshots are sent to them, and their inputs
//! do not refresh the idle timeout or count toward the
//! `expected_clients` physics-start gate (which waits for distinct
//! *admitted* ids). Already-admitted ids always pass, including after
//! going idle: the cap is sticky for the server's lifetime (no slot
//! freeing/eviction in v1). Layering: the `dabi_net` token gate runs
//! first inside `poll_recv`, so over-cap counting applies only to
//! inputs from endpoints that gate already admitted.
//!
//! # Server
//!
//! `dabi_ecs::World` + `dabi_physics::PhysicsWorld`: a static ground
//! slab (top face at `y = -1`) and 8 dynamic ball players (radius 0.5,
//! resting centre `y = ` [`REST_Y`] `-0.5`) spawned on a 4×2 grid above
//! the ground. Each 60 Hz tick: drain each client link's inputs (keep
//! newest tick per client), velocity-drive the player
//! (`set_linear_velocity([axis_x * SPEED, vy, -axis_z * SPEED])` with
//! `vy` read back and preserved, except a consumed jump input sets
//! `vy = ` [`JUMP_VELOCITY`] once), `step_fixed`, `sync_to_ecs`. Every
//! 6 ticks (10 Hz) the server broadcasts a kind-prefixed
//! `dabi_net::Snapshot` in the `*_any` wire format (all 8 player
//! transforms, packed entity ids, `Entity::to_packed`) to every
//! client: a delta against that client's last-sent snapshot when
//! the delta payload is strictly smaller than the full payload,
//! otherwise a full snapshot, and a forced full every
//! [`FORCED_FULL_BROADCAST_INTERVAL`] broadcasts. The stateless
//! `encode_snapshot_any`/`decode_snapshot_any` codec functions are
//! used directly (per-endpoint last-sent / last-applied baselines
//! are explicit fields), not the `SnapshotDeltas` tracker: the
//! tracker's fixed 60-tick/encode resync bound would let a client
//! starve for most of this 100-broadcast run after its first lost
//! delta, and its internal counters offer no arena-count-based
//! forced-full hook (only a full `reset()`), whereas the arena
//! policy here forces a full on broadcast indices divisible by
//! [`FORCED_FULL_BROADCAST_INTERVAL`] (10). That bounds recovery
//! after a lost delta to at most 9 further dropped broadcasts
//! (plus the lost packet itself) before the next forced full,
//! which `decode_snapshot_any` applies regardless of the client's
//! stale baseline. The static ground is level geometry, not a
//! replicated entity, so it is not in snapshots.
//!
//! # Clients (in-process, same virtual loop)
//!
//! Each client sends one [`InputPacket`] per tick from the deterministic
//! [`scripted_axis`] pattern and drives its own player through the
//! generic prediction core [`dabi_net::PredictionBuffer`] (headless and
//! real-socket modes alike): every tick applies the planar
//! [`PredictionInput`] through [`predict_arena_step`]
//! (`predicted += [axis_x, 0, -axis_z] * SPEED * dt`, y untouched;
//! prediction knows nothing about contacts, gravity, or jumps —
//! documented limitation), with client sequence numbers equal to client
//! ticks (`seq == tick`). Incoming snapshots are decoded against the
//! client's last *applied* snapshot baseline (a full ignores the
//! baseline; a delta requires the exact baseline tick) — a decode error
//! (baseline mismatch after a lost delta) drops that snapshot, counts it
//! in `decode_errors`, and leaves the baseline untouched until the next
//! forced full resyncs it. Stale ticks are dropped by
//! [`apply_snapshot_with_prediction`], which feeds the own entity's
//! authoritative position to [`PredictionBuffer::reconcile`] with the
//! snapshot tick as acknowledgement sequence (snapshots carry no
//! input-ack field, so the snapshot tick bounds what the server state
//! subsumes), drops pending inputs with `seq <= snapshot tick`, replays
//! the remaining pending inputs from the authoritative position, and
//! snaps to the replay only when its difference from the previous
//! prediction exceeds [`PREDICTION_EPSILON`] (otherwise the previous
//! prediction is kept; see `prediction_corrections` and
//! `prediction_replays`). `rendered` interpolates between the
//! previous/current snapshot positions by the fraction of the current
//! tick between their ticks (clamped to `[0, 1]`). The pure
//! [`reconcile_predicted`] snap-or-blend helper and one-shot
//! [`apply_snapshot`] wrapper remain for callers/tests, but the arena
//! client path uses the persistent prediction buffer.
//!
//! # Virtual clock and determinism
//!
//! There is no wall clock and no sleeping: tick `t` is stamped
//! `now_ms = t * 1000 / 60` (integer ms) and every `PacketSim` is
//! advanced to `now_ms` before sending that tick. After the 600-tick
//! run a 500 ms settle drain (virtual time only, no physics steps)
//! flushes in-flight snapshots so the received count reflects loss,
//! not cutoff. `FakeTransport` queues, seeded `PacketSim`s, and the
//! physics facade are deterministic, so two [`run_simulation`] calls
//! produce bit-identical finals (asserted in the tests on this host;
//! cross-platform lockstep is not claimed — see the physics docs).
//!
//! # Outcome metrics (documented definitions)
//!
//! * `server_final[i]` — authoritative ECS position of player `i` after
//!   the last physics step.
//! * `client_final[i]` — client `i`'s **predicted** position after the
//!   final reconciliation (the last applied snapshot).
//! * `max_divergence` — max over clients of
//!   `|client_final[i] − server_final[i]|` (Euclidean, meters).
//! * `snapshots_received[i]` — snapshots *applied* by client `i`
//!   (stale drops and sim losses are not counted).
//! * `snapshot_bytes_sent` — sum over every per-client broadcast of
//!   the kind-prefixed payload actually handed to the unreliable
//!   lane (`encode_snapshot_any` full or delta bytes).
//! * `full_bytes_baseline` — the same sum if every broadcast had
//!   been a kind-prefixed full (per broadcast:
//!   `encode_snapshot_any(full, None).len()`, i.e. the bare
//!   `encode_snapshot` length plus the one kind byte — the wire
//!   format actually on the lane, so the ratio is apples-to-apples
//!   and `sent <= baseline` holds by the size-choice construction).
//! * `decode_errors` — total over clients of snapshot payloads
//!   dropped at decode (baseline mismatch after a lost delta is
//!   the expected cause; packets lost inside `PacketSim` never
//!   reach decode and are not counted here).
//! * `prediction_corrections[i]` — reconciles of client `i` whose
//!   replay result differed from the previous predicted state by more
//!   than [`PREDICTION_EPSILON`] and was therefore adopted.
//! * `prediction_replays[i]` — total pending input commands replayed
//!   from authoritative snapshot positions across client `i`'s
//!   reconciles.
//!
//! # Limitations (v1, honest)
//!
//! Transform-only snapshots with delta compression against a
//! one-snapshot baseline (no component bitmask, no bit-packing or
//! quantization — unchanged entities are free, changed entities
//! cost the full 48-byte record); no acknowledgement/feedback
//! channel, so a lost delta makes every later delta fail decode
//! until the next forced full (at most 9 dropped broadcasts after
//! the loss at the 10-broadcast forced-full interval — roughly
//! 0.9 s at 10 Hz); the headless run's clients are in-process on a
//! fake transport over virtual time (the real-socket mode above is
//! wall-clock loopback with no simulated delay/loss); client
//! prediction is kinematic planar and does not predict physics
//! contacts, gravity, or jumps; snapshots carry no input-ack field so
//! reconciliation uses the snapshot tick as the acknowledgement
//! sequence (transient mispredictions around phase changes and input
//! latency are corrected by later snapshots — measured final
//! divergence 0.000094 m headless); prediction/reconciliation rolls
//! back and replays only the local player, remote entities stay
//! snapshot-interpolated; the prediction buffer refuses a new command
//! beyond [`PREDICTION_MAX_PENDING`] (no silent eviction), so an
//! unresponsive server for 128 ticks fails the real client loudly; no
//! interest management (every client receives every player);
//! spawn/despawn and the reliable lane are not exercised.

#![forbid(unsafe_code)]

use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use dabi_ecs::{Entity, World};
use dabi_math::{Transform3, Vec3};
use dabi_net::{
    EntitySnapshot, FakeTransport, NO_ACK_SENTINEL, PacketKind, PacketSim, PredictionBuffer,
    ReconcileOutcome, SessionToken, SimConfig, Snapshot, Transport, UdpTransport,
    decode_snapshot_any, encode_snapshot_any,
};
use dabi_physics::{
    BodyDesc, BodyId, BodyKind, ColliderShape, FIXED_DT, PhysicsBody, PhysicsWorld,
};

/// Number of players/clients in the arena.
pub const CLIENT_COUNT: usize = 8;
/// Fixed steps per run: 600 ticks at 60 Hz = 10 simulated seconds.
pub const TOTAL_STEPS: u32 = 600;
/// Planar drive speed at full axis deflection, meters/second.
pub const SPEED: f32 = 4.0;
/// Snapshot broadcast period in ticks: every 6 ticks = 10 Hz at 60 Hz.
pub const SNAPSHOT_INTERVAL_TICKS: u32 = 6;
/// Forced-full resync interval in broadcasts: a broadcast whose index
/// (`tick / SNAPSHOT_INTERVAL_TICKS`, starting at 0) is a multiple of
/// this value is always encoded as a kind-prefixed full snapshot, so
/// a client that lost a delta recovers at the next such broadcast —
/// after at most `FORCED_FULL_BROADCAST_INTERVAL - 1` decoded-and-
/// dropped deltas. (The `SnapshotDeltas` tracker in `dabi_net` uses
/// its own fixed 60 bound; see the module docs for why this arena
/// uses the stateless codec with its own interval instead.)
pub const FORCED_FULL_BROADCAST_INTERVAL: u32 = 10;
/// Ball radius in meters.
pub const BALL_RADIUS: f32 = 0.5;
/// Resting ball-centre height: ground top (`-1`) + radius (`0.5`).
pub const REST_Y: f32 = -0.5;
/// Upward velocity set on a consumed jump input, meters/second.
pub const JUMP_VELOCITY: f32 = 6.0;
/// Prediction error above which reconciliation snaps to authoritative
/// (used by the legacy pure [`reconcile_predicted`] helper).
pub const RECONCILE_SNAP_DISTANCE: f32 = 0.25;
/// Blend factor toward authoritative when the error is at/below
/// [`RECONCILE_SNAP_DISTANCE`] (used by the legacy pure
/// [`reconcile_predicted`] helper).
pub const RECONCILE_BLEND: f32 = 0.1;
/// Pending-command cap for each client's [`PredictionBuffer`] (headless and
/// real-socket modes). At the arena's ~5-tick snapshot lag this leaves wide
/// headroom while refusing unbounded growth against an unresponsive server.
pub const PREDICTION_MAX_PENDING: usize = 128;
/// Reconcile difference threshold in meters: replay differences at or below
/// this are treated as floating-point noise and the previous predicted state
/// is kept; larger differences snap to the replayed state.
pub const PREDICTION_EPSILON: f32 = 1.0e-4;
/// Virtual settle steps after the run (500 ms) draining in-flight packets.
const SETTLE_STEPS: u32 = 30;
/// Minimum applied snapshots per client for `run_simulation` to succeed.
/// 100 broadcasts at 2% loss expect ~98 applied; 50 is the hard failure
/// floor (the tests assert the tighter ≥ 90 band).
const MIN_SNAPSHOTS: usize = 50;
/// Maximum accepted final divergence in meters (tests assert the same).
const MAX_DIVERGENCE: f32 = 0.5;
/// Wire size of an encoded [`InputPacket`]: u8 + u32 + f32 + f32 + u8.
const INPUT_PACKET_LEN: usize = 14;

/// One client's per-tick input, sent client → server (unreliable).
///
/// Wire layout (14 bytes, little-endian): `client_id u8`, `tick u32`,
/// `axis_x f32`, `axis_z f32`, `jump u8` (0 or 1). Axes must be finite
/// with absolute value ≤ 1 (`axis_z = +1` is forward; the server negates
/// it into `-Z` velocity, matching the `action_3d` sample convention).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InputPacket {
    /// Owning client id (`0..CLIENT_COUNT` in this sample).
    pub client_id: u8,
    /// Client tick this input was produced at (newest-wins key).
    pub tick: u32,
    /// Strafe axis in `[-1, 1]` (`+1` = +X).
    pub axis_x: f32,
    /// Forward axis in `[-1, 1]` (`+1` = forward = −Z).
    pub axis_z: f32,
    /// Jump press edge for this tick.
    pub jump: bool,
}

/// Encode one input packet (14 bytes).
///
/// # Errors
/// Returns `Err` if either axis is non-finite or outside `[-1, 1]`.
pub fn encode_input_packet(packet: &InputPacket) -> Result<Vec<u8>, String> {
    for (name, axis) in [("axis_x", packet.axis_x), ("axis_z", packet.axis_z)] {
        if !axis.is_finite() || axis.abs() > 1.0 {
            return Err(format!(
                "input {name} must be finite in [-1, 1], got {axis}"
            ));
        }
    }
    let mut out = Vec::with_capacity(INPUT_PACKET_LEN);
    out.push(packet.client_id);
    out.extend_from_slice(&packet.tick.to_le_bytes());
    out.extend_from_slice(&packet.axis_x.to_le_bytes());
    out.extend_from_slice(&packet.axis_z.to_le_bytes());
    out.push(u8::from(packet.jump));
    Ok(out)
}

/// Decode one input packet. Strict: exactly 14 bytes, jump byte 0/1,
/// axes finite in `[-1, 1]` — everything else is `Err`, never a panic.
///
/// # Errors
/// Returns `Err` naming the malformed field.
pub fn decode_input_packet(bytes: &[u8]) -> Result<InputPacket, String> {
    if bytes.len() != INPUT_PACKET_LEN {
        return Err(format!(
            "input packet must be exactly {INPUT_PACKET_LEN} bytes, got {}",
            bytes.len()
        ));
    }
    let client_id = bytes[0];
    let tick = u32::from_le_bytes([bytes[1], bytes[2], bytes[3], bytes[4]]);
    let axis_x = f32::from_le_bytes([bytes[5], bytes[6], bytes[7], bytes[8]]);
    let axis_z = f32::from_le_bytes([bytes[9], bytes[10], bytes[11], bytes[12]]);
    let jump = match bytes[13] {
        0 => false,
        1 => true,
        other => return Err(format!("input jump byte must be 0 or 1, got {other}")),
    };
    for (name, axis) in [("axis_x", axis_x), ("axis_z", axis_z)] {
        if !axis.is_finite() || axis.abs() > 1.0 {
            return Err(format!(
                "input {name} must be finite in [-1, 1], got {axis}"
            ));
        }
    }
    Ok(InputPacket {
        client_id,
        tick,
        axis_x,
        axis_z,
        jump,
    })
}

/// Deterministic per-client input script:
/// ticks `0..200` drive `+X`, ticks `200..400` drive forward (`axis_z =
/// +1`, i.e. −Z), ticks `400..600` idle. Client 0 additionally presses
/// jump on tick 150 exactly (the server applies a consumed jump input
/// once; see the module docs).
#[must_use]
pub fn scripted_axis(client: usize, tick: u32) -> (f32, f32, bool) {
    let (axis_x, axis_z) = if tick < 200 {
        (1.0, 0.0)
    } else if tick < 400 {
        (0.0, 1.0)
    } else {
        (0.0, 0.0)
    };
    let jump = client == 0 && tick == 150;
    (axis_x, axis_z, jump)
}

/// Client-side view of one simulated player. Only the documented fields:
/// interpolation history lives in [`InterpolationBuffers`]; pending
/// prediction inputs live in the persistent
/// [`PredictionBuffer`] owned by the client loop.
#[derive(Debug, Clone, PartialEq)]
pub struct ClientSim {
    /// Client/player index (`0..CLIENT_COUNT`).
    pub id: usize,
    /// Kinematic predicted position of the own player (meters): latest
    /// [`PredictionBuffer`] state after local apply/reconcile replay.
    pub predicted: [f32; 3],
    /// Interpolated render position between the last two snapshots.
    pub rendered: [f32; 3],
    /// Snapshots applied so far (stale ticks dropped, not counted).
    pub snapshots_received: usize,
    /// Tick of the last applied snapshot (0 before the first applies;
    /// tick-0 snapshots are still accepted — see [`apply_snapshot`]).
    pub last_snapshot_tick: u32,
}

/// Previous/current authoritative snapshot positions for interpolation,
/// plus a reconciliation snap counter (diagnostics/tests).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InterpolationBuffers {
    /// Position from the snapshot before the latest applied one.
    pub prev_pos: [f32; 3],
    /// Position from the latest applied snapshot.
    pub curr_pos: [f32; 3],
    /// Tick of the previous applied snapshot.
    pub prev_tick: u32,
    /// Tick of the latest applied snapshot.
    pub curr_tick: u32,
    /// How many reconciliations corrected beyond [`PREDICTION_EPSILON`].
    pub corrections: usize,
}

impl InterpolationBuffers {
    /// Buffers seeded at `pos` (prev = curr = pos, both ticks 0).
    #[must_use]
    pub const fn new(pos: [f32; 3]) -> Self {
        Self {
            prev_pos: pos,
            curr_pos: pos,
            prev_tick: 0,
            curr_tick: 0,
            corrections: 0,
        }
    }
}

/// Euclidean distance between two positions (meters).
fn distance3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// Planar movement command carried by the client prediction buffer. Jump is
/// deliberately excluded: prediction is kinematic and does not model
/// gravity, contacts, or jumps (see the module docs).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PredictionInput {
    /// Strafe axis in `[-1, 1]` (`+1` = +X).
    pub axis_x: f32,
    /// Forward axis in `[-1, 1]` (`+1` = forward = −Z).
    pub axis_z: f32,
}

/// Deterministic client prediction step used by the arena's
/// [`PredictionBuffer`]: `pos += [axis_x, 0, -axis_z] * SPEED * FIXED_DT`,
/// leaving `y` untouched (the planar kinematic model).
#[must_use]
pub fn predict_arena_step(state: &[f32; 3], input: &PredictionInput) -> [f32; 3] {
    let mut next = *state;
    next[0] += input.axis_x * SPEED * FIXED_DT;
    next[2] += -input.axis_z * SPEED * FIXED_DT;
    next
}

fn prediction_difference(a: &[f32; 3], b: &[f32; 3]) -> f32 {
    distance3(*a, *b)
}

/// Apply one client tick's planar input through the prediction buffer,
/// enforcing `seq == tick` (the invariant that lets reconciliation use the
/// snapshot tick as acknowledgement sequence) and copying the new predicted
/// state onto `client.predicted`.
fn apply_prediction_tick(
    prediction: &mut PredictionBuffer<[f32; 3], PredictionInput>,
    client: &mut ClientSim,
    client_id: usize,
    input: PredictionInput,
    tick: u32,
) -> Result<(), String> {
    let mut simulate = predict_arena_step;
    let (seq, state) = prediction
        .apply_local(input, &mut simulate)
        .map_err(|error| format!("client {client_id} prediction: {error}"))?;
    if seq != tick {
        return Err(format!(
            "client {client_id} prediction seq {seq} does not match tick {tick}"
        ));
    }
    client.predicted = state;
    Ok(())
}

/// Reconcile a predicted position toward the authoritative one (legacy pure
/// helper retained for callers/tests): error > [`RECONCILE_SNAP_DISTANCE`]
/// snaps exactly to authoritative; otherwise blends [`RECONCILE_BLEND`] of
/// the remaining error per call. The arena client path now reconciles via
/// [`PredictionBuffer`] replay instead (see [`apply_snapshot_with_prediction`]).
#[must_use]
pub fn reconcile_predicted(predicted: [f32; 3], authoritative: [f32; 3]) -> [f32; 3] {
    if distance3(predicted, authoritative) > RECONCILE_SNAP_DISTANCE {
        authoritative
    } else {
        [
            predicted[0] + (authoritative[0] - predicted[0]) * RECONCILE_BLEND,
            predicted[1] + (authoritative[1] - predicted[1]) * RECONCILE_BLEND,
            predicted[2] + (authoritative[2] - predicted[2]) * RECONCILE_BLEND,
        ]
    }
}

/// Rendered position between the buffered snapshots at `current_tick`:
/// linear interpolation by the fraction of the way from `prev_tick` to
/// `curr_tick`, clamped to `[0, 1]` (at/after `curr_tick` the rendered
/// position is `curr_pos`).
#[must_use]
#[allow(clippy::cast_precision_loss)] // tick spans are small; alpha is a clamped ratio
pub fn rendered_position(buffers: &InterpolationBuffers, current_tick: u32) -> [f32; 3] {
    if buffers.curr_tick > buffers.prev_tick {
        let span = (buffers.curr_tick - buffers.prev_tick) as f32;
        let alpha =
            ((current_tick.saturating_sub(buffers.prev_tick)) as f32 / span).clamp(0.0, 1.0);
        [
            buffers.prev_pos[0] + (buffers.curr_pos[0] - buffers.prev_pos[0]) * alpha,
            buffers.prev_pos[1] + (buffers.curr_pos[1] - buffers.prev_pos[1]) * alpha,
            buffers.prev_pos[2] + (buffers.curr_pos[2] - buffers.prev_pos[2]) * alpha,
        ]
    } else {
        buffers.curr_pos
    }
}

/// Refresh `client.rendered` from `buffers` at `current_tick`.
pub fn update_rendered(client: &mut ClientSim, buffers: &InterpolationBuffers, current_tick: u32) {
    client.rendered = rendered_position(buffers, current_tick);
}

/// Apply one incoming snapshot using a persistent [`PredictionBuffer`].
/// Returns `None` iff the snapshot is stale or does not contain
/// `own_entity`; otherwise `Some(outcome)` with the reconcile details.
///
/// Pure with respect to its arguments (no I/O, no clock): a snapshot
/// whose tick is not newer than the last applied tick is stale and
/// dropped (nothing mutated) — this is also the guard against `PacketSim`
/// jitter reordering snapshots. A snapshot not containing `own_entity` is
/// likewise dropped. On apply: buffers shift (prev ← curr ← authoritative
/// own position), the authoritative own position is fed to
/// [`PredictionBuffer::reconcile`] with the snapshot tick as acknowledgement
/// sequence (client local command seqs equal client ticks; snapshots carry no
/// input-ack field, so the snapshot tick bounds what the server state
/// subsumes), the unacknowledged pending inputs are replayed through
/// [`predict_arena_step`], and the outcome state becomes `client.predicted`
/// (`buffers.corrections` counts outcomes with `corrected == true`).
/// `rendered` is set to the authoritative position here; call
/// [`update_rendered`] per tick for the interpolated value.
pub fn apply_snapshot_with_prediction(
    client: &mut ClientSim,
    buffers: &mut InterpolationBuffers,
    prediction: &mut PredictionBuffer<[f32; 3], PredictionInput>,
    snap: &Snapshot,
    own_entity: u64,
) -> Option<ReconcileOutcome<[f32; 3]>> {
    if client.snapshots_received > 0 && snap.tick <= client.last_snapshot_tick {
        return None;
    }
    let authoritative = snap
        .entities
        .iter()
        .find(|entry| entry.entity == own_entity)
        .map(|entry| entry.translation)?;
    if client.snapshots_received == 0 {
        buffers.prev_pos = authoritative;
        buffers.curr_pos = authoritative;
        buffers.prev_tick = snap.tick;
        buffers.curr_tick = snap.tick;
    } else {
        buffers.prev_pos = buffers.curr_pos;
        buffers.prev_tick = buffers.curr_tick;
        buffers.curr_pos = authoritative;
        buffers.curr_tick = snap.tick;
    }
    let mut simulate = predict_arena_step;
    let outcome = prediction.reconcile(
        authoritative,
        snap.tick,
        PREDICTION_EPSILON,
        &mut simulate,
        prediction_difference,
    );
    if outcome.corrected {
        buffers.corrections += 1;
    }
    client.predicted = outcome.state;
    client.last_snapshot_tick = snap.tick;
    client.snapshots_received += 1;
    client.rendered = authoritative;
    Some(outcome)
}

/// Apply one incoming snapshot to a client. Returns `true` iff applied.
///
/// Convenience wrapper around [`apply_snapshot_with_prediction`] using a
/// fresh one-shot [`PredictionBuffer`] seeded at `client.predicted` (so
/// there are no pending commands to replay; a differing authoritative state
/// snaps to authoritative, a state within [`PREDICTION_EPSILON`] keeps the
/// prediction). Persistent clients call
/// [`apply_snapshot_with_prediction`] with their own buffer instead.
pub fn apply_snapshot(
    client: &mut ClientSim,
    buffers: &mut InterpolationBuffers,
    snap: &Snapshot,
    own_entity: u64,
) -> bool {
    let mut prediction = PredictionBuffer::new(client.predicted, PREDICTION_MAX_PENDING);
    apply_snapshot_with_prediction(client, buffers, &mut prediction, snap, own_entity).is_some()
}

/// Outcome of one [`run_simulation`] run (see the module docs for the
/// exact metric definitions).
#[derive(Debug, Clone, PartialEq)]
pub struct SimOutcome {
    /// Authoritative final positions, in player order.
    pub server_final: Vec<[f32; 3]>,
    /// Client predicted positions after the final reconciliation, in
    /// client order.
    pub client_final: Vec<[f32; 3]>,
    /// Max over clients of `|client_final − server_final|` (meters).
    pub max_divergence: f32,
    /// Applied snapshot counts per client, in client order.
    pub snapshots_received: Vec<usize>,
    /// Fixed steps executed (always [`TOTAL_STEPS`] on success; the
    /// virtual settle drain after the run is not counted as steps).
    pub steps: u32,
    /// Sum over every per-client broadcast of the kind-prefixed
    /// (`*_any`) payload bytes actually sent on the unreliable lane.
    pub snapshot_bytes_sent: usize,
    /// Sum over the same broadcasts of the kind-prefixed full
    /// payload length (`encode_snapshot_any(full, None).len()`ed
    /// per broadcast and client) — the no-delta baseline the sent
    /// total is compared against.
    pub full_bytes_baseline: usize,
    /// Total snapshot payloads dropped at decode across all clients
    /// (expected cause: baseline mismatch after a lost delta,
    /// recovered at the next forced full).
    pub decode_errors: usize,
    /// Prediction reconciles that corrected beyond [`PREDICTION_EPSILON`]
    /// per client, in client order.
    pub prediction_corrections: Vec<usize>,
    /// Total pending input commands replayed during reconciles per client,
    /// in client order.
    pub prediction_replays: Vec<u64>,
}

struct PlayerRec {
    entity: Entity,
    packed: u64,
    body: BodyId,
}

struct ClientEndpoint {
    sim: PacketSim<FakeTransport>,
    client: ClientSim,
    buffers: InterpolationBuffers,
    /// Persistent prediction buffer: pending local inputs keyed by tick
    /// (client seq == tick) with replay reconciliation on snapshots.
    prediction: PredictionBuffer<[f32; 3], PredictionInput>,
    /// Count of reconciles that corrected beyond [`PREDICTION_EPSILON`].
    prediction_corrections: usize,
    /// Total pending commands replayed across reconciles.
    prediction_replays: u64,
    tx_seq: u32,
    server_addr: SocketAddr,
    /// Last *applied* decoded snapshot: the baseline the next delta
    /// must be encoded against. `None` until the first snapshot
    /// applies (a delta before that fails decode and is counted).
    snapshot_baseline: Option<Snapshot>,
    /// Payloads dropped at decode (baseline mismatch after loss).
    decode_errors: usize,
}

struct ServerEndpoint {
    sim: PacketSim<FakeTransport>,
    tx_seq: u32,
    client_addr: SocketAddr,
    /// Last snapshot *sent* to this client: the baseline the next
    /// delta for this client is encoded against. Advances on every
    /// successful send whether or not `PacketSim` later loses the
    /// packet — that divergence is exactly the loss case the forced
    /// fulls recover from.
    snapshot_baseline: Option<Snapshot>,
}

#[allow(clippy::cast_precision_loss)] // grid indices are 0..=3, exact in f32
fn spawn_position(index: usize) -> [f32; 3] {
    let column = u32::try_from(index % 4).unwrap_or(0);
    let row = u32::try_from(index / 4).unwrap_or(0);
    [
        -6.0 + (column as f32) * 4.0,
        REST_Y + 1.0,
        -2.0 + (row as f32) * 4.0,
    ]
}

fn server_addr(index: usize) -> SocketAddr {
    let offset = u16::try_from(index).unwrap_or(0);
    SocketAddr::from(([127, 0, 0, 1], 20_000u16.wrapping_add(offset)))
}

fn client_addr(index: usize) -> SocketAddr {
    let offset = u16::try_from(index).unwrap_or(0);
    SocketAddr::from(([127, 0, 0, 1], 21_000u16.wrapping_add(offset)))
}

fn entity_position(ecs: &World, entity: Entity) -> Result<[f32; 3], String> {
    ecs.get::<Transform3>(entity)
        .map(|transform| transform.translation.to_array())
        .ok_or_else(|| "player entity lost its Transform3".to_string())
}

/// Drain every snapshot a client link currently offers, applying fresh
/// ones. Each payload is decoded against the last applied baseline
/// (fulls ignore it; deltas require its exact tick). A decode error —
/// the expected case is a baseline mismatch after a lost delta — is
/// *not* a hard failure: the snapshot is dropped, `decode_errors`
/// increments, the baseline stays untouched, and the next forced
/// full resyncs it. The baseline advances only when a decoded
/// snapshot actually applies (never backwards on a stale tick).
fn drain_client_snapshots(
    endpoint: &mut ClientEndpoint,
    own_entity: u64,
    now_ms: u64,
    current_tick: u32,
) {
    while let Some((_src, kind, _header, payload)) = endpoint.sim.poll_recv(now_ms) {
        if kind != PacketKind::Unreliable {
            continue;
        }
        let snap = match decode_snapshot_any(&payload, endpoint.snapshot_baseline.as_ref()) {
            Ok(snap) => snap,
            Err(_decode) => {
                endpoint.decode_errors += 1;
                continue;
            }
        };
        let applied = apply_snapshot_with_prediction(
            &mut endpoint.client,
            &mut endpoint.buffers,
            &mut endpoint.prediction,
            &snap,
            own_entity,
        );
        if let Some(outcome) = applied {
            if outcome.corrected {
                endpoint.prediction_corrections += 1;
            }
            endpoint.prediction_replays = endpoint
                .prediction_replays
                .saturating_add(u64::from(outcome.replayed));
            endpoint.snapshot_baseline = Some(snap);
        }
        update_rendered(&mut endpoint.client, &endpoint.buffers, current_tick);
    }
}

/// Static ground + 8 dynamic ball players (see the module docs).
fn build_server_world() -> Result<(PhysicsWorld, World, Vec<PlayerRec>), String> {
    let mut physics = PhysicsWorld::new();
    let mut ecs = World::new();
    let ground_body = physics
        .spawn_body(&BodyDesc {
            position: [0.0, -1.5, 0.0],
            kind: BodyKind::Static,
            shape: ColliderShape::Cuboid {
                // Top face at y = -1.5 + 0.5 = -1.
                half_extents: [30.0, 0.5, 30.0],
            },
            ..Default::default()
        })
        .map_err(|e| format!("spawn ground body: {e}"))?;
    let ground_entity = ecs.spawn();
    ecs.insert(
        ground_entity,
        Transform3::from_translation(Vec3::new(0.0, -1.5, 0.0)),
    )
    .map_err(|e| format!("insert ground transform: {e}"))?;
    ecs.insert(ground_entity, PhysicsBody { id: ground_body })
        .map_err(|e| format!("insert ground PhysicsBody: {e}"))?;

    let mut players: Vec<PlayerRec> = Vec::with_capacity(CLIENT_COUNT);
    for index in 0..CLIENT_COUNT {
        let spawn = spawn_position(index);
        let body = physics
            .spawn_body(&BodyDesc {
                position: spawn,
                kind: BodyKind::Dynamic,
                shape: ColliderShape::Ball {
                    radius: BALL_RADIUS,
                },
                ..Default::default()
            })
            .map_err(|e| format!("spawn player {index} body: {e}"))?;
        let entity = ecs.spawn();
        ecs.insert(
            entity,
            Transform3::from_translation(Vec3::new(spawn[0], spawn[1], spawn[2])),
        )
        .map_err(|e| format!("insert player {index} transform: {e}"))?;
        ecs.insert(entity, PhysicsBody { id: body })
            .map_err(|e| format!("insert player {index} PhysicsBody: {e}"))?;
        players.push(PlayerRec {
            entity,
            packed: entity.to_packed(),
            body,
        });
    }
    Ok((physics, ecs, players))
}

/// One `FakeTransport` pair + `PacketSim` stack per client (see module docs
/// for the seed derivation).
fn build_endpoints() -> (Vec<ClientEndpoint>, Vec<ServerEndpoint>) {
    let mut clients: Vec<ClientEndpoint> = Vec::with_capacity(CLIENT_COUNT);
    let mut servers: Vec<ServerEndpoint> = Vec::with_capacity(CLIENT_COUNT);
    for index in 0..CLIENT_COUNT {
        let (server_fake, client_fake) =
            FakeTransport::pair_with_addrs(server_addr(index), client_addr(index));
        let index_u32 = u32::try_from(index).unwrap_or(0);
        let client_seed = 0x9E37u32.wrapping_add(index_u32.wrapping_mul(1000));
        let server_seed = client_seed.wrapping_add(0x51F0);
        let spawn = spawn_position(index);
        let predicted = [spawn[0], REST_Y, spawn[2]];
        clients.push(ClientEndpoint {
            sim: PacketSim::new(client_fake, SimConfig::default(), client_seed),
            client: ClientSim {
                id: index,
                predicted,
                rendered: predicted,
                snapshots_received: 0,
                last_snapshot_tick: 0,
            },
            buffers: InterpolationBuffers::new(predicted),
            prediction: PredictionBuffer::new(predicted, PREDICTION_MAX_PENDING),
            prediction_corrections: 0,
            prediction_replays: 0,
            tx_seq: 0,
            server_addr: server_addr(index),
            snapshot_baseline: None,
            decode_errors: 0,
        });
        servers.push(ServerEndpoint {
            sim: PacketSim::new(server_fake, SimConfig::default(), server_seed),
            tx_seq: 0,
            client_addr: client_addr(index),
            snapshot_baseline: None,
        });
    }
    (clients, servers)
}

fn advance_all(clients: &mut [ClientEndpoint], servers: &mut [ServerEndpoint], now_ms: u64) {
    for endpoint in clients.iter_mut() {
        endpoint.sim.advance_time(now_ms);
    }
    for endpoint in servers.iter_mut() {
        endpoint.sim.advance_time(now_ms);
    }
}

fn pump_clients(clients: &mut [ClientEndpoint], players: &[PlayerRec], now_ms: u64, tick: u32) {
    for (index, endpoint) in clients.iter_mut().enumerate() {
        drain_client_snapshots(endpoint, players[index].packed, now_ms, tick);
    }
}

/// Drain one server link's inputs; newest tick per client wins.
fn drain_server_inputs(
    endpoint: &mut ServerEndpoint,
    index: usize,
    latest_input: &mut [Option<InputPacket>],
    now_ms: u64,
) -> Result<(), String> {
    while let Some((_src, kind, _header, payload)) = endpoint.sim.poll_recv(now_ms) {
        if kind != PacketKind::Unreliable {
            continue;
        }
        let input = decode_input_packet(&payload).map_err(|e| format!("input decode: {e}"))?;
        if usize::from(input.client_id) != index {
            continue; // misrouted packet on this pair: drop
        }
        let is_newer = match latest_input[index] {
            None => true,
            Some(previous) => input.tick > previous.tick,
        };
        if is_newer {
            latest_input[index] = Some(input);
        }
    }
    Ok(())
}

/// Velocity-drive each player from its latest consumed input.
fn drive_players(
    physics: &mut PhysicsWorld,
    players: &[PlayerRec],
    latest_input: &[Option<InputPacket>],
    consumed_tick: &mut [Option<u32>],
) -> Result<(), String> {
    for (index, player) in players.iter().enumerate() {
        let Some(input) = latest_input[index] else {
            continue;
        };
        if consumed_tick[index] == Some(input.tick) {
            continue; // same input still latest: velocity persists, no re-jump
        }
        consumed_tick[index] = Some(input.tick);
        let velocity = physics
            .body_linear_velocity(player.body)
            .map_err(|e| format!("read player {index} velocity: {e}"))?;
        let mut vy = velocity[1];
        if input.jump {
            let position = physics
                .body_position(player.body)
                .map_err(|e| format!("read player {index} position: {e}"))?;
            if position[1] <= REST_Y + 0.25 && vy <= 0.5 {
                vy = JUMP_VELOCITY;
            }
        }
        physics
            .set_linear_velocity(
                player.body,
                [input.axis_x * SPEED, vy, -input.axis_z * SPEED],
            )
            .map_err(|e| format!("drive player {index}: {e}"))?;
    }
    Ok(())
}

/// Byte counters accumulated across all broadcasts (see
/// [`SimOutcome::snapshot_bytes_sent`] / [`SimOutcome::full_bytes_baseline`]).
#[derive(Debug, Default)]
struct SnapshotByteCounters {
    sent: usize,
    full_baseline: usize,
}

/// One encoded broadcast payload plus the kind-prefixed full length
/// for the same snapshot (the per-broadcast baseline contribution).
struct BroadcastEncoding {
    payload: Vec<u8>,
    full_len: usize,
}

/// Encode one broadcast snapshot for one client with the stateless
/// `*_any` codec (see the module docs for why the `SnapshotDeltas`
/// tracker is not used here):
///
/// * forced full when `broadcast_index` is a multiple of
///   [`FORCED_FULL_BROADCAST_INTERVAL`], when there is no baseline,
///   or when the baseline tick is not strictly older than `full`
///   (mirrors the tracker's rule);
/// * otherwise a delta against `baseline` iff it is strictly
///   smaller than the kind-prefixed full payload (the tracker's
///   size-choice rule, restated statelessly), else a full.
///
/// The strictly-smaller rule is what makes
/// `snapshot_bytes_sent <= full_bytes_baseline` hold by
/// construction: every payload is at most the full length.
fn encode_broadcast_payload(
    full: &Snapshot,
    baseline: Option<&Snapshot>,
    broadcast_index: u32,
) -> Result<BroadcastEncoding, String> {
    let full_bytes =
        encode_snapshot_any(full, None).map_err(|e| format!("snapshot encode: {e}"))?;
    let full_len = full_bytes.len();
    let forced_full = broadcast_index.is_multiple_of(FORCED_FULL_BROADCAST_INTERVAL);
    let Some(baseline) = baseline else {
        return Ok(BroadcastEncoding {
            payload: full_bytes,
            full_len,
        });
    };
    if forced_full || baseline.tick >= full.tick {
        return Ok(BroadcastEncoding {
            payload: full_bytes,
            full_len,
        });
    }
    let delta =
        encode_snapshot_any(full, Some(baseline)).map_err(|e| format!("snapshot encode: {e}"))?;
    let payload = if delta.len() < full_len {
        delta
    } else {
        full_bytes
    };
    Ok(BroadcastEncoding { payload, full_len })
}

/// Broadcast one snapshot of all players to every client: per
/// client, a delta against that client's last-sent baseline when
/// it wins on size (forced fulls every
/// [`FORCED_FULL_BROADCAST_INTERVAL`] broadcasts — see
/// [`encode_broadcast_payload`]), sent on the existing unreliable
/// lane. Byte counters accumulate the payload sent and the
/// kind-prefixed full length it is compared against.
/// Snapshot of all players' current ECS transforms at `tick`, in
/// player order (the real-socket clients rely on this order to find
/// their own entity in the first snapshot they decode).
fn build_snapshot(ecs: &World, players: &[PlayerRec], tick: u32) -> Result<Snapshot, String> {
    let mut entities = Vec::with_capacity(players.len());
    for player in players {
        let transform = ecs
            .get::<Transform3>(player.entity)
            .ok_or_else(|| "player entity lost its Transform3".to_string())?;
        entities.push(EntitySnapshot {
            entity: player.packed,
            translation: transform.translation.to_array(),
            rotation_xyzw: transform.rotation.to_array(),
            scale: transform.scale.to_array(),
        });
    }
    Ok(Snapshot { tick, entities })
}

fn broadcast_snapshot(
    ecs: &World,
    players: &[PlayerRec],
    servers: &mut [ServerEndpoint],
    tick: u32,
    broadcast_index: u32,
    counters: &mut SnapshotByteCounters,
) -> Result<(), String> {
    let snapshot = build_snapshot(ecs, players, tick)?;
    for endpoint in servers.iter_mut() {
        let encoding = encode_broadcast_payload(
            &snapshot,
            endpoint.snapshot_baseline.as_ref(),
            broadcast_index,
        )?;
        endpoint
            .sim
            .send_with_seq(
                endpoint.client_addr,
                PacketKind::Unreliable,
                endpoint.tx_seq,
                NO_ACK_SENTINEL,
                0,
                &encoding.payload,
            )
            .map_err(|e| format!("snapshot broadcast: {e}"))?;
        endpoint.tx_seq = endpoint.tx_seq.wrapping_add(1);
        endpoint.snapshot_baseline = Some(snapshot.clone());
        counters.sent = counters.sent.saturating_add(encoding.payload.len());
        counters.full_baseline = counters.full_baseline.saturating_add(encoding.full_len);
    }
    Ok(())
}

/// Virtual settle drain after the run (no physics steps).
fn settle_drain(
    clients: &mut [ClientEndpoint],
    servers: &mut [ServerEndpoint],
    players: &[PlayerRec],
) {
    for settle_tick in TOTAL_STEPS..TOTAL_STEPS + SETTLE_STEPS {
        let now_ms = u64::from(settle_tick) * 1000 / 60;
        advance_all(clients, servers, now_ms);
        // Server polls flush due snapshots (and any late inputs, dropped).
        for endpoint in servers.iter_mut() {
            while endpoint.sim.poll_recv(now_ms).is_some() {}
        }
        pump_clients(clients, players, now_ms, settle_tick);
    }
}

/// Final positions + divergence + hard checks (see the module docs).
fn build_outcome(
    ecs: &World,
    players: &[PlayerRec],
    clients: &[ClientEndpoint],
    counters: &SnapshotByteCounters,
) -> Result<SimOutcome, String> {
    let mut server_final: Vec<[f32; 3]> = Vec::with_capacity(CLIENT_COUNT);
    for player in players {
        server_final.push(entity_position(ecs, player.entity)?);
    }
    let client_final: Vec<[f32; 3]> = clients
        .iter()
        .map(|endpoint| endpoint.client.predicted)
        .collect();
    let snapshots_received: Vec<usize> = clients
        .iter()
        .map(|endpoint| endpoint.client.snapshots_received)
        .collect();

    for (index, position) in server_final.iter().enumerate() {
        if !position.iter().all(|v| v.is_finite()) {
            return Err(format!(
                "player {index} final position non-finite: {position:?}"
            ));
        }
        if (position[1] - REST_Y).abs() > 0.06 {
            return Err(format!(
                "player {index} not grounded at end: y={} (resting {REST_Y} +- 0.06)",
                position[1]
            ));
        }
    }
    let mut max_divergence: f32 = 0.0;
    for (index, (client_pos, server_pos)) in
        client_final.iter().zip(server_final.iter()).enumerate()
    {
        if !client_pos.iter().all(|v| v.is_finite()) {
            return Err(format!(
                "client {index} final position non-finite: {client_pos:?}"
            ));
        }
        let divergence = distance3(*client_pos, *server_pos);
        if divergence > max_divergence {
            max_divergence = divergence;
        }
    }
    if max_divergence > MAX_DIVERGENCE {
        return Err(format!(
            "max divergence {max_divergence} exceeds {MAX_DIVERGENCE} m: \
             server={server_final:?} client={client_final:?}"
        ));
    }
    for (index, count) in snapshots_received.iter().enumerate() {
        if *count < MIN_SNAPSHOTS {
            return Err(format!(
                "client {index} applied only {count} snapshots (minimum {MIN_SNAPSHOTS})"
            ));
        }
    }
    let snapshot_bytes_sent = counters.sent;
    let full_bytes_baseline = counters.full_baseline;
    let decode_errors: usize = clients.iter().map(|endpoint| endpoint.decode_errors).sum();
    let prediction_corrections: Vec<usize> = clients
        .iter()
        .map(|endpoint| endpoint.prediction_corrections)
        .collect();
    let prediction_replays: Vec<u64> = clients
        .iter()
        .map(|endpoint| endpoint.prediction_replays)
        .collect();
    if snapshot_bytes_sent == 0 || full_bytes_baseline == 0 {
        return Err(format!(
            "snapshot byte counters empty: sent={snapshot_bytes_sent} \
             full_baseline={full_bytes_baseline}"
        ));
    }
    // Size-choice invariant: every payload is at most the full
    // length, so the delta total can never exceed the baseline.
    if snapshot_bytes_sent > full_bytes_baseline {
        return Err(format!(
            "snapshot_bytes_sent {snapshot_bytes_sent} exceeds \
             full_bytes_baseline {full_bytes_baseline} (size-choice invariant)"
        ));
    }
    // The delta adoption must actually win somewhere in this
    // scenario (the idle phase produces smaller deltas; see the
    // test for the measured ratio and why it is not lower). On
    // this host the ratio is 271712 / 314400 ≈ 0.864: from tick
    // ~450 translations are static, but 3 of 8 balls keep rolling
    // (rotation-only changes every broadcast — the physics facade
    // exposes no angular-velocity/damping control to stop them
    // from here), so idle deltas cost 161 B (3 changed records),
    // not the 17 B an empty delta would. The < 0.9 band is
    // asserted in the tests; the hard invariant here is the
    // construction-guaranteed `sent <= baseline` above plus at
    // least one broadcast strictly below its full length.
    if snapshot_bytes_sent >= full_bytes_baseline {
        return Err(format!(
            "snapshot_bytes_sent {snapshot_bytes_sent} never beats \
             full_bytes_baseline {full_bytes_baseline} (delta not winning)"
        ));
    }
    Ok(SimOutcome {
        server_final,
        client_final,
        max_divergence,
        snapshots_received,
        steps: TOTAL_STEPS,
        snapshot_bytes_sent,
        full_bytes_baseline,
        decode_errors,
        prediction_corrections,
        prediction_replays,
    })
}

/// Run the full deterministic 8-client simulation and return its measured
/// outcome. No sockets, no wall clock, no sleeps: virtual time only
/// (see the module docs).
///
/// # Errors
/// Returns `Err` (never panics) on any setup/physics/codec failure, if a
/// player is not grounded at the end (centre height more than 0.06 m
/// from [`REST_Y`]), if `max_divergence > 0.5` m, if any client
/// applied fewer than 50 snapshots, or if the snapshot byte
/// counters break the size-choice invariant (`sent <= baseline`)
/// or never beat the full baseline at all.
pub fn run_simulation() -> Result<SimOutcome, String> {
    let (mut physics, mut ecs, players) = build_server_world()?;
    let (mut clients, mut servers) = build_endpoints();

    // Newest input seen / last consumed input tick, per client.
    let mut latest_input: Vec<Option<InputPacket>> = vec![None; CLIENT_COUNT];
    let mut consumed_tick: Vec<Option<u32>> = vec![None; CLIENT_COUNT];
    let mut snapshot_counters = SnapshotByteCounters::default();

    // --- Main fixed-step loop (600 ticks @ 60 Hz). ---
    for tick in 0..TOTAL_STEPS {
        let now_ms = u64::from(tick) * 1000 / 60;

        advance_all(&mut clients, &mut servers, now_ms);

        // Clients send this tick's scripted input and predict kinematically.
        for (index, endpoint) in clients.iter_mut().enumerate() {
            let (axis_x, axis_z, jump) = scripted_axis(index, tick);
            let packet = InputPacket {
                client_id: u8::try_from(index).unwrap_or(u8::MAX),
                tick,
                axis_x,
                axis_z,
                jump,
            };
            let bytes = encode_input_packet(&packet)?;
            endpoint
                .sim
                .send_with_seq(
                    endpoint.server_addr,
                    PacketKind::Unreliable,
                    endpoint.tx_seq,
                    NO_ACK_SENTINEL,
                    0,
                    &bytes,
                )
                .map_err(|e| format!("client {index} input send: {e}"))?;
            endpoint.tx_seq = endpoint.tx_seq.wrapping_add(1);
            // Predict locally through the generic dabi_net core; client seq
            // equals the client tick because one command is applied per tick.
            // Prediction integrates the plane only; y is left wherever
            // rest/reconciliation put it (starts at REST_Y).
            apply_prediction_tick(
                &mut endpoint.prediction,
                &mut endpoint.client,
                index,
                PredictionInput { axis_x, axis_z },
                tick,
            )?;
        }

        // Clients pump first: flushes due inputs into the server queues
        // and receives snapshots the servers flushed on earlier ticks.
        pump_clients(&mut clients, &players, now_ms, tick);

        // Servers drain inputs (newest tick per client wins); this also
        // flushes due snapshots into the client queues.
        for (index, endpoint) in servers.iter_mut().enumerate() {
            drain_server_inputs(endpoint, index, &mut latest_input, now_ms)?;
        }

        drive_players(&mut physics, &players, &latest_input, &mut consumed_tick)?;

        physics.step_fixed();
        physics.sync_to_ecs(&mut ecs);
        ecs.advance_tick();

        // Broadcast a delta/full snapshot every SNAPSHOT_INTERVAL_TICKS
        // ticks (forced fulls on broadcast indices divisible by
        // FORCED_FULL_BROADCAST_INTERVAL; see encode_broadcast_payload).
        if tick % SNAPSHOT_INTERVAL_TICKS == 0 {
            broadcast_snapshot(
                &ecs,
                &players,
                &mut servers,
                tick,
                tick / SNAPSHOT_INTERVAL_TICKS,
                &mut snapshot_counters,
            )?;
        }

        // Clients pump again: receive snapshots flushed by the server
        // drains above (due at this tick's virtual time).
        pump_clients(&mut clients, &players, now_ms, tick);
    }

    settle_drain(&mut clients, &mut servers, &players);

    build_outcome(&ecs, &players, &clients, &snapshot_counters)
}

// ---------------------------------------------------------------------
// Real-socket (loopback UDP) mode.
//
// The headless `run_simulation` above is virtual-time only. The mode
// below runs the *same* authoritative world (`build_server_world`,
// `drive_players`), the *same* scripted inputs (`scripted_axis`), the
// *same* snapshot delta policy (`encode_broadcast_payload` + forced
// fulls) and the *same* `PredictionBuffer` client
// prediction/reconciliation path (`apply_snapshot_with_prediction`)
// over real `UdpTransport` sockets on 127.0.0.1,
// paced at wall-clock 60 Hz. There is no injected delay/loss/jitter
// (loopback delivers in order per socket pair in practice, and any
// loss still recovers via the forced-full interval because the delta
// codec and baselines are unchanged); the only nondeterminism versus
// the virtual run is *which server tick consumes an input* (a client
// input may be consumed 0–2 server ticks after it was sent), so
// phase-transition timing can shift by a tick or two — hence a
// measured real-socket divergence, asserted against the same
// [`MAX_DIVERGENCE`] (0.5 m) the headless sim uses, never a looser bound.
// ---------------------------------------------------------------------

/// Session token for the real-socket mode (`"AREN"`). Both ends must
/// use it or `UdpTransport` drops every packet as wrong-session.
pub const REAL_NET_SESSION: u32 = 0x4152_454E;
/// Accepted final divergence (meters) for real-socket runs: exactly
/// the headless sim's hard threshold (`MAX_DIVERGENCE`), exposed so
/// binaries/tests assert the same number rather than a looser one.
pub const REAL_MAX_DIVERGENCE_M: f32 = MAX_DIVERGENCE;
/// Wall-clock tick period for real-socket pacing (1/60 s).
const REAL_TICK: Duration = Duration::from_micros(16_667);
/// How long a real client keeps draining snapshots after its last
/// tick (real-socket analogue of the headless settle drain).
const REAL_CLIENT_SETTLE_MS: u64 = 500;

/// Euclidean distance between two positions (meters): the divergence
/// metric `run_simulation` reports as `max_divergence`, exposed for
/// real-socket binaries/tests.
#[must_use]
pub fn divergence_meters(a: [f32; 3], b: [f32; 3]) -> f32 {
    distance3(a, b)
}

/// Sleep until the next 60 Hz deadline (advancing `deadline` by one
/// tick); if the loop fell far behind, reset the deadline instead of
/// bursting catch-up steps.
fn pace_tick(deadline: &mut Instant) {
    *deadline += REAL_TICK;
    let now = Instant::now();
    if *deadline > now {
        std::thread::sleep(*deadline - now);
    } else if now.duration_since(*deadline) > Duration::from_millis(250) {
        *deadline = now;
    }
}

/// Immediate-input in-process reference: run the authoritative world
/// for `ticks` steps feeding each player its [`scripted_axis`] input
/// directly (no transport delay/loss) and return the final server
/// positions in player order. Real-socket finals are compared
/// against this to measure transport-timing divergence.
pub fn reference_server_final(ticks: u32) -> Result<Vec<[f32; 3]>, String> {
    let (mut physics, mut ecs, players) = build_server_world()?;
    let mut latest_input: Vec<Option<InputPacket>> = vec![None; CLIENT_COUNT];
    let mut consumed_tick: Vec<Option<u32>> = vec![None; CLIENT_COUNT];
    for tick in 0..ticks {
        for (index, slot) in latest_input.iter_mut().enumerate() {
            let (axis_x, axis_z, jump) = scripted_axis(index, tick);
            *slot = Some(InputPacket {
                client_id: u8::try_from(index).unwrap_or(u8::MAX),
                tick,
                axis_x,
                axis_z,
                jump,
            });
        }
        drive_players(&mut physics, &players, &latest_input, &mut consumed_tick)?;
        physics.step_fixed();
        physics.sync_to_ecs(&mut ecs);
        ecs.advance_tick();
    }
    let mut finals = Vec::with_capacity(players.len());
    for player in &players {
        finals.push(entity_position(&ecs, player.entity)?);
    }
    Ok(finals)
}

/// Configuration for [`UdpArenaServer`]. Bounded by construction: the
/// run loop executes at most `ticks` fixed steps and stops early if
/// no input has arrived for `idle_timeout` (counted from start, so a
/// server started with no clients exits after that timeout instead
/// of hanging).
#[derive(Debug, Clone)]
pub struct RealServerConfig {
    /// Bind address, e.g. `"127.0.0.1:7777"` or `"127.0.0.1:0"`
    /// (ephemeral port — read [`UdpArenaServer::local_addr`] after
    /// bind to learn the assigned port).
    pub bind_addr: String,
    /// Maximum fixed steps to execute (at 60 Hz wall-clock pacing).
    pub ticks: u32,
    /// Exit early after this long without receiving any client input.
    pub idle_timeout: Duration,
    /// Clients that must have sent at least one input before tick 0
    /// steps (0 = start on the first input from anyone). Lets tests
    /// remove client-thread startup skew from the measurement; the
    /// idle timeout still bounds the wait if a client never arrives.
    pub expected_clients: usize,
    /// Expected shared-secret admission token: `Some(..)` gates the
    /// server (`UdpTransport::with_session_and_tokens` expected side) so
    /// only endpoints that hello with this token may deliver inputs;
    /// `None` (the default) leaves the gate open exactly as before this
    /// field existed. Plaintext admission gate only — not
    /// authentication or encryption (see `dabi_net::SessionToken`).
    /// Empty tokens are rejected at bind.
    pub expected_token: Option<SessionToken>,
    /// Maximum number of distinct client ids admitted over the whole
    /// server lifetime: `0` (the default) = unlimited (pre-cap
    /// behaviour). When `> 0`, the first input from a new payload
    /// `client_id` is admitted only while fewer than `max_clients`
    /// distinct ids have been admitted; further new ids are rejected
    /// (counted in [`RealServerOutcome::rejected_over_cap`], no peer
    /// state created, no snapshots sent). Already-admitted ids always
    /// pass; the cap is sticky — idle/left clients never free a slot
    /// in v1 (the run is tick-bounded, there is no eviction). The
    /// token gate runs first (`dabi_net` `poll_recv`), so this count
    /// applies only to token-admitted endpoints. `expected_clients`
    /// must not exceed a non-zero `max_clients` (rejected at bind),
    /// because the physics-start gate counts distinct *admitted* ids
    /// and an over-cap rejection never counts toward it. Client ids
    /// are `u8` on the wire but only `0..CLIENT_COUNT` are valid
    /// server-side (out-of-range ids drop as decode drops regardless
    /// of this cap).
    pub max_clients: usize,
}

impl Default for RealServerConfig {
    fn default() -> Self {
        Self {
            bind_addr: "127.0.0.1:0".to_string(),
            ticks: TOTAL_STEPS,
            idle_timeout: Duration::from_secs(5),
            expected_clients: 0,
            expected_token: None,
            max_clients: 0,
        }
    }
}

/// Measured outcome of one [`UdpArenaServer::run`].
#[derive(Debug, Clone, PartialEq)]
pub struct RealServerOutcome {
    /// Authoritative final positions, in player order.
    pub server_final: Vec<[f32; 3]>,
    /// Fixed steps actually executed (`config.ticks` unless the idle
    /// timeout or the shutdown flag stopped the loop early).
    pub ticks_run: u32,
    /// Decoded input packets received per player id.
    pub inputs_received: Vec<u64>,
    /// Newest input tick seen per player id (`None` = never seen).
    pub last_input_tick: Vec<Option<u32>>,
    /// Player ids that sent at least one input.
    pub clients_seen: Vec<u8>,
    /// Snapshots sent per player id.
    pub snapshots_sent: Vec<u64>,
    /// Snapshot payload bytes sent (same delta accounting as headless).
    pub snapshot_bytes_sent: usize,
    /// No-delta full-payload baseline for the same broadcasts.
    pub full_bytes_baseline: usize,
    /// Datagrams dropped at decode (wrong kind / malformed input /
    /// out-of-range client id). Counted, never fatal.
    pub dropped_inputs: u64,
    /// Well-formed inputs rejected because their payload client id was
    /// new while `max_clients` distinct ids were already admitted
    /// (see [`RealServerConfig::max_clients`]). Counted separately
    /// from `dropped_inputs` (decode drops): an over-cap input is not
    /// a decode failure, it carries no peer state, and it does not
    /// refresh the idle timeout. Only inputs that passed the
    /// `dabi_net` token gate can be counted here.
    pub rejected_over_cap: u64,
    /// Admission hellos accepted by the transport gate (correct token,
    /// or any hello on an open transport). Mirrors
    /// `dabi_net::TransportStats::hellos_accepted` at end of run.
    pub hellos_accepted: u64,
    /// Admission hellos rejected by the transport gate (wrong/empty
    /// token against a gated server). Mirrors
    /// `dabi_net::TransportStats::hellos_rejected` at end of run.
    pub hellos_rejected: u64,
    /// Non-hello datagrams dropped because the sender endpoint was not
    /// admitted (gated transport only). Mirrors
    /// `dabi_net::TransportStats::dropped_not_admitted` at end of run.
    pub dropped_not_admitted: u64,
    /// Distinct endpoints admitted by hello so far
    /// (`UdpTransport::admitted_peer_count` at end of run; on an open
    /// transport counts only endpoints that actually helloed).
    pub admitted_peer_count: usize,
}

/// Authoritative arena server on a real UDP socket: drains client
/// input envelopes over [`UdpTransport`], steps the same
/// ECS+physics world as the headless sim, and broadcasts
/// full/delta snapshot envelopes to every client that has sent an
/// input. One socket serves all clients (the client id rides inside
/// the input packet payload).
pub struct UdpArenaServer {
    transport: UdpTransport,
    config: RealServerConfig,
}

impl UdpArenaServer {
    /// Bind the UDP socket now (so an ephemeral port is known before
    /// the run loop starts — tests bind port 0, then hand
    /// [`UdpArenaServer::local_addr`] to the client threads).
    ///
    /// # Errors
    /// Returns `Err` on a bind failure, `ticks == 0`, a zero idle
    /// timeout, `expected_clients > CLIENT_COUNT`, or
    /// `expected_clients > max_clients` with a non-zero `max_clients`
    /// (the physics gate could never be satisfied: over-cap new ids
    /// are rejected and never count toward it).
    pub fn bind(config: RealServerConfig) -> Result<Self, String> {
        if config.ticks == 0 {
            return Err("real server ticks must be > 0".to_string());
        }
        if config.idle_timeout.is_zero() {
            return Err("real server idle_timeout must be > 0".to_string());
        }
        if config.expected_clients > CLIENT_COUNT {
            return Err(format!(
                "expected_clients {} exceeds player count {CLIENT_COUNT}",
                config.expected_clients
            ));
        }
        if config.max_clients > 0 && config.expected_clients > config.max_clients {
            return Err(format!(
                "expected_clients {} exceeds max_clients {} (physics gate counts distinct admitted ids)",
                config.expected_clients, config.max_clients
            ));
        }
        let transport = UdpTransport::with_session_and_tokens(
            &config.bind_addr,
            REAL_NET_SESSION,
            config.expected_token.clone(),
            None,
        )
        .map_err(|e| format!("bind {}: {e}", config.bind_addr))?;
        Ok(Self { transport, config })
    }

    /// Actual bound address (resolves an ephemeral port 0).
    ///
    /// # Errors
    /// Returns `Err` if the socket reports no local address.
    pub fn local_addr(&self) -> Result<SocketAddr, String> {
        self.transport
            .local_addr()
            .ok_or_else(|| "udp transport has no local address".to_string())
    }

    /// Run the tick loop: at most `config.ticks` steps at 60 Hz
    /// wall-clock pacing, exiting early on `shutdown`, or after
    /// `config.idle_timeout` with no received input. Never blocks
    /// indefinitely: the socket is non-blocking (poll + deadline
    /// sleeps), every loop iteration re-checks both exit conditions.
    /// One final snapshot (tick `ticks_run - 1`) is broadcast on exit
    /// when the last regular broadcast was earlier, so clients can
    /// reconcile against the final authoritative state.
    ///
    /// # Errors
    /// Returns `Err` on physics/codec/send failures.
    #[allow(clippy::too_many_lines)] // one bounded loop: drain, wait-gate, drive, broadcast, pace
    pub fn run(mut self, shutdown: &AtomicBool) -> Result<RealServerOutcome, String> {
        let (mut physics, mut ecs, players) = build_server_world()?;
        let mut latest_input: Vec<Option<InputPacket>> = vec![None; CLIENT_COUNT];
        let mut consumed_tick: Vec<Option<u32>> = vec![None; CLIENT_COUNT];
        let mut baselines: Vec<Option<Snapshot>> = vec![None; CLIENT_COUNT];
        let mut peer_addrs: Vec<Option<SocketAddr>> = vec![None; CLIENT_COUNT];
        let mut tx_seqs: Vec<u32> = vec![0; CLIENT_COUNT];
        let mut inputs_received: Vec<u64> = vec![0; CLIENT_COUNT];
        let mut snapshots_sent: Vec<u64> = vec![0; CLIENT_COUNT];
        let mut counters = SnapshotByteCounters::default();
        let mut dropped_inputs: u64 = 0;
        let mut rejected_over_cap: u64 = 0;

        let mut last_input_at = Instant::now();
        let mut deadline = Instant::now();
        let mut tick: u32 = 0;
        while tick < self.config.ticks {
            if shutdown.load(Ordering::SeqCst) {
                break;
            }
            if last_input_at.elapsed() > self.config.idle_timeout {
                break;
            }
            // Drain every datagram currently available (non-blocking).
            while let Some((src, kind, _header, payload)) = self.transport.poll_recv(0) {
                if kind != PacketKind::Unreliable {
                    dropped_inputs += 1;
                    continue;
                }
                let Ok(input) = decode_input_packet(&payload) else {
                    dropped_inputs += 1;
                    continue;
                };
                let index = usize::from(input.client_id);
                if index >= CLIENT_COUNT {
                    dropped_inputs += 1;
                    continue;
                }
                // Distinct-id admission cap (the token gate has
                // already run inside `poll_recv`, so only admitted
                // endpoints reach this point). A new id is admitted
                // only while fewer than `max_clients` ids hold peer
                // state; over-cap inputs create no state, are not
                // counted in `inputs_received`, do not count toward
                // the `expected_clients` gate below, and do not
                // refresh `last_input_at`. Already-admitted ids
                // (peer state present) always pass — the cap is
                // sticky for the server lifetime, no slot freeing.
                if self.config.max_clients > 0 && peer_addrs[index].is_none() {
                    let admitted = peer_addrs.iter().filter(|peer| peer.is_some()).count();
                    if admitted >= self.config.max_clients {
                        rejected_over_cap += 1;
                        continue;
                    }
                }
                peer_addrs[index] = Some(src);
                inputs_received[index] += 1;
                let is_newer = match latest_input[index] {
                    None => true,
                    Some(previous) => input.tick > previous.tick,
                };
                if is_newer {
                    latest_input[index] = Some(input);
                }
                last_input_at = Instant::now();
            }

            // Do not burn ticks (or physics steps) before the expected
            // clients arrive: the tick count starts once
            // `expected_clients` distinct *admitted* clients have sent
            // an input (at least one), so a client started a moment
            // after the server does not lose movement ticks to startup
            // lag. Over-cap rejections create no peer state (see the
            // drain above), so they never count toward this gate.
            // The idle-timeout check above bounds this wait.
            if tick == 0 {
                let needed = self.config.expected_clients.max(1);
                let seen = peer_addrs.iter().filter(|peer| peer.is_some()).count();
                if seen < needed {
                    std::thread::sleep(Duration::from_millis(2));
                    continue;
                }
            }

            drive_players(&mut physics, &players, &latest_input, &mut consumed_tick)?;
            physics.step_fixed();
            physics.sync_to_ecs(&mut ecs);
            ecs.advance_tick();

            if tick.is_multiple_of(SNAPSHOT_INTERVAL_TICKS) {
                self.broadcast_real(
                    &ecs,
                    &players,
                    tick,
                    tick / SNAPSHOT_INTERVAL_TICKS,
                    &peer_addrs,
                    &mut baselines,
                    &mut tx_seqs,
                    &mut snapshots_sent,
                    &mut counters,
                )?;
            }
            tick += 1;
            pace_tick(&mut deadline);
        }
        let ticks_run = tick;

        // Final snapshot so clients reconcile against the end state
        // (skipped when the last loop broadcast already carried it).
        if ticks_run > 0 && !(ticks_run - 1).is_multiple_of(SNAPSHOT_INTERVAL_TICKS) {
            let broadcast_index = ticks_run / SNAPSHOT_INTERVAL_TICKS;
            self.broadcast_real(
                &ecs,
                &players,
                ticks_run - 1,
                broadcast_index,
                &peer_addrs,
                &mut baselines,
                &mut tx_seqs,
                &mut snapshots_sent,
                &mut counters,
            )?;
        }

        let mut server_final = Vec::with_capacity(players.len());
        for player in &players {
            server_final.push(entity_position(&ecs, player.entity)?);
        }
        let mut last_input_tick: Vec<Option<u32>> = vec![None; CLIENT_COUNT];
        let mut clients_seen: Vec<u8> = Vec::new();
        for index in 0..CLIENT_COUNT {
            if inputs_received[index] > 0 {
                last_input_tick[index] = latest_input[index].map(|input| input.tick);
                clients_seen.push(u8::try_from(index).unwrap_or(u8::MAX));
            }
        }
        let stats = self.transport.stats();
        Ok(RealServerOutcome {
            server_final,
            ticks_run,
            inputs_received,
            last_input_tick,
            clients_seen,
            snapshots_sent,
            snapshot_bytes_sent: counters.sent,
            full_bytes_baseline: counters.full_baseline,
            dropped_inputs,
            rejected_over_cap,
            hellos_accepted: stats.hellos_accepted,
            hellos_rejected: stats.hellos_rejected,
            dropped_not_admitted: stats.dropped_not_admitted,
            admitted_peer_count: self.transport.admitted_peer_count(),
        })
    }

    /// Broadcast one snapshot to every seen peer, encoding per-client
    /// deltas against that client's last-sent baseline (same policy
    /// as the headless sim).
    #[allow(clippy::too_many_arguments)]
    fn broadcast_real(
        &mut self,
        ecs: &World,
        players: &[PlayerRec],
        tick: u32,
        broadcast_index: u32,
        peer_addrs: &[Option<SocketAddr>],
        baselines: &mut [Option<Snapshot>],
        tx_seqs: &mut [u32],
        snapshots_sent: &mut [u64],
        counters: &mut SnapshotByteCounters,
    ) -> Result<(), String> {
        let snapshot = build_snapshot(ecs, players, tick)?;
        for index in 0..CLIENT_COUNT {
            let Some(peer) = peer_addrs[index] else {
                continue;
            };
            let encoding =
                encode_broadcast_payload(&snapshot, baselines[index].as_ref(), broadcast_index)?;
            self.transport
                .send_with_seq(
                    peer,
                    PacketKind::Unreliable,
                    tx_seqs[index],
                    NO_ACK_SENTINEL,
                    0,
                    &encoding.payload,
                )
                .map_err(|e| format!("snapshot send to client {index}: {e}"))?;
            tx_seqs[index] = tx_seqs[index].wrapping_add(1);
            snapshots_sent[index] += 1;
            baselines[index] = Some(snapshot.clone());
            counters.sent = counters.sent.saturating_add(encoding.payload.len());
            counters.full_baseline = counters.full_baseline.saturating_add(encoding.full_len);
        }
        Ok(())
    }
}

/// Measured outcome of one [`run_real_client`].
#[derive(Debug, Clone, PartialEq)]
pub struct RealClientOutcome {
    /// Client/player id (`0..CLIENT_COUNT`).
    pub client_id: usize,
    /// Kinematic predicted position after the final reconciliation.
    pub predicted: [f32; 3],
    /// Interpolated render position at the end of the run.
    pub rendered: [f32; 3],
    /// Snapshots applied (stale ticks dropped, not counted).
    pub snapshots_applied: usize,
    /// Snapshot payloads dropped at decode (baseline mismatch).
    pub decode_errors: usize,
    /// Tick of the last applied snapshot (0 if none applied).
    pub last_snapshot_tick: u32,
    /// Own authoritative position from the last applied snapshot.
    pub last_authoritative: Option<[f32; 3]>,
    /// Input packets sent (`ticks` on success — one per client tick).
    pub inputs_sent: u32,
    /// Reconciles that corrected beyond [`PREDICTION_EPSILON`].
    pub prediction_corrections: usize,
    /// Total pending commands replayed across reconciles.
    pub prediction_replays: u64,
}

/// Drain every snapshot a real client socket currently offers,
/// applying fresh ones (delta decode against the last applied
/// baseline, exactly as the headless client does). The own packed
/// entity id is learned from the first decoded snapshot: the server
/// emits entities in player order, so it is `entities[client_id]`.
#[allow(clippy::too_many_arguments)]
fn drain_real_client_snapshots(
    transport: &mut UdpTransport,
    client: &mut ClientSim,
    buffers: &mut InterpolationBuffers,
    prediction: &mut PredictionBuffer<[f32; 3], PredictionInput>,
    baseline: &mut Option<Snapshot>,
    own_entity: &mut Option<u64>,
    decode_errors: &mut usize,
    last_authoritative: &mut Option<[f32; 3]>,
    prediction_corrections: &mut usize,
    prediction_replays: &mut u64,
    client_id: usize,
    current_tick: u32,
) {
    while let Some((_src, kind, _header, payload)) = transport.poll_recv(0) {
        if kind != PacketKind::Unreliable {
            continue;
        }
        let snap = match decode_snapshot_any(&payload, baseline.as_ref()) {
            Ok(snap) => snap,
            Err(_decode) => {
                *decode_errors += 1;
                continue;
            }
        };
        if own_entity.is_none() {
            *own_entity = snap.entities.get(client_id).map(|entry| entry.entity);
        }
        let Some(own) = *own_entity else {
            continue;
        };
        if let Some(entry) = snap.entities.iter().find(|entry| entry.entity == own) {
            *last_authoritative = Some(entry.translation);
        }
        let applied = apply_snapshot_with_prediction(client, buffers, prediction, &snap, own);
        if let Some(outcome) = applied {
            if outcome.corrected {
                *prediction_corrections += 1;
            }
            *prediction_replays = prediction_replays.saturating_add(u64::from(outcome.replayed));
            *baseline = Some(snap);
        }
        update_rendered(client, buffers, current_tick);
    }
}

/// Run one real-socket client against a [`UdpArenaServer`]: binds an
/// ephemeral loopback socket, sends one scripted input per tick and
/// applies the same [`scripted_axis`] sequence through the same
/// [`PredictionBuffer`] kinematic prediction as the headless clients
/// at 60 Hz wall-clock pacing, applies incoming snapshots with the
/// delta decode + [`apply_snapshot_with_prediction`] replay
/// reconciliation path, then drains for a short settle window.
/// Bounded by `ticks` plus the settle window — the socket is
/// non-blocking throughout, so this always terminates.
///
/// When `client_token` is `Some(..)`, exactly one admission hello is
/// sent to the server immediately after the transport is created and
/// *before* the first input packet (the gate drops non-hello packets
/// from unadmitted endpoints, so the hello must precede inputs; on
/// loopback the datagrams stay in order, so the server admits this
/// endpoint before it ever sees an input). When `client_token` is
/// `None` no hello is sent and behaviour is identical to the
/// pre-token client (an open server admits it; a gated server drops
/// its inputs). Empty tokens are rejected at transport construction.
///
/// # Errors
/// Returns `Err` on bind/hello-send/input-send/codec-validation
/// failures, an out-of-range `client_id`, or a full prediction buffer
/// (no snapshot acknowledged for [`PREDICTION_MAX_PENDING`] ticks).
#[allow(clippy::too_many_lines)] // setup + bounded tick loop + settle drain
pub fn run_real_client(
    server_addr: SocketAddr,
    client_id: usize,
    ticks: u32,
    client_token: Option<SessionToken>,
) -> Result<RealClientOutcome, String> {
    if client_id >= CLIENT_COUNT {
        return Err(format!(
            "client_id {client_id} out of range (0..{CLIENT_COUNT})"
        ));
    }
    if ticks == 0 {
        return Err("real client ticks must be > 0".to_string());
    }
    let send_hello = client_token.is_some();
    let mut transport =
        UdpTransport::with_session_and_tokens("127.0.0.1:0", REAL_NET_SESSION, None, client_token)
            .map_err(|e| format!("client bind: {e}"))?;
    if send_hello {
        transport
            .send_hello(server_addr)
            .map_err(|e| format!("client {client_id} hello send: {e}"))?;
    }
    let spawn = spawn_position(client_id);
    let predicted0 = [spawn[0], REST_Y, spawn[2]];
    let mut client = ClientSim {
        id: client_id,
        predicted: predicted0,
        rendered: predicted0,
        snapshots_received: 0,
        last_snapshot_tick: 0,
    };
    let mut buffers = InterpolationBuffers::new(predicted0);
    let mut prediction = PredictionBuffer::new(predicted0, PREDICTION_MAX_PENDING);
    let mut baseline: Option<Snapshot> = None;
    let mut own_entity: Option<u64> = None;
    let mut decode_errors: usize = 0;
    let mut last_authoritative: Option<[f32; 3]> = None;
    let mut prediction_corrections: usize = 0;
    let mut prediction_replays: u64 = 0;

    let mut deadline = Instant::now();
    for tick in 0..ticks {
        let (axis_x, axis_z, jump) = scripted_axis(client_id, tick);
        let packet = InputPacket {
            client_id: u8::try_from(client_id).unwrap_or(u8::MAX),
            tick,
            axis_x,
            axis_z,
            jump,
        };
        let bytes = encode_input_packet(&packet)?;
        transport
            .send(server_addr, PacketKind::Unreliable, &bytes)
            .map_err(|e| format!("client {client_id} input send: {e}"))?;
        apply_prediction_tick(
            &mut prediction,
            &mut client,
            client_id,
            PredictionInput { axis_x, axis_z },
            tick,
        )?;
        drain_real_client_snapshots(
            &mut transport,
            &mut client,
            &mut buffers,
            &mut prediction,
            &mut baseline,
            &mut own_entity,
            &mut decode_errors,
            &mut last_authoritative,
            &mut prediction_corrections,
            &mut prediction_replays,
            client_id,
            tick,
        );
        pace_tick(&mut deadline);
    }
    // Settle drain: collect the server's final broadcasts.
    let settle_end = Instant::now() + Duration::from_millis(REAL_CLIENT_SETTLE_MS);
    while Instant::now() < settle_end {
        drain_real_client_snapshots(
            &mut transport,
            &mut client,
            &mut buffers,
            &mut prediction,
            &mut baseline,
            &mut own_entity,
            &mut decode_errors,
            &mut last_authoritative,
            &mut prediction_corrections,
            &mut prediction_replays,
            client_id,
            ticks,
        );
        std::thread::sleep(Duration::from_millis(2));
    }
    Ok(RealClientOutcome {
        client_id,
        predicted: client.predicted,
        rendered: client.rendered,
        snapshots_applied: client.snapshots_received,
        decode_errors,
        last_snapshot_tick: client.last_snapshot_tick,
        last_authoritative,
        inputs_sent: ticks,
        prediction_corrections,
        prediction_replays,
    })
}

#[cfg(test)]
mod tests {
    use super::{
        ClientSim, FORCED_FULL_BROADCAST_INTERVAL, InputPacket, InterpolationBuffers, REST_Y,
        SNAPSHOT_INTERVAL_TICKS, TOTAL_STEPS, apply_snapshot, decode_input_packet,
        encode_broadcast_payload, encode_input_packet, reconcile_predicted, rendered_position,
        run_simulation, scripted_axis,
    };
    use dabi_net::{
        EntitySnapshot, NetError, SNAPSHOT_KIND_DELTA, SNAPSHOT_KIND_FULL, Snapshot,
        decode_snapshot_any, encode_snapshot_any, snapshot_kind_of,
    };

    fn bits(position: [f32; 3]) -> [u32; 3] {
        position.map(f32::to_bits)
    }

    /// One-entity snapshot carrying `translation` for `packed`.
    fn snap(tick: u32, packed: u64, translation: [f32; 3]) -> Snapshot {
        Snapshot {
            tick,
            entities: vec![EntitySnapshot {
                entity: packed,
                translation,
                rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
                scale: [1.0, 1.0, 1.0],
            }],
        }
    }

    #[test]
    fn input_packet_roundtrip_and_malformed_table() {
        let packet = InputPacket {
            client_id: 3,
            tick: 0x1122_3344,
            axis_x: -0.5,
            axis_z: 1.0,
            jump: true,
        };
        let encoded = encode_input_packet(&packet).expect("encode");
        assert_eq!(encoded.len(), 14);
        assert_eq!(decode_input_packet(&encoded).expect("decode"), packet);

        // Truncated and trailing.
        assert!(decode_input_packet(&encoded[..13]).is_err());
        let mut trailing = encoded.clone();
        trailing.push(0);
        assert!(decode_input_packet(&trailing).is_err());
        assert!(decode_input_packet(&[]).is_err());

        // Bad jump byte.
        let mut bad_jump = encoded.clone();
        bad_jump[13] = 2;
        assert!(decode_input_packet(&bad_jump).is_err());

        // NaN / infinite / out-of-range axes on the wire and on encode.
        for bad_axis in [f32::NAN, f32::INFINITY, 1.5, -2.0] {
            let mut wire = encoded.clone();
            wire[5..9].copy_from_slice(&bad_axis.to_le_bytes());
            assert!(
                decode_input_packet(&wire).is_err(),
                "wire axis {bad_axis} must Err"
            );
            assert!(
                encode_input_packet(&InputPacket {
                    axis_x: bad_axis,
                    ..packet
                })
                .is_err(),
                "encode axis {bad_axis} must Err"
            );
        }
    }

    #[test]
    fn scripted_axis_phases_and_jump() {
        assert_eq!(scripted_axis(0, 0), (1.0, 0.0, false));
        assert_eq!(scripted_axis(0, 199), (1.0, 0.0, false));
        assert_eq!(scripted_axis(0, 200), (0.0, 1.0, false));
        assert_eq!(scripted_axis(5, 399), (0.0, 1.0, false));
        assert_eq!(scripted_axis(5, 400), (0.0, 0.0, false));
        assert_eq!(scripted_axis(5, 599), (0.0, 0.0, false));
        assert_eq!(scripted_axis(0, 150), (1.0, 0.0, true));
        assert_eq!(scripted_axis(1, 150), (1.0, 0.0, false));
        assert_eq!(scripted_axis(0, 151), (1.0, 0.0, false));
    }

    #[test]
    fn stale_snapshot_tick_is_dropped_without_mutation() {
        let own = 0x0000_0001_0000_0005u64;
        let mut client = ClientSim {
            id: 0,
            predicted: [1.0, REST_Y, 2.0],
            rendered: [1.0, REST_Y, 2.0],
            snapshots_received: 1,
            last_snapshot_tick: 10,
        };
        let mut buffers = InterpolationBuffers::new(client.predicted);

        // Older and equal ticks are stale: dropped, nothing changes.
        assert!(!apply_snapshot(
            &mut client,
            &mut buffers,
            &snap(9, own, [9.0, 0.0, 9.0]),
            own
        ));
        assert!(!apply_snapshot(
            &mut client,
            &mut buffers,
            &snap(10, own, [8.0, 0.0, 8.0]),
            own
        ));
        assert_eq!(client.predicted, [1.0, REST_Y, 2.0]);
        assert_eq!(client.snapshots_received, 1);
        assert_eq!(client.last_snapshot_tick, 10);

        // A snapshot without our entity is dropped too.
        assert!(!apply_snapshot(
            &mut client,
            &mut buffers,
            &snap(12, own + 1, [0.0, 0.0, 0.0]),
            own
        ));
        assert_eq!(client.snapshots_received, 1);

        // A newer tick applies.
        assert!(apply_snapshot(
            &mut client,
            &mut buffers,
            &snap(11, own, [1.0, REST_Y, 2.0]),
            own
        ));
        assert_eq!(client.snapshots_received, 2);
        assert_eq!(client.last_snapshot_tick, 11);

        // Tick 0 applies when nothing has been applied yet.
        let mut fresh = ClientSim {
            id: 1,
            predicted: [0.0, REST_Y, 0.0],
            rendered: [0.0, REST_Y, 0.0],
            snapshots_received: 0,
            last_snapshot_tick: 0,
        };
        let mut fresh_buffers = InterpolationBuffers::new(fresh.predicted);
        assert!(apply_snapshot(
            &mut fresh,
            &mut fresh_buffers,
            &snap(0, own, [0.0, REST_Y, 3.0]),
            own
        ));
    }

    #[test]
    fn reconcile_snaps_over_threshold_and_blends_under_it() {
        // Over threshold: exact snap to authoritative.
        assert_eq!(
            reconcile_predicted([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
            [1.0, 0.0, 0.0]
        );
        // At threshold (0.25, not >): blend 10% of the error.
        let blended = reconcile_predicted([0.0, 0.0, 0.0], [0.25, 0.0, 0.0]);
        assert!((blended[0] - 0.025).abs() < 1e-7, "blended={blended:?}");
        assert_eq!(blended[1], 0.0);
        assert_eq!(blended[2], 0.0);
        // Small error blends by exactly RECONCILE_BLEND of the delta.
        let predicted = [1.0, REST_Y, 2.0];
        let authoritative = [1.125, REST_Y, 2.0];
        let out = reconcile_predicted(predicted, authoritative);
        assert_eq!(
            out[0],
            1.0 + (authoritative[0] - 1.0) * super::RECONCILE_BLEND
        );
        assert_eq!(out[1], REST_Y);
        assert_eq!(out[2], 2.0);
        // Zero error is a fixed point.
        assert_eq!(reconcile_predicted(predicted, predicted), predicted);
    }

    #[test]
    fn rendered_position_interpolates_and_clamps() {
        let buffers = InterpolationBuffers {
            prev_pos: [0.0, 0.0, 0.0],
            curr_pos: [10.0, 0.0, -6.0],
            prev_tick: 100,
            curr_tick: 106,
            corrections: 0,
        };
        assert_eq!(rendered_position(&buffers, 100), [0.0, 0.0, 0.0]);
        assert_eq!(rendered_position(&buffers, 103), [5.0, 0.0, -3.0]);
        assert_eq!(rendered_position(&buffers, 106), [10.0, 0.0, -6.0]);
        // After curr tick: clamped to curr.
        assert_eq!(rendered_position(&buffers, 120), [10.0, 0.0, -6.0]);
        // Before prev tick: clamped to prev.
        assert_eq!(rendered_position(&buffers, 90), [0.0, 0.0, 0.0]);
    }

    /// Eight-entity arena snapshot: ids 1..=8, entity `i` at
    /// `x = base_i + offset` (offset 0 = unchanged, 1 = all moved).
    fn arena_snapshot(tick: u32, offset: f32) -> Snapshot {
        let ids = [1u64, 2, 3, 4, 5, 6, 7, 8];
        let bases = [0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        Snapshot {
            tick,
            entities: ids
                .iter()
                .zip(bases)
                .map(|(&id, base)| EntitySnapshot {
                    entity: id,
                    translation: [base + offset, 0.0, 0.0],
                    rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
                    scale: [1.0, 1.0, 1.0],
                })
                .collect(),
        }
    }

    #[test]
    fn broadcast_encoding_empty_delta_and_forced_full_cadence() {
        let baseline = arena_snapshot(0, 0.0);
        let full = arena_snapshot(6, 0.0); // identical entities, newer tick

        // Unchanged entities: empty delta wins (kind byte + 16B header).
        let delta = encode_broadcast_payload(&full, Some(&baseline), 9).expect("encode delta");
        assert_eq!(snapshot_kind_of(&delta.payload), Some(SNAPSHOT_KIND_DELTA));
        assert_eq!(delta.payload.len(), 17);
        assert_eq!(delta.full_len, 393); // 1 kind byte + 8 + 8 * 48
        let decoded = decode_snapshot_any(&delta.payload, Some(&baseline)).expect("decode delta");
        assert_eq!(decoded.tick, 6);
        assert_eq!(decoded.entities, full.entities);

        // Forced full on the interval boundary (and at index 0), even
        // though the empty delta would be far smaller.
        for index in [0, FORCED_FULL_BROADCAST_INTERVAL] {
            let forced =
                encode_broadcast_payload(&full, Some(&baseline), index).expect("encode forced");
            assert_eq!(
                snapshot_kind_of(&forced.payload),
                Some(SNAPSHOT_KIND_FULL),
                "broadcast {index} must be a forced full"
            );
            assert_eq!(forced.payload.len(), 393);
        }

        // No baseline always encodes full; a baseline tick that is not
        // strictly older also encodes full (no delta error).
        let no_baseline = encode_broadcast_payload(&full, None, 9).expect("encode no baseline");
        assert_eq!(
            snapshot_kind_of(&no_baseline.payload),
            Some(SNAPSHOT_KIND_FULL)
        );
        let same_tick = arena_snapshot(6, 0.0);
        let stale_baseline =
            encode_broadcast_payload(&full, Some(&same_tick), 9).expect("encode same-tick");
        assert_eq!(
            snapshot_kind_of(&stale_baseline.payload),
            Some(SNAPSHOT_KIND_FULL)
        );
    }

    #[test]
    fn broadcast_encoding_all_changed_chooses_full() {
        // All 8 entities moved: delta would be 1 + 16 + 8*48 = 401
        // bytes, larger than the 393-byte full, so size choice
        // must fall back to a full payload.
        let baseline = arena_snapshot(0, 0.0);
        let full = arena_snapshot(6, 1.0);
        let encoded = encode_broadcast_payload(&full, Some(&baseline), 9).expect("encode");
        assert_eq!(snapshot_kind_of(&encoded.payload), Some(SNAPSHOT_KIND_FULL));
        assert_eq!(encoded.payload.len(), 393);
        assert_eq!(encoded.full_len, 393);
        assert_eq!(
            encoded.payload,
            encode_snapshot_any(&full, None).expect("full any")
        );
    }

    #[test]
    fn delta_loss_drops_until_forced_full_recovers() {
        // Stateless arena sequence over broadcasts 0..=10 with
        // unchanged entities: broadcast 0 is a forced full, 1..=9 are
        // empty deltas, 10 is the next forced full. Losing broadcast
        // 1 (the first delta) leaves the client baseline at broadcast
        // 0, so every later delta mismatches (dropped, baseline
        // untouched) until the forced full at broadcast 10 decodes
        // regardless of the stale baseline.
        let mut server_baseline: Option<Snapshot> = None;
        let mut client_baseline: Option<Snapshot> = None;
        let mut decode_errors: usize = 0;
        for broadcast in 0..=FORCED_FULL_BROADCAST_INTERVAL {
            let tick = broadcast * SNAPSHOT_INTERVAL_TICKS;
            let full = arena_snapshot(tick, 0.0);
            let encoded = encode_broadcast_payload(&full, server_baseline.as_ref(), broadcast)
                .expect("encode broadcast");
            let expect_full = broadcast % FORCED_FULL_BROADCAST_INTERVAL == 0 || broadcast == 0;
            assert_eq!(
                snapshot_kind_of(&encoded.payload),
                Some(if expect_full {
                    SNAPSHOT_KIND_FULL
                } else {
                    SNAPSHOT_KIND_DELTA
                }),
                "broadcast {broadcast} kind"
            );
            if broadcast != 1 {
                // Broadcast 1 is lost in transit: never decoded.
                match decode_snapshot_any(&encoded.payload, client_baseline.as_ref()) {
                    Ok(decoded) => {
                        assert_eq!(decoded.entities, full.entities, "broadcast {broadcast}");
                        client_baseline = Some(decoded);
                    }
                    Err(error) => {
                        decode_errors += 1;
                        assert!(
                            matches!(error, NetError::InvalidSnapshot("baseline mismatch")),
                            "broadcast {broadcast} error {error:?}"
                        );
                        assert!(
                            broadcast > 1 && broadcast < FORCED_FULL_BROADCAST_INTERVAL,
                            "broadcast {broadcast} must not fail decode"
                        );
                    }
                }
            }
            server_baseline = Some(full);
        }
        // Broadcasts 2..=9 dropped at decode; broadcast 10 recovered.
        assert_eq!(decode_errors, 8);
        assert_eq!(
            client_baseline.map(|snap| snap.tick),
            Some(FORCED_FULL_BROADCAST_INTERVAL * SNAPSHOT_INTERVAL_TICKS)
        );
    }

    #[test]
    fn simulation_outcome_grounded_converged_and_well_received() {
        let outcome = run_simulation().expect("sim run succeeds");
        assert_eq!(outcome.steps, TOTAL_STEPS);
        assert_eq!(outcome.server_final.len(), super::CLIENT_COUNT);
        assert_eq!(outcome.client_final.len(), super::CLIENT_COUNT);
        assert_eq!(outcome.snapshots_received.len(), super::CLIENT_COUNT);
        for (index, position) in outcome.server_final.iter().enumerate() {
            assert!(
                (position[1] - REST_Y).abs() <= 0.06,
                "player {index} final y={} not grounded at {REST_Y} +- 0.06",
                position[1]
            );
            // 100 broadcasts at 2% loss expect ~98 applied per client;
            // >= 90 is the asserted band (binomial sigma is ~1.4).
            assert!(
                outcome.snapshots_received[index] >= 90,
                "client {index} applied {} snapshots (want >= 90 of 100 broadcasts)",
                outcome.snapshots_received[index]
            );
            assert!(
                outcome.snapshots_received[index] <= 100,
                "client {index} applied {} snapshots (more than broadcast)",
                outcome.snapshots_received[index]
            );
        }
        assert!(
            outcome.max_divergence < 0.5,
            "max_divergence={} (want < 0.5)",
            outcome.max_divergence
        );
        assert!(outcome.max_divergence.is_finite() && outcome.max_divergence >= 0.0);
        // Delta adoption byte accounting: never worse than the
        // kind-prefixed full baseline (size choice), and strictly
        // below 90% of it thanks to the idle phase. Measured on
        // this host: 271712 / 314400 ≈ 0.864 — not below 0.8,
        // because idle broadcasts are not empty deltas: from tick
        // ~450 translations stop changing, but 3 of 8 balls keep
        // rolling in place (rotation-only changes every snapshot;
        // the physics facade has no angular-velocity/damping API
        // for the arena to stop them), so each idle delta carries
        // 3 changed records (161 B vs the 393 B full). The entire
        // saving is those 23 non-forced idle delta broadcasts per
        // client: 8 * 23 * (393 - 161) = 42688 bytes.
        assert!(outcome.snapshot_bytes_sent > 0, "no snapshot bytes sent");
        assert!(outcome.full_bytes_baseline > 0, "empty full baseline");
        assert!(
            outcome.snapshot_bytes_sent <= outcome.full_bytes_baseline,
            "snapshot_bytes_sent {} exceeds full_bytes_baseline {}",
            outcome.snapshot_bytes_sent,
            outcome.full_bytes_baseline
        );
        assert!(
            outcome.snapshot_bytes_sent.saturating_mul(10)
                < outcome.full_bytes_baseline.saturating_mul(9),
            "delta not winning enough: sent {} baseline {}",
            outcome.snapshot_bytes_sent,
            outcome.full_bytes_baseline
        );
        // Recovery from loss is exercised: at least one delta
        // baseline mismatch was dropped and counted (the >= 90
        // applied-snapshots band above proves recovery stayed
        // bounded by the forced-full interval).
        assert!(
            outcome.decode_errors > 0,
            "expected delta-loss decode errors to be exercised"
        );
        // max_divergence is exactly the max |client - server| distance.
        let mut recomputed: f32 = 0.0;
        for (client_pos, server_pos) in outcome.client_final.iter().zip(outcome.server_final.iter())
        {
            let d = super::distance3(*client_pos, *server_pos);
            if d > recomputed {
                recomputed = d;
            }
        }
        assert_eq!(outcome.max_divergence.to_bits(), recomputed.to_bits());
    }

    #[test]
    fn simulation_determinism_two_runs_bit_identical() {
        let first = run_simulation().expect("first run");
        let second = run_simulation().expect("second run");
        assert_eq!(first.snapshots_received, second.snapshots_received);
        assert_eq!(
            first.max_divergence.to_bits(),
            second.max_divergence.to_bits()
        );
        assert_eq!(first.steps, second.steps);
        assert_eq!(first.snapshot_bytes_sent, second.snapshot_bytes_sent);
        assert_eq!(first.full_bytes_baseline, second.full_bytes_baseline);
        assert_eq!(first.decode_errors, second.decode_errors);
        for (index, (a, b)) in first
            .server_final
            .iter()
            .zip(second.server_final.iter())
            .enumerate()
        {
            assert_eq!(
                bits(*a),
                bits(*b),
                "server_final[{index}] diverged: {a:?} vs {b:?}"
            );
        }
        for (index, (a, b)) in first
            .client_final
            .iter()
            .zip(second.client_final.iter())
            .enumerate()
        {
            assert_eq!(
                bits(*a),
                bits(*b),
                "client_final[{index}] diverged: {a:?} vs {b:?}"
            );
        }
    }
}
