//! Arena MP sample (Tier-6 application library): deterministic headless
//! 8-client authoritative arena simulation over the full `dabi_net`
//! transport seam (`PacketKind`/`Transport`/`PacketSim`/`FakeTransport`)
//! plus the `dabi_ecs` + `dabi_physics` server world.
//!
//! # Architecture (all in-process, virtual time, no real sockets)
//!
//! ```text
//! client i (ClientSim: predicted / rendered / buffers)
//!   │  InputPacket (unreliable, latest-wins)   ▲ Snapshot (unreliable, newest tick wins)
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
//!   clock. Swapping in `UdpTransport` pairs behind the same sims is the
//!   recorded path to a real-network run; it is not exercised here.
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
//! 6 ticks (10 Hz) the server broadcasts a full `dabi_net::Snapshot`
//! (all 8 player transforms, packed entity ids, `Entity::to_packed`)
//! to every client. The static ground is level geometry, not a
//! replicated entity, so it is not in snapshots.
//!
//! # Clients (in-process, same virtual loop)
//!
//! Each client sends one [`InputPacket`] per tick from the deterministic
//! [`scripted_axis`] pattern, integrates its own player kinematically
//! (`predicted += [axis_x, 0, -axis_z] * SPEED * dt`; prediction knows
//! nothing about contacts, gravity, or jumps — documented limitation),
//! and applies incoming snapshots: stale ticks are dropped, the own
//! entity's authoritative position reconciles the prediction
//! ([`reconcile_predicted`]: snap when the error exceeds
//! [`RECONCILE_SNAP_DISTANCE`], otherwise blend 10% per snapshot), and
//! `rendered` interpolates between the previous/current snapshot
//! positions by the fraction of the current tick between their ticks
//! (clamped to `[0, 1]`).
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
//!
//! # Limitations (v1, honest)
//!
//! Transform-only full snapshots (no delta compression, no component
//! bitmask — ADR-0014 Decision 5 is the later slice); in-process clients
//! driven by the same loop (not separate processes/sockets); fake
//! transport on virtual time; client prediction is kinematic planar and
//! does not predict physics contacts, gravity, or jumps; no interest
//! management (every client receives every player); spawn/despawn and
//! the reliable lane are not exercised.

#![forbid(unsafe_code)]

use std::net::SocketAddr;

use dabi_ecs::{Entity, World};
use dabi_math::{Transform3, Vec3};
use dabi_net::{
    EntitySnapshot, FakeTransport, NO_ACK_SENTINEL, PacketKind, PacketSim, SimConfig, Snapshot,
    Transport, decode_snapshot, encode_snapshot,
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
/// Ball radius in meters.
pub const BALL_RADIUS: f32 = 0.5;
/// Resting ball-centre height: ground top (`-1`) + radius (`0.5`).
pub const REST_Y: f32 = -0.5;
/// Upward velocity set on a consumed jump input, meters/second.
pub const JUMP_VELOCITY: f32 = 6.0;
/// Prediction error above which reconciliation snaps to authoritative.
pub const RECONCILE_SNAP_DISTANCE: f32 = 0.25;
/// Blend factor toward authoritative when the error is at/below
/// [`RECONCILE_SNAP_DISTANCE`].
pub const RECONCILE_BLEND: f32 = 0.1;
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
/// prediction/interpolation history lives in [`InterpolationBuffers`].
#[derive(Debug, Clone, PartialEq)]
pub struct ClientSim {
    /// Client/player index (`0..CLIENT_COUNT`).
    pub id: usize,
    /// Kinematic predicted position of the own player (meters).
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
    /// How many reconciliations snapped (error > threshold).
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

/// Reconcile a predicted position toward the authoritative one:
/// error > [`RECONCILE_SNAP_DISTANCE`] snaps exactly to authoritative;
/// otherwise blends [`RECONCILE_BLEND`] of the remaining error per call.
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

/// Apply one incoming snapshot to a client. Returns `true` iff applied.
///
/// Pure with respect to its arguments (no I/O, no clock): a snapshot
/// whose tick is not newer than the last applied tick is stale and
/// dropped (`false`, nothing mutated) — this is also the guard against
/// `PacketSim` jitter reordering snapshots. A snapshot not containing
/// `own_entity` is likewise dropped. On apply: buffers shift
/// (prev ← curr ← authoritative own position), the prediction
/// reconciles ([`reconcile_predicted`], counting snaps in
/// `buffers.corrections`), and counters/tick advance. `rendered` is set
/// to the authoritative position here; call [`update_rendered`] per
/// tick for the interpolated value.
pub fn apply_snapshot(
    client: &mut ClientSim,
    buffers: &mut InterpolationBuffers,
    snap: &Snapshot,
    own_entity: u64,
) -> bool {
    if client.snapshots_received > 0 && snap.tick <= client.last_snapshot_tick {
        return false;
    }
    let Some(authoritative) = snap
        .entities
        .iter()
        .find(|entry| entry.entity == own_entity)
        .map(|entry| entry.translation)
    else {
        return false;
    };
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
    if distance3(client.predicted, authoritative) > RECONCILE_SNAP_DISTANCE {
        buffers.corrections += 1;
    }
    client.predicted = reconcile_predicted(client.predicted, authoritative);
    client.last_snapshot_tick = snap.tick;
    client.snapshots_received += 1;
    client.rendered = authoritative;
    true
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
    tx_seq: u32,
    server_addr: SocketAddr,
}

struct ServerEndpoint {
    sim: PacketSim<FakeTransport>,
    tx_seq: u32,
    client_addr: SocketAddr,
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
/// ones. Malformed snapshot payloads are a hard `Err` (internal wire —
/// a decode failure here is a bug, not untrusted input).
fn drain_client_snapshots(
    endpoint: &mut ClientEndpoint,
    own_entity: u64,
    now_ms: u64,
    current_tick: u32,
) -> Result<(), String> {
    while let Some((_src, kind, _header, payload)) = endpoint.sim.poll_recv(now_ms) {
        if kind != PacketKind::Unreliable {
            continue;
        }
        let snap = decode_snapshot(&payload).map_err(|e| format!("snapshot decode: {e}"))?;
        let applied = apply_snapshot(
            &mut endpoint.client,
            &mut endpoint.buffers,
            &snap,
            own_entity,
        );
        let _ = applied; // stale drops are normal under jitter/loss
        update_rendered(&mut endpoint.client, &endpoint.buffers, current_tick);
    }
    Ok(())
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
            tx_seq: 0,
            server_addr: server_addr(index),
        });
        servers.push(ServerEndpoint {
            sim: PacketSim::new(server_fake, SimConfig::default(), server_seed),
            tx_seq: 0,
            client_addr: client_addr(index),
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

fn pump_clients(
    clients: &mut [ClientEndpoint],
    players: &[PlayerRec],
    now_ms: u64,
    tick: u32,
) -> Result<(), String> {
    for (index, endpoint) in clients.iter_mut().enumerate() {
        drain_client_snapshots(endpoint, players[index].packed, now_ms, tick)?;
    }
    Ok(())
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

/// Broadcast one full snapshot of all players to every client.
fn broadcast_snapshot(
    ecs: &World,
    players: &[PlayerRec],
    servers: &mut [ServerEndpoint],
    tick: u32,
) -> Result<(), String> {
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
    let snapshot = Snapshot { tick, entities };
    let bytes = encode_snapshot(&snapshot).map_err(|e| format!("snapshot encode: {e}"))?;
    for endpoint in servers.iter_mut() {
        endpoint
            .sim
            .send_with_seq(
                endpoint.client_addr,
                PacketKind::Unreliable,
                endpoint.tx_seq,
                NO_ACK_SENTINEL,
                0,
                &bytes,
            )
            .map_err(|e| format!("snapshot broadcast: {e}"))?;
        endpoint.tx_seq = endpoint.tx_seq.wrapping_add(1);
    }
    Ok(())
}

/// Virtual settle drain after the run (no physics steps).
fn settle_drain(
    clients: &mut [ClientEndpoint],
    servers: &mut [ServerEndpoint],
    players: &[PlayerRec],
) -> Result<(), String> {
    for settle_tick in TOTAL_STEPS..TOTAL_STEPS + SETTLE_STEPS {
        let now_ms = u64::from(settle_tick) * 1000 / 60;
        advance_all(clients, servers, now_ms);
        // Server polls flush due snapshots (and any late inputs, dropped).
        for endpoint in servers.iter_mut() {
            while endpoint.sim.poll_recv(now_ms).is_some() {}
        }
        pump_clients(clients, players, now_ms, settle_tick)?;
    }
    Ok(())
}

/// Final positions + divergence + hard checks (see the module docs).
fn build_outcome(
    ecs: &World,
    players: &[PlayerRec],
    clients: &[ClientEndpoint],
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
    Ok(SimOutcome {
        server_final,
        client_final,
        max_divergence,
        snapshots_received,
        steps: TOTAL_STEPS,
    })
}

/// Run the full deterministic 8-client simulation and return its measured
/// outcome. No sockets, no wall clock, no sleeps: virtual time only
/// (see the module docs).
///
/// # Errors
/// Returns `Err` (never panics) on any setup/physics/codec failure, if a
/// player is not grounded at the end (centre height more than 0.06 m
/// from [`REST_Y`]), if `max_divergence > 0.5` m, or if any client
/// applied fewer than 50 snapshots.
pub fn run_simulation() -> Result<SimOutcome, String> {
    let (mut physics, mut ecs, players) = build_server_world()?;
    let (mut clients, mut servers) = build_endpoints();

    // Newest input seen / last consumed input tick, per client.
    let mut latest_input: Vec<Option<InputPacket>> = vec![None; CLIENT_COUNT];
    let mut consumed_tick: Vec<Option<u32>> = vec![None; CLIENT_COUNT];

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
            endpoint.client.predicted[0] += axis_x * SPEED * FIXED_DT;
            endpoint.client.predicted[2] += -axis_z * SPEED * FIXED_DT;
            // Prediction integrates the plane only; y is left wherever
            // rest/reconciliation put it (starts at REST_Y).
        }

        // Clients pump first: flushes due inputs into the server queues
        // and receives snapshots the servers flushed on earlier ticks.
        pump_clients(&mut clients, &players, now_ms, tick)?;

        // Servers drain inputs (newest tick per client wins); this also
        // flushes due snapshots into the client queues.
        for (index, endpoint) in servers.iter_mut().enumerate() {
            drain_server_inputs(endpoint, index, &mut latest_input, now_ms)?;
        }

        drive_players(&mut physics, &players, &latest_input, &mut consumed_tick)?;

        physics.step_fixed();
        physics.sync_to_ecs(&mut ecs);
        ecs.advance_tick();

        // Broadcast a full snapshot every SNAPSHOT_INTERVAL_TICKS ticks.
        if tick % SNAPSHOT_INTERVAL_TICKS == 0 {
            broadcast_snapshot(&ecs, &players, &mut servers, tick)?;
        }

        // Clients pump again: receive snapshots flushed by the server
        // drains above (due at this tick's virtual time).
        pump_clients(&mut clients, &players, now_ms, tick)?;
    }

    settle_drain(&mut clients, &mut servers, &players)?;

    build_outcome(&ecs, &players, &clients)
}

#[cfg(test)]
mod tests {
    use super::{
        ClientSim, InputPacket, InterpolationBuffers, REST_Y, TOTAL_STEPS, apply_snapshot,
        decode_input_packet, encode_input_packet, reconcile_predicted, rendered_position,
        run_simulation, scripted_axis,
    };
    use dabi_net::{EntitySnapshot, Snapshot};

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
