//! Seeded property-style stress tests for `ReliableChannel` over a
//! deterministic fault-injecting transport (loss / duplication / bounded
//! reorder, plus ack-direction-only loss), built on `FakeTransport::pair`.
//!
//! Why not `PacketSim`: it is seeded and loss/delay-capable, but it has no
//! duplication and no way to drop ack-only packets selectively, both of
//! which the properties below need. `Transport` is public, so a test-local
//! decorator implementing it is the cleanest deterministic harness and
//! exercises the exact `send_with_seq` seam `ReliableChannel` drives.
//!
//! Harness model (single-threaded, mirroring the crate's virtual-time
//! tests): a one-way reliable flow sender -> receiver. Each poll iteration
//! optionally sends a chunk, ticks both channels, then drains the receiver
//! (`poll_deliver` until empty) and the sender. `now_ms` advances by
//! `STEP_MS` per iteration; completions are asserted before `MAX_POLLS`.
//! Reorder is expressed as extra one-way delay uniform in `0..=window` ms;
//! packets due in the same poll flush in deliver-at order, so same-batch
//! arrivals reach the receiver shuffled (the reorder buffering under test).

use std::collections::BTreeMap;
use std::net::SocketAddr;

use dabi_net::{
    FakeTransport, NetError, PacketHeader, PacketKind, ReliableChannel, ReliableStats, Transport,
};

/// Messages per scenario run (payload seqs `0..MSG_COUNT`).
const MSG_COUNT: u32 = 2000;
/// Virtual-time step per poll iteration (matches the crate's e2e tests).
const STEP_MS: u64 = 10;
/// Hard bound on poll iterations per run; convergence is asserted before it.
const MAX_POLLS: u64 = 200_000;
/// Messages sent per poll iteration in the interleaved (non-burst) drive.
/// Pacing (rather than bursting) keeps the sender's unacked backlog — and
/// therefore the channel's per-ack scan cost — bounded; property P5 covers
/// the full-depth burst separately.
const CHUNK: u32 = 25;
const SENDER_PORT: u16 = 21_000;
const RECEIVER_PORT: u16 = 21_001;
const PATTERN_LEN: u32 = 24;

// ---------------------------------------------------------------------------
// Seeded PRNG (test-local, std only): 64-bit LCG, high bits out.
// ---------------------------------------------------------------------------

struct Lcg {
    state: u64,
}

impl Lcg {
    fn new(seed: u32) -> Self {
        let raw = u64::from(seed);
        Self {
            state: if raw == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                raw ^ 0xA076_1D64_78BD_642E
            },
        }
    }

    fn next_u32(&mut self) -> u32 {
        self.state = self
            .state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        u32::try_from(self.state >> 32).expect("shifted LCG state fits u32")
    }

    /// Uniform roll in basis points: `0..10_000` (`10_000` == 100%).
    fn roll_basis_points(&mut self) -> u32 {
        self.next_u32() % 10_000
    }

    /// Uniform value in `0..bound`; `bound` must be positive.
    fn below(&mut self, bound: u32) -> u32 {
        assert!(bound > 0, "bound must be positive");
        self.next_u32() % bound
    }
}

// ---------------------------------------------------------------------------
// Fault-injecting transport decorator over `FakeTransport`.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct FaultConfig {
    /// Loss rate for regular (data-carrying) packets, in basis points.
    loss_bp: u32,
    /// Probability of one extra duplicate copy, in basis points.
    duplicate_bp: u32,
    /// If set, ack-only packets (reliable kind, empty payload) are lost at
    /// this rate instead of `loss_bp` (direction split for property P4).
    ack_only_loss_bp: Option<u32>,
    /// While the injector clock is below this time (ms), ack-only packets
    /// are always dropped (100% ack blackout; 0 disables). Used by P4 to
    /// force ack-loss-driven retransmission deterministically.
    ack_blackout_until_ms: u64,
    /// Fixed one-way delay added to every packet, in ms.
    base_delay_ms: u64,
    /// Extra one-way delay is uniform in `0..=reorder_window_ms`; 0
    /// disables jitter/reorder.
    reorder_window_ms: u64,
}

struct QueuedPacket {
    dest: SocketAddr,
    kind: PacketKind,
    explicit: Option<(u32, u32, u32)>,
    payload: Vec<u8>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct InjectorStats {
    offered: u64,
    dropped_data_loss: u64,
    dropped_ack_only_loss: u64,
    extra_copies: u64,
    flushed: u64,
    flush_errors: u64,
}

/// `Transport` decorator applying seeded loss / duplication / bounded-extra
/// -delay to outbound packets, flushed into the inner transport from
/// `poll_recv` once due (the `PacketSim` shape). Loss is rolled once per
/// offered packet; a surviving packet may be enqueued twice (duplicate),
/// each copy with an independently drawn extra delay.
struct FaultInjector {
    inner: FakeTransport,
    config: FaultConfig,
    rng: Lcg,
    last_now_ms: u64,
    outbound: BTreeMap<(u64, u64), QueuedPacket>,
    next_order: u64,
    stats: InjectorStats,
}

impl FaultInjector {
    fn new(inner: FakeTransport, config: FaultConfig, seed: u32) -> Self {
        Self {
            inner,
            config,
            rng: Lcg::new(seed),
            last_now_ms: 0,
            outbound: BTreeMap::new(),
            next_order: 0,
            stats: InjectorStats::default(),
        }
    }

    fn stats(&self) -> InjectorStats {
        self.stats
    }

    fn enqueue(
        &mut self,
        dest: SocketAddr,
        kind: PacketKind,
        explicit: Option<(u32, u32, u32)>,
        payload: &[u8],
    ) {
        self.stats.offered += 1;
        let ack_only = kind == PacketKind::Reliable && payload.is_empty();
        let loss_bp = if ack_only && self.last_now_ms < self.config.ack_blackout_until_ms {
            10_000
        } else if ack_only {
            self.config.ack_only_loss_bp.unwrap_or(self.config.loss_bp)
        } else {
            self.config.loss_bp
        };
        if self.rng.roll_basis_points() < loss_bp {
            if ack_only {
                self.stats.dropped_ack_only_loss += 1;
            } else {
                self.stats.dropped_data_loss += 1;
            }
            return;
        }
        let copies = if self.rng.roll_basis_points() < self.config.duplicate_bp {
            2
        } else {
            1
        };
        if copies > 1 {
            self.stats.extra_copies += 1;
        }
        for _copy in 0..copies {
            let extra_ms = if self.config.reorder_window_ms == 0 {
                0
            } else {
                let bound = u32::try_from(self.config.reorder_window_ms + 1)
                    .expect("reorder window + 1 fits u32");
                u64::from(self.rng.below(bound))
            };
            let deliver_at = self
                .last_now_ms
                .saturating_add(self.config.base_delay_ms)
                .saturating_add(extra_ms);
            let order = self.next_order;
            self.next_order += 1;
            self.outbound.insert(
                (deliver_at, order),
                QueuedPacket {
                    dest,
                    kind,
                    explicit,
                    payload: payload.to_vec(),
                },
            );
        }
    }

    fn flush_due(&mut self) {
        while let Some((&key, _queued)) = self.outbound.iter().next() {
            if key.0 > self.last_now_ms {
                break;
            }
            let Some(queued) = self.outbound.remove(&key) else {
                break;
            };
            let result = match queued.explicit {
                Some((seq, ack, ack_bits)) => self.inner.send_with_seq(
                    queued.dest,
                    queued.kind,
                    seq,
                    ack,
                    ack_bits,
                    &queued.payload,
                ),
                None => self.inner.send(queued.dest, queued.kind, &queued.payload),
            };
            if result.is_ok() {
                self.stats.flushed += 1;
            } else {
                self.stats.flush_errors += 1;
            }
        }
    }
}

impl Transport for FaultInjector {
    fn send(&mut self, dest: SocketAddr, kind: PacketKind, payload: &[u8]) -> Result<(), NetError> {
        self.enqueue(dest, kind, None, payload);
        Ok(())
    }

    fn send_with_seq(
        &mut self,
        dest: SocketAddr,
        kind: PacketKind,
        seq: u32,
        ack: u32,
        ack_bits: u32,
        payload: &[u8],
    ) -> Result<(), NetError> {
        self.enqueue(dest, kind, Some((seq, ack, ack_bits)), payload);
        Ok(())
    }

    fn poll_recv(
        &mut self,
        now_ms: u64,
    ) -> Option<(SocketAddr, PacketKind, PacketHeader, Vec<u8>)> {
        self.last_now_ms = now_ms;
        self.flush_due();
        self.inner.poll_recv(now_ms)
    }

    fn local_addr(&self) -> Option<SocketAddr> {
        self.inner.local_addr()
    }
}

// ---------------------------------------------------------------------------
// Payloads and the single-threaded pump harness.
// ---------------------------------------------------------------------------

/// Sequence-tagged payload: `seq` little-endian plus a deterministic
/// pattern, so delivery checks both order and byte integrity.
fn payload_for(seq: u32) -> Vec<u8> {
    let pattern_len = usize::try_from(PATTERN_LEN).expect("pattern length fits usize");
    let mut payload = Vec::with_capacity(4 + pattern_len);
    payload.extend_from_slice(&seq.to_le_bytes());
    for pos in 0..PATTERN_LEN {
        let mixed = seq
            .wrapping_mul(31)
            .wrapping_add(pos.wrapping_mul(17))
            .wrapping_add(seq >> 8);
        payload.push(u8::try_from(mixed & 0xFF).expect("masked byte fits u8"));
    }
    payload
}

fn seq_of(payload: &[u8]) -> u32 {
    let prefix: [u8; 4] = payload[..4].try_into().expect("payload has seq prefix");
    u32::from_le_bytes(prefix)
}

fn addr(port: u16) -> SocketAddr {
    SocketAddr::from(([127, 0, 0, 1], port))
}

struct ScenarioOutcome {
    delivered: Vec<Vec<u8>>,
    polls: u64,
    sender_stats: ReliableStats,
    receiver_stats: ReliableStats,
    sender_injector: InjectorStats,
    receiver_injector: InjectorStats,
}

/// Run one one-way reliable flow of `MSG_COUNT` messages under `config`.
///
/// `burst == false`: messages are sent in `CHUNK`-sized batches interleaved
/// with poll iterations. `burst == true`: all messages are sent at t=0
/// before the first poll (queue-depth stress, property P5). Asserts
/// convergence (all delivered and sender fully acked) before `MAX_POLLS`.
fn run_scenario(label: &str, seed: u32, config: FaultConfig, burst: bool) -> ScenarioOutcome {
    let (fake_sender, fake_receiver) =
        FakeTransport::pair_with_addrs(addr(SENDER_PORT), addr(RECEIVER_PORT));
    let sender_seed = seed.wrapping_mul(2).wrapping_add(1);
    let receiver_seed = seed.wrapping_mul(0x9E37_79B9) ^ 0x85EB_CA6B;
    let mut sender = ReliableChannel::new(FaultInjector::new(fake_sender, config, sender_seed));
    let mut receiver =
        ReliableChannel::new(FaultInjector::new(fake_receiver, config, receiver_seed));
    let sender_addr = sender.local_addr().expect("sender addr");
    let receiver_addr = receiver.local_addr().expect("receiver addr");
    assert_ne!(sender_addr, receiver_addr, "{label} seed={seed}: addrs");

    let expected_count = usize::try_from(MSG_COUNT).expect("MSG_COUNT fits usize");
    let mut next_to_send: u32 = 0;
    if burst {
        while next_to_send < MSG_COUNT {
            sender
                .send_reliable(receiver_addr, &payload_for(next_to_send), 0)
                .expect("burst send");
            next_to_send += 1;
        }
    }

    let mut delivered: Vec<Vec<u8>> = Vec::with_capacity(expected_count);
    let mut now_ms: u64 = 0;
    let mut polls: u64 = 0;
    let mut converged = false;
    for _poll in 0..MAX_POLLS {
        polls += 1;
        if !burst {
            let chunk_end = next_to_send.saturating_add(CHUNK).min(MSG_COUNT);
            while next_to_send < chunk_end {
                sender
                    .send_reliable(receiver_addr, &payload_for(next_to_send), now_ms)
                    .expect("chunk send");
                next_to_send += 1;
            }
        }
        sender.tick(now_ms).expect("sender tick");
        receiver.tick(now_ms).expect("receiver tick");
        while let Some((from, kind, payload)) = receiver.poll_deliver(now_ms) {
            assert_eq!(from, sender_addr, "{label} seed={seed}: source addr");
            assert_eq!(kind, PacketKind::Reliable, "{label} seed={seed}: kind");
            delivered.push(payload);
        }
        let mut unexpected: u32 = 0;
        while sender.poll_deliver(now_ms).is_some() {
            unexpected += 1;
        }
        assert_eq!(
            unexpected, 0,
            "{label} seed={seed}: sender must receive no reliable data"
        );
        if next_to_send == MSG_COUNT
            && delivered.len() == expected_count
            && sender.pending_unacked() == 0
        {
            converged = true;
            break;
        }
        now_ms = now_ms.saturating_add(STEP_MS);
    }
    assert!(
        converged,
        "{label} seed={seed}: no convergence within {MAX_POLLS} polls: \
         sent={next_to_send} delivered={} pending={} sender_stats={:?} receiver_stats={:?}",
        delivered.len(),
        sender.pending_unacked(),
        sender.stats(),
        receiver.stats()
    );

    ScenarioOutcome {
        delivered,
        polls,
        sender_stats: sender.stats(),
        receiver_stats: receiver.stats(),
        sender_injector: sender.inner().stats(),
        receiver_injector: receiver.inner().stats(),
    }
}

/// Exactly-once, in-order, byte-exact delivery of every message.
fn assert_exact_in_order(label: &str, seed: u32, outcome: &ScenarioOutcome) {
    let expected_count = usize::try_from(MSG_COUNT).expect("MSG_COUNT fits usize");
    assert_eq!(
        outcome.delivered.len(),
        expected_count,
        "{label} seed={seed}: delivered count"
    );
    for (idx, payload) in outcome.delivered.iter().enumerate() {
        let expect_seq = u32::try_from(idx).expect("index fits u32");
        assert_eq!(
            seq_of(payload),
            expect_seq,
            "{label} seed={seed}: delivered[{idx}] seq prefix"
        );
        assert_eq!(
            payload,
            &payload_for(expect_seq),
            "{label} seed={seed}: delivered[{idx}] payload bytes"
        );
    }
    let expected_u64 = u64::from(MSG_COUNT);
    assert_eq!(
        outcome.receiver_stats.reliable_delivered, expected_u64,
        "{label} seed={seed}: receiver reliable_delivered"
    );
    assert_eq!(
        outcome.sender_stats.reliable_delivered, 0,
        "{label} seed={seed}: sender must deliver no reliable data"
    );
    assert_eq!(
        outcome.sender_injector.flush_errors + outcome.receiver_injector.flush_errors,
        0,
        "{label} seed={seed}: injector flush errors"
    );
}

fn config_p1() -> FaultConfig {
    FaultConfig {
        loss_bp: 1000,
        duplicate_bp: 500,
        ack_only_loss_bp: None,
        ack_blackout_until_ms: 0,
        base_delay_ms: 0,
        reorder_window_ms: 8,
    }
}

fn config_p2() -> FaultConfig {
    FaultConfig {
        loss_bp: 3000,
        duplicate_bp: 1000,
        ack_only_loss_bp: None,
        ack_blackout_until_ms: 0,
        base_delay_ms: 0,
        reorder_window_ms: 32,
    }
}

fn config_clean() -> FaultConfig {
    FaultConfig {
        loss_bp: 0,
        duplicate_bp: 0,
        ack_only_loss_bp: None,
        ack_blackout_until_ms: 0,
        base_delay_ms: 0,
        reorder_window_ms: 0,
    }
}

/// Data direction lossless; the ack-only direction loses 90% of packets.
/// Only the receiver ever emits ack-only packets in this one-way flow, so
/// the direction split isolates ack loss exactly.
fn config_ack_loss() -> FaultConfig {
    FaultConfig {
        loss_bp: 0,
        duplicate_bp: 0,
        ack_only_loss_bp: Some(9000),
        ack_blackout_until_ms: 0,
        base_delay_ms: 0,
        reorder_window_ms: 0,
    }
}

/// Data direction lossless; every ack-only packet is dropped while the
/// injector clock is below 300 ms virtual time, then acks flow freely
/// (`loss_bp == 0`). Unlike steady-rate ack loss — where a later
/// cumulative ack can rescue an earlier tail before any RTO fires — a
/// blackout longer than `RTO_MS` guarantees retransmission and dedupe.
fn config_ack_blackout() -> FaultConfig {
    FaultConfig {
        loss_bp: 0,
        duplicate_bp: 0,
        ack_only_loss_bp: None,
        ack_blackout_until_ms: 300,
        base_delay_ms: 0,
        reorder_window_ms: 0,
    }
}

// ---------------------------------------------------------------------------
// Properties.
// ---------------------------------------------------------------------------

/// P1: eventual exactly-once in-order delivery under 10% loss, 5%
/// duplication, reorder extra delay <= 8 ms. Seeds 1..=20, 2000 each.
#[test]
fn p1_loss10_dup5_reorder8_seeds_1_to_20() {
    for seed in 1..=20u32 {
        let outcome = run_scenario("P1", seed, config_p1(), false);
        assert_exact_in_order("P1", seed, &outcome);
        assert!(
            outcome.sender_injector.dropped_data_loss
                + outcome.sender_injector.dropped_ack_only_loss
                + outcome.receiver_injector.dropped_data_loss
                + outcome.receiver_injector.dropped_ack_only_loss
                > 0,
            "P1 seed={seed}: loss was never injected (polls={})",
            outcome.polls
        );
        assert!(
            outcome.sender_injector.extra_copies + outcome.receiver_injector.extra_copies > 0,
            "P1 seed={seed}: duplication was never injected (polls={})",
            outcome.polls
        );
        assert!(
            outcome.receiver_stats.buffered_events > 0,
            "P1 seed={seed}: reorder buffering never exercised (polls={})",
            outcome.polls
        );
        assert!(
            outcome.sender_stats.retransmits > 0,
            "P1 seed={seed}: loss must drive retransmits (polls={})",
            outcome.polls
        );
    }
}

/// P2: same under harsher faults — 30% loss, 10% duplication, reorder
/// extra delay <= 32 ms. Seeds 1..=10, 2000 messages each.
#[test]
fn p2_loss30_dup10_reorder32_seeds_1_to_10() {
    for seed in 1..=10u32 {
        let outcome = run_scenario("P2", seed, config_p2(), false);
        assert_exact_in_order("P2", seed, &outcome);
        assert!(
            outcome.sender_injector.dropped_data_loss
                + outcome.sender_injector.dropped_ack_only_loss
                + outcome.receiver_injector.dropped_data_loss
                + outcome.receiver_injector.dropped_ack_only_loss
                > 0,
            "P2 seed={seed}: loss was never injected (polls={})",
            outcome.polls
        );
        assert!(
            outcome.sender_injector.extra_copies + outcome.receiver_injector.extra_copies > 0,
            "P2 seed={seed}: duplication was never injected (polls={})",
            outcome.polls
        );
        assert!(
            outcome.receiver_stats.buffered_events > 0,
            "P2 seed={seed}: reorder buffering never exercised (polls={})",
            outcome.polls
        );
        assert!(
            outcome.sender_stats.retransmits > 0,
            "P2 seed={seed}: loss must drive retransmits (polls={})",
            outcome.polls
        );
    }
}

/// P3: zero-loss baseline — everything delivered in order, no duplicates,
/// no retransmits, and convergence on the fast path.
#[test]
fn p3_zero_loss_clean_fast_path() {
    let outcome = run_scenario("P3", 1, config_clean(), false);
    assert_exact_in_order("P3", 1, &outcome);
    assert_eq!(
        outcome.receiver_stats.duplicates_dropped, 0,
        "P3: clean path must drop no duplicates"
    );
    assert_eq!(
        outcome.sender_stats.retransmits, 0,
        "P3: clean path must not retransmit (polls={})",
        outcome.polls
    );
    assert_eq!(
        outcome.sender_injector.dropped_data_loss
            + outcome.sender_injector.dropped_ack_only_loss
            + outcome.receiver_injector.dropped_data_loss
            + outcome.receiver_injector.dropped_ack_only_loss
            + outcome.sender_injector.extra_copies
            + outcome.receiver_injector.extra_copies,
        0,
        "P3: clean config must inject no faults"
    );
    assert!(
        outcome.polls < 1000,
        "P3: clean path must converge fast, took {} polls",
        outcome.polls
    );
}

/// P4: ack-direction loss only, data direction lossless (the injector's
/// direction split keys on empty-payload reliable packets, which only the
/// receiver emits in this one-way flow). Two regimes per seed:
/// (a) steady 90% ack loss — exactly-once in-order delivery and full sender
///     acking must still hold. No retransmit count is asserted here: a
///     later cumulative ack can legitimately rescue an earlier tail
///     before any RTO fires (observed on seed 3 in development, where the
///     core property held with zero retransmits).
/// (b) 300 ms ack blackout (> RTO) then free flow — retransmission and
///     receiver dedupe are guaranteed by construction and asserted.
/// Seeds 1..=5 for both regimes.
#[test]
fn p4_ack_only_loss_retransmit_and_dedupe() {
    for seed in 1..=5u32 {
        let steady = run_scenario("P4-steady", seed, config_ack_loss(), false);
        assert_exact_in_order("P4-steady", seed, &steady);
        assert!(
            steady.receiver_injector.dropped_ack_only_loss > 0,
            "P4-steady seed={seed}: ack loss was never injected (polls={})",
            steady.polls
        );
        assert_eq!(
            steady.sender_injector.dropped_data_loss + steady.receiver_injector.dropped_data_loss,
            0,
            "P4-steady seed={seed}: data direction must stay lossless"
        );

        let blackout = run_scenario("P4-blackout", seed, config_ack_blackout(), false);
        assert_exact_in_order("P4-blackout", seed, &blackout);
        assert!(
            blackout.receiver_injector.dropped_ack_only_loss > 0,
            "P4-blackout seed={seed}: ack blackout never dropped (polls={})",
            blackout.polls
        );
        assert_eq!(
            blackout.sender_injector.dropped_data_loss
                + blackout.receiver_injector.dropped_data_loss,
            0,
            "P4-blackout seed={seed}: data direction must stay lossless"
        );
        assert!(
            blackout.sender_stats.retransmits > 0,
            "P4-blackout seed={seed}: ack blackout must drive retransmits (polls={})",
            blackout.polls
        );
        assert!(
            blackout.receiver_stats.duplicates_dropped > 0,
            "P4-blackout seed={seed}: retransmits must be deduped, not redelivered (polls={})",
            blackout.polls
        );
    }
}

/// P5: burst — all 2000 messages are sent before the first poll (full
/// queue depth on sender and injector), then drained under P1 faults.
/// No drops beyond the injected fault rates, no panics, in-order delivery.
/// Seeds 1..=3.
#[test]
fn p5_burst_all_sent_before_first_poll() {
    for seed in 1..=3u32 {
        let outcome = run_scenario("P5", seed, config_p1(), true);
        assert_exact_in_order("P5", seed, &outcome);
        assert!(
            outcome.receiver_stats.buffered_events > 0,
            "P5 seed={seed}: burst reorder buffering never exercised (polls={})",
            outcome.polls
        );
        assert!(
            outcome.sender_stats.retransmits > 0,
            "P5 seed={seed}: burst faults must drive retransmits (polls={})",
            outcome.polls
        );
    }
}

/// Determinism: the same seed and parameters run twice must reproduce the
/// identical delivered sequence (and identical counters/poll counts).
#[test]
fn determinism_same_seed_reproduces_delivered_sequence() {
    let first = run_scenario("DET", 7, config_p1(), false);
    let second = run_scenario("DET", 7, config_p1(), false);
    assert_eq!(
        first.delivered, second.delivered,
        "DET: same seed must reproduce the identical delivered sequence"
    );
    assert_eq!(first.polls, second.polls, "DET: poll counts must match");
    assert_eq!(
        first.sender_stats, second.sender_stats,
        "DET: sender stats must match"
    );
    assert_eq!(
        first.receiver_stats, second.receiver_stats,
        "DET: receiver stats must match"
    );
    assert_exact_in_order("DET", 7, &first);
}
