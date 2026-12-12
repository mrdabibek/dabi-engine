//! Reliable-channel benchmark: pump 10,000 messages through a
//! `ReliableChannel` pair over in-memory `FakeTransport` endpoints
//! (no network, no sleeps — virtual `tick(now)` time, mirroring the
//! chunked send/poll cadence of `tests/reliable_props.rs`).
//!
//! Three cadences:
//! * `chunked25_lossless` — the property-harness pacing (25 messages per
//!   poll iteration).
//! * `burst_lossless` — all 10,000 messages sent before the first poll
//!   (the P5 burst cadence): the sender drains 10,000 ack-only packets
//!   against a full 10,000-entry unacked backlog, so ack-processing
//!   cost dominates here.
//! * `chunked25_lossy10` — chunked pacing behind a minimal seeded-loss
//!   transport decorator (10% of all packets dropped, data and ack-only
//!   alike); retransmission via the RTO timer recovers every message.
//! * `tick_20000_unacked_1000_empty_ticks` — a large unacked backlog with
//!   1,000 `tick` calls at which nothing is due: isolates the cost of the
//!   RTO due-scan when `tick` is called frequently with no retransmits.
//!
//! Setup (`iter_batched`, untimed) builds a fresh channel pair; the
//! timed routine pumps to completion and asserts every message was
//! delivered exactly once, in order, and fully acked. Payloads are
//! prebuilt once outside the timed region.
//! Run with e.g.
//! `cargo bench -p dabi_net --bench reliable -- --quick`.

use std::net::SocketAddr;

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use dabi_net::{FakeTransport, NetError, PacketHeader, PacketKind, ReliableChannel, Transport};

const MSG_COUNT: usize = 10_000;
const CHUNK: u32 = 25;
const STEP_MS: u64 = 10;
const MAX_POLLS: u64 = 200_000;
const PATTERN_LEN: u32 = 20;
const SENDER_PORT: u16 = 22_100;
const RECEIVER_PORT: u16 = 22_101;
const TICK_STORM_BACKLOG: usize = 20_000;
const TICK_STORM_TICKS: u64 = 1_000;
const TICK_STORM_NOW_MS: u64 = 1_000;
/// Loss rate for the lossy variant, in basis points (10%).
const LOSS_BP: u64 = 1000;

fn addr(port: u16) -> SocketAddr {
    SocketAddr::from(([127, 0, 0, 1], port))
}

/// Sequence-tagged payload (same shape as `reliable_props`): seq prefix
/// plus a deterministic pattern byte per position.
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

fn payloads() -> Vec<Vec<u8>> {
    (0..MSG_COUNT)
        .map(|index| {
            let seq = u32::try_from(index).expect("bench index fits u32");
            payload_for(seq)
        })
        .collect()
}

/// Minimal seeded-loss decorator over `FakeTransport` for the lossy
/// variant: drops each offered packet (data or ack-only) with
/// probability `LOSS_BP`/`10_000` via xorshift64. No delay, no reorder,
/// no duplication — recovery is entirely the channel's RTO retransmit.
struct LossyTransport {
    inner: FakeTransport,
    state: u64,
}

impl LossyTransport {
    fn new(inner: FakeTransport, seed: u64) -> Self {
        Self {
            inner,
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
        }
    }

    fn dropped(&mut self) -> bool {
        // xorshift64 (13/7/17).
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x % 10_000 < LOSS_BP
    }
}

impl Transport for LossyTransport {
    fn send(&mut self, dest: SocketAddr, kind: PacketKind, payload: &[u8]) -> Result<(), NetError> {
        if self.dropped() {
            return Ok(());
        }
        self.inner.send(dest, kind, payload)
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
        if self.dropped() {
            return Ok(());
        }
        self.inner
            .send_with_seq(dest, kind, seq, ack, ack_bits, payload)
    }

    fn poll_recv(
        &mut self,
        now_ms: u64,
    ) -> Option<(SocketAddr, PacketKind, PacketHeader, Vec<u8>)> {
        self.inner.poll_recv(now_ms)
    }

    fn local_addr(&self) -> Option<SocketAddr> {
        self.inner.local_addr()
    }
}

/// Pump `payloads` sender -> receiver until every message is delivered
/// and the sender is fully acked: optionally send in `chunk`-sized
/// batches interleaved with polls (the `reliable_props` cadence), tick
/// both channels on virtual time, drain the receiver, then drain the
/// sender (ack-only packets). Asserts in-order delivery by seq prefix.
fn pump_to_completion<T: Transport>(
    sender: &mut ReliableChannel<T>,
    receiver: &mut ReliableChannel<T>,
    payloads: &[Vec<u8>],
    chunk: u32,
) -> usize {
    let receiver_addr = receiver.local_addr().expect("receiver addr");
    let sender_addr = sender.local_addr().expect("sender addr");
    let total = u32::try_from(payloads.len()).expect("payload count fits u32");
    let mut next_to_send: u32 = 0;
    let mut delivered: usize = 0;
    let mut now_ms: u64 = 0;
    let mut converged = false;
    for _poll in 0..MAX_POLLS {
        let chunk_end = next_to_send.saturating_add(chunk).min(total);
        while next_to_send < chunk_end {
            let index = usize::try_from(next_to_send).expect("seq fits usize");
            sender
                .send_reliable(receiver_addr, &payloads[index], now_ms)
                .expect("bench send reliable");
            next_to_send += 1;
        }
        sender.tick(now_ms).expect("bench sender tick");
        receiver.tick(now_ms).expect("bench receiver tick");
        while let Some((from, kind, payload)) = receiver.poll_deliver(now_ms) {
            assert_eq!(from, sender_addr, "bench: source addr");
            assert_eq!(kind, PacketKind::Reliable, "bench: kind");
            let expect_seq = u32::try_from(delivered).expect("delivered fits u32");
            assert_eq!(&payload[..4], &expect_seq.to_le_bytes(), "bench: in-order");
            delivered += 1;
        }
        while sender.poll_deliver(now_ms).is_some() {}
        if next_to_send == total && delivered == payloads.len() && sender.pending_unacked() == 0 {
            converged = true;
            break;
        }
        now_ms = now_ms.saturating_add(STEP_MS);
    }
    assert!(
        converged,
        "bench: no convergence: sent={next_to_send} delivered={delivered} pending={}",
        sender.pending_unacked()
    );
    delivered
}

fn bench_reliable_channel(criterion: &mut Criterion) {
    let payloads = payloads();
    let mut group = criterion.benchmark_group("reliable_channel");

    // Lossless, property-harness pacing: 25 messages per poll.
    group.bench_function("pump_10000_chunked25_lossless", |bencher| {
        bencher.iter_batched(
            || {
                let (fake_sender, fake_receiver) =
                    FakeTransport::pair_with_addrs(addr(SENDER_PORT), addr(RECEIVER_PORT));
                (
                    ReliableChannel::new(fake_sender),
                    ReliableChannel::new(fake_receiver),
                )
            },
            |(mut sender, mut receiver)| {
                let delivered = pump_to_completion(&mut sender, &mut receiver, &payloads, CHUNK);
                assert_eq!(delivered, MSG_COUNT, "bench: delivered count");
                assert_eq!(sender.pending_unacked(), 0, "bench: sender fully acked");
                std::hint::black_box(delivered)
            },
            BatchSize::PerIteration,
        );
    });

    // Lossless burst: the whole flow is offered before the first poll,
    // so ack processing runs against the full unacked backlog.
    group.bench_function("pump_10000_burst_lossless", |bencher| {
        let burst = u32::try_from(MSG_COUNT).expect("MSG_COUNT fits u32");
        bencher.iter_batched(
            || {
                let (fake_sender, fake_receiver) =
                    FakeTransport::pair_with_addrs(addr(SENDER_PORT), addr(RECEIVER_PORT));
                (
                    ReliableChannel::new(fake_sender),
                    ReliableChannel::new(fake_receiver),
                )
            },
            |(mut sender, mut receiver)| {
                let delivered = pump_to_completion(&mut sender, &mut receiver, &payloads, burst);
                assert_eq!(delivered, MSG_COUNT, "bench: delivered count");
                assert_eq!(sender.pending_unacked(), 0, "bench: sender fully acked");
                std::hint::black_box(delivered)
            },
            BatchSize::PerIteration,
        );
    });

    // Lossy (10% drop on every packet), chunked pacing.
    group.bench_function("pump_10000_chunked25_lossy10", |bencher| {
        bencher.iter_batched(
            || {
                let (fake_sender, fake_receiver) =
                    FakeTransport::pair_with_addrs(addr(SENDER_PORT), addr(RECEIVER_PORT));
                (
                    ReliableChannel::new(LossyTransport::new(fake_sender, 0x2545_F491_4F6C_DD1D)),
                    ReliableChannel::new(LossyTransport::new(fake_receiver, 0x1234_5678_9ABC_DEF0)),
                )
            },
            |(mut sender, mut receiver)| {
                let delivered = pump_to_completion(&mut sender, &mut receiver, &payloads, CHUNK);
                assert_eq!(delivered, MSG_COUNT, "bench: delivered count");
                assert_eq!(sender.pending_unacked(), 0, "bench: sender fully acked");
                std::hint::black_box(delivered)
            },
            BatchSize::PerIteration,
        );
    });

    // Tick storm: 20,000 unacked payloads (all last sent at
    // `TICK_STORM_NOW_MS`, so nothing is due) and 1,000 empty ticks.
    // A linear due-scan costs O(backlog) per tick; a time-keyed due
    // index costs ~O(log n) per tick when nothing is due.
    group.bench_function("tick_20000_unacked_1000_empty_ticks", |bencher| {
        bencher.iter_batched(
            || {
                let mut sender = ReliableChannel::new(FakeTransport::new(addr(SENDER_PORT)));
                let dest = addr(RECEIVER_PORT);
                for _ in 0..TICK_STORM_BACKLOG {
                    sender
                        .send_reliable(dest, b"tick-storm", TICK_STORM_NOW_MS)
                        .expect("bench tick-storm send");
                }
                assert_eq!(sender.pending_unacked(), TICK_STORM_BACKLOG);
                sender
            },
            |mut sender| {
                for _ in 0..TICK_STORM_TICKS {
                    sender
                        .tick(TICK_STORM_NOW_MS)
                        .expect("bench tick-storm tick");
                }
                assert_eq!(sender.stats().retransmits, 0, "bench: nothing due");
                assert_eq!(sender.pending_unacked(), TICK_STORM_BACKLOG);
                std::hint::black_box(sender.pending_unacked())
            },
            BatchSize::PerIteration,
        );
    });

    group.finish();
}

criterion_group!(benches, bench_reliable_channel);
criterion_main!(benches);
