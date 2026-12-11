//! Deterministic packet simulator decorator (ADR-0014 Decision 4, Probe B).
//!
//! `PacketSim<T>` wraps any [`Transport`]. Delay and loss are applied **once
//! per packet journey, at the sender-side sim's outbound enqueue**: with a
//! sim on each endpoint, A→B traffic is delayed/lost by A's sim and B→A by
//! B's sim, totalling the configured one-way delay each way (150 ms RTT at
//! the 75 ms preset). Applying delay again on inbound capture would double
//! -count every journey, so inbound packets pass through immediately after
//! due outbound packets are flushed. Loss likewise applies only at outbound
//! enqueue.
//!
//! Clock: the trait's `send` carries no timestamp, so the sim keeps the last
//! time it was advanced to — via [`PacketSim::advance_time`] or the
//! `now_ms` argument of [`Transport::poll_recv`] — and stamps outbound
//! packets with `now + delay`. Simulated time only: no wall clock, no sleep.
//! Same seed ⇒ identical loss/delay statistics (Probe B determinism).

use std::collections::BTreeMap;
use std::net::SocketAddr;

use crate::codec::{NetError, PacketHeader, PacketKind};
use crate::transport::Transport;

/// Simulation parameters for one direction of travel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SimConfig {
    /// Base one-way delay in ms (75 at the Phase-8 preset).
    pub one_way_delay_ms: u64,
    /// Uniform jitter ± this many ms (20 at the preset).
    pub jitter_ms: u64,
    /// Loss probability in percent, 0.0..=100.0 (2.0 at the preset).
    /// Values outside are clamped on use.
    pub loss_percent: f64,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            one_way_delay_ms: 75,
            jitter_ms: 20,
            loss_percent: 2.0,
        }
    }
}

/// Counters for a [`PacketSim`]. Delay statistics cover packets accepted
/// into the outbound queue (i.e. not lost), measured at enqueue time.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SimStats {
    /// Packets offered to `send`/`send_with_seq`.
    pub sent_into_sim: u64,
    /// Packets dropped by the loss roll (never reach the inner transport).
    pub dropped_loss: u64,
    /// Due packets flushed into the inner transport.
    pub flushed_to_inner: u64,
    /// Inner-transport send errors while flushing.
    pub flush_errors: u64,
    /// Packets delivered to the sim's caller via `poll_recv`.
    pub delivered_to_caller: u64,
    /// Sum of applied one-way delays over accepted packets.
    pub delay_sum_ms: u64,
    /// Number of accepted packets contributing to `delay_sum_ms`.
    pub delay_count: u64,
    /// Minimum applied delay (0 when nothing accepted yet).
    pub delay_min_ms: u64,
    /// Maximum applied delay.
    pub delay_max_ms: u64,
}

impl SimStats {
    /// Mean applied one-way delay in ms (0.0 when nothing accepted yet).
    pub fn mean_delay_ms(&self) -> f64 {
        if self.delay_count == 0 {
            0.0
        } else {
            #[allow(clippy::cast_precision_loss)] // counts are small; mean is indicative
            {
                self.delay_sum_ms as f64 / self.delay_count as f64
            }
        }
    }
}

/// Handwritten xorshift32 RNG (no `rand` dependency, Probe B design).
/// Seed 0 is remapped to `0x9E37_79B9` because xorshift is stuck at zero.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XorShift32 {
    state: u32,
}

impl XorShift32 {
    /// New RNG for `seed` (0 maps to the golden-gamma constant, documented).
    pub fn new(seed: u32) -> Self {
        Self {
            state: if seed == 0 { 0x9E37_79B9 } else { seed },
        }
    }

    /// Next 32-bit output: `x ^= x<<13; x ^= x>>17; x ^= x<<5`.
    pub fn next_u32(&mut self) -> u32 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.state = x;
        x
    }

    /// Next value in `[0.0, 1.0]`.
    #[allow(clippy::cast_precision_loss)] // u32->f64 for a probability roll
    pub fn next_f64(&mut self) -> f64 {
        f64::from(self.next_u32()) / f64::from(u32::MAX)
    }
}

struct QueuedOut {
    dest: SocketAddr,
    kind: PacketKind,
    /// `Some((seq, ack, ack_bits))` for explicit-seq sends, `None` for plain
    /// sends (inner transport assigns seq/ack itself at flush time, so plain
    /// seqs reflect flush order — documented sim semantics).
    explicit: Option<(u32, u32, u32)>,
    payload: Vec<u8>,
}

/// Decorator applying seeded delay/loss/jitter to outbound packets of an
/// inner [`Transport`]. See the module docs for clock and once-per-journey
/// semantics.
pub struct PacketSim<T: Transport> {
    inner: T,
    config: SimConfig,
    rng: XorShift32,
    now_ms: u64,
    /// `(deliver_at_ms, insertion_order)` → queued packet; `BTreeMap` keeps
    /// flush order deterministic (earliest first, insertion tie-break),
    /// which is what makes jitter-induced reordering reproducible.
    outbound: BTreeMap<(u64, u64), QueuedOut>,
    next_order: u64,
    stats: SimStats,
}

impl<T: Transport> PacketSim<T> {
    /// Wrap `inner` with `config` and RNG seeded by `seed`.
    pub fn new(inner: T, config: SimConfig, seed: u32) -> Self {
        Self {
            inner,
            config,
            rng: XorShift32::new(seed),
            now_ms: 0,
            outbound: BTreeMap::new(),
            next_order: 0,
            stats: SimStats::default(),
        }
    }

    /// Set the sim clock used to stamp subsequently sent packets.
    /// (`poll_recv(now_ms)` also advances the clock.)
    pub fn advance_time(&mut self, now_ms: u64) {
        self.now_ms = now_ms;
    }

    /// Current sim clock.
    pub fn now_ms(&self) -> u64 {
        self.now_ms
    }

    /// The wrapped transport.
    pub fn inner(&self) -> &T {
        &self.inner
    }

    /// Mutable access to the wrapped transport.
    pub fn inner_mut(&mut self) -> &mut T {
        &mut self.inner
    }

    /// Consume the sim, returning the wrapped transport.
    pub fn into_inner(self) -> T {
        self.inner
    }

    /// Active configuration.
    pub fn config(&self) -> SimConfig {
        self.config
    }

    /// Snapshot of counters.
    pub fn stats(&self) -> SimStats {
        self.stats
    }

    /// Number of packets currently in flight (queued, not yet due/flushed).
    pub fn in_flight(&self) -> usize {
        self.outbound.len()
    }

    fn sample_jitter_ms(&mut self) -> i64 {
        // Consume one roll always (Probe B order: loss roll, then jitter),
        // so per-packet RNG consumption is config-independent.
        let roll = u64::from(self.rng.next_u32());
        let effective = i64::try_from(self.config.jitter_ms.min(1_000_000)).unwrap_or(i64::MAX);
        if effective == 0 {
            return 0;
        }
        let range = u64::try_from(effective * 2 + 1).unwrap_or(0);
        #[allow(clippy::cast_possible_wrap)] // range <= 2_000_001, fits i64
        let offset = (roll % range) as i64;
        offset - effective
    }

    fn enqueue(
        &mut self,
        dest: SocketAddr,
        kind: PacketKind,
        explicit: Option<(u32, u32, u32)>,
        payload: &[u8],
    ) {
        self.stats.sent_into_sim += 1;
        let loss_roll = self.rng.next_f64() * 100.0;
        let loss_pct = self.config.loss_percent.clamp(0.0, 100.0);
        if loss_roll < loss_pct {
            self.stats.dropped_loss += 1;
            return;
        }
        let jitter = self.sample_jitter_ms();
        let base = i64::try_from(self.config.one_way_delay_ms).unwrap_or(i64::MAX);
        let delay = (base + jitter).max(0);
        #[allow(clippy::cast_sign_loss)] // delay >= 0 after max(0)
        let delay_ms = delay as u64;
        let deliver_at = self.now_ms.saturating_add(delay_ms);

        if self.stats.delay_count == 0 || delay_ms < self.stats.delay_min_ms {
            self.stats.delay_min_ms = delay_ms;
        }
        if delay_ms > self.stats.delay_max_ms {
            self.stats.delay_max_ms = delay_ms;
        }
        self.stats.delay_sum_ms = self.stats.delay_sum_ms.saturating_add(delay_ms);
        self.stats.delay_count += 1;

        let order = self.next_order;
        self.next_order += 1;
        self.outbound.insert(
            (deliver_at, order),
            QueuedOut {
                dest,
                kind,
                explicit,
                payload: payload.to_vec(),
            },
        );
    }

    fn flush_due(&mut self) {
        while let Some((&key, _)) = self.outbound.iter().next() {
            if key.0 > self.now_ms {
                break;
            }
            let Some(pkt) = self.outbound.remove(&key) else {
                break;
            };
            let result = match pkt.explicit {
                Some((seq, ack, ack_bits)) => {
                    self.inner
                        .send_with_seq(pkt.dest, pkt.kind, seq, ack, ack_bits, &pkt.payload)
                }
                None => self.inner.send(pkt.dest, pkt.kind, &pkt.payload),
            };
            match result {
                Ok(()) => self.stats.flushed_to_inner += 1,
                Err(_) => self.stats.flush_errors += 1,
            }
        }
    }
}

impl<T: Transport> Transport for PacketSim<T> {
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
        self.now_ms = now_ms;
        self.flush_due();
        // Inbound: pass through immediately (delay/loss already applied
        // once per journey at the sender-side sim — see module docs).
        let packet = self.inner.poll_recv(now_ms)?;
        self.stats.delivered_to_caller += 1;
        Some(packet)
    }

    fn local_addr(&self) -> Option<SocketAddr> {
        self.inner.local_addr()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::FakeTransport;
    use std::net::SocketAddr;

    fn addr(port: u16) -> SocketAddr {
        SocketAddr::from(([127, 0, 0, 1], port))
    }

    /// Run 10k sends through a sim over a fake transport (Probe B shape:
    /// 100 Hz simulated, seed 42) and return final stats.
    fn run_10k(seed: u32) -> SimStats {
        let fake = FakeTransport::new(addr(9100));
        let mut sim = PacketSim::new(fake, SimConfig::default(), seed);
        let dest = addr(9200);
        for i in 0..10_000u64 {
            sim.advance_time(i * 10);
            sim.send(dest, PacketKind::Unreliable, &i.to_le_bytes())
                .expect("sim send");
        }
        // Jump past the max delay and flush everything due.
        sim.poll_recv(200_000);
        assert_eq!(sim.in_flight(), 0);
        let stats = sim.stats();
        assert_eq!(stats.sent_into_sim, 10_000);
        assert_eq!(stats.flush_errors, 0);
        assert_eq!(
            stats.flushed_to_inner + stats.dropped_loss,
            10_000,
            "every sent packet accounted: {stats:?}"
        );
        assert_eq!(sim.inner().sent.len() as u64, stats.flushed_to_inner);
        stats
    }

    #[test]
    fn sim_probe_b_bands_seed42() {
        let stats = run_10k(42);
        // Probe B bands: loss 2% ± 0.5pp over 10k (binomial σ≈14).
        assert!(
            (150..=250).contains(&stats.dropped_loss),
            "loss {} outside 150..=250 band",
            stats.dropped_loss
        );
        let mean = stats.mean_delay_ms();
        assert!(
            (70.0..=80.0).contains(&mean),
            "mean delay {mean} outside [70,80]"
        );
        assert!(stats.delay_min_ms >= 55, "min {} < 55", stats.delay_min_ms);
        assert!(stats.delay_max_ms <= 95, "max {} > 95", stats.delay_max_ms);
        assert_eq!(stats.delay_count, 10_000 - stats.dropped_loss);
    }

    #[test]
    fn sim_determinism_same_seed_identical_stats() {
        let a = run_10k(42);
        let b = run_10k(42);
        assert_eq!(a, b);
        // A different seed almost surely differs in loss count (sanity that
        // the seed actually drives the stream); not asserted strictly.
        let c = run_10k(7);
        assert_eq!(c.sent_into_sim, 10_000);
        assert!((150..=250).contains(&c.dropped_loss));
    }

    #[test]
    fn sim_zero_loss_and_zero_jitter_is_exact_delay() {
        let fake = FakeTransport::new(addr(9300));
        let cfg = SimConfig {
            one_way_delay_ms: 30,
            jitter_ms: 0,
            loss_percent: 0.0,
        };
        let mut sim = PacketSim::new(fake, cfg, 123);
        let dest = addr(9400);
        sim.advance_time(100);
        sim.send(dest, PacketKind::Unreliable, b"a").expect("send");
        sim.poll_recv(129);
        assert_eq!(sim.inner().sent.len(), 0, "not yet due at t=129");
        sim.poll_recv(130);
        assert_eq!(sim.inner().sent.len(), 1, "due at t=130");
        let stats = sim.stats();
        assert_eq!(stats.dropped_loss, 0);
        assert_eq!(stats.delay_min_ms, 30);
        assert_eq!(stats.delay_max_ms, 30);
        assert_eq!(stats.mean_delay_ms(), 30.0);
    }

    #[test]
    fn sim_total_loss_drops_everything() {
        let fake = FakeTransport::new(addr(9500));
        let cfg = SimConfig {
            one_way_delay_ms: 10,
            jitter_ms: 5,
            loss_percent: 100.0,
        };
        let mut sim = PacketSim::new(fake, cfg, 99);
        for _ in 0..100 {
            sim.advance_time(0);
            sim.send(addr(9600), PacketKind::Reliable, b"x")
                .expect("send");
        }
        sim.poll_recv(10_000);
        let stats = sim.stats();
        assert_eq!(stats.dropped_loss, 100);
        assert_eq!(stats.flushed_to_inner, 0);
        assert_eq!(stats.delay_count, 0);
        assert_eq!(sim.inner().sent.len(), 0);
    }

    #[test]
    fn sim_jitter_reorders_by_deliver_at_then_insertion() {
        // With base 10 / jitter 50, delays clamp at 0 and vary widely, so
        // later-sent packets can flush earlier. Deterministic for seed 5.
        let fake = FakeTransport::new(addr(9700));
        let cfg = SimConfig {
            one_way_delay_ms: 10,
            jitter_ms: 50,
            loss_percent: 0.0,
        };
        let mut sim = PacketSim::new(fake, cfg, 5);
        let dest = addr(9800);
        for i in 0..50u32 {
            sim.advance_time(0);
            sim.send_with_seq(dest, PacketKind::Reliable, i, NO_ACK_FOR_TEST, 0, &[])
                .expect("send");
        }
        sim.poll_recv(1_000);
        let flushed: Vec<u32> = sim.inner().sent.iter().map(|(_, _, h, _)| h.seq).collect();
        assert_eq!(flushed.len(), 50);
        // All seqs present exactly once (explicit seq preserved through sim).
        let mut sorted = flushed.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..50).collect::<Vec<u32>>());
        // And flush order is deliver_at-sorted, which for this seed differs
        // from insertion order (reorder really happens).
        assert_ne!(flushed, (0..50).collect::<Vec<u32>>());
    }

    const NO_ACK_FOR_TEST: u32 = u32::MAX;

    #[test]
    fn xorshift_zero_seed_remapped_and_sequence_stable() {
        let mut a = XorShift32::new(0);
        let mut b = XorShift32::new(0x9E37_79B9);
        for _ in 0..16 {
            assert_eq!(a.next_u32(), b.next_u32());
        }
        let mut c = XorShift32::new(42);
        let first = c.next_u32();
        assert_ne!(first, 0);
        // xorshift32 with nonzero state never reaches 0 (full period 2^32-1).
        for _ in 0..1000 {
            assert_ne!(c.next_u32(), 0);
        }
    }
}
