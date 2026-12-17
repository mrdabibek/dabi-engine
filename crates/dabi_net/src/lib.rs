//! Dabi Engine networking (Tier 3): custom UDP transport + deterministic
//! packet simulation + reliable-ordered lane. First slice per ADR-0014.
//!
//! Architecture (composable `Transport` decorators):
//!
//! ```text
//! ReliableChannel<PacketSim<UdpTransport>>
//!   reliable lane ─▶ sim (delay/loss, virtual clock) ─▶ std UDP socket
//! ```
//!
//! * `codec` — 20-byte versioned envelope (magic/version/kind/session/
//!   seq/ack/ack-bits), bounded total decoder, wrapping seq arithmetic and
//!   the [`AckTracker`] window. Header `seq` has a separate space per
//!   [`PacketKind`]; header ack fields always refer to the reliable space.
//! * [`UdpTransport`] — non-blocking std UDP behind the [`Transport`] seam;
//!   one packet per `poll_recv`, callers drain to `WouldBlock` every tick
//!   (Probe A: burst-then-read loses most packets to socket buffers even on
//!   loopback; concurrent drain is lossless). Opt-in shared-secret
//!   admission ([`SessionToken`] expected/client tokens): a gated server
//!   drops packets from endpoints that have not
//!   helloed with the expected token, counted in
//!   [`TransportStats::dropped_not_admitted`]; open by default.
//! * [`PacketSim`] — seeded xorshift32 delay/jitter/loss decorator on
//!   simulated time (no wall clock, no sleeps), Phase-8 preset by default
//!   (75 ms one-way, ±20 ms jitter, 2% loss). Delay+loss apply once per
//!   journey at the sender-side sim; see the `sim` module docs.
//! * [`ReliableChannel`] — reliable-ordered lane (ack + resend after
//!   [`RTO_MS`], in-order delivery with reorder buffering, duplicate/stale
//!   accounting) plus newest-wins unreliable delivery, over any transport
//!   honouring explicit seq/ack fields.
//! * [`snapshot`] — transform snapshot codecs: v1 full (tick + bounded
//!   entity count + packed id + translation/rotation/scale per entity,
//!   48 bytes/entity, strict bounded decode, unchanged for arena
//!   back-compat) plus delta-against-baseline encoding (16-byte header +
//!   changed 48B records + removed ids, entities matched by packed id),
//!   a kind-prefixed `*_any` migration pair, and the one-baseline
//!   [`SnapshotDeltas`] tracker with forced-full resync every
//!   [`FULL_RESYNC_INTERVAL`] ticks/encodes.
//! * [`prediction`] — generic closure-based client prediction buffer
//!   ([`PredictionBuffer`]): apply local commands with sequence numbers,
//!   trim acknowledged pending commands on reconcile, replay the unacked
//!   tail from the authoritative server state, and report whether the
//!   replay corrected the previous prediction beyond an `epsilon`
//!   difference threshold (`ReconcileOutcome`). No arena world types;
//!   refuses new predictions at a pending cap with
//!   [`PredictionError::TooManyPending`].
//! * [`test_support::FakeTransport`] — in-memory point-to-point transport
//!   for tests/simulations (paired queues behind the same seam).
//!
//! Honest v1 limitations: **plaintext** UDP on trusted networks only — the
//! u32 link session id rejects accidental cross-talk, and the opt-in
//! [`SessionToken`] admission hello is likewise an admission gate only
//! (plaintext shared secret, checked once at hello, sessions keyed by
//! endpoint address) — neither is authentication or encryption (ADR-0014
//! Decisions 1/3; QUIC is the recorded future seam behind [`Transport`]).
//! No congestion control, no fragmentation
//! (payloads over [`MAX_PAYLOAD`] are rejected loud), fixed RTO,
//! unbounded-in-principle unacked/reorder maps bounded only by caller
//! pacing. Real-WAN behaviour
//! is NOT VERIFIED; loopback + simulated-time behaviour is test-verified.

#![forbid(unsafe_code)]

mod codec;
pub mod prediction;
mod reliable;
mod sim;
pub mod snapshot;
/// In-memory [`FakeTransport`] for tests/simulations: a labelled test
/// double (point-to-point paired queues, virtual-time friendly), never
/// shipped network behaviour. Public so deterministic samples such as
/// `arena_mp` can run the full `Transport` seam without real sockets.
pub mod test_support;
mod transport;

pub use codec::{
    AckTracker, HEADER_LEN, MAX_PACKET_LEN, MAX_PAYLOAD, NO_ACK_SENTINEL, NetError, PROTOCOL_MAGIC,
    PROTOCOL_VERSION, PacketHeader, PacketKind, decode_packet, encode_packet, seq_diff, seq_newer,
};
pub use prediction::{
    DEFAULT_MAX_PENDING, PendingCommand, PredictionBuffer, PredictionError, ReconcileOutcome,
};
pub use reliable::{RTO_MS, ReliableChannel, ReliableStats};
pub use sim::{PacketSim, SimConfig, SimStats, XorShift32};
pub use snapshot::{
    DeltaEncoded, EntitySnapshot, FULL_RESYNC_INTERVAL, MAX_SNAPSHOT_ENTITIES,
    SNAPSHOT_DELTA_HEADER_LEN, SNAPSHOT_ENTITY_LEN, SNAPSHOT_HEADER_LEN, SNAPSHOT_KIND_DELTA,
    SNAPSHOT_KIND_FULL, SNAPSHOT_REMOVED_ID_LEN, Snapshot, SnapshotDeltas, decode_delta,
    decode_snapshot, decode_snapshot_any, encode_delta, encode_snapshot, encode_snapshot_any,
    is_delta, snapshot_kind_of,
};
pub use test_support::FakeTransport;
pub use transport::{DEFAULT_SESSION, SessionToken, Transport, TransportStats, UdpTransport};

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::SocketAddr;

    /// End-to-end: reliable delivery of 50 messages over a
    /// `ReliableChannel<PacketSim<UdpTransport>>` pair on loopback sockets,
    /// driven entirely by virtual time (10 ms steps, no real sleeps).
    /// Loss+jitter are injected by both sims; assert in-order, exactly-once
    /// delivery, retransmits happened, and acks eventually clear the sender.
    #[test]
    fn reliable_over_packet_sim_loopback_pair_virtual_time() {
        const SESSION: u32 = 7;
        const MSGS: usize = 50;

        let udp_a = UdpTransport::with_session("127.0.0.1:0", SESSION).expect("bind a");
        let udp_b = UdpTransport::with_session("127.0.0.1:0", SESSION).expect("bind b");
        let mut a = ReliableChannel::new(PacketSim::new(udp_a, SimConfig::default(), 42));
        let mut b = ReliableChannel::new(PacketSim::new(udp_b, SimConfig::default(), 1337));
        let a_addr: SocketAddr = a.local_addr().expect("a addr");
        let b_addr: SocketAddr = b.local_addr().expect("b addr");

        // Send all 50 reliable messages at virtual t=0 (payload = index LE).
        for i in 0..u32::try_from(MSGS).expect("MSGS fits u32") {
            a.send_reliable(b_addr, &i.to_le_bytes(), 0)
                .expect("send reliable");
        }
        assert_eq!(a.pending_unacked(), MSGS);

        let mut delivered: Vec<Vec<u8>> = Vec::new();
        let mut now_ms: u64 = 0;
        let mut converged = false;
        for _ in 0..5000 {
            a.tick(now_ms).expect("a tick");
            b.tick(now_ms).expect("b tick");
            // B sends only ack-only packets back, never reliable data.
            assert!(
                a.poll_deliver(now_ms).is_none(),
                "B should never send reliable data in this test"
            );
            while let Some((from, kind, payload)) = b.poll_deliver(now_ms) {
                assert_eq!(from, a_addr);
                assert_eq!(kind, PacketKind::Reliable);
                delivered.push(payload);
            }
            if delivered.len() == MSGS && a.pending_unacked() == 0 {
                converged = true;
                break;
            }
            now_ms += 10;
        }
        assert!(
            converged,
            "did not converge: delivered={} pending={} stats_a={:?} stats_b={:?}",
            delivered.len(),
            a.pending_unacked(),
            a.stats(),
            b.stats()
        );

        // Exactly-once, in order: payloads are indices 0..50 in sequence.
        assert_eq!(delivered.len(), MSGS);
        for (expect_idx, payload) in delivered.iter().enumerate() {
            let expect = u32::try_from(expect_idx).expect("index fits u32");
            assert_eq!(payload.as_slice(), &expect.to_le_bytes());
        }
        assert_eq!(b.stats().reliable_delivered, MSGS as u64);
        // Loss was injected (2% both sims) and RTO (100ms) < sim RTT
        // (~150ms) also forces spurious resends; retransmits must be > 0,
        // duplicates were deduped rather than re-delivered.
        assert!(
            a.stats().retransmits > 0,
            "expected retransmits: {:?}",
            a.stats()
        );
        assert!(b.stats().duplicates_dropped > 0 || a.stats().retransmits > 0);
        assert!(b.stats().ack_only_sent > 0, "B must ack A: {:?}", b.stats());
        assert_eq!(a.pending_unacked_for(b_addr), 0);
        // Sim accounting: every sent packet is flushed, lost, or still in
        // flight in the queue (convergence can break with future-dated
        // retransmits/acks still queued — no silent paths).
        for (name, sim) in [("a", a.inner()), ("b", b.inner())] {
            let stats = sim.stats();
            assert_eq!(
                stats.flushed_to_inner + stats.dropped_loss + sim.in_flight() as u64,
                stats.sent_into_sim,
                "sim {name} accounting"
            );
            assert!(stats.sent_into_sim >= MSGS as u64);
        }
    }
}
