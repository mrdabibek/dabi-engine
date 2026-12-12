//! Reliable-ordered lane over any [`Transport`] (ADR-0014 Decision 1).
//!
//! `ReliableChannel<T>` is a decorator: `ReliableChannel<PacketSim<UdpTransport>>`
//! is the intended stack. It owns the reliable/unreliable send sequence
//! spaces and talks to the inner transport via `send_with_seq`, so inner
//! transports used here must honour explicit seq/ack fields (the default
//! trait impl silently ignores them — see [`Transport::send_with_seq`]).
//!
//! Semantics (v1, documented limitations included):
//! * Header `seq` meaning depends on kind: reliable seq space when
//!   `PacketKind::Reliable`, unreliable seq space otherwise. Both start at
//!   0 per sender; the receiver's reliable `expected` starts at 0.
//! * Header `ack`/`ack_bits` always refer to the **reliable** seq space of
//!   the packet's sender, with contiguous semantics: `ack` is the highest
//!   reliable seq *delivered in order* to the application (`expected - 1`;
//!   the `u32::MAX` sentinel before seq 0 is delivered), and bit `i` of
//!   `ack_bits` covers buffered seq `ack + 2 + i` for `i` in `0..=30`.
//!   Contiguous ack is what makes clearing window-slide-proof: a plain
//!   "latest + 31 behind" bitfield can never ack a seq once the receiver's
//!   window has slid 32 past it, stranding it unacked forever (observed in
//!   the E2E test during development). Ack fields are piggybacked on every
//!   outgoing
//!   packet, plus pure ack-only packets (kind Reliable, empty payload,
//!   seq ignored by the receiver) are sent immediately on receipt of any
//!   reliable data — including duplicates — so a one-way reliable flow
//!   still clears the sender's unacked set when acks are lost and data is
//!   retransmitted. Empty reliable payloads are reserved for this marker:
//!   `send_reliable(dest, &[], _)` sends an ack-only packet and delivers
//!   nothing.
//! * Receiver per peer: reliable seqs arriving ahead of `expected` are
//!   buffered and delivered strictly in order; duplicates (already
//!   delivered or already buffered) are dropped and counted. Unreliable
//!   packets are newest-wins: a seq not newer than the last delivered
//!   unreliable seq from that peer is dropped as stale.
//! * Sender: `tick(now)` retransmits unacked reliable payloads whose last
//!   send is at least [`RTO_MS`] old, under the same seq. There is no
//!   congestion control, no fragmentation (payload bound enforced), and no
//!   bound on the unacked/buffer maps beyond packet counts the caller
//!   drives — v1 limits, recorded honestly.
//! * Callers drive the loop: `tick(now)` + `poll_deliver(now)` each tick,
//!   draining the inner socket every tick (Probe A drain rule).
//! * `PacketKind::Hello` admission packets (see `SessionToken`) are owned
//!   by the transport layer's gate; this channel ignores them if an inner
//!   transport surfaces one.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::net::SocketAddr;

use crate::codec::{MAX_PAYLOAD, NO_ACK_SENTINEL, NetError, PacketHeader, PacketKind, seq_newer};
use crate::transport::Transport;

/// Retransmission timeout: unacked reliable packets older than this (by
/// caller-supplied simulated/wall tick time) are resent by
/// [`ReliableChannel::tick`]. Fixed 100 ms in v1 — note this is below the
/// 150 ms RTT of the Phase-8 sim preset, so spurious retransmits (harmless:
/// receiver dedups and re-acks) are expected there.
pub const RTO_MS: u64 = 100;

/// Counters for a [`ReliableChannel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ReliableStats {
    /// Reliable payloads retransmitted by `tick`.
    pub retransmits: u64,
    /// Reliable arrivals dropped as duplicates (already delivered/buffered).
    pub duplicates_dropped: u64,
    /// Unreliable arrivals dropped as stale (not newer than last delivered).
    pub stale_unreliable_dropped: u64,
    /// Ack-only packets successfully sent.
    pub ack_only_sent: u64,
    /// Ack-only packets received (payload empty, kind Reliable).
    pub ack_only_received: u64,
    /// Reliable payloads handed to the caller via `poll_deliver`.
    pub reliable_delivered: u64,
    /// Unreliable payloads handed to the caller via `poll_deliver`.
    pub unreliable_delivered: u64,
    /// Out-of-order reliable arrivals inserted into a reorder buffer.
    pub buffered_events: u64,
}

struct Unacked {
    dest: SocketAddr,
    payload: Vec<u8>,
    last_sent_ms: u64,
}

#[derive(Default)]
struct PeerState {
    /// Next reliable seq to deliver in order. Protocol seqs start at 0, so
    /// `expected - 1` is the contiguous ack (`u32::MAX` sentinel initially).
    expected: u32,
    /// Out-of-order reliable payloads waiting for `expected`.
    buffered: BTreeMap<u32, Vec<u8>>,
    /// Last unreliable seq delivered from this peer (newest-wins gate).
    last_unreliable_seq: Option<u32>,
}

/// Reliable-ordered + unreliable-sequenced channel over a [`Transport`].
pub struct ReliableChannel<T: Transport> {
    inner: T,
    tx_reliable_seq: u32,
    tx_unreliable_seq: u32,
    unacked: BTreeMap<u32, Unacked>,
    /// Secondary due index mirroring `unacked`: exactly one
    /// `(last_sent_ms, seq)` key per `unacked` entry. `tick` visits only
    /// the due prefix of this ordered set instead of scanning the whole
    /// backlog. Every `unacked` mutation keeps it in sync: insert on
    /// send, re-key on successful retransmit, remove on ack-removal.
    due_index: BTreeSet<(u64, u32)>,
    peers: HashMap<SocketAddr, PeerState>,
    delivered: VecDeque<(SocketAddr, PacketKind, Vec<u8>)>,
    stats: ReliableStats,
}

impl<T: Transport> ReliableChannel<T> {
    /// Wrap `inner` (fresh seq spaces starting at 0, no peers yet).
    pub fn new(inner: T) -> Self {
        Self {
            inner,
            tx_reliable_seq: 0,
            tx_unreliable_seq: 0,
            unacked: BTreeMap::new(),
            due_index: BTreeSet::new(),
            peers: HashMap::new(),
            delivered: VecDeque::new(),
            stats: ReliableStats::default(),
        }
    }

    /// The wrapped transport.
    pub fn inner(&self) -> &T {
        &self.inner
    }

    /// Mutable access to the wrapped transport.
    pub fn inner_mut(&mut self) -> &mut T {
        &mut self.inner
    }

    /// Local address of the wrapped transport, if known.
    pub fn local_addr(&self) -> Option<SocketAddr> {
        self.inner.local_addr()
    }

    /// Snapshot of counters.
    pub fn stats(&self) -> ReliableStats {
        self.stats
    }

    /// Reliable payloads sent but not yet acked by their destination.
    pub fn pending_unacked(&self) -> usize {
        self.unacked.len()
    }

    /// Reliable payloads sent but not yet acked to one destination.
    pub fn pending_unacked_for(&self, dest: SocketAddr) -> usize {
        self.unacked.values().filter(|u| u.dest == dest).count()
    }

    fn ack_fields_for(&self, dest: SocketAddr) -> (u32, u32) {
        match self.peers.get(&dest) {
            Some(peer) => {
                // Contiguous ack + bits for buffered seqs ahead of it:
                // bit i covers seq ack+2+i (buffered seqs are > expected
                // = ack+1, so ack+1 itself is never buffered).
                let ack = peer.expected.wrapping_sub(1);
                let mut bits: u32 = 0;
                // Only buffered seqs inside the wrapping window
                // [ack+2, ack+32] can set a bit, so visit exactly the
                // present entries in that window (at most 31) instead of
                // scanning the whole reorder buffer per outgoing packet.
                // The window is a wrapping interval: in plain `u32`
                // order it is one range, or two when it crosses the
                // wrap. Emitted bits are identical either way: a seq
                // sets bit `ahead - 2` iff it equals `ack + ahead`.
                let lo = ack.wrapping_add(2);
                let hi = ack.wrapping_add(32);
                let mut visit = |seq: &u32| {
                    let ahead = seq.wrapping_sub(ack);
                    if (2..=32).contains(&ahead) {
                        bits |= 1u32 << (ahead - 2);
                    }
                };
                if lo <= hi {
                    for (seq, _) in peer.buffered.range(lo..=hi) {
                        visit(seq);
                    }
                } else {
                    for (seq, _) in peer.buffered.range(lo..) {
                        visit(seq);
                    }
                    for (seq, _) in peer.buffered.range(..=hi) {
                        visit(seq);
                    }
                }
                (ack, bits)
            }
            None => (NO_ACK_SENTINEL, 0),
        }
    }

    /// Send an unreliable (newest-wins) payload. Oversize payloads fail with
    /// [`NetError::PayloadTooLarge`] before consuming a seq.
    pub fn send_unreliable(&mut self, dest: SocketAddr, payload: &[u8]) -> Result<(), NetError> {
        if payload.len() > MAX_PAYLOAD {
            return Err(NetError::PayloadTooLarge { len: payload.len() });
        }
        let (ack, ack_bits) = self.ack_fields_for(dest);
        let seq = self.tx_unreliable_seq;
        self.inner
            .send_with_seq(dest, PacketKind::Unreliable, seq, ack, ack_bits, payload)?;
        self.tx_unreliable_seq = self.tx_unreliable_seq.wrapping_add(1);
        Ok(())
    }

    /// Send a reliable-ordered payload; retransmitted by [`Self::tick`]
    /// until acked. Empty payloads are reserved as ack-only markers (see
    /// module docs) and send no data. Oversize fails before consuming a seq.
    pub fn send_reliable(
        &mut self,
        dest: SocketAddr,
        payload: &[u8],
        now_ms: u64,
    ) -> Result<(), NetError> {
        if payload.len() > MAX_PAYLOAD {
            return Err(NetError::PayloadTooLarge { len: payload.len() });
        }
        if payload.is_empty() {
            self.send_ack_only(dest);
            return Ok(());
        }
        let (ack, ack_bits) = self.ack_fields_for(dest);
        let seq = self.tx_reliable_seq;
        self.inner
            .send_with_seq(dest, PacketKind::Reliable, seq, ack, ack_bits, payload)?;
        self.tx_reliable_seq = self.tx_reliable_seq.wrapping_add(1);
        if let Some(old) = self.unacked.insert(
            seq,
            Unacked {
                dest,
                payload: payload.to_vec(),
                last_sent_ms: now_ms,
            },
        ) {
            // Seq reuse (full `u32` wrap with the old entry still
            // unacked) overwrote the entry: drop its stale due key.
            self.due_index.remove(&(old.last_sent_ms, seq));
        }
        self.due_index.insert((now_ms, seq));
        Ok(())
    }

    /// Retransmit every unacked reliable payload last sent at least
    /// [`RTO_MS`] ago (same seq). Attempts all due payloads; returns the
    /// first error encountered, if any.
    pub fn tick(&mut self, now_ms: u64) -> Result<(), NetError> {
        // Due iff `now_ms.saturating_sub(last_sent_ms) >= RTO_MS`. For
        // `now_ms < RTO_MS` that can never hold (the largest possible
        // difference is `now_ms`, at `last_sent_ms == 0`, and the
        // saturating difference is 0 when `last_sent_ms > now_ms`), so
        // nothing is due. Otherwise it is exactly
        // `last_sent_ms <= now_ms - RTO_MS`: the due prefix of the
        // time-keyed index, at most the due entries plus one seek,
        // instead of a scan of the whole unacked backlog.
        let mut due: Vec<u32> = Vec::new();
        if now_ms >= RTO_MS {
            let cutoff = now_ms - RTO_MS;
            due = self
                .due_index
                .range(..=(cutoff, u32::MAX))
                .map(|&(_, seq)| seq)
                .collect();
            // The index walks in `(last_sent_ms, seq)` order, but the
            // serial scan this replaces emitted retransmits in plain
            // seq order (the `BTreeMap` order of `unacked`). Sorting the
            // due set by seq preserves that wire order exactly; the due
            // set is typically far smaller than the backlog.
            due.sort_unstable();
        }
        let mut first_err: Option<NetError> = None;
        for seq in due {
            let Some(entry) = self.unacked.get(&seq) else {
                continue;
            };
            let dest = entry.dest;
            let payload = entry.payload.clone();
            let prev_last_sent_ms = entry.last_sent_ms;
            let (ack, ack_bits) = self.ack_fields_for(dest);
            match self
                .inner
                .send_with_seq(dest, PacketKind::Reliable, seq, ack, ack_bits, &payload)
            {
                Ok(()) => {
                    self.stats.retransmits += 1;
                    // Re-arm the timer and re-key the due index from the
                    // send time captured above to `now_ms`. On the error
                    // path neither changes, so the entry stays due.
                    self.due_index.remove(&(prev_last_sent_ms, seq));
                    self.due_index.insert((now_ms, seq));
                    if let Some(e) = self.unacked.get_mut(&seq) {
                        e.last_sent_ms = now_ms;
                    }
                }
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// Drain every raw packet the inner transport currently offers into
    /// receiver state (deliverable payloads queue for [`Self::poll_deliver`]).
    /// Returns how many raw packets were processed. Drive this (directly or
    /// via `poll_deliver`) until it reports no progress each tick — the
    /// Probe A drain rule.
    pub fn pump(&mut self, now_ms: u64) -> usize {
        let mut processed = 0usize;
        while let Some((src, kind, header, payload)) = self.inner.poll_recv(now_ms) {
            self.process_packet(src, kind, header, &payload);
            processed += 1;
        }
        processed
    }

    /// Pump the inner transport, then pop the next deliverable payload
    /// (reliable payloads surface strictly in per-peer seq order).
    pub fn poll_deliver(&mut self, now_ms: u64) -> Option<(SocketAddr, PacketKind, Vec<u8>)> {
        let _ = self.pump(now_ms);
        self.delivered.pop_front()
    }

    fn send_ack_only(&mut self, dest: SocketAddr) {
        let (ack, ack_bits) = self.ack_fields_for(dest);
        // Seq is ignored by receivers of empty-payload reliable packets;
        // use the last reliable seq we sent (documented protocol trick).
        let seq = self.tx_reliable_seq.wrapping_sub(1);
        if self
            .inner
            .send_with_seq(dest, PacketKind::Reliable, seq, ack, ack_bits, &[])
            .is_ok()
        {
            self.stats.ack_only_sent += 1;
        }
        // Send errors have no error channel in poll paths; the peer's
        // retransmit timer re-triggers an ack on the duplicate's arrival.
    }

    fn process_ack_from(&mut self, src: SocketAddr, header: &PacketHeader) {
        if header.ack == NO_ACK_SENTINEL && header.ack_bits == 0 {
            return; // "no ack yet" sentinel
        }
        let ack = header.ack;
        let ack_bits = header.ack_bits;
        // Acked set (contiguous semantics, identical to the former
        // per-entry `remote_acked` predicate):
        // * Cumulative: `seq_diff(seq, ack) <= 0`, i.e. the wrapping
        //   sub `seq - ack` lies in [2^31, 2^32) or is 0 — exactly the
        //   present unacked seqs in the wrapping interval
        //   [ack + 2^31, ack] for this dest. In plain `u32` order that
        //   interval is one BTree range, or two when it crosses the
        //   wrap; every visited entry for `src` is removed, so the
        //   scan costs O(entries removed) instead of O(backlog) per
        //   ack packet. (`ack + 2^31` itself has `seq_diff` ==
        //   `i32::MIN`, covered by the inclusive interval start.)
        // * Bitfield: seq `ack + 2 + i` for each set bit `i` in
        //   0..=30 (bit 31 covers nothing, as before) — direct seq
        //   lookups, present-and-dest-checked, so bits naming
        //   never-sent or other-dest seqs are inert, as before.
        // Duplicate, older, wrong-source, and beyond-sent acks keep
        // their exact previous effect: the ranges/candidates above
        // are the same predicate, just indexed by seq.
        let mut acked: Vec<u32> = Vec::new();
        let start = ack.wrapping_add(0x8000_0000);
        if start <= ack {
            acked.extend(
                self.unacked
                    .range(start..=ack)
                    .filter(|(_, u)| u.dest == src)
                    .map(|(seq, _)| *seq),
            );
        } else {
            acked.extend(
                self.unacked
                    .range(start..)
                    .filter(|(_, u)| u.dest == src)
                    .map(|(seq, _)| *seq),
            );
            acked.extend(
                self.unacked
                    .range(..=ack)
                    .filter(|(_, u)| u.dest == src)
                    .map(|(seq, _)| *seq),
            );
        }
        let mut remaining_bits = ack_bits & 0x7FFF_FFFF;
        while remaining_bits != 0 {
            let bit = remaining_bits.trailing_zeros();
            let candidate = ack.wrapping_add(2 + bit);
            if self.unacked.get(&candidate).is_some_and(|u| u.dest == src) {
                acked.push(candidate);
            }
            remaining_bits &= remaining_bits - 1;
        }
        for seq in acked {
            // Mirror every ack-removal (cumulative range and bitfield
            // candidates both funnel into `acked`) in the due index,
            // keyed by the removed entry's send time.
            if let Some(removed) = self.unacked.remove(&seq) {
                self.due_index.remove(&(removed.last_sent_ms, seq));
            }
        }
    }

    fn process_packet(
        &mut self,
        src: SocketAddr,
        kind: PacketKind,
        header: PacketHeader,
        payload: &[u8],
    ) {
        if kind == PacketKind::Hello {
            // Admission hellos are owned by the transport layer:
            // `UdpTransport` consumes them at its gate and never delivers
            // them here. If a non-gating inner transport (e.g. the fake
            // test double) surfaces one, ignore it entirely — it carries
            // no data and its piggybacked ack fields must not clear
            // unacked state.
            return;
        }
        self.process_ack_from(src, &header);
        match kind {
            PacketKind::Unreliable => {
                let peer = self.peers.entry(src).or_default();
                let accept = match peer.last_unreliable_seq {
                    None => true,
                    Some(last) => seq_newer(header.seq, last),
                };
                if accept {
                    peer.last_unreliable_seq = Some(header.seq);
                    self.stats.unreliable_delivered += 1;
                    self.delivered
                        .push_back((src, PacketKind::Unreliable, payload.to_vec()));
                } else {
                    self.stats.stale_unreliable_dropped += 1;
                }
            }
            PacketKind::Reliable => {
                if payload.is_empty() {
                    // Ack-only marker: ack fields already processed above.
                    self.stats.ack_only_received += 1;
                    return;
                }
                let mut to_deliver: Vec<Vec<u8>> = Vec::new();
                let peer = self.peers.entry(src).or_default();
                if header.seq == peer.expected {
                    to_deliver.push(payload.to_vec());
                    peer.expected = peer.expected.wrapping_add(1);
                    while let Some(buf) = peer.buffered.remove(&peer.expected) {
                        to_deliver.push(buf);
                        peer.expected = peer.expected.wrapping_add(1);
                    }
                } else if seq_newer(header.seq, peer.expected) {
                    match peer.buffered.entry(header.seq) {
                        std::collections::btree_map::Entry::Vacant(slot) => {
                            slot.insert(payload.to_vec());
                            self.stats.buffered_events += 1;
                        }
                        std::collections::btree_map::Entry::Occupied(_) => {
                            self.stats.duplicates_dropped += 1;
                        }
                    }
                } else {
                    self.stats.duplicates_dropped += 1;
                }
                for p in to_deliver {
                    self.stats.reliable_delivered += 1;
                    self.delivered.push_back((src, PacketKind::Reliable, p));
                }
                // Ack immediately (also on duplicates/buffered arrivals, so
                // a lost ack is repaired by the peer's retransmit).
                self.send_ack_only(src);
            }
            // Unreachable: hellos return early above. Kept explicit so a
            // future refactor cannot silently route hellos into data.
            PacketKind::Hello => {}
        }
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

    fn header(seq: u32) -> PacketHeader {
        PacketHeader {
            session: 0,
            seq,
            ack: NO_ACK_SENTINEL,
            ack_bits: 0,
        }
    }

    fn peer_src() -> SocketAddr {
        addr(8001)
    }

    #[test]
    fn unreliable_stale_seq_dropped_latest_wins() {
        let mut ch = ReliableChannel::new(FakeTransport::new(addr(8000)));
        let src = peer_src();
        ch.inner_mut()
            .push_inbound(src, PacketKind::Unreliable, header(5), b"five");
        ch.inner_mut()
            .push_inbound(src, PacketKind::Unreliable, header(3), b"three");
        ch.inner_mut()
            .push_inbound(src, PacketKind::Unreliable, header(6), b"six");
        // Duplicate of the latest delivered seq is also stale.
        ch.inner_mut()
            .push_inbound(src, PacketKind::Unreliable, header(6), b"six-again");

        let mut got = Vec::new();
        while let Some((from, kind, payload)) = ch.poll_deliver(0) {
            assert_eq!(from, src);
            assert_eq!(kind, PacketKind::Unreliable);
            got.push(payload);
        }
        assert_eq!(got, vec![b"five".to_vec(), b"six".to_vec()]);
        assert_eq!(ch.stats().stale_unreliable_dropped, 2);
        assert_eq!(ch.stats().unreliable_delivered, 2);
    }

    #[test]
    fn reliable_out_of_order_buffered_until_gap_filled() {
        let mut ch = ReliableChannel::new(FakeTransport::new(addr(8100)));
        let src = peer_src();
        // Reliable seqs start at 0: feed 2 then 1 — nothing deliverable.
        ch.inner_mut()
            .push_inbound(src, PacketKind::Reliable, header(2), b"two");
        ch.inner_mut()
            .push_inbound(src, PacketKind::Reliable, header(1), b"one");
        assert!(ch.poll_deliver(0).is_none());
        assert_eq!(ch.stats().buffered_events, 2);
        assert_eq!(ch.stats().reliable_delivered, 0);

        // Gap filler 0 releases 0,1,2 in order.
        ch.inner_mut()
            .push_inbound(src, PacketKind::Reliable, header(0), b"zero");
        let mut got = Vec::new();
        while let Some((_, kind, payload)) = ch.poll_deliver(0) {
            assert_eq!(kind, PacketKind::Reliable);
            got.push(payload);
        }
        assert_eq!(
            got,
            vec![b"zero".to_vec(), b"one".to_vec(), b"two".to_vec()]
        );

        // Re-delivery of an old seq is a counted duplicate, not re-delivered.
        ch.inner_mut()
            .push_inbound(src, PacketKind::Reliable, header(1), b"one");
        assert!(ch.poll_deliver(0).is_none());
        assert_eq!(ch.stats().duplicates_dropped, 1);
    }

    #[test]
    fn reliable_duplicate_while_buffered_dropped_and_reacked() {
        let mut ch = ReliableChannel::new(FakeTransport::new(addr(8200)));
        let src = peer_src();
        ch.inner_mut()
            .push_inbound(src, PacketKind::Reliable, header(1), b"one");
        ch.inner_mut()
            .push_inbound(src, PacketKind::Reliable, header(1), b"one");
        assert!(ch.poll_deliver(0).is_none());
        assert_eq!(ch.stats().duplicates_dropped, 1);
        // Each reliable arrival (incl. the duplicate) triggers an ack-only.
        assert_eq!(ch.stats().ack_only_sent, 2);
        assert_eq!(ch.inner().sent.len(), 2);
        for (dest, kind, hdr, payload) in &ch.inner().sent {
            assert_eq!(*dest, src);
            assert_eq!(*kind, PacketKind::Reliable);
            assert!(payload.is_empty(), "ack-only payload must be empty");
            // Nothing delivered contiguously yet (seq 0 missing): ack is the
            // sentinel, and buffered seq 1 is covered by ack_bits bit 0
            // (ack+2+0 wraps to 1 when ack == u32::MAX).
            assert_eq!(hdr.ack, NO_ACK_SENTINEL);
            assert_eq!(hdr.ack_bits, 0b01);
        }
    }

    #[test]
    fn send_reliable_acks_clear_unacked_via_piggyback_and_ack_only() {
        let mut ch = ReliableChannel::new(FakeTransport::new(addr(8300)));
        let peer = peer_src();
        ch.send_reliable(peer, b"m0", 0).expect("send m0");
        ch.send_reliable(peer, b"m1", 0).expect("send m1");
        assert_eq!(ch.pending_unacked(), 2);
        assert_eq!(ch.pending_unacked_for(peer), 2);

        // Peer acks seq 1 with bit for seq 0 (ack=1, bits=0b01) on an
        // unreliable packet piggyback.
        let mut ack_header = header(0);
        ack_header.ack = 1;
        ack_header.ack_bits = 0b01;
        ch.inner_mut()
            .push_inbound(peer, PacketKind::Unreliable, ack_header, b"u");
        let _ = ch.poll_deliver(0);
        assert_eq!(ch.pending_unacked(), 0);

        // Outgoing seq capture: reliable seqs 0 and 1 in order.
        let seqs: Vec<u32> = ch
            .inner()
            .sent
            .iter()
            .filter(|(_, k, _, _)| *k == PacketKind::Reliable)
            .map(|(_, _, h, _)| h.seq)
            .collect();
        assert_eq!(seqs, vec![0, 1]);
    }

    #[test]
    fn no_ack_sentinel_does_not_clear_seq_zero() {
        let mut ch = ReliableChannel::new(FakeTransport::new(addr(8400)));
        let peer = peer_src();
        ch.send_reliable(peer, b"m0", 0).expect("send");
        // An unreliable packet from the peer whose ack fields are the
        // sentinel (peer has received nothing reliable from us yet) must
        // NOT clear seq 0 even though ack()==0 would look like "seq 0".
        ch.inner_mut()
            .push_inbound(peer, PacketKind::Unreliable, header(0), b"u");
        let _ = ch.poll_deliver(0);
        assert_eq!(ch.pending_unacked(), 1);

        // But a genuine ack=0 (peer recorded our seq 0) clears it.
        let mut genuine = header(1);
        genuine.ack = 0;
        genuine.ack_bits = 0;
        ch.inner_mut()
            .push_inbound(peer, PacketKind::Unreliable, genuine, b"u2");
        let _ = ch.poll_deliver(0);
        assert_eq!(ch.pending_unacked(), 0);
    }

    #[test]
    fn tick_retransmits_only_after_rto_same_seq() {
        let mut ch = ReliableChannel::new(FakeTransport::new(addr(8500)));
        let peer = peer_src();
        ch.send_reliable(peer, b"m0", 1_000).expect("send");
        ch.tick(1_000 + RTO_MS - 1).expect("tick early");
        assert_eq!(ch.stats().retransmits, 0);
        ch.tick(1_000 + RTO_MS).expect("tick at rto");
        assert_eq!(ch.stats().retransmits, 1);
        // Timer reset: next retransmit is another RTO later.
        ch.tick(1_000 + 2 * RTO_MS - 1).expect("tick early2");
        assert_eq!(ch.stats().retransmits, 1);
        ch.tick(1_000 + 2 * RTO_MS).expect("tick rto2");
        assert_eq!(ch.stats().retransmits, 2);
        // All sends carried reliable seq 0.
        assert!(
            ch.inner()
                .sent
                .iter()
                .all(|(_, k, h, _)| *k == PacketKind::Reliable && h.seq == 0)
        );
        assert_eq!(ch.inner().sent.len(), 3);
        assert_eq!(ch.pending_unacked(), 1);
    }

    /// Behaviour-level equivalence pin for the time-keyed due index in
    /// `tick`: staggered `last_sent_ms` values, an acked subset (cumulative,
    /// bitfield, and other-dest) removed before any tick, then ticks at
    /// several `now` values. Hand-computed from the serial definition
    /// (`now - last_sent >= RTO_MS` due, emitted in plain seq order,
    /// `last_sent` re-armed only on a successful retransmit): the exact
    /// retransmitted `(seq, payload)` sequence and the cumulative
    /// retransmit count must match at every tick, and acked seqs must
    /// never retransmit. The `now = 280` tick is the order pin: its due
    /// set in `(last_sent_ms, seq)` order would be `[1, 8, 3, 2, 5]`, so
    /// seq-order emission `[1, 2, 3, 5, 8]` proves the index preserves
    /// the serial scan's wire order.
    #[test]
    fn staggered_ticks_retransmit_exact_due_sets_in_seq_order() {
        let mut ch = ReliableChannel::new(FakeTransport::new(addr(9000)));
        let peer = peer_src();
        let other = addr(9099);
        // seq: dest, last_sent_ms
        //   0: peer, 0    1: peer, 0    2: peer, 50   3: peer, 120
        //   4: peer, 0    5: peer, 180  6: other, 0  7: peer, 250
        //   8: peer, 0
        for (dest, payload, now_ms) in [
            (peer, b"m0".as_slice(), 0),
            (peer, b"m1", 0),
            (peer, b"m2", 50),
            (peer, b"m3", 120),
            (peer, b"m4", 0),
            (peer, b"m5", 180),
            (other, b"m6", 0),
            (peer, b"m7", 250),
            (peer, b"m8", 0),
        ] {
            ch.send_reliable(dest, payload, now_ms).expect("send");
        }
        assert_eq!(ch.pending_unacked(), 9);

        // Ack subset before any tick: peer ack=0 clears seq 0 cumulatively
        // and seq 4 via bit 2; bit 4 names seq 6 but it belongs to `other`,
        // so it stays. The `other` cumulative ack through 6 then clears
        // seq 6 only. Survivors: {1, 2, 3, 5, 7, 8}.
        push_ack(&mut ch, peer, 0, 0b10100);
        assert_eq!(ch.pending_unacked(), 7);
        push_ack(&mut ch, other, 6, 0);
        assert_eq!(ch.pending_unacked(), 6);
        assert_eq!(ch.pending_unacked_for(peer), 6);
        assert_eq!(ch.pending_unacked_for(other), 0);

        let tick_expect = |ch: &mut ReliableChannel<FakeTransport>,
                           now_ms: u64,
                           expected: &[(u32, &str)],
                           cum_retransmits: u64| {
            let before = ch.inner().sent.len();
            ch.tick(now_ms).expect("tick");
            let got: Vec<(u32, Vec<u8>)> = ch.inner().sent[before..]
                .iter()
                .map(|(_, _, h, p)| (h.seq, p.clone()))
                .collect();
            let want: Vec<(u32, Vec<u8>)> = expected
                .iter()
                .map(|(seq, payload)| (*seq, payload.as_bytes().to_vec()))
                .collect();
            assert_eq!(got, want, "retransmits at now={now_ms}");
            assert_eq!(ch.stats().retransmits, cum_retransmits, "now={now_ms}");
            assert_eq!(ch.pending_unacked(), 6, "now={now_ms}");
        };

        // now < RTO_MS: nothing can be due, even the t=0 entries.
        tick_expect(&mut ch, RTO_MS - 1, &[], 0);
        // t=0 survivors only (seqs 1, 8); both re-arm to 100.
        tick_expect(&mut ch, RTO_MS, &[(1, "m1"), (8, "m8")], 2);
        // 149: seq 2 (t=50) is 99 ms old — just short of the RTO.
        tick_expect(&mut ch, 149, &[], 2);
        // 150: seq 2 alone is due; re-arms to 150.
        tick_expect(&mut ch, 150, &[(2, "m2")], 3);
        // 280: due last_sents are 1:100, 8:100, 3:120, 2:150, 5:180.
        // Seq order (serial scan), not time order [1, 8, 3, 2, 5].
        tick_expect(
            &mut ch,
            280,
            &[(1, "m1"), (2, "m2"), (3, "m3"), (5, "m5"), (8, "m8")],
            8,
        );
        // 349: seq 7 (t=250) is 99 ms old; the rest re-armed to 280.
        tick_expect(&mut ch, 349, &[], 8);
        // 350: seq 7 alone; re-arms to 350.
        tick_expect(&mut ch, 350, &[(7, "m7")], 9);
        // 380: the t=280 group is due again; seq 7 (t=350) is not.
        tick_expect(
            &mut ch,
            380,
            &[(1, "m1"), (2, "m2"), (3, "m3"), (5, "m5"), (8, "m8")],
            14,
        );

        // Acked seqs 0, 4, 6 never retransmitted; 9 sends + 14 retries.
        let resent_seqs: Vec<u32> = ch
            .inner()
            .sent
            .iter()
            .skip(9)
            .map(|(_, _, h, _)| h.seq)
            .collect();
        assert!(resent_seqs.iter().all(|s| ![0, 4, 6].contains(s)));
        assert_eq!(ch.inner().sent.len(), 9 + 14);
    }

    #[test]
    fn send_reliable_empty_is_ack_only_and_oversize_rejected() {
        let mut ch = ReliableChannel::new(FakeTransport::new(addr(8600)));
        let peer = peer_src();
        ch.send_reliable(peer, b"", 0).expect("empty ack-only");
        assert_eq!(ch.pending_unacked(), 0);
        assert_eq!(ch.inner().sent.len(), 1);
        assert_eq!(ch.inner().sent[0].3, Vec::<u8>::new());

        let big = vec![0u8; MAX_PAYLOAD + 1];
        let err = ch
            .send_reliable(peer, &big, 0)
            .expect_err("oversize reliable");
        assert!(matches!(err, NetError::PayloadTooLarge { len } if len == MAX_PAYLOAD + 1));
        let err = ch
            .send_unreliable(peer, &big)
            .expect_err("oversize unreliable");
        assert!(matches!(err, NetError::PayloadTooLarge { .. }));
        // Failed sends consumed no seqs: next reliable is still seq 0.
        ch.send_reliable(peer, b"ok", 0).expect("send ok");
        let last = ch.inner().sent.last().expect("sent");
        assert_eq!(last.2.seq, 0);
    }

    /// Inject one ack-only packet (`ack`/`ack_bits` on a Reliable header,
    /// empty payload) from `src` and pump it through the channel. Ack-only
    /// arrivals are never delivered, so anything surfacing is a failure.
    fn push_ack(ch: &mut ReliableChannel<FakeTransport>, src: SocketAddr, ack: u32, bits: u32) {
        let mut ack_header = header(0);
        ack_header.ack = ack;
        ack_header.ack_bits = bits;
        ch.inner_mut()
            .push_inbound(src, PacketKind::Reliable, ack_header, &[]);
        assert!(
            ch.poll_deliver(0).is_none(),
            "ack-only must deliver nothing"
        );
    }

    /// Behaviour-level equivalence pin for ack processing: a scripted ack
    /// sequence (cumulative jump, bitfield acks, duplicate acks, an older
    /// ack, an ack from the wrong source, an ack beyond every sent seq,
    /// an ack bit naming a never-sent seq, and the no-ack sentinel) must
    /// clear exactly the acked seqs — observable only via pending counts,
    /// retransmit behaviour, and stats, never internals. Written before
    /// the seq-indexed ack optimization so identical expectations must
    /// hold on both implementations.
    #[test]
    fn scripted_ack_sequence_clears_exactly_the_acked_seqs() {
        let mut ch = ReliableChannel::new(FakeTransport::new(addr(8700)));
        let peer = peer_src();
        let other = addr(8799);
        for seq in 0..10u32 {
            ch.send_reliable(peer, format!("m{seq}").as_bytes(), 0)
                .expect("send");
        }
        assert_eq!(ch.pending_unacked(), 10);

        // Cumulative through 2, plus bits for seqs 4 (ack+2+0) and 6
        // (ack+2+2): clears {0,1,2,4,6}, leaves {3,5,7,8,9}.
        push_ack(&mut ch, peer, 2, 0b101);
        assert_eq!(ch.pending_unacked(), 5);
        assert_eq!(ch.pending_unacked_for(peer), 5);

        // Duplicate ack and an older ack clear nothing further.
        push_ack(&mut ch, peer, 2, 0b101);
        push_ack(&mut ch, peer, 0, 0);
        assert_eq!(ch.pending_unacked(), 5);

        // A covering ack from a different source clears nothing.
        push_ack(&mut ch, other, 9, 0x7FFF_FFFF);
        assert_eq!(ch.pending_unacked(), 5);
        assert_eq!(ch.pending_unacked_for(other), 0);

        // At the RTO exactly the surviving seqs retransmit, in seq order.
        ch.tick(RTO_MS).expect("tick at rto");
        assert_eq!(ch.stats().retransmits, 5);
        let resent: Vec<u32> = ch
            .inner()
            .sent
            .iter()
            .skip(10)
            .map(|(_, _, h, _)| h.seq)
            .collect();
        assert_eq!(resent, vec![3, 5, 7, 8, 9]);

        // Cumulative jump acking every survivor (and nothing beyond sent
        // exists yet) empties the backlog.
        push_ack(&mut ch, peer, 9, 0);
        assert_eq!(ch.pending_unacked(), 0);
        assert_eq!(ch.stats().retransmits, 5);

        // Fresh sends continue the same seq space (10, 11).
        ch.send_reliable(peer, b"m10", 0).expect("send m10");
        ch.send_reliable(peer, b"m11", 0).expect("send m11");
        assert_eq!(ch.pending_unacked(), 2);

        // The no-ack sentinel clears nothing (not even seq 10).
        push_ack(&mut ch, peer, NO_ACK_SENTINEL, 0);
        assert_eq!(ch.pending_unacked(), 2);

        // ack=10 with bit 0 (covers never-sent seq 12): clears seq 10
        // only; seq 11 is the ack+1 gap and is never bit/ack covered.
        push_ack(&mut ch, peer, 10, 0b01);
        assert_eq!(ch.pending_unacked(), 1);
        push_ack(&mut ch, peer, 10, 0);
        assert_eq!(ch.pending_unacked(), 1);

        // Cumulative ack through 11 finally clears the gap seq.
        push_ack(&mut ch, peer, 11, 0);
        assert_eq!(ch.pending_unacked(), 0);
        // Every injected ack-only packet was received and counted (9:
        // initial, duplicate, older, wrong-source, jump, sentinel,
        // bit-for-12, duplicate-10, final).
        assert_eq!(ch.stats().ack_only_received, 9);
        assert_eq!(ch.stats().reliable_delivered, 0);
    }

    /// Wraparound-adjacent sender acks: with the reliable seq counter
    /// placed just below the `u32` wrap (test-only field setup reaching
    /// the wrap without 2^32 sends; assertions are behavioural), a
    /// genuine `ack == u32::MAX` *with* bits set (distinguishable from
    /// the sentinel) must clear the pre-wrap seqs cumulatively and the
    /// post-wrap seq named by bit 0 (`ack + 2` wraps to 1), leaving the
    /// `ack + 1` gap seq (0) and the unbitten seq (2) to retransmit.
    #[test]
    fn wraparound_sender_ack_processing_matches_serial_semantics() {
        let mut ch = ReliableChannel::new(FakeTransport::new(addr(8800)));
        let peer = peer_src();
        ch.tx_reliable_seq = u32::MAX - 1;
        for payload in [b"w0".as_slice(), b"w1", b"w2", b"w3", b"w4"] {
            ch.send_reliable(peer, payload, 0).expect("send");
        }
        // Seqs in flight: MAX-1, MAX, 0, 1, 2.
        assert_eq!(ch.pending_unacked(), 5);

        push_ack(&mut ch, peer, u32::MAX, 0b01);
        assert_eq!(ch.pending_unacked(), 2);
        // Duplicate of the same wraparound ack is inert.
        push_ack(&mut ch, peer, u32::MAX, 0b01);
        assert_eq!(ch.pending_unacked(), 2);

        // The survivors (seqs 0 and 2) retransmit at the RTO, in order.
        ch.tick(RTO_MS).expect("tick at rto");
        assert_eq!(ch.stats().retransmits, 2);
        let resent: Vec<u32> = ch
            .inner()
            .sent
            .iter()
            .skip(5)
            .map(|(_, _, h, _)| h.seq)
            .collect();
        assert_eq!(resent, vec![0, 2]);

        // ack=0 with bit 0 covering seq 2 clears both survivors.
        push_ack(&mut ch, peer, 0, 0b01);
        assert_eq!(ch.pending_unacked(), 0);
        assert_eq!(ch.stats().ack_only_received, 3);
    }

    /// Wraparound-adjacent receiver ack fields: with `expected` placed
    /// just below the wrap (test-only setup; assertions are the delivered
    /// payloads and the exact ack header values emitted on the wire),
    /// buffered seqs straddling the wrap must set the same ack bits the
    /// contiguous-ack definition dictates, and delivery must proceed in
    /// wrapping seq order once the gap fills.
    #[test]
    fn wraparound_receiver_ack_fields_cover_buffered_window() {
        let mut ch = ReliableChannel::new(FakeTransport::new(addr(8900)));
        let src = peer_src();
        ch.peers.entry(src).or_default().expected = u32::MAX - 1;

        let push_and_drain_none =
            |ch: &mut ReliableChannel<FakeTransport>, seq: u32, payload: &[u8]| {
                ch.inner_mut()
                    .push_inbound(src, PacketKind::Reliable, header(seq), payload);
                assert!(
                    ch.poll_deliver(0).is_none(),
                    "buffered arrival delivers nothing"
                );
            };

        // expected = MAX-1, so ack = MAX-2 throughout the buffering phase.
        // seq 0 is ack+3 -> bit 1.
        push_and_drain_none(&mut ch, 0, b"zero");
        // seq MAX is ack+2 -> bit 0; seq 0 keeps bit 1.
        push_and_drain_none(&mut ch, u32::MAX, b"max");
        // seq 2 is ack+5 (wrapping past MAX) -> bit 3.
        push_and_drain_none(&mut ch, 2, b"two");
        assert_eq!(ch.stats().buffered_events, 3);
        assert_eq!(ch.stats().reliable_delivered, 0);

        // Gap filler releases MAX-1, MAX, 0 in wrapping order; seq 2
        // stays buffered (now ack+2 with ack=0 -> bit 0).
        ch.inner_mut()
            .push_inbound(src, PacketKind::Reliable, header(u32::MAX - 1), b"prev");
        let mut got = Vec::new();
        while let Some((_, kind, payload)) = ch.poll_deliver(0) {
            assert_eq!(kind, PacketKind::Reliable);
            got.push(payload);
        }
        assert_eq!(
            got,
            vec![b"prev".to_vec(), b"max".to_vec(), b"zero".to_vec()]
        );

        // seq 1 releases itself and the buffered seq 2.
        ch.inner_mut()
            .push_inbound(src, PacketKind::Reliable, header(1), b"one");
        let mut got = Vec::new();
        while let Some((_, kind, payload)) = ch.poll_deliver(0) {
            assert_eq!(kind, PacketKind::Reliable);
            got.push(payload);
        }
        assert_eq!(got, vec![b"one".to_vec(), b"two".to_vec()]);

        // Exact ack headers emitted, one ack-only packet per arrival.
        let emitted: Vec<(u32, u32)> = ch
            .inner()
            .sent
            .iter()
            .map(|(dest, kind, hdr, payload)| {
                assert_eq!(*dest, src);
                assert_eq!(*kind, PacketKind::Reliable);
                assert!(payload.is_empty(), "ack-only payload must be empty");
                (hdr.ack, hdr.ack_bits)
            })
            .collect();
        assert_eq!(
            emitted,
            vec![
                (u32::MAX - 2, 0b010),
                (u32::MAX - 2, 0b011),
                (u32::MAX - 2, 0b1011),
                (0, 0b01),
                (2, 0),
            ]
        );
        assert_eq!(ch.stats().reliable_delivered, 5);
        assert_eq!(ch.stats().ack_only_sent, 5);
        assert_eq!(ch.stats().duplicates_dropped, 0);
    }
}
