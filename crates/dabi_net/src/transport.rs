//! Transport seam (ADR-0014 Decision 2) and the std-UDP implementation.
//!
//! Drain rule (Probe A evidence): [`Transport::poll_recv`] returns **one**
//! packet per call. Callers must loop until `None` every tick ("drain to
//! `WouldBlock`") before consuming packets; burst-send-then-read loses
//! datagrams to the default socket receive buffer even on loopback.

use std::net::{SocketAddr, UdpSocket};

use crate::codec::{AckTracker, MAX_PACKET_LEN, NetError, PacketHeader, PacketKind, encode_packet};

/// Session token used by [`UdpTransport::bind`]. Prefer
/// [`UdpTransport::with_session`] so cross-talk between unrelated endpoints
/// sharing a socket pair is rejected.
pub const DEFAULT_SESSION: u32 = 0;

/// Datagram transport endpoint. All replication/gameplay code talks to this
/// seam, never to `UdpSocket` directly (ADR-0014 Decision 2); QUIC via quinn
/// is a recorded future implementation behind the same trait.
pub trait Transport {
    /// Send one packet with a transport-assigned sequence number.
    fn send(&mut self, dest: SocketAddr, kind: PacketKind, payload: &[u8]) -> Result<(), NetError>;

    /// Send one packet with an explicitly supplied sequence/ack fields.
    ///
    /// The reliable layer needs this to retransmit under the *same* reliable
    /// seq and to piggyback per-peer ack state. The default implementation
    /// ignores the explicit fields and delegates to [`Transport::send`];
    /// transports used under `ReliableChannel` must override it
    /// (`UdpTransport`, `PacketSim`, and the labelled test double do).
    fn send_with_seq(
        &mut self,
        dest: SocketAddr,
        kind: PacketKind,
        seq: u32,
        ack: u32,
        ack_bits: u32,
        payload: &[u8],
    ) -> Result<(), NetError> {
        let _ = (seq, ack, ack_bits);
        self.send(dest, kind, payload)
    }

    /// Return the next available received packet, or `None` if none is
    /// available right now. One packet per call — loop until `None` to drain.
    /// `now_ms` is simulated time for decorators (`PacketSim`); real-socket
    /// transports ignore it.
    fn poll_recv(&mut self, now_ms: u64)
    -> Option<(SocketAddr, PacketKind, PacketHeader, Vec<u8>)>;

    /// Local address this endpoint is bound to, if known.
    fn local_addr(&self) -> Option<SocketAddr>;
}

/// Counters for a [`UdpTransport`]. Malformed/wrong-session datagrams are
/// dropped and counted, never panicked on (ADR-0014 Decision 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TransportStats {
    /// Datagrams successfully handed to the socket.
    pub sent: u64,
    /// Valid, correctly-sessioned datagrams delivered to the caller.
    pub received: u64,
    /// Datagrams dropped by the bounded decoder (truncated/bad magic/
    /// bad version/bad kind).
    pub dropped_malformed: u64,
    /// Well-formed datagrams dropped for a session-token mismatch.
    pub dropped_wrong_session: u64,
}

/// Non-blocking `std` UDP transport behind the [`Transport`] seam.
///
/// Plain [`Transport::send`] uses per-kind internal sequence counters (one
/// seq space per kind) and piggybacks ack fields from an internal tracker of
/// received *reliable* seqs (the header ack always refers to the reliable
/// seq space). [`Transport::send_with_seq`] encodes exactly the supplied
/// fields — the path `ReliableChannel` and `PacketSim` use, with their own
/// counters; do not mix plain sends and channel sends to the same peer in
/// one seq space. Plaintext UDP only: the session token rejects accidental
/// cross-talk, it is not authentication or encryption (ADR-0014).
pub struct UdpTransport {
    socket: UdpSocket,
    session: u32,
    tx_unreliable_seq: u32,
    tx_reliable_seq: u32,
    /// Reliable seqs received (payload non-empty) — drives plain-send acks.
    tracker: AckTracker,
    stats: TransportStats,
}

impl UdpTransport {
    /// Bind a non-blocking UDP socket on `addr` (e.g. `"127.0.0.1:0"`) with
    /// [`DEFAULT_SESSION`].
    pub fn bind(addr: &str) -> Result<Self, NetError> {
        Self::with_session(addr, DEFAULT_SESSION)
    }

    /// Bind with an explicit session token. Both endpoints of a link must
    /// use the same token or every packet is dropped as wrong-session.
    pub fn with_session(addr: &str, session: u32) -> Result<Self, NetError> {
        let socket = UdpSocket::bind(addr)?;
        socket.set_nonblocking(true)?;
        Ok(Self {
            socket,
            session,
            tx_unreliable_seq: 0,
            tx_reliable_seq: 0,
            tracker: AckTracker::new(),
            stats: TransportStats::default(),
        })
    }

    /// Session token stamped on every sent packet and required on received.
    pub fn session(&self) -> u32 {
        self.session
    }

    /// Snapshot of this transport's counters.
    pub fn stats(&self) -> TransportStats {
        self.stats
    }

    fn send_encoded(
        &mut self,
        dest: SocketAddr,
        kind: PacketKind,
        header: PacketHeader,
        payload: &[u8],
    ) -> Result<(), NetError> {
        let encoded = encode_packet(kind, header, payload)?;
        let n = self.socket.send_to(&encoded, dest)?;
        if n != encoded.len() {
            return Err(NetError::Io(std::io::Error::new(
                std::io::ErrorKind::WriteZero,
                "short UDP send",
            )));
        }
        self.stats.sent += 1;
        Ok(())
    }
}

impl Transport for UdpTransport {
    fn send(&mut self, dest: SocketAddr, kind: PacketKind, payload: &[u8]) -> Result<(), NetError> {
        let seq = match kind {
            PacketKind::Unreliable => self.tx_unreliable_seq,
            PacketKind::Reliable => self.tx_reliable_seq,
        };
        let header = PacketHeader {
            session: self.session,
            seq,
            ack: self.tracker.ack_field(),
            ack_bits: self.tracker.ack_bits(),
        };
        self.send_encoded(dest, kind, header, payload)?;
        match kind {
            PacketKind::Unreliable => {
                self.tx_unreliable_seq = self.tx_unreliable_seq.wrapping_add(1);
            }
            PacketKind::Reliable => {
                self.tx_reliable_seq = self.tx_reliable_seq.wrapping_add(1);
            }
        }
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
        let header = PacketHeader {
            session: self.session,
            seq,
            ack,
            ack_bits,
        };
        self.send_encoded(dest, kind, header, payload)
    }

    fn poll_recv(
        &mut self,
        _now_ms: u64,
    ) -> Option<(SocketAddr, PacketKind, PacketHeader, Vec<u8>)> {
        let mut buf = [0u8; MAX_PACKET_LEN];
        loop {
            match self.socket.recv_from(&mut buf) {
                Ok((n, src)) => {
                    // Malformed/wrong-session datagrams are counted and
                    // skipped within this call (loop retries recv), as
                    // documented on the trait.
                    if let Ok((kind, header, payload)) = crate::codec::decode_packet(&buf[..n]) {
                        if header.session == self.session {
                            self.stats.received += 1;
                            // Track reliable seqs for plain-send piggybacks.
                            // Ack-only packets (empty reliable payload) carry
                            // an ignored seq and must not enter the tracker.
                            if kind == PacketKind::Reliable && !payload.is_empty() {
                                self.tracker.record(header.seq);
                            }
                            return Some((src, kind, header, payload.to_vec()));
                        }
                        self.stats.dropped_wrong_session += 1;
                    } else {
                        self.stats.dropped_malformed += 1;
                    }
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => return None,
                Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(_) => return None,
            }
        }
    }

    fn local_addr(&self) -> Option<SocketAddr> {
        self.socket.local_addr().ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::{NetError, PROTOCOL_MAGIC};
    use std::collections::HashSet;
    use std::time::{Duration, Instant};

    const SESSION: u32 = 42;

    fn pair() -> (UdpTransport, UdpTransport) {
        let a = UdpTransport::with_session("127.0.0.1:0", SESSION).expect("bind a");
        let b = UdpTransport::with_session("127.0.0.1:0", SESSION).expect("bind b");
        (a, b)
    }

    /// Concurrent-drain loopback (Probe A property): interleave sends of 10
    /// with full drains so socket buffers never overflow. 200 unreliable
    /// packets, unique seqs 0..200, no payload errors.
    #[test]
    fn udp_loopback_concurrent_drain_200_unreliable() {
        let (mut a, mut b) = pair();
        let b_addr = b.local_addr().expect("b addr");
        let mut seen: HashSet<u32> = HashSet::new();
        let deadline = Instant::now() + Duration::from_secs(2);

        let mut next: u32 = 0;
        while seen.len() < 200 {
            // Batch of 10 sends, then drain to WouldBlock (the tick rule).
            for _ in 0..10 {
                if next >= 200 {
                    break;
                }
                let payload = next.to_le_bytes();
                a.send(b_addr, PacketKind::Unreliable, &payload)
                    .expect("send");
                next += 1;
            }
            while let Some((_src, kind, header, payload)) = b.poll_recv(0) {
                assert_eq!(kind, PacketKind::Unreliable);
                assert_eq!(&payload, &header.seq.to_le_bytes());
                assert_eq!(header.session, SESSION);
                seen.insert(header.seq);
            }
            if seen.len() < 200 {
                assert!(
                    Instant::now() < deadline,
                    "deadline: received {} of 200",
                    seen.len()
                );
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        assert_eq!(seen.len(), 200);
        for seq in 0..200 {
            assert!(seen.contains(&seq), "missing seq {seq}");
        }
        assert_eq!(b.stats().received, 200);
        assert_eq!(b.stats().dropped_malformed, 0);
        assert_eq!(a.stats().sent, 200);
    }

    #[test]
    fn udp_loopback_reliable_kind_plain_send_seq_advances() {
        let (mut a, mut b) = pair();
        let b_addr = b.local_addr().expect("b addr");
        for i in 0..5u32 {
            a.send(b_addr, PacketKind::Reliable, &i.to_le_bytes())
                .expect("send reliable");
        }
        std::thread::sleep(Duration::from_millis(5));
        let mut seqs = Vec::new();
        while let Some((_, PacketKind::Reliable, header, _)) = b.poll_recv(0) {
            seqs.push(header.seq);
        }
        assert_eq!(seqs, vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn udp_poll_drops_malformed_and_wrong_session_counted() {
        let (mut _a, mut b) = pair();
        let b_addr = b.local_addr().expect("b addr");
        let raw = std::net::UdpSocket::bind("127.0.0.1:0").expect("raw bind");

        // Garbage: bad magic.
        raw.send_to(&[0xFFu8; 32], b_addr).expect("raw send");
        // Well-formed but wrong session.
        let wrong = crate::codec::encode_packet(
            PacketKind::Unreliable,
            PacketHeader {
                session: 999,
                ..Default::default()
            },
            b"hi",
        )
        .expect("encode wrong-session");
        raw.send_to(&wrong, b_addr).expect("raw send wrong");

        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            let _ = b.poll_recv(0);
            let s = b.stats();
            if s.dropped_malformed >= 1 && s.dropped_wrong_session >= 1 {
                break;
            }
            assert!(Instant::now() < deadline, "drops not observed: {s:?}");
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(b.stats().received, 0);
    }

    #[test]
    fn udp_bind_rejects_bad_addr_and_oversize_send() {
        assert!(UdpTransport::bind("999.999.999.999:0").is_err());
        let (mut a, _b) = pair();
        let dest = a.local_addr().expect("addr");
        let big = vec![0u8; crate::codec::MAX_PAYLOAD + 1];
        let err = a
            .send(dest, PacketKind::Unreliable, &big)
            .expect_err("oversize must fail");
        assert!(matches!(err, NetError::PayloadTooLarge { .. }));
        // Magic constant sanity (guards the layout table).
        assert_eq!(PROTOCOL_MAGIC, 0x4442);
    }
}
