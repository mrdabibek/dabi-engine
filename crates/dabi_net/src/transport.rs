//! Transport seam (ADR-0014 Decision 2) and the std-UDP implementation.
//!
//! Drain rule (Probe A evidence): [`Transport::poll_recv`] returns **one**
//! packet per call. Callers must loop until `None` every tick ("drain to
//! `WouldBlock`") before consuming packets; burst-send-then-read loses
//! datagrams to the default socket receive buffer even on loopback.

use std::collections::HashSet;
use std::fmt;
use std::net::{SocketAddr, UdpSocket};
use std::str::FromStr;

use crate::codec::{AckTracker, MAX_PACKET_LEN, NetError, PacketHeader, PacketKind, encode_packet};

/// Shared-secret admission token (v1, opt-in) — **an admission gate only,
/// not authentication and not encryption**.
///
/// A [`SessionToken`] is a plaintext shared secret compared for equality:
/// a client presents it in the `Hello` packet payload and a gated server
/// admits the client's endpoint address only when it matches the expected
/// token. Honest v1 limits, by design:
///
/// * The token travels in **plaintext** inside the hello datagram. Anyone
///   who can observe the traffic learns the secret; anyone who learns it
///   can present it and be admitted. Treat it as a cross-talk filter (like
///   the u32 link session id, but opt-in and by endpoint), never as a
///   credential boundary. Real authentication needs a cryptographic
///   handshake (e.g. the recorded QUIC seam behind [`Transport`]).
/// * Comparison is a std-only, constant-time-*ish* XOR-accumulate with no
///   early exit on content mismatch (see [`SessionToken::matches`]). True
///   constant-time behaviour is not guaranteed: the loop bound depends on
///   the presented length, and the hello's length is visible on the wire
///   anyway because the payload is plaintext. Length secrecy would be
///   false advertising here.
/// * Admission is per endpoint address and checked once, at hello time.
///   The token is **not** re-checked per packet, and nothing binds the
///   resulting session to the secret afterwards — a third party who can
///   spoof/source-bind the admitted UDP address can hijack the flow at
///   this layer. That is the documented v1 limit of UDP admission.
/// * `Debug` never prints the secret (see the type impl), so tokens are
///   safe to include in logs/stats dumps.
#[derive(Clone)]
pub struct SessionToken {
    secret: Vec<u8>,
}

impl SessionToken {
    /// Wrap raw secret bytes. Empty secrets are constructible as a value
    /// but rejected at transport construction
    /// ([`NetError::EmptySessionToken`]) so a tokenless hello can never
    /// match a configured gate.
    pub fn new(secret: Vec<u8>) -> Self {
        Self { secret }
    }

    /// The secret bytes. Exposed because the client hello must carry them
    /// (in plaintext — see the type docs) and custom stacks may need to
    /// present/compare them; callers must not log the returned slice.
    pub fn as_bytes(&self) -> &[u8] {
        &self.secret
    }

    /// Whether this token carries no secret bytes. Such tokens cannot be
    /// configured on a transport (see [`Self::new`]).
    pub fn is_empty(&self) -> bool {
        self.secret.is_empty()
    }

    /// Constant-time-*ish* equality check against presented `presented`
    /// bytes (e.g. a hello payload). XOR-accumulates over the longer of
    /// the two inputs with the length difference folded in, and never
    /// exits early on a content mismatch. Deliberately **not** a claim of
    /// cryptographic constant-time behaviour: the iteration count depends
    /// on the presented length (visible on the wire regardless), the
    /// bounds checks branch on length, and the compiler is free to
    /// transform the loop. Content-position information is what this
    /// avoids leaking early, nothing more.
    pub fn matches(&self, presented: &[u8]) -> bool {
        secrets_equal(&self.secret, presented)
    }
}

impl FromStr for SessionToken {
    type Err = std::convert::Infallible;

    /// Infallible: any string (including empty — see [`Self::new`] for why
    /// empty tokens are rejected at transport construction) is a token.
    fn from_str(secret: &str) -> Result<Self, Self::Err> {
        Ok(Self::new(secret.as_bytes().to_vec()))
    }
}

impl From<&str> for SessionToken {
    fn from(secret: &str) -> Self {
        Self::new(secret.as_bytes().to_vec())
    }
}

impl From<String> for SessionToken {
    fn from(secret: String) -> Self {
        Self::new(secret.into_bytes())
    }
}

/// Equality is the same non-early-exit comparison as
/// [`SessionToken::matches`], so `==` also avoids content early-exit.
impl PartialEq for SessionToken {
    fn eq(&self, other: &Self) -> bool {
        secrets_equal(&self.secret, &other.secret)
    }
}

impl Eq for SessionToken {}

/// Redacted on purpose: the secret must never reach logs or crash dumps.
impl fmt::Debug for SessionToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SessionToken(***)")
    }
}

/// Std-only non-early-exit byte equality: folds the length difference into
/// the accumulator, then XOR-accumulates every byte position up to the
/// longer input (missing bytes read as 0). Equal iff the accumulator ends
/// at zero. See [`SessionToken::matches`] for what this does and does not
/// promise about timing.
fn secrets_equal(lhs: &[u8], rhs: &[u8]) -> bool {
    let mut diff = u32::try_from(lhs.len() ^ rhs.len()).unwrap_or(u32::MAX);
    let widest = lhs.len().max(rhs.len());
    for pos in 0..widest {
        let left_byte = lhs.get(pos).copied().unwrap_or(0);
        let right_byte = rhs.get(pos).copied().unwrap_or(0);
        diff |= u32::from(left_byte ^ right_byte);
    }
    diff == 0
}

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
    /// Datagrams successfully handed to the socket (hello datagrams
    /// included — they are socket sends like any other).
    pub sent: u64,
    /// Valid, correctly-sessioned datagrams delivered to the caller.
    /// Admission hellos are consumed by the gate and never counted here.
    pub received: u64,
    /// Datagrams dropped by the bounded decoder (truncated/bad magic/
    /// bad version/bad kind).
    pub dropped_malformed: u64,
    /// Well-formed datagrams dropped for a session-token mismatch.
    pub dropped_wrong_session: u64,
    /// Non-hello datagrams dropped because the sender endpoint was not
    /// admitted and this transport requires an admission token. Only
    /// increments on gated transports (an expected token is configured).
    pub dropped_not_admitted: u64,
    /// Hello datagrams whose presented token matched the gate (or any
    /// hello on an open transport), including idempotent repeat hellos
    /// from already-admitted endpoints.
    pub hellos_accepted: u64,
    /// Hello datagrams whose presented token did not match (including
    /// empty/tokenless hellos against a gated transport). A rejected
    /// re-hello does **not** revoke an existing admission (documented v1
    /// choice: admission, once granted, is not re-checked).
    pub hellos_rejected: u64,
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
///
/// The optional admission gate (see [`SessionToken`]) layers on top: with
/// an expected token configured, non-hello packets from an endpoint that
/// has not completed a correct-token hello are dropped and counted, and
/// hello packets are consumed by the gate (never delivered to callers).
/// Without an expected token the transport is open and behaves exactly as
/// before this slice existed. The gate lives here, in `poll_recv`, so it
/// applies transparently under `PacketSim`/`ReliableChannel` decorators —
/// send the hello first (via [`UdpTransport::send_hello`] on the inner
/// transport, which bypasses decorator delay/loss), then normal traffic
/// flows as today.
pub struct UdpTransport {
    socket: UdpSocket,
    session: u32,
    tx_unreliable_seq: u32,
    tx_reliable_seq: u32,
    /// Reliable seqs received (payload non-empty) — drives plain-send acks.
    tracker: AckTracker,
    stats: TransportStats,
    /// Admission gate: `Some` = only hello-admitted endpoints may deliver
    /// packets; `None` = open (pre-admission behaviour, unchanged).
    expected_token: Option<SessionToken>,
    /// Token presented in hellos sent by [`UdpTransport::send_hello`];
    /// `None` presents an empty payload (admitted only by open gates).
    client_token: Option<SessionToken>,
    /// Endpoint addresses admitted by a correct-token hello. Session keying
    /// remains by endpoint address, exactly as before this slice; entries
    /// are never evicted in v1 (a wrong-token re-hello does not revoke).
    admitted_peers: HashSet<SocketAddr>,
}

impl UdpTransport {
    /// Bind a non-blocking UDP socket on `addr` (e.g. `"127.0.0.1:0"`) with
    /// [`DEFAULT_SESSION`]. Open admission gate (see
    /// [`UdpTransport::with_session_and_tokens`]).
    pub fn bind(addr: &str) -> Result<Self, NetError> {
        Self::with_session(addr, DEFAULT_SESSION)
    }

    /// Bind with an explicit session token. Both endpoints of a link must
    /// use the same token or every packet is dropped as wrong-session.
    /// Open admission gate (see [`UdpTransport::with_session_and_tokens`]).
    pub fn with_session(addr: &str, session: u32) -> Result<Self, NetError> {
        Self::bind_inner(addr, session, None, None)
    }

    /// Bind with the opt-in shared-secret admission gate configured.
    ///
    /// * `expected_token` — the server side of the gate. `Some(tok)`: a
    ///   peer endpoint is admitted only after a hello presenting `tok`
    ///   (see [`UdpTransport::send_hello`]); all its earlier packets are
    ///   dropped and counted. `None`: open, today's behaviour — any
    ///   endpoint's packets are admitted, hello or not.
    /// * `client_token` — the token this endpoint presents when it hellos
    ///   a gated peer. `None` presents an empty payload, which a gated
    ///   peer rejects (and an open peer admits).
    ///
    /// Empty tokens are rejected with [`NetError::EmptySessionToken`] so a
    /// tokenless hello can never match a gate. This is an **admission
    /// gate, not authentication or encryption**: the token travels in
    /// plaintext and admission is keyed by endpoint address — see
    /// [`SessionToken`].
    pub fn with_session_and_tokens(
        addr: &str,
        session: u32,
        expected_token: Option<SessionToken>,
        client_token: Option<SessionToken>,
    ) -> Result<Self, NetError> {
        for token in [&expected_token, &client_token].into_iter().flatten() {
            if token.is_empty() {
                return Err(NetError::EmptySessionToken);
            }
        }
        Self::bind_inner(addr, session, expected_token, client_token)
    }

    fn bind_inner(
        addr: &str,
        session: u32,
        expected_token: Option<SessionToken>,
        client_token: Option<SessionToken>,
    ) -> Result<Self, NetError> {
        let socket = UdpSocket::bind(addr)?;
        socket.set_nonblocking(true)?;
        Ok(Self {
            socket,
            session,
            tx_unreliable_seq: 0,
            tx_reliable_seq: 0,
            tracker: AckTracker::new(),
            stats: TransportStats::default(),
            expected_token,
            client_token,
            admitted_peers: HashSet::new(),
        })
    }

    /// Send an admission hello to `dest`, presenting this transport's
    /// configured client token (empty payload when none is configured).
    /// The hello is stamped with this link's session id like any packet;
    /// a gated peer consumes it at the gate and never delivers it upward.
    ///
    /// Idempotent: re-helloing an admitted peer with the correct token is
    /// a no-op success. Decorators: call this on the concrete
    /// `UdpTransport` behind `PacketSim`/`ReliableChannel`
    /// (`inner_mut()`/`inner().inner_mut()`), so the hello itself is not
    /// subject to simulated delay/loss; alternatively send
    /// `PacketKind::Hello` through the generic [`Transport::send`] path.
    pub fn send_hello(&mut self, dest: SocketAddr) -> Result<(), NetError> {
        let header = PacketHeader {
            session: self.session,
            seq: 0,
            ack: self.tracker.ack_field(),
            ack_bits: self.tracker.ack_bits(),
        };
        let payload: Vec<u8> = self
            .client_token
            .as_ref()
            .map_or_else(Vec::new, |token| token.as_bytes().to_vec());
        self.send_encoded(dest, PacketKind::Hello, header, &payload)
    }

    /// Gate token this transport requires from peers, if configured.
    /// `None` means the admission gate is open.
    pub fn expected_token(&self) -> Option<&SessionToken> {
        self.expected_token.as_ref()
    }

    /// Token this transport presents in [`UdpTransport::send_hello`], if
    /// one is configured.
    pub fn client_token(&self) -> Option<&SessionToken> {
        self.client_token.as_ref()
    }

    /// Whether packets from `peer` currently pass this transport's
    /// admission gate. On an open transport (`expected_token() == None`)
    /// every peer is admitted by definition; on a gated transport only
    /// endpoints that completed a correct-token hello are.
    pub fn is_admitted(&self, peer: SocketAddr) -> bool {
        self.expected_token.is_none() || self.admitted_peers.contains(&peer)
    }

    /// Number of distinct endpoints admitted by hello so far. On an open
    /// transport this counts only endpoints that actually helloed.
    pub fn admitted_peer_count(&self) -> usize {
        self.admitted_peers.len()
    }

    /// Session token stamped on every sent packet and required on received.
    pub fn session(&self) -> u32 {
        self.session
    }

    /// Snapshot of this transport's counters.
    pub fn stats(&self) -> TransportStats {
        self.stats
    }

    /// Process one hello datagram at the admission gate (already decoded
    /// and session-checked by the caller). Correct token (or open gate):
    /// admit `src` (idempotent for repeat hellos). Wrong/empty token
    /// against a gate: reject and count — an already-admitted endpoint
    /// **keeps** its admission (documented v1 choice: admission is
    /// granted once and not re-checked or revoked on re-hello).
    fn handle_hello(&mut self, src: SocketAddr, presented: &[u8]) {
        let accepted = match &self.expected_token {
            None => true,
            Some(expected) => !presented.is_empty() && expected.matches(presented),
        };
        if accepted {
            self.admitted_peers.insert(src);
            self.stats.hellos_accepted += 1;
        } else {
            self.stats.hellos_rejected += 1;
        }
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
        // Hello carries no seq space: receivers consume it at the gate and
        // ignore seq/ack, so plain sends stamp a fixed 0.
        let seq = match kind {
            PacketKind::Unreliable => self.tx_unreliable_seq,
            PacketKind::Reliable => self.tx_reliable_seq,
            PacketKind::Hello => 0,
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
            PacketKind::Hello => {}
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
                    // Malformed/wrong-session/not-admitted datagrams and
                    // gate-consumed hellos are counted and skipped within
                    // this call (loop retries recv), as documented on the
                    // trait. Order: decode → link session → hello gate →
                    // admission gate → deliver.
                    if let Ok((kind, header, payload)) = crate::codec::decode_packet(&buf[..n]) {
                        if header.session != self.session {
                            self.stats.dropped_wrong_session += 1;
                            continue;
                        }
                        if kind == PacketKind::Hello {
                            // Admission handshake is owned by this layer:
                            // process it and keep draining; callers never
                            // see hello packets.
                            self.handle_hello(src, payload);
                            continue;
                        }
                        if self.expected_token.is_some() && !self.admitted_peers.contains(&src) {
                            self.stats.dropped_not_admitted += 1;
                            continue;
                        }
                        self.stats.received += 1;
                        // Track reliable seqs for plain-send piggybacks.
                        // Ack-only packets (empty reliable payload) carry
                        // an ignored seq and must not enter the tracker.
                        if kind == PacketKind::Reliable && !payload.is_empty() {
                            self.tracker.record(header.seq);
                        }
                        return Some((src, kind, header, payload.to_vec()));
                    }
                    self.stats.dropped_malformed += 1;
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
