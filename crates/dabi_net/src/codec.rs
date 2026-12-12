//! Wire envelope codec (ADR-0014 first slice).
//!
//! Header layout (20 bytes, then payload):
//!
//! | offset | size | field                              |
//! |--------|------|------------------------------------|
//! | 0      | 2    | magic `u16` LE, [`PROTOCOL_MAGIC`] |
//! | 2      | 1    | schema version [`PROTOCOL_VERSION`] |
//! | 3      | 1    | packet kind ([`PacketKind`])       |
//! | 4      | 4    | session token `u32` LE             |
//! | 8      | 4    | sequence `u32` LE (meaning depends on kind, see crate docs) |
//! | 12     | 4    | ack `u32` LE                       |
//! | 16     | 4    | ack bits `u32` LE                  |
//! | 20     | …    | payload (≤ [`MAX_PAYLOAD`] bytes)  |

/// Two-byte protocol magic: ASCII `DB`.
pub const PROTOCOL_MAGIC: u16 = 0x4442;
/// Wire schema version. Decoders reject any other version.
pub const PROTOCOL_VERSION: u8 = 1;
/// Maximum payload bytes in one packet (fits a single UDP datagram with
/// headroom under a 1280-byte path MTU once the 20-byte header is added).
pub const MAX_PAYLOAD: usize = 1200;
/// Envelope header size in bytes: 2 + 1 + 1 + 4*4 = 20.
pub const HEADER_LEN: usize = 20;
/// Maximum total encoded packet size.
pub const MAX_PACKET_LEN: usize = HEADER_LEN + MAX_PAYLOAD;
/// Sentinel `ack` field value meaning "no reliable packet received from this
/// peer yet" in the reliable layer's piggybacked ack fields. A genuine ack of
/// `u32::MAX` *with* ack bits set is distinguishable; the bare `MAX`/`0`
/// combination is reserved. Reaching reliable seq `u32::MAX` itself is
/// therefore only confirmed once a later seq's ack bits cover it — a
/// documented, astronomically-unreachable-in-practice limitation of v1.
pub const NO_ACK_SENTINEL: u32 = u32::MAX;

/// Packet kind discriminator, carried in header byte 3.
///
/// Wire values are stable. Value 2 is unassigned: decoders reject it as
/// [`NetError::BadKind`], exactly like any other unknown byte, so old peers
/// receiving a newer kind fail closed with a typed error instead of acting
/// on a packet they do not understand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum PacketKind {
    /// Newest-wins datagram; stale arrivals are dropped by the receiver.
    Unreliable = 0,
    /// Reliable-ordered lane (see `ReliableChannel`).
    Reliable = 1,
    /// Session-admission hello (v1, opt-in): the payload is the presented
    /// session token in **plaintext** — an admission gate only, never
    /// authentication or encryption (see `SessionToken` in the transport
    /// module). `UdpTransport` consumes hellos at the admission gate and
    /// never delivers them to callers; other transports/layers ignore them.
    Hello = 3,
}

impl PacketKind {
    /// Decode a raw kind byte; `None` for any value other than 0, 1, or 3.
    pub fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Unreliable),
            1 => Some(Self::Reliable),
            3 => Some(Self::Hello),
            _ => None,
        }
    }

    /// Raw wire byte for this kind.
    pub fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Decoded envelope header fields (all integers little-endian on the wire).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PacketHeader {
    /// Per-link session id (u32). Assigned per transport
    /// (`UdpTransport::with_session`); mismatched-session packets are
    /// dropped and counted by the transport. Despite the legacy name this
    /// is distinct from the shared-secret admission `SessionToken` (see the
    /// transport module): the u32 only rejects accidental cross-talk
    /// between unrelated links, it carries no admission secret.
    pub session: u32,
    /// Per-kind sequence number: unreliable seq space or reliable seq space
    /// depending on [`PacketKind`].
    pub seq: u32,
    /// Highest reliable seq received from the peer (or
    /// [`NO_ACK_SENTINEL`] when none has been received yet, reliable layer).
    /// Interpretation is owned by the sending layer: the plain transport
    /// piggybacks [`AckTracker`] latest+bits; `ReliableChannel` uses
    /// contiguous-ack semantics (see `reliable` module docs).
    pub ack: u32,
    /// Bitfield relative to `ack` in the sending layer's interpretation
    /// (see `ack` above; `AckTracker` keeps bit 31 reserved/zero, the
    /// reliable layer uses bits 0..=30 for buffered seqs ahead of `ack`).
    pub ack_bits: u32,
}

/// Errors from packet encode/decode and transport I/O.
#[derive(Debug, thiserror::Error)]
pub enum NetError {
    /// Payload exceeded [`MAX_PAYLOAD`] on encode.
    #[error("payload too large: {len} bytes (max {MAX_PAYLOAD})")]
    PayloadTooLarge {
        /// Actual payload length that was rejected.
        len: usize,
    },
    /// Input shorter than the 20-byte header.
    #[error("packet truncated: shorter than {HEADER_LEN}-byte header")]
    Truncated,
    /// Magic bytes did not match [`PROTOCOL_MAGIC`].
    #[error("bad protocol magic")]
    BadMagic,
    /// Schema version byte was not [`PROTOCOL_VERSION`].
    #[error("unsupported protocol version {0}")]
    UnsupportedVersion(u8),
    /// Kind byte was neither 0 (unreliable), 1 (reliable), nor 3 (hello).
    /// Older peers apply this to the hello byte too: unknown kinds are a
    /// typed decode error, never a panic and never acted upon.
    #[error("bad packet kind {0}")]
    BadKind(u8),
    /// A session token handed to transport construction was empty. Empty
    /// secrets are rejected so a tokenless (empty-payload) hello can never
    /// accidentally match a configured gate.
    #[error("session token must not be empty")]
    EmptySessionToken,
    /// Underlying socket I/O failure.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    /// Snapshot payload failed snapshot-level validation (entity-count cap,
    /// non-finite transform value, or trailing bytes on decode). The payload
    /// names the violated snapshot rule; it is always a `&'static str`.
    #[error("invalid snapshot: {0}")]
    InvalidSnapshot(&'static str),
}

/// Encode `payload` under `kind`/`header` into a fresh packet buffer.
///
/// Fails with [`NetError::PayloadTooLarge`] when `payload.len() > MAX_PAYLOAD`;
/// oversize messages are rejected loud — v1 has no fragmentation.
pub fn encode_packet(
    kind: PacketKind,
    header: PacketHeader,
    payload: &[u8],
) -> Result<Vec<u8>, NetError> {
    if payload.len() > MAX_PAYLOAD {
        return Err(NetError::PayloadTooLarge { len: payload.len() });
    }
    let mut out = Vec::with_capacity(HEADER_LEN + payload.len());
    out.extend_from_slice(&PROTOCOL_MAGIC.to_le_bytes());
    out.push(PROTOCOL_VERSION);
    out.push(kind.as_u8());
    out.extend_from_slice(&header.session.to_le_bytes());
    out.extend_from_slice(&header.seq.to_le_bytes());
    out.extend_from_slice(&header.ack.to_le_bytes());
    out.extend_from_slice(&header.ack_bits.to_le_bytes());
    out.extend_from_slice(payload);
    Ok(out)
}

/// Decode a packet by borrowing its payload (no copy).
///
/// Bounds/magic/version/kind are validated in that order; every failure is a
/// typed [`NetError`], never a panic, so untrusted datagrams are safe to feed.
pub fn decode_packet(bytes: &[u8]) -> Result<(PacketKind, PacketHeader, &[u8]), NetError> {
    if bytes.len() < HEADER_LEN {
        return Err(NetError::Truncated);
    }
    let magic = u16::from_le_bytes(read_array::<2>(bytes, 0)?);
    if magic != PROTOCOL_MAGIC {
        return Err(NetError::BadMagic);
    }
    let version = bytes[2];
    if version != PROTOCOL_VERSION {
        return Err(NetError::UnsupportedVersion(version));
    }
    let kind_byte = bytes[3];
    let kind = PacketKind::from_u8(kind_byte).ok_or(NetError::BadKind(kind_byte))?;
    let header = PacketHeader {
        session: u32::from_le_bytes(read_array::<4>(bytes, 4)?),
        seq: u32::from_le_bytes(read_array::<4>(bytes, 8)?),
        ack: u32::from_le_bytes(read_array::<4>(bytes, 12)?),
        ack_bits: u32::from_le_bytes(read_array::<4>(bytes, 16)?),
    };
    Ok((kind, header, &bytes[HEADER_LEN..]))
}

fn read_array<const N: usize>(bytes: &[u8], offset: usize) -> Result<[u8; N], NetError> {
    let slice = bytes.get(offset..offset + N).ok_or(NetError::Truncated)?;
    let mut arr = [0u8; N];
    arr.copy_from_slice(slice);
    Ok(arr)
}

/// Wrapping sequence difference `a - b` as a signed 32-bit value.
///
/// Sequence arithmetic is serial (RFC 1982 style): positive means `a` is
/// newer than `b`, negative means older, zero means equal. Correct across
/// the `u32::MAX -> 0` wrap as long as compared sequences are within
/// 2^31 of each other. The wrap is intentional (documented): a plain
/// `as i32` reinterpretation of the wrapping subtraction.
#[allow(clippy::cast_possible_wrap)] // wrapping reinterpretation is the contract
pub fn seq_diff(a: u32, b: u32) -> i32 {
    a.wrapping_sub(b) as i32
}

/// True when `a` is strictly newer than `b` in wrapping serial arithmetic:
/// `(a.wrapping_sub(b) as i32) > 0`.
pub fn seq_newer(a: u32, b: u32) -> bool {
    seq_diff(a, b) > 0
}

/// Tracks the highest sequence seen from a peer plus the previous 31
/// sequences, in the classic ack + ack-bits shape.
///
/// Bit mapping: bit `i` (0-based, `i` in `0..=30`) represents seq
/// `latest - (i + 1)`. Bit 31 is reserved and kept zero.
///
/// Window semantics (documented limitation, standard for ack systems):
/// duplicate/stale detection only works within the 32-sequence window
/// (`latest` plus 31 behind). A seq older than the window is reported by
/// [`AckTracker::is_new`] as not new (stale) and cannot be marked acked,
/// even if it was genuinely never recorded — the tracker cannot
/// distinguish "recorded long ago and shifted out" from "never arrived".
/// This is acceptable because the reliable lane's in-order delivery state
/// (`expected` + reorder buffer) is tracked separately and exactly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AckTracker {
    latest: u32,
    bits: u32,
    started: bool,
}

/// Bitmask of the usable ack-bits positions (bits 0..=30).
const ACK_BITS_MASK: u32 = 0x7FFF_FFFF;

impl Default for AckTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl AckTracker {
    /// Empty tracker: nothing recorded yet (`latest` reports 0, see
    /// [`AckTracker::ack`]).
    pub const fn new() -> Self {
        Self {
            latest: 0,
            bits: 0,
            started: false,
        }
    }

    /// Whether any sequence has been recorded.
    pub fn is_started(&self) -> bool {
        self.started
    }

    /// Highest sequence recorded so far, or `None` before the first record.
    pub fn latest(&self) -> Option<u32> {
        if self.started {
            Some(self.latest)
        } else {
            None
        }
    }

    /// Record receipt of `seq`, advancing/shifting the window as needed.
    ///
    /// * Newer than `latest` by `diff` in `1..32`: bits shift left by `diff`
    ///   and bit `diff-1` is set (the old `latest`); masked to bits 0..=30.
    /// * Newer by `diff >= 32`: bits reset to 0 (everything before fell out
    ///   of the window).
    /// * Older than `latest` by 1..=31: the corresponding bit is set
    ///   (late arrival now known-received). Older by >= 32: ignored.
    /// * Equal to `latest`: no-op (duplicate).
    pub fn record(&mut self, seq: u32) {
        if !self.started {
            self.latest = seq;
            self.bits = 0;
            self.started = true;
            return;
        }
        let diff = seq_diff(seq, self.latest);
        if diff > 0 {
            let advance = diff.unsigned_abs();
            if advance >= 32 {
                self.bits = 0;
            } else {
                let shifted = self.bits << advance;
                self.bits = (shifted | (1u32 << (advance - 1))) & ACK_BITS_MASK;
            }
            self.latest = seq;
        } else if diff < 0 {
            let behind = diff.unsigned_abs();
            if (1..=31).contains(&behind) {
                self.bits |= 1u32 << (behind - 1);
            }
            // behind >= 32: outside the window, ignored by design.
        }
        // diff == 0: duplicate of latest, nothing to record.
    }

    /// `ack` field value: latest recorded seq, or 0 before any record.
    /// Prefer [`AckTracker::ack_field`] on the wire in the reliable layer,
    /// where "0" must not be mistaken for "seq 0 received".
    pub fn ack(&self) -> u32 {
        if self.started { self.latest } else { 0 }
    }

    /// Raw ack bitfield (0 before any record).
    pub fn ack_bits(&self) -> u32 {
        if self.started { self.bits } else { 0 }
    }

    /// Wire `ack` value for the reliable layer: [`NO_ACK_SENTINEL`] before
    /// any record, else [`AckTracker::ack`].
    pub fn ack_field(&self) -> u32 {
        if self.started {
            self.latest
        } else {
            NO_ACK_SENTINEL
        }
    }

    /// True when `seq` is represented in this tracker: `seq == latest`, or
    /// `seq` is 1..=31 behind `latest` with its bit set. (Named
    /// `ack_bits_for` per the slice spec: "is this seq covered by
    /// `ack`/`ack_bits`?")
    pub fn ack_bits_for(&self, seq: u32) -> bool {
        if !self.started {
            return false;
        }
        let diff = seq_diff(seq, self.latest);
        if diff == 0 {
            return true;
        }
        if diff > 0 {
            return false;
        }
        let behind = diff.unsigned_abs();
        behind <= 31 && (self.bits & (1u32 << (behind - 1))) != 0
    }

    /// True when `seq` has not been seen within the window: newer than
    /// `latest`, or within the window with its bit unset, or anything
    /// before the first record. Seqs older than the window (behind >= 32)
    /// return false (treated stale — see the window-semantics note on
    /// [`AckTracker`]).
    pub fn is_new(&self, seq: u32) -> bool {
        if !self.started {
            return true;
        }
        let diff = seq_diff(seq, self.latest);
        if diff > 0 {
            return true;
        }
        if diff == 0 {
            return false;
        }
        let behind = diff.unsigned_abs();
        if behind > 31 {
            return false;
        }
        !self.ack_bits_for(seq)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(seq: u32) -> PacketHeader {
        PacketHeader {
            session: 7,
            seq,
            ack: 3,
            ack_bits: 0b101,
        }
    }

    #[test]
    fn codec_round_trip_both_kinds() {
        for kind in [PacketKind::Unreliable, PacketKind::Reliable] {
            let payload = b"hello-dabi-net";
            let encoded = encode_packet(kind, header(42), payload).expect("encode");
            assert_eq!(encoded.len(), HEADER_LEN + payload.len());
            let (decoded_kind, decoded_header, decoded_payload) =
                decode_packet(&encoded).expect("decode");
            assert_eq!(decoded_kind, kind);
            assert_eq!(decoded_header, header(42));
            assert_eq!(decoded_payload, payload);
        }
        // Empty payload is encodable (used for ack-only packets).
        let encoded = encode_packet(PacketKind::Reliable, header(0), b"").expect("empty");
        assert_eq!(encoded.len(), HEADER_LEN);
        let (_, _, payload) = decode_packet(&encoded).expect("decode empty");
        assert_eq!(payload, b"");
        // Max payload round-trips.
        let big = vec![0xABu8; MAX_PAYLOAD];
        let encoded = encode_packet(PacketKind::Unreliable, header(1), &big).expect("max");
        let (_, _, payload) = decode_packet(&encoded).expect("decode max");
        assert_eq!(payload.len(), MAX_PAYLOAD);
    }

    #[test]
    fn codec_header_layout_bytes() {
        let h = PacketHeader {
            session: 0x1122_3344,
            seq: 0x5566_7788,
            ack: 0x99AA_BBCC,
            ack_bits: 0xDDEE_FF00,
        };
        let encoded = encode_packet(PacketKind::Reliable, h, b"x").expect("encode");
        assert_eq!(&encoded[0..2], &PROTOCOL_MAGIC.to_le_bytes());
        assert_eq!(encoded[2], PROTOCOL_VERSION);
        assert_eq!(encoded[3], 1);
        assert_eq!(&encoded[4..8], &h.session.to_le_bytes());
        assert_eq!(&encoded[8..12], &h.seq.to_le_bytes());
        assert_eq!(&encoded[12..16], &h.ack.to_le_bytes());
        assert_eq!(&encoded[16..20], &h.ack_bits.to_le_bytes());
        assert_eq!(encoded[20], b'x');
    }

    #[test]
    fn codec_rejects_oversize_payload() {
        let payload = vec![0u8; MAX_PAYLOAD + 1];
        let err = encode_packet(PacketKind::Unreliable, header(0), &payload)
            .expect_err("oversize must fail");
        match err {
            NetError::PayloadTooLarge { len } => assert_eq!(len, MAX_PAYLOAD + 1),
            other => panic!("expected PayloadTooLarge, got {other:?}"),
        }
    }

    #[test]
    fn codec_malformed_table() {
        assert!(matches!(decode_packet(b""), Err(NetError::Truncated)));
        assert!(matches!(
            decode_packet(&[0u8; HEADER_LEN - 1]),
            Err(NetError::Truncated)
        ));

        let good = encode_packet(PacketKind::Unreliable, header(9), b"data").expect("encode");

        let mut bad_magic = good.clone();
        bad_magic[0] ^= 0xFF;
        assert!(matches!(decode_packet(&bad_magic), Err(NetError::BadMagic)));

        let mut bad_version = good.clone();
        bad_version[2] = 2;
        assert!(matches!(
            decode_packet(&bad_version),
            Err(NetError::UnsupportedVersion(2))
        ));

        let mut bad_kind = good.clone();
        bad_kind[3] = 2;
        assert!(matches!(
            decode_packet(&bad_kind),
            Err(NetError::BadKind(2))
        ));

        // Truncated mid-header even with valid magic prefix.
        assert!(matches!(
            decode_packet(&good[..10]),
            Err(NetError::Truncated)
        ));
        // Untruncated still decodes.
        assert!(decode_packet(&good).is_ok());
    }

    #[test]
    fn packet_kind_from_u8() {
        assert_eq!(PacketKind::from_u8(0), Some(PacketKind::Unreliable));
        assert_eq!(PacketKind::from_u8(1), Some(PacketKind::Reliable));
        assert_eq!(PacketKind::from_u8(2), None);
        assert_eq!(PacketKind::from_u8(u8::MAX), None);
        assert_eq!(PacketKind::Unreliable.as_u8(), 0);
        assert_eq!(PacketKind::Reliable.as_u8(), 1);
    }

    #[test]
    fn seq_arithmetic_and_wrap() {
        assert!(seq_newer(2, 1));
        assert!(!seq_newer(1, 2));
        assert!(!seq_newer(1, 1));
        assert_eq!(seq_diff(2, 1), 1);
        assert_eq!(seq_diff(1, 2), -1);
        // Across the u32 wrap: 0 is one newer than u32::MAX.
        assert!(seq_newer(0, u32::MAX));
        assert!(seq_newer(1, u32::MAX - 1));
        assert!(!seq_newer(u32::MAX, 0));
        assert_eq!(seq_diff(0, u32::MAX), 1);
    }

    #[test]
    fn ack_tracker_basic_window() {
        let mut t = AckTracker::new();
        assert!(!t.is_started());
        assert_eq!(t.ack(), 0);
        assert_eq!(t.ack_bits(), 0);
        assert_eq!(t.ack_field(), NO_ACK_SENTINEL);
        assert!(t.is_new(10));
        assert!(!t.ack_bits_for(10));

        t.record(10);
        assert_eq!(t.ack(), 10);
        assert_eq!(t.ack_field(), 10);
        assert!(t.ack_bits_for(10));
        assert!(!t.is_new(10));
        assert!(t.is_new(11));
        assert!(!t.ack_bits_for(9));
        assert!(t.is_new(9));

        t.record(12);
        // 10 is now 2 behind 12 -> bit 1 set; 11 (1 behind) still unset.
        assert_eq!(t.ack(), 12);
        assert!(t.ack_bits_for(12));
        assert!(t.ack_bits_for(10));
        assert!(!t.ack_bits_for(11));
        assert!(t.is_new(11));
        assert_eq!(t.ack_bits(), 0b10);

        // Late arrival of 11 fills its bit; duplicate 11 is not new.
        t.record(11);
        assert!(t.ack_bits_for(11));
        assert!(!t.is_new(11));
        assert_eq!(t.ack_bits(), 0b11);

        // Duplicate of latest is a no-op.
        t.record(12);
        assert_eq!(t.ack_bits(), 0b11);
    }

    #[test]
    fn ack_tracker_window_of_40() {
        let mut t = AckTracker::new();
        for seq in 1..=40 {
            t.record(seq);
        }
        assert_eq!(t.ack(), 40);
        // 39..=9 (31 behind seqs) are acked; 8 is 32 behind: out of window.
        assert!(t.ack_bits_for(40));
        assert!(t.ack_bits_for(39));
        assert!(t.ack_bits_for(9));
        assert!(!t.ack_bits_for(8));
        assert!(!t.is_new(40));
        assert!(!t.is_new(9));
        // Older than the window: stale, reported not-new (documented).
        assert!(!t.is_new(8));
        assert!(!t.is_new(1));
        assert!(t.is_new(41));
    }

    #[test]
    fn ack_tracker_gap_resets_and_window_edges() {
        let mut t = AckTracker::new();
        t.record(100);
        t.record(200); // advance >= 32: bits reset
        assert_eq!(t.ack(), 200);
        assert_eq!(t.ack_bits(), 0);
        assert!(t.ack_bits_for(200));
        assert!(!t.ack_bits_for(199));
        assert!(t.is_new(199)); // in-window, never recorded
        assert!(!t.is_new(100)); // 100 behind: stale/outside window

        // Exactly 31 behind is representable, 32 is not.
        let mut u = AckTracker::new();
        u.record(0);
        u.record(31);
        assert!(u.ack_bits_for(0)); // 31 behind 31 -> bit 30
        let mut v = AckTracker::new();
        v.record(0);
        v.record(32);
        assert!(!v.ack_bits_for(0)); // 32 behind: shifted out
        assert!(!v.is_new(0));
    }

    #[test]
    fn ack_tracker_wrap_continuity() {
        let mut t = AckTracker::new();
        t.record(u32::MAX - 1);
        t.record(u32::MAX);
        t.record(0);
        t.record(1);
        assert_eq!(t.ack(), 1);
        assert!(t.ack_bits_for(1));
        assert!(t.ack_bits_for(0));
        assert!(t.ack_bits_for(u32::MAX));
        assert!(t.ack_bits_for(u32::MAX - 1));
        assert!(!t.is_new(0));
        assert!(!t.is_new(u32::MAX));
        assert!(t.is_new(2));
        // Very old seq across wrap is stale.
        assert!(!t.is_new(u32::MAX - 100));
    }
}
