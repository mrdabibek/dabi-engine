//! In-memory transport for tests/simulations (labelled test double —
//! test/simulation code only, never shipped network behaviour).
//!
//! `FakeTransport` is an in-memory [`Transport`] used by unit tests and by
//! deterministic in-process simulations (e.g. `samples/arena_mp`):
//! outbound packets are recorded in `sent`, inbound packets are queued by
//! the test via [`FakeTransport::push_inbound`] and handed out one per
//! `poll_recv`. It honours explicit seq/ack fields so reliable/sim tests
//! exercise the real decorator logic, not a stub of it.
//!
//! [`FakeTransport::pair`] / [`FakeTransport::pair_with_addrs`] connect two
//! endpoints point-to-point: a packet sent on one endpoint is queued for
//! `poll_recv` on the peer (and also recorded in the sender's `sent` log).
//! The `dest` argument is recorded in the log but routing on a pair is by
//! link, not by address — a pair models exactly one link.

use std::collections::VecDeque;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex, MutexGuard};

use crate::codec::{NetError, PacketHeader, PacketKind};
use crate::transport::Transport;

type QueuedPacket = (SocketAddr, PacketKind, PacketHeader, Vec<u8>);
type PacketQueue = Arc<Mutex<VecDeque<QueuedPacket>>>;

fn lock_queue(queue: &PacketQueue) -> MutexGuard<'_, VecDeque<QueuedPacket>> {
    queue
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// In-memory fake transport for tests/simulations (see module docs).
pub struct FakeTransport {
    addr: SocketAddr,
    /// Every packet the stack under test sent, in send order.
    pub sent: Vec<(SocketAddr, PacketKind, PacketHeader, Vec<u8>)>,
    recv_queue: PacketQueue,
    /// Peer's inbound queue on a connected pair (`None` standalone).
    peer_queue: Option<PacketQueue>,
}

impl FakeTransport {
    /// Fake endpoint bound (logically) at `addr`, not connected to a peer:
    /// sends are only recorded in [`FakeTransport::sent`].
    pub fn new(addr: SocketAddr) -> Self {
        Self {
            addr,
            sent: Vec::new(),
            recv_queue: Arc::new(Mutex::new(VecDeque::new())),
            peer_queue: None,
        }
    }

    /// Connected point-to-point pair. Addresses are fixed loopback ports
    /// (`127.0.0.1:9100` / `127.0.0.1:9101`); pairs are isolated by queue,
    /// so several pairs may coexist in one process. Prefer
    /// [`FakeTransport::pair_with_addrs`] when distinct endpoint addresses
    /// matter (e.g. one server endpoint per simulated client).
    pub fn pair() -> (Self, Self) {
        Self::pair_with_addrs(
            SocketAddr::from(([127, 0, 0, 1], 9100)),
            SocketAddr::from(([127, 0, 0, 1], 9101)),
        )
    }

    /// Connected point-to-point pair bound (logically) at `a` and `b`.
    /// A send on either endpoint queues the packet for the peer's
    /// `poll_recv`, stamped with the sender's address as source.
    pub fn pair_with_addrs(a: SocketAddr, b: SocketAddr) -> (Self, Self) {
        let queue_for_a: PacketQueue = Arc::new(Mutex::new(VecDeque::new()));
        let queue_for_b: PacketQueue = Arc::new(Mutex::new(VecDeque::new()));
        let first = Self {
            addr: a,
            sent: Vec::new(),
            recv_queue: Arc::clone(&queue_for_a),
            peer_queue: Some(Arc::clone(&queue_for_b)),
        };
        let second = Self {
            addr: b,
            sent: Vec::new(),
            recv_queue: queue_for_b,
            peer_queue: Some(queue_for_a),
        };
        (first, second)
    }

    /// Queue an inbound packet as if it arrived from `src`.
    pub fn push_inbound(
        &mut self,
        src: SocketAddr,
        kind: PacketKind,
        header: PacketHeader,
        payload: &[u8],
    ) {
        lock_queue(&self.recv_queue).push_back((src, kind, header, payload.to_vec()));
    }

    fn deliver_to_peer(
        &self,
        dest: SocketAddr,
        kind: PacketKind,
        header: PacketHeader,
        payload: &[u8],
    ) {
        if let Some(queue) = &self.peer_queue {
            lock_queue(queue).push_back((self.addr, kind, header, payload.to_vec()));
        }
        let _ = dest; // pair routing is by link; dest is recorded in `sent`
    }
}

impl Transport for FakeTransport {
    fn send(&mut self, dest: SocketAddr, kind: PacketKind, payload: &[u8]) -> Result<(), NetError> {
        let header = PacketHeader::default();
        self.sent.push((dest, kind, header, payload.to_vec()));
        self.deliver_to_peer(dest, kind, header, payload);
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
            session: 0,
            seq,
            ack,
            ack_bits,
        };
        self.sent.push((dest, kind, header, payload.to_vec()));
        self.deliver_to_peer(dest, kind, header, payload);
        Ok(())
    }

    fn poll_recv(
        &mut self,
        _now_ms: u64,
    ) -> Option<(SocketAddr, PacketKind, PacketHeader, Vec<u8>)> {
        lock_queue(&self.recv_queue).pop_front()
    }

    fn local_addr(&self) -> Option<SocketAddr> {
        Some(self.addr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fake_pair_delivers_both_directions_with_explicit_seq() {
        let (mut a, mut b) = FakeTransport::pair();
        let a_addr = a.local_addr().expect("a addr");
        let b_addr = b.local_addr().expect("b addr");
        assert_ne!(a_addr, b_addr);

        a.send_with_seq(b_addr, PacketKind::Unreliable, 7, 3, 0b101, b"hello")
            .expect("a send");
        b.send(a_addr, PacketKind::Reliable, b"reply")
            .expect("b send");

        // Peer receives A's packet stamped with A's addr + explicit header.
        assert_eq!(
            b.poll_recv(0),
            Some((
                a_addr,
                PacketKind::Unreliable,
                PacketHeader {
                    session: 0,
                    seq: 7,
                    ack: 3,
                    ack_bits: 0b101,
                },
                b"hello".to_vec()
            ))
        );
        assert_eq!(b.poll_recv(0), None);
        // A receives B's plain send (default header, as before).
        assert_eq!(
            a.poll_recv(0),
            Some((
                b_addr,
                PacketKind::Reliable,
                PacketHeader::default(),
                b"reply".to_vec()
            ))
        );
        // Sends are still recorded in each endpoint's log.
        assert_eq!(a.sent.len(), 1);
        assert_eq!(b.sent.len(), 1);
        assert_eq!(a.sent[0].0, b_addr);
    }

    #[test]
    fn fake_pair_with_addrs_isolates_pairs() {
        let (mut a1, mut b1) = FakeTransport::pair_with_addrs(
            SocketAddr::from(([127, 0, 0, 1], 12000)),
            SocketAddr::from(([127, 0, 0, 1], 12001)),
        );
        let (mut a2, mut b2) = FakeTransport::pair_with_addrs(
            SocketAddr::from(([127, 0, 0, 1], 12002)),
            SocketAddr::from(([127, 0, 0, 1], 12003)),
        );
        a1.send(b1.local_addr().expect("b1"), PacketKind::Unreliable, b"one")
            .expect("send one");
        a2.send(b2.local_addr().expect("b2"), PacketKind::Unreliable, b"two")
            .expect("send two");
        assert_eq!(b1.poll_recv(0).expect("b1 recv").3, b"one");
        assert_eq!(b2.poll_recv(0).expect("b2 recv").3, b"two");
        assert!(a1.poll_recv(0).is_none() && a2.poll_recv(0).is_none());
    }

    #[test]
    fn fake_standalone_records_without_delivery() {
        let mut solo = FakeTransport::new(SocketAddr::from(([127, 0, 0, 1], 13000)));
        let dest = SocketAddr::from(([127, 0, 0, 1], 13001));
        solo.send(dest, PacketKind::Unreliable, b"x").expect("send");
        assert_eq!(solo.sent.len(), 1);
        assert!(solo.poll_recv(0).is_none());
    }
}
