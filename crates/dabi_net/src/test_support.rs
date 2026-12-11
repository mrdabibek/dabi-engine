//! Labelled test double (test code only — never shipped behaviour).
//!
//! `FakeTransport` is an in-memory [`Transport`] used by unit tests:
//! outbound packets are recorded in `sent`, inbound packets are queued by
//! the test via [`FakeTransport::push_inbound`] and handed out one per
//! `poll_recv`. It honours explicit seq/ack fields so reliable/sim tests
//! exercise the real decorator logic, not a stub of it.

use std::collections::VecDeque;
use std::net::SocketAddr;

use crate::codec::{NetError, PacketHeader, PacketKind};
use crate::transport::Transport;

/// In-memory fake transport for tests (see module docs).
pub struct FakeTransport {
    addr: SocketAddr,
    /// Every packet the stack under test sent, in send order.
    pub sent: Vec<(SocketAddr, PacketKind, PacketHeader, Vec<u8>)>,
    recv_queue: VecDeque<(SocketAddr, PacketKind, PacketHeader, Vec<u8>)>,
}

impl FakeTransport {
    /// Fake endpoint bound (logically) at `addr`.
    pub fn new(addr: SocketAddr) -> Self {
        Self {
            addr,
            sent: Vec::new(),
            recv_queue: VecDeque::new(),
        }
    }

    /// Queue an inbound packet as if it arrived from `src`.
    pub fn push_inbound(
        &mut self,
        src: SocketAddr,
        kind: PacketKind,
        header: PacketHeader,
        payload: &[u8],
    ) {
        self.recv_queue
            .push_back((src, kind, header, payload.to_vec()));
    }
}

impl Transport for FakeTransport {
    fn send(&mut self, dest: SocketAddr, kind: PacketKind, payload: &[u8]) -> Result<(), NetError> {
        self.sent
            .push((dest, kind, PacketHeader::default(), payload.to_vec()));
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
        self.sent.push((
            dest,
            kind,
            PacketHeader {
                session: 0,
                seq,
                ack,
                ack_bits,
            },
            payload.to_vec(),
        ));
        Ok(())
    }

    fn poll_recv(
        &mut self,
        _now_ms: u64,
    ) -> Option<(SocketAddr, PacketKind, PacketHeader, Vec<u8>)> {
        self.recv_queue.pop_front()
    }

    fn local_addr(&self) -> Option<SocketAddr> {
        Some(self.addr)
    }
}
