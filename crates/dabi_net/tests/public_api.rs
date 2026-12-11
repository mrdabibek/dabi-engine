//! Public-API smoke tests: the slice is usable exactly as `dabi_net::*`
//! from outside the crate (loopback only, no external network).

use dabi_net::{
    PacketHeader, PacketKind, PacketSim, ReliableChannel, SimConfig, Transport, UdpTransport,
    decode_packet, encode_packet,
};

#[test]
fn wire_codec_round_trip_via_public_api() {
    let header = PacketHeader {
        session: 3,
        seq: 9,
        ack: 8,
        ack_bits: 0b0101,
    };
    let bytes = encode_packet(PacketKind::Reliable, header, b"ping").expect("encode");
    let (kind, decoded, payload) = decode_packet(&bytes).expect("decode");
    assert_eq!(kind, PacketKind::Reliable);
    assert_eq!(decoded, header);
    assert_eq!(payload, b"ping");
}

#[test]
fn sim_wrapped_udp_pair_exchanges_unreliable() {
    let udp_a = UdpTransport::bind("127.0.0.1:0").expect("bind a");
    let udp_b = UdpTransport::bind("127.0.0.1:0").expect("bind b");
    let mut a = PacketSim::new(
        udp_a,
        SimConfig {
            one_way_delay_ms: 5,
            jitter_ms: 0,
            loss_percent: 0.0,
        },
        1,
    );
    let mut b = PacketSim::new(
        udp_b,
        SimConfig {
            one_way_delay_ms: 5,
            jitter_ms: 0,
            loss_percent: 0.0,
        },
        2,
    );
    let b_addr = b.local_addr().expect("b addr");
    a.advance_time(0);
    a.send(b_addr, PacketKind::Unreliable, b"hello")
        .expect("send");

    // Virtual time: not due at t=4, delivered by t=5 (loop real-socket
    // arrival needs a couple of bounded polls).
    let mut got = None;
    for now in [4u64, 5, 6, 7, 8, 9, 10, 50, 100] {
        a.advance_time(now);
        let _ = a.poll_recv(now); // flush outbound when due
        if let Some((_, kind, _, payload)) = b.poll_recv(now) {
            got = Some((kind, payload));
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let (kind, payload) = got.expect("packet delivered");
    assert_eq!(kind, PacketKind::Unreliable);
    assert_eq!(payload, b"hello");
}

#[test]
fn reliable_channel_over_sim_udp_rapid_exchange() {
    use dabi_net::RTO_MS;
    assert_eq!(RTO_MS, 100);
    let cfg = SimConfig {
        one_way_delay_ms: 1,
        jitter_ms: 0,
        loss_percent: 0.0,
    };
    let mut a = ReliableChannel::new(PacketSim::new(
        UdpTransport::bind("127.0.0.1:0").expect("bind a"),
        cfg,
        11,
    ));
    let mut b = ReliableChannel::new(PacketSim::new(
        UdpTransport::bind("127.0.0.1:0").expect("bind b"),
        cfg,
        12,
    ));
    let b_addr = b.local_addr().expect("b addr");
    a.send_reliable(b_addr, b"one", 0).expect("send");
    let mut got = Vec::new();
    for now in (0..200u64).step_by(1) {
        a.tick(now).expect("tick a");
        b.tick(now).expect("tick b");
        while let Some((_, _, payload)) = b.poll_deliver(now) {
            got.push(payload);
        }
        while a.poll_deliver(now).is_some() {}
        if got.len() == 1 && a.pending_unacked() == 0 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert_eq!(got, vec![b"one".to_vec()]);
    assert_eq!(a.pending_unacked(), 0);
}
