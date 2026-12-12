//! Session-token admission gate tests (v1 slice).
//!
//! The token is a plaintext shared-secret **admission gate only** — not
//! authentication, not encryption (see `SessionToken` docs). These tests
//! prove the gate semantics on loopback with ephemeral ports, mirroring
//! the existing transport tests' bounded deadline-polling pattern: every
//! wait is bounded, nothing is left running.

use std::net::SocketAddr;
use std::str::FromStr;
use std::time::{Duration, Instant};

use dabi_net::{
    NetError, PacketHeader, PacketKind, PacketSim, SessionToken, SimConfig, Transport,
    UdpTransport, decode_packet, encode_packet,
};

const SESSION: u32 = 42;
const SECRET: &str = "correct-horse-battery-staple";
const WRONG: &str = "Tr0ub4dor-wrong-token-value";

fn token(secret: &str) -> SessionToken {
    SessionToken::from(secret)
}

fn gated_server(expected: &str) -> UdpTransport {
    UdpTransport::with_session_and_tokens("127.0.0.1:0", SESSION, Some(token(expected)), None)
        .expect("bind gated server")
}

fn client(presented: Option<&str>) -> UdpTransport {
    UdpTransport::with_session_and_tokens("127.0.0.1:0", SESSION, None, presented.map(token))
        .expect("bind client")
}

fn addr(transport: &UdpTransport) -> SocketAddr {
    transport.local_addr().expect("local addr")
}

/// Poll `server` (draining hellos/drops internally) until `cond` holds or
/// the bounded timeout expires. Returns whether `cond` was observed.
fn wait_until<F: FnMut(&UdpTransport) -> bool>(
    server: &mut UdpTransport,
    timeout: Duration,
    mut cond: F,
) -> bool {
    let deadline = Instant::now() + timeout;
    loop {
        while server.poll_recv(0).is_some() {}
        if cond(server) {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Poll `server` for a delivered payload equal to `want`, bounded.
/// Returns true when it arrives (the delivering packet is consumed).
fn expect_payload(server: &mut UdpTransport, want: &[u8], timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    loop {
        while let Some((_, _, _, payload)) = server.poll_recv(0) {
            if payload == want {
                return true;
            }
        }
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Poll `server` for a bounded window; true when nothing at all was
/// delivered to the caller during the window (hellos consumed by the
/// gate and dropped packets do not count as delivered).
fn expect_nothing_delivered(server: &mut UdpTransport, window: Duration) -> bool {
    let deadline = Instant::now() + window;
    loop {
        if server.poll_recv(0).is_some() {
            return false;
        }
        if Instant::now() >= deadline {
            return true;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn correct_token_admits_and_data_flows() {
    let mut server = gated_server(SECRET);
    let mut good = client(Some(SECRET));
    let server_addr = addr(&server);
    let good_addr = addr(&good);

    good.send_hello(server_addr).expect("send hello");
    assert!(
        wait_until(&mut server, Duration::from_secs(2), |s| s
            .is_admitted(good_addr)),
        "correct-token hello must admit the client endpoint"
    );

    good.send(server_addr, PacketKind::Unreliable, b"ping")
        .expect("send ping");
    assert!(
        expect_payload(&mut server, b"ping", Duration::from_secs(2)),
        "admitted client's data must flow"
    );
    let stats = server.stats();
    assert!(stats.hellos_accepted >= 1, "hello accepted: {stats:?}");
    assert_eq!(stats.hellos_rejected, 0, "{stats:?}");
    assert_eq!(stats.dropped_not_admitted, 0, "{stats:?}");
    // The hello was consumed by the gate, never delivered upward: only
    // the ping counts as received.
    assert_eq!(stats.received, 1, "{stats:?}");
}

#[test]
fn wrong_token_not_admitted_and_its_data_dropped() {
    let mut server = gated_server(SECRET);
    let mut bad = client(Some(WRONG));
    let server_addr = addr(&server);
    let bad_addr = addr(&bad);

    bad.send_hello(server_addr).expect("send wrong hello");
    bad.send(server_addr, PacketKind::Unreliable, b"sneak-in")
        .expect("send data");

    assert!(
        expect_nothing_delivered(&mut server, Duration::from_millis(300)),
        "wrong-token client's data must never be delivered"
    );
    assert!(!server.is_admitted(bad_addr), "wrong token must not admit");
    assert_eq!(server.admitted_peer_count(), 0);
    let stats = server.stats();
    assert!(
        stats.hellos_rejected >= 1,
        "wrong hello rejected: {stats:?}"
    );
    assert!(
        stats.dropped_not_admitted >= 1,
        "pre-admission data dropped+counted: {stats:?}"
    );
    assert_eq!(stats.received, 0, "{stats:?}");
}

#[test]
fn tokenless_client_not_admitted_by_gated_server() {
    let mut server = gated_server(SECRET);
    let mut plain = client(None);
    let server_addr = addr(&server);
    let plain_addr = addr(&plain);

    // Data with no hello at all, then an empty-payload hello, then data
    // again: none of it may be admitted or delivered.
    plain
        .send(server_addr, PacketKind::Unreliable, b"no-hello")
        .expect("send data without hello");
    plain.send_hello(server_addr).expect("send empty hello");
    plain
        .send(server_addr, PacketKind::Unreliable, b"after-empty-hello")
        .expect("send data after empty hello");

    assert!(
        expect_nothing_delivered(&mut server, Duration::from_millis(300)),
        "tokenless client must never be delivered to a gated server"
    );
    assert!(!server.is_admitted(plain_addr));
    assert_eq!(server.admitted_peer_count(), 0);
    let stats = server.stats();
    assert!(
        stats.hellos_rejected >= 1,
        "empty hello rejected: {stats:?}"
    );
    assert!(stats.dropped_not_admitted >= 1, "{stats:?}");
    assert_eq!(stats.received, 0, "{stats:?}");
}

#[test]
fn data_before_hello_dropped_then_correct_hello_admits() {
    let mut server = gated_server(SECRET);
    let mut good = client(Some(SECRET));
    let server_addr = addr(&server);
    let good_addr = addr(&good);

    good.send(server_addr, PacketKind::Unreliable, b"early")
        .expect("send early data");
    assert!(
        expect_nothing_delivered(&mut server, Duration::from_millis(250)),
        "data before hello must be dropped by the gate"
    );
    assert!(!server.is_admitted(good_addr));
    assert!(server.stats().dropped_not_admitted >= 1);

    good.send_hello(server_addr).expect("send hello");
    assert!(wait_until(&mut server, Duration::from_secs(2), |s| s
        .is_admitted(good_addr)));

    good.send(server_addr, PacketKind::Unreliable, b"after")
        .expect("send after data");
    assert!(
        expect_payload(&mut server, b"after", Duration::from_secs(2)),
        "post-hello data must flow (and the early packet stays dropped)"
    );
    assert_eq!(server.stats().received, 1);
}

#[test]
fn open_server_admits_tokenless_client_without_hello() {
    // Backward compat: pre-existing constructors, no tokens anywhere.
    let mut server = UdpTransport::with_session("127.0.0.1:0", SESSION).expect("bind open server");
    let mut plain = UdpTransport::with_session("127.0.0.1:0", SESSION).expect("bind plain client");
    let server_addr = addr(&server);
    let plain_addr = addr(&plain);

    plain
        .send(server_addr, PacketKind::Unreliable, b"hello-open")
        .expect("send");
    assert!(
        expect_payload(&mut server, b"hello-open", Duration::from_secs(2)),
        "open server must deliver tokenless, hello-less traffic as before"
    );
    assert!(server.expected_token().is_none());
    assert!(server.is_admitted(plain_addr), "open gate admits everyone");
    assert_eq!(server.stats().dropped_not_admitted, 0);
}

#[test]
fn token_client_admitted_by_open_server() {
    let mut server = UdpTransport::with_session("127.0.0.1:0", SESSION).expect("bind open server");
    let mut presented = client(Some("any-presented-token"));
    let server_addr = addr(&server);

    presented.send_hello(server_addr).expect("send hello");
    assert!(
        wait_until(&mut server, Duration::from_secs(2), |s| s
            .stats()
            .hellos_accepted
            >= 1),
        "open server accepts (and consumes) any hello"
    );
    presented
        .send(server_addr, PacketKind::Unreliable, b"data")
        .expect("send data");
    assert!(expect_payload(&mut server, b"data", Duration::from_secs(2)));
    assert_eq!(server.admitted_peer_count(), 1);
}

#[test]
fn duplicate_hello_idempotent_and_wrong_rehello_keeps_session() {
    let mut server = gated_server(SECRET);
    let mut good = client(Some(SECRET));
    let server_addr = addr(&server);
    let good_addr = addr(&good);

    good.send_hello(server_addr).expect("hello 1");
    assert!(wait_until(&mut server, Duration::from_secs(2), |s| s
        .is_admitted(good_addr)));
    good.send(server_addr, PacketKind::Unreliable, b"one")
        .expect("send one");
    assert!(expect_payload(&mut server, b"one", Duration::from_secs(2)));

    // Duplicate correct hello: idempotent no-op success.
    good.send_hello(server_addr).expect("hello 2 (duplicate)");
    assert!(
        wait_until(&mut server, Duration::from_secs(2), |s| s
            .stats()
            .hellos_accepted
            >= 2),
        "duplicate correct hello is accepted again"
    );
    assert!(server.is_admitted(good_addr));
    good.send(server_addr, PacketKind::Unreliable, b"two")
        .expect("send two");
    assert!(expect_payload(&mut server, b"two", Duration::from_secs(2)));

    // Wrong-token re-hello after establishment: ignored for admission
    // purposes (documented v1 choice) — the session must survive.
    good.send(server_addr, PacketKind::Hello, WRONG.as_bytes())
        .expect("send wrong re-hello");
    assert!(
        wait_until(&mut server, Duration::from_secs(2), |s| s
            .stats()
            .hellos_rejected
            >= 1),
        "wrong re-hello is counted as rejected"
    );
    assert!(
        server.is_admitted(good_addr),
        "wrong re-hello must not revoke an established admission"
    );
    good.send(server_addr, PacketKind::Unreliable, b"three")
        .expect("send three");
    assert!(
        expect_payload(&mut server, b"three", Duration::from_secs(2)),
        "data still flows after wrong-token re-hello"
    );
}

#[test]
fn two_clients_good_admitted_bad_not_good_unaffected() {
    let mut server = gated_server(SECRET);
    let mut good = client(Some(SECRET));
    let mut bad = client(Some(WRONG));
    let server_addr = addr(&server);
    let good_addr = addr(&good);
    let bad_addr = addr(&bad);

    bad.send_hello(server_addr).expect("bad hello");
    bad.send(server_addr, PacketKind::Unreliable, b"bad-data")
        .expect("bad data");
    good.send_hello(server_addr).expect("good hello");

    assert!(
        wait_until(&mut server, Duration::from_secs(2), |s| {
            s.is_admitted(good_addr) && s.stats().hellos_rejected >= 1
        }),
        "good admitted and bad hello rejected"
    );
    assert!(!server.is_admitted(bad_addr));

    good.send(server_addr, PacketKind::Unreliable, b"good-1")
        .expect("good data 1");
    assert!(expect_payload(
        &mut server,
        b"good-1",
        Duration::from_secs(2)
    ));

    bad.send(server_addr, PacketKind::Unreliable, b"bad-again")
        .expect("bad data 2");
    assert!(
        expect_nothing_delivered(&mut server, Duration::from_millis(250)),
        "bad client's later data is still gated"
    );

    good.send(server_addr, PacketKind::Unreliable, b"good-2")
        .expect("good data 2");
    assert!(
        expect_payload(&mut server, b"good-2", Duration::from_secs(2)),
        "good client's traffic is unaffected by the bad client"
    );
    assert_eq!(server.admitted_peer_count(), 1);
    assert!(server.is_admitted(good_addr));
    assert!(!server.is_admitted(bad_addr));
}

#[test]
fn gate_applies_under_packet_sim() {
    // The gate lives in UdpTransport::poll_recv, so it is transparent
    // under decorators: hello via the inner transport, data via the sim.
    let mut server = gated_server(SECRET);
    let server_addr = addr(&server);
    let cfg = SimConfig {
        one_way_delay_ms: 0,
        jitter_ms: 0,
        loss_percent: 0.0,
    };
    let mut sim_client = PacketSim::new(client(Some(SECRET)), cfg, 99);
    let client_addr = sim_client.local_addr().expect("sim client addr");

    sim_client
        .inner_mut()
        .send_hello(server_addr)
        .expect("send hello via inner");
    assert!(wait_until(&mut server, Duration::from_secs(2), |s| s
        .is_admitted(client_addr)));

    sim_client
        .send(server_addr, PacketKind::Unreliable, b"via-sim")
        .expect("sim send");
    sim_client.advance_time(0);
    let deadline = Instant::now() + Duration::from_secs(2);
    let mut delivered = false;
    while Instant::now() < deadline {
        let _ = sim_client.poll_recv(0); // flush outbound when due
        if expect_payload(&mut server, b"via-sim", Duration::from_millis(20)) {
            delivered = true;
            break;
        }
    }
    assert!(delivered, "sim-carried data from admitted client must flow");
}

#[test]
fn session_token_debug_redacts_secret() {
    let secret = "s3cr3t-value-must-not-appear-in-debug";
    let presented = SessionToken::from(secret);
    let dbg = format!("{presented:?}");
    assert_eq!(dbg, "SessionToken(***)");
    assert!(
        !dbg.contains(secret),
        "Debug output must not contain the secret: {dbg}"
    );
    assert!(
        !dbg.contains(&secret[..8]),
        "Debug output must not contain any secret fragment: {dbg}"
    );
}

#[test]
fn session_token_equality_semantics() {
    let secret = "equality-probe-secret";
    let a = SessionToken::from(secret);
    assert_eq!(a, SessionToken::from(secret));
    assert_eq!(a, SessionToken::new(secret.as_bytes().to_vec()));
    assert_eq!(
        a,
        SessionToken::from_str(secret).expect("FromStr is infallible"),
        "FromStr constructor agrees with From"
    );
    assert_eq!(a, SessionToken::from(secret.to_string()));

    // Same length, different content.
    assert_ne!(a, SessionToken::from("equality-probe-secreX"));
    // Prefix/length differences, both directions.
    assert_ne!(a, SessionToken::from("equality-probe"));
    assert_ne!(a, SessionToken::from("equality-probe-secret-longer"));
    assert_ne!(a, SessionToken::new(Vec::new()));

    // matches(): the gate-side comparison against presented bytes.
    assert!(a.matches(secret.as_bytes()));
    assert!(!a.matches(b"equality-probe-secreX"));
    assert!(!a.matches(b"equality-probe"));
    assert!(!a.matches(b""));
    assert!(SessionToken::new(Vec::new()).matches(b""));

    assert!(!a.is_empty());
    assert!(SessionToken::from("").is_empty());
    assert_eq!(a.as_bytes(), secret.as_bytes());
}

#[test]
fn empty_token_rejected_at_transport_construction() {
    let empty_expected = UdpTransport::with_session_and_tokens(
        "127.0.0.1:0",
        SESSION,
        Some(SessionToken::new(Vec::new())),
        None,
    );
    assert!(
        matches!(empty_expected, Err(NetError::EmptySessionToken)),
        "empty expected token must be rejected"
    );

    let empty_client = UdpTransport::with_session_and_tokens(
        "127.0.0.1:0",
        SESSION,
        None,
        Some(SessionToken::from("")),
    );
    assert!(
        matches!(empty_client, Err(NetError::EmptySessionToken)),
        "empty client token must be rejected"
    );

    // Non-empty tokens on either side construct fine (and bind ephemeral).
    let ok = UdpTransport::with_session_and_tokens(
        "127.0.0.1:0",
        SESSION,
        Some(token(SECRET)),
        Some(token(SECRET)),
    )
    .expect("non-empty tokens construct");
    assert_eq!(ok.expected_token(), Some(&token(SECRET)));
    assert_eq!(ok.client_token(), Some(&token(SECRET)));
}

#[test]
fn unknown_envelope_kind_byte_is_typed_error_and_known_kinds_decode() {
    let header = PacketHeader {
        session: SESSION,
        seq: 9,
        ack: 8,
        ack_bits: 0b0101,
    };

    // Old kinds still decode exactly as before, and Hello round-trips.
    for kind in [
        PacketKind::Unreliable,
        PacketKind::Reliable,
        PacketKind::Hello,
    ] {
        let bytes = encode_packet(kind, header, b"payload").expect("encode");
        let (decoded_kind, decoded_header, payload) =
            decode_packet(&bytes).expect("decode known kind");
        assert_eq!(decoded_kind, kind);
        assert_eq!(decoded_header, header);
        assert_eq!(payload, b"payload");
    }
    assert_eq!(PacketKind::Hello.as_u8(), 3);
    assert_eq!(PacketKind::from_u8(3), Some(PacketKind::Hello));

    // Unknown kind bytes (including the unassigned 2) are a typed
    // BadKind error — this is also the graceful path an old peer takes
    // on receiving kind 3, and vice versa. Never a panic.
    for bad in [2u8, 4, 99, u8::MAX] {
        let mut bytes = encode_packet(PacketKind::Unreliable, header, b"x").expect("encode");
        bytes[3] = bad;
        assert!(
            matches!(decode_packet(&bytes), Err(NetError::BadKind(v)) if v == bad),
            "kind byte {bad} must decode as typed BadKind"
        );
        assert_eq!(PacketKind::from_u8(bad), None);
    }
}
