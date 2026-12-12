//! Real-socket integration test for the opt-in shared-secret admission
//! gate (`dabi_net::SessionToken`): threaded server on an ephemeral
//! loopback UDP port, mirroring `tests/real_socket.rs` harness patterns.
//! Covers a matching token (flow + convergence below the headless 0.5 m
//! threshold), a wrong token and a tokenless client against a gated
//! server (nothing admitted, no snapshots), a token client against an
//! open server (compat), and one good + one bad client concurrently
//! (isolation). Every server is bounded by its tick count or idle
//! timeout, threads are joined, and transports drop at thread end —
//! no leaked sockets or running servers.

use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use arena_mp::{
    REAL_MAX_DIVERGENCE_M, REST_Y, RealServerConfig, RealServerOutcome, UdpArenaServer,
    divergence_meters, reference_server_final, run_real_client,
};
use dabi_net::SessionToken;

const TICKS: u32 = 120;
const SHORT_TICKS: u32 = 60;
const SECRET: &str = "s3cret";

fn tok(secret: &str) -> SessionToken {
    SessionToken::from(secret)
}

/// Bind a server on an ephemeral port and spawn its run loop.
fn start_server(
    expected_token: Option<SessionToken>,
    ticks: u32,
    idle_timeout: Duration,
    expected_clients: usize,
) -> (SocketAddr, Arc<AtomicBool>, JoinHandle<RealServerOutcome>) {
    let config = RealServerConfig {
        bind_addr: "127.0.0.1:0".to_string(),
        ticks,
        idle_timeout,
        expected_clients,
        expected_token,
        max_clients: 0,
    };
    let server = UdpArenaServer::bind(config).expect("bind token server");
    let addr = server.local_addr().expect("server local addr");
    let shutdown = Arc::new(AtomicBool::new(false));
    let server_shutdown = Arc::clone(&shutdown);
    let handle = thread::spawn(move || server.run(&server_shutdown).expect("server run succeeds"));
    (addr, shutdown, handle)
}

/// Spawn one real client thread.
fn start_client(
    server_addr: SocketAddr,
    client_id: usize,
    ticks: u32,
    client_token: Option<SessionToken>,
) -> JoinHandle<arena_mp::RealClientOutcome> {
    thread::spawn(move || {
        run_real_client(server_addr, client_id, ticks, client_token)
            .unwrap_or_else(|e| panic!("client {client_id} run failed: {e}"))
    })
}

/// Join clients first (their settle drain keeps this from racing the
/// server's tick bound, as in `real_socket.rs`), then flag shutdown as
/// the safety stop and join the bounded server.
fn finish(
    shutdown: &Arc<AtomicBool>,
    server_handle: JoinHandle<RealServerOutcome>,
    clients: Vec<JoinHandle<arena_mp::RealClientOutcome>>,
) -> (RealServerOutcome, Vec<arena_mp::RealClientOutcome>) {
    let mut outcomes = Vec::new();
    for handle in clients {
        outcomes.push(handle.join().expect("client thread panicked"));
    }
    shutdown.store(true, std::sync::atomic::Ordering::SeqCst);
    let server_outcome = server_handle.join().expect("server thread panicked");
    (server_outcome, outcomes)
}

fn assert_converged(
    client: &arena_mp::RealClientOutcome,
    server_outcome: &RealServerOutcome,
    reference: &[[f32; 3]],
) {
    let id = client.client_id;
    assert!(
        server_outcome.inputs_received[id] >= u64::from(TICKS - 5),
        "server received only {} inputs from client {id}",
        server_outcome.inputs_received[id]
    );
    assert!(
        client.snapshots_applied >= 10,
        "client {id} applied only {} snapshots",
        client.snapshots_applied
    );
    assert_eq!(
        client.decode_errors, 0,
        "client {id} decode errors on lossless loopback"
    );
    assert!(
        client.last_authoritative.is_some(),
        "client {id} never applied a snapshot"
    );
    let server_final = server_outcome.server_final[id];
    assert!(
        (server_final[1] - REST_Y).abs() <= 0.06,
        "player {id} not grounded: y={}",
        server_final[1]
    );
    let divergence_client_vs_server = divergence_meters(client.predicted, server_final);
    let divergence_client_vs_reference = divergence_meters(client.predicted, reference[id]);
    eprintln!(
        "token_socket client {id}: snapshots_applied={} decode_errors={} \
         divergence_client_vs_server={divergence_client_vs_server:.6} \
         divergence_client_vs_reference={divergence_client_vs_reference:.6}",
        client.snapshots_applied, client.decode_errors
    );
    assert!(
        divergence_client_vs_server < REAL_MAX_DIVERGENCE_M,
        "client {id} divergence vs server {divergence_client_vs_server} \
         exceeds headless threshold {REAL_MAX_DIVERGENCE_M}"
    );
    assert!(
        divergence_client_vs_reference < REAL_MAX_DIVERGENCE_M,
        "client {id} divergence vs reference {divergence_client_vs_reference} \
         exceeds headless threshold {REAL_MAX_DIVERGENCE_M}"
    );
}

#[test]
fn matching_token_two_clients_converge() {
    let (addr, shutdown, server_handle) =
        start_server(Some(tok(SECRET)), TICKS, Duration::from_secs(5), 2);
    let clients = vec![
        start_client(addr, 0, TICKS, Some(tok(SECRET))),
        start_client(addr, 1, TICKS, Some(tok(SECRET))),
    ];
    let (server_outcome, clients) = finish(&shutdown, server_handle, clients);
    let reference = reference_server_final(TICKS).expect("reference sim");

    eprintln!(
        "token_socket matching: ticks_run={} hellos_accepted={} hellos_rejected={} \
         dropped_not_admitted={} admitted_peers={} inputs_received={:?}",
        server_outcome.ticks_run,
        server_outcome.hellos_accepted,
        server_outcome.hellos_rejected,
        server_outcome.dropped_not_admitted,
        server_outcome.admitted_peer_count,
        server_outcome.inputs_received
    );
    assert_eq!(server_outcome.ticks_run, TICKS);
    assert!(
        server_outcome.hellos_accepted >= 2,
        "hellos_accepted={}",
        server_outcome.hellos_accepted
    );
    assert_eq!(server_outcome.hellos_rejected, 0);
    assert_eq!(server_outcome.dropped_not_admitted, 0);
    assert_eq!(server_outcome.admitted_peer_count, 2);
    for client in &clients {
        assert_converged(client, &server_outcome, &reference);
    }
}

#[test]
fn wrong_token_client_gets_nothing() {
    // Short idle timeout bounds the server: the bad client is never
    // admitted, so no arena input ever arrives to refresh it.
    let (addr, shutdown, server_handle) = start_server(
        Some(tok(SECRET)),
        SHORT_TICKS,
        Duration::from_millis(1_500),
        1,
    );
    let clients = vec![start_client(addr, 0, SHORT_TICKS, Some(tok("wrong")))];
    let (server_outcome, clients) = finish(&shutdown, server_handle, clients);
    let client = &clients[0];

    eprintln!(
        "token_socket wrong: ticks_run={} hellos_accepted={} hellos_rejected={} \
         dropped_not_admitted={} inputs_received={:?} client_snapshots={}",
        server_outcome.ticks_run,
        server_outcome.hellos_accepted,
        server_outcome.hellos_rejected,
        server_outcome.dropped_not_admitted,
        server_outcome.inputs_received,
        client.snapshots_applied
    );
    assert_eq!(server_outcome.inputs_received[0], 0);
    assert!(
        !server_outcome.clients_seen.contains(&0),
        "bad client must not be seen: {:?}",
        server_outcome.clients_seen
    );
    assert_eq!(client.snapshots_applied, 0);
    assert!(client.last_authoritative.is_none());
    assert_eq!(server_outcome.hellos_accepted, 0);
    assert!(
        server_outcome.hellos_rejected >= 1,
        "hellos_rejected={}",
        server_outcome.hellos_rejected
    );
    assert!(
        server_outcome.dropped_not_admitted >= 1,
        "dropped_not_admitted={}",
        server_outcome.dropped_not_admitted
    );
}

#[test]
fn tokenless_client_vs_gated_server_gets_nothing() {
    let (addr, shutdown, server_handle) = start_server(
        Some(tok(SECRET)),
        SHORT_TICKS,
        Duration::from_millis(1_500),
        1,
    );
    // No token: the client sends no hello at all (pre-token behaviour),
    // so the gate drops every input as not admitted.
    let clients = vec![start_client(addr, 0, SHORT_TICKS, None)];
    let (server_outcome, clients) = finish(&shutdown, server_handle, clients);
    let client = &clients[0];

    eprintln!(
        "token_socket tokenless-vs-gated: ticks_run={} hellos_accepted={} \
         hellos_rejected={} dropped_not_admitted={} inputs_received={:?} client_snapshots={}",
        server_outcome.ticks_run,
        server_outcome.hellos_accepted,
        server_outcome.hellos_rejected,
        server_outcome.dropped_not_admitted,
        server_outcome.inputs_received,
        client.snapshots_applied
    );
    assert_eq!(server_outcome.inputs_received[0], 0);
    assert!(!server_outcome.clients_seen.contains(&0));
    assert_eq!(client.snapshots_applied, 0);
    assert!(client.last_authoritative.is_none());
    assert_eq!(server_outcome.hellos_accepted, 0);
    assert_eq!(server_outcome.hellos_rejected, 0, "no hello was sent");
    assert!(
        server_outcome.dropped_not_admitted >= 1,
        "dropped_not_admitted={}",
        server_outcome.dropped_not_admitted
    );
}

#[test]
fn token_client_vs_open_server_flows() {
    let (addr, shutdown, server_handle) = start_server(None, TICKS, Duration::from_secs(5), 1);
    let clients = vec![start_client(addr, 0, TICKS, Some(tok(SECRET)))];
    let (server_outcome, clients) = finish(&shutdown, server_handle, clients);
    let reference = reference_server_final(TICKS).expect("reference sim");

    eprintln!(
        "token_socket token-vs-open: ticks_run={} hellos_accepted={} hellos_rejected={} \
         dropped_not_admitted={} admitted_peers={} inputs_received={:?}",
        server_outcome.ticks_run,
        server_outcome.hellos_accepted,
        server_outcome.hellos_rejected,
        server_outcome.dropped_not_admitted,
        server_outcome.admitted_peer_count,
        server_outcome.inputs_received
    );
    assert_eq!(server_outcome.ticks_run, TICKS);
    assert!(
        server_outcome.hellos_accepted >= 1,
        "open gate accepts any hello: hellos_accepted={}",
        server_outcome.hellos_accepted
    );
    assert_eq!(server_outcome.hellos_rejected, 0);
    assert_eq!(server_outcome.dropped_not_admitted, 0);
    assert_converged(&clients[0], &server_outcome, &reference);
}

#[test]
fn isolation_good_and_bad_clients_concurrently() {
    let (addr, shutdown, server_handle) =
        start_server(Some(tok(SECRET)), TICKS, Duration::from_secs(5), 1);
    let clients = vec![
        start_client(addr, 0, TICKS, Some(tok(SECRET))),
        start_client(addr, 1, TICKS, Some(tok("wrong"))),
    ];
    let (server_outcome, clients) = finish(&shutdown, server_handle, clients);
    let reference = reference_server_final(TICKS).expect("reference sim");
    let (good, bad) = (&clients[0], &clients[1]);

    eprintln!(
        "token_socket isolation: ticks_run={} hellos_accepted={} hellos_rejected={} \
         dropped_not_admitted={} admitted_peers={} inputs_received={:?} \
         good_snapshots={} bad_snapshots={}",
        server_outcome.ticks_run,
        server_outcome.hellos_accepted,
        server_outcome.hellos_rejected,
        server_outcome.dropped_not_admitted,
        server_outcome.admitted_peer_count,
        server_outcome.inputs_received,
        good.snapshots_applied,
        bad.snapshots_applied
    );
    // Good client flows end to end.
    assert_converged(good, &server_outcome, &reference);
    // Bad client never gets in.
    assert_eq!(server_outcome.inputs_received[1], 0);
    assert!(
        !server_outcome.clients_seen.contains(&1),
        "bad client must not be seen: {:?}",
        server_outcome.clients_seen
    );
    assert_eq!(bad.snapshots_applied, 0);
    assert!(bad.last_authoritative.is_none());
    assert!(
        server_outcome.hellos_accepted >= 1,
        "hellos_accepted={}",
        server_outcome.hellos_accepted
    );
    assert!(
        server_outcome.hellos_rejected >= 1,
        "hellos_rejected={}",
        server_outcome.hellos_rejected
    );
    assert!(
        server_outcome.dropped_not_admitted >= 1,
        "dropped_not_admitted={}",
        server_outcome.dropped_not_admitted
    );
}
