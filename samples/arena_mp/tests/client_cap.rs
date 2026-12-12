//! Real-socket integration test for the server-enforced
//! `max_clients` admission cap (`RealServerConfig::max_clients`):
//! threaded server on an ephemeral loopback UDP port, mirroring the
//! `tests/token_socket.rs` harness. Covers cap enforcement (a third
//! distinct payload client id is rejected after two are admitted),
//! `max_clients = 0` unlimited (three clients flow), config
//! validation (`expected_clients > max_clients` is a bind error),
//! stickiness (an over-cap id keeps being rejected late in the run —
//! no slot freeing/eviction in v1), and layering against the
//! `dabi_net` token gate (token admission runs first inside
//! `poll_recv`; the arena cap then rejects a token-admitted endpoint
//! presenting a new id).
//!
//! Determinism note: admission is first-come-first-served by first
//! input per payload client id, so the over-cap clients are spawned
//! only after a short delay that lets the intended admitted clients'
//! first inputs land; the admitted set is then fixed for the run.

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
const SECRET: &str = "s3cret";
/// Delay before spawning an intended over-cap client, so the
/// admitted clients' first inputs have landed (loopback + thread
/// spawn is milliseconds; 400 ms is generous) while the 120-tick
/// (2 s) server run is still going.
const STAGGER: Duration = Duration::from_millis(400);

fn tok(secret: &str) -> SessionToken {
    SessionToken::from(secret)
}

/// Bind a server on an ephemeral port and spawn its run loop.
fn start_server(
    expected_token: Option<SessionToken>,
    ticks: u32,
    idle_timeout: Duration,
    expected_clients: usize,
    max_clients: usize,
) -> (SocketAddr, Arc<AtomicBool>, JoinHandle<RealServerOutcome>) {
    let config = RealServerConfig {
        bind_addr: "127.0.0.1:0".to_string(),
        ticks,
        idle_timeout,
        expected_clients,
        expected_token,
        max_clients,
    };
    let server = UdpArenaServer::bind(config).expect("bind cap server");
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
/// server's tick bound, as in `token_socket.rs`), then flag shutdown
/// as the safety stop and join the bounded server.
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
        "client_cap client {id}: snapshots_applied={} decode_errors={} \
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
fn cap_enforced_third_client_rejected() {
    let (addr, shutdown, server_handle) = start_server(None, TICKS, Duration::from_secs(5), 2, 2);
    let admitted = vec![
        start_client(addr, 0, TICKS, None),
        start_client(addr, 1, TICKS, None),
    ];
    // Let ids 0 and 1 take both slots before id 2's first input.
    thread::sleep(STAGGER);
    let late = start_client(addr, 2, TICKS, None);
    let mut handles = admitted;
    handles.push(late);
    let (server_outcome, clients) = finish(&shutdown, server_handle, handles);
    let reference = reference_server_final(TICKS).expect("reference sim");
    let (c0, c1, c2) = (&clients[0], &clients[1], &clients[2]);

    eprintln!(
        "client_cap enforced: ticks_run={} inputs_received={:?} clients_seen={:?} \
         rejected_over_cap={} dropped_inputs={} snapshots_sent={:?} \
         c2_snapshots={}",
        server_outcome.ticks_run,
        server_outcome.inputs_received,
        server_outcome.clients_seen,
        server_outcome.rejected_over_cap,
        server_outcome.dropped_inputs,
        server_outcome.snapshots_sent,
        c2.snapshots_applied
    );
    assert_eq!(server_outcome.ticks_run, TICKS);
    // Ids 0 and 1 flow unaffected.
    assert_converged(c0, &server_outcome, &reference);
    assert_converged(c1, &server_outcome, &reference);
    // Id 2 was never admitted: no inputs counted, no peer state, no
    // snapshots sent or applied, and its (still-arriving) inputs are
    // counted as over-cap rejections, not decode drops.
    assert_eq!(server_outcome.inputs_received[2], 0);
    assert!(
        !server_outcome.clients_seen.contains(&2),
        "over-cap client must not be seen: {:?}",
        server_outcome.clients_seen
    );
    assert_eq!(server_outcome.snapshots_sent[2], 0);
    assert_eq!(c2.snapshots_applied, 0);
    assert!(c2.last_authoritative.is_none());
    assert!(
        server_outcome.rejected_over_cap >= 30,
        "rejected_over_cap={} (id 2 kept sending for most of the run)",
        server_outcome.rejected_over_cap
    );
    assert_eq!(server_outcome.dropped_inputs, 0);
}

#[test]
fn cap_zero_unlimited_three_clients_flow() {
    let (addr, shutdown, server_handle) = start_server(None, TICKS, Duration::from_secs(5), 3, 0);
    let clients = vec![
        start_client(addr, 0, TICKS, None),
        start_client(addr, 1, TICKS, None),
        start_client(addr, 2, TICKS, None),
    ];
    let (server_outcome, clients) = finish(&shutdown, server_handle, clients);
    let reference = reference_server_final(TICKS).expect("reference sim");

    eprintln!(
        "client_cap unlimited: ticks_run={} inputs_received={:?} clients_seen={:?} \
         rejected_over_cap={} dropped_inputs={}",
        server_outcome.ticks_run,
        server_outcome.inputs_received,
        server_outcome.clients_seen,
        server_outcome.rejected_over_cap,
        server_outcome.dropped_inputs
    );
    assert_eq!(server_outcome.ticks_run, TICKS);
    assert_eq!(server_outcome.rejected_over_cap, 0);
    assert_eq!(server_outcome.dropped_inputs, 0);
    for client in &clients {
        assert_converged(client, &server_outcome, &reference);
    }
}

#[test]
fn config_validation_expected_gt_max_is_bind_error() {
    fn config(expected_clients: usize, max_clients: usize) -> RealServerConfig {
        RealServerConfig {
            bind_addr: "127.0.0.1:0".to_string(),
            ticks: TICKS,
            idle_timeout: Duration::from_secs(5),
            expected_clients,
            expected_token: None,
            max_clients,
        }
    }

    // expected > max (both > 0): the physics gate counts distinct
    // admitted ids and can never reach `expected`, so bind rejects.
    let Err(err) = UdpArenaServer::bind(config(3, 2)) else {
        panic!("expected_clients=3 > max_clients=2 must be a bind Err");
    };
    eprintln!("client_cap validation: expected=3 max=2 -> Err({err})");
    assert!(
        err.contains("max_clients"),
        "validation error must name max_clients: {err}"
    );

    // expected == max is fine, and max=0 (unlimited) never triggers
    // the check even with a positive expected count.
    let eq_server = UdpArenaServer::bind(config(2, 2)).expect("expected==max must bind");
    let _ = eq_server.local_addr().expect("expected==max local addr");
    drop(eq_server);
    let open_server = UdpArenaServer::bind(config(2, 0)).expect("max=0 unlimited must bind");
    let _ = open_server.local_addr().expect("max=0 local addr");
    drop(open_server);
}

#[test]
fn cap_sticky_over_cap_still_rejected_late() {
    // No eviction/freeing in v1: once the single slot is taken, the
    // over-cap id keeps being rejected for the rest of the server
    // lifetime, including its late-run inputs (it never idles out
    // into a slot, and the admitted client never frees one).
    let (addr, shutdown, server_handle) = start_server(None, TICKS, Duration::from_secs(5), 1, 1);
    let admitted = vec![start_client(addr, 0, TICKS, None)];
    thread::sleep(STAGGER);
    let late = start_client(addr, 1, TICKS, None);
    let mut handles = admitted;
    handles.push(late);
    let (server_outcome, clients) = finish(&shutdown, server_handle, handles);
    let reference = reference_server_final(TICKS).expect("reference sim");
    let (c0, c1) = (&clients[0], &clients[1]);

    eprintln!(
        "client_cap sticky: ticks_run={} inputs_received={:?} clients_seen={:?} \
         rejected_over_cap={} c1_snapshots={} c1_inputs_sent={}",
        server_outcome.ticks_run,
        server_outcome.inputs_received,
        server_outcome.clients_seen,
        server_outcome.rejected_over_cap,
        c1.snapshots_applied,
        c1.inputs_sent
    );
    assert_converged(c0, &server_outcome, &reference);
    assert_eq!(c1.inputs_sent, TICKS, "over-cap client kept sending");
    assert_eq!(server_outcome.inputs_received[1], 0);
    assert!(!server_outcome.clients_seen.contains(&1));
    assert_eq!(c1.snapshots_applied, 0);
    assert!(
        server_outcome.rejected_over_cap >= 30,
        "rejected_over_cap={} (late inputs still rejected, cap is sticky)",
        server_outcome.rejected_over_cap
    );
}

#[test]
fn token_gate_runs_before_cap() {
    // Layering pin: the dabi_net token gate admits endpoints first;
    // only then does the arena cap judge payload client ids. A
    // bad-token client presenting id 0 is rejected by the token gate
    // (and takes no arena slot); a good-token id 0 is admitted; a
    // good-token id 1 is admitted by the token gate (hellos_accepted
    // counts it) but rejected by the arena cap.
    let (addr, shutdown, server_handle) =
        start_server(Some(tok(SECRET)), TICKS, Duration::from_secs(5), 1, 1);
    let bad = start_client(addr, 0, TICKS, Some(tok("wrong")));
    let good0 = start_client(addr, 0, TICKS, Some(tok(SECRET)));
    // Let the good id 0 take the single arena slot before id 1 sends.
    thread::sleep(STAGGER);
    let good1 = start_client(addr, 1, TICKS, Some(tok(SECRET)));
    let (server_outcome, clients) = finish(&shutdown, server_handle, vec![bad, good0, good1]);
    let reference = reference_server_final(TICKS).expect("reference sim");
    let (bad_c, good0_c, good1_c) = (&clients[0], &clients[1], &clients[2]);

    eprintln!(
        "client_cap token-layering: ticks_run={} hellos_accepted={} hellos_rejected={} \
         dropped_not_admitted={} admitted_peers={} inputs_received={:?} \
         clients_seen={:?} rejected_over_cap={} bad_snapshots={} good1_snapshots={}",
        server_outcome.ticks_run,
        server_outcome.hellos_accepted,
        server_outcome.hellos_rejected,
        server_outcome.dropped_not_admitted,
        server_outcome.admitted_peer_count,
        server_outcome.inputs_received,
        server_outcome.clients_seen,
        server_outcome.rejected_over_cap,
        bad_c.snapshots_applied,
        good1_c.snapshots_applied
    );
    // Token layer: bad hello rejected; both good hellos accepted, so
    // two endpoints (id-0 good and id-1 good) are token-admitted.
    assert!(
        server_outcome.hellos_rejected >= 1,
        "bad-token hello must be rejected: hellos_rejected={}",
        server_outcome.hellos_rejected
    );
    assert_eq!(server_outcome.hellos_accepted, 2);
    assert_eq!(server_outcome.admitted_peer_count, 2);
    assert_eq!(bad_c.snapshots_applied, 0);
    // Arena layer: only id 0 was admitted; id 1's inputs (from a
    // token-admitted endpoint) are over-cap rejections.
    assert_converged(good0_c, &server_outcome, &reference);
    assert_eq!(server_outcome.inputs_received[1], 0);
    assert_eq!(server_outcome.clients_seen, vec![0]);
    assert!(
        server_outcome.rejected_over_cap >= 1,
        "rejected_over_cap={}",
        server_outcome.rejected_over_cap
    );
    assert_eq!(good1_c.snapshots_applied, 0);
    assert!(good1_c.last_authoritative.is_none());
}
