//! Real-socket integration test: authoritative server on a threaded
//! ephemeral loopback UDP port + two scripted clients, ~120 ticks at
//! wall-clock 60 Hz. Asserts both clients' inputs reached the server,
//! both applied snapshots over the delta decode path, and final
//! divergence stays below the headless sim's own threshold
//! (`REAL_MAX_DIVERGENCE_M` = 0.5 m — the measured value is printed
//! with `--nocapture` and on failure). The server exits on its tick
//! bound; threads are joined (no shutdown flag needed, the flag is
//! only the safety stop).

use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::thread;
use std::time::Duration;

use arena_mp::{
    REAL_MAX_DIVERGENCE_M, REST_Y, RealServerConfig, UdpArenaServer, divergence_meters,
    reference_server_final, run_real_client,
};

const TICKS: u32 = 120;

#[test]
#[allow(clippy::too_many_lines)] // one bounded threaded-socket scenario
fn real_udp_two_clients_120_ticks_converge() {
    let config = RealServerConfig {
        bind_addr: "127.0.0.1:0".to_string(),
        ticks: TICKS,
        idle_timeout: Duration::from_secs(5),
        expected_clients: 2,
        expected_token: None,
        max_clients: 0,
    };
    let server = UdpArenaServer::bind(config).expect("bind real server");
    let server_addr = server.local_addr().expect("server local addr");
    let shutdown = Arc::new(AtomicBool::new(false));
    let server_shutdown = Arc::clone(&shutdown);
    let server_handle =
        thread::spawn(move || server.run(&server_shutdown).expect("server run succeeds"));

    let mut client_handles = Vec::new();
    for client_id in [0usize, 1usize] {
        client_handles.push(thread::spawn(move || {
            run_real_client(server_addr, client_id, TICKS, None)
                .unwrap_or_else(|e| panic!("client {client_id} run failed: {e}"))
        }));
    }
    let mut clients = Vec::new();
    for handle in client_handles {
        clients.push(handle.join().expect("client thread panicked"));
    }

    // Server is bounded by its tick count (and idle timeout), so this
    // join always returns; flag it anyway as the safety stop.
    shutdown.store(true, std::sync::atomic::Ordering::SeqCst);
    let server_outcome = server_handle.join().expect("server thread panicked");

    let reference = reference_server_final(TICKS).expect("reference sim");

    eprintln!(
        "real_socket: ticks_run={} inputs_received={:?} last_input_tick={:?} \
         snapshots_sent={:?} dropped_inputs={}",
        server_outcome.ticks_run,
        server_outcome.inputs_received,
        server_outcome.last_input_tick,
        server_outcome.snapshots_sent,
        server_outcome.dropped_inputs
    );

    assert_eq!(
        server_outcome.ticks_run, TICKS,
        "server must run the full bounded tick count"
    );
    for client in &clients {
        let id = client.client_id;
        assert!(
            server_outcome.inputs_received[id] >= u64::from(TICKS - 5),
            "server received only {} inputs from client {id}",
            server_outcome.inputs_received[id]
        );
        // The final client tick can still be in flight when the
        // server exits on its tick bound, so allow a few ticks of
        // end-of-run race (measured: last tick 118–119 of 119).
        assert!(
            server_outcome.last_input_tick[id] >= Some(TICKS - 3),
            "server missed late inputs from client {id}: {:?}",
            server_outcome.last_input_tick[id]
        );
        assert!(
            client.snapshots_applied >= 10,
            "client {id} applied only {} snapshots",
            client.snapshots_applied
        );
        assert_eq!(
            client.inputs_sent, TICKS,
            "client {id} sent {} inputs",
            client.inputs_sent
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

        // Same metric and same threshold as the headless sim:
        // |client predicted after final reconcile - server final|,
        // plus the real server/client against the in-process
        // immediate-input reference for the same tick count.
        let divergence_client_vs_server = divergence_meters(client.predicted, server_final);
        let divergence_client_vs_reference = divergence_meters(client.predicted, reference[id]);
        let divergence_server_vs_reference = divergence_meters(server_final, reference[id]);
        eprintln!(
            "real_socket client {id}: snapshots_applied={} decode_errors={} \
             divergence_client_vs_server={:.6} \
             divergence_client_vs_reference={:.6} \
             divergence_server_vs_reference={:.6} predicted={:?} server_final={:?} reference={:?}",
            client.snapshots_applied,
            client.decode_errors,
            divergence_client_vs_server,
            divergence_client_vs_reference,
            divergence_server_vs_reference,
            client.predicted,
            server_final,
            reference[id]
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
        // server_vs_reference is printed above but not asserted: it
        // additionally contains input-consumption timing (which
        // server tick consumes each packet, vs the reference's
        // immediate same-tick consumption), which is not part of the
        // headless metric. The asserted metrics are the headless one
        // (client vs server) and client vs reference.
        let _ = divergence_server_vs_reference;
    }
}
