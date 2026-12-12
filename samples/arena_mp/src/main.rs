//! Arena MP sample binary.
//!
//! Modes:
//! * (no args | `sim`) — deterministic headless 8-client simulation
//!   ([`arena_mp::run_simulation`]), virtual time, no sockets.
//! * `server [--addr 127.0.0.1:7777] [--port N] [--ticks N]
//!   [--idle-timeout-ms N] [--token SECRET] [--max-clients N]` —
//!   authoritative server on a real loopback UDP socket, wall-clock
//!   60 Hz, bounded by `--ticks` and the idle timeout (exits cleanly,
//!   never hangs waiting for clients). `--token` gates admission to
//!   endpoints that hello with that shared secret (plaintext gate
//!   only — see the README security note); omitted = open gate.
//!   `--max-clients N` caps distinct admitted payload client ids
//!   (`0` = unlimited, the default); further new ids are rejected
//!   (see `arena_mp::RealServerConfig::max_clients`).
//! * `client [--server 127.0.0.1:7777] [--id N] [--ticks N]
//!   [--token SECRET]` — one real-socket client sending the same
//!   scripted inputs as the headless sim; prints its final predicted
//!   position, the divergence against its last authoritative
//!   snapshot, and the divergence against the in-process reference
//!   sim ([`arena_mp::reference_server_final`]) for the same tick
//!   count. `--token` presents that secret in the admission hello
//!   sent before the first input; omitted = no hello (open servers
//!   only).
//!
//! Exit code 0 on success; 1 with the reason on stderr on failure
//! (including a measured divergence above the headless sim's 0.5 m
//! threshold); 2 on a usage error.

use std::io::Write;
use std::net::SocketAddr;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use dabi_net::SessionToken;

const USAGE: &str = "usage:\n\
  arena_mp [sim]\n\
  arena_mp server [--addr 127.0.0.1:7777] [--port N] [--ticks N] [--idle-timeout-ms N] [--token SECRET] [--max-clients N]\n\
  arena_mp client [--server 127.0.0.1:7777] [--id N] [--ticks N] [--token SECRET]";

enum Mode {
    Sim,
    Help,
    Server {
        addr: String,
        ticks: u32,
        idle_timeout_ms: u64,
        token: Option<SessionToken>,
        max_clients: usize,
    },
    Client {
        server: String,
        id: usize,
        ticks: u32,
        token: Option<SessionToken>,
    },
}

fn parse_u32(flag: &str, value: &str) -> Result<u32, String> {
    value
        .parse::<u32>()
        .map_err(|_| format!("{flag} expects a u32, got {value:?}"))
}

/// Parse a `--token` value. Empty secrets are a usage error (exit 2):
/// `dabi_net` rejects empty tokens at transport construction anyway,
/// and a tokenless hello must never match a gate. The secret itself
/// is never printed.
fn parse_token(value: &str) -> Result<SessionToken, String> {
    if value.is_empty() {
        return Err("--token expects a non-empty secret".to_string());
    }
    Ok(SessionToken::new(value.as_bytes().to_vec()))
}

fn parse_args(args: &[String]) -> Result<Mode, String> {
    let Some(first) = args.first() else {
        return Ok(Mode::Sim);
    };
    match first.as_str() {
        "sim" => {
            if args.len() > 1 {
                return Err(format!(
                    "unexpected arguments after `sim`: {:?}",
                    &args[1..]
                ));
            }
            Ok(Mode::Sim)
        }
        "-h" | "--help" | "help" => Ok(Mode::Help),
        "server" => {
            let mut addr: Option<String> = None;
            let mut port: Option<u16> = None;
            let mut ticks: u32 = arena_mp::TOTAL_STEPS;
            let mut idle_timeout_ms: u64 = 5_000;
            let mut token: Option<SessionToken> = None;
            let mut max_clients: usize = 0;
            let mut i = 1;
            while i < args.len() {
                let flag = args[i].as_str();
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| format!("{flag} needs a value"))?;
                match flag {
                    "--addr" => addr = Some(value.clone()),
                    "--port" => {
                        port = Some(
                            value
                                .parse::<u16>()
                                .map_err(|_| format!("--port expects a u16, got {value:?}"))?,
                        );
                    }
                    "--ticks" => ticks = parse_u32(flag, value)?,
                    "--idle-timeout-ms" => {
                        idle_timeout_ms = value.parse::<u64>().map_err(|_| {
                            format!("--idle-timeout-ms expects a u64, got {value:?}")
                        })?;
                    }
                    "--token" => token = Some(parse_token(value)?),
                    "--max-clients" => {
                        max_clients = value
                            .parse::<usize>()
                            .map_err(|_| format!("--max-clients expects a usize, got {value:?}"))?;
                    }
                    other => return Err(format!("unknown server flag {other:?}")),
                }
                i += 2;
            }
            let addr = match (addr, port) {
                (Some(addr), _) => addr,
                (None, Some(port)) => format!("127.0.0.1:{port}"),
                (None, None) => "127.0.0.1:7777".to_string(),
            };
            Ok(Mode::Server {
                addr,
                ticks,
                idle_timeout_ms,
                token,
                max_clients,
            })
        }
        "client" => {
            let mut server = "127.0.0.1:7777".to_string();
            let mut id: usize = 0;
            let mut ticks: u32 = arena_mp::TOTAL_STEPS;
            let mut token: Option<SessionToken> = None;
            let mut i = 1;
            while i < args.len() {
                let flag = args[i].as_str();
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| format!("{flag} needs a value"))?;
                match flag {
                    "--server" => server.clone_from(value),
                    "--id" => {
                        id = value
                            .parse::<usize>()
                            .map_err(|_| format!("--id expects a usize, got {value:?}"))?;
                    }
                    "--ticks" => ticks = parse_u32(flag, value)?,
                    "--token" => token = Some(parse_token(value)?),
                    other => return Err(format!("unknown client flag {other:?}")),
                }
                i += 2;
            }
            Ok(Mode::Client {
                server,
                id,
                ticks,
                token,
            })
        }
        other => Err(format!("unknown subcommand {other:?}")),
    }
}

fn run_sim_mode() -> Result<(), String> {
    let outcome = arena_mp::run_simulation()?;
    for (index, (client_pos, server_pos)) in outcome
        .client_final
        .iter()
        .zip(outcome.server_final.iter())
        .enumerate()
    {
        let divergence = arena_mp::divergence_meters(*client_pos, *server_pos);
        println!(
            "client {index} final=({:.4}, {:.4}, {:.4}) divergence={divergence:.6} snapshots={}",
            client_pos[0], client_pos[1], client_pos[2], outcome.snapshots_received[index]
        );
    }
    // Integer permille avoids any float ratio rounding here;
    // run_simulation has already rejected a zero baseline.
    let ratio_permille =
        outcome.snapshot_bytes_sent.saturating_mul(1000) / outcome.full_bytes_baseline;
    println!(
        "SIM_OK max_divergence={:.6} steps={} snapshot_bytes_sent={} full_bytes_baseline={} ratio_permille={} decode_errors={}",
        outcome.max_divergence,
        outcome.steps,
        outcome.snapshot_bytes_sent,
        outcome.full_bytes_baseline,
        ratio_permille,
        outcome.decode_errors
    );
    Ok(())
}

fn run_server_mode(
    addr: String,
    ticks: u32,
    idle_timeout_ms: u64,
    token: Option<SessionToken>,
    max_clients: usize,
) -> Result<(), String> {
    let token_gate = token.is_some();
    let config = arena_mp::RealServerConfig {
        bind_addr: addr,
        ticks,
        idle_timeout: Duration::from_millis(idle_timeout_ms),
        expected_clients: 0,
        expected_token: token,
        max_clients,
    };
    let server = arena_mp::UdpArenaServer::bind(config)?;
    let local = server.local_addr()?;
    println!(
        "SERVER_LISTEN addr={local} ticks={ticks} token_gate={} max_clients={max_clients}",
        if token_gate { "on" } else { "off" }
    );
    let _ = std::io::stdout().flush();
    let shutdown = Arc::new(AtomicBool::new(false));
    let outcome = server.run(&shutdown)?;
    for (index, count) in outcome.inputs_received.iter().enumerate() {
        println!(
            "server client {index} inputs_received={count} last_input_tick={:?} snapshots_sent={}",
            outcome.last_input_tick[index], outcome.snapshots_sent[index]
        );
    }
    let ratio_permille = outcome
        .snapshot_bytes_sent
        .saturating_mul(1000)
        .checked_div(outcome.full_bytes_baseline)
        .unwrap_or(0);
    println!(
        "SERVER_OK ticks_run={} clients_seen={} snapshot_bytes_sent={} full_bytes_baseline={} ratio_permille={} dropped_inputs={} rejected_over_cap={} hellos_accepted={} hellos_rejected={} dropped_not_admitted={} admitted_peers={}",
        outcome.ticks_run,
        outcome.clients_seen.len(),
        outcome.snapshot_bytes_sent,
        outcome.full_bytes_baseline,
        ratio_permille,
        outcome.dropped_inputs,
        outcome.rejected_over_cap,
        outcome.hellos_accepted,
        outcome.hellos_rejected,
        outcome.dropped_not_admitted,
        outcome.admitted_peer_count
    );
    Ok(())
}

fn run_client_mode(
    server: &str,
    id: usize,
    ticks: u32,
    token: Option<SessionToken>,
) -> Result<(), String> {
    let server_addr: SocketAddr = server
        .parse()
        .map_err(|e| format!("--server {server:?} is not a socket address: {e}"))?;
    let token_gate = token.is_some();
    let outcome = arena_mp::run_real_client(server_addr, id, ticks, token)?;
    let reference = arena_mp::reference_server_final(ticks)?;
    let reference_pos = reference
        .get(id)
        .copied()
        .ok_or_else(|| format!("reference sim has no player {id}"))?;
    let divergence_vs_reference = arena_mp::divergence_meters(outcome.predicted, reference_pos);
    let (divergence_vs_snapshot, snapshot_text) = match outcome.last_authoritative {
        Some(authoritative) => {
            let divergence = arena_mp::divergence_meters(outcome.predicted, authoritative);
            (divergence, format!("{divergence:.6}"))
        }
        None => (f32::INFINITY, "none".to_string()),
    };
    println!(
        "CLIENT_OK id={} final=({:.4}, {:.4}, {:.4}) inputs_sent={} snapshots_applied={} last_snapshot_tick={} decode_errors={} divergence_vs_last_snapshot={} divergence_vs_reference={:.6} reference_final=({:.4}, {:.4}, {:.4}) token_gate={}",
        outcome.client_id,
        outcome.predicted[0],
        outcome.predicted[1],
        outcome.predicted[2],
        outcome.inputs_sent,
        outcome.snapshots_applied,
        outcome.last_snapshot_tick,
        outcome.decode_errors,
        snapshot_text,
        divergence_vs_reference,
        reference_pos[0],
        reference_pos[1],
        reference_pos[2],
        if token_gate { "on" } else { "off" }
    );
    if divergence_vs_reference > arena_mp::REAL_MAX_DIVERGENCE_M
        || divergence_vs_snapshot > arena_mp::REAL_MAX_DIVERGENCE_M
    {
        return Err(format!(
            "real client divergence too large: vs_reference={divergence_vs_reference:.6} \
             vs_last_snapshot={divergence_vs_snapshot:.6} (threshold {:.3} m)",
            arena_mp::REAL_MAX_DIVERGENCE_M
        ));
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mode = match parse_args(&args) {
        Ok(mode) => mode,
        Err(error) => {
            eprintln!("arena_mp: {error}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    let result = match mode {
        Mode::Help => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Mode::Sim => run_sim_mode(),
        Mode::Server {
            addr,
            ticks,
            idle_timeout_ms,
            token,
            max_clients,
        } => run_server_mode(addr, ticks, idle_timeout_ms, token, max_clients),
        Mode::Client {
            server,
            id,
            ticks,
            token,
        } => run_client_mode(&server, id, ticks, token),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("arena_mp failed: {error}");
            ExitCode::FAILURE
        }
    }
}
