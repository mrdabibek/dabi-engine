//! Arena MP sample binary: run the deterministic 8-client authoritative
//! simulation (`arena_mp::run_simulation`) headlessly and print the
//! measured outcome. No GUI, no real sockets, no sleeps — virtual time
//! only (see `lib.rs`).
//!
//! Exit code 0 and a final `SIM_OK ...` line on success; exit code 1
//! with the failure reason on stderr otherwise.

fn main() {
    match arena_mp::run_simulation() {
        Ok(outcome) => {
            for (index, (client_pos, server_pos)) in outcome
                .client_final
                .iter()
                .zip(outcome.server_final.iter())
                .enumerate()
            {
                let divergence = ((client_pos[0] - server_pos[0]).powi(2)
                    + (client_pos[1] - server_pos[1]).powi(2)
                    + (client_pos[2] - server_pos[2]).powi(2))
                .sqrt();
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
        }
        Err(error) => {
            eprintln!("arena_mp simulation failed: {error}");
            std::process::exit(1);
        }
    }
}
