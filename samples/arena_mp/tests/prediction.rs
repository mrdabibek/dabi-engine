//! Prediction/reconciliation integration checks for `arena_mp`:
//! (1) the headless 8-client simulation runs its client position update path
//! through `dabi_net::PredictionBuffer` and meets the existing divergence
//! threshold while reporting deterministic replay/correction counts;
//! (2) a local single-client loop with snapshots held back by 2 ticks and a
//! server-side bump verifies replay reconciliation keeps divergence bounded
//! and corrects exactly when the delayed authoritative snapshot arrives.

use dabi_net::PredictionBuffer;

use arena_mp::{
    CLIENT_COUNT, PREDICTION_EPSILON, PREDICTION_MAX_PENDING, PredictionInput,
    REAL_MAX_DIVERGENCE_M, REST_Y, divergence_meters, predict_arena_step, run_simulation,
    scripted_axis,
};

#[test]
fn headless_simulation_prediction_buffer_converges() {
    let outcome = run_simulation().expect("simulation succeeds");
    assert_eq!(outcome.prediction_corrections.len(), CLIENT_COUNT);
    assert_eq!(outcome.prediction_replays.len(), CLIENT_COUNT);
    let total_corrections: usize = outcome.prediction_corrections.iter().sum();
    let total_replays: u64 = outcome.prediction_replays.iter().sum();
    eprintln!(
        "prediction headless: max_divergence={:.6} corrections={:?} total_corrections={} replays={:?} total_replays={}",
        outcome.max_divergence,
        outcome.prediction_corrections,
        total_corrections,
        outcome.prediction_replays,
        total_replays
    );
    assert!(
        outcome.max_divergence < REAL_MAX_DIVERGENCE_M,
        "max_divergence={} exceeds {REAL_MAX_DIVERGENCE_M}",
        outcome.max_divergence
    );
    assert!(outcome.max_divergence.is_finite() && outcome.max_divergence >= 0.0);
    assert!(
        total_replays > 0,
        "expected unacknowledged inputs to be replayed on reconcile"
    );
    // A second call is deterministic in the prediction metrics as well.
    let second = run_simulation().expect("second simulation succeeds");
    assert_eq!(
        outcome.prediction_corrections,
        second.prediction_corrections
    );
    assert_eq!(outcome.prediction_replays, second.prediction_replays);
    assert_eq!(
        outcome.max_divergence.to_bits(),
        second.max_divergence.to_bits()
    );
}

#[test]
#[allow(clippy::too_many_lines)] // one bounded local loop + settle assertions
fn delayed_snapshots_keep_divergence_bounded_and_correct_on_replay() {
    let initial = [0.0f32, REST_Y, 0.0];
    let ticks = 120u32;
    let snapshot_delay = 2u32;
    let bump_tick = 30u32;
    let bump_meters = 0.06f32;

    let mut prediction = PredictionBuffer::new(initial, PREDICTION_MAX_PENDING);
    let mut simulate = predict_arena_step;
    let mut client_predicted = initial;
    let mut server_state = initial;
    let mut history: Vec<[f32; 3]> = Vec::with_capacity(ticks as usize);
    let mut corrections = 0usize;
    let mut replays = 0u64;
    let mut correction_tick: Option<u32> = None;
    let mut max_divergence = 0.0f32;
    let mut divergence_samples = Vec::with_capacity(ticks as usize);

    for tick in 0..ticks {
        let (axis_x, axis_z, _jump) = scripted_axis(0, tick);
        let input = PredictionInput { axis_x, axis_z };
        let (seq, state) = prediction
            .apply_local(input, &mut simulate)
            .expect("prediction buffer below cap");
        assert_eq!(seq, tick, "client prediction seq equals client tick");
        client_predicted = state;

        // Authoritative server applies the same input this tick, then
        // injects one server-only bump the client cannot predict.
        server_state = predict_arena_step(&server_state, &input);
        if tick == bump_tick {
            server_state[0] += bump_meters;
        }
        history.push(server_state);

        // Deliver the snapshot produced `snapshot_delay` ticks ago.
        if let Some(snap_tick) = tick.checked_sub(snapshot_delay) {
            let authoritative = history[snap_tick as usize];
            let outcome = prediction.reconcile(
                authoritative,
                snap_tick,
                PREDICTION_EPSILON,
                &mut simulate,
                |a: &[f32; 3], b: &[f32; 3]| divergence_meters(*a, *b),
            );
            if outcome.corrected {
                corrections += 1;
                if correction_tick.is_none() {
                    correction_tick = Some(tick);
                }
            }
            replays = replays.saturating_add(u64::from(outcome.replayed));
            client_predicted = outcome.state;
        }

        let divergence = divergence_meters(client_predicted, server_state);
        assert!(divergence.is_finite());
        if divergence > max_divergence {
            max_divergence = divergence;
        }
        divergence_samples.push(divergence);
    }

    // Settle: deliver the final two held-back snapshots with no new inputs.
    for extra in 0..snapshot_delay {
        let snap_tick = ticks - snapshot_delay + extra;
        let authoritative = history[snap_tick as usize];
        let outcome = prediction.reconcile(
            authoritative,
            snap_tick,
            PREDICTION_EPSILON,
            &mut simulate,
            |a: &[f32; 3], b: &[f32; 3]| divergence_meters(*a, *b),
        );
        if outcome.corrected {
            corrections += 1;
        }
        replays = replays.saturating_add(u64::from(outcome.replayed));
        client_predicted = outcome.state;
    }
    let final_divergence = divergence_meters(client_predicted, server_state);
    eprintln!(
        "prediction delayed-snapshot loop: ticks={ticks} delay={snapshot_delay} \
         max_divergence={max_divergence:.6} final_divergence={final_divergence:.8} \
         corrections={corrections} correction_tick={correction_tick:?} replays={replays}"
    );

    assert!(
        max_divergence < REAL_MAX_DIVERGENCE_M,
        "max divergence {max_divergence} exceeds threshold {REAL_MAX_DIVERGENCE_M}"
    );
    assert!(
        (max_divergence - bump_meters).abs() < 1e-4,
        "expected noise-free 2-tick delayed prediction to diverge only by the bump \
         ({bump_meters}), measured {max_divergence}"
    );
    assert_eq!(corrections, 1, "only the delayed bump snapshot corrects");
    assert_eq!(
        correction_tick,
        Some(bump_tick + snapshot_delay),
        "correction lands when the bumped snapshot arrives"
    );
    assert_eq!(
        replays,
        u64::from(2 * (ticks - snapshot_delay) + 1),
        "the loop replays two unacknowledged commands per delayed snapshot; \
         settle replays the final remaining command once"
    );
    assert!(
        final_divergence <= 1e-6,
        "final divergence {final_divergence}"
    );
    assert_eq!(prediction.pending_count(), 0);
    assert_eq!(prediction.last_ack_seq(), Some(ticks - 1));
    // Divergence outside the two ticks where the unknown bump is in flight is
    // numerical zero; smooth prediction stays below the threshold throughout.
    for (tick, divergence) in divergence_samples.iter().enumerate() {
        let tick_u32 = u32::try_from(tick).expect("tick fits u32");
        if tick_u32 == bump_tick || tick_u32 == bump_tick + 1 {
            continue;
        }
        assert!(
            *divergence <= 1e-6,
            "tick {tick_u32} divergence {divergence} should be zero"
        );
    }
}
