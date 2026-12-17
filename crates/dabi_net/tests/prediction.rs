//! Integration tests for the generic prediction/reconciliation core in
//! `dabi_net::prediction`. Uses a tiny deterministic 2D kinematic model
//! (`pos += vel * dt`) so replay determinism is exact and independent of any
//! sample-world types.

use dabi_net::prediction::DEFAULT_MAX_PENDING;
use dabi_net::{PredictionBuffer, PredictionError, ReconcileOutcome};

const DT: f32 = 1.0 / 60.0;
const EPSILON: f32 = 1.0e-3;

#[derive(Debug, Clone, Copy, PartialEq)]
struct Pos {
    x: f32,
    y: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Input {
    vx: f32,
    vy: f32,
}

#[allow(clippy::trivially_copy_pass_by_ref)] // matches the prediction closure signatures
fn step(state: &Pos, input: &Input) -> Pos {
    Pos {
        x: state.x + input.vx * DT,
        y: state.y + input.vy * DT,
    }
}

#[allow(clippy::trivially_copy_pass_by_ref)] // matches the prediction closure signatures
fn distance(a: &Pos, b: &Pos) -> f32 {
    let dx = a.x - b.x;
    let dy = a.y - b.y;
    (dx * dx + dy * dy).sqrt()
}

fn scripted_inputs(count: u32) -> Vec<Input> {
    (0..count)
        .map(|i| {
            if i < count / 2 {
                Input { vx: 3.0, vy: 0.0 }
            } else {
                Input { vx: 0.0, vy: -2.0 }
            }
        })
        .collect()
}

fn seq_of(i: usize) -> u32 {
    u32::try_from(i).expect("test index fits u32")
}

/// (a) No lag: server state equals the predicted state, all pending commands
/// are acknowledged -> no correction, pending cleared, state == server.
#[test]
fn no_lag_ack_all_keeps_prediction_and_clears_pending() {
    let initial = Pos { x: 0.0, y: 0.0 };
    let inputs = scripted_inputs(6);
    let mut prediction = PredictionBuffer::new(initial, 16);
    let mut server = initial;
    let mut simulated = initial;
    let mut simulate = step;

    for (i, input) in inputs.iter().enumerate() {
        let (seq, predicted) = prediction
            .apply_local(*input, &mut simulate)
            .expect("below cap");
        assert_eq!(seq, seq_of(i));
        simulated = step(&simulated, input);
        assert_eq!(predicted, simulated);
        assert_eq!(prediction.pending_count(), i + 1);
        server = step(&server, input);
    }
    assert_eq!(*prediction.state(), simulated);
    assert_eq!(server, simulated);

    let last_seq = seq_of(inputs.len() - 1);
    let outcome = prediction.reconcile(server, last_seq, EPSILON, &mut simulate, distance);
    assert!(!outcome.corrected);
    assert_eq!(outcome.replayed, 0);
    assert_eq!(outcome.acked, seq_of(inputs.len()));
    assert!(
        outcome.error_before.abs() <= EPSILON,
        "error_before={}",
        outcome.error_before
    );
    assert_eq!(outcome.state, simulated);
    assert_eq!(prediction.pending_count(), 0);
    assert_eq!(prediction.last_ack_seq(), Some(last_seq));
    assert_eq!(*prediction.state(), simulated);
}

/// (b) Packet loss: 10 commands predicted, server processed only the first
/// five (seqs 0..=4, ack 4) and its authoritative state diverged (wall bump).
/// Reconcile replays the five pending commands from the server state.
#[test]
fn packet_loss_reconcile_replays_pending_from_authoritative() {
    let initial = Pos { x: 0.0, y: 0.0 };
    let inputs = scripted_inputs(10);
    let mut prediction = PredictionBuffer::new(initial, 32);
    let mut simulate = step;
    for input in &inputs {
        prediction
            .apply_local(*input, &mut simulate)
            .expect("apply");
    }
    let old_predicted = *prediction.state();

    // Server processed seqs 0..=4, then a wall bump shifted its state.
    let mut server_state = initial;
    for input in &inputs[..5] {
        server_state = step(&server_state, input);
    }
    server_state.x += 0.5;
    let ack = 4u32;

    let outcome = prediction.reconcile(server_state, ack, EPSILON, &mut simulate, distance);
    assert!(outcome.corrected);
    assert!(outcome.error_before > EPSILON);
    assert_eq!(outcome.acked, 5);
    assert_eq!(outcome.replayed, 5);
    assert_eq!(prediction.pending_count(), 5);
    assert_eq!(prediction.last_ack_seq(), Some(ack));

    // Pending queue now holds exactly seqs 5..=9.
    let remaining: Vec<u32> = prediction.pending().map(|entry| entry.seq).collect();
    assert_eq!(remaining, vec![5, 6, 7, 8, 9]);

    // Manual replay from server_state through the five pending inputs.
    let mut expected = server_state;
    for input in &inputs[5..] {
        expected = step(&expected, input);
    }
    assert_eq!(outcome.state, expected);
    assert_eq!(*prediction.state(), expected);
    assert_ne!(expected, old_predicted);
}

/// (c) Ack newer than every sent command clears all pending; with equal
/// state the old prediction is kept (corrected false), with differing state
/// the server state is adopted.
#[test]
fn ack_beyond_sent_clears_pending_and_respects_state_equality() {
    let initial = Pos { x: 1.0, y: 2.0 };
    let inputs = scripted_inputs(3);
    let mut simulate = step;

    let mut equal_buffer = PredictionBuffer::new(initial, 8);
    for input in &inputs {
        equal_buffer
            .apply_local(*input, &mut simulate)
            .expect("apply");
    }
    let predicted = *equal_buffer.state();
    let outcome = equal_buffer.reconcile(predicted, 999, EPSILON, &mut simulate, distance);
    assert!(!outcome.corrected);
    assert_eq!(outcome.replayed, 0);
    assert_eq!(outcome.acked, 3);
    assert_eq!(outcome.state, predicted);
    assert_eq!(equal_buffer.pending_count(), 0);
    assert_eq!(equal_buffer.last_ack_seq(), Some(999));
    assert_eq!(*equal_buffer.state(), predicted);
    // Sequence counter continues after the cleared queue.
    let (next_seq, _) = equal_buffer
        .apply_local(Input { vx: 1.0, vy: 0.0 }, &mut simulate)
        .expect("apply after ack");
    assert_eq!(next_seq, 3);

    let mut different_buffer = PredictionBuffer::new(initial, 8);
    for input in &inputs {
        different_buffer
            .apply_local(*input, &mut simulate)
            .expect("apply");
    }
    let authoritative = Pos {
        x: predicted.x + 1.0,
        y: predicted.y,
    };
    let outcome = different_buffer.reconcile(authoritative, 999, EPSILON, &mut simulate, distance);
    assert!(outcome.corrected);
    assert_eq!(outcome.replayed, 0);
    assert_eq!(outcome.acked, 3);
    assert_eq!(outcome.state, authoritative);
    assert_eq!(different_buffer.pending_count(), 0);
    assert_eq!(*different_buffer.state(), authoritative);
}

/// (d) Duplicate and older out-of-order acks are idempotent.
#[test]
fn duplicate_and_out_of_order_acks_are_idempotent() {
    let initial = Pos { x: 0.0, y: 0.0 };
    let inputs = scripted_inputs(10);
    let mut prediction = PredictionBuffer::new(initial, 32);
    let mut simulate = step;
    for input in &inputs {
        prediction
            .apply_local(*input, &mut simulate)
            .expect("apply");
    }

    // Authoritative state for first five commands (seqs 0..=4), perturbed.
    let mut server_state = initial;
    for input in &inputs[..5] {
        server_state = step(&server_state, input);
    }
    server_state.y += 0.25;

    let first: ReconcileOutcome<Pos> =
        prediction.reconcile(server_state, 4, EPSILON, &mut simulate, distance);
    assert!(first.corrected);
    assert_eq!(first.replayed, 5);
    assert_eq!(first.acked, 5);
    assert_eq!(prediction.pending_count(), 5);
    let state_after_first = *prediction.state();
    assert_eq!(state_after_first, first.state);

    // Duplicate ack + same authoritative state: replay matches the current
    // prediction already, so no correction and no pending change.
    let duplicate = prediction.reconcile(server_state, 4, EPSILON, &mut simulate, distance);
    assert!(!duplicate.corrected);
    assert_eq!(duplicate.replayed, 5);
    assert_eq!(duplicate.acked, 0);
    assert!(duplicate.error_before.abs() <= EPSILON);
    assert_eq!(prediction.pending_count(), 5);
    assert_eq!(prediction.last_ack_seq(), Some(4));
    assert_eq!(*prediction.state(), state_after_first);

    // Older ack (2) after a newer one (4): pending queue unaffected, watermark
    // stays at the maximum (4), replay candidate equal -> no correction.
    let older = prediction.reconcile(server_state, 2, EPSILON, &mut simulate, distance);
    assert!(!older.corrected);
    assert_eq!(older.acked, 0);
    assert_eq!(older.replayed, 5);
    assert_eq!(prediction.pending_count(), 5);
    assert_eq!(prediction.last_ack_seq(), Some(4));
    assert_eq!(*prediction.state(), state_after_first);

    // acknowledge() mirrors the same idempotence without replaying.
    assert_eq!(prediction.acknowledge(2), 0);
    assert_eq!(prediction.acknowledge(4), 0);
    assert_eq!(prediction.last_ack_seq(), Some(4));
    assert_eq!(prediction.acknowledge(9), 5);
    assert_eq!(prediction.pending_count(), 0);
    assert_eq!(prediction.last_ack_seq(), Some(9));
    assert_eq!(prediction.acknowledge(9), 0);
}

/// (e) Pending cap: a prediction beyond the cap is refused with
/// `TooManyPending` without mutating state, pending queue, sequence counter,
/// or invoking the simulation closure.
#[test]
fn pending_cap_refuses_prediction_without_mutation() {
    let initial = Pos { x: 0.0, y: 0.0 };
    let inputs = scripted_inputs(5);
    let calls = std::cell::Cell::new(0u32);
    let mut counting = |state: &Pos, input: &Input| {
        calls.set(calls.get() + 1);
        step(state, input)
    };
    let mut prediction = PredictionBuffer::new(initial, 3);

    for (i, input) in inputs.iter().take(3).enumerate() {
        let (seq, _) = prediction
            .apply_local(*input, &mut counting)
            .expect("below cap");
        assert_eq!(seq, seq_of(i));
    }
    assert_eq!(calls.get(), 3);
    assert_eq!(prediction.max_pending(), 3);
    let state_before = *prediction.state();

    let error = prediction
        .apply_local(inputs[3], &mut counting)
        .expect_err("fourth prediction must be refused");
    assert_eq!(
        error,
        PredictionError::TooManyPending { pending: 3, cap: 3 }
    );
    assert_eq!(calls.get(), 3, "refused command must not run simulate");
    assert_eq!(*prediction.state(), state_before);
    assert_eq!(prediction.pending_count(), 3);
    let seqs: Vec<u32> = prediction.pending().map(|entry| entry.seq).collect();
    assert_eq!(seqs, vec![0, 1, 2]);

    // Freeing two slots lets the next prediction through with the next seq
    // (3, not 4): the refused attempt did not advance the sequence counter.
    assert_eq!(prediction.acknowledge(1), 2);
    assert_eq!(prediction.pending_count(), 1);
    let (seq, _) = prediction
        .apply_local(inputs[3], &mut counting)
        .expect("after acknowledge");
    assert_eq!(seq, 3);
    assert_eq!(calls.get(), 4);

    // Zero capacity refuses every prediction cleanly.
    let mut zero = PredictionBuffer::new(initial, 0);
    assert_eq!(
        zero.apply_local(inputs[0], &mut counting)
            .expect_err("zero cap refuses"),
        PredictionError::TooManyPending { pending: 0, cap: 0 }
    );
    assert_eq!(calls.get(), 4);
    assert_eq!(zero.max_pending(), 0);
    assert_eq!(DEFAULT_MAX_PENDING, 128);
    assert_eq!(
        PredictionBuffer::<Pos, Input>::new(initial, DEFAULT_MAX_PENDING).max_pending(),
        DEFAULT_MAX_PENDING
    );
}

/// (f) Determinism: identical initial state/inputs/server updates produce
/// identical per-tick states and reconcile outcomes.
#[test]
fn deterministic_repeated_runs_identical() {
    let initial = Pos { x: 2.0, y: -1.0 };
    let inputs = scripted_inputs(30);

    let run = |inputs: &[Input]| -> Vec<(Pos, ReconcileOutcome<Pos>)> {
        let mut simulate = |state: &Pos, input: &Input| step(state, input);
        let mut prediction = PredictionBuffer::new(initial, 32);
        let mut trace = Vec::new();
        let mut server_state = initial;
        let mut server_next = 0usize;
        for (i, input) in inputs.iter().enumerate() {
            let (_, predicted) = prediction
                .apply_local(*input, &mut simulate)
                .expect("apply");
            if i >= 2 && i % 3 == 0 {
                // Server lags the client by two commands; every ninth
                // acknowledged command injects a deterministic perturbation.
                let ack_count = i + 1 - 2;
                while server_next < ack_count {
                    server_state = step(&server_state, &inputs[server_next]);
                    server_next += 1;
                }
                if ack_count % 12 == 8 {
                    server_state.y += 0.1;
                }
                let ack = seq_of(server_next - 1);
                let outcome =
                    prediction.reconcile(server_state, ack, EPSILON, &mut simulate, distance);
                trace.push((predicted, outcome));
            }
        }
        trace
    };

    let first = run(&inputs);
    let second = run(&inputs);
    assert!(
        first.iter().any(|(_, outcome)| outcome.corrected),
        "expected at least one deterministic correction"
    );
    assert_eq!(first, second);
}

/// (g) Difference threshold epsilon: a small numeric difference at/below
/// epsilon keeps the previous prediction (`corrected == false`), a larger
/// difference adopts the replayed state (`corrected == true`).
#[test]
fn epsilon_threshold_keeps_predicted_on_noise_and_corrects_beyond() {
    let initial = Pos { x: 0.0, y: 0.0 };
    let inputs = scripted_inputs(4);
    let mut simulate = step;

    let mut prediction = PredictionBuffer::new(initial, 8);
    for input in &inputs {
        prediction
            .apply_local(*input, &mut simulate)
            .expect("apply");
    }
    let previous = *prediction.state();
    let last_seq = seq_of(inputs.len() - 1);

    // Tiny offset (< epsilon): keep the previous predicted state.
    let noisy_server = Pos {
        x: previous.x + 1.0e-5,
        y: previous.y,
    };
    let kept = prediction.reconcile(noisy_server, last_seq, EPSILON, &mut simulate, distance);
    assert!(!kept.corrected);
    assert!(kept.error_before > 0.0 && kept.error_before <= EPSILON);
    assert_eq!(kept.state, previous);
    assert_eq!(*prediction.state(), previous);
    assert_eq!(kept.replayed, 0);
    assert_eq!(kept.acked, 4);

    // Larger offset (> epsilon): adopt the replayed candidate (here no
    // pending commands, so the candidate is the server state itself).
    let shifted_server = Pos {
        x: previous.x + 0.05,
        y: previous.y,
    };
    let snapped = prediction.reconcile(shifted_server, last_seq, EPSILON, &mut simulate, distance);
    assert!(snapped.corrected);
    assert!(snapped.error_before > EPSILON);
    assert_eq!(snapped.state, shifted_server);
    assert_eq!(*prediction.state(), shifted_server);

    // Threshold also applies to the replayed tail: replay difference <=
    // epsilon keeps the prediction; > epsilon adopts the replayed state.
    let mut tail = PredictionBuffer::new(initial, 8);
    for input in &inputs {
        tail.apply_local(*input, &mut simulate).expect("apply");
    }
    let old_tail_predicted = *tail.state();
    let mut authoritative_base = initial;
    authoritative_base = step(&authoritative_base, &inputs[0]);
    authoritative_base = step(&authoritative_base, &inputs[1]);
    let noisy_base = Pos {
        x: authoritative_base.x + 1.0e-5,
        y: authoritative_base.y,
    };
    let tail_kept = tail.reconcile(noisy_base, 1, EPSILON, &mut simulate, distance);
    assert_eq!(tail_kept.replayed, 2);
    assert_eq!(tail_kept.acked, 2);
    assert!(!tail_kept.corrected);
    assert!(tail_kept.error_before > 0.0 && tail_kept.error_before <= EPSILON);
    assert_eq!(tail_kept.state, old_tail_predicted);

    let shifted_base = Pos {
        x: authoritative_base.x + 0.05,
        y: authoritative_base.y,
    };
    let tail_snapped = tail.reconcile(shifted_base, 1, EPSILON, &mut simulate, distance);
    assert_eq!(tail_snapped.replayed, 2);
    assert!(tail_snapped.corrected);
    assert!(tail_snapped.error_before > EPSILON);
    let mut expected = shifted_base;
    expected = step(&expected, &inputs[2]);
    expected = step(&expected, &inputs[3]);
    assert_eq!(tail_snapped.state, expected);
    assert_eq!(*tail.state(), expected);
}

/// `reset` clears pending commands, ack watermark, and sequence numbering
/// while preserving the configured cap.
#[test]
fn reset_clears_pending_ack_and_sequence() {
    let initial = Pos { x: 0.0, y: 0.0 };
    let inputs = scripted_inputs(3);
    let mut simulate = step;
    let mut prediction = PredictionBuffer::new(initial, 5);
    for input in &inputs {
        prediction
            .apply_local(*input, &mut simulate)
            .expect("apply");
    }
    assert_eq!(prediction.acknowledge(1), 2);
    assert_eq!(prediction.last_ack_seq(), Some(1));
    let fresh = Pos { x: 9.0, y: -3.0 };
    prediction.reset(fresh);
    assert_eq!(*prediction.state(), fresh);
    assert_eq!(prediction.pending_count(), 0);
    assert_eq!(prediction.last_ack_seq(), None);
    assert_eq!(prediction.max_pending(), 5);
    let (seq, state) = prediction
        .apply_local(Input { vx: 1.0, vy: 0.0 }, &mut simulate)
        .expect("apply after reset");
    assert_eq!(seq, 0);
    assert_eq!(state, step(&fresh, &Input { vx: 1.0, vy: 0.0 }));
    assert_eq!(prediction.pending_count(), 1);
}
