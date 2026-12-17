//! Generic client-side prediction and server reconciliation core.
//!
//! This module is world-type agnostic: callers supply the predicted state
//! type `S`, the local command type `C`, a deterministic simulation closure
//! `simulate(&S, &C) -> S`, and a distance/difference closure
//! `difference(&S, &S) -> f32`. No arena or physics types live here.
//!
//! # Model
//!
//! A [`PredictionBuffer`] holds:
//!
//! * the latest locally predicted state `S`;
//! * a FIFO queue of pending local commands ([`PendingCommand`]) with
//!   monotonically increasing sequence numbers (the first
//!   [`PredictionBuffer::apply_local`] call uses seq `0`);
//! * the highest server acknowledgement sequence seen so far
//!   ([`PredictionBuffer::last_ack_seq`]);
//! * a pending-command cap ([`PredictionBuffer::max_pending`]).
//!
//! [`PredictionBuffer::apply_local`] runs `simulate` once from the current
//! predicted state, stores the command in the pending queue, advances the
//! sequence counter, and returns `(seq, predicted_state)`. When the queue is
//! already at the cap it refuses the new command with
//! [`PredictionError::TooManyPending`] and mutates nothing — the caller has
//! predicted too far beyond the server's acknowledgements (for example a
//! dead server or discarded snapshots), and silently dropping the oldest
//! pending command would fabricate an acknowledgement that never happened.
//!
//! [`PredictionBuffer::reconcile`] implements the classic
//! predict-then-replay reconciliation:
//!
//! 1. Every pending command with `seq <= server_ack_seq` is discarded: its
//!    effect is assumed to be subsumed by `server_state` (simple ordering,
//!    no wrap-around handling in v1).
//! 2. The remaining pending commands are replayed in sequence order starting
//!    from `server_state` through the supplied `simulate` closure. Replaying
//!    requires `simulate` to be deterministic: the same state and command
//!    must produce the same next state.
//! 3. The replayed candidate is compared with the previously predicted
//!    latest state via the `difference` closure. If the difference is finite
//!    and `<= epsilon`, the replay is treated as numerics-only noise and the
//!    previous predicted state is kept (`corrected == false`, i.e. the
//!    outcome's state is the old predicted state). Otherwise the replayed
//!    state is adopted (`corrected == true`), snapping the prediction to the
//!    authoritative base plus the replayed pending commands.
//!
//! The outcome ([`ReconcileOutcome`]) reports the resulting state, the number
//! of replayed pending commands, how many pending commands the ack discarded,
//! whether a correction beyond `epsilon` happened, and the pre-threshold
//! difference (`error_before`). `error_before` is always computed, also when
//! the replay was kept or rejected within `epsilon`.
//!
//! Duplicate and older acknowledgements are idempotent: trimming is
//! `seq <= ack`, `last_ack_seq` only moves forward (`max`), and replaying the
//! same remaining queue from the same server state yields the same candidate
//! (hence `corrected == false`, error `0`, and no state change once already
//! reconciled). An acknowledgement newer than every sent command simply
//! clears the whole pending queue; with no pending commands the candidate is
//! `server_state` itself.
//!
//! [`PredictionBuffer::acknowledge`] exposes only the trim/ack-bookkeeping
//! step without replaying or touching the predicted state (useful when a
//! server confirms commands without shipping a snapshot state).
//!
//! # Limits (v1, honest)
//!
//! * Pending commands store only the command itself, not a history of
//!   predicted states per sequence number; reconciliation always replays the
//!   remaining queue from the supplied server state.
//! * Sequence comparison is plain `u32`/`<=`; there is no wrap-around window
//!   (the arena sample runs hundreds of ticks, far from `u32::MAX`).
//! * There is no rollback of remote entities, no entity interpolation or
//!   timestamp smoothing here — this core only governs the local predicted
//!   state and its pending commands.
//! * `epsilon` is a caller responsibility: non-finite errors or negative
//!   `epsilon` always count as corrected (kept/adapted accordingly). Use a
//!   finite non-negative distance threshold.
//! * [`PredictionBuffer::apply_local`] refuses at the cap; the buffer never
//!   evicts unacknowledged commands on its own.

use std::collections::VecDeque;

/// Suggested default pending-command cap for gameplay-rate clients
/// (e.g. 60 Hz with occasional snapshot loss); callers choose their own cap
/// in [`PredictionBuffer::new`].
pub const DEFAULT_MAX_PENDING: usize = 128;

/// Error returned by [`PredictionBuffer`] operations.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PredictionError {
    /// The pending queue already holds `pending` commands and the configured
    /// cap is `cap`; the new local command was refused and nothing changed.
    #[error("prediction buffer full: {pending} pending commands reached cap {cap}")]
    TooManyPending {
        /// Number of pending commands currently stored (equal to `cap`).
        pending: usize,
        /// Configured maximum pending-command count.
        cap: usize,
    },
}

/// One pending locally predicted command stored in a [`PredictionBuffer`].
#[derive(Debug, Clone, PartialEq)]
pub struct PendingCommand<C> {
    /// Monotonically increasing local sequence number (`0` for the first
    /// [`PredictionBuffer::apply_local`] call).
    pub seq: u32,
    /// The local command payload to replay during reconciliation.
    pub command: C,
}

/// Result of [`PredictionBuffer::reconcile`].
#[derive(Debug, Clone, PartialEq)]
pub struct ReconcileOutcome<S> {
    /// Resulting predicted state: the replayed candidate when `corrected`,
    /// otherwise the previously predicted state (kept because the replay
    /// differed by at most `epsilon`, or was already equal).
    pub state: S,
    /// Number of pending commands replayed from the authoritative server
    /// state after trimming acknowledged commands.
    pub replayed: u32,
    /// Number of pending commands discarded because `seq <= server_ack_seq`.
    pub acked: u32,
    /// Whether the replay differed from the previously predicted state by
    /// more than `epsilon` (and was therefore adopted).
    pub corrected: bool,
    /// Difference between the previously predicted state and the replayed
    /// candidate, before applying the `epsilon` threshold.
    pub error_before: f32,
}

/// Predict-then-replay client prediction buffer (see the module docs).
#[derive(Debug, Clone, PartialEq)]
pub struct PredictionBuffer<S, C> {
    state: S,
    pending: VecDeque<PendingCommand<C>>,
    next_seq: u32,
    last_ack_seq: Option<u32>,
    max_pending: usize,
}

impl<S: Clone, C: Clone> PredictionBuffer<S, C> {
    /// Create a buffer seeded at `initial_state` with at most `max_pending`
    /// unacknowledged local commands (a `max_pending` of `0` refuses every
    /// prediction with [`PredictionError::TooManyPending`]).
    pub fn new(initial_state: S, max_pending: usize) -> Self {
        Self {
            state: initial_state,
            pending: VecDeque::new(),
            next_seq: 0,
            last_ack_seq: None,
            max_pending,
        }
    }

    /// Current latest predicted state (authoritative base plus replayed or
    /// locally simulated pending commands).
    pub fn state(&self) -> &S {
        &self.state
    }

    /// Configured maximum number of pending commands.
    pub fn max_pending(&self) -> usize {
        self.max_pending
    }

    /// Number of pending (unacknowledged) local commands.
    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    /// Iterate over pending commands in sequence order.
    pub fn pending(&self) -> impl Iterator<Item = &PendingCommand<C>> {
        self.pending.iter()
    }

    /// Highest server acknowledgement sequence observed so far (`None`
    /// before any reconcile/acknowledge call).
    pub fn last_ack_seq(&self) -> Option<u32> {
        self.last_ack_seq
    }

    /// Locally predict one command from the current state.
    ///
    /// On success returns the assigned sequence number and a clone of the
    /// newly predicted state; the command is appended to the pending queue.
    ///
    /// # Errors
    /// [`PredictionError::TooManyPending`] when the pending queue is at
    /// capacity; the buffer's state, pending queue, and sequence counter are
    /// left untouched in that case.
    pub fn apply_local<F>(
        &mut self,
        command: C,
        simulate: &mut F,
    ) -> Result<(u32, S), PredictionError>
    where
        F: FnMut(&S, &C) -> S,
    {
        let pending = self.pending.len();
        if pending >= self.max_pending {
            return Err(PredictionError::TooManyPending {
                pending,
                cap: self.max_pending,
            });
        }
        let next_state = simulate(&self.state, &command);
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        self.pending.push_back(PendingCommand { seq, command });
        self.state = next_state.clone();
        Ok((seq, next_state))
    }

    /// Discard pending commands with `seq <= ack_seq` without replaying or
    /// touching the predicted state. Returns the number of discarded
    /// commands. `last_ack_seq` advances monotonically (`max`), so duplicate
    /// and older acknowledgements are no-ops.
    pub fn acknowledge(&mut self, ack_seq: u32) -> usize {
        self.trim_through(ack_seq)
    }

    /// Reconcile the predicted state against authoritative `server_state`
    /// acknowledged through `server_ack_seq` (see the module docs for the
    /// exact trim/replay/threshold semantics).
    ///
    /// `simulate` is invoked once per surviving pending command; `difference`
    /// returns the divergence between the old predicted state and the replay
    /// candidate. `epsilon` is the difference threshold at or below which
    /// the old predicted state is kept (`corrected == false`).
    pub fn reconcile<F, D>(
        &mut self,
        server_state: S,
        server_ack_seq: u32,
        epsilon: f32,
        simulate: &mut F,
        difference: D,
    ) -> ReconcileOutcome<S>
    where
        F: FnMut(&S, &C) -> S,
        D: Fn(&S, &S) -> f32,
    {
        let dropped = self.trim_through(server_ack_seq);
        let acked = u32::try_from(dropped).unwrap_or(u32::MAX);

        let previous = self.state.clone();
        let mut replayed_state = server_state;
        let mut replayed: usize = 0;
        for entry in &self.pending {
            replayed_state = simulate(&replayed_state, &entry.command);
            replayed += 1;
        }
        let replayed = u32::try_from(replayed).unwrap_or(u32::MAX);
        let error_before = difference(&previous, &replayed_state);
        let within_threshold = error_before.is_finite() && error_before <= epsilon;
        let corrected = !within_threshold;
        if corrected {
            self.state = replayed_state.clone();
        }
        let state = if corrected { replayed_state } else { previous };
        ReconcileOutcome {
            state,
            replayed,
            acked,
            corrected,
            error_before,
        }
    }

    /// Reset to `state`, clearing all pending commands, the acknowledgement
    /// watermark, and the sequence counter (the next local command gets seq
    /// `0`). The configured `max_pending` is preserved.
    pub fn reset(&mut self, state: S) {
        self.state = state;
        self.pending.clear();
        self.next_seq = 0;
        self.last_ack_seq = None;
    }

    fn trim_through(&mut self, ack_seq: u32) -> usize {
        let mut dropped = 0usize;
        while let Some(front) = self.pending.front() {
            if front.seq <= ack_seq {
                self.pending.pop_front();
                dropped = dropped.saturating_add(1);
            } else {
                break;
            }
        }
        self.last_ack_seq = Some(match self.last_ack_seq {
            Some(previous) => previous.max(ack_seq),
            None => ack_seq,
        });
        dropped
    }
}
