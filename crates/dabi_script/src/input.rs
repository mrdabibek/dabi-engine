//! Host-fed input snapshot: the plain-data values behind the
//! `dabi.input_*` bindings (see the crate docs, "Input snapshot (v1)").
//!
//! The snapshot is deliberately *not* a live [`dabi_input::InputState`]:
//! scripts read these values, never devices, so polling a platform
//! input backend from Luau is impossible by construction.

use std::collections::{HashMap, HashSet};

/// A frame-scoped capture of named input actions/axes for scripts.
///
/// The Rust caller builds one per frame (from a live
/// [`dabi_input::InputState`] via [`Self::from_input_state`], or by hand
/// with the `set_*` builders) and hands it to
/// [`crate::ScriptHost::set_input_snapshot`]; `dabi.input_down`,
/// `dabi.input_axis`, and `dabi.input_just_pressed` then read it. The
/// host never expires or mutates the snapshot — a stale snapshot keeps
/// answering until the caller replaces it. That is the documented v1
/// contract: ownership of the per-frame refresh stays with the caller.
///
/// Queries are lenient, mirroring `dabi_input` semantics: an unknown
/// action (never set, or not listed when the snapshot was built) reads
/// `false` for down/just-pressed and `0.0` for axes.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct InputSnapshot {
    down: HashMap<String, bool>,
    axes: HashMap<String, f32>,
    just_pressed: HashSet<String>,
}

impl InputSnapshot {
    /// An empty snapshot: every query reads `false` / `0.0`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Capture the listed actions/axes from a live input state.
    ///
    /// For each name in `actions` this stores `state.is_down(name)` and
    /// whether `state.just_pressed(name)` holds *right now* (i.e. the
    /// caller built the snapshot after feeding this frame's events and
    /// before the next `begin_frame`). For each name in `axes` it
    /// stores `state.axis(name)`. Names unknown to the state follow
    /// `dabi_input`'s lenient-query semantics (`false` / `0.0`), and
    /// actions/axes *not* listed are simply absent — scripts then read
    /// the same defaults for them, so the caller controls exactly
    /// which input surface scripts can see.
    #[must_use]
    pub fn from_input_state(
        state: &dabi_input::InputState,
        actions: &[&str],
        axes: &[&str],
    ) -> Self {
        let mut snapshot = Self::new();
        for &name in actions {
            snapshot.set_down(name, state.is_down(name));
            snapshot.set_just_pressed(name, state.just_pressed(name));
        }
        for &name in axes {
            snapshot.set_axis(name, state.axis(name));
        }
        snapshot
    }

    /// Record whether the named action is currently down.
    pub fn set_down(&mut self, name: &str, down: bool) {
        self.down.insert(name.to_owned(), down);
    }

    /// Record the named axis value. Non-finite values (`NaN`,
    /// `±f32::INFINITY`) are stored as `0.0`: a bogus analog sample
    /// must not propagate into script game logic.
    pub fn set_axis(&mut self, name: &str, value: f32) {
        let value = if value.is_finite() { value } else { 0.0 };
        self.axes.insert(name.to_owned(), value);
    }

    /// Record (or clear) the named action's just-pressed edge for this
    /// snapshot. Edges are whatever the caller captured this frame —
    /// see [`Self::from_input_state`].
    pub fn set_just_pressed(&mut self, name: &str, pressed: bool) {
        if pressed {
            self.just_pressed.insert(name.to_owned());
        } else {
            self.just_pressed.remove(name);
        }
    }

    /// Whether the named action is down in this snapshot. Unknown
    /// names read `false`.
    #[must_use]
    pub fn is_down(&self, name: &str) -> bool {
        self.down.get(name).copied().unwrap_or(false)
    }

    /// The named axis value in this snapshot. Unknown names read `0.0`.
    #[must_use]
    pub fn axis(&self, name: &str) -> f32 {
        self.axes.get(name).copied().unwrap_or(0.0)
    }

    /// Whether the named action was just pressed in this snapshot.
    /// Unknown names read `false`.
    #[must_use]
    pub fn just_pressed(&self, name: &str) -> bool {
        self.just_pressed.contains(name)
    }
}
