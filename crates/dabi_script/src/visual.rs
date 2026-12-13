//! Visual scripting (v1): a small statement-tree graph compiled to
//! a deterministic Luau chunk for the editor script-attach contract.
//!
//! # Model (v1, deliberately a tree, not a free-form graph)
//!
//! A [`VisualGraph`] is an ordered list of [`VNode`]s. Execution
//! order is source order: the top level is a *linear chain* headed
//! by at most one [`VNode::EventOnStart`] and at most one
//! [`VNode::EventOnUpdate`] marker. Every action node after an
//! event marker belongs to that event's body until the next event
//! marker. [`VNode::Conditional`] wraps nested `then`/`else_`
//! `Vec<VNode>` bodies, [`VNode::Repeat`] wraps a counted-loop
//! body, and [`VNode::RepeatWhile`] wraps a condition-checked body
//! with a hard iteration cap, so the whole graph is a tree of
//! statements — there are no
//! back-edges, no dataflow pins, and no free-form wiring in v1.
//! That restriction is the point of the slice: the emitted Luau is
//! a direct, auditable transcription of the tree, and migrating to
//! a free-form dataflow graph later can reuse the same node and
//! expression types behind a real edge list (tracked as a
//! follow-up, not silently approximated here).
//!
//! # Target contract (the editor entity bridge)
//!
//! [`generate_visual`] emits a chunk defining whichever of the
//! globals `on_start(entity)` / `on_update(entity, dt)` are present
//! in the graph (an absent event omits its function entirely).
//! `entity` is the plain table the editor's wrapper chunk hands to
//! attached scripts: `entity.position = {x, y, z}`,
//! `entity.scale = {x, y, z}`, and `entity.rotation = {x, y, z, w}`
//! (xyzw quaternion order, written fieldwise by
//! [`VNode::SetRotation`] and [`VNode::AddRotation`]). Generated
//! code only mutates fields of the passed table, so it drops into
//! the existing bridge unchanged: the editor (or a test wrapper
//! chunk in the same shape) installs the table, calls the
//! callback, and reads the mutated fields back. `dabi.log` is the
//! logging binding scripts already have in that context, so
//! [`VNode::Log`] compiles to a `dabi.log("…")` call.
//!
//! # Nodes and codegen rules
//!
//! | Node | Emitted Luau | Notes |
//! |---|---|---|
//! | `SetPosition` / `SetScale` | fieldwise `entity.position.x = …` (etc.) | the existing table is mutated field by field, never replaced |
//! | `AddToPosition` | fieldwise `entity.position.x = entity.position.x + …` | once per execution of the node |
//! | `SetRotation` | fieldwise `entity.rotation.x = …` (x/y/z/w) | see the rotation rules below |
//! | `AddRotation` | `_dabi_rotadd_N = _dabi_quat_mul(delta…, entity.rotation.x, …)`, then fieldwise writes from `_dabi_rotadd_N` | relative rotation, world-premultiplied (`q_new = q_delta ⊗ q_current`), renormalised by the helper; see below |
//! | `Log` | `dabi.log("…")` | constant string literal, escaped by codegen |
//! | `Conditional` | `if … then … end` (`else` only when `else_` is non-empty) | condition reads live entity state |
//! | `Repeat` | `for _i = 1, times do … end` | `times >= 1` |
//! | `RepeatWhile` | `local _dabi_rep_N = 0` then `while … and _dabi_rep_N < max do …; _dabi_rep_N = _dabi_rep_N + 1; end` | capped; see below |
//!
//! - **`RepeatWhile` counters.** Each `RepeatWhile` occurrence gets a
//!   counter local named `_dabi_rep_N`, where `N` is assigned in
//!   codegen *emission* order (`on_start` body first, then
//!   `on_update`, regardless of marker order in the chain; within a
//!   body, depth-first source order, an outer node before any nested
//!   one). The `local` declaration sits immediately before the
//!   `while`, so every entry to the node — each `on_update` call,
//!   each outer-loop iteration — resets its own counter to 0. The
//!   counter increments after the body on each iteration and the
//!   `while` condition is re-evaluated per iteration against live
//!   entity state, so a body that mutates the values its condition
//!   reads terminates by the condition, while a body that never
//!   falsifies it still terminates after exactly `max_iterations`
//!   iterations (the cap is enforced by the generated counter, not
//!   by validation).
//! - **Rotation.** [`QuatExpr::Const`] values are normalised in Rust
//!   at codegen time (validation requires finite components and a
//!   non-zero length), so emitted literals are unit quaternions.
//!   [`QuatExpr::EulerDegrees`] angles (degrees) are converted by a
//!   chunk-local helper `_dabi_euler_to_quat(x_deg, y_deg, z_deg)`
//!   composing `q = qz * qy * qx` from half-angles — unit by
//!   construction. The helper is emitted exactly once, iff any
//!   `EulerDegrees` rotation appears anywhere in the graph (nested
//!   included), after the `_dabi_elapsed` local and before both
//!   callbacks; each Euler `SetRotation` statement takes its own
//!   `_dabi_rot_N` temporary (emission-order `N` among Euler nodes)
//!   and copies its fields into `entity.rotation`.
//! - **Relative rotation (`AddRotation`).** [`VNode::AddRotation`]
//!   composes a delta with the *live* `entity.rotation`:
//!   `q_new = q_delta ⊗ q_current` (world/parent-frame
//!   premultiply — the delta is applied after, i.e. outside, the
//!   current rotation, so e.g. a yaw delta spins the entity about
//!   the parent's up axis regardless of its current orientation).
//!   The chunk-local helper `_dabi_quat_mul(ax, ay, az, aw, bx, by,
//!   bz, bw)` computes the Hamilton product `a ⊗ b` in xyzw order
//!   (the glam/`dabi_math` `Quat * Quat` convention), renormalises
//!   the result (dividing by its length, so a non-unit current
//!   rotation left by external edits is pulled back to unit
//!   length), and — if the product's length is zero (only possible
//!   when an input is already degenerate) — returns the *current*
//!   rotation `b` unchanged rather than dividing by zero. The
//!   helper is emitted exactly once iff any `AddRotation` appears
//!   anywhere in the graph (nested bodies included, pre-scanned
//!   like the Euler helper), after the Euler helper and before
//!   both callbacks. Each `AddRotation` statement takes its own
//!   `_dabi_rotadd_N` temporary (emission-order `N` among
//!   `AddRotation` nodes), reads the live `entity.rotation`
//!   fields as the right operand, and writes the result back
//!   fieldwise (table identity preserved, exactly like
//!   `SetRotation`). An Euler delta goes through
//!   `_dabi_euler_to_quat` first (its own `_dabi_rot_N` temporary,
//!   sharing the Euler counter with `SetRotation` Euler nodes);
//!   there is deliberately no separate `AddRotationEulerDegrees`
//!   node kind — [`QuatExpr`] reuse covers Euler deltas through
//!   the [`QuatExpr::EulerDegrees`] variant.
//! - **Depth accounting.** Each conditional (either branch), each
//!   repeat, and each repeat-while adds exactly one nesting level
//!   toward [`MAX_VISUAL_NESTING_DEPTH`].
//!
//! # Time
//!
//! When an `on_update` body exists, the generated chunk opens with
//! `local _dabi_elapsed = 0` and `on_update` accumulates
//! `_dabi_elapsed = _dabi_elapsed + dt` before its body.
//! [`ScalarExpr::Elapsed`] reads that local and [`ScalarExpr::Dt`]
//! reads the parameter; both are rejected outside `on_update` at
//! validation time. The accumulator is a chunk-local upvalue, so
//! it persists across callback calls on one host and resets when
//! the chunk is reloaded. There is no wait/yield node in v1: the
//! callback contract cannot yield across the wrapper-chunk bridge,
//! so timed behaviour is expressed with `Elapsed` comparisons
//! inside conditionals (in either branch) and repeats.
//!
//! # Limits (v1)
//!
//! - Conditional/repeat/repeat-while nesting is capped at
//!   [`MAX_VISUAL_NESTING_DEPTH`] (16); deeper trees fail
//!   validation instead of risking unbounded codegen recursion.
//!   Each conditional (in the `then` or the `else_` branch), each
//!   repeat, and each repeat-while adds one nesting level.
//! - All float constants must be finite (`NaN`/`±∞` are rejected).
//! - [`VNode::Conditional`] has a `then` body and an `else_`
//!   body; an empty `else_` emits no `else` block at all, so a
//!   then-only conditional codegens byte-identically to the
//!   pre-else output. [`VNode::Repeat`] is a bounded counted loop
//!   (`for _i = 1, times do ... end`) requiring `times >= 1` —
//!   zero is rejected rather than emitted as a no-op loop.
//!   [`VNode::RepeatWhile`] is the condition-checked loop, bounded
//!   by a mandatory `max_iterations >= 1` cap enforced in the
//!   generated code (see the codegen rules above).
//! - Relative rotation is supported as [`VNode::AddRotation`]
//!   (world-premultiplied, `q_new = q_delta ⊗ q_current`,
//!   renormalised at runtime by `_dabi_quat_mul` — an externally
//!   edited non-unit current rotation is renormalised as a side
//!   effect, and a degenerate zero-length product keeps the
//!   current rotation; see the codegen rules above). No string
//!   expressions (a log message is a constant), and no
//!   division. Vector×scalar exists as [`Vec3Expr::Scale`], so
//!   `dt`-scaled motion is
//!   `AddToPosition(Scale(delta, Dt))` in `on_update`;
//!   [`VNode::AddToPosition`] otherwise adds its delta once per
//!   execution of the node (per tick at statement level, per
//!   iteration inside a repeat).
//! - The generated code assumes the bridge's entity table shape
//!   (`position`/`scale` tables with numeric `x`/`y`/`z` fields,
//!   `rotation` with numeric `x`/`y`/`z`/`w` fields);
//!   a malformed table fails at Luau runtime inside the host's
//!   usual sandbox/deadline containment, not at codegen time.

use std::fmt::Write as _;

/// Maximum nesting depth accepted by [`VisualGraph::validate`]:
/// each nested conditional (in either branch), repeat body, or
/// repeat-while body adds one level, so a statement directly
/// inside an event body that sits within
/// `MAX_VISUAL_NESTING_DEPTH` wrappers is accepted and one within
/// one more is rejected.
pub const MAX_VISUAL_NESTING_DEPTH: usize = 16;

/// Errors reported by visual-graph validation and codegen.
///
/// This is a dedicated error type rather than a new
/// [`crate::ScriptError`] variant: `ScriptError` is defined by the
/// host/stub modules (duplicated per target profile), while this
/// module is pure codegen with no host behind it — it must also
/// compile on the wasm stub profile. Callers that already hold a
/// `ScriptError` context can render this error with `to_string()`
/// at their boundary (the editor's PIE error surface does exactly
/// that for script failures).
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum VisualScriptError {
    /// The graph is structurally invalid (empty, duplicate or
    /// misplaced event, action outside an event, excessive
    /// nesting, a repeat count of zero) or carries a value the
    /// codegen cannot emit faithfully (non-finite constant,
    /// `dt`/`elapsed` used outside `on_update`). The message
    /// names the problem.
    #[error("visual script: {0}")]
    Invalid(String),
}

fn invalid(message: impl Into<String>) -> VisualScriptError {
    VisualScriptError::Invalid(message.into())
}

/// One component of a 3-vector (position or scale).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Axis {
    /// The `x` component.
    X,
    /// The `y` component.
    Y,
    /// The `z` component.
    Z,
}

impl Axis {
    fn name(self) -> &'static str {
        match self {
            Axis::X => "x",
            Axis::Y => "y",
            Axis::Z => "z",
        }
    }
}

/// A scalar expression over the values available to generated
/// code. The algebra is intentionally tiny and closed:
///
/// - leaves: a finite constant, one component of
///   `entity.position`, the accumulated `elapsed` time, or the
///   current frame's `dt` (the latter two only inside
///   `on_update`);
/// - interior: `Add` and `Mul` only — no division (no
///   divide-by-zero semantics to pin), no comparison (that is
///   [`CondExpr`]'s job), no function calls.
///
/// Codegen fully parenthesises `Add`/`Mul`, so the emitted Luau
/// never depends on operator-precedence reasoning.
#[derive(Clone, Debug, PartialEq)]
pub enum ScalarExpr {
    /// A finite constant (`NaN`/`±∞` fail validation).
    Const(f32),
    /// `entity.position.<axis>` read live at the point of use.
    PositionComponent(Axis),
    /// Seconds accumulated by `on_update` calls so far (the
    /// generated `_dabi_elapsed` local). `on_update` only.
    Elapsed,
    /// The current `on_update` call's `dt` parameter.
    /// `on_update` only.
    Dt,
    /// `left + right`.
    Add(Box<ScalarExpr>, Box<ScalarExpr>),
    /// `left * right`.
    Mul(Box<ScalarExpr>, Box<ScalarExpr>),
}

/// A 3-vector expression over position values.
///
/// - leaves: a finite constant triple, or the live
///   `entity.position` table;
/// - interior: componentwise `Add`, and componentwise scaling by
///   a scalar expression ([`Vec3Expr::Scale`], which is how
///   `dt`-scaled deltas are built).
#[derive(Clone, Debug, PartialEq)]
pub enum Vec3Expr {
    /// A finite constant triple in `[x, y, z]` order
    /// (any non-finite component fails validation).
    Const([f32; 3]),
    /// The live `entity.position` value.
    Position,
    /// Componentwise `left + right`.
    Add(Box<Vec3Expr>, Box<Vec3Expr>),
    /// Componentwise `value * scalar` (emitted fieldwise as
    /// `(component * scalar)` per axis by assignment nodes). The
    /// scalar subtree is validated under the enclosing event
    /// context, so `Scale(…, Dt)` is `on_update`-only.
    Scale {
        /// Vector being scaled.
        value: Box<Vec3Expr>,
        /// Per-component scalar factor.
        scalar: Box<ScalarExpr>,
    },
}

/// A quaternion expression for [`VNode::SetRotation`] and
/// [`VNode::AddRotation`], restricted to two shapes in v1:
///
/// - [`QuatExpr::Const`]: a finite, non-zero `[x, y, z, w]` value,
///   normalised in Rust at codegen time;
/// - [`QuatExpr::EulerDegrees`]: Euler angles in degrees around
///   the x, y, and z axes, converted to a unit quaternion by the
///   generated `_dabi_euler_to_quat` helper (`q = qz * qy * qx`
///   from half-angles; see the module docs).
///
/// There is deliberately no quaternion-from-axis-angle, slerp, or
/// live-rotation-read shape in v1.
#[derive(Clone, Debug, PartialEq)]
pub enum QuatExpr {
    /// A finite quaternion in `[x, y, z, w]` order. All components
    /// must be finite and the length must be non-zero (validation
    /// rejects zero-length and non-finite constants); codegen
    /// emits the normalised value.
    Const([f32; 4]),
    /// Euler angles in degrees: rotation about x by `x`, then y
    /// by `y`, then z by `z` (composed `qz * qy * qx`). Each angle
    /// is a full [`ScalarExpr`], validated under the enclosing
    /// event context (`Dt`/`Elapsed` are `on_update`-only).
    EulerDegrees {
        /// Rotation about the x axis, in degrees.
        x: ScalarExpr,
        /// Rotation about the y axis, in degrees.
        y: ScalarExpr,
        /// Rotation about the z axis, in degrees.
        z: ScalarExpr,
    },
}

impl From<[f32; 4]> for QuatExpr {
    /// A constant quaternion from `[x, y, z, w]` components
    /// (same value as [`QuatExpr::Const`]).
    fn from(components: [f32; 4]) -> Self {
        Self::Const(components)
    }
}

impl From<(ScalarExpr, ScalarExpr, ScalarExpr)> for QuatExpr {
    /// Euler angles in degrees from `(x, y, z)` scalar expressions
    /// (same value as [`QuatExpr::EulerDegrees`]).
    fn from(angles: (ScalarExpr, ScalarExpr, ScalarExpr)) -> Self {
        Self::EulerDegrees {
            x: angles.0,
            y: angles.1,
            z: angles.2,
        }
    }
}

/// A boolean condition over scalar expressions. v1 has exactly
/// one comparison shape; more (equality, conjunction, …) are
/// follow-ups that add variants here without touching [`VNode`].
#[derive(Clone, Debug, PartialEq)]
pub enum CondExpr {
    /// `left > right`.
    Greater {
        /// Left-hand scalar.
        left: ScalarExpr,
        /// Right-hand scalar.
        right: ScalarExpr,
    },
}

/// One node of a [`VisualGraph`]: an event marker, an action, a
/// conditional wrapping nested statement lists, a counted repeat
/// wrapping a statement list, or a capped condition-checked
/// repeat-while wrapping a statement list.
///
/// Event markers (`EventOnStart`/`EventOnUpdate`) are only legal
/// at the top level, at most once each; they head the linear
/// chain of following statements until the next marker. Actions
/// before the first marker are rejected, as are markers anywhere
/// inside a [`VNode::Conditional`] (`then` or `else_`),
/// [`VNode::Repeat`], or [`VNode::RepeatWhile`] body — events are
/// only accepted as top-level chain heads.
#[derive(Clone, Debug, PartialEq)]
pub enum VNode {
    /// Head of the `on_start(entity)` body (top level, at most
    /// one). All following action nodes belong to it until an
    /// `EventOnUpdate` marker.
    EventOnStart,
    /// Head of the `on_update(entity, dt)` body (top level, at
    /// most one). All following action nodes belong to it until
    /// an `EventOnStart` marker (or the end of the graph).
    EventOnUpdate,
    /// Assign `entity.position` componentwise from `value`
    /// (the existing position table is mutated field by field,
    /// never replaced).
    SetPosition {
        /// New position value.
        value: Vec3Expr,
    },
    /// Add `delta` to `entity.position` componentwise, once per
    /// execution of this node (per iteration inside a repeat).
    AddToPosition {
        /// Per-invocation delta.
        delta: Vec3Expr,
    },
    /// Assign `entity.scale` componentwise from `value`
    /// (fieldwise, like `SetPosition`).
    SetScale {
        /// New scale value.
        value: Vec3Expr,
    },
    /// Assign `entity.rotation` fieldwise (x/y/z/w) from `value`.
    /// Constant quaternions are normalised at codegen; Euler angles
    /// go through the `_dabi_euler_to_quat` helper (see the module
    /// docs). For a relative rotation use [`VNode::AddRotation`].
    SetRotation {
        /// New rotation value.
        value: QuatExpr,
    },
    /// Rotate `entity.rotation` relative to its live value:
    /// `q_new = q_delta ⊗ q_current` (world/parent-frame
    /// premultiply — `q_delta` is applied after/outside the
    /// current rotation), computed by the `_dabi_quat_mul` helper
    /// and renormalised there, then written back fieldwise (the
    /// existing rotation table is mutated field by field, never
    /// replaced). A statement node like `SetRotation`: it adds no
    /// nesting level, events are forbidden inside it (it has no
    /// bodies), and its [`QuatExpr`] delta is validated exactly
    /// like a `SetRotation` value under the enclosing event
    /// context (constant quaternions normalised at codegen; Euler
    /// scalars walked for finite/`Dt`/`Elapsed` rules). There is
    /// deliberately no separate Euler-delta node kind — an Euler
    /// delta is `delta: QuatExpr::EulerDegrees { … }`.
    AddRotation {
        /// Rotation delta, premultiplied onto the live rotation.
        delta: QuatExpr,
    },
    /// Emit `dabi.log(message)` with `message` as a constant
    /// Luau string literal (escaped by the codegen; any Rust
    /// string round-trips through the host log unchanged).
    Log {
        /// Constant log message.
        message: String,
    },
    /// Run the `then` body when `condition` holds, otherwise the
    /// `else_` body. Both are nested statement lists (events are
    /// not allowed inside either); nesting depth of each branch
    /// is capped at [`MAX_VISUAL_NESTING_DEPTH`]. An empty `else_`
    /// omits the `else` block entirely (then-only output is
    /// byte-identical to the pre-else spelling); a non-empty
    /// `else_` emits `else` at the conditional's own indent.
    Conditional {
        /// Guard condition.
        condition: CondExpr,
        /// Statements executed when the condition holds.
        then: Vec<VNode>,
        /// Statements executed when the condition does not hold
        /// (empty = no `else` block is emitted).
        else_: Vec<VNode>,
    },
    /// Run `body` exactly `times` times in sequence (a bounded
    /// counted loop, emitted as `for _i = 1, times do ... end`).
    /// `times` must be at least 1 (zero is rejected at validation
    /// rather than emitted as a no-op loop). The loop variable
    /// `_i` is not readable by any expression in v1; nested
    /// repeats simply shadow it. The body is a nested statement
    /// list (events are not allowed inside) and adds one nesting
    /// level, capped at [`MAX_VISUAL_NESTING_DEPTH`].
    Repeat {
        /// Number of iterations (must be `>= 1`).
        times: u32,
        /// Statements executed on each iteration.
        body: Vec<VNode>,
    },
    /// Run `body` while `condition` holds, re-evaluating the
    /// condition (against live entity state) before every
    /// iteration, for at most `max_iterations` iterations. The cap
    /// is enforced by a generated counter local (`_dabi_rep_N`,
    /// declared immediately before the loop so each entry to this
    /// node resets it), so a body that never falsifies the
    /// condition still terminates at the cap. `max_iterations`
    /// must be at least 1 (zero is rejected at validation).
    /// The body is a nested statement list (events are not allowed
    /// inside), time reads fail or pass validation by enclosing
    /// event exactly as in a repeat body, and the body adds one
    /// nesting level, capped at [`MAX_VISUAL_NESTING_DEPTH`].
    RepeatWhile {
        /// Guard condition, re-evaluated per iteration.
        condition: CondExpr,
        /// Statements executed on each iteration.
        body: Vec<VNode>,
        /// Hard iteration cap (must be `>= 1`).
        max_iterations: u32,
    },
}

/// A visual script: an ordered statement tree (see the module
/// docs). Construct it from a `Vec<VNode>`, then call
/// [`Self::validate`] / [`Self::generate`]; both run the same
/// validation, so an invalid graph can never produce source.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VisualGraph {
    /// Top-level chain: event markers and the action statements
    /// they head, in execution order.
    pub nodes: Vec<VNode>,
}

impl VisualGraph {
    /// Wrap a top-level node chain. Construction never fails —
    /// use [`Self::validate`] (or [`Self::generate`], which
    /// validates first) to reject malformed graphs.
    #[must_use]
    pub fn new(nodes: Vec<VNode>) -> Self {
        Self { nodes }
    }

    /// Check the structural rules of the v1 model:
    ///
    /// - the graph is non-empty and contains at least one event
    ///   marker;
    /// - each event marker appears at most once, at the top
    ///   level only, and every action/conditional/repeat/
    ///   repeat-while node sits under a preceding marker (markers
    ///   inside a conditional branch, repeat body, or repeat-while
    ///   body are rejected);
    /// - conditional/repeat/repeat-while nesting (counting `then`,
    ///   `else_`, and loop bodies alike) is at most
    ///   [`MAX_VISUAL_NESTING_DEPTH`];
    /// - every repeat has `times >= 1` and every repeat-while has
    ///   `max_iterations >= 1`;
    /// - every float constant is finite, and every constant
    ///   quaternion has non-zero length;
    /// - [`ScalarExpr::Dt`] / [`ScalarExpr::Elapsed`] appear only
    ///   inside the `on_update` body (including inside
    ///   [`Vec3Expr::Scale`] scalars, repeat-while conditions, and
    ///   Euler angles of `SetRotation`/`AddRotation` rotations);
    ///   `AddRotation` deltas are validated exactly like
    ///   `SetRotation` values.
    ///
    /// # Errors
    /// Returns [`VisualScriptError::Invalid`] naming the first
    /// violation found (in source order).
    pub fn validate(&self) -> Result<(), VisualScriptError> {
        if self.nodes.is_empty() {
            return Err(invalid(
                "empty visual graph: at least one event node (EventOnStart/EventOnUpdate) is required",
            ));
        }
        let mut seen_start = false;
        let mut seen_update = false;
        // `in_update` of the body currently being headed; `None`
        // before the first event marker.
        let mut current_in_update: Option<bool> = None;
        for node in &self.nodes {
            match node {
                VNode::EventOnStart => {
                    if seen_start {
                        return Err(invalid("duplicate EventOnStart node"));
                    }
                    seen_start = true;
                    current_in_update = Some(false);
                }
                VNode::EventOnUpdate => {
                    if seen_update {
                        return Err(invalid("duplicate EventOnUpdate node"));
                    }
                    seen_update = true;
                    current_in_update = Some(true);
                }
                statement => {
                    let Some(in_update) = current_in_update else {
                        return Err(invalid(
                            "action node before any event node: statements must follow an EventOnStart/EventOnUpdate marker",
                        ));
                    };
                    validate_statement(statement, in_update, 0)?;
                }
            }
        }
        Ok(())
    }

    /// Validate, then emit the Luau chunk for this graph (see
    /// the module docs for the exact rules). Generation is
    /// deterministic: the same graph always yields byte-identical
    /// source, with `on_start` emitted before `on_update`
    /// regardless of marker order in the chain.
    ///
    /// # Errors
    /// Returns [`VisualScriptError::Invalid`] if validation
    /// fails; no partial source is produced.
    pub fn generate(&self) -> Result<String, VisualScriptError> {
        self.validate()?;
        let (start_body, update_body) = split_bodies(&self.nodes);
        let mut out = String::new();
        let mut state = CodegenState::default();
        if update_body.is_some() {
            out.push_str("local _dabi_elapsed = 0\n");
        }
        // Exactly one helper iff any EulerDegrees rotation appears
        // anywhere (pre-scan over the whole chain, nested bodies
        // included); it must precede both callbacks so they capture
        // it as an upvalue.
        if contains_euler_degrees(&self.nodes) {
            out.push_str(EULER_TO_QUAT_LUAU);
        }
        // Same exactly-once rule for the quaternion-multiply
        // helper: emitted iff any AddRotation appears anywhere
        // (nested included), after the Euler helper.
        if contains_add_rotation(&self.nodes) {
            out.push_str(QUAT_MUL_LUAU);
        }
        if let Some(body) = start_body {
            out.push_str("function on_start(entity)\n");
            write_block(&mut out, &mut state, &body, 0);
            out.push_str("end\n");
        }
        if let Some(body) = update_body {
            out.push_str("function on_update(entity, dt)\n");
            out.push_str("    _dabi_elapsed = _dabi_elapsed + dt\n");
            write_block(&mut out, &mut state, &body, 0);
            out.push_str("end\n");
        }
        Ok(out)
    }
}

/// Compile `graph` to a Luau chunk (free-function spelling of
/// [`VisualGraph::generate`] for callers holding a borrowed graph).
///
/// # Errors
/// Returns [`VisualScriptError::Invalid`] if the graph fails
/// validation; no partial source is produced.
pub fn generate_visual(graph: &VisualGraph) -> Result<String, VisualScriptError> {
    graph.generate()
}

/// Partition a validated top-level chain into the `on_start` and
/// `on_update` bodies (references into `nodes`, source order
/// preserved). `None` means the marker is absent. Callers must
/// have validated first: actions before the first marker would
/// otherwise be silently dropped.
fn split_bodies(nodes: &[VNode]) -> (Option<Vec<&VNode>>, Option<Vec<&VNode>>) {
    #[derive(Clone, Copy)]
    enum Active {
        Start,
        Update,
    }
    let mut start: Option<Vec<&VNode>> = None;
    let mut update: Option<Vec<&VNode>> = None;
    let mut active: Option<Active> = None;
    for node in nodes {
        match node {
            VNode::EventOnStart => {
                start = Some(Vec::new());
                active = Some(Active::Start);
            }
            VNode::EventOnUpdate => {
                update = Some(Vec::new());
                active = Some(Active::Update);
            }
            statement => match active {
                Some(Active::Start) => {
                    if let Some(body) = &mut start {
                        body.push(statement);
                    }
                }
                Some(Active::Update) => {
                    if let Some(body) = &mut update {
                        body.push(statement);
                    }
                }
                None => {}
            },
        }
    }
    (start, update)
}

fn validate_statement(
    node: &VNode,
    in_update: bool,
    nesting_depth: usize,
) -> Result<(), VisualScriptError> {
    match node {
        VNode::EventOnStart | VNode::EventOnUpdate => Err(invalid(
            "event nodes are only allowed at the top level of a visual graph",
        )),
        VNode::SetPosition { value } | VNode::SetScale { value } => validate_vec3(value, in_update),
        VNode::AddToPosition { delta } => validate_vec3(delta, in_update),
        VNode::SetRotation { value } => validate_quat(value, in_update),
        VNode::AddRotation { delta } => validate_quat(delta, in_update),
        VNode::Log { .. } => Ok(()),
        VNode::Conditional {
            condition,
            then,
            else_,
        } => {
            let depth = next_depth(nesting_depth)?;
            validate_condition(condition, in_update)?;
            for statement in then {
                validate_statement(statement, in_update, depth)?;
            }
            for statement in else_ {
                validate_statement(statement, in_update, depth)?;
            }
            Ok(())
        }
        VNode::Repeat { times, body } => {
            if *times == 0 {
                return Err(invalid(
                    "repeat times must be at least 1: a counted repeat with zero iterations is rejected",
                ));
            }
            let depth = next_depth(nesting_depth)?;
            for statement in body {
                validate_statement(statement, in_update, depth)?;
            }
            Ok(())
        }
        VNode::RepeatWhile {
            condition,
            body,
            max_iterations,
        } => {
            if *max_iterations == 0 {
                return Err(invalid(
                    "repeat-while max_iterations must be at least 1: a repeat-while with a zero iteration cap is rejected",
                ));
            }
            let depth = next_depth(nesting_depth)?;
            validate_condition(condition, in_update)?;
            for statement in body {
                validate_statement(statement, in_update, depth)?;
            }
            Ok(())
        }
    }
}

/// One more nesting level, or the shared depth-cap error. Every
/// conditional branch, repeat body, and repeat-while body goes
/// through here so depth accounting stays identical for all three.
fn next_depth(nesting_depth: usize) -> Result<usize, VisualScriptError> {
    let depth = nesting_depth + 1;
    if depth > MAX_VISUAL_NESTING_DEPTH {
        Err(invalid(format!(
            "conditional/repeat/repeat-while nesting depth {depth} exceeds the maximum of {MAX_VISUAL_NESTING_DEPTH}"
        )))
    } else {
        Ok(depth)
    }
}

fn validate_condition(condition: &CondExpr, in_update: bool) -> Result<(), VisualScriptError> {
    match condition {
        CondExpr::Greater { left, right } => {
            validate_scalar(left, in_update)?;
            validate_scalar(right, in_update)
        }
    }
}

fn validate_scalar(expr: &ScalarExpr, in_update: bool) -> Result<(), VisualScriptError> {
    match expr {
        ScalarExpr::Const(value) => {
            if value.is_finite() {
                Ok(())
            } else {
                Err(invalid(format!(
                    "non-finite scalar constant {value} in visual graph"
                )))
            }
        }
        ScalarExpr::PositionComponent(_) => Ok(()),
        ScalarExpr::Elapsed => {
            if in_update {
                Ok(())
            } else {
                Err(invalid(
                    "elapsed time is only available inside the on_update body",
                ))
            }
        }
        ScalarExpr::Dt => {
            if in_update {
                Ok(())
            } else {
                Err(invalid("dt is only available inside the on_update body"))
            }
        }
        ScalarExpr::Add(left, right) | ScalarExpr::Mul(left, right) => {
            validate_scalar(left, in_update)?;
            validate_scalar(right, in_update)
        }
    }
}

fn validate_vec3(expr: &Vec3Expr, in_update: bool) -> Result<(), VisualScriptError> {
    match expr {
        Vec3Expr::Const(components) => {
            if components.iter().all(|value| value.is_finite()) {
                Ok(())
            } else {
                Err(invalid(format!(
                    "non-finite vec3 constant {components:?} in visual graph"
                )))
            }
        }
        Vec3Expr::Position => Ok(()),
        Vec3Expr::Add(left, right) => {
            validate_vec3(left, in_update)?;
            validate_vec3(right, in_update)
        }
        Vec3Expr::Scale { value, scalar } => {
            validate_vec3(value, in_update)?;
            // The scalar subtree carries the update-only reads
            // (`Dt`/`Elapsed`), so it is walked under the same
            // event context as every other scalar.
            validate_scalar(scalar, in_update)
        }
    }
}

fn validate_quat(expr: &QuatExpr, in_update: bool) -> Result<(), VisualScriptError> {
    match expr {
        QuatExpr::Const(components) => {
            if !components.iter().all(|value| value.is_finite()) {
                return Err(invalid(format!(
                    "non-finite quaternion constant {components:?} in visual graph"
                )));
            }
            if quat_length(components) == 0.0 {
                return Err(invalid(format!(
                    "zero-length quaternion constant {components:?} in visual graph: a rotation quaternion must have non-zero length"
                )));
            }
            Ok(())
        }
        QuatExpr::EulerDegrees { x, y, z } => {
            validate_scalar(x, in_update)?;
            validate_scalar(y, in_update)?;
            validate_scalar(z, in_update)
        }
    }
}

/// Length of an `[x, y, z, w]` quaternion, computed in `f64` so
/// squaring validated-finite `f32` components cannot overflow to
/// infinity (max length is ~6.8e38 for finite `f32` inputs).
fn quat_length(components: &[f32; 4]) -> f64 {
    components
        .iter()
        .map(|value| f64::from(*value) * f64::from(*value))
        .sum::<f64>()
        .sqrt()
}

/// The unit quaternion nearest `components` (validation has
/// already established finite components and non-zero length).
/// Division is done in `f64` and rounded back to `f32` per
/// component, so extreme-but-finite inputs normalise without
/// intermediate overflow/underflow in `f32` arithmetic. Each
/// quotient lies in `[-1, 1]` by construction, so the narrowing
/// cast only rounds to the nearest `f32` — it cannot overflow.
#[allow(clippy::cast_possible_truncation)]
fn normalized_quat(components: &[f32; 4]) -> [f32; 4] {
    let length = quat_length(components);
    [
        (f64::from(components[0]) / length) as f32,
        (f64::from(components[1]) / length) as f32,
        (f64::from(components[2]) / length) as f32,
        (f64::from(components[3]) / length) as f32,
    ]
}

/// Format a validated-finite `f32` as a Luau number literal via
/// `Display` (shortest round-trip decimal; integer-valued floats
/// print without a fraction, e.g. `2`, which Luau parses fine).
fn luau_number(value: f32) -> String {
    format!("{value}")
}

/// Escape `input` as the contents of a double-quoted Luau string
/// literal (the surrounding quotes are added by the caller).
///
/// Rules: `\"`, `\\`, `\n`, `\r`, `\t` use their short escapes;
/// other C0 controls and DEL use zero-padded 3-digit decimal
/// escapes (`\ddd`, e.g. `\001`), whose fixed width keeps a
/// following digit literal unambiguous; everything else —
/// including non-ASCII text — is emitted raw as UTF-8, which Luau
/// string literals carry byte-for-byte. (Rust's `{:?}` debug
/// escaping is *not* valid Luau: it emits `\u{…}` sequences.)
fn escape_luau_string(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                let _ = write!(out, "\\{:03}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

fn scalar_to_string(expr: &ScalarExpr) -> String {
    match expr {
        ScalarExpr::Const(value) => luau_number(*value),
        ScalarExpr::PositionComponent(axis) => format!("entity.position.{}", axis.name()),
        ScalarExpr::Elapsed => "_dabi_elapsed".to_string(),
        ScalarExpr::Dt => "dt".to_string(),
        ScalarExpr::Add(left, right) => {
            format!("({} + {})", scalar_to_string(left), scalar_to_string(right))
        }
        ScalarExpr::Mul(left, right) => {
            format!("({} * {})", scalar_to_string(left), scalar_to_string(right))
        }
    }
}

fn condition_to_string(condition: &CondExpr) -> String {
    match condition {
        CondExpr::Greater { left, right } => {
            format!("{} > {}", scalar_to_string(left), scalar_to_string(right))
        }
    }
}

/// Render one component of a vec3 expression. `Add` and `Scale`
/// recurse componentwise, fully parenthesised, so assignment
/// lines such as `entity.position.x = entity.position.x + (… + …)`
/// keep the intended grouping.
fn vec3_component_to_string(expr: &Vec3Expr, axis: Axis) -> String {
    match expr {
        Vec3Expr::Const(components) => {
            let index = match axis {
                Axis::X => 0,
                Axis::Y => 1,
                Axis::Z => 2,
            };
            luau_number(components[index])
        }
        Vec3Expr::Position => format!("entity.position.{}", axis.name()),
        Vec3Expr::Add(left, right) => format!(
            "({} + {})",
            vec3_component_to_string(left, axis),
            vec3_component_to_string(right, axis)
        ),
        Vec3Expr::Scale { value, scalar } => format!(
            "({} * {})",
            vec3_component_to_string(value, axis),
            scalar_to_string(scalar)
        ),
    }
}

/// The chunk-local Euler-degrees-to-quaternion helper, emitted
/// exactly once iff any [`QuatExpr::EulerDegrees`] appears in the
/// graph. Composes `q = qz * qy * qx` (rotation about x first,
/// then y, then z) from half-angles — the standard ZYX
/// Euler-to-quaternion form — so the result is unit length by
/// construction. Returned in the bridge's `{x, y, z, w}` field
/// shape.
const EULER_TO_QUAT_LUAU: &str = r"local function _dabi_euler_to_quat(x_deg, y_deg, z_deg)
    local hx = math.rad(x_deg) * 0.5
    local hy = math.rad(y_deg) * 0.5
    local hz = math.rad(z_deg) * 0.5
    local sx = math.sin(hx)
    local cx = math.cos(hx)
    local sy = math.sin(hy)
    local cy = math.cos(hy)
    local sz = math.sin(hz)
    local cz = math.cos(hz)
    return {
        x = sx * cy * cz - cx * sy * sz,
        y = cx * sy * cz + sx * cy * sz,
        z = cx * cy * sz - sx * sy * cz,
        w = cx * cy * cz + sx * sy * sz,
    }
end
";

/// The chunk-local quaternion-multiply helper, emitted exactly
/// once iff any [`VNode::AddRotation`] appears in the graph.
/// Computes the Hamilton product `a ⊗ b` of xyzw quaternions
/// (the glam/`dabi_math` `Quat * Quat` convention: `a` is applied
/// after/outside `b`) and renormalises the result by dividing by
/// its length. If the product's length is zero — only possible
/// when an operand is already degenerate (validated inputs are
/// unit quaternions, whose product is unit) — the *second*
/// operand `b` (the live current rotation at every call site) is
/// returned unchanged instead of dividing by zero.
const QUAT_MUL_LUAU: &str = r"local function _dabi_quat_mul(ax, ay, az, aw, bx, by, bz, bw)
    local x = aw * bx + ax * bw + ay * bz - az * by
    local y = aw * by - ax * bz + ay * bw + az * bx
    local z = aw * bz + ax * by - ay * bx + az * bw
    local w = aw * bw - ax * bx - ay * by - az * bz
    local len = math.sqrt(x * x + y * y + z * z + w * w)
    if len == 0 then
        return { x = bx, y = by, z = bz, w = bw }
    end
    local inv = 1 / len
    return {
        x = x * inv,
        y = y * inv,
        z = z * inv,
        w = w * inv,
    }
end
";

/// Whether any statement in `nodes` (nested bodies included) is a
/// rotation node ([`VNode::SetRotation`] or [`VNode::AddRotation`])
/// with [`QuatExpr::EulerDegrees`]. Drives the exactly-once helper
/// emission in [`VisualGraph::generate`].
fn contains_euler_degrees(nodes: &[VNode]) -> bool {
    nodes.iter().any(|node| match node {
        VNode::SetRotation {
            value: QuatExpr::EulerDegrees { .. },
        }
        | VNode::AddRotation {
            delta: QuatExpr::EulerDegrees { .. },
        } => true,
        VNode::Conditional { then, else_, .. } => {
            contains_euler_degrees(then) || contains_euler_degrees(else_)
        }
        VNode::Repeat { body, .. } | VNode::RepeatWhile { body, .. } => {
            contains_euler_degrees(body)
        }
        _ => false,
    })
}

/// Whether any statement in `nodes` (nested bodies included) is a
/// [`VNode::AddRotation`]. Drives the exactly-once `_dabi_quat_mul`
/// helper emission in [`VisualGraph::generate`].
fn contains_add_rotation(nodes: &[VNode]) -> bool {
    nodes.iter().any(|node| match node {
        VNode::AddRotation { .. } => true,
        VNode::Conditional { then, else_, .. } => {
            contains_add_rotation(then) || contains_add_rotation(else_)
        }
        VNode::Repeat { body, .. } | VNode::RepeatWhile { body, .. } => contains_add_rotation(body),
        _ => false,
    })
}

/// Mutable codegen counters threaded through emission. Both
/// counters advance in emission order (`on_start` body first, then
/// `on_update`; an outer node before its nested nodes), which is
/// what makes the generated names deterministic — see the module
/// docs for the naming rules.
#[derive(Default)]
struct CodegenState {
    /// Next `_dabi_rep_N` suffix for a repeat-while counter.
    rep: usize,
    /// Next `_dabi_rot_N` suffix for an Euler rotation temporary.
    rot: usize,
    /// Next `_dabi_rotadd_N` suffix for an `AddRotation` temporary.
    rotadd: usize,
}

fn push_indent(out: &mut String, depth: usize) {
    // Function-body statements sit at depth 0 -> one level in.
    for _ in 0..=depth {
        out.push_str("    ");
    }
}

/// Emit a statement list at nesting `depth` (0 = directly
/// inside the callback). Assumes the graph validated: event
/// markers never reach this function.
fn write_block(out: &mut String, state: &mut CodegenState, nodes: &[&VNode], depth: usize) {
    for node in nodes {
        write_statement(out, state, node, depth);
    }
}

fn write_statement(out: &mut String, state: &mut CodegenState, node: &VNode, depth: usize) {
    match node {
        VNode::EventOnStart | VNode::EventOnUpdate => {
            // Unreachable: `split_bodies` strips markers and
            // conditional bodies cannot contain them (validated).
        }
        VNode::SetPosition { value } => {
            for axis in [Axis::X, Axis::Y, Axis::Z] {
                push_indent(out, depth);
                let _ = writeln!(
                    out,
                    "entity.position.{} = {}",
                    axis.name(),
                    vec3_component_to_string(value, axis)
                );
            }
        }
        VNode::AddToPosition { delta } => {
            for axis in [Axis::X, Axis::Y, Axis::Z] {
                push_indent(out, depth);
                let _ = writeln!(
                    out,
                    "entity.position.{0} = entity.position.{0} + {1}",
                    axis.name(),
                    vec3_component_to_string(delta, axis)
                );
            }
        }
        VNode::SetScale { value } => {
            for axis in [Axis::X, Axis::Y, Axis::Z] {
                push_indent(out, depth);
                let _ = writeln!(
                    out,
                    "entity.scale.{} = {}",
                    axis.name(),
                    vec3_component_to_string(value, axis)
                );
            }
        }
        VNode::SetRotation { value } => write_set_rotation(out, state, value, depth),
        VNode::AddRotation { delta } => write_add_rotation(out, state, delta, depth),
        VNode::Log { message } => {
            push_indent(out, depth);
            let _ = writeln!(out, "dabi.log(\"{}\")", escape_luau_string(message));
        }
        VNode::Conditional {
            condition,
            then,
            else_,
        } => {
            push_indent(out, depth);
            let _ = writeln!(out, "if {} then", condition_to_string(condition));
            let inner: Vec<&VNode> = then.iter().collect();
            write_block(out, state, &inner, depth + 1);
            if !else_.is_empty() {
                push_indent(out, depth);
                out.push_str("else\n");
                let inner: Vec<&VNode> = else_.iter().collect();
                write_block(out, state, &inner, depth + 1);
            }
            push_indent(out, depth);
            out.push_str("end\n");
        }
        VNode::Repeat { times, body } => {
            push_indent(out, depth);
            let _ = writeln!(out, "for _i = 1, {times} do");
            let inner: Vec<&VNode> = body.iter().collect();
            write_block(out, state, &inner, depth + 1);
            push_indent(out, depth);
            out.push_str("end\n");
        }
        VNode::RepeatWhile {
            condition,
            body,
            max_iterations,
        } => write_repeat_while(out, state, condition, body, *max_iterations, depth),
    }
}

fn write_set_rotation(out: &mut String, state: &mut CodegenState, value: &QuatExpr, depth: usize) {
    match value {
        QuatExpr::Const(components) => {
            let unit = normalized_quat(components);
            for (field, component) in ["x", "y", "z", "w"].iter().zip(unit.iter()) {
                push_indent(out, depth);
                let _ = writeln!(out, "entity.rotation.{field} = {}", luau_number(*component));
            }
        }
        QuatExpr::EulerDegrees { x, y, z } => {
            let index = state.rot;
            state.rot += 1;
            push_indent(out, depth);
            let _ = writeln!(
                out,
                "local _dabi_rot_{index} = _dabi_euler_to_quat({}, {}, {})",
                scalar_to_string(x),
                scalar_to_string(y),
                scalar_to_string(z)
            );
            for field in ["x", "y", "z", "w"] {
                push_indent(out, depth);
                let _ = writeln!(out, "entity.rotation.{field} = _dabi_rot_{index}.{field}");
            }
        }
    }
}

/// Emit an `AddRotation`: `q_new = q_delta ⊗ q_current`, where
/// the live `entity.rotation` fields are read as the right
/// operand at the point of use and the renormalised result is
/// written back fieldwise from a `_dabi_rotadd_N` temporary. An
/// Euler delta first goes through `_dabi_euler_to_quat` into a
/// `_dabi_rot_N` temporary (the shared Euler counter); a constant
/// delta is normalised in Rust and inlined as literals.
fn write_add_rotation(out: &mut String, state: &mut CodegenState, delta: &QuatExpr, depth: usize) {
    let index = state.rotadd;
    state.rotadd += 1;
    let delta_fields = match delta {
        QuatExpr::Const(components) => {
            let unit = normalized_quat(components);
            unit.iter()
                .map(|c| luau_number(*c))
                .collect::<Vec<_>>()
                .join(", ")
        }
        QuatExpr::EulerDegrees { x, y, z } => {
            let euler_index = state.rot;
            state.rot += 1;
            push_indent(out, depth);
            let _ = writeln!(
                out,
                "local _dabi_rot_{euler_index} = _dabi_euler_to_quat({}, {}, {})",
                scalar_to_string(x),
                scalar_to_string(y),
                scalar_to_string(z)
            );
            format!(
                "_dabi_rot_{euler_index}.x, _dabi_rot_{euler_index}.y, \
                 _dabi_rot_{euler_index}.z, _dabi_rot_{euler_index}.w"
            )
        }
    };
    push_indent(out, depth);
    let _ = writeln!(
        out,
        "local _dabi_rotadd_{index} = _dabi_quat_mul({delta_fields}, entity.rotation.x, entity.rotation.y, entity.rotation.z, entity.rotation.w)"
    );
    for field in ["x", "y", "z", "w"] {
        push_indent(out, depth);
        let _ = writeln!(
            out,
            "entity.rotation.{field} = _dabi_rotadd_{index}.{field}"
        );
    }
}

fn write_repeat_while(
    out: &mut String,
    state: &mut CodegenState,
    condition: &CondExpr,
    body: &[VNode],
    max_iterations: u32,
    depth: usize,
) {
    let index = state.rep;
    state.rep += 1;
    push_indent(out, depth);
    let _ = writeln!(out, "local _dabi_rep_{index} = 0");
    push_indent(out, depth);
    let _ = writeln!(
        out,
        "while {} and _dabi_rep_{index} < {max_iterations} do",
        condition_to_string(condition)
    );
    let inner: Vec<&VNode> = body.iter().collect();
    write_block(out, state, &inner, depth + 1);
    push_indent(out, depth + 1);
    let _ = writeln!(out, "_dabi_rep_{index} = _dabi_rep_{index} + 1");
    push_indent(out, depth);
    out.push_str("end\n");
}
