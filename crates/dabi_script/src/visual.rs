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
//! `Vec<VNode>` bodies and [`VNode::Repeat`] wraps a counted-loop
//! body, so the whole graph is a tree of statements — there are no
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
//! attached scripts: `entity.position = {x, y, z}` and
//! `entity.scale = {x, y, z}` (plus `entity.rotation`, which v1
//! never touches — there are no rotation nodes yet). Generated
//! code only mutates fields of the passed table, so it drops into
//! the existing bridge unchanged: the editor (or a test wrapper
//! chunk in the same shape) installs the table, calls the
//! callback, and reads the mutated fields back. `dabi.log` is the
//! logging binding scripts already have in that context, so
//! [`VNode::Log`] compiles to a `dabi.log("…")` call.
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
//! - Conditional/repeat nesting is capped at
//!   [`MAX_VISUAL_NESTING_DEPTH`] (16); deeper trees fail
//!   validation instead of risking unbounded codegen recursion.
//!   Each conditional (in the `then` or the `else_` branch) and
//!   each repeat adds one nesting level.
//! - All float constants must be finite (`NaN`/`±∞` are rejected).
//! - [`VNode::Conditional`] has a `then` body and an `else_`
//!   body; an empty `else_` emits no `else` block at all, so a
//!   then-only conditional codegens byte-identically to the
//!   pre-else output. [`VNode::Repeat`] is a bounded counted loop
//!   (`for _i = 1, times do ... end`) requiring `times >= 1` —
//!   zero is rejected rather than emitted as a no-op loop — and
//!   there is no while-style repeat in v1.
//! - No rotation nodes, no string expressions (a log message is
//!   a constant), no division, and
//!   no vector×scalar node — `dt`-scaled motion must currently be
//!   built from position components in scalar expressions used by
//!   conditionals, while [`VNode::AddToPosition`] adds its delta
//!   once per execution of the node (per tick at statement level,
//!   per iteration inside a repeat; `dt`-independent unless the
//!   delta reads the live position).
//! - The generated code assumes the bridge's entity table shape
//!   (`position`/`scale` tables with numeric `x`/`y`/`z` fields);
//!   a malformed table fails at Luau runtime inside the host's
//!   usual sandbox/deadline containment, not at codegen time.

use std::fmt::Write as _;

/// Maximum nesting depth accepted by [`VisualGraph::validate`]:
/// each nested conditional (in either branch) or repeat body adds
/// one level, so a statement directly inside an event body that
/// sits within `MAX_VISUAL_NESTING_DEPTH` wrappers is accepted and
/// one within one more is rejected.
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
/// - interior: componentwise `Add` only. There is deliberately
///   no scalar multiplication in v1 (see the module docs).
#[derive(Clone, Debug, PartialEq)]
pub enum Vec3Expr {
    /// A finite constant triple in `[x, y, z]` order
    /// (any non-finite component fails validation).
    Const([f32; 3]),
    /// The live `entity.position` value.
    Position,
    /// Componentwise `left + right`.
    Add(Box<Vec3Expr>, Box<Vec3Expr>),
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
/// conditional wrapping nested statement lists, or a counted
/// repeat wrapping a statement list.
///
/// Event markers (`EventOnStart`/`EventOnUpdate`) are only legal
/// at the top level, at most once each; they head the linear
/// chain of following statements until the next marker. Actions
/// before the first marker are rejected, as are markers anywhere
/// inside a [`VNode::Conditional`] (`then` or `else_`) or
/// [`VNode::Repeat`] body — events are only accepted as
/// top-level chain heads.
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
    ///   level only, and every action/conditional/repeat node
    ///   sits under a preceding marker (markers inside a
    ///   conditional branch or repeat body are rejected);
    /// - conditional/repeat nesting (counting `then`, `else_`,
    ///   and repeat bodies alike) is at most
    ///   [`MAX_VISUAL_NESTING_DEPTH`];
    /// - every repeat has `times >= 1`;
    /// - every float constant is finite;
    /// - [`ScalarExpr::Dt`] / [`ScalarExpr::Elapsed`] appear only
    ///   inside the `on_update` body.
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
        if update_body.is_some() {
            out.push_str("local _dabi_elapsed = 0\n");
        }
        if let Some(body) = start_body {
            out.push_str("function on_start(entity)\n");
            write_block(&mut out, &body, 0);
            out.push_str("end\n");
        }
        if let Some(body) = update_body {
            out.push_str("function on_update(entity, dt)\n");
            out.push_str("    _dabi_elapsed = _dabi_elapsed + dt\n");
            write_block(&mut out, &body, 0);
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
        VNode::Log { .. } => Ok(()),
        VNode::Conditional {
            condition,
            then,
            else_,
        } => {
            let depth = nesting_depth + 1;
            if depth > MAX_VISUAL_NESTING_DEPTH {
                return Err(invalid(format!(
                    "conditional/repeat nesting depth {depth} exceeds the maximum of {MAX_VISUAL_NESTING_DEPTH}"
                )));
            }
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
            let depth = nesting_depth + 1;
            if depth > MAX_VISUAL_NESTING_DEPTH {
                return Err(invalid(format!(
                    "conditional/repeat nesting depth {depth} exceeds the maximum of {MAX_VISUAL_NESTING_DEPTH}"
                )));
            }
            for statement in body {
                validate_statement(statement, in_update, depth)?;
            }
            Ok(())
        }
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
    // `in_update` is threaded through for symmetry with scalar
    // validation; vec3 leaves carry no update-only values in v1.
    let _ = in_update;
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
    }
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

/// Render one component of a vec3 expression. `Add` recurses
/// componentwise, fully parenthesised, so assignment lines such
/// as `entity.position.x = entity.position.x + (… + …)` keep the
/// intended grouping.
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
    }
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
fn write_block(out: &mut String, nodes: &[&VNode], depth: usize) {
    for node in nodes {
        write_statement(out, node, depth);
    }
}

fn write_statement(out: &mut String, node: &VNode, depth: usize) {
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
            write_block(out, &inner, depth + 1);
            if !else_.is_empty() {
                push_indent(out, depth);
                out.push_str("else\n");
                let inner: Vec<&VNode> = else_.iter().collect();
                write_block(out, &inner, depth + 1);
            }
            push_indent(out, depth);
            out.push_str("end\n");
        }
        VNode::Repeat { times, body } => {
            push_indent(out, depth);
            let _ = writeln!(out, "for _i = 1, {times} do");
            let inner: Vec<&VNode> = body.iter().collect();
            write_block(out, &inner, depth + 1);
            push_indent(out, depth);
            out.push_str("end\n");
        }
    }
}
