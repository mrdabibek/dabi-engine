//! Tick-based behaviour trees over a [`Blackboard`].
//!
//! A tree is built once from boxed nodes ([`Sequence`], [`Selector`],
//! [`Parallel`], [`Inverter`], [`Repeat`], and leaf nodes) and then ticked
//! once per frame with [`BtNode::tick`]. Ticking is deterministic and
//! single-threaded: nodes read and write the [`Blackboard`] and the
//! caller-supplied [`BtContext`], and no wall clock, global randomness, or
//! hidden state is involved. The same tree, blackboard contents, and `dt`
//! sequence always produce the same [`Status`] sequence.
//!
//! Boxed trait objects ([`Box<dyn BtNode>`]) are the v1 composition
//! mechanism: building a tree allocates one box per node, and each tick
//! dispatches through the vtable. Trees are normally built once and ticked
//! for the lifetime of an agent, so that trade-off buys heterogeneous
//! trees (mixed composites, decorators, and leaves) without generics
//! plumbing at every composition site.
//!
//! # Semantics
//!
//! | Node | Tick rule | Memory / reset rule |
//! | --- | --- | --- |
//! | [`Sequence`] | Tick children in order starting at the remembered index. `Success` advances to the next child in the same tick; `Failure` fails the sequence; `Running` stops the tick. | Memoryful: a `Running` child is resumed next tick and earlier children are not re-ticked. On `Success`/`Failure` the sequence resets itself and all children before returning. |
//! | [`Selector`] | Mirror of [`Sequence`]: `Failure` advances, `Success` succeeds, `Running` stops. | Memoryful, with the same reset-on-terminal rule. |
//! | [`Parallel`] | Tick every child that has not already succeeded in this activation, in child order — including children after one that failed this frame. | Per-child status is remembered: succeeded children are not re-ticked while siblings run. `Failure` if any child failed, else `Success` iff all succeeded (vacuously true when empty), else `Running`. Resets on terminal. |
//! | [`Inverter`] | `Success` becomes `Failure` and vice versa; `Running` passes through. | Stateless. Resets its child when it returns a terminal status. |
//! | [`Repeat`] | Re-ticks its child within the same tick after each child `Success` (resetting the child per success) until the success count is reached or the child fails. | A child `Running` propagates and resets the success streak to zero. At most [`REPEAT_MAX_ITERATIONS_PER_TICK`] child ticks happen per [`Repeat::tick`] call; hitting the cap returns `Running` with the streak preserved (see the type docs). Resets on terminal. |
//! | [`ConditionNode`] | `Success` when the closure returns `true`, else `Failure`. Never `Running`. | Stateless. |
//! | [`ActionNode`] | Whatever the closure returns. | Stateless adapter; closure-captured state is the caller's responsibility. |
//! | [`SeekGoal`] | Steering-seek the blackboard position/velocity toward a fixed target. | `Success` (and zero velocity) inside the arrival radius, `Running` while moving, `Failure` on missing or non-finite blackboard state. |
//! | [`DistanceLessThan`] | `Success` iff the blackboard position is strictly closer than `max_distance` to a fixed target. | `Failure` on missing/invalid state or when not strictly inside the distance. |
//!
//! Two consequences of memoryful composites are worth stating plainly:
//!
//! * A condition before a `Running` child is **not** re-evaluated while
//!   that child keeps running. Actions that must react to a lapsed
//!   precondition should return `Failure` themselves (as the guard
//!   scenario in the integration tests does).
//! * [`BtNode::reset`] restores node cursors/streaks and propagates to
//!   children, but it never clears the [`Blackboard`]: blackboard values
//!   are agent state that survives tree resets.
//!
//! # Non-goals (v1 follow-ups)
//!
//! No behaviour-tree asset serialization or visual editor, no additional
//! [`Parallel`] policies (success-on-one and friends), no cooldown or
//! other time-based decorators, no memoryless composite variants, and no
//! ECS integration. Each is a follow-up slice, not stubbed behaviour.
//!
//! # Example
//!
//! ```
//! use dabi_game_ai::{ActionNode, Blackboard, BtContext, BtNode, Sequence, Status};
//!
//! // One action that needs two ticks: it counts its own ticks in the
//! // blackboard and succeeds on the second.
//! let step = ActionNode::new(|bb: &mut Blackboard, _ctx: &BtContext| {
//!     let ticks = bb.get_int("steps").unwrap_or(0) + 1;
//!     bb.set_int("steps", ticks);
//!     if ticks >= 2 {
//!         Status::Success
//!     } else {
//!         Status::Running
//!     }
//! });
//! let mut tree = Sequence::new(vec![Box::new(step)]);
//! let mut bb = Blackboard::new();
//! let mut ctx = BtContext::new(0.1);
//!
//! assert_eq!(tree.tick(&mut bb, &mut ctx), Status::Running);
//! assert_eq!(tree.tick(&mut bb, &mut ctx), Status::Success);
//! assert_eq!(bb.get_int("steps"), Some(2));
//! ```

use crate::{Steering, is_finite_vec};
use dabi_math::Vec3;
use std::collections::BTreeMap;

/// Maximum number of child ticks one [`Repeat::tick`] call may perform
/// before returning [`Status::Running`] to bound the work done in a frame.
///
/// Without the cap, a `Repeat::forever` around an instantly-succeeding
/// child would loop forever inside a single tick. The cap preserves the
/// success streak, so a finite [`Repeat`] with a limit above the cap still
/// completes across several ticks.
pub const REPEAT_MAX_ITERATIONS_PER_TICK: usize = 64;

/// Outcome of one [`BtNode::tick`] call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// The node finished its work successfully this activation.
    Success,
    /// The node finished its work unsuccessfully this activation.
    Failure,
    /// The node needs more ticks; its parent must resume it next tick.
    Running,
}

/// One typed value stored in a [`Blackboard`].
///
/// There is no implicit conversion between variants: a getter for a
/// different variant returns `None` (see [`Blackboard::get_bool`]).
#[derive(Clone, Debug, PartialEq)]
pub enum BbValue {
    /// A boolean flag.
    Bool(bool),
    /// A 64-bit integer (counters, indices, ids).
    Int(i64),
    /// A 32-bit float (distances, timers advanced by hand).
    Float(f32),
    /// A position/velocity vector in world space.
    Vec3(Vec3),
}

/// A typed-lite key/value store shared by every node in a tree tick.
///
/// Keys are owned strings; values are [`BbValue`]s. The store is
/// deliberately minimal: there is no type safety beyond the per-getter
/// rule that a mismatched variant reads as `None`, and no change
/// notification — nodes observe values by reading them on their tick.
///
/// A `BTreeMap` backs the store so iteration order (if a caller ever adds
/// one) and memory behaviour stay deterministic; v1 exposes no iteration
/// API. Resetting a tree never clears the blackboard.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Blackboard {
    values: BTreeMap<String, BbValue>,
}

impl Blackboard {
    /// Creates an empty blackboard.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The raw value under `key`, if present.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&BbValue> {
        self.values.get(key)
    }

    /// The [`BbValue::Bool`] under `key`, or `None` when the key is
    /// missing **or holds a different variant**.
    #[must_use]
    pub fn get_bool(&self, key: &str) -> Option<bool> {
        match self.values.get(key) {
            Some(BbValue::Bool(value)) => Some(*value),
            _ => None,
        }
    }

    /// The [`BbValue::Int`] under `key`, or `None` when the key is
    /// missing **or holds a different variant**.
    #[must_use]
    pub fn get_int(&self, key: &str) -> Option<i64> {
        match self.values.get(key) {
            Some(BbValue::Int(value)) => Some(*value),
            _ => None,
        }
    }

    /// The [`BbValue::Float`] under `key`, or `None` when the key is
    /// missing **or holds a different variant**.
    #[must_use]
    pub fn get_f32(&self, key: &str) -> Option<f32> {
        match self.values.get(key) {
            Some(BbValue::Float(value)) => Some(*value),
            _ => None,
        }
    }

    /// The [`BbValue::Vec3`] under `key`, or `None` when the key is
    /// missing **or holds a different variant**.
    #[must_use]
    pub fn get_vec3(&self, key: &str) -> Option<Vec3> {
        match self.values.get(key) {
            Some(BbValue::Vec3(value)) => Some(*value),
            _ => None,
        }
    }

    /// Stores `value` under `key`, replacing any previous value
    /// (including one of a different variant).
    pub fn set_bool(&mut self, key: impl Into<String>, value: bool) {
        self.values.insert(key.into(), BbValue::Bool(value));
    }

    /// Stores `value` under `key`, replacing any previous value
    /// (including one of a different variant).
    pub fn set_int(&mut self, key: impl Into<String>, value: i64) {
        self.values.insert(key.into(), BbValue::Int(value));
    }

    /// Stores `value` under `key`, replacing any previous value
    /// (including one of a different variant).
    pub fn set_f32(&mut self, key: impl Into<String>, value: f32) {
        self.values.insert(key.into(), BbValue::Float(value));
    }

    /// Stores `value` under `key`, replacing any previous value
    /// (including one of a different variant).
    pub fn set_vec3(&mut self, key: impl Into<String>, value: Vec3) {
        self.values.insert(key.into(), BbValue::Vec3(value));
    }

    /// Removes `key`; returns `true` when a value was present.
    pub fn remove(&mut self, key: &str) -> bool {
        self.values.remove(key).is_some()
    }

    /// Removes every key.
    pub fn clear(&mut self) {
        self.values.clear();
    }

    /// True when `key` holds any value, whatever its variant.
    #[must_use]
    pub fn contains(&self, key: &str) -> bool {
        self.values.contains_key(key)
    }

    /// Number of keys currently stored.
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// True when no keys are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

/// Per-tick inputs supplied by the caller. v1 carries only `dt`: actions
/// that need pathfinding or perception close over (or read from the
/// blackboard) whatever else they need.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BtContext {
    /// Frame time step in seconds, forwarded to steering integrators.
    /// Non-positive or non-finite values follow the integrator guards in
    /// the steering module (movement state left unchanged).
    pub dt: f32,
}

impl BtContext {
    /// Creates a context for a tick of length `dt` seconds.
    #[must_use]
    pub const fn new(dt: f32) -> Self {
        Self { dt }
    }
}

/// One node of a behaviour tree.
///
/// Contract:
///
/// * [`tick`](BtNode::tick) advances the node by one frame. Returning
///   [`Status::Running`] means "resume me next tick"; the built-in
///   composites honour that by remembering which child is running.
/// * [`reset`](BtNode::reset) abandons any in-progress activation and
///   restores the node to its not-yet-ticked state. Composites call it on
///   their children when they terminate and when their own `reset` runs,
///   so implementations must make repeated resets harmless. The default
///   implementation is a no-op for stateless leaves.
/// * Nodes must not panic on missing blackboard keys; report that as
///   [`Status::Failure`] instead (the built-in leaves do).
pub trait BtNode {
    /// Advances the node one tick against `bb` and `ctx`.
    fn tick(&mut self, bb: &mut Blackboard, ctx: &mut BtContext) -> Status;

    /// Abandons any in-progress activation. Default: no-op.
    fn reset(&mut self) {}
}

/// Leaf adapter wrapping an action closure.
///
/// The closure receives the blackboard and context and returns the tick
/// status directly. `reset` is inherited as a no-op: state captured by
/// the closure is owned by the closure itself and cannot be rewound by
/// the tree. To box an `ActionNode` into a composite the closure must be
/// `'static` (own its captures, e.g. via `Rc`/`Arc` or owned data).
#[derive(Debug)]
pub struct ActionNode<F> {
    function: F,
}

impl<F> ActionNode<F> {
    /// Wraps `function` as a leaf node.
    pub fn new(function: F) -> Self {
        Self { function }
    }
}

impl<F> BtNode for ActionNode<F>
where
    F: FnMut(&mut Blackboard, &BtContext) -> Status,
{
    fn tick(&mut self, bb: &mut Blackboard, ctx: &mut BtContext) -> Status {
        (self.function)(bb, ctx)
    }
}

/// Leaf adapter wrapping a condition closure.
///
/// The closure reads the blackboard (and context) and returns `true` for
/// [`Status::Success`] or `false` for [`Status::Failure`]; conditions
/// never return [`Status::Running`]. Like [`ActionNode`], `reset` is a
/// no-op because the tree cannot rewind closure-captured state.
#[derive(Debug)]
pub struct ConditionNode<F> {
    function: F,
}

impl<F> ConditionNode<F> {
    /// Wraps `function` as a leaf node.
    pub fn new(function: F) -> Self {
        Self { function }
    }
}

impl<F> BtNode for ConditionNode<F>
where
    F: FnMut(&Blackboard, &BtContext) -> bool,
{
    fn tick(&mut self, bb: &mut Blackboard, ctx: &mut BtContext) -> Status {
        if (self.function)(bb, ctx) {
            Status::Success
        } else {
            Status::Failure
        }
    }
}

/// Built-in leaf: steering-seek a blackboard position toward a fixed
/// target until inside `arrival_radius`.
///
/// Per tick:
///
/// * Missing position/velocity keys, or non-finite position, velocity,
///   or target values, yield [`Status::Failure`] and write nothing.
/// * When the distance to `target` is `<= arrival_radius` (an inclusive
///   boundary), velocity is zeroed in the blackboard and
///   [`Status::Success`] is returned. A negative or non-finite
///   `arrival_radius` disables arrival entirely (the agent seeks
///   forever); it never reads as a positive radius.
/// * Otherwise the desired velocity comes from [`Steering::seek`] and
///   the position/velocity are advanced by [`Steering::integrate`] with
///   `ctx.dt` (an invalid `dt` leaves the state unchanged, per the
///   integrator guards), written back to the blackboard, and
///   [`Status::Running`] is returned.
#[derive(Clone, Debug, PartialEq)]
pub struct SeekGoal {
    /// Blackboard key holding the agent position ([`BbValue::Vec3`]).
    pub position_key: String,
    /// Blackboard key holding the agent velocity ([`BbValue::Vec3`]).
    pub velocity_key: String,
    /// Fixed world-space target to seek.
    pub target: Vec3,
    /// Speed/force limits forwarded to the steering helpers.
    pub steering: Steering,
    /// Arrival distance in meters (inclusive). See the type docs for the
    /// invalid-radius rule.
    pub arrival_radius: f32,
}

impl SeekGoal {
    /// Creates a seek-toward-`target` leaf over the given blackboard keys.
    pub fn new(
        position_key: impl Into<String>,
        velocity_key: impl Into<String>,
        target: Vec3,
        steering: Steering,
        arrival_radius: f32,
    ) -> Self {
        Self {
            position_key: position_key.into(),
            velocity_key: velocity_key.into(),
            target,
            steering,
            arrival_radius,
        }
    }
}

impl BtNode for SeekGoal {
    fn tick(&mut self, bb: &mut Blackboard, ctx: &mut BtContext) -> Status {
        let Some(pos) = bb.get_vec3(&self.position_key) else {
            return Status::Failure;
        };
        let Some(vel) = bb.get_vec3(&self.velocity_key) else {
            return Status::Failure;
        };
        if !is_finite_vec(pos) || !is_finite_vec(vel) || !is_finite_vec(self.target) {
            return Status::Failure;
        }
        let radius_ok = self.arrival_radius.is_finite() && self.arrival_radius >= 0.0;
        let offset = self.target - pos;
        let distance_squared = offset.length_squared();
        if radius_ok
            && distance_squared.is_finite()
            && distance_squared <= self.arrival_radius * self.arrival_radius
        {
            bb.set_vec3(self.velocity_key.as_str(), Vec3::ZERO);
            return Status::Success;
        }
        let desired = self.steering.seek(pos, self.target);
        let (new_pos, new_vel) = self.steering.integrate(pos, vel, desired, ctx.dt);
        bb.set_vec3(self.position_key.as_str(), new_pos);
        bb.set_vec3(self.velocity_key.as_str(), new_vel);
        Status::Running
    }
}

/// Built-in condition leaf: succeeds iff a blackboard position is
/// strictly closer than `max_distance` to a fixed target.
///
/// Missing or non-finite position/target, or a negative or non-finite
/// `max_distance`, yields [`Status::Failure`]. The comparison is strict:
/// a distance exactly equal to `max_distance` fails, and
/// `max_distance == 0.0` never succeeds.
#[derive(Clone, Debug, PartialEq)]
pub struct DistanceLessThan {
    /// Blackboard key holding the position to measure ([`BbValue::Vec3`]).
    pub position_key: String,
    /// Fixed world-space target to measure against.
    pub target: Vec3,
    /// Strict upper bound on the distance, in meters.
    pub max_distance: f32,
}

impl DistanceLessThan {
    /// Creates a distance condition over `position_key`.
    pub fn new(position_key: impl Into<String>, target: Vec3, max_distance: f32) -> Self {
        Self {
            position_key: position_key.into(),
            target,
            max_distance,
        }
    }
}

impl BtNode for DistanceLessThan {
    fn tick(&mut self, bb: &mut Blackboard, ctx: &mut BtContext) -> Status {
        let _ = ctx;
        let Some(pos) = bb.get_vec3(&self.position_key) else {
            return Status::Failure;
        };
        if !is_finite_vec(pos)
            || !is_finite_vec(self.target)
            || !self.max_distance.is_finite()
            || self.max_distance < 0.0
        {
            return Status::Failure;
        }
        let distance_squared = (self.target - pos).length_squared();
        if !distance_squared.is_finite() {
            return Status::Failure;
        }
        if distance_squared < self.max_distance * self.max_distance {
            Status::Success
        } else {
            Status::Failure
        }
    }
}

/// Memoryful sequence composite: every child must succeed, in order.
///
/// Ticking starts at the remembered child (see the module semantics
/// table). An empty sequence succeeds vacuously.
pub struct Sequence {
    children: Vec<Box<dyn BtNode>>,
    running_index: usize,
}

impl Sequence {
    /// Creates a sequence over `children` (ticked in slice order).
    pub fn new(children: Vec<Box<dyn BtNode>>) -> Self {
        Self {
            children,
            running_index: 0,
        }
    }

    /// Appends `child` after the existing children.
    pub fn push(&mut self, child: Box<dyn BtNode>) {
        self.children.push(child);
    }

    /// Number of children.
    #[must_use]
    pub fn child_count(&self) -> usize {
        self.children.len()
    }

    /// True when the sequence has no children (and so succeeds vacuously).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.children.is_empty()
    }
}

impl BtNode for Sequence {
    fn tick(&mut self, bb: &mut Blackboard, ctx: &mut BtContext) -> Status {
        let mut index = self.running_index;
        loop {
            if index >= self.children.len() {
                self.reset();
                return Status::Success;
            }
            let status = self.children[index].tick(bb, ctx);
            match status {
                Status::Success => index += 1,
                Status::Running => {
                    self.running_index = index;
                    return Status::Running;
                }
                Status::Failure => {
                    self.reset();
                    return Status::Failure;
                }
            }
        }
    }

    fn reset(&mut self) {
        self.running_index = 0;
        for child in &mut self.children {
            child.reset();
        }
    }
}

/// Memoryful selector composite: the first succeeding child wins.
///
/// Mirror of [`Sequence`] (see the module semantics table). An empty
/// selector fails vacuously.
pub struct Selector {
    children: Vec<Box<dyn BtNode>>,
    running_index: usize,
}

impl Selector {
    /// Creates a selector over `children` (tried in slice order).
    pub fn new(children: Vec<Box<dyn BtNode>>) -> Self {
        Self {
            children,
            running_index: 0,
        }
    }

    /// Appends `child` after the existing children.
    pub fn push(&mut self, child: Box<dyn BtNode>) {
        self.children.push(child);
    }

    /// Number of children.
    #[must_use]
    pub fn child_count(&self) -> usize {
        self.children.len()
    }

    /// True when the selector has no children (and so fails vacuously).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.children.is_empty()
    }
}

impl BtNode for Selector {
    fn tick(&mut self, bb: &mut Blackboard, ctx: &mut BtContext) -> Status {
        let mut index = self.running_index;
        loop {
            if index >= self.children.len() {
                self.reset();
                return Status::Failure;
            }
            let status = self.children[index].tick(bb, ctx);
            match status {
                Status::Failure => index += 1,
                Status::Running => {
                    self.running_index = index;
                    return Status::Running;
                }
                Status::Success => {
                    self.reset();
                    return Status::Success;
                }
            }
        }
    }

    fn reset(&mut self) {
        self.running_index = 0;
        for child in &mut self.children {
            child.reset();
        }
    }
}

/// Parallel composite with the single v1 policy *success-on-all*.
///
/// Each tick visits every child that has not already succeeded in this
/// activation, in child order — including children listed after one that
/// failed earlier in the same tick. Succeeded children are remembered
/// and not re-ticked while siblings are still running. The composite
/// returns [`Status::Failure`] when any child failed, [`Status::Success`]
/// when every child succeeded (vacuously true for an empty parallel),
/// and [`Status::Running`] otherwise. On a terminal status it resets
/// itself and all children before returning.
pub struct Parallel {
    children: Vec<Box<dyn BtNode>>,
    statuses: Vec<Option<Status>>,
}

impl Parallel {
    /// Creates a parallel node over `children`.
    pub fn new(children: Vec<Box<dyn BtNode>>) -> Self {
        let statuses = vec![None; children.len()];
        Self { children, statuses }
    }

    /// Appends `child` after the existing children.
    pub fn push(&mut self, child: Box<dyn BtNode>) {
        self.children.push(child);
        self.statuses.push(None);
    }

    /// Number of children.
    #[must_use]
    pub fn child_count(&self) -> usize {
        self.children.len()
    }

    /// True when the parallel has no children (and so succeeds vacuously).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.children.is_empty()
    }
}

impl BtNode for Parallel {
    fn tick(&mut self, bb: &mut Blackboard, ctx: &mut BtContext) -> Status {
        let mut any_failure = false;
        for index in 0..self.children.len() {
            if self.statuses[index] == Some(Status::Success) {
                continue;
            }
            let status = self.children[index].tick(bb, ctx);
            match status {
                Status::Success => self.statuses[index] = Some(Status::Success),
                Status::Running => self.statuses[index] = None,
                Status::Failure => {
                    self.statuses[index] = Some(Status::Failure);
                    any_failure = true;
                }
            }
        }
        if any_failure {
            self.reset();
            return Status::Failure;
        }
        if self
            .statuses
            .iter()
            .all(|status| *status == Some(Status::Success))
        {
            self.reset();
            return Status::Success;
        }
        Status::Running
    }

    fn reset(&mut self) {
        self.statuses.fill(None);
        for child in &mut self.children {
            child.reset();
        }
    }
}

/// Decorator that swaps [`Status::Success`] and [`Status::Failure`].
///
/// [`Status::Running`] passes through untouched (and the child is not
/// reset). On a terminal status the child is reset before the inverted
/// status is returned, so the next activation starts clean.
pub struct Inverter {
    child: Box<dyn BtNode>,
}

impl Inverter {
    /// Creates an inverter around `child`.
    pub fn new(child: Box<dyn BtNode>) -> Self {
        Self { child }
    }
}

impl BtNode for Inverter {
    fn tick(&mut self, bb: &mut Blackboard, ctx: &mut BtContext) -> Status {
        match self.child.tick(bb, ctx) {
            Status::Running => Status::Running,
            Status::Success => {
                self.child.reset();
                Status::Failure
            }
            Status::Failure => {
                self.child.reset();
                Status::Success
            }
        }
    }

    fn reset(&mut self) {
        self.child.reset();
    }
}

/// Decorator that ticks its child repeatedly until it has succeeded
/// `max_times` times in a row or failed.
///
/// Loop semantics within one [`tick`](BtNode::tick) call:
///
/// * The child is ticked; on [`Status::Success`] the streak increments,
///   the child is reset, and the child is ticked again in the same call,
///   until the streak reaches `max_times` ([`Status::Success`]) or the
///   child returns [`Status::Failure`] ([`Status::Failure`], immediately).
/// * On [`Status::Running`] the streak resets to zero and `Running`
///   propagates; the still-running child is **not** reset.
/// * Safety cap: at most [`REPEAT_MAX_ITERATIONS_PER_TICK`] child ticks
///   happen per call. Reaching the cap returns [`Status::Running`] with
///   the streak preserved, so `Repeat::forever` around an
///   instantly-succeeding child makes bounded progress per frame instead
///   of looping forever, and a finite limit above the cap completes
///   across several ticks.
/// * `max_times == Some(0)` succeeds immediately without ticking the
///   child.
///
/// On `Success`/`Failure` the repeat resets itself (streak zeroed, child
/// reset) before returning.
pub struct Repeat {
    child: Box<dyn BtNode>,
    max_times: Option<u32>,
    successes: u32,
}

impl Repeat {
    /// Creates a repeat around `child`: `Some(n)` succeeds after `n`
    /// consecutive child successes, `None` repeats forever (bounded per
    /// tick by [`REPEAT_MAX_ITERATIONS_PER_TICK`]).
    pub fn new(child: Box<dyn BtNode>, max_times: Option<u32>) -> Self {
        Self {
            child,
            max_times,
            successes: 0,
        }
    }

    /// Creates an unbounded repeat (see [`Repeat::new`] with `None`).
    pub fn forever(child: Box<dyn BtNode>) -> Self {
        Self::new(child, None)
    }

    /// The configured success limit (`None` = forever).
    #[must_use]
    pub const fn max_times(&self) -> Option<u32> {
        self.max_times
    }

    /// The current consecutive-success streak. It is zeroed by a child
    /// `Running`, by a `Failure`, by [`reset`](BtNode::reset), and by
    /// reaching the limit; the per-tick cap path preserves it.
    #[must_use]
    pub const fn successes(&self) -> u32 {
        self.successes
    }
}

impl BtNode for Repeat {
    fn tick(&mut self, bb: &mut Blackboard, ctx: &mut BtContext) -> Status {
        if self.max_times == Some(0) {
            self.reset();
            return Status::Success;
        }
        let mut iterations = 0_usize;
        loop {
            let status = self.child.tick(bb, ctx);
            iterations += 1;
            match status {
                Status::Running => {
                    self.successes = 0;
                    return Status::Running;
                }
                Status::Failure => {
                    self.reset();
                    return Status::Failure;
                }
                Status::Success => {
                    self.successes = self.successes.saturating_add(1);
                    self.child.reset();
                    if let Some(max_times) = self.max_times
                        && self.successes >= max_times
                    {
                        self.reset();
                        return Status::Success;
                    }
                    if iterations >= REPEAT_MAX_ITERATIONS_PER_TICK {
                        return Status::Running;
                    }
                }
            }
        }
    }

    fn reset(&mut self) {
        self.successes = 0;
        self.child.reset();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tick(node: &mut impl BtNode, bb: &mut Blackboard, dt: f32) -> Status {
        let mut ctx = BtContext::new(dt);
        node.tick(bb, &mut ctx)
    }

    #[test]
    fn blackboard_typed_gets_mismatch_until_overwritten() {
        let mut bb = Blackboard::new();
        assert!(bb.is_empty());
        assert_eq!(bb.get_int("hp"), None, "missing key reads as None");

        bb.set_int("hp", 7);
        assert_eq!(bb.get_int("hp"), Some(7));
        assert_eq!(bb.get_bool("hp"), None, "wrong variant reads as None");
        assert_eq!(bb.get_vec3("hp"), None, "wrong variant reads as None");
        assert!(bb.contains("hp"));

        bb.set_bool("hp", true);
        assert_eq!(bb.get_bool("hp"), Some(true));
        assert_eq!(bb.get_int("hp"), None, "overwrite replaces the variant");

        bb.set_f32("speed", 2.5);
        bb.set_vec3("pos", Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(bb.get_f32("speed"), Some(2.5));
        assert_eq!(bb.get_vec3("pos"), Some(Vec3::new(1.0, 2.0, 3.0)));
        assert_eq!(bb.len(), 3);

        assert!(bb.remove("hp"));
        assert!(!bb.remove("hp"), "second remove finds nothing");
        assert!(!bb.contains("hp"));
        bb.clear();
        assert!(bb.is_empty());
    }

    #[test]
    fn closure_adapters_map_inputs_to_status() {
        let mut bb = Blackboard::new();
        let mut ctx = BtContext::new(0.1);

        let mut condition = ConditionNode::new(|bb: &Blackboard, _ctx: &BtContext| {
            bb.get_bool("flag").unwrap_or(false)
        });
        assert_eq!(condition.tick(&mut bb, &mut ctx), Status::Failure);
        bb.set_bool("flag", true);
        assert_eq!(condition.tick(&mut bb, &mut ctx), Status::Success);

        let mut action = ActionNode::new(|bb: &mut Blackboard, _ctx: &BtContext| {
            let n = bb.get_int("n").unwrap_or(0) + 1;
            bb.set_int("n", n);
            Status::Running
        });
        assert_eq!(action.tick(&mut bb, &mut ctx), Status::Running);
        assert_eq!(action.tick(&mut bb, &mut ctx), Status::Running);
        assert_eq!(bb.get_int("n"), Some(2));
    }

    #[test]
    fn seek_goal_moves_until_arrival_then_stops() {
        let mut bb = Blackboard::new();
        bb.set_vec3("pos", Vec3::ZERO);
        bb.set_vec3("vel", Vec3::ZERO);
        let mut goal = SeekGoal::new(
            "pos",
            "vel",
            Vec3::new(3.0, 0.0, 0.0),
            Steering::new(2.0, 20.0),
            0.25,
        );
        let mut status = Status::Running;
        for _ in 0..500 {
            status = tick(&mut goal, &mut bb, 0.05);
            if status == Status::Success {
                break;
            }
        }
        assert_eq!(status, Status::Success, "agent must arrive");
        let pos = bb.get_vec3("pos").expect("position written back");
        assert!(
            (pos - Vec3::new(3.0, 0.0, 0.0)).length() <= 0.25,
            "arrival radius honoured: {pos:?}"
        );
        assert_eq!(
            bb.get_vec3("vel"),
            Some(Vec3::ZERO),
            "arrival zeroes velocity"
        );
    }

    #[test]
    fn seek_goal_missing_keys_fail_without_panicking() {
        let mut bb = Blackboard::new();
        let mut goal = SeekGoal::new("pos", "vel", Vec3::ZERO, Steering::new(2.0, 20.0), 0.25);
        assert_eq!(tick(&mut goal, &mut bb, 0.1), Status::Failure);
        bb.set_vec3("pos", Vec3::ZERO);
        assert_eq!(
            tick(&mut goal, &mut bb, 0.1),
            Status::Failure,
            "missing velocity also fails"
        );
    }

    #[test]
    fn distance_less_than_uses_strict_boundary() {
        let mut bb = Blackboard::new();
        bb.set_vec3("pos", Vec3::new(3.0, 0.0, 0.0));
        let mut ctx = BtContext::new(0.1);
        let mut near = DistanceLessThan::new("pos", Vec3::ZERO, 4.0);
        assert_eq!(near.tick(&mut bb, &mut ctx), Status::Success);
        let mut boundary = DistanceLessThan::new("pos", Vec3::ZERO, 3.0);
        assert_eq!(
            boundary.tick(&mut bb, &mut ctx),
            Status::Failure,
            "distance == max_distance is not less-than"
        );
        let mut missing = DistanceLessThan::new("absent", Vec3::ZERO, 4.0);
        assert_eq!(missing.tick(&mut bb, &mut ctx), Status::Failure);
    }

    #[test]
    fn repeat_zero_and_cap_bound_a_single_tick() {
        let mut bb = Blackboard::new();
        let mut ctx = BtContext::new(0.1);
        let calls = std::rc::Rc::new(std::cell::Cell::new(0_usize));
        let counter = calls.clone();
        let child: Box<dyn BtNode> = Box::new(ActionNode::new(
            move |_bb: &mut Blackboard, _ctx: &BtContext| {
                counter.set(counter.get() + 1);
                Status::Success
            },
        ));
        let mut zero = Repeat::new(child, Some(0));
        assert_eq!(zero.tick(&mut bb, &mut ctx), Status::Success);
        assert_eq!(calls.get(), 0, "zero repeats never tick the child");

        let counter = calls.clone();
        let child: Box<dyn BtNode> = Box::new(ActionNode::new(
            move |_bb: &mut Blackboard, _ctx: &BtContext| {
                counter.set(counter.get() + 1);
                Status::Success
            },
        ));
        let mut forever = Repeat::forever(child);
        assert_eq!(
            forever.tick(&mut bb, &mut ctx),
            Status::Running,
            "forever repeat stops at the per-tick cap"
        );
        assert_eq!(calls.get(), REPEAT_MAX_ITERATIONS_PER_TICK);
    }
}
