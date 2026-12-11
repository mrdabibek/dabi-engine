//! Dabi Engine input (Tier 1): platform-agnostic action maps over
//! abstract events.
//!
//! By default this crate does **not** depend on `winit` or
//! `dabi_platform`. The optional `winit` feature enables the
//! `translate` module (winit `WindowEvent` -> [`InputEvent`]
//! translation over a documented subset of keys/buttons). Callers
//! feed [`InputEvent`]s into [`InputState::feed`], call
//! [`InputState::begin_frame`] once per frame to clear edge sets, and
//! query named actions/axes.
//!
//! # Semantics (v1, decided and documented)
//!
//! - **Contexts.** Bindings live in named contexts ([`InputMap::add_context`]).
//!   A fresh map has *no* active context; adding a context does not
//!   activate it — call [`InputMap::set_active_context`] explicitly.
//!   Held physical controls are tracked globally, but queries only see
//!   the active context: a key held while its context is inactive reads
//!   as down again immediately after switching back (no new press edge).
//! - **Actions.** [`InputMap::bind`] adds a single control to a named
//!   action (creating it, or returning the existing [`ActionId`] for
//!   rebind-add). An action is down when *any* of its bindings is
//!   satisfied. [`InputMap::bind_chord`] adds a chord: satisfied only
//!   while *all* of its controls are held and needs at least two
//!   distinct controls. Binding a control already used by another
//!   action (or axis) in the same context is a
//!   [`InputError::BindingConflict`]; unbind first to move it.
//! - **Edges.** `just_pressed`/`just_released` record transitions of the
//!   active context's actions caused by [`InputState::feed`] during the
//!   current frame. A repeat press of an already-held control creates
//!   no new edge; releasing a control that is not held does nothing.
//!   Press-and-release within one frame leaves *both* edges set.
//!   [`InputState::begin_frame`] clears both sets. Switching context
//!   or (re)binding while a key is held does not itself create edges.
//! - **Focus loss.** [`InputEvent::FocusLost`] clears every held key and
//!   mouse button (safety: keys released while unfocused would otherwise
//!   stick forever) and marks every previously-down active-context
//!   action as just-released this frame.
//! - **Axes.** [`InputMap::bind_axis`] pairs a negative and a positive
//!   control; [`InputState::axis`] returns the exact digital value
//!   `-1.0`, `0.0`, or `1.0` (both poles held cancel to `0.0`). The
//!   stored deadzone is for future analog sources; use the pure helper
//!   [`axis_with_deadzone`] to process analog values.
//! - **Lenient queries.** Querying an unknown action/axis name (or an
//!   id from an inactive context) returns `false`/`0.0` instead of
//!   panicking, keeping per-frame game queries branch-free on the error
//!   path. Typos are instead caught at bind time by the `Result`
//!   returning bind APIs and by explicit id lookups if the caller wants
//!   them.
//! - **Ids.** [`ActionId`]s (and [`AxisId`]s) are sequential `u32`s in
//!   creation order per map, starting at `0`, and are never reused.
//!   [`InputMap::unbind_action`] deletes the action entirely; queries
//!   using its old id return `false`/`0.0` thereafter.
//!
//! # Limitations (v1)
//!
//! No gamepad, touch, gesture, or analog sources yet. The optional
//! `winit` translation (feature `winit`) covers only the key/button
//! subset documented in the `translate` module; unmapped platform
//! events yield `None` there. The extension point is [`Control`]
//! (new source kinds)
//! and [`InputEvent`] (new event kinds); adding variants is a breaking
//! change for downstream exhaustive matches and will be done
//! deliberately when a platform-translation slice needs a variant.

#![forbid(unsafe_code)]

use std::collections::HashSet;

#[cfg(feature = "winit")]
pub mod translate;

/// Abstract keyboard key. A deliberately small subset for this slice;
/// variants may be added freely as platform translation needs them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KeyCode {
    /// `A` key.
    A,
    /// `B` key.
    B,
    /// `C` key.
    C,
    /// `D` key.
    D,
    /// `E` key.
    E,
    /// `F` key.
    F,
    /// `R` key.
    R,
    /// `W` key.
    W,
    /// `S` key.
    S,
    /// Space bar.
    Space,
    /// Enter / Return.
    Enter,
    /// Escape.
    Escape,
    /// Up arrow.
    ArrowUp,
    /// Down arrow.
    ArrowDown,
    /// Left arrow.
    ArrowLeft,
    /// Right arrow.
    ArrowRight,
    /// Shift (left or right, platform-normalised).
    Shift,
    /// Control (left or right, platform-normalised).
    Ctrl,
    /// Alt (left or right, platform-normalised).
    Alt,
    /// Tab.
    Tab,
    /// Backspace.
    Backspace,
    /// `1` digit key.
    Digit1,
    /// `2` digit key.
    Digit2,
    /// `3` digit key.
    Digit3,
    /// Any other key the platform reported but this subset cannot name.
    Unknown,
}

/// Abstract mouse button.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MouseButton {
    /// Primary (left) button.
    Left,
    /// Secondary (right) button.
    Right,
    /// Middle button / wheel click.
    Middle,
}

/// A single bindable physical control.
///
/// Extension point: gamepad buttons/axes, touch regions, and analog
/// sources will become additional variants in a later slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Control {
    /// A keyboard key.
    Key(KeyCode),
    /// A mouse button.
    Mouse(MouseButton),
}

/// Abstract input event fed into [`InputState::feed`].
///
/// Extension point: gamepad/touch/analog events will be added here in
/// later slices.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InputEvent {
    /// A key went down. Repeat events for an already-held key are
    /// ignored by [`InputState`] (no new press edge).
    KeyPressed(KeyCode),
    /// A key went up. Releasing a key that is not held is ignored.
    KeyReleased(KeyCode),
    /// A mouse button went down (repeat presses ignored, as for keys).
    MousePressed(MouseButton),
    /// A mouse button went up (releasing a non-held button ignored).
    MouseReleased(MouseButton),
    /// The window lost focus. Clears all held controls and marks
    /// previously-down active-context actions just-released this frame.
    FocusLost,
}

/// Identifies a context within one [`InputMap`]. Sequential from `0`
/// in creation order; contexts are never removed, so ids stay valid.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ContextId(
    /// Sequential id value.
    pub u32,
);

impl ContextId {
    /// Raw sequential value.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// Identifies an action within one [`InputMap`]. Sequential from `0`
/// in creation order and never reused after
/// [`InputMap::unbind_action`]; queries with a removed id return
/// `false`/`0.0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ActionId(
    /// Sequential id value.
    pub u32,
);

impl ActionId {
    /// Raw sequential value.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// Identifies an axis within one [`InputMap`]. Sequential from `0` in
/// creation order and never reused after [`InputMap::unbind_axis`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct AxisId(
    /// Sequential id value.
    pub u32,
);

impl AxisId {
    /// Raw sequential value.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// Errors returned by the bind/context APIs of [`InputMap`].
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum InputError {
    /// A context with this name already exists.
    #[error("duplicate input context name: {0:?}")]
    DuplicateContext(String),
    /// No context with this name (or id) exists. For id-based lookups
    /// the payload is `"#<id>"`.
    #[error("unknown input context: {0:?}")]
    UnknownContext(String),
    /// The control is already bound in this context to another
    /// action/axis; unbind it first to move it.
    #[error("control {control:?} is already bound to {existing_action:?} in this context")]
    BindingConflict {
        /// The conflicting control.
        control: Control,
        /// Name of the action (or axis) already using the control.
        existing_action: String,
    },
    /// A chord (or axis pole pair) needs at least two distinct
    /// controls.
    #[error("invalid chord or axis binding: requires at least two distinct controls")]
    InvalidChord,
}

/// One way to satisfy an action: a single control, or a chord that
/// needs every listed control held simultaneously.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Binding {
    Single(Control),
    Chord(Vec<Control>),
}

impl Binding {
    fn contains(&self, control: Control) -> bool {
        match self {
            Self::Single(single) => *single == control,
            Self::Chord(controls) => controls.contains(&control),
        }
    }

    fn is_satisfied(&self, held: impl Fn(Control) -> bool) -> bool {
        match self {
            Self::Single(single) => held(*single),
            Self::Chord(controls) => controls.iter().copied().all(held),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Action {
    id: ActionId,
    name: String,
    bindings: Vec<Binding>,
}

#[derive(Clone, Debug, PartialEq)]
struct AxisBinding {
    id: AxisId,
    name: String,
    negative: Control,
    positive: Control,
    /// Stored deadzone in `[0.0, 1.0]` (non-finite input becomes `0.0`).
    /// Digital axis queries return exact `-1.0`/`0.0`/`1.0` regardless;
    /// see [`axis_with_deadzone`] for analog processing.
    deadzone: f32,
}

/// Which kind of binding owns a control (for conflict reporting).
#[derive(Clone, Debug, PartialEq, Eq)]
enum ControlOwner {
    Action(String),
    Axis(String),
}

impl ControlOwner {
    fn name(&self) -> String {
        match self {
            Self::Action(name) | Self::Axis(name) => name.clone(),
        }
    }
}

#[derive(Clone, Debug)]
struct Context {
    id: ContextId,
    name: String,
    actions: Vec<Action>,
    axes: Vec<AxisBinding>,
}

impl Context {
    fn action_by_name(&self, name: &str) -> Option<&Action> {
        self.actions.iter().find(|action| action.name == name)
    }

    fn axis_by_name(&self, name: &str) -> Option<&AxisBinding> {
        self.axes.iter().find(|axis| axis.name == name)
    }

    /// Owner (action or axis, by kind + name) using `control`, if
    /// any. Axes named `exclude_axis` are skipped (used when
    /// rebinding that same axis). Kind matters: an action and an axis
    /// may share a name but are different owners.
    fn control_owner(&self, control: Control, exclude_axis: Option<&str>) -> Option<ControlOwner> {
        for action in &self.actions {
            if action.bindings.iter().any(|b| b.contains(control)) {
                return Some(ControlOwner::Action(action.name.clone()));
            }
        }
        for axis in &self.axes {
            if exclude_axis == Some(axis.name.as_str()) {
                continue;
            }
            if axis.negative == control || axis.positive == control {
                return Some(ControlOwner::Axis(axis.name.clone()));
            }
        }
        None
    }
}

fn unknown_context_error(id: ContextId) -> InputError {
    InputError::UnknownContext(format!("#{}", id.0))
}

fn sanitize_deadzone(deadzone: f32) -> f32 {
    if deadzone.is_finite() {
        deadzone.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Apply a deadzone to an analog axis `value` in `[-1.0, 1.0]`.
///
/// Pure helper for future analog sources (gamepad sticks): values with
/// `|value| < deadzone` become `0.0`; the rest is rescaled to
/// `sign(value) * (|value| - deadzone) / (1.0 - deadzone)` so full
/// deflection still reaches exactly `±1.0`. `value` is clamped to
/// `[-1.0, 1.0]` first; a non-finite `value` yields `0.0`, a
/// non-finite or negative `deadzone` is treated as `0.0`, and a
/// `deadzone >= 1.0` yields `0.0` for every input.
#[must_use]
pub fn axis_with_deadzone(value: f32, deadzone: f32) -> f32 {
    if !value.is_finite() {
        return 0.0;
    }
    let zone = sanitize_deadzone(deadzone);
    if zone >= 1.0 {
        return 0.0;
    }
    let clamped = value.clamp(-1.0, 1.0);
    let magnitude = clamped.abs();
    if magnitude < zone {
        0.0
    } else {
        clamped.signum() * (magnitude - zone) / (1.0 - zone)
    }
}

/// Named action contexts and their bindings.
///
/// Actions and axes live in separate namespaces within a context: an
/// axis and an action may share a name, but a *control* may serve only
/// one action or axis per context (see [`InputError::BindingConflict`]).
#[derive(Clone, Debug, Default)]
pub struct InputMap {
    contexts: Vec<Context>,
    active: Option<ContextId>,
    next_action_id: u32,
    next_axis_id: u32,
}

impl InputMap {
    /// Create an empty map with no contexts and no active context.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a context named `name`. Does not activate it.
    ///
    /// # Errors
    /// [`InputError::DuplicateContext`] if `name` is already taken.
    pub fn add_context(&mut self, name: &str) -> Result<ContextId, InputError> {
        if self.context_by_name(name).is_some() {
            return Err(InputError::DuplicateContext(name.to_owned()));
        }
        let id = ContextId(u32::try_from(self.contexts.len()).unwrap_or(u32::MAX));
        self.contexts.push(Context {
            id,
            name: name.to_owned(),
            actions: Vec::new(),
            axes: Vec::new(),
        });
        Ok(id)
    }

    /// Make the named context the active one. Queries afterwards only
    /// see this context's actions/axes; held controls are unaffected
    /// and no press/release edges are created by the switch itself.
    ///
    /// # Errors
    /// [`InputError::UnknownContext`] if `name` does not exist.
    pub fn set_active_context(&mut self, name: &str) -> Result<(), InputError> {
        match self.context_by_name(name) {
            Some(id) => {
                self.active = Some(id);
                Ok(())
            }
            None => Err(InputError::UnknownContext(name.to_owned())),
        }
    }

    /// The active context, if any has been selected.
    #[must_use]
    pub fn active_context(&self) -> Option<ContextId> {
        self.active
    }

    /// Name of the active context, if any.
    #[must_use]
    pub fn active_context_name(&self) -> Option<&str> {
        self.active.and_then(|id| self.context_name(id))
    }

    /// Resolve a context name to its id, if it exists.
    #[must_use]
    pub fn context_by_name(&self, name: &str) -> Option<ContextId> {
        self.contexts
            .iter()
            .find(|context| context.name == name)
            .map(|context| context.id)
    }

    /// Name of a context id, if it exists.
    #[must_use]
    pub fn context_name(&self, id: ContextId) -> Option<&str> {
        self.context(id).map(|context| context.name.as_str())
    }

    /// Id of the named action in a context, if it exists.
    #[must_use]
    pub fn action_id(&self, context: ContextId, action_name: &str) -> Option<ActionId> {
        self.context(context)
            .and_then(|ctx| ctx.action_by_name(action_name))
            .map(|action| action.id)
    }

    /// Id of the named axis in a context, if it exists.
    #[must_use]
    pub fn axis_id(&self, context: ContextId, axis_name: &str) -> Option<AxisId> {
        self.context(context)
            .and_then(|ctx| ctx.axis_by_name(axis_name))
            .map(|axis| axis.id)
    }

    /// Bind `control` to the named action in `context`, creating the
    /// action if needed. Rebinding the same action name adds the
    /// control to the existing action and returns its existing
    /// [`ActionId`]; binding a control the action already uses (as a
    /// single or inside one of its chords) is an idempotent no-op.
    ///
    /// # Errors
    /// [`InputError::UnknownContext`] for an unknown `context`;
    /// [`InputError::BindingConflict`] if `control` is already bound
    /// to a different action/axis in this context (unbind first to
    /// move it).
    pub fn bind(
        &mut self,
        context: ContextId,
        action_name: &str,
        control: Control,
    ) -> Result<ActionId, InputError> {
        // Conflict check first (against *other* actions/axes), so a
        // failed bind never mutates the map.
        if let Some(ctx) = self.context(context)
            && let Some(owner) = ctx.control_owner(control, None)
            && owner != ControlOwner::Action(action_name.to_owned())
        {
            return Err(InputError::BindingConflict {
                control,
                existing_action: owner.name(),
            });
        }
        if self.context(context).is_none() {
            return Err(unknown_context_error(context));
        }
        if let Some(existing) = self.action_id(context, action_name) {
            if let Some(ctx) = self.context_mut(context)
                && let Some(action) = ctx.actions.iter_mut().find(|a| a.name == action_name)
                && !action.bindings.iter().any(|b| b.contains(control))
            {
                action.bindings.push(Binding::Single(control));
            }
            return Ok(existing);
        }
        let id = ActionId(self.next_action_id);
        self.next_action_id = self.next_action_id.wrapping_add(1);
        if let Some(ctx) = self.context_mut(context) {
            ctx.actions.push(Action {
                id,
                name: action_name.to_owned(),
                bindings: vec![Binding::Single(control)],
            });
        }
        Ok(id)
    }

    /// Bind a chord: the named action is satisfied only while *all* of
    /// `controls` are held. Creates the action if needed; rebinding an
    /// existing chord is idempotent. Needs at least two distinct
    /// controls.
    ///
    /// # Errors
    /// [`InputError::InvalidChord`] if fewer than two distinct
    /// controls are given; [`InputError::UnknownContext`] for an
    /// unknown `context`; [`InputError::BindingConflict`] if any
    /// control is already bound to a different action/axis in this
    /// context.
    pub fn bind_chord(
        &mut self,
        context: ContextId,
        action_name: &str,
        controls: &[Control],
    ) -> Result<ActionId, InputError> {
        if controls.len() < 2
            || controls
                .iter()
                .enumerate()
                .any(|(index, control)| controls[..index].contains(control))
        {
            return Err(InputError::InvalidChord);
        }
        if let Some(ctx) = self.context(context) {
            for &control in controls {
                if let Some(owner) = ctx.control_owner(control, None)
                    && owner != ControlOwner::Action(action_name.to_owned())
                {
                    return Err(InputError::BindingConflict {
                        control,
                        existing_action: owner.name(),
                    });
                }
            }
        }
        if self.context(context).is_none() {
            return Err(unknown_context_error(context));
        }
        let chord = Binding::Chord(controls.to_vec());
        if let Some(existing) = self.action_id(context, action_name) {
            if let Some(ctx) = self.context_mut(context)
                && let Some(action) = ctx.actions.iter_mut().find(|a| a.name == action_name)
                && !action.bindings.contains(&chord)
            {
                action.bindings.push(chord);
            }
            return Ok(existing);
        }
        let id = ActionId(self.next_action_id);
        self.next_action_id = self.next_action_id.wrapping_add(1);
        if let Some(ctx) = self.context_mut(context) {
            ctx.actions.push(Action {
                id,
                name: action_name.to_owned(),
                bindings: vec![chord],
            });
        }
        Ok(id)
    }

    /// Bind a digital axis: [`InputState::axis`] returns `+1.0` while
    /// only `positive` is held, `-1.0` while only `negative` is held,
    /// and `0.0` when both or neither are held. `deadzone` is stored
    /// (clamped to `[0.0, 1.0]`, non-finite becomes `0.0`) for future
    /// analog sources; process analog values with [`axis_with_deadzone`].
    /// Rebinding an existing axis name replaces its poles/deadzone and
    /// returns the existing [`AxisId`]. Using the same control for both
    /// poles is [`InputError::InvalidChord`].
    ///
    /// # Errors
    /// [`InputError::UnknownContext`] for an unknown `context`;
    /// [`InputError::BindingConflict`] if either pole control is
    /// already bound to a different action/axis in this context;
    /// [`InputError::InvalidChord`] if `negative == positive`.
    pub fn bind_axis(
        &mut self,
        context: ContextId,
        axis_name: &str,
        negative: Control,
        positive: Control,
        deadzone: f32,
    ) -> Result<AxisId, InputError> {
        if negative == positive {
            return Err(InputError::InvalidChord);
        }
        if let Some(ctx) = self.context(context) {
            for control in [negative, positive] {
                if let Some(owner) = ctx.control_owner(control, Some(axis_name)) {
                    return Err(InputError::BindingConflict {
                        control,
                        existing_action: owner.name(),
                    });
                }
            }
        }
        if self.context(context).is_none() {
            return Err(unknown_context_error(context));
        }
        let zone = sanitize_deadzone(deadzone);
        if let Some(existing) = self.axis_id(context, axis_name) {
            if let Some(ctx) = self.context_mut(context)
                && let Some(axis) = ctx.axes.iter_mut().find(|a| a.name == axis_name)
            {
                axis.negative = negative;
                axis.positive = positive;
                axis.deadzone = zone;
            }
            return Ok(existing);
        }
        let id = AxisId(self.next_axis_id);
        self.next_axis_id = self.next_axis_id.wrapping_add(1);
        if let Some(ctx) = self.context_mut(context) {
            ctx.axes.push(AxisBinding {
                id,
                name: axis_name.to_owned(),
                negative,
                positive,
                deadzone: zone,
            });
        }
        Ok(id)
    }

    /// Remove one control from the named action: removes an equal
    /// single binding, and removes the control from any chord of the
    /// action (a chord left with fewer than two controls is dropped).
    /// The action itself stays registered (down = `false`) until
    /// [`Self::unbind_action`]. Returns `false` for an unknown
    /// context/action/control — this `bool` API is deliberately
    /// lenient and never panics.
    pub fn unbind(&mut self, context: ContextId, action_name: &str, control: Control) -> bool {
        let Some(ctx) = self.context_mut(context) else {
            return false;
        };
        let Some(action) = ctx.actions.iter_mut().find(|a| a.name == action_name) else {
            return false;
        };
        let mut removed = false;
        action.bindings.retain(|binding| match binding {
            Binding::Single(single) if *single == control => {
                removed = true;
                false
            }
            _ => true,
        });
        for binding in &mut action.bindings {
            if let Binding::Chord(controls) = binding
                && let Some(position) = controls.iter().position(|c| *c == control)
            {
                controls.remove(position);
                removed = true;
            }
        }
        action
            .bindings
            .retain(|binding| !matches!(binding, Binding::Chord(controls) if controls.len() < 2));
        removed
    }

    /// Remove the named action and all its bindings from `context`.
    /// The action's [`ActionId`] is invalidated (never reused); later
    /// id-based queries return `false`/`0.0`. Returns `false` if the
    /// context or action did not exist.
    pub fn unbind_action(&mut self, context: ContextId, action_name: &str) -> bool {
        let Some(ctx) = self.context_mut(context) else {
            return false;
        };
        let before = ctx.actions.len();
        ctx.actions.retain(|action| action.name != action_name);
        ctx.actions.len() != before
    }

    /// Remove the named axis from `context`, freeing its pole controls
    /// for other bindings. Returns `false` if the context or axis did
    /// not exist.
    pub fn unbind_axis(&mut self, context: ContextId, axis_name: &str) -> bool {
        let Some(ctx) = self.context_mut(context) else {
            return false;
        };
        let before = ctx.axes.len();
        ctx.axes.retain(|axis| axis.name != axis_name);
        ctx.axes.len() != before
    }

    fn context(&self, id: ContextId) -> Option<&Context> {
        self.contexts.iter().find(|context| context.id == id)
    }

    fn context_mut(&mut self, id: ContextId) -> Option<&mut Context> {
        self.contexts.iter_mut().find(|context| context.id == id)
    }

    fn active_context_ref(&self) -> Option<&Context> {
        self.active.and_then(|id| self.context(id))
    }
}

/// Runtime input state: an [`InputMap`] plus held controls and this
/// frame's press/release edges.
///
/// Frame protocol: call [`Self::begin_frame`] once, then feed every
/// platform event via [`Self::feed`], then query actions/axes. Held
/// state is tracked globally across contexts; only the active
/// context's actions are queryable or record edges.
#[derive(Clone, Debug)]
pub struct InputState {
    map: InputMap,
    held_keys: HashSet<KeyCode>,
    held_mouse: HashSet<MouseButton>,
    just_pressed_actions: HashSet<ActionId>,
    just_released_actions: HashSet<ActionId>,
}

impl Default for InputState {
    fn default() -> Self {
        Self::new(InputMap::new())
    }
}

impl InputState {
    /// Wrap a configured [`InputMap`] (contexts, bindings, and active
    /// context are preserved).
    #[must_use]
    pub fn new(map: InputMap) -> Self {
        Self {
            map,
            held_keys: HashSet::new(),
            held_mouse: HashSet::new(),
            just_pressed_actions: HashSet::new(),
            just_released_actions: HashSet::new(),
        }
    }

    /// The underlying map (bindings/contexts).
    #[must_use]
    pub fn map(&self) -> &InputMap {
        &self.map
    }

    /// Mutable map access for binding/rebinding and context switches.
    /// Mutations do not themselves create press/release edges: an
    /// action bound while its key is already held reads down
    /// immediately, with `just_pressed` still `false`.
    pub fn map_mut(&mut self) -> &mut InputMap {
        &mut self.map
    }

    /// Make a context active by name. See
    /// [`InputMap::set_active_context`]; switching creates no edges.
    ///
    /// # Errors
    /// [`InputError::UnknownContext`] if `name` does not exist.
    pub fn set_active_context(&mut self, name: &str) -> Result<(), InputError> {
        self.map.set_active_context(name)
    }

    /// Name of the active context, if any.
    #[must_use]
    pub fn active_context_name(&self) -> Option<&str> {
        self.map.active_context_name()
    }

    /// Start a new frame: clears the just-pressed/just-released edge
    /// sets. Held controls are unaffected.
    pub fn begin_frame(&mut self) {
        self.just_pressed_actions.clear();
        self.just_released_actions.clear();
    }

    /// Feed one abstract event. Updates held sets and records edges
    /// for active-context actions whose down-state transitions because
    /// of this event. Repeat presses of held controls and releases of
    /// non-held controls change nothing.
    pub fn feed(&mut self, event: InputEvent) {
        let before = self.down_action_ids();
        match event {
            InputEvent::KeyPressed(key) => {
                self.held_keys.insert(key);
            }
            InputEvent::KeyReleased(key) => {
                self.held_keys.remove(&key);
            }
            InputEvent::MousePressed(button) => {
                self.held_mouse.insert(button);
            }
            InputEvent::MouseReleased(button) => {
                self.held_mouse.remove(&button);
            }
            InputEvent::FocusLost => {
                self.held_keys.clear();
                self.held_mouse.clear();
            }
        }
        let after = self.down_action_ids();
        for id in after.difference(&before) {
            self.just_pressed_actions.insert(*id);
        }
        for id in before.difference(&after) {
            self.just_released_actions.insert(*id);
        }
    }

    /// Raw physical state of a control, independent of contexts and
    /// bindings.
    #[must_use]
    pub fn control_down(&self, control: Control) -> bool {
        match control {
            Control::Key(key) => self.held_keys.contains(&key),
            Control::Mouse(button) => self.held_mouse.contains(&button),
        }
    }

    /// Is the named action (in the active context) currently down?
    /// Unknown actions and "no active context" yield `false`
    /// (documented lenient query).
    #[must_use]
    pub fn is_down(&self, action_name: &str) -> bool {
        self.map
            .active_context_ref()
            .and_then(|ctx| ctx.action_by_name(action_name))
            .is_some_and(|action| self.action_is_down(action))
    }

    /// Did the named action transition to down during this frame?
    /// Unknown actions yield `false`.
    #[must_use]
    pub fn just_pressed(&self, action_name: &str) -> bool {
        self.map
            .active_context_ref()
            .and_then(|ctx| ctx.action_by_name(action_name))
            .is_some_and(|action| self.just_pressed_actions.contains(&action.id))
    }

    /// Did the named action transition to up during this frame?
    /// Unknown actions yield `false`.
    #[must_use]
    pub fn just_released(&self, action_name: &str) -> bool {
        self.map
            .active_context_ref()
            .and_then(|ctx| ctx.action_by_name(action_name))
            .is_some_and(|action| self.just_released_actions.contains(&action.id))
    }

    /// [`Self::is_down`] by [`ActionId`]. Ids belonging to an inactive
    /// context (or removed actions) yield `false`.
    #[must_use]
    pub fn is_down_by_id(&self, action: ActionId) -> bool {
        self.map
            .active_context_ref()
            .and_then(|ctx| ctx.actions.iter().find(|a| a.id == action))
            .is_some_and(|found| self.action_is_down(found))
    }

    /// [`Self::just_pressed`] by [`ActionId`]; inactive-context and
    /// removed ids yield `false`.
    #[must_use]
    pub fn just_pressed_by_id(&self, action: ActionId) -> bool {
        self.map
            .active_context_ref()
            .and_then(|ctx| ctx.actions.iter().find(|a| a.id == action))
            .is_some_and(|found| self.just_pressed_actions.contains(&found.id))
    }

    /// [`Self::just_released`] by [`ActionId`]; inactive-context and
    /// removed ids yield `false`.
    #[must_use]
    pub fn just_released_by_id(&self, action: ActionId) -> bool {
        self.map
            .active_context_ref()
            .and_then(|ctx| ctx.actions.iter().find(|a| a.id == action))
            .is_some_and(|found| self.just_released_actions.contains(&found.id))
    }

    /// Digital axis value for the named axis in the active context:
    /// exactly `-1.0`, `0.0` (neither/both poles held), or `1.0`.
    /// Unknown axes and "no active context" yield `0.0`.
    #[must_use]
    pub fn axis(&self, axis_name: &str) -> f32 {
        self.map
            .active_context_ref()
            .and_then(|ctx| ctx.axis_by_name(axis_name))
            .map_or(0.0, |axis| self.axis_value(axis))
    }

    /// [`Self::axis`] by [`AxisId`]; inactive-context and removed ids
    /// yield `0.0`.
    #[must_use]
    pub fn axis_by_id(&self, axis: AxisId) -> f32 {
        self.map
            .active_context_ref()
            .and_then(|ctx| ctx.axes.iter().find(|a| a.id == axis))
            .map_or(0.0, |found| self.axis_value(found))
    }

    /// Stored deadzone for the named axis in the active context, or
    /// `None` if there is no such axis.
    #[must_use]
    pub fn axis_deadzone(&self, axis_name: &str) -> Option<f32> {
        self.map
            .active_context_ref()
            .and_then(|ctx| ctx.axis_by_name(axis_name))
            .map(|axis| axis.deadzone)
    }

    fn action_is_down(&self, action: &Action) -> bool {
        action
            .bindings
            .iter()
            .any(|binding| binding.is_satisfied(|control| self.control_down(control)))
    }

    fn axis_value(&self, axis: &AxisBinding) -> f32 {
        match (
            self.control_down(axis.negative),
            self.control_down(axis.positive),
        ) {
            (false, true) => 1.0,
            (true, false) => -1.0,
            _ => 0.0,
        }
    }

    /// Ids of currently-down actions in the active context (empty
    /// when no context is active).
    fn down_action_ids(&self) -> HashSet<ActionId> {
        let mut down = HashSet::new();
        if let Some(ctx) = self.map.active_context_ref() {
            for action in &ctx.actions {
                if self.action_is_down(action) {
                    down.insert(action.id);
                }
            }
        }
        down
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() < 1e-6,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn deadzone_rescales_and_zeroes() {
        // 0.5 with dz 0.25 -> (0.5-0.25)/(1-0.25) = 1/3.
        approx(axis_with_deadzone(0.5, 0.25), 1.0 / 3.0);
        approx(axis_with_deadzone(-0.5, 0.25), -1.0 / 3.0);
        approx(axis_with_deadzone(0.1, 0.25), 0.0);
        approx(axis_with_deadzone(0.25, 0.25), 0.0);
        approx(axis_with_deadzone(1.0, 0.25), 1.0);
        approx(axis_with_deadzone(-1.0, 0.25), -1.0);
        approx(axis_with_deadzone(0.4, 0.0), 0.4);
        approx(axis_with_deadzone(2.0, 0.25), 1.0);
        approx(axis_with_deadzone(-2.0, 0.25), -1.0);
        approx(axis_with_deadzone(0.9, 1.0), 0.0);
        approx(axis_with_deadzone(f32::NAN, 0.25), 0.0);
        approx(axis_with_deadzone(0.5, f32::NAN), 0.5);
        approx(axis_with_deadzone(0.5, -1.0), 0.5);
    }

    #[test]
    fn first_ids_are_sequential_from_zero() {
        let mut map = InputMap::new();
        let ctx = map.add_context("gameplay").expect("context");
        assert_eq!(ctx, ContextId(0));
        let first = map
            .bind(ctx, "jump", Control::Key(KeyCode::Space))
            .expect("bind");
        let second = map
            .bind(ctx, "fire", Control::Mouse(MouseButton::Left))
            .expect("bind");
        assert_eq!(first, ActionId(0));
        assert_eq!(second, ActionId(1));
    }

    #[test]
    fn error_display_is_non_empty() {
        let errors = [
            InputError::DuplicateContext("gameplay".to_owned()),
            InputError::UnknownContext("menu".to_owned()),
            InputError::BindingConflict {
                control: Control::Key(KeyCode::Space),
                existing_action: "jump".to_owned(),
            },
            InputError::InvalidChord,
        ];
        for error in &errors {
            assert!(error.to_string().len() > 10, "display for {error:?}");
        }
    }
}
