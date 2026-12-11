//! Dabi runtime UI (Tier 3b, ADR-0012 first slice).
//!
//! Retained `Element` tree laid out with taffy (hidden behind our own
//! [`LayoutStyle`]/[`FlexDirection`] types), text shaped/measured with
//! cosmic-text, glyphs rasterized through cosmic-text's swash path into
//! a single-page CPU [`GlyphAtlas`], and drawn through `dabi_render`
//! sprites. Rendering requires a [`SpriteRenderer`] built with
//! `dabi_render::SpriteBlend::Alpha` — with the default `Replace`
//! blend, glyph masks would overwrite the background as white boxes.
//!
//! Slice-2 scope, honestly: layout + shaping + atlas + offscreen
//! pixels, plus pointer hit-testing, button press/click events, and
//! keyboard focus over buttons and text inputs (see [`UiState`],
//! [`hit_test`], [`apply_key_to_tree`]). Text inputs have a real
//! caret (`UiState::cursor`, char index, `None` = end): movement
//! keys (`Left`/`Right`/`Home`/`End`), mid-text insert/delete, and
//! click-to-position via [`apply_pointer_to_tree`] /
//! [`UiRenderer::handle_pointer`] (tree-aware tier). Still deferred
//! in v1: selection / shift-extend, IME/composition, caret blink
//! (ADR-0012 §6).
//! Still deferred: IME, localization, themes, and virtualized lists.
//! Pointer input is left-button only in v1 (see [`PointerEvent`] /
//! [`UiKey`]).
//!
//! Performance (v1, documented): the free functions
//! ([`compute_layout`], [`prepare_draws`], [`render_to_image`]) create
//! a fresh cosmic-text `FontSystem` (which scans host fonts) on every
//! call, and `render_to_image` re-uploads the whole atlas page as a
//! GPU texture on every call. Prefer [`UiRenderer`], which owns one
//! `FontSystem`/`SwashCache` for the application's lifetime (its
//! atlas page is still re-uploaded per render call in v1).
//! [`GlyphAtlas`] is a single fixed-size page (1024x1024 by default);
//! glyphs past the page end fail with [`UiError::AtlasFull`].

#![forbid(unsafe_code)]

use std::collections::HashMap;

use cosmic_text::{Attrs, Buffer, CacheKey, FontSystem, Metrics, Shaping, SwashCache};
use dabi_math::{Mat4, Transform2, Vec2, Vec3, orthographic_rh};
use dabi_render::{RenderedImage, SpriteDraw, SpriteRenderer, SpriteTexture, sprite_mvp};
use taffy::prelude::{AvailableSpace, auto, length};

/// Font size (px) used to measure/draw `Button` labels in v1
/// (`Element::Button` carries no font size of its own).
pub const BUTTON_FONT_SIZE: f32 = 16.0;

/// Base `Button` background color (linear RGBA sprite-tint space),
/// drawn as a [`UiDraw::SolidRect`] behind the label glyphs.
pub const BUTTON_BG_COLOR: [f32; 4] = [0.25, 0.25, 0.30, 1.0];

/// RGB multiplier for a hovered button's background (clamped to
/// `1.0`; alpha unchanged). Pressed takes precedence over hovered.
pub const BUTTON_BG_HOVER_FACTOR: f32 = 1.3;

/// RGB multiplier for a pressed button's background (alpha
/// unchanged).
pub const BUTTON_BG_PRESSED_FACTOR: f32 = 0.7;

/// Focus outline color (linear RGBA) for the focused button.
pub const BUTTON_FOCUS_OUTLINE_COLOR: [f32; 4] = [0.4, 0.6, 1.0, 1.0];

/// Focus outline thickness in px, drawn *inside* the button rect
/// edges (after the background, before the label glyphs).
pub const BUTTON_FOCUS_OUTLINE_THICKNESS: f32 = 2.0;

/// Font size (px) used to measure/draw `TextInput` text in v1
/// (`Element::TextInput` carries no font size of its own; mirrors
/// [`BUTTON_FONT_SIZE`]).
pub const TEXT_INPUT_FONT_SIZE: f32 = 16.0;

/// Base `TextInput` background color (linear RGBA sprite-tint
/// space), drawn as a [`UiDraw::SolidRect`] behind the text.
/// Focus only adds the accent outline (same color/thickness as
/// buttons — see [`BUTTON_FOCUS_OUTLINE_COLOR`]).
pub const TEXT_INPUT_BG_COLOR: [f32; 4] = [0.15, 0.15, 0.18, 1.0];

/// Color of a `TextInput`'s value glyphs (linear RGBA).
pub const TEXT_INPUT_TEXT_COLOR: [f32; 4] = [0.9, 0.9, 0.9, 1.0];

/// Color of a `TextInput`'s placeholder glyphs, shown only while
/// the value is empty (linear RGBA; dimmer than the value color).
pub const TEXT_INPUT_PLACEHOLDER_COLOR: [f32; 4] = [0.5, 0.5, 0.55, 1.0];

/// Color of the focused `TextInput` caret (linear RGBA).
pub const TEXT_INPUT_CARET_COLOR: [f32; 4] = [0.9, 0.9, 0.9, 1.0];

/// Caret width in px for a focused `TextInput`. Caret height is
/// one line (`TEXT_INPUT_FONT_SIZE * 1.25`).
pub const TEXT_INPUT_CARET_WIDTH: f32 = 2.0;

/// Line-height factor for shaped text: `line_height = font_size * 1.25`
/// (the probe's 24px/30px metrics ratio).
const LINE_HEIGHT_FACTOR: f32 = 1.25;

/// Maximum retained-tree depth accepted by validation (recursion guard).
const MAX_DEPTH: usize = 256;

/// Pixel coordinates are bounded by glyph metrics / page sizes far
/// below f32's exact-integer range in any realistic page, so the
/// precision-loss lint does not apply (documented cast).
#[allow(clippy::cast_precision_loss)]
fn i32_px(value: i32) -> f32 {
    value as f32
}

/// See [`i32_px`].
#[allow(clippy::cast_precision_loss)]
fn u32_px(value: u32) -> f32 {
    value as f32
}

/// See [`i32_px`].
#[allow(clippy::cast_precision_loss)]
fn usize_px(value: usize) -> f32 {
    value as f32
}

/// Errors returned by `dabi_ui`.
#[derive(Debug, thiserror::Error)]
pub enum UiError {
    /// Layout or validation failed (message describes the cause).
    #[error("layout failed: {0}")]
    Layout(String),
    /// The single-page glyph atlas has no room for a glyph.
    #[error("glyph atlas page full")]
    AtlasFull,
    /// An `Image` element referenced a texture index that is out of
    /// range for the caller's texture slice.
    #[error("image texture index {0} out of range")]
    TextureIndexOutOfRange(usize),
    /// The underlying `dabi_render` operation failed.
    #[error(transparent)]
    Render(#[from] dabi_render::RenderError),
}

/// Main-axis direction of a flex container (our mirror of taffy's).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FlexDirection {
    /// Children flow along +X.
    Row,
    /// Children flow along +Y (the default, CSS-like stacking).
    #[default]
    Column,
}

/// Layout style for an [`Element`]: our own mirror struct, converted
/// internally to `taffy::Style` (taffy types never appear in this
/// crate's public API, per ADR-0012 Decision 3).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct LayoutStyle {
    /// Fixed width in px, or `None` for auto (content/flex sized).
    pub width: Option<f32>,
    /// Fixed height in px, or `None` for auto.
    pub height: Option<f32>,
    /// Flex-grow factor (0 = does not grow). Must be finite, >= 0.
    pub flex_grow: f32,
    /// Main-axis direction (only meaningful for `Container`s).
    pub direction: FlexDirection,
    /// Uniform padding in px applied to all four sides (>= 0).
    pub padding: f32,
    /// Gap between items in px (>= 0).
    pub gap: f32,
    /// Take the element out of flow, positioned by `left`/`top`.
    pub position_absolute: bool,
    /// Absolute `left` inset in px (relative to the root, the v1
    /// containing block — see crate docs in `compute_layout`).
    pub left: Option<f32>,
    /// Absolute `top` inset in px.
    pub top: Option<f32>,
}

/// Discriminant identifying which `Element` variant a
/// [`ComputedRect`] belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElementKind {
    /// `Element::Container`
    Container,
    /// `Element::Text`
    Text,
    /// `Element::Image`
    Image,
    /// `Element::Button`, carrying the button's opaque `id` so
    /// hit-testing / focus can resolve a click from a
    /// [`ComputedLayout`] alone (slice 2).
    Button {
        /// Opaque caller id of the button element.
        id: u32,
    },
    /// `Element::TextInput`, carrying the input's opaque `id` so
    /// focus/key handling can resolve an edit target from a
    /// [`ComputedLayout`] alone.
    TextInput {
        /// Opaque caller id of the text-input element.
        id: u32,
    },
}

/// One node of the retained UI tree.
#[derive(Debug, Clone, PartialEq)]
pub enum Element {
    /// A flex container laying out `children`.
    Container {
        /// Layout style of this container.
        style: LayoutStyle,
        /// Child elements, in layout (and paint) order.
        children: Vec<Element>,
    },
    /// A shaped text leaf. `color` is linear-space `[r, g, b, a]`
    /// (the sprite pipeline's tint space).
    Text {
        /// Layout style of this text leaf.
        style: LayoutStyle,
        /// The literal string (localization is a later phase).
        text: String,
        /// Font size in px; line height is `font_size * 1.25`.
        font_size: f32,
        /// Linear RGBA tint applied to every glyph.
        color: [f32; 4],
    },
    /// An image leaf drawn from the caller-provided texture slice:
    /// at render time `texture_index` indexes the `textures` slice
    /// passed to [`render_to_image`] (the glyph atlas is internal
    /// and never occupies an index in that slice).
    Image {
        /// Layout style of this image leaf.
        style: LayoutStyle,
        /// Index into the caller's `textures` slice.
        texture_index: usize,
    },
    /// A button: a solid background ([`BUTTON_BG_COLOR`], hover /
    /// press shaded per [`UiState`]) with its label drawn in white
    /// at [`BUTTON_FONT_SIZE`], plus an optional focus outline.
    /// Pointer/keyboard interaction is slice 2: see [`UiState`]
    /// (`handle_pointer` / `handle_key` emit [`UiEvent::Clicked`]).
    Button {
        /// Layout style of this button.
        style: LayoutStyle,
        /// Label text.
        label: String,
        /// Opaque caller id surfaced in [`UiEvent::Clicked`].
        id: u32,
    },
    /// A single-line text input: a solid background
    /// ([`TEXT_INPUT_BG_COLOR`], plus the button focus outline
    /// while focused) with its `value` glyphs drawn in
    /// [`TEXT_INPUT_TEXT_COLOR`] at [`TEXT_INPUT_FONT_SIZE`] — or,
    /// while `value` is empty, its `placeholder` in
    /// [`TEXT_INPUT_PLACEHOLDER_COLOR`]. A focused input draws a
    /// caret ([`TEXT_INPUT_CARET_COLOR`]) at the cursor (see
    /// [`UiState::cursor`]; `None` = end of text).
    ///
    /// Editing (documented v1): characters insert at the cursor,
    /// `Backspace` deletes before it, `Delete` deletes at it, and
    /// `Left`/`Right`/`Home`/`End` move it; click-to-position is
    /// available through the tree-aware pointer tier (see
    /// [`apply_pointer_to_tree`]). There is no selection /
    /// shift-extend and no IME or composition (deferred per
    /// ADR-0012 §6). Edits flow through
    /// [`apply_key_to_tree`], which mutates `value` in the tree
    /// (the tree — not [`UiState`] — owns the text) and emits
    /// [`UiEvent::TextChanged`] / [`UiEvent::TextSubmitted`].
    TextInput {
        /// Layout style of this text input.
        style: LayoutStyle,
        /// Opaque caller id surfaced in the text events.
        id: u32,
        /// Current editable text (mutated by [`apply_key_to_tree`]).
        value: String,
        /// Hint text shown while `value` is empty. Also drives the
        /// auto width when `style.width` is `None` (see
        /// `compute_layout` docs): measured width is the wider of
        /// `value` and `placeholder`, so an empty input with a
        /// placeholder still has a visible, clickable rect.
        placeholder: String,
    },
}

impl Element {
    /// The layout style shared by every variant.
    #[must_use]
    pub fn style(&self) -> &LayoutStyle {
        match self {
            Self::Container { style, .. }
            | Self::Text { style, .. }
            | Self::Image { style, .. }
            | Self::Button { style, .. }
            | Self::TextInput { style, .. } => style,
        }
    }

    /// Which variant this element is.
    #[must_use]
    pub fn kind(&self) -> ElementKind {
        match self {
            Self::Container { .. } => ElementKind::Container,
            Self::Text { .. } => ElementKind::Text,
            Self::Image { .. } => ElementKind::Image,
            Self::Button { id, .. } => ElementKind::Button { id: *id },
            Self::TextInput { id, .. } => ElementKind::TextInput { id: *id },
        }
    }
}

/// A retained UI tree (thin wrapper around the root [`Element`];
/// most callers pass `&Element` directly to the free functions).
#[derive(Debug, Clone, PartialEq)]
pub struct UiTree {
    /// The root element.
    pub root: Element,
}

impl UiTree {
    /// Wraps `root` as a tree.
    #[must_use]
    pub fn new(root: Element) -> Self {
        Self { root }
    }

    /// Computes the layout of this tree (see [`compute_layout`]).
    ///
    /// # Errors
    ///
    /// Returns [`UiError`] on invalid styles or taffy failure.
    pub fn compute_layout(
        &self,
        available_width: f32,
        available_height: f32,
    ) -> Result<ComputedLayout, UiError> {
        compute_layout(&self.root, available_width, available_height)
    }
}

/// One laid-out element rect: absolute (root-relative) position and
/// size in UI pixels, origin at the root's top-left, Y down.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ComputedRect {
    /// Absolute X (left edge).
    pub x: f32,
    /// Absolute Y (top edge).
    pub y: f32,
    /// Width in px.
    pub width: f32,
    /// Height in px.
    pub height: f32,
    /// Which element variant this rect belongs to.
    pub kind: ElementKind,
}

/// The result of [`compute_layout`]: one [`ComputedRect`] per element
/// in pre-order (the order a pre-order walk of the tree visits).
#[derive(Debug, Clone, PartialEq)]
pub struct ComputedLayout {
    /// Rects in pre-order, parallel to a pre-order element walk.
    pub rects: Vec<ComputedRect>,
}

impl ComputedRect {
    /// The `Button` id of this rect, or `None` for non-button rects.
    #[must_use]
    pub fn button_id(&self) -> Option<u32> {
        match self.kind {
            ElementKind::Button { id } => Some(id),
            _ => None,
        }
    }

    /// The `TextInput` id of this rect, or `None` for
    /// non-text-input rects.
    #[must_use]
    pub fn text_input_id(&self) -> Option<u32> {
        match self.kind {
            ElementKind::TextInput { id } => Some(id),
            _ => None,
        }
    }

    /// Whether this rect takes keyboard focus (`Button` and
    /// `TextInput` kinds; Tab order is pre-order among these).
    #[must_use]
    pub fn is_focusable(&self) -> bool {
        matches!(
            self.kind,
            ElementKind::Button { .. } | ElementKind::TextInput { .. }
        )
    }
}

/// A pointer event in UI pixels (root-relative, Y down). Left button
/// only in v1 (documented limitation): there is no button/chord
/// field, and right/middle presses are not modelled.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PointerEvent {
    /// Pointer moved to `(x, y)`.
    Moved {
        /// Absolute X in UI pixels.
        x: f32,
        /// Absolute Y in UI pixels.
        y: f32,
    },
    /// Left button pressed at `(x, y)`.
    Pressed {
        /// Absolute X in UI pixels.
        x: f32,
        /// Absolute Y in UI pixels.
        y: f32,
    },
    /// Left button released at `(x, y)`.
    Released {
        /// Absolute X in UI pixels.
        x: f32,
        /// Absolute Y in UI pixels.
        y: f32,
    },
}

/// A keyboard key relevant to UI focus/activation/editing (v1 set
/// only). IME/composition keys are deferred, not modelled here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UiKey {
    /// Move focus to the next focusable rect (button or text
    /// input), wrapping.
    Tab,
    /// Move focus to the previous focusable rect, wrapping.
    ShiftTab,
    /// Activate the focused button, or submit the focused text
    /// input (see [`apply_key_to_tree`]).
    Enter,
    /// Activate the focused button — unless a text input is
    /// focused, in which case it edits as `Char(' ')` (text-input
    /// precedence; see [`apply_key_to_tree`]). V1 simplification:
    /// activation happens directly on this key event (no key-up
    /// semantics).
    Space,
    /// Clear focus and any pressed-button state.
    Escape,
    /// A character key. Inserts at the cursor of the focused text
    /// input in [`apply_key_to_tree`] when `!c.is_control()`;
    /// control characters are ignored there. No-op without a text
    /// input.
    Char(char),
    /// Delete the character before the cursor of the focused text
    /// input (cursor moves one char left). No-op without a text
    /// input, and no event at cursor 0.
    Backspace,
    /// Move the focused text input's cursor one char left
    /// (clamped at 0). Cursor-only: never emits an event. Only
    /// meaningful through [`apply_key_to_tree`]; no-op in the
    /// tree-less [`UiState::handle_key`].
    Left,
    /// Move the focused text input's cursor one char right
    /// (clamped at the end). Cursor-only: never emits an event.
    /// Only meaningful through [`apply_key_to_tree`].
    Right,
    /// Move the focused text input's cursor to 0. Cursor-only:
    /// never emits an event. Only meaningful through
    /// [`apply_key_to_tree`].
    Home,
    /// Move the focused text input's cursor to the end
    /// (`cursor = None`). Cursor-only: never emits an event. Only
    /// meaningful through [`apply_key_to_tree`].
    End,
    /// Forward-delete the character at the cursor of the focused
    /// text input (cursor index unchanged). No-op without a text
    /// input, and no event at the end. Only meaningful through
    /// [`apply_key_to_tree`].
    Delete,
}

/// An event emitted by interaction handling ([`UiState`] /
/// [`apply_key_to_tree`] / [`UiRenderer`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UiEvent {
    /// The button with this opaque id was clicked (pointer
    /// press-in/release-in on the same button, or Enter/Space
    /// while it is focused).
    Clicked {
        /// Opaque id of the clicked `Element::Button`.
        id: u32,
    },
    /// The text input with this opaque id changed value (a
    /// character was inserted at / deleted around the cursor). The
    /// tree element already holds `value`; this event mirrors it
    /// for the caller's convenience. Cursor-only moves emit no
    /// event.
    TextChanged {
        /// Opaque id of the edited `Element::TextInput`.
        id: u32,
        /// The input's new full value after the edit.
        value: String,
    },
    /// Enter was pressed in the focused text input. The value is
    /// unchanged; single-line inputs do not insert a newline.
    TextSubmitted {
        /// Opaque id of the submitted `Element::TextInput`.
        id: u32,
        /// The input's value at submission.
        value: String,
    },
}

/// Interactive state for a [`ComputedLayout`]: which rect is
/// hovered / focused (pre-order indices into
/// [`ComputedLayout::rects`]), which button id (if any) is
/// currently pressed, and the text-input caret (see
/// [`cursor`](Self::cursor)). Owned by [`UiRenderer`] as
/// [`UiRenderer::state`]; the free functions take a `&UiState`
/// (caret excluded where noted: the tree-less tier cannot
/// position it within text).
#[derive(Default, Clone, Debug, PartialEq)]
pub struct UiState {
    /// Pre-order rect index under the pointer, if any.
    pub hovered: Option<usize>,
    /// Pre-order rect index holding keyboard focus (buttons and
    /// text inputs in v1), if any.
    pub focused: Option<usize>,
    /// Opaque id of the button currently pressed, if any.
    pub pressed_button: Option<u32>,
    /// Caret position in the focused text input as a **char**
    /// index into its `value` (0..=char count, Unicode scalar
    /// values — not bytes). `None` is the end-of-text sentinel:
    /// it resolves to the char count at use, so it stays correct
    /// as the value grows, and it is also the reset value on every
    /// focus change (press / `Tab` / `ShiftTab` onto a text input,
    /// or focus leaving text). Cursor-affecting operations
    /// canonicalize: a position that lands at the end is stored
    /// as `None`, any other position as `Some(index)`; a stale
    /// `Some(index)` past the end (value shrunk externally) is
    /// clamped to the char count at use. Only meaningful while a
    /// text input is focused (see [`apply_key_to_tree`]).
    pub cursor: Option<usize>,
}

/// Hit-tests `(x, y)` (UI pixels) against `layout`: the **last**
/// rect in pre-order containing the point wins (later siblings
/// paint on top). Containment is half-open:
/// `[rect.x, rect.x + width) x [rect.y, rect.y + height)`, so a
/// point exactly on the right/bottom edge misses. Zero-size (or
/// negative-size) rects never hit. Returns the pre-order index.
#[must_use]
pub fn hit_test(layout: &ComputedLayout, x: f32, y: f32) -> Option<usize> {
    layout
        .rects
        .iter()
        .enumerate()
        .rev()
        .find_map(|(index, rect)| {
            if rect.width <= 0.0 || rect.height <= 0.0 {
                return None;
            }
            (x >= rect.x && x < rect.x + rect.width && y >= rect.y && y < rect.y + rect.height)
                .then_some(index)
        })
}

impl UiState {
    /// Handles a pointer event against `layout`, updating
    /// `hovered` / `focused` / `pressed_button` and returning a
    /// [`UiEvent`] when a click completes.
    ///
    /// Semantics (v1):
    /// - `Moved`: `hovered = hit_test(..)`; pressed unchanged.
    /// - `Pressed`: `hovered = hit_test(..)`; pressing a `Button`
    ///   sets `pressed_button` to its id **and** focuses its rect
    ///   (click focuses, documented); pressing a `TextInput`
    ///   focuses its rect with `pressed_button = None` (text
    ///   inputs focus but never press); pressing anywhere else
    ///   clears `pressed_button` (a new press supersedes) and
    ///   leaves focus unchanged.
    /// - Caret (`cursor`): this tree-less tier has no text values
    ///   to measure, so pressing a text input (or a button)
    ///   resets `cursor = None` (end sentinel — the documented
    ///   focus-change reset) and never positions the caret within
    ///   the text; pressing anywhere else leaves it unchanged.
    ///   Click-to-position lives in the tree-aware tier
    ///   ([`apply_pointer_to_tree`] / [`UiRenderer::handle_pointer`]),
    ///   which overrides the reset with the clicked char index.
    /// - `Released`: `hovered = hit_test(..)`; if a button was
    ///   pressed and the release hits a `Button` with the **same**
    ///   id, emits [`UiEvent::Clicked`]; `pressed_button` is
    ///   cleared in all cases.
    pub fn handle_pointer(&mut self, layout: &ComputedLayout, ev: PointerEvent) -> Option<UiEvent> {
        match ev {
            PointerEvent::Moved { x, y } => {
                self.hovered = hit_test(layout, x, y);
                None
            }
            PointerEvent::Pressed { x, y } => {
                let hit = hit_test(layout, x, y);
                self.hovered = hit;
                let hit_rect = hit.and_then(|index| layout.rects.get(index));
                if hit_rect.is_some_and(|rect| rect.text_input_id().is_some()) {
                    // Text inputs focus on press but never press.
                    // Focus change resets the caret to the end
                    // sentinel (tree-aware tier may then position
                    // it from the click x).
                    self.focused = hit;
                    self.pressed_button = None;
                    self.cursor = None;
                } else if let Some(id) = hit_rect.and_then(ComputedRect::button_id) {
                    self.pressed_button = Some(id);
                    self.focused = hit;
                    self.cursor = None;
                } else {
                    self.pressed_button = None;
                }
                None
            }
            PointerEvent::Released { x, y } => {
                let hit = hit_test(layout, x, y);
                self.hovered = hit;
                let pressed = self.pressed_button.take();
                let released_on = hit
                    .and_then(|index| layout.rects.get(index))
                    .and_then(ComputedRect::button_id);
                match (pressed, released_on) {
                    (Some(id), Some(released_id)) if id == released_id => {
                        Some(UiEvent::Clicked { id })
                    }
                    _ => None,
                }
            }
        }
    }

    /// Handles a keyboard key against `layout`, updating focus /
    /// pressed state and returning [`UiEvent::Clicked`] when
    /// Enter/Space activates the focused button.
    ///
    /// This tree-less handler owns no element values, so text
    /// editing keys need [`apply_key_to_tree`] instead:
    ///
    /// - `Tab` / `ShiftTab`: focus the next / previous focusable
    ///   rect (button or text input) in pre-order, wrapping; from
    ///   `None` (or a stale / non-focusable focus) `Tab` takes the
    ///   first focusable and `ShiftTab` the last. With no
    ///   focusables, focus becomes `None`. Every focus assignment
    ///   resets `cursor = None` (end sentinel — documented
    ///   focus-change reset).
    /// - `Enter` / `Space`: if the focused rect is a `Button`,
    ///   emits `Clicked` with its id (Space acts on the key event
    ///   directly — no key-up modelling in v1). On a focused text
    ///   input both return `None` here (no tree to read/submit);
    ///   [`apply_key_to_tree`] gives them their editing meaning.
    /// - `Char` / `Backspace` / `Left` / `Right` / `Home` / `End` /
    ///   `Delete`: always `None` here (no tree: cursor moves need
    ///   the value's char count to clamp); use
    ///   [`apply_key_to_tree`].
    /// - `Escape`: clears `focused`, `pressed_button`, and
    ///   `cursor`.
    pub fn handle_key(&mut self, layout: &ComputedLayout, key: UiKey) -> Option<UiEvent> {
        match key {
            UiKey::Escape => {
                self.focused = None;
                self.pressed_button = None;
                self.cursor = None;
                None
            }
            UiKey::Char(_)
            | UiKey::Backspace
            | UiKey::Left
            | UiKey::Right
            | UiKey::Home
            | UiKey::End
            | UiKey::Delete => None,
            UiKey::Enter | UiKey::Space => self
                .focused
                .and_then(|index| layout.rects.get(index))
                .and_then(ComputedRect::button_id)
                .map(|id| UiEvent::Clicked { id }),
            UiKey::Tab | UiKey::ShiftTab => {
                let focusables: Vec<usize> = layout
                    .rects
                    .iter()
                    .enumerate()
                    .filter_map(|(index, rect)| rect.is_focusable().then_some(index))
                    .collect();
                if focusables.is_empty() {
                    self.focused = None;
                    self.cursor = None;
                    return None;
                }
                let forward = key == UiKey::Tab;
                let current = self
                    .focused
                    .and_then(|focus| focusables.iter().position(|&item| item == focus));
                self.focused = Some(match current {
                    Some(position) if forward => focusables[(position + 1) % focusables.len()],
                    Some(position) => {
                        focusables[(position + focusables.len() - 1) % focusables.len()]
                    }
                    None if forward => focusables[0],
                    None => focusables[focusables.len() - 1],
                });
                // Focus change (incl. wrapping onto the same single
                // focusable) resets the caret to the end sentinel.
                self.cursor = None;
                None
            }
        }
    }
}

/// Finds the `value` of the first `Element::TextInput` with `id`
/// in pre-order, if any. Duplicate ids resolve to the first match
/// (documented; ids are caller-owned opaque values).
fn find_text_input_mut(element: &mut Element, id: u32) -> Option<&mut String> {
    match element {
        Element::TextInput {
            id: element_id,
            value,
            ..
        } if *element_id == id => Some(value),
        Element::Container { children, .. } => children
            .iter_mut()
            .find_map(|child| find_text_input_mut(child, id)),
        _ => None,
    }
}

/// Finds the `value` of the first `Element::TextInput` with `id`
/// in pre-order, if any (read-only mirror of
/// [`find_text_input_mut`]; duplicate ids resolve to the first).
fn find_text_input(element: &Element, id: u32) -> Option<&str> {
    match element {
        Element::TextInput {
            id: element_id,
            value,
            ..
        } if *element_id == id => Some(value),
        Element::Container { children, .. } => {
            children.iter().find_map(|child| find_text_input(child, id))
        }
        _ => None,
    }
}

/// Number of Unicode scalar values (`char`s) in `s` — the unit of
/// [`UiState::cursor`] (not bytes: `é` is 1 char / 2 bytes, an
/// emoji is 1 char / 4 bytes).
fn char_count(s: &str) -> usize {
    s.chars().count()
}

/// Byte offset of the `char_idx`-th char in `s` (its `char_indices`
/// start), or `s.len()` when `char_idx` is at/past the char count.
/// The result is always a char boundary, so it is safe to slice /
/// insert / remove at.
fn char_to_byte(s: &str, char_idx: usize) -> usize {
    s.char_indices()
        .nth(char_idx)
        .map_or(s.len(), |(byte, _)| byte)
}

/// Resolves the `cursor` sentinel to a concrete char index for a
/// value with `count` chars: `None` (end) resolves to `count`, and
/// a stale `Some(index)` past the end (value shrunk externally)
/// clamps to `count`. Resolution never mutates `state`.
fn resolve_cursor(cursor: Option<usize>, count: usize) -> usize {
    cursor.map_or(count, |index| index.min(count))
}

/// Stores char position `pos` (for a value with `count` chars) in
/// canonical form: at/past the end is stored as the `None` end
/// sentinel, anything else as `Some(pos)`.
fn store_cursor(state: &mut UiState, pos: usize, count: usize) {
    state.cursor = if pos >= count { None } else { Some(pos) };
}

/// Applies a keyboard key to `state` **and** the retained tree
/// `root` (the tree owns text values; [`UiState`] does not), and
/// returns the resulting [`UiEvent`], if any.
///
/// Focus precedence (documented): when the focused rect is a
/// `TextInput`, editing keys take the text path at the caret
/// ([`UiState::cursor`], resolved against the live value):
/// `Char(c)` with `!c.is_control()` inserts `c` at the cursor
/// (cursor advances one char; inserting at the end keeps the
/// `None` end sentinel), `Backspace` deletes the char before the
/// cursor (cursor retreats one; no-op at 0), `Delete` deletes the
/// char at the cursor (cursor index unchanged; no-op at the end),
/// `Left`/`Right`/`Home`/`End` move the cursor (clamped;
/// cursor-only, so they return `None` — the caller observes the
/// move through `state.cursor`), `Space` inserts `' '` (it does
/// **not** activate a button), and `Enter` emits
/// [`UiEvent::TextSubmitted`] with the unchanged value.
/// `Tab`/`ShiftTab`/`Escape` keep their usual focus semantics
/// (including the caret reset to `None` on focus assignment).
/// In every other case (focused button, no focus, stale focus)
/// the key delegates to [`UiState::handle_key`], so `Space`/
/// `Enter` still click a focused button and editing/movement
/// keys are no-ops there.
///
/// A focused text-input id that no longer exists in `root` (stale
/// focus after a tree change) yields `None` for editing and
/// movement keys — never a panic — and leaves the tree and the
/// cursor untouched.
pub fn apply_key_to_tree(
    state: &mut UiState,
    root: &mut Element,
    layout: &ComputedLayout,
    key: UiKey,
) -> Option<UiEvent> {
    let focused_text_input = state
        .focused
        .and_then(|index| layout.rects.get(index))
        .and_then(ComputedRect::text_input_id);
    let Some(id) = focused_text_input else {
        return state.handle_key(layout, key);
    };
    // Cursor-only movement: needs the live char count to resolve
    // and clamp the sentinel. Never emits an event.
    if matches!(key, UiKey::Left | UiKey::Right | UiKey::Home | UiKey::End) {
        let value = find_text_input_mut(root, id)?;
        let count = char_count(value);
        let current = resolve_cursor(state.cursor, count);
        let next = match key {
            UiKey::Left => current.saturating_sub(1),
            UiKey::Right => (current + 1).min(count),
            UiKey::Home => 0,
            // End (the guard above leaves only End here).
            _ => count,
        };
        store_cursor(state, next, count);
        return None;
    }
    let text_char = match key {
        UiKey::Char(c) if !c.is_control() => Some(c),
        UiKey::Space => Some(' '),
        _ => None,
    };
    if let Some(c) = text_char {
        let value = find_text_input_mut(root, id)?;
        let count = char_count(value);
        let current = resolve_cursor(state.cursor, count);
        value.insert(char_to_byte(value, current), c);
        store_cursor(state, current + 1, char_count(value));
        return Some(UiEvent::TextChanged {
            id,
            value: value.clone(),
        });
    }
    match key {
        UiKey::Backspace => {
            let value = find_text_input_mut(root, id)?;
            let count = char_count(value);
            let current = resolve_cursor(state.cursor, count);
            if current == 0 {
                return None;
            }
            // `current - 1` is a char index < count, so its byte
            // offset is that char's start boundary.
            let _deleted = value.remove(char_to_byte(value, current - 1));
            store_cursor(state, current - 1, count - 1);
            Some(UiEvent::TextChanged {
                id,
                value: value.clone(),
            })
        }
        UiKey::Delete => {
            let value = find_text_input_mut(root, id)?;
            let count = char_count(value);
            let current = resolve_cursor(state.cursor, count);
            if current >= count {
                return None;
            }
            let _deleted = value.remove(char_to_byte(value, current));
            // Cursor index unchanged (canonicalized to the end
            // sentinel when the new end is reached).
            store_cursor(state, current, count - 1);
            Some(UiEvent::TextChanged {
                id,
                value: value.clone(),
            })
        }
        UiKey::Enter => {
            let value = find_text_input_mut(root, id)?;
            Some(UiEvent::TextSubmitted {
                id,
                value: value.clone(),
            })
        }
        // Char(control) and Tab/ShiftTab/Escape: focus semantics
        // (or no-op for control characters) live in handle_key.
        _ => state.handle_key(layout, key),
    }
}

/// Char index in `value` for a click at absolute `x` over `rect`:
/// the nearest caret boundary at or before the click offset
/// (`x - rect.x`) — i.e. the largest char index whose shaped
/// prefix width is `<=` the offset. Each char prefix is shaped
/// separately (documented v1 cost: O(n^2) shaping for an n-char
/// input — fine for short single-line inputs; ligatures/contextual
/// forms spanning a prefix boundary also measure slightly
/// differently than in the full run, accepted in v1). A click at
/// or before the rect's left edge maps to 0; past the text end
/// maps to the char count.
fn cursor_char_index_for_x(
    fonts: &mut FontSystem,
    value: &str,
    rect: &ComputedRect,
    x: f32,
) -> usize {
    let count = char_count(value);
    let offset = x - rect.x;
    if count == 0 || offset <= 0.0 || !offset.is_finite() {
        return 0;
    }
    let mut best = 0_usize;
    for index in 1..=count {
        let prefix = &value[..char_to_byte(value, index)];
        let prefix_width = measure_text(fonts, prefix, TEXT_INPUT_FONT_SIZE, rect.width).0;
        if prefix_width <= offset {
            best = index;
        }
    }
    best
}

/// [`apply_pointer_to_tree`] with caller-owned fonts (the
/// [`UiRenderer`] path, reusing its long-lived `FontSystem`).
fn apply_pointer_to_tree_with_fonts(
    state: &mut UiState,
    root: &Element,
    layout: &ComputedLayout,
    ev: PointerEvent,
    fonts: &mut FontSystem,
) -> Option<UiEvent> {
    // Resolve the clicked caret position *before* delegating: the
    // tree-less tier resets `cursor = None` on a text-input press,
    // and the measured position below overrides that reset.
    let clicked_cursor = match ev {
        PointerEvent::Pressed { x, y } => hit_test(layout, x, y)
            .and_then(|index| layout.rects.get(index))
            .and_then(|rect| rect.text_input_id().map(|id| (id, *rect)))
            .and_then(|(id, rect)| {
                find_text_input(root, id).map(|value| {
                    (
                        cursor_char_index_for_x(fonts, value, &rect, x),
                        char_count(value),
                    )
                })
            }),
        PointerEvent::Moved { .. } | PointerEvent::Released { .. } => None,
    };
    let event = state.handle_pointer(layout, ev);
    if let Some((index, count)) = clicked_cursor {
        store_cursor(state, index, count);
    }
    event
}

/// Applies a pointer event to `state` **and** the retained tree
/// `root` (the tree-aware tier; see [`UiState::handle_pointer`]
/// for the base semantics). On `Pressed` over a text input, in
/// addition to focusing it, the caret is positioned from the
/// click x (see the `cursor_char_index_for_x` docs for the
/// measurement method and its O(n^2) v1 cost): stored as
/// `Some(char_index)`, or the `None` end sentinel when the click
/// lands at/past the text end. All other events/rects behave
/// exactly as the tree-less tier (including the focus-change
/// caret reset, which the click position overrides).
///
/// Creates a fresh cosmic-text `FontSystem` per call just to
/// measure prefix widths (documented v1 cost, like the other
/// free functions) — prefer [`UiRenderer::handle_pointer`],
/// which reuses its fonts.
pub fn apply_pointer_to_tree(
    state: &mut UiState,
    root: &Element,
    layout: &ComputedLayout,
    ev: PointerEvent,
) -> Option<UiEvent> {
    let mut fonts = FontSystem::new();
    apply_pointer_to_tree_with_fonts(state, root, layout, ev, &mut fonts)
}

/// One prepared draw command (pure CPU data; see [`prepare_draws`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum UiDraw {
    /// A single glyph quad from the glyph atlas.
    TextGlyph {
        /// Atlas UV rect `[offset_x, offset_y, size_x, size_y]` in
        /// `0..=1` page space (same convention as
        /// `dabi_render::SpriteDraw::uv_rect`).
        atlas_uv: [f32; 4],
        /// Destination rect `[x, y, width, height]` in UI pixels
        /// (top-left origin, Y down).
        dst: [f32; 4],
        /// Linear RGBA tint (the text element's color).
        color: [f32; 4],
    },
    /// An image quad from the caller's texture slice.
    Image {
        /// Index into the caller's `textures` slice.
        texture_index: usize,
        /// Destination rect `[x, y, width, height]` in UI pixels.
        dst: [f32; 4],
    },
    /// A solid-color rect (button backgrounds and focus outlines),
    /// drawn through a dedicated 1x1 white texture with `color` as
    /// the sprite tint (white texel x tint, alpha-blended).
    SolidRect {
        /// Destination rect `[x, y, width, height]` in UI pixels.
        dst: [f32; 4],
        /// Linear RGBA tint.
        color: [f32; 4],
    },
}

/// Single-page CPU glyph atlas (v1): one RGBA8 page, shelf-packed.
///
/// Glyphs are keyed by a string form of cosmic-text's `CacheKey`
/// (font id, glyph id, font-size bits, subpixel bins, weight, flags),
/// so the same glyph at a different integer position reuses its
/// raster, while subpixel-bin variants get their own entries (at
/// most 16 per glyph). `Mask` swash images are stored as white RGB
/// with the mask byte as alpha (tinted at draw time); `Color`
/// images are copied verbatim. Zero-size placements (e.g. spaces
/// and the zero-width clusters observed in `BiDi` shaping) emit no
/// entry and no quad.
///
/// Packing is a simple shelf/row packer: glyphs are placed left to
/// right on a shelf starting at `(cursor_x, cursor_y)`; when a glyph
/// does not fit the remaining shelf width it starts a new shelf
/// below the tallest glyph of the current shelf (plus 1px padding,
/// so linear filtering does not bleed between glyphs).
#[derive(Debug, Clone)]
pub struct GlyphAtlas {
    /// Tight-packed RGBA page (`width * height * 4` bytes, row 0 =
    /// top row). Unexposed regions are transparent black.
    pub page_rgba: Vec<u8>,
    /// Page width in pixels.
    pub width: u32,
    /// Page height in pixels.
    pub height: u32,
    cache: HashMap<String, [u32; 4]>,
    cursor_x: u32,
    cursor_y: u32,
    shelf_height: u32,
}

impl Default for GlyphAtlas {
    fn default() -> Self {
        Self::new()
    }
}

impl GlyphAtlas {
    /// A 1024x1024 single-page atlas (the v1 default page size).
    #[must_use]
    pub fn new() -> Self {
        Self::with_page_size(1024, 1024)
    }

    /// A single-page atlas of `width`x`height` pixels (for tests and
    /// constrained targets; non-zero sizes are expected — a zero
    /// dimension yields an empty page that fits nothing).
    #[must_use]
    pub fn with_page_size(width: u32, height: u32) -> Self {
        let bytes = usize::try_from(width)
            .ok()
            .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
            .and_then(|pixels| pixels.checked_mul(4))
            .unwrap_or(0);
        Self {
            page_rgba: vec![0; bytes],
            width,
            height,
            cache: HashMap::new(),
            cursor_x: 0,
            cursor_y: 0,
            shelf_height: 0,
        }
    }

    /// Number of glyph entries packed so far.
    #[must_use]
    pub fn len(&self) -> usize {
        self.cache.len()
    }

    /// `true` when no glyph has been packed yet (`len() == 0`).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.cache.is_empty()
    }

    /// Clears the page and the cache, resetting the shelf cursor.
    pub fn clear(&mut self) {
        self.page_rgba.iter_mut().for_each(|byte| *byte = 0);
        self.cache.clear();
        self.cursor_x = 0;
        self.cursor_y = 0;
        self.shelf_height = 0;
    }

    /// The cached `[x, y, width, height]` entry for `key`, if any.
    #[must_use]
    pub fn cached_entry(&self, key: &str) -> Option<[u32; 4]> {
        self.cache.get(key).copied()
    }

    /// Returns the `(x, y)` origin of the atlas rect for `key`,
    /// allocating a `width`x`height` shelf slot on first use.
    /// Returns `None` when the glyph does not fit the page (and
    /// changes nothing in that case) or when `width`/`height` is
    /// zero. A cache hit returns the existing origin regardless of
    /// the requested size (the key already encodes the glyph and
    /// its raster size).
    pub fn glyph_rect(&mut self, key: &str, width: u32, height: u32) -> Option<(u32, u32)> {
        self.glyph_entry(key, width, height)
            .map(|entry| (entry[0], entry[1]))
    }

    /// Like [`Self::glyph_rect`] but returns the full
    /// `[x, y, width, height]` entry.
    pub fn glyph_entry(&mut self, key: &str, width: u32, height: u32) -> Option<[u32; 4]> {
        if let Some(&entry) = self.cache.get(key) {
            return Some(entry);
        }
        if width == 0 || height == 0 || width > self.width || height > self.height {
            return None;
        }
        // Shelf fit, computed tentatively so a failed allocation
        // does not disturb the cursor state.
        let (mut x, mut y, mut shelf_h) = (self.cursor_x, self.cursor_y, self.shelf_height);
        if x + width > self.width {
            x = 0;
            y = y.checked_add(shelf_h + 1)?;
            shelf_h = 0;
        }
        if y + height > self.height {
            return None;
        }
        let entry = [x, y, width, height];
        self.cache.insert(key.to_owned(), entry);
        self.cursor_x = x + width + 1;
        self.cursor_y = y;
        self.shelf_height = shelf_h.max(height);
        Some(entry)
    }

    /// Copies a swash raster image into the page under `key`,
    /// allocating its shelf slot (see the type docs for the
    /// Mask/Color mapping). Returns the `[x, y, width, height]`
    /// entry, or `None` for zero-size placements and
    /// `SubpixelMask` content (unsupported in v1; the caller skips
    /// the quad). A cache hit returns the existing entry without
    /// re-copying.
    ///
    /// # Errors
    ///
    /// [`UiError::AtlasFull`] when the page has no room;
    /// [`UiError::Layout`] when the image data is shorter than its
    /// placement declares.
    pub(crate) fn insert_glyph_image(
        &mut self,
        key: &str,
        image: &cosmic_text::SwashImage,
    ) -> Result<Option<[u32; 4]>, UiError> {
        let width = image.placement.width;
        let height = image.placement.height;
        if width == 0 || height == 0 {
            return Ok(None);
        }
        if let Some(entry) = self.cached_entry(key) {
            return Ok(Some(entry));
        }
        let expected = match image.content {
            cosmic_text::SwashContent::SubpixelMask => return Ok(None),
            cosmic_text::SwashContent::Mask => usize::try_from(width)
                .ok()
                .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
                .ok_or_else(|| UiError::Layout("glyph placement size overflow".to_owned()))?,
            cosmic_text::SwashContent::Color => usize::try_from(width)
                .ok()
                .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
                .and_then(|pixels| pixels.checked_mul(4))
                .ok_or_else(|| UiError::Layout("glyph placement size overflow".to_owned()))?,
        };
        if image.data.len() < expected {
            return Err(UiError::Layout(format!(
                "swash image data ({} bytes) shorter than placement {}x{}",
                image.data.len(),
                width,
                height
            )));
        }
        let entry = self
            .glyph_entry(key, width, height)
            .ok_or(UiError::AtlasFull)?;
        let page_width = usize::try_from(self.width).unwrap_or(0);
        for row in 0..height {
            for col in 0..width {
                // Lengths were validated against the placement
                // above; `get` keeps this panic-free regardless.
                let dst = ((usize::try_from(entry[1] + row).unwrap_or(0) * page_width)
                    + usize::try_from(entry[0] + col).unwrap_or(0))
                    * 4;
                match image.content {
                    cosmic_text::SwashContent::Mask => {
                        let alpha = image
                            .data
                            .get(usize::try_from(row * width + col).unwrap_or(usize::MAX))
                            .copied()
                            .unwrap_or(0);
                        if let Some(texel) = self.page_rgba.get_mut(dst..dst + 4) {
                            texel.copy_from_slice(&[255, 255, 255, alpha]);
                        }
                    }
                    cosmic_text::SwashContent::Color => {
                        let src_start =
                            usize::try_from((row * width + col) * 4).unwrap_or(usize::MAX);
                        if let (Some(texel), Some(src)) = (
                            self.page_rgba.get_mut(dst..dst + 4),
                            image.data.get(src_start..src_start + 4),
                        ) {
                            texel.copy_from_slice(src);
                        }
                    }
                    cosmic_text::SwashContent::SubpixelMask => {}
                }
            }
        }
        Ok(Some(entry))
    }
}

/// Validates style numbers and text parameters recursively (also the
/// recursion-depth guard). All entry points run this before walking
/// the tree, so later walks can assume finite, in-range values.
fn validate_element(element: &Element, depth: usize) -> Result<(), UiError> {
    if depth > MAX_DEPTH {
        return Err(UiError::Layout(format!(
            "element tree deeper than {MAX_DEPTH} levels"
        )));
    }
    let style = element.style();
    let check_non_negative = |value: f32, name: &str| -> Result<(), UiError> {
        if !value.is_finite() || value < 0.0 {
            return Err(UiError::Layout(format!(
                "{name} must be finite and >= 0, got {value}"
            )));
        }
        Ok(())
    };
    let check_optional = |value: Option<f32>, name: &str| -> Result<(), UiError> {
        match value {
            Some(v) if !v.is_finite() => {
                Err(UiError::Layout(format!("{name} must be finite, got {v}")))
            }
            _ => Ok(()),
        }
    };
    for (value, name) in [
        (style.flex_grow, "flex_grow"),
        (style.padding, "padding"),
        (style.gap, "gap"),
    ] {
        check_non_negative(value, name)?;
    }
    // width/height are sizes: finite and >= 0 when present.
    if let Some(v) = style.width {
        check_non_negative(v, "width")?;
    }
    if let Some(v) = style.height {
        check_non_negative(v, "height")?;
    }
    check_optional(style.left, "left")?;
    check_optional(style.top, "top")?;
    match element {
        Element::Container { children, .. } => {
            for child in children {
                validate_element(child, depth + 1)?;
            }
        }
        Element::Text {
            font_size, color, ..
        } => {
            if !font_size.is_finite() || *font_size <= 0.0 {
                return Err(UiError::Layout(format!(
                    "font_size must be finite and > 0, got {font_size}"
                )));
            }
            if color.iter().any(|c| !c.is_finite()) {
                return Err(UiError::Layout(
                    "text color components must be finite".to_owned(),
                ));
            }
        }
        Element::Image { .. } | Element::Button { .. } | Element::TextInput { .. } => {}
    }
    Ok(())
}

/// Context attached to every taffy node: how a leaf measures itself.
/// `Text`/`Button`/`TextInput` leaves are measured by shaping with
/// cosmic-text; everything else measures as zero content (its size
/// comes from style / flex sizing).
#[derive(Debug, Clone)]
enum LeafMeasure {
    Empty,
    Text { text: String, font_size: f32 },
    Button { label: String },
    TextInput { value: String, placeholder: String },
}

/// Converts one [`LayoutStyle`] to a `taffy::Style` (private: taffy
/// types stay inside this crate). `is_root` forces `Relative`
/// positioning so the root is the containing block for absolutely
/// positioned descendants (probe-A semantics; nested positioned
/// containing blocks are not modelled in v1).
fn to_taffy_style(style: &LayoutStyle, is_root: bool) -> taffy::Style {
    let dimension = |value: Option<f32>| match value {
        Some(v) => length(v),
        None => auto(),
    };
    let inset_value = |value: Option<f32>| match value {
        Some(v) => length(v),
        None => auto(),
    };
    let padding = style.padding.max(0.0);
    taffy::Style {
        display: taffy::Display::Flex,
        position: if style.position_absolute && !is_root {
            taffy::Position::Absolute
        } else if is_root {
            taffy::Position::Relative
        } else {
            taffy::Position::Static
        },
        inset: taffy::Rect {
            left: inset_value(style.left),
            right: auto(),
            top: inset_value(style.top),
            bottom: auto(),
        },
        size: taffy::Size {
            width: dimension(style.width),
            height: dimension(style.height),
        },
        padding: taffy::Rect {
            left: length(padding),
            right: length(padding),
            top: length(padding),
            bottom: length(padding),
        },
        gap: taffy::Size {
            width: length(style.gap.max(0.0)),
            height: length(style.gap.max(0.0)),
        },
        flex_direction: match style.direction {
            FlexDirection::Row => taffy::FlexDirection::Row,
            FlexDirection::Column => taffy::FlexDirection::Column,
        },
        flex_grow: style.flex_grow.max(0.0),
        ..taffy::Style::default()
    }
}

/// Builds the taffy tree mirroring `element`; returns the taffy id
/// of `element`'s node. Children are built first (taffy needs ids
/// up front); the mapping back to elements happens in
/// [`collect_rects`], which walks both trees in parallel.
fn build_taffy_tree(
    element: &Element,
    tree: &mut taffy::TaffyTree<LeafMeasure>,
    is_root: bool,
) -> Result<taffy::NodeId, UiError> {
    match element {
        Element::Container { style, children } => {
            let mut child_ids = Vec::with_capacity(children.len());
            for child in children {
                child_ids.push(build_taffy_tree(child, tree, false)?);
            }
            tree.new_with_children(to_taffy_style(style, is_root), &child_ids)
                .map_err(|e| UiError::Layout(format!("taffy container creation failed: {e}")))
        }
        Element::Text {
            style,
            text,
            font_size,
            ..
        } => tree
            .new_leaf_with_context(
                to_taffy_style(style, is_root),
                LeafMeasure::Text {
                    text: text.clone(),
                    font_size: *font_size,
                },
            )
            .map_err(|e| UiError::Layout(format!("taffy text leaf creation failed: {e}"))),
        Element::Image { style, .. } => tree
            .new_leaf_with_context(to_taffy_style(style, is_root), LeafMeasure::Empty)
            .map_err(|e| UiError::Layout(format!("taffy image leaf creation failed: {e}"))),
        Element::Button { style, label, .. } => tree
            .new_leaf_with_context(
                to_taffy_style(style, is_root),
                LeafMeasure::Button {
                    label: label.clone(),
                },
            )
            .map_err(|e| UiError::Layout(format!("taffy button leaf creation failed: {e}"))),
        Element::TextInput {
            style,
            value,
            placeholder,
            ..
        } => tree
            .new_leaf_with_context(
                to_taffy_style(style, is_root),
                LeafMeasure::TextInput {
                    value: value.clone(),
                    placeholder: placeholder.clone(),
                },
            )
            .map_err(|e| UiError::Layout(format!("taffy text input leaf creation failed: {e}"))),
    }
}

/// Walks `element` and its taffy node in parallel (pre-order),
/// accumulating parent-relative taffy locations into absolute rects.
fn collect_rects(
    element: &Element,
    node: taffy::NodeId,
    parent_x: f32,
    parent_y: f32,
    tree: &taffy::TaffyTree<LeafMeasure>,
    out: &mut Vec<ComputedRect>,
) -> Result<(), UiError> {
    let layout = tree
        .layout(node)
        .map_err(|e| UiError::Layout(format!("taffy layout read failed: {e}")))?;
    let rect = ComputedRect {
        x: parent_x + layout.location.x,
        y: parent_y + layout.location.y,
        width: layout.size.width,
        height: layout.size.height,
        kind: element.kind(),
    };
    out.push(rect);
    if let Element::Container { children, .. } = element {
        let child_ids = tree
            .children(node)
            .map_err(|e| UiError::Layout(format!("taffy children read failed: {e}")))?;
        if child_ids.len() != children.len() {
            return Err(UiError::Layout(format!(
                "taffy child count {} != element child count {}",
                child_ids.len(),
                children.len()
            )));
        }
        for (child, child_id) in children.iter().zip(child_ids.iter()) {
            collect_rects(child, *child_id, rect.x, rect.y, tree, out)?;
        }
    }
    Ok(())
}

/// One shaped glyph, owned (cosmic `Buffer` borrows do not escape
/// the shaping call): the physical cache key plus integer position
/// relative to the text element's top-left.
#[derive(Debug, Clone, Copy)]
struct ShapedGlyph {
    cache_key: CacheKey,
    x: i32,
    y: i32,
}

/// Result of shaping one string at one wrap width.
struct ShapedText {
    glyphs: Vec<ShapedGlyph>,
    /// Widest shaped line width in px.
    width: f32,
    /// Number of laid-out lines.
    lines: usize,
    /// Line height in px (`font_size * 1.25`).
    line_height: f32,
}

/// Shapes `text` with cosmic-text at `font_size`, wrapping at
/// `wrap_width` (degenerate widths clamp to 1px). This is the probe
/// path: `Buffer::new` + `borrow_with` + `set_size` +
/// `set_text(Shaping::Advanced)` + `layout_runs()`, then
/// `LayoutGlyph::physical((0, run.line_y), 1.0)` per glyph — the
/// same calls `cosmic-text`'s own `Buffer::draw` makes.
fn shape_text(fonts: &mut FontSystem, text: &str, font_size: f32, wrap_width: f32) -> ShapedText {
    let line_height = font_size * LINE_HEIGHT_FACTOR;
    let wrap = if wrap_width.is_finite() && wrap_width > 0.0 {
        wrap_width
    } else {
        1.0
    };
    let metrics = Metrics::new(font_size, line_height);
    let mut buffer = Buffer::new(fonts, metrics);
    let mut glyphs = Vec::new();
    let mut width = 0.0_f32;
    let mut lines = 0_usize;
    {
        let mut borrowed = buffer.borrow_with(fonts);
        borrowed.set_size(Some(wrap), None);
        borrowed.set_text(text, &Attrs::new(), Shaping::Advanced, None);
        for run in borrowed.layout_runs() {
            lines += 1;
            width = width.max(run.line_w);
            for glyph in run.glyphs {
                let physical = glyph.physical((0.0, run.line_y), 1.0);
                glyphs.push(ShapedGlyph {
                    cache_key: physical.cache_key,
                    x: physical.x,
                    y: physical.y,
                });
            }
        }
    }
    ShapedText {
        glyphs,
        width,
        lines,
        line_height,
    }
}

/// Measures `text`: `(width, height)` of the shaped block at
/// `wrap_width`, where height is lines times the line height
/// and width is
/// the widest line. Empty text measures zero.
fn measure_text(fonts: &mut FontSystem, text: &str, font_size: f32, wrap_width: f32) -> (f32, f32) {
    if text.is_empty() {
        return (0.0, 0.0);
    }
    let shaped = shape_text(fonts, text, font_size, wrap_width);
    (shaped.width, usize_px(shaped.lines) * shaped.line_height)
}

/// Computes the layout of `root` within `available_width` x
/// `available_height` (UI pixels) using an existing `FontSystem`
/// (the [`UiRenderer`] path; the free [`compute_layout`] creates a
/// temporary one).
///
/// Taffy locations are parent-relative; the returned rects are
/// root-relative (origin top-left, Y down — taffy's convention,
/// which matches UI space, unlike the 3D Y-up world).
///
/// # Errors
///
/// [`UiError::Layout`] on invalid styles/sizes or taffy failure.
fn compute_layout_with_fonts(
    root: &Element,
    available_width: f32,
    available_height: f32,
    fonts: &mut FontSystem,
) -> Result<ComputedLayout, UiError> {
    validate_element(root, 0)?;
    if !available_width.is_finite() || available_width < 0.0 {
        return Err(UiError::Layout(format!(
            "available_width must be finite and >= 0, got {available_width}"
        )));
    }
    if !available_height.is_finite() || available_height < 0.0 {
        return Err(UiError::Layout(format!(
            "available_height must be finite and >= 0, got {available_height}"
        )));
    }
    let mut tree: taffy::TaffyTree<LeafMeasure> = taffy::TaffyTree::new();
    let root_id = build_taffy_tree(root, &mut tree, true)?;
    let fallback_width = available_width;
    tree.compute_layout_with_measure(
        root_id,
        taffy::Size {
            width: AvailableSpace::Definite(available_width),
            height: AvailableSpace::Definite(available_height),
        },
        |inputs, _node, context, style| {
            // Leaf sizing (padding/border applied by taffy around
            // the measured content size); the measure closure
            // shapes `Text`/`Button` leaves with cosmic-text. The
            // available width taffy passes here is already
            // content-box (padding subtracted), so it doubles as
            // the wrap width; min/max-content requests fall back
            // to the known dimension, then the root available
            // width.
            taffy::compute_leaf_layout(
                inputs,
                style,
                |_, _| 0.0,
                |known, available| {
                    let Some(measure) = context.as_deref() else {
                        return taffy::Size::ZERO;
                    };
                    // Text inputs are single-line (v1): height is
                    // always one line, and the measured width is the
                    // wider of value/placeholder shaping (so an empty
                    // input with a placeholder gets a visible rect
                    // when style.width is None; both empty measures
                    // width 0 — documented caveat — but height stays
                    // one line). `style.width`, when set, overrides
                    // this measured width in taffy as usual.
                    if let LeafMeasure::TextInput { value, placeholder } = measure {
                        let wrap = match available.width {
                            AvailableSpace::Definite(w) => w,
                            AvailableSpace::MinContent | AvailableSpace::MaxContent => {
                                known.width.unwrap_or(fallback_width).max(0.0)
                            }
                        };
                        let value_width = if value.is_empty() {
                            0.0
                        } else {
                            measure_text(fonts, value, TEXT_INPUT_FONT_SIZE, wrap).0
                        };
                        let placeholder_width = if placeholder.is_empty() {
                            0.0
                        } else {
                            measure_text(fonts, placeholder, TEXT_INPUT_FONT_SIZE, wrap).0
                        };
                        return taffy::Size {
                            width: value_width.max(placeholder_width),
                            height: TEXT_INPUT_FONT_SIZE * LINE_HEIGHT_FACTOR,
                        };
                    }
                    let (text, font_size) = match measure {
                        // TextInput returned above; kept for exhaustiveness.
                        LeafMeasure::Empty | LeafMeasure::TextInput { .. } => {
                            return taffy::Size::ZERO;
                        }
                        LeafMeasure::Text { text, font_size } => (text.as_str(), *font_size),
                        LeafMeasure::Button { label } => (label.as_str(), BUTTON_FONT_SIZE),
                    };
                    if text.is_empty() {
                        return taffy::Size::ZERO;
                    }
                    let wrap = match available.width {
                        AvailableSpace::Definite(w) => w,
                        AvailableSpace::MinContent | AvailableSpace::MaxContent => {
                            known.width.unwrap_or(fallback_width).max(0.0)
                        }
                    };
                    let (width, height) = measure_text(fonts, text, font_size, wrap);
                    taffy::Size { width, height }
                },
            )
        },
    )
    .map_err(|e| UiError::Layout(format!("taffy layout failed: {e}")))?;
    let mut rects = Vec::new();
    collect_rects(root, root_id, 0.0, 0.0, &tree, &mut rects)?;
    Ok(ComputedLayout { rects })
}

/// Computes the layout of `root` within the available size.
///
/// Creates a fresh cosmic-text `FontSystem` for the call (the
/// expensive host-font scan) — v1 free-function cost; prefer
/// [`UiRenderer::compute_layout`] for repeated layouts. Text leaves
/// are measured by shaping with cosmic-text at the wrap width
/// taffy offers (the layout width), so wrapped height follows the
/// shaped line count. `TextInput` leaves are single-line: height
/// is one line and auto width is the wider of the value and
/// placeholder shaping (an input with both empty measures width
/// 0; give it `style.width` if it must be clickable then).
///
/// # Errors
///
/// [`UiError::Layout`] on invalid styles/sizes or taffy failure.
pub fn compute_layout(
    root: &Element,
    available_width: f32,
    available_height: f32,
) -> Result<ComputedLayout, UiError> {
    let mut fonts = FontSystem::new();
    compute_layout_with_fonts(root, available_width, available_height, &mut fonts)
}

/// Counts elements (for the layout-length cross-check in prepare).
fn count_elements(element: &Element) -> usize {
    match element {
        Element::Container { children, .. } => {
            1 + children.iter().map(count_elements).sum::<usize>()
        }
        Element::Text { .. }
        | Element::Image { .. }
        | Element::Button { .. }
        | Element::TextInput { .. } => 1,
    }
}

/// Emits glyph draws for one text block into `draws`, rasterizing
/// (or reusing) atlas entries under `atlas`. Zero-size placements
/// (spaces, zero-width `BiDi` clusters) are skipped, as are glyphs
/// whose swash image is `None` or subpixel-masked (v1).
#[allow(clippy::too_many_arguments)]
fn emit_text_draws(
    fonts: &mut FontSystem,
    swash: &mut SwashCache,
    atlas: &mut GlyphAtlas,
    text: &str,
    font_size: f32,
    color: [f32; 4],
    rect: &ComputedRect,
    draws: &mut Vec<UiDraw>,
) -> Result<(), UiError> {
    if text.is_empty() || rect.width <= 0.0 || rect.height <= 0.0 {
        return Ok(());
    }
    let shaped = shape_text(fonts, text, font_size, rect.width);
    for glyph in &shaped.glyphs {
        // `get_image` borrows the swash cache (and the font system)
        // for the returned image; packing into `atlas` is a
        // separate object, so the borrow order here is sound.
        let Some(image) = swash.get_image(fonts, glyph.cache_key).as_ref() else {
            continue;
        };
        if image.placement.width == 0 || image.placement.height == 0 {
            continue;
        }
        let key = format!("{:?}", glyph.cache_key);
        let Some(entry) = atlas.insert_glyph_image(&key, image)? else {
            continue;
        };
        // Destination: physical glyph origin + swash placement
        // (placement.left is right of the pen, placement.top is
        // above the baseline) — the same arithmetic cosmic-text's
        // `SwashCache::with_pixels` uses internally.
        let dst_x = rect.x + i32_px(glyph.x) + i32_px(image.placement.left);
        let dst_y = rect.y + i32_px(glyph.y) - i32_px(image.placement.top);
        if atlas.width == 0 || atlas.height == 0 {
            continue;
        }
        let atlas_uv = [
            u32_px(entry[0]) / u32_px(atlas.width),
            u32_px(entry[1]) / u32_px(atlas.height),
            u32_px(entry[2]) / u32_px(atlas.width),
            u32_px(entry[3]) / u32_px(atlas.height),
        ];
        draws.push(UiDraw::TextGlyph {
            atlas_uv,
            dst: [
                dst_x,
                dst_y,
                u32_px(image.placement.width),
                u32_px(image.placement.height),
            ],
            color,
        });
    }
    Ok(())
}

/// Background color for one button: pressed (x0.7) takes
/// precedence over hovered (x1.3, clamped); RGB only, alpha kept.
fn button_bg_color(state: &UiState, rect_index: usize, id: u32) -> [f32; 4] {
    let factor = if state.pressed_button == Some(id) {
        BUTTON_BG_PRESSED_FACTOR
    } else if state.hovered == Some(rect_index) {
        BUTTON_BG_HOVER_FACTOR
    } else {
        1.0
    };
    [
        (BUTTON_BG_COLOR[0] * factor).clamp(0.0, 1.0),
        (BUTTON_BG_COLOR[1] * factor).clamp(0.0, 1.0),
        (BUTTON_BG_COLOR[2] * factor).clamp(0.0, 1.0),
        BUTTON_BG_COLOR[3],
    ]
}

/// Emits the four inside-edge focus outline rects for `rect`
/// (shared by buttons and text inputs; corners overlap
/// intentionally — they are the same opaque color).
fn emit_focus_outline(draws: &mut Vec<UiDraw>, rect: &ComputedRect) {
    let t = BUTTON_FOCUS_OUTLINE_THICKNESS;
    let edge = |dst: [f32; 4]| UiDraw::SolidRect {
        dst,
        color: BUTTON_FOCUS_OUTLINE_COLOR,
    };
    draws.push(edge([rect.x, rect.y, rect.width, t]));
    draws.push(edge([rect.x, rect.y + rect.height - t, rect.width, t]));
    draws.push(edge([rect.x, rect.y, t, rect.height]));
    draws.push(edge([rect.x + rect.width - t, rect.y, t, rect.height]));
}

/// Emits one text input's draws: background, focus outline
/// (focused only — see [`emit_focus_outline`]), displayed glyphs
/// (value when non-empty, else dimmer placeholder), and the
/// caret at `state.cursor` (focused only, no blink in v1). Like
/// `Text`/`Button` leaves in v1, glyphs start at the rect's
/// top-left (layout padding is not re-applied here) and nothing
/// is clipped to the rect.
#[allow(clippy::too_many_arguments)]
fn emit_text_input_draws(
    value: &str,
    placeholder: &str,
    state: &UiState,
    rect_index: usize,
    rect: &ComputedRect,
    fonts: &mut FontSystem,
    swash: &mut SwashCache,
    atlas: &mut GlyphAtlas,
    draws: &mut Vec<UiDraw>,
) -> Result<(), UiError> {
    if rect.width > 0.0 && rect.height > 0.0 {
        draws.push(UiDraw::SolidRect {
            dst: [rect.x, rect.y, rect.width, rect.height],
            color: TEXT_INPUT_BG_COLOR,
        });
        if state.focused == Some(rect_index) {
            emit_focus_outline(draws, rect);
        }
    }
    let (displayed, color) = if value.is_empty() {
        (placeholder, TEXT_INPUT_PLACEHOLDER_COLOR)
    } else {
        (value, TEXT_INPUT_TEXT_COLOR)
    };
    emit_text_draws(
        fonts,
        swash,
        atlas,
        displayed,
        TEXT_INPUT_FONT_SIZE,
        color,
        rect,
        draws,
    )?;
    if state.focused == Some(rect_index) && rect.width > 0.0 && rect.height > 0.0 {
        // Caret sits at the cursor within the *value* only (never
        // after the placeholder): at the shaped width of the
        // value prefix up to the resolved cursor char index
        // (`None` = end, so the full value; empty value / cursor
        // 0 = text start). The prefix is shaped separately with
        // the same helper the click-position scan uses, so click
        // and caret measurements agree (zero-width chars compose
        // naturally). No blink in v1 (documented).
        let count = char_count(value);
        let cursor = resolve_cursor(state.cursor, count);
        let caret_width = if cursor == 0 {
            0.0
        } else {
            let prefix = &value[..char_to_byte(value, cursor)];
            measure_text(fonts, prefix, TEXT_INPUT_FONT_SIZE, rect.width).0
        };
        let caret_height = TEXT_INPUT_FONT_SIZE * LINE_HEIGHT_FACTOR;
        let caret_y = rect.y + ((rect.height - caret_height).max(0.0) * 0.5);
        draws.push(UiDraw::SolidRect {
            dst: [
                rect.x + caret_width,
                caret_y,
                TEXT_INPUT_CARET_WIDTH,
                caret_height,
            ],
            color: TEXT_INPUT_CARET_COLOR,
        });
    }
    Ok(())
}

/// Pre-order walk pairing elements with layout rects, emitting
/// draws. `index` advances in lockstep with [`count_elements`].
#[allow(clippy::too_many_arguments)]
fn walk_for_draws(
    element: &Element,
    layout: &ComputedLayout,
    state: &UiState,
    index: &mut usize,
    fonts: &mut FontSystem,
    swash: &mut SwashCache,
    atlas: &mut GlyphAtlas,
    draws: &mut Vec<UiDraw>,
) -> Result<(), UiError> {
    let rect_index = *index;
    let rect = layout.rects.get(rect_index).copied().ok_or_else(|| {
        UiError::Layout("computed layout is shorter than the element tree".to_owned())
    })?;
    *index += 1;
    if rect.kind != element.kind() {
        return Err(UiError::Layout(format!(
            "computed layout kind {:?} does not match element kind {:?} at pre-order index {}",
            rect.kind,
            element.kind(),
            *index - 1
        )));
    }
    match element {
        Element::Container { children, .. } => {
            for child in children {
                walk_for_draws(child, layout, state, index, fonts, swash, atlas, draws)?;
            }
        }
        Element::Text {
            text,
            font_size,
            color,
            ..
        } => emit_text_draws(fonts, swash, atlas, text, *font_size, *color, &rect, draws)?,
        Element::Image { texture_index, .. } => {
            if rect.width > 0.0 && rect.height > 0.0 {
                draws.push(UiDraw::Image {
                    texture_index: *texture_index,
                    dst: [rect.x, rect.y, rect.width, rect.height],
                });
            }
        }
        Element::Button { label, id, .. } => {
            // Background first, then the focus outline (four edge
            // rects just inside the button rect; corners overlap
            // intentionally — they are the same opaque color), then
            // the label glyphs on top.
            if rect.width > 0.0 && rect.height > 0.0 {
                draws.push(UiDraw::SolidRect {
                    dst: [rect.x, rect.y, rect.width, rect.height],
                    color: button_bg_color(state, rect_index, *id),
                });
                if state.focused == Some(rect_index) {
                    emit_focus_outline(draws, &rect);
                }
            }
            emit_text_draws(
                fonts,
                swash,
                atlas,
                label,
                BUTTON_FONT_SIZE,
                [1.0, 1.0, 1.0, 1.0],
                &rect,
                draws,
            )?;
        }
        Element::TextInput {
            value, placeholder, ..
        } => emit_text_input_draws(
            value,
            placeholder,
            state,
            rect_index,
            &rect,
            fonts,
            swash,
            atlas,
            draws,
        )?,
    }
    Ok(())
}

/// Prepares draws using existing font/swash state (the
/// [`UiRenderer`] path).
fn prepare_draws_with_fonts(
    root: &Element,
    layout: &ComputedLayout,
    state: &UiState,
    atlas: &mut GlyphAtlas,
    fonts: &mut FontSystem,
    swash: &mut SwashCache,
) -> Result<Vec<UiDraw>, UiError> {
    validate_element(root, 0)?;
    if layout.rects.len() != count_elements(root) {
        return Err(UiError::Layout(format!(
            "computed layout has {} rects but the element tree has {} elements",
            layout.rects.len(),
            count_elements(root)
        )));
    }
    let mut draws = Vec::new();
    let mut index = 0_usize;
    walk_for_draws(
        root, layout, state, &mut index, fonts, swash, atlas, &mut draws,
    )?;
    Ok(draws)
}

/// Prepares draw commands for `root` under `layout`, packing glyph
/// rasters into `atlas` as needed (entries persist in the atlas
/// across calls). Creates a fresh `FontSystem`/`SwashCache` per
/// call (v1 cost — prefer [`UiRenderer::prepare_draws`]).
///
/// # Errors
///
/// [`UiError::AtlasFull`] when a glyph does not fit the atlas page;
/// [`UiError::Layout`] when `layout` does not correspond to `root`
/// (length or kind mismatch) or styles are invalid.
pub fn prepare_draws(
    root: &Element,
    layout: &ComputedLayout,
    state: &UiState,
    atlas: &mut GlyphAtlas,
) -> Result<Vec<UiDraw>, UiError> {
    let mut fonts = FontSystem::new();
    let mut swash = SwashCache::new();
    prepare_draws_with_fonts(root, layout, state, atlas, &mut fonts, &mut swash)
}

/// Converts a UI-pixel destination rect `[x, y, w, h]` (top-left
/// origin, Y down) into the `SpriteDraw` MVP for a
/// `width`x`height` pixel target mapped 1:1 to NDC.
///
/// Derivation: pixel `(px, py)` maps to view space
/// `(px - hw, hh - py)` — a translation `(-hw, +hh)` composed with
/// a Y-flip scale `(1, -1)` (pixel row 0 is the top, NDC +Y is up;
/// a translation alone cannot flip) — then
/// `orthographic_rh(-hw, hw, -hh, hh, -1, 1)` maps view space to
/// NDC. The sprite quad (`-0.5..=0.5`) is placed by `sprite_mvp`
/// at the rect centre in pixel space, with Y scale negated: the
/// shader's local `+Y` edge carries texture row 0 (the top of the
/// image), which in Y-down pixel space is the `-Y` direction.
/// So `mvp = ortho * T(-hw,+hh) * S(1,-1) * sprite_mvp(centre,
/// (w, -h))`.
fn dst_to_mvp(dst: [f32; 4], view_proj: Mat4) -> Mat4 {
    let transform = Transform2 {
        translation: Vec2::new(dst[0] + dst[2] * 0.5, dst[1] + dst[3] * 0.5),
        rotation: 0.0,
        scale: Vec2::new(dst[2], -dst[3]),
    };
    view_proj * sprite_mvp(&transform)
}

/// Renders `root` into a `RenderedImage` using existing
/// font/swash/atlas state (the [`UiRenderer`] path). The target is
/// `round(available_width)` x `round(available_height)` pixels
/// (1:1 px mapping); `renderer` should be built with
/// `SpriteBlend::Alpha` (see crate docs).
#[allow(clippy::too_many_arguments)]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn render_to_image_with_fonts(
    root: &Element,
    available_width: f32,
    available_height: f32,
    state: &UiState,
    textures: &[SpriteTexture],
    renderer: &SpriteRenderer,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    white_texture: &mut Option<SpriteTexture>,
    fonts: &mut FontSystem,
    swash: &mut SwashCache,
    atlas: &mut GlyphAtlas,
) -> Result<(RenderedImage, ComputedLayout), UiError> {
    if !available_width.is_finite() || available_width <= 0.0 {
        return Err(UiError::Layout(format!(
            "available_width must be finite and > 0 for rendering, got {available_width}"
        )));
    }
    if !available_height.is_finite() || available_height <= 0.0 {
        return Err(UiError::Layout(format!(
            "available_height must be finite and > 0 for rendering, got {available_height}"
        )));
    }
    let target_width = available_width.round();
    let target_height = available_height.round();
    if target_width < 1.0
        || target_height < 1.0
        || target_width >= 4_294_967_296.0
        || target_height >= 4_294_967_296.0
    {
        return Err(UiError::Layout(format!(
            "render target size {available_width}x{available_height} out of range"
        )));
    }
    let width_u32 = target_width as u32;
    let height_u32 = target_height as u32;

    let layout = compute_layout_with_fonts(root, available_width, available_height, fonts)?;
    let draws = prepare_draws_with_fonts(root, &layout, state, atlas, fonts, swash)?;

    // Upload the atlas page once per render call (documented v1
    // inefficiency; the page itself is caller-owned CPU data).
    let atlas_texture =
        SpriteTexture::from_rgba8(device, queue, atlas.width, atlas.height, &atlas.page_rgba)?;
    // Dedicated 1x1 white texture for SolidRects: created lazily
    // once (the UiRenderer persists it across renders; the free
    // entry point's slot lives for one call). White texel x tint
    // under the Alpha pipeline's SrcAlpha blend gives the solid
    // color; no dabi_render change needed.
    if white_texture.is_none()
        && draws
            .iter()
            .any(|draw| matches!(draw, UiDraw::SolidRect { .. }))
    {
        *white_texture = Some(SpriteTexture::from_rgba8(
            device,
            queue,
            1,
            1,
            &[255, 255, 255, 255],
        )?);
    }
    let white_ref: Option<&SpriteTexture> = white_texture.as_ref();
    let half_w = target_width * 0.5;
    let half_h = target_height * 0.5;
    let proj = orthographic_rh(-half_w, half_w, -half_h, half_h, -1.0, 1.0);
    let view_proj = proj
        * Mat4::from_translation(Vec3::new(-half_w, half_h, 0.0))
        * Mat4::from_scale(Vec3::new(1.0, -1.0, 1.0));

    let mut sprite_draws: Vec<SpriteDraw<'_>> = Vec::with_capacity(draws.len());
    for draw in &draws {
        let (texture, tint, uv_rect, dst) = match *draw {
            UiDraw::TextGlyph {
                atlas_uv,
                dst,
                color,
            } => (&atlas_texture, color, atlas_uv, dst),
            UiDraw::Image { texture_index, dst } => {
                let texture = textures
                    .get(texture_index)
                    .ok_or(UiError::TextureIndexOutOfRange(texture_index))?;
                (texture, [1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0], dst)
            }
            UiDraw::SolidRect { dst, color } => {
                let Some(texture) = white_ref else {
                    continue;
                };
                (texture, color, [0.0, 0.0, 1.0, 1.0], dst)
            }
        };
        if dst.iter().any(|v| !v.is_finite()) || dst[2] <= 0.0 || dst[3] <= 0.0 {
            continue;
        }
        sprite_draws.push(SpriteDraw {
            texture,
            mvp: dst_to_mvp(dst, view_proj),
            tint,
            uv_rect,
        });
    }
    Ok((
        renderer.render_sprites(&sprite_draws, width_u32, height_u32)?,
        layout,
    ))
}

/// Renders `root` offscreen at 1:1 pixel mapping
/// (`round(available_width)` x `round(available_height)` target)
/// and returns the read-back image.
///
/// `textures` is the caller-owned slice that `Image` elements
/// index into (the glyph atlas is uploaded internally and does not
/// take a slot). `renderer` must be an alpha-blending
/// `SpriteRenderer`
/// (`SpriteRenderer::new_with_blend(.., SpriteBlend::Alpha)`) for
/// glyphs to composite rather than overwrite. Creates a fresh
/// `FontSystem` and atlas per call (v1 cost — prefer
/// [`UiRenderer::render_to_image`]).
///
/// # Errors
///
/// [`UiError::Layout`] for invalid sizes/styles,
/// [`UiError::AtlasFull`] when glyphs overflow the single atlas
/// page, [`UiError::TextureIndexOutOfRange`] for a bad image
/// index, and [`UiError::Render`] for `dabi_render` failures.
#[allow(clippy::too_many_arguments)]
pub fn render_to_image(
    root: &Element,
    available_width: f32,
    available_height: f32,
    state: &UiState,
    textures: &[SpriteTexture],
    renderer: &SpriteRenderer,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> Result<RenderedImage, UiError> {
    let mut fonts = FontSystem::new();
    let mut swash = SwashCache::new();
    let mut atlas = GlyphAtlas::new();
    let mut white_texture = None;
    let (image, _layout) = render_to_image_with_fonts(
        root,
        available_width,
        available_height,
        state,
        textures,
        renderer,
        device,
        queue,
        &mut white_texture,
        &mut fonts,
        &mut swash,
        &mut atlas,
    )?;
    Ok(image)
}

/// Stateful UI renderer owning one `FontSystem`, one `SwashCache`,
/// and one [`GlyphAtlas`] for the application's lifetime (the
/// recommended v1 path; the free functions recreate all three per
/// call). The atlas accumulates glyph entries across renders until
/// [`reset_atlas`](Self::reset_atlas); its page is still uploaded
/// to the GPU per render call in v1.
pub struct UiRenderer {
    fonts: FontSystem,
    swash: SwashCache,
    atlas: GlyphAtlas,
    /// Interactive hover/focus/pressed state (slice 2). Mutate it
    /// directly or via [`handle_pointer`](Self::handle_pointer) /
    /// [`handle_key`](Self::handle_key); `prepare_draws` /
    /// `render_to_image` shade buttons from it.
    pub state: UiState,
    /// The most recent layout seen by `compute_layout`,
    /// `prepare_draws`, or `render_to_image` (cloned). Pointer /
    /// key handling delegates against this layout; with `None`
    /// (nothing laid out yet) those handlers return `None` and
    /// leave `state` untouched.
    pub last_layout: Option<ComputedLayout>,
    /// Lazily created 1x1 white texture for `SolidRect` draws
    /// (created on the first render that needs one, reused after).
    white_texture: Option<SpriteTexture>,
}

impl UiRenderer {
    /// Creates a renderer with a fresh `FontSystem` (the expensive
    /// host-font scan happens here, once) and an empty 1024x1024
    /// glyph atlas.
    #[must_use]
    pub fn new() -> Self {
        Self {
            fonts: FontSystem::new(),
            swash: SwashCache::new(),
            atlas: GlyphAtlas::new(),
            state: UiState::default(),
            last_layout: None,
            white_texture: None,
        }
    }

    /// The glyph atlas owned by this renderer.
    #[must_use]
    pub fn atlas(&self) -> &GlyphAtlas {
        &self.atlas
    }

    /// Mutable access to the glyph atlas (e.g. to swap in a
    /// custom-sized page via [`GlyphAtlas::with_page_size`]).
    #[must_use]
    pub fn atlas_mut(&mut self) -> &mut GlyphAtlas {
        &mut self.atlas
    }

    /// Drops every packed glyph and zeroes the atlas page.
    pub fn reset_atlas(&mut self) {
        self.atlas.clear();
    }

    /// Lays out `root` reusing this renderer's `FontSystem`.
    ///
    /// # Errors
    ///
    /// [`UiError::Layout`] on invalid styles/sizes or taffy failure.
    pub fn compute_layout(
        &mut self,
        root: &Element,
        available_width: f32,
        available_height: f32,
    ) -> Result<ComputedLayout, UiError> {
        let layout =
            compute_layout_with_fonts(root, available_width, available_height, &mut self.fonts)?;
        self.last_layout = Some(layout.clone());
        Ok(layout)
    }

    /// Handles a pointer event against [`last_layout`](Self::last_layout)
    /// and the retained `tree` (see [`apply_pointer_to_tree`]; the
    /// tree is required so a press on a text input can position
    /// the caret from the click x, measuring with this renderer's
    /// long-lived fonts). With no layout yet, returns `None` and
    /// leaves [`state`](Self::state) untouched.
    pub fn handle_pointer(&mut self, tree: &Element, ev: PointerEvent) -> Option<UiEvent> {
        let Self {
            state,
            last_layout,
            fonts,
            ..
        } = self;
        match last_layout {
            Some(layout) => apply_pointer_to_tree_with_fonts(state, tree, layout, ev, fonts),
            None => None,
        }
    }

    /// Handles a keyboard key against [`last_layout`](Self::last_layout)
    /// and the retained `tree` (see [`apply_key_to_tree`]; the
    /// tree is required because it owns text-input values). With
    /// no layout yet, returns `None` and leaves
    /// [`state`](Self::state) and `tree` untouched.
    pub fn handle_key(&mut self, tree: &mut Element, key: UiKey) -> Option<UiEvent> {
        let Self {
            state, last_layout, ..
        } = self;
        match last_layout {
            Some(layout) => apply_key_to_tree(state, tree, layout, key),
            None => None,
        }
    }

    /// Prepares draws reusing this renderer's font/swash/atlas
    /// state, shading buttons from [`state`](Self::state) (the
    /// method therefore takes no separate `&UiState` — that would
    /// double-borrow `self`). On success the passed `layout` is
    /// cloned into [`last_layout`](Self::last_layout).
    ///
    /// # Errors
    ///
    /// [`UiError::AtlasFull`] on page overflow; [`UiError::Layout`]
    /// when `layout` does not correspond to `root`.
    pub fn prepare_draws(
        &mut self,
        root: &Element,
        layout: &ComputedLayout,
    ) -> Result<Vec<UiDraw>, UiError> {
        let draws = prepare_draws_with_fonts(
            root,
            layout,
            &self.state,
            &mut self.atlas,
            &mut self.fonts,
            &mut self.swash,
        )?;
        self.last_layout = Some(layout.clone());
        Ok(draws)
    }

    /// Renders `root` reusing this renderer's font/swash/atlas
    /// state (see [`render_to_image`] for the contract).
    ///
    /// # Errors
    ///
    /// [`UiError::Layout`], [`UiError::AtlasFull`],
    /// [`UiError::TextureIndexOutOfRange`], or [`UiError::Render`]
    /// as in [`render_to_image`].
    #[allow(clippy::too_many_arguments)]
    pub fn render_to_image(
        &mut self,
        root: &Element,
        available_width: f32,
        available_height: f32,
        textures: &[SpriteTexture],
        renderer: &SpriteRenderer,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<RenderedImage, UiError> {
        let (image, layout) = render_to_image_with_fonts(
            root,
            available_width,
            available_height,
            &self.state,
            textures,
            renderer,
            device,
            queue,
            &mut self.white_texture,
            &mut self.fonts,
            &mut self.swash,
            &mut self.atlas,
        )?;
        self.last_layout = Some(layout);
        Ok(image)
    }
}

impl Default for UiRenderer {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dabi_platform::{GpuDevice, PlatformError};
    use dabi_render::SpriteBlend;

    /// `None` means "no adapter on this machine; skip the GPU tests"
    /// (same pattern as `dabi_render`'s tests).
    fn request_gpu() -> Option<GpuDevice> {
        match pollster::block_on(dabi_platform::request_headless_device()) {
            Ok(device) => Some(device),
            Err(PlatformError::NoAdapter) => {
                eprintln!("skipping GPU ui test: no adapter available");
                None
            }
            Err(error) => panic!("headless device request failed unexpectedly: {error}"),
        }
    }

    fn styled(width: Option<f32>, height: Option<f32>) -> LayoutStyle {
        LayoutStyle {
            width,
            height,
            ..LayoutStyle::default()
        }
    }

    fn assert_rect_near(rect: &ComputedRect, x: f32, y: f32, w: f32, h: f32, what: &str) {
        let tol = 1.0;
        assert!(
            (rect.x - x).abs() <= tol
                && (rect.y - y).abs() <= tol
                && (rect.width - w).abs() <= tol
                && (rect.height - h).abs() <= tol,
            "{what}: actual ({}, {}, {}x{}) expected ({x}, {y}, {w}x{h})",
            rect.x,
            rect.y,
            rect.width,
            rect.height
        );
    }

    #[test]
    fn layout_sidebar_main_and_absolute_badge() {
        // Probe A tree 1 shape: 800x600 row, fixed 200 sidebar,
        // flex-grow main, absolute badge at (736, 8) sized 48x24.
        let root = Element::Container {
            style: LayoutStyle {
                width: Some(800.0),
                height: Some(600.0),
                direction: FlexDirection::Row,
                ..LayoutStyle::default()
            },
            children: vec![
                Element::Container {
                    style: styled(Some(200.0), Some(600.0)),
                    children: vec![],
                },
                Element::Container {
                    style: LayoutStyle {
                        height: Some(600.0),
                        flex_grow: 1.0,
                        ..LayoutStyle::default()
                    },
                    children: vec![],
                },
                Element::Container {
                    style: LayoutStyle {
                        width: Some(48.0),
                        height: Some(24.0),
                        position_absolute: true,
                        left: Some(736.0),
                        top: Some(8.0),
                        ..LayoutStyle::default()
                    },
                    children: vec![],
                },
            ],
        };
        let layout = compute_layout(&root, 800.0, 600.0).expect("sidebar layout");
        eprintln!("sidebar layout rects: {:?}", layout.rects);
        assert_eq!(layout.rects.len(), 4, "pre-order rect count");
        assert_rect_near(&layout.rects[0], 0.0, 0.0, 800.0, 600.0, "root");
        assert_rect_near(&layout.rects[1], 0.0, 0.0, 200.0, 600.0, "sidebar");
        assert_rect_near(&layout.rects[2], 200.0, 0.0, 600.0, 600.0, "main (800-200)");
        assert_rect_near(&layout.rects[3], 736.0, 8.0, 48.0, 24.0, "absolute badge");
        assert_eq!(layout.rects[2].kind, ElementKind::Container);
    }

    #[test]
    fn layout_column_stack_and_flex_grow() {
        // 400x300 column: fixed 50 + fixed 70 + flex-grow remainder.
        let mut grow_style = styled(None, None);
        grow_style.flex_grow = 1.0;
        let root = Element::Container {
            style: LayoutStyle {
                width: Some(400.0),
                height: Some(300.0),
                direction: FlexDirection::Column,
                ..LayoutStyle::default()
            },
            children: vec![
                Element::Container {
                    style: styled(None, Some(50.0)),
                    children: vec![],
                },
                Element::Container {
                    style: styled(None, Some(70.0)),
                    children: vec![],
                },
                Element::Container {
                    style: grow_style,
                    children: vec![],
                },
            ],
        };
        let layout = compute_layout(&root, 400.0, 300.0).expect("column layout");
        eprintln!("column layout rects: {:?}", layout.rects);
        assert_eq!(layout.rects.len(), 4);
        assert_rect_near(&layout.rects[1], 0.0, 0.0, 400.0, 50.0, "first fixed");
        assert_rect_near(&layout.rects[2], 0.0, 50.0, 400.0, 70.0, "second fixed");
        assert_rect_near(
            &layout.rects[3],
            0.0,
            120.0,
            400.0,
            180.0,
            "flex remainder 300-120",
        );
    }

    #[test]
    fn layout_rejects_invalid_style() {
        let bad = Element::Container {
            style: styled(Some(-1.0), Some(10.0)),
            children: vec![],
        };
        let result = compute_layout(&bad, 100.0, 100.0);
        assert!(
            matches!(result, Err(UiError::Layout(_))),
            "negative width must be a Layout error, got {result:?}"
        );
        let bad_font = Element::Text {
            style: LayoutStyle::default(),
            text: "x".to_owned(),
            font_size: 0.0,
            color: [1.0, 1.0, 1.0, 1.0],
        };
        let result = compute_layout(&bad_font, 100.0, 100.0);
        assert!(
            matches!(result, Err(UiError::Layout(_))),
            "zero font size must be a Layout error, got {result:?}"
        );
    }

    #[test]
    fn text_element_measures_by_shaping() {
        // Single-line "Dabi" at 32px: height = 1 line * (32*1.25) = 40.
        let root = Element::Text {
            style: LayoutStyle::default(),
            text: "Dabi".to_owned(),
            font_size: 32.0,
            color: [1.0, 1.0, 1.0, 1.0],
        };
        let layout = compute_layout(&root, 400.0, 200.0).expect("text layout");
        eprintln!("text layout rect: {:?}", layout.rects[0]);
        assert_eq!(layout.rects.len(), 1);
        assert_eq!(layout.rects[0].kind, ElementKind::Text);
        assert!(
            (layout.rects[0].height - 40.0).abs() <= 1.0,
            "single-line height must be 40 (32*1.25), got {}",
            layout.rects[0].height
        );
        assert!(
            layout.rects[0].width > 10.0 && layout.rects[0].width < 400.0,
            "shaped width must be positive and within available, got {}",
            layout.rects[0].width
        );
    }

    #[test]
    fn shaping_rtl_string_produces_glyph_draws() {
        // Probe B mixed string: Hebrew + Latin + Arabic.
        let text = "\u{05e9}\u{05dc}\u{05d5}\u{05dd} Dabi \u{0645}\u{0631}\u{062d}\u{0628}\u{0627}";
        let root = Element::Text {
            style: LayoutStyle {
                width: Some(400.0),
                ..LayoutStyle::default()
            },
            text: text.to_owned(),
            font_size: 24.0,
            color: [1.0, 1.0, 1.0, 1.0],
        };
        let layout = compute_layout(&root, 400.0, 200.0).expect("rtl layout");
        let mut atlas = GlyphAtlas::new();
        let draws =
            prepare_draws(&root, &layout, &UiState::default(), &mut atlas).expect("rtl draws");
        eprintln!(
            "rtl: rect={:?} draws={} atlas_entries={}",
            layout.rects[0],
            draws.len(),
            atlas.len()
        );
        assert!(!draws.is_empty(), "RTL shaping must produce glyph draws");
        assert!(!atlas.is_empty(), "atlas must contain packed glyphs");
        // Zero-width clusters (observed in Probe B) and spaces must
        // not become zero-area draws.
        for draw in &draws {
            match *draw {
                UiDraw::TextGlyph { dst, .. } => assert!(
                    dst[2] > 0.0 && dst[3] > 0.0,
                    "zero-area glyph draw must be skipped, got dst {dst:?}"
                ),
                UiDraw::Image { .. } | UiDraw::SolidRect { .. } => {
                    panic!("text-only tree must not emit image/solid draws")
                }
            }
        }
    }

    #[test]
    fn atlas_shelf_packs_disjoint_and_reports_full() {
        let mut atlas = GlyphAtlas::with_page_size(64, 64);
        let a = atlas.glyph_entry("a", 10, 10).expect("first glyph fits");
        let b = atlas.glyph_entry("b", 12, 8).expect("second glyph fits");
        eprintln!("atlas entries: a={a:?} b={b:?}");
        let overlap =
            a[0] < b[0] + b[2] && b[0] < a[0] + a[2] && a[1] < b[1] + b[3] && b[1] < a[1] + a[3];
        assert!(!overlap, "shelf entries must be disjoint: {a:?} vs {b:?}");
        // Cache hit: same key returns the same entry.
        assert_eq!(atlas.glyph_entry("a", 10, 10), Some(a));
        assert_eq!(atlas.len(), 2);

        // Tiny page: first 16x16 fits exactly, the next cannot.
        let mut tiny = GlyphAtlas::with_page_size(16, 16);
        assert!(tiny.glyph_rect("x", 16, 16).is_some());
        assert!(
            tiny.glyph_rect("y", 1, 1).is_none(),
            "full page must report no room"
        );
        assert!(
            tiny.glyph_rect("z", 0, 4).is_none(),
            "zero width never fits"
        );
    }

    #[test]
    fn prepare_tiny_atlas_reports_atlas_full() {
        let root = Element::Text {
            style: LayoutStyle {
                width: Some(400.0),
                ..LayoutStyle::default()
            },
            text: "Dabi".to_owned(),
            font_size: 32.0,
            color: [1.0, 1.0, 1.0, 1.0],
        };
        let layout = compute_layout(&root, 400.0, 200.0).expect("text layout");
        let mut tiny = GlyphAtlas::with_page_size(4, 4);
        let result = prepare_draws(&root, &layout, &UiState::default(), &mut tiny);
        assert!(
            matches!(result, Err(UiError::AtlasFull)),
            "4x4 atlas for 32px text must fail AtlasFull, got {result:?}"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn gpu_hud_text_badge_and_image_render() {
        let Some(gpu) = request_gpu() else {
            return;
        };
        let renderer = SpriteRenderer::new_with_blend(
            gpu.device(),
            gpu.queue(),
            wgpu::TextureFormat::Rgba8UnormSrgb,
            SpriteBlend::Alpha,
        );
        assert!(
            !renderer.shader_fallback_active(),
            "real sprite WGSL must not fall back"
        );
        let clear_image = renderer
            .render_sprites(&[], 400, 200)
            .expect("clear reference render");
        let clear = clear_image.pixel(0, 0).expect("clear pixel");

        // Solid red caller texture for the Image element.
        let red =
            SpriteTexture::from_rgba8(gpu.device(), gpu.queue(), 2, 2, &[255, 0, 0, 255].repeat(4))
                .expect("red texture");

        let root = Element::Container {
            style: LayoutStyle {
                width: Some(400.0),
                height: Some(200.0),
                direction: FlexDirection::Row,
                ..LayoutStyle::default()
            },
            children: vec![
                Element::Text {
                    style: LayoutStyle::default(),
                    text: "Dabi".to_owned(),
                    font_size: 32.0,
                    color: [1.0, 1.0, 1.0, 1.0],
                },
                // Sibling box container (draws nothing itself).
                Element::Container {
                    style: styled(Some(100.0), Some(80.0)),
                    children: vec![],
                },
                // Absolute image badge at top-right: pixel mapping
                // proof (left=340, top=10, 40x20 -> covers (360,20)).
                Element::Image {
                    style: LayoutStyle {
                        width: Some(40.0),
                        height: Some(20.0),
                        position_absolute: true,
                        left: Some(340.0),
                        top: Some(10.0),
                        ..LayoutStyle::default()
                    },
                    texture_index: 0,
                },
            ],
        };

        let mut ui = UiRenderer::new();
        let layout = ui.compute_layout(&root, 400.0, 200.0).expect("hud layout");
        eprintln!("hud layout rects: {:?}", layout.rects);
        let text_rect = layout.rects[1];

        let image = ui
            .render_to_image(
                &root,
                400.0,
                200.0,
                &[red],
                &renderer,
                gpu.device(),
                gpu.queue(),
            )
            .expect("hud render");
        eprintln!(
            "hud render: atlas_entries={} non_clear_total={}",
            ui.atlas().len(),
            image.non_clear_pixel_count(clear)
        );

        // Text region: count non-clear pixels inside the text element
        // rect (glyph strokes over clear must be numerous).
        let x0 = text_rect.x.max(0.0) as u32;
        let y0 = text_rect.y.max(0.0) as u32;
        let x1 = (text_rect.x + text_rect.width).min(400.0) as u32;
        let y1 = (text_rect.y + text_rect.height).min(200.0) as u32;
        let mut in_text = 0_usize;
        for y in y0..y1 {
            for x in x0..x1 {
                if image.pixel(x, y).expect("hud pixel") != clear {
                    in_text += 1;
                }
            }
        }
        eprintln!("hud text-region non-clear pixels: {in_text} in {text_rect:?}");
        assert!(
            in_text > 50,
            "white 32px 'Dabi' glyphs must cover >50 pixels in their rect, got {in_text}"
        );

        // Outside every drawn rect: still clear.
        assert_eq!(
            image.pixel(200, 190).expect("background pixel"),
            clear,
            "background outside layout rects must stay clear"
        );
        assert_eq!(
            image.pixel(390, 190).expect("corner pixel"),
            clear,
            "bottom-right corner must stay clear"
        );

        // Absolute badge: red at its top-right rect proves the
        // pixel->NDC Y-flip mapping (a wrong flip would put it at
        // bottom-right instead).
        let badge = image.pixel(360, 20).expect("badge pixel");
        eprintln!("badge pixel (360,20): {badge:?}");
        assert!(
            badge[0] > 200 && badge[1] < 60 && badge[2] < 60,
            "absolute red badge must be red at (360,20), got {badge:?} (clear {clear:?})"
        );
        // Mirror position (bottom right) must be clear.
        assert_eq!(
            image.pixel(360, 180).expect("mirror pixel"),
            clear,
            "badge must not appear flipped at (360,180)"
        );
    }

    #[test]
    fn gpu_image_texture_index_out_of_range_is_error() {
        let Some(gpu) = request_gpu() else {
            return;
        };
        let renderer = SpriteRenderer::new_with_blend(
            gpu.device(),
            gpu.queue(),
            wgpu::TextureFormat::Rgba8UnormSrgb,
            SpriteBlend::Alpha,
        );
        let root = Element::Image {
            style: styled(Some(20.0), Some(20.0)),
            texture_index: 7,
        };
        let mut ui = UiRenderer::new();
        let result = ui.render_to_image(
            &root,
            100.0,
            100.0,
            &[],
            &renderer,
            gpu.device(),
            gpu.queue(),
        );
        assert!(
            matches!(result, Err(UiError::TextureIndexOutOfRange(7))),
            "index 7 with no textures must be TextureIndexOutOfRange, got {result:?}"
        );
    }

    fn test_rect(x: f32, y: f32, width: f32, height: f32, kind: ElementKind) -> ComputedRect {
        ComputedRect {
            x,
            y,
            width,
            height,
            kind,
        }
    }

    /// Container (idx 0, 0,0,200,200) + button 7 (idx 1, 10,10,80,30)
    /// + button 8 (idx 2, 10,50,80,30).
    fn two_button_layout() -> ComputedLayout {
        ComputedLayout {
            rects: vec![
                test_rect(0.0, 0.0, 200.0, 200.0, ElementKind::Container),
                test_rect(10.0, 10.0, 80.0, 30.0, ElementKind::Button { id: 7 }),
                test_rect(10.0, 50.0, 80.0, 30.0, ElementKind::Button { id: 8 }),
            ],
        }
    }

    fn assert_color_near(actual: [f32; 4], expected: [f32; 4], what: &str) {
        for channel in 0..4 {
            assert!(
                (actual[channel] - expected[channel]).abs() <= 1e-6,
                "{what}: actual {actual:?} expected {expected:?}"
            );
        }
    }

    fn assert_dst_near(actual: [f32; 4], expected: [f32; 4], what: &str) {
        assert_color_near(actual, expected, what);
    }

    #[test]
    fn hit_test_later_wins_half_open_and_zero_size_misses() {
        // Overlap: button 2 (idx 2) is later in pre-order than
        // button 1 (idx 1), so it wins inside the overlap.
        let layout = ComputedLayout {
            rects: vec![
                test_rect(0.0, 0.0, 100.0, 100.0, ElementKind::Container),
                test_rect(10.0, 10.0, 40.0, 30.0, ElementKind::Button { id: 1 }),
                test_rect(30.0, 20.0, 40.0, 30.0, ElementKind::Button { id: 2 }),
            ],
        };
        assert_eq!(hit_test(&layout, 35.0, 25.0), Some(2), "later sibling wins");
        assert_eq!(hit_test(&layout, 15.0, 15.0), Some(1));
        assert_eq!(hit_test(&layout, 5.0, 5.0), Some(0), "container only");
        assert_eq!(hit_test(&layout, 200.0, 200.0), None, "miss");

        // Half-open edges on a single rect: x==x+w and y==y+h miss,
        // just inside hits, the top-left corner itself hits.
        let single = ComputedLayout {
            rects: vec![test_rect(10.0, 10.0, 20.0, 20.0, ElementKind::Container)],
        };
        assert_eq!(hit_test(&single, 10.0, 10.0), Some(0));
        assert_eq!(hit_test(&single, 29.999, 29.999), Some(0));
        assert_eq!(hit_test(&single, 30.0, 15.0), None, "right edge excluded");
        assert_eq!(hit_test(&single, 15.0, 30.0), None, "bottom edge excluded");
        assert_eq!(hit_test(&single, 9.999, 15.0), None);

        // Zero-size rects never hit, even when last (topmost).
        let zero = ComputedLayout {
            rects: vec![
                test_rect(0.0, 0.0, 100.0, 100.0, ElementKind::Container),
                test_rect(10.0, 10.0, 0.0, 20.0, ElementKind::Button { id: 3 }),
                test_rect(10.0, 10.0, 20.0, 0.0, ElementKind::Button { id: 4 }),
            ],
        };
        assert_eq!(hit_test(&zero, 10.0, 10.0), Some(0));
        assert_eq!(hit_test(&zero, 15.0, 15.0), Some(0));
    }

    #[test]
    fn pointer_moved_sets_hover_and_preserves_pressed() {
        let layout = two_button_layout();
        let mut state = UiState::default();
        // Seed a press so we can prove Moved does not clear it.
        assert_eq!(
            state.handle_pointer(&layout, PointerEvent::Pressed { x: 50.0, y: 25.0 }),
            None
        );
        assert_eq!(state.hovered, Some(1));
        assert_eq!(state.pressed_button, Some(7));
        assert_eq!(state.focused, Some(1), "click focuses the button rect");

        assert_eq!(
            state.handle_pointer(&layout, PointerEvent::Moved { x: 50.0, y: 65.0 }),
            None
        );
        assert_eq!(state.hovered, Some(2));
        assert_eq!(
            state.pressed_button,
            Some(7),
            "Moved must leave pressed unchanged"
        );

        assert_eq!(
            state.handle_pointer(&layout, PointerEvent::Moved { x: 500.0, y: 500.0 }),
            None
        );
        assert_eq!(state.hovered, None);
    }

    #[test]
    fn pointer_press_release_click_semantics() {
        let layout = two_button_layout();
        let inside7 = PointerEvent::Pressed { x: 50.0, y: 25.0 };
        let release7 = PointerEvent::Released { x: 50.0, y: 25.0 };
        let release8 = PointerEvent::Released { x: 50.0, y: 65.0 };
        let on_container = PointerEvent::Pressed { x: 150.0, y: 150.0 };
        let release_container = PointerEvent::Released { x: 150.0, y: 150.0 };

        // Press-in / release-in on the same button clicks.
        let mut state = UiState::default();
        assert_eq!(state.handle_pointer(&layout, inside7), None);
        assert_eq!(
            state.handle_pointer(&layout, release7),
            Some(UiEvent::Clicked { id: 7 })
        );
        assert_eq!(state.pressed_button, None, "pressed cleared after release");
        assert_eq!(state.focused, Some(1));

        // Press-in / release-out (still in the container) does not.
        let mut state = UiState::default();
        assert_eq!(state.handle_pointer(&layout, inside7), None);
        assert_eq!(state.handle_pointer(&layout, release_container), None);
        assert_eq!(state.pressed_button, None);
        assert_eq!(state.hovered, Some(0));

        // Press-out / release-in does not click (no press captured).
        let mut state = UiState::default();
        assert_eq!(state.handle_pointer(&layout, on_container), None);
        assert_eq!(state.pressed_button, None);
        assert_eq!(state.focused, None, "pressing non-button does not focus");
        assert_eq!(state.handle_pointer(&layout, release7), None);
        assert_eq!(state.pressed_button, None);

        // Press button 7, release on button 8: different id, no click.
        let mut state = UiState::default();
        assert_eq!(state.handle_pointer(&layout, inside7), None);
        assert_eq!(state.handle_pointer(&layout, release8), None);
        assert_eq!(state.pressed_button, None);
    }

    #[test]
    fn keyboard_tab_cycles_three_buttons_and_activates_focused() {
        let layout = ComputedLayout {
            rects: vec![
                test_rect(0.0, 0.0, 300.0, 100.0, ElementKind::Container),
                test_rect(0.0, 0.0, 50.0, 20.0, ElementKind::Button { id: 11 }),
                test_rect(60.0, 0.0, 50.0, 20.0, ElementKind::Button { id: 22 }),
                test_rect(120.0, 0.0, 50.0, 20.0, ElementKind::Button { id: 33 }),
            ],
        };
        let mut state = UiState::default();
        assert_eq!(
            state.handle_key(&layout, UiKey::Enter),
            None,
            "no focus yet"
        );

        // Tab: None -> first -> ... -> wrap to first.
        for expected_focus in [Some(1), Some(2), Some(3), Some(1)] {
            assert_eq!(state.handle_key(&layout, UiKey::Tab), None);
            assert_eq!(state.focused, expected_focus);
        }
        // ShiftTab reverses, wrapping from first to last.
        for expected_focus in [Some(3), Some(2), Some(1), Some(3)] {
            assert_eq!(state.handle_key(&layout, UiKey::ShiftTab), None);
            assert_eq!(state.focused, expected_focus);
        }

        // Enter and Space both click the focused button (33).
        assert_eq!(
            state.handle_key(&layout, UiKey::Enter),
            Some(UiEvent::Clicked { id: 33 })
        );
        assert_eq!(
            state.handle_key(&layout, UiKey::Space),
            Some(UiEvent::Clicked { id: 33 })
        );

        // Escape clears focus and any pressed state.
        state.pressed_button = Some(33);
        assert_eq!(state.handle_key(&layout, UiKey::Escape), None);
        assert_eq!(state.focused, None);
        assert_eq!(state.pressed_button, None);
        assert_eq!(state.handle_key(&layout, UiKey::Space), None);

        // ShiftTab from None takes the last button.
        assert_eq!(state.handle_key(&layout, UiKey::ShiftTab), None);
        assert_eq!(state.focused, Some(3));
    }

    #[test]
    fn keyboard_without_buttons_never_focuses_or_clicks() {
        let layout = ComputedLayout {
            rects: vec![
                test_rect(0.0, 0.0, 200.0, 100.0, ElementKind::Container),
                test_rect(0.0, 0.0, 80.0, 20.0, ElementKind::Text),
            ],
        };
        let mut state = UiState::default();
        for key in [
            UiKey::Tab,
            UiKey::ShiftTab,
            UiKey::Enter,
            UiKey::Space,
            UiKey::Escape,
            UiKey::Char('a'),
            UiKey::Backspace,
            UiKey::Left,
            UiKey::Right,
            UiKey::Home,
            UiKey::End,
            UiKey::Delete,
        ] {
            assert_eq!(
                state.handle_key(&layout, key),
                None,
                "{key:?} must not emit"
            );
            assert_eq!(state.focused, None, "{key:?} must not focus");
        }
    }

    fn button_tree() -> Element {
        Element::Container {
            style: LayoutStyle {
                width: Some(400.0),
                height: Some(200.0),
                ..LayoutStyle::default()
            },
            children: vec![Element::Button {
                style: styled(Some(120.0), Some(40.0)),
                label: "OK".to_owned(),
                id: 42,
            }],
        }
    }

    fn text_input_root(style: LayoutStyle, value: &str, placeholder: &str) -> Element {
        Element::TextInput {
            style,
            id: 5,
            value: value.to_owned(),
            placeholder: placeholder.to_owned(),
        }
    }

    /// Container + button 1 (idx 1) + text input 5 (idx 2) +
    /// button 2 (idx 3), for mixed focus/edit tests.
    fn mixed_tree_with(input_id: u32, input_value: &str) -> Element {
        Element::Container {
            style: LayoutStyle {
                width: Some(400.0),
                height: Some(200.0),
                ..LayoutStyle::default()
            },
            children: vec![
                Element::Button {
                    style: styled(Some(80.0), Some(30.0)),
                    label: "A".to_owned(),
                    id: 1,
                },
                Element::TextInput {
                    style: styled(Some(160.0), Some(32.0)),
                    id: input_id,
                    value: input_value.to_owned(),
                    placeholder: "Type here".to_owned(),
                },
                Element::Button {
                    style: styled(Some(80.0), Some(30.0)),
                    label: "B".to_owned(),
                    id: 2,
                },
            ],
        }
    }

    fn mixed_tree() -> Element {
        mixed_tree_with(5, "")
    }

    /// Synthetic mixed layout matching [`mixed_tree`] indices.
    fn mixed_focus_layout() -> ComputedLayout {
        ComputedLayout {
            rects: vec![
                test_rect(0.0, 0.0, 400.0, 200.0, ElementKind::Container),
                test_rect(0.0, 0.0, 80.0, 30.0, ElementKind::Button { id: 1 }),
                test_rect(100.0, 40.0, 160.0, 32.0, ElementKind::TextInput { id: 5 }),
                test_rect(0.0, 80.0, 80.0, 30.0, ElementKind::Button { id: 2 }),
            ],
        }
    }

    fn solid_rects(draws: &[UiDraw]) -> Vec<(usize, [f32; 4], [f32; 4])> {
        draws
            .iter()
            .enumerate()
            .filter_map(|(index, draw)| match *draw {
                UiDraw::SolidRect { dst, color } => Some((index, dst, color)),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn renderer_pointer_without_layout_is_none_and_delegates_after_layout() {
        let mut root = button_tree();
        let mut ui = UiRenderer::new();
        // No layout yet: handlers return None and do not touch state.
        assert_eq!(
            ui.handle_pointer(&root, PointerEvent::Pressed { x: 5.0, y: 5.0 }),
            None
        );
        assert_eq!(ui.handle_key(&mut root, UiKey::Tab), None);
        assert_eq!(ui.state, UiState::default());

        let layout = ui
            .compute_layout(&root, 400.0, 200.0)
            .expect("button layout");
        assert_eq!(ui.last_layout, Some(layout.clone()));
        assert_eq!(layout.rects[1].kind, ElementKind::Button { id: 42 });
        let rect = layout.rects[1];
        let (cx, cy) = (rect.x + rect.width * 0.5, rect.y + rect.height * 0.5);

        assert_eq!(
            ui.handle_pointer(&root, PointerEvent::Pressed { x: cx, y: cy }),
            None
        );
        assert_eq!(ui.state.hovered, Some(1));
        assert_eq!(ui.state.focused, Some(1));
        assert_eq!(ui.state.pressed_button, Some(42));
        assert_eq!(
            ui.handle_pointer(&root, PointerEvent::Released { x: cx, y: cy }),
            Some(UiEvent::Clicked { id: 42 })
        );
        // Single button: Tab wraps onto itself; Escape clears focus.
        assert_eq!(ui.handle_key(&mut root, UiKey::Tab), None);
        assert_eq!(ui.state.focused, Some(1));
        assert_eq!(ui.handle_key(&mut root, UiKey::Escape), None);
        assert_eq!(ui.state.focused, None);

        // prepare_draws also stores the layout it was given.
        ui.last_layout = None;
        ui.prepare_draws(&root, &layout).expect("prepare draws");
        assert_eq!(ui.last_layout, Some(layout));
    }

    #[test]
    fn prepare_button_background_shading_and_focus_outline() {
        let root = button_tree();
        let mut ui = UiRenderer::new();
        let layout = ui
            .compute_layout(&root, 400.0, 200.0)
            .expect("button layout");
        let rect = layout.rects[1];

        // Default: one background SolidRect, then label glyphs.
        let draws = ui.prepare_draws(&root, &layout).expect("default draws");
        let solids = solid_rects(&draws);
        assert_eq!(
            solids.len(),
            1,
            "unfocused button emits only its background"
        );
        assert_dst_near(
            solids[0].1,
            [rect.x, rect.y, rect.width, rect.height],
            "default bg dst",
        );
        assert_color_near(solids[0].2, BUTTON_BG_COLOR, "default bg color");
        let first_glyph = draws
            .iter()
            .position(|draw| matches!(draw, UiDraw::TextGlyph { .. }))
            .expect("button label glyphs");
        assert!(solids[0].0 < first_glyph, "background must precede glyphs");

        // Hovered: base x1.3 -> [0.325, 0.325, 0.39, 1].
        ui.state.hovered = Some(1);
        let draws = ui.prepare_draws(&root, &layout).expect("hovered draws");
        let solids = solid_rects(&draws);
        assert_eq!(solids.len(), 1);
        assert_color_near(solids[0].2, [0.325, 0.325, 0.39, 1.0], "hovered bg color");

        // Pressed (hovered too): pressed wins, base x0.7.
        ui.state.pressed_button = Some(42);
        let draws = ui.prepare_draws(&root, &layout).expect("pressed draws");
        let solids = solid_rects(&draws);
        assert_color_near(
            solids[0].2,
            [0.175, 0.175, 0.21, 1.0],
            "pressed bg color (exact 0.25/0.30 x 0.7)",
        );

        // Focused: background + 4 inside-edge outline rects, all
        // before the label glyphs; the free prepare_draws agrees.
        ui.state.pressed_button = None;
        ui.state.focused = Some(1);
        let draws = ui.prepare_draws(&root, &layout).expect("focused draws");
        let solids = solid_rects(&draws);
        assert_eq!(solids.len(), 5, "focused button emits bg + 4 outline edges");
        let t = BUTTON_FOCUS_OUTLINE_THICKNESS;
        let expected_edges = [
            [rect.x, rect.y, rect.width, t],
            [rect.x, rect.y + rect.height - t, rect.width, t],
            [rect.x, rect.y, t, rect.height],
            [rect.x + rect.width - t, rect.y, t, rect.height],
        ];
        for (solid, expected_dst) in solids[1..].iter().zip(expected_edges.iter()) {
            assert_dst_near(solid.1, *expected_dst, "focus outline dst");
            assert_color_near(solid.2, BUTTON_FOCUS_OUTLINE_COLOR, "focus outline color");
        }
        let first_glyph = draws
            .iter()
            .position(|draw| matches!(draw, UiDraw::TextGlyph { .. }))
            .expect("button label glyphs");
        assert!(
            solids[solids.len() - 1].0 < first_glyph,
            "outline must precede glyphs"
        );

        let mut atlas = GlyphAtlas::new();
        let free_draws = prepare_draws(&root, &layout, &ui.state, &mut atlas)
            .expect("free prepare_draws with state");
        let free_solids = solid_rects(&free_draws);
        assert_eq!(free_solids.len(), 5);
        assert_color_near(
            free_solids[0].2,
            [0.325, 0.325, 0.39, 1.0],
            "free hovered bg",
        );
    }

    #[test]
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn gpu_button_hover_and_focus_pixels() {
        let Some(gpu) = request_gpu() else {
            return;
        };
        let renderer = SpriteRenderer::new_with_blend(
            gpu.device(),
            gpu.queue(),
            wgpu::TextureFormat::Rgba8UnormSrgb,
            SpriteBlend::Alpha,
        );
        assert!(
            !renderer.shader_fallback_active(),
            "sprite WGSL must not fall back"
        );

        let root = button_tree();
        let mut ui = UiRenderer::new();
        let layout = ui
            .compute_layout(&root, 400.0, 200.0)
            .expect("button layout");
        let rect = layout.rects[1];
        assert_eq!(rect.kind, ElementKind::Button { id: 42 });

        // Interior probe away from the "OK" glyphs (left) and from
        // every outline edge (right/bottom margins inside the rect).
        let probe_x = (rect.x + rect.width - 10.0) as u32;
        let probe_y = (rect.y + rect.height - 8.0) as u32;
        // Top outline probe: middle of the 2px top edge, right side.
        let outline_x = (rect.x + rect.width - 5.0) as u32;
        let outline_y = (rect.y + 1.0) as u32;

        let render = |ui: &mut UiRenderer| {
            ui.render_to_image(
                &root,
                400.0,
                200.0,
                &[],
                &renderer,
                gpu.device(),
                gpu.queue(),
            )
            .expect("button render")
        };

        // Unhovered base background.
        let base_image = render(&mut ui);
        let base = base_image.pixel(probe_x, probe_y).expect("base bg pixel");
        eprintln!("button bg unhovered at ({probe_x},{probe_y}): {base:?}");

        // Hovered: same pixel must be lighter. Linear 0.25 -> sRGB
        // ~137 and 0.25*1.3=0.325 -> ~154 (delta ~17); assert >=10
        // per RGB channel to allow GPU rounding/filtering slack.
        ui.state.hovered = Some(1);
        let hover_image = render(&mut ui);
        let hovered = hover_image
            .pixel(probe_x, probe_y)
            .expect("hovered bg pixel");
        eprintln!("button bg hovered at ({probe_x},{probe_y}): {hovered:?}");
        for channel in 0..3 {
            let delta = i32::from(hovered[channel]) - i32::from(base[channel]);
            assert!(
                delta >= 10,
                "hovered channel {channel} must be >=10 lighter: base {base:?} hovered {hovered:?}"
            );
        }
        assert_eq!(hovered[3], 255);
        assert_eq!(base[3], 255);

        // Focused: the top-edge pixel must be near the accent
        // linear [0.4, 0.6, 1.0] -> sRGB ~(170, 203, 255); assert
        // ranges, not exact bytes (encoding/filter slack).
        ui.state.focused = Some(1);
        let focus_image = render(&mut ui);
        let outline = focus_image
            .pixel(outline_x, outline_y)
            .expect("focus outline pixel");
        eprintln!("button focus outline at ({outline_x},{outline_y}): {outline:?}");
        assert!(
            (150..=190).contains(&i32::from(outline[0])),
            "focus outline red must be in sRGB range for linear 0.4, got {outline:?}"
        );
        assert!(
            (185..=220).contains(&i32::from(outline[1])),
            "focus outline green must be in sRGB range for linear 0.6, got {outline:?}"
        );
        assert!(
            outline[2] >= 240,
            "focus outline blue must be near 255 for linear 1.0, got {outline:?}"
        );
        assert_eq!(outline[3], 255);
        // The interior is still the hovered background (focus adds
        // only the outline), proving outline pixels are edge-only.
        let focused_interior = focus_image
            .pixel(probe_x, probe_y)
            .expect("focused interior pixel");
        assert_eq!(focused_interior, hovered);
    }

    #[test]
    fn text_input_layout_measures_placeholder_value_or_fixed_width() {
        // Auto width, empty value: placeholder drives a visible
        // rect; height is one line (16 * 1.25 = 20).
        let root = text_input_root(LayoutStyle::default(), "", "Type here");
        let layout = compute_layout(&root, 400.0, 200.0).expect("placeholder layout");
        let rect = layout.rects[0];
        eprintln!("placeholder-measured input rect: {rect:?}");
        assert_eq!(rect.kind, ElementKind::TextInput { id: 5 });
        assert_eq!(rect.text_input_id(), Some(5));
        assert_eq!(rect.button_id(), None);
        assert!(rect.is_focusable());
        assert!(
            (rect.height - 20.0).abs() <= 1.0,
            "single-line height must be 20, got {}",
            rect.height
        );
        assert!(
            rect.width > 30.0 && rect.width < 400.0,
            "placeholder-shaped width must be positive and within available, got {}",
            rect.width
        );
        let placeholder_width = rect.width;

        // A longer value widens the auto rect beyond the placeholder.
        let root = text_input_root(
            LayoutStyle::default(),
            "Type here and considerably more text",
            "Type",
        );
        let layout = compute_layout(&root, 400.0, 200.0).expect("value layout");
        assert!(
            layout.rects[0].width > placeholder_width,
            "longer value ({}) must out-measure placeholder width ({placeholder_width})",
            layout.rects[0].width
        );

        // Both empty + auto: width 0 (documented caveat), height
        // still one line.
        let root = text_input_root(LayoutStyle::default(), "", "");
        let layout = compute_layout(&root, 400.0, 200.0).expect("empty layout");
        assert!(
            layout.rects[0].width.abs() <= 1.0,
            "empty value+placeholder must measure width 0, got {}",
            layout.rects[0].width
        );
        assert!(
            (layout.rects[0].height - 20.0).abs() <= 1.0,
            "empty input height must still be one line, got {}",
            layout.rects[0].height
        );

        // Fixed style width wins over either measured string.
        for value in ["", "Type here and considerably more text"] {
            let root = text_input_root(styled(Some(160.0), None), value, "Type here");
            let layout = compute_layout(&root, 400.0, 200.0).expect("fixed layout");
            assert!(
                (layout.rects[0].width - 160.0).abs() <= 1.0,
                "fixed width 160 must win for value {value:?}, got {}",
                layout.rects[0].width
            );
        }
    }

    #[test]
    fn keyboard_tab_traverses_mixed_focusables_in_preorder() {
        let layout = mixed_focus_layout();
        let mut state = UiState::default();
        // Tab: None -> button1 -> input -> button2 -> wrap.
        for expected_focus in [Some(1), Some(2), Some(3), Some(1)] {
            assert_eq!(state.handle_key(&layout, UiKey::Tab), None);
            assert_eq!(state.focused, expected_focus);
        }
        // ShiftTab reverses, wrapping from first to last.
        for expected_focus in [Some(3), Some(2), Some(1), Some(3)] {
            assert_eq!(state.handle_key(&layout, UiKey::ShiftTab), None);
            assert_eq!(state.focused, expected_focus);
        }
        // Tree-less handle_key never edits/clicks on a focused
        // text input (apply_key_to_tree owns those semantics).
        state.focused = Some(2);
        state.cursor = Some(1);
        for key in [
            UiKey::Enter,
            UiKey::Space,
            UiKey::Char('x'),
            UiKey::Backspace,
            UiKey::Left,
            UiKey::Right,
            UiKey::Home,
            UiKey::End,
            UiKey::Delete,
        ] {
            assert_eq!(
                state.handle_key(&layout, key),
                None,
                "{key:?} on tree-less text focus must not emit"
            );
            assert_eq!(
                state.cursor,
                Some(1),
                "{key:?} tree-less must not move the cursor (needs the value)"
            );
        }
    }

    #[test]
    fn pointer_press_text_input_focuses_without_pressing() {
        let layout = mixed_focus_layout();
        let mut state = UiState {
            cursor: Some(1),
            ..UiState::default()
        };
        // Press the input (centre 180,56): focuses, never presses.
        // Tree-less tier: focus change resets cursor to end (None);
        // click-to-position is the tree-aware tier's job.
        assert_eq!(
            state.handle_pointer(&layout, PointerEvent::Pressed { x: 180.0, y: 56.0 }),
            None
        );
        assert_eq!(state.hovered, Some(2));
        assert_eq!(state.focused, Some(2), "press must focus the input");
        assert_eq!(state.cursor, None, "press focus reset: cursor = end");
        assert_eq!(
            state.pressed_button, None,
            "text inputs must not set pressed_button"
        );
        // Release on the input: no click event for text inputs.
        assert_eq!(
            state.handle_pointer(&layout, PointerEvent::Released { x: 180.0, y: 56.0 }),
            None
        );
        assert_eq!(state.pressed_button, None);
        assert_eq!(state.focused, Some(2));

        // Buttons still press/click as before (U4 regression).
        assert_eq!(
            state.handle_pointer(&layout, PointerEvent::Pressed { x: 40.0, y: 15.0 }),
            None
        );
        assert_eq!(state.pressed_button, Some(1));
        assert_eq!(state.focused, Some(1));
        assert_eq!(
            state.handle_pointer(&layout, PointerEvent::Released { x: 40.0, y: 15.0 }),
            Some(UiEvent::Clicked { id: 1 })
        );
    }

    #[test]
    fn apply_key_to_tree_edits_focused_text_input_at_end() {
        fn value_of(root: &mut Element) -> String {
            find_text_input_mut(root, 5)
                .expect("mixed tree input")
                .clone()
        }
        let mut root = mixed_tree();
        let layout = compute_layout(&root, 400.0, 200.0).expect("mixed layout");
        assert_eq!(layout.rects[2].kind, ElementKind::TextInput { id: 5 });
        let mut state = UiState::default();

        // Tab via the tree path: button1 -> input.
        assert_eq!(
            apply_key_to_tree(&mut state, &mut root, &layout, UiKey::Tab),
            None
        );
        assert_eq!(state.focused, Some(1));
        assert_eq!(
            apply_key_to_tree(&mut state, &mut root, &layout, UiKey::Tab),
            None
        );
        assert_eq!(state.focused, Some(2));

        // Control characters are ignored (no IME in v1).
        assert_eq!(
            apply_key_to_tree(&mut state, &mut root, &layout, UiKey::Char('\n')),
            None
        );
        assert_eq!(value_of(&mut root), "");

        // Char appends at the end, emitting the full new value.
        assert_eq!(
            apply_key_to_tree(&mut state, &mut root, &layout, UiKey::Char('h')),
            Some(UiEvent::TextChanged {
                id: 5,
                value: "h".to_owned()
            })
        );
        assert_eq!(
            apply_key_to_tree(&mut state, &mut root, &layout, UiKey::Char('i')),
            Some(UiEvent::TextChanged {
                id: 5,
                value: "hi".to_owned()
            })
        );
        assert_eq!(value_of(&mut root), "hi");

        // Space on a focused text input edits (precedence over
        // button activation — there is no button focus here).
        assert_eq!(
            apply_key_to_tree(&mut state, &mut root, &layout, UiKey::Space),
            Some(UiEvent::TextChanged {
                id: 5,
                value: "hi ".to_owned()
            })
        );

        // Backspace pops the last char; empty pop emits nothing.
        for expected in ["hi", "h", ""] {
            assert_eq!(
                apply_key_to_tree(&mut state, &mut root, &layout, UiKey::Backspace),
                Some(UiEvent::TextChanged {
                    id: 5,
                    value: expected.to_owned()
                })
            );
            assert_eq!(value_of(&mut root), expected);
        }
        assert_eq!(
            apply_key_to_tree(&mut state, &mut root, &layout, UiKey::Backspace),
            None,
            "backspace on empty must not emit"
        );
        assert_eq!(value_of(&mut root), "");

        // Rebuild "hi", then Enter submits without changing it.
        assert_eq!(
            apply_key_to_tree(&mut state, &mut root, &layout, UiKey::Char('h')),
            Some(UiEvent::TextChanged {
                id: 5,
                value: "h".to_owned()
            })
        );
        assert_eq!(
            apply_key_to_tree(&mut state, &mut root, &layout, UiKey::Char('i')),
            Some(UiEvent::TextChanged {
                id: 5,
                value: "hi".to_owned()
            })
        );
        assert_eq!(
            apply_key_to_tree(&mut state, &mut root, &layout, UiKey::Enter),
            Some(UiEvent::TextSubmitted {
                id: 5,
                value: "hi".to_owned()
            })
        );
        assert_eq!(value_of(&mut root), "hi", "submit must not mutate");

        // Escape clears focus; further chars have no target.
        assert_eq!(
            apply_key_to_tree(&mut state, &mut root, &layout, UiKey::Escape),
            None
        );
        assert_eq!(state.focused, None);
        assert_eq!(
            apply_key_to_tree(&mut state, &mut root, &layout, UiKey::Char('x')),
            None
        );
        assert_eq!(value_of(&mut root), "hi");
    }

    #[test]
    fn apply_key_to_tree_space_clicks_button_and_char_is_noop_there() {
        let mut root = mixed_tree();
        let layout = compute_layout(&root, 400.0, 200.0).expect("mixed layout");
        let mut state = UiState::default();
        assert_eq!(
            apply_key_to_tree(&mut state, &mut root, &layout, UiKey::Tab),
            None
        );
        assert_eq!(state.focused, Some(1), "first focusable is button 1");

        // Regression (U4): Space/Enter on a focused *button* click.
        assert_eq!(
            apply_key_to_tree(&mut state, &mut root, &layout, UiKey::Space),
            Some(UiEvent::Clicked { id: 1 })
        );
        assert_eq!(
            apply_key_to_tree(&mut state, &mut root, &layout, UiKey::Enter),
            Some(UiEvent::Clicked { id: 1 })
        );
        // Char/Backspace with button focus have no text target.
        for key in [UiKey::Char('x'), UiKey::Backspace] {
            assert_eq!(
                apply_key_to_tree(&mut state, &mut root, &layout, key),
                None,
                "{key:?} on button focus must not emit"
            );
        }
        assert_eq!(
            find_text_input_mut(&mut root, 5)
                .expect("mixed tree input")
                .as_str(),
            "",
            "button-focused keys must not edit the unfocused input"
        );
    }

    #[test]
    fn apply_key_to_tree_stale_text_focus_is_none_without_panic() {
        // Layout resolves focused id 5, but this tree only has id 99.
        let layout = compute_layout(&mixed_tree(), 400.0, 200.0).expect("mixed layout");
        let mut root = mixed_tree_with(99, "keep");
        let mut state = UiState {
            focused: Some(2),
            ..UiState::default()
        };
        for key in [
            UiKey::Char('x'),
            UiKey::Space,
            UiKey::Backspace,
            UiKey::Enter,
            UiKey::Left,
            UiKey::Right,
            UiKey::Home,
            UiKey::End,
            UiKey::Delete,
        ] {
            assert_eq!(
                apply_key_to_tree(&mut state, &mut root, &layout, key),
                None,
                "{key:?} with stale input id must not emit"
            );
        }
        assert_eq!(
            find_text_input_mut(&mut root, 99)
                .expect("stale tree input")
                .as_str(),
            "keep",
            "stale-focus edits must leave the tree untouched"
        );

        // Out-of-range stale focus index: also None, no panic.
        state.focused = Some(999);
        for key in [
            UiKey::Char('x'),
            UiKey::Space,
            UiKey::Backspace,
            UiKey::Enter,
        ] {
            assert_eq!(
                apply_key_to_tree(&mut state, &mut root, &layout, key),
                None,
                "{key:?} with out-of-range focus must not emit"
            );
        }
    }

    #[test]
    fn renderer_handle_key_without_layout_leaves_tree_untouched_then_edits() {
        let mut root = mixed_tree();
        let mut ui = UiRenderer::new();
        assert_eq!(ui.handle_key(&mut root, UiKey::Char('h')), None);
        assert_eq!(
            find_text_input_mut(&mut root, 5)
                .expect("mixed tree input")
                .as_str(),
            "",
            "no-layout key handling must not edit the tree"
        );
        ui.compute_layout(&root, 400.0, 200.0)
            .expect("mixed layout");
        assert_eq!(ui.handle_key(&mut root, UiKey::Tab), None);
        assert_eq!(ui.handle_key(&mut root, UiKey::Tab), None);
        assert_eq!(ui.state.focused, Some(2));
        assert_eq!(
            ui.handle_key(&mut root, UiKey::Char('h')),
            Some(UiEvent::TextChanged {
                id: 5,
                value: "h".to_owned()
            })
        );
        assert_eq!(
            find_text_input_mut(&mut root, 5)
                .expect("mixed tree input")
                .as_str(),
            "h"
        );
    }

    #[test]
    fn caret_movement_mid_text_insert_and_delete_sequence() {
        fn value_of(root: &mut Element) -> String {
            find_text_input_mut(root, 5)
                .expect("mixed tree input")
                .clone()
        }
        let mut root = mixed_tree();
        let layout = compute_layout(&root, 400.0, 200.0).expect("mixed layout");
        let mut state = UiState::default();
        // Focus the input (button1 -> input); focus resets caret
        // to the end sentinel.
        assert_eq!(
            apply_key_to_tree(&mut state, &mut root, &layout, UiKey::Tab),
            None
        );
        assert_eq!(
            apply_key_to_tree(&mut state, &mut root, &layout, UiKey::Tab),
            None
        );
        assert_eq!(state.focused, Some(2));
        assert_eq!(state.cursor, None, "focus onto input: cursor = end");

        // Type "héllo": each Char inserts at the (end) cursor.
        for (c, expected) in [
            ('h', "h"),
            ('é', "hé"),
            ('l', "hél"),
            ('l', "héll"),
            ('o', "héllo"),
        ] {
            assert_eq!(
                apply_key_to_tree(&mut state, &mut root, &layout, UiKey::Char(c)),
                Some(UiEvent::TextChanged {
                    id: 5,
                    value: expected.to_owned()
                }),
                "typing {c:?}"
            );
        }
        assert_eq!(value_of(&mut root), "héllo");
        assert_eq!(state.cursor, None, "typing at end keeps the end sentinel");

        // Left x2: cursor-only (no events), lands after "hél".
        for expected_cursor in [Some(4), Some(3)] {
            assert_eq!(
                apply_key_to_tree(&mut state, &mut root, &layout, UiKey::Left),
                None,
                "Left must not emit"
            );
            assert_eq!(state.cursor, expected_cursor);
        }
        // Mid-text insert at char 3.
        assert_eq!(
            apply_key_to_tree(&mut state, &mut root, &layout, UiKey::Char('X')),
            Some(UiEvent::TextChanged {
                id: 5,
                value: "hélXlo".to_owned()
            })
        );
        assert_eq!(state.cursor, Some(4), "insert advances by one char");
        // Right: cursor-only move before the final 'o'.
        assert_eq!(
            apply_key_to_tree(&mut state, &mut root, &layout, UiKey::Right),
            None
        );
        assert_eq!(state.cursor, Some(5));
        // Home, then forward Delete removes 'h' (index unchanged).
        assert_eq!(
            apply_key_to_tree(&mut state, &mut root, &layout, UiKey::Home),
            None
        );
        assert_eq!(state.cursor, Some(0));
        assert_eq!(
            apply_key_to_tree(&mut state, &mut root, &layout, UiKey::Delete),
            Some(UiEvent::TextChanged {
                id: 5,
                value: "élXlo".to_owned()
            })
        );
        assert_eq!(state.cursor, Some(0), "Delete keeps the cursor index");
        // Backspace at 0: no-op, no event, value untouched.
        assert_eq!(
            apply_key_to_tree(&mut state, &mut root, &layout, UiKey::Backspace),
            None,
            "backspace at 0 must not emit"
        );
        assert_eq!(value_of(&mut root), "élXlo");
        assert_eq!(state.cursor, Some(0));
        // End sentinel; Delete/Right at the end are no-ops.
        assert_eq!(
            apply_key_to_tree(&mut state, &mut root, &layout, UiKey::End),
            None
        );
        assert_eq!(state.cursor, None, "End stores the end sentinel");
        for key in [UiKey::Delete, UiKey::Right] {
            assert_eq!(
                apply_key_to_tree(&mut state, &mut root, &layout, key),
                None,
                "{key:?} at end must not emit"
            );
            assert_eq!(state.cursor, None, "{key:?} at end keeps the sentinel");
            assert_eq!(value_of(&mut root), "élXlo");
        }
        // Backspace from the end deletes the last char, stays end.
        assert_eq!(
            apply_key_to_tree(&mut state, &mut root, &layout, UiKey::Backspace),
            Some(UiEvent::TextChanged {
                id: 5,
                value: "élXl".to_owned()
            })
        );
        assert_eq!(state.cursor, None);
    }

    #[test]
    fn char_helpers_and_unicode_insert_use_char_indices() {
        fn value_of(root: &mut Element) -> String {
            find_text_input_mut(root, 5)
                .expect("mixed tree input")
                .clone()
        }
        // "aé😀b": 4 chars, 8 bytes (a=1, é=2, emoji=4, b=1).
        let s = "aé😀b";
        assert_eq!(char_count(s), 4);
        assert_eq!(s.len(), 8);
        for (char_idx, byte) in [(0, 0), (1, 1), (2, 3), (3, 7), (4, 8), (99, 8)] {
            assert_eq!(
                char_to_byte(s, char_idx),
                byte,
                "byte offset of char {char_idx} in {s:?}"
            );
        }

        let mut root = mixed_tree_with(5, s);
        let layout = compute_layout(&root, 400.0, 200.0).expect("mixed layout");
        // Cursor 1 = between 'a' and 'é': insert is byte-correct.
        let mut state = UiState {
            focused: Some(2),
            cursor: Some(1),
            ..UiState::default()
        };
        assert_eq!(
            apply_key_to_tree(&mut state, &mut root, &layout, UiKey::Char('X')),
            Some(UiEvent::TextChanged {
                id: 5,
                value: "aXé😀b".to_owned()
            })
        );
        assert_eq!(value_of(&mut root), "aXé😀b");
        assert_eq!(state.cursor, Some(2));
        // Cursor 4 in "aXé😀b" = between emoji and 'b'.
        state.cursor = Some(4);
        assert_eq!(
            apply_key_to_tree(&mut state, &mut root, &layout, UiKey::Char('Y')),
            Some(UiEvent::TextChanged {
                id: 5,
                value: "aXé😀Yb".to_owned()
            })
        );
        assert_eq!(state.cursor, Some(5));
        // A stale cursor past the end clamps to the end at use:
        // the insert appends and canonicalizes to None.
        let mut root = mixed_tree_with(5, "ab");
        let mut state = UiState {
            focused: Some(2),
            cursor: Some(99),
            ..UiState::default()
        };
        assert_eq!(
            apply_key_to_tree(&mut state, &mut root, &layout, UiKey::Char('Z')),
            Some(UiEvent::TextChanged {
                id: 5,
                value: "abZ".to_owned()
            })
        );
        assert_eq!(value_of(&mut root), "abZ");
        assert_eq!(state.cursor, None, "clamped end insert stores the sentinel");
    }

    #[test]
    fn caret_resets_to_end_on_every_focus_change() {
        let layout = mixed_focus_layout();
        let mut state = UiState {
            cursor: Some(1),
            ..UiState::default()
        };
        // Tab onto button1, then onto the text input: both reset.
        assert_eq!(state.handle_key(&layout, UiKey::Tab), None);
        assert_eq!(state.focused, Some(1));
        assert_eq!(state.cursor, None);
        state.cursor = Some(2);
        assert_eq!(state.handle_key(&layout, UiKey::Tab), None);
        assert_eq!(state.focused, Some(2));
        assert_eq!(state.cursor, None, "Tab onto text input: cursor = end");
        // Tab off to button2, ShiftTab back onto the input: reset.
        state.cursor = Some(0);
        assert_eq!(state.handle_key(&layout, UiKey::Tab), None);
        assert_eq!(state.focused, Some(3));
        assert_eq!(state.cursor, None);
        state.cursor = Some(1);
        assert_eq!(state.handle_key(&layout, UiKey::ShiftTab), None);
        assert_eq!(state.focused, Some(2));
        assert_eq!(state.cursor, None, "ShiftTab onto text input: cursor = end");
        // Pressing a button also resets (focus leaves text).
        state.cursor = Some(3);
        assert_eq!(
            state.handle_pointer(&layout, PointerEvent::Pressed { x: 40.0, y: 15.0 }),
            None
        );
        assert_eq!(state.focused, Some(1));
        assert_eq!(state.cursor, None);
        // Escape clears focus and caret together.
        state.cursor = Some(1);
        assert_eq!(state.handle_key(&layout, UiKey::Escape), None);
        assert_eq!(state.focused, None);
        assert_eq!(state.cursor, None);
    }

    #[test]
    fn click_to_position_sets_cursor_and_insert_lands_there() {
        let style = styled(Some(200.0), Some(40.0));
        let mut root = text_input_root(style, "hello", "");
        let mut ui = UiRenderer::new();
        let layout = ui
            .compute_layout(&root, 400.0, 200.0)
            .expect("input layout");
        let rect = layout.rects[0];
        assert_eq!(rect.kind, ElementKind::TextInput { id: 5 });
        eprintln!("click-position input rect: {rect:?}");

        // Press 2px into the rect: before the first char's shaped
        // prefix width (16px 'h' is wider than 2px), so the
        // nearest boundary at/before the click is char 0.
        let near_start = PointerEvent::Pressed {
            x: rect.x + 2.0,
            y: rect.y + 10.0,
        };
        assert_eq!(ui.handle_pointer(&root, near_start), None);
        eprintln!("cursor after press at rect.x+2: {:?}", ui.state.cursor);
        assert_eq!(ui.state.focused, Some(0));
        assert_eq!(
            ui.state.cursor,
            Some(0),
            "click at rect.x+2 must land at char 0"
        );
        // The next typed char inserts there.
        assert_eq!(
            ui.handle_key(&mut root, UiKey::Char('X')),
            Some(UiEvent::TextChanged {
                id: 5,
                value: "Xhello".to_owned()
            })
        );
        assert_eq!(ui.state.cursor, Some(1));

        // Press near the rect's right edge (past the shaped text
        // end): caret lands at the end (None sentinel, i.e. the
        // char count), and typing appends.
        let near_end = PointerEvent::Pressed {
            x: rect.x + rect.width - 2.0,
            y: rect.y + 10.0,
        };
        assert_eq!(ui.handle_pointer(&root, near_end), None);
        eprintln!("cursor after press near rect end: {:?}", ui.state.cursor);
        assert_eq!(ui.state.focused, Some(0));
        assert_eq!(ui.state.cursor, None, "click past text end: cursor = end");
        assert_eq!(
            ui.handle_key(&mut root, UiKey::Char('!')),
            Some(UiEvent::TextChanged {
                id: 5,
                value: "Xhello!".to_owned()
            })
        );
        assert_eq!(ui.state.cursor, None);

        // The free tree-aware tier agrees (fresh FontSystem path).
        let mut state = UiState::default();
        assert_eq!(
            apply_pointer_to_tree(&mut state, &root, &layout, near_start),
            None
        );
        assert_eq!(state.focused, Some(0));
        assert_eq!(state.cursor, Some(0));
    }

    #[test]
    fn caret_draw_sits_at_cursor_prefix_width() {
        let style = styled(Some(200.0), Some(40.0));
        let root = text_input_root(style, "hello", "");
        let layout = compute_layout(&root, 400.0, 200.0).expect("input layout");
        let rect = layout.rects[0];
        let mut atlas = GlyphAtlas::new();
        let mut caret_xs = Vec::new();
        for cursor in [Some(0), Some(2), None] {
            let state = UiState {
                focused: Some(0),
                cursor,
                ..UiState::default()
            };
            let draws = prepare_draws(&root, &layout, &state, &mut atlas).expect("input draws");
            let caret = solid_rects(&draws)
                .into_iter()
                .find(|(_, _, color)| *color == TEXT_INPUT_CARET_COLOR)
                .expect("focused input must draw a caret");
            caret_xs.push(caret.1[0]);
        }
        eprintln!("caret xs for [0, 2, end] in rect {rect:?}: {caret_xs:?}");
        assert!(
            (caret_xs[0] - rect.x).abs() <= 1.0,
            "cursor 0 caret must sit at text start {}, got {}",
            rect.x,
            caret_xs[0]
        );
        assert!(
            caret_xs[0] < caret_xs[1] && caret_xs[1] < caret_xs[2],
            "caret x must increase with cursor: {caret_xs:?}"
        );
        assert!(
            caret_xs[1] > rect.x + 2.0,
            "cursor 2 caret must sit past 'he' inside the rect, got {} (rect {rect:?})",
            caret_xs[1]
        );
        assert!(
            caret_xs[2] > rect.x + 5.0 && caret_xs[2] < rect.x + rect.width,
            "end caret must sit after 'hello' inside the rect, got {} (rect {rect:?})",
            caret_xs[2]
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn prepare_text_input_placeholder_value_focus_and_caret() {
        let style = styled(Some(200.0), Some(40.0));
        let root = text_input_root(style, "", "Type here");
        let layout = compute_layout(&root, 400.0, 200.0).expect("input layout");
        let rect = layout.rects[0];

        // Unfocused + empty value: bg + dim placeholder glyphs only
        // (no outline, no caret).
        let mut atlas = GlyphAtlas::new();
        let draws = prepare_draws(&root, &layout, &UiState::default(), &mut atlas)
            .expect("unfocused draws");
        let solids = solid_rects(&draws);
        assert_eq!(solids.len(), 1, "unfocused input emits only its bg");
        assert_dst_near(
            solids[0].1,
            [rect.x, rect.y, rect.width, rect.height],
            "input bg dst",
        );
        assert_color_near(solids[0].2, TEXT_INPUT_BG_COLOR, "input bg color");
        let glyph_colors: Vec<[f32; 4]> = draws
            .iter()
            .filter_map(|draw| match *draw {
                UiDraw::TextGlyph { color, .. } => Some(color),
                _ => None,
            })
            .collect();
        assert!(
            !glyph_colors.is_empty(),
            "placeholder 'Type here' must produce glyph draws"
        );
        assert!(
            glyph_colors
                .iter()
                .all(|color| *color == TEXT_INPUT_PLACEHOLDER_COLOR),
            "empty value glyphs must use the placeholder color, got {glyph_colors:?}"
        );

        // Focused + empty: bg + 4 outline edges + caret at text start.
        let focused_state = UiState {
            focused: Some(0),
            ..UiState::default()
        };
        let draws =
            prepare_draws(&root, &layout, &focused_state, &mut atlas).expect("focused draws");
        let solids = solid_rects(&draws);
        assert_eq!(
            solids.len(),
            6,
            "focused empty input emits bg + 4 outline + caret"
        );
        assert_color_near(solids[0].2, TEXT_INPUT_BG_COLOR, "focused bg color");
        let t = BUTTON_FOCUS_OUTLINE_THICKNESS;
        for (solid, expected_dst) in solids[1..5].iter().zip([
            [rect.x, rect.y, rect.width, t],
            [rect.x, rect.y + rect.height - t, rect.width, t],
            [rect.x, rect.y, t, rect.height],
            [rect.x + rect.width - t, rect.y, t, rect.height],
        ]) {
            assert_dst_near(solid.1, expected_dst, "input focus outline dst");
            assert_color_near(
                solid.2,
                BUTTON_FOCUS_OUTLINE_COLOR,
                "input focus outline color",
            );
        }
        let caret = solids
            .iter()
            .find(|(_, _, color)| *color == TEXT_INPUT_CARET_COLOR)
            .expect("focused input must draw a caret");
        eprintln!("empty-value caret dst: {:?}", caret.1);
        assert!(
            (caret.1[0] - rect.x).abs() <= 1.0,
            "empty-value caret must sit at text start x={}, got {}",
            rect.x,
            caret.1[0]
        );
        assert!(
            (caret.1[2] - TEXT_INPUT_CARET_WIDTH).abs() <= 1.0 && (caret.1[3] - 20.0).abs() <= 1.0,
            "caret must be 2x20 (font 16*1.25), got {:?}",
            caret.1
        );

        // Focused + value "Hi": bright value glyphs, caret after text.
        let root = text_input_root(style, "Hi", "Type here");
        let layout = compute_layout(&root, 400.0, 200.0).expect("value layout");
        let rect = layout.rects[0];
        let draws = prepare_draws(&root, &layout, &focused_state, &mut atlas).expect("value draws");
        let glyph_colors: Vec<[f32; 4]> = draws
            .iter()
            .filter_map(|draw| match *draw {
                UiDraw::TextGlyph { color, .. } => Some(color),
                _ => None,
            })
            .collect();
        assert!(
            !glyph_colors.is_empty()
                && glyph_colors
                    .iter()
                    .all(|color| *color == TEXT_INPUT_TEXT_COLOR),
            "value glyphs must use the text color, got {glyph_colors:?}"
        );
        let solids = solid_rects(&draws);
        let caret = solids
            .iter()
            .find(|(_, _, color)| *color == TEXT_INPUT_CARET_COLOR)
            .expect("focused value input must draw a caret");
        eprintln!("value caret dst: {:?} (rect {rect:?})", caret.1);
        assert!(
            caret.1[0] > rect.x + 5.0 && caret.1[0] < rect.x + rect.width,
            "caret must sit after 'Hi' inside the rect, got x={} rect {rect:?}",
            caret.1[0]
        );
        assert!(
            (caret.1[2] - TEXT_INPUT_CARET_WIDTH).abs() <= 1.0 && (caret.1[3] - 20.0).abs() <= 1.0,
            "caret must be 2x20, got {:?}",
            caret.1
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn gpu_text_input_value_placeholder_brightness_and_focus_outline() {
        let Some(gpu) = request_gpu() else {
            return;
        };
        let renderer = SpriteRenderer::new_with_blend(
            gpu.device(),
            gpu.queue(),
            wgpu::TextureFormat::Rgba8UnormSrgb,
            SpriteBlend::Alpha,
        );
        assert!(
            !renderer.shader_fallback_active(),
            "sprite WGSL must not fall back"
        );
        let clear_image = renderer
            .render_sprites(&[], 400, 200)
            .expect("clear reference render");
        let clear = clear_image.pixel(0, 0).expect("clear pixel");

        let input_tree = |value: &str, placeholder: &str| Element::Container {
            style: LayoutStyle {
                width: Some(400.0),
                height: Some(200.0),
                ..LayoutStyle::default()
            },
            children: vec![Element::TextInput {
                style: styled(Some(200.0), Some(40.0)),
                id: 5,
                value: value.to_owned(),
                placeholder: placeholder.to_owned(),
            }],
        };
        let value_root = input_tree("HiHi", "Type here");
        let placeholder_root = input_tree("", "Hi");

        let mut ui = UiRenderer::new();
        let layout = ui
            .compute_layout(&value_root, 400.0, 200.0)
            .expect("input layout");
        let rect = layout.rects[1];
        assert_eq!(rect.kind, ElementKind::TextInput { id: 5 });
        let render = |ui: &mut UiRenderer, root: &Element| {
            ui.render_to_image(
                root,
                400.0,
                200.0,
                &[],
                &renderer,
                gpu.device(),
                gpu.queue(),
            )
            .expect("text input render")
        };
        // Mean RGB brightness over the input rect (bg identical in
        // both renders; value glyphs are brighter *and* more
        // numerous than the placeholder's, so ordering is robust).
        let mean_brightness = |image: &RenderedImage| -> f64 {
            let x0 = rect.x.max(0.0) as u32;
            let y0 = rect.y.max(0.0) as u32;
            let x1 = (rect.x + rect.width).min(400.0) as u32;
            let y1 = (rect.y + rect.height).min(200.0) as u32;
            let mut sum: u64 = 0;
            let mut count: u64 = 0;
            for y in y0..y1 {
                for x in x0..x1 {
                    let pixel = image.pixel(x, y).expect("input pixel");
                    sum += u64::from(pixel[0]) + u64::from(pixel[1]) + u64::from(pixel[2]);
                    count += 1;
                }
            }
            #[allow(clippy::cast_precision_loss)]
            let mean = sum as f64 / count.max(1) as f64;
            mean
        };

        // Value render: non-clear pixels + brightness inside rect.
        let value_image = render(&mut ui, &value_root);
        let x0 = rect.x.max(0.0) as u32;
        let y0 = rect.y.max(0.0) as u32;
        let x1 = (rect.x + rect.width).min(400.0) as u32;
        let y1 = (rect.y + rect.height).min(200.0) as u32;
        let mut non_clear = 0_usize;
        for y in y0..y1 {
            for x in x0..x1 {
                if value_image.pixel(x, y).expect("input pixel") != clear {
                    non_clear += 1;
                }
            }
        }
        let value_brightness = mean_brightness(&value_image);
        eprintln!(
            "gpu text input value: non_clear_in_rect={non_clear} mean_brightness={value_brightness:.2} rect={rect:?}"
        );
        assert!(
            non_clear > 0,
            "value text input must draw pixels inside its rect, got 0"
        );

        // Placeholder-only render: present but dimmer.
        let placeholder_image = render(&mut ui, &placeholder_root);
        let placeholder_brightness = mean_brightness(&placeholder_image);
        eprintln!("gpu text input placeholder: mean_brightness={placeholder_brightness:.2}");
        assert!(
            placeholder_brightness < value_brightness,
            "placeholder render ({placeholder_brightness:.2}) must be dimmer than value render ({value_brightness:.2})"
        );

        // Focused: top outline edge near the accent color range
        // (same ranges as the button focus GPU test).
        ui.state.focused = Some(1);
        let focus_image = render(&mut ui, &value_root);
        let outline_x = (rect.x + rect.width - 5.0) as u32;
        let outline_y = (rect.y + 1.0) as u32;
        let outline = focus_image
            .pixel(outline_x, outline_y)
            .expect("focus outline pixel");
        eprintln!("text input focus outline at ({outline_x},{outline_y}): {outline:?}");
        assert!(
            (150..=190).contains(&i32::from(outline[0])),
            "focus outline red must be in sRGB range for linear 0.4, got {outline:?}"
        );
        assert!(
            (185..=220).contains(&i32::from(outline[1])),
            "focus outline green must be in sRGB range for linear 0.6, got {outline:?}"
        );
        assert!(
            outline[2] >= 240,
            "focus outline blue must be near 255 for linear 1.0, got {outline:?}"
        );
        assert_eq!(outline[3], 255);
    }
}
