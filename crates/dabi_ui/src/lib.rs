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
//! Virtualized lists (`Element::List`, slice 3): the element carries
//! only `id` / `item_height` / `item_count`; the scroll offset is
//! view state in [`UiState::list_scroll`] (see [`UiState::scroll_of`]).
//! [`visible_range`] computes the visible window purely in CPU, and
//! row text comes from a caller closure passed to
//! [`prepare_draws_with_lists`] / [`UiRenderer::prepare_draws_with_lists`]
//! (called only for visible rows, so shaping/atlas work is
//! O(visible rows)); the plain [`prepare_draws`] delegates with a
//! blank-row closure (backgrounds drawn, no glyphs). Wheel scrolling
//! is [`PointerEvent::Wheel`] through the tree-aware tier
//! ([`apply_pointer_to_tree`] / [`UiRenderer::handle_pointer`]) via
//! [`apply_wheel_scroll`]; there is no scrollbar widget and rows are
//! not focusable/clickable in v1 (documented limitations).
//! Themes (v1) cover colors only — see [`Theme`].
//! Localization primitives (string tables, fallback resolution,
//! interpolation, v1 plurals, direction helpers, and starter `en` /
//! `uz-Latn` vocabularies) live in [`i18n`]; editor label wiring and
//! runtime locale loading are still deferred, as are IME and
//! font/spacing theme axes.
//! Pointer buttons are left-button only in v1 (see [`PointerEvent`] /
//! [`UiKey`]); wheel events carry a caller-defined `delta_y` unit.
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

pub mod i18n;

pub use i18n::{
    LocaleId, PluralCategory, StringTable, TextDirection, Translator, direction_for_locale,
    interpolate, plural_category, starter_english, starter_uzbek_latin,
};

use std::collections::HashMap;

use cosmic_text::{Attrs, Buffer, CacheKey, FontSystem, Metrics, Shaping, SwashCache};
use dabi_math::{Mat4, Transform2, Vec2, Vec3, orthographic_rh};
use dabi_render::{RenderedImage, SpriteDraw, SpriteRenderer, SpriteTexture, sprite_mvp};
use taffy::prelude::{AvailableSpace, auto, length};

/// Font size (px) used to measure/draw `Button` labels in v1
/// (`Element::Button` carries no font size of its own).
pub const BUTTON_FONT_SIZE: f32 = 16.0;

/// Focus outline thickness in px, drawn *inside* the button rect
/// edges (after the background, before the label glyphs).
pub const BUTTON_FOCUS_OUTLINE_THICKNESS: f32 = 2.0;

/// Font size (px) used to measure/draw `TextInput` text in v1
/// (`Element::TextInput` carries no font size of its own; mirrors
/// [`BUTTON_FONT_SIZE`]).
pub const TEXT_INPUT_FONT_SIZE: f32 = 16.0;

/// Caret width in px for a focused `TextInput`. Caret height is
/// one line (`TEXT_INPUT_FONT_SIZE * 1.25`).
pub const TEXT_INPUT_CARET_WIDTH: f32 = 2.0;

/// Font size (px) used to draw `Element::List` row text in v1
/// (the variant carries no font size of its own).
pub const LIST_FONT_SIZE: f32 = 16.0;

/// Inset in px applied on all sides of a list row before its text
/// is shaped/drawn (row rect shrunk by this on every side).
pub const LIST_ROW_INSET: f32 = 4.0;

/// Rows scrolled per unit of wheel `delta_y` in
/// [`apply_wheel_scroll`]: the scroll delta applied is
/// `delta_y * item_height * LIST_WHEEL_ROWS_PER_DELTA`. The unit of
/// `delta_y` itself is caller-defined (documented v1 limitation:
/// winit/egui producers translate their native deltas).
pub const LIST_WHEEL_ROWS_PER_DELTA: f32 = 3.0;

/// Colors used by `dabi_ui` draw preparation (linear RGBA
/// sprite-tint space, as in [`UiDraw::SolidRect`] / glyph tints).
///
/// V1 scope (documented limitation): colors only — there are no
/// font, spacing, or sizing theme axes yet. [`Theme::default()`]
/// reproduces the exact pre-theme hardcoded palette: the button
/// hover/pressed colors are *derived* in `Default` from the base
/// button color by the old runtime factors (hover x1.3 clamped to
/// 1.0, pressed x0.7; alpha unchanged), computed with the same
/// `f32` multiplication the old draw-time code used, so default
/// rendering is pixel-identical to the const-based code. Custom
/// themes may set every field directly (no factor is applied at
/// draw time).
#[derive(Clone, Debug, PartialEq)]
pub struct Theme {
    /// Button background ([`UiDraw::SolidRect`] behind the label).
    pub button_bg: [f32; 4],
    /// Button background while hovered (not pressed).
    pub button_bg_hover: [f32; 4],
    /// Button background while pressed (wins over hover).
    pub button_bg_pressed: [f32; 4],
    /// Focus outline for focused buttons and text inputs.
    pub focus_outline: [f32; 4],
    /// Text-input background.
    pub text_input_bg: [f32; 4],
    /// Text-input value glyph color.
    pub text_input_text: [f32; 4],
    /// Text-input placeholder glyph color (empty value only).
    pub text_input_placeholder: [f32; 4],
    /// Focused text-input caret color.
    pub caret: [f32; 4],
    /// Background of even-indexed list rows.
    pub list_row_even: [f32; 4],
    /// Background of odd-indexed list rows.
    pub list_row_odd: [f32; 4],
    /// List row glyph color.
    pub list_row_text: [f32; 4],
    /// Button label glyph color.
    pub label_text: [f32; 4],
}

impl Default for Theme {
    fn default() -> Self {
        // Pre-theme derivation (see struct docs): hover = base x
        // 1.3 clamped per RGB channel, pressed = base x 0.7, alpha
        // unchanged — the arithmetic the old constants-based code
        // ran at draw time, now precomputed once.
        fn scaled(base: [f32; 4], factor: f32) -> [f32; 4] {
            [
                (base[0] * factor).clamp(0.0, 1.0),
                (base[1] * factor).clamp(0.0, 1.0),
                (base[2] * factor).clamp(0.0, 1.0),
                base[3],
            ]
        }
        let button_bg = [0.25, 0.25, 0.30, 1.0];
        Self {
            button_bg_hover: scaled(button_bg, 1.3),
            button_bg_pressed: scaled(button_bg, 0.7),
            button_bg,
            focus_outline: [0.4, 0.6, 1.0, 1.0],
            text_input_bg: [0.15, 0.15, 0.18, 1.0],
            text_input_text: [0.9, 0.9, 0.9, 1.0],
            text_input_placeholder: [0.5, 0.5, 0.55, 1.0],
            caret: [0.9, 0.9, 0.9, 1.0],
            list_row_even: [0.16, 0.16, 0.19, 1.0],
            list_row_odd: [0.13, 0.13, 0.16, 1.0],
            list_row_text: [0.9, 0.9, 0.9, 1.0],
            label_text: [1.0, 1.0, 1.0, 1.0],
        }
    }
}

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
    /// `Element::List`, carrying the list's opaque `id` so wheel
    /// handling / scroll-state lookup can resolve it from a
    /// [`ComputedLayout`] alone. Item geometry lives on the element
    /// (the tree-aware wheel tier reads it there).
    List {
        /// Opaque caller id of the list element.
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
        /// The literal string (resolve through [`i18n::Translator`] before
        /// passing it here).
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
    /// A button: a solid background ([`Theme::button_bg`], hover /
    /// press shaded per [`UiState`]) with its label drawn in
    /// [`Theme::label_text`] white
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
    /// ([`Theme::text_input_bg`], plus the [`Theme::focus_outline`]
    /// outline while focused) with its `value` glyphs drawn in
    /// [`Theme::text_input_text`] at [`TEXT_INPUT_FONT_SIZE`] — or,
    /// while `value` is empty, its `placeholder` in
    /// [`Theme::text_input_placeholder`]. A focused input draws a
    /// caret ([`Theme::caret`]) at the cursor (see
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
    /// A virtualized list: `item_count` uniform-height rows, of
    /// which only the visible window (see [`visible_range`]) is
    /// drawn. The element carries geometry only — the scroll offset
    /// is view state in [`UiState::list_scroll`] keyed by `id`, so
    /// rebuilding the tree does not reset scroll, and several lists
    /// scroll independently. Row *content* is not stored here: the
    /// caller supplies it per visible row through the closure of
    /// [`prepare_draws_with_lists`] (called only for visible rows).
    ///
    /// Layout (v1, documented): height is `style.height` when set,
    /// otherwise the full content height `item_count * item_height`
    /// (the parent clips nothing in v1, so an auto-height list is
    /// exactly as tall as its content and typically shows every
    /// row — virtualization wins when `style.height` bounds the
    /// viewport); width is `style.width` when set, otherwise the
    /// available width offered by the parent.
    ///
    /// Rows are not focusable and emit no click/selection events in
    /// v1, and there is no scrollbar widget (scroll via
    /// [`PointerEvent::Wheel`] / [`UiState::set_scroll`] /
    /// [`apply_wheel_scroll`]).
    List {
        /// Layout style of this list (its rect is the viewport).
        style: LayoutStyle,
        /// Opaque caller id keying [`UiState::list_scroll`] and the
        /// row-text closure.
        id: u32,
        /// Uniform row height in px. Must be finite and >= 0
        /// (0 yields an empty visible window; see
        /// [`visible_range`]).
        item_height: f32,
        /// Total number of rows (the closure is *not* called for
        /// rows outside the visible window).
        item_count: usize,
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
            | Self::TextInput { style, .. }
            | Self::List { style, .. } => style,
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
            Self::List { id, .. } => ElementKind::List { id: *id },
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

    /// The `List` id of this rect, or `None` for non-list rects.
    #[must_use]
    pub fn list_id(&self) -> Option<u32> {
        match self.kind {
            ElementKind::List { id } => Some(id),
            _ => None,
        }
    }

    /// Whether this rect takes keyboard focus (`Button` and
    /// `TextInput` kinds; Tab order is pre-order among these.
    /// Lists are intentionally not focusable in v1: rows have no
    /// selection/keyboard model yet).
    #[must_use]
    pub fn is_focusable(&self) -> bool {
        matches!(
            self.kind,
            ElementKind::Button { .. } | ElementKind::TextInput { .. }
        )
    }
}

/// A pointer event in UI pixels (root-relative, Y down). Buttons
/// are left-button only in v1 (documented limitation): there is no
/// button/chord field, and right/middle presses are not modelled.
/// Wheel events ([`PointerEvent::Wheel`]) exist for list scrolling;
/// their `delta_y` unit is caller-defined (the winit/egui producers
/// that will feed this API translate their native deltas).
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
    /// Mouse wheel at `(x, y)`. Over a [`ElementKind::List`] rect
    /// the tree-aware tier ([`apply_pointer_to_tree`] /
    /// [`UiRenderer::handle_pointer`]) scrolls that list by
    /// `delta_y * item_height *` [`LIST_WHEEL_ROWS_PER_DELTA`]
    /// (see [`apply_wheel_scroll`]); the tree-less
    /// [`UiState::handle_pointer`] only updates `hovered` (it has
    /// no element geometry to scale/clamp with). Positive
    /// `delta_y` scrolls *down* (the offset increases) in this
    /// crate's convention — producers whose native sign is
    /// up-positive must invert. The unit of `delta_y` is
    /// caller-defined in v1 (documented): a producer may send
    /// lines/notches or pixels, and the scale above applies either
    /// way, so the caller owns the feel.
    Wheel {
        /// Absolute X in UI pixels.
        x: f32,
        /// Absolute Y in UI pixels.
        y: f32,
        /// Wheel delta in caller-defined units (see variant docs).
        delta_y: f32,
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
    /// Scroll offset (px, >= 0) per `Element::List` id — the view
    /// state the element itself deliberately does not carry (the
    /// tree is data; scrolling is interaction state, like
    /// `hovered`/`focused`). Missing ids read as 0 via
    /// [`scroll_of`](Self::scroll_of); write through
    /// [`set_scroll`](Self::set_scroll) (clamps >= 0, non-finite
    /// becomes 0) or [`apply_wheel_scroll`]. This map is *not*
    /// clamped to the maximum scroll (that needs the viewport,
    /// which this state does not know) — [`visible_range`] clamps
    /// at use.
    pub list_scroll: HashMap<u32, f32>,
}

/// The visible window of a virtualized list, computed purely by
/// [`visible_range`]: which row indices intersect the viewport and
/// where the first of them sits relative to the viewport top.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisibleRange {
    /// First visible row index (inclusive).
    pub first: usize,
    /// One past the last visible row index (exclusive):
    /// visible rows are `first..last_exclusive`.
    pub last_exclusive: usize,
    /// Y of the first visible row's top edge relative to the
    /// viewport (list rect) top, in px: `first * item_height -
    /// clamped_scroll`. Always `<= 0` (0 when the scroll lands
    /// exactly on a row boundary, negative when the first row is
    /// partially scrolled off the top). Row `i`'s viewport-relative
    /// top is `offset_y + (i - first) * item_height`.
    pub offset_y: f32,
}

/// Clamps a raw scroll offset into `[0, max(0, total - viewport)]`,
/// where `total = item_count * item_height`. A non-finite scroll
/// reads as 0. Callers must have validated `item_height > 0`
/// (finite) and `viewport_height > 0` (finite).
#[allow(clippy::cast_precision_loss)]
fn clamp_list_scroll(
    scroll_offset: f32,
    item_height: f32,
    item_count: usize,
    viewport_height: f32,
) -> f32 {
    let total = item_count as f32 * item_height;
    let max_scroll = (total - viewport_height).max(0.0);
    let raw = if scroll_offset.is_finite() {
        scroll_offset
    } else {
        0.0
    };
    raw.clamp(0.0, max_scroll)
}

/// Computes the visible row window of a virtualized list.
///
/// The scroll offset is clamped inside this function to
/// `[0, max(0, total - viewport)]` (`total = item_count *
/// item_height`): scrolling past the end shows the last full
/// viewport instead of blank space, and when the content fits the
/// viewport the offset is forced to 0.
///
/// Degenerate inputs yield the empty range
/// `first == last_exclusive == 0`, `offset_y == 0` (documented):
/// `item_height <= 0` or non-finite, `item_count == 0`, or
/// `viewport_height <= 0` or non-finite. A non-finite
/// `scroll_offset` reads as 0.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
#[must_use]
pub fn visible_range(
    item_height: f32,
    item_count: usize,
    scroll_offset: f32,
    viewport_height: f32,
) -> VisibleRange {
    if !item_height.is_finite()
        || item_height <= 0.0
        || item_count == 0
        || !viewport_height.is_finite()
        || viewport_height <= 0.0
    {
        return VisibleRange {
            first: 0,
            last_exclusive: 0,
            offset_y: 0.0,
        };
    }
    let clamped = clamp_list_scroll(scroll_offset, item_height, item_count, viewport_height);
    let first = ((clamped / item_height).floor() as usize).min(item_count - 1);
    let last_exclusive =
        (((clamped + viewport_height) / item_height).ceil() as usize).clamp(first, item_count);
    #[allow(clippy::cast_precision_loss)]
    let offset_y = first as f32 * item_height - clamped;
    VisibleRange {
        first,
        last_exclusive,
        offset_y,
    }
}

/// Applies a wheel delta to list `id`'s scroll offset in `state`
/// and returns the new (clamped) offset.
///
/// Pure with respect to geometry — everything needed is passed in
/// (the element's `item_height`/`item_count` and the viewport
/// height, typically the list rect's height from the layout):
/// `next = clamp(current + delta_y * item_height *
/// `[`LIST_WHEEL_ROWS_PER_DELTA`]`, 0, max(0, total - viewport))`
/// with `total = item_count * item_height`. Positive `delta_y`
/// scrolls down (see [`PointerEvent::Wheel`]). The tree-aware
/// pointer tier calls this for wheel events over a list rect;
/// applications may also call it directly (e.g. keyboard
/// scrolling, where `delta_y` is in rows).
///
/// Degenerate geometry (`item_height <= 0`/non-finite,
/// `item_count == 0`, `viewport_height <= 0`/non-finite) or a
/// non-finite `delta_y` leaves the offset unchanged and returns
/// the current [`UiState::scroll_of`] value.
pub fn apply_wheel_scroll(
    state: &mut UiState,
    id: u32,
    delta_y: f32,
    item_height: f32,
    item_count: usize,
    viewport_height: f32,
) -> f32 {
    if !delta_y.is_finite()
        || !item_height.is_finite()
        || item_height <= 0.0
        || item_count == 0
        || !viewport_height.is_finite()
        || viewport_height <= 0.0
    {
        return state.scroll_of(id);
    }
    let current = state.scroll_of(id);
    let next = current + delta_y * item_height * LIST_WHEEL_ROWS_PER_DELTA;
    let clamped = clamp_list_scroll(next, item_height, item_count, viewport_height);
    state.set_scroll(id, clamped);
    clamped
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
    /// Scroll offset (px) of list `id`: the stored
    /// [`list_scroll`](Self::list_scroll) value, or 0 when absent.
    /// The result is sanitized to `>= 0` (a negative or non-finite
    /// value inserted directly into the pub map reads as 0), but
    /// is *not* clamped to the maximum scroll — that needs the
    /// viewport; [`visible_range`] clamps at use.
    #[must_use]
    pub fn scroll_of(&self, id: u32) -> f32 {
        match self.list_scroll.get(&id) {
            Some(&value) if value.is_finite() && value > 0.0 => value,
            _ => 0.0,
        }
    }

    /// Sets list `id`'s scroll offset, clamping to `>= 0` (a
    /// non-finite `value` stores 0). No maximum clamp here — see
    /// [`scroll_of`](Self::scroll_of).
    pub fn set_scroll(&mut self, id: u32, value: f32) {
        let clamped = if value.is_finite() && value > 0.0 {
            value
        } else {
            0.0
        };
        self.list_scroll.insert(id, clamped);
    }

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
    /// - `Wheel`: `hovered = hit_test(..)` only. This tree-less
    ///   tier has no element geometry (item height/count) to scale
    ///   or clamp a scroll delta, so the offset is left unchanged;
    ///   the tree-aware tier ([`apply_pointer_to_tree`] /
    ///   [`UiRenderer::handle_pointer`]) applies wheel scrolling
    ///   via [`apply_wheel_scroll`] before delegating here.
    pub fn handle_pointer(&mut self, layout: &ComputedLayout, ev: PointerEvent) -> Option<UiEvent> {
        match ev {
            PointerEvent::Moved { x, y } | PointerEvent::Wheel { x, y, .. } => {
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

/// `(item_height, item_count)` of the first `Element::List` with
/// `id` in pre-order, if any (duplicate ids resolve to the first,
/// like the text-input finders).
fn find_list(element: &Element, id: u32) -> Option<(f32, usize)> {
    match element {
        Element::List {
            id: element_id,
            item_height,
            item_count,
            ..
        } if *element_id == id => Some((*item_height, *item_count)),
        Element::Container { children, .. } => {
            children.iter().find_map(|child| find_list(child, id))
        }
        _ => None,
    }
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
        PointerEvent::Moved { .. } | PointerEvent::Released { .. } | PointerEvent::Wheel { .. } => {
            None
        }
    };
    // Wheel over a list rect: apply the scroll here (this tier
    // owns the tree, hence the item geometry and the clamp), then
    // delegate so `hovered` updates as usual. A wheel over any
    // other rect (or a list id missing from the tree) scrolls
    // nothing.
    if let PointerEvent::Wheel { x, y, delta_y } = ev {
        let hit = hit_test(layout, x, y)
            .and_then(|index| layout.rects.get(index))
            .and_then(|rect| rect.list_id().map(|id| (id, *rect)));
        if let Some((id, rect)) = hit
            && let Some((item_height, item_count)) = find_list(root, id)
        {
            apply_wheel_scroll(state, id, delta_y, item_height, item_count, rect.height);
        }
    }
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
        Element::List { item_height, .. } => {
            // Zero is allowed (empty visible window — see
            // `visible_range`); negative/non-finite is a layout
            // error like other style numbers.
            if !item_height.is_finite() || *item_height < 0.0 {
                return Err(UiError::Layout(format!(
                    "list item_height must be finite and >= 0, got {item_height}"
                )));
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
    List { item_height: f32, item_count: usize },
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
        Element::List {
            style,
            item_height,
            item_count,
            ..
        } => tree
            .new_leaf_with_context(
                to_taffy_style(style, is_root),
                LeafMeasure::List {
                    item_height: *item_height,
                    item_count: *item_count,
                },
            )
            .map_err(|e| UiError::Layout(format!("taffy list leaf creation failed: {e}"))),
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
                    // Lists measure as their full content: height
                    // `item_count * item_height` (a set
                    // `style.height` overrides this in taffy via
                    // the known dimension, bounding the viewport),
                    // width = the available width taffy offers
                    // (a set `style.width` likewise overrides).
                    // For min/max-content requests the known width
                    // (or the root available width) stands in for
                    // "available", mirroring the text wrap below.
                    if let LeafMeasure::List {
                        item_height,
                        item_count,
                    } = measure
                    {
                        let width = match available.width {
                            AvailableSpace::Definite(w) => w,
                            AvailableSpace::MinContent | AvailableSpace::MaxContent => {
                                known.width.unwrap_or(fallback_width).max(0.0)
                            }
                        };
                        return taffy::Size {
                            width,
                            height: usize_px(*item_count) * *item_height,
                        };
                    }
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
                        // TextInput/List returned above; kept for exhaustiveness.
                        LeafMeasure::Empty
                        | LeafMeasure::TextInput { .. }
                        | LeafMeasure::List { .. } => {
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
/// `List` leaves measure as full content (height
/// `item_count * item_height`, width = available width); a set
/// `style.width`/`style.height` overrides either dimension in
/// taffy as usual (see `Element::List`).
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
        | Element::TextInput { .. }
        | Element::List { .. } => 1,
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

/// Background color for one button, selected directly from the
/// theme (no factor applied at draw time): pressed takes
/// precedence over hovered.
fn button_bg_color(state: &UiState, rect_index: usize, id: u32, theme: &Theme) -> [f32; 4] {
    if state.pressed_button == Some(id) {
        theme.button_bg_pressed
    } else if state.hovered == Some(rect_index) {
        theme.button_bg_hover
    } else {
        theme.button_bg
    }
}

/// Emits the four inside-edge focus outline rects for `rect`
/// (shared by buttons and text inputs; corners overlap
/// intentionally — they are the same opaque color).
fn emit_focus_outline(draws: &mut Vec<UiDraw>, rect: &ComputedRect, theme: &Theme) {
    let t = BUTTON_FOCUS_OUTLINE_THICKNESS;
    let edge = |dst: [f32; 4]| UiDraw::SolidRect {
        dst,
        color: theme.focus_outline,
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
    theme: &Theme,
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
            color: theme.text_input_bg,
        });
        if state.focused == Some(rect_index) {
            emit_focus_outline(draws, rect, theme);
        }
    }
    let (displayed, color) = if value.is_empty() {
        (placeholder, theme.text_input_placeholder)
    } else {
        (value, theme.text_input_text)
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
            color: theme.caret,
        });
    }
    Ok(())
}

/// Emits one list's draws: for each row in the visible window
/// ([`visible_range`] against the rect height and the scroll in
/// `state`), an alternating background [`UiDraw::SolidRect`]
/// clipped to the list rect, then the row's text glyphs shaped
/// through the shared [`emit_text_draws`] path (font
/// [`LIST_FONT_SIZE`], color [`Theme::list_row_text`], row rect
/// inset by [`LIST_ROW_INSET`] on all sides).
///
/// `row_text(id, index)` supplies the label and is called **only
/// for visible rows** — that is the virtualization contract:
/// shaping/atlas work is O(visible rows), never `O(item_count)`.
/// Glyph quads that are not fully inside the list rect are
/// dropped (v1 has no partial-quad clipping; edge rows therefore
/// lose the glyphs that cross the viewport boundary, while their
/// backgrounds are clipped exactly). An empty label draws the
/// background only.
#[allow(clippy::too_many_arguments)]
fn emit_list_draws(
    id: u32,
    item_height: f32,
    item_count: usize,
    state: &UiState,
    theme: &Theme,
    rect: &ComputedRect,
    fonts: &mut FontSystem,
    swash: &mut SwashCache,
    atlas: &mut GlyphAtlas,
    draws: &mut Vec<UiDraw>,
    row_text: &dyn Fn(u32, usize) -> String,
) -> Result<(), UiError> {
    if rect.width <= 0.0 || rect.height <= 0.0 {
        return Ok(());
    }
    let range = visible_range(item_height, item_count, state.scroll_of(id), rect.height);
    for index in range.first..range.last_exclusive {
        let row_top = rect.y + range.offset_y + usize_px(index - range.first) * item_height;
        // Background clipped to the viewport (list) rect: the
        // first/last visible rows are partially scrolled.
        let clipped_top = row_top.max(rect.y);
        let clipped_bottom = (row_top + item_height).min(rect.y + rect.height);
        if clipped_bottom <= clipped_top {
            continue;
        }
        let color = if index % 2 == 0 {
            theme.list_row_even
        } else {
            theme.list_row_odd
        };
        draws.push(UiDraw::SolidRect {
            dst: [
                rect.x,
                clipped_top,
                rect.width,
                clipped_bottom - clipped_top,
            ],
            color,
        });
        let text = row_text(id, index);
        if text.is_empty() {
            continue;
        }
        let text_rect = ComputedRect {
            x: rect.x + LIST_ROW_INSET,
            y: row_top + LIST_ROW_INSET,
            width: (rect.width - 2.0 * LIST_ROW_INSET).max(0.0),
            height: (item_height - 2.0 * LIST_ROW_INSET).max(0.0),
            kind: ElementKind::List { id },
        };
        let mut row_draws = Vec::new();
        emit_text_draws(
            fonts,
            swash,
            atlas,
            &text,
            LIST_FONT_SIZE,
            theme.list_row_text,
            &text_rect,
            &mut row_draws,
        )?;
        // Drop glyph quads not fully inside the list rect (see
        // fn docs: no partial-quad clipping in v1).
        for draw in row_draws {
            let inside = match draw {
                UiDraw::TextGlyph { dst, .. } => {
                    dst[0] >= rect.x
                        && dst[1] >= rect.y
                        && dst[0] + dst[2] <= rect.x + rect.width
                        && dst[1] + dst[3] <= rect.y + rect.height
                }
                UiDraw::Image { .. } | UiDraw::SolidRect { .. } => false,
            };
            if inside {
                draws.push(draw);
            }
        }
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
    theme: &Theme,
    index: &mut usize,
    fonts: &mut FontSystem,
    swash: &mut SwashCache,
    atlas: &mut GlyphAtlas,
    draws: &mut Vec<UiDraw>,
    row_text: &dyn Fn(u32, usize) -> String,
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
                walk_for_draws(
                    child, layout, state, theme, index, fonts, swash, atlas, draws, row_text,
                )?;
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
                    color: button_bg_color(state, rect_index, *id, theme),
                });
                if state.focused == Some(rect_index) {
                    emit_focus_outline(draws, &rect, theme);
                }
            }
            emit_text_draws(
                fonts,
                swash,
                atlas,
                label,
                BUTTON_FONT_SIZE,
                theme.label_text,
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
            theme,
            rect_index,
            &rect,
            fonts,
            swash,
            atlas,
            draws,
        )?,
        Element::List {
            id,
            item_height,
            item_count,
            ..
        } => emit_list_draws(
            *id,
            *item_height,
            *item_count,
            state,
            theme,
            &rect,
            fonts,
            swash,
            atlas,
            draws,
            row_text,
        )?,
    }
    Ok(())
}

/// Prepares draws using existing font/swash state (the
/// [`UiRenderer`] path).
#[allow(clippy::too_many_arguments)]
fn prepare_draws_with_fonts(
    root: &Element,
    layout: &ComputedLayout,
    state: &UiState,
    theme: &Theme,
    atlas: &mut GlyphAtlas,
    fonts: &mut FontSystem,
    swash: &mut SwashCache,
    row_text: &dyn Fn(u32, usize) -> String,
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
        root, layout, state, theme, &mut index, fonts, swash, atlas, &mut draws, row_text,
    )?;
    Ok(draws)
}

/// Row-text closure that yields no text: list rows draw their
/// backgrounds only. Used by the plain (closure-less) entry points.
fn blank_row_text(_id: u32, _index: usize) -> String {
    String::new()
}

/// Prepares draw commands for `root` under `layout`, packing glyph
/// rasters into `atlas` as needed (entries persist in the atlas
/// across calls). Creates a fresh `FontSystem`/`SwashCache` per
/// call (v1 cost — prefer [`UiRenderer::prepare_draws`]).
///
/// Lists under this entry point get a blank row-text closure:
/// their visible row backgrounds are drawn but no glyphs (there is
/// no caller data to shape). Use [`prepare_draws_with_lists`] to
/// supply row labels.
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
    theme: &Theme,
    atlas: &mut GlyphAtlas,
) -> Result<Vec<UiDraw>, UiError> {
    prepare_draws_with_lists(root, layout, state, theme, atlas, &blank_row_text)
}

/// Like [`prepare_draws`], but `row_text(id, index)` supplies the
/// label of list row `index` of the list with opaque `id`.
/// The closure is called **only for visible rows** (see
/// [`visible_range`] against each list rect and the scroll in
/// `state`): glyph shaping and atlas growth are therefore
/// O(visible rows), which is the virtualization contract — a
/// 100k-row list shapes only the handful of rows on screen per
/// frame. Returning an empty string draws that row's background
/// only.
pub fn prepare_draws_with_lists(
    root: &Element,
    layout: &ComputedLayout,
    state: &UiState,
    theme: &Theme,
    atlas: &mut GlyphAtlas,
    row_text: &dyn Fn(u32, usize) -> String,
) -> Result<Vec<UiDraw>, UiError> {
    let mut fonts = FontSystem::new();
    let mut swash = SwashCache::new();
    prepare_draws_with_fonts(
        root, layout, state, theme, atlas, &mut fonts, &mut swash, row_text,
    )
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
    theme: &Theme,
    textures: &[SpriteTexture],
    renderer: &SpriteRenderer,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    white_texture: &mut Option<SpriteTexture>,
    fonts: &mut FontSystem,
    swash: &mut SwashCache,
    atlas: &mut GlyphAtlas,
    row_text: &dyn Fn(u32, usize) -> String,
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
    let draws =
        prepare_draws_with_fonts(root, &layout, state, theme, atlas, fonts, swash, row_text)?;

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
/// Lists under this entry point get blank row text (backgrounds
/// only); use [`render_to_image_with_lists`] for row labels.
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
    theme: &Theme,
    textures: &[SpriteTexture],
    renderer: &SpriteRenderer,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> Result<RenderedImage, UiError> {
    render_to_image_with_lists(
        root,
        available_width,
        available_height,
        state,
        theme,
        textures,
        renderer,
        device,
        queue,
        &blank_row_text,
    )
}

/// Like [`render_to_image`], but `row_text(id, index)` supplies
/// list row labels, called only for visible rows (see
/// [`prepare_draws_with_lists`]).
#[allow(clippy::too_many_arguments)]
pub fn render_to_image_with_lists(
    root: &Element,
    available_width: f32,
    available_height: f32,
    state: &UiState,
    theme: &Theme,
    textures: &[SpriteTexture],
    renderer: &SpriteRenderer,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    row_text: &dyn Fn(u32, usize) -> String,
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
        theme,
        textures,
        renderer,
        device,
        queue,
        &mut white_texture,
        &mut fonts,
        &mut swash,
        &mut atlas,
        row_text,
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
    /// Colors for draw preparation (v1 theme axes: colors only —
    /// see [`Theme`]). Mutate it directly (e.g.
    /// `ui.theme.button_bg_hover = ..`); `prepare_draws` /
    /// `render_to_image` read it on every call.
    pub theme: Theme,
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
            theme: Theme::default(),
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
        self.prepare_draws_with_lists(root, layout, &blank_row_text)
    }

    /// Like [`prepare_draws`](Self::prepare_draws), but
    /// `row_text(id, index)` supplies list row labels, called only
    /// for visible rows (see [`prepare_draws_with_lists`]).
    ///
    /// # Errors
    ///
    /// As [`prepare_draws`](Self::prepare_draws).
    pub fn prepare_draws_with_lists(
        &mut self,
        root: &Element,
        layout: &ComputedLayout,
        row_text: &dyn Fn(u32, usize) -> String,
    ) -> Result<Vec<UiDraw>, UiError> {
        let draws = prepare_draws_with_fonts(
            root,
            layout,
            &self.state,
            &self.theme,
            &mut self.atlas,
            &mut self.fonts,
            &mut self.swash,
            row_text,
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
        self.render_to_image_with_lists(
            root,
            available_width,
            available_height,
            textures,
            renderer,
            device,
            queue,
            &blank_row_text,
        )
    }

    /// Like [`render_to_image`](Self::render_to_image), but
    /// `row_text(id, index)` supplies list row labels, called only
    /// for visible rows (see [`prepare_draws_with_lists`]).
    ///
    /// # Errors
    ///
    /// As [`render_to_image`](Self::render_to_image).
    #[allow(clippy::too_many_arguments)]
    pub fn render_to_image_with_lists(
        &mut self,
        root: &Element,
        available_width: f32,
        available_height: f32,
        textures: &[SpriteTexture],
        renderer: &SpriteRenderer,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        row_text: &dyn Fn(u32, usize) -> String,
    ) -> Result<RenderedImage, UiError> {
        let (image, layout) = render_to_image_with_fonts(
            root,
            available_width,
            available_height,
            &self.state,
            &self.theme,
            textures,
            renderer,
            device,
            queue,
            &mut self.white_texture,
            &mut self.fonts,
            &mut self.swash,
            &mut self.atlas,
            row_text,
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
        let draws = prepare_draws(
            &root,
            &layout,
            &UiState::default(),
            &Theme::default(),
            &mut atlas,
        )
        .expect("rtl draws");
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
        let result = prepare_draws(
            &root,
            &layout,
            &UiState::default(),
            &Theme::default(),
            &mut tiny,
        );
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

    /// Exact color equality for colors copied verbatim from a
    /// [`Theme`] into draws (no arithmetic is applied to them at
    /// draw time, so bit-exact comparison is the intent here).
    #[allow(clippy::float_cmp)]
    fn color_eq(actual: [f32; 4], expected: [f32; 4]) -> bool {
        actual == expected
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
        assert_color_near(solids[0].2, Theme::default().button_bg, "default bg color");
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
            assert_color_near(
                solid.2,
                Theme::default().focus_outline,
                "focus outline color",
            );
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
        let free_draws = prepare_draws(&root, &layout, &ui.state, &Theme::default(), &mut atlas)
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
            let draws = prepare_draws(&root, &layout, &state, &Theme::default(), &mut atlas)
                .expect("input draws");
            let caret = solid_rects(&draws)
                .into_iter()
                .find(|(_, _, color)| color_eq(*color, Theme::default().caret))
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
        let draws = prepare_draws(
            &root,
            &layout,
            &UiState::default(),
            &Theme::default(),
            &mut atlas,
        )
        .expect("unfocused draws");
        let solids = solid_rects(&draws);
        assert_eq!(solids.len(), 1, "unfocused input emits only its bg");
        assert_dst_near(
            solids[0].1,
            [rect.x, rect.y, rect.width, rect.height],
            "input bg dst",
        );
        assert_color_near(
            solids[0].2,
            Theme::default().text_input_bg,
            "input bg color",
        );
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
                .all(|color| color_eq(*color, Theme::default().text_input_placeholder)),
            "empty value glyphs must use the placeholder color, got {glyph_colors:?}"
        );

        // Focused + empty: bg + 4 outline edges + caret at text start.
        let focused_state = UiState {
            focused: Some(0),
            ..UiState::default()
        };
        let draws = prepare_draws(
            &root,
            &layout,
            &focused_state,
            &Theme::default(),
            &mut atlas,
        )
        .expect("focused draws");
        let solids = solid_rects(&draws);
        assert_eq!(
            solids.len(),
            6,
            "focused empty input emits bg + 4 outline + caret"
        );
        assert_color_near(
            solids[0].2,
            Theme::default().text_input_bg,
            "focused bg color",
        );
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
                Theme::default().focus_outline,
                "input focus outline color",
            );
        }
        let caret = solids
            .iter()
            .find(|(_, _, color)| color_eq(*color, Theme::default().caret))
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
        let draws = prepare_draws(
            &root,
            &layout,
            &focused_state,
            &Theme::default(),
            &mut atlas,
        )
        .expect("value draws");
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
                    .all(|color| color_eq(*color, Theme::default().text_input_text)),
            "value glyphs must use the text color, got {glyph_colors:?}"
        );
        let solids = solid_rects(&draws);
        let caret = solids
            .iter()
            .find(|(_, _, color)| color_eq(*color, Theme::default().caret))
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

    fn list_root(style: LayoutStyle, id: u32, item_height: f32, item_count: usize) -> Element {
        Element::List {
            style,
            id,
            item_height,
            item_count,
        }
    }

    #[test]
    fn visible_range_table_and_clamps() {
        // h=20, count=100 (total 2000), viewport 100.
        assert_eq!(
            visible_range(20.0, 100, 0.0, 100.0),
            VisibleRange {
                first: 0,
                last_exclusive: 5,
                offset_y: 0.0
            },
            "scroll 0 shows rows 0..5"
        );
        // scroll 55: row 2 (40..60) is partially visible at top;
        // last = ceil((55+100)/20) = ceil(7.75) = 8.
        assert_eq!(
            visible_range(20.0, 100, 55.0, 100.0),
            VisibleRange {
                first: 2,
                last_exclusive: 8,
                offset_y: -15.0
            },
            "scroll 55 shows rows 2..8, first row 15px above viewport"
        );
        // Scroll exactly on a boundary.
        assert_eq!(
            visible_range(20.0, 100, 60.0, 100.0),
            VisibleRange {
                first: 3,
                last_exclusive: 8,
                offset_y: 0.0
            },
            "scroll 60 shows rows 3..8"
        );
        // Scroll beyond the end clamps to total-viewport = 1900:
        // last full viewport 95..100.
        assert_eq!(
            visible_range(20.0, 100, 10_000.0, 100.0),
            VisibleRange {
                first: 95,
                last_exclusive: 100,
                offset_y: 0.0
            },
            "scroll past end clamps to the final viewport"
        );
        // Partial row at the very end.
        assert_eq!(
            visible_range(20.0, 100, 1895.0, 100.0),
            VisibleRange {
                first: 94,
                last_exclusive: 100,
                offset_y: -15.0
            },
            "scroll 1895 shows rows 94..100"
        );
        // Negative and non-finite scrolls read as 0.
        let top = VisibleRange {
            first: 0,
            last_exclusive: 5,
            offset_y: 0.0,
        };
        assert_eq!(visible_range(20.0, 100, -50.0, 100.0), top);
        assert_eq!(visible_range(20.0, 100, f32::NAN, 100.0), top);
        // Content shorter than the viewport: offset forced to 0,
        // every row visible.
        assert_eq!(
            visible_range(20.0, 3, 500.0, 100.0),
            VisibleRange {
                first: 0,
                last_exclusive: 3,
                offset_y: 0.0
            },
            "short content shows all rows from the top"
        );
        // Degenerate inputs: the documented empty range.
        let empty = VisibleRange {
            first: 0,
            last_exclusive: 0,
            offset_y: 0.0,
        };
        assert_eq!(visible_range(20.0, 0, 0.0, 100.0), empty, "count 0");
        assert_eq!(visible_range(0.0, 100, 0.0, 100.0), empty, "item_h 0");
        assert_eq!(visible_range(-20.0, 100, 0.0, 100.0), empty, "item_h < 0");
        assert_eq!(visible_range(20.0, 100, 0.0, 0.0), empty, "viewport 0");
        eprintln!(
            "visible_range(20,100,55,100) = {:?}",
            visible_range(20.0, 100, 55.0, 100.0)
        );
    }

    #[test]
    fn list_scroll_state_and_wheel_clamp() {
        let mut state = UiState::default();
        assert_eq!(state.scroll_of(9), 0.0, "absent list reads 0");
        state.set_scroll(9, -5.0);
        assert_eq!(state.scroll_of(9), 0.0, "set_scroll clamps >= 0");
        state.set_scroll(9, f32::NAN);
        assert_eq!(state.scroll_of(9), 0.0, "non-finite stores 0");
        state.set_scroll(9, 42.5);
        assert_eq!(state.scroll_of(9), 42.5);
        // A value poked straight into the pub map is sanitized on
        // read (negative -> 0); no max clamp at this tier.
        state.list_scroll.insert(9, -1.0);
        assert_eq!(state.scroll_of(9), 0.0);

        // Wheel: delta 1 = 3 rows = 60px at item_h 20.
        state.set_scroll(9, 0.0);
        assert_eq!(
            apply_wheel_scroll(&mut state, 9, 1.0, 20.0, 100, 100.0),
            60.0,
            "one wheel delta scrolls 3 rows"
        );
        assert_eq!(state.scroll_of(9), 60.0);
        // Beyond the max (total 2000 - viewport 100 = 1900) clamps.
        assert_eq!(
            apply_wheel_scroll(&mut state, 9, 1000.0, 20.0, 100, 100.0),
            1900.0,
            "huge delta clamps to total-viewport"
        );
        // Back above the top clamps to 0.
        assert_eq!(
            apply_wheel_scroll(&mut state, 9, -1000.0, 20.0, 100, 100.0),
            0.0,
            "huge negative delta clamps to 0"
        );
        // Degenerate geometry / delta leave the offset unchanged.
        state.set_scroll(9, 30.0);
        assert_eq!(
            apply_wheel_scroll(&mut state, 9, 1.0, 0.0, 100, 100.0),
            30.0
        );
        assert_eq!(
            apply_wheel_scroll(&mut state, 9, f32::NAN, 20.0, 100, 100.0),
            30.0
        );
        assert_eq!(apply_wheel_scroll(&mut state, 9, 1.0, 20.0, 0, 100.0), 30.0);
        assert_eq!(state.scroll_of(9), 30.0, "degenerate wheels must not move");
        // Ids are independent.
        assert_eq!(
            apply_wheel_scroll(&mut state, 10, 1.0, 20.0, 100, 100.0),
            60.0
        );
        assert_eq!(state.scroll_of(9), 30.0, "other list untouched");
        eprintln!("wheel: +1 -> 60, clamp max 1900, ids independent");
    }

    #[test]
    fn list_layout_measures_content_and_style_viewport() {
        // Bounded viewport: style size wins over content size.
        let root = list_root(styled(Some(200.0), Some(100.0)), 7, 20.0, 1000);
        let layout = compute_layout(&root, 400.0, 300.0).expect("list layout");
        let rect = layout.rects[0];
        eprintln!("bounded list rect: {rect:?}");
        assert_eq!(rect.kind, ElementKind::List { id: 7 });
        assert_eq!(rect.list_id(), Some(7));
        assert!(!rect.is_focusable(), "lists are not focusable in v1");
        assert_rect_near(&rect, 0.0, 0.0, 200.0, 100.0, "style-bounded list");

        // Auto height: full content height 10 * 20 = 200 (within a
        // 300px available height).
        let root = list_root(styled(Some(200.0), None), 7, 20.0, 10);
        let layout = compute_layout(&root, 400.0, 300.0).expect("auto-height list");
        eprintln!("auto-height list rect: {:?}", layout.rects[0]);
        assert_rect_near(
            &layout.rects[0],
            0.0,
            0.0,
            200.0,
            200.0,
            "auto height = full content",
        );

        // Auto width inside a column: takes the available width.
        let root = Element::Container {
            style: LayoutStyle {
                width: Some(300.0),
                height: Some(300.0),
                ..LayoutStyle::default()
            },
            children: vec![list_root(styled(None, Some(100.0)), 7, 20.0, 5)],
        };
        let layout = compute_layout(&root, 400.0, 300.0).expect("auto-width list");
        eprintln!("auto-width list rect: {:?}", layout.rects[1]);
        assert_rect_near(
            &layout.rects[1],
            0.0,
            0.0,
            300.0,
            100.0,
            "auto width = available width",
        );

        // Negative item_height is a layout error (0 is allowed and
        // yields an empty window — covered by visible_range).
        let bad = list_root(styled(Some(200.0), Some(100.0)), 7, -20.0, 10);
        assert!(
            matches!(compute_layout(&bad, 400.0, 300.0), Err(UiError::Layout(_))),
            "negative item_height must be a Layout error"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn prepare_list_draws_virtualizes_rows() {
        // 1000 rows of 20px in a 200x100 viewport, scrolled 55px:
        // visible rows are 2..8 (see visible_range_table_and_clamps).
        let root = list_root(styled(Some(200.0), Some(100.0)), 3, 20.0, 1000);
        let layout = compute_layout(&root, 400.0, 300.0).expect("list layout");
        let rect = layout.rects[0];
        let mut state = UiState::default();
        state.set_scroll(3, 55.0);

        let calls = std::cell::RefCell::new(Vec::new());
        let row_text = |id: u32, index: usize| {
            calls.borrow_mut().push((id, index));
            format!("Row {index}")
        };
        let row_text: &dyn Fn(u32, usize) -> String = &row_text;
        let mut atlas = GlyphAtlas::new();
        let draws = prepare_draws_with_lists(
            &root,
            &layout,
            &state,
            &Theme::default(),
            &mut atlas,
            row_text,
        )
        .expect("list draws");
        eprintln!(
            "list draws: {} solids/glyphs, atlas entries {}",
            draws.len(),
            atlas.len()
        );

        // Virtualization proof: the closure saw exactly rows 2..8
        // of list 3 — never the other 994 rows.
        let recorded: Vec<(u32, usize)> = calls.borrow().clone();
        assert_eq!(
            recorded,
            vec![(3, 2), (3, 3), (3, 4), (3, 5), (3, 6), (3, 7)],
            "row closure must be called only for visible rows"
        );

        // Exactly 6 row backgrounds, alternating by absolute index
        // parity, clipped to the viewport: row 2 keeps only its
        // bottom 5px (40..60 content vs scroll 55), row 7 its top
        // 15px (85..100 of the 100px viewport).
        let rows: Vec<([f32; 4], [f32; 4])> = solid_rects(&draws)
            .into_iter()
            .map(|(_, dst, color)| (dst, color))
            .collect();
        assert_eq!(
            rows.len(),
            6,
            "one background per visible row, got {rows:?}"
        );
        let expected: Vec<([f32; 4], [f32; 4])> = vec![
            ([rect.x, rect.y, 200.0, 5.0], Theme::default().list_row_even),
            (
                [rect.x, rect.y + 5.0, 200.0, 20.0],
                Theme::default().list_row_odd,
            ),
            (
                [rect.x, rect.y + 25.0, 200.0, 20.0],
                Theme::default().list_row_even,
            ),
            (
                [rect.x, rect.y + 45.0, 200.0, 20.0],
                Theme::default().list_row_odd,
            ),
            (
                [rect.x, rect.y + 65.0, 200.0, 20.0],
                Theme::default().list_row_even,
            ),
            (
                [rect.x, rect.y + 85.0, 200.0, 15.0],
                Theme::default().list_row_odd,
            ),
        ];
        for (actual, wanted) in rows.iter().zip(expected.iter()) {
            assert_dst_near(actual.0, wanted.0, "row bg dst");
            assert_color_near(actual.1, wanted.1, "row bg color");
        }

        // Glyphs only for visible rows' texts (never row 8+ or
        // row 1-), all fully inside the list rect, all row color.
        let glyphs: Vec<[f32; 4]> = draws
            .iter()
            .filter_map(|draw| match *draw {
                UiDraw::TextGlyph { dst, color, .. } => {
                    assert_color_near(color, Theme::default().list_row_text, "row glyph color");
                    Some(dst)
                }
                _ => None,
            })
            .collect();
        assert!(!glyphs.is_empty(), "visible row labels must shape glyphs");
        for dst in &glyphs {
            assert!(
                dst[0] >= rect.x
                    && dst[1] >= rect.y
                    && dst[0] + dst[2] <= rect.x + rect.width
                    && dst[1] + dst[3] <= rect.y + rect.height,
                "glyph dst {dst:?} must lie fully inside the list rect {rect:?}"
            );
        }
        assert!(!atlas.is_empty(), "visible glyphs must pack the atlas");

        // The closure-less entry point draws the same 6
        // backgrounds with no glyphs (documented blank rows).
        let mut blank_atlas = GlyphAtlas::new();
        let blank = prepare_draws(&root, &layout, &state, &Theme::default(), &mut blank_atlas)
            .expect("blank draws");
        assert_eq!(
            solid_rects(&blank).len(),
            6,
            "blank path still draws row bgs"
        );
        assert!(
            blank
                .iter()
                .all(|draw| !matches!(draw, UiDraw::TextGlyph { .. })),
            "blank path must emit no glyphs"
        );
        assert!(blank_atlas.is_empty(), "blank path packs no glyphs");
    }

    #[test]
    fn wheel_over_list_scrolls_via_renderer_not_over_container() {
        let root = Element::Container {
            style: LayoutStyle {
                width: Some(400.0),
                height: Some(200.0),
                ..LayoutStyle::default()
            },
            children: vec![list_root(styled(Some(200.0), Some(100.0)), 4, 20.0, 100)],
        };
        let mut ui = UiRenderer::new();
        let layout = ui.compute_layout(&root, 400.0, 200.0).expect("list layout");
        assert_eq!(layout.rects[1].kind, ElementKind::List { id: 4 });
        assert_eq!(ui.state.scroll_of(4), 0.0);

        // Wheel over the list (y=50 is inside its 100px rect):
        // +1 delta = +3 rows = +60px.
        assert_eq!(
            ui.handle_pointer(
                &root,
                PointerEvent::Wheel {
                    x: 10.0,
                    y: 50.0,
                    delta_y: 1.0
                }
            ),
            None,
            "wheel emits no UiEvent"
        );
        assert_eq!(ui.state.hovered, Some(1), "wheel updates hovered");
        assert_eq!(ui.state.scroll_of(4), 60.0);
        // Huge delta clamps to total-viewport = 2000-100 = 1900.
        assert_eq!(
            ui.handle_pointer(
                &root,
                PointerEvent::Wheel {
                    x: 10.0,
                    y: 50.0,
                    delta_y: 1000.0
                }
            ),
            None
        );
        assert_eq!(ui.state.scroll_of(4), 1900.0, "wheel clamps at the end");
        // Wheel below the list (inside the container only) does
        // not scroll it.
        assert_eq!(
            ui.handle_pointer(
                &root,
                PointerEvent::Wheel {
                    x: 10.0,
                    y: 150.0,
                    delta_y: -1.0
                }
            ),
            None
        );
        assert_eq!(
            ui.state.scroll_of(4),
            1900.0,
            "wheel off-list must not scroll"
        );

        // Tree-less tier: hovered only, offset untouched (it has
        // no item geometry — documented).
        let mut tree_less = UiState::default();
        assert_eq!(
            tree_less.handle_pointer(
                &layout,
                PointerEvent::Wheel {
                    x: 10.0,
                    y: 50.0,
                    delta_y: 1.0
                }
            ),
            None
        );
        assert_eq!(tree_less.hovered, Some(1));
        assert_eq!(tree_less.scroll_of(4), 0.0, "tree-less wheel never scrolls");
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn gpu_list_rows_render_inside_viewport_only() {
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

        // List occupies the top 100px of a 200px target; x=190 is
        // right of every row label (text starts at inset 4), so
        // probes there read pure row backgrounds. Scroll 55 ->
        // rows 2..8 in bands: 2:0-5 (even), 3:5-25 (odd),
        // 4:25-45 (even), 7:85-100 (odd, clipped).
        let root = Element::Container {
            style: LayoutStyle {
                width: Some(400.0),
                height: Some(200.0),
                ..LayoutStyle::default()
            },
            children: vec![list_root(styled(Some(200.0), Some(100.0)), 3, 20.0, 1000)],
        };
        let mut ui = UiRenderer::new();
        ui.state.set_scroll(3, 55.0);
        let row_text = |_id: u32, index: usize| format!("Row {index}");
        let image = ui
            .render_to_image_with_lists(
                &root,
                400.0,
                200.0,
                &[],
                &renderer,
                gpu.device(),
                gpu.queue(),
                &row_text,
            )
            .expect("list render");
        eprintln!(
            "gpu list: atlas_entries={} clear={clear:?}",
            ui.atlas().len()
        );
        assert!(!ui.atlas().is_empty(), "visible row glyphs must rasterize");

        let row2 = image.pixel(190, 2).expect("row 2 band pixel");
        let row3 = image.pixel(190, 10).expect("row 3 band pixel");
        let row4 = image.pixel(190, 30).expect("row 4 band pixel");
        let row7 = image.pixel(190, 90).expect("row 7 band pixel");
        let below = image.pixel(190, 150).expect("below-list pixel");
        eprintln!(
            "gpu list pixels: row2(even,y2)={row2:?} row3(odd,y10)={row3:?} \
             row4(even,y30)={row4:?} row7(odd,y90)={row7:?} below(y150)={below:?}"
        );
        for (name, pixel) in [
            ("row2 band", row2),
            ("row3 band", row3),
            ("row4 band", row4),
            ("row7 band", row7),
        ] {
            assert_ne!(pixel, clear, "{name} must be drawn, got clear");
            assert_eq!(pixel[3], 255, "{name} alpha must be opaque");
        }
        assert_ne!(
            row3, row4,
            "alternating row shades must differ (odd vs even)"
        );
        assert_ne!(
            row2, row3,
            "alternating row shades must differ (even vs odd)"
        );
        assert_eq!(
            below, clear,
            "rows outside the visible window must not draw below the list rect"
        );
        // Right of the list (x=300) at a row band is also clear:
        // row backgrounds span only the list width.
        assert_eq!(
            image.pixel(300, 10).expect("right-of-list pixel"),
            clear,
            "row backgrounds must end at the list right edge"
        );
    }
    #[test]
    fn theme_default_matches_legacy_const_values() {
        // Pinned exact pre-theme hardcoded palette (values copied
        // from the removed BUTTON_BG_COLOR /
        // BUTTON_FOCUS_OUTLINE_COLOR / TEXT_INPUT_* / LIST_ROW_*
        // consts and the inline white button-label color).
        let theme = Theme::default();
        assert_eq!(theme.button_bg, [0.25, 0.25, 0.30, 1.0]);
        // Hover/pressed are derived in Default by the old runtime
        // arithmetic (base x1.3 / x0.7, clamped; alpha kept), so
        // pin them with that same computation for bit-exactness
        // (literal 0.39/0.21 differ by 1 ulp from 0.30*factor),
        // and pin the human-readable decimals approximately.
        assert_eq!(
            theme.button_bg_hover,
            [
                (0.25_f32 * 1.3).clamp(0.0, 1.0),
                (0.25_f32 * 1.3).clamp(0.0, 1.0),
                (0.30_f32 * 1.3).clamp(0.0, 1.0),
                1.0,
            ]
        );
        assert_color_near(
            theme.button_bg_hover,
            [0.325, 0.325, 0.39, 1.0],
            "default hover (base x1.3)",
        );
        assert_eq!(
            theme.button_bg_pressed,
            [
                (0.25_f32 * 0.7).clamp(0.0, 1.0),
                (0.25_f32 * 0.7).clamp(0.0, 1.0),
                (0.30_f32 * 0.7).clamp(0.0, 1.0),
                1.0,
            ]
        );
        assert_color_near(
            theme.button_bg_pressed,
            [0.175, 0.175, 0.21, 1.0],
            "default pressed (base x0.7)",
        );
        assert_eq!(theme.focus_outline, [0.4, 0.6, 1.0, 1.0]);
        assert_eq!(theme.text_input_bg, [0.15, 0.15, 0.18, 1.0]);
        assert_eq!(theme.text_input_text, [0.9, 0.9, 0.9, 1.0]);
        assert_eq!(theme.text_input_placeholder, [0.5, 0.5, 0.55, 1.0]);
        assert_eq!(theme.caret, [0.9, 0.9, 0.9, 1.0]);
        assert_eq!(theme.list_row_even, [0.16, 0.16, 0.19, 1.0]);
        assert_eq!(theme.list_row_odd, [0.13, 0.13, 0.16, 1.0]);
        assert_eq!(theme.list_row_text, [0.9, 0.9, 0.9, 1.0]);
        assert_eq!(theme.label_text, [1.0, 1.0, 1.0, 1.0]);
        // UiRenderer::new carries the same default theme.
        assert_eq!(UiRenderer::new().theme, theme);
    }

    #[test]
    fn custom_theme_flows_to_button_draws() {
        // Button: custom hover bg (distinct red), focus outline,
        // and label glyph color flow through UiRenderer.theme and
        // through the free prepare_draws theme parameter.
        let root = button_tree();
        let mut ui = UiRenderer::new();
        let layout = ui
            .compute_layout(&root, 400.0, 200.0)
            .expect("button layout");
        let custom = Theme {
            button_bg_hover: [1.0, 0.0, 0.0, 1.0],
            focus_outline: [0.11, 0.22, 0.33, 1.0],
            label_text: [0.44, 0.55, 0.66, 1.0],
            ..Theme::default()
        };
        ui.theme = custom.clone();
        ui.state.hovered = Some(1);
        ui.state.focused = Some(1);
        let draws = ui
            .prepare_draws(&root, &layout)
            .expect("custom button draws");
        let solids = solid_rects(&draws);
        assert_eq!(solids.len(), 5, "hovered+focused: bg + 4 outline edges");
        assert_eq!(
            solids[0].2, custom.button_bg_hover,
            "hovered bg must be the custom theme color verbatim"
        );
        for outline in &solids[1..] {
            assert_eq!(
                outline.2, custom.focus_outline,
                "focus outline must come from the theme"
            );
        }
        let glyph_colors: Vec<[f32; 4]> = draws
            .iter()
            .filter_map(|draw| match *draw {
                UiDraw::TextGlyph { color, .. } => Some(color),
                _ => None,
            })
            .collect();
        assert!(!glyph_colors.is_empty(), "label glyphs must be drawn");
        assert!(
            glyph_colors.iter().all(|c| color_eq(*c, custom.label_text)),
            "label glyphs must use theme.label_text, got {glyph_colors:?}"
        );

        let mut atlas = GlyphAtlas::new();
        let free_draws = prepare_draws(&root, &layout, &ui.state, &custom, &mut atlas)
            .expect("free custom draws");
        assert_eq!(
            solid_rects(&free_draws)[0].2,
            custom.button_bg_hover,
            "free prepare_draws must honor its theme parameter"
        );
    }

    #[test]
    fn custom_theme_flows_to_text_input_draws() {
        // Text input: custom bg, placeholder, caret (and focus
        // outline) all come from the theme.
        let input = text_input_root(
            LayoutStyle {
                width: Some(160.0),
                height: Some(32.0),
                ..LayoutStyle::default()
            },
            "",
            "Type here",
        );
        let input_layout = compute_layout(&input, 400.0, 200.0).expect("input layout");
        let input_theme = Theme {
            text_input_bg: [0.21, 0.43, 0.65, 1.0],
            text_input_placeholder: [0.12, 0.34, 0.56, 1.0],
            caret: [0.87, 0.76, 0.54, 1.0],
            focus_outline: [0.31, 0.41, 0.59, 1.0],
            ..Theme::default()
        };
        let focused = UiState {
            focused: Some(0),
            ..UiState::default()
        };
        let mut input_atlas = GlyphAtlas::new();
        let input_draws = prepare_draws(
            &input,
            &input_layout,
            &focused,
            &input_theme,
            &mut input_atlas,
        )
        .expect("input draws");
        let input_solids = solid_rects(&input_draws);
        assert_eq!(
            input_solids[0].2, input_theme.text_input_bg,
            "text input bg must come from the theme"
        );
        assert!(
            input_solids[1..5]
                .iter()
                .all(|solid| color_eq(solid.2, input_theme.focus_outline)),
            "focused text input outline must come from the theme"
        );
        assert!(
            input_solids
                .iter()
                .any(|solid| color_eq(solid.2, input_theme.caret)),
            "focused caret must use theme.caret, got {:?}",
            input_solids.iter().map(|s| s.2).collect::<Vec<_>>()
        );
        let placeholder_colors: Vec<[f32; 4]> = input_draws
            .iter()
            .filter_map(|draw| match *draw {
                UiDraw::TextGlyph { color, .. } => Some(color),
                _ => None,
            })
            .collect();
        assert!(
            !placeholder_colors.is_empty()
                && placeholder_colors
                    .iter()
                    .all(|c| color_eq(*c, input_theme.text_input_placeholder)),
            "empty value must draw placeholder in theme.text_input_placeholder"
        );
    }

    #[test]
    fn custom_theme_flows_to_list_draws() {
        // List: custom even/odd row backgrounds and row text color.
        let list = list_root(styled(Some(200.0), Some(100.0)), 3, 20.0, 10);
        let list_layout = compute_layout(&list, 400.0, 300.0).expect("list layout");
        let list_theme = Theme {
            list_row_even: [0.91, 0.12, 0.34, 1.0],
            list_row_odd: [0.56, 0.78, 0.23, 1.0],
            list_row_text: [0.67, 0.45, 0.89, 1.0],
            ..Theme::default()
        };
        let row_text = |_id: u32, index: usize| format!("Row {index}");
        let mut list_atlas = GlyphAtlas::new();
        let list_draws = prepare_draws_with_lists(
            &list,
            &list_layout,
            &UiState::default(),
            &list_theme,
            &mut list_atlas,
            &row_text,
        )
        .expect("list draws");
        let rows = solid_rects(&list_draws);
        assert!(rows.len() >= 2, "visible rows must draw backgrounds");
        assert_eq!(rows[0].2, list_theme.list_row_even, "row 0 is even");
        assert_eq!(rows[1].2, list_theme.list_row_odd, "row 1 is odd");
        let row_glyph_colors: Vec<[f32; 4]> = list_draws
            .iter()
            .filter_map(|draw| match *draw {
                UiDraw::TextGlyph { color, .. } => Some(color),
                _ => None,
            })
            .collect();
        assert!(
            !row_glyph_colors.is_empty()
                && row_glyph_colors
                    .iter()
                    .all(|c| color_eq(*c, list_theme.list_row_text)),
            "row glyphs must use theme.list_row_text"
        );
    }

    #[test]
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn gpu_custom_theme_hover_pixel_matches() {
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
        ui.theme.button_bg_hover = [1.0, 0.0, 0.0, 1.0];
        ui.state.hovered = Some(1);
        let layout = ui
            .compute_layout(&root, 400.0, 200.0)
            .expect("button layout");
        let rect = layout.rects[1];
        let image = ui
            .render_to_image(
                &root,
                400.0,
                200.0,
                &[],
                &renderer,
                gpu.device(),
                gpu.queue(),
            )
            .expect("custom hover render");
        // Same interior probe as gpu_button_hover_and_focus_pixels:
        // opaque linear [1,0,0] alpha-blended over the clear color
        // is pure red; on the sRGB target that reads ~[255,0,0].
        // Ranges (not exact bytes) allow encoding/filter slack,
        // matching the existing GPU tests' style.
        let probe_x = (rect.x + rect.width - 10.0) as u32;
        let probe_y = (rect.y + rect.height - 8.0) as u32;
        let pixel = image.pixel(probe_x, probe_y).expect("hover bg pixel");
        eprintln!("custom hover pixel at ({probe_x},{probe_y}): {pixel:?}");
        assert!(
            pixel[0] >= 240,
            "custom hover red must be near 255, got {pixel:?}"
        );
        assert!(
            pixel[1] <= 15 && pixel[2] <= 15,
            "custom hover green/blue must be near 0, got {pixel:?}"
        );
        assert_eq!(pixel[3], 255);
    }
}
