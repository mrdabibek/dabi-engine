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
//! Slice-1 scope, honestly: **layout + shaping + atlas + offscreen
//! pixels only. No input, no focus, no IME, no localization, no
//! themes, no virtualized lists.** `Button` is visual data only (its
//! label is drawn); it has no click handling, hit-testing, or focus.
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
    /// `Element::Button`
    Button,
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
    /// A button label, visual only in v1: the label text is measured
    /// at [`BUTTON_FONT_SIZE`] and drawn in white, but there is no
    /// background box, no hit-testing, and no click dispatch. `id`
    /// is opaque caller data reserved for the input slice.
    Button {
        /// Layout style of this button.
        style: LayoutStyle,
        /// Label text.
        label: String,
        /// Opaque id (no behaviour attached in v1).
        id: u32,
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
            | Self::Button { style, .. } => style,
        }
    }

    /// Which variant this element is.
    #[must_use]
    pub fn kind(&self) -> ElementKind {
        match self {
            Self::Container { .. } => ElementKind::Container,
            Self::Text { .. } => ElementKind::Text,
            Self::Image { .. } => ElementKind::Image,
            Self::Button { .. } => ElementKind::Button,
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
        Element::Image { .. } | Element::Button { .. } => {}
    }
    Ok(())
}

/// Context attached to every taffy node: how a leaf measures itself.
/// `Text`/`Button` leaves are measured by shaping with cosmic-text;
/// everything else measures as zero content (its size comes from
/// style / flex sizing).
#[derive(Debug, Clone)]
enum LeafMeasure {
    Empty,
    Text { text: String, font_size: f32 },
    Button { label: String },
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
                    let (text, font_size) = match measure {
                        LeafMeasure::Empty => return taffy::Size::ZERO,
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
/// shaped line count.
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
        Element::Text { .. } | Element::Image { .. } | Element::Button { .. } => 1,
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

/// Pre-order walk pairing elements with layout rects, emitting
/// draws. `index` advances in lockstep with [`count_elements`].
#[allow(clippy::too_many_arguments)]
fn walk_for_draws(
    element: &Element,
    layout: &ComputedLayout,
    index: &mut usize,
    fonts: &mut FontSystem,
    swash: &mut SwashCache,
    atlas: &mut GlyphAtlas,
    draws: &mut Vec<UiDraw>,
) -> Result<(), UiError> {
    let rect = layout.rects.get(*index).copied().ok_or_else(|| {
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
                walk_for_draws(child, layout, index, fonts, swash, atlas, draws)?;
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
        Element::Button { label, .. } => emit_text_draws(
            fonts,
            swash,
            atlas,
            label,
            BUTTON_FONT_SIZE,
            [1.0, 1.0, 1.0, 1.0],
            &rect,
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
    walk_for_draws(root, layout, &mut index, fonts, swash, atlas, &mut draws)?;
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
    atlas: &mut GlyphAtlas,
) -> Result<Vec<UiDraw>, UiError> {
    let mut fonts = FontSystem::new();
    let mut swash = SwashCache::new();
    prepare_draws_with_fonts(root, layout, atlas, &mut fonts, &mut swash)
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
    textures: &[SpriteTexture],
    renderer: &SpriteRenderer,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    fonts: &mut FontSystem,
    swash: &mut SwashCache,
    atlas: &mut GlyphAtlas,
) -> Result<RenderedImage, UiError> {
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
    let draws = prepare_draws_with_fonts(root, &layout, atlas, fonts, swash)?;

    // Upload the atlas page once per render call (documented v1
    // inefficiency; the page itself is caller-owned CPU data).
    let atlas_texture =
        SpriteTexture::from_rgba8(device, queue, atlas.width, atlas.height, &atlas.page_rgba)?;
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
    Ok(renderer.render_sprites(&sprite_draws, width_u32, height_u32)?)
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
    textures: &[SpriteTexture],
    renderer: &SpriteRenderer,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> Result<RenderedImage, UiError> {
    let mut fonts = FontSystem::new();
    let mut swash = SwashCache::new();
    let mut atlas = GlyphAtlas::new();
    render_to_image_with_fonts(
        root,
        available_width,
        available_height,
        textures,
        renderer,
        device,
        queue,
        &mut fonts,
        &mut swash,
        &mut atlas,
    )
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
        compute_layout_with_fonts(root, available_width, available_height, &mut self.fonts)
    }

    /// Prepares draws reusing this renderer's font/swash/atlas
    /// state.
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
        prepare_draws_with_fonts(
            root,
            layout,
            &mut self.atlas,
            &mut self.fonts,
            &mut self.swash,
        )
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
        render_to_image_with_fonts(
            root,
            available_width,
            available_height,
            textures,
            renderer,
            device,
            queue,
            &mut self.fonts,
            &mut self.swash,
            &mut self.atlas,
        )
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
        let draws = prepare_draws(&root, &layout, &mut atlas).expect("rtl prepare draws");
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
                UiDraw::Image { .. } => panic!("text-only tree must not emit image draws"),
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
        let result = prepare_draws(&root, &layout, &mut tiny);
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
}
