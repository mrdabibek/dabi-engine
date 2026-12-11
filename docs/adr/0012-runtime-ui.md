# ADR 0012 — Runtime UI: retained `dabi_ui` (Tier 3) on taffy layout + cosmic-text shaping, glyph atlas via `dabi_render` sprites

Status: **ACCEPTED** (2026-12-11, lead sign-off on G10 probe evidence in
`docs/research/runtime-ui-probe.md`: taffy flex/grid PASS, cosmic-text
shaping+fallback+swash raster PASS). Lead accepts Decision 1 (subtier 3b
after `dabi_render`) and Decision 5 (alpha-blend sprite prerequisite lands
in the same first slice, back-compatible).
Scope/gates: spec §8 line 291 (retained UI layout, style/themes,
localization, RTL, shaping, IME, focus/accessibility, scalable HUDs,
virtualized lists), §4 line 127 (runtime UI is its own retained system;
evaluate taffy + cosmic-text; exported gameplay must not tie to editor
deps), §4 tier DAG (`dabi_ui` Tier 3), ADR-0008 (egui confined to the
Tier-6 editor crate; exports stay egui-free).
Wire/model refs: `crates/dabi_render/src/lib.rs` (`SpriteTexture`,
`SpriteDraw.uv_rect`, `SpriteRenderer::draw_sprites/render_sprites`,
`RenderedImage`) is the rendering target; `crates/dabi_editor/Cargo.toml`
is the egui boundary this crate must never cross.

## Context

- **egui is editor-only.** ADR-0008 (ACCEPTED) puts `egui`/`egui-wgpu`/
  `egui-winit`/`egui_dock` solely in `dabi_editor` (Tier 6), pins wgpu
  `30.0.2` workspace-wide because egui-wgpu tracks wgpu majors, and
  forbids egui in any exported-gameplay crate. Whatever runtime UI is,
  it is not egui (see Alternatives).
- **taffy 0.16.1 (MIT, MSRV 1.85, pure Rust, 12-package default tree)**
  computes the exact shapes a HUD needs: Probe A (research §2) — row flex
  800×600 with fixed 200px sidebar + flex-grow main = 600.0 wide at x=200,
  absolute badge at its inset, and a 3×3 grid whose center cell is
  300×300 at (250,150). API: `TaffyTree::compute_layout(node,
  Size<AvailableSpace>)`, parent-relative `Layout { location, size }`,
  rounding on by default, `compute_layout_with_measure` for text leaves.
- **cosmic-text 0.19.0 (MIT OR Apache-2.0, MSRV 1.89, pure Rust)** shapes,
  wraps, falls back per script, and rasterizes: Probe B (research §3) —
  24px "Dabi Engine — HUD ready!" = 1 line, width 301.13, 24 glyphs, all
  Noto Sans; mixed Hebrew+Latin+Arabic = 1 RTL run, 16 glyphs, levels
  1/1/2 correct, fonts Noto Sans Hebrew/Noto Sans/Noto Sans Arabic chosen
  automatically (bundled `unicode-bidi 0.3.18`, **no `icu_*` needed**);
  first glyph rasterized via `SwashCache::get_image` (default `swash`
  feature) → `Mask` 15×17, 136 non-zero bytes. Shaping is harfrust
  (pure Rust); font discovery is fontdb (`fontconfig` feature =
  pure-Rust `fontconfig-parser`, no libfontconfig C; 731 faces / 249
  families loaded on this host; DejaVu absent here, Noto present).
- **The existing sprite pipeline is 90% of a text renderer — with one
  blocker.** `dabi_render` already offers atlas-shaped draws
  (`SpriteDraw.uv_rect` sub-rects, batched `draw_sprites`, offscreen
  `render_sprites` → `RenderedImage` for pixel tests), but its pipeline
  hardcodes `BlendState::REPLACE`: mask glyphs would overwrite, not
  blend (§5 of research). Per-draw uniform upload is also v1 cost.
- **Tier tension (must be decided, not elided):** spec §4 lists both
  `dabi_render` and `dabi_ui` as Tier 3, and the DAG rule forbids
  same-tier deps. `dabi_ui` rendering through `dabi_render::SpriteRenderer`
  is a Tier-3→Tier-3 edge. No current Tier-3 crate depends on another
  Tier-3 crate (verified `crates/*/Cargo.toml` 2026-12-11).

## Decision (PROPOSED)

### 1. New crate `dabi_ui`, Tier 3b (ordered subtier after `dabi_render`)

Create `crates/dabi_ui` as an **ordered Tier-3 subtier "3b"** whose only
same-tier dependency is `dabi_render` (3a): `dabi_ui` may depend on
Tier 0 (`dabi_core`, `dabi_math`), Tier 1 (`dabi_input` — focus/input
slices only, not slice 1), Tier 2 contracts, and `dabi_render` (3a).
This mirrors spec §4's own escape hatch (explicit re-tiering with ADR;
Tier 4 is already split into ordered subtiers). If the lead rejects a
3b subtier, the fallback is to keep `dabi_ui` pure Tier 3 (layout +
shaping + CPU atlas only) emitting its own draw-command list, with the
`dabi_render` translation living in Tier-4 `dabi_engine`/Tier-6 runtime —
recorded here so the rejection path is a known design, not a redesign.
Either way: **no `egui*` dependency may enter `dabi_ui`** (`cargo tree`
gate in slice checks), preserving ADR-0008 export hygiene.

### 2. Pins (exact, as probed)

```toml
taffy = "=0.16.1"        # defaults: std, taffy_tree, flexbox, flexbox_balance,
                         # grid, block_layout, float_layout, calc,
                         # content_size, detailed_layout_info
cosmic-text = "=0.19.0"  # defaults: std, swash, fontconfig
```

Rationale: these are the exact versions/features compiled and run in the
probes (research §1: cosmic-text latest stable is 0.19.0, not the brief's
assumed 0.18; 0.18.2's deps/features are materially identical but 0.19.0
is what ran). `vi` (syntect/modit editor stack) stays **off**;
`parse`/`serde` taffy features stay off in slice 1 (enabling any of
these = new probe). Note the known wart: swash pulls `skrifa 0.44`
alongside cosmic-text's `skrifa 0.40` (research §1.1) — accepted for
slice 1, listed as a revisit trigger.

### 3. Retained widget model (our types; taffy hidden)

`dabi_ui` owns a retained tree; neither taffy nor cosmic-text types leak
into the public widget API (so backend upgrades don't break saved scenes
or exported games):

```rust
pub enum Element {
    Container { layout: LayoutStyle, children: Vec<Element> },
    Text      { content: TextContent, style: TextStyle },
    Image     { texture: TextureRef },               // → dabi_render::SpriteTexture
    Button    { label: TextContent, on_click_id: u64 /* opaque; dispatch is slice 2 */ },
}
```

- `LayoutStyle` is **our mirror struct** (display, flex direction/grow/
  shrink/basis, size/min/max, margin/padding/border, gap, position +
  inset, align/justify, grid template/placement fields as needed),
  converted internally to `taffy::Style`. (Exposing `taffy::Style`
  directly was considered and rejected: 0.16's `Style` already differs
  from tutorial-era shapes — `inset: Rect<LengthPercentageAuto>` — and
  public taffy types would freeze backend churn into every consumer.)
- Text leaves are measured through taffy's
  `compute_layout_with_measure`: the closure runs cosmic-text layout at
  the available width and reports wrapped size (probe-verified widths,
  research §3; the wiring itself is slice-1 work, explicitly not claimed
  done). Layout runs once per dirty subtree per frame; results are
  parent-relative rects converted to our `Rect` (Y-down UI space mapped
  explicitly at the render boundary — taffy locations are parent-relative
  top-left, matching UI convention, unlike the 3D Y-up world).
- `Button.on_click_id` is an opaque id only in slice 1; hit-testing,
  focus and dispatch arrive in slice 2 via `dabi_input` (Decision 6).

### 4. Text: cosmic-text shaping + glyph atlas (CPU cache, GPU pages)

- One `FontSystem` + one `SwashCache` per application/runtime (crate docs:
  `FontSystem::new()` is the expensive call; never per-widget).
  Host system fonts (`FontSystem::new()`, as probed) for editor/desktop
  development; **bundled font assets** for exported games via
  `FontSystem::new_with_fonts` / `db_mut().load_font_data` — exports must
  not depend on host fonts (research §6; slice 1 must prove the bundled
  path with a real font file, not only system discovery).
- Shaping/layout per `Text` element: `Buffer` at the element's font size,
  width from taffy layout; `Shaping::Advanced`; default wrap
  (`WordOrGlyph`); `Hinting` stays default (Disabled) — Enabled makes
  layout resolution-dependent (cosmic-text registry docs).
- **Glyph atlas**: CPU cache keyed by cosmic-text `CacheKey` verbatim
  (`font_id, glyph_id, font_size_bits, x_bin, y_bin, font_weight, flags`
  — ≤16 subpixel variants/glyph; probe observed Zero and Two bins).
  Each miss rasterizes via `SwashCache::get_image`; `Mask` content →
  white-RGB/alpha-mask texels, `Color` content → RGBA verbatim, shelf-
  packed into 1024×1024 RGBA8 pages (1px padding for linear filtering),
  uploaded as `dabi_render::SpriteTexture`s. Zero-size placements (one
  observed in Probe B's Arabic cluster) emit no quad. Atlas occupancy
  and variant count are measured in slice 1; snap-to-pixel keying is a
  data-driven revisit, not slice-1 scope.
- **Draw**: one `SpriteDraw` per glyph quad (`uv_rect` = atlas sub-rect,
  `mvp` from glyph placement + `sprite_mvp`, `tint` = text color),
  batched in painter order through `SpriteRenderer::draw_sprites`.

### 5. Prerequisite: alpha-blended sprite variant in `dabi_render`

Slice 1 includes the minimal additive `dabi_render` change: a sprite
pipeline variant with `BlendState::ALPHA_BLENDING` alongside the existing
`REPLACE` default (existing behavior/tests/goldens byte-identical).
Without it, mask glyphs overwrite the background as white boxes
(research §4) and no meaningful HUD pixel test is possible. This is a
separate, independently-verifiable slice/commit inside `dabi_render`
before/with `dabi_ui` slice 1 — not smuggled into the UI crate via a
private wgpu pipeline (Decision 4 reuses the one sprite pipeline).

### 6. Explicitly deferred (no stubs, no fake controls)

- **Input routing, focus, keyboard navigation** (slice 2): hit-testing
  against computed rects, `dabi_input` events, focus ring/order,
  `Button` activation. Slice 1 has no interactivity at all.
- **Localization = Phase 5b**: `TextContent` is designed as
  `Literal(String)` now, with a reserved `StringId` variant shape
  (id + fallback) so catalogs/plurals can land without breaking the
  widget model. Plural/gender/format rules (ICU4X candidates
  `icu_properties`/`icu_normalizer` 2.4.0, Unicode-3.0, MSRV 1.88 —
  census only) are probed in 5b on their own evidence. RTL *shaping*
  ships in slice 1 (Probe B); localized *content* does not.
- **IME, accessibility semantics/screen readers, style themes beyond a
  minimal `TextStyle`, virtualized lists, scalable-HUD anchoring
  policies**: spec §8 items with no probe evidence yet (research §6).
  Each gets its own slice + ADR amendment when its evidence exists.
  Nothing in slice 1 pretends to cover them.

### 7. First slice definition (exactly this; no decorative widgets)

`dabi_ui` slice 1 = (a) Decision-5 blend variant in `dabi_render`;
(b) `dabi_ui` crate: retained `Element` tree (Decision 3), taffy layout
compute incl. text measure via cosmic-text, cosmic-text shaping, glyph
atlas cache (Decision 4); (c) **offscreen render test**: build a small
HUD tree (fixed sidebar + growing main + text incl. one RTL string),
render its glyph quads via `SpriteRenderer::render_sprites` to a
`RenderedImage`, and assert on pixels with `RenderedImage::pixel` /
`non_clear_pixel_count` (glyph pixels present where text is, absent in
padding, RTL glyphs present) — the same assert style `dabi_render`'s own
tests use. No window, no input, no buttons working (a `Button` element
may exist as data/layout only if the test tree needs it; click dispatch
is slice 2 and must not be faked).
Acceptance: workspace `cargo fmt/clippy/test --locked` green incl.
pre-existing `dabi_render` sprite tests under the blend change;
`cargo tree -p dabi_ui` shows no `egui*`; atlas stats (glyphs, variants,
occupancy) printed by the test and recorded in `PROGRESS.md`;
`PROGRESS.md` updated honestly (slice 1 = layout+shaping+atlas+offscreen
pixels VERIFIED; on-screen/windowed text remains IMPLEMENTED-UNVERIFIED
until a runtime run is authorized).

## Alternatives considered

- **egui for runtime too — REJECTED.** ADR-0008 confines egui to the
  Tier-6 editor; spec §4 forbids tying exports to editor deps. egui is
  immediate-mode (retained HUD/focus/virtualization fit poorly), its
  text stack does not promise Probe B's BiDi/fallback behavior, and
  egui-wgpu's wgpu-major coupling (ADR-0008) is a tax exports must not
  pay. Reuse would also drag the whole editor dependency tree into
  every shipped game.
- **Custom layout engine — REJECTED.** taffy 0.16.1 exists, is MIT,
  pure Rust, MSRV 1.85, minimal tree, and passes Probe A exactly.
  Reimplementing CSS flex/grid faithfully is unjustifiable spend and risk.
- **Dear ImGui (`imgui` 0.12.0 / `imgui-sys`) for runtime or overlays —
  SET ASIDE.** Exists (MIT OR Apache-2.0, 2024-05-05, FFI to C++ Dear
  ImGui; census only, not probed). Immediate-mode C++ UI contradicts
  retained/localized/RTL HUD goals and adds a native build leg to
  exports. Revisit only for a debug-overlay-only need, with its own probe.
- **`fontdue` 0.9.5 as the rasterizer — REJECTED as primary.** MIT OR
  Apache-2.0 OR Zlib rasterizer over ttf-parser, but no shaping/layout/
  BiDi: adopting it means writing our own shaper. cosmic-text's bundled
  harfrust+swash already rasterizes (Probe B). fontdue remains a fallback
  if swash rasterization regresses.
- **`icu_*` now for RTL — REJECTED for slice 1.** Probe B proves
  cosmic-text's bundled `unicode-bidi 0.3.18` handles paragraph direction,
  embedding levels and visual ordering. ICU4X is a Phase-5b localization
  probe, not a slice-1 dependency.
- **Expose `taffy::Style` in `dabi_ui`'s public API — REJECTED**
  (Decision 3): freezes backend churn into consumers/scenes; mirror
  struct + internal conversion keeps taffy replaceable.

## Consequences and risks

- **Tier precedent:** the 3b subtier is the first same-tier-span edge in
  the workspace. It must be recorded in `ARCHITECTURE.md` when accepted,
  or the fallback in Decision 1 applies. Either path keeps egui out.
- **Pre-1.0 churn:** taffy (0.16) and cosmic-text (0.19) both move fast
  (taffy Style `inset` reshaping observed). Exact `=` pins + this probe's
  repro commands are the mitigation; upgrades re-run Probes A/B shapes.
- **Duplicate skrifa (0.40 + 0.44)** via cosmic-text/swash: binary-size
  wart, revisit when either crate bumps.
- **Host-font dependence:** desktop `FontSystem::new()` silently yields
  whatever the host has (this host: no DejaVu, 731 faces). Tests that
  assert pixels must not depend on specific host families — bundle a
  font fixture for the slice-1 test or gate on family presence with an
  explicit skip-as-BLOCKED (never fake-pass).
- **Text over 3D:** glyph quads need painter-order discipline vs the
  scene (no depth in the sprite pipeline) — UI draws last, after opaque
  scene passes; transparent-scene ordering is a later render-graph issue,
  not slice-1 scope.
- **Per-glyph uniform uploads** (v1 sprite cost) bound HUD text density
  until a batched text pipeline exists; acceptable for slice 1, measured
  honestly if it bites.

## Revisit triggers

- taffy 0.17+ or cosmic-text 0.20+/1.0: re-run census + Probe A/B shapes;
  re-pin only on passing evidence (mirror-struct conversion in Decision 3
  bounds the blast radius).
- swash/cosmic-text skrifa alignment, or a cosmic-text release dropping
  the `swash` default: re-probe rasterization path before touching pins.
- Phase 5b localization slice starts: probe ICU4X (`icu_properties`/
  `icu_normalizer` 2.4.0) vs a minimal string-id + plural-rules design on
  its own evidence; amend this ADR.
- IME/focus/a11y slices: each requires platform evidence (incl. at least
  one non-Linux host check for fontdb's inert `fontconfig` feature and
  bundled-font loading on mobile/web targets) before any claim.
- Atlas occupancy from slice 1 shows subpixel-variant bloat (Decision 4):
  revisit snap-to-pixel keying with the measured numbers.
- Lead rejects the 3b subtier: fall back to Decision 1's pure-Tier-3
  `dabi_ui` + Tier-4 render translation, amend tier table accordingly.
