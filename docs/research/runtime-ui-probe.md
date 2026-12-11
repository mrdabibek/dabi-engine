# Research — Runtime UI feasibility probe: taffy layout + cosmic-text shaping/atlas (Phase 5 design, Agent G10)

Retrieval date for every external claim: **2026-12-11** (unless stated).
Rule: versions/licenses/MSRV/features below are only what the crates.io API
(UA `dabi-runtime-ui-probe/1.0`), the registry `Cargo.toml` after
`cargo fetch`, and docs.rs actually returned on that date; anything not
fetched is marked NOT VERIFIED. Probes **compiled and ran** in
`/tmp/opencode/ui-probe/` (`taffy-probe/`, `cosmic-probe/`; sources +
`Cargo.lock`s + `logs/` retained; `target/` dirs deleted after recording —
logs/probe trees ~600 MiB on the 7.6 GiB `/tmp` tmpfs). **No workspace code
was changed by this probe.** No installs were performed.

**Verdict: GO (conditional)** — taffy 0.16.1 computes the required
flex-row + absolute-badge and grid trees exactly (Probe A, §3); cosmic-text
0.19.0 shapes/wraps English and a mixed Hebrew+Latin+Arabic string with
per-script font fallback, correct BiDi levels, and **rasterizes glyphs via
`SwashCache::get_image`** (default `swash` feature, no separate rasterizer
needed — Probe B, §4, rasterization is VERIFIED, not blocked). Conditions:
a glyph-atlas-over-`dabi_render` design needs an alpha-blending sprite
variant (today's sprite pipeline is `REPLACE`, §5), text measuring must be
wired into taffy via `compute_layout_with_measure` (API present, integration
is first-slice work, §6), and the Tier-3 same-tier dependency question for
`dabi_ui → dabi_render` needs a subtier decision (ADR-0012). Pin
recommendation in `docs/adr/0012-runtime-ui.md`.

Scope anchors (read before probing):

- Spec §8 (master prompt line 291): "Retained UI layout, style/themes,
  localization, RTL, shaping, IME, focus/accessibility semantics, scalable
  HUDs, virtualized lists and debug overlays."
- Spec §4 line 127: "Editor: `egui` … Do not tie exported gameplay to
  editor dependencies. Runtime UI uses its own retained layout/rendering
  system; evaluate `taffy` and `cosmic-text` for layout and shaping."
- Spec §4 tier table (line 143): `dabi_ui` is Tier 3 (independent subsystem
  implementations), alongside `dabi_render`. `AGENTS.md`: a crate may depend
  only on earlier tiers; no same-tier deps unless split/re-tiered by ADR.
- ADR-0008 (`docs/adr/0008-editor-stack.md`, ACCEPTED): egui/egui-wgpu/
  egui-winit/`egui_dock` live **only** in the top-tier `dabi_editor` crate
  (`crates/dabi_editor/Cargo.toml` verified: egui deps are there, workspace
  pin `egui = "0.38.0"`, wgpu rolled back to `30.0.2`); exported gameplay
  must stay egui-free. Runtime UI must therefore not reuse egui.
- `crates/dabi_render/src/lib.rs` (verified): the sprite path a glyph atlas
  would reuse — `SpriteTexture::from_rgba8` (single-mip `Rgba8UnormSrgb`,
  `Linear`/`ClampToEdge`, exact-length CPU validation),
  `SpriteDraw { texture, mvp, tint, uv_rect }` with `uv_rect` =
  `[offset_x, offset_y, size_x, size_y]` in `0..=1` texture space for atlas
  sub-rects, `SpriteRenderer::draw_sprites`/`render_sprites` (one clear
  pass, caller order, `REPLACE` blending, one uniform buffer + bind group
  per draw in v1, shader-generated quad, no vertex buffers),
  `sprite_mvp(&Transform2)`, and `RenderedImage::{pixel,
  non_clear_pixel_count}` for offscreen pixel asserts. Workspace wgpu pin
  is `30.0.2` (root `Cargo.toml`).

Host re-checked 2026-12-11: `rustc/cargo 1.100.1`, Linux x86_64.
Fonts: `fc-list | wc -l` = **803** entries; `/usr/share/fonts/` contains
`Adwaita, encodings, gsfonts, inter, liberation, misc, noto, TTF`.
`fc-match sans` → `NotoSans-Regular.ttf: "Noto Sans"`. **No DejaVu present**
(grep of `fc-list` for `dejavu` returned nothing; `fc-match "Noto Sans"`
also resolves Noto Sans). Note this matters: cosmic-text's `FontSystem`
hardcodes `db.set_serif_family("DejaVu Serif")` as a default (registry
`src/font/system.rs:205-207`) — absent here, silently unused in this probe.

## 1. Census (crates.io API, UA `dabi-runtime-ui-probe/1.0`, 2026-12-11)

| Crate | Latest stable (date) | License (version object) | `rust_version` | Downloads | Role |
|---|---|---|---|---|---|
| `taffy` | **0.16.1** (2026-11-30) | MIT | 1.85 | 25,300,965 | Flexbox/Grid/Block layout (CSS). Primary layout candidate. |
| `cosmic-text` | **0.19.0** (2026-04-22) | MIT OR Apache-2.0 | 1.89 | 15,309,564 | Shaping (harfrust), font discovery (fontdb), layout, optional swash rasterization. Primary text candidate. |
| `fontdue` | 0.9.5 (2026-10-19) | MIT OR Apache-2.0 OR Zlib | none reported | 17,672,355 | Font parser + rasterizer only (no shaping/layout/bidi). Alt rasterizer (§6). |
| `swash` | 0.2.10 (2026-07-17) | Apache-2.0 OR MIT | none reported | 23,760,719 | Glyph scaling/rendering under cosmic-text (also standalone). |
| `unicode-bidi` | 0.3.18 (2024-12-16) | MIT OR Apache-2.0 | 1.47.0 | 636,456,669 | Unicode BiDi algorithm. **Already a cosmic-text dependency** (`hardcoded-data`, default-features off — §2); no separate adoption needed for RTL. |
| `icu_properties` | 2.4.0 (2026-10-22) | Unicode-3.0 | 1.88 | 890,862,266 | ICU4X Unicode data/properties. Not needed unless a localization slice adopts ICU (§6). |
| `icu_normalizer` | 2.4.0 (2026-10-22) | Unicode-3.0 | 1.88 | 877,659,151 | ICU4X normalization. Same note as above. |
| `imgui` | 0.12.0 (2024-05-05) | MIT OR Apache-2.0 | none reported | 1,048,795 | Dear ImGui Rust bindings over `imgui-sys` (existence only, per brief §5). |
| `imgui-sys` | 0.12.0 (2024-05-05) | MIT OR Apache-2.0 | none reported | — | "Raw FFI bindings to dear imgui" — C++ underneath; would need unsafe FFI surface in a `#![forbid(unsafe_code)]` crate's dependency (allowed transitively, but a build/native-code cost). Recorded, not probed. |

Correction to the brief's premise (evidence-backed): the brief said
"0.18-ish cosmic-text"; census returned **0.19.0** as latest stable.
Probes therefore pin **0.19.0** (the version actually compiled/ran).
Cross-check from the same API fetch: `cosmic-text 0.18.2` (2026-02-20)
has identical feature keys and near-identical deps (only `hashbrown
^0.17` vs `^0.16` differs in the optional `no_std` path; `unicode-bidi
^0.3.18`, `swash ^0.2.6` with `render+scale`, fontdb/harfrust/skrifa
requirements unchanged) — so the 0.19 findings (bundled bidi, swash
rasterization) are not new-in-0.19 surprises, but the pin is 0.19.0
because that is what ran.

All MSRVs above (taffy 1.85, cosmic-text 1.89, icu 1.88) are ≤ host
1.100.1 and ≤ workspace (`rust-version.workspace`; root pins wgpu
`30.0.2` — neither taffy nor cosmic-text depends on wgpu, so no
version-coupling trap like ADR-0008's egui↔wgpu).

### 1.1 Registry `Cargo.toml` facts (after `cargo fetch`)

Fetched into `~/.cargo/registry/src/index.crates.io-*/{taffy-0.16.1,
cosmic-text-0.19.0,fontdb-0.23.0}/Cargo.toml` (normalized registry file).

`taffy 0.16.1` features (verbatim): `default = [std, taffy_tree, flexbox,
flexbox_balance, grid, block_layout, float_layout, calc, content_size,
detailed_layout_info]`; `grid = [dep:smallvec]`; `taffy_tree =
[dep:slotmap, dep:rustc-hash]`; `parse`/`parse_faster` (cssparser) and
`serde` are opt-in and **off** in the probe. Normal deps in the resolved
default tree (`cargo tree`, `logs/taffy-tree.log`): `taffy → rustc-hash
2.1.4, slotmap 1.1.1, smallvec 1.16.6` — 12 locked packages total
(`Cargo.lock` in probe dir). Pure Rust; `slotmap` has a build-dependency
on `version_check` only. No C/`-sys` deps.

`cosmic-text 0.19.0` features (verbatim): `default = [std, swash,
fontconfig]`; `std = [fontdb/memmap, fontdb/std, harfrust/std,
linebender_resource_handle/std, skrifa/std, swash?/std, sys-locale,
unicode-bidi/std]`; `no_std = [hashbrown, dep:libm, skrifa/libm,
core_maths, swash?/libm]`; `vi = [modit, syntect, cosmic_undo_2]` (editor,
**off** in probe); `peniko`, `shape-run-cache`, `monospace_fallback`,
`warn_on_missing_glyphs` off. Key deps (registry `[dependencies.*]`):
`fontdb 0.23` (default-features off; `fontconfig` feature →
`fontdb/fontconfig`), `harfrust 0.5.0` (shaping, pure Rust),
`skrifa 0.40.0`, `unicode-bidi 0.3.18` with `features=["hardcoded-data"]`,
`unicode-linebreak 0.1.5`, `unicode-script 0.5.8`, `unicode-segmentation
1.12.0`, and optional `swash 0.2.6` with `features=["render","scale"]`,
`default-features=false` — enabled by the implicit `swash` feature in
`default`. Resolved tree (`logs/cosmic-tree.log`): 43 locked packages;
notable honest facts: (a) **two skrifa versions coexist** (`skrifa 0.40.0`
direct via cosmic-text, `skrifa 0.44.0` via swash 0.2.10; read-fonts
0.37/0.41 likewise) — compiles fine, costs some binary size, revisit if
swash/cosmic align; (b) the `fontconfig` feature is fontdb's **pure-Rust**
`fontconfig-parser` (roxmltree XML parsing) on
`cfg(all(unix, not(macos, android)))` with `load_no_fontconfig()` fallback
(fontdb registry `src/lib.rs:463-532`) — **no libfontconfig C linkage**
in the tree; only `libc` appears via `memmap2`; (c) shaping is harfrust
(pure Rust), not system HarfBuzz.

### 1.2 docs.rs facts (fetched 2026-12-11)

- `https://docs.rs/taffy/0.16.1/taffy/` — crate page: implements Flexbox,
  Grid, Block; high-level `TaffyTree` (`new_leaf`, `new_with_children`,
  `compute_layout(node, Size<AvailableSpace>)`, `layout(node)`) plus
  low-level trait API; `compute_layout_with_measure` takes a measure
  closure (the documented text-integration shape, example `measure.rs`).
  `TaffyTree` page confirmed signatures:
  `compute_layout(&mut self, node: NodeId, available_space:
  Size<AvailableSpace>) -> Result<(), TaffyError>` and
  `layout(&self, node) -> TaffyResult<&Layout>`; `Layout.location:
  Point<f32>` (relative to parent), `Layout.size: Size<f32>`.
  Rounding is **enabled by default** (`enable_rounding` /
  `disable_rounding` exist).
- `https://docs.rs/cosmic-text/0.19.0/cosmic_text/` — crate docs verbatim:
  "Shaping utilizes harfrust, font discovery utilizes fontdb, and the
  rasterization is optional and utilizes swash." Doc example shows the
  exact probe-B flow: `FontSystem::new()` → `SwashCache::new()` →
  `Buffer::new(&mut font_system, Metrics)` → `buffer.borrow_with(...)` →
  `set_size`/`set_text(..., Shaping::Advanced, ...)` → `layout_runs()` →
  `buffer.draw(&mut swash_cache, color, |x,y,w,h,color| ...)`.
  `SwashCache` page: `get_image(&mut self, font_system: &mut FontSystem,
  cache_key: CacheKey) -> &Option<SwashImage>`, `get_image_uncached`,
  `get_outline_commands(_uncached)`, `with_pixels`. `SwashImage` fields
  (registry `src/swash.rs`): `placement { left, top, width, height }`,
  `data`, `content: Content::{Mask, Color, SubpixelMask}` (re-exported
  as `SwashContent`).
- Rasterization API search evidence (registry source grep, per brief):
  there is **no** feature literally named `rasterizer` in 0.19.0; the
  rasterizer is the implicit **`swash`** feature (in `default`), gating
  `src/swash.rs` (`#[cfg(feature = "swash")] pub use self::swash::*;`
  `lib.rs:136-139`). `grep rasterize|swash src/lib.rs` hits only that
  gating + doc text; the glyph→image path is
  `LayoutGlyph::physical((x,y), scale) -> PhysicalGlyph { cache_key, x, y }`
  (registry `src/layout.rs:88-107`) → `SwashCache::get_image(font_system,
  cache_key)` → `SwashImage`. Probe B exercised exactly this (§4), so
  rasterization is VERIFIED (not BLOCKED-for-raster).

## 2. Probe A — taffy layout (`/tmp/opencode/ui-probe/taffy-probe/`)

Deps: `taffy = "=0.16.1"` (defaults). Tree 1: root row-flex 800×600,
sidebar fixed 200px (`flex_shrink: 0`), main `flex_grow: 1`, badge
`position: Absolute` at `inset {left: 736, top: 8}` size 48×24, root
`position: Relative` (containing block); `compute_layout` with
`AvailableSpace::Definite(800×600)`. Tree 2 (optional grid case, included):
cols `[250, 1fr, 250]`, rows `[150, 1fr, 150]` (registry example
`grid_holy_grail.rs` shape). Build+run: `Finished dev profile in 3.01s`,
exit 0, total elapsed 3.05 s (`logs/taffy-run.log`). Verbatim output:

```text
--- Probe A tree1: row flex 800x600, sidebar 200 fixed, main flex-grow, badge absolute ---
root: location=(0.0, 0.0) size=(800.0 x 600.0) order=0
sidebar: location=(0.0, 0.0) size=(200.0 x 600.0) order=0
main: location=(200.0, 0.0) size=(600.0 x 600.0) order=1
badge: location=(736.0, 8.0) size=(48.0 x 24.0) order=2
main.width == 600 ? true (actual 600.0)
ASSERT main.width==600: PASS
--- Probe A tree2: grid 800x600 cols [250,1fr,250] rows [150,1fr,150] ---
grid_root: location=(0.0, 0.0) size=(800.0 x 600.0) order=0
header: location=(0.0, 0.0) size=(800.0 x 150.0) order=0
left: location=(0.0, 150.0) size=(250.0 x 300.0) order=1
content: location=(250.0, 150.0) size=(300.0 x 300.0) order=2
right: location=(550.0, 150.0) size=(250.0 x 300.0) order=3
footer: location=(0.0, 450.0) size=(800.0 x 150.0) order=4
grid content.width==300 ? true (actual 300.0) ; content.height==300 ? true (actual 300.0)
ASSERT grid content 300x300: PASS
```

Reading: flex distribution (main = 800−200 = 600 at x=200) and absolute
positioning (badge out-of-flow at its inset, order after in-flow siblings)
both correct; grid `1fr` tracks resolve to 300×300 at (250,150) as
expected. API notes for the slice: in 0.16 the field is `inset:
Rect<LengthPercentageAuto>` (older tutorials' `position.top/left` fields
do not exist — registry `src/style/mod.rs:746-749`); locations are
parent-relative; rounding on by default gives integral pixels here.

## 3. Probe B — cosmic-text shaping + fonts + raster (`/tmp/opencode/ui-probe/cosmic-probe/`)

Deps: `cosmic-text = "=0.19.0"` (defaults: `std`, `swash`,
`fontconfig`). Code follows the crate doc example (§1.2): `FontSystem::
new()` (loads system fonts via fontdb `load_system_fonts()` under `std`),
`Metrics::new(24.0, 30.0)`, `buffer.set_size(Some(400.0), Some(200.0))`
(word-wrap default `Wrap::WordOrGlyph`), `Shaping::Advanced`, then
`layout_runs()`; first glyph taken to `PhysicalGlyph` →
`SwashCache::get_image`. Build `Finished in 12.52s`, exit 0, total elapsed
12.66 s incl. compile (`logs/cosmic-run.log`; one dead-code warning in the
probe struct only).

Font loading (verbatim head):

```text
font faces loaded: db.len()=731
locale=en-US
first 5 fontdb faces:
  face[0] id=ID(InnerId(1v1)) family=Adwaita Mono [English (United States)] style=Normal weight=Weight(700)
  ...
  face[4] id=ID(InnerId(5v1)) family=Adwaita Sans [English (United States)] style=Italic weight=Weight(400)
distinct first-families count=249
family present "Noto Sans": true
family present "DejaVu Sans": false
family present "Liberation Sans": true
family present "Inter": true
family present "Noto Sans Hebrew": true
family present "Noto Sans Arabic": true
family present "Noto Serif": true
```

(fontdb loaded 731 faces vs `fc-list`'s 803 lines — different counting;
249 distinct families. `FontSystem::new()` cost was **not** separately
timed in this probe — crate docs warn it "can take up to a second" in
release, ~10× in debug; call once per application.)

HUD string `"Dabi Engine — HUD ready!"` at 24px, width 400 (verbatim
summary; full per-glyph log in `logs/cosmic-run.log`):

```text
lines=1
run[0] line_i=0 rtl=false line_w=301.13 glyph_count=24
max_line_width=301.13
total_glyphs=24
```
All 24 glyphs resolved to **Noto Sans**, level 0, x advancing 0.00 →
294.67 (e.g. `D x=0.00 w=17.52`, `— x=141.91 w=24.00`), no wrapping
(301.13 ≤ 400).

Mixed-direction string `"שלום Dabi مرحبا"` (Hebrew + Latin + Arabic) at
24px, width 400 (verbatim):

```text
lines=1
run[0] line_i=0 rtl=true line_w=168.36 glyph_count=16
  glyph cluster="ש" x=382.48 w=17.52 level=1 font="Noto Sans Hebrew"
  glyph cluster="ל" x=369.95 w=12.53 level=1 font="Noto Sans Hebrew"
  glyph cluster="ו" x=362.97 w=6.98 level=1 font="Noto Sans Hebrew"
  glyph cluster="ם" x=346.55 w=16.42 level=1 font="Noto Sans Hebrew"
  glyph cluster=" " x=340.31 w=6.24 level=1 font="Noto Sans"
  glyph cluster="i" x=334.12 w=6.19 level=2 font="Noto Sans"
  glyph cluster="b" x=319.36 w=14.76 level=2 font="Noto Sans"
  glyph cluster="a" x=305.90 w=13.46 level=2 font="Noto Sans"
  glyph cluster="D" x=288.38 w=17.52 level=2 font="Noto Sans"
  glyph cluster=" " x=282.14 w=6.24 level=1 font="Noto Sans"
  glyph cluster="م" x=269.54 w=12.60 level=1 font="Noto Sans Arabic"
  glyph cluster="ر" x=260.99 w=8.54 level=1 font="Noto Sans Arabic"
  glyph cluster="ح" x=246.86 w=14.14 level=1 font="Noto Sans Arabic"
  glyph cluster="ب" x=238.62 w=8.23 level=1 font="Noto Sans Arabic"
  glyph cluster="ب" x=238.62 w=0.00 level=1 font="Noto Sans Arabic"
  glyph cluster="ا" x=231.64 w=6.98 level=1 font="Noto Sans Arabic"
max_line_width=168.36
total_glyphs=16
mixed-direction glyph font families used: {"Noto Sans", "Noto Sans Arabic", "Noto Sans Hebrew"}
```

Reading, honestly: the run is correctly flagged `rtl=true` (paragraph RTL),
visual order is reversed (x decreases 382.48 → 231.64 within the 400px
buffer; line width 168.36 anchored to the right edge), BiDi levels are
right (Hebrew/Arabic level 1, embedded Latin level 2), and **font fallback
picked per-script faces** (Noto Sans Hebrew / Noto Sans / Noto Sans Arabic)
without being asked — that is cosmic-text's bundled `unicode-bidi` +
fontdb fallback doing the work; no `icu_*` needed. One observed shaping
artifact to note for the slice: Arabic `ب` appears twice, the second with
`w=0.00` at the same x (a zero-width cluster — harmless for layout width,
needs care when emitting atlas quads: skip zero-size placements).

Rasterization of the first HUD glyph (`D`, glyph_id 39, bins Zero/Zero)
and of the mixed string's first glyph (x_bin=Two) — verbatim:

```text
RASTER first HUD glyph: content=Mask placement.left=2 top=17 width=15 height=17 data_len=255 nonzero_bytes=136 max_byte=255
RASTER VERDICT: SwashCache::get_image returned Some image
RASTER mixed first glyph: content=Mask placement 15x14 left=2 top=14 data_len=210 nonzero=132
```

`content=Mask` = single-channel alpha mask (255 = 15×17 bytes, 136
non-zero, max 255) — exactly what an atlas page wants (§5). **Rasterization
verdict: VERIFIED** via `SwashCache::get_image` under default features;
`Buffer::draw` (per-pixel callback) also exists but the direct
`get_image` path is the atlas-shaped one. No pixel image was rendered in
this probe (mask bytes inspected, not displayed) — visual correctness of
shaped Arabic joining/kerning beyond glyph order/levels/widths is NOT
VERIFIED here.

Subpixel fact for atlas keying: `CacheKey` includes `x_bin`/`y_bin:
SubpixelBin` with **4 bins per axis** (quarter-pixel: Zero/One/Two/Three =
0.0/0.25/0.5/0.75; registry `src/glyph_cache.rs:65-106`), and
`LayoutGlyph::physical` quantizes positions into (int, bin) via
`CacheKey::new`. Keying an atlas by the full `CacheKey` therefore allows
up to 16 raster variants per glyph (4× × 4y); snapping positions to whole
pixels before `physical()` collapses to 1 variant/glyph at the cost of
≤0.5px positional jitter. Y is hint-truncated in `physical()` regardless
(`src/layout.rs:99`). Probe observed both: HUD first glyph bins
Zero/Zero, mixed first glyph x_bin=Two.

## 4. wgpu glyph-atlas path (design sketch only — rendering not probed)

Reuse `dabi_render`'s existing sprite pipeline (verified surface in the
scope anchors above):

- **Atlas page**: CPU-side RGBA8 image, e.g. 1024×1024 (= 4 MiB), shelf/
  skyline-packed. For each needed glyph: `SwashCache::get_image` →
  `SwashImage { placement, data, content }`; `Mask` content becomes
  white RGB with alpha = mask byte; `Color` content (emoji/COLR) copies
  RGBA verbatim. Pack with 1px padding (linear filtering bleeds at edges).
  Upload whole pages (or dirty rects — `SpriteTexture::from_rgba8` takes
  a full tight-packed image today; partial `queue.write_texture` updates
  would need a small new API in `dabi_render`) as `SpriteTexture`.
- **Draw**: one `SpriteDraw` per glyph — `texture` = atlas page,
  `uv_rect` = `[x/1024, y/1024, w/1024, h/1024]` (the exact atlas-sub-rect
  use `uv_rect` was built for), `mvp` = `projection * sprite_mvp(...)`
  positioning the unit quad at `(glyph_x + placement.left, baseline −
  placement.top)` scaled to `placement.width × height`, `tint` = text
  color. Batch via `draw_sprites`/`render_sprites` in painter order.
- **Cache key**: cosmic-text `CacheKey` verbatim — `(font_id, glyph_id,
  font_size_bits, x_bin, y_bin, font_weight, flags)` — mapped to atlas
  rects; page eviction/versioning is slice-2+ work.
- **Blocker in today's pipeline (must fix in/before slice 1):** the sprite
  pipeline uses `BlendState::REPLACE` (crate docs + `create_sprite_
  pipeline_from`). With `REPLACE`, a mask glyph quad *overwrites* the
  background with (white×tint, mask×tint.a) — text over any non-clear
  background renders as white boxes with varying alpha channel, not
  blended text. Slice 1 therefore needs an additive `dabi_render` change:
  an alpha-blended sprite pipeline variant (all existing `REPLACE`
  behavior byte-identical by default; existing sprite tests/goldens are
  the regression gate). Note the sRGB fact already documented in
  `dabi_render`: tint multiplies in linear space (0.5 → ~0.735 sRGB), so
  mask→RGBA conversion must be done in the same space the shader expects.
- **Per-draw cost today**: one uniform-buffer upload + bind group per
  glyph draw. Fine for a HUD slice; a real text batcher (instancing /
  one uniform array) is later optimization, recorded honestly.
- **Subpixel tradeoff (from §3 evidence)**: key by full `CacheKey`
  (≤16 variants/glyph, correct fractional placement) vs snap-to-pixel
  (1 variant/glyph, jitter ≤0.5px, simpler atlas). Recommendation:
  start with full-`CacheKey` keying (correctness first, cosmic-text
  already quantizes for you), measure atlas occupancy in the slice-1
  test, revisit snapping only with numbers. Keep cosmic `Hinting`
  default (Disabled): the registry docs warn Enabled hinting makes
  layout resolution-dependent.

## 5. Alternatives considered (evidence from §1–§3)

- **`fontdue` 0.9.5 as rasterizer instead of swash**: exists, MIT OR
  Apache-2.0 OR Zlib, no reported MSRV, rasterizes via `ttf-parser`
  (deps fetched: `ttf-parser ^0.25` + optional hashbrown/rayon). It does
  **no shaping, layout, wrapping or BiDi** — adopting it would mean
  writing our own shaper on top, strictly more work than cosmic-text's
  bundled harfrust+swash. Rejected as primary; kept as fallback if
  cosmic-text's rasterization ever regresses.
- **Custom layout engine**: rejected — taffy 0.16.1 exists, is MIT,
  MSRV 1.85, pure Rust, 12-package default tree, and Probe A passes the
  exact flex/grid/absolute shapes a HUD needs. Writing our own CSS-faithful
  flex/grid is indefensible spend.
- **`egui` for runtime UI too**: rejected — ADR-0008 already confines egui
  to the Tier-6 editor crate; spec §4 line 127 forbids tying exported
  gameplay to editor deps. Beyond hygiene: egui is immediate-mode (full
  redraw/tessellation each frame; retained HUD state, focus semantics and
  virtualized lists in spec §8 fit a retained tree poorly), its text
  stack is egui's own (no promise of the BiDi/shaping behavior Probe B
  demonstrated), and ADR-0008 documents the wgpu-major coupling tax
  (egui-wgpu tracks wgpu majors 1:1) that runtime exports should not pay.
- **Dear ImGui (`imgui` 0.12.0)**: exists (census §1; MIT OR Apache-2.0,
  2024-05-05, over `imgui-sys` FFI). Not probed beyond existence (per
  brief). Immediate-mode C++ UI is the wrong shape for retained,
  localized, RTL-capable game HUDs, and adds a native build leg; recorded
  as evaluated-and-set-aside, revisit only if a debug-overlay-only need
  appears.
- **`icu_*` for RTL/plurals now**: rejected for slice 1 — cosmic-text
  already bundles `unicode-bidi 0.3.18` (Probe B levels/ordering prove
  it). ICU4X (Unicode-3.0, MSRV 1.88) becomes relevant only for the
  deferred localization slice (plurals, formatting, collation), where it
  should be probed on its own evidence (Phase 5b, ADR-0012).

## 6. What is NOT VERIFIED (honest list)

- **IME** (composition, candidate windows, platform IME APIs): not probed,
  no API surface examined. Spec §8 requires it; it is slice-3+ work
  against `dabi_input`/platform, not cosmic-text (cosmic has an `Editor`
  but no OS IME).
- **Accessibility semantics / screen readers**: not probed. Neither taffy
  nor cosmic-text provides an accessibility tree; semantics must be
  designed in `dabi_ui` (roles/labels/focus order) and bridged per
  platform. Focus/keyboard navigation likewise designed, not probed.
- **Localization**: string IDs, catalogs, plural/gender rules, date/number
  formatting: not probed. Probe B shows *shaping* of RTL text, which is
  necessary but not sufficient for localized UI. Deferred to Phase 5b.
- **Visual rendering of text through wgpu**: atlas packing + sprite draws
  are a design sketch (§4) — no atlas was packed and no glyph quad drawn
  in this probe. Mask *bytes* were verified; pixels on screen were not.
  The `REPLACE`-blend blocker (§4) is real and must land first.
- **Text-in-taffy integration**: `compute_layout_with_measure` exists
  (docs.rs + registry example), and cosmic-text widths are verified, but
  the measure-closure wiring (available-width → wrapped height) was not
  compiled in this probe; it is an explicit slice-1 obligation.
- **Font fallback beyond the probe string**: fallback was verified for
  Latin/Hebrew/Arabic in one mixed string on this host's font set
  (Noto families). Emoji color fonts, CJK, combining-mark-heavy scripts,
  missing-glyph (.notdef) rendering, and fallback on hosts *without* Noto
  Sans are NOT VERIFIED. Exported games also cannot rely on host fonts at
  all — shipped fonts must be bundled assets loaded via
  `FontSystem::new_with_fonts` / `db_mut().load_font_data` (API exists in
  registry `src/font/system.rs:196,291`; not exercised here).
- **Platforms beyond Linux x86_64**: fontconfig feature is inert on
  macOS/Android/Windows per fontdb's target-gated deps (§1.1); wasm/web
  build of cosmic-text (feature `wasm-web`, sys-locale/js) not probed.
  `FontSystem::new()` system-font loading is a desktop-native path.
- **Performance**: no layout/raster timings measured (compile times only:
  taffy probe 3.01 s, cosmic probe 12.52 s, both debug, this host).
  `FontSystem::new()` one-time cost and per-glyph atlas growth are
  slice-1 measurements to take, not numbers to claim now.
- **taffy/cosmic-text API stability**: taffy Style fields changed between
  tutorial eras (`inset` vs `top/left`, §2); cosmic-text is pre-1.0
  (0.19). Pins are exact (`=`) for this reason; upgrade = re-probe.

## 7. Recommendation (detail in ADR-0012)

Adopt **taffy `=0.16.1`** (defaults) as the hidden layout backend and
**cosmic-text `=0.19.0`** (defaults: `std` + `swash` + `fontconfig`) for
shaping/layout/rasterization, behind a new Tier-3 `dabi_ui` crate with our
own retained widget types (§8 of ADR-0012), glyph atlas rendered through
`dabi_render` sprite draws after a minimal alpha-blend sprite variant
lands there. First slice: layout + shaping + atlas cache + offscreen
"HUD" pixel test — no interactivity. Localization (string IDs + plural
handling) is Phase 5b; IME/focus/a11y/virtualized lists are later slices
against `dabi_input`, each with its own evidence bar.
