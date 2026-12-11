# asset_gallery sample

Tier-6 application binary proving the Phase 1 end-to-end path:
real `.glb` bytes → `dabi_import` → canonical mesh → bounds-fit MVP →
`dabi_render` offscreen render → PPM.

```sh
# from workspace root: renders fixtures/glb/Box.glb (Khronos Box, CC-BY-4.0)
cargo run -p asset_gallery
cargo run -p asset_gallery -- path/to/model.glb /tmp/out.ppm
```

Output PPMs written by this sample are committed as golden baselines under
`fixtures/golden/` (see its MANIFEST.md). The sample uses only public engine
APIs — if it needs a private workaround, that is an engine bug to fix, not
sample-local hacking (spec §13).
