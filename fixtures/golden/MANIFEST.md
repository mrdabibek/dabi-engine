# Golden render fixtures

Protocol: `docs/research/golden-render-protocol.md`. Baselines are NEVER
regenerated merely to make a regression pass — compare, review the visual
diff, and record the reason for any intentional change here.

| File | Scene | Size | Adapter | Backend | Toolchain | Date |
|---|---|---|---|---|---|---|
| `triangle_identity_256.ppm` | Synthetic single triangle, identity MVP, white base, WGSL lambert-lite (`dabi_render` probe) | 256×256 P6 | NVIDIA GeForce RTX 3070 Laptop GPU | vulkan | rustc 1.100.1, wgpu 31.0.1 | 2026-12-11 |

Verification at creation (lead run): header `P6 256 256 255`, body 196608 B,
exactly 2 distinct RGB colours; corner/clear `(63,97,153)`, center
`(206,206,206)`, non-clear pixels 20808. SHA-256 recorded in git history via
the commit adding this file; recompute with `sha256sum` to verify integrity.

| `box_headless_256.ppm` | REAL imported mesh: Khronos Box.glb (CC-BY-4.0, `fixtures/glb/`) via `dabi_import` → bounds-fit MVP → `dabi_render` (`samples/asset_gallery`) | 256×256 P6 | NVIDIA GeForce RTX 3070 Laptop GPU | vulkan | rustc 1.100.1, wgpu 31.0.1 | 2026-12-11 |

Box verification at creation (lead run): import meshes=1 vertices=24
triangles=12, material base `[0.8,0,0,1]`; PPM exactly 4 distinct colours
(clear `(63,97,153)` 12987 px + three red lambert face shades
`(124,0,0)`/`(136,0,0)`/`(200,0,0)`), non-clear 52549 px, centre `(124,0,0)`.
Known caveat: glTF node `matrix` transform is not applied by the Phase-1
importer (diagnostic printed) — mesh rendered in local space, bounds-fitted.

Tolerance (per protocol proposal): clear/background pixels exact; object pixels
tolerance TBD per-backend (this baseline is Vulkan/NVIDIA only so far).
