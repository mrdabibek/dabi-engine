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

Tolerance (per protocol proposal): clear/background pixels exact; object pixels
tolerance TBD per-backend (this baseline is Vulkan/NVIDIA only so far).
