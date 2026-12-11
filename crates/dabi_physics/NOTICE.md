# Third-party notices — dabi_physics

Original `dabi_physics` code is dual-licensed MIT OR Apache-2.0 like
the rest of the engine. The facade wraps Rapier, whose dependency
chain is Apache-2.0-only (recorded per ADR-0009 Decision 6); the
license texts ship with each crate's registry source.

Transitive crates pulled in by the exact pin
`rapier3d = "=0.36.1"` (features = `enhanced-determinism`), as
resolved for the Phase-4 probe (`docs/research/rapier-physics-probe.md`):

- `rapier3d 0.36.1` — Apache-2.0
- `parry3d 0.31.1` — Apache-2.0
- `nalgebra 0.35.0` — Apache-2.0
- `glamx 0.3.1` (pulls `glam 0.33.12`, distinct from this workspace's
  `glam 0.34.3`; the facade converts between them component-wise) — Apache-2.0
- `simba 0.10.2` — Apache-2.0
- `wide 1.7.1` — Apache-2.0 OR MIT

No copyleft components. If licensing policy or the Rapier pin ever
changes, this file must be regenerated from
`cargo tree -p dabi_physics` output.
