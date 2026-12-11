# Performance Baselines — Dabi Engine

Budgets are engineering targets from spec §12.1, NOT achieved claims. A number
below is evidence only for the exact machine/command/mode recorded.

## 2026-12-11 — ECS integrate 100k (QUICK mode, lead-verified)

- Machine: Linux x86_64 Arch, kernel 7.3.6-arch1-1, 16 cores, 15 GiB RAM (AMD host, see PROGRESS.md audit)
- Toolchain: rustc/cargo 1.100.1 stable, release profile (lto=thin, codegen-units=1)
- Command: `cargo bench -p dabi_ecs --bench ecs_transform_velocity -- --quick`
- Setup (outside timed region): 100,000 entities, each `Transform{translation}` + `Velocity`, via public ECS API only
- **QUICK mode caveat:** Criterion `--quick` reduces sampling. This is a measured indication, NOT a formal baseline.

| Benchmark | Measured (this run) | Note |
|---|---|---|
| `integrate_100k` | ~538 µs ([537.26, 540.55] µs CI range) | transform += velocity*dt over 100k entities; spec budget line <1 ms — indicated, not formally verified |
| `spawn_despawn_churn_1k` | ~343 µs | 1k spawn + 2 inserts + 1k despawn per iteration |

Agent run same day: integrate_100k mean 519.52 µs (consistent magnitude).

## Formal baseline protocol (PLANNED, spec §12.1)

Full protocol (named reference machine, warm-up, duration, sample count,
percentiles, artifacts) to be recorded here before any budget is claimed VERIFIED.
