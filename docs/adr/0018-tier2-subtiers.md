# ADR 0018 — Tier-2 ordered subtiers (2a/2b): sanction `dabi_scene_types` → `dabi_asset_types` and `dabi_ai_protocol` → `dabi_commands`

Status: **ACCEPTED** (2026-12-12, Accepted-by-precedent of ADR-0012: this
ADR only names the ordering of edges already in the tree, verified
2026-12-12 against the live manifests; it authorizes no new dependency.
Lead review at integration may amend.)
Scope/gates: spec §4 dependency DAG and the `ARCHITECTURE.md` rule
(lines 10–11): "**a crate may depend only on earlier tiers.** No same-tier
dependencies unless the crates are split/re-tiered with an ADR."
Precedent: ADR-0012 Decision 1 (`dabi_ui` as ordered Tier-3 subtier "3b"
after `dabi_render` 3a, ACCEPTED).
Wire/model refs: `crates/dabi_asset_types/Cargo.toml`,
`crates/dabi_render_graph/Cargo.toml`, `crates/dabi_scene_types/Cargo.toml`,
`crates/dabi_commands/Cargo.toml`, `crates/dabi_ai_protocol/Cargo.toml`,
`crates/dabi_ui/Cargo.toml` (precedent edge).

## Context

- **Two Tier-2 same-tier edges exist in the tree with no ADR subtier.**
  The 2026-12-12 `ARCHITECTURE.md` refresh recorded them as known DAG
  deviations († note, since replaced by a pointer to this ADR):
  `dabi_scene_types` → `dabi_asset_types` and
  `dabi_ai_protocol` → `dabi_commands`. Both edges are load-bearing
  contract composition, not accidental coupling: the scene schema is
  built on the canonical asset types, and the AI tool specs are, per its
  own crate description, "permissioned specs over commands".
- **The rule's escape hatch is re-tiering with an ADR, and ADR-0012
  already used it.** ADR-0012 Decision 1 placed `dabi_ui` at Tier 3b
  after `dabi_render` (3a) so the Tier-3→Tier-3 sprite edge is legal,
  noting spec §4's own escape hatch (explicit re-tiering with ADR; Tier 4
  is likewise split into ordered subtiers). Tier 2 needs the same
  treatment, generalized here.
- **Evidence (2026-12-12, live tree).** For every Tier-2 crate plus the
  `dabi_ui` precedent: `cargo tree -p <crate> --edges normal --prefix none
  --offline` (full closure) and `--depth 1` (direct deps), cross-checked
  against each `crates/<name>/Cargo.toml` `[dependencies]` section. The
  full Tier-2 internal edge list is exactly two edges (Compliance proof
  below); the graph is acyclic, so an ordered subtier assignment exists.
  No Tier-2 crate depends on any Tier 3+ crate, and no Tier-1 crate
  depends on Tier 2.

## Decision

### 1. Tier 2 is split into ordered subtiers 2a (leaves) and 2b (composites)

A crate in a higher subtier may depend on crates in lower subtiers of the
same numbered tier; a same-subtier dependency, and any dependency from a
lower subtier on a higher one, remains forbidden. Two subtiers are
necessary (each flagged edge spans them) and sufficient (the internal
graph is acyclic — see Compliance proof); no 2c is created.

| Subtier | Crate | Placement rationale |
|---|---|---|
| 2a | `dabi_asset_types` | Canonical asset data contracts; leaf (only external `serde`). Foundational types that `dabi_scene_types` composes over — must sit lowest so the composite can build on it. |
| 2a | `dabi_render_graph` | Render-graph seed (pass/resource declarations, ordering); leaf (only external `thiserror`). No Tier-2 dependency in either direction today, so it takes the least-committal placement with the data-contract leaves; any future Tier-2 edge to/from it must declare its subtier consequence (Revisit triggers). |
| 2a | `dabi_commands` | Command/transaction contracts (registry + journal); leaf (only external `thiserror`). `dabi_ai_protocol`'s specs are defined over this registry — it must sit below its consumer. |
| 2b | `dabi_scene_types` | Versioned `.dabiscene` schema; directly depends on `dabi_asset_types` (2a). Composite contract over the 2a canonical types. |
| 2b | `dabi_ai_protocol` | AI tool contracts; directly depends on `dabi_commands` (2a). Composite contract over the 2a transaction registry. (Its optional `provider-ureq` feature pulls only external `ureq`.) |

### 2. Rule interpretation (generalizes ADR-0012)

- "Earlier tiers" in `ARCHITECTURE.md` / `AGENTS.md` includes an **earlier
  ordered subtier within the same numbered tier where an ADR publishes
  the ordering** (Tier 2: this ADR; Tier 3: ADR-0012's 3a/3b). A subtier
  counts as ordering for the DAG rule; the major tier alone does not
  license same-subtier edges.
- **Future Tier-2 crates must declare a subtier** (in the ADR/slice that
  creates the crate and in the `ARCHITECTURE.md` tier table) before
  landing any edge to another Tier-2 crate: no Tier-2 deps → 2a; deps
  only on 2a → 2b; deps on 2b → a new subtier (2c) or a redesign, via a
  new ADR. The planned `xtask check-architecture` (spec §4,
  `ARCHITECTURE.md`) must encode this 2a/2b map alongside ADR-0012's
  3a/3b when it lands.
- This ADR authorizes **no new edge**: it declaratively names the
  ordering of the two edges already in the tree. Any *additional*
  Tier-2-internal edge needs its own compliance against this assignment
  (strictly upward) or a new ADR.

## Compliance proof (verified 2026-12-12)

Direct normal `dabi_*` dependencies per Tier-2 crate (`Cargo.toml`
`[dependencies]`; `cargo tree --depth 1` agrees; full-closure
`cargo tree --edges normal --prefix none` contains no other internal
crate). Every Tier-2 internal edge, and its subtier check:

| Edge (dependent → dependency) | Subtiers | Strictly upward? |
|---|---|---|
| `dabi_scene_types` → `dabi_asset_types` | 2b → 2a | PASS (2a < 2b) |
| `dabi_ai_protocol` → `dabi_commands` | 2b → 2a | PASS (2a < 2b) |

Exhaustiveness and cross-tier checks (scripted assertion over all
`crates/*/Cargo.toml` direct normal deps — `[dependencies]` plus
`[target.*.dependencies]`, dev-deps excluded — re-run PASS 2026-12-12):

- Tier-2 internal edge list is exactly the two edges above (count = 2);
  `dabi_asset_types`, `dabi_render_graph`, `dabi_commands` have no direct
  `dabi_*` normal deps. The Tier-2 internal graph is acyclic
  (Kahn: 5/5 visited), so the assignment is well-defined.
- No Tier-2 → Tier-3+ edge (a real violation no subtier split could
  fix): none. No Tier-1 → Tier-2+ edge: none (Tier-1 crates have no
  direct `dabi_*` normal deps).
- Inbound edges from higher major tiers remain legal under any 2a/2b
  split (14 edges): `dabi_anim`, `dabi_import`, `dabi_render` (Tier 3) →
  `dabi_asset_types`; `dabi_scene`, `dabi_cook` (Tier 4) →
  `dabi_asset_types` / `dabi_scene_types`; `dabi_cli`, `dabi_editor`,
  `dabi_runtime` (Tier 6) → `dabi_asset_types`, `dabi_scene_types`,
  `dabi_commands`, `dabi_ai_protocol` as applicable.
- Precedent intact: `dabi_ui` (3b) direct deps are `dabi_render` (3a,
  ADR-0012) and `dabi_math` (Tier 0); its `dabi_platform` edge is
  dev-only. Modulo ADR-0012 and this ADR, every direct internal edge among
  `crates/` is strictly downward by tier/subtier.

## Alternatives considered

- **Re-tier the two composite crates to Tier 3 — REJECTED.** Graph-legal
  for today's consumers, but both crates are stable data/transaction/
  provider *contracts* (Tier 2's stated responsibility in
  `ARCHITECTURE.md`), not subsystem implementations; moving them up
  misstates the layering and invites implementation-tier dependencies
  into contract consumers.
- **Remove/invert the edges (inline or copy types) — REJECTED.** The
  scene schema must share the canonical asset types and the AI specs
  must share the command registry; duplication or inversion breaks the
  single-contract property Tier 2 exists to provide.
- **Three subtiers (2a/2b/2c) — REJECTED as unnecessary.** Two edges,
  acyclic, leaves below composites: the minimal assignment is 2a/2b.
- **Leave as permanently documented deviations — REJECTED.** The rule
  text permits same-tier edges only via split/re-tier with an ADR; an
  indefinite exception note is exactly what ADR-0012's precedent closed
  for Tier 3.

## Consequences and risks

- `ARCHITECTURE.md`: the Tier-2 table row is split into 2a/2b rows and
  the "known DAG deviations" note is replaced by a pointer to this ADR;
  no other cell changes.
- `AGENTS.md` is **not** edited by this slice (lead-owned policy). Its
  DAG section defers to `ARCHITECTURE.md` and enumerates only Tiers 0–1,
  so it does not contradict this split; adding the subtier clause to its
  tier-rule sentence is a lead follow-up (below).
- Crate `description` fields still read "(Tier 2)" — accurate at major-tier
  granularity. Tagging descriptions with subtiers (as `dabi_ui`'s already
  reads "(Tier 3b)") is a manifest follow-up, out of this docs slice.
- No code, manifest dependency, or build behaviour changes: this ADR is
  declarative over the existing tree.

## Follow-ups

- Lead: integration review of this ADR; optionally add the ordered-subtier
  clause to the `AGENTS.md` tier rule and record this slice in the
  `PROGRESS.md` ledger (both outside this slice's file scope).
- When the planned `xtask check-architecture` lands, encode the 2a/2b map
  from Decision 1 (and ADR-0012's 3a/3b).

## Revisit triggers

- A new Tier-2-internal edge that is same-subtier, downward-in-subtier,
  or part of a cycle: requires re-tiering/splitting via a new ADR before
  it lands — never a silent manifest edit.
- `dabi_render_graph` gains a Tier-2 dependency (or another Tier-2 crate
  gains a dependency on it): re-evaluate its 2a placement under Decision 2.
- A future Tier-2 crate needs deps on a 2b crate: open a 2c subtier (or
  redesign) by ADR.
