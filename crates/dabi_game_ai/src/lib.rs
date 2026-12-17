//! Dabi Engine game AI (Tier 3): deterministic grid and polygon-navmesh
//! pathfinding, steering behaviours, perception, and behaviour trees over
//! plain data.
//!
//! # Scope (v1)
//!
//! * Grid A* over a plain blocked-cell grid ([`GridNav`]): 4-connected
//!   with a Manhattan heuristic ([`GridNav::find_path`]), plus the additive
//!   8-connected variant with `1` / `√2` step costs, an octile heuristic,
//!   and a corner-cutting rule matching the line-of-sight corner rule
//!   ([`GridNav::find_path_diag`]); reproducible tie-breaking documented on
//!   both. [`GridNav::smooth_path`] applies greedy line-of-sight string
//!   pulling on top of paths from either search.
//! * Polygon navmesh navigation ([`NavMesh`]): validated convex polygons on
//!   the XZ plane with per-edge neighbor links (or
//!   [`NavMesh::from_triangles`]), deterministic A* over polygon adjacency,
//!   and Simple Stupid Funnel Algorithm string pulling into a taut
//!   `[start, ...corners..., goal]` path ([`NavMesh::find_path`]);
//!   [`NavMesh::polygon_at`] locates the containing polygon.
//! * Steering behaviours as pure `Vec3` math ([`seek`], [`flee`], [`arrive`],
//!   [`separation`], [`wander`], [`pursuit`]) plus a clamped integrator
//!   ([`integrate`]); [`Steering`] bundles `max_speed` / `max_force` limits
//!   for callers that prefer a limits-carrying handle. Wander uses a
//!   caller-owned seeded [`WanderState`] — there is no global RNG.
//! * Perception ([`visible_to`], [`perceive`]): distance + field-of-view
//!   cone tests, with results sorted by distance then id.
//! * Behaviour trees ([`BtNode`]): tick-based, memoryful composites
//!   ([`Sequence`], [`Selector`], [`Parallel`]) and decorators
//!   ([`Inverter`], [`Repeat`]) over a typed-lite [`Blackboard`], with
//!   closure leaves ([`ActionNode`], [`ConditionNode`]) and the built-in
//!   [`SeekGoal`] / [`DistanceLessThan`] leaves. Trees are built once from
//!   `Box<dyn BtNode>` children and ticked per frame; see the `bt` module
//!   docs for the full semantics table.
//!
//! All of v1 is deterministic, headless, and allocation-explicit: no ECS
//! integration, no physics integration, no wall clock, and no hidden
//! randomness. The same inputs always produce bit-identical outputs.
//!
//! # Coordinates
//!
//! Grid coordinates are `(x, y)` cell indices with `x` in `0..width` and
//! `y` in `0..height`. Conceptually the grid lies in the XZ plane of the
//! engine's 3D convention (right-handed, Y-up, `-Z` forward, meters): grid
//! `x` maps to world `X` and grid `y` maps to world `Z`. Steering,
//! perception, and navmesh navigation use [`Vec3`] in that same world
//! space; [`NavMesh`] reads only `x` and `z` (planar navigation) and returns
//! waypoints with `y == 0.0`.
//!
//! # Non-goals (follow-ups)
//!
//! 3D off-plane pathfinding, off-mesh links, tile streaming and dynamic
//! navmesh updates, navmesh serialization, agent-radius clearance erosions,
//! utility AI, behaviour-tree asset
//! serialization and visual editing, extra `Parallel` policies, cooldown
//! decorators, ECS/physics integration, and nav serialization are
//! deliberately out of v1 scope.
//! Each is a follow-up slice, not silently stubbed behaviour here: this
//! crate ships only the algorithms listed above, each covered by tests.
//!
//! # Example
//!
//! ```
//! use dabi_game_ai::GridNav;
//!
//! let nav = GridNav::open(3, 3).expect("3x3 grid is valid");
//! let path = nav
//!     .find_path((0, 0), (2, 2))
//!     .expect("open grid is fully connected");
//! assert_eq!(path.len(), 5);
//! assert_eq!(path[0], (0, 0));
//! assert_eq!(path[path.len() - 1], (2, 2));
//! ```

#![forbid(unsafe_code)]

mod bt;
mod nav;
mod navmesh;
mod perception;
mod steering;

use dabi_math::Vec3;

pub use bt::{
    ActionNode, BbValue, Blackboard, BtContext, BtNode, ConditionNode, DistanceLessThan, Inverter,
    Parallel, REPEAT_MAX_ITERATIONS_PER_TICK, Repeat, SeekGoal, Selector, Sequence, Status,
};
pub use nav::{GridNav, GridNavError};
pub use navmesh::{NavMesh, NavMeshError, NavPolygon, POINT_EPSILON};
pub use perception::{Observer, PerceptionParams, perceive, visible_to};
pub use steering::{
    Steering, WanderState, arrive, flee, integrate, pursuit, seek, separation, wander,
};

/// True when every component of `v` is finite (no `NaN`, no infinity).
pub(crate) fn is_finite_vec(v: Vec3) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
}
