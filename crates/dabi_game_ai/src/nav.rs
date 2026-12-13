//! Grid A* pathfinding over a plain blocked-cell grid.
//!
//! Coordinates are `(x, y)` cell indices, `x` in `0..width` and `y` in
//! `0..height` (conceptually the XZ plane: `x` -> world `X`, `y` -> world
//! `Z`). Movement is 4-connected in v1 — the four axis neighbours, generated
//! in the fixed order `(1, 0)`, `(0, 1)`, `(-1, 0)`, `(0, -1)` — with unit
//! step cost and a Manhattan heuristic. Diagonal / 8-connected variants are
//! a follow-up, not v1 behaviour. [`GridNav::find_path`] still returns every
//! cell step; [`GridNav::smooth_path`], driven by
//! [`GridNav::has_line_of_sight`], is the separate optional smoothing step.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Identifies a [`GridNav`] construction failure.
///
/// Construction is the only fallible step in this module: once a grid
/// exists, [`GridNav::find_path`] reports "no path" as `None`, mirroring
/// the `Option`-returning convention of other engine path/lookup APIs.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum GridNavError {
    /// A grid dimension was zero.
    #[error("grid dimension is zero (width={width}, height={height})")]
    ZeroDimension {
        /// The offending width.
        width: usize,
        /// The offending height.
        height: usize,
    },
    /// `width * height` overflowed `usize`.
    #[error("grid dimensions overflow (width={width}, height={height})")]
    DimensionOverflow {
        /// The offending width.
        width: usize,
        /// The offending height.
        height: usize,
    },
    /// The blocked-cell slice did not have exactly `width * height` cells.
    #[error("blocked cell count mismatch: expected {expected}, got {actual}")]
    BlockedLengthMismatch {
        /// The required cell count (`width * height`).
        expected: usize,
        /// The cell count actually supplied.
        actual: usize,
    },
}

/// A rectangular grid of blocked / free cells for A* queries.
///
/// Cells are stored row-major: cell `(x, y)` is at index `y * width + x`.
/// A grid is immutable after construction; build a new one when the walkable
/// layout changes (v1 has no incremental update API).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GridNav {
    width: usize,
    height: usize,
    blocked: Vec<bool>,
}

impl GridNav {
    /// Builds a grid from an explicit blocked-cell slice (row-major, exactly
    /// `width * height` entries, `true` = blocked).
    ///
    /// # Errors
    ///
    /// Returns [`GridNavError::ZeroDimension`] if either dimension is zero,
    /// [`GridNavError::DimensionOverflow`] if `width * height` overflows
    /// `usize`, and [`GridNavError::BlockedLengthMismatch`] if `blocked`
    /// does not hold exactly `width * height` cells.
    pub fn new(width: usize, height: usize, blocked: Vec<bool>) -> Result<Self, GridNavError> {
        let expected = cell_count(width, height)?;
        if blocked.len() != expected {
            return Err(GridNavError::BlockedLengthMismatch {
                expected,
                actual: blocked.len(),
            });
        }
        Ok(Self {
            width,
            height,
            blocked,
        })
    }

    /// Builds a fully open (nothing blocked) grid.
    ///
    /// # Errors
    ///
    /// Same dimension failures as [`GridNav::new`].
    pub fn open(width: usize, height: usize) -> Result<Self, GridNavError> {
        let expected = cell_count(width, height)?;
        Self::new(width, height, vec![false; expected])
    }

    /// Grid width in cells (the `x` extent).
    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// Grid height in cells (the `y` extent).
    #[must_use]
    pub const fn height(&self) -> usize {
        self.height
    }

    /// The row-major blocked-cell slice (`true` = blocked).
    #[must_use]
    pub fn blocked(&self) -> &[bool] {
        &self.blocked
    }

    /// True when `cell` is inside the grid.
    #[must_use]
    pub fn in_bounds(&self, cell: (usize, usize)) -> bool {
        cell.0 < self.width && cell.1 < self.height
    }

    /// True when `cell` cannot be entered: either blocked or out of bounds.
    ///
    /// Out-of-bounds cells count as blocked so query code can treat the
    /// grid edge as a wall without a separate branch.
    #[must_use]
    pub fn is_blocked(&self, cell: (usize, usize)) -> bool {
        !self.in_bounds(cell) || self.blocked[self.index(cell)]
    }

    /// Finds a shortest 4-connected path from `start` to `goal` (both
    /// inclusive), or `None` when no such path exists.
    ///
    /// A* with unit step cost and a Manhattan heuristic. The open set is a
    /// binary heap ordered by `(f, h, insertion_counter)` ascending — lowest
    /// estimated total cost first, then lowest heuristic (closest to the
    /// goal), then earliest insertion — so among equal-cost paths the winner
    /// is fully determined by the fixed neighbour generation order
    /// `(1, 0)`, `(0, 1)`, `(-1, 0)`, `(0, -1)` and the insertion counter.
    /// Equal inputs therefore reproduce the identical path bit-for-bit.
    ///
    /// Returns `None` when `start` or `goal` is out of bounds or blocked, or
    /// when the goal is unreachable. `start == goal` on a free in-bounds cell
    /// yields `Some(vec![start])`. No smoothing is applied here: the
    /// returned path contains every cell step. Call
    /// [`GridNav::smooth_path`] on the result to shortcut it afterwards.
    #[must_use]
    pub fn find_path(
        &self,
        start: (usize, usize),
        goal: (usize, usize),
    ) -> Option<Vec<(usize, usize)>> {
        if self.is_blocked(start) || self.is_blocked(goal) {
            return None;
        }
        if start == goal {
            return Some(vec![start]);
        }

        let cell_count = self.blocked.len();
        let mut g_score = vec![usize::MAX; cell_count];
        let mut came_from: Vec<Option<usize>> = vec![None; cell_count];
        let mut closed = vec![false; cell_count];

        let mut insertion_counter: u64 = 1;
        let mut open = BinaryHeap::new();
        let start_index = self.index(start);
        g_score[start_index] = 0;
        open.push(OpenEntry {
            f: manhattan(start, goal),
            g: 0,
            h: manhattan(start, goal),
            counter: 0,
            cell: start,
        });

        while let Some(entry) = open.pop() {
            let index = self.index(entry.cell);
            if closed[index] || entry.g != g_score[index] {
                continue;
            }
            if entry.cell == goal {
                return Some(reconstruct(&came_from, index, self.width));
            }
            closed[index] = true;

            for neighbour in neighbours(entry.cell, self.width, self.height) {
                if self.is_blocked(neighbour) {
                    continue;
                }
                let neighbour_index = self.index(neighbour);
                if closed[neighbour_index] {
                    continue;
                }
                let tentative_g = entry.g + 1;
                if tentative_g < g_score[neighbour_index] {
                    g_score[neighbour_index] = tentative_g;
                    came_from[neighbour_index] = Some(index);
                    let h = manhattan(neighbour, goal);
                    open.push(OpenEntry {
                        f: tentative_g + h,
                        g: tentative_g,
                        h,
                        counter: insertion_counter,
                        cell: neighbour,
                    });
                    insertion_counter += 1;
                }
            }
        }
        None
    }

    /// True when the straight segment between the centres of `from` and
    /// `to` passes through no blocked cell.
    ///
    /// Cell centres are the continuous points `(x + 0.5, y + 0.5)` in cell
    /// coordinates. The segment is tested by Amanatides–Woo DDA traversal:
    /// every cell the segment touches (its supercover) must be free, and
    /// either endpoint being out of bounds or blocked makes the result
    /// `false` (even when `from == to`). `from == to` on a free in-bounds
    /// cell is `true`, as is any segment joining two adjacent free cells.
    ///
    /// Corner rule (conservative): when the segment passes exactly through
    /// a grid corner, both side cells adjacent to that corner count as
    /// traversed, in addition to the diagonal cell it enters. A blocked
    /// side cell therefore blocks the segment, so a path cannot pinch
    /// diagonally between two blocked orthogonal neighbours. Crossing
    /// order is decided with exact rational arithmetic — the next vertical
    /// crossing is at parameter `(2i + 1) / (2·|dx|)` and the next
    /// horizontal at `(2j + 1) / (2·|dy|)`, compared by `u128`
    /// cross-multiplication — so corner equality is exact rational
    /// equality, with no floating-point epsilon involved.
    ///
    /// Cost is `O(|dx| + |dy|)` cell visits. The result is symmetric:
    /// swapping `from` and `to` traverses the same supercover set.
    #[must_use]
    pub fn has_line_of_sight(&self, from: (usize, usize), to: (usize, usize)) -> bool {
        if self.is_blocked(from) || self.is_blocked(to) {
            return false;
        }
        if from == to {
            return true;
        }
        // Endpoints are in bounds, so these differences are bounded by the
        // grid dimensions; the `u128` products below stay well inside
        // range for any allocatable grid. Conversion failure (impossible
        // for a `usize` on supported targets) conservatively reports no
        // line of sight rather than panicking.
        let (Ok(columns), Ok(rows)) = (
            u128::try_from(from.0.abs_diff(to.0)),
            u128::try_from(from.1.abs_diff(to.1)),
        ) else {
            return false;
        };
        let step_x = to.0.cmp(&from.0);
        let step_y = to.1.cmp(&from.1);

        let mut current = from;
        // Vertical / horizontal grid lines crossed so far. The next
        // vertical crossing is the `(crossed_x + 1)`-th, at parameter
        // `(2·crossed_x + 1) / (2·|dx|)`; likewise for `y`.
        let mut crossed_x: u128 = 0;
        let mut crossed_y: u128 = 0;
        while current != to {
            if columns == 0 {
                current = (current.0, stepped_coord(current.1, step_y));
                crossed_y += 1;
                if self.is_blocked(current) {
                    return false;
                }
            } else if rows == 0 {
                current = (stepped_coord(current.0, step_x), current.1);
                crossed_x += 1;
                if self.is_blocked(current) {
                    return false;
                }
            } else {
                let (Some(next_x), Some(next_y)) = (
                    (2 * crossed_x + 1).checked_mul(rows),
                    (2 * crossed_y + 1).checked_mul(columns),
                ) else {
                    return false;
                };
                match next_x.cmp(&next_y) {
                    Ordering::Less => {
                        current = (stepped_coord(current.0, step_x), current.1);
                        crossed_x += 1;
                        if self.is_blocked(current) {
                            return false;
                        }
                    }
                    Ordering::Greater => {
                        current = (current.0, stepped_coord(current.1, step_y));
                        crossed_y += 1;
                        if self.is_blocked(current) {
                            return false;
                        }
                    }
                    Ordering::Equal => {
                        // Exact corner crossing: both side cells count as
                        // traversed (conservative corner rule), then step
                        // diagonally into the next cell.
                        let side_x = (stepped_coord(current.0, step_x), current.1);
                        let side_y = (current.0, stepped_coord(current.1, step_y));
                        if self.is_blocked(side_x) || self.is_blocked(side_y) {
                            return false;
                        }
                        current = (side_x.0, side_y.1);
                        crossed_x += 1;
                        crossed_y += 1;
                        if self.is_blocked(current) {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }

    /// Shortcuts `path` by greedy string pulling over
    /// [`GridNav::has_line_of_sight`]: starting from the first point,
    /// repeatedly jump to the furthest later point visible from the
    /// current anchor, until the last point is reached.
    ///
    /// Guarantees:
    ///
    /// * The first and last points of a non-empty path are preserved, and
    ///   the result is a subsequence of the input no longer than it.
    /// * For a path whose consecutive points already have line of sight —
    ///   in particular any [`GridNav::find_path`] result, whose steps join
    ///   adjacent free cells — every consecutive pair in the result also
    ///   has line of sight.
    /// * Empty, single-point, and two-point paths are returned unchanged.
    ///
    /// The input is expected to be a [`GridNav::find_path`] result; it is
    /// not validated. For arbitrary input the procedure is still purely
    /// mechanical (line-of-sight checks only, never panicking): a pair
    /// involving an out-of-bounds or blocked cell never has line of sight,
    /// so when no later point is visible from an anchor — not even the
    /// next point — the next point is kept as a fallback and the result
    /// may then contain a pair without line of sight. Out-of-bounds or
    /// blocked points are dropped only when a later point is visible
    /// directly from the current anchor.
    ///
    /// Cost: each anchor may test up to `O(n)` candidates (`n` = path
    /// length) and each check traverses `O(|dx| + |dy|)` cells, so the
    /// worst case (no shortcut anywhere) is `O(n²)` line-of-sight checks
    /// and `O(n² · (width + height))` cell visits. When the goal is
    /// directly visible the whole path costs a single check.
    #[must_use]
    pub fn smooth_path(&self, path: &[(usize, usize)]) -> Vec<(usize, usize)> {
        if path.len() <= 2 {
            return path.to_vec();
        }
        let mut smoothed = Vec::with_capacity(path.len());
        smoothed.push(path[0]);
        let mut anchor = 0_usize;
        while anchor + 1 < path.len() {
            // Fallback keeps the next point even when nothing is visible
            // from the anchor (only possible for non-`find_path` input).
            let mut next = anchor + 1;
            for candidate in (anchor + 1..path.len()).rev() {
                if self.has_line_of_sight(path[anchor], path[candidate]) {
                    next = candidate;
                    break;
                }
            }
            smoothed.push(path[next]);
            anchor = next;
        }
        smoothed
    }

    /// Row-major index of an in-bounds cell. Callers must bounds-check first;
    /// every internal caller does.
    fn index(&self, cell: (usize, usize)) -> usize {
        cell.1 * self.width + cell.0
    }
}

/// Validates dimensions and returns `width * height`.
fn cell_count(width: usize, height: usize) -> Result<usize, GridNavError> {
    if width == 0 || height == 0 {
        return Err(GridNavError::ZeroDimension { width, height });
    }
    width
        .checked_mul(height)
        .ok_or(GridNavError::DimensionOverflow { width, height })
}

/// Manhattan distance between two cells: the exact step count on an open
/// 4-connected grid, hence an admissible and consistent A* heuristic.
fn manhattan(a: (usize, usize), b: (usize, usize)) -> usize {
    a.0.abs_diff(b.0) + a.1.abs_diff(b.1)
}

/// One coordinate step toward the traversal target. `Ordering::Equal`
/// (already aligned on this axis) leaves the value unchanged; callers
/// only step an axis whose target differs, so the `+1` / `-1` arms stay
/// inside the in-bounds endpoints.
fn stepped_coord(value: usize, step: Ordering) -> usize {
    match step {
        Ordering::Greater => value + 1,
        Ordering::Less => value - 1,
        Ordering::Equal => value,
    }
}

/// In-bounds 4-neighbours of `cell` in the fixed generation order
/// `(1, 0)`, `(0, 1)`, `(-1, 0)`, `(0, -1)` (east, south, west, north in
/// `(x, y)` index space). The order is part of the determinism contract:
/// it fixes insertion counters, which break heap ties.
fn neighbours(
    cell: (usize, usize),
    width: usize,
    height: usize,
) -> impl Iterator<Item = (usize, usize)> {
    let (x, y) = cell;
    let east = (x + 1 < width).then(|| (x + 1, y));
    let south = (y + 1 < height).then(|| (x, y + 1));
    let west = (x > 0).then(|| (x - 1, y));
    let north = (y > 0).then(|| (x, y - 1));
    [east, south, west, north].into_iter().flatten()
}

/// Walks `came_from` back from `goal_index` and returns the path in
/// start-to-goal order.
fn reconstruct(
    came_from: &[Option<usize>],
    goal_index: usize,
    width: usize,
) -> Vec<(usize, usize)> {
    let mut path = Vec::new();
    let mut current = Some(goal_index);
    while let Some(index) = current {
        path.push((index % width, index / width));
        current = came_from[index];
    }
    path.reverse();
    path
}

/// One open-set entry. [`BinaryHeap`] is a max-heap, so `Ord` is reversed:
/// the entry popped first is the one with the smallest `(f, h, counter)`.
#[derive(Clone, Debug, Eq, PartialEq)]
struct OpenEntry {
    f: usize,
    g: usize,
    h: usize,
    counter: u64,
    cell: (usize, usize),
}

impl Ord for OpenEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .f
            .cmp(&self.f)
            .then_with(|| other.h.cmp(&self.h))
            .then_with(|| other.counter.cmp(&self.counter))
    }
}

impl PartialOrd for OpenEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a grid from row strings (`#` blocked, anything else free),
    /// rows top-to-bottom as increasing `y`.
    fn grid_from_rows(rows: &[&str]) -> GridNav {
        assert!(!rows.is_empty(), "maze helper needs at least one row");
        let width = rows[0].len();
        let height = rows.len();
        let mut blocked = Vec::with_capacity(width * height);
        for row in rows {
            assert_eq!(row.len(), width, "maze rows must share a width");
            blocked.extend(row.bytes().map(|b| b == b'#'));
        }
        GridNav::new(width, height, blocked).expect("handcrafted maze is valid")
    }

    /// Asserts `path` is a legal walk: consecutive cells are 4-neighbours,
    /// every cell is free, and no cell repeats.
    fn assert_valid_walk(grid: &GridNav, path: &[(usize, usize)]) {
        for window in path.windows(2) {
            let (a, b) = (window[0], window[1]);
            assert_eq!(
                manhattan(a, b),
                1,
                "consecutive path cells must be 4-neighbours: {a:?} -> {b:?}"
            );
        }
        for cell in path {
            assert!(!grid.is_blocked(*cell), "path cell {cell:?} must be free");
        }
        let mut sorted = path.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), path.len(), "path must not repeat cells");
    }

    #[test]
    fn open_grid_path_length_equals_manhattan_distance() {
        let grid = GridNav::open(10, 10).expect("10x10 grid is valid");
        let path = grid
            .find_path((0, 0), (9, 9))
            .expect("open grid is connected");
        assert_eq!(path.len() - 1, 18, "18 steps = Manhattan distance");
        assert_eq!(path.first(), Some(&(0, 0)));
        assert_eq!(path.last(), Some(&(9, 9)));
        assert_valid_walk(&grid, &path);
    }

    #[test]
    fn open_grid_axis_aligned_path_is_straight() {
        let grid = GridNav::open(5, 5).expect("5x5 grid is valid");
        let path = grid.find_path((1, 2), (4, 2)).expect("connected");
        assert_eq!(path, vec![(1, 2), (2, 2), (3, 2), (4, 2)]);
    }

    #[test]
    fn maze_detour_exact_path_with_deterministic_tie_break() {
        // Single-width snake corridor: the shortest path is unique, so the
        // exact cell sequence is pinned regardless of tie-breaking.
        //   y=0: S . # . G
        //   y=1: # . # . #
        //   y=2: # . # . #
        //   y=3: # . . . #
        let grid = grid_from_rows(&["..#..", "#.#.#", "#.#.#", "#...#"]);
        let path = grid
            .find_path((0, 0), (4, 0))
            .expect("snake corridor connects start to goal");
        assert_eq!(
            path,
            vec![
                (0, 0),
                (1, 0),
                (1, 1),
                (1, 2),
                (1, 3),
                (2, 3),
                (3, 3),
                (3, 2),
                (3, 1),
                (3, 0),
                (4, 0),
            ]
        );
        assert_valid_walk(&grid, &path);
    }

    #[test]
    fn equal_cost_queries_reproduce_identical_path() {
        let grid = GridNav::open(8, 8).expect("8x8 grid is valid");
        let first = grid.find_path((0, 7), (7, 0)).expect("connected");
        let second = grid.find_path((0, 7), (7, 0)).expect("connected");
        assert_eq!(first, second, "same query must reproduce the same path");
        assert_eq!(first.len() - 1, 14, "optimal Manhattan length");
        assert_valid_walk(&grid, &first);
    }

    #[test]
    fn unreachable_goal_returns_none() {
        // Goal walled in on all four sides.
        let grid = grid_from_rows(&["...", ".##", ".#."]);
        assert_eq!(grid.find_path((0, 0), (2, 2)), None);
    }

    #[test]
    fn blocked_or_out_of_bounds_endpoints_return_none() {
        let grid = grid_from_rows(&[".#.", "...", "..."]);
        assert_eq!(grid.find_path((0, 0), (1, 0)), None, "blocked goal");
        assert_eq!(grid.find_path((1, 0), (2, 2)), None, "blocked start");
        assert_eq!(grid.find_path((0, 0), (3, 0)), None, "goal out of bounds");
        assert_eq!(grid.find_path((9, 9), (0, 0)), None, "start out of bounds");
        assert!(grid.is_blocked((3, 0)), "out of bounds counts as blocked");
    }

    #[test]
    fn start_equals_goal_on_free_cell_is_singleton() {
        let grid = GridNav::open(3, 3).expect("3x3 grid is valid");
        assert_eq!(grid.find_path((1, 1), (1, 1)), Some(vec![(1, 1)]));
    }

    #[test]
    fn start_equals_goal_on_blocked_cell_is_none() {
        let grid = grid_from_rows(&["#..", "...", "..."]);
        assert_eq!(grid.find_path((0, 0), (0, 0)), None);
    }

    #[test]
    fn construction_rejects_bad_dimensions_and_lengths() {
        assert_eq!(
            GridNav::new(0, 3, Vec::new()),
            Err(GridNavError::ZeroDimension {
                width: 0,
                height: 3
            })
        );
        assert_eq!(
            GridNav::open(3, 0),
            Err(GridNavError::ZeroDimension {
                width: 3,
                height: 0
            })
        );
        assert_eq!(
            GridNav::new(2, 2, vec![false; 3]),
            Err(GridNavError::BlockedLengthMismatch {
                expected: 4,
                actual: 3
            })
        );
        assert_eq!(
            GridNav::new(usize::MAX, 2, Vec::new()),
            Err(GridNavError::DimensionOverflow {
                width: usize::MAX,
                height: 2
            })
        );
    }

    #[test]
    fn accessors_report_shape_and_cells() {
        let grid = grid_from_rows(&[".#", ".."]);
        assert_eq!(grid.width(), 2);
        assert_eq!(grid.height(), 2);
        assert_eq!(grid.blocked(), &[false, true, false, false][..]);
        assert!(grid.in_bounds((1, 1)));
        assert!(!grid.in_bounds((2, 1)));
        assert!(grid.is_blocked((1, 0)));
        assert!(!grid.is_blocked((0, 0)));
    }

    /// Asserts `subsequence` appears inside `path` in order (the smoothing
    /// subsequence guarantee).
    fn assert_subsequence(path: &[(usize, usize)], subsequence: &[(usize, usize)]) {
        let mut rest = path.iter();
        for point in subsequence {
            assert!(
                rest.by_ref().any(|candidate| candidate == point),
                "{point:?} of {subsequence:?} must appear in order in {path:?}"
            );
        }
    }

    /// Asserts the smoothing guarantees that hold for `find_path` output:
    /// endpoints preserved, subsequence, no longer than the input, and
    /// every consecutive smoothed pair recomputed LOS-clear.
    fn assert_smooth_guarantees(grid: &GridNav, path: &[(usize, usize)]) {
        let smoothed = grid.smooth_path(path);
        assert!(!smoothed.is_empty(), "non-empty path stays non-empty");
        assert_eq!(smoothed.first(), path.first(), "first point preserved");
        assert_eq!(smoothed.last(), path.last(), "last point preserved");
        assert!(
            smoothed.len() <= path.len(),
            "smoothed path is never longer than its input"
        );
        assert_subsequence(path, &smoothed);
        for pair in smoothed.windows(2) {
            assert!(
                grid.has_line_of_sight(pair[0], pair[1]),
                "consecutive smoothed pair {:?} -> {:?} must have line of sight",
                pair[0],
                pair[1]
            );
        }
    }

    #[test]
    fn los_same_cell_and_adjacent_free_cells() {
        let grid = GridNav::open(3, 3).expect("3x3 grid is valid");
        assert!(grid.has_line_of_sight((1, 1), (1, 1)), "same free cell");
        assert!(grid.has_line_of_sight((0, 0), (1, 0)), "east neighbour");
        assert!(grid.has_line_of_sight((0, 0), (0, 1)), "south neighbour");
        assert!(grid.has_line_of_sight((2, 2), (1, 2)), "west neighbour");
        assert!(grid.has_line_of_sight((2, 2), (2, 1)), "north neighbour");
        assert!(grid.has_line_of_sight((1, 0), (0, 0)), "reverse direction");
    }

    #[test]
    fn los_blocked_or_out_of_bounds_endpoints_are_false() {
        // (1, 0) is the only blocked cell.
        let grid = grid_from_rows(&[".#.", "...", "..."]);
        assert!(!grid.has_line_of_sight((0, 0), (1, 0)), "blocked goal");
        assert!(!grid.has_line_of_sight((1, 0), (2, 0)), "blocked start");
        assert!(
            !grid.has_line_of_sight((1, 0), (1, 0)),
            "same cell, but blocked"
        );
        assert!(
            !grid.has_line_of_sight((0, 0), (2, 0)),
            "blocked cell between free endpoints"
        );
        assert!(
            !grid.has_line_of_sight((0, 0), (3, 0)),
            "goal out of bounds"
        );
        assert!(
            !grid.has_line_of_sight((9, 9), (0, 0)),
            "start out of bounds"
        );
        assert!(
            !grid.has_line_of_sight((9, 9), (9, 9)),
            "same cell, but out of bounds"
        );
    }

    #[test]
    fn los_long_corridor_and_wall_crossing() {
        let corridor = GridNav::open(5, 1).expect("5x1 grid is valid");
        assert!(
            corridor.has_line_of_sight((0, 0), (4, 0)),
            "whole open corridor"
        );
        let blocked_corridor = grid_from_rows(&["..#.."]);
        assert!(
            !blocked_corridor.has_line_of_sight((0, 0), (4, 0)),
            "blocked cell mid-corridor"
        );

        // Full-height wall at x=2.
        let walled = grid_from_rows(&["..#..", "..#..", "..#..", "..#..", "..#.."]);
        assert!(
            !walled.has_line_of_sight((0, 2), (4, 2)),
            "segment crosses the wall"
        );
        assert!(
            walled.has_line_of_sight((0, 2), (1, 2)),
            "segment stops before the wall"
        );
        assert!(
            !walled.has_line_of_sight((4, 2), (0, 2)),
            "wall crossing holds in reverse"
        );

        let column = GridNav::open(1, 5).expect("1x5 grid is valid");
        assert!(column.has_line_of_sight((0, 0), (0, 4)), "open column");
        let blocked_column = grid_from_rows(&[".", ".", "#", ".", "."]);
        assert!(
            !blocked_column.has_line_of_sight((0, 4), (0, 0)),
            "blocked cell mid-column, reverse direction"
        );
    }

    #[test]
    fn los_diagonal_pinch_corner_rule_blocks_side_cells() {
        // Centres (0.5, 0.5) -> (2.5, 2.5) pass exactly through the grid
        // corners (1, 1) and (2, 2). Side cells there are (1, 0), (0, 1)
        // at the first corner and (2, 1), (1, 2) at the second; the
        // diagonal cells entered are (1, 1) and (2, 2).
        let open = GridNav::open(3, 3).expect("3x3 grid is valid");
        assert!(
            open.has_line_of_sight((0, 0), (2, 2)),
            "both side cells free"
        );
        assert!(open.has_line_of_sight((2, 2), (0, 0)), "reverse direction");

        let cases: &[(&[&str], (usize, usize), &str)] = &[
            (&[".#.", "...", "..."], (1, 0), "first-corner side (1, 0)"),
            (&["...", "#..", "..."], (0, 1), "first-corner side (0, 1)"),
            (&["...", "..#", "..."], (2, 1), "second-corner side (2, 1)"),
            (&["...", "...", ".#."], (1, 2), "second-corner side (1, 2)"),
            (&["...", ".#.", "..."], (1, 1), "diagonal cell (1, 1)"),
        ];
        for (rows, blocked_cell, label) in cases {
            let grid = grid_from_rows(rows);
            assert!(grid.is_blocked(*blocked_cell), "fixture must block {label}");
            assert!(
                !grid.has_line_of_sight((0, 0), (2, 2)),
                "{label} blocked must stop the diagonal"
            );
            assert!(
                !grid.has_line_of_sight((2, 2), (0, 0)),
                "{label} blocked must stop the reverse diagonal"
            );
        }
    }

    #[test]
    fn los_segment_touches_only_the_cells_it_crosses() {
        // (0,0) -> (2,1): crossings at x=1, y=1, x=2 (no corner equality),
        // so the touched cells are (0,0), (1,0), (1,1), (2,1) only.
        let untouched_blocked = grid_from_rows(&["..#", "#.."]);
        assert!(
            untouched_blocked.has_line_of_sight((0, 0), (2, 1)),
            "(2, 0) and (0, 1) are never touched"
        );
        let crossed_blocked = grid_from_rows(&[".#.", "..."]);
        assert!(
            !crossed_blocked.has_line_of_sight((0, 0), (2, 1)),
            "(1, 0) is crossed"
        );
        let crossed_blocked = grid_from_rows(&["...", ".#."]);
        assert!(
            !crossed_blocked.has_line_of_sight((0, 0), (2, 1)),
            "(1, 1) is crossed"
        );

        // (0,0) -> (3,1): the segment passes exactly through the corner
        // (2, 1) at its midpoint. Side cells there are (2, 0) and (1, 1);
        // the diagonal cell entered is (2, 1). (0, 1) and (3, 0) are
        // behind / ahead of the traversed cells and never touched.
        let open = GridNav::open(4, 2).expect("4x2 grid is valid");
        assert!(
            open.has_line_of_sight((0, 0), (3, 1)),
            "open shallow segment"
        );
        let side_blocked = grid_from_rows(&["..#.", "...."]);
        assert!(
            !side_blocked.has_line_of_sight((0, 0), (3, 1)),
            "side cell (2, 0) at the exact corner"
        );
        let side_blocked = grid_from_rows(&["....", ".#.."]);
        assert!(
            !side_blocked.has_line_of_sight((0, 0), (3, 1)),
            "side cell (1, 1) at the exact corner"
        );
        let diagonal_blocked = grid_from_rows(&["....", "..#."]);
        assert!(
            !diagonal_blocked.has_line_of_sight((0, 0), (3, 1)),
            "diagonal cell (2, 1) after the corner"
        );
        let untouched_blocked = grid_from_rows(&["...#", "#..."]);
        assert!(
            untouched_blocked.has_line_of_sight((0, 0), (3, 1)),
            "(3, 0) and (0, 1) are never touched"
        );
    }

    #[test]
    fn smooth_empty_single_and_two_point_paths_are_unchanged() {
        let grid = GridNav::open(3, 3).expect("3x3 grid is valid");
        assert_eq!(
            grid.smooth_path(&[]),
            Vec::<(usize, usize)>::new(),
            "empty in, empty out"
        );
        assert_eq!(grid.smooth_path(&[(1, 1)]), vec![(1, 1)]);
        assert_eq!(
            grid.smooth_path(&[(0, 0), (2, 2)]),
            vec![(0, 0), (2, 2)],
            "two points are returned unchanged"
        );
        // The length <= 2 shortcut applies even when the pair has no line
        // of sight: (1, 0) blocks the row here, yet the pair is kept.
        let blocked = grid_from_rows(&[".#.", "...", "..."]);
        assert_eq!(blocked.smooth_path(&[(0, 0), (2, 0)]), vec![(0, 0), (2, 0)]);
    }

    #[test]
    fn smooth_straight_line_collapses_to_its_endpoints() {
        // Greedy furthest-visible: every point of a straight cell line is
        // visible from the first, so intermediates drop and only the
        // segment endpoints remain (the geometry is unchanged).
        let grid = GridNav::open(5, 5).expect("5x5 grid is valid");
        let horizontal = vec![(1, 2), (2, 2), (3, 2), (4, 2)];
        assert_eq!(grid.smooth_path(&horizontal), vec![(1, 2), (4, 2)]);
        let vertical = vec![(2, 0), (2, 1), (2, 2), (2, 3), (2, 4)];
        assert_eq!(grid.smooth_path(&vertical), vec![(2, 0), (2, 4)]);
    }

    #[test]
    fn smooth_open_grid_manhattan_path_collapses_to_the_diagonal() {
        let grid = GridNav::open(5, 5).expect("5x5 grid is valid");
        // Hand-built L: east along the top row, then south.
        let l_path = vec![
            (0, 0),
            (1, 0),
            (2, 0),
            (3, 0),
            (4, 0),
            (4, 1),
            (4, 2),
            (4, 3),
            (4, 4),
        ];
        assert_eq!(
            grid.smooth_path(&l_path),
            vec![(0, 0), (4, 4)],
            "open grid: one diagonal segment replaces the L"
        );

        // Same collapse through the public find_path -> smooth_path chain.
        let found = grid.find_path((0, 0), (4, 4)).expect("open grid connects");
        assert_eq!(found.len(), 9, "8 Manhattan steps + start cell");
        assert_eq!(grid.smooth_path(&found), vec![(0, 0), (4, 4)]);
    }

    #[test]
    fn smooth_corner_pinch_prevents_the_diagonal_shortcut() {
        let path = vec![(0, 0), (0, 1), (1, 1)];
        // (1, 0) blocked: the (0,0)->(1,1) segment passes through the
        // corner at (1, 1) whose side cell (1, 0) is blocked, so no
        // shortcut exists and the path is kept whole.
        let pinched = grid_from_rows(&[".#.", "...", "..."]);
        assert_eq!(pinched.smooth_path(&path), path);
        // Open grid: the same diagonal is clear and collapses.
        let open = GridNav::open(3, 3).expect("3x3 grid is valid");
        assert_eq!(open.smooth_path(&path), vec![(0, 0), (1, 1)]);
    }

    #[test]
    fn smooth_wall_with_gap_exact_waypoints() {
        // Wall at x=3 for y=0..=2; the way under its foot is along y=3.
        //   y=0: . . . # . . .
        //   y=1: . . . # . . .
        //   y=2: . . . # . . .
        //   y=3: . . . . . . .
        //   y=4: . . . . . . .
        // Hand derivation: from (0,0) every later point is blocked by the
        // wall or the pinch at (3,2) — (3,3) touches blocked side (3,2)
        // at corner (3,3), (4,3) crosses (3,2) — except (2,3), whose
        // segment stays at x<=2. From (2,3), (6,0)..(4,2) all cross
        // (3,2) or pinch against it; (4,3) is reached along y=3. From
        // (4,3) the goal (6,0) is directly visible through (4,2),
        // (5,2), (5,1), (6,1). Result: 13 cells -> 4 waypoints.
        let grid = grid_from_rows(&["...#...", "...#...", "...#...", ".......", "......."]);
        let path = vec![
            (0, 0),
            (1, 0),
            (2, 0),
            (2, 1),
            (2, 2),
            (2, 3),
            (3, 3),
            (4, 3),
            (4, 2),
            (4, 1),
            (4, 0),
            (5, 0),
            (6, 0),
        ];
        assert_eq!(path.len(), 13);
        assert_eq!(
            grid.smooth_path(&path),
            vec![(0, 0), (2, 3), (4, 3), (6, 0)]
        );
    }

    #[test]
    fn smooth_guarantees_hold_for_find_path_outputs() {
        let open = GridNav::open(5, 5).expect("5x5 grid is valid");
        let found = open.find_path((0, 0), (4, 4)).expect("connected");
        assert_smooth_guarantees(&open, &found);

        // Snake corridor: single-width turns the corner rule must respect.
        let snake = grid_from_rows(&["..#..", "#.#.#", "#.#.#", "#...#"]);
        let found = snake.find_path((0, 0), (4, 0)).expect("connected");
        assert_smooth_guarantees(&snake, &found);

        // Wall with a gap underneath, solved end to end by A*.
        let walled = grid_from_rows(&["...#...", "...#...", "...#...", ".......", "......."]);
        let found = walled.find_path((0, 0), (6, 0)).expect("connected");
        assert_smooth_guarantees(&walled, &found);
    }

    #[test]
    fn smooth_garbage_path_never_panics_and_falls_back_to_next_point() {
        // (1, 0) blocked; (9, 9) is out of bounds. From (0,0) neither
        // (2,0) (crosses the blocked cell) nor (9,9) (out of bounds) is
        // visible, and from (9,9) nothing is visible, so each anchor
        // falls back to keeping the next point: input returned intact.
        let grid = grid_from_rows(&[".#.", "...", "..."]);
        let garbage = vec![(0, 0), (9, 9), (2, 0)];
        assert_eq!(grid.smooth_path(&garbage), garbage);

        // A blocked intermediate point that cannot be skipped over the
        // wall is likewise kept rather than panicking.
        let through_wall = vec![(0, 0), (1, 0), (2, 0)];
        assert_eq!(grid.smooth_path(&through_wall), through_wall);
    }
}
