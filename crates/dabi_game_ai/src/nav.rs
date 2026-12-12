//! Grid A* pathfinding over a plain blocked-cell grid.
//!
//! Coordinates are `(x, y)` cell indices, `x` in `0..width` and `y` in
//! `0..height` (conceptually the XZ plane: `x` -> world `X`, `y` -> world
//! `Z`). Movement is 4-connected in v1 — the four axis neighbours, generated
//! in the fixed order `(1, 0)`, `(0, 1)`, `(-1, 0)`, `(0, -1)` — with unit
//! step cost and a Manhattan heuristic. Diagonal / 8-connected variants and
//! path smoothing are follow-ups, not v1 behaviour.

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
    /// yields `Some(vec![start])`. No path smoothing is applied in v1: the
    /// returned path contains every cell step.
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
}
