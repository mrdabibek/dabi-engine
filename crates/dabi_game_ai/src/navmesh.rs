//! Polygon navmesh pathfinding: convex navigable polygons, A* over polygon
//! adjacency, and Simple Stupid Funnel Algorithm (SSFA) string pulling.
//!
//! # Model
//!
//! A [`NavMesh`] is a set of vertices plus convex polygons. Geometry lives on
//! the XZ plane of the engine's 3D convention (`x` -> world `X`, `z` ->
//! world `Z`, `y` ignored and stored/returned as `0.0`), matching the grid
//! mapping documented on the crate root. Every polygon is a closed convex
//! ring stored counter-clockwise in the `(x, z)` coordinate pair: its signed
//! area is positive and its interior lies on the left of every directed edge
//! `a -> b` (a vertex `p` is left of the edge when the 2D cross product
//! `(b - a) × (p - a)` is positive in `(x, z)` components). `neighbors[k]` is
//! the polygon across edge `k` (from `vertices[k]` to
//! `vertices[(k + 1) % n]`), or `None` for a border edge.
//!
//! Polygons may have any vertex count `>= 3`; [`NavMesh::from_triangles`]
//! builds a mesh from a triangle list and computes adjacency automatically.
//! Navmesh navigation is useful for placing off-grid waypoints; there is no
//! runtime consumption layer here.
//!
//! # Validation ([`NavMesh::new`])
//!
//! Construction validates the mesh deterministically and rejects:
//!
//! * an empty vertex list ([`NavMeshError::NoVertices`]) or empty polygon
//!   list ([`NavMeshError::NoPolygons`]);
//! * non-finite vertex coordinates ([`NavMeshError::NonFiniteVertex`]);
//! * polygons with fewer than three vertices
//!   ([`NavMeshError::TooFewVertices`]) or a neighbor list whose length
//!   differs from the vertex count
//!   ([`NavMeshError::NeighborCountMismatch`]);
//! * vertex indices out of range ([`NavMeshError::VertexOutOfRange`]) or
//!   repeated inside one polygon ([`NavMeshError::DuplicateVertex`]);
//! * zero-length polygon edges, including consecutive vertices with distinct
//!   indices but identical coordinates ([`NavMeshError::ZeroLengthEdge`]);
//! * clockwise polygons ([`NavMeshError::NotCounterClockwise`]), zero-area
//!   polygons ([`NavMeshError::ZeroArea`]), and non-convex polygons (a
//!   vertex lying more than [`POINT_EPSILON`] to the right of any edge,
//!   [`NavMeshError::NonConvexPolygon`]);
//! * neighbor indices out of range ([`NavMeshError::NeighborOutOfRange`]),
//!   self-neighbors ([`NavMeshError::SelfNeighbor`]), neighbor links whose
//!   reversed edge does not exist in the neighbor
//!   ([`NavMeshError::NeighborEdgeMismatch`]), and links where the neighbor
//!   does not point back on that reversed edge
//!   ([`NavMeshError::AsymmetricNeighbor`]).
//!
//! Isolated polygons (all neighbors `None`) and disconnected meshes are
//! valid; unreachable queries simply return `None`.
//!
//! # Pathfinding
//!
//! [`NavMesh::find_path`] locates the start and goal polygons with
//! [`NavMesh::polygon_at`], runs A* on the polygon adjacency graph, and
//! tightens the resulting portal sequence with SSFA.
//!
//! ## Polygon A*
//!
//! Each polygon node is represented by its vertex centroid. A step between
//! adjacent polygons costs the Euclidean centroid-to-centroid distance, and
//! the heuristic is the Euclidean distance from a polygon's centroid to the
//! goal point (admissible and consistent for those centroid edge costs by
//! the triangle inequality). The open set is ordered by `(f, polygon index,
//! insertion counter)` ascending: lowest estimated total cost first, then
//! lowest polygon index, then earliest insertion. Neighbors are scanned in
//! edge order `0..n`, and updates are strictly improving, so equal inputs
//! reproduce the identical corridor and path bit-for-bit.
//!
//! ## Funnel (SSFA)
//!
//! Portals are the shared edges between consecutive corridor polygons,
//! followed by a degenerate final portal at the goal. For each traversal
//! step from polygon `p` to neighbor `q` across `p`'s counter-clockwise edge
//! `a -> b`: `p`'s interior is to the left of `a -> b` and `q` lies to its
//! right, so the direction of travel crosses the edge from left to right,
//! roughly along the right-hand normal of `b - a`. Looking along that
//! travel direction, `b - a` points to the left, hence `b` is the portal's
//! **left** endpoint and `a` is its **right** endpoint:
//!
//! ```text
//!   p (interior left of a->b)      q (right of a->b)
//!        left = b  o
//!                  |  edge a->b
//!                  |
//!       right = a  o        travel direction ~ right normal of a->b
//! ```
//!
//! The funnel keeps an apex and one left and one right ray (with the portal
//! index that set each ray). For each portal it first tightens the right ray
//! when the new right endpoint lies on or to the left of the old right ray
//! (`cross(apex, right, new_right) >= 0`), emitting the left ray as a path
//! corner when doing so would cross the left ray; then it symmetrically
//! tightens the left ray when the new left endpoint lies on or to the right
//! of the old left ray (`cross(apex, left, new_left) <= 0`), emitting the
//! right ray on a crossing. After any emission the apex moves to the emitted
//! corner, both rays reset to it, and portal scanning restarts just after
//! that corner's portal. The result is a taut path through portal vertices.
//!
//! # Boundary tolerance
//!
//! Convexity validation and point containment use signed perpendicular
//! distance from each CCW edge: `cross / |edge| >= -1e-5`
//! ([`POINT_EPSILON`]). A point within `1e-5` mesh units outside an edge or
//! on a shared edge or vertex counts as inside; [`NavMesh::polygon_at`]
//! returns the lowest-index matching polygon.
//!
//! # Limits
//!
//! * XZ plane only: no slopes, multiple layers, or 3D off-plane navigation.
//! * Input polygons are convex; concave input is rejected, not decomposed.
//! * No off-mesh links, no tile streaming, no dynamic obstacle or mesh
//!   updates, and no agent radius/clearance erosions. Meshes are immutable
//!   after construction; rebuild when the walkable layout changes.
//! * No serialization format in this module.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};

use dabi_math::Vec3;

/// Perpendicular distance tolerance (mesh units) for point-in-polygon
/// containment and convexity validation.
pub const POINT_EPSILON: f32 = 1e-5;

/// Identifies a [`NavMesh`] construction failure.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum NavMeshError {
    /// The vertex list was empty.
    #[error("navmesh has no vertices")]
    NoVertices,
    /// The polygon list was empty.
    #[error("navmesh has no polygons")]
    NoPolygons,
    /// A vertex had a non-finite `x` or `z` coordinate.
    #[error("vertex {vertex} has non-finite coordinates")]
    NonFiniteVertex {
        /// Index of the offending vertex.
        vertex: usize,
    },
    /// A polygon had fewer than three vertices.
    #[error("polygon {polygon} has fewer than 3 vertices (got {count})")]
    TooFewVertices {
        /// Index of the offending polygon.
        polygon: usize,
        /// Number of vertices supplied.
        count: usize,
    },
    /// A polygon's neighbor list length differed from its vertex count.
    #[error("polygon {polygon} has {actual} neighbor entries, expected {expected}")]
    NeighborCountMismatch {
        /// Index of the offending polygon.
        polygon: usize,
        /// Number of vertices (and required neighbor entries).
        expected: usize,
        /// Number of neighbor entries supplied.
        actual: usize,
    },
    /// A polygon referenced a vertex index that does not exist.
    #[error("polygon {polygon} references vertex {vertex} out of range")]
    VertexOutOfRange {
        /// Index of the offending polygon.
        polygon: usize,
        /// The out-of-range vertex index.
        vertex: usize,
    },
    /// A polygon listed the same vertex index more than once.
    #[error("polygon {polygon} repeats vertex {vertex}")]
    DuplicateVertex {
        /// Index of the offending polygon.
        polygon: usize,
        /// The repeated vertex index.
        vertex: usize,
    },
    /// A polygon edge joined two coincident points.
    #[error("polygon {polygon} edge {edge} has zero length")]
    ZeroLengthEdge {
        /// Index of the offending polygon.
        polygon: usize,
        /// Index of the zero-length edge.
        edge: usize,
    },
    /// A polygon was wound clockwise (negative signed area).
    #[error("polygon {polygon} is clockwise; polygons must be counter-clockwise")]
    NotCounterClockwise {
        /// Index of the offending polygon.
        polygon: usize,
    },
    /// A polygon had zero signed area.
    #[error("polygon {polygon} has zero area")]
    ZeroArea {
        /// Index of the offending polygon.
        polygon: usize,
    },
    /// A polygon was concave (a vertex lay to the right of an edge).
    #[error("polygon {polygon} is not convex")]
    NonConvexPolygon {
        /// Index of the offending polygon.
        polygon: usize,
    },
    /// A neighbor index was outside the polygon list.
    #[error("polygon {polygon} edge {edge} references neighbor {neighbor} out of range")]
    NeighborOutOfRange {
        /// Index of the offending polygon.
        polygon: usize,
        /// Index of the offending edge.
        edge: usize,
        /// The out-of-range neighbor index.
        neighbor: usize,
    },
    /// A polygon named itself as its own neighbor.
    #[error("polygon {polygon} edge {edge} references itself as neighbor")]
    SelfNeighbor {
        /// Index of the offending polygon.
        polygon: usize,
        /// Index of the offending edge.
        edge: usize,
    },
    /// The named neighbor has no matching reversed shared edge.
    #[error(
        "polygon {polygon} edge {edge} names neighbor {neighbor} without a matching reversed edge"
    )]
    NeighborEdgeMismatch {
        /// Index of the offending polygon.
        polygon: usize,
        /// Index of the offending edge.
        edge: usize,
        /// The neighbor polygon named on that edge.
        neighbor: usize,
    },
    /// The neighbor's link on the shared reversed edge did not point back.
    #[error("polygon {polygon} edge {edge} -> neighbor {neighbor} is not symmetric")]
    AsymmetricNeighbor {
        /// Index of the offending polygon.
        polygon: usize,
        /// Index of the offending edge.
        edge: usize,
        /// The neighbor polygon named on that edge.
        neighbor: usize,
    },
    /// [`NavMesh::from_triangles`] saw the same directed vertex edge twice.
    #[error("duplicate directed edge {vertex_a} -> {vertex_b}")]
    DuplicateEdge {
        /// Edge start vertex index.
        vertex_a: usize,
        /// Edge end vertex index.
        vertex_b: usize,
    },
}

/// One convex polygon of a [`NavMesh`].
///
/// `vertices` lists vertex indices of the mesh in counter-clockwise order
/// (in the `(x, z)` coordinate pair). `neighbors[k]` is the polygon across
/// edge `k` (from `vertices[k]` to `vertices[(k + 1) % n]`), or `None` for
/// a border edge. Values are validated only when the polygon is passed to
/// [`NavMesh::new`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NavPolygon {
    vertices: Vec<usize>,
    neighbors: Vec<Option<usize>>,
}

impl NavPolygon {
    /// Creates a polygon description from CCW vertex indices and per-edge
    /// neighbor links (validated by [`NavMesh::new`]).
    #[must_use]
    pub const fn new(vertices: Vec<usize>, neighbors: Vec<Option<usize>>) -> Self {
        Self {
            vertices,
            neighbors,
        }
    }

    /// Vertex indices in counter-clockwise order.
    #[must_use]
    pub fn vertices(&self) -> &[usize] {
        &self.vertices
    }

    /// Neighbor polygon per edge (`None` = border edge).
    #[must_use]
    pub fn neighbors(&self) -> &[Option<usize>] {
        &self.neighbors
    }
}

/// A validated polygon navigation mesh on the XZ plane.
///
/// See the module documentation for the model, validation rules, pathfinding
/// contract, and limits. Immutable after construction.
#[derive(Clone, Debug, PartialEq)]
pub struct NavMesh {
    vertices: Vec<Vec3>,
    polygons: Vec<NavPolygon>,
}

impl NavMesh {
    /// Validates and builds a mesh from vertices and convex polygons.
    ///
    /// Vertices are canonicalized to the XZ plane (`y` set to `0.0`). See
    /// the module documentation for the full validation rule list.
    ///
    /// # Errors
    ///
    /// Returns the first [`NavMeshError`] encountered in deterministic scan
    /// order: vertices (empty, non-finite), polygons (empty, too few
    /// vertices, neighbor count, vertex range, duplicate vertex, zero-length
    /// edge, clockwise winding, zero area, non-convexity), then neighbor
    /// links (out of range, self, reversed-edge mismatch, asymmetry).
    pub fn new(vertices: Vec<Vec3>, polygons: Vec<NavPolygon>) -> Result<Self, NavMeshError> {
        if vertices.is_empty() {
            return Err(NavMeshError::NoVertices);
        }
        for (vertex, point) in vertices.iter().enumerate() {
            if !point.x.is_finite() || !point.z.is_finite() {
                return Err(NavMeshError::NonFiniteVertex { vertex });
            }
        }
        if polygons.is_empty() {
            return Err(NavMeshError::NoPolygons);
        }
        let vertices: Vec<Vec3> = vertices
            .into_iter()
            .map(|point| Vec3::new(point.x, 0.0, point.z))
            .collect();

        for (polygon, poly) in polygons.iter().enumerate() {
            validate_polygon_geometry(polygon, poly, &vertices)?;
        }
        validate_neighbors(&polygons)?;

        Ok(Self { vertices, polygons })
    }

    /// Builds a mesh from a triangle list, computing neighbor links across
    /// shared edges.
    ///
    /// Triangles must be counter-clockwise in the `(x, z)` pair and indexed
    /// into `vertices`. Two triangles share an edge when one lists `a -> b`
    /// and the other lists `b -> a`; the links are filled symmetrically.
    /// Boundary edges stay `None`. A directed edge listed twice is rejected
    /// as [`NavMeshError::DuplicateEdge`] (this also catches overlapping
    /// copies of a triangle and non-manifold fans), and degenerate or
    /// otherwise invalid triangles fail with the same errors as
    /// [`NavMesh::new`].
    ///
    /// # Errors
    ///
    /// Returns any [`NavMesh::new`] validation error for the built polygons,
    /// or [`NavMeshError::DuplicateEdge`] if the same directed vertex pair
    /// occurs in two triangle edges.
    pub fn from_triangles(
        vertices: Vec<Vec3>,
        triangles: &[[usize; 3]],
    ) -> Result<Self, NavMeshError> {
        let polygons: Vec<NavPolygon> = triangles
            .iter()
            .map(|triangle| NavPolygon::new(triangle.to_vec(), vec![None; 3]))
            .collect();
        let mut mesh = Self::new(vertices, polygons)?;

        let mut edges: BTreeMap<(usize, usize), (usize, usize)> = BTreeMap::new();
        let mut links: Vec<((usize, usize), (usize, usize))> = Vec::new();
        for (triangle_index, triangle) in triangles.iter().enumerate() {
            for edge in 0..3 {
                let a = triangle[edge];
                let b = triangle[(edge + 1) % 3];
                if edges.contains_key(&(a, b)) {
                    return Err(NavMeshError::DuplicateEdge {
                        vertex_a: a,
                        vertex_b: b,
                    });
                }
                if let Some(&(other_triangle, other_edge)) = edges.get(&(b, a)) {
                    links.push(((triangle_index, edge), (other_triangle, other_edge)));
                }
                edges.insert((a, b), (triangle_index, edge));
            }
        }
        for ((triangle, edge), (other_triangle, other_edge)) in links {
            mesh.polygons[triangle].neighbors[edge] = Some(other_triangle);
            mesh.polygons[other_triangle].neighbors[other_edge] = Some(triangle);
        }
        Ok(mesh)
    }

    /// Mesh vertices, canonicalized to the XZ plane (`y == 0.0`).
    #[must_use]
    pub fn vertices(&self) -> &[Vec3] {
        &self.vertices
    }

    /// Mesh polygons in construction order.
    #[must_use]
    pub fn polygons(&self) -> &[NavPolygon] {
        &self.polygons
    }

    /// Returns the lowest-index polygon containing `point`, or `None` when
    /// `point` lies outside every polygon (or has non-finite `x` / `z`).
    ///
    /// Only `x` and `z` are read (`y` is ignored). Containment is inclusive
    /// up to [`POINT_EPSILON`] of perpendicular distance outside each CCW
    /// edge, so points on edges and vertices count as inside and a point on
    /// a shared edge belongs to the lowest-index polygon touching it. Scans
    /// polygons in index order: `O(polygons)`.
    #[must_use]
    pub fn polygon_at(&self, point: Vec3) -> Option<usize> {
        if !point.x.is_finite() || !point.z.is_finite() {
            return None;
        }
        (0..self.polygons.len()).find(|&polygon| self.polygon_contains(polygon, point))
    }

    /// Finds a taut path from `start` to `goal` over the navmesh, or `None`
    /// when either point is outside the mesh or no polygon corridor connects
    /// them.
    ///
    /// Only `x` and `z` are read; outputs lie on the XZ plane with `y == 0`.
    /// The result is `[start, ...corners..., goal]` where corners are portal
    /// (mesh) vertices produced by the funnel pass:
    ///
    /// * `start == goal` (exact XZ equality) inside the mesh returns
    ///   `Some(vec![start])`, matching [`crate::GridNav::find_path`].
    /// * Distinct points inside the same polygon return
    ///   `Some(vec![start, goal])` (the polygon is convex).
    /// * A straight visible line across a corridor of several polygons
    ///   collapses to two points `[start, goal]`.
    /// * Non-finite or outside endpoints, and goals in a disconnected
    ///   component, return `None`.
    ///
    /// The corridor comes from the deterministic polygon A* documented in
    /// the module docs, and the funnel pass returns its taut string-pulled
    /// polyline; the path is never longer than the centroid chain of the
    /// same corridor.
    #[must_use]
    #[allow(
        clippy::float_cmp,
        reason = "start == goal is an exact XZ equality contract, not an approximate test"
    )]
    pub fn find_path(&self, start: Vec3, goal: Vec3) -> Option<Vec<Vec3>> {
        if !start.x.is_finite()
            || !start.z.is_finite()
            || !goal.x.is_finite()
            || !goal.z.is_finite()
        {
            return None;
        }
        let start_polygon = self.polygon_at(start)?;
        let goal_polygon = self.polygon_at(goal)?;
        let start = Vec3::new(start.x, 0.0, start.z);
        let goal = Vec3::new(goal.x, 0.0, goal.z);
        if start.x == goal.x && start.z == goal.z {
            return Some(vec![start]);
        }
        if start_polygon == goal_polygon {
            return Some(vec![start, goal]);
        }
        let corridor = self.find_corridor(start_polygon, goal_polygon, goal)?;
        let portals = self.corridor_portals(&corridor, goal)?;
        Some(funnel(start, goal, &portals))
    }

    /// True when `point` lies inside (or within [`POINT_EPSILON`] of) the
    /// convex polygon at `polygon`.
    fn polygon_contains(&self, polygon: usize, point: Vec3) -> bool {
        let poly = &self.polygons[polygon];
        let count = poly.vertices.len();
        (0..count).all(|edge| {
            let a = self.vertices[poly.vertices[edge]];
            let b = self.vertices[poly.vertices[(edge + 1) % count]];
            edge_signed_distance(a, b, point) >= -POINT_EPSILON
        })
    }

    /// A* over polygon adjacency from `start_polygon` to `goal_polygon`,
    /// returning the polygon corridor in start-to-goal order.
    fn find_corridor(
        &self,
        start_polygon: usize,
        goal_polygon: usize,
        goal: Vec3,
    ) -> Option<Vec<usize>> {
        let centroids: Vec<Vec3> = self
            .polygons
            .iter()
            .map(|poly| self.centroid(poly))
            .collect();
        let polygon_count = self.polygons.len();
        let mut g_score = vec![f32::INFINITY; polygon_count];
        let mut came_from: Vec<Option<usize>> = vec![None; polygon_count];
        let mut closed = vec![false; polygon_count];

        let mut open = BinaryHeap::new();
        g_score[start_polygon] = 0.0;
        let start_h = dist_xz(centroids[start_polygon], goal);
        open.push(OpenEntry {
            f_bits: ordered_float_bits(start_h),
            g_bits: 0.0_f32.to_bits(),
            polygon: start_polygon,
            counter: 0,
        });
        let mut counter: u64 = 1;

        while let Some(entry) = open.pop() {
            let poly = entry.polygon;
            if closed[poly] || entry.g_bits != g_score[poly].to_bits() {
                continue;
            }
            if poly == goal_polygon {
                return Some(reconstruct(&came_from, goal_polygon));
            }
            closed[poly] = true;
            let g = f32::from_bits(entry.g_bits);
            for &neighbor in &self.polygons[poly].neighbors {
                let Some(next) = neighbor else {
                    continue;
                };
                if closed[next] {
                    continue;
                }
                let tentative_g = g + dist_xz(centroids[poly], centroids[next]);
                if tentative_g < g_score[next] {
                    g_score[next] = tentative_g;
                    came_from[next] = Some(poly);
                    let h = dist_xz(centroids[next], goal);
                    open.push(OpenEntry {
                        f_bits: ordered_float_bits(tentative_g + h),
                        g_bits: tentative_g.to_bits(),
                        polygon: next,
                        counter,
                    });
                    counter += 1;
                }
            }
        }
        None
    }

    /// Vertex centroid of a validated polygon (on the XZ plane).
    #[allow(
        clippy::cast_precision_loss,
        reason = "polygon vertex counts are tiny compared to 2^24 and f32 is ample for an average"
    )]
    fn centroid(&self, poly: &NavPolygon) -> Vec3 {
        let count = poly.vertices.len();
        let inv_count = 1.0 / count as f32;
        let mut sum_x = 0.0_f32;
        let mut sum_z = 0.0_f32;
        for &vertex in &poly.vertices {
            let point = self.vertices[vertex];
            sum_x += point.x;
            sum_z += point.z;
        }
        Vec3::new(sum_x * inv_count, 0.0, sum_z * inv_count)
    }

    /// Builds the `(left, right)` portal sequence for a corridor, ending
    /// with the degenerate goal portal `(goal, goal)`.
    ///
    /// For a CCW polygon `p` traversed to neighbor `q` across edge `a -> b`
    /// (from `vertices[k]` to `vertices[k + 1]`), `p` is left of `a -> b`
    /// and `q` is right of it, so travel crosses the edge from left to right
    /// (roughly along the right normal of `b - a`). Along that travel
    /// direction `b - a` points left: `b` is the portal's left endpoint and
    /// `a` its right endpoint (`left = b`, `right = a`).
    fn corridor_portals(&self, corridor: &[usize], goal: Vec3) -> Option<Vec<(Vec3, Vec3)>> {
        let mut portals = Vec::with_capacity(corridor.len());
        for pair in corridor.windows(2) {
            let from = pair[0];
            let to = pair[1];
            let poly = &self.polygons[from];
            let count = poly.vertices.len();
            let mut portal = None;
            for (edge, neighbor) in poly.neighbors.iter().enumerate() {
                if *neighbor == Some(to) {
                    let a = self.vertices[poly.vertices[edge]];
                    let b = self.vertices[poly.vertices[(edge + 1) % count]];
                    portal = Some((b, a));
                    break;
                }
            }
            portals.push(portal?);
        }
        portals.push((goal, goal));
        Some(portals)
    }
}

/// Validates one polygon's structure, winding, area, and convexity.
#[allow(
    clippy::float_cmp,
    reason = "zero-length edges are defined by exact coincident-coordinate equality"
)]
fn validate_polygon_geometry(
    polygon: usize,
    poly: &NavPolygon,
    vertices: &[Vec3],
) -> Result<(), NavMeshError> {
    let count = poly.vertices.len();
    if count < 3 {
        return Err(NavMeshError::TooFewVertices { polygon, count });
    }
    if poly.neighbors.len() != count {
        return Err(NavMeshError::NeighborCountMismatch {
            polygon,
            expected: count,
            actual: poly.neighbors.len(),
        });
    }
    for &vertex in &poly.vertices {
        if vertex >= vertices.len() {
            return Err(NavMeshError::VertexOutOfRange { polygon, vertex });
        }
    }
    for (i, &vertex) in poly.vertices.iter().enumerate() {
        if poly.vertices[..i].contains(&vertex) {
            return Err(NavMeshError::DuplicateVertex { polygon, vertex });
        }
    }
    let points: Vec<Vec3> = poly
        .vertices
        .iter()
        .map(|&vertex| vertices[vertex])
        .collect();
    for (edge, pair) in points.iter().zip(points.iter().cycle().skip(1)).enumerate() {
        if pair.0.x == pair.1.x && pair.0.z == pair.1.z {
            return Err(NavMeshError::ZeroLengthEdge { polygon, edge });
        }
    }
    let area2 = signed_area2(&points);
    if area2 < 0.0 {
        return Err(NavMeshError::NotCounterClockwise { polygon });
    }
    if area2 == 0.0 {
        return Err(NavMeshError::ZeroArea { polygon });
    }
    for edge in 0..count {
        let a = points[edge];
        let b = points[(edge + 1) % count];
        for &point in &points {
            if edge_signed_distance(a, b, point) < -POINT_EPSILON {
                return Err(NavMeshError::NonConvexPolygon { polygon });
            }
        }
    }
    Ok(())
}

/// Validates that every neighbor link names an in-range other polygon whose
/// shared reversed edge exists and points back.
fn validate_neighbors(polygons: &[NavPolygon]) -> Result<(), NavMeshError> {
    let polygon_count = polygons.len();
    for (polygon, poly) in polygons.iter().enumerate() {
        let count = poly.vertices.len();
        for (edge, &neighbor) in poly.neighbors.iter().enumerate() {
            let Some(other) = neighbor else {
                continue;
            };
            if other >= polygon_count {
                return Err(NavMeshError::NeighborOutOfRange {
                    polygon,
                    edge,
                    neighbor: other,
                });
            }
            if other == polygon {
                return Err(NavMeshError::SelfNeighbor { polygon, edge });
            }
            let a = poly.vertices[edge];
            let b = poly.vertices[(edge + 1) % count];
            let neighbor_poly = &polygons[other];
            let neighbor_count = neighbor_poly.vertices.len();
            let reversed = (0..neighbor_count).find(|&candidate| {
                neighbor_poly.vertices[candidate] == b
                    && neighbor_poly.vertices[(candidate + 1) % neighbor_count] == a
            });
            let Some(back_edge) = reversed else {
                return Err(NavMeshError::NeighborEdgeMismatch {
                    polygon,
                    edge,
                    neighbor: other,
                });
            };
            if neighbor_poly.neighbors[back_edge] != Some(polygon) {
                return Err(NavMeshError::AsymmetricNeighbor {
                    polygon,
                    edge,
                    neighbor: other,
                });
            }
        }
    }
    Ok(())
}

/// Twice the signed area of a ring in the `(x, z)` coordinate pair:
/// positive for counter-clockwise winding.
fn signed_area2(points: &[Vec3]) -> f32 {
    let mut sum = 0.0_f32;
    for (index, &a) in points.iter().enumerate() {
        let b = points[(index + 1) % points.len()];
        sum += a.x * b.z - b.x * a.z;
    }
    sum
}

/// 2D cross product `(b - a) × (c - a)` in `(x, z)` components: positive
/// when `c` lies to the left of the directed line `a -> b`.
fn cross2(a: Vec3, b: Vec3, c: Vec3) -> f32 {
    (b.x - a.x) * (c.z - a.z) - (b.z - a.z) * (c.x - a.x)
}

/// Signed perpendicular distance of `point` from the directed line `a -> b`
/// in the `(x, z)` plane: positive on the left.
fn edge_signed_distance(a: Vec3, b: Vec3, point: Vec3) -> f32 {
    let edge_x = b.x - a.x;
    let edge_z = b.z - a.z;
    let length_squared = edge_x * edge_x + edge_z * edge_z;
    if length_squared == 0.0 {
        return 0.0;
    }
    let cross = edge_x * (point.z - a.z) - edge_z * (point.x - a.x);
    cross / length_squared.sqrt()
}

/// Euclidean distance between two points projected onto the XZ plane.
fn dist_xz(a: Vec3, b: Vec3) -> f32 {
    let dx = a.x - b.x;
    let dz = a.z - b.z;
    (dx * dx + dz * dz).sqrt()
}

/// True when two points are identical in `(x, z)`.
#[allow(
    clippy::float_cmp,
    reason = "funnel degeneracy checks compare portal vertices copied verbatim from the mesh"
)]
fn same_xz(a: Vec3, b: Vec3) -> bool {
    a.x == b.x && a.z == b.z
}

/// Appends `point` unless it is already the last waypoint.
fn push_unique(path: &mut Vec<Vec3>, point: Vec3) {
    if path.last() != Some(&point) {
        path.push(point);
    }
}

/// Simple Stupid Funnel Algorithm over `(left, right)` portals ending with
/// the degenerate goal portal, returning `[start, ...corners..., goal]`.
fn funnel(start: Vec3, goal: Vec3, portals: &[(Vec3, Vec3)]) -> Vec<Vec3> {
    let mut path = vec![start];
    let mut apex = start;
    let mut left = start;
    let mut right = start;
    // Portal numbers are 1-based (portal 0 is the degenerate start point),
    // so the 0-based slice index `i` names portal `i + 1`.
    let mut left_index = 0_usize;
    let mut right_index = 0_usize;
    let mut i = 0_usize;
    while i < portals.len() {
        let (next_left, next_right) = portals[i];

        // Tighten the right ray when the new right point is on or left of
        // the current right ray; if that crosses the left ray, the left
        // point is a funnel corner.
        if cross2(apex, right, next_right) >= 0.0 {
            if same_xz(apex, right) || cross2(apex, left, next_right) < 0.0 {
                right = next_right;
                right_index = i + 1;
            } else {
                push_unique(&mut path, left);
                apex = left;
                let apex_index = left_index;
                left = apex;
                right = apex;
                left_index = apex_index;
                right_index = apex_index;
                // In 0-based slice terms the next portal to scan is the one
                // after the 1-based portal `apex_index`, i.e. index `apex_index`.
                i = apex_index;
                continue;
            }
        }

        // Tighten the left ray when the new left point is on or right of
        // the current left ray; if that crosses the right ray, the right
        // point is a funnel corner.
        if cross2(apex, left, next_left) <= 0.0 {
            if same_xz(apex, left) || cross2(apex, right, next_left) > 0.0 {
                left = next_left;
                left_index = i + 1;
            } else {
                push_unique(&mut path, right);
                apex = right;
                let apex_index = right_index;
                left = apex;
                right = apex;
                left_index = apex_index;
                right_index = apex_index;
                i = apex_index;
                continue;
            }
        }
        i += 1;
    }
    push_unique(&mut path, goal);
    path
}

/// Reconstructs the polygon corridor from `came_from` in start-to-goal order.
fn reconstruct(came_from: &[Option<usize>], goal: usize) -> Vec<usize> {
    let mut corridor = Vec::new();
    let mut current = Some(goal);
    while let Some(poly) = current {
        corridor.push(poly);
        current = came_from[poly];
    }
    corridor.reverse();
    corridor
}

/// One open-set entry for polygon A*. [`BinaryHeap`] is a max-heap, so
/// `Ord` is reversed: the entry popped first has the smallest
/// `(f, polygon index, counter)`.
#[derive(Clone, Debug, Eq, PartialEq)]
struct OpenEntry {
    f_bits: u32,
    g_bits: u32,
    polygon: usize,
    counter: u64,
}

impl Ord for OpenEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .f_bits
            .cmp(&self.f_bits)
            .then_with(|| other.polygon.cmp(&self.polygon))
            .then_with(|| other.counter.cmp(&self.counter))
    }
}

impl PartialOrd for OpenEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Maps an `f32` to a `u32` whose natural order equals `f32::total_cmp`,
/// mirroring the grid search's heap keying.
fn ordered_float_bits(value: f32) -> u32 {
    let bits = value.to_bits();
    if bits & 0x8000_0000 != 0 {
        !bits
    } else {
        bits | 0x8000_0000
    }
}
