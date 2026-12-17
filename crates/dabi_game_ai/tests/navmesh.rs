//! Integration tests for polygon navmesh validation, A* corridor search, and
//! funnel string pulling.

use dabi_game_ai::{NavMesh, NavMeshError, NavPolygon, POINT_EPSILON};
use dabi_math::Vec3;

fn point(x: f32, z: f32) -> Vec3 {
    Vec3::new(x, 0.0, z)
}

fn poly(vertices: &[usize], neighbors: &[Option<usize>]) -> NavPolygon {
    NavPolygon::new(vertices.to_vec(), neighbors.to_vec())
}

fn path_length(path: &[Vec3]) -> f32 {
    path.windows(2)
        .map(|pair| (pair[1] - pair[0]).length())
        .sum()
}

fn assert_close(actual: f32, expected: f32, tolerance: f32, label: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{label}: actual {actual} must be within {tolerance} of expected {expected}"
    );
}

/// Samples `segment` and asserts every sample lies inside the mesh.
#[allow(
    clippy::cast_precision_loss,
    reason = "sample count is small (< 2^24) and exact in f32"
)]
fn segment_inside_mesh(mesh: &NavMesh, from: Vec3, to: Vec3) -> bool {
    const SAMPLES: usize = 200;
    for step in 0..=SAMPLES {
        let t = step as f32 / SAMPLES as f32;
        let sample = from + (to - from) * t;
        if mesh.polygon_at(sample).is_none() {
            return false;
        }
    }
    true
}

fn assert_path_inside_mesh(mesh: &NavMesh, path: &[Vec3]) {
    assert!(!path.is_empty(), "path must not be empty");
    for pair in path.windows(2) {
        assert!(
            segment_inside_mesh(mesh, pair[0], pair[1]),
            "segment {:?} -> {:?} must stay inside the mesh",
            pair[0],
            pair[1]
        );
    }
    for point in path {
        assert_eq!(point.y, 0.0, "waypoints lie on the XZ plane");
        assert!(
            mesh.polygon_at(*point).is_some(),
            "waypoint {point:?} inside mesh"
        );
    }
}

/// Asserts no interior waypoint can be shortcut: replacing any corner by a
/// straight segment leaves the mesh (i.e. the path is taut, not merely legal).
fn assert_path_is_taut(mesh: &NavMesh, path: &[Vec3]) {
    for triple in path.windows(3) {
        assert!(
            !segment_inside_mesh(mesh, triple[0], triple[2]),
            "corner {:?} between {:?} and {:?} must be necessary",
            triple[1],
            triple[0],
            triple[2]
        );
    }
}

fn assert_no_consecutive_duplicates(path: &[Vec3]) {
    for pair in path.windows(2) {
        assert_ne!(pair[0], pair[1], "path must not repeat consecutive points");
    }
}

#[allow(
    clippy::cast_precision_loss,
    reason = "vertex counts in tests are tiny (< 2^24)"
)]
fn polygon_centroid(mesh: &NavMesh, polygon: usize) -> Vec3 {
    let ids = mesh.polygons()[polygon].vertices();
    let mut sum = Vec3::ZERO;
    for &id in ids {
        sum += mesh.vertices()[id];
    }
    sum / ids.len() as f32
}

/// Length of the centroid chain through `chain` (start -> centroids in
/// order -> goal), the naive polygon-center route the funnel must beat.
fn centroid_chain_length(mesh: &NavMesh, chain: &[usize], start: Vec3, goal: Vec3) -> f32 {
    let mut points = vec![start];
    points.extend(chain.iter().map(|&polygon| polygon_centroid(mesh, polygon)));
    points.push(goal);
    path_length(&points)
}

fn single_square() -> NavMesh {
    let vertices = vec![
        point(0.0, 0.0),
        point(2.0, 0.0),
        point(2.0, 2.0),
        point(0.0, 2.0),
    ];
    NavMesh::new(vertices, vec![poly(&[0, 1, 2, 3], &[None; 4])]).expect("single square is valid")
}

fn two_squares() -> NavMesh {
    let vertices = vec![
        point(0.0, 0.0),
        point(1.0, 0.0),
        point(1.0, 1.0),
        point(0.0, 1.0),
        point(2.0, 0.0),
        point(2.0, 1.0),
    ];
    let polygons = vec![
        poly(&[0, 1, 2, 3], &[None, Some(1), None, None]),
        poly(&[1, 4, 5, 2], &[None, None, None, Some(0)]),
    ];
    NavMesh::new(vertices, polygons).expect("two adjacent squares are valid")
}

fn l_corridor() -> NavMesh {
    let vertices = vec![
        point(0.0, 0.0),
        point(2.0, 0.0),
        point(2.0, 1.0),
        point(0.0, 1.0),
        point(3.0, 0.0),
        point(3.0, 1.0),
        point(3.0, 3.0),
        point(2.0, 3.0),
    ];
    let polygons = vec![
        poly(&[0, 1, 2, 3], &[None, Some(1), None, None]),
        poly(&[1, 4, 5, 2], &[None, None, Some(2), Some(0)]),
        poly(&[2, 5, 6, 7], &[Some(1), None, None, None]),
    ];
    NavMesh::new(vertices, polygons).expect("L corridor is valid")
}

fn u_corridor() -> NavMesh {
    let vertices = vec![
        point(0.0, 0.0),
        point(4.0, 0.0),
        point(4.0, 1.0),
        point(0.0, 1.0),
        point(5.0, 0.0),
        point(5.0, 1.0),
        point(5.0, 2.0),
        point(4.0, 2.0),
        point(5.0, 3.0),
        point(4.0, 3.0),
        point(0.0, 2.0),
        point(0.0, 3.0),
    ];
    let polygons = vec![
        poly(&[0, 1, 2, 3], &[None, Some(1), None, None]),
        poly(&[1, 4, 5, 2], &[None, None, Some(2), Some(0)]),
        poly(&[2, 5, 6, 7], &[Some(1), None, Some(3), None]),
        poly(&[7, 6, 8, 9], &[Some(2), None, None, Some(4)]),
        poly(&[10, 7, 9, 11], &[None, Some(3), None, None]),
    ];
    NavMesh::new(vertices, polygons).expect("U corridor is valid")
}

fn serpentine_corridor() -> NavMesh {
    let vertices = vec![
        point(0.0, 0.0), // 0
        point(4.0, 0.0), // 1
        point(4.0, 1.0), // 2
        point(0.0, 1.0), // 3
        point(5.0, 0.0), // 4
        point(5.0, 1.0), // 5
        point(5.0, 2.0), // 6
        point(4.0, 2.0), // 7
        point(5.0, 3.0), // 8
        point(4.0, 3.0), // 9
        point(1.0, 2.0), // 10
        point(1.0, 3.0), // 11
        point(0.0, 2.0), // 12
        point(0.0, 3.0), // 13
        point(1.0, 4.0), // 14
        point(0.0, 4.0), // 15
        point(1.0, 5.0), // 16
        point(0.0, 5.0), // 17
        point(5.0, 4.0), // 18
        point(5.0, 5.0), // 19
    ];
    let polygons = vec![
        poly(&[0, 1, 2, 3], &[None, Some(1), None, None]),
        poly(&[1, 4, 5, 2], &[None, None, Some(2), Some(0)]),
        poly(&[2, 5, 6, 7], &[Some(1), None, Some(3), None]),
        poly(&[7, 6, 8, 9], &[Some(2), None, None, Some(4)]),
        poly(&[10, 7, 9, 11], &[None, Some(3), None, Some(5)]),
        poly(&[12, 10, 11, 13], &[None, Some(4), Some(6), None]),
        poly(&[13, 11, 14, 15], &[Some(5), None, Some(7), None]),
        poly(&[15, 14, 16, 17], &[Some(6), Some(8), None, None]),
        poly(&[14, 18, 19, 16], &[None, None, None, Some(7)]),
    ];
    NavMesh::new(vertices, polygons).expect("serpentine corridor is valid")
}

fn grid_2x2_triangles() -> NavMesh {
    let vertices = vec![
        point(0.0, 0.0),
        point(1.0, 0.0),
        point(2.0, 0.0),
        point(0.0, 1.0),
        point(1.0, 1.0),
        point(2.0, 1.0),
        point(0.0, 2.0),
        point(1.0, 2.0),
        point(2.0, 2.0),
    ];
    let triangles = [
        [0, 1, 4],
        [0, 4, 3],
        [1, 2, 5],
        [1, 5, 4],
        [3, 4, 7],
        [3, 7, 6],
        [4, 5, 8],
        [4, 8, 7],
    ];
    NavMesh::from_triangles(vertices, &triangles).expect("2x2 triangle grid is valid")
}

fn triangulated_l_corridor() -> NavMesh {
    let vertices = vec![
        point(0.0, 0.0),
        point(2.0, 0.0),
        point(2.0, 1.0),
        point(0.0, 1.0),
        point(3.0, 0.0),
        point(3.0, 1.0),
        point(3.0, 3.0),
        point(2.0, 3.0),
    ];
    let triangles = [
        [0, 1, 2],
        [0, 2, 3],
        [1, 4, 5],
        [1, 5, 2],
        [2, 5, 6],
        [2, 6, 7],
    ];
    NavMesh::from_triangles(vertices, &triangles).expect("triangulated L corridor is valid")
}

#[test]
fn single_square_polygon_at_and_direct_path() {
    let mesh = single_square();
    assert_eq!(mesh.vertices().len(), 4);
    assert_eq!(mesh.polygons().len(), 1);
    assert_eq!(mesh.polygons()[0].vertices(), &[0, 1, 2, 3]);
    assert_eq!(mesh.polygons()[0].neighbors(), &[None; 4]);

    assert_eq!(mesh.polygon_at(point(1.0, 1.0)), Some(0));
    assert_eq!(mesh.polygon_at(point(0.0, 0.0)), Some(0), "vertex");
    assert_eq!(mesh.polygon_at(point(1.0, 0.0)), Some(0), "edge midpoint");
    assert_eq!(mesh.polygon_at(point(2.0, 2.0)), Some(0), "far vertex");
    assert_eq!(mesh.polygon_at(point(-0.1, 1.0)), None);
    assert_eq!(mesh.polygon_at(point(2.1, 1.0)), None);
    assert_eq!(mesh.polygon_at(point(1.0, f32::NAN)), None);
    assert_eq!(mesh.polygon_at(point(f32::INFINITY, 1.0)), None);

    let start = point(0.25, 0.25);
    let goal = point(1.75, 1.75);
    let path = mesh
        .find_path(start, goal)
        .expect("inside one convex polygon");
    assert_eq!(path, vec![start, goal]);
    assert_close(
        path_length(&path),
        (1.5_f32 * 1.5 + 1.5 * 1.5).sqrt(),
        1e-5,
        "direct diagonal length",
    );
    assert_eq!(path[0], start);
    assert_eq!(path[path.len() - 1], goal);
    assert_path_inside_mesh(&mesh, &path);
    assert_path_is_taut(&mesh, &path);
    assert_no_consecutive_duplicates(&path);
}

#[test]
fn vertices_are_canonicalized_to_xz_and_y_is_ignored() {
    let vertices = vec![
        Vec3::new(0.0, 5.0, 0.0),
        Vec3::new(2.0, -3.0, 0.0),
        Vec3::new(2.0, 9.0, 2.0),
        Vec3::new(0.0, 1.0, 2.0),
    ];
    let mesh = NavMesh::new(vertices, vec![poly(&[0, 1, 2, 3], &[None; 4])])
        .expect("XZ projection of CCW square is valid");
    for vertex in mesh.vertices() {
        assert_eq!(vertex.y, 0.0);
    }
    let start = Vec3::new(0.5, 100.0, 0.5);
    let goal = Vec3::new(1.5, -42.0, 1.5);
    let path = mesh.find_path(start, goal).expect("inside square");
    assert_eq!(path, vec![point(0.5, 0.5), point(1.5, 1.5)]);
}

#[test]
fn two_squares_adjacent_path_through_shared_portal() {
    let mesh = two_squares();
    let start = point(0.5, 0.5);
    let goal = point(1.5, 0.5);
    let path = mesh
        .find_path(start, goal)
        .expect("adjacent squares connect");
    assert_eq!(path, vec![start, goal], "straight line through portal");

    let start = point(0.1, 0.9);
    let goal = point(1.9, 0.1);
    let path = mesh
        .find_path(start, goal)
        .expect("adjacent squares connect");
    assert_eq!(
        path,
        vec![start, goal],
        "diagonal still crosses shared edge"
    );
    assert_path_inside_mesh(&mesh, &path);

    // Reversed query is also direct and stays inside both squares.
    let reversed = mesh.find_path(goal, start).expect("symmetric connection");
    assert_eq!(reversed, vec![goal, start]);
}

#[test]
fn from_triangles_grid_auto_builds_symmetric_neighbors() {
    let mesh = grid_2x2_triangles();
    assert_eq!(mesh.polygons().len(), 8);
    for (index, polygon) in mesh.polygons().iter().enumerate() {
        assert_eq!(polygon.vertices().len(), 3);
        assert_eq!(polygon.neighbors().len(), 3);
        for (edge, neighbor) in polygon.neighbors().iter().enumerate() {
            let Some(other) = *neighbor else {
                continue;
            };
            assert_ne!(other, index, "no self neighbors");
            let vertices = polygon.vertices();
            let a = vertices[edge];
            let b = vertices[(edge + 1) % 3];
            let other_polygon = &mesh.polygons()[other];
            let back = (0..3)
                .find(|&candidate| {
                    other_polygon.vertices()[candidate] == b
                        && other_polygon.vertices()[(candidate + 1) % 3] == a
                })
                .unwrap_or_else(|| panic!("neighbor {other} must have reversed edge"));
            assert_eq!(
                other_polygon.neighbors()[back],
                Some(index),
                "neighbor link must be symmetric"
            );
        }
    }
    // Explicit links for triangle 0 = (0, 1, 4):
    // edge (0,1) is border, edge (1,4) touches triangle 3 = (1,5,4),
    // edge (4,0) touches triangle 1 = (0,4,3).
    assert_eq!(mesh.polygons()[0].neighbors(), &[None, Some(3), Some(1)]);
    assert_eq!(mesh.polygons()[1].neighbors(), &[Some(0), Some(4), None]);
    // Count border edges: the 2x2 square outline has 8 unit boundary edges.
    let border_edges = mesh
        .polygons()
        .iter()
        .flat_map(|polygon| polygon.neighbors().iter())
        .filter(|neighbor| neighbor.is_none())
        .count();
    assert_eq!(border_edges, 8);
}

#[test]
fn straight_line_across_triangle_grid_collapses_to_two_points() {
    let mesh = grid_2x2_triangles();
    let start = point(0.1, 0.3);
    let goal = point(1.9, 0.3);
    let path = mesh.find_path(start, goal).expect("grid is connected");
    assert_eq!(
        path,
        vec![start, goal],
        "funnel must not detour through portal endpoints on a straight line"
    );
    assert_close(path_length(&path), 1.8, 1e-5, "straight line length");
    assert_path_inside_mesh(&mesh, &path);
    assert_path_is_taut(&mesh, &path);
}

#[test]
fn l_corridor_funnel_hugs_concave_corner_exact() {
    let mesh = l_corridor();
    let start = point(0.5, 0.5);
    let goal = point(2.5, 2.5);
    let path = mesh.find_path(start, goal).expect("L corridor connects");
    assert_eq!(
        path,
        vec![start, point(2.0, 1.0), goal],
        "taut path turns exactly at the concave corner (2, 1)"
    );
    let expected = 2.0 * 2.5_f32.sqrt();
    assert_close(path_length(&path), expected, 1e-4, "L corridor length");
    let centroid_length = centroid_chain_length(&mesh, &[0, 1, 2], start, goal);
    assert_close(centroid_length, 4.0, 1e-4, "centroid chain length");
    assert!(
        path_length(&path) < centroid_length - 0.5,
        "funnel path {} must be strictly shorter than centroid chain {centroid_length}",
        path_length(&path)
    );
    assert_path_inside_mesh(&mesh, &path);
    assert_path_is_taut(&mesh, &path);
    assert_no_consecutive_duplicates(&path);
}

#[test]
fn u_corridor_funnel_hugs_both_inner_corners_exact() {
    let mesh = u_corridor();
    let start = point(0.5, 0.5);
    let goal = point(0.5, 2.5);
    let path = mesh.find_path(start, goal).expect("U corridor connects");
    assert_eq!(
        path,
        vec![start, point(4.0, 1.0), point(4.0, 2.0), goal],
        "taut path wraps around the inner wall corners"
    );
    let expected = 2.0 * (3.5_f32 * 3.5 + 0.5 * 0.5).sqrt() + 1.0;
    assert_close(path_length(&path), expected, 1e-4, "U corridor length");
    let centroid_length = centroid_chain_length(&mesh, &[0, 1, 2, 3, 4], start, goal);
    assert_close(centroid_length, 10.0, 1e-4, "centroid chain length");
    assert!(
        path_length(&path) < centroid_length,
        "funnel path must beat centroid chain"
    );
    assert_path_inside_mesh(&mesh, &path);
    assert_path_is_taut(&mesh, &path);
}

#[test]
fn serpentine_corridor_yields_four_corners_and_taut_path() {
    let mesh = serpentine_corridor();
    let start = point(0.5, 0.5);
    let goal = point(4.5, 4.5);
    let path = mesh.find_path(start, goal).expect("serpentine connects");
    assert_eq!(
        path,
        vec![
            start,
            point(4.0, 1.0),
            point(4.0, 2.0),
            point(1.0, 3.0),
            point(1.0, 4.0),
            goal,
        ],
        "four corners around the two inner walls"
    );
    let expected = 2.0 * (3.5_f32 * 3.5 + 0.5 * 0.5).sqrt() + 2.0 + 10.0_f32.sqrt();
    assert_close(path_length(&path), expected, 1e-4, "serpentine length");
    let chain = [0, 1, 2, 3, 4, 5, 6, 7, 8];
    let centroid_length = centroid_chain_length(&mesh, &chain, start, goal);
    assert!(
        path_length(&path) < centroid_length - 0.5,
        "funnel path {} must beat centroid chain {centroid_length}",
        path_length(&path)
    );
    assert_path_inside_mesh(&mesh, &path);
    assert_path_is_taut(&mesh, &path);
    assert_no_consecutive_duplicates(&path);
}

#[test]
fn triangulated_l_corridor_funnel_corner_exact() {
    let mesh = triangulated_l_corridor();
    let start = point(0.5, 0.5);
    let goal = point(2.5, 2.5);
    let path = mesh
        .find_path(start, goal)
        .expect("triangulated L connects");
    assert_eq!(path.len(), 3, "one corner expected, got {path:?}");
    assert_eq!(path[0], start);
    assert_eq!(path[1], point(2.0, 1.0), "corner is shared mesh vertex");
    assert_eq!(path[2], goal);
    let expected = 2.0 * 2.5_f32.sqrt();
    assert_close(path_length(&path), expected, 1e-4, "triangulated L length");
    assert_path_inside_mesh(&mesh, &path);
    assert_path_is_taut(&mesh, &path);
}

#[test]
fn unreachable_disconnected_islands_return_none() {
    let vertices = vec![
        point(0.0, 0.0),
        point(1.0, 0.0),
        point(1.0, 1.0),
        point(0.0, 1.0),
        point(5.0, 5.0),
        point(6.0, 5.0),
        point(6.0, 6.0),
        point(5.0, 6.0),
    ];
    let mesh = NavMesh::new(
        vertices,
        vec![
            poly(&[0, 1, 2, 3], &[None; 4]),
            poly(&[4, 5, 6, 7], &[None; 4]),
        ],
    )
    .expect("two isolated squares are valid");
    assert_eq!(mesh.find_path(point(0.5, 0.5), point(5.5, 5.5)), None);
    assert_eq!(mesh.find_path(point(5.5, 5.5), point(0.5, 0.5)), None);
    // Each island is navigable on its own.
    let local = mesh
        .find_path(point(0.2, 0.2), point(0.8, 0.8))
        .expect("same island path");
    assert_eq!(local, vec![point(0.2, 0.2), point(0.8, 0.8)]);
    assert_eq!(
        mesh.find_path(point(5.2, 5.2), point(5.8, 5.8)),
        Some(vec![point(5.2, 5.2), point(5.8, 5.8)])
    );
}

#[test]
fn outside_and_non_finite_endpoints_return_none() {
    let mesh = l_corridor();
    let inside_start = point(0.5, 0.5);
    let inside_goal = point(2.5, 2.5);
    assert_eq!(mesh.find_path(point(-1.0, 0.5), inside_goal), None);
    assert_eq!(mesh.find_path(inside_start, point(10.0, 10.0)), None);
    assert_eq!(
        mesh.find_path(point(1.9, 2.5), inside_goal),
        None,
        "in notch"
    );
    assert_eq!(
        mesh.find_path(point(f32::NAN, 0.5), inside_goal),
        None,
        "NaN x"
    );
    assert_eq!(
        mesh.find_path(inside_start, point(2.5, f32::INFINITY)),
        None,
        "infinite z"
    );
}

#[test]
fn start_equals_goal_inside_mesh_returns_singleton() {
    let mesh = single_square();
    let here = point(1.0, 0.5);
    assert_eq!(mesh.find_path(here, here), Some(vec![here]));
    let boundary = point(0.0, 1.0);
    assert_eq!(mesh.find_path(boundary, boundary), Some(vec![boundary]));
    let outside = point(5.0, 5.0);
    assert_eq!(mesh.find_path(outside, outside), None);
    assert_eq!(mesh.find_path(point(1.0, 0.5), point(1.0, f32::NAN)), None);
}

#[test]
fn polygon_at_boundary_epsilon_and_shared_edge_order() {
    let mesh = two_squares();
    // Shared edge x = 1 belongs to the lowest-index polygon (0).
    assert_eq!(mesh.polygon_at(point(1.0, 0.5)), Some(0));
    // Shared vertex (1, 1) is vertex of both polygons, lowest index wins.
    assert_eq!(mesh.polygon_at(point(1.0, 1.0)), Some(0));
    // Within perpendicular epsilon outside the outer edge counts as inside
    // (the right square's right border is x = 2).
    let inside_eps = mesh.polygon_at(point(2.0 + POINT_EPSILON * 0.5, 0.5));
    assert_eq!(inside_eps, Some(1));
    let outside_eps = mesh.polygon_at(point(2.0 + POINT_EPSILON * 10.0, 0.5));
    assert_eq!(outside_eps, None);
    // Points in the right-hand square only.
    assert_eq!(mesh.polygon_at(point(1.5, 0.5)), Some(1));
    assert_eq!(mesh.polygon_at(point(1.5, 1.5)), None);
}

#[test]
fn validation_rejects_empty_and_bad_vertices() {
    assert_eq!(
        NavMesh::new(Vec::new(), vec![poly(&[0, 1, 2], &[None; 3])]),
        Err(NavMeshError::NoVertices)
    );
    assert_eq!(
        NavMesh::new(vec![point(0.0, 0.0)], Vec::new()),
        Err(NavMeshError::NoPolygons)
    );
    let vertices = vec![point(0.0, 0.0), point(f32::NAN, 0.0), point(0.0, 1.0)];
    assert_eq!(
        NavMesh::new(vertices, vec![poly(&[0, 1, 2], &[None; 3])]),
        Err(NavMeshError::NonFiniteVertex { vertex: 1 })
    );
}

#[test]
fn validation_rejects_polygon_structure_errors() {
    let square = vec![
        point(0.0, 0.0),
        point(1.0, 0.0),
        point(1.0, 1.0),
        point(0.0, 1.0),
    ];
    assert_eq!(
        NavMesh::new(square.clone(), vec![poly(&[0, 1], &[None, None])]),
        Err(NavMeshError::TooFewVertices {
            polygon: 0,
            count: 2
        })
    );
    assert_eq!(
        NavMesh::new(square.clone(), vec![poly(&[0, 1, 2, 3], &[None; 3])]),
        Err(NavMeshError::NeighborCountMismatch {
            polygon: 0,
            expected: 4,
            actual: 3
        })
    );
    assert_eq!(
        NavMesh::new(square.clone(), vec![poly(&[0, 1, 2, 9], &[None; 4])]),
        Err(NavMeshError::VertexOutOfRange {
            polygon: 0,
            vertex: 9
        })
    );
    assert_eq!(
        NavMesh::new(square.clone(), vec![poly(&[0, 1, 0, 2], &[None; 4])]),
        Err(NavMeshError::DuplicateVertex {
            polygon: 0,
            vertex: 0
        })
    );
    let coincident = vec![
        point(0.0, 0.0),
        point(1.0, 0.0),
        point(1.0, 0.0),
        point(0.0, 1.0),
    ];
    assert_eq!(
        NavMesh::new(coincident, vec![poly(&[0, 1, 2, 3], &[None; 4])]),
        Err(NavMeshError::ZeroLengthEdge {
            polygon: 0,
            edge: 1
        })
    );
}

#[test]
fn validation_rejects_winding_area_and_convexity() {
    let square = vec![
        point(0.0, 0.0),
        point(1.0, 0.0),
        point(1.0, 1.0),
        point(0.0, 1.0),
    ];
    assert_eq!(
        NavMesh::new(square, vec![poly(&[3, 2, 1, 0], &[None; 4])]),
        Err(NavMeshError::NotCounterClockwise { polygon: 0 })
    );
    let collinear = vec![point(0.0, 0.0), point(1.0, 0.0), point(2.0, 0.0)];
    assert_eq!(
        NavMesh::new(collinear, vec![poly(&[0, 1, 2], &[None; 3])]),
        Err(NavMeshError::ZeroArea { polygon: 0 })
    );
    // Counter-clockwise dart with a reflex vertex at (2, 1).
    let concave = vec![
        point(0.0, 0.0),
        point(4.0, 0.0),
        point(2.0, 1.0),
        point(4.0, 4.0),
        point(0.0, 4.0),
    ];
    assert_eq!(
        NavMesh::new(concave, vec![poly(&[0, 1, 2, 3, 4], &[None; 5])]),
        Err(NavMeshError::NonConvexPolygon { polygon: 0 })
    );
}

#[test]
fn validation_rejects_neighbor_link_errors() {
    let vertices = vec![
        point(0.0, 0.0),
        point(1.0, 0.0),
        point(1.0, 1.0),
        point(0.0, 1.0),
        point(2.0, 0.0),
        point(2.0, 1.0),
    ];
    assert_eq!(
        NavMesh::new(
            vertices[..4].to_vec(),
            vec![poly(&[0, 1, 2, 3], &[Some(5), None, None, None])]
        ),
        Err(NavMeshError::NeighborOutOfRange {
            polygon: 0,
            edge: 0,
            neighbor: 5
        })
    );
    assert_eq!(
        NavMesh::new(
            vertices[..4].to_vec(),
            vec![poly(&[0, 1, 2, 3], &[Some(0), None, None, None])]
        ),
        Err(NavMeshError::SelfNeighbor {
            polygon: 0,
            edge: 0
        })
    );
    // Left square names the right square across its bottom edge, which is
    // not shared with the right square.
    assert_eq!(
        NavMesh::new(
            vertices.clone(),
            vec![
                poly(&[0, 1, 2, 3], &[Some(1), None, None, None]),
                poly(&[1, 4, 5, 2], &[None; 4]),
            ]
        ),
        Err(NavMeshError::NeighborEdgeMismatch {
            polygon: 0,
            edge: 0,
            neighbor: 1
        })
    );
    // Correct reversed edge exists, but the right square does not link back.
    assert_eq!(
        NavMesh::new(
            vertices,
            vec![
                poly(&[0, 1, 2, 3], &[None, Some(1), None, None]),
                poly(&[1, 4, 5, 2], &[None; 4]),
            ]
        ),
        Err(NavMeshError::AsymmetricNeighbor {
            polygon: 0,
            edge: 1,
            neighbor: 1
        })
    );
}

#[test]
fn from_triangles_rejects_degenerate_and_duplicate_edges() {
    assert_eq!(
        NavMesh::from_triangles(Vec::new(), &[[0, 1, 2]]),
        Err(NavMeshError::NoVertices)
    );
    let unit = vec![
        point(0.0, 0.0),
        point(1.0, 0.0),
        point(0.0, 1.0),
        point(1.0, 1.0),
    ];
    assert_eq!(
        NavMesh::from_triangles(unit.clone(), &[]),
        Err(NavMeshError::NoPolygons)
    );
    let collinear = vec![point(0.0, 0.0), point(1.0, 0.0), point(2.0, 0.0)];
    assert_eq!(
        NavMesh::from_triangles(collinear, &[[0, 1, 2]]),
        Err(NavMeshError::ZeroArea { polygon: 0 })
    );
    let clockwise = vec![point(0.0, 0.0), point(0.0, 1.0), point(1.0, 0.0)];
    assert_eq!(
        NavMesh::from_triangles(clockwise, &[[0, 1, 2]]),
        Err(NavMeshError::NotCounterClockwise { polygon: 0 })
    );
    assert_eq!(
        NavMesh::from_triangles(unit.clone(), &[[0, 1, 1]]),
        Err(NavMeshError::DuplicateVertex {
            polygon: 0,
            vertex: 1
        })
    );
    assert_eq!(
        NavMesh::from_triangles(unit.clone(), &[[0, 1, 5]]),
        Err(NavMeshError::VertexOutOfRange {
            polygon: 0,
            vertex: 5
        })
    );
    // Two CCW triangles sharing the directed edge 0 -> 1 (one above, one
    // below the diagonal would need opposite directions; both using 0 -> 1
    // is a duplicate directed edge).
    assert_eq!(
        NavMesh::from_triangles(unit, &[[0, 1, 2], [0, 1, 3]]),
        Err(NavMeshError::DuplicateEdge {
            vertex_a: 0,
            vertex_b: 1
        })
    );
}

#[test]
fn equal_cost_queries_reproduce_identical_paths_bit_for_bit() {
    let serpentine = serpentine_corridor();
    let start = point(0.5, 0.5);
    let goal = point(4.5, 4.5);
    let first = serpentine.find_path(start, goal).expect("connected");
    let second = serpentine.find_path(start, goal).expect("connected");
    assert_eq!(first, second);
    for (a, b) in first.iter().zip(second.iter()) {
        assert_eq!(a.x.to_bits(), b.x.to_bits());
        assert_eq!(a.z.to_bits(), b.z.to_bits());
    }

    let grid = grid_2x2_triangles();
    let queries = [
        (point(0.1, 0.3), point(1.9, 0.3)),
        (point(1.9, 1.7), point(0.2, 0.2)),
        (point(0.5, 1.5), point(1.5, 0.5)),
    ];
    for (start, goal) in queries {
        let first = grid.find_path(start, goal).expect("grid connected");
        let second = grid.find_path(start, goal).expect("grid connected");
        assert_eq!(first, second, "query {start:?} -> {goal:?}");
        assert_path_inside_mesh(&grid, &first);
    }
}

#[test]
fn taut_paths_stay_inside_mesh_across_fixtures() {
    let cases: [(NavMesh, Vec3, Vec3); 4] = [
        (l_corridor(), point(0.5, 0.5), point(2.5, 2.5)),
        (u_corridor(), point(0.5, 0.5), point(0.5, 2.5)),
        (serpentine_corridor(), point(0.5, 0.5), point(4.5, 4.5)),
        (grid_2x2_triangles(), point(0.2, 1.8), point(1.8, 0.2)),
    ];
    for (mesh, start, goal) in cases {
        let path = mesh.find_path(start, goal).expect("fixture connects");
        assert_path_inside_mesh(&mesh, &path);
        assert_path_is_taut(&mesh, &path);
        assert_no_consecutive_duplicates(&path);
        assert_eq!(path[0], start);
        assert_eq!(path[path.len() - 1], goal);
        // Every path segment approach the mesh must never exceed the
        // centroid chain of the same deterministic corridor.
        assert!(path.len() >= 2);
        assert!(path_length(&path) > 0.0);
    }
}
