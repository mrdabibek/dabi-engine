//! Integration scenarios: grid A* waypoints followed by steering, and a
//! pursuit intercept of a moving target. Pure simulation loops over plain
//! data — no ECS, no physics, no rendering.

use dabi_game_ai::{GridNav, Steering, pursuit};
use dabi_math::Vec3;

/// Builds the single-width snake-corridor maze used by the waypoint scenario.
///
/// ```text
/// y=0: S . # . G
/// y=1: # . # . #
/// y=2: # . # . #
/// y=3: # . . . #
/// ```
fn snake_grid() -> GridNav {
    let rows = ["..#..", "#.#.#", "#.#.#", "#...#"];
    let width = rows[0].len();
    let mut blocked = Vec::with_capacity(width * rows.len());
    for row in rows {
        blocked.extend(row.bytes().map(|b| b == b'#'));
    }
    GridNav::new(width, rows.len(), blocked).expect("snake maze is valid")
}

#[allow(
    clippy::cast_precision_loss,
    reason = "test grid coordinates are tiny (< 2^24)"
)]
fn cell_to_world(cell: (usize, usize)) -> Vec3 {
    Vec3::new(cell.0 as f32, 0.0, cell.1 as f32)
}

#[test]
fn astar_waypoints_followed_by_steering_reach_goal() {
    let grid = snake_grid();
    let path = grid
        .find_path((0, 0), (4, 0))
        .expect("snake corridor connects start to goal");
    assert_eq!(path.len(), 11, "11 cells / 10 steps around the snake");

    let agent = Steering::new(3.0, 30.0);
    let mut pos = cell_to_world(path[0]);
    let mut vel = Vec3::ZERO;
    let dt = 0.02_f32;
    let switch_radius = 0.35_f32;

    let mut waypoint = 1_usize;
    let mut steps = 0_usize;
    let max_steps = 20_000_usize;
    while steps < max_steps {
        let target = cell_to_world(path[waypoint]);
        let is_final = waypoint == path.len() - 1;
        let desired = if is_final {
            agent.arrive(pos, target, 1.5)
        } else {
            agent.seek(pos, target)
        };
        let (new_pos, new_vel) = agent.integrate(pos, vel, desired, dt);
        pos = new_pos;
        vel = new_vel;
        steps += 1;

        if !is_final && (pos - target).length() <= switch_radius {
            waypoint += 1;
        }
        if is_final && (pos - target).length() <= 0.2 {
            break;
        }
    }

    let goal = cell_to_world((4, 0));
    let final_error = (pos - goal).length();
    assert!(
        final_error <= 0.25,
        "agent must reach the goal: pos {pos:?}, error {final_error} after {steps} steps"
    );
    assert_eq!(waypoint, path.len() - 1, "every waypoint was visited");
}

#[test]
fn pursuit_intercepts_moving_target() {
    // Target crosses at constant velocity; the pursuer re-aims with
    // `pursuit` every step and integrates under force/speed limits.
    let agent = Steering::new(10.0, 60.0);
    let target_vel = Vec3::new(0.0, 0.0, 5.0);
    let mut pursuer_pos = Vec3::ZERO;
    let mut pursuer_vel = Vec3::ZERO;
    let mut target_pos = Vec3::new(30.0, 0.0, 0.0);
    let dt = 0.02_f32;

    let mut intercepted_at: Option<usize> = None;
    for step in 0..20_000_usize {
        let desired = pursuit(pursuer_pos, 10.0, target_pos, target_vel);
        let (new_pos, new_vel) = agent.integrate(pursuer_pos, pursuer_vel, desired, dt);
        pursuer_pos = new_pos;
        pursuer_vel = new_vel;
        target_pos += target_vel * dt;
        if (pursuer_pos - target_pos).length() <= 0.75 {
            intercepted_at = Some(step);
            break;
        }
    }

    assert!(
        intercepted_at.is_some(),
        "pursuer must intercept: pursuer {pursuer_pos:?}, target {target_pos:?}"
    );
}

#[test]
fn grid_and_perception_compose_for_a_guarded_goal() {
    // External-API check: path around a wall, then confirm the goal cell is
    // only "seen" once the observer faces it.
    let grid = GridNav::open(5, 5).expect("5x5 grid is valid");
    let path = grid.find_path((0, 0), (4, 4)).expect("connected");
    assert_eq!(path.len(), 9, "8 Manhattan steps + start cell");
    assert_eq!(
        grid.smooth_path(&path),
        vec![(0, 0), (4, 4)],
        "open grid: string pulling collapses the Manhattan path to one segment"
    );

    let goal = cell_to_world((4, 4));
    assert!(dabi_game_ai::visible_to(
        Vec3::ZERO,
        Vec3::new(1.0, 0.0, 1.0),
        goal,
        10.0,
        0.5,
    ));
    assert!(!dabi_game_ai::visible_to(
        Vec3::ZERO,
        Vec3::NEG_X,
        goal,
        10.0,
        0.5,
    ));
}
