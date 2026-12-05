//! Brachistochrone by direct collocation: the fastest frictionless path
//! from (0, 10) to (10, 5) for a bead released from rest. The dynamics are
//! generic code, so the same function checks the optimum natively.

use std::f64::consts::PI;

use mercury::Scalar;
use mercury::opti::{Opti, SolveOptions, Var};
use mercury::transcription::{CollocationOptions, CollocationScheme, DirectCollocation, FinalTime};

/// Standard gravity [m/s²].
pub const G: f64 = 9.806_65;

/// `(ẋ, ẏ, v̇)` for state `(x, y, v)` and path angle `theta` from the
/// downward vertical; `y` points up.
pub fn dynamics<T: Scalar>(state: &[T], theta: T) -> Vec<T> {
    let v = state[2];
    vec![v * theta.sin(), -v * theta.cos(), theta.cos() * G]
}

/// The optimal path at the nodes.
#[derive(Debug)]
pub struct Trajectory {
    /// Optimal travel time [s].
    pub time: f64,
    /// Horizontal position [m].
    pub x: Vec<f64>,
    /// Height [m].
    pub y: Vec<f64>,
    /// Speed [m/s].
    pub v: Vec<f64>,
    /// Path angle from the downward vertical [rad].
    pub theta: Vec<f64>,
}

/// Solves the minimum-time problem on `n_nodes` nodes.
///
/// # Errors
/// Any error from building or solving the problem.
pub fn solve(scheme: CollocationScheme, n_nodes: usize) -> mercury::Result<Trajectory> {
    let mut opti = Opti::new();
    let time = opti.variable(Var::new(2.0).bounds(0.5, 10.0))?;
    let mut dc = DirectCollocation::new(
        &mut opti,
        3,
        1,
        0.0,
        FinalTime::Free(time),
        &CollocationOptions { scheme, n_nodes },
    )?;
    dc.add_dynamics(&mut opti, |s, u, _t| dynamics(s, u[0]))?;
    dc.set_initial_state(&mut opti, &[0.0, 10.0, 0.0])?;
    dc.set_final_state_component(&mut opti, 0, 10.0)?;
    dc.set_final_state_component(&mut opti, 1, 5.0)?;
    dc.guess_state(&mut opti, 0, 0.0, 10.0)?;
    dc.guess_state(&mut opti, 1, 10.0, 5.0)?;
    dc.guess_state(&mut opti, 2, 0.0, 10.0)?;
    dc.guess_control(&mut opti, 0, PI / 4.0)?;
    opti.subject_to_lower(&dc.state_trajectory(2)?, 0.0)?;
    opti.subject_to_bounds(&dc.control_trajectory(0)?, 0.0, PI)?;
    opti.minimize(time);

    let sol = opti.solve(&SolveOptions::default())?;
    Ok(Trajectory {
        time: sol.value(time)?,
        x: sol.values(&dc.state_trajectory(0)?)?,
        y: sol.values(&dc.state_trajectory(1)?)?,
        v: sol.values(&dc.state_trajectory(2)?)?,
        theta: sol.values(&dc.control_trajectory(0)?)?,
    })
}

fn main() -> mercury::Result<()> {
    let path = solve(CollocationScheme::HermiteSimpson, 41)?;
    println!("optimal time {:.6} s (cycloid: 1.801603 s)", path.time);
    println!(
        "{:>8} {:>8} {:>8} {:>8} {:>8}",
        "t", "x", "y", "v", "θ [deg]"
    );
    let last = path.x.len() - 1;
    for k in (0..=last).step_by(8) {
        let t = path.time * f64::from(u32::try_from(k).unwrap_or(u32::MAX))
            / f64::from(u32::try_from(last).unwrap_or(u32::MAX));
        println!(
            "{t:8.4} {:8.4} {:8.4} {:8.4} {:8.2}",
            path.x[k],
            path.y[k],
            path.v[k],
            path.theta[k].to_degrees()
        );
    }
    // The same generic dynamics, evaluated natively: speed and height obey
    // energy conservation, v · v̇ = -g · ẏ.
    let rates = dynamics(
        &[path.x[last], path.y[last], path.v[last]],
        path.theta[last],
    );
    println!(
        "energy rate residual at the end: {:.2e}",
        path.v[last] * rates[2] + G * rates[1]
    );
    Ok(())
}
