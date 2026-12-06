//! Cantilever beam under uniform load: the Euler-Bernoulli equations,
//! discretized with the trapezoidal rule, solved as equality constraints and
//! compared with the analytic deflection `w = q x^2 (x^2 - 4Lx + 6L^2) / 24EI`.
//!
//! `tests/optimization/opti.rs` includes this file and checks [`solve`] against the
//! analytic profile.

use mercury::opti::{Opti, SolveOptions, Var};

/// The beam and its discretization.
pub struct Beam {
    /// Number of nodes.
    pub nodes: u32,
    /// Length [m].
    pub length: f64,
    /// Bending stiffness EI [N m^2].
    pub stiffness: f64,
    /// Distributed load q [N/m].
    pub load: f64,
}

impl Default for Beam {
    fn default() -> Self {
        Self {
            nodes: 20,
            length: 5.0,
            stiffness: 1.1e4,
            load: 110.0,
        }
    }
}

/// Node positions and the solved deflection at each.
///
/// # Errors
/// Any error from building or solving the problem.
pub fn solve(beam: &Beam) -> mercury::Result<(Vec<f64>, Vec<f64>)> {
    let dx = beam.length / f64::from(beam.nodes - 1);
    let half = 0.5 * dx;
    let n = beam.nodes as usize;

    let mut opti = Opti::new();
    let shear = opti.variables(Var::vector(n, 0.0))?; // [N]
    let moment = opti.variables(Var::vector(n, 0.0))?; // [N m]
    let slope = opti.variables(Var::vector(n, 0.0))?; // [rad]
    let deflection = opti.variables(Var::vector(n, 0.0))?; // [m]
    for i in 0..n - 1 {
        let j = i + 1;
        opti.subject_to_eq(shear[i], shear[j] + beam.load * dx)?;
        opti.subject_to_eq(moment[i], moment[j] + (shear[i] + shear[j]) * half)?;
        opti.subject_to_eq(
            slope[j],
            slope[i] + (moment[i] + moment[j]) * (half / beam.stiffness),
        )?;
        opti.subject_to_eq(deflection[j], deflection[i] + (slope[i] + slope[j]) * half)?;
    }
    // Free tip: no shear or moment. Clamped root: no slope or deflection.
    opti.subject_to_eq(shear[n - 1], 0.0)?;
    opti.subject_to_eq(moment[n - 1], 0.0)?;
    opti.subject_to_eq(slope[0], 0.0)?;
    opti.subject_to_eq(deflection[0], 0.0)?;
    opti.minimize(deflection[n - 1]);

    let sol = opti.solve(&SolveOptions {
        max_iter: 100,
        ..SolveOptions::default()
    })?;
    let stations = (0..beam.nodes).map(|k| dx * f64::from(k)).collect();
    Ok((stations, sol.values(&deflection)?))
}

fn main() -> mercury::Result<()> {
    let beam = Beam::default();
    let (stations, deflection) = solve(&beam)?;
    let (q, ei, l) = (beam.load, beam.stiffness, beam.length);

    println!(
        "{:>8} {:>12} {:>12} {:>10}",
        "x [m]", "w [m]", "exact [m]", "err [cm]"
    );
    let mut max_error: f64 = 0.0;
    let last = stations.len() - 1;
    for (k, (x, w)) in stations.into_iter().zip(deflection).enumerate() {
        let exact = q / (24.0 * ei) * x * x * (x * x - 4.0 * l * x + 6.0 * l * l);
        max_error = max_error.max((w - exact).abs());
        if k % 3 == 0 || k == last {
            println!(
                "{x:>8.3} {w:>12.6} {exact:>12.6} {:>10.4}",
                (w - exact) * 100.0
            );
        }
    }
    println!("max error {:.4} cm", max_error * 100.0);
    Ok(())
}
