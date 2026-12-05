//! Fastest cruise over 100 km for a range of air densities: one
//! `solve_sweep`, warm-starting each density from the previous optimum.

use mercury::opti::{Opti, SolveOptions, SweepResult, Var};

/// Distance [m].
pub const DISTANCE: f64 = 100e3;
/// Wing area [m²].
pub const S: f64 = 16.0;
/// Parasitic drag coefficient.
pub const CD0: f64 = 0.02;
/// Available power [W].
pub const POWER: f64 = 150_000.0;

/// Power to fly at speed `v` in air of density `rho`: drag times speed.
pub fn power_required<T: mercury::Scalar>(rho: T, v: T) -> T {
    rho * v * v * v * (0.5 * S * CD0)
}

/// The analytic optimum: the speed at which the required power equals the
/// available power.
pub fn max_speed(rho: f64) -> f64 {
    (POWER / (0.5 * rho * S * CD0)).cbrt()
}

/// Minimum flight time over `densities`; returns the sweep and the speed
/// variable's value at each point (`None` where a point failed).
///
/// # Errors
/// Any error from building the problem or starting the sweep.
pub fn sweep(densities: &[f64]) -> mercury::Result<(SweepResult, Vec<Option<f64>>)> {
    let mut opti = Opti::new();
    let rho = opti.parameter(1.225)?;
    let v = opti.variable(Var::new(50.0).lower(10.0))?;
    opti.minimize(DISTANCE / v);
    opti.subject_to_le(power_required(rho, v), POWER)?;
    let result = opti.solve_sweep(rho, densities, &SolveOptions::default())?;
    let speeds = result.values(v)?;
    Ok((result, speeds))
}

fn main() -> mercury::Result<()> {
    let densities: Vec<f64> = (0..9).map(|i| 1.225 - 0.1 * f64::from(i)).collect();
    let (result, speeds) = sweep(&densities)?;
    println!(
        "{:>8} {:>10} {:>10} {:>6}",
        "rho", "V [m/s]", "time [min]", "iters"
    );
    for (i, rho) in densities.iter().enumerate() {
        match (speeds[i], result.iterations()[i]) {
            (Some(v), iters) => println!(
                "{rho:8.3} {v:10.2} {:10.2} {:>6}",
                DISTANCE / v / 60.0,
                iters.map_or_else(|| "-".to_owned(), |n| n.to_string())
            ),
            (None, _) => println!("{rho:8.3} failed: {:?}", result.errors()[i]),
        }
    }
    println!("total iterations: {}", result.total_iterations());
    Ok(())
}
