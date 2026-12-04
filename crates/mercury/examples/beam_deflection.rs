//! Cantilever beam under uniform load: the Euler-Bernoulli equations,
//! discretized with the trapezoidal rule, solved as equality constraints and
//! compared with the analytic deflection `w = q x^2 (x^2 - 4Lx + 6L^2) / 24EI`.

use mercury::opti::{Opti, SolveOptions, Var};

fn main() -> mercury::Result<()> {
    let nodes = 20_u32;
    let length = 5.0; // [m]
    let stiffness = 1.1e4; // EI [N m^2]
    let load = 110.0; // q [N/m]
    let dx = length / f64::from(nodes - 1);
    let half = 0.5 * dx;
    let n = nodes as usize;

    let mut opti = Opti::new();
    let shear = opti.variables(Var::vector(n, 0.0))?; // [N]
    let moment = opti.variables(Var::vector(n, 0.0))?; // [N m]
    let slope = opti.variables(Var::vector(n, 0.0))?; // [rad]
    let deflection = opti.variables(Var::vector(n, 0.0))?; // [m]
    for i in 0..n - 1 {
        let j = i + 1;
        opti.subject_to_eq(shear[i], shear[j] + load * dx)?;
        opti.subject_to_eq(moment[i], moment[j] + (shear[i] + shear[j]) * half)?;
        opti.subject_to_eq(
            slope[j],
            slope[i] + (moment[i] + moment[j]) * (half / stiffness),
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
    let solved = sol.values(&deflection)?;

    println!(
        "{:>8} {:>12} {:>12} {:>10}",
        "x [m]", "w [m]", "exact [m]", "err [cm]"
    );
    let mut max_error: f64 = 0.0;
    for (node, w) in (0..nodes).zip(solved) {
        let x = dx * f64::from(node);
        let exact =
            load / (24.0 * stiffness) * x * x * (x * x - 4.0 * length * x + 6.0 * length * length);
        max_error = max_error.max((w - exact).abs());
        if node % 3 == 0 || node == nodes - 1 {
            println!(
                "{x:>8.3} {w:>12.6} {exact:>12.6} {:>10.4}",
                (w - exact) * 100.0
            );
        }
    }
    println!(
        "max error {:.4} cm after {} iterations",
        max_error * 100.0,
        sol.iterations().unwrap_or_default()
    );
    Ok(())
}
