//! Aircraft drag minimization with `Opti`. The aerodynamic model is generic
//! code: the same functions evaluate the optimum natively afterwards.

use mercury::Scalar;
use mercury::opti::{Opti, SolveOptions, Var};

const RHO: f64 = 1.225; // Air density [kg/m^3]
const S: f64 = 16.0; // Wing area [m^2]
const CD0: f64 = 0.02; // Zero-lift drag coefficient
const K: f64 = 0.04; // Induced drag factor
const CL0: f64 = 0.1; // Lift coefficient at minimum drag
const W: f64 = 10_000.0; // Weight [N]

fn drag<T: Scalar>(v: T, cl: T) -> T {
    let q = v * v * (0.5 * RHO);
    q * S * ((cl - CL0).powi(2) * K + CD0)
}

fn lift<T: Scalar>(v: T, cl: T) -> T {
    v * v * (0.5 * RHO) * S * cl
}

fn main() -> mercury::Result<()> {
    let options = SolveOptions {
        max_iter: 100,
        ..SolveOptions::default()
    };

    // 1. Best lift-to-drag ratio at a fixed speed.
    let mut opti = Opti::new();
    let cl = opti.variable(Var::new(0.5).bounds(0.1, 2.0))?;
    let v = 100.0;
    opti.minimize(drag(v.into(), cl) / lift(v.into(), cl));
    let sol = opti.solve(&options)?;
    let cl_opt = sol.value(cl)?;
    let cl_exact = ((CD0 + K * CL0 * CL0) / K).sqrt();
    println!("max L/D:        CL = {cl_opt:.6} (analytic {cl_exact:.6})");
    drop(opti);

    // 2. Minimum drag in level flight (L = W).
    let mut opti = Opti::new();
    let v = opti.variable(Var::new(50.0).bounds(20.0, 150.0))?;
    let cl = opti.variable(Var::new(0.5).bounds(0.1, 1.8))?;
    opti.subject_to_eq(lift(v, cl), W)?;
    opti.minimize(drag(v, cl));
    let sol = opti.solve(&options)?;
    let (v_opt, cl_opt) = (sol.value(v)?, sol.value(cl)?);
    println!(
        "min drag:       V = {v_opt:.3} m/s, CL = {cl_opt:.4}, D = {:.2} N, L = {:.2} N",
        drag(v_opt, cl_opt),
        lift(v_opt, cl_opt)
    );
    drop(opti);

    // 3. Minimum power (D * V) in level flight.
    let mut opti = Opti::new();
    let v = opti.variable(Var::new(40.0).bounds(20.0, 150.0))?;
    let cl = opti.variable(Var::new(0.8).bounds(0.1, 1.8))?;
    opti.subject_to_eq(lift(v, cl), W)?;
    opti.minimize(drag(v, cl) * v);
    let sol = opti.solve(&options)?;
    let (v_opt, cl_opt) = (sol.value(v)?, sol.value(cl)?);
    println!(
        "min power:      V = {v_opt:.3} m/s, CL = {cl_opt:.4}, P = {:.1} W",
        drag(v_opt, cl_opt) * v_opt
    );
    Ok(())
}
