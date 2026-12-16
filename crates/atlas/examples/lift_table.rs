//! A lift-coefficient map over Mach number and angle of attack, held in a
//! fixed-size `Table2` as flight code would: built once, then looked up
//! every step without allocating. The map comes from thin-airfoil lift
//! with the Prandtl-Glauert correction, `C_L = 2π α / √(1 - M²)`, sampled
//! on a coarse grid; the example prints the lookup against the formula and
//! shows what each extrapolation mode does past the grid's last angle.

use atlas::table::{Extrapolation, Table2, TableError};

/// Thin-airfoil lift slope with the Prandtl-Glauert compressibility
/// correction, per rad.
fn lift_slope(mach: f64) -> f64 {
    2.0 * core::f64::consts::PI / (1.0 - mach * mach).sqrt()
}

fn main() -> Result<(), TableError> {
    let mach = [0.2, 0.4, 0.6, 0.7];
    let alpha_deg = [-4.0, 0.0, 4.0, 8.0, 12.0];
    let alpha = alpha_deg.map(f64::to_radians);
    let values = mach.map(|m| alpha.map(|a| lift_slope(m) * a));
    let cl = Table2::new(mach, alpha, values)?;

    println!(
        "{:>5} {:>7} {:>9} {:>9} {:>9}",
        "Mach", "α (°)", "table", "formula", "error"
    );
    let mut worst: f64 = 0.0;
    for m in [0.25, 0.45, 0.65] {
        for a_deg in [-2.0, 3.0, 10.0] {
            let a = f64::to_radians(a_deg);
            let (looked_up, exact) = (cl.eval(m, a), lift_slope(m) * a);
            worst = worst.max((looked_up - exact).abs());
            println!(
                "{m:>5.2} {a_deg:>7.1} {looked_up:>9.4} {exact:>9.4} {:>9.1e}",
                looked_up - exact
            );
        }
    }
    // Linear in α, so the only error is from interpolating the lift
    // slope linearly in Mach between grid points.
    assert!(worst < 0.02, "worst error {worst}");

    // Past the last angle: held, or continued along the last cell.
    let beyond = f64::to_radians(16.0);
    let held = cl.eval(0.4, beyond);
    let continued = cl
        .with_extrapolation(Extrapolation::Linear)
        .eval(0.4, beyond);
    println!("at 16°, Mach 0.4: clamped {held:.4}, extrapolated {continued:.4}");
    assert!((held - lift_slope(0.4) * alpha[4]).abs() < 1e-12);
    assert!((continued - lift_slope(0.4) * beyond).abs() < 1e-12);
    Ok(())
}
