//! Tables loaded from CSV files at start-up, then evaluated natively and
//! traced with derivatives: a thrust curve (1-D) and a drag coefficient
//! table (2-D), as Metis' `table_from_file_demo`.

use std::fmt::Write as _;

use mercury::interp::{Extrapolation, Interpolator, Method};
use mercury::{Function, Result};

fn main() -> Result<()> {
    let dir = std::env::temp_dir();
    let file_1d = dir.join(format!("mercury_thrust_{}.csv", std::process::id()));
    let file_2d = dir.join(format!("mercury_cd_{}.csv", std::process::id()));

    // Sample files; a real application ships its aero and engine tables.
    let mut thrust_csv = String::from("throttle,thrust_kN\n");
    for i in 0..=10 {
        let throttle = 0.1 * f64::from(i);
        writeln!(thrust_csv, "{throttle},{}", 100.0 * throttle * throttle)
            .expect("writing to a String");
    }
    std::fs::write(&file_1d, thrust_csv).map_err(|e| mercury::Error::Io(e.to_string()))?;
    let cd = |alpha: f64, mach: f64| 0.02 + 0.001 * alpha * alpha + 0.1 * (mach - 0.8).powi(2);
    let machs = [0.2, 0.4, 0.6, 0.8, 1.0];
    let mut cd_csv = String::from(",0.2,0.4,0.6,0.8,1.0\n");
    for alpha in (0..=20).step_by(5).map(f64::from) {
        cd_csv += &alpha.to_string();
        for mach in machs {
            write!(cd_csv, ",{}", cd(alpha, mach)).expect("writing to a String");
        }
        cd_csv.push('\n');
    }
    std::fs::write(&file_2d, cd_csv).map_err(|e| mercury::Error::Io(e.to_string()))?;

    // 1-D: thrust against throttle. A cubic B-spline is exact on the
    // quadratic data.
    let thrust = Interpolator::read_csv(&file_1d, Method::BSpline)?;
    println!("thrust table: {} points", thrust.grids()[0].len());
    let q = 0.75;
    let native = thrust.eval(&[q])?;
    let thrust_fn = Function::trace("thrust", &[("throttle", 1)], &["thrust"], |x| {
        vec![vec![thrust.eval(&x[0]).expect("one coordinate")]]
    })?;
    let traced = thrust_fn.eval(&[&[q]])?[0][(0, 0)];
    let slope = thrust_fn.jacobian(0, 0)?.eval(&[&[q]])?[0][(0, 0)];
    println!(
        "throttle {q}: thrust {native:.6} kN (exact {:.6}), traced {traced:.6}",
        100.0 * q * q
    );
    println!(
        "  d thrust / d throttle {slope:.6} (exact {:.6})",
        200.0 * q
    );
    assert!((native - 56.25).abs() < 1e-9 && (traced - native).abs() < 1e-12);
    assert!((slope - 150.0).abs() < 1e-8);

    // 2-D: drag coefficient against (alpha, Mach), quadratic in each.
    let cd_table = Interpolator::read_csv(&file_2d, Method::BSpline)?;
    let (alpha, mach) = (7.5, 0.65);
    let native = cd_table.eval(&[alpha, mach])?;
    let cd_fn = Function::trace("cd", &[("point", 2)], &["cd"], |x| {
        vec![vec![cd_table.eval(&x[0]).expect("two coordinates")]]
    })?;
    let gradient = cd_fn.jacobian(0, 0)?.eval(&[&[alpha, mach]])?.remove(0);
    let exact = [0.002 * alpha, 0.2 * (mach - 0.8)];
    println!(
        "alpha {alpha}, Mach {mach}: Cd {native:.6} (exact {:.6}), gradient [{:.6}, {:.6}] (exact [{:.6}, {:.6}])",
        cd(alpha, mach),
        gradient[(0, 0)],
        gradient[(0, 1)],
        exact[0],
        exact[1]
    );
    assert!((native - cd(alpha, mach)).abs() < 1e-12);
    assert!(
        (gradient[(0, 0)] - exact[0]).abs() < 1e-10 && (gradient[(0, 1)] - exact[1]).abs() < 1e-10
    );

    // Linear extrapolation with safety bounds, against the default clamp.
    let bounded = Interpolator::read_csv(&file_1d, Method::Linear)?
        .with_extrapolation(Extrapolation::Linear)?
        .with_output_bounds(Some(0.0), Some(150.0))?;
    let clamped = Interpolator::read_csv(&file_1d, Method::Linear)?;
    for throttle in [1.2, -0.1] {
        println!(
            "throttle {throttle}: extrapolated {:.6} kN, clamped {:.6} kN",
            bounded.eval(&[throttle])?,
            clamped.eval(&[throttle])?
        );
    }
    let extrap_fn = Function::trace("thrust_extrap", &[("throttle", 1)], &["thrust"], |x| {
        vec![vec![bounded.eval(&x[0]).expect("one coordinate")]]
    })?;
    let slope = extrap_fn.jacobian(0, 0)?.eval(&[&[1.2]])?[0][(0, 0)];
    println!("  d thrust / d throttle at 1.2: {slope:.6} (the end segment's slope)");
    assert!((bounded.eval(&[1.2])? - 138.0).abs() < 1e-9 && (slope - 190.0).abs() < 1e-9);

    std::fs::remove_file(&file_1d)
        .and_then(|()| std::fs::remove_file(&file_2d))
        .map_err(|e| mercury::Error::Io(e.to_string()))
}
