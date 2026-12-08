//! A climb through wind shear, optimized: where to put two waypoints
//! between 100 m and 2,000 m so the fuel burned against the headwind is
//! least. The cost is written once over `Float`; the survey evaluates it
//! in `f64`, and Mercury's `Opti` solves for the waypoints through the
//! same function. Then the MIL-F-8785C turbulence at the chosen heights.
//!
//! The port of the C++ Vulcan's `wind_optimization` demo, with its
//! power-law exponent of 1/4 and its cost model. That cost has a local
//! minimum at each corner of the feasible set; the C++ demo reported the
//! one its single solve reached, and this one solves from several starts.

use mercury::opti::{Opti, SolveOptions, Var};
use vulcan::turbulence::{Severity, Spectrum, mil_spec_params};
use vulcan::wind_profile::power_law_factor;

/// The C++ demo's shear: 10 m/s at 10 m, power law with exponent 1/4.
const REFERENCE_WIND_MPS: f64 = 10.0;
const REFERENCE_ALT_M: f64 = 10.0;
const EXPONENT: f64 = 0.25;
const CRUISE_SPEED_MPS: f64 = 100.0;
const START_M: f64 = 100.0;
const END_M: f64 = 2_000.0;

/// The headwind at `alt_m`, in m/s.
fn headwind_mps<T: atlas::Float>(alt_m: T) -> T {
    power_law_factor(alt_m, T::from(REFERENCE_ALT_M), T::from(EXPONENT)) * REFERENCE_WIND_MPS
}

/// Relative fuel rate: the airspeed needed to hold ground speed against a
/// headwind, squared, as drag is.
fn fuel_rate<T: atlas::Float>(headwind_mps: T) -> T {
    let ratio = (headwind_mps + CRUISE_SPEED_MPS) / CRUISE_SPEED_MPS;
    ratio * ratio
}

/// The trapezoidal fuel cost of climbing through waypoints `alt1_m` and
/// `alt2_m`.
fn mission_cost<T: atlas::Float>(alt1_m: T, alt2_m: T) -> T {
    let heights = [T::from(START_M), alt1_m, alt2_m, T::from(END_M)];
    let mut cost = T::zero();
    for pair in heights.windows(2) {
        let (low, high) = (pair[0], pair[1]);
        cost += (fuel_rate(headwind_mps(low)) + fuel_rate(headwind_mps(high))) * (high - low) * 0.5;
    }
    cost
}

fn main() -> mercury::Result<()> {
    println!("{:>8} {:>10} {:>10}", "alt m", "wind m/s", "fuel rate");
    for alt in (100..=1_900).step_by(300) {
        let wind = headwind_mps(f64::from(alt));
        println!("{alt:>8} {wind:>10.2} {:>10.4}", fuel_rate(wind));
    }

    let uniform = [
        START_M + (END_M - START_M) / 3.0,
        START_M + 2.0 * (END_M - START_M) / 3.0,
    ];
    let baseline = mission_cost(uniform[0], uniform[1]);
    println!();
    println!(
        "uniform climb: waypoints {:.0} m and {:.0} m, cost {baseline:.2}",
        uniform[0], uniform[1]
    );

    // The trapezoids under a concave fuel curve make the cost nonconvex:
    // each corner of the feasible set is a local minimum. The C++ demo
    // solved once from the uniform climb and stopped at one of them;
    // here the solver starts from each corner region and keeps the best.
    let mut best = (f64::INFINITY, 0.0, 0.0);
    println!();
    println!("{:>18} {:>18} {:>10}", "start m", "solution m", "cost");
    for start in [
        uniform,
        [300.0, 1_700.0],
        [1_100.0, 1_250.0],
        [250.0, 450.0],
    ] {
        let mut opti = Opti::new();
        let alt1 = opti.variable(Var::new(start[0]).bounds(200.0, 1_200.0))?;
        let alt2 = opti.variable(Var::new(start[1]).bounds(200.0, 1_800.0))?;
        opti.subject_to_ge(alt2 - alt1, 100.0)?;
        opti.minimize(mission_cost(alt1, alt2));
        let solution = opti.solve(&SolveOptions::default())?;
        let (a1, a2) = (solution.value(alt1)?, solution.value(alt2)?);
        let cost = mission_cost(a1, a2);
        println!(
            "{:>8.0} {:>9.0} {a1:>8.1} {a2:>9.1} {cost:>10.2}",
            start[0], start[1]
        );
        if cost < best.0 {
            best = (cost, a1, a2);
        }
    }
    let (cost, best1, best2) = best;
    println!(
        "best climb: waypoints {best1:.1} m and {best2:.1} m, cost {cost:.2}, {:.2}% below uniform",
        (baseline - cost) / baseline * 100.0
    );
    // A 5 m grid over the feasible set finds the same corner (3186.30).
    // The corner sits on the bounds, which the solver stops just inside.
    assert!((best1 - 200.0).abs() < 1e-2 && (best2 - 1_800.0).abs() < 1e-2);
    assert!((cost - 3_186.296_656_655).abs() < 1e-2);

    println!();
    println!("MIL-F-8785C moderate turbulence at the waypoints:");
    println!(
        "{:>8} {:>9} {:>9} {:>9} {:>9}",
        "alt m", "σu m/s", "σv m/s", "σw m/s", "Lu m"
    );
    for alt in [START_M, best1, best2, END_M] {
        let moderate = Severity::Moderate;
        let p = mil_spec_params(
            alt,
            moderate.wind_20ft_mps(),
            moderate.exceedance(),
            Spectrum::Dryden,
        );
        println!(
            "{alt:>8.1} {:>9.2} {:>9.2} {:>9.2} {:>9.1}",
            p.sigma_u_mps, p.sigma_v_mps, p.sigma_w_mps, p.l_u_m
        );
    }
    Ok(())
}
