//! Longitudinal trim: closed forms for linear coefficients, bisection and
//! mercury's root solver for a table-driven nonlinear model, stall, step
//! limiting, and the traced trim's derivatives in the flight condition.

#![allow(clippy::float_cmp)] // Exactly representable results compare exactly.

use atlas::table::Table1;
use mercury::Function;
use mercury::root::{RootOptions, RootSolver};
use mercury::testing::{Options, assert_differentiable};
use mercury::{Float, model};
use vulcan::trim::{MAX_STEP_RAD, required_lift_coefficient, trim_alpha, trim_longitudinal};

// Linear lift and pitching moment, per rad.
const CL0: f64 = 0.28;
const CL_ALPHA: f64 = 3.45;
const CL_DELTA: f64 = 0.36;
const CM0: f64 = -0.02;
const CM_ALPHA: f64 = -0.38;
const CM_DELTA: f64 = -0.5;

fn cl_linear<T: Float>(alpha: T, delta: T) -> T {
    alpha * CL_ALPHA + delta * CL_DELTA + CL0
}

fn cm_linear<T: Float>(alpha: T, delta: T) -> T {
    alpha * CM_ALPHA + delta * CM_DELTA + CM0
}

/// Lift that stalls past 14° (`C_L,max` 1.123), from a table.
fn lift_table() -> Table1<6> {
    Table1::new(
        [-10.0, 0.0, 10.0, 14.0, 18.0, 25.0].map(f64::to_radians),
        [-0.322, 0.28, 0.882, 1.123, 0.95, 0.8],
    )
    .unwrap()
}

/// A nonlinear model: tabulated lift plus elevator, and a pitching moment
/// with a quadratic term.
fn cl_table<T: Float>(alpha: T, delta: T) -> T {
    lift_table().eval(alpha) + delta * CL_DELTA
}

fn cm_quadratic<T: Float>(alpha: T, delta: T) -> T {
    cm_linear(alpha, delta) + alpha * alpha * 0.8
}

#[test]
fn required_lift_coefficient_is_load_over_dynamic_pressure_and_area() {
    assert_eq!(required_lift_coefficient(1_000.0, 2.0, 500.0, 0.5), 8.0);
}

#[test]
fn linear_lift_trims_to_the_closed_form() {
    let cl = |a: f64| cl_linear(a, 0.0);
    for cl_req in [-0.2, 0.0, 0.3, 0.6] {
        let trim = trim_alpha(cl, cl_req, 0.05, 4);
        let want = (cl_req - CL0) / CL_ALPHA;
        assert!((trim.alpha_rad - want).abs() < 1e-14, "{cl_req}");
        assert!(trim.lift_residual.abs() < 1e-14);
    }
}

#[test]
fn linear_lift_and_moment_trim_to_cramers_rule() {
    for cl_req in [0.2, 0.6, 0.9] {
        let trim = trim_longitudinal(cl_linear, cm_linear, cl_req, 0.0, 0.0, 6);
        // CL_α α + CL_δ δ = C_L,req - CL0 and Cm_α α + Cm_δ δ = -Cm0.
        let det = CL_ALPHA * CM_DELTA - CL_DELTA * CM_ALPHA;
        let (b1, b2) = (cl_req - CL0, -CM0);
        let alpha = (b1 * CM_DELTA - CL_DELTA * b2) / det;
        let delta = (CL_ALPHA * b2 - b1 * CM_ALPHA) / det;
        assert!((trim.alpha_rad - alpha).abs() < 1e-14, "{cl_req}");
        assert!((trim.delta_rad - delta).abs() < 1e-14, "{cl_req}");
        assert!(trim.lift_residual.abs() < 1e-14 && trim.moment_residual.abs() < 1e-14);
    }
}

#[test]
fn table_lift_trims_to_the_bisected_angle() {
    let table = lift_table();
    for cl_req in [-0.1, 0.5, 0.95, 1.1] {
        let trim = trim_alpha(|a: f64| table.eval(a), cl_req, 0.0, 12);
        // Bisection on the rising branch, below the 14° stall.
        let (mut lo, mut hi) = (-0.2, 14_f64.to_radians());
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            if table.eval(mid) < cl_req {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        assert!((trim.alpha_rad - lo).abs() < 1e-12, "{cl_req}");
        assert!(trim.lift_residual.abs() < 1e-12);
    }
}

#[test]
fn nonlinear_trim_matches_mercurys_root_solver() {
    let f = Function::trace("trim", &[("x", 2)], &["r"], |x| {
        let (a, d) = (x[0][0], x[0][1]);
        vec![vec![cl_table(a, d) - 0.7, cm_quadratic(a, d)]]
    })
    .unwrap();
    let reference = RootSolver::new(&f, RootOptions::default())
        .unwrap()
        .solve(&[0.0, 0.0])
        .unwrap();
    let trim = trim_longitudinal(cl_table, cm_quadratic, 0.7, 0.0, 0.0, 12);
    assert!((trim.alpha_rad - reference.x[0]).abs() < 1e-10);
    assert!((trim.delta_rad - reference.x[1]).abs() < 1e-10);
    assert!(trim.lift_residual.abs() < 1e-12 && trim.moment_residual.abs() < 1e-12);
}

#[test]
fn above_maximum_lift_it_stops_near_stall_with_a_residual() {
    let table = lift_table();
    let trim = trim_alpha(|a: f64| table.eval(a), 1.4, 0.0, 30);
    assert!(trim.alpha_rad.is_finite());
    assert!(trim.lift_residual < -0.2, "{trim:?}");
    assert!((trim.alpha_rad.to_degrees() - 14.0).abs() < 6.0, "{trim:?}");
}

#[test]
fn steps_are_limited() {
    let cl = |a: f64| cl_linear(a, 0.0);
    // The solution is 0.5 rad away; one step goes only MAX_STEP_RAD.
    let one = trim_alpha(cl, CL0 + 0.5 * CL_ALPHA, 0.0, 1);
    assert!((one.alpha_rad - MAX_STEP_RAD).abs() < 1e-15);
    let enough = trim_alpha(cl, CL0 + 0.5 * CL_ALPHA, 0.0, 7);
    assert!((enough.alpha_rad - 0.5).abs() < 1e-14);
    // In 2-D the whole step shrinks, so it keeps Newton's direction: one
    // limited step points the same way as the full linear solution.
    let trim = trim_longitudinal(cl_linear, cm_linear, 2.0, 0.0, 0.0, 1);
    let full = trim_longitudinal(cl_linear, cm_linear, 2.0, 0.0, 0.0, 40);
    let largest = trim.alpha_rad.abs().max(trim.delta_rad.abs());
    assert!((largest - MAX_STEP_RAD).abs() < 1e-15);
    let cross = trim.alpha_rad * full.delta_rad - trim.delta_rad * full.alpha_rad;
    assert!(cross.abs() < 1e-9, "{trim:?} vs {full:?}");
    // A control that moves neither lift nor moment leaves J singular: the
    // step stays finite and bounded instead of dividing by zero.
    let lift_only = |a: f64, _: f64| CL0 + CL_ALPHA * a;
    let moment_only = |a: f64, _: f64| CM0 + CM_ALPHA * a;
    let stuck = trim_longitudinal(lift_only, moment_only, 0.6, 0.0, 0.0, 5);
    assert!(stuck.alpha_rad.is_finite() && stuck.delta_rad.is_finite());
    assert!(
        stuck.alpha_rad.abs() <= 5.0 * MAX_STEP_RAD && stuck.delta_rad.abs() <= 5.0 * MAX_STEP_RAD
    );
    // A flat curve does not divide by zero.
    let flat = trim_alpha(|_: f64| 0.5, 0.6, 0.0, 3);
    assert!(flat.alpha_rad.is_finite() && flat.alpha_rad.abs() <= 3.0 * MAX_STEP_RAD);
}

#[test]
fn traces_with_derivatives_in_the_flight_condition() {
    // Trim as a function of the required lift coefficient and the
    // moment offset: smooth, with steps inside the limit near the guess.
    let m = model!(|x| {
        let cm = |a: T, d: T| cm_linear(a, d) + a * a * 0.8 + x[1];
        let cl = |a: T, d: T| cl_linear(a, d) + a * a * a * -2.0;
        let two = trim_longitudinal(cl, cm, x[0], T::from(0.08), T::from(-0.1), 8);
        let one = trim_alpha(|a: T| cl(a, T::zero()), x[0], T::from(0.08), 8);
        vec![two.alpha_rad, two.delta_rad, one.alpha_rad]
    });
    let points: [&[f64]; 3] = [&[0.6, 0.0], &[0.5, 0.01], &[0.7, -0.01]];
    assert_differentiable(&m, &points, &Options::default());
}
