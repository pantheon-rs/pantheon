//! `Opti::solve_sweep`: agreement with independent solves, recorded
//! failures, and measured warm-start savings. Ports the sweep tests of
//! metis `tests/optimization/test_opti.cpp` and the `parametric_sweep`
//! example.

use mercury::opti::{Opti, SolveOptions, Var};
use mercury::{Error, Sym};

#[path = "../../examples/parametric_sweep.rs"]
#[allow(dead_code)]
mod example;

fn assert_near(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "{actual} differs from {expected} by more than {tol}"
    );
}

#[test]
fn sweep_finds_each_optimum() {
    let mut opti = Opti::new();
    let k = opti.parameter(1.0).unwrap();
    let x = opti.variable(Var::new(0.0)).unwrap();
    opti.minimize((x - k) * (x - k));
    let ks = [1.0, 2.0, 3.0, 4.0, 5.0];
    let result = opti.solve_sweep(k, &ks, &SolveOptions::default()).unwrap();
    assert!(result.all_converged());
    assert_eq!(result.len(), 5);
    assert_eq!(result.parameter_values(), ks);
    for (value, k) in result.values(x).unwrap().iter().zip(ks) {
        assert_near(value.unwrap(), k, 1e-8);
    }
    for objective in result.objectives() {
        assert_near(objective.unwrap(), 0.0, 1e-12);
    }
    // The parameter is restored afterwards.
    assert_near(
        opti.solve(&SolveOptions::default())
            .unwrap()
            .value(x)
            .unwrap(),
        1.0,
        1e-8,
    );
}

/// Shifted Rosenbrock with optimum (k, k²), bounded so the barrier is in
/// play: x, y ∈ [-2, 5].
fn shifted_rosenbrock() -> (Opti, Sym, Sym, Sym) {
    let mut opti = Opti::new();
    let k = opti.parameter(0.0).unwrap();
    let x = opti.variable(Var::new(0.0).bounds(-2.0, 5.0)).unwrap();
    let y = opti.variable(Var::new(0.0).bounds(-2.0, 5.0)).unwrap();
    let curvature = y - x * x;
    opti.minimize((k - x) * (k - x) + curvature * curvature * 100.0);
    (opti, k, x, y)
}

#[test]
fn sweep_matches_independent_solves_with_fewer_iterations() {
    let ks: Vec<f64> = (0..=10).map(|i| 0.1 * f64::from(i)).collect();
    let (mut opti, k, x, y) = shifted_rosenbrock();
    let result = opti.solve_sweep(k, &ks, &SolveOptions::default()).unwrap();
    assert!(result.all_converged());
    let swept_x = result.values(x).unwrap();
    let swept_y = result.values(y).unwrap();

    let mut cold = 0;
    for (i, kv) in ks.iter().enumerate() {
        opti.set_value(k, *kv).unwrap();
        let sol = opti.solve(&SolveOptions::default()).unwrap();
        cold += sol.iterations().unwrap();
        assert_near(swept_x[i].unwrap(), sol.value(x).unwrap(), 1e-7);
        assert_near(swept_y[i].unwrap(), sol.value(y).unwrap(), 1e-7);
        assert_near(swept_x[i].unwrap(), *kv, 1e-6);
    }
    let warm = result.total_iterations();
    eprintln!("total IPOPT iterations: warm sweep {warm}, independent solves {cold}");
    assert!(warm < cold, "warm sweep {warm} iterations, cold {cold}");
}

#[test]
fn failed_points_are_recorded_and_the_sweep_recovers() {
    // x >= 0 and x <= c: infeasible for c < 0.
    let mut opti = Opti::new();
    let c = opti.parameter(1.0).unwrap();
    let x = opti.variable(Var::new(0.5).lower(0.0)).unwrap();
    opti.subject_to_le(x, c).unwrap();
    opti.minimize((x - 2.0) * (x - 2.0));
    let result = opti
        .solve_sweep(c, &[1.0, -1.0, 1.5], &SolveOptions::default())
        .unwrap();
    assert!(!result.all_converged());
    assert_eq!(result.len(), 3);
    assert!(matches!(result.points()[1], Err(Error::Solve(_))));
    assert!(matches!(result.solution(1), Err(Error::Solve(_))));
    assert!(result.errors()[1].is_some() && result.errors()[2].is_none());
    let values = result.values(x).unwrap();
    assert_near(values[0].unwrap(), 1.0, 1e-7);
    assert_eq!(values[1], None);
    assert_near(values[2].unwrap(), 1.5, 1e-7);
    assert_eq!(result.objectives()[1], None);
    assert!(result.iterations()[1].is_some());
    assert!(matches!(result.solution(3), Err(Error::Invalid(_))));
}

#[test]
fn invalid_sweeps_are_errors() {
    let mut opti = Opti::new();
    let k = opti.parameter(1.0).unwrap();
    assert!(matches!(
        opti.solve_sweep(k, &[1.0], &SolveOptions::default()),
        Err(Error::Invalid(_))
    ));
    let x = opti.variable(Var::new(0.0)).unwrap();
    opti.minimize((x - k) * (x - k));
    assert!(matches!(
        opti.solve_sweep(x, &[1.0], &SolveOptions::default()),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        opti.solve_sweep(k, &[1.0, f64::NAN], &SolveOptions::default()),
        Err(Error::Invalid(_))
    ));
    let empty = opti.solve_sweep(k, &[], &SolveOptions::default()).unwrap();
    assert!(empty.is_empty() && empty.all_converged());
}

#[test]
fn parametric_sweep_example_matches_the_analytic_speed() {
    let densities: Vec<f64> = (0..9).map(|i| 1.225 - 0.1 * f64::from(i)).collect();
    let (result, speeds) = example::sweep(&densities).unwrap();
    assert!(result.all_converged());
    for (v, rho) in speeds.iter().zip(&densities) {
        let expected = example::max_speed(*rho);
        assert_near(v.unwrap(), expected, 1e-6 * expected);
        assert_near(
            example::power_required(*rho, v.unwrap()),
            example::POWER,
            1e-3,
        );
    }
}

#[test]
fn qpoases_sweep_feeds_back_its_multipliers() {
    // A bounded QP: x* = clamp(k, 0, 2). qpOASES orders its multiplier
    // outputs differently from nlpsol; the warm start must still work.
    let mut opti = Opti::new();
    let k = opti.parameter(0.0).unwrap();
    let x = opti.variable(Var::new(1.0).bounds(0.0, 2.0)).unwrap();
    opti.subject_to_le(x, 2.0).unwrap();
    opti.minimize((x - k) * (x - k));
    let options = SolveOptions {
        solver: mercury::opti::Solver::QpOases,
        ..SolveOptions::default()
    };
    let ks = [-1.0, 0.5, 1.5, 3.0];
    let result = opti.solve_sweep(k, &ks, &options).unwrap();
    assert!(result.all_converged());
    for (value, k) in result.values(x).unwrap().iter().zip(ks) {
        assert_near(value.unwrap(), k.clamp(0.0, 2.0), 1e-9);
    }
}
