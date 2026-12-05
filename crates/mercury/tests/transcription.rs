//! Direct collocation and `Opti::derivative_of`, against analytic optimal
//! controls and trajectories. Ports metis
//! `tests/optimization/test_collocation.cpp` and adds convergence-order
//! checks.

use std::f64::consts::PI;

use mercury::opti::{Opti, SolveOptions, Var};
use mercury::transcription::{CollocationOptions, CollocationScheme, DirectCollocation, FinalTime};
use mercury::{Error, IntegrationMethod, Scalar, linspace};

#[path = "../examples/brachistochrone.rs"]
#[allow(dead_code)]
mod brachistochrone;

fn assert_near(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "{actual} differs from {expected} by more than {tol}"
    );
}

fn double_integrator<T: Scalar>(x: &[T], u: &[T], _t: T) -> Vec<T> {
    vec![x[1], u[0]]
}

fn oscillator<T: Scalar>(x: &[T], _u: &[T], _t: T) -> Vec<T> {
    vec![x[1], -x[0]]
}

const fn options(scheme: CollocationScheme, n_nodes: usize) -> CollocationOptions {
    CollocationOptions { scheme, n_nodes }
}

fn tight() -> SolveOptions {
    SolveOptions {
        tol: 1e-12,
        ..SolveOptions::default()
    }
}

/// Least effort from rest at 0 to rest at 1 in 2 s. The optimum is
/// u = 1.5 - 1.5 t, x(t) = 0.75 t² - 0.25 t³ and effort 1.5, which both
/// schemes approach as the grid is refined.
fn least_effort(scheme: CollocationScheme, tol: f64) {
    let mut opti = Opti::new();
    let mut dc = DirectCollocation::new(
        &mut opti,
        2,
        1,
        0.0,
        FinalTime::Fixed(2.0),
        &options(scheme, 11),
    )
    .unwrap();
    dc.add_dynamics(&mut opti, double_integrator).unwrap();
    dc.set_initial_state(&mut opti, &[0.0, 0.0]).unwrap();
    dc.set_final_state(&mut opti, &[1.0, 0.0]).unwrap();
    opti.subject_to_bounds(&dc.control_trajectory(0).unwrap(), -10.0, 10.0)
        .unwrap();
    opti.minimize(dc.integrate(|_x, u, _t| u[0] * u[0]).unwrap());
    let sol = opti.solve(&tight()).unwrap();

    let last = dc.n_nodes() - 1;
    assert_near(sol.value(dc.state(0).unwrap()[0]).unwrap(), 0.0, 1e-9);
    assert_near(sol.value(dc.state(last).unwrap()[0]).unwrap(), 1.0, 1e-9);
    assert_near(sol.value(dc.state(last).unwrap()[1]).unwrap(), 0.0, 1e-9);
    for k in 0..dc.n_nodes() {
        let t = 2.0 * dc.tau()[k];
        assert_near(sol.value(dc.time_at(k).unwrap()).unwrap(), t, 1e-12);
        let x = sol.value(dc.state(k).unwrap()[0]).unwrap();
        assert_near(x, 0.75 * t * t - 0.25 * t.powi(3), tol);
        let u = sol.value(dc.control(k).unwrap()[0]).unwrap();
        assert_near(u, 1.5 - 1.5 * t, 25.0 * tol);
    }
    assert_near(sol.objective(), 1.5, 20.0 * tol);
}

#[test]
fn trapezoidal_double_integrator() {
    least_effort(CollocationScheme::Trapezoidal, 5e-3);
}

#[test]
fn hermite_simpson_double_integrator() {
    least_effort(CollocationScheme::HermiteSimpson, 1e-6);
}

#[test]
fn free_time_double_integrator() {
    // Minimum time with |u| <= 1 from rest at 0 to rest at 1: T* = 2.
    let mut opti = Opti::new();
    let t_final = opti.variable(Var::new(2.5).bounds(0.1, 10.0)).unwrap();
    let mut dc = DirectCollocation::new(
        &mut opti,
        2,
        1,
        0.0,
        FinalTime::Free(t_final),
        &options(CollocationScheme::Trapezoidal, 21),
    )
    .unwrap();
    dc.add_dynamics(&mut opti, double_integrator).unwrap();
    dc.set_initial_state(&mut opti, &[0.0, 0.0]).unwrap();
    dc.set_final_state(&mut opti, &[1.0, 0.0]).unwrap();
    dc.guess_state(&mut opti, 0, 0.0, 1.0).unwrap();
    opti.subject_to_bounds(&dc.control_trajectory(0).unwrap(), -1.0, 1.0)
        .unwrap();
    opti.minimize(t_final);
    let sol = opti.solve(&SolveOptions::default()).unwrap();
    assert_near(sol.value(t_final).unwrap(), 2.0, 0.02);
    let last = dc.n_nodes() - 1;
    assert_near(sol.value(dc.state(last).unwrap()[0]).unwrap(), 1.0, 1e-6);
    assert_near(
        sol.value(dc.time_at(last).unwrap()).unwrap(),
        sol.value(t_final).unwrap(),
        1e-12,
    );
}

#[test]
fn harmonic_oscillator_energy() {
    let mut opti = Opti::new();
    let mut dc = DirectCollocation::new(
        &mut opti,
        2,
        0,
        0.0,
        FinalTime::Fixed(2.0 * PI),
        &options(CollocationScheme::HermiteSimpson, 51),
    )
    .unwrap();
    dc.add_dynamics(&mut opti, oscillator).unwrap();
    dc.set_initial_state(&mut opti, &[1.0, 0.0]).unwrap();
    let sol = opti.solve(&tight()).unwrap();
    let last = sol.values(dc.state(dc.n_nodes() - 1).unwrap()).unwrap();
    assert_near(0.5 * (last[0] * last[0] + last[1] * last[1]), 0.5, 1e-5);
    assert_near(last[0], 1.0, 1e-5);
    assert_near(last[1], 0.0, 1e-5);
}

/// Error at t = 2 of x'' = -x from (1, 0), solved by collocation.
fn oscillator_error(scheme: CollocationScheme, n_nodes: usize) -> f64 {
    let mut opti = Opti::new();
    let mut dc = DirectCollocation::new(
        &mut opti,
        2,
        0,
        0.0,
        FinalTime::Fixed(2.0),
        &options(scheme, n_nodes),
    )
    .unwrap();
    dc.add_dynamics(&mut opti, oscillator).unwrap();
    dc.set_initial_state(&mut opti, &[1.0, 0.0]).unwrap();
    let sol = opti.solve(&tight()).unwrap();
    let x = sol.values(dc.state(n_nodes - 1).unwrap()).unwrap();
    (x[0] - 2.0_f64.cos()).hypot(x[1] + 2.0_f64.sin())
}

fn observed_order(errors: &[f64]) -> Vec<f64> {
    errors.windows(2).map(|e| (e[0] / e[1]).log2()).collect()
}

#[test]
fn trapezoidal_defects_converge_at_second_order() {
    let errors: Vec<f64> = [5, 9, 17, 33]
        .iter()
        .map(|n| oscillator_error(CollocationScheme::Trapezoidal, *n))
        .collect();
    for order in observed_order(&errors) {
        assert_near(order, 2.0, 0.1);
    }
}

#[test]
fn hermite_simpson_defects_converge_at_fourth_order() {
    let errors: Vec<f64> = [3, 5, 9, 17]
        .iter()
        .map(|n| oscillator_error(CollocationScheme::HermiteSimpson, *n))
        .collect();
    for order in observed_order(&errors) {
        assert_near(order, 4.0, 0.25);
    }
}

#[test]
fn quadrature_matches_each_rule() {
    // Integrand t³ on [0, 2] (exact 4): Simpson is exact for cubics with an
    // even number of intervals; the trapezoid on 2 intervals gives 5.
    let integral = |scheme, n_nodes| {
        let mut opti = Opti::new();
        let dc = DirectCollocation::new(
            &mut opti,
            1,
            0,
            0.0,
            FinalTime::Fixed(2.0),
            &options(scheme, n_nodes),
        )
        .unwrap();
        let cube: Vec<_> = (0..n_nodes)
            .map(|k| dc.time_at(k).unwrap().powi(3))
            .collect();
        let q = dc.quadrature(&cube).unwrap();
        opti.minimize(dc.state(0).unwrap()[0] * dc.state(0).unwrap()[0]);
        opti.solve(&SolveOptions::default())
            .unwrap()
            .value(q)
            .unwrap()
    };
    assert_near(integral(CollocationScheme::HermiteSimpson, 3), 4.0, 1e-12);
    assert_near(integral(CollocationScheme::HermiteSimpson, 5), 4.0, 1e-12);
    assert_near(integral(CollocationScheme::Trapezoidal, 3), 5.0, 1e-12);
    // An odd number of intervals falls back to the trapezoid: h = 2/3.
    let trapezoid = 2.0 / 3.0 * (0.5 * 8.0 + (2.0_f64 / 3.0).powi(3) + (4.0_f64 / 3.0).powi(3));
    assert_near(
        integral(CollocationScheme::HermiteSimpson, 4),
        trapezoid,
        1e-12,
    );
}

/// The cycloid through (0, 0) and (10, -5) under g = 9.80665: solve
/// (φ - sin φ) / (1 - cos φ) = 2 by bisection, then T = φ √(r / g).
fn analytic_brachistochrone_time() -> f64 {
    let ratio = |phi: f64| (phi - phi.sin()) / (1.0 - phi.cos()) - 2.0;
    let (mut lo, mut hi) = (1e-3, 2.0 * PI - 1e-3);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if ratio(mid) > 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let phi = 0.5 * (lo + hi);
    let r = 5.0 / (1.0 - phi.cos());
    phi * (r / brachistochrone::G).sqrt()
}

#[test]
fn brachistochrone_matches_the_cycloid() {
    let exact = analytic_brachistochrone_time();
    assert_near(exact, 1.801_603, 1e-6);
    for (scheme, tol) in [
        (CollocationScheme::Trapezoidal, 2e-3),
        (CollocationScheme::HermiteSimpson, 1e-5),
    ] {
        let result = brachistochrone::solve(scheme, 41).unwrap();
        assert_near(result.time, exact, tol * exact);
        let last = result.x.len() - 1;
        assert_near(result.x[last], 10.0, 1e-8);
        assert_near(result.y[last], 5.0, 1e-8);
        // Energy: v = √(2 g · drop) along the whole path.
        for k in 0..=last {
            let drop = 10.0 - result.y[k];
            assert_near(result.v[k], (2.0 * brachistochrone::G * drop).sqrt(), 1e-2);
        }
    }
}

#[test]
fn derivative_of_recovers_an_integral() {
    // pos' = cos t with pos(0) = 0 gives pos(1) = sin 1, with error O(h)
    // for the Euler rules and O(h²) for the trapezoid.
    let error = |method, n: usize| {
        let mut opti = Opti::new();
        let t = linspace(0.0, 1.0, n).unwrap();
        let pos = opti.variables(Var::vector(n, 0.0)).unwrap();
        let vel = opti.derivative_of(&pos, &t, 0.0, method).unwrap();
        opti.subject_to_eq(pos[0], 0.0).unwrap();
        for (v, ti) in vel.iter().zip(&t) {
            opti.subject_to_eq(*v, ti.cos()).unwrap();
        }
        let sol = opti.solve(&tight()).unwrap();
        (sol.value(pos[n - 1]).unwrap() - 1.0_f64.sin()).abs()
    };
    for (method, order) in [
        (IntegrationMethod::ForwardEuler, 1.0),
        (IntegrationMethod::BackwardEuler, 1.0),
        (IntegrationMethod::Trapezoidal, 2.0),
    ] {
        let errors: Vec<f64> = [11, 21, 41].iter().map(|n| error(method, *n)).collect();
        for observed in observed_order(&errors) {
            assert_near(observed, order, 0.1);
        }
    }
}

#[test]
fn constrain_derivative_on_a_nonuniform_grid() {
    // pos = t² sampled on an uneven grid; the trapezoid rule is exact for
    // the derivative of a quadratic, so vel = 2 t at every point.
    let t = [0.0, 0.1, 0.4, 0.5, 0.9, 1.0];
    let mut opti = Opti::new();
    let pos: Vec<_> = t
        .iter()
        .map(|ti| opti.parameter(ti * ti).unwrap())
        .collect();
    let vel = opti.variables(Var::vector(t.len(), 0.0)).unwrap();
    opti.constrain_derivative(&vel, &pos, &t, IntegrationMethod::Trapezoidal)
        .unwrap();
    opti.subject_to_eq(vel[0], 0.0).unwrap();
    let sol = opti.solve(&tight()).unwrap();
    for (v, ti) in sol.values(&vel).unwrap().iter().zip(t) {
        assert_near(*v, 2.0 * ti, 1e-9);
    }
}

#[test]
fn set_initial_selects_the_local_minimum() {
    // (x² - 1)² has minima at ±1; IPOPT stays in the basin of the guess.
    let solve_from = |guess: Option<f64>| {
        let mut opti = Opti::new();
        let x = opti.variable(Var::new(-0.8).scale(10.0)).unwrap();
        if let Some(g) = guess {
            opti.set_initial(x, g).unwrap();
        }
        opti.minimize((x * x - 1.0) * (x * x - 1.0));
        opti.solve(&tight()).unwrap().value(x).unwrap()
    };
    assert_near(solve_from(None), -1.0, 1e-8);
    assert_near(solve_from(Some(0.8)), 1.0, 1e-8);
}

#[test]
fn invalid_requests_are_errors() {
    let mut opti = Opti::new();
    let p = opti.parameter(1.0).unwrap();
    let x = opti.variable(Var::new(0.0)).unwrap();
    assert!(matches!(opti.set_initial(p, 1.0), Err(Error::Invalid(_))));
    assert!(matches!(
        opti.set_initial(x, f64::NAN),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        opti.derivative_of(&[x], &[0.0], 0.0, IntegrationMethod::Trapezoidal),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        opti.derivative_of(&[x, x], &[0.0], 0.0, IntegrationMethod::Trapezoidal),
        Err(Error::Shape { .. })
    ));
    assert!(matches!(
        opti.derivative_of(
            &[x, x],
            &[0.0, f64::NAN],
            0.0,
            IntegrationMethod::Trapezoidal
        ),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        opti.constrain_derivative(&[x], &[x, x], &[0.0, 1.0], IntegrationMethod::Trapezoidal),
        Err(Error::Shape { .. })
    ));

    let fixed = |tf| FinalTime::Fixed(tf);
    let default = CollocationOptions::default();
    for (n_states, tf, opts) in [
        (0, fixed(1.0), default),
        (1, fixed(0.0), default),
        (1, fixed(f64::INFINITY), default),
        (1, fixed(1.0), options(CollocationScheme::Trapezoidal, 1)),
    ] {
        assert!(matches!(
            DirectCollocation::new(&mut opti, n_states, 0, 0.0, tf, &opts),
            Err(Error::Invalid(_))
        ));
    }

    let mut dc = DirectCollocation::new(
        &mut opti,
        2,
        1,
        0.0,
        fixed(1.0),
        &options(CollocationScheme::HermiteSimpson, 5),
    )
    .unwrap();
    assert!(matches!(
        dc.integrate(|x, _u, _t| x[0]),
        Err(Error::Invalid(_))
    ));
    let before = opti.n_constraints();
    assert!(matches!(
        dc.add_dynamics(&mut opti, |x, _u, _t| vec![x[1]]),
        Err(Error::Shape { .. })
    ));
    assert_eq!(
        opti.n_constraints(),
        before,
        "a failed add_dynamics added constraints"
    );
    dc.add_dynamics(&mut opti, double_integrator).unwrap();
    assert_eq!(opti.n_constraints(), before + 2 * 4);
    assert!(matches!(
        dc.add_dynamics(&mut opti, double_integrator),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(dc.quadrature(&[x]), Err(Error::Shape { .. })));
    assert!(matches!(dc.state(5), Err(Error::Invalid(_))));
    assert!(matches!(dc.control(5), Err(Error::Invalid(_))));
    assert!(matches!(dc.state_trajectory(2), Err(Error::Invalid(_))));
    assert!(matches!(dc.control_trajectory(1), Err(Error::Invalid(_))));
    assert!(matches!(dc.time_at(5), Err(Error::Invalid(_))));
    assert!(matches!(
        dc.set_initial_state(&mut opti, &[0.0]),
        Err(Error::Shape { .. })
    ));
    assert!(matches!(
        dc.set_final_state_component(&mut opti, 2, 0.0),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        dc.guess_state(&mut opti, 0, 0.0, f64::INFINITY),
        Err(Error::Invalid(_))
    ));
    assert_eq!(dc.n_intervals(), 4);
    assert_eq!((dc.n_states(), dc.n_controls()), (2, 1));
}

#[test]
fn free_final_time_from_another_problem_is_an_error() {
    let mut first = Opti::new();
    let tf = first.variable(Var::new(1.0)).unwrap();
    let mut second = Opti::new();
    assert!(matches!(
        DirectCollocation::new(
            &mut second,
            1,
            0,
            0.0,
            FinalTime::Free(tf),
            &CollocationOptions::default()
        ),
        Err(Error::Invalid(_))
    ));
}
