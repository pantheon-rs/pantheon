//! Pseudospectral transcription against analytic optimal controls, the
//! brachistochrone and direct collocation, with spectral convergence. Ports
//! metis `tests/optimization/test_pseudospectral.cpp`.

use std::f64::consts::PI;

use mercury::opti::{Opti, SolveOptions, Var};
use mercury::transcription::{
    CollocationScheme, FinalTime, Pseudospectral, PseudospectralOptions, PseudospectralScheme,
};
use mercury::{Error, Scalar};

#[path = "../examples/brachistochrone.rs"]
#[allow(dead_code)]
mod brachistochrone;

fn assert_near(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "{actual} differs from {expected} by more than {tol}"
    );
}

fn tight() -> SolveOptions {
    SolveOptions {
        tol: 1e-12,
        ..SolveOptions::default()
    }
}

const fn options(scheme: PseudospectralScheme, n_nodes: usize) -> PseudospectralOptions {
    PseudospectralOptions { scheme, n_nodes }
}

fn double_integrator<T: Scalar>(x: &[T], u: &[T], _t: T) -> Vec<T> {
    vec![x[1], u[0]]
}

/// Least effort from rest at 0 to rest at 1 in 1 s: u = 6 - 12 t, cost 12.
fn least_effort(scheme: PseudospectralScheme, n_nodes: usize) -> f64 {
    let mut opti = Opti::new();
    let mut ps = Pseudospectral::new(
        &mut opti,
        2,
        1,
        0.0,
        FinalTime::Fixed(1.0),
        &options(scheme, n_nodes),
    )
    .unwrap();
    ps.add_dynamics(&mut opti, double_integrator).unwrap();
    ps.set_initial_state(&mut opti, &[0.0, 0.0]).unwrap();
    ps.set_final_state(&mut opti, &[1.0, 0.0]).unwrap();
    opti.subject_to_bounds(&ps.control_trajectory(0).unwrap(), -20.0, 20.0)
        .unwrap();
    opti.minimize(ps.integrate(|_x, u, _t| u[0] * u[0]).unwrap());
    let sol = opti.solve(&tight()).unwrap();
    for k in 0..ps.n_nodes() {
        let t = ps.tau()[k];
        let u = sol.value(ps.control(k).unwrap()[0]).unwrap();
        assert_near(u, 6.0 - 12.0 * t, 1e-6);
        let x = sol.value(ps.state(k).unwrap()[0]).unwrap();
        assert_near(x, 3.0 * t * t - 2.0 * t.powi(3), 1e-8);
    }
    sol.objective()
}

#[test]
fn double_integrator_matches_the_analytic_optimum() {
    let lgl = least_effort(PseudospectralScheme::Lgl, 21);
    let cgl = least_effort(PseudospectralScheme::Cgl, 21);
    assert_near(lgl, 12.0, 1e-6);
    assert_near(cgl, 12.0, 1e-6);
    assert_near(lgl, cgl, 1e-7);
}

#[test]
fn harmonic_oscillator_needs_no_control() {
    let mut opti = Opti::new();
    let mut ps = Pseudospectral::new(
        &mut opti,
        2,
        1,
        0.0,
        FinalTime::Fixed(2.0 * PI),
        &options(PseudospectralScheme::Lgl, 41),
    )
    .unwrap();
    ps.add_dynamics(&mut opti, |x, u, _t| vec![x[1], -x[0] + u[0]])
        .unwrap();
    ps.set_initial_state(&mut opti, &[1.0, 0.0]).unwrap();
    ps.set_final_state(&mut opti, &[1.0, 0.0]).unwrap();
    let effort = ps.integrate(|_x, u, _t| u[0] * u[0]).unwrap();
    opti.minimize(effort);
    let sol = opti.solve(&tight()).unwrap();
    assert!(sol.objective() < 1e-8);
    for u in sol.values(&ps.control_trajectory(0).unwrap()).unwrap() {
        assert!(u.abs() < 1e-4, "control {u}");
    }
    for k in 0..ps.n_nodes() {
        let t = 2.0 * PI * ps.tau()[k];
        let x = sol.values(ps.state(k).unwrap()).unwrap();
        assert_near(x[0], t.cos(), 1e-8);
        assert_near(x[1], -t.sin(), 1e-8);
    }
}

/// Minimum-time brachistochrone on `n_nodes` LGL nodes.
fn brachistochrone_time(n_nodes: usize) -> f64 {
    let mut opti = Opti::new();
    let time = opti.variable(Var::new(2.0).bounds(0.1, 10.0)).unwrap();
    let mut ps = Pseudospectral::new(
        &mut opti,
        3,
        1,
        0.0,
        FinalTime::Free(time),
        &options(PseudospectralScheme::Lgl, n_nodes),
    )
    .unwrap();
    ps.add_dynamics(&mut opti, |s, u, _t| brachistochrone::dynamics(s, u[0]))
        .unwrap();
    ps.set_initial_state(&mut opti, &[0.0, 10.0, 0.0]).unwrap();
    ps.set_final_state_component(&mut opti, 0, 10.0).unwrap();
    ps.set_final_state_component(&mut opti, 1, 5.0).unwrap();
    ps.guess_state(&mut opti, 0, 0.0, 10.0).unwrap();
    ps.guess_state(&mut opti, 1, 10.0, 5.0).unwrap();
    ps.guess_state(&mut opti, 2, 0.0, 10.0).unwrap();
    ps.guess_control(&mut opti, 0, PI / 4.0).unwrap();
    opti.subject_to_lower(&ps.state_trajectory(2).unwrap(), 0.0)
        .unwrap();
    opti.subject_to_bounds(&ps.control_trajectory(0).unwrap(), 0.0, PI)
        .unwrap();
    opti.minimize(time);
    let sol = opti.solve(&SolveOptions::default()).unwrap();
    let last = ps.n_nodes() - 1;
    assert_near(sol.value(ps.state(last).unwrap()[0]).unwrap(), 10.0, 1e-8);
    assert_near(sol.value(ps.state(last).unwrap()[1]).unwrap(), 5.0, 1e-8);
    sol.value(time).unwrap()
}

#[test]
fn brachistochrone_matches_the_cycloid_and_collocation() {
    // The cycloid through (0, 0) and (10, -5) under standard gravity.
    let cycloid = 1.801_603;
    let spectral = brachistochrone_time(31);
    assert_near(spectral, cycloid, 1e-5);
    let collocation = brachistochrone::solve(CollocationScheme::HermiteSimpson, 31)
        .unwrap()
        .time;
    assert_near(spectral, collocation, 2e-3);
}

/// Error at t = 1 of x' = -x + u from x(0) = 1 with least effort, so u = 0
/// and x(1) = e⁻¹.
fn decay_error(scheme: PseudospectralScheme, n_nodes: usize) -> f64 {
    let mut opti = Opti::new();
    let mut ps = Pseudospectral::new(
        &mut opti,
        1,
        1,
        0.0,
        FinalTime::Fixed(1.0),
        &options(scheme, n_nodes),
    )
    .unwrap();
    ps.add_dynamics(&mut opti, |x, u, _t| vec![-x[0] + u[0]])
        .unwrap();
    ps.set_initial_state(&mut opti, &[1.0]).unwrap();
    opti.minimize(ps.integrate(|_x, u, _t| u[0] * u[0]).unwrap());
    let sol = opti.solve(&tight()).unwrap();
    let x = sol.value(ps.state(n_nodes - 1).unwrap()[0]).unwrap();
    (x - (-1.0_f64).exp()).abs()
}

#[test]
fn error_falls_spectrally_with_the_node_count() {
    for scheme in [PseudospectralScheme::Lgl, PseudospectralScheme::Cgl] {
        let errors: Vec<f64> = [3, 5, 7, 9, 11]
            .iter()
            .map(|&n| decay_error(scheme, n))
            .collect();
        // Each step of two nodes gains far more than any fixed algebraic
        // order would: at least two digits, down to rounding.
        for pair in errors.windows(2) {
            assert!(
                pair[1] < pair[0] * 1e-2 || pair[1] < 1e-13,
                "{scheme:?}: {errors:?}"
            );
        }
        assert!(errors[4] < 1e-12, "{scheme:?}: {errors:?}");
        assert!(decay_error(scheme, 21) < 1e-13);
    }
}

#[test]
fn polynomial_solutions_are_exact() {
    // x' = 3 t² + u from x(1) = 0 on [1, 3] with least effort: u = 0 and
    // x(t) = t³ - 1. A cubic is in the span of 4 or more nodes, so the
    // defects pin it exactly.
    for scheme in [PseudospectralScheme::Lgl, PseudospectralScheme::Cgl] {
        let mut opti = Opti::new();
        let mut ps = Pseudospectral::new(
            &mut opti,
            1,
            1,
            1.0,
            FinalTime::Fixed(3.0),
            &options(scheme, 4),
        )
        .unwrap();
        ps.add_dynamics(&mut opti, |_x, u, t| vec![t * t * 3.0 + u[0]])
            .unwrap();
        ps.set_initial_state(&mut opti, &[0.0]).unwrap();
        opti.minimize(ps.integrate(|_x, u, _t| u[0] * u[0]).unwrap());
        let sol = opti.solve(&tight()).unwrap();
        for k in 0..4 {
            let t = 1.0 + 2.0 * ps.tau()[k];
            let x = sol.value(ps.state(k).unwrap()[0]).unwrap();
            assert_near(x, t.powi(3) - 1.0, 1e-10);
        }
    }
}

#[test]
fn quadrature_is_exact_to_each_rules_degree() {
    // ∫ t^d over [0, 2] = 2^(d+1) / (d+1). Five nodes: LGL is exact to
    // degree 7, CGL (Clenshaw-Curtis) to degree 5 with an even count of
    // intervals.
    let integral = |scheme, degree: i32| {
        let mut opti = Opti::new();
        let ps = Pseudospectral::new(
            &mut opti,
            1,
            0,
            0.0,
            FinalTime::Fixed(2.0),
            &options(scheme, 5),
        )
        .unwrap();
        let q = ps.integrate(|_x, _u, t| t.powi(degree)).unwrap();
        let weights: f64 = ps.quadrature_weights().iter().sum();
        assert_near(weights, 2.0, 1e-14);
        opti.minimize(ps.state(0).unwrap()[0] * ps.state(0).unwrap()[0]);
        opti.solve(&SolveOptions::default())
            .unwrap()
            .value(q)
            .unwrap()
    };
    let exact = |d: i32| 2.0_f64.powi(d + 1) / f64::from(d + 1);
    for d in 0..=7 {
        assert_near(integral(PseudospectralScheme::Lgl, d), exact(d), 1e-12);
    }
    for d in 0..=5 {
        assert_near(integral(PseudospectralScheme::Cgl, d), exact(d), 1e-12);
    }
    assert!((integral(PseudospectralScheme::Lgl, 8) - exact(8)).abs() > 1e-6);
}

#[test]
fn free_final_time_scales_the_derivative() {
    // x' = u with |u| <= 1 from 0 to 2 in least time: u = 1, tf = 2.
    let mut opti = Opti::new();
    let tf = opti.variable(Var::new(1.0).bounds(0.1, 10.0)).unwrap();
    let mut ps = Pseudospectral::new(
        &mut opti,
        1,
        1,
        0.0,
        FinalTime::Free(tf),
        &PseudospectralOptions::default(),
    )
    .unwrap();
    ps.add_dynamics(&mut opti, |_x, u, _t| vec![u[0]]).unwrap();
    opti.subject_to_bounds(&ps.control_trajectory(0).unwrap(), -1.0, 1.0)
        .unwrap();
    ps.set_initial_state(&mut opti, &[0.0]).unwrap();
    ps.set_final_state(&mut opti, &[2.0]).unwrap();
    opti.minimize(tf);
    let sol = opti.solve(&tight()).unwrap();
    assert_near(sol.value(tf).unwrap(), 2.0, 1e-7);
    // The bound holds to the interior-point tolerance.
    let last = ps.n_nodes() - 1;
    assert_near(sol.value(ps.time_at(last).unwrap()).unwrap(), 2.0, 1e-7);
}

#[test]
fn invalid_requests_are_errors() {
    let mut opti = Opti::new();
    for n_nodes in [0, 1] {
        assert!(matches!(
            Pseudospectral::new(
                &mut opti,
                1,
                0,
                0.0,
                FinalTime::Fixed(1.0),
                &options(PseudospectralScheme::Cgl, n_nodes)
            ),
            Err(Error::Invalid(_))
        ));
    }
    assert!(matches!(
        Pseudospectral::new(
            &mut opti,
            0,
            0,
            0.0,
            FinalTime::Fixed(1.0),
            &PseudospectralOptions::default()
        ),
        Err(Error::Invalid(_))
    ));
    let mut ps = Pseudospectral::new(
        &mut opti,
        2,
        1,
        0.0,
        FinalTime::Fixed(1.0),
        &options(PseudospectralScheme::Lgl, 6),
    )
    .unwrap();
    let before = opti.n_constraints();
    assert!(matches!(
        ps.add_dynamics(&mut opti, |x, _u, _t| vec![x[1]]),
        Err(Error::Shape { .. })
    ));
    assert_eq!(opti.n_constraints(), before);
    ps.add_dynamics(&mut opti, double_integrator).unwrap();
    assert_eq!(opti.n_constraints(), before + 2 * 6);
    assert!(matches!(
        ps.add_dynamics(&mut opti, double_integrator),
        Err(Error::Invalid(_))
    ));
    let x = ps.state(0).unwrap()[0];
    assert!(matches!(ps.quadrature(&[x]), Err(Error::Shape { .. })));
    assert_eq!(ps.scheme(), PseudospectralScheme::Lgl);
    assert_eq!(ps.diff_matrix().rows(), 6);
}
