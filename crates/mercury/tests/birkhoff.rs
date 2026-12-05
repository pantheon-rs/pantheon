//! Birkhoff pseudospectral transcription against analytic optima, classic
//! pseudospectral collocation and the brachistochrone. Ports metis
//! `tests/optimization/test_birkhoff_pseudospectral.cpp`.

use std::f64::consts::PI;

use mercury::opti::{Opti, SolveOptions, Var};
use mercury::spectral::{cgl_rule, lgl_rule};
use mercury::transcription::{
    Birkhoff, FinalTime, Pseudospectral, PseudospectralOptions, PseudospectralScheme, Transcription,
};
use mercury::{Error, Scalar, Sym};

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

/// Least effort from rest at 0 to rest at 1 in 1 s (u = 6 - 12 t, cost
/// 12). Returns the cost and the position at the nodes.
fn least_effort(scheme: PseudospectralScheme, n_nodes: usize) -> (f64, Vec<f64>) {
    let mut opti = Opti::new();
    let mut bk = Birkhoff::new(
        &mut opti,
        2,
        1,
        0.0,
        FinalTime::Fixed(1.0),
        &options(scheme, n_nodes),
    )
    .unwrap();
    bk.add_dynamics(&mut opti, double_integrator).unwrap();
    bk.set_initial_state(&mut opti, &[0.0, 0.0]).unwrap();
    bk.set_final_state(&mut opti, &[1.0, 0.0]).unwrap();
    opti.subject_to_bounds(&bk.control_trajectory(0).unwrap(), -20.0, 20.0)
        .unwrap();
    opti.minimize(bk.integrate(|_x, u, _t| u[0] * u[0]).unwrap());
    let sol = opti.solve(&tight()).unwrap();
    for k in 0..n_nodes {
        let t = bk.tau()[k];
        let u = sol.value(bk.control(k).unwrap()[0]).unwrap();
        assert_near(u, 6.0 - 12.0 * t, 1e-5);
        // The derivative variables are dx/dτ = (tf - t0)/2 · ẋ.
        let v = sol.values(&bk.derivatives()[k]).unwrap();
        let x = sol.values(bk.state(k).unwrap()).unwrap();
        assert_near(v[0], 0.5 * x[1], 1e-9);
        assert_near(v[1], 0.5 * u, 1e-9);
    }
    let x = sol.values(&bk.state_trajectory(0).unwrap()).unwrap();
    (sol.objective(), x)
}

#[test]
fn double_integrator_matches_the_analytic_optimum() {
    for scheme in [PseudospectralScheme::Lgl, PseudospectralScheme::Cgl] {
        let (cost, x) = least_effort(scheme, 21);
        assert_near(cost, 12.0, 1e-6);
        let tau = Birkhoff::new(
            &mut Opti::new(),
            1,
            0,
            0.0,
            FinalTime::Fixed(1.0),
            &options(scheme, 21),
        )
        .unwrap()
        .tau()
        .to_vec();
        for (x, t) in x.iter().zip(&tau) {
            assert_near(*x, 3.0 * t * t - 2.0 * t.powi(3), 1e-8);
        }
    }
}

#[test]
fn matches_classic_pseudospectral_on_the_same_nodes() {
    let (birkhoff, x_birkhoff) = least_effort(PseudospectralScheme::Lgl, 21);
    let mut opti = Opti::new();
    let mut ps = Pseudospectral::new(
        &mut opti,
        2,
        1,
        0.0,
        FinalTime::Fixed(1.0),
        &options(PseudospectralScheme::Lgl, 21),
    )
    .unwrap();
    ps.add_dynamics(&mut opti, double_integrator).unwrap();
    ps.set_initial_state(&mut opti, &[0.0, 0.0]).unwrap();
    ps.set_final_state(&mut opti, &[1.0, 0.0]).unwrap();
    opti.minimize(ps.integrate(|_x, u, _t| u[0] * u[0]).unwrap());
    let sol = opti.solve(&tight()).unwrap();
    assert_near(birkhoff, sol.objective(), 1e-7);
    let x_ps = sol.values(&ps.state_trajectory(0).unwrap()).unwrap();
    for (a, b) in x_birkhoff.iter().zip(&x_ps) {
        assert_near(*a, *b, 1e-9);
    }
}

#[test]
fn many_nodes_stay_accurate() {
    for n in [51, 101] {
        let (cost, _) = least_effort(PseudospectralScheme::Lgl, n);
        assert_near(cost, 12.0, 1e-6);
    }
}

/// Minimum brachistochrone time on `n_nodes` LGL nodes, by the Birkhoff
/// form or the differentiation form.
fn brachistochrone_time(birkhoff: bool, n_nodes: usize) -> f64 {
    let mut opti = Opti::new();
    let time = opti.variable(Var::new(2.0).bounds(0.1, 10.0)).unwrap();
    let free = FinalTime::Free(time);
    let grid = options(PseudospectralScheme::Lgl, n_nodes);
    let f = |s: &[Sym], u: &[Sym], _t: Sym| brachistochrone::dynamics(s, u[0]);
    let tr: Transcription = if birkhoff {
        let mut bk = Birkhoff::new(&mut opti, 3, 1, 0.0, free, &grid).unwrap();
        bk.add_dynamics(&mut opti, f).unwrap();
        (*bk).clone()
    } else {
        let mut ps = Pseudospectral::new(&mut opti, 3, 1, 0.0, free, &grid).unwrap();
        ps.add_dynamics(&mut opti, f).unwrap();
        (*ps).clone()
    };
    tr.set_initial_state(&mut opti, &[0.0, 10.0, 0.0]).unwrap();
    tr.set_final_state_component(&mut opti, 0, 10.0).unwrap();
    tr.set_final_state_component(&mut opti, 1, 5.0).unwrap();
    tr.guess_state(&mut opti, 0, 0.0, 10.0).unwrap();
    tr.guess_state(&mut opti, 1, 10.0, 5.0).unwrap();
    tr.guess_state(&mut opti, 2, 0.0, 10.0).unwrap();
    tr.guess_control(&mut opti, 0, PI / 4.0).unwrap();
    opti.subject_to_lower(&tr.state_trajectory(2).unwrap(), 0.0)
        .unwrap();
    opti.subject_to_bounds(&tr.control_trajectory(0).unwrap(), 0.0, PI)
        .unwrap();
    opti.minimize(time);
    let sol = opti.solve(&SolveOptions::default()).unwrap();
    sol.value(time).unwrap()
}

/// The cycloid through (0, 0) and (10, -5) under standard gravity.
const CYCLOID: f64 = 1.801_603;

#[test]
fn brachistochrone_matches_the_cycloid() {
    assert_near(brachistochrone_time(true, 31), CYCLOID, 1e-5);
}

#[test]
fn coarse_grids_beat_the_differentiation_form() {
    // Five nodes: the differentiation form over-determines the state
    // polynomial; the integral form does not.
    let birkhoff = (brachistochrone_time(true, 5) - CYCLOID).abs();
    let classic = (brachistochrone_time(false, 5) - CYCLOID).abs();
    assert!(birkhoff < 1e-5, "{birkhoff}");
    assert!(classic > 1e3 * birkhoff, "{classic} vs {birkhoff}");
}

#[test]
fn uncontrolled_dynamics_are_square_and_solve() {
    // x'' = -x from (1, 0) over one period, with no controls: unlike the
    // differentiation form, the integral form has exactly as many equations
    // as unknowns.
    let mut opti = Opti::new();
    let mut bk = Birkhoff::new(
        &mut opti,
        2,
        0,
        0.0,
        FinalTime::Fixed(2.0 * PI),
        &options(PseudospectralScheme::Cgl, 31),
    )
    .unwrap();
    bk.add_dynamics(&mut opti, |x, _u, _t| vec![x[1], -x[0]])
        .unwrap();
    bk.set_initial_state(&mut opti, &[1.0, 0.0]).unwrap();
    let sol = opti.solve(&tight()).unwrap();
    for k in 0..bk.n_nodes() {
        let t = 2.0 * PI * bk.tau()[k];
        let x = sol.values(bk.state(k).unwrap()).unwrap();
        assert_near(x[0], t.cos(), 1e-9);
        assert_near(x[1], -t.sin(), 1e-9);
    }
}

#[test]
fn quadrature_weights_are_the_rules_weights() {
    for (scheme, rule) in [
        (PseudospectralScheme::Lgl, lgl_rule(12).unwrap()),
        (PseudospectralScheme::Cgl, cgl_rule(12).unwrap()),
    ] {
        let bk = Birkhoff::new(
            &mut Opti::new(),
            1,
            0,
            0.0,
            FinalTime::Fixed(1.0),
            &options(scheme, 12),
        )
        .unwrap();
        assert_eq!(bk.scheme(), scheme);
        for (a, b) in bk.quadrature_weights().iter().zip(&rule.1) {
            assert_near(*a, *b, 1e-13);
        }
        assert_eq!(bk.integration_matrix().rows(), 12);
    }
}

#[test]
fn invalid_requests_are_errors() {
    let mut opti = Opti::new();
    assert!(matches!(
        Birkhoff::new(
            &mut opti,
            1,
            0,
            0.0,
            FinalTime::Fixed(1.0),
            &options(PseudospectralScheme::Lgl, 1)
        ),
        Err(Error::Invalid(_))
    ));
    let mut bk = Birkhoff::new(
        &mut opti,
        2,
        1,
        0.0,
        FinalTime::Fixed(1.0),
        &options(PseudospectralScheme::Lgl, 5),
    )
    .unwrap();
    let before = opti.n_constraints();
    assert!(matches!(
        bk.add_dynamics(&mut opti, |x, _u, _t| vec![x[1]]),
        Err(Error::Shape { .. })
    ));
    assert_eq!(opti.n_constraints(), before);
    bk.add_dynamics(&mut opti, double_integrator).unwrap();
    assert_eq!(opti.n_constraints(), before + 2 * (5 + 4));
    assert!(matches!(
        bk.add_dynamics(&mut opti, double_integrator),
        Err(Error::Invalid(_))
    ));
    let x = bk.state(0).unwrap()[0];
    assert!(matches!(bk.quadrature(&[x]), Err(Error::Shape { .. })));
}
