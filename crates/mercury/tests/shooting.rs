//! Multiple shooting against analytic optima, the brachistochrone and
//! direct collocation. Ports metis `tests/optimization/test_multishoot.cpp`.

use std::f64::consts::PI;

use mercury::opti::{Opti, SolveOptions, Var};
use mercury::transcription::{
    CollocationOptions, CollocationScheme, DirectCollocation, FinalTime, MultipleShooting,
    ShootingOptions,
};
use mercury::{Error, OdeOptions, OdeSolver, Scalar, Sym};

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

fn shooting(n_intervals: usize) -> ShootingOptions {
    ShootingOptions {
        n_intervals,
        ..ShootingOptions::default()
    }
}

fn sum_of_squares(u: &[Sym]) -> Sym {
    u.iter().fold(Sym::from(0.0), |acc, u| acc + *u * *u)
}

/// Least effort from rest at 0 to rest at 1 in 2 s, with effort
/// `h Σ u_k²` over piecewise-constant controls. Returns the controls and
/// the boundary states.
fn least_effort(options: &ShootingOptions) -> (Vec<f64>, Vec<Vec<f64>>) {
    let mut opti = Opti::new();
    let mut ms =
        MultipleShooting::new(&mut opti, 2, 1, 0.0, FinalTime::Fixed(2.0), options).unwrap();
    ms.add_dynamics(&mut opti, double_integrator).unwrap();
    ms.set_initial_state(&mut opti, &[0.0, 0.0]).unwrap();
    ms.set_final_state(&mut opti, &[1.0, 0.0]).unwrap();
    let u = ms.control_trajectory(0).unwrap();
    opti.subject_to_bounds(&u, -10.0, 10.0).unwrap();
    opti.minimize(sum_of_squares(&u));
    let sol = opti
        .solve(&SolveOptions {
            tol: 1e-12,
            ..SolveOptions::default()
        })
        .unwrap();
    let states = ms.states().iter().map(|x| sol.values(x).unwrap()).collect();
    (sol.values(&u).unwrap(), states)
}

#[test]
fn double_integrator_reaches_the_target_on_the_cubic() {
    let last = 10;
    let (u, x) = least_effort(&shooting(last));
    assert_eq!((u.len(), x.len()), (last, last + 1));
    assert_near(x[0][0], 0.0, 1e-8);
    assert_near(x[last][0], 1.0, 1e-8);
    assert_near(x[last][1], 0.0, 1e-8);
    // Piecewise-constant controls make the continuous optimum's linear
    // u = 1.5 - 1.5 t a staircase: each step sits near the line at its
    // interval's midpoint, and the states stay near the cubic.
    let step = 2.0 / 10.0;
    for (k, uk) in u.iter().enumerate() {
        let t_mid = step * (f64::from(u32::try_from(k).unwrap()) + 0.5);
        assert_near(*uk, 1.5 - 1.5 * t_mid, 2e-2);
    }
    for (k, xk) in x.iter().enumerate() {
        let t = step * f64::from(u32::try_from(k).unwrap());
        assert_near(xk[0], 0.75 * t * t - 0.25 * t.powi(3), 5e-3);
    }
}

#[test]
fn every_ode_solver_gives_the_same_answer() {
    let (reference, _) = least_effort(&shooting(8));
    for solver in [
        OdeSolver::Idas,
        OdeSolver::Rk { steps: 2 },
        OdeSolver::Collocation {
            steps: 1,
            degree: 3,
        },
    ] {
        // Piecewise-constant controls make each interval's solution a
        // polynomial, which RK4 and collocation integrate exactly.
        let options = ShootingOptions {
            n_intervals: 8,
            ode: OdeOptions {
                solver,
                ..OdeOptions::default()
            },
        };
        let (u, _) = least_effort(&options);
        for (a, b) in u.iter().zip(&reference) {
            assert_near(*a, *b, 1e-6);
        }
    }
}

#[test]
fn minimum_time_double_integrator() {
    // |u| <= 1 from rest at 0 to rest at 1: bang-bang switching at T/2 with
    // T* = 2, exact with an even number of intervals.
    let mut opti = Opti::new();
    let time = opti.variable(Var::new(2.5).bounds(0.5, 5.0)).unwrap();
    let mut ms =
        MultipleShooting::new(&mut opti, 2, 1, 0.0, FinalTime::Free(time), &shooting(10)).unwrap();
    ms.add_dynamics(&mut opti, double_integrator).unwrap();
    ms.set_initial_state(&mut opti, &[0.0, 0.0]).unwrap();
    ms.set_final_state(&mut opti, &[1.0, 0.0]).unwrap();
    ms.guess_state(&mut opti, 0, 0.0, 1.0).unwrap();
    opti.subject_to_bounds(&ms.control_trajectory(0).unwrap(), -1.0, 1.0)
        .unwrap();
    opti.minimize(time);
    let sol = opti.solve(&SolveOptions::default()).unwrap();
    assert_near(sol.value(time).unwrap(), 2.0, 1e-6);
}

#[test]
fn oscillator_returns_after_one_period() {
    let mut opti = Opti::new();
    let mut ms = MultipleShooting::new(
        &mut opti,
        2,
        0,
        0.0,
        FinalTime::Fixed(2.0 * PI),
        &shooting(20),
    )
    .unwrap();
    ms.add_dynamics(&mut opti, |x, _u, _t| vec![x[1], -x[0]])
        .unwrap();
    ms.set_initial_state(&mut opti, &[1.0, 0.0]).unwrap();
    let sol = opti.solve(&SolveOptions::default()).unwrap();
    for (k, x) in ms.states().iter().enumerate() {
        let t = 2.0 * PI * ms.tau()[k];
        let x = sol.values(x).unwrap();
        assert_near(x[0], t.cos(), 1e-7);
        assert_near(x[1], -t.sin(), 1e-7);
    }
}

#[test]
fn time_varying_dynamics_see_the_true_time() {
    // x' = cos t from x(1) = 0 on [1, 3]: x(t) = sin t - sin 1. Metis
    // integrated every interval with the time restarting at zero.
    let mut opti = Opti::new();
    let mut ms =
        MultipleShooting::new(&mut opti, 1, 0, 1.0, FinalTime::Fixed(3.0), &shooting(4)).unwrap();
    ms.add_dynamics(&mut opti, |_x, _u, t| vec![t.cos()])
        .unwrap();
    ms.set_initial_state(&mut opti, &[0.0]).unwrap();
    let sol = opti.solve(&SolveOptions::default()).unwrap();
    for (k, x) in ms.states().iter().enumerate() {
        let t = 1.0 + 2.0 * ms.tau()[k];
        assert_near(sol.value(x[0]).unwrap(), t.sin() - 1.0_f64.sin(), 1e-8);
    }
}

#[test]
fn brachistochrone_matches_collocation() {
    let solve = |n_intervals| {
        let mut opti = Opti::new();
        let time = opti.variable(Var::new(2.0).bounds(0.5, 10.0)).unwrap();
        let mut ms = MultipleShooting::new(
            &mut opti,
            3,
            1,
            0.0,
            FinalTime::Free(time),
            &shooting(n_intervals),
        )
        .unwrap();
        ms.add_dynamics(&mut opti, |s, u, _t| brachistochrone::dynamics(s, u[0]))
            .unwrap();
        ms.set_initial_state(&mut opti, &[0.0, 10.0, 0.0]).unwrap();
        ms.set_final_state_component(&mut opti, 0, 10.0).unwrap();
        ms.set_final_state_component(&mut opti, 1, 5.0).unwrap();
        ms.guess_state(&mut opti, 0, 0.0, 10.0).unwrap();
        ms.guess_state(&mut opti, 1, 10.0, 5.0).unwrap();
        ms.guess_state(&mut opti, 2, 0.0, 10.0).unwrap();
        ms.guess_control(&mut opti, 0, PI / 4.0).unwrap();
        opti.subject_to_bounds(&ms.control_trajectory(0).unwrap(), 0.0, PI)
            .unwrap();
        opti.minimize(time);
        opti.solve(&SolveOptions::default())
            .unwrap()
            .value(time)
            .unwrap()
    };
    let cycloid = 1.801_603;
    let collocation = brachistochrone::solve(CollocationScheme::HermiteSimpson, 41)
        .unwrap()
        .time;
    // Piecewise-constant controls are first order: the time approaches the
    // cycloid from above, and halving the interval halves the gap.
    let coarse = solve(20);
    let fine = solve(40);
    assert!(coarse > fine && fine > cycloid, "{coarse} {fine}");
    assert_near(fine, collocation, 2e-3);
    let ratio = (coarse - cycloid) / (fine - cycloid);
    assert!((1.5..=4.5).contains(&ratio), "gap ratio {ratio}");
}

#[test]
fn least_effort_matches_collocation() {
    // The same problem on the same grid: Hermite-Simpson collocation finds
    // the continuous optimum, and shooting's staircase controls come within
    // their own discretization error of it.
    let (u, _) = least_effort(&shooting(20));
    let shooting_effort: f64 = u.iter().map(|u| u * u).sum::<f64>() * 0.1;

    let mut opti = Opti::new();
    let mut dc = DirectCollocation::new(
        &mut opti,
        2,
        1,
        0.0,
        FinalTime::Fixed(2.0),
        &CollocationOptions {
            scheme: CollocationScheme::HermiteSimpson,
            n_nodes: 21,
        },
    )
    .unwrap();
    dc.add_dynamics(&mut opti, double_integrator).unwrap();
    dc.set_initial_state(&mut opti, &[0.0, 0.0]).unwrap();
    dc.set_final_state(&mut opti, &[1.0, 0.0]).unwrap();
    opti.minimize(dc.integrate(|_x, u, _t| u[0] * u[0]).unwrap());
    let collocation_effort = opti.solve(&SolveOptions::default()).unwrap().objective();
    assert_near(collocation_effort, 1.5, 1e-6);
    // The staircase costs slightly more than the continuous optimum.
    assert!(shooting_effort > collocation_effort);
    assert_near(shooting_effort, collocation_effort, 1e-2);
}

#[test]
fn invalid_requests_are_errors() {
    let mut opti = Opti::new();
    assert!(matches!(
        MultipleShooting::new(&mut opti, 1, 0, 0.0, FinalTime::Fixed(1.0), &shooting(0)),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        MultipleShooting::new(&mut opti, 0, 0, 0.0, FinalTime::Fixed(1.0), &shooting(2)),
        Err(Error::Invalid(_))
    ));
    let bad_solver = ShootingOptions {
        n_intervals: 2,
        ode: OdeOptions {
            solver: OdeSolver::Rk { steps: 0 },
            ..OdeOptions::default()
        },
    };
    let mut ms =
        MultipleShooting::new(&mut opti, 2, 1, 0.0, FinalTime::Fixed(1.0), &bad_solver).unwrap();
    let before = opti.n_constraints();
    assert!(matches!(
        ms.add_dynamics(&mut opti, double_integrator),
        Err(Error::Invalid(_))
    ));
    let mut ms =
        MultipleShooting::new(&mut opti, 2, 1, 0.0, FinalTime::Fixed(1.0), &shooting(3)).unwrap();
    assert!(matches!(
        ms.add_dynamics(&mut opti, |x, _u, _t| vec![x[1]]),
        Err(Error::Shape { .. })
    ));
    assert_eq!(opti.n_constraints(), before);
    ms.add_dynamics(&mut opti, double_integrator).unwrap();
    assert_eq!(opti.n_constraints(), before + 2 * 3);
    assert!(matches!(
        ms.add_dynamics(&mut opti, double_integrator),
        Err(Error::Invalid(_))
    ));
    assert_eq!((ms.n_intervals(), ms.controls().len()), (3, 3));
    assert!(matches!(ms.control(3), Err(Error::Invalid(_))));
}
