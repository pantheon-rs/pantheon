//! Native adaptive IVP solves, after Metis `solve_ivp` tests: errors
//! against analytic solutions within tolerance on linear, logistic and
//! Kepler problems, dense output, a step-count regression, and every
//! failure path.

#![allow(clippy::float_cmp)] // Endpoints are returned exactly.

use mercury::Error;
use mercury::ivp::{IvpOptions, solve_ivp};

fn grid(t0: f64, tf: f64, n: u32) -> Vec<f64> {
    (0..n)
        .map(|i| t0 + (tf - t0) * f64::from(i) / f64::from(n - 1))
        .collect()
}

#[test]
fn exponential_decay_matches_the_analytic_solution() {
    let t_eval = grid(0.0, 10.0, 100);
    let sol = solve_ivp(
        |_t, y: &[f64]| vec![-0.5 * y[0]],
        (0.0, 10.0),
        &[2.5],
        Some(&t_eval),
        &IvpOptions::default(),
    )
    .unwrap();
    assert_eq!(sol.t, t_eval);
    assert_eq!(sol.y[0], vec![2.5]);
    for (t, y) in sol.t.iter().zip(&sol.y) {
        assert!((y[0] - 2.5 * (-0.5 * t).exp()).abs() < 1e-6, "t = {t}");
    }
}

#[test]
fn harmonic_oscillator_and_dense_output_hold_tight_tolerances() {
    let w = 2.0;
    let opts = IvpOptions {
        rtol: 1e-10,
        atol: 1e-12,
        ..IvpOptions::default()
    };
    let t_eval = grid(0.0, 10.0, 2001);
    let sol = solve_ivp(
        |_t, y: &[f64]| vec![y[1], -w * w * y[0]],
        (0.0, 10.0),
        &[1.0, 0.0],
        Some(&t_eval),
        &opts,
    )
    .unwrap();
    // Dense output between steps is fourth order, so it carries more error
    // than the steps themselves; 1e-8 bounds both.
    for (t, y) in sol.t.iter().zip(&sol.y) {
        assert!((y[0] - (w * t).cos()).abs() < 1e-8, "t = {t}");
        assert!((y[1] + w * (w * t).sin()).abs() < 1e-8, "t = {t}");
    }
    // Far fewer steps than output points: the samples come from dense output.
    assert!(sol.n_steps < t_eval.len(), "{} steps", sol.n_steps);
}

#[test]
fn logistic_growth_and_backward_decay() {
    // y' = r y (1 - y/K), y(t) = K / (1 + (K/y0 - 1) e^{-rt}).
    let (r, k, y0) = (0.8, 10.0, 0.5);
    let exact = |t: f64| k / (1.0 + (k / y0 - 1.0) * (-r * t).exp());
    let f = |_t: f64, y: &[f64]| vec![r * y[0] * (1.0 - y[0] / k)];
    let forward = solve_ivp(f, (0.0, 12.0), &[y0], None, &IvpOptions::default()).unwrap();
    assert_eq!(*forward.t.last().unwrap(), 12.0);
    for (t, y) in forward.t.iter().zip(&forward.y) {
        assert!((y[0] - exact(*t)).abs() < 1e-5, "t = {t}");
    }
    // Backward: y' = y/2 from y(10) = e^5 back to t = 0, where errors decay.
    let back_eval = grid(10.0, 0.0, 6);
    let backward = solve_ivp(
        |_t, y: &[f64]| vec![0.5 * y[0]],
        (10.0, 0.0),
        &[5f64.exp()],
        Some(&back_eval),
        &IvpOptions {
            rtol: 1e-9,
            atol: 1e-12,
            ..IvpOptions::default()
        },
    )
    .unwrap();
    assert_eq!(backward.t, back_eval);
    assert!(backward.n_steps > 1);
    for (t, y) in backward.t.iter().zip(&backward.y) {
        let want = (0.5 * t).exp();
        assert!((y[0] - want).abs() < 1e-8 * want, "t = {t}");
    }
}

#[test]
fn kepler_orbit_closes_and_conserves_energy() {
    // Unit-μ two-body problem with eccentricity 0.5 from periapsis: period
    // 2π, energy -1/2, angular momentum sqrt(1 - e²).
    let e: f64 = 0.5;
    let y0 = [1.0 - e, 0.0, 0.0, ((1.0 + e) / (1.0 - e)).sqrt()];
    let kepler = |_t: f64, s: &[f64]| {
        let r3 = s[0].hypot(s[1]).powi(3);
        vec![s[2], s[3], -s[0] / r3, -s[1] / r3]
    };
    let period = 2.0 * std::f64::consts::PI;
    let sol = solve_ivp(
        kepler,
        (0.0, period),
        &y0,
        None,
        &IvpOptions {
            rtol: 1e-11,
            atol: 1e-13,
            ..IvpOptions::default()
        },
    )
    .unwrap();
    let last = sol.y.last().unwrap();
    for (got, want) in last.iter().zip(&y0) {
        assert!((got - want).abs() < 1e-8, "{last:?} vs {y0:?}");
    }
    for s in &sol.y {
        let energy = 0.5 * (s[2] * s[2] + s[3] * s[3]) - 1.0 / s[0].hypot(s[1]);
        let momentum = s[0] * s[3] - s[1] * s[2];
        assert!((energy + 0.5).abs() < 1e-9, "energy {energy}");
        assert!((momentum - (1.0 - e * e).sqrt()).abs() < 1e-9);
    }
}

#[test]
fn step_counts_are_stable() {
    // A regression guard on the step controller.
    let sol = solve_ivp(
        |_t, y: &[f64]| vec![y[1], -4.0 * y[0]],
        (0.0, 10.0),
        &[1.0, 0.0],
        None,
        &IvpOptions::default(),
    )
    .unwrap();
    assert_eq!(
        (sol.n_steps, sol.n_rejected, sol.n_evals),
        (STEPS, REJECTED, EVALS)
    );
    assert_eq!(sol.t.len(), sol.n_steps + 1);
}

const STEPS: usize = 99;
const REJECTED: usize = 19;
/// The first evaluation, one for the first-step estimate and six per attempt.
const EVALS: usize = 2 + 6 * (STEPS + REJECTED);

#[test]
fn step_limits_are_respected() {
    let sol = solve_ivp(
        |_t, y: &[f64]| vec![-y[0]],
        (0.0, 1.0),
        &[1.0],
        None,
        &IvpOptions {
            max_step: 0.01,
            first_step: Some(0.001),
            ..IvpOptions::default()
        },
    )
    .unwrap();
    assert!(sol.t.windows(2).all(|w| w[1] - w[0] <= 0.01 + 1e-15));
    assert!((sol.t[1] - 0.001).abs() < 1e-15);
}

#[test]
fn failures_return_errors_with_the_time_reached() {
    // y' = y², y(0) = 1 blows up at t = 1.
    let blowup = solve_ivp(
        |_t, y: &[f64]| vec![y[0] * y[0]],
        (0.0, 2.0),
        &[1.0],
        None,
        &IvpOptions::default(),
    );
    match blowup {
        Err(Error::Integration { t, .. }) => assert!((t - 1.0).abs() < 1e-3, "t = {t}"),
        other => panic!("{other:?}"),
    }
    let budget = solve_ivp(
        |_t, y: &[f64]| vec![y[1], -100.0 * y[0]],
        (0.0, 100.0),
        &[1.0, 0.0],
        None,
        &IvpOptions {
            max_evals: 200,
            ..IvpOptions::default()
        },
    );
    match budget {
        Err(Error::Integration { t, reason }) => {
            assert!(t > 0.0 && t < 100.0);
            assert!(reason.contains("evaluation limit"), "{reason}");
        }
        other => panic!("{other:?}"),
    }
    // A non-finite derivative everywhere past t = 0.5.
    let nan = solve_ivp(
        |t, _y: &[f64]| vec![if t > 0.5 { f64::NAN } else { 1.0 }],
        (0.0, 1.0),
        &[0.0],
        None,
        &IvpOptions::default(),
    );
    match nan {
        Err(Error::Integration { t, reason }) => {
            assert!(t <= 0.5, "t = {t}");
            assert!(reason.contains("non-finite"), "{reason}");
        }
        other => panic!("{other:?}"),
    }
    assert!(matches!(
        solve_ivp(
            |_t, _y: &[f64]| vec![0.0, 0.0],
            (0.0, 1.0),
            &[1.0],
            None,
            &IvpOptions::default()
        ),
        Err(Error::Shape { .. })
    ));
}

#[test]
fn bad_requests_are_rejected() {
    let f = |_t: f64, y: &[f64]| vec![-y[0]];
    let opts = IvpOptions::default();
    let bad = [
        solve_ivp(f, (0.0, 1.0), &[], None, &opts),
        solve_ivp(f, (0.0, 1.0), &[f64::NAN], None, &opts),
        solve_ivp(f, (1.0, 1.0), &[1.0], None, &opts),
        solve_ivp(f, (0.0, f64::INFINITY), &[1.0], None, &opts),
        solve_ivp(
            f,
            (0.0, 1.0),
            &[1.0],
            None,
            &IvpOptions { rtol: 0.0, ..opts },
        ),
        solve_ivp(
            f,
            (0.0, 1.0),
            &[1.0],
            None,
            &IvpOptions {
                max_step: 0.0,
                ..opts
            },
        ),
        solve_ivp(
            f,
            (0.0, 1.0),
            &[1.0],
            None,
            &IvpOptions {
                first_step: Some(-1.0),
                ..opts
            },
        ),
        solve_ivp(f, (0.0, 1.0), &[1.0], Some(&[0.5, 0.2]), &opts),
        solve_ivp(f, (0.0, 1.0), &[1.0], Some(&[0.5, 1.5]), &opts),
        solve_ivp(f, (1.0, 0.0), &[1.0], Some(&[0.2, 0.5]), &opts),
    ];
    for (i, result) in bad.into_iter().enumerate() {
        assert!(matches!(result, Err(Error::Invalid(_))), "case {i}");
    }
}
