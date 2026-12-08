use atlas::random::Key;
use mercury::model;
use mercury::testing::{Options, assert_differentiable};
use vulcan::dryden::{DrydenDraws, DrydenState, psd_u, psd_vw, step};
use vulcan::turbulence::{Severity, Spectrum, TurbulenceParams, mil_spec_params};

use crate::spectral::{autocovariance, band_ratio, integrate_half_line};

const fn params() -> TurbulenceParams<f64> {
    TurbulenceParams {
        sigma_u_mps: 2.0,
        sigma_v_mps: 1.5,
        sigma_w_mps: 1.0,
        l_u_m: 300.0,
        l_v_m: 200.0,
        l_w_m: 100.0,
    }
}

/// A stationary run of `n` steps: the gusts along each axis.
fn simulate(p: &TurbulenceParams<f64>, v: f64, dt: f64, n: u64, seed: u64) -> [Vec<f64>; 3] {
    let key = Key::from_ids(&[seed, Key::id("dryden")]);
    let mut state = DrydenState::stationary(&DrydenDraws::from_key(&key, 0));
    let mut out = [Vec::new(), Vec::new(), Vec::new()];
    for k in 1..=n {
        let (next, gust) = step(&state, p, v, dt, &DrydenDraws::from_key(&key, k));
        state = next;
        for (axis, series) in out.iter_mut().enumerate() {
            series.push(gust[axis]);
        }
    }
    out
}

#[test]
fn spectra_integrate_to_the_variance() {
    let (sigma, l) = (1.7, 250.0);
    let u = integrate_half_line(|omega| psd_u(omega, sigma, l));
    let v = integrate_half_line(|omega| psd_vw(omega, sigma, l));
    assert!((u / (sigma * sigma) - 1.0).abs() < 1e-6);
    assert!((v / (sigma * sigma) - 1.0).abs() < 1e-6);
    // At zero frequency, 2σ²L/π and σ²L/π.
    assert!((psd_u(0.0, 1.0, l) - 2.0 * l / core::f64::consts::PI).abs() < 1e-12);
    assert!((psd_vw(0.0, 1.0, l) - l / core::f64::consts::PI).abs() < 1e-12);
}

/// The Dryden autocorrelations at separation `xi_m`, normalized:
/// `e^(-ξ/L)` longitudinally, `(1 - ξ/2L) e^(-ξ/L)` laterally.
fn correlation(axis: usize, xi_m: f64, l_m: f64) -> f64 {
    let r = xi_m / l_m;
    if axis == 0 {
        (-r).exp()
    } else {
        (1.0 - r / 2.0) * (-r).exp()
    }
}

#[test]
fn coarse_steps_keep_the_exact_variance_and_correlation() {
    // Δt V / L from 0.33 to 1: far too coarse for an Euler or Tustin
    // filter, exact here.
    let p = params();
    let (v, dt) = (100.0, 1.0);
    let gusts = simulate(&p, v, dt, 100_000, 1);
    let sigmas = [p.sigma_u_mps, p.sigma_v_mps, p.sigma_w_mps];
    let scales = [p.l_u_m, p.l_v_m, p.l_w_m];
    for axis in 0..3 {
        let var = autocovariance(&gusts[axis], 0);
        assert!(
            (var / sigmas[axis].powi(2) - 1.0).abs() < 0.03,
            "axis {axis}: {var}"
        );
        for lag in [1_u32, 2, 4] {
            let rho = autocovariance(&gusts[axis], lag as usize) / var;
            let expected = correlation(axis, f64::from(lag) * v * dt, scales[axis]);
            assert!(
                (rho - expected).abs() < 0.02,
                "axis {axis}, lag {lag}: {rho} vs {expected}"
            );
        }
    }
}

#[test]
fn sample_spectra_match_the_dryden_spectra() {
    // Short scale lengths, so that a 4096-sample segment spans many of
    // them and many segments average out the scatter.
    let p = TurbulenceParams {
        l_u_m: 100.0,
        l_v_m: 60.0,
        l_w_m: 40.0,
        ..params()
    };
    let (v, dt) = (100.0, 0.02);
    let gusts = simulate(&p, v, dt, 400_000, 7);
    let sigmas = [p.sigma_u_mps, p.sigma_v_mps, p.sigma_w_mps];
    let scales = [p.l_u_m, p.l_v_m, p.l_w_m];
    for axis in 0..3 {
        let analytic = |omega: f64| {
            if axis == 0 {
                psd_u(omega, sigmas[axis], scales[axis])
            } else {
                psd_vw(omega, sigmas[axis], scales[axis])
            }
        };
        // Bands starting at LΩ = 0.3, 1 and 3, well below the Nyquist
        // frequency (LΩ = 63 for the longest scale).
        for l_omega in [0.3, 1.0, 3.0] {
            let ratio = band_ratio(&gusts[axis], dt, v, l_omega / scales[axis], analytic);
            assert!(
                (ratio - 1.0).abs() < 0.08,
                "axis {axis}, LΩ = {l_omega}: {ratio}"
            );
        }
    }
}

#[test]
fn starts_at_rest_and_from_the_stationary_distribution() {
    let p = params();
    let zero = DrydenDraws {
        u: 0.0,
        v: [0.0; 2],
        w: [0.0; 2],
    };
    let (state, gust) = step(&DrydenState::default(), &p, 50.0, 0.1, &zero);
    assert_eq!(state, DrydenState::default());
    assert!(gust.norm() < 1e-300);
    // The stationary pairs have covariance [[2, 1], [1, 1]].
    let key = Key::from_ids(&[3, Key::id("stationary")]);
    let (mut s11, mut s12, mut s22) = (0.0, 0.0, 0.0);
    let n = 50_000;
    for k in 0..n {
        let s = DrydenState::stationary(&DrydenDraws::from_key(&key, k));
        s11 += s.v[0] * s.v[0];
        s12 += s.v[0] * s.v[1];
        s22 += s.v[1] * s.v[1];
    }
    let n = 50_000.0;
    assert!(
        (s11 / n - 2.0).abs() < 0.05
            && (s12 / n - 1.0).abs() < 0.03
            && (s22 / n - 1.0).abs() < 0.03
    );
}

#[test]
fn mil_spec_turbulence_runs_at_any_height() {
    let key = Key::from_ids(&[4, Key::id("mil-spec")]);
    for alt_m in [3.0, 150.0, 450.0, 9_000.0] {
        let p = mil_spec_params(
            alt_m,
            Severity::Severe.wind_20ft_mps(),
            Severity::Severe.exceedance(),
            Spectrum::Dryden,
        );
        let mut state = DrydenState::stationary(&DrydenDraws::from_key(&key, 0));
        for k in 1..200 {
            let (next, gust) = step(&state, &p, 70.0, 0.01, &DrydenDraws::from_key(&key, k));
            state = next;
            assert!(
                gust.iter()
                    .all(|g| g.is_finite() && g.abs() < 10.0 * p.sigma_u_mps)
            );
        }
    }
}

#[test]
fn traces_with_derivatives() {
    let m = model!(|x| {
        let p = TurbulenceParams {
            sigma_u_mps: x[0],
            sigma_v_mps: x[0] * 0.8,
            sigma_w_mps: x[0] * 0.5,
            l_u_m: x[1],
            l_v_m: x[1] * 0.5,
            l_w_m: x[1] * 0.25,
        };
        let state = DrydenState {
            u: x[4],
            v: [x[5], x[4]],
            w: [x[4], x[5]],
        };
        let draws = DrydenDraws {
            u: x[5],
            v: [x[4], x[5]],
            w: [x[5], x[4]],
        };
        let (next, gust) = step(&state, &p, x[2], x[3], &draws);
        let stationary = DrydenState::stationary(&draws);
        vec![
            gust.x,
            gust.y,
            gust.z,
            next.v[1],
            next.w[0],
            stationary.v[1],
            psd_u(x[3], x[0], x[1]),
            psd_vw(x[3], x[0], x[1]),
        ]
    });
    // Δt V / L_w from 0.002 (the series side of the gamma function) to
    // 8 (the closed form).
    let points: [&[f64]; 3] = [
        &[1.5, 400.0, 20.0, 0.01, 0.3, -0.7],
        &[3.0, 100.0, 100.0, 0.05, -1.1, 0.4],
        &[0.7, 50.0, 200.0, 0.5, 0.9, 1.6],
    ];
    assert_differentiable(&m, &points, &Options::default());
}

#[test]
fn standing_still_freezes_the_turbulence() {
    // At zero airspeed the state holds and no noise enters; moving again
    // carries on from there.
    let p = params();
    let draws = DrydenDraws::from_key(&Key::from_ids(&[3, Key::id("still")]), 0);
    let (start, _) = step(&DrydenState::default(), &p, 50.0, 0.1, &draws);
    for v in [0.0, -5.0] {
        let (held, gust) = step(&start, &p, v, 0.1, &draws);
        assert!(held == start, "{held:?}");
        assert!(gust.iter().all(|g| g.is_finite()));
    }
    let (moved, gust) = step(&start, &p, 50.0, 0.1, &draws);
    assert!(moved != start && gust.iter().all(|g| g.is_finite()));
}

#[test]
fn degenerate_scale_lengths_decorrelate() {
    // A scale length of zero or less has no correlation: standing still
    // holds, and a moving step forgets the old state entirely. A vanishing
    // positive one does the same, without overflowing.
    let draws = DrydenDraws::from_key(&Key::from_ids(&[3, Key::id("degenerate")]), 0);
    let (start, _) = step(&DrydenState::default(), &params(), 50.0, 0.1, &draws);
    for (l_u_m, l_v_m, l_w_m) in [(0.0, -1.0, 0.0), (1e-300, 1e-300, 1e-300)] {
        let p = TurbulenceParams {
            l_u_m,
            l_v_m,
            l_w_m,
            ..params()
        };
        let (held, gust) = step(&start, &p, 0.0, 0.1, &draws);
        assert!(held == start && gust.iter().all(|g| g.is_finite()));
        let (from_start, gust) = step(&start, &p, 50.0, 0.1, &draws);
        let (from_rest, _) = step(&DrydenState::default(), &p, 50.0, 0.1, &draws);
        assert!(from_start == from_rest, "{from_start:?} {from_rest:?}");
        assert!(gust.iter().all(|g| g.is_finite()));
    }
}
