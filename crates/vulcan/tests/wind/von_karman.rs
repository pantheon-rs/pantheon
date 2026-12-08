use atlas::random::Key;
use mercury::model;
use mercury::testing::{Options, assert_differentiable};
use vulcan::turbulence::TurbulenceParams;
use vulcan::von_karman::{
    SPECTRAL_CONSTANT, U_POLES, U_RESIDUES, VW_POLES, VW_RESIDUES, VonKarmanDraws, VonKarmanState,
    psd_u, psd_vw, step,
};

use crate::spectral::{autocovariance, band_ratio, integrate_half_line};

/// The handbook's polynomials, ascending powers of `x = (L/V) s`.
const U_NUM: [f64; 2] = [1.0, 0.25];
const U_DEN: [f64; 3] = [1.0, 1.357, 0.1987];
const VW_NUM: [f64; 3] = [1.0, 2.7478, 0.3398];
const VW_DEN: [f64; 4] = [1.0, 2.9958, 1.9754, 0.1539];

fn poly(c: &[f64], x: f64) -> f64 {
    c.iter().rev().fold(0.0, |acc, &ci| acc * x + ci)
}

/// `|N(jy)/D(jy)|²` of the handbook polynomials.
fn gain2(num: &[f64], den: &[f64], y: f64) -> f64 {
    let eval = |c: &[f64]| {
        // Σ cₖ (jy)ᵏ, by powers of j.
        let (mut re, mut im, mut power) = (0.0, 0.0, 1.0);
        for (k, ci) in c.iter().enumerate() {
            match k % 4 {
                0 => re += ci * power,
                1 => im += ci * power,
                2 => re -= ci * power,
                _ => im -= ci * power,
            }
            power *= y;
        }
        re * re + im * im
    };
    eval(num) / eval(den)
}

#[test]
fn poles_and_residues_are_the_handbook_filters() {
    for (poles, residues, num, den) in [
        (&U_POLES[..], &U_RESIDUES[..], &U_NUM[..], &U_DEN[..]),
        (&VW_POLES[..], &VW_RESIDUES[..], &VW_NUM[..], &VW_DEN[..]),
    ] {
        for p in poles {
            assert!(poly(den, -p).abs() < 1e-13, "D(-{p}) = {}", poly(den, -p));
        }
        for x in [0.0, 0.2, 1.0, 4.0, 30.0] {
            let sum: f64 = poles.iter().zip(residues).map(|(p, r)| r / (x + p)).sum();
            let ratio = poly(num, x) / poly(den, x);
            assert!(
                (sum - ratio).abs() < 1e-13 * ratio.abs().max(1e-3),
                "x = {x}"
            );
        }
    }
}

#[test]
fn the_spectral_constant_normalizes_the_spectra() {
    // a = Γ(1/3) / (√π Γ(5/6)), with Γ(1/3) = 2.678 938 534 707 747 6 and
    // Γ(5/6) = 1.128 787 029 908 125 9 (DLMF 5.4.ii).
    let a = 2.678_938_534_707_747_6 / (core::f64::consts::PI.sqrt() * 1.128_787_029_908_126);
    assert!((SPECTRAL_CONSTANT - a).abs() < 1e-3);
    let (sigma, l) = (1.3, 762.0);
    let u = integrate_half_line(|omega| psd_u(omega, sigma, l));
    let v = integrate_half_line(|omega| psd_vw(omega, sigma, l));
    // 1.339 is a to four digits, so the integrals are σ² to about 1e-4.
    assert!((u / (sigma * sigma) - 1.0).abs() < 5e-4, "{u}");
    assert!((v / (sigma * sigma) - 1.0).abs() < 5e-4, "{v}");
}

#[test]
fn the_rational_filters_follow_the_spectra() {
    // |H|² against Φ, both per unit σ² and with L = 1: within 4 % up to
    // LΩ = 10, as the module docs say.
    for y in [0.01, 0.1, 0.3, 1.0, 3.0, 10.0] {
        let u = 2.0 / core::f64::consts::PI * gain2(&U_NUM, &U_DEN, y) / psd_u(y, 1.0, 1.0);
        let v = 1.0 / core::f64::consts::PI * gain2(&VW_NUM, &VW_DEN, y) / psd_vw(y, 1.0, 1.0);
        assert!(
            (u - 1.0).abs() < 0.04 && (v - 1.0).abs() < 0.04,
            "LΩ = {y}: {u}, {v}"
        );
    }
}

/// Stationary variance of the lag sum, per σ²: `κ² Σ ρᵢρⱼ 2/(pᵢ+pⱼ)` at
/// lag zero, times `e^(-pⱼ h)` at a separation of `h` scale lengths.
fn lag_correlation(poles: &[f64], residues: &[f64], kappa2: f64, h: f64) -> f64 {
    let mut sum = 0.0;
    for (pi, ri) in poles.iter().zip(residues) {
        for (pj, rj) in poles.iter().zip(residues) {
            sum += ri * rj * 2.0 / (pi + pj) * (-pj * h).exp();
        }
    }
    kappa2 * sum
}

#[test]
fn the_filter_variances_are_the_documented_fractions() {
    assert!((lag_correlation(&U_POLES, &U_RESIDUES, 1.0, 0.0) - 0.969).abs() < 1e-3);
    assert!((lag_correlation(&VW_POLES, &VW_RESIDUES, 0.5, 0.0) - 0.962).abs() < 1e-3);
}

const fn params() -> TurbulenceParams<f64> {
    TurbulenceParams {
        sigma_u_mps: 2.0,
        sigma_v_mps: 1.5,
        sigma_w_mps: 1.0,
        l_u_m: 100.0,
        l_v_m: 60.0,
        l_w_m: 40.0,
    }
}

fn simulate(p: &TurbulenceParams<f64>, v: f64, dt: f64, n: u64, seed: u64) -> [Vec<f64>; 3] {
    let key = Key::from_ids(&[seed, Key::id("von karman")]);
    let mut state = VonKarmanState::stationary(&VonKarmanDraws::from_key(&key, 0));
    let mut out = [Vec::new(), Vec::new(), Vec::new()];
    for k in 1..=n {
        let (next, gust) = step(&state, p, v, dt, &VonKarmanDraws::from_key(&key, k));
        state = next;
        for (axis, series) in out.iter_mut().enumerate() {
            series.push(gust[axis]);
        }
    }
    out
}

#[test]
fn coarse_steps_keep_the_exact_variance_and_correlation() {
    let p = params();
    let (v, dt) = (100.0, 0.4);
    let gusts = simulate(&p, v, dt, 100_000, 1);
    let sigmas = [p.sigma_u_mps, p.sigma_v_mps, p.sigma_w_mps];
    let scales = [p.l_u_m, p.l_v_m, p.l_w_m];
    for axis in 0..3 {
        let (poles, residues, kappa2) = if axis == 0 {
            (&U_POLES[..], &U_RESIDUES[..], 1.0)
        } else {
            (&VW_POLES[..], &VW_RESIDUES[..], 0.5)
        };
        let var = autocovariance(&gusts[axis], 0);
        let expected = sigmas[axis].powi(2) * lag_correlation(poles, residues, kappa2, 0.0);
        assert!(
            (var / expected - 1.0).abs() < 0.03,
            "axis {axis}: {var} vs {expected}"
        );
        for lag in [1_u32, 2, 4] {
            let h = f64::from(lag) * v * dt / scales[axis];
            let rho = autocovariance(&gusts[axis], lag as usize) / var;
            let expected = lag_correlation(poles, residues, kappa2, h)
                / lag_correlation(poles, residues, kappa2, 0.0);
            assert!(
                (rho - expected).abs() < 0.02,
                "axis {axis}, lag {lag}: {rho} vs {expected}"
            );
        }
    }
}

#[test]
fn sample_spectra_match_the_von_karman_spectra() {
    let p = params();
    let (v, dt) = (100.0, 0.02);
    let gusts = simulate(&p, v, dt, 400_000, 2);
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
fn very_short_steps_stay_finite() {
    // Δt V / L = 1e-9: the increments are collinear to rounding, and the
    // Cholesky factor drops the components that round away.
    let p = params();
    let key = Key::from_ids(&[5, Key::id("short")]);
    let mut state = VonKarmanState::stationary(&VonKarmanDraws::from_key(&key, 0));
    for k in 1..100 {
        let (next, gust) = step(&state, &p, 1e-5, 1e-2, &VonKarmanDraws::from_key(&key, k));
        state = next;
        assert!(gust.iter().all(|g| g.is_finite()));
    }
    let zero = VonKarmanDraws {
        u: [0.0; 2],
        v: [0.0; 3],
        w: [0.0; 3],
    };
    let (rest, gust) = step(&VonKarmanState::default(), &p, 50.0, 0.1, &zero);
    assert_eq!(rest, VonKarmanState::default());
    assert!(gust.norm() < 1e-300);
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
        let state = VonKarmanState {
            u: [x[4], x[5]],
            v: [x[5], x[4], x[5]],
            w: [x[4], x[4], x[5]],
        };
        let draws = VonKarmanDraws {
            u: [x[5], x[4]],
            v: [x[4], x[5], x[4]],
            w: [x[5], x[5], x[4]],
        };
        let (next, gust) = step(&state, &p, x[2], x[3], &draws);
        let stationary = VonKarmanState::stationary(&draws);
        vec![
            gust.x,
            gust.y,
            gust.z,
            next.v[2],
            next.u[1],
            stationary.w[2],
            psd_u(x[3], x[0], x[1]),
            psd_vw(x[3], x[0], x[1]),
        ]
    });
    // Steps of 0.01 to 2 scale lengths. Much shorter ones are exact too,
    // but their nearly collinear increments leave a finite difference in
    // f64 too few digits to check the derivative against.
    let points: [&[f64]; 3] = [
        &[1.5, 400.0, 20.0, 0.2, 0.3, -0.7],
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
    let draws = VonKarmanDraws::from_key(&Key::from_ids(&[3, Key::id("still")]), 0);
    let (start, _) = step(&VonKarmanState::default(), &p, 50.0, 0.1, &draws);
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
    let draws = VonKarmanDraws::from_key(&Key::from_ids(&[3, Key::id("degenerate")]), 0);
    let (start, _) = step(&VonKarmanState::default(), &params(), 50.0, 0.1, &draws);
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
        let (from_rest, _) = step(&VonKarmanState::default(), &p, 50.0, 0.1, &draws);
        assert!(from_start == from_rest, "{from_start:?} {from_rest:?}");
        assert!(gust.iter().all(|g| g.is_finite()));
    }
}
