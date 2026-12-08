use atlas::linalg::Vector3;
use atlas::random::{Key, normal};
use mercury::model;
use mercury::testing::{Options, assert_differentiable};
use vulcan::turbulence::{
    EXCEEDANCE_ALTITUDES_FT, Exceedance, GustRateState, Severity, Spectrum, TurbulenceParams,
    discrete_gust_mps, exceedance_sigma_mps, gust_rates_step, mil_spec_params,
};
use vulcan::units::{M_PER_FT, MPS_PER_KT};

use crate::spectral::{autocovariance, integrate_half_line};

const FT: f64 = M_PER_FT;

fn params(alt_m: f64, severity: Severity, spectrum: Spectrum) -> TurbulenceParams<f64> {
    mil_spec_params(
        alt_m,
        severity.wind_20ft_mps(),
        severity.exceedance(),
        spectrum,
    )
}

#[test]
fn severities_are_the_handbook_winds_and_curves() {
    // 15, 30 and 45 kt; the C++ used 7.5, 15 and 30 m/s, so its severe
    // turbulence was a third too strong.
    assert!((Severity::Light.wind_20ft_mps() - 15.0 * MPS_PER_KT).abs() < 1e-15);
    assert!((Severity::Moderate.wind_20ft_mps() - 15.433_333_333_333_334).abs() < 1e-12);
    assert!((Severity::Severe.wind_20ft_mps() - 23.15).abs() < 1e-12);
    assert_eq!(Severity::Light.exceedance(), Exceedance::OneIn100);
    assert_eq!(Severity::Moderate.exceedance(), Exceedance::OneIn1000);
    assert_eq!(Severity::Severe.exceedance(), Exceedance::OneIn100k);
    assert!((Exceedance::OneIn5.probability() - 0.2).abs() < 1e-16);
    assert!((Exceedance::OneInMillion.probability() - 1e-6).abs() < 1e-22);
}

#[test]
fn low_altitude_follows_the_handbook_formulas() {
    for h_ft in [10.0, 50.0, 200.0, 500.0, 999.0] {
        let p = params(h_ft * FT, Severity::Moderate, Spectrum::Dryden);
        let k: f64 = 0.177 + 0.000_823 * h_ft;
        let sigma_w = 0.1 * Severity::Moderate.wind_20ft_mps();
        assert!((p.sigma_w_mps - sigma_w).abs() < 1e-12);
        assert!((p.sigma_u_mps - sigma_w / k.powf(0.4)).abs() < 1e-12);
        assert!((p.sigma_v_mps - p.sigma_u_mps).abs() < 1e-15);
        assert!((p.l_w_m - h_ft * FT).abs() < 1e-9);
        assert!((p.l_u_m - h_ft / k.powf(1.2) * FT).abs() < 1e-9);
        assert!((p.l_v_m - p.l_u_m).abs() < 1e-15);
    }
    // Below 10 ft, as at 10 ft.
    let ground = params(0.0, Severity::Light, Spectrum::Dryden);
    let ten = params(10.0 * FT, Severity::Light, Spectrum::Dryden);
    assert!((ground.l_w_m - ten.l_w_m).abs() < 1e-12);
    // At 1000 ft, 0.177 + 0.823 = 1: isotropic, L = 1000 ft.
    let p = params(1_000.0 * FT, Severity::Light, Spectrum::VonKarman);
    assert!((p.l_u_m - 1_000.0 * FT).abs() < 1e-9 && (p.l_w_m - 1_000.0 * FT).abs() < 1e-9);
    assert!((p.sigma_u_mps - p.sigma_w_mps).abs() < 1e-12);
}

#[test]
fn high_altitude_reads_figure_7() {
    // At the tabulated altitudes, the tabulated values (ft/s).
    let cases = [
        (Exceedance::OneIn100, 3_750.0, 7.4),
        (Exceedance::OneIn1000, 15_000.0, 8.0),
        (Exceedance::OneIn100k, 25_000.0, 20.0),
        (Exceedance::OneInMillion, 80_000.0, 7.2),
        (Exceedance::OneIn5, 7_500.0, 0.0),
    ];
    for (curve, h_ft, sigma_fps) in cases {
        assert!((exceedance_sigma_mps(h_ft * FT, curve) - sigma_fps * FT).abs() < 1e-12);
    }
    // Linear between, held beyond.
    let mid = exceedance_sigma_mps(20_000.0 * FT, Exceedance::OneIn1000);
    assert!((mid - 7.3 * FT).abs() < 1e-12);
    let above = exceedance_sigma_mps(100_000.0 * FT, Exceedance::OneIn100k);
    assert!((above - 5.1 * FT).abs() < 1e-12);
    let below = exceedance_sigma_mps(0.0, Exceedance::OneIn100);
    assert!((below - 6.6 * FT).abs() < 1e-12);
    assert_eq!(EXCEEDANCE_ALTITUDES_FT.len(), 12);
    // Isotropic, with the form's scale length.
    let dryden = params(30_000.0 * FT, Severity::Severe, Spectrum::Dryden);
    let karman = params(30_000.0 * FT, Severity::Severe, Spectrum::VonKarman);
    assert!(
        (dryden.l_u_m - 1_750.0 * FT).abs() < 1e-9 && (dryden.l_w_m - dryden.l_v_m).abs() < 1e-12
    );
    assert!((karman.l_v_m - 2_500.0 * FT).abs() < 1e-9);
    assert!((dryden.sigma_u_mps - 18.0 * FT).abs() < 1e-12);
    assert!((dryden.sigma_w_mps - dryden.sigma_v_mps).abs() < 1e-15);
}

#[test]
fn medium_altitude_blends_continuously() {
    for spectrum in [Spectrum::Dryden, Spectrum::VonKarman] {
        for (edge, side) in [(1_000.0, -1e-6), (2_000.0, 1e-6)] {
            let a = params((edge + side) * FT, Severity::Moderate, spectrum);
            let b = params(edge * FT, Severity::Moderate, spectrum);
            for (x, y) in [
                (a.sigma_u_mps, b.sigma_u_mps),
                (a.sigma_w_mps, b.sigma_w_mps),
                (a.l_u_m, b.l_u_m),
                (a.l_w_m, b.l_w_m),
            ] {
                assert!((x - y).abs() < 1e-6, "{edge}: {x} vs {y}");
            }
        }
        // Halfway, halfway between the two models.
        let p = params(1_500.0 * FT, Severity::Moderate, spectrum);
        let low = 0.1 * Severity::Moderate.wind_20ft_mps();
        let high = exceedance_sigma_mps(2_000.0 * FT, Exceedance::OneIn1000);
        assert!((p.sigma_w_mps - f64::midpoint(low, high)).abs() < 1e-12);
        let l_high = match spectrum {
            Spectrum::Dryden => 1_750.0,
            Spectrum::VonKarman => 2_500.0,
        };
        assert!((p.l_w_m - f64::midpoint(1_000.0, l_high) * FT).abs() < 1e-9);
    }
}

#[test]
fn the_discrete_gust_rises_as_one_minus_cosine() {
    let (vm, dm) = (5.0, 120.0);
    assert!(discrete_gust_mps(-1.0, vm, dm).abs() < 1e-300);
    assert!(discrete_gust_mps(0.0, vm, dm).abs() < 1e-15);
    assert!((discrete_gust_mps(60.0, vm, dm) - 2.5).abs() < 1e-14);
    assert!((discrete_gust_mps(120.0, vm, dm) - 5.0).abs() < 1e-14);
    assert!((discrete_gust_mps(500.0, vm, dm) - 5.0).abs() < 1e-300);
    // A zero length is a sharp edge: nothing at the edge, all of it past.
    assert!(discrete_gust_mps(0.0, vm, 0.0).abs() < 1e-300);
    assert!((discrete_gust_mps(1e-9, vm, 0.0) - 5.0).abs() < 1e-300);
}

/// One-sided spatial spectrum of the roll gust, MIL-F-8785C:
/// `(σ_w² / L_w) · 0.8 (π L_w / 4b)^(1/3) / (1 + (4bΩ/π)²)`.
fn roll_psd(omega: f64, sigma_w: f64, l_w: f64, b: f64) -> f64 {
    let pi = core::f64::consts::PI;
    sigma_w * sigma_w / l_w * 0.8 * (pi * l_w / (4.0 * b)).cbrt()
        / (1.0 + (4.0 * b * omega / pi).powi(2))
}

#[test]
fn roll_gust_has_the_handbook_spectrum() {
    let p = params(5_000.0 * FT, Severity::Severe, Spectrum::Dryden);
    let (b, v, dt) = (12.0, 80.0, 0.01);
    let tau = 4.0 * b / (core::f64::consts::PI * v);
    let key = Key::from_ids(&[11, Key::id("roll gust")]);
    // The variance is the spectrum's integral, in closed form, and within
    // 10 % of Yeager's σ_p ≈ 1.9 σ_w / √(L_w b) (Yeager, 1998).
    let variance = integrate_half_line(|omega| roll_psd(omega, p.sigma_w_mps, p.l_w_m, b));
    let pi = core::f64::consts::PI;
    let closed = p.sigma_w_mps.powi(2) * 0.1 * pi * pi * (pi / (4.0 * b)).cbrt()
        / (b * p.l_w_m.cbrt().powi(2));
    assert!((variance / closed - 1.0).abs() < 1e-6);
    let yeager = 1.9 * p.sigma_w_mps / (p.l_w_m * b).sqrt();
    assert!((variance.sqrt() / yeager - 1.0).abs() < 0.1);
    // A stationary start, then a long run: variance and lag correlation.
    let mut state = GustRateState {
        p_radps: variance.sqrt() * normal(&key, u64::MAX),
        ..GustRateState::default()
    };
    let p_series: Vec<f64> = (0..200_000)
        .map(|k| {
            let (next, rates) =
                gust_rates_step(&state, &p, b, v, dt, &Vector3::zeros(), normal(&key, k));
            state = next;
            rates.x
        })
        .collect();
    let sample = autocovariance(&p_series, 0);
    assert!(
        (sample / variance - 1.0).abs() < 0.03,
        "{sample} vs {variance}"
    );
    let lag = 20;
    let rho = autocovariance(&p_series, lag) / sample;
    let expected = (-(20.0 * dt) / tau).exp();
    assert!((rho - expected).abs() < 0.03, "{rho} vs {expected}");
}

#[test]
fn pitch_and_yaw_gusts_are_the_lagged_gust_gradients() {
    // A vertical gust rising at 1 m/s per second, seen at 50 m/s: the
    // spatial gradient is 0.02 /s, and (s/V)/(1 + τs) settles to it.
    let p = params(500.0, Severity::Light, Spectrum::Dryden);
    let (b, v, dt) = (10.0, 50.0, 0.001);
    let mut state = GustRateState::default();
    let mut rates = Vector3::zeros();
    for k in 1..=5_000 {
        let t = f64::from(k) * dt;
        let gust = Vector3::new(0.0, -2.0 * t, t);
        (state, rates) = gust_rates_step(&state, &p, b, v, dt, &gust, 0.0);
    }
    // Holding the gust over each step lags it by about Δt/τ: 0.4 % here.
    assert!((rates.y / 0.02 - 1.0).abs() < 0.005, "{}", rates.y);
    // A lateral gust falling at 2 m/s per second gives r = +0.04 /s.
    assert!((rates.z / 0.04 - 1.0).abs() < 0.006, "{}", rates.z);
    // With no draw and no start, no roll.
    assert!(rates.x.abs() < 1e-300);
}

#[test]
fn gust_rates_hold_at_zero_airspeed() {
    // Standing still the time constants are infinite: the state holds and
    // the rates are the held gust gradients, all finite.
    let p = params(500.0, Severity::Moderate, Spectrum::Dryden);
    let state = GustRateState {
        p_radps: 0.01,
        w_lag_mps: 0.5,
        v_lag_mps: -0.2,
    };
    let gust = Vector3::new(0.0, 0.3, 1.5);
    for v in [0.0, -1.0] {
        let (next, rates) = gust_rates_step(&state, &p, 10.0, v, 0.01, &gust, 1.0);
        assert!(next == state, "{next:?}");
        let b = 10.0;
        let pi = core::f64::consts::PI;
        assert!((rates.x - 0.01).abs() < 1e-18);
        assert!((rates.y - (1.5 - 0.5) * pi / (4.0 * b)).abs() < 1e-15);
        assert!((rates.z + (0.3 + 0.2) * pi / (3.0 * b)).abs() < 1e-15);
    }
}

#[test]
fn traces_with_derivatives() {
    let m = model!(|x| {
        let p = mil_spec_params(x[0], x[1], Exceedance::OneIn1000, Spectrum::Dryden);
        let state = GustRateState {
            p_radps: x[2],
            w_lag_mps: x[3],
            v_lag_mps: x[2],
        };
        let gust = Vector3::new(x[3], x[2], x[3]);
        let (next, rates) = gust_rates_step(&state, &p, x[4], x[5], x[6], &gust, x[7]);
        vec![
            p.sigma_u_mps,
            p.sigma_w_mps,
            p.l_u_m / 100.0,
            p.l_w_m / 100.0,
            exceedance_sigma_mps(x[0] * 10.0, Exceedance::OneIn100k),
            next.p_radps,
            next.w_lag_mps,
            rates.y,
            rates.z,
            discrete_gust_mps(x[3] * 20.0, x[1], x[4] * 10.0),
        ]
    });
    // Low, medium and high altitude, inside each regime.
    let points: [&[f64]; 3] = [
        &[100.0, 7.7, 0.01, 1.2, 10.0, 60.0, 0.01, 0.4],
        &[450.0, 15.4, -0.02, 3.0, 30.0, 120.0, 0.02, -1.0],
        &[3_000.0, 23.2, 0.005, -2.0, 20.0, 200.0, 0.005, 1.3],
    ];
    assert_differentiable(&m, &points, &Options::default());
}

#[test]
fn degenerate_wingspan_gives_no_rates() {
    // A wingspan or L_w of zero or less defines no gust gradient: the rates
    // are zero and the state holds.
    let p = params(500.0, Severity::Moderate, Spectrum::Dryden);
    let state = GustRateState {
        p_radps: 0.01,
        w_lag_mps: 0.5,
        v_lag_mps: -0.2,
    };
    let gust = Vector3::new(0.0, 0.3, 1.5);
    let no_l_w = TurbulenceParams { l_w_m: 0.0, ..p };
    for (params, b) in [(p, 0.0), (p, -3.0), (no_l_w, 10.0)] {
        let (next, rates) = gust_rates_step(&state, &params, b, 50.0, 0.01, &gust, 1.0);
        assert!(next == state, "{next:?}");
        assert!(rates == Vector3::zeros(), "{rates:?}");
    }
}
