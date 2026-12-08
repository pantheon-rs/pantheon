use atlas::random::{Key, normal};
use mercury::model;
use mercury::testing::{Options, assert_differentiable};
use vulcan::noise::{
    GAUSS_MARKOV_ALLAN_PEAK, GaussMarkov, RandomWalk, gauss_markov_allan_variance,
    gauss_markov_autocorrelation, gauss_markov_driving_psd, gauss_markov_psd, psd_from_variance,
    random_walk_allan_deviation, random_walk_variance, variance_from_psd, white_allan_deviation,
    white_sigma,
};

use crate::allan::overlapping_adev;

fn simulate(n: usize, key: &Key, mut step: impl FnMut(f64) -> f64) -> Vec<f64> {
    (0..n as u64).map(|k| step(normal(key, k))).collect()
}

#[test]
fn ports_the_cpp_vulcan_white_noise_cases() {
    assert!((variance_from_psd(1e-4, 0.01) - 0.01).abs() < 1e-17);
    assert!((psd_from_variance(0.01, 0.01) - 1e-4).abs() < 1e-19);
    let psd = 3.7e-6;
    assert!((psd_from_variance(variance_from_psd(psd, 0.004), 0.004) - psd).abs() < 1e-20);
    // ARW 8.7e-5 rad/√s at 100 Hz.
    assert!((white_sigma(8.7e-5, 0.01) - 8.7e-4).abs() < 1e-15);
    // Ten times the rate, √10 times the sample sigma.
    let ratio = white_sigma(8.7e-5, 0.001) / white_sigma(8.7e-5, 0.01);
    assert!((ratio - 10f64.sqrt()).abs() < 1e-12);
}

#[test]
fn white_noise_has_its_density_as_the_allan_deviation_at_one_second() {
    let (density, dt) = (2.5e-3, 0.01);
    let sigma = white_sigma(density, dt);
    let key = Key::from_ids(&[1, Key::id("white")]);
    let rate = simulate(200_000, &key, |w| sigma * w);
    // Out to τ = 1 s, 2,000 clusters: a few percent of sampling scatter.
    for m in [1, 10, 100] {
        let tau = f64::from(m) * dt;
        let adev = overlapping_adev(&rate, dt, m);
        let expected = white_allan_deviation(density, tau);
        assert!(
            (adev / expected - 1.0).abs() < 0.05,
            "τ = {tau}: {adev} vs {expected}"
        );
    }
}

#[test]
fn random_walk_variance_grows_as_k_squared_t() {
    let (k, dt) = (0.3, 0.05);
    let walk = RandomWalk::new(k, dt);
    // n steps of variance gain² each.
    let n = 400.0;
    assert!((n * walk.gain * walk.gain - random_walk_variance(k, n * dt)).abs() < 1e-15);
}

#[test]
fn random_walk_has_the_allan_deviation_k_root_tau_over_three() {
    let (k, dt) = (1e-3, 0.1);
    let walk = RandomWalk::new(k, dt);
    let key = Key::from_ids(&[2, Key::id("random walk")]);
    let mut x = 0.0;
    let rate = simulate(200_000, &key, |w| {
        x = walk.step(x, w);
        x
    });
    for m in [10, 100, 300] {
        let tau = f64::from(m) * dt;
        let adev = overlapping_adev(&rate, dt, m);
        let expected = random_walk_allan_deviation(k, tau);
        assert!(
            (adev / expected - 1.0).abs() < 0.15,
            "τ = {tau}: {adev} vs {expected}"
        );
    }
}

#[test]
fn gauss_markov_discretization_is_exact_and_stays_stationary() {
    let (sigma, tau, dt) = (0.02, 30.0, 0.5);
    let process = GaussMarkov::new(sigma, tau, dt);
    assert!((process.phi - (-dt / tau).exp()).abs() < 1e-16);
    // Var[φx + g w] = φ²σ² + g² = σ² for a stationary x.
    let variance = process.phi * process.phi * sigma * sigma + process.gain * process.gain;
    assert!((variance - sigma * sigma).abs() < 1e-18);
    // The one-step correlation is R(Δt) / σ² = φ.
    let r = gauss_markov_autocorrelation(sigma, tau, -dt) / (sigma * sigma);
    assert!((r - process.phi).abs() < 1e-15);
    // The driving density, integrated over one step through the
    // continuous dynamics, gives the discrete gain: q τ/2 (1 - φ²) = g².
    let q = gauss_markov_driving_psd(sigma, tau);
    let g2 = q * tau / 2.0 * (1.0 - process.phi * process.phi);
    assert!((g2 - process.gain * process.gain).abs() < 1e-18);
}

#[test]
fn gauss_markov_gain_keeps_its_digits_for_tiny_steps() {
    // 1 - φ² = 2Δt/τ to first order; formed directly it would keep only
    // about four digits at Δt/τ = 1e-12.
    let process = GaussMarkov::new(1.0, 1.0, 1e-12);
    let exact = (2e-12_f64 - 2e-24).sqrt();
    assert!((process.gain / exact - 1.0).abs() < 1e-14);
}

#[test]
fn gauss_markov_psd_integrates_to_its_variance() {
    // ∫ S(f) df over all f = 2σ²τ · π / (2πτ) = σ², and S(0) = 2σ²τ.
    let (sigma, tau) = (1.5, 2.0);
    assert!((gauss_markov_psd(sigma, tau, 0.0) - 2.0 * sigma * sigma * tau).abs() < 1e-12);
    // The half-power point is f = 1 / (2πτ).
    let corner = 1.0 / (core::f64::consts::TAU * tau);
    assert!((gauss_markov_psd(sigma, tau, corner) - sigma * sigma * tau).abs() < 1e-12);
    // Trapezoid on f = tan(θ) / (2πτ) over θ ∈ (-π/2, π/2), where the
    // integrand is constant: σ² exactly.
    let n: i32 = 1_000;
    let h = core::f64::consts::PI / f64::from(n);
    let total: f64 = (1..n)
        .map(|i| {
            let theta = -core::f64::consts::FRAC_PI_2 + f64::from(i) * h;
            let f = theta.tan() / (core::f64::consts::TAU * tau);
            let df = 1.0 / (theta.cos().powi(2) * core::f64::consts::TAU * tau);
            gauss_markov_psd(sigma, tau, f) * df * h
        })
        .sum();
    assert!((total - sigma * sigma).abs() < 1e-3 * sigma * sigma);
}

#[test]
fn gauss_markov_allan_peak_is_the_maximum() {
    let adev = |a: f64| gauss_markov_allan_variance(1.0, 1.0, a).sqrt();
    let peak = adev(1.892_617_8);
    assert!((peak - GAUSS_MARKOV_ALLAN_PEAK).abs() < 1e-15);
    for i in 1..2_000 {
        let a = f64::from(i) * 0.005;
        assert!(adev(a) <= GAUSS_MARKOV_ALLAN_PEAK, "a = {a}");
    }
}

#[test]
fn gauss_markov_allan_variance_has_its_limits_and_a_smooth_series() {
    let (sigma, tau) = (2.0, 5.0);
    // Short averaging: (2/3) σ² T/τ.
    let t = 1e-6;
    let short = gauss_markov_allan_variance(sigma, tau, t);
    assert!((short / (2.0 / 3.0 * sigma * sigma * t / tau) - 1.0).abs() < 1e-6);
    assert!(gauss_markov_allan_variance(sigma, tau, 0.0).abs() < 1e-300);
    // Long averaging: 2σ²τ/T.
    let t = 1e6;
    let long = gauss_markov_allan_variance(sigma, tau, t);
    assert!((long / (2.0 * sigma * sigma * tau / t) - 1.0).abs() < 1e-5);
    // The series below a = 0.1 meets the closed form above it.
    let below = gauss_markov_allan_variance(1.0, 1.0, 0.1 - 1e-12);
    let above = gauss_markov_allan_variance(1.0, 1.0, 0.1);
    assert!((below / above - 1.0).abs() < 1e-11);
    // A reference value, from the closed form in 50-digit arithmetic.
    let a = 0.05;
    let reference = 0.032_111_986_758_585_28;
    assert!((gauss_markov_allan_variance(1.0, 1.0, a) / reference - 1.0).abs() < 1e-14);
}

#[test]
fn simulated_gauss_markov_matches_its_allan_variance() {
    let (sigma, tau, dt) = (1.0, 1.0, 0.01);
    let process = GaussMarkov::new(sigma, tau, dt);
    let key = Key::from_ids(&[3, Key::id("gauss-markov")]);
    // A stationary start.
    let mut x = sigma * normal(&key, u64::MAX);
    let rate = simulate(400_000, &key, |w| {
        x = process.step(x, w);
        x
    });
    for m in [10, 100, 189, 1_000] {
        let t = f64::from(m) * dt;
        let adev = overlapping_adev(&rate, dt, m);
        // The discrete samples, held for dt, against the continuous
        // process: equal once T spans a few samples.
        let expected = gauss_markov_allan_variance(sigma, tau, t).sqrt();
        assert!(
            (adev / expected - 1.0).abs() < 0.06,
            "T = {t}: {adev} vs {expected}"
        );
    }
}

#[test]
fn traces_with_derivatives() {
    let m = model!(|x| {
        let (sigma, tau, dt, value, w) = (x[0], x[1], x[2], x[3], x[4]);
        let gm = GaussMarkov::new(sigma, tau, dt);
        let walk = RandomWalk::new(sigma, dt);
        vec![
            white_sigma(sigma, dt),
            variance_from_psd(sigma, dt),
            psd_from_variance(sigma, dt),
            random_walk_variance(sigma, tau),
            walk.step(value, w),
            gm.step(value, w),
            gauss_markov_driving_psd(sigma, tau),
            gauss_markov_autocorrelation(sigma, tau, value),
            gauss_markov_psd(sigma, tau, value),
            // T = value · dt straddles the series switch at the points
            // below: a = 0.02, 0.5 and 4.
            gauss_markov_allan_variance(sigma, tau, value * dt),
            white_allan_deviation(sigma, tau),
            random_walk_allan_deviation(sigma, tau),
        ]
    });
    let points: [&[f64]; 3] = [
        &[0.5, 10.0, 0.1, 2.0, 0.3],
        &[1.5, 2.0, 0.25, 4.0, -1.2],
        &[0.01, 0.5, 1.0, 2.0, 2.0],
    ];
    assert_differentiable(&m, &points, &Options::default());
}
