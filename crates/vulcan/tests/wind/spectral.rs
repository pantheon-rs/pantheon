//! Sample statistics of simulated turbulence, as test oracles.

/// `∫₀^∞ f(x) dx` by the midpoint rule on `x = tan θ`, which maps the
/// half-line onto `[0, π/2)` and is accurate for integrands that decay
/// like a power.
pub fn integrate_half_line(f: impl Fn(f64) -> f64) -> f64 {
    let n = 20_000_u32;
    let h = core::f64::consts::FRAC_PI_2 / f64::from(n);
    (0..n)
        .map(|i| {
            let theta = (f64::from(i) + 0.5) * h;
            f(theta.tan()) / theta.cos().powi(2) * h
        })
        .sum()
}

/// The sample autocovariance of `x` at lag `lag`, about zero.
pub fn autocovariance(x: &[f64], lag: usize) -> f64 {
    let n = x.len() - lag;
    let (sum, count) = (0..n).fold((0.0, 0.0), |(s, c), k| (s + x[k] * x[k + lag], c + 1.0));
    sum / count
}

/// The one-sided power spectral density of `x`, sampled every `dt_s`, at
/// angular frequency `omega_radps`, per rad/s: Welch's estimate over
/// Hann-windowed, half-overlapping segments of `segment` samples, each
/// transformed at the one frequency.
pub fn psd_per_radps(x: &[f64], dt_s: f64, segment: u32, omega_radps: f64) -> f64 {
    let window: Vec<f64> = (0..segment)
        .map(|k| {
            let phase = core::f64::consts::TAU * f64::from(k) / f64::from(segment);
            0.5 * (1.0 - phase.cos())
        })
        .collect();
    let segment = window.len();
    let power: f64 = window.iter().map(|w| w * w).sum();
    let mut total = 0.0;
    let mut count = 0.0;
    let mut start = 0;
    while start + segment <= x.len() {
        let (mut re, mut im, mut phase) = (0.0, 0.0, 0.0);
        for (w, y) in window.iter().zip(&x[start..start + segment]) {
            re += w * y * f64::cos(phase);
            im -= w * y * f64::sin(phase);
            phase += omega_radps * dt_s;
        }
        total += re * re + im * im;
        count += 1.0;
        start += segment / 2;
    }
    // One-sided per Hz is 2 Δt |X|² / Σw²; per rad/s divide by 2π.
    2.0 * dt_s * total / (count * power) / core::f64::consts::TAU
}

/// The sample spectrum over the analytic one, averaged over eight
/// frequencies two Welch bins apart from `omega_radpm` up, so that the
/// scatter of each averages down.
pub fn band_ratio(
    series: &[f64],
    dt_s: f64,
    v_mps: f64,
    omega_radpm: f64,
    analytic: impl Fn(f64) -> f64,
) -> f64 {
    let segment = 4_096;
    let bin = core::f64::consts::TAU / (f64::from(segment) * dt_s * v_mps);
    (0..8)
        .map(|j| {
            let omega = omega_radpm + f64::from(2 * j) * bin;
            psd_per_radps(series, dt_s, segment, omega * v_mps) * v_mps / analytic(omega)
        })
        .sum::<f64>()
        / 8.0
}
