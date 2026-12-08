//! The overlapping Allan deviation of IEEE Std 952-1997, C.1, as a test
//! oracle for simulated noise.

/// The overlapping Allan deviation of rate samples `rate` taken every
/// `dt_s`, at averaging time `m · dt_s`: with `θ` the running integral,
/// `σ²(τ) = Σₖ (θₖ₊₂ₘ - 2θₖ₊ₘ + θₖ)² / (2τ² (M - 2m))`.
pub fn overlapping_adev(rate: &[f64], dt_s: f64, m: u32) -> f64 {
    let mut theta = Vec::with_capacity(rate.len() + 1);
    theta.push(0.0);
    for y in rate {
        theta.push(theta[theta.len() - 1] + y * dt_s);
    }
    let tau = f64::from(m) * dt_s;
    let m = m as usize;
    let (sum, count) = (0..theta.len() - 2 * m).fold((0.0, 0.0), |(sum, count), k| {
        let d = theta[k + 2 * m] - 2.0 * theta[k + m] + theta[k];
        (sum + d * d, count + 1.0)
    });
    (sum / (2.0 * tau * tau * count)).sqrt()
}

#[test]
fn reads_the_allan_deviation_of_a_known_sequence() {
    // Alternating ±1 at unit step: every cluster of one averages ±1 and
    // the next differs by 2, so σ²(1) = 2² / 2 = 2.
    let rate: Vec<f64> = (0..1_000)
        .map(|k| if k % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    assert!((overlapping_adev(&rate, 1.0, 1) - 2f64.sqrt()).abs() < 1e-12);
    // Clusters of two average to zero.
    assert!(overlapping_adev(&rate, 1.0, 2).abs() < 1e-12);
}
