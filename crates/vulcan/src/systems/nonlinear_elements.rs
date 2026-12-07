//! Nonlinear elements of actuators and signal paths: saturation, rate
//! limit, deadband and hysteresis (backlash), each exact and branch-free,
//! with smooth versions for optimizers.
//!
//! The exact elements are built from [`clamp`]: a deadband is the input
//! less its clamp, and hysteresis is the last output plus the deadband of
//! the change. The smooth versions replace the clamp's corners with
//! softplus curves of width `1 / sharpness`, so their derivatives are
//! continuous; they approach the exact ones as `sharpness` grows.
//!
//! ```
//! use vulcan::nonlinear_elements::{deadband, hysteresis, rate_limit};
//!
//! assert_eq!(deadband(0.3, 0.5), 0.0);
//! assert_eq!(deadband(1.5, 0.5), 1.0);
//! // A fin commanded 10° from rest moves at most 60°/s × 10 ms.
//! assert!((rate_limit(0.0, 10.0, 60.0, 0.01) - 0.6).abs() < 1e-15);
//! // Backlash: the output stays put until the input takes up the play.
//! assert_eq!(hysteresis(0.1, 0.0, 0.25), 0.0);
//! assert_eq!(hysteresis(0.5, 0.0, 0.25), 0.25);
//! ```

use atlas::{Float, clamp};

/// `x` limited to `[lower, upper]`.
pub fn saturate<T: Float>(x: T, lower: T, upper: T) -> T {
    clamp(x, lower, upper)
}

/// One step of a rate limit: `current` moved toward `commanded` by at
/// most `max_rate dt`, `current + clamp(commanded - current, ±max_rate dt)`.
pub fn rate_limit<T: Float>(current: T, commanded: T, max_rate: T, dt_s: T) -> T {
    let step = max_rate * dt_s;
    current + clamp(commanded - current, -step, step)
}

/// A deadband of half-width `half_width` about zero: zero inside, and the
/// input less the half-width outside, `x - clamp(x, ±w)`.
pub fn deadband<T: Float>(x: T, half_width: T) -> T {
    x - clamp(x, -half_width, half_width)
}

/// Hysteresis (backlash, play) of half-width `half_width`,
/// `last + deadband(input - last, w)`.
///
/// The output holds `last_output` until the input moves more than the
/// half-width away, then follows it at that distance.
pub fn hysteresis<T: Float>(input: T, last_output: T, half_width: T) -> T {
    last_output + deadband(input - last_output, half_width)
}

/// `softplus(y) = ln(1 + e^(k y)) / k`, written to neither overflow nor
/// lose `y` for large `|k y|`: `max(y, 0) + ln_1p(e^(-k |y|)) / k`.
fn softplus<T: Float>(y: T, sharpness: T) -> T {
    y.max(T::zero()) + (-(sharpness * y.abs())).exp().ln_1p() / sharpness
}

/// A smooth saturation: `lower + softplus(x - lower) - softplus(x - upper)`,
/// within `ln 2 / sharpness` of [`saturate`] and exact far from the
/// limits, with continuous derivatives.
pub fn smooth_saturate<T: Float>(x: T, lower: T, upper: T, sharpness: T) -> T {
    lower + softplus(x - lower, sharpness) - softplus(x - upper, sharpness)
}

/// A smooth deadband, `x` less its [`smooth_saturate`] to `±half_width`.
pub fn smooth_deadband<T: Float>(x: T, half_width: T, sharpness: T) -> T {
    x - smooth_saturate(x, -half_width, half_width, sharpness)
}
