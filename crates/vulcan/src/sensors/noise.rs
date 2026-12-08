//! Sensor error processes: white noise, random walk and first-order
//! Gauss-Markov, discretized exactly for a fixed step.
//!
//! Each process is a small `Copy` struct of coefficients, built once for a
//! step `dt_s`, and a pure `step` from the current value and one unit
//! normal draw `w ~ N(0, 1)` to the next value. The caller draws `w`, for
//! example with [`atlas::random::normal`], so a run is a function of its
//! seed alone.
//!
//! Densities follow IEEE Std 952-1997, Annex C: a white noise of density
//! `N` (units/√Hz) has the two-sided power spectral density `N²`, a sample
//! variance `N² / Δt` at step `Δt`, and the Allan deviation `N / √τ`.
//!
//! ```
//! use atlas::random::{Key, normal};
//! use vulcan::noise::GaussMarkov;
//!
//! // A bias wandering with 1σ = 0.01 and a 100 s correlation time, at 10 Hz.
//! let process = GaussMarkov::new(0.01, 100.0, 0.1);
//! let key = Key::from_ids(&[7, Key::id("gyro_x_bias")]);
//! let mut bias = 0.0;
//! for k in 0..1_000 {
//!     bias = process.step(bias, normal(&key, k));
//! }
//! assert!(bias.abs() < 0.05);
//! ```

use atlas::{Float, if_else, lt};

/// Standard deviation of one sample of white noise of density `N`
/// (units/√Hz) at step `dt_s > 0`: `σ = N / √Δt`.
///
/// For a rate gyro, `N` is the angle random walk in rad/√s; for an
/// accelerometer, the velocity random walk in m/s/√s (IEEE Std 952-1997,
/// C.1).
pub fn white_sigma<T: Float>(density: T, dt_s: T) -> T {
    density / dt_s.sqrt()
}

/// Variance of one sample of white noise of two-sided power spectral
/// density `psd` (units²/Hz) at step `dt_s`: `σ² = PSD / Δt`.
pub fn variance_from_psd<T: Float>(psd: T, dt_s: T) -> T {
    psd / dt_s
}

/// Two-sided power spectral density, in units²/Hz, of white noise whose
/// samples at step `dt_s` have variance `variance`: `PSD = σ² Δt`, the
/// inverse of [`variance_from_psd`].
pub fn psd_from_variance<T: Float>(variance: T, dt_s: T) -> T {
    variance * dt_s
}

/// A random walk: white noise of density `K` integrated over time.
///
/// `x[k+1] = x[k] + K √Δt · w[k]`, exact for a continuous random walk
/// `ẋ = K·w(t)`, whose variance from a known start grows as `K² t`. As a
/// rate error, `K` is the rate random walk of IEEE Std 952-1997, C.3,
/// with Allan deviation `K √(τ/3)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RandomWalk<T> {
    /// The gain on each unit draw, `K √Δt`.
    pub gain: T,
}

impl<T: Float> RandomWalk<T> {
    /// The random walk of density `density` (units/s/√Hz, `K`) at step
    /// `dt_s > 0`.
    pub fn new(density: T, dt_s: T) -> Self {
        Self {
            gain: density * dt_s.sqrt(),
        }
    }

    /// The value after one step from `x`, with the unit normal draw `w`.
    pub fn step(&self, x: T, w: T) -> T {
        x + self.gain * w
    }
}

/// Variance of a random walk of density `density` a time `t_s` after a
/// known start: `K² t`.
pub fn random_walk_variance<T: Float>(density: T, t_s: T) -> T {
    density * density * t_s
}

/// A first-order Gauss-Markov process: exponentially correlated noise of
/// steady-state standard deviation `σ` and correlation time `τ`.
///
/// The continuous process `ẋ = -x/τ + w(t)`, driven by white noise of
/// two-sided density `2σ²/τ`, discretizes exactly to
/// `x[k+1] = φ x[k] + σ √(1 - φ²) · w[k]` with `φ = e^(-Δt/τ)` (Brown and
/// Hwang, *Introduction to Random Signals and Applied Kalman Filtering*,
/// 4th ed., 2012, §3.9 and §3.10), so a stationary start stays stationary
/// for any step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GaussMarkov<T> {
    /// The transition over one step, `φ = e^(-Δt/τ)`.
    pub phi: T,
    /// The gain on each unit draw, `σ √(1 - φ²)`.
    pub gain: T,
}

impl<T: Float> GaussMarkov<T> {
    /// The process of steady-state standard deviation `sigma` and
    /// correlation time `tau_s > 0`, at step `dt_s > 0`.
    ///
    /// `1 - φ²` is formed as `-expm1(-2Δt/τ)`, which keeps full relative
    /// accuracy for steps far shorter than `τ`.
    pub fn new(sigma: T, tau_s: T, dt_s: T) -> Self {
        let ratio = dt_s / tau_s;
        Self {
            phi: (-ratio).exp(),
            gain: sigma * (-(-(ratio + ratio)).exp_m1()).sqrt(),
        }
    }

    /// The value after one step from `x`, with the unit normal draw `w`.
    pub fn step(&self, x: T, w: T) -> T {
        self.phi * x + self.gain * w
    }
}

/// Two-sided power spectral density, in units²/Hz, of the white noise
/// driving a Gauss-Markov process of standard deviation `sigma` and
/// correlation time `tau_s`: `2σ²/τ`.
pub fn gauss_markov_driving_psd<T: Float>(sigma: T, tau_s: T) -> T {
    sigma * sigma * 2.0 / tau_s
}

/// Autocorrelation of a Gauss-Markov process at lag `lag_s`:
/// `R(Δ) = σ² e^(-|Δ|/τ)`.
pub fn gauss_markov_autocorrelation<T: Float>(sigma: T, tau_s: T, lag_s: T) -> T {
    sigma * sigma * (-lag_s.abs() / tau_s).exp()
}

/// Two-sided power spectral density of a Gauss-Markov process at `f_hz`.
///
/// In units²/Hz, the Lorentzian `S(f) = 2σ²τ / (1 + (2π f τ)²)`, the
/// Fourier transform of [`gauss_markov_autocorrelation`].
pub fn gauss_markov_psd<T: Float>(sigma: T, tau_s: T, f_hz: T) -> T {
    let omega_tau = tau_s * f_hz * core::f64::consts::TAU;
    sigma * sigma * tau_s * 2.0 / (omega_tau * omega_tau + 1.0)
}

/// Allan variance of a Gauss-Markov process at averaging time `t_s`:
/// `σ_A²(T) = σ² (2a - 3 + 4e^(-a) - e^(-2a)) / a²` with `a = T/τ`
/// (IEEE Std 952-1997, C.5, with driving density `2σ²/τ`).
///
/// It rises as `(2/3) σ² T/τ` for short `T`, falls as `2σ²τ/T` for long
/// `T`, and peaks at [`GAUSS_MARKOV_ALLAN_PEAK`] times `σ` at
/// `T ≈ 1.89 τ`. The numerator cancels to `(2/3) a³` for small `a`, so
/// below `a = 0.1` the value comes from its Taylor series instead, which
/// keeps the relative error under `1e-13` down to `T = 0`.
pub fn gauss_markov_allan_variance<T: Float>(sigma: T, tau_s: T, t_s: T) -> T {
    let a = t_s / tau_s;
    let small = lt(a, T::from(ALLAN_SERIES_BELOW));
    // (2a - 3 + 4e^(-a) - e^(-2a)) / a² = Σₙ cₙ aⁿ⁻² for n ≥ 3, with
    // cₙ = (4(-1)ⁿ - (-2)ⁿ) / n!, in Horner form from the highest term.
    let series = ALLAN_SERIES
        .iter()
        .rev()
        .fold(T::zero(), |acc, &c| acc * a + c)
        * a;
    // A stand-in keeps the closed form finite, value and derivative, where
    // the series is used.
    let a = if_else(small, T::one(), a);
    let e = (-a).exp();
    let closed = (a * 2.0 - 3.0 + e * 4.0 - e * e) / (a * a);
    sigma * sigma * if_else(small, series, closed)
}

/// Where [`gauss_markov_allan_variance`] switches to its series. The
/// closed form's relative error from cancellation grows as about
/// `1e-16 / a³` (`4e-10` at `a = 0.01`); the series, truncated after
/// `a⁹`, errs by `a¹⁰ / 10⁵`. At `a = 0.1` both are near `1e-14`.
const ALLAN_SERIES_BELOW: f64 = 0.1;

/// `cₙ = (4(-1)ⁿ - (-2)ⁿ) / n!` for `n = 3..=11`, the series of
/// [`gauss_markov_allan_variance`] divided by `a`.
const ALLAN_SERIES: [f64; 9] = [
    2.0 / 3.0,
    -12.0 / 24.0,
    28.0 / 120.0,
    -60.0 / 720.0,
    124.0 / 5_040.0,
    -252.0 / 40_320.0,
    508.0 / 362_880.0,
    -1_020.0 / 3_628_800.0,
    2_044.0 / 39_916_800.0,
];

/// Allan deviation of white noise of density `N`: `N / √τ`.
///
/// `density` is in units/√Hz and `tau_s` the averaging time (IEEE Std
/// 952-1997, C.1). On a log-log Allan plot it is the slope -1/2 line
/// through `N` at `τ = 1 s`.
pub fn white_allan_deviation<T: Float>(density: T, tau_s: T) -> T {
    density / tau_s.sqrt()
}

/// Allan deviation at averaging time `tau_s` of a random walk of density
/// `density` (`K`): `K √(τ/3)` (IEEE Std 952-1997, C.3). On a log-log
/// Allan plot it is the slope +1/2 line through `K` at `τ = 3 s`.
pub fn random_walk_allan_deviation<T: Float>(density: T, tau_s: T) -> T {
    density * (tau_s / 3.0).sqrt()
}

/// The peak of a Gauss-Markov process's Allan deviation, as a fraction of
/// its standard deviation: the maximum over `a` of
/// `√((2a - 3 + 4e^(-a) - e^(-2a)) / a²)`, reached at `a = 1.892 617 8`.
pub const GAUSS_MARKOV_ALLAN_PEAK: f64 = 0.617_364_283_144_441_4;
