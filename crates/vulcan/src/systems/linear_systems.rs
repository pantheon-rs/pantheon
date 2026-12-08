//! First- and second-order systems in exact discrete form, their step
//! responses, and discretization of state-space models.
//!
//! A first-order lag `K / (τ s + 1)` and a second-order system
//! `K ωₙ² / (s² + 2 ζ ωₙ s + ωₙ²)` are sampled exactly under a
//! zero-order hold: stepping the discrete system lands on the continuous
//! response at every sample. The second-order coefficients cover under-,
//! critically and overdamped systems with one branch-free formula, so a
//! traced `ζ` crosses 1 smoothly.
//!
//! General `ẋ = A x + B u` models discretize by zero-order hold, Tustin,
//! and forward and backward Euler, at any fixed size.
//!
//! ```
//! use atlas::linalg::Vector2;
//! use vulcan::linear_systems::{SecondOrder, second_order_step_response};
//!
//! // A 2 Hz, ζ = 0.7 actuator sampled at 100 Hz follows its continuous
//! // step response sample for sample.
//! let (wn, zeta, dt) = (4.0 * core::f64::consts::PI, 0.7, 0.01);
//! let actuator = SecondOrder::new(wn, zeta, 1.0, dt);
//! let mut x = Vector2::zeros();
//! for k in 1..=50 {
//!     x = actuator.step(&x, 1.0);
//!     let t = f64::from(k) * dt;
//!     assert!((x[0] - second_order_step_response(wn, zeta, 1.0, t)).abs() < 1e-14);
//! }
//! ```

use atlas::linalg::{LinalgError, Matrix2, SMatrix, Vector2, solve};
use atlas::{Float, if_else, lt};

/// A first-order lag `K / (τ s + 1)` sampled every `dt` under a
/// zero-order hold: `x[k+1] = a x[k] + b u[k]`, with `a = exp(-dt / τ)`
/// and `b = K (1 - a)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FirstOrder<T> {
    /// `a = exp(-dt / τ)`.
    pub a: T,
    /// `b = K (1 - a)`.
    pub b: T,
}

impl<T: Float> FirstOrder<T> {
    /// The exact discrete lag of time constant `tau_s`, gain `gain` and
    /// sample time `dt_s`. `b` is `-K expm1(-dt / τ)`, accurate when
    /// `dt ≪ τ`. The time constant must be positive.
    pub fn new(tau_s: T, gain: T, dt_s: T) -> Self {
        let x = -dt_s / tau_s;
        Self {
            a: x.exp(),
            b: -(x.exp_m1() * gain),
        }
    }

    /// The next state from state `x` and input `u` held over the step.
    pub fn step(&self, x: T, u: T) -> T {
        self.a * x + self.b * u
    }
}

/// The continuous unit-step response of `K / (τ s + 1)` from rest,
/// `K (1 - exp(-t / τ))`.
pub fn first_order_step_response<T: Float>(tau_s: T, gain: T, t_s: T) -> T {
    -((-t_s / tau_s).exp_m1() * gain)
}

/// Below this `|λ t²|`, the damped-oscillation functions use their
/// series: the closed forms divide by `sqrt(|λ|)`.
const SERIES_BELOW: f64 = 1e-3;

/// `e^(-σt) cos(√λ t)` and `e^(-σt) sin(√λ t) / √λ` for any real `λ`:
/// cosh and sinh for negative `λ`, and the series in `λ t²` near zero,
/// where the forms meet (they are entire functions of `λ`). The decay is
/// folded into cosh and sinh as `e^(-(σ ∓ w)t)`, so a stiff overdamped
/// system, where `cosh(wt)` overflows and `e^(-σt)` underflows, stays
/// finite. Every arm gets an input it is finite at, so derivatives are
/// finite too.
fn damped_oscillation<T: Float>(sigma: T, lambda: T, t: T) -> (T, T) {
    let x = lambda * t * t;
    let tiny = T::from(f64::MIN_POSITIVE);
    let decay = (-(sigma * t)).exp();
    // Under-damped arm.
    let w_under = lambda.max(tiny).sqrt();
    let under = (
        decay * (w_under * t).cos(),
        decay * (w_under * t).sin() / w_under,
    );
    // Over-damped arm: e^(-σt) cosh(wt) = e^(-(σ-w)t) (1 + e^(-2wt)) / 2,
    // and e^(-σt) sinh(wt) = -e^(-(σ-w)t) expm1(-2wt) / 2.
    let w_over = (-lambda).max(tiny).sqrt();
    let slow = (-((sigma - w_over) * t)).exp() * 0.5;
    let fast = (-(w_over * t * 2.0)).exp_m1();
    let over = (slow * (fast + 2.0), -(slow * fast) / w_over);
    // Series: C = Σ (-x)ⁿ / (2n)!, S = t Σ (-x)ⁿ / (2n + 1)!.
    let c_series = T::one()
        + x * (T::from(-0.5)
            + x * (T::from(1.0 / 24.0) + x * (T::from(-1.0 / 720.0) + x * (1.0 / 40_320.0))));
    let s_series = t
        * (T::one()
            + x * (T::from(-1.0 / 6.0)
                + x * (T::from(1.0 / 120.0)
                    + x * (T::from(-1.0 / 5_040.0) + x * (1.0 / 362_880.0)))));
    let near = lt(x.abs(), T::from(SERIES_BELOW));
    let positive = lt(T::zero(), lambda);
    (
        if_else(near, decay * c_series, if_else(positive, under.0, over.0)),
        if_else(near, decay * s_series, if_else(positive, under.1, over.1)),
    )
}

/// The second-order system `K ωₙ² / (s² + 2 ζ ωₙ s + ωₙ²)` sampled
/// every `dt` under a zero-order hold, with state `(y, ẏ)`:
/// `x[k+1] = A x[k] + B u[k]`, output `y = x₀`.
///
/// With `σ = ζ ωₙ`, `λ = ωₙ² (1 - ζ²)`, `C = cos(√λ dt)` and
/// `S = sin(√λ dt) / √λ` (cosh and sinh when `ζ > 1`, `1` and `dt` at
/// `ζ = 1`),
///
/// ```text
/// A = e^(-σ dt) | C + σ S     S      |    B = K | 1 - A₀₀ |
///               | -ωₙ² S      C - σ S |          | -A₁₀    |
/// ```
///
/// (Franklin, Powell & Workman, *Digital Control of Dynamic Systems*,
/// §4.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SecondOrder<T> {
    /// The discrete state matrix.
    pub a: Matrix2<T>,
    /// The discrete input matrix.
    pub b: Vector2<T>,
}

impl<T: Float> SecondOrder<T> {
    /// The exact discrete system of natural frequency
    /// `natural_frequency_radps`, damping ratio `damping_ratio`, gain
    /// `gain` and sample time `dt_s`, for any damping.
    pub fn new(natural_frequency_radps: T, damping_ratio: T, gain: T, dt_s: T) -> Self {
        let wn = natural_frequency_radps;
        let sigma = wn * damping_ratio;
        let lambda = wn * wn * (T::one() - damping_ratio * damping_ratio);
        let (c, s) = damped_oscillation(sigma, lambda, dt_s);
        let a = Matrix2::new(c + sigma * s, s, -(wn * wn * s), c - sigma * s);
        let b = Vector2::new(T::one() - a[(0, 0)], -a[(1, 0)]).map(|e| e * gain);
        Self { a, b }
    }

    /// The next state from state `x = (y, ẏ)` and input `u` held over the
    /// step.
    pub fn step(&self, x: &Vector2<T>, u: T) -> Vector2<T> {
        self.a * x + self.b.map(|e| e * u)
    }
}

/// The continuous unit-step response from rest of
/// `K ωₙ² / (s² + 2 ζ ωₙ s + ωₙ²)`,
/// `K (1 - e^(-σ t) (C + σ S))` with `C` and `S` as in [`SecondOrder`],
/// for any damping.
pub fn second_order_step_response<T: Float>(
    natural_frequency_radps: T,
    damping_ratio: T,
    gain: T,
    t_s: T,
) -> T {
    let wn = natural_frequency_radps;
    let sigma = wn * damping_ratio;
    let lambda = wn * wn * (T::one() - damping_ratio * damping_ratio);
    let (c, s) = damped_oscillation(sigma, lambda, t_s);
    (T::one() - (c + sigma * s)) * gain
}

/// Fractional peak overshoot of an under-damped second-order step,
/// `exp(-π ζ / sqrt(1 - ζ²))`: 0.163 at `ζ = 0.5`; zero for `ζ >= 1`.
///
/// The damping ratio must not be negative.
pub fn peak_overshoot<T: Float>(damping_ratio: T) -> T {
    let under = lt(damping_ratio, T::one());
    // A stand-in keeps the unused arm finite at and above ζ = 1.
    let z = if_else(under, damping_ratio, T::from(0.5));
    let overshoot = (z * -core::f64::consts::PI / (T::one() - z * z).sqrt()).exp();
    if_else(under, overshoot, T::zero())
}

/// The 2 % settling time of an under-damped second-order system,
/// `4 / (ζ ωₙ)` (the envelope `e^(-ζ ωₙ t)` falls below 2 % near
/// `t = 3.9 / (ζ ωₙ)`), in s.
///
/// The natural frequency and damping ratio must be positive.
pub fn settling_time_s<T: Float>(natural_frequency_radps: T, damping_ratio: T) -> T {
    T::from(4.0) / (natural_frequency_radps * damping_ratio)
}

/// The most halvings [`zoh_with_halvings`] takes: enough for
/// `‖A dt‖₁ / 2ˢ <= 1/2` up to `‖A dt‖₁ = 2^60`.
pub const MAX_ZOH_HALVINGS: u32 = 61;

/// Terms of the Taylor series of `exp` and `φ₁` at `‖X‖₁ <= 1/2`: the
/// first omitted term is below `2⁻²¹ / 21! ≈ 1e-26`.
const TAYLOR_TERMS: u32 = 20;

/// Discretizes `ẋ = A x + B u` by zero-order hold over `dt`:
/// `A_d = exp(A dt)`, `B_d = ∫₀^dt exp(A τ) dτ B = φ₁(A dt) dt B`.
///
/// `exp` and `φ₁(X) = Σ Xⁿ / (n + 1)!` come together from their Taylor
/// series at `X / 2ˢ`, `‖X / 2ˢ‖₁ <= 1/2`, then `s` doublings
/// `φ₁(2X) = ½ (I + e^X) φ₁(X)`, `e^(2X) = (e^X)²`; this needs no
/// inverse of `A`, so a singular `A` (an integrator) is fine. The halving
/// count comes from the values; a traced model calls
/// [`zoh_with_halvings`].
///
/// # Errors
/// [`LinalgError::NotFinite`] if an element is not finite;
/// [`LinalgError::UnknownValues`] if `A` or `dt` is not known now (a
/// traced value); [`LinalgError::Overflow`] if `‖A dt‖₁` exceeds `2^60`
/// or the result does not fit in `f64` (an unstable `A` over a long
/// step).
pub fn zoh<T: Float, const N: usize, const M: usize>(
    a: &SMatrix<T, N, N>,
    b: &SMatrix<T, N, M>,
    dt_s: T,
) -> Result<(SMatrix<T, N, N>, SMatrix<T, N, M>), LinalgError> {
    let dt = dt_s.constant().ok_or(LinalgError::UnknownValues)?;
    let finite = |e: &T| e.constant().map(f64::is_finite);
    for e in a.iter().chain(b.iter()) {
        if !finite(e).ok_or(LinalgError::UnknownValues)? {
            return Err(LinalgError::NotFinite);
        }
    }
    if !dt.is_finite() {
        return Err(LinalgError::NotFinite);
    }
    // ‖A dt‖₁, the largest absolute column sum.
    let norm = a
        .column_iter()
        .map(|c| {
            c.iter()
                .filter_map(|e| e.constant())
                .map(|v| (v * dt).abs())
                .sum::<f64>()
        })
        .fold(0.0, f64::max);
    let halvings = (0..=MAX_ZOH_HALVINGS)
        .find(|&s| norm * 0.5_f64.powi(s.cast_signed()) <= 0.5)
        .ok_or(LinalgError::Overflow)?;
    let (a_d, b_d) = zoh_with_halvings(a, b, dt_s, halvings);
    let overflowed = a_d
        .iter()
        .chain(b_d.iter())
        .any(|e| !e.constant().is_some_and(f64::is_finite));
    if overflowed {
        return Err(LinalgError::Overflow);
    }
    Ok((a_d, b_d))
}

/// [`zoh`] with the halving count chosen by the caller, so it traces:
/// pick `s` with `‖A dt‖₁ / 2ˢ <= 1/2` over the inputs the trace will
/// see. Counts above [`MAX_ZOH_HALVINGS`] are taken as that.
pub fn zoh_with_halvings<T: Float, const N: usize, const M: usize>(
    a: &SMatrix<T, N, N>,
    b: &SMatrix<T, N, M>,
    dt_s: T,
    halvings: u32,
) -> (SMatrix<T, N, N>, SMatrix<T, N, M>) {
    let halvings = halvings.min(MAX_ZOH_HALVINGS);
    let scale = dt_s * T::from(0.5_f64.powi(halvings.cast_signed()));
    let x = a.map(|e| e * scale);
    let identity = SMatrix::<T, N, N>::identity();
    // Horner: e^X = I + X (I + X/2 (I + X/3 (...))), and
    // φ₁(X) = I + X/2 (I + X/3 (...)).
    let mut exp = identity;
    let mut phi = identity;
    for k in (1..=TAYLOR_TERMS).rev() {
        let kf = T::from(f64::from(k));
        exp = identity + (x * exp).map(|e| e / kf);
        phi = identity + (x * phi).map(|e| e / (kf + T::one()));
    }
    for _ in 0..halvings {
        phi = ((identity + exp) * phi).map(|e| e * 0.5);
        exp *= exp;
    }
    (exp, phi * b.map(|e| e * dt_s))
}

/// Discretizes `ẋ = A x + B u` by the bilinear (Tustin) transform:
/// `A_d = (I - A dt/2)⁻¹ (I + A dt/2)`, `B_d = (I - A dt/2)⁻¹ B dt`
/// (as `scipy.signal.cont2discrete(method="bilinear")`).
///
/// # Errors
/// As [`solve`](atlas::linalg::solve): `I - A dt/2` singular or not
/// finite.
pub fn tustin<T: Float, const N: usize, const M: usize>(
    a: &SMatrix<T, N, N>,
    b: &SMatrix<T, N, M>,
    dt_s: T,
) -> Result<(SMatrix<T, N, N>, SMatrix<T, N, M>), LinalgError> {
    let half = a.map(|e| e * dt_s * 0.5);
    let identity = SMatrix::<T, N, N>::identity();
    let lhs = identity - half;
    Ok((
        solve(&lhs, &(identity + half))?,
        solve(&lhs, &b.map(|e| e * dt_s))?,
    ))
}

/// Discretizes `ẋ = A x + B u` by forward Euler: `A_d = I + A dt`,
/// `B_d = B dt`.
pub fn forward_euler<T: Float, const N: usize, const M: usize>(
    a: &SMatrix<T, N, N>,
    b: &SMatrix<T, N, M>,
    dt_s: T,
) -> (SMatrix<T, N, N>, SMatrix<T, N, M>) {
    (
        SMatrix::<T, N, N>::identity() + a.map(|e| e * dt_s),
        b.map(|e| e * dt_s),
    )
}

/// Discretizes `ẋ = A x + B u` by backward Euler:
/// `A_d = (I - A dt)⁻¹`, `B_d = (I - A dt)⁻¹ B dt` (as
/// `scipy.signal.cont2discrete(method="backward_diff")`).
///
/// # Errors
/// As [`solve`](atlas::linalg::solve): `I - A dt` singular or not finite.
pub fn backward_euler<T: Float, const N: usize, const M: usize>(
    a: &SMatrix<T, N, N>,
    b: &SMatrix<T, N, M>,
    dt_s: T,
) -> Result<(SMatrix<T, N, N>, SMatrix<T, N, M>), LinalgError> {
    let identity = SMatrix::<T, N, N>::identity();
    let lhs = identity - a.map(|e| e * dt_s);
    Ok((solve(&lhs, &identity)?, solve(&lhs, &b.map(|e| e * dt_s))?))
}
