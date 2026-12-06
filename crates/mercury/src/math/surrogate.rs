//! Smooth surrogates of non-smooth functions, for optimization: soft
//! maxima, softplus, smooth `abs`/`max`/`min`/`clamp`, sigmoids and blends.
//!
//! Each is one generic implementation over [`Scalar`], so it runs natively
//! and traces into the same graph. Shape parameters (`hardness`, `rho`,
//! `softness`, `beta`) are `f64` configuration and are validated: a
//! non-positive or non-finite one is [`Error::Invalid`]. Larger `hardness`
//! and `rho`, or smaller `softness`, approach the hard function.
//!
//! ```
//! use mercury::surrogate::{smooth_max, softplus};
//!
//! assert!((smooth_max(1.0, 3.0, 100.0)? - 3.0).abs() < 1e-10);
//! assert_eq!(softplus(1000.0, 1.0)?, 1000.0); // no overflow
//! # Ok::<(), mercury::Error>(())
//! ```

use std::f64::consts::{FRAC_2_PI, FRAC_PI_2};

use crate::{Error, Result, Scalar, gt, if_else};

/// The shape of a [`sigmoid`]; each maps the real line onto `(-1, 1)` with
/// slope 1 at 0 except `Logistic` (slope 1/2) before normalization.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SigmoidType {
    /// `tanh(x)`.
    #[default]
    Tanh,
    /// The logistic function `1 / (1 + e^-x)`, as `tanh(x/2)`.
    Logistic,
    /// `(2/π) atan(π x / 2)`.
    Arctan,
    /// `x / sqrt(1 + x²)`.
    Polynomial,
}

/// `ln(1 + e^(beta x)) / beta`, a smooth `max(x, 0)`.
///
/// C∞ and stable for any `x`: the two arms `z + ln(1 + e^-z)` (for `z > 0`)
/// and `ln(1 + e^z)` are the same analytic function, each evaluated where
/// it cannot overflow, so every derivative is continuous across the switch.
/// There is no linear cutoff (Metis's former `threshold`), so derivatives
/// never jump.
///
/// # Errors
/// [`Error::Invalid`] unless `beta` is positive and finite.
pub fn softplus<T: Scalar>(x: T, beta: f64) -> Result<T> {
    positive("softplus", "beta", beta)?;
    Ok(softplus_unchecked(x, beta))
}

/// Log-sum-exp: `m + s ln Σ e^((x_i - m)/s)` with `m = max x_i`, a smooth
/// maximum that exceeds the true one by at most `s ln n`.
///
/// # Errors
/// [`Error::Invalid`] for no values, or unless `softness` is positive and
/// finite.
pub fn softmax<T: Scalar>(values: &[T], softness: f64) -> Result<T> {
    positive("softmax", "softness", softness)?;
    log_sum_exp("softmax", values, |d| d / softness, |l| l * softness)
}

/// A smooth minimum: `-softmax(-values)`.
///
/// # Errors
/// As [`softmax`].
pub fn softmin<T: Scalar>(values: &[T], softness: f64) -> Result<T> {
    positive("softmin", "softness", softness)?;
    let negated: Vec<T> = values.iter().map(|&v| -v).collect();
    Ok(-log_sum_exp(
        "softmin",
        &negated,
        |d| d / softness,
        |l| l * softness,
    )?)
}

/// The Kreisselmeier-Steinhauser aggregate `ln(Σ e^(rho x_i)) / rho`.
///
/// A smooth conservative maximum for constraint aggregation; [`softmax`]
/// with softness `1/rho`. Its gradient is a convex combination of unit
/// vectors.
///
/// # Errors
/// [`Error::Invalid`] for no values, or unless `rho` is positive and finite.
pub fn ks_max<T: Scalar>(values: &[T], rho: f64) -> Result<T> {
    positive("ks_max", "rho", rho)?;
    log_sum_exp("ks_max", values, |d| d * rho, |l| l / rho)
}

/// A smooth `|x|`: `ln(e^(hx) + e^(-hx)) / h` for `h = hardness`, equal to
/// `ln(2)/h` at 0 with slope 0 and curvature `h` there.
///
/// Evaluated as `|x| + ln(1 + e^(-2h|x|)) / h`, one exactly mirrored arm per
/// sign, so it is even, exact for large `|x|` and never overflows.
///
/// # Errors
/// [`Error::Invalid`] unless `hardness` is positive and finite.
pub fn smooth_abs<T: Scalar>(x: T, hardness: f64) -> Result<T> {
    positive("smooth_abs", "hardness", hardness)?;
    // Double only after clamping: `2 * hardness` overflows for hardness
    // near the top of the range (`0 * inf` is NaN), and CasADi folds
    // `(x * h) * 2` back into `x * (2h)`.
    let z = x * hardness;
    let above = ((-(z.max(T::from(-0.5)))) * 2.0).exp().ln_1p();
    let below = (z.min(T::from(0.5)) * 2.0).exp().ln_1p();
    Ok(if_else(
        gt(z, T::from(0.0)),
        x + above / hardness,
        -x + below / hardness,
    ))
}

/// A smooth `max(a, b)`: `b + softplus(a - b, hardness)`, with both
/// partial derivatives 1/2 at a tie.
///
/// Evaluated as the larger operand plus a correction in `(0, ln(2)/h]`, so
/// it never cancels or overflows.
///
/// # Errors
/// [`Error::Invalid`] unless `hardness` is positive and finite.
pub fn smooth_max<T: Scalar>(a: T, b: T, hardness: f64) -> Result<T> {
    positive("smooth_max", "hardness", hardness)?;
    Ok(smooth_max_unchecked(a, b, hardness))
}

/// A smooth `min(a, b)`: `a - softplus(a - b, hardness)`, with both
/// partial derivatives 1/2 at a tie.
///
/// Evaluated as the smaller operand minus a correction in `(0, ln(2)/h]`,
/// so it never cancels or overflows.
///
/// # Errors
/// [`Error::Invalid`] unless `hardness` is positive and finite.
pub fn smooth_min<T: Scalar>(a: T, b: T, hardness: f64) -> Result<T> {
    positive("smooth_min", "hardness", hardness)?;
    Ok(smooth_min_unchecked(a, b, hardness))
}

/// A smooth clamp of `x` to `[low, high]`:
/// `smooth_min(smooth_max(x, low), high)`.
///
/// # Errors
/// [`Error::Invalid`] unless `hardness` is positive and finite.
pub fn smooth_clamp<T: Scalar>(x: T, low: T, high: T, hardness: f64) -> Result<T> {
    positive("smooth_clamp", "hardness", hardness)?;
    Ok(smooth_min_unchecked(
        smooth_max_unchecked(x, low, hardness),
        high,
        hardness,
    ))
}

/// A sigmoid of the given shape, rescaled from `(-1, 1)` to
/// `(norm_min, norm_max)`.
pub fn sigmoid<T: Scalar>(x: T, kind: SigmoidType, norm_min: f64, norm_max: f64) -> T {
    let s = match kind {
        SigmoidType::Tanh => x.tanh(),
        SigmoidType::Logistic => (x * 0.5).tanh(),
        SigmoidType::Arctan => (x * FRAC_PI_2).atan() * FRAC_2_PI,
        SigmoidType::Polynomial => {
            // x / sqrt(1 + x²) with numerator and denominator scaled by
            // 1/m, m = max(|x|, 1), so x² cannot overflow. The value does
            // not depend on m, so neither do its derivatives.
            let m = x.abs().max(T::from(1.0));
            let (u, v) = (x / m, T::from(1.0) / m);
            u / (u * u + v * v).sqrt()
        }
    };
    s * (norm_max / 2.0 - norm_min / 2.0) + f64::midpoint(norm_min, norm_max)
}

/// Swish (SiLU): `x / (1 + e^(-beta x))`, evaluated as
/// `x (1 + tanh(beta x / 2)) / 2` so neither it nor its derivatives
/// overflow for large `|x|`.
///
/// # Errors
/// [`Error::Invalid`] unless `beta` is positive and finite.
pub fn swish<T: Scalar>(x: T, beta: f64) -> Result<T> {
    positive("swish", "beta", beta)?;
    Ok(x * ((x * (0.5 * beta)).tanh() * 0.5 + 0.5))
}

/// `high w + low (1 - w)` with `w = (1 + tanh(switch)) / 2`: `high` for
/// large positive `switch`, `low` for large negative.
pub fn blend<T: Scalar>(switch: T, high: T, low: T) -> T {
    let w = sigmoid(switch, SigmoidType::Tanh, 0.0, 1.0);
    high * w + low * (T::from(1.0) - w)
}

fn softplus_unchecked<T: Scalar>(x: T, beta: f64) -> T {
    let z = x * beta;
    let (above, below) = log1p_exp_arms(z);
    // The positive arm adds the correction to `x` itself rather than
    // recovering `x` from `z / beta`, which overflows for large `beta`.
    if_else(gt(z, T::from(0.0)), x + above / beta, below / beta)
}

fn smooth_max_unchecked<T: Scalar>(a: T, b: T, hardness: f64) -> T {
    let z = (a - b) * hardness;
    let (above, below) = log1p_exp_arms(z);
    if_else(
        gt(z, T::from(0.0)),
        a + above / hardness,
        b + below / hardness,
    )
}

fn smooth_min_unchecked<T: Scalar>(a: T, b: T, hardness: f64) -> T {
    let z = (a - b) * hardness;
    let (above, below) = log1p_exp_arms(z);
    if_else(
        gt(z, T::from(0.0)),
        b - above / hardness,
        a - below / hardness,
    )
}

/// `(ln(1 + e^-z), ln(1 + e^z))`, the corrections that turn `max(z, 0)`
/// into `ln(1 + e^z)` on the sides `z > 0` and `z <= 0`.
///
/// Each is exact within distance 1 of the switch at 0 and clamped beyond,
/// so the arm not taken stays finite, and so do its derivatives.
fn log1p_exp_arms<T: Scalar>(z: T) -> (T, T) {
    (
        (-(z.max(T::from(-1.0)))).exp().ln_1p(),
        z.min(T::from(1.0)).exp().ln_1p(),
    )
}

/// `shift + from_log(ln Σ e^(to_exponent(x_i - shift)))`; the two maps
/// apply the temperature without forming its reciprocal, which can
/// overflow.
fn log_sum_exp<T: Scalar>(
    what: &str,
    values: &[T],
    to_exponent: impl Fn(T) -> T,
    from_log: impl Fn(T) -> T,
) -> Result<T> {
    let Some((&first, rest)) = values.split_first() else {
        return Err(Error::Invalid(format!("{what}: needs at least one value")));
    };
    // Shifting by the maximum keeps every exponent at most 0. The shift
    // cancels exactly, so its kinks do not reach the value or derivatives.
    let shift = rest.iter().fold(first, |m, &v| m.max(v));
    let sum = values
        .iter()
        .map(|&v| to_exponent(v - shift).exp())
        .reduce(|acc, e| acc + e)
        .unwrap_or_else(|| T::from(0.0));
    Ok(shift + from_log(sum.ln()))
}

fn positive(what: &str, name: &str, value: f64) -> Result<()> {
    if value > 0.0 && value.is_finite() {
        Ok(())
    } else {
        Err(Error::Invalid(format!(
            "{what}: {name} must be positive and finite, got {value}"
        )))
    }
}
