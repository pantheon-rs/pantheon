//! Point distributions on an interval, generic over [`Float`] so endpoints
//! may be symbolic.
//!
//! Each function fills a caller-provided slice, so nothing allocates: the
//! slice's length is the number of points, at least 2. The first and last
//! elements are the endpoint values themselves, not the result of
//! arithmetic on them (for [`logspace`], the endpoints are `10^start` and
//! `10^end`). Endpoints are checked before the slice, so an empty slice
//! checks the endpoints alone: it fails with
//! [`TooFewPoints`](SpacingError::TooFewPoints) only if they are valid.
//! Interior points stay finite whenever the endpoints are (for
//! [`logspace`], whenever `10^start` and `10^end` are).
//!
//! ```
//! use atlas::spacing::linspace;
//!
//! let mut t = [0.0; 5];
//! linspace(0.0, 10.0, &mut t)?;
//! assert_eq!(t, [0.0, 2.5, 5.0, 7.5, 10.0]);
//! # Ok::<(), atlas::spacing::SpacingError>(())
//! ```

use core::f64::consts::{FRAC_PI_2, PI};
use core::fmt;

use crate::{Float, clamp, if_else, le};

/// Why a distribution could not be built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpacingError {
    /// The output holds fewer than two points.
    TooFewPoints {
        /// The number of points asked for.
        got: usize,
    },
    /// A [`logspace`] exponent known while building is infinite or NaN.
    NonFiniteExponent,
    /// A [`geomspace`] endpoint known while building is zero or not
    /// finite, or the two have opposite signs.
    InvalidGeometricEndpoints,
}

impl fmt::Display for SpacingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooFewPoints { got } => write!(f, "n must be at least 2, got {got}"),
            Self::NonFiniteExponent => f.write_str("exponents must be finite"),
            Self::InvalidGeometricEndpoints => {
                f.write_str("endpoints must be finite, nonzero and of one sign")
            }
        }
    }
}

impl core::error::Error for SpacingError {}

/// Evenly spaced points from `start` to `end`.
///
/// # Errors
/// [`SpacingError::TooFewPoints`] if `out` holds fewer than two points.
pub fn linspace<T: Float>(start: T, end: T, out: &mut [T]) -> Result<(), SpacingError> {
    by_fraction(start, end, out, |s| s)
}

/// Points from `start` to `end` at the projections of evenly spaced angles
/// on a half circle: dense at both ends (Chebyshev–Lobatto nodes).
///
/// # Errors
/// [`SpacingError::TooFewPoints`] if `out` holds fewer than two points.
pub fn cosine_spacing<T: Float>(start: T, end: T, out: &mut [T]) -> Result<(), SpacingError> {
    by_fraction(start, end, out, |s| 0.5 - 0.5 * libm::cos(PI * s))
}

/// Points from `start` to `end` with fractions `1 - cos(π/2 · s)`: dense
/// near `start`, or near `end` when `reverse` is set.
///
/// # Errors
/// [`SpacingError::TooFewPoints`] if `out` holds fewer than two points.
pub fn sinspace<T: Float>(
    start: T,
    end: T,
    reverse: bool,
    out: &mut [T],
) -> Result<(), SpacingError> {
    let dense_start = |s: f64| 1.0 - libm::cos(FRAC_PI_2 * s);
    if reverse {
        by_fraction(start, end, out, |s| 1.0 - dense_start(1.0 - s))
    } else {
        by_fraction(start, end, out, dense_start)
    }
}

/// Points `10^e` for exponents `e` evenly spaced from `start` to `end`.
///
/// # Errors
/// [`SpacingError::NonFiniteExponent`] if an exponent known while building
/// is infinite or NaN, then [`SpacingError::TooFewPoints`] if `out` holds
/// fewer than two points.
pub fn logspace<T: Float>(start: T, end: T, out: &mut [T]) -> Result<(), SpacingError> {
    if [start, end]
        .iter()
        .any(|e| e.constant().is_some_and(|e| !e.is_finite()))
    {
        return Err(SpacingError::NonFiniteExponent);
    }
    linspace(start, end, out)?;
    let ten = T::from(10.0);
    for x in out.iter_mut() {
        *x = ten.powf(*x);
    }
    Ok(())
}

/// Points from `start` to `end` with a constant ratio between neighbors,
/// `start · (end / start)^s`. Both endpoints must be nonzero and of one
/// sign; negative ranges work like positive ones.
///
/// Each point is computed as `sign · |start|^(1-s) · |end|^s`, a weighted
/// geometric mean that lies between the endpoints' magnitudes, so no
/// intermediate overflows even when `end / start` would.
///
/// Endpoints only known at evaluation are not checked: an invalid pair
/// gives interior points that mean nothing there.
///
/// # Errors
/// [`SpacingError::InvalidGeometricEndpoints`] if an endpoint known while
/// building is zero or not finite, or the two have opposite signs, then
/// [`SpacingError::TooFewPoints`] if `out` holds fewer than two points.
pub fn geomspace<T: Float>(start: T, end: T, out: &mut [T]) -> Result<(), SpacingError> {
    let (a, b) = (start.constant(), end.constant());
    let bad = |v: Option<f64>| v.is_some_and(|v| v == 0.0 || !v.is_finite());
    let opposite =
        matches!((a, b), (Some(a), Some(b)) if a.is_sign_negative() != b.is_sign_negative());
    if bad(a) || bad(b) || opposite {
        return Err(SpacingError::InvalidGeometricEndpoints);
    }
    let (sign, from, to) = (start.sign(), start.abs(), end.abs());
    fill(start, end, out, |s| {
        sign * from.powf(T::from(1.0 - s)) * to.powf(T::from(s))
    })
}

/// Fills `out` with points at fractions `s` from 0 to 1 of the way from
/// `start` to `end`: `start + (end - start) · s`, monotone in `s`.
///
/// For finite endpoints of opposite sign `end - start` can overflow. Then,
/// and only then, the point is taken on halved endpoints and doubled back,
/// `(start/2 + (end/2 - start/2) · s) · 2`: the halved span cannot
/// overflow, and the halved point lies between the halved endpoints, so
/// neither can its double. Every value involved is then far from
/// subnormal, so halving loses nothing. The choice is an `if_else`, so it
/// holds for endpoints known only at evaluation too; the plain arm uses
/// the span clamped to finite, so both arms stay finite.
fn by_fraction<T: Float>(
    start: T,
    end: T,
    out: &mut [T],
    fraction: impl Fn(f64) -> f64,
) -> Result<(), SpacingError> {
    let max = T::from(f64::MAX);
    let span = end - start;
    let fits = le(span.abs(), max);
    let finite_span = clamp(span, -max, max);
    let half_start = start * 0.5;
    let half_span = end * 0.5 - half_start;
    fill(start, end, out, |s| {
        let f = fraction(s);
        if_else(
            fits,
            start + finite_span * f,
            (half_start + half_span * f) * 2.0,
        )
    })
}

/// Fills `out` with `point(i / (n - 1))`, then sets the ends to `start` and
/// `end` exactly.
fn fill<T: Float>(
    start: T,
    end: T,
    out: &mut [T],
    point: impl Fn(f64) -> T,
) -> Result<(), SpacingError> {
    let n = out.len();
    if n < 2 {
        return Err(SpacingError::TooFewPoints { got: n });
    }
    let last = count(n - 1);
    for (i, x) in out.iter_mut().enumerate() {
        *x = point(count(i) / last);
    }
    if let Some(first) = out.first_mut() {
        *first = start;
    }
    if let Some(final_point) = out.last_mut() {
        *final_point = end;
    }
    Ok(())
}

/// A point index as `f64`. Grids are far below 2^52 points, so it is exact.
#[allow(clippy::cast_precision_loss)]
const fn count(i: usize) -> f64 {
    i as f64
}
