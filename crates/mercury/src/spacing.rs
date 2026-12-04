//! Point distributions on an interval, generic over [`Scalar`] so endpoints
//! may be symbolic.
//!
//! Every function returns exactly `n` points, takes `n >= 2`, and places the
//! endpoints exactly: the first and last elements are the endpoint values
//! themselves, not the result of arithmetic on them.

use std::f64::consts::{FRAC_PI_2, PI};

use crate::scalar::count;
use crate::{Error, Result, Scalar};

fn check_n(what: &str, n: usize) -> Result<()> {
    if n < 2 {
        return Err(Error::Invalid(format!(
            "{what}: n must be at least 2, got {n}"
        )));
    }
    Ok(())
}

/// Builds `n` points `start + (end - start) * s(i)` for fractions `s` that
/// run from 0 to 1, with exact endpoints.
fn by_fraction<T: Scalar>(start: T, end: T, n: usize, s: impl Fn(f64) -> f64) -> Vec<T> {
    let span = end - start;
    let last = count(n - 1);
    let mut out: Vec<T> = (0..n).map(|i| start + span * s(count(i) / last)).collect();
    out[0] = start;
    out[n - 1] = end;
    out
}

/// `n` evenly spaced points from `start` to `end`.
///
/// # Errors
/// [`Error::Invalid`] if `n < 2`.
pub fn linspace<T: Scalar>(start: T, end: T, n: usize) -> Result<Vec<T>> {
    check_n("linspace", n)?;
    Ok(by_fraction(start, end, n, |s| s))
}

/// `n` points from `start` to `end` at the projections of evenly spaced
/// angles on a half circle: dense at both ends (Chebyshev–Lobatto nodes).
///
/// # Errors
/// [`Error::Invalid`] if `n < 2`.
pub fn cosine_spacing<T: Scalar>(start: T, end: T, n: usize) -> Result<Vec<T>> {
    check_n("cosine_spacing", n)?;
    Ok(by_fraction(start, end, n, |s| 0.5 - 0.5 * (PI * s).cos()))
}

/// `n` points from `start` to `end` with fractions `1 - cos(π/2 · s)`:
/// dense near `start`, or near `end` when `reverse` is set.
///
/// # Errors
/// [`Error::Invalid`] if `n < 2`.
pub fn sinspace<T: Scalar>(start: T, end: T, n: usize, reverse: bool) -> Result<Vec<T>> {
    check_n("sinspace", n)?;
    let dense_start = |s: f64| 1.0 - (FRAC_PI_2 * s).cos();
    Ok(if reverse {
        by_fraction(start, end, n, |s| 1.0 - dense_start(1.0 - s))
    } else {
        by_fraction(start, end, n, dense_start)
    })
}

/// `n` points `10^e` for exponents `e` evenly spaced from `start` to `end`.
///
/// # Errors
/// [`Error::Invalid`] if `n < 2`, or an exponent known while tracing is not
/// finite.
pub fn logspace<T: Scalar>(start: T, end: T, n: usize) -> Result<Vec<T>> {
    check_n("logspace", n)?;
    for e in [start, end] {
        if e.constant().is_some_and(|e| !e.is_finite()) {
            return Err(Error::Invalid(format!(
                "logspace: exponents must be finite, got {e:?}"
            )));
        }
    }
    let ten = T::from(10.0);
    Ok(linspace(start, end, n)?
        .into_iter()
        .map(|e| ten.powf(e))
        .collect())
}

/// `n` points from `start` to `end` with a constant ratio between neighbors,
/// `start · (end / start)^s`. Both endpoints must be nonzero and of the same
/// sign; negative ranges work like positive ones.
///
/// Endpoints only known at evaluation are not checked: an invalid pair gives
/// NaN or infinite interior points there.
///
/// # Errors
/// [`Error::Invalid`] if `n < 2`, or an endpoint known while tracing is zero
/// or not finite, or the two have opposite signs.
pub fn geomspace<T: Scalar>(start: T, end: T, n: usize) -> Result<Vec<T>> {
    check_n("geomspace", n)?;
    let (a, b) = (start.constant(), end.constant());
    let bad = |v: Option<f64>| v.is_some_and(|v| v == 0.0 || !v.is_finite());
    if bad(a) || bad(b) || matches!((a, b), (Some(a), Some(b)) if a.signum() != b.signum()) {
        return Err(Error::Invalid(format!(
            "geomspace: endpoints must be finite, nonzero and of one sign, got {start:?} and {end:?}"
        )));
    }
    let ratio = end / start;
    let last = count(n - 1);
    let mut out: Vec<T> = (0..n)
        .map(|i| start * ratio.powf(T::from(count(i) / last)))
        .collect();
    out[0] = start;
    out[n - 1] = end;
    Ok(out)
}
