//! Point distributions on an interval, generic over [`Scalar`] so endpoints
//! may be symbolic.
//!
//! Every function returns exactly `n` points, takes `n >= 2`, and places the
//! endpoints exactly: the first and last elements are the endpoint values
//! themselves, not the result of arithmetic on them. The distributions are
//! [`atlas::spacing`]'s, which fill a caller's slice without allocating;
//! these allocate the `Vec` for them.

use atlas::spacing::{self as atlas_spacing, SpacingError};

use crate::{Error, Result, Scalar};

/// `n` points written by `fill`, which reports a bad `n` or bad endpoints.
///
/// `fill` first runs on an empty slice, where Atlas checks only the
/// endpoints, so bad endpoints are reported before anything is allocated.
fn points<T: Scalar>(
    what: &str,
    start: T,
    end: T,
    n: usize,
    fill: impl Fn(&mut [T]) -> core::result::Result<(), SpacingError>,
) -> Result<Vec<T>> {
    let report = |e: SpacingError| {
        let got = match e {
            SpacingError::TooFewPoints { .. } => String::new(),
            _ => format!(", got {start:?} and {end:?}"),
        };
        Error::Invalid(format!("{what}: {e}{got}"))
    };
    match fill(&mut []) {
        Err(SpacingError::TooFewPoints { .. }) | Ok(()) => {}
        Err(e) => return Err(report(e)),
    }
    if n < 2 {
        return Err(report(SpacingError::TooFewPoints { got: n }));
    }
    let mut out = vec![T::zero(); n];
    fill(&mut out).map_err(report)?;
    Ok(out)
}

/// `n` evenly spaced points from `start` to `end`.
///
/// # Errors
/// [`Error::Invalid`] if `n < 2`.
pub fn linspace<T: Scalar>(start: T, end: T, n: usize) -> Result<Vec<T>> {
    points("linspace", start, end, n, |out| {
        atlas_spacing::linspace(start, end, out)
    })
}

/// `n` points from `start` to `end` at the projections of evenly spaced
/// angles on a half circle: dense at both ends (Chebyshev–Lobatto nodes).
///
/// # Errors
/// [`Error::Invalid`] if `n < 2`.
pub fn cosine_spacing<T: Scalar>(start: T, end: T, n: usize) -> Result<Vec<T>> {
    points("cosine_spacing", start, end, n, |out| {
        atlas_spacing::cosine_spacing(start, end, out)
    })
}

/// `n` points from `start` to `end` with fractions `1 - cos(π/2 · s)`:
/// dense near `start`, or near `end` when `reverse` is set.
///
/// # Errors
/// [`Error::Invalid`] if `n < 2`.
pub fn sinspace<T: Scalar>(start: T, end: T, n: usize, reverse: bool) -> Result<Vec<T>> {
    points("sinspace", start, end, n, |out| {
        atlas_spacing::sinspace(start, end, reverse, out)
    })
}

/// `n` points `10^e` for exponents `e` evenly spaced from `start` to `end`.
///
/// # Errors
/// [`Error::Invalid`] if `n < 2`, or an exponent known while tracing is not
/// finite.
pub fn logspace<T: Scalar>(start: T, end: T, n: usize) -> Result<Vec<T>> {
    points("logspace", start, end, n, |out| {
        atlas_spacing::logspace(start, end, out)
    })
}

/// `n` points from `start` to `end` with a constant ratio between neighbors,
/// `start · (end / start)^s`. Both endpoints must be nonzero and of the same
/// sign; negative ranges work like positive ones.
///
/// Endpoints only known at evaluation are not checked: an invalid pair gives
/// interior points that mean nothing there.
///
/// # Errors
/// [`Error::Invalid`] if `n < 2`, or an endpoint known while tracing is zero
/// or not finite, or the two have opposite signs.
pub fn geomspace<T: Scalar>(start: T, end: T, n: usize) -> Result<Vec<T>> {
    points("geomspace", start, end, n, |out| {
        atlas_spacing::geomspace(start, end, out)
    })
}
