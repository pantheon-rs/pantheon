//! Calculus on sampled data: differences, trapezoidal integrals and
//! gradients, over slices of any [`Scalar`].

use crate::error::expect_len;
use crate::finite_difference::fornberg;
use crate::scalar::count;
use crate::{Error, Result, Scalar};

/// Where samples sit along their axis.
#[derive(Clone, Copy, Debug)]
pub enum Grid<'a, T> {
    /// Equal steps of this size between consecutive samples.
    Uniform(T),
    /// One coordinate per sample.
    Points(&'a [T]),
}

impl<T: Scalar> Grid<'_, T> {
    /// Coordinates of `n` samples, starting at zero for a uniform grid.
    pub(crate) fn points(self, what: &str, n: usize) -> Result<Vec<T>> {
        match self {
            Self::Uniform(h) => Ok((0..n).map(|i| h * count(i)).collect()),
            Self::Points(x) => {
                expect_len(|| format!("{what}: grid length"), n, x.len())?;
                Ok(x.to_vec())
            }
        }
    }

    /// The `n - 1` steps between `n` samples.
    pub(crate) fn steps(self, what: &str, n: usize) -> Result<Vec<T>> {
        match self {
            Self::Uniform(h) => Ok(vec![h; n.saturating_sub(1)]),
            Self::Points(x) => {
                expect_len(|| format!("{what}: grid length"), n, x.len())?;
                Ok(diff(x))
            }
        }
    }
}

/// Accuracy or derivative order for [`gradient`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// First.
    First,
    /// Second.
    Second,
}

impl Order {
    const fn get(self) -> usize {
        match self {
            Self::First => 1,
            Self::Second => 2,
        }
    }
}

/// Adjacent differences `v[i+1] - v[i]`; empty for fewer than 2 elements.
pub fn diff<T: Scalar>(v: &[T]) -> Vec<T> {
    v.windows(2).map(|w| w[1] - w[0]).collect()
}

/// Integral of the samples `y` over `grid` by the trapezoidal rule; zero for
/// fewer than 2 samples.
///
/// # Errors
/// [`Error::Shape`] if a point grid's length differs from `y`'s.
pub fn trapz<T: Scalar>(y: &[T], grid: Grid<'_, T>) -> Result<T> {
    let steps = grid.steps("trapz", y.len())?;
    Ok(steps.iter().enumerate().fold(T::from(0.0), |acc, (i, &h)| {
        acc + (y[i] + y[i + 1]) * h * 0.5
    }))
}

/// Running trapezoidal integral: element `i` integrates from the first
/// sample to sample `i`, so element 0 is zero and the output is as long as
/// `y`.
///
/// # Errors
/// [`Error::Shape`] if a point grid's length differs from `y`'s.
pub fn cumtrapz<T: Scalar>(y: &[T], grid: Grid<'_, T>) -> Result<Vec<T>> {
    let steps = grid.steps("cumtrapz", y.len())?;
    let mut out = Vec::with_capacity(y.len());
    if !y.is_empty() {
        out.push(T::from(0.0));
    }
    for (i, &h) in steps.iter().enumerate() {
        out.push(out[i] + (y[i] + y[i + 1]) * h * 0.5);
    }
    Ok(out)
}

/// First or second derivative of samples `f` at every sample.
///
/// Interior points use the three-point stencil on their neighbors: second
/// order for the first derivative on any grid, and for the second
/// derivative on uniform grids (first order otherwise). The two end points
/// use one-sided stencils of `derivative + edge_order` points with accuracy
/// `edge_order`.
///
/// # Errors
/// [`Error::Shape`] if a point grid's length differs from `f`'s;
/// [`Error::Invalid`] for fewer samples than the edge stencil,
/// `derivative + edge_order`.
pub fn gradient<T: Scalar>(
    f: &[T],
    grid: Grid<'_, T>,
    edge_order: Order,
    derivative: Order,
) -> Result<Vec<T>> {
    let n = f.len();
    let d = derivative.get();
    let edge = d + edge_order.get();
    if n < edge {
        return Err(Error::Invalid(format!(
            "gradient: derivative {d} with edge order {} needs at least {edge} samples, got {n}",
            edge_order.get()
        )));
    }
    let x = grid.points("gradient", n)?;
    let weigh = |range: std::ops::Range<usize>, at: usize| {
        fornberg(&x[range.clone()], x[at], d)
            .into_iter()
            .zip(&f[range])
            .fold(T::from(0.0), |acc, (w, &v)| acc + w * v)
    };
    let mut out = Vec::with_capacity(n);
    out.push(weigh(0..edge, 0));
    for i in 1..n - 1 {
        out.push(weigh(i - 1..i + 2, i));
    }
    out.push(weigh(n - edge..n, n - 1));
    Ok(out)
}

/// First or second derivative of samples of a periodic function, with the
/// three-point stencil at every sample and the last sample's right neighbor
/// wrapping to the first.
///
/// Samples cover one period without repeating the first: the wrap step is
/// `period` minus the covered span.
///
/// # Errors
/// [`Error::Shape`] if a point grid's length differs from `f`'s;
/// [`Error::Invalid`] for fewer than 2 samples, or if the wrap step is known
/// while tracing and not positive (the period does not exceed the span, as
/// when the first sample is repeated at the end).
pub fn gradient_periodic<T: Scalar>(
    f: &[T],
    grid: Grid<'_, T>,
    period: T,
    derivative: Order,
) -> Result<Vec<T>> {
    let n = f.len();
    if n < 2 {
        return Err(Error::Invalid(format!(
            "gradient_periodic: needs at least 2 samples, got {n}"
        )));
    }
    let mut steps = grid.steps("gradient_periodic", n)?;
    let span = steps.iter().fold(T::from(0.0), |acc, &h| acc + h);
    let wrap = period - span;
    if wrap.constant().is_some_and(|w| w.is_nan() || w <= 0.0) {
        return Err(Error::Invalid(
            "gradient_periodic: period must exceed the span of the samples; \
             do not repeat the first sample at the end"
                .to_owned(),
        ));
    }
    steps.push(wrap);
    Ok((0..n)
        .map(|i| {
            let (prev, next) = ((i + n - 1) % n, (i + 1) % n);
            let (hm, hp) = (steps[(i + n - 1) % n], steps[i]);
            let (dfm, dfp) = (f[i] - f[prev], f[next] - f[i]);
            match derivative {
                Order::First => (hm * hm * dfp + hp * hp * dfm) / (hm * hp * (hm + hp)),
                Order::Second => (dfp / hp - dfm / hm) * 2.0 / (hm + hp),
            }
        })
        .collect())
}
