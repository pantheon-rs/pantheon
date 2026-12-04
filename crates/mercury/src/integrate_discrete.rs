//! Interval-wise integrals of sampled data by local polynomial
//! reconstruction, and the integrated squared curvature used to regularize
//! smooth curves.

// The reconstruction formulas are written as published (AeroSandbox, Metis).
#![allow(clippy::suspicious_operation_groupings, clippy::many_single_char_names)]

use crate::calculus::{Grid, Order, gradient};
use crate::{Error, Result, Scalar};

/// Reconstruction used by [`integrate_discrete_intervals`] on each interval.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiscreteMethod {
    /// The left sample: exact for constants.
    ForwardEuler,
    /// The right sample: exact for constants.
    BackwardEuler,
    /// The mean of both samples: exact for lines.
    Trapezoidal,
    /// The parabola through the interval's samples and the next one: exact
    /// for quadratics. Leaves the last interval to the endpoint rule.
    ForwardSimpson,
    /// The parabola through the interval's samples and the previous one:
    /// exact for quadratics. Leaves the first interval to the endpoint rule.
    BackwardSimpson,
    /// The mean of the forward and backward parabolas, each alone at the
    /// ends: exact for quadratics on every interval.
    Simpson,
    /// The cubic through the interval's samples and one neighbor on each
    /// side: exact for cubics. Leaves both end intervals to the endpoint
    /// rule.
    Cubic,
}

/// What [`integrate_discrete_intervals`] does with intervals its method
/// cannot reach.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Endpoints {
    /// Fill them one order lower: trapezoidal next to Simpson, forward or
    /// backward Simpson next to cubic.
    LowerOrder,
    /// Leave them out: the output starts and ends at the first and last
    /// interval the method covers.
    Ignore,
}

/// Method used by [`integrate_discrete_squared_curvature`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CurvatureMethod {
    /// Constant second derivative from the forward and backward parabolas,
    /// fused by root mean square on interior intervals.
    Simpson,
    /// Cubic Hermite interpolation with slopes from a second-order
    /// [`gradient`].
    HybridSimpsonCubic,
}

/// Floor under the RMS fusion of two curvature estimates, so its derivative
/// stays finite where both vanish.
const RMS_EPSILON: f64 = 1e-100;

fn check<T>(what: &str, f: &[T], min: usize) -> Result<()> {
    if f.len() < min {
        return Err(Error::Invalid(format!(
            "{what}: needs at least {min} samples, got {}",
            f.len()
        )));
    }
    Ok(())
}

/// Mean of the parabola through samples `i..i+3` over `[x[i], x[i+1]]`.
fn forward_simpson<T: Scalar>(f: &[T], x: &[T], i: usize) -> T {
    let (f1, f2, f3) = (f[i], f[i + 1], f[i + 2]);
    let q = (x[i + 2] - x[i + 1]) / (x[i + 1] - x[i]) + 1.0;
    (f1 - f3 + q * q * (f1 + f2) * 3.0 - q * (f1 * 2.0 + f2) * 2.0) / (q * (q - 1.0) * 6.0)
}

/// Mean of the parabola through samples `i..i+3` over `[x[i+1], x[i+2]]`.
fn backward_simpson<T: Scalar>(f: &[T], x: &[T], i: usize) -> T {
    let (f1, f2, f3) = (f[i], f[i + 1], f[i + 2]);
    let q = -(x[i + 1] - x[i]) / (x[i + 2] - x[i + 1]);
    (f2 - f1 + q * q * (f2 + f3) * 3.0 - q * (f2 * 2.0 + f3) * 2.0) / (q * (q - 1.0) * 6.0)
}

/// Mean of the cubic through samples `i..i+4` over `[x[i+1], x[i+2]]`.
fn cubic<T: Scalar>(f: &[T], x: &[T], i: usize) -> T {
    let (f1, f2, f3, f4) = (f[i], f[i + 1], f[i + 2], f[i + 3]);
    let h = x[i + 2] - x[i + 1];
    let q1 = -(x[i + 1] - x[i]) / h;
    let q4 = (x[i + 3] - x[i + 2]) / h + 1.0;
    let (q1_2, q4_2) = (q1 * q1, q4 * q4);
    let (q1_3, q4_3) = (q1_2 * q1, q4_2 * q4);
    let num = q1_3 * q4_2 * (f2 + f3) * 6.0 - q1_3 * q4 * (f2 * 2.0 + f3) * 4.0
        + q1_3 * (f2 - f4) * 2.0
        - q1_2 * q4_3 * (f2 + f3) * 6.0
        + q1_2 * q4 * (f2 * 3.0 + f3) * 3.0
        + q1_2 * (f4 - f2) * 3.0
        + q1 * q4_3 * (f2 * 2.0 + f3) * 4.0
        - q1 * q4_2 * (f2 * 3.0 + f3) * 3.0
        + q1 * (f2 - f4)
        + q4_3 * (f1 - f2) * 2.0
        + q4_2 * (f2 - f1) * 3.0
        + q4 * (f1 - f2);
    num / (q1 * q4 * (q1 - 1.0) * (q1 - q4) * (q4 - 1.0) * 12.0)
}

/// The integral of `f` over each interval of `grid`, or its mean value when
/// `multiply_by_dx` is false, reconstructed by `method`. Intervals the
/// method cannot reach are handled by `endpoints`.
///
/// # Errors
/// [`Error::Shape`] if a point grid's length differs from `f`'s;
/// [`Error::Invalid`] for fewer samples than the method needs: 2 for Euler
/// and trapezoidal, 3 for the Simpson rules, 4 for cubic.
pub fn integrate_discrete_intervals<T: Scalar>(
    f: &[T],
    grid: Grid<'_, T>,
    multiply_by_dx: bool,
    method: DiscreteMethod,
    endpoints: Endpoints,
) -> Result<Vec<T>> {
    use DiscreteMethod as M;
    let what = "integrate_discrete_intervals";
    let n = f.len();
    let min = match method {
        M::ForwardEuler | M::BackwardEuler | M::Trapezoidal => 2,
        M::ForwardSimpson | M::BackwardSimpson | M::Simpson => 3,
        M::Cubic => 4,
    };
    check(what, f, min)?;
    let x = grid.points(what, n)?;
    let intervals = n - 1;
    // Mean value on interval `j`, or `None` where the method cannot reach.
    let mean = |j: usize| -> Option<T> {
        match method {
            M::ForwardEuler => Some(f[j]),
            M::BackwardEuler => Some(f[j + 1]),
            M::Trapezoidal => Some((f[j] + f[j + 1]) * 0.5),
            M::ForwardSimpson => (j + 1 < intervals).then(|| forward_simpson(f, &x, j)),
            M::BackwardSimpson => (j > 0).then(|| backward_simpson(f, &x, j - 1)),
            M::Simpson => Some(if j == 0 {
                forward_simpson(f, &x, 0)
            } else if j + 1 == intervals {
                backward_simpson(f, &x, j - 1)
            } else {
                (backward_simpson(f, &x, j - 1) + forward_simpson(f, &x, j)) * 0.5
            }),
            M::Cubic => (j > 0 && j + 1 < intervals).then(|| cubic(f, &x, j - 1)),
        }
    };
    let lower_order = |j: usize| -> T {
        match method {
            M::Cubic if j == 0 => forward_simpson(f, &x, 0),
            M::Cubic => backward_simpson(f, &x, j - 1),
            _ => (f[j] + f[j + 1]) * 0.5,
        }
    };
    let mut out = Vec::with_capacity(intervals);
    for j in 0..intervals {
        let value = match (mean(j), endpoints) {
            (Some(v), _) => v,
            (None, Endpoints::LowerOrder) => lower_order(j),
            (None, Endpoints::Ignore) => continue,
        };
        out.push(if multiply_by_dx {
            value * (x[j + 1] - x[j])
        } else {
            value
        });
    }
    Ok(out)
}

/// The integral of `f''²` over each interval of `grid`, for penalizing
/// curvature of a sampled curve.
///
/// # Errors
/// [`Error::Shape`] if a point grid's length differs from `f`'s;
/// [`Error::Invalid`] for fewer than 3 samples.
pub fn integrate_discrete_squared_curvature<T: Scalar>(
    f: &[T],
    grid: Grid<'_, T>,
    method: CurvatureMethod,
) -> Result<Vec<T>> {
    let what = "integrate_discrete_squared_curvature";
    check(what, f, 3)?;
    let n = f.len();
    let x = grid.points(what, n)?;
    let intervals = n - 1;
    match method {
        CurvatureMethod::Simpson => {
            // Constant f'' from the parabola through samples i..i+3, times
            // the length of the given interval.
            let parabola = |i: usize, interval: usize| {
                let (h1, h2) = (x[i + 1] - x[i], x[i + 2] - x[i + 1]);
                let (d1, d2) = (f[i + 1] - f[i], f[i + 2] - f[i + 1]);
                let k = (d2 * h1 - d1 * h2) * 2.0 / (h1 * h2 * (h1 + h2));
                k * k * (x[interval + 1] - x[interval])
            };
            Ok((0..intervals)
                .map(|j| {
                    if j == 0 {
                        parabola(0, 0)
                    } else if j + 1 == intervals {
                        parabola(j - 1, j)
                    } else {
                        let (a, b) = (parabola(j - 1, j), parabola(j, j));
                        ((a * a + b * b) * 0.5 + RMS_EPSILON).sqrt()
                    }
                })
                .collect())
        }
        CurvatureMethod::HybridSimpsonCubic => {
            let slope = gradient(f, Grid::Points(&x), Order::Second, Order::First)?;
            Ok((0..intervals)
                .map(|j| {
                    let h = x[j + 1] - x[j];
                    let df = f[j + 1] - f[j];
                    let (a, b) = (slope[j], slope[j + 1]);
                    (a * a + a * b + b * b) * 4.0 / h + df * 12.0 / (h * h) * (df / h - a - b)
                })
                .collect())
        }
    }
}
