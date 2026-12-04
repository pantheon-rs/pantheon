//! Finite-difference derivatives of sampled data, Fornberg stencil weights,
//! and the collocation defects used as trajectory-optimization constraints.

use crate::calculus::Grid;
use crate::error::expect_len;
use crate::scalar::count;
use crate::{Error, Result, Scalar};

fn check_samples<T>(what: &str, f: &[T], x: &[T], min: usize) -> Result<()> {
    expect_len(|| format!("{what}: grid length"), f.len(), x.len())?;
    if f.len() < min {
        return Err(Error::Invalid(format!(
            "{what}: needs at least {min} points, got {}",
            f.len()
        )));
    }
    Ok(())
}

/// `(f[i+1] - f[i]) / (x[i+1] - x[i])`: the first derivative at `x[i]`
/// to first order, one value per interval.
///
/// # Errors
/// [`Error::Shape`] if `f` and `x` differ in length; [`Error::Invalid`] for
/// fewer than 2 points.
pub fn forward_difference<T: Scalar>(f: &[T], x: &[T]) -> Result<Vec<T>> {
    check_samples("forward_difference", f, x, 2)?;
    Ok((0..f.len() - 1)
        .map(|i| (f[i + 1] - f[i]) / (x[i + 1] - x[i]))
        .collect())
}

/// `(f[i+1] - f[i]) / (x[i+1] - x[i])` read as the first derivative at
/// `x[i+1]` to first order. The values equal [`forward_difference`]; element
/// `i` belongs to point `i + 1`.
///
/// # Errors
/// As [`forward_difference`].
pub fn backward_difference<T: Scalar>(f: &[T], x: &[T]) -> Result<Vec<T>> {
    check_samples("backward_difference", f, x, 2)?;
    forward_difference(f, x)
}

/// `(f[i+2] - f[i]) / (x[i+2] - x[i])`: the first derivative at `x[i+1]`,
/// second order on uniform grids. Element `i` belongs to point `i + 1`.
///
/// # Errors
/// [`Error::Shape`] if `f` and `x` differ in length; [`Error::Invalid`] for
/// fewer than 3 points.
pub fn central_difference<T: Scalar>(f: &[T], x: &[T]) -> Result<Vec<T>> {
    check_samples("central_difference", f, x, 3)?;
    Ok((0..f.len() - 2)
        .map(|i| (f[i + 2] - f[i]) / (x[i + 2] - x[i]))
        .collect())
}

/// Weights `w` such that `Σ w[j] · f(stencil[j])` approximates the
/// `derivative`-th derivative of `f` at `x0`, exact for polynomials of degree
/// below `stencil.len()` (Fornberg 1988, any spacing).
///
/// # Errors
/// [`Error::Invalid`] if the stencil has at most `derivative` points, or two
/// stencil points known while tracing coincide.
pub fn finite_difference_coefficients<T: Scalar>(
    stencil: &[T],
    x0: T,
    derivative: usize,
) -> Result<Vec<T>> {
    let n = stencil.len();
    if n <= derivative {
        return Err(Error::Invalid(format!(
            "finite_difference_coefficients: derivative {derivative} needs at least {} points, got {n}",
            derivative + 1
        )));
    }
    let known: Vec<Option<f64>> = stencil.iter().map(|s| s.constant()).collect();
    for (i, a) in known.iter().enumerate() {
        if let Some(a) = a
            && known[..i].contains(&Some(*a))
        {
            return Err(Error::Invalid(format!(
                "finite_difference_coefficients: stencil point {a} repeats"
            )));
        }
    }
    Ok(fornberg(stencil, x0, derivative))
}

/// Fornberg's recurrence. `c[k][j]` holds the weight of point `j` for the
/// `k`-th derivative using the points seen so far; distinct points assumed.
pub(crate) fn fornberg<T: Scalar>(x: &[T], x0: T, m: usize) -> Vec<T> {
    let zero = T::from(0.0);
    let mut c = vec![vec![zero; x.len()]; m + 1];
    c[0][0] = T::from(1.0);
    let mut c1 = T::from(1.0);
    for i in 1..x.len() {
        let mut c2 = T::from(1.0);
        let top = i.min(m);
        for j in 0..i {
            let c3 = x[i] - x[j];
            c2 = c2 * c3;
            if j == i - 1 {
                for k in (0..=top).rev() {
                    let lower = if k > 0 {
                        c[k - 1][i - 1] * count(k)
                    } else {
                        zero
                    };
                    c[k][i] = c1 * (lower - (x[i - 1] - x0) * c[k][i - 1]) / c2;
                }
            }
            for k in (0..=top).rev() {
                let lower = if k > 0 { c[k - 1][j] * count(k) } else { zero };
                c[k][j] = ((x[i] - x0) * c[k][j] - lower) / c3;
            }
        }
        c1 = c2;
    }
    c.swap_remove(m)
}

/// How a collocation defect integrates the derivative over one interval.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntegrationMethod {
    /// `x[i+1] - x[i] = ẋ[i] · h`, first order.
    ForwardEuler,
    /// `x[i+1] - x[i] = ẋ[i+1] · h`, first order.
    BackwardEuler,
    /// `x[i+1] - x[i] = (ẋ[i] + ẋ[i+1]) / 2 · h`, second order.
    Trapezoidal,
}

/// Defects `(x[i+1] - x[i]) - ∫ẋ` over each interval of `grid`, which vanish
/// when `x` and `xdot` are consistent under `method`. One value per interval.
///
/// # Errors
/// [`Error::Shape`] if `x`, `xdot` and a point grid differ in length;
/// [`Error::Invalid`] for fewer than 2 points.
pub fn integration_defects<T: Scalar>(
    x: &[T],
    xdot: &[T],
    grid: Grid<'_, T>,
    method: IntegrationMethod,
) -> Result<Vec<T>> {
    check_samples("integration_defects", x, xdot, 2)?;
    let steps = grid.steps("integration_defects", x.len())?;
    Ok(steps
        .iter()
        .enumerate()
        .map(|(i, &h)| {
            let integral = match method {
                IntegrationMethod::ForwardEuler => xdot[i] * h,
                IntegrationMethod::BackwardEuler => xdot[i + 1] * h,
                IntegrationMethod::Trapezoidal => (xdot[i] + xdot[i + 1]) * h * 0.5,
            };
            x[i + 1] - x[i] - integral
        })
        .collect())
}
