//! Gridded lookup tables in one, two and three dimensions, interpolated
//! multilinearly at any [`Float`].
//!
//! A table owns its grids and values in fixed-size arrays whose lengths are
//! const generics, so it never allocates and can live in a `static`-sized
//! struct of flight code. The grids and values are plain `f64` data; the
//! query is any `Float`, so the same table serves a simulation step and a
//! traced optimization.
//!
//! ```
//! use atlas::table::{Extrapolation, Table1, Table2};
//!
//! // Drag coefficient against Mach number.
//! let cd = Table1::new([0.0, 0.8, 1.2, 2.0], [0.020, 0.025, 0.050, 0.030])?;
//! assert!((cd.eval(1.0) - 0.0375).abs() < 1e-15);
//! assert_eq!(cd.eval(3.0), 0.030); // clamped to the last value
//!
//! // Continued along the end segment instead.
//! let cd = cd.with_extrapolation(Extrapolation::Linear);
//! assert!((cd.eval(2.8) - 0.010).abs() < 1e-15);
//!
//! // Lift coefficient against Mach (rows) and angle of attack (columns).
//! let cl = Table2::new(
//!     [0.3, 0.9],
//!     [0.0, 0.1, 0.2],
//!     [[0.0, 0.50, 1.0], [0.0, 0.60, 1.1]],
//! )?;
//! assert!((cl.eval(0.6, 0.15) - 0.8).abs() < 1e-15);
//! # Ok::<(), atlas::table::TableError>(())
//! ```
//!
//! # How a lookup is computed
//!
//! A trace cannot search a grid: the cell holding a symbolic query is not
//! known while the graph is built. So each axis instead gets one weight
//! per grid point, the "hat" function of linear interpolation. For a query
//! `x` in cell `[x_j, x_{j+1}]` with `t = (x - x_j) / (x_{j+1} - x_j)`,
//! point `j` weighs `1 - t`, point `j + 1` weighs `t`, and every other
//! point weighs exactly zero. Which cell holds `x` comes from the
//! comparisons in [`logic`](crate::logic), so nothing branches on a value.
//! The result is the sum of every table value times the product of its
//! points' weights.
//!
//! That sum visits every value: a lookup costs one multiply-add per table
//! entry, `N1 * N2 * N3` for a 3-D table. That is cheap for aerodynamic
//! and propulsion tables of up to a few thousand entries; for larger
//! host-side tables, or for B-spline and cubic methods, use Mercury's
//! `Interpolator`. In exchange the cost is the same for every query, as a
//! deadline wants, and the `f64` and traced lanes run the same arithmetic.
//!
//! On the grid, at `x = x_j`, a lookup returns the table value exactly.
//! Inside a cell the result is `(1 - t) y_j + t y_{j+1}` in each
//! dimension.
//!
//! # Outside the grid and NaN
//!
//! [`Extrapolation::Clamp`], the default as in the C++ Vulcan, holds each
//! coordinate to its grid's range first. [`Extrapolation::Linear`]
//! continues the boundary cell's multilinear function outward along every
//! axis. A NaN coordinate makes the result NaN in either mode, never a
//! boundary value. With linear extrapolation an infinite coordinate gives
//! NaN too, since the continued line has no value there.

use core::fmt;

use crate::{Float, and, clamp, ge, if_else, le, lt};

/// What a lookup does with a coordinate outside its grid.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Extrapolation {
    /// Each coordinate is held to its grid's range first.
    #[default]
    Clamp,
    /// The boundary cell's multilinear function is continued outward along
    /// every axis: in one dimension, the end segment's slope.
    Linear,
}

/// Why a table could not be built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TableError {
    /// An axis has fewer than two grid points.
    TooFewPoints {
        /// The axis, counted from 0.
        axis: usize,
        /// Its number of grid points.
        got: usize,
    },
    /// A grid point is infinite or NaN.
    NonFiniteGrid {
        /// The axis, counted from 0.
        axis: usize,
        /// The point's index on that axis.
        index: usize,
    },
    /// A grid point is not greater than the one before it.
    NotIncreasing {
        /// The axis, counted from 0.
        axis: usize,
        /// The index of the point that is not greater than its predecessor.
        index: usize,
    },
    /// Two neighboring grid points are so far apart that their difference
    /// overflows, which would make the weights of that cell NaN.
    SpanOverflow {
        /// The axis, counted from 0.
        axis: usize,
        /// The index of the second point of the cell.
        index: usize,
    },
    /// A table value is infinite or NaN.
    NonFiniteValue {
        /// The value's position in row-major order: for a 2-D table,
        /// `i * N2 + k` for `values[i][k]`.
        index: usize,
    },
}

impl fmt::Display for TableError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooFewPoints { axis, got } => {
                write!(f, "axis {axis} needs at least 2 grid points, got {got}")
            }
            Self::NonFiniteGrid { axis, index } => {
                write!(f, "axis {axis}: grid point {index} is not finite")
            }
            Self::NotIncreasing { axis, index } => write!(
                f,
                "axis {axis}: grid point {index} is not greater than the one before it"
            ),
            Self::SpanOverflow { axis, index } => write!(
                f,
                "axis {axis}: grid points {} and {index} are too far apart to subtract",
                index.saturating_sub(1)
            ),
            Self::NonFiniteValue { index } => {
                write!(f, "table value {index} (row-major) is not finite")
            }
        }
    }
}

impl core::error::Error for TableError {}

/// A one-dimensional table: values `y[i]` at grid points `x[i]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Table1<const N: usize> {
    x: [f64; N],
    values: [f64; N],
    extrapolation: Extrapolation,
}

impl<const N: usize> Table1<N> {
    /// A table of `values[i]` at grid points `x[i]`, clamped outside the
    /// grid.
    ///
    /// # Errors
    /// [`TableError`] if the grid has fewer than two points, a grid point
    /// is not finite or not greater than the one before it, or a value is
    /// not finite.
    pub fn new(x: [f64; N], values: [f64; N]) -> Result<Self, TableError> {
        check_grid(0, &x)?;
        check_values(0, &values)?;
        Ok(Self {
            x,
            values,
            extrapolation: Extrapolation::Clamp,
        })
    }

    /// The same table with another extrapolation mode.
    #[must_use]
    pub const fn with_extrapolation(self, extrapolation: Extrapolation) -> Self {
        Self {
            extrapolation,
            ..self
        }
    }

    /// The value at `x`, interpolated linearly (see the
    /// [module docs](self)).
    pub fn eval<T: Float>(&self, x: T) -> T {
        let w = weights(&self.x, x, self.extrapolation);
        defined_or_nan(&[x], self.extrapolation, dot(&w, &self.values))
    }

    /// The grid.
    pub const fn grid(&self) -> &[f64; N] {
        &self.x
    }

    /// The values at the grid points.
    pub const fn values(&self) -> &[f64; N] {
        &self.values
    }

    /// The extrapolation mode.
    pub const fn extrapolation(&self) -> Extrapolation {
        self.extrapolation
    }
}

/// A two-dimensional table: `values[i][k]` at `(x1[i], x2[k])`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Table2<const N1: usize, const N2: usize> {
    x1: [f64; N1],
    x2: [f64; N2],
    values: [[f64; N2]; N1],
    extrapolation: Extrapolation,
}

impl<const N1: usize, const N2: usize> Table2<N1, N2> {
    /// A table of `values[i][k]` at `(x1[i], x2[k])`, clamped outside the
    /// grid. Each row of `values` holds one `x1` point.
    ///
    /// # Errors
    /// As [`Table1::new`], for either axis.
    pub fn new(x1: [f64; N1], x2: [f64; N2], values: [[f64; N2]; N1]) -> Result<Self, TableError> {
        check_grid(0, &x1)?;
        check_grid(1, &x2)?;
        for (i, row) in values.iter().enumerate() {
            check_values(i * N2, row)?;
        }
        Ok(Self {
            x1,
            x2,
            values,
            extrapolation: Extrapolation::Clamp,
        })
    }

    /// The same table with another extrapolation mode.
    #[must_use]
    pub const fn with_extrapolation(self, extrapolation: Extrapolation) -> Self {
        Self {
            extrapolation,
            ..self
        }
    }

    /// The value at `(x1, x2)`, interpolated bilinearly (see the
    /// [module docs](self)).
    pub fn eval<T: Float>(&self, x1: T, x2: T) -> T {
        let w1 = weights(&self.x1, x1, self.extrapolation);
        let w2 = weights(&self.x2, x2, self.extrapolation);
        let sum = w1
            .iter()
            .zip(&self.values)
            .fold(T::zero(), |acc, (&w, row)| acc + w * dot(&w2, row));
        defined_or_nan(&[x1, x2], self.extrapolation, sum)
    }

    /// The grid of the first axis (rows).
    pub const fn grid1(&self) -> &[f64; N1] {
        &self.x1
    }

    /// The grid of the second axis (columns).
    pub const fn grid2(&self) -> &[f64; N2] {
        &self.x2
    }

    /// The values, one row per first-axis point.
    pub const fn values(&self) -> &[[f64; N2]; N1] {
        &self.values
    }

    /// The extrapolation mode.
    pub const fn extrapolation(&self) -> Extrapolation {
        self.extrapolation
    }
}

/// A three-dimensional table: `values[i][j][k]` at `(x1[i], x2[j], x3[k])`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Table3<const N1: usize, const N2: usize, const N3: usize> {
    x1: [f64; N1],
    x2: [f64; N2],
    x3: [f64; N3],
    values: [[[f64; N3]; N2]; N1],
    extrapolation: Extrapolation,
}

impl<const N1: usize, const N2: usize, const N3: usize> Table3<N1, N2, N3> {
    /// A table of `values[i][j][k]` at `(x1[i], x2[j], x3[k])`, clamped
    /// outside the grid.
    ///
    /// # Errors
    /// As [`Table1::new`], for any axis.
    pub fn new(
        x1: [f64; N1],
        x2: [f64; N2],
        x3: [f64; N3],
        values: [[[f64; N3]; N2]; N1],
    ) -> Result<Self, TableError> {
        check_grid(0, &x1)?;
        check_grid(1, &x2)?;
        check_grid(2, &x3)?;
        for (i, plane) in values.iter().enumerate() {
            for (j, row) in plane.iter().enumerate() {
                check_values((i * N2 + j) * N3, row)?;
            }
        }
        Ok(Self {
            x1,
            x2,
            x3,
            values,
            extrapolation: Extrapolation::Clamp,
        })
    }

    /// The same table with another extrapolation mode.
    #[must_use]
    pub const fn with_extrapolation(self, extrapolation: Extrapolation) -> Self {
        Self {
            extrapolation,
            ..self
        }
    }

    /// The value at `(x1, x2, x3)`, interpolated trilinearly (see the
    /// [module docs](self)).
    pub fn eval<T: Float>(&self, x1: T, x2: T, x3: T) -> T {
        let w1 = weights(&self.x1, x1, self.extrapolation);
        let w2 = weights(&self.x2, x2, self.extrapolation);
        let w3 = weights(&self.x3, x3, self.extrapolation);
        let sum = w1
            .iter()
            .zip(&self.values)
            .fold(T::zero(), |acc, (&wi, plane)| {
                let inner = w2
                    .iter()
                    .zip(plane)
                    .fold(T::zero(), |acc, (&wj, row)| acc + wj * dot(&w3, row));
                acc + wi * inner
            });
        defined_or_nan(&[x1, x2, x3], self.extrapolation, sum)
    }

    /// The grid of the first axis.
    pub const fn grid1(&self) -> &[f64; N1] {
        &self.x1
    }

    /// The grid of the second axis.
    pub const fn grid2(&self) -> &[f64; N2] {
        &self.x2
    }

    /// The grid of the third axis.
    pub const fn grid3(&self) -> &[f64; N3] {
        &self.x3
    }

    /// The values, indexed `[i][j][k]` for `(x1[i], x2[j], x3[k])`.
    pub const fn values(&self) -> &[[[f64; N3]; N2]; N1] {
        &self.values
    }

    /// The extrapolation mode.
    pub const fn extrapolation(&self) -> Extrapolation {
        self.extrapolation
    }
}

/// Checks that `grid` has at least two finite, strictly increasing points
/// whose neighboring differences are finite.
fn check_grid(axis: usize, grid: &[f64]) -> Result<(), TableError> {
    if grid.len() < 2 {
        return Err(TableError::TooFewPoints {
            axis,
            got: grid.len(),
        });
    }
    if let Some(index) = grid.iter().position(|g| !g.is_finite()) {
        return Err(TableError::NonFiniteGrid { axis, index });
    }
    if let Some(before) = grid
        .windows(2)
        .position(|pair| !matches!(*pair, [a, b] if a < b))
    {
        return Err(TableError::NotIncreasing {
            axis,
            index: before + 1,
        });
    }
    grid.windows(2)
        .position(|pair| !matches!(*pair, [a, b] if (b - a).is_finite()))
        .map_or(Ok(()), |before| {
            Err(TableError::SpanOverflow {
                axis,
                index: before + 1,
            })
        })
}

/// Checks that every value is finite; `offset` is the row-major index of
/// `values[0]` in the whole table.
fn check_values(offset: usize, values: &[f64]) -> Result<(), TableError> {
    values
        .iter()
        .position(|v| !v.is_finite())
        .map_or(Ok(()), |i| {
            Err(TableError::NonFiniteValue { index: offset + i })
        })
}

/// The linear-interpolation weight of each grid point at `x` (see the
/// module docs). The grid has at least two strictly increasing points.
fn weights<T: Float, const N: usize>(
    grid: &[f64; N],
    x: T,
    extrapolation: Extrapolation,
) -> [T; N] {
    let mut w = [T::zero(); N];
    let (Some(&first), Some(&last)) = (grid.first(), grid.last()) else {
        return w;
    };
    let x = match extrapolation {
        Extrapolation::Clamp => clamp(x, T::from(first), T::from(last)),
        Extrapolation::Linear => x,
    };
    let last_cell = N.saturating_sub(2);
    for (j, pair) in grid.windows(2).enumerate() {
        let &[lo, hi] = pair else { continue };
        // The first and last cells also take everything beyond them, which
        // only linear extrapolation can reach. A query exactly on an inner
        // grid point falls in the cell to its right, where `t = 0`.
        let above = if j == 0 { T::one() } else { ge(x, T::from(lo)) };
        let below = if j == last_cell {
            T::one()
        } else {
            lt(x, T::from(hi))
        };
        let inside = above * below;
        let t = (x - lo) / (hi - lo);
        if let Some(wj) = w.get_mut(j) {
            *wj += inside * (T::one() - t);
        }
        if let Some(wk) = w.get_mut(j + 1) {
            *wk += inside * t;
        }
    }
    w
}

/// `Σ w[i] · v[i]`.
fn dot<T: Float, const N: usize>(w: &[T; N], v: &[f64; N]) -> T {
    w.iter()
        .zip(v)
        .fold(T::zero(), |acc, (&wi, &vi)| acc + wi * vi)
}

/// `value` where every coordinate has a defined lookup, else NaN.
///
/// A NaN coordinate has none in either mode, nor has an infinite one when
/// extrapolating linearly. Deciding it with a comparison keeps the lanes
/// equal: a trace folds `x != x` to false and `0 · x` to zero, so neither
/// would carry a NaN through it.
fn defined_or_nan<T: Float>(coordinates: &[T], extrapolation: Extrapolation, value: T) -> T {
    let inf = T::from(f64::INFINITY);
    let defined = coordinates.iter().fold(T::one(), |acc, &x| {
        let ok = match extrapolation {
            Extrapolation::Clamp => le(x, inf),
            Extrapolation::Linear => lt(x.abs(), inf),
        };
        and(acc, ok)
    });
    if_else(defined, value, T::from(f64::NAN))
}
