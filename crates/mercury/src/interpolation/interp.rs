//! Gridded N-D interpolation over [`Scalar`]: one table, the same answer
//! natively and traced.
//!
//! An [`Interpolator`] is built once from strictly increasing grids and a
//! table of values. [`Interpolator::eval`] then works in generic model code:
//!
//! - **`f64`** finds the cell by binary search and touches only the `2^N`
//!   corners of that cell. It never calls CasADi.
//! - **[`Sym`](crate::Sym)** builds the same arithmetic as a branch-free SX
//!   expression: per-dimension cell selection with comparisons and
//!   [`if_else`], then a contraction over the whole table.
//!   The graph grows with the table size, so traced lookups suit tables of
//!   up to a few thousand entries.
//!
//! Both lanes choose cells with the same comparisons and combine values in
//! the same order, so they agree to the last bit, including outside the
//! grid and on grid lines. A NaN coordinate gives NaN, as does an infinite
//! one under [`Extrapolation::Linear`]; under the other modes an infinite
//! coordinate is outside the grid like any other.
//!
//! ```
//! use mercury::interp::{Extrapolation, Interpolator, Method};
//!
//! // f(x, y) = x + 10 y on a 3 × 2 grid; values run fastest along x.
//! let table = Interpolator::new(
//!     vec![vec![0.0, 1.0, 2.0], vec![0.0, 1.0]],
//!     vec![0.0, 1.0, 2.0, 10.0, 11.0, 12.0],
//!     Method::Linear,
//! )?
//! .with_extrapolation(Extrapolation::Linear)?;
//! assert!((table.eval(&[1.5, 0.25])? - 4.0).abs() < 1e-12);
//! assert!((table.eval(&[3.0, 2.0])? - 23.0).abs() < 1e-12); // extrapolated
//! # Ok::<(), mercury::Error>(())
//! ```

use crate::dense::Lu;
use crate::error::expect_len;
use crate::scalar::{Lane, recast, recast_all};
use crate::{Error, Result, Scalar, and, ge, gt, if_else, le, lt, or};

/// How values between grid points are computed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    /// Multilinear: linear along each dimension within the enclosing cell.
    Linear,
    /// The value at the nearest grid point, chosen per dimension; a query
    /// exactly halfway between two points takes the upper one. Piecewise
    /// constant, so its derivative is zero.
    Nearest,
    /// Cubic Hermite with Catmull-Rom slopes, as Metis: central differences
    /// `(y[i+1] - y[i-1]) / (x[i+1] - x[i-1])` inside, one-sided at the
    /// ends; per dimension, tensor-product in N. Continuously
    /// differentiable, local (each value depends on four table points per
    /// dimension), and monotone on monotone data whose consecutive secant
    /// slopes differ by at most a factor of 5 on a uniform grid.
    Hermite,
    /// The cubic B-spline through every table value with not-a-knot end
    /// conditions (CasADi's `bspline` interpolant), tensor-product in N
    /// dimensions: twice continuously differentiable, so suited to
    /// optimization, and exact for cubic data. Needs at least 4 points per
    /// dimension.
    BSpline,
}

/// What a query outside the grid returns.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Extrapolation {
    /// Each coordinate is clamped to its grid's range first (the default).
    Clamp,
    /// The boundary cell's multilinear function is continued outward along
    /// every dimension. In one dimension this continues the end segment's
    /// slope; in N dimensions it is exact for multilinear data. Only for
    /// [`Method::Linear`].
    Linear,
    /// Any coordinate outside its grid's range gives this value.
    Fill(f64),
}

/// A gridded table with an interpolation method, an extrapolation mode and
/// optional output bounds.
#[derive(Clone, Debug, PartialEq)]
pub struct Interpolator {
    grids: Vec<Vec<f64>>,
    values: Vec<f64>,
    method: Method,
    extrapolation: Extrapolation,
    lower: Option<f64>,
    upper: Option<f64>,
    /// [`Method::BSpline`]'s knot vector per dimension and coefficient table
    /// (column-major like `values`); empty otherwise.
    knots: Vec<Vec<f64>>,
    coefficients: Vec<f64>,
}

impl Interpolator {
    /// Builds a table over `grids`, one strictly increasing grid per
    /// dimension, with `values` in column-major (Fortran) order: the index
    /// along the first dimension varies fastest, as in CasADi and Metis.
    /// Extrapolation starts as [`Extrapolation::Clamp`] with no bounds.
    ///
    /// # Errors
    /// [`Error::Invalid`] if there are no grids, a grid has fewer than two
    /// points (four for [`Method::BSpline`]), is not strictly increasing or
    /// is not finite, or a value is not finite. [`Error::Shape`] if `values.len()` is not the product of
    /// the grid sizes.
    pub fn new(grids: Vec<Vec<f64>>, values: Vec<f64>, method: Method) -> Result<Self> {
        if grids.is_empty() {
            return Err(Error::Invalid(
                "Interpolator: need at least one grid".to_owned(),
            ));
        }
        for (d, grid) in grids.iter().enumerate() {
            if grid.len() < 2 {
                return Err(Error::Invalid(format!(
                    "Interpolator: grid {d} needs at least 2 points, got {}",
                    grid.len()
                )));
            }
            if grid.iter().any(|g| !g.is_finite()) {
                return Err(Error::Invalid(format!(
                    "Interpolator: grid {d} is not finite"
                )));
            }
            if grid.windows(2).any(|pair| pair[0] >= pair[1]) {
                return Err(Error::Invalid(format!(
                    "Interpolator: grid {d} is not strictly increasing"
                )));
            }
        }
        let size = grids.iter().map(Vec::len).product();
        expect_len(|| "Interpolator values".to_owned(), size, values.len())?;
        if values.iter().any(|v| !v.is_finite()) {
            return Err(Error::Invalid(
                "Interpolator: values must be finite".to_owned(),
            ));
        }
        let (knots, coefficients) = if method == Method::BSpline {
            if let Some(d) = grids.iter().position(|g| g.len() < 4) {
                return Err(Error::Invalid(format!(
                    "Interpolator: Method::BSpline needs at least 4 points per grid, grid {d} has {}",
                    grids[d].len()
                )));
            }
            let knots: Vec<Vec<f64>> = grids.iter().map(|g| not_a_knot(g)).collect();
            let coefficients = fit_bspline(&grids, &knots, &values)?;
            (knots, coefficients)
        } else {
            (Vec::new(), Vec::new())
        };
        Ok(Self {
            grids,
            values,
            method,
            extrapolation: Extrapolation::Clamp,
            lower: None,
            upper: None,
            knots,
            coefficients,
        })
    }

    /// The table the weights contract: the values, or the B-spline
    /// coefficients.
    fn table(&self) -> &[f64] {
        if self.method == Method::BSpline {
            &self.coefficients
        } else {
            &self.values
        }
    }

    /// Sets what queries outside the grid return.
    ///
    /// # Errors
    /// [`Error::Invalid`] for [`Extrapolation::Linear`] with a method other
    /// than [`Method::Linear`].
    pub fn with_extrapolation(mut self, extrapolation: Extrapolation) -> Result<Self> {
        if extrapolation == Extrapolation::Linear && self.method != Method::Linear {
            return Err(Error::Invalid(
                "Interpolator: linear extrapolation needs Method::Linear".to_owned(),
            ));
        }
        self.extrapolation = extrapolation;
        Ok(self)
    }

    /// Limits interpolated and extrapolated results to `[lower, upper]`;
    /// `None` leaves that side open. A [`Extrapolation::Fill`] value is
    /// returned as given. A NaN result stays NaN.
    ///
    /// # Errors
    /// [`Error::Invalid`] if a bound is NaN or `lower > upper`.
    pub fn with_output_bounds(mut self, lower: Option<f64>, upper: Option<f64>) -> Result<Self> {
        if lower.is_some_and(f64::is_nan) || upper.is_some_and(f64::is_nan) {
            return Err(Error::Invalid(
                "Interpolator: output bounds must not be NaN".to_owned(),
            ));
        }
        if let (Some(lo), Some(hi)) = (lower, upper)
            && lo > hi
        {
            return Err(Error::Invalid(format!(
                "Interpolator: lower bound {lo} exceeds upper bound {hi}"
            )));
        }
        self.lower = lower;
        self.upper = upper;
        Ok(self)
    }

    /// Number of dimensions.
    pub const fn dims(&self) -> usize {
        self.grids.len()
    }

    /// The grid of each dimension.
    pub fn grids(&self) -> &[Vec<f64>] {
        &self.grids
    }

    /// The table, column-major.
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// The interpolation method.
    pub const fn method(&self) -> Method {
        self.method
    }

    /// The extrapolation mode.
    pub const fn extrapolation(&self) -> Extrapolation {
        self.extrapolation
    }

    /// Interpolates at the point `x`, one coordinate per dimension.
    ///
    /// # Errors
    /// [`Error::Shape`] if `x.len() != self.dims()`; [`Error::Invalid`] for
    /// a `T` other than `f64` and [`Sym`](crate::Sym).
    pub fn eval<T: Scalar>(&self, x: &[T]) -> Result<T> {
        expect_len(|| "Interpolator query".to_owned(), self.dims(), x.len())?;
        Ok(match Lane::of::<T>("Interpolator::eval")? {
            Lane::Native => recast(self.eval_native(&recast_all(x))),
            Lane::Traced => self.eval_dense(x),
        })
    }

    /// A table over `grids` whose values are supplied at each evaluation
    /// by [`eval_with_values`](Self::eval_with_values), so they can be
    /// symbolic inputs an optimizer fits or designs. Its own values are
    /// zeros.
    ///
    /// # Errors
    /// As [`new`](Self::new).
    pub fn parametric(grids: Vec<Vec<f64>>, method: Method) -> Result<Self> {
        let size = grids.iter().map(Vec::len).product();
        Self::new(grids, vec![0.0; size], method)
    }

    /// Interpolates at `x` with `values` (column-major, as in
    /// [`new`](Self::new)) in place of the table's own, keeping its grids,
    /// method, extrapolation and bounds.
    ///
    /// With `f64` the table is rebuilt over `values` and evaluated
    /// natively. With [`Sym`](crate::Sym) the result is linear in the
    /// values (for every method: B-spline coefficients are linear in them
    /// too), so derivatives with respect to the values are exact weights.
    ///
    /// ```
    /// use mercury::interp::{Interpolator, Method};
    /// use mercury::Function;
    ///
    /// let table = Interpolator::parametric(vec![vec![0.0, 1.0, 2.0]], Method::Linear)?;
    /// let f = Function::trace("f", &[("v", 3), ("x", 1)], &["y"], |a| {
    ///     vec![vec![table.eval_with_values(&a[0], &a[1]).unwrap()]]
    /// })?;
    /// // d y / d v at x = 0.5 is the linear weights (0.5, 0.5, 0).
    /// let jac = f.jacobian(0, 0)?.eval(&[&[1.0, 2.0, 4.0], &[0.5]])?.remove(0);
    /// assert_eq!(jac.as_slice(), &[0.5, 0.5, 0.0]);
    /// # Ok::<(), mercury::Error>(())
    /// ```
    ///
    /// # Errors
    /// [`Error::Shape`] for the wrong number of values or coordinates;
    /// with `f64`, as [`new`](Self::new) for non-finite values;
    /// [`Error::Invalid`] for a `T` other than `f64` and
    /// [`Sym`](crate::Sym).
    pub fn eval_with_values<T: Scalar>(&self, values: &[T], x: &[T]) -> Result<T> {
        expect_len(
            || "Interpolator values".to_owned(),
            self.values.len(),
            values.len(),
        )?;
        expect_len(|| "Interpolator query".to_owned(), self.dims(), x.len())?;
        match Lane::of::<T>("Interpolator::eval_with_values")? {
            Lane::Native => Ok(recast(
                self.eval_native_with(&recast_all(values), &recast_all(x))?,
            )),
            Lane::Traced => self.eval_dense_with(values, x),
        }
    }

    /// The `f64` lane: binary search, then the cell's `2^N` corners.
    pub(crate) fn eval_native(&self, x: &[f64]) -> f64 {
        let mut cells: Vec<(usize, Vec<f64>, usize)> = Vec::with_capacity(self.dims());
        for (d, (grid, &xd)) in self.grids.iter().zip(x).enumerate() {
            let q = self.query(grid, xd);
            cells.push(match self.method {
                Method::Linear => {
                    // Cell j = #{k in 1..=n-2 : g_k <= q}, as the traced lane.
                    let j = grid[1..grid.len() - 1].partition_point(|&g| g <= q);
                    let t = (q - grid[j]) / (grid[j + 1] - grid[j]);
                    (j, vec![1.0 - t, t], 2)
                }
                Method::Nearest => (nearest(grid, q), vec![1.0], 1),
                Method::Hermite => {
                    let j = grid[1..grid.len() - 1].partition_point(|&g| g <= q);
                    let terms = hermite_terms(grid, j, q);
                    let start = terms.iter().map(|&(k, _)| k).min().unwrap_or(j);
                    let end = terms.iter().map(|&(k, _)| k).max().unwrap_or(j);
                    let mut w = vec![0.0; end - start + 1];
                    for (k, term) in terms {
                        w[k - start] += term;
                    }
                    (start, w, end - start + 1)
                }
                Method::BSpline => {
                    // The traced lane's weights; at most 4 consecutive are
                    // nonzero, and skipping exact zeros changes no sum.
                    let w = bspline_weights(&self.knots[d], q);
                    let j = w.iter().position(|&v| v != 0.0).unwrap_or(0);
                    let width = 4.min(w.len() - j);
                    (j, w[j..j + width].to_vec(), width)
                }
            });
        }
        // Contract dimension by dimension over the active block, in the
        // same order as the traced lane's contraction over the full table.
        let mut stride = 1;
        let mut offsets = vec![0_usize];
        for (grid, &(j, _, width)) in self.grids.iter().zip(&cells) {
            offsets = (0..width)
                .flat_map(|i| offsets.iter().map(move |o| o + (j + i) * stride))
                .collect();
            stride *= grid.len();
        }
        let table = self.table();
        let mut block: Vec<f64> = offsets.iter().map(|&o| table[o]).collect();
        for (_, weights, width) in &cells {
            let width = *width;
            let rest = block.len() / width;
            block = (0..rest)
                .map(|s| {
                    (0..width)
                        .map(|i| weights[i] * block[s * width + i])
                        .fold(0.0, |acc, term| acc + term)
                })
                .collect();
        }
        self.finish(x, block[0])
    }

    /// The traced lane, written over [`Scalar`] without value branches; with
    /// `f64` it is a slow reference for the native lane.
    pub(crate) fn eval_dense<T: Scalar>(&self, x: &[T]) -> T {
        let table: Vec<T> = self.table().iter().map(|&v| T::from(v)).collect();
        let value = self.contract(table, x, |_, w| Ok(w));
        self.finish(x, value.unwrap_or_else(|_| T::from(f64::NAN)))
    }

    /// The weights of dimension `d` on its grid points (or B-spline
    /// coefficients) at the query `q`.
    fn weights<T: Scalar>(&self, d: usize, q: T) -> Vec<T> {
        let grid = &self.grids[d];
        match self.method {
            Method::Linear => linear_weights(grid, q),
            Method::Nearest => nearest_weights(grid, q),
            Method::Hermite => hermite_weights(grid, q),
            Method::BSpline => bspline_weights(&self.knots[d], q),
        }
    }

    /// Contracts `table` dimension by dimension with each dimension's
    /// weights, after `adjust` maps them.
    fn contract<T: Scalar>(
        &self,
        mut table: Vec<T>,
        x: &[T],
        adjust: impl Fn(usize, Vec<T>) -> Result<Vec<T>>,
    ) -> Result<T> {
        let zero = T::from(0.0);
        for (d, (grid, &xd)) in self.grids.iter().zip(x).enumerate() {
            let q = self.query(grid, xd);
            let weights = adjust(d, self.weights(d, q))?;
            let n = grid.len();
            table = table
                .chunks(n)
                .map(|slice| {
                    slice
                        .iter()
                        .zip(&weights)
                        .fold(zero, |acc, (&v, &w)| acc + w * v)
                })
                .collect();
            // The contracted dimension was the fastest; the next one is now.
        }
        Ok(table[0])
    }

    /// The `f64` lane of [`eval_with_values`](Self::eval_with_values): the
    /// same table built over `values`, evaluated natively.
    pub(crate) fn eval_native_with(&self, values: &[f64], x: &[f64]) -> Result<f64> {
        let mut table = Self::new(self.grids.clone(), values.to_vec(), self.method)?;
        table.extrapolation = self.extrapolation;
        table.lower = self.lower;
        table.upper = self.upper;
        Ok(table.eval_native(x))
    }

    /// The traced lane of [`eval_with_values`](Self::eval_with_values):
    /// weights on the values themselves. For [`Method::BSpline`] those are
    /// the basis weights mapped through the inverse collocation matrix,
    /// since the coefficients are linear in the values.
    pub(crate) fn eval_dense_with<T: Scalar>(&self, values: &[T], x: &[T]) -> Result<T> {
        let value = self.contract(values.to_vec(), x, |d, w| {
            if self.method != Method::BSpline {
                return Ok(w);
            }
            let n = self.grids[d].len();
            let lu = collocation_lu(&self.grids[d], &self.knots[d], d)?;
            // Column i of A⁻¹ is A⁻¹ eᵢ; the weight on value i is Σₖ wₖ A⁻¹ₖᵢ.
            (0..n)
                .map(|i| {
                    let mut unit = vec![0.0; n];
                    unit[i] = 1.0;
                    let column = lu.solve(&unit).ok_or_else(|| {
                        Error::Invalid(format!(
                            "Interpolator: B-spline collocation on grid {d} is singular"
                        ))
                    })?;
                    Ok(w.iter()
                        .zip(&column)
                        .fold(T::from(0.0), |acc, (&wk, &ck)| acc + wk * ck))
                })
                .collect()
        })?;
        Ok(self.finish(x, value))
    }

    /// The coordinate the interpolation uses: clamped unless extrapolating
    /// linearly. Clamping by comparison keeps NaN as NaN.
    fn query<T: Scalar>(&self, grid: &[f64], x: T) -> T {
        if self.extrapolation == Extrapolation::Linear {
            return x;
        }
        let (lo, hi) = (T::from(grid[0]), T::from(grid[grid.len() - 1]));
        if_else(lt(x, lo), lo, if_else(gt(x, hi), hi, x))
    }

    /// NaN for undefined queries, then output bounds, then the fill value
    /// outside the grid.
    fn finish<T: Scalar>(&self, x: &[T], mut value: T) -> T {
        // A NaN coordinate, or an infinite one when extrapolating linearly,
        // has no defined value. Deciding it explicitly keeps the lanes
        // equal: otherwise `inf · 0` is NaN natively but folded away when a
        // table entry is a constant zero in the graph.
        let inf = T::from(f64::INFINITY);
        let defined = x.iter().fold(T::from(1.0), |acc, &xd| {
            let ok = if self.extrapolation == Extrapolation::Linear {
                lt(xd.abs(), inf)
            } else {
                le(xd, inf)
            };
            and(acc, ok)
        });
        value = if_else(defined, value, T::from(f64::NAN));
        if let Some(lo) = self.lower {
            let lo = T::from(lo);
            value = if_else(lt(value, lo), lo, value);
        }
        if let Some(hi) = self.upper {
            let hi = T::from(hi);
            value = if_else(gt(value, hi), hi, value);
        }
        if let Extrapolation::Fill(fill) = self.extrapolation {
            let outside = self
                .grids
                .iter()
                .zip(x)
                .fold(T::from(0.0), |acc, (grid, &xd)| {
                    let below = lt(xd, T::from(grid[0]));
                    let above = gt(xd, T::from(grid[grid.len() - 1]));
                    or(acc, or(below, above))
                });
            value = if_else(outside, T::from(fill), value);
        }
        value
    }
}

/// Index of the nearest grid point: the number of midpoints at or below
/// `q`.
fn nearest(grid: &[f64], q: f64) -> usize {
    grid.windows(2)
        .take_while(|pair| 0.5 * (pair[0] + pair[1]) <= q)
        .count()
}

/// Weights on every grid point for linear interpolation at `q`: `1 - t` and
/// `t` on the cell's ends, zero elsewhere. Cell `j` is selected by
/// `step_j - step_{j+1}`, where `step_k = (q >= g_k)` for interior points.
fn linear_weights<T: Scalar>(grid: &[f64], q: T) -> Vec<T> {
    let n = grid.len();
    let zero = T::from(0.0);
    let one = T::from(1.0);
    // step[k] for k = 0..n-1: 1 at k = 0, (q >= g_k) inside, 0 at k = n-1.
    let step: Vec<T> = (0..n)
        .map(|k| match k {
            0 => one,
            k if k == n - 1 => zero,
            k => ge(q, T::from(grid[k])),
        })
        .collect();
    let mut weights = vec![zero; n];
    for j in 0..n - 1 {
        let in_cell = step[j] - step[j + 1];
        let t = (q - grid[j]) / (grid[j + 1] - grid[j]);
        weights[j] += if_else(in_cell, one - t, zero);
        weights[j + 1] = if_else(in_cell, t, zero);
    }
    weights
}

/// The Catmull-Rom slope at grid point `i` as `(point, coefficient)`
/// pairs: `m_i = Σ c y_point`.
fn catmull_rom_slope(grid: &[f64], i: usize) -> [(usize, f64); 2] {
    let n = grid.len();
    let (lo, hi) = if i == 0 {
        (0, 1)
    } else if i == n - 1 {
        (n - 2, n - 1)
    } else {
        (i - 1, i + 1)
    };
    let inv = 1.0 / (grid[hi] - grid[lo]);
    [(hi, inv), (lo, -inv)]
}

/// The Hermite contributions `(point, weight)` of cell `j` at `q`, in a
/// fixed order both lanes accumulate in.
fn hermite_terms<T: Scalar>(grid: &[f64], j: usize, q: T) -> Vec<(usize, T)> {
    let h = grid[j + 1] - grid[j];
    let t = (q - grid[j]) / h;
    let (t2, one) = (t * t, T::from(1.0));
    let t3 = t2 * t;
    let h00 = t3 * 2.0 - t2 * 3.0 + one;
    let h10 = t3 - t2 * 2.0 + t;
    let h01 = t2 * 3.0 - t3 * 2.0;
    let h11 = t3 - t2;
    let mut terms = vec![(j, h00), (j + 1, h01)];
    for (k, c) in catmull_rom_slope(grid, j) {
        terms.push((k, h10 * (c * h)));
    }
    for (k, c) in catmull_rom_slope(grid, j + 1) {
        terms.push((k, h11 * (c * h)));
    }
    terms
}

/// Hermite weights on every grid point: each cell's terms, kept only in
/// the cell holding `q` (selected as in [`linear_weights`]).
fn hermite_weights<T: Scalar>(grid: &[f64], q: T) -> Vec<T> {
    let n = grid.len();
    let zero = T::from(0.0);
    let one = T::from(1.0);
    let step: Vec<T> = (0..n)
        .map(|k| match k {
            0 => one,
            k if k == n - 1 => zero,
            k => ge(q, T::from(grid[k])),
        })
        .collect();
    let mut weights = vec![zero; n];
    for j in 0..n - 1 {
        let in_cell = step[j] - step[j + 1];
        for (k, term) in hermite_terms(grid, j, q) {
            weights[k] += if_else(in_cell, term, zero);
        }
    }
    weights
}

/// One-hot weights on the nearest grid point, by the same midpoint rule as
/// [`nearest`].
fn nearest_weights<T: Scalar>(grid: &[f64], q: T) -> Vec<T> {
    let n = grid.len();
    let at_or_above: Vec<T> = (0..=n)
        .map(|k| match k {
            0 => T::from(1.0),
            k if k == n => T::from(0.0),
            k => ge(q, T::from(0.5 * (grid[k - 1] + grid[k]))),
        })
        .collect();
    (0..n)
        .map(|i| at_or_above[i] - at_or_above[i + 1])
        .collect()
}

/// The cubic not-a-knot knot vector on `grid` (at least 4 points): the
/// ends four times, then the interior points except the first and last.
fn not_a_knot(grid: &[f64]) -> Vec<f64> {
    let n = grid.len();
    let mut knots = vec![grid[0]; 4];
    knots.extend_from_slice(&grid[2..n - 2]);
    knots.extend([grid[n - 1]; 4]);
    knots
}

/// Every cubic B-spline basis function on `knots` at `q`, by the Cox-de
/// Boor recursion from interval indicators, without value branches. The
/// last interval is closed so the right end of the grid is covered.
fn bspline_weights<T: Scalar>(knots: &[f64], q: T) -> Vec<T> {
    let zero = T::from(0.0);
    let m = knots.len();
    // The last nonempty interval, [t_{n-1}, t_n] for n = m - 4 functions.
    let last = m - 5;
    let mut basis: Vec<T> = (0..m - 1)
        .map(|i| {
            if knots[i] >= knots[i + 1] {
                zero
            } else if i == last {
                ge(q, T::from(knots[i])) - gt(q, T::from(knots[i + 1]))
            } else {
                ge(q, T::from(knots[i])) - ge(q, T::from(knots[i + 1]))
            }
        })
        .collect();
    for p in 1..=3 {
        basis = (0..m - 1 - p)
            .map(|i| {
                let mut b = zero;
                let left = knots[i + p] - knots[i];
                if left > 0.0 {
                    b += (q - knots[i]) / left * basis[i];
                }
                let right = knots[i + p + 1] - knots[i + 1];
                if right > 0.0 {
                    b += (T::from(knots[i + p + 1]) - q) / right * basis[i + 1];
                }
                b
            })
            .collect();
    }
    basis
}

/// The LU factors of the collocation matrix `A[i][k] = B_k(grid[i])` of
/// dimension `d`.
fn collocation_lu(grid: &[f64], knots: &[f64], d: usize) -> Result<Lu> {
    let n = grid.len();
    let rows: Vec<Vec<f64>> = grid.iter().map(|&g| bspline_weights(knots, g)).collect();
    let collocation: Vec<f64> = (0..n)
        .flat_map(|k| rows.iter().map(move |row| row[k]))
        .collect();
    Lu::new(collocation, n).ok_or_else(|| {
        Error::Invalid(format!(
            "Interpolator: B-spline collocation on grid {d} is singular"
        ))
    })
}

/// The coefficients of the tensor-product spline through `values`: one
/// collocation solve per dimension, applied to every fiber along it.
fn fit_bspline(grids: &[Vec<f64>], knots: &[Vec<f64>], values: &[f64]) -> Result<Vec<f64>> {
    let mut coefficients = values.to_vec();
    let mut stride = 1;
    for (d, (grid, knots)) in grids.iter().zip(knots).enumerate() {
        let n = grid.len();
        // Column k holds basis function k at every grid point.
        let lu = collocation_lu(grid, knots, d)?;
        let block = stride * n;
        for start in (0..coefficients.len()).step_by(block) {
            for offset in 0..stride {
                let fiber: Vec<f64> = (0..n)
                    .map(|i| coefficients[start + offset + i * stride])
                    .collect();
                let solved = lu.solve(&fiber).ok_or_else(|| {
                    Error::Invalid("Interpolator: B-spline coefficients are not finite".to_owned())
                })?;
                for (i, c) in solved.into_iter().enumerate() {
                    coefficients[start + offset + i * stride] = c;
                }
            }
        }
        stride = block;
    }
    Ok(coefficients)
}

/// Interpolates `points`, each with one coordinate per dimension, in the
/// table `values` over `grids` (column-major, as [`Interpolator::new`]).
///
/// # Errors
/// As [`Interpolator::new`] and [`Interpolator::with_extrapolation`];
/// [`Error::Shape`] if a point has the wrong number of coordinates. Nothing
/// is returned for any point if one fails.
pub fn interpn<T: Scalar>(
    grids: Vec<Vec<f64>>,
    values: Vec<f64>,
    points: &[&[T]],
    method: Method,
    extrapolation: Extrapolation,
) -> Result<Vec<T>> {
    let table = Interpolator::new(grids, values, method)?.with_extrapolation(extrapolation)?;
    points.iter().map(|p| table.eval(p)).collect()
}
