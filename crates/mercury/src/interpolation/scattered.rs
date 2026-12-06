//! Scattered-data interpolation with radial basis functions (RBF).
//!
//! [`Rbf::fit`] solves for the weights of
//!
//! ```text
//! s(x) = Σᵢ wᵢ φ(‖x − pᵢ‖) + c₀ + Σ_d c_d x_d
//! ```
//!
//! through the data points `pᵢ` numerically, once, in setup code. The fitted
//! [`Rbf`] then evaluates directly in generic model code with
//! [`Rbf::eval`], natively and traced, or resamples onto a regular grid
//! with [`Rbf::resample`] to give a gridded [`Interpolator`] whose cost no
//! longer grows with the number of data points.
//!
//! The affine tail `c₀ + Σ c_d x_d`, with the usual side conditions
//! `Σ wᵢ = 0` and `Σ wᵢ pᵢ = 0`, makes the fit unique for every kernel here
//! and reproduces affine data exactly. Fitting therefore needs at least
//! `dims + 1` points that do not all lie on one hyperplane.
//!
//! ```
//! use mercury::interp::Method;
//! use mercury::scattered::{Kernel, Rbf};
//!
//! // z = x² + y on five scattered points.
//! let points = [[0.0, 0.0], [1.0, 0.2], [0.3, 1.0], [0.9, 0.8], [0.5, 0.4]];
//! let values: Vec<f64> = points.iter().map(|p| p[0] * p[0] + p[1]).collect();
//! let rows: Vec<&[f64]> = points.iter().map(|p| p.as_slice()).collect();
//! let rbf = Rbf::fit(&rows, &values, Kernel::ThinPlateSpline)?;
//! assert!((rbf.eval(&[0.9, 0.8])? - values[3]).abs() < 1e-12); // exact at the data
//!
//! let grid = rbf.resample_uniform(21, Method::Linear)?;
//! assert!(grid.reconstruction_error < 1e-2);
//! # Ok::<(), mercury::Error>(())
//! ```

use crate::dense::lu_solve;
use crate::error::expect_len;
use crate::interp::{Interpolator, Method};
use crate::scalar::count;
use crate::{Error, Real, Result, Scalar, gt, if_else};

/// The radial function `φ(r)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kernel {
    /// `r² ln r` (`0` at `r = 0`): smooth, no shape parameter, a good default.
    ThinPlateSpline,
    /// `sqrt(1 + (ε r)²)` with shape parameter `epsilon`.
    Multiquadric {
        /// Shape parameter `ε > 0`; larger is more localized.
        epsilon: f64,
    },
    /// `exp(-(ε r)²)` with shape parameter `epsilon`: localized influence.
    Gaussian {
        /// Shape parameter `ε > 0`; larger is more localized.
        epsilon: f64,
    },
    /// `r`: a piecewise-linear-looking surface. Not differentiable at the
    /// data points themselves, where its traced derivative is NaN.
    Linear,
    /// `r³`.
    Cubic,
}

impl Kernel {
    fn validate(self) -> Result<Self> {
        match self {
            Self::Multiquadric { epsilon } | Self::Gaussian { epsilon }
                if !(epsilon.is_finite() && epsilon > 0.0) =>
            {
                Err(Error::Invalid(format!(
                    "Rbf: kernel shape parameter must be finite and positive, got {epsilon}"
                )))
            }
            _ => Ok(self),
        }
    }

    /// `φ` as a function of the squared distance `s = r²`, written so its
    /// derivative is finite at `s = 0` for every kernel except
    /// [`Kernel::Linear`].
    fn phi<T: Scalar>(self, s: T) -> T {
        match self {
            // r² ln r = s ln(s) / 2. Both arms of if_else are computed, so
            // the logarithm's argument is kept positive.
            Self::ThinPlateSpline => {
                let log = s.max(T::from(f64::MIN_POSITIVE)).ln();
                if_else(gt(s, T::from(0.0)), s * log * 0.5, T::from(0.0))
            }
            Self::Multiquadric { epsilon } => (s * (epsilon * epsilon) + 1.0).sqrt(),
            Self::Gaussian { epsilon } => (-(s * (epsilon * epsilon))).exp(),
            Self::Linear => s.sqrt(),
            Self::Cubic => s.powf(T::from(1.5)),
        }
    }
}

/// A radial basis function fit to scattered data.
#[derive(Clone, Debug, PartialEq)]
pub struct Rbf {
    dims: usize,
    kernel: Kernel,
    /// Data points, row-major: point `i` is `centers[i * dims..(i + 1) * dims]`.
    centers: Vec<f64>,
    /// The data values at the centers.
    values: Vec<f64>,
    weights: Vec<f64>,
    /// `c₀, c₁, …, c_dims`.
    affine: Vec<f64>,
}

/// A fit resampled onto a regular grid by [`Rbf::resample`].
#[derive(Clone, Debug, PartialEq)]
pub struct Resampled {
    /// The gridded table, ready for [`Interpolator::eval`].
    pub interpolator: Interpolator,
    /// Root-mean-square difference between the gridded table and the data
    /// values at the data points: what resampling cost.
    pub reconstruction_error: f64,
}

impl Rbf {
    /// Fits `kernel` through `values[i]` at `points[i]`, every point with
    /// the same number of coordinates.
    ///
    /// # Errors
    /// [`Error::Shape`] if `values` and `points` differ in length or the
    /// points differ in dimension. [`Error::Invalid`] if there are no
    /// points, a point has no coordinates, a coordinate or value is not
    /// finite, the kernel's shape parameter is not finite and positive, or
    /// the fit is singular: repeated points, or fewer than `dims + 1` points
    /// not all on one hyperplane.
    pub fn fit(points: &[&[f64]], values: &[f64], kernel: Kernel) -> Result<Self> {
        let kernel = kernel.validate()?;
        let n = points.len();
        expect_len(|| "Rbf values for points".to_owned(), n, values.len())?;
        let Some(first) = points.first() else {
            return Err(Error::Invalid("Rbf: need at least one point".to_owned()));
        };
        let dims = first.len();
        if dims == 0 {
            return Err(Error::Invalid(
                "Rbf: points need at least one coordinate".to_owned(),
            ));
        }
        let mut centers = Vec::with_capacity(n * dims);
        for (i, p) in points.iter().enumerate() {
            expect_len(|| format!("Rbf point {i}"), dims, p.len())?;
            centers.extend_from_slice(p);
        }
        if centers.iter().chain(values).any(|v| !v.is_finite()) {
            return Err(Error::Invalid(
                "Rbf: points and values must be finite".to_owned(),
            ));
        }

        // [Φ P; Pᵀ 0] [w; c] = [y; 0], column-major, with P = [1 p].
        let m = n + dims + 1;
        let mut a = vec![0.0; m * m];
        for j in 0..n {
            for i in 0..n {
                let s =
                    squared_distance(&centers[i * dims..][..dims], &centers[j * dims..][..dims]);
                a[j * m + i] = kernel.phi(s);
            }
        }
        for i in 0..n {
            for k in 0..=dims {
                let p = if k == 0 {
                    1.0
                } else {
                    centers[i * dims + k - 1]
                };
                a[(n + k) * m + i] = p;
                a[i * m + n + k] = p;
            }
        }
        let mut rhs = values.to_vec();
        rhs.resize(m, 0.0);
        let solution = lu_solve(a, &rhs)
            .filter(|x| x.iter().all(|v| v.is_finite()))
            .ok_or_else(|| {
                Error::Invalid(format!(
                    "Rbf: singular fit; points must be distinct and at least {} of them not on \
                     one hyperplane",
                    dims + 1
                ))
            })?;
        Ok(Self {
            dims,
            kernel,
            centers,
            values: values.to_vec(),
            weights: solution[..n].to_vec(),
            affine: solution[n..].to_vec(),
        })
    }

    /// Number of coordinates per point.
    pub const fn dims(&self) -> usize {
        self.dims
    }

    /// The kernel.
    pub const fn kernel(&self) -> Kernel {
        self.kernel
    }

    /// Evaluates the fit at `x`, one coordinate per dimension. Generic:
    /// `f64` and [`Sym`](crate::Sym) run the same arithmetic in the same
    /// order. The traced graph holds one term per data point.
    ///
    /// # Errors
    /// [`Error::Shape`] if `x.len() != self.dims()`.
    pub fn eval<T: Scalar>(&self, x: &[T]) -> Result<T> {
        expect_len(|| "Rbf query".to_owned(), self.dims, x.len())?;
        let mut sum = T::from(self.affine[0]);
        for (d, &xd) in x.iter().enumerate() {
            sum += xd * self.affine[d + 1];
        }
        for (center, &w) in self.centers.chunks_exact(self.dims).zip(&self.weights) {
            let mut s = (x[0] - center[0]).square();
            for (&xd, &pd) in x.iter().zip(center).skip(1) {
                s += (xd - pd).square();
            }
            sum += self.kernel.phi(s) * w;
        }
        Ok(sum)
    }

    /// Samples the fit on `grids` (one strictly increasing grid per
    /// dimension) and builds a gridded [`Interpolator`] with `method`,
    /// reporting the reconstruction error at the data points.
    ///
    /// # Errors
    /// [`Error::Shape`] if there is not one grid per dimension; otherwise
    /// as [`Interpolator::new`].
    pub fn resample(&self, grids: Vec<Vec<f64>>, method: Method) -> Result<Resampled> {
        expect_len(|| "Rbf grids".to_owned(), self.dims, grids.len())?;
        let size: usize = grids.iter().map(Vec::len).product();
        let mut values = Vec::with_capacity(size);
        let mut point = vec![0.0; self.dims];
        for flat in 0..size {
            // The first dimension varies fastest, as Interpolator expects.
            let mut rest = flat;
            for (coordinate, grid) in point.iter_mut().zip(&grids) {
                *coordinate = grid[rest % grid.len()];
                rest /= grid.len();
            }
            values.push(self.eval(&point)?);
        }
        let interpolator = Interpolator::new(grids, values, method)?;
        let mut squared = 0.0;
        for (center, &value) in self.centers.chunks_exact(self.dims).zip(&self.values) {
            squared += (interpolator.eval(center)? - value).square();
        }
        let reconstruction_error = (squared / count(self.weights.len())).sqrt();
        Ok(Resampled {
            interpolator,
            reconstruction_error,
        })
    }

    /// [`resample`](Self::resample) on a uniform grid of `resolution`
    /// points per dimension spanning the data, padded by 1% of each range
    /// on both sides (by 0.1 where every point shares a coordinate), as
    /// Metis's `ScatteredInterpolator` does.
    ///
    /// # Errors
    /// [`Error::Invalid`] if `resolution < 2`; otherwise as
    /// [`resample`](Self::resample).
    pub fn resample_uniform(&self, resolution: usize, method: Method) -> Result<Resampled> {
        if resolution < 2 {
            return Err(Error::Invalid(format!(
                "Rbf: grid resolution must be at least 2, got {resolution}"
            )));
        }
        let grids = (0..self.dims)
            .map(|d| {
                let column = self.centers.iter().skip(d).step_by(self.dims);
                let lo = column.clone().copied().fold(f64::INFINITY, f64::min);
                let hi = column.copied().fold(f64::NEG_INFINITY, f64::max);
                let pad = if hi - lo > 1e-10 {
                    0.01 * (hi - lo)
                } else {
                    0.1
                };
                let (lo, hi) = (lo - pad, hi + pad);
                let last = count(resolution - 1);
                (0..resolution)
                    .map(|i| lo + (hi - lo) * (count(i) / last))
                    .collect()
            })
            .collect();
        self.resample(grids, method)
    }
}

fn squared_distance(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).square())
        .reduce(|acc, t| acc + t)
        .expect("dims >= 1")
}
