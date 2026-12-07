//! Polynomial chaos expansions, after Metis `PolynomialChaos.hpp`.
//!
//! A [`PceBasis`] is a truncated set of products of univariate orthogonal
//! polynomials, one family per input dimension, chosen by the input's
//! [`Distribution`]: probabilists' Hermite for [`Normal`], Legendre for
//! [`Uniform`], Jacobi for [`Beta`] and generalized Laguerre for [`Gamma`].
//! Inputs are on the distribution's natural support, as in
//! [`quadrature`](crate::quadrature).
//!
//! The basis itself is `f64` setup. Its evaluation and the coefficients
//! are generic over [`Float`], so a model's sample values may be traced:
//! the coefficients, mean and variance are then expressions in the model's
//! parameters. Coefficients come from quadrature projection or
//! least-squares regression.
//!
//! [`Normal`]: Distribution::Normal
//! [`Uniform`]: Distribution::Uniform
//! [`Beta`]: Distribution::Beta
//! [`Gamma`]: Distribution::Gamma
//!
//! ```
//! use mercury::pce::{PceBasis, PceOptions};
//! use mercury::quadrature::{Distribution, RuleFamily, stochastic_quadrature_rule,
//!     tensor_product_quadrature};
//!
//! // y = exp(ξ) for a standard normal ξ: mean e^½, variance e(e - 1).
//! let basis = PceBasis::new(&[Distribution::Normal], 10, PceOptions::default())?;
//! let rule = stochastic_quadrature_rule(Distribution::Normal, 16, RuleFamily::Gauss)?;
//! let grid = tensor_product_quadrature(&[rule])?;
//! let y: Vec<f64> = grid.points.iter().map(|p| p[0].exp()).collect();
//! let c = basis.projection_coefficients(&grid.points, &grid.weights, &y)?;
//! let e = std::f64::consts::E;
//! assert!((basis.mean(&c)? - e.sqrt()).abs() < 1e-12);
//! assert!((basis.variance(&c)? - e * (e - 1.0)).abs() < 1e-6);
//! # Ok::<(), mercury::Error>(())
//! ```

use nalgebra::DMatrix;

use crate::Float;
use crate::error::{Error, Result};
use crate::quadrature::Distribution;
use crate::scalar::count;

/// Which multi-indices a basis of order `p` keeps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Truncation {
    /// Degrees summing to at most `p`: `C(d + p, p)` terms in `d`
    /// dimensions.
    #[default]
    TotalOrder,
    /// Each degree at most `p`: `(p + 1)^d` terms.
    TensorProduct,
}

/// Basis construction options.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PceOptions {
    /// Which multi-indices to keep.
    pub truncation: Truncation,
    /// Scale each polynomial to unit variance, so every term's squared
    /// norm is 1.
    pub normalized: bool,
}

impl Default for PceOptions {
    /// Total order, normalized.
    fn default() -> Self {
        Self {
            truncation: Truncation::TotalOrder,
            normalized: true,
        }
    }
}

/// One basis term: the product over dimensions of the polynomial of degree
/// `multi_index[i]` in dimension `i`.
#[derive(Clone, Debug, PartialEq)]
pub struct PceTerm {
    /// The degree in each dimension.
    pub multi_index: Vec<usize>,
    /// `E[Ψ²]` under the input distributions; 1 for a normalized basis.
    pub squared_norm: f64,
}

/// The univariate polynomial of `degree` in `dist`'s family at `x`, scaled
/// to unit variance if `normalized`.
///
/// # Errors
/// [`Error::Invalid`] for distribution parameters at or below -1 or not finite.
pub fn polynomial<T: Float>(
    dist: Distribution,
    degree: usize,
    x: T,
    normalized: bool,
) -> Result<T> {
    dist.validate("pce polynomial")?;
    let value = univariate(dist, degree, x)[degree];
    Ok(if normalized {
        value * (1.0 / squared_norm(dist, degree).sqrt())
    } else {
        value
    })
}

/// `E[P_n(X)²]` for the unnormalized polynomial of `degree` in `dist`'s
/// family: `n!` for Hermite, `1/(2n + 1)` for Legendre, and the Jacobi and
/// Laguerre norms divided by their weight's total mass.
///
/// # Errors
/// [`Error::Invalid`] for distribution parameters at or below -1 or not finite.
pub fn polynomial_squared_norm(dist: Distribution, degree: usize) -> Result<f64> {
    dist.validate("pce polynomial_squared_norm")?;
    Ok(squared_norm(dist, degree))
}

/// Unnormalized polynomials of degrees `0..=max_degree` at `x`, by their
/// three-term recurrences.
#[allow(clippy::many_single_char_names)] // The recurrences' own notation.
fn univariate<T: Float>(dist: Distribution, max_degree: usize, x: T) -> Vec<T> {
    let one = T::one();
    let first = match dist {
        Distribution::Normal | Distribution::Uniform => x,
        Distribution::Beta { alpha, beta } => {
            x * (0.5 * (alpha + beta + 2.0)) + 0.5 * (alpha - beta)
        }
        Distribution::Gamma { alpha } => -x + (1.0 + alpha),
    };
    let mut p = Vec::with_capacity(max_degree + 1);
    p.push(one);
    if max_degree > 0 {
        p.push(first);
    }
    for n in 1..max_degree {
        let (prev, cur) = (p[n - 1], p[n]);
        let nn = count(n);
        let next = match dist {
            Distribution::Normal => x * cur - prev * nn,
            Distribution::Uniform => (x * cur * (2.0 * nn + 1.0) - prev * nn) / (nn + 1.0),
            Distribution::Beta { alpha, beta } => {
                let s = 2.0 * nn + alpha + beta;
                let a = 2.0 * (nn + 1.0) * (nn + alpha + beta + 1.0) * s;
                let c = 2.0 * (nn + alpha) * (nn + beta) * (s + 2.0);
                let b = (x * (s * (s + 2.0)) + (alpha * alpha - beta * beta)) * (s + 1.0);
                (b * cur - prev * c) / a
            }
            Distribution::Gamma { alpha } => {
                ((-x + (2.0 * nn + 1.0 + alpha)) * cur - prev * (nn + alpha)) / (nn + 1.0)
            }
        };
        p.push(next);
    }
    p
}

/// The probability-measure squared norm, as products of ratios so no
/// gamma function is needed and `alpha + beta = -1` stays finite.
fn squared_norm(dist: Distribution, degree: usize) -> f64 {
    let ks = || (1..=degree).map(count);
    match dist {
        Distribution::Normal => ks().product(),
        Distribution::Uniform => 1.0 / (2.0f64).mul_add(count(degree), 1.0),
        Distribution::Gamma { alpha } => ks().map(|k| (k + alpha) / k).product(),
        // h_n / h_0 = (a+b+1)/(2n+a+b+1) Π_{k≤n} (k+a)(k+b) / (k (k+a+b)),
        // with the k = 1 factor's (1+a+b) cancelled against the prefactor.
        Distribution::Beta { alpha, beta } => {
            if degree == 0 {
                return 1.0;
            }
            let rest: f64 = ks()
                .skip(1)
                .map(|k| (k + alpha) * (k + beta) / (k * (k + alpha + beta)))
                .product();
            (1.0 + alpha) * (1.0 + beta) / (2.0 * count(degree) + alpha + beta + 1.0) * rest
        }
    }
}

/// A truncated multidimensional polynomial chaos basis.
///
/// Terms are sorted by total degree, then lexicographically by
/// multi-index, so the first term is the constant.
#[derive(Clone, Debug, PartialEq)]
pub struct PceBasis {
    dimensions: Vec<Distribution>,
    order: usize,
    options: PceOptions,
    terms: Vec<PceTerm>,
}

impl PceBasis {
    /// The basis of `order` over one input per entry of `dimensions`.
    ///
    /// # Errors
    /// [`Error::Invalid`] for no dimensions, distribution parameters at or
    /// below -1 or not finite, or a basis whose size overflows `usize`.
    pub fn new(dimensions: &[Distribution], order: usize, options: PceOptions) -> Result<Self> {
        if dimensions.is_empty() {
            return Err(Error::Invalid(
                "PceBasis: need at least one dimension".to_owned(),
            ));
        }
        for d in dimensions {
            d.validate("PceBasis")?;
        }
        let d = dimensions.len();
        let size = match options.truncation {
            Truncation::TensorProduct => u32::try_from(d)
                .ok()
                .and_then(|e| (order + 1).checked_pow(e)),
            // C(d + p, p), each partial product an integer.
            Truncation::TotalOrder => {
                (1..=order).try_fold(1usize, |c, k| c.checked_mul(d + k).map(|c| c / k))
            }
        }
        .ok_or_else(|| {
            Error::Invalid(format!(
                "PceBasis: order {order} in {d} dimensions is too large"
            ))
        })?;
        let mut indices = Vec::with_capacity(size);
        let mut current = vec![0usize; d];
        multi_indices(order, options.truncation, 0, &mut current, &mut indices);
        indices.sort_by(|a, b| {
            let total = |m: &Vec<usize>| m.iter().sum::<usize>();
            total(a).cmp(&total(b)).then_with(|| a.cmp(b))
        });
        let terms = indices
            .into_iter()
            .map(|multi_index| {
                let squared_norm = if options.normalized {
                    1.0
                } else {
                    multi_index
                        .iter()
                        .zip(dimensions)
                        .map(|(&n, &dist)| squared_norm(dist, n))
                        .product()
                };
                PceTerm {
                    multi_index,
                    squared_norm,
                }
            })
            .collect();
        Ok(Self {
            dimensions: dimensions.to_vec(),
            order,
            options,
            terms,
        })
    }

    /// The input distributions, one per dimension.
    #[must_use]
    pub fn dimensions(&self) -> &[Distribution] {
        &self.dimensions
    }

    /// The truncation order.
    #[must_use]
    pub const fn order(&self) -> usize {
        self.order
    }

    /// The construction options.
    #[must_use]
    pub const fn options(&self) -> PceOptions {
        self.options
    }

    /// The terms, constant first.
    #[must_use]
    pub fn terms(&self) -> &[PceTerm] {
        &self.terms
    }

    /// Every term at `point`, one coordinate per dimension.
    ///
    /// # Errors
    /// [`Error::Invalid`] if `point` has the wrong length.
    pub fn evaluate<T: Float>(&self, point: &[T]) -> Result<Vec<T>> {
        if point.len() != self.dimensions.len() {
            return Err(Error::Invalid(format!(
                "PceBasis::evaluate: point has {} coordinates, basis has {} dimensions",
                point.len(),
                self.dimensions.len()
            )));
        }
        let tables: Vec<Vec<T>> = self
            .dimensions
            .iter()
            .zip(point)
            .map(|(&dist, &x)| {
                let mut p = univariate(dist, self.order, x);
                if self.options.normalized {
                    for (n, v) in p.iter_mut().enumerate() {
                        *v *= 1.0 / squared_norm(dist, n).sqrt();
                    }
                }
                p
            })
            .collect();
        Ok(self
            .terms
            .iter()
            .map(|term| {
                term.multi_index
                    .iter()
                    .zip(&tables)
                    .fold(T::one(), |acc, (&n, table)| acc * table[n])
            })
            .collect())
    }

    /// The design matrix: row `i` is every term at `samples[i]`.
    ///
    /// # Errors
    /// [`Error::Invalid`] for no samples, a sample of the wrong length or a
    /// non-finite coordinate.
    pub fn design_matrix<S: AsRef<[f64]>>(&self, samples: &[S]) -> Result<DMatrix<f64>> {
        if samples.is_empty() {
            return Err(Error::Invalid(
                "PceBasis: need at least one sample".to_owned(),
            ));
        }
        let mut design = DMatrix::zeros(samples.len(), self.terms.len());
        for (i, sample) in samples.iter().enumerate() {
            let sample = sample.as_ref();
            if !sample.iter().all(|x| x.is_finite()) {
                return Err(Error::Invalid(format!(
                    "PceBasis: sample {i} is not finite"
                )));
            }
            for (j, v) in self.evaluate(sample)?.into_iter().enumerate() {
                design[(i, j)] = v;
            }
        }
        Ok(design)
    }

    /// Coefficients by projection,
    /// `c_k = Σᵢ wᵢ Ψ_k(ξᵢ) yᵢ / E[Ψ_k²]`, with `samples` and `weights` a
    /// quadrature rule for the input distributions.
    ///
    /// # Errors
    /// [`Error::Invalid`] for bad samples (see
    /// [`design_matrix`](Self::design_matrix)), or `weights` or `values`
    /// of a different length than `samples`, or a non-finite weight.
    pub fn projection_coefficients<T: Float, S: AsRef<[f64]>>(
        &self,
        samples: &[S],
        weights: &[f64],
        values: &[T],
    ) -> Result<Vec<T>> {
        let design = self.design_matrix(samples)?;
        if weights.len() != samples.len() || values.len() != samples.len() {
            return Err(Error::Invalid(format!(
                "projection_coefficients: {} samples, {} weights and {} values",
                samples.len(),
                weights.len(),
                values.len()
            )));
        }
        if !weights.iter().all(|w| w.is_finite()) {
            return Err(Error::Invalid(
                "projection_coefficients: weights must be finite".to_owned(),
            ));
        }
        Ok(self
            .terms
            .iter()
            .enumerate()
            .map(|(k, term)| {
                let sum = values
                    .iter()
                    .zip(weights)
                    .enumerate()
                    .fold(T::zero(), |acc, (i, (&y, &w))| {
                        acc + y * (w * design[(i, k)])
                    });
                sum * (1.0 / term.squared_norm)
            })
            .collect())
    }

    /// Coefficients by least squares on the design matrix `D`: the
    /// pseudo-inverse `D⁺ y` when `ridge` is 0, else
    /// `(DᵀD + ridge I)⁻¹ Dᵀ y`.
    ///
    /// # Errors
    /// [`Error::Invalid`] for bad samples (see
    /// [`design_matrix`](Self::design_matrix)), `values` of a different
    /// length than `samples`, fewer samples than terms, a negative or
    /// non-finite `ridge`, or with `ridge` 0 a rank-deficient design.
    pub fn regression_coefficients<T: Float, S: AsRef<[f64]>>(
        &self,
        samples: &[S],
        values: &[T],
        ridge: f64,
    ) -> Result<Vec<T>> {
        let invalid = |m: String| Err(Error::Invalid(format!("regression_coefficients: {m}")));
        let design = self.design_matrix(samples)?;
        if values.len() != samples.len() {
            return invalid(format!(
                "{} samples and {} values",
                samples.len(),
                values.len()
            ));
        }
        let (rows, cols) = design.shape();
        if rows < cols {
            return invalid(format!("{rows} samples for {cols} terms"));
        }
        if !(ridge >= 0.0 && ridge.is_finite()) {
            return invalid(format!(
                "ridge must be finite and non-negative, got {ridge}"
            ));
        }
        let operator = if ridge == 0.0 {
            let Some(svd) = design.try_svd(true, true, f64::EPSILON, 0) else {
                return invalid("SVD did not converge".to_owned());
            };
            let tol = f64::EPSILON * count(rows.max(cols)) * svd.singular_values.max();
            if svd.rank(tol) < cols {
                return invalid("design matrix is rank deficient".to_owned());
            }
            match svd.pseudo_inverse(tol) {
                Ok(op) => op,
                Err(m) => return invalid(m.to_owned()),
            }
        } else {
            let mut gram = design.tr_mul(&design);
            for i in 0..cols {
                gram[(i, i)] += ridge;
            }
            let Some(chol) = gram.cholesky() else {
                return invalid("regularized normal matrix is not positive definite".to_owned());
            };
            chol.solve(&design.transpose())
        };
        Ok((0..cols)
            .map(|k| {
                values
                    .iter()
                    .enumerate()
                    .fold(T::zero(), |acc, (i, &y)| acc + y * operator[(k, i)])
            })
            .collect())
    }

    /// The expansion's mean: the constant term's coefficient.
    ///
    /// # Errors
    /// [`Error::Invalid`] unless there is one coefficient per term.
    pub fn mean<T: Float>(&self, coefficients: &[T]) -> Result<T> {
        self.check_coefficients(coefficients)?;
        Ok(coefficients[0])
    }

    /// The expansion's variance, `Σ_{k≥1} E[Ψ_k²] c_k²`.
    ///
    /// # Errors
    /// [`Error::Invalid`] unless there is one coefficient per term.
    pub fn variance<T: Float>(&self, coefficients: &[T]) -> Result<T> {
        self.check_coefficients(coefficients)?;
        Ok(self
            .terms
            .iter()
            .zip(coefficients)
            .skip(1)
            .fold(T::zero(), |acc, (term, &c)| acc + c * c * term.squared_norm))
    }

    fn check_coefficients<T>(&self, coefficients: &[T]) -> Result<()> {
        if coefficients.len() == self.terms.len() {
            Ok(())
        } else {
            Err(Error::Invalid(format!(
                "PceBasis: {} coefficients for {} terms",
                coefficients.len(),
                self.terms.len()
            )))
        }
    }
}

/// Appends every multi-index extending `current[..axis]`.
fn multi_indices(
    order: usize,
    truncation: Truncation,
    axis: usize,
    current: &mut Vec<usize>,
    out: &mut Vec<Vec<usize>>,
) {
    if axis == current.len() {
        out.push(current.clone());
        return;
    }
    let max = match truncation {
        Truncation::TotalOrder => order - current[..axis].iter().sum::<usize>(),
        Truncation::TensorProduct => order,
    };
    for degree in 0..=max {
        current[axis] = degree;
        multi_indices(order, truncation, axis + 1, current, out);
    }
    current[axis] = 0;
}
