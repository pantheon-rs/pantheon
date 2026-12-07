//! Quadrature rules on probability measures, after Metis `Quadrature.hpp`.
//!
//! Gauss rules come from Golub-Welsch; Clenshaw-Curtis and Gauss-Kronrod
//! are the nested rules; tensor products and Smolyak sparse grids combine
//! them across dimensions.
//!
//! Like [`spectral`](crate::spectral) this is `f64` setup code: the nodes
//! and weights are constants that generic model code evaluates a
//! [`Float`](crate::Float) integrand at and sums. Every rule integrates
//! against a probability measure, so its weights sum to 1 and
//! `Σ wᵢ f(xᵢ)` approximates `E[f(X)]`.
//!
//! ```
//! use mercury::quadrature::{Distribution, RuleFamily, smolyak_sparse_grid,
//!     stochastic_quadrature_rule};
//!
//! // E[X⁶] = 15 for a standard normal; 4 Gauss-Hermite points are exact to degree 7.
//! let rule = stochastic_quadrature_rule(Distribution::Normal, 4, RuleFamily::Gauss)?;
//! let m6: f64 = rule.nodes.iter().zip(&rule.weights).map(|(x, w)| w * x.powi(6)).sum();
//! assert!((m6 - 15.0).abs() < 1e-12);
//!
//! // A 2-D Clenshaw-Curtis sparse grid of level 3 has 13 points.
//! let grid = smolyak_sparse_grid(&[Distribution::Uniform; 2], 3, &Default::default())?;
//! assert_eq!(grid.points.len(), 13);
//! # Ok::<(), mercury::Error>(())
//! ```

use std::collections::BTreeMap;

use crate::error::{Error, Result};
use crate::scalar::count;
use crate::spectral::{cgl_nodes, cgl_rule, gauss_legendre_rule};

/// A probability measure with its orthogonal-polynomial family.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Distribution {
    /// Standard normal; probabilists' Hermite polynomials.
    Normal,
    /// Uniform on `[-1, 1]`; Legendre polynomials.
    Uniform,
    /// Beta on `[-1, 1]` with density proportional to
    /// `(1 - x)^alpha (1 + x)^beta`, `alpha, beta > -1`; Jacobi
    /// polynomials. `X = 2U - 1` for `U ~ Beta(beta + 1, alpha + 1)`.
    Beta {
        /// Exponent at `x = 1`.
        alpha: f64,
        /// Exponent at `x = -1`.
        beta: f64,
    },
    /// Gamma on `[0, ∞)` with density proportional to `x^alpha e^{-x}`,
    /// `alpha > -1` (shape `alpha + 1`, scale 1); generalized Laguerre
    /// polynomials.
    Gamma {
        /// Exponent of `x`.
        alpha: f64,
    },
}

fn above_minus_one(v: f64) -> bool {
    v > -1.0 && v.is_finite()
}

impl Distribution {
    pub(crate) fn validate(self, what: &str) -> Result<()> {
        let ok = match self {
            Self::Normal | Self::Uniform => true,
            Self::Beta { alpha, beta } => above_minus_one(alpha) && above_minus_one(beta),
            Self::Gamma { alpha } => above_minus_one(alpha),
        };
        if ok {
            Ok(())
        } else {
            Err(Error::Invalid(format!(
                "{what}: distribution parameters must be finite and exceed -1, got {self:?}"
            )))
        }
    }

    const fn bounded(self) -> bool {
        matches!(self, Self::Uniform | Self::Beta { .. })
    }

    /// The raw moment `E[X^degree]`.
    ///
    /// # Errors
    /// [`Error::Invalid`] for parameters at or below -1 or not finite.
    pub fn moment(self, degree: usize) -> Result<f64> {
        self.validate("moment")?;
        Ok(match self {
            // (degree - 1)!! for even degrees.
            Self::Normal => {
                if degree % 2 == 1 {
                    0.0
                } else {
                    (1..degree).step_by(2).map(count).product()
                }
            }
            Self::Uniform => {
                if degree % 2 == 1 {
                    0.0
                } else {
                    1.0 / count(degree + 1)
                }
            }
            // Integrating x^n (1 - x²) w'(x) by parts gives the stable
            // recurrence m_{n+1} (n + 2 + α + β) = (β - α) m_n + n m_{n-1};
            // Metis' binomial expansion of E[(2U - 1)^n] cancels badly.
            Self::Beta { alpha, beta } => {
                let (mut previous, mut current) = (0.0, 1.0);
                for n in 0..degree {
                    let next = (beta - alpha).mul_add(current, count(n) * previous)
                        / (count(n) + 2.0 + alpha + beta);
                    (previous, current) = (current, next);
                }
                current
            }
            // Γ(alpha + 1 + n) / Γ(alpha + 1).
            Self::Gamma { alpha } => (1..=degree).map(|i| alpha + count(i)).product(),
        })
    }
}

/// A one-dimensional rule: `nodes` ascending, `weights` summing to 1.
#[derive(Clone, Debug, PartialEq)]
pub struct QuadratureRule {
    /// Nodes, ascending.
    pub nodes: Vec<f64>,
    /// Weights, one per node.
    pub weights: Vec<f64>,
    /// Whether each refinement level contains the previous level's nodes.
    pub nested: bool,
    /// The level the rule was built for (its order for a rule built by
    /// order).
    pub level: usize,
}

/// A multidimensional rule: one point per weight, each with one
/// coordinate per dimension.
#[derive(Clone, Debug, PartialEq)]
pub struct QuadratureGrid {
    /// The points, each of the grid's dimension.
    pub points: Vec<Vec<f64>>,
    /// Weights, one per point; they sum to 1 but may be negative on a
    /// sparse grid.
    pub weights: Vec<f64>,
    /// Whether every one-dimensional rule used was nested.
    pub nested: bool,
    /// The largest level of the rules used, or the sparse-grid level.
    pub level: usize,
}

/// The one-dimensional rule family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuleFamily {
    /// The distribution's Gauss rule: `n` points, exact to degree `2n - 1`.
    Gauss,
    /// Clenshaw-Curtis nodes with weights exact for the distribution to
    /// degree `n - 1`; nested at `n = 1, 3, 5, 9, 17, …`. Bounded
    /// distributions only.
    ClenshawCurtis,
    /// The 7-point Gauss rule and its 15-point Kronrod extension. Uniform
    /// only.
    GaussKronrod15,
    /// Clenshaw-Curtis on bounded distributions, Gauss otherwise.
    AutoNested,
}

#[allow(clippy::excessive_precision)] // The published digits.
const GK15_NODES: [f64; 15] = [
    -0.991_455_371_120_812_639,
    -0.949_107_912_342_758_525,
    -0.864_864_423_359_769_073,
    -0.741_531_185_599_394_440,
    -0.586_087_235_467_691_130,
    -0.405_845_151_377_397_167,
    -0.207_784_955_007_898_468,
    0.0,
    0.207_784_955_007_898_468,
    0.405_845_151_377_397_167,
    0.586_087_235_467_691_130,
    0.741_531_185_599_394_440,
    0.864_864_423_359_769_073,
    0.949_107_912_342_758_525,
    0.991_455_371_120_812_639,
];

#[allow(clippy::excessive_precision)] // The published digits.
const GK15_KRONROD: [f64; 15] = [
    0.022_935_322_010_529_225,
    0.063_092_092_629_978_553,
    0.104_790_010_322_250_184,
    0.140_653_259_715_525_919,
    0.169_004_726_639_267_903,
    0.190_350_578_064_785_410,
    0.204_432_940_075_298_892,
    0.209_482_141_084_727_828,
    0.204_432_940_075_298_892,
    0.190_350_578_064_785_410,
    0.169_004_726_639_267_903,
    0.140_653_259_715_525_919,
    0.104_790_010_322_250_184,
    0.063_092_092_629_978_553,
    0.022_935_322_010_529_225,
];

#[allow(clippy::excessive_precision)] // The published digits.
const GK15_GAUSS: [f64; 15] = [
    0.0,
    0.129_484_966_168_869_693,
    0.0,
    0.279_705_391_489_276_668,
    0.0,
    0.381_830_050_505_118_945,
    0.0,
    0.417_959_183_673_469_388,
    0.0,
    0.381_830_050_505_118_945,
    0.0,
    0.279_705_391_489_276_668,
    0.0,
    0.129_484_966_168_869_693,
    0.0,
];

/// The Gauss-Kronrod 7/15 pair on `[-1, 1]` with Lebesgue weights.
///
/// Returns the 15 ascending nodes, the Kronrod weights (exact to degree 23),
/// and the embedded 7-point Gauss weights (exact to degree 13), zero at the
/// Kronrod-only nodes. The difference of the two sums estimates the error
/// of the Gauss sum.
pub const fn gauss_kronrod_15() -> ([f64; 15], [f64; 15], [f64; 15]) {
    (GK15_NODES, GK15_KRONROD, GK15_GAUSS)
}

/// The Gauss rule of a probability measure from its Jacobi matrix
/// (Golub-Welsch).
///
/// The matrix is the symmetric tridiagonal one of the measure's orthonormal
/// polynomials, with diagonal `diag` and off-diagonal `offdiag`. Nodes are
/// its eigenvalues, weights the squared first components of its normalized
/// eigenvectors.
///
/// # Errors
/// [`Error::Invalid`] for an empty diagonal, an off-diagonal whose length
/// is not one less, a non-finite entry, or (not expected for finite input)
/// an eigenvalue iteration that does not converge.
pub fn gauss_from_jacobi_matrix(diag: &[f64], offdiag: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
    if diag.is_empty() || offdiag.len() + 1 != diag.len() {
        return Err(Error::Invalid(format!(
            "gauss_from_jacobi_matrix: need n >= 1 diagonal and n - 1 off-diagonal entries, \
             got {} and {}",
            diag.len(),
            offdiag.len()
        )));
    }
    if !diag.iter().chain(offdiag).all(|v| v.is_finite()) {
        return Err(Error::Invalid(
            "gauss_from_jacobi_matrix: entries must be finite".to_owned(),
        ));
    }
    let (values, first) = tridiagonal_eigen(diag, offdiag)?;
    let mut pairs: Vec<(f64, f64)> = values.into_iter().zip(first).collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    Ok(pairs.into_iter().map(|(x, z)| (x, z * z)).unzip())
}

/// Eigenvalues of a symmetric tridiagonal matrix and the first component of
/// each normalized eigenvector, by implicit QL with Wilkinson shifts
/// (EISPACK `tql2`, tracking only the first row of the eigenvector matrix).
#[allow(clippy::many_single_char_names)] // Names as in tql2.
fn tridiagonal_eigen(diag: &[f64], offdiag: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
    let n = diag.len();
    let mut d = diag.to_vec();
    let mut e = offdiag.to_vec();
    e.push(0.0);
    let mut z = vec![0.0; n];
    z[0] = 1.0;
    for l in 0..n {
        let mut iterations = 0;
        loop {
            let mut m = l;
            while m + 1 < n {
                let scale = d[m].abs() + d[m + 1].abs();
                if e[m].abs() <= f64::EPSILON * scale {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            iterations += 1;
            if iterations > 60 {
                return Err(Error::Invalid(
                    "gauss_from_jacobi_matrix: eigenvalue iteration did not converge".to_owned(),
                ));
            }
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = g.hypot(1.0);
            g = d[m] - d[l] + e[l] / (g + r.copysign(g));
            let (mut s, mut c, mut p) = (1.0, 1.0, 0.0);
            let mut deflated = false;
            for i in (l..m).rev() {
                let f = s * e[i];
                let b = c * e[i];
                r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    deflated = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                let zf = z[i + 1];
                z[i + 1] = s * z[i] + c * zf;
                z[i] = c * z[i] - s * zf;
            }
            if deflated {
                continue;
            }
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }
    Ok((d, z))
}

const fn rule(nodes: Vec<f64>, weights: Vec<f64>, nested: bool, level: usize) -> QuadratureRule {
    QuadratureRule {
        nodes,
        weights,
        nested,
        level,
    }
}

fn gauss_rule(dist: Distribution, order: usize, level: usize) -> Result<QuadratureRule> {
    let k = |i: usize| count(i);
    let (nodes, weights) = match dist {
        Distribution::Uniform => {
            let (x, w) = gauss_legendre_rule(order)?;
            (x, w.into_iter().map(|w| 0.5 * w).collect())
        }
        Distribution::Normal => {
            let off: Vec<f64> = (1..order).map(|i| k(i).sqrt()).collect();
            gauss_from_jacobi_matrix(&vec![0.0; order], &off)?
        }
        Distribution::Beta { alpha, beta } => {
            let ab = alpha + beta;
            let diag: Vec<f64> = (0..order)
                .map(|i| {
                    let nab = 2.0 * k(i) + ab;
                    // The i = 0 entry has a removable 0/0 when ab = 0.
                    if i == 0 {
                        (beta - alpha) / (ab + 2.0)
                    } else {
                        (beta * beta - alpha * alpha) / (nab * (nab + 2.0))
                    }
                })
                .collect();
            let off: Vec<f64> = (1..order)
                .map(|i| {
                    let n = k(i);
                    let nab = 2.0 * n + ab;
                    // The i = 1 entry has a removable 0/0 when ab = -1.
                    if i == 1 {
                        return (4.0 * (1.0 + alpha) * (1.0 + beta)
                            / ((ab + 2.0) * (ab + 2.0) * (ab + 3.0)))
                            .sqrt();
                    }
                    (4.0 * n * (n + alpha) * (n + beta) * (n + ab)
                        / (nab * nab * (nab - 1.0) * (nab + 1.0)))
                        .sqrt()
                })
                .collect();
            gauss_from_jacobi_matrix(&diag, &off)?
        }
        Distribution::Gamma { alpha } => {
            let diag: Vec<f64> = (0..order).map(|i| 2.0 * k(i) + alpha + 1.0).collect();
            let off: Vec<f64> = (1..order).map(|i| (k(i) * (k(i) + alpha)).sqrt()).collect();
            gauss_from_jacobi_matrix(&diag, &off)?
        }
    };
    Ok(rule(nodes, weights, false, level))
}

fn clenshaw_curtis_rule(dist: Distribution, order: usize, level: usize) -> Result<QuadratureRule> {
    if !dist.bounded() {
        return Err(Error::Invalid(format!(
            "Clenshaw-Curtis needs a bounded distribution (uniform or beta), got {dist:?}"
        )));
    }
    if order == 1 {
        return Ok(rule(vec![0.0], vec![1.0], true, level));
    }
    let (nodes, weights) = if dist == Distribution::Uniform {
        let (x, w) = cgl_rule(order)?;
        (x, w.into_iter().map(|w| 0.5 * w).collect())
    } else {
        {
            // wⱼ = E[ℓⱼ(X)] for the Lagrange basis ℓⱼ on the nodes, exactly,
            // by the distribution's own Gauss rule (degree n - 1 ≤ 2n - 1).
            // Metis solves the moment Vandermonde system instead, which
            // loses accuracy fast as n grows.
            let x = cgl_nodes(order)?;
            let gauss = gauss_rule(dist, order, level)?;
            let mut w = vec![0.0; order];
            for (&t, &g) in gauss.nodes.iter().zip(&gauss.weights) {
                for (wj, l) in w.iter_mut().zip(cgl_lagrange(&x, t)) {
                    *wj += g * l;
                }
            }
            (x, w)
        }
    };
    Ok(rule(nodes, weights, true, level))
}

/// The Lagrange basis on CGL nodes `x` at `t`, by the barycentric formula
/// with weights `(-1)^j`, halved at the ends.
fn cgl_lagrange(x: &[f64], t: f64) -> Vec<f64> {
    let last = x.len() - 1;
    if let Some(hit) = x
        .iter()
        .position(|&xj| (t - xj).abs() <= 4.0 * f64::EPSILON)
    {
        return (0..x.len())
            .map(|j| if j == hit { 1.0 } else { 0.0 })
            .collect();
    }
    let terms: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(j, &xj)| {
            let sign = if j % 2 == 0 { 1.0 } else { -1.0 };
            let end = if j == 0 || j == last { 0.5 } else { 1.0 };
            sign * end / (t - xj)
        })
        .collect();
    let total: f64 = terms.iter().sum();
    terms.into_iter().map(|v| v / total).collect()
}

fn gauss_kronrod_rule(dist: Distribution, order: usize, level: usize) -> Result<QuadratureRule> {
    if dist != Distribution::Uniform {
        return Err(Error::Invalid(format!(
            "Gauss-Kronrod 15 needs the uniform distribution, got {dist:?}"
        )));
    }
    let weights = match order {
        15 => GK15_KRONROD,
        7 => GK15_GAUSS,
        _ => {
            return Err(Error::Invalid(format!(
                "Gauss-Kronrod 15 has orders 7 and 15, got {order}"
            )));
        }
    };
    let (nodes, weights) = GK15_NODES
        .iter()
        .zip(weights)
        .filter(|&(_, w)| w != 0.0)
        .map(|(&x, w)| (x, 0.5 * w))
        .unzip();
    Ok(rule(nodes, weights, true, level))
}

/// The one-dimensional rule of `family` with `order` points for `dist`;
/// its `level` is `order`.
///
/// # Errors
/// [`Error::Invalid`] for a zero order, distribution parameters at or below
/// -1 or not finite, Clenshaw-Curtis on an unbounded distribution, or
/// Gauss-Kronrod other than uniform with order 7 or 15.
pub fn stochastic_quadrature_rule(
    dist: Distribution,
    order: usize,
    family: RuleFamily,
) -> Result<QuadratureRule> {
    dist.validate("stochastic_quadrature_rule")?;
    if order == 0 {
        return Err(Error::Invalid(
            "stochastic_quadrature_rule: order must be positive".to_owned(),
        ));
    }
    match family {
        RuleFamily::ClenshawCurtis => clenshaw_curtis_rule(dist, order, order),
        RuleFamily::GaussKronrod15 => gauss_kronrod_rule(dist, order, order),
        RuleFamily::AutoNested if dist.bounded() => clenshaw_curtis_rule(dist, order, order),
        RuleFamily::Gauss | RuleFamily::AutoNested => gauss_rule(dist, order, order),
    }
}

/// The one-dimensional rule of `family` at refinement `level` (from 1).
///
/// Gauss with `level` points; Clenshaw-Curtis with 1 point at level 1 and
/// `2^(level-1) + 1` after, so each level contains the last;
/// Gauss-Kronrod with 7 points at level 1 and 15 at level 2.
///
/// # Errors
/// [`Error::Invalid`] for level 0, Gauss-Kronrod above level 2, or as
/// [`stochastic_quadrature_rule`].
pub fn stochastic_quadrature_level(
    dist: Distribution,
    level: usize,
    family: RuleFamily,
) -> Result<QuadratureRule> {
    dist.validate("stochastic_quadrature_level")?;
    let cc_order = |level: usize| -> Result<usize> {
        if level == 1 {
            return Ok(1);
        }
        u32::try_from(level - 1)
            .ok()
            .and_then(|e| 1usize.checked_shl(e))
            .filter(|&n| n < usize::MAX)
            .map(|n| n + 1)
            .ok_or_else(|| Error::Invalid(format!("Clenshaw-Curtis level {level} is too large")))
    };
    match (family, level) {
        (_, 0) => Err(Error::Invalid(
            "stochastic_quadrature_level: level must be positive".to_owned(),
        )),
        (RuleFamily::ClenshawCurtis, _) => clenshaw_curtis_rule(dist, cc_order(level)?, level),
        (RuleFamily::GaussKronrod15, 1) => gauss_kronrod_rule(dist, 7, level),
        (RuleFamily::GaussKronrod15, 2) => gauss_kronrod_rule(dist, 15, level),
        (RuleFamily::GaussKronrod15, _) => Err(Error::Invalid(format!(
            "Gauss-Kronrod 15 has levels 1 and 2, got {level}"
        ))),
        (RuleFamily::AutoNested, _) if dist.bounded() => {
            clenshaw_curtis_rule(dist, cc_order(level)?, level)
        }
        (RuleFamily::Gauss | RuleFamily::AutoNested, _) => gauss_rule(dist, level, level),
    }
}

/// The tensor-product grid of one rule per dimension: every combination of
/// nodes, the last dimension varying fastest, with the product of their
/// weights.
///
/// # Errors
/// [`Error::Invalid`] for no rules, a rule without nodes or with a
/// node/weight count mismatch, or a grid whose size overflows `usize`.
pub fn tensor_product_quadrature(rules: &[QuadratureRule]) -> Result<QuadratureGrid> {
    let invalid = |what: &str| Err(Error::Invalid(format!("tensor_product_quadrature: {what}")));
    if rules.is_empty() {
        return invalid("need at least one rule");
    }
    let mut total = 1usize;
    for r in rules {
        if r.nodes.is_empty() || r.nodes.len() != r.weights.len() {
            return invalid("each rule needs as many weights as nodes, at least one");
        }
        total = match total.checked_mul(r.nodes.len()) {
            Some(t) => t,
            None => return invalid("grid is too large"),
        };
    }
    let mut points = Vec::with_capacity(total);
    let mut weights = Vec::with_capacity(total);
    for row in 0..total {
        let mut cursor = row;
        let mut point = vec![0.0; rules.len()];
        let mut weight = 1.0;
        for (axis, r) in rules.iter().enumerate().rev() {
            let local = cursor % r.nodes.len();
            cursor /= r.nodes.len();
            point[axis] = r.nodes[local];
            weight *= r.weights[local];
        }
        points.push(point);
        weights.push(weight);
    }
    Ok(QuadratureGrid {
        points,
        weights,
        nested: rules.iter().all(|r| r.nested),
        level: rules.iter().map(|r| r.level).max().unwrap_or(0),
    })
}

/// Options for [`smolyak_sparse_grid`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SmolyakOptions {
    /// The one-dimensional rule family.
    pub family: RuleFamily,
    /// Points whose coordinates agree after rounding to this spacing are
    /// merged and their weights summed.
    pub merge_tolerance: f64,
    /// Merged points with weights of at most this magnitude are dropped;
    /// `None` keeps every point, as published point counts do.
    pub zero_weight_tolerance: Option<f64>,
}

impl Default for SmolyakOptions {
    /// [`RuleFamily::AutoNested`], merging at `1e-12` and dropping weights
    /// up to `1e-14`.
    fn default() -> Self {
        Self {
            family: RuleFamily::AutoNested,
            merge_tolerance: 1e-12,
            zero_weight_tolerance: Some(1e-14),
        }
    }
}

/// The Smolyak sparse grid of `level` (from 1) over one distribution per
/// dimension.
///
/// The grid is the combination
/// `Σ_{level ≤ |i| ≤ level+d-1} (-1)^(level+d-1-|i|) C(d-1, level+d-1-|i|) ⊗ⱼ U_{iⱼ}`
/// of tensor products of [`stochastic_quadrature_level`] rules, with
/// coincident points merged. With Gauss rules, or Clenshaw-Curtis rules on
/// symmetric distributions, it integrates polynomials of total degree
/// `2·level - 1` exactly. Some merged points cancel to zero weight (the
/// centre of the 3-D level-2 Clenshaw-Curtis grid, for one) and are
/// dropped unless [`SmolyakOptions::zero_weight_tolerance`] is `None`.
///
/// # Errors
/// [`Error::Invalid`] for no dimensions, level 0, a merge tolerance that is
/// not positive and finite, a negative zero-weight tolerance, every point
/// cancelling, or as [`stochastic_quadrature_level`].
pub fn smolyak_sparse_grid(
    dims: &[Distribution],
    level: usize,
    opts: &SmolyakOptions,
) -> Result<QuadratureGrid> {
    let invalid = |what: &str| Err(Error::Invalid(format!("smolyak_sparse_grid: {what}")));
    if dims.is_empty() {
        return invalid("need at least one dimension");
    }
    if level == 0 {
        return invalid("level must be positive");
    }
    if !(opts.merge_tolerance > 0.0 && opts.merge_tolerance.is_finite()) {
        return invalid("merge_tolerance must be positive and finite");
    }
    if opts
        .zero_weight_tolerance
        .is_some_and(|tol| tol.is_nan() || tol < 0.0)
    {
        return invalid("zero_weight_tolerance must be non-negative");
    }
    let d = dims.len();
    let q = level + d - 1;
    // One rule per (dimension, level), built once.
    let mut rules: Vec<Vec<QuadratureRule>> = Vec::with_capacity(d);
    for &dist in dims {
        let per_level: Result<Vec<_>> = (1..=level)
            .map(|l| stochastic_quadrature_level(dist, l, opts.family))
            .collect();
        rules.push(per_level?);
    }
    let mut merged: BTreeMap<Vec<i64>, (Vec<f64>, f64)> = BTreeMap::new();
    let mut nested = true;
    for sum in level..=q {
        let sign = if (q - sum).is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };
        let combination = sign * binomial(d - 1, q - sum);
        for index in compositions(d, sum) {
            let chosen: Vec<QuadratureRule> = index
                .iter()
                .zip(&rules)
                .map(|(&i, per_level)| per_level[i - 1].clone())
                .collect();
            nested &= chosen.iter().all(|r| r.nested);
            let tensor = tensor_product_quadrature(&chosen)?;
            for (point, w) in tensor.points.into_iter().zip(tensor.weights) {
                let key = point
                    .iter()
                    .map(|x| {
                        // Rounding to i64 saturates; grids here sit far inside.
                        #[allow(clippy::cast_possible_truncation)]
                        let k = (x / opts.merge_tolerance).round() as i64;
                        k
                    })
                    .collect();
                merged.entry(key).or_insert((point, 0.0)).1 += combination * w;
            }
        }
    }
    let (points, weights): (Vec<_>, Vec<_>) = merged
        .into_values()
        .filter(|(_, w)| opts.zero_weight_tolerance.is_none_or(|tol| w.abs() > tol))
        .unzip();
    if points.is_empty() {
        return invalid("every point cancelled");
    }
    Ok(QuadratureGrid {
        points,
        weights,
        nested,
        level,
    })
}

fn binomial(n: usize, k: usize) -> f64 {
    let k = k.min(n - k);
    (1..=k).fold(1.0, |acc, i| acc * count(n - k + i) / count(i))
}

/// Every `d`-tuple of positive integers summing to `sum`, in lexicographic
/// order.
fn compositions(d: usize, sum: usize) -> Vec<Vec<usize>> {
    fn recurse(prefix: &mut Vec<usize>, d: usize, remaining: usize, out: &mut Vec<Vec<usize>>) {
        let axis = prefix.len();
        if axis + 1 == d {
            prefix.push(remaining);
            out.push(prefix.clone());
            prefix.pop();
            return;
        }
        for v in 1..=remaining - (d - axis - 1) {
            prefix.push(v);
            recurse(prefix, d, remaining - v, out);
            prefix.pop();
        }
    }
    let mut out = Vec::new();
    if sum < d {
        return out;
    }
    recurse(&mut Vec::with_capacity(d), d, sum, &mut out);
    out
}
