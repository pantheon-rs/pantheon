//! Orthogonal polynomials, quadrature rules and spectral operators: the
//! numeric setup that pseudospectral collocation builds its nodes, weights
//! and matrices from.
//!
//! This is `f64` setup code. Its outputs are constants of a transcription
//! (node locations, quadrature weights, differentiation and integration
//! matrices) that generic model code then multiplies with its [`Float`]
//! states.
//!
//! All rules live on `[-1, 1]`; map them to `[a, b]` with
//! `t = (b - a)/2 · τ + (a + b)/2`, scaling weights and the integration
//! matrix by `(b - a)/2` and the differentiation matrix by `2/(b - a)`.
//!
//! Accuracy, tested for up to 64 nodes: the quadrature rules integrate
//! monomials up to their exact degree to within `1e-13`; the
//! differentiation matrix reproduces derivatives of polynomials of degree
//! below `n` to `1e-12` relative to the largest derivative value, and the
//! integration matrix their integrals to `2e-12`. Rounding grows with `n`
//! (like `n²` for the differentiation matrix).
//!
//! ```
//! use mercury::spectral::{lgl_rule, spectral_diff_matrix};
//!
//! let (tau, w) = lgl_rule(8)?;
//! // ∫ τ⁶ dτ over [-1, 1] = 2/7: exact, since LGL is exact to degree 2N - 3.
//! let integral: f64 = tau.iter().zip(&w).map(|(t, w)| w * t.powi(6)).sum();
//! assert!((integral - 2.0 / 7.0).abs() < 1e-14);
//!
//! // d/dτ of τ³ at the nodes.
//! let d = spectral_diff_matrix(&tau)?;
//! for i in 0..8 {
//!     let row: f64 = (0..8).map(|j| d[(i, j)] * tau[j].powi(3)).sum();
//!     assert!((row - 3.0 * tau[i] * tau[i]).abs() < 1e-12);
//! }
//! # Ok::<(), mercury::Error>(())
//! ```
//!
//! [`Float`]: crate::Float

use std::f64::consts::PI;

use crate::{Error, Matrix, Result};

/// Newton iterations for nodes; quadratic convergence needs far fewer.
const MAX_NEWTON: usize = 100;

/// `n` as a float. Node counts are far below 2⁵³.
#[allow(clippy::cast_precision_loss)]
const fn real(n: usize) -> f64 {
    n as f64
}

/// The Legendre polynomial `P_n(x)` and its derivative `P'_n(x)`, by the
/// three-term recurrence.
///
/// At `x = ±1` the derivative is the closed form `(±1)^(n+1) n(n+1)/2`.
pub fn legendre_poly(n: usize, x: f64) -> (f64, f64) {
    match n {
        0 => return (1.0, 0.0),
        1 => return (x, 1.0),
        _ => {}
    }
    let (mut p_prev, mut p) = (1.0, x);
    for k in 1..n {
        let k = real(k);
        let next = ((2.0 * k + 1.0) * x * p - k * p_prev) / (k + 1.0);
        p_prev = p;
        p = next;
    }
    let nf = real(n);
    let derivative = if (1.0 - x.abs()).abs() < 64.0 * f64::EPSILON {
        let endpoint = 0.5 * nf * (nf + 1.0);
        if x > 0.0 || !n.is_multiple_of(2) {
            endpoint
        } else {
            -endpoint
        }
    } else {
        nf * (x * p - p_prev) / (x * x - 1.0)
    };
    (p, derivative)
}

/// Gauss-Legendre nodes (ascending) and weights on `[-1, 1]`: `n` points,
/// exact for polynomials of degree `2n - 1`.
///
/// # Errors
/// [`Error::Invalid`] if `n` is zero.
pub fn gauss_legendre_rule(n: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    if n == 0 {
        return Err(Error::Invalid(
            "gauss_legendre_rule: need at least 1 point".to_owned(),
        ));
    }
    let mut nodes = vec![0.0; n];
    let mut weights = vec![0.0; n];
    // Roots of P_n by Newton from Tricomi's estimate, largest first; the
    // rule is symmetric, so solve half and mirror.
    for i in 0..n.div_ceil(2) {
        let mut z = (PI * (real(i) + 0.75) / (real(n) + 0.5)).cos();
        for _ in 0..MAX_NEWTON {
            let (p, dp) = legendre_poly(n, z);
            let delta = p / dp;
            z -= delta;
            if delta.abs() < 4.0 * f64::EPSILON {
                break;
            }
        }
        if 2 * i + 1 == n {
            z = 0.0;
        }
        let dp = legendre_poly(n, z).1;
        let w = 2.0 / ((1.0 - z * z) * dp * dp);
        nodes[i] = -z;
        nodes[n - 1 - i] = z;
        weights[i] = w;
        weights[n - 1 - i] = w;
    }
    Ok((nodes, weights))
}

/// Legendre-Gauss-Lobatto nodes on `[-1, 1]`, ascending: `±1` and the
/// roots of `P'_{n-1}`. [`lgl_rule`] adds the quadrature weights.
///
/// # Errors
/// [`Error::Invalid`] if `n < 2`.
pub fn lgl_nodes(n: usize) -> Result<Vec<f64>> {
    at_least_two("lgl_nodes", n)?;
    let degree = n - 1;
    let nd = real(degree);
    let mut nodes = vec![0.0; n];
    nodes[0] = -1.0;
    nodes[n - 1] = 1.0;
    // Interior roots by Newton from the Chebyshev-Gauss-Lobatto points,
    // which interlace them; solve the upper half and mirror.
    for j in 1..n.div_ceil(2) {
        let mut x = (PI * real(j) / nd).cos();
        for _ in 0..MAX_NEWTON {
            let (p, dp) = legendre_poly(degree, x);
            let ddp = (2.0 * x * dp - nd * (nd + 1.0) * p) / (1.0 - x * x);
            let delta = dp / ddp;
            x -= delta;
            if delta.abs() < 4.0 * f64::EPSILON {
                break;
            }
        }
        nodes[j] = -x;
        nodes[n - 1 - j] = x;
    }
    if !n.is_multiple_of(2) {
        nodes[n / 2] = 0.0;
    }
    Ok(nodes)
}

/// LGL nodes and quadrature weights `2 / (n(n-1) P_{n-1}(x_i)²)`; exact
/// for polynomials of degree `2n - 3`.
///
/// # Errors
/// [`Error::Invalid`] if `n < 2`.
pub fn lgl_rule(n: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    let nodes = lgl_nodes(n)?;
    let scale = 2.0 / (real(n) * real(n - 1));
    let weights = nodes
        .iter()
        .map(|&x| {
            let p = legendre_poly(n - 1, x).0;
            scale / (p * p)
        })
        .collect();
    Ok((nodes, weights))
}

/// Chebyshev-Gauss-Lobatto nodes `-cos(π j / (n-1))` on `[-1, 1]`,
/// ascending. [`cgl_rule`] adds the quadrature weights.
///
/// # Errors
/// [`Error::Invalid`] if `n < 2`.
pub fn cgl_nodes(n: usize) -> Result<Vec<f64>> {
    at_least_two("cgl_nodes", n)?;
    let m = n - 1;
    // sin of a symmetric angle keeps the nodes exactly antisymmetric and
    // the midpoint exactly zero.
    Ok((0..n)
        .map(|j| (PI * (2.0 * real(j) - real(m)) / (2.0 * real(m))).sin())
        .collect())
}

/// CGL nodes and Clenshaw-Curtis weights; exact for polynomials of degree
/// `n - 1`.
///
/// # Errors
/// [`Error::Invalid`] if `n < 2`.
pub fn cgl_rule(n: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    let nodes = cgl_nodes(n)?;
    let intervals = n - 1;
    let even = intervals.is_multiple_of(2);
    let m = real(intervals);
    let mut weights = vec![0.0; n];
    // Waldvogel's closed form, as in Trefethen's `clencurt`.
    let end = if even {
        1.0 / (m * m - 1.0)
    } else {
        1.0 / (m * m)
    };
    weights[0] = end;
    weights[intervals] = end;
    // The weights are symmetric; compute the lower half and mirror.
    for j in 1..=intervals / 2 {
        let theta = PI * real(j) / m;
        let mut sum = 1.0;
        for k in 1..=(intervals - 1) / 2 {
            let k = real(k);
            sum -= 2.0 * (2.0 * k * theta).cos() / (4.0 * k * k - 1.0);
        }
        if even {
            sum -= (m * theta).cos() / (m * m - 1.0);
        }
        weights[j] = 2.0 * sum / m;
        weights[intervals - j] = weights[j];
    }
    Ok((nodes, weights))
}

/// Barycentric weights `λ_j ∝ 1 / Π_{k≠j} (x_j - x_k)` for interpolation on
/// `nodes`.
///
/// The weights are scaled by a common factor, `(4 / (max - min))^(n-1)`, so
/// they stay in floating-point range for many nodes on any interval. Every
/// barycentric formula uses ratios of weights, so the factor cancels.
///
/// # Errors
/// [`Error::Invalid`] if there are fewer than two nodes, or any node is not
/// finite or repeats.
pub fn barycentric_weights(nodes: &[f64]) -> Result<Vec<f64>> {
    validate_nodes("barycentric_weights", nodes)?;
    let (lo, hi) = nodes
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &x| {
            (lo.min(x), hi.max(x))
        });
    let capacity = 4.0 / (hi - lo);
    Ok(nodes
        .iter()
        .enumerate()
        .map(|(j, &xj)| {
            let product = nodes
                .iter()
                .enumerate()
                .filter(|&(k, _)| k != j)
                .fold(1.0, |acc, (_, &xk)| acc * (xj - xk) * capacity);
            1.0 / product
        })
        .collect())
}

/// The `j`-th Lagrange basis polynomial of `nodes` at `s`, in barycentric
/// form; exactly `1` or `0` at a node.
///
/// # Errors
/// [`Error::Shape`] if `weights` and `nodes` differ in length;
/// [`Error::Invalid`] if there are fewer than two nodes or `j` is out of
/// range.
pub fn barycentric_basis_eval(nodes: &[f64], weights: &[f64], j: usize, s: f64) -> Result<f64> {
    at_least_two("barycentric_basis_eval", nodes.len())?;
    crate::error::expect_len(
        || "barycentric_basis_eval: weights".to_owned(),
        nodes.len(),
        weights.len(),
    )?;
    if j >= nodes.len() {
        return Err(Error::Invalid(format!(
            "barycentric_basis_eval: basis index {j} out of range for {} nodes",
            nodes.len()
        )));
    }
    Ok(basis(nodes, weights, s, |k, value| (k == j).then_some(value)).unwrap_or(0.0))
}

/// Spectral differentiation matrix `D` on `nodes`: `(D f)_i` is the
/// derivative at `x_i` of the polynomial interpolating `f`, exact for
/// polynomials of degree below `nodes.len()`.
///
/// Off-diagonal entries are `(λ_j / λ_i) / (x_i - x_j)`; each diagonal entry
/// is minus its row's off-diagonal sum, so constants differentiate to zero
/// exactly.
///
/// # Errors
/// As [`barycentric_weights`].
pub fn spectral_diff_matrix(nodes: &[f64]) -> Result<Matrix> {
    let lambda = barycentric_weights(nodes)?;
    let n = nodes.len();
    let mut d = vec![0.0; n * n];
    for i in 0..n {
        let mut diagonal = 0.0;
        for j in (0..n).filter(|&j| j != i) {
            let dij = (lambda[j] / lambda[i]) / (nodes[i] - nodes[j]);
            d[j * n + i] = dij;
            diagonal -= dij;
        }
        d[i * n + i] = diagonal;
    }
    Matrix::from_column_major(n, n, d)
}

/// Birkhoff integration matrix `B` on `nodes`.
///
/// `B_ij = ∫_{x_0}^{x_i} ℓ_j(s) ds`, with `ℓ_j` the Lagrange basis. `(B f)_i`
/// integrates the polynomial interpolating `f` from the first node to
/// `x_i`, exactly for polynomials of degree below `nodes.len()`.
///
/// Each integral uses Gauss-Legendre quadrature with enough points to be
/// exact for the degree `n - 1` integrand.
///
/// # Errors
/// As [`barycentric_weights`].
pub fn birkhoff_integration_matrix(nodes: &[f64]) -> Result<Matrix> {
    let lambda = barycentric_weights(nodes)?;
    let n = nodes.len();
    let (quad_x, quad_w) = gauss_legendre_rule((n / 2 + 2).max(8))?;
    let a = nodes[0];
    let mut b = vec![0.0; n * n];
    for i in 0..n {
        let half = 0.5 * (nodes[i] - a);
        let mid = 0.5 * (nodes[i] + a);
        for (&xq, &wq) in quad_x.iter().zip(&quad_w) {
            let weight = half * wq;
            basis(nodes, &lambda, mid + half * xq, |j, value| {
                b[j * n + i] += weight * value;
                None::<()>
            });
        }
    }
    Matrix::from_column_major(n, n, b)
}

/// Visits every Lagrange basis value `(j, ℓ_j(s))` until `visit` returns
/// `Some`. At a node only that node's basis is visited, with value `1`.
fn basis<R>(
    nodes: &[f64],
    lambda: &[f64],
    s: f64,
    mut visit: impl FnMut(usize, f64) -> Option<R>,
) -> Option<R> {
    let tol = 128.0 * f64::EPSILON * (1.0 + s.abs());
    if let Some(k) = nodes.iter().position(|&x| (s - x).abs() <= tol) {
        return visit(k, 1.0);
    }
    let denominator: f64 = nodes.iter().zip(lambda).map(|(&x, &l)| l / (s - x)).sum();
    nodes
        .iter()
        .zip(lambda)
        .enumerate()
        .find_map(|(j, (&x, &l))| visit(j, (l / (s - x)) / denominator))
}

fn at_least_two(what: &str, n: usize) -> Result<()> {
    if n < 2 {
        return Err(Error::Invalid(format!(
            "{what}: need at least 2 nodes, got {n}"
        )));
    }
    Ok(())
}

fn validate_nodes(what: &str, nodes: &[f64]) -> Result<()> {
    at_least_two(what, nodes.len())?;
    if let Some(x) = nodes.iter().find(|x| !x.is_finite()) {
        return Err(Error::Invalid(format!("{what}: node {x} is not finite")));
    }
    let mut sorted = nodes.to_vec();
    sorted.sort_by(f64::total_cmp);
    // `==`, not `total_cmp`: -0.0 and 0.0 are the same node.
    #[allow(clippy::float_cmp)]
    if let Some(&[x, _]) = sorted.windows(2).find(|pair| pair[0] == pair[1]) {
        return Err(Error::Invalid(format!(
            "{what}: node {x} appears more than once"
        )));
    }
    Ok(())
}
