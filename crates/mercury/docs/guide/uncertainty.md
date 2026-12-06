# Uncertainty quantification

When a model's inputs are random (a mass known to ±5 %, a drag coefficient
with a distribution, wind as a Gaussian), the questions become statistical:
what are the mean and variance of the output, and how do they depend on
design parameters? Mercury answers them with deterministic quadrature and
polynomial chaos, after Metis' `Quadrature.hpp` and `PolynomialChaos.hpp`.

Both are `f64` setup (nodes, weights, bases) applied to generic model code,
so the model's sample values may be traced: the estimated mean and
variance are then differentiable expressions in the model's parameters,
ready for robust optimization with [`Opti`](optimization.md). They are
estimates, exact only when the integrand is a polynomial the rule or
truncation covers, so check them against a higher order before trusting a
small difference.

## Distributions

[`Distribution`](../../api/mercury/quadrature/enum.Distribution.html) names
the input's probability measure, with these conventions:

| Variant | Support | Density ∝ | Textbook equivalent |
| --- | --- | --- | --- |
| `Normal` | ℝ | `e^{-x²/2}` | `N(0, 1)` |
| `Uniform` | `[-1, 1]` | `1` | `U(-1, 1)` |
| `Beta { alpha, beta }` | `[-1, 1]` | `(1 - x)^alpha (1 + x)^beta` | `X = 2U - 1`, `U ~ Beta(beta + 1, alpha + 1)` |
| `Gamma { alpha }` | `[0, ∞)` | `x^alpha e^{-x}` | `Gamma(shape alpha + 1, scale 1)` |

Map physical inputs onto these in model code, for example
`mass = m0 * (1 + 0.05 * x)` for a uniform ±5 % mass.
[`moment`](../../api/mercury/quadrature/enum.Distribution.html#method.moment)
gives exact raw moments for checking rules.

## Quadrature on probability measures

Every rule integrates against a probability measure, so its weights sum to
1 and `Σ wᵢ f(xᵢ)` approximates `E[f(X)]`.

| Function | Gives |
| --- | --- |
| [`stochastic_quadrature_rule`](../../api/mercury/quadrature/fn.stochastic_quadrature_rule.html) | A 1-D rule with `n` points, by [`RuleFamily`](../../api/mercury/quadrature/enum.RuleFamily.html): Gauss (Golub-Welsch) for any distribution; Clenshaw-Curtis for bounded ones (uniform, beta); Gauss-Kronrod for uniform only, with 7 or 15 points |
| [`stochastic_quadrature_level`](../../api/mercury/quadrature/fn.stochastic_quadrature_level.html) | A 1-D rule by refinement level; nested (later levels reuse earlier nodes) for Clenshaw-Curtis, not for Gauss |
| [`tensor_product_quadrature`](../../api/mercury/quadrature/fn.tensor_product_quadrature.html) | The full grid over several inputs; cost grows exponentially with dimension |
| [`smolyak_sparse_grid`](../../api/mercury/quadrature/fn.smolyak_sparse_grid.html) | A Smolyak sparse grid ([`SmolyakOptions`](../../api/mercury/quadrature/struct.SmolyakOptions.html)), far fewer points in higher dimensions |
| [`gauss_from_jacobi_matrix`](../../api/mercury/quadrature/fn.gauss_from_jacobi_matrix.html) | A Gauss rule from any three-term recurrence |

```rust
use mercury::quadrature::{Distribution, RuleFamily, stochastic_quadrature_rule,
    tensor_product_quadrature};

// E[(X + Y)²] = 2 for independent standard normals; 3 Gauss points per
// dimension are exact for this quadratic.
let rule = stochastic_quadrature_rule(Distribution::Normal, 3, RuleFamily::Gauss)?;
let grid = tensor_product_quadrature(&[rule.clone(), rule])?;
let mean: f64 = grid.points.iter().zip(&grid.weights)
    .map(|(p, w)| w * (p[0] + p[1]).powi(2))
    .sum();
assert!((mean - 2.0).abs() < 1e-12);
# Ok::<(), mercury::Error>(())
```

## Polynomial chaos expansions

A [`PceBasis`](../../api/mercury/pce/struct.PceBasis.html) is a truncated
set of products of orthogonal polynomials, one family per input matched to
its distribution: Hermite for normal, Legendre for uniform, Jacobi for beta
and Laguerre for gamma inputs. [`Truncation`](../../api/mercury/pce/enum.Truncation.html)
keeps total-order (the default) or tensor-product terms.

Fit the coefficients of a model's output by:

- [`projection_coefficients`](../../api/mercury/pce/struct.PceBasis.html#method.projection_coefficients):
  quadrature projection, given samples on a quadrature grid, or
- [`regression_coefficients`](../../api/mercury/pce/struct.PceBasis.html#method.regression_coefficients):
  least squares on scattered samples. It needs at least as many samples as
  basis terms and, with `ridge` 0, a full-rank design; a positive `ridge`
  regularizes a rank-deficient one.

Then [`mean`](../../api/mercury/pce/struct.PceBasis.html#method.mean) and
[`variance`](../../api/mercury/pce/struct.PceBasis.html#method.variance)
read the statistics off the coefficients, and
[`evaluate`](../../api/mercury/pce/struct.PceBasis.html#method.evaluate)
uses the expansion as a cheap surrogate of the model. Coefficients and
statistics are generic over `Scalar`, so they trace when the samples do.
The [`pce` module docs](../../api/mercury/pce/index.html) fit `exp(ξ)` for a
normal `ξ` and recover its mean and variance.
