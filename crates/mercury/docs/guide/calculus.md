# Calculus and sampled data

Mercury has calculus at three levels:

- **Sampled data** in model code: differences, trapezoidal integrals,
  gradients and finite-difference stencils over slices of any `Scalar`, so a
  traced trajectory can be integrated and differentiated like a native one.
- **Spectral setup**: orthogonal polynomials, Gauss and Lobatto rules and
  spectral matrices, the `f64` constants that pseudospectral
  [transcriptions](transcription.md) are built from.
- **Definite integrals** of functions: adaptive Gauss-Kronrod on `f64`, and
  a differentiable integral `Function` through CasADi.

## Point distributions

The [spacing functions](../../api/mercury/fn.linspace.html) take `n >= 2`
and return exactly `n` points with the endpoints placed exactly, and are generic, so endpoints
can be decision variables.

| Function | Distribution |
| --- | --- |
| [`linspace`](../../api/mercury/fn.linspace.html) | Uniform |
| [`cosine_spacing`](../../api/mercury/fn.cosine_spacing.html) | Clustered at both ends (Chebyshev-like) |
| [`sinspace`](../../api/mercury/fn.sinspace.html) | Clustered at one end |
| [`logspace`](../../api/mercury/fn.logspace.html), [`geomspace`](../../api/mercury/fn.geomspace.html) | Logarithmic, by exponent or by endpoint |

## Integrals and derivatives of samples

| Function | Gives |
| --- | --- |
| [`diff`](../../api/mercury/fn.diff.html) | Adjacent differences |
| [`trapz`](../../api/mercury/fn.trapz.html), [`cumtrapz`](../../api/mercury/fn.cumtrapz.html) | Trapezoidal integral, total or running |
| [`gradient`](../../api/mercury/fn.gradient.html), [`gradient_periodic`](../../api/mercury/fn.gradient_periodic.html) | First or second derivative at every sample, by [`Order`](../../api/mercury/enum.Order.html) |
| [`forward_difference`](../../api/mercury/fn.forward_difference.html), [`backward_difference`](../../api/mercury/fn.backward_difference.html), [`central_difference`](../../api/mercury/fn.central_difference.html) | One-sided and centered difference quotients |
| [`finite_difference_coefficients`](../../api/mercury/fn.finite_difference_coefficients.html) | Fornberg weights for any derivative on any stencil |
| [`integrate_discrete_intervals`](../../api/mercury/fn.integrate_discrete_intervals.html) | Interval integrals by local polynomial reconstruction ([`DiscreteMethod`](../../api/mercury/enum.DiscreteMethod.html)) |
| [`integrate_discrete_squared_curvature`](../../api/mercury/fn.integrate_discrete_squared_curvature.html) | `∫ f''²`, to regularize smooth curves |
| [`integration_defects`](../../api/mercury/fn.integration_defects.html) | Collocation defects `x[i+1] - x[i] - ∫ẋ`, by [`IntegrationMethod`](../../api/mercury/enum.IntegrationMethod.html) |

Samples sit on a [`Grid`](../../api/mercury/enum.Grid.html): either
`Grid::Uniform(h)` or `Grid::Points(&x)`.

```rust
use mercury::{Grid, finite_difference_coefficients, linspace, trapz};

// ∫₀¹ x² dx = 1/3; the trapezoidal error on 101 points is about 1.7e-5.
let x = linspace(0.0, 1.0, 101)?;
let y: Vec<f64> = x.iter().map(|x| x * x).collect();
let integral = trapz(&y, Grid::Points(&x))?;
assert!((integral - 1.0 / 3.0).abs() < 2e-5);

// The classic second-derivative stencil (1, -2, 1).
let w = finite_difference_coefficients(&[-1.0, 0.0, 1.0], 0.0, 2)?;
assert!((w[0] - 1.0).abs() < 1e-12 && (w[1] + 2.0).abs() < 1e-12);
# Ok::<(), mercury::Error>(())
```

Because the functions are generic, the same `trapz` over a traced trajectory
is an exact, differentiable expression in the decision variables: this is
how [`Opti`](optimization.md) objectives integrate a cost along a path.

## Spectral setup

[`spectral`](../../api/mercury/spectral/index.html) is `f64` setup code on
`[-1, 1]`:

- [`legendre_poly`](../../api/mercury/spectral/fn.legendre_poly.html):
  value and derivative of `Pₙ`.
- Rules: [`gauss_legendre_rule`](../../api/mercury/spectral/fn.gauss_legendre_rule.html),
  [`lgl_rule`](../../api/mercury/spectral/fn.lgl_rule.html) (Legendre-Gauss-Lobatto)
  and [`cgl_rule`](../../api/mercury/spectral/fn.cgl_rule.html) (Chebyshev-Gauss-Lobatto).
- Interpolation: [`barycentric_weights`](../../api/mercury/spectral/fn.barycentric_weights.html)
  and [`barycentric_basis_eval`](../../api/mercury/spectral/fn.barycentric_basis_eval.html).
- Matrices: [`spectral_diff_matrix`](../../api/mercury/spectral/fn.spectral_diff_matrix.html)
  and [`birkhoff_integration_matrix`](../../api/mercury/spectral/fn.birkhoff_integration_matrix.html).

Map a rule to `[a, b]` with `t = (b - a)/2 · τ + (a + b)/2`, scaling weights
and the integration matrix by `(b - a)/2` and the differentiation matrix by
`2/(b - a)`.

## Definite integrals

- [`quad::quad`](../../api/mercury/quad/fn.quad.html) integrates an `f64`
  closure by adaptive Gauss-Kronrod with absolute and relative tolerances
  ([`QuadOptions`](../../api/mercury/quad/struct.QuadOptions.html)) and
  reports the error estimate and evaluation count. It fails rather than
  return a value whose *estimated* error misses the tolerance; like any
  adaptive rule, it can still miss a feature narrower than its nodes.
- [`Function::definite_integral`](../../api/mercury/struct.Function.html#method.definite_integral)
  turns a traced integrand into a `Function` of its parameters, integrated
  by one of CasADi's ODE solvers, so the integral can be differentiated and
  used inside optimization.

For expectations over random inputs, see
[Uncertainty quantification](uncertainty.md).

## Example

`spectral_convergence` compares the error of pseudospectral and direct
collocation against node count, using the spectral setup above:

```rust,ignore
{{#include ../../examples/spectral_convergence.rs}}
```
