# ODEs and integrators

Mercury integrates ordinary differential equations four ways. Pick by what
the result is for:

| Need | Use | Runs on |
| --- | --- | --- |
| Model code that steps its own loop (fixed `dt`) | [`integrator`](../../api/mercury/integrator/index.html) steps | `f64` and traced: the loop unrolls into the graph |
| Fast, accurate simulation with adaptive steps | [`ivp::solve_ivp`](../../api/mercury/ivp/fn.solve_ivp.html) | `f64` only, no CasADi |
| Second-order systems `q'' = a(t, q)` at fixed substeps | [`solve_second_order_ivp`](../../api/mercury/ivp/fn.solve_second_order_ivp.html) | `f64` only |
| A solve that must be differentiated or optimized through | [`Function::integrator`](../../api/mercury/struct.Function.html#method.integrator) | CasADi's CVODES, IDAS, RK or collocation |
| Stiff or singular-mass systems `M y' = f` | [`solve_ivp_mass_matrix`](../../api/mercury/ivp/fn.solve_ivp_mass_matrix.html) (fixed substeps) or [`Function::mass_matrix_integrator`](../../api/mercury/struct.Function.html#method.mass_matrix_integrator) (differentiable; adaptive with IDAS, fixed steps with collocation) | Numeric or differentiable |

## Fixed-step steps in model code

[`euler_step`](../../api/mercury/integrator/fn.euler_step.html),
[`rk2_step`](../../api/mercury/integrator/fn.rk2_step.html),
[`rk4_step`](../../api/mercury/integrator/fn.rk4_step.html) and
[`rk45_step`](../../api/mercury/integrator/fn.rk45_step.html) (with an
embedded error estimate) take one step of `x' = f(t, x)`.
[`stormer_verlet_step`](../../api/mercury/integrator/fn.stormer_verlet_step.html)
(symplectic) and [`rkn4_step`](../../api/mercury/integrator/fn.rkn4_step.html)
(Runge-Kutta-Nyström) step second-order systems `q'' = a(t, q)` directly.

The dynamics closure is generic in nothing but its scalar, so the same step
runs natively and, inside a trace, unrolls `n` steps into `n` copies of the
stages. That makes these the right tool for small, fixed-horizon models
whose sensitivities you want exactly, as in the `flight` example.

## Adaptive simulation

[`solve_ivp`](../../api/mercury/ivp/fn.solve_ivp.html) is Dormand-Prince
5(4) with error control and dense output at requested times, after Metis'
`solve_ivp`. [`IvpOptions`](../../api/mercury/ivp/struct.IvpOptions.html)
sets tolerances, step limits and the evaluation budget, and the
[`IvpSolution`](../../api/mercury/ivp/struct.IvpSolution.html) reports the
step and rejection counts.

The other two solvers step at fixed substeps without error control, so
check convergence by refining `substeps`:

- [`solve_second_order_ivp`](../../api/mercury/ivp/fn.solve_second_order_ivp.html)
  integrates `q'' = a(t, q)` without doubling the state, by
  [`SecondOrderMethod`](../../api/mercury/ivp/enum.SecondOrderMethod.html),
  with `substeps` per output interval in
  [`SecondOrderOptions`](../../api/mercury/ivp/struct.SecondOrderOptions.html).
- [`solve_ivp_mass_matrix`](../../api/mercury/ivp/fn.solve_ivp_mass_matrix.html)
  handles stiff `M(t, y) y' = f(t, y)`, singular `M` (index-1 DAEs)
  included, by implicit [`MassMatrixMethod`](../../api/mercury/ivp/enum.MassMatrixMethod.html)s,
  with `substeps` and Newton settings in
  [`MassMatrixOptions`](../../api/mercury/ivp/struct.MassMatrixOptions.html).

These never call CasADi. They fail rather than return a partial solution.

## Differentiable solves

[`Function::integrator`](../../api/mercury/struct.Function.html#method.integrator)
wraps a traced dynamics function `(t, x[, p]) -> ẋ` as a new `Function`
`(x0, p) -> x(grid)`. The solver enters the graph as one call node, so the
result evaluates, composes inside other traces through `call`, and
differentiates through the solver's own forward and adjoint sensitivities.

```rust
use mercury::{Function, OdeOptions};

// ẋ = -k x, so x(1) = x0 e^{-k} and ∂x(1)/∂k = -x0 e^{-k}.
let decay = Function::trace("decay", &[("t", 1), ("x", 1), ("k", 1)], &["xdot"], |a| {
    vec![vec![-a[2][0] * a[1][0]]]
})?;
let solve = Function::integrator("solve", &decay, 0.0, &[1.0], &OdeOptions::default())?;
let x1 = solve.eval(&[&[2.0], &[0.5]])?[0][0];
assert!((x1 - 2.0 * (-0.5f64).exp()).abs() < 1e-8);

let dx1_dk = solve.jacobian(0, 1)?.eval(&[&[2.0], &[0.5]])?[0][0];
assert!((dx1_dk + 2.0 * (-0.5f64).exp()).abs() < 1e-6);
# Ok::<(), mercury::Error>(())
```

[`OdeOptions`](../../api/mercury/struct.OdeOptions.html) selects the
[`OdeSolver`](../../api/mercury/enum.OdeSolver.html) (CVODES by default,
IDAS, fixed-step `Rk { steps }` or `Collocation { steps, degree }`), the
tolerances and the step limit. CasADi's integrators are not covered by code
generation, so `compile` on an integrator fails with `Error::Compile`;
evaluate it on the virtual machine instead.

[`Function::definite_integral`](../../api/mercury/struct.Function.html#method.definite_integral)
uses the same machinery to integrate a traced integrand.

## Forward or adjoint sensitivities

For a Jacobian of a long solve, forward sensitivities cost one solve per
input and adjoint sensitivities one backward solve per output, plus memory
for the forward trajectory.
[`select_sensitivity_regime`](../../api/mercury/fn.select_sensitivity_regime.html)
(and [`Function::sensitivity_regime`](../../api/mercury/struct.Function.html#method.sensitivity_regime))
recommends a [`SensitivityRegime`](../../api/mercury/enum.SensitivityRegime.html)
from the parameter and output counts, the horizon in steps, and whether the
system is stiff, against the parameter and horizon thresholds in
[`SensitivitySwitchOptions`](../../api/mercury/struct.SensitivitySwitchOptions.html),
including checkpointed adjoints with
[`Checkpointing`](../../api/mercury/struct.Checkpointing.html) settings to pass
back through `OdeOptions`.
[`Function::sensitivity_jacobian`](../../api/mercury/struct.Function.html#method.sensitivity_jacobian)
applies the recommendation's sweep direction. Checkpointing is an option of
the solve itself, so build the integrator with
[`OdeOptions::checkpointing`](../../api/mercury/struct.OdeOptions.html#structfield.checkpointing)
set to the recommendation's before taking the Jacobian.

## Example

`aircraft_attitudes` integrates a coordinated turn and differentiates the
final heading through the same model traced:

```rust,ignore
{{#include ../../examples/aircraft_attitudes.rs}}
```
