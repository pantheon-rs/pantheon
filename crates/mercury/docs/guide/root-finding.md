# Root finding and implicit functions

Square nonlinear systems `F(x) = 0` show up as trim conditions, equilibrium
states, implicit integrator stages and constraint projections. Mercury
solves them two ways:

| Need | Use | Derivatives of the solution |
| --- | --- | --- |
| A numeric answer, robustly, from a poor guess | [`root::RootSolver`](../../api/mercury/root/struct.RootSolver.html) or [`solve_root`](../../api/mercury/root/fn.solve_root.html) | None: the solution is plain `f64` (the solver itself uses the residual's Jacobian) |
| A solution `x(p)` that composes and differentiates | [`Function::implicit`](../../api/mercury/struct.Function.html#method.implicit) | Implicit function theorem |

Both take the residual as a traced [`Function`](tracing.md), so the residual
is ordinary generic model code.

## Numeric root finding

[`RootSolver::new`](../../api/mercury/root/struct.RootSolver.html#method.new)
builds the residual's Jacobian once; each
[`solve`](../../api/mercury/root/struct.RootSolver.html#method.solve) then
runs natively on `f64`. The default
[`RootStrategy::Auto`](../../api/mercury/root/enum.RootStrategy.html) runs
four globalization stages in order until one converges, each starting where
the last stopped, within one iteration budget:

1. trust-region Newton (Levenberg-Marquardt damping),
2. line-search Newton with Armijo backtracking,
3. Broyden quasi-Newton updates with periodic exact Jacobians,
4. pseudo-transient continuation, backward Euler on `x' = -F(x)` with a
   growing step.

Pick a single stage with the other `RootStrategy` variants, and tune
tolerances, budgets and the line search in
[`RootOptions`](../../api/mercury/root/struct.RootOptions.html).

```rust
use mercury::Function;
use mercury::root::{RootOptions, solve_root};

// x³ = 2.
let f = Function::trace("cube", &[("x", 1)], &["r"], |a| {
    let x = a[0][0];
    vec![vec![x * x * x - 2.0]]
})?;
let report = solve_root(&f, &[1.0], RootOptions::default())?;
assert!((report.x[0] - 2.0_f64.cbrt()).abs() < 1e-9);
# Ok::<(), mercury::Error>(())
```

The [`RootReport`](../../api/mercury/root/struct.RootReport.html) records
every stage that ran
([`StageReport`](../../api/mercury/root/struct.StageReport.html)): method,
iterations, residual norms. Non-convergence is `Error::NoConvergence`
carrying the report, whose `x` is the best iterate found, so a failed solve
still tells you where it got stuck.

## Implicit functions

[`Function::implicit`](../../api/mercury/struct.Function.html#method.implicit)
turns a residual `G(x, p) = 0` into a function `p -> x(p)`, solved by
CasADi's Newton rootfinder from a fixed guess. The rootfinder enters the
graph as one call node, so the result:

- evaluates on the virtual machine,
- composes inside other traces through `call`, and
- differentiates by the implicit function theorem,
  `dx/dp = -G_x⁻¹ G_p`, at the solution.

This is how to put an equilibrium or trim solve inside an optimization or a
sensitivity analysis. Tune Newton's tolerance and iteration limit with
[`ImplicitOptions`](../../api/mercury/struct.ImplicitOptions.html). Code
generation does not cover the rootfinder, so `compile` on an implicit
function fails with `Error::Compile`. A non-converged evaluation fails; it
never returns a partial solution.

## Large systems

For a large residual, look at its structure first: the
[structure guide](structure.md) covers block-triangular decomposition and
alias elimination, which split one big system into a sequence of small ones.
For the linear solves inside a custom Newton method on large `f64` systems,
see [`linsolve`](linear-algebra.md#large-numeric-systems).
