# Optimization with `Opti`

[`Opti`](../../api/mercury/opti/struct.Opti.html) states a nonlinear program
in generic model code and solves it with IPOPT by default, after CasADi's
Opti stack and Metis' `Opti`. Decision variables and parameters are ordinary
[`Sym`](../../api/mercury/struct.Sym.html)s, so the objective and
constraints come from the same `Scalar` functions that simulate natively,
and the optimum can be checked by running them on `f64`.

## A first problem

```rust
use mercury::Scalar;
use mercury::opti::{Opti, SolveOptions, Var};

/// Squared distance from (1, 2).
fn distance2<T: Scalar>(x: T, y: T) -> T {
    (x - 1.0).powi(2) + (y - 2.0).powi(2)
}

// The closest point to (1, 2) on the line x + y = 1 is (0, 1).
let mut opti = Opti::new();
let x = opti.variable(Var::new(0.0))?;
let y = opti.variable(Var::new(0.0))?;
opti.minimize(distance2(x, y));
opti.subject_to_eq(x + y, 1.0)?;
let sol = opti.solve(&SolveOptions::default())?;

let (xs, ys) = (sol.value(x)?, sol.value(y)?);
assert!(xs.abs() < 1e-6 && (ys - 1.0).abs() < 1e-6);
// The same model function evaluates the optimum natively.
assert!((distance2(xs, ys) - 2.0).abs() < 1e-6);
# Ok::<(), mercury::Error>(())
```

## Variables

A [`Var`](../../api/mercury/opti/struct.Var.html) describes one or more
variables before they are created:

- `Var::new(init)`, `Var::vector(n, init)` and `Var::from_guess(&[..])` set
  the size and initial guess.
- `.bounds(lo, hi)`, `.lower(lo)` and `.upper(hi)` pass simple bounds to the
  solver, which handles them more cheaply than general constraints.
- `.scale(s)` gives the typical magnitude; the solver works on `x / s`.
- `.category("Wing")` groups variables; `.freeze()` fixes a variable at its
  guess. [`Opti::with_frozen_categories`](../../api/mercury/opti/struct.Opti.html#method.with_frozen_categories)
  freezes whole groups, for solving a subsystem with the rest held fixed.

[`variable`](../../api/mercury/opti/struct.Opti.html#method.variable) returns
one `Sym`, [`variables`](../../api/mercury/opti/struct.Opti.html#method.variables)
a `Vec<Sym>`. [`parameter`](../../api/mercury/opti/struct.Opti.html#method.parameter)
creates a value that is fixed during a solve but can be changed between
solves with [`set_value`](../../api/mercury/opti/struct.Opti.html#method.set_value).

## Objectives and constraints

- [`minimize`](../../api/mercury/opti/struct.Opti.html#method.minimize) /
  [`maximize`](../../api/mercury/opti/struct.Opti.html#method.maximize), and
  the `_scaled` forms for objectives far from order one.
- [`subject_to_eq`](../../api/mercury/opti/struct.Opti.html#method.subject_to_eq),
  [`subject_to_le`](../../api/mercury/opti/struct.Opti.html#method.subject_to_le),
  [`subject_to_ge`](../../api/mercury/opti/struct.Opti.html#method.subject_to_ge),
  and [`subject_to`](../../api/mercury/opti/struct.Opti.html#method.subject_to)
  with a [`Constraint`](../../api/mercury/opti/struct.Constraint.html) built by
  `eq`, `le`, `ge` or `between`, optionally scaled.
- [`subject_to_bounds`](../../api/mercury/opti/struct.Opti.html#method.subject_to_bounds),
  `subject_to_lower` and `subject_to_upper` for many expressions at once.
- [`derivative_of`](../../api/mercury/opti/struct.Opti.html#method.derivative_of)
  and [`constrain_derivative`](../../api/mercury/opti/struct.Opti.html#method.constrain_derivative)
  tie a vector of variables to the derivative of another along a grid, by
  the [`integration_defects`](../../api/mercury/fn.integration_defects.html)
  rules. This is the building block of hand-written transcriptions; the
  [transcription guide](transcription.md) packages the common ones.

Value-dependent logic in objectives and constraints uses the
[branching functions](branching.md); prefer the smooth surrogates where a
kink would stall the solver.

## Solving

[`SolveOptions`](../../api/mercury/opti/struct.SolveOptions.html) chooses
the [`Solver`](../../api/mercury/opti/enum.Solver.html) (`Ipopt`, `Snopt` or
`QpOases`; [`solver_available`](../../api/mercury/opti/fn.solver_available.html)
checks whether the CasADi build has it), iteration and time limits, the
tolerance, verbosity, and solver-specific settings in
[`IpoptOptions`](../../api/mercury/opti/struct.IpoptOptions.html) (linear
solver, barrier strategy) and
[`SnoptOptions`](../../api/mercury/opti/struct.SnoptOptions.html).

A [`Solution`](../../api/mercury/opti/struct.Solution.html) evaluates any
expression of the problem at the optimum with
[`value`](../../api/mercury/opti/struct.Solution.html#method.value) and
[`values`](../../api/mercury/opti/struct.Solution.html#method.values), and
reports the objective, iteration count and solver statistics. A solve that
does not converge is an error, never a silently returned last iterate.

## Scaling diagnostics

Badly scaled problems are the most common reason IPOPT struggles.
[`Opti::analyze_scaling`](../../api/mercury/opti/struct.Opti.html#method.analyze_scaling)
reports the magnitudes of variables, the objective and constraints at the
initial guess, relative to the scales the solver sees, and flags issues by
[`ScalingLevel`](../../api/mercury/opti/enum.ScalingLevel.html). The
[`ScalingReport`](../../api/mercury/opti/struct.ScalingReport.html) prints as
a table. Fix flagged items with `Var::scale`, scaled constraints and
`minimize_scaled`.

## Parametric sweeps

[`solve_sweep`](../../api/mercury/opti/struct.Opti.html#method.solve_sweep)
solves once per value of a parameter. A solve that follows a converged one
warm-starts from its primal and dual point; the first solve, and any solve
right after a failed point, starts cold from the initial guesses. Failures
of individual points are recorded in the
[`SweepResult`](../../api/mercury/opti/struct.SweepResult.html) instead of
aborting the sweep, so order the values so that neighbours are close.

## Examples

`rosenbrock` covers unconstrained, constrained, N-dimensional and badly
scaled problems:

```rust,ignore
{{#include ../../examples/rosenbrock.rs}}
```

`drag_optimization`, `beam_deflection` and `parametric_sweep` are larger
problems; see [Examples](../examples.md).
