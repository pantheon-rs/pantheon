# Optimal control transcription

An optimal control problem asks for state and control histories `x(t)`,
`u(t)` that minimize a cost subject to dynamics `ẋ = f(x, u, t)`, boundary
conditions and path constraints. A transcription turns it into a finite
nonlinear program: states and controls at a set of nodes become
[`Opti`](optimization.md) decision variables, and the dynamics become
equality constraints.

[`transcription`](../../api/mercury/transcription/index.html) provides four
methods, after Metis' transcription suite. They share one base,
[`Transcription`](../../api/mercury/transcription/struct.Transcription.html),
which each method dereferences to, so boundary conditions, guesses and
trajectory access read the same whichever method you pick.

## The methods

| Method | Decision variables | Dynamics imposed by | Converges | Good for |
| --- | --- | --- | --- | --- |
| [`DirectCollocation`](../../api/mercury/transcription/struct.DirectCollocation.html) | States and controls at uniform nodes | Trapezoidal or Hermite-Simpson defects per interval ([`CollocationScheme`](../../api/mercury/transcription/enum.CollocationScheme.html)) | Algebraically in node count | Robust default; non-smooth controls |
| [`MultipleShooting`](../../api/mercury/transcription/struct.MultipleShooting.html) | States at interval boundaries, piecewise-constant controls | Continuity through an ODE solver per interval | To the integrator's tolerance | Stiff or long dynamics; smooth controls on few intervals |
| [`Pseudospectral`](../../api/mercury/transcription/struct.Pseudospectral.html) | States and controls at Gauss-Lobatto nodes ([`PseudospectralScheme`](../../api/mercury/transcription/enum.PseudospectralScheme.html)) | Spectral differentiation matrix | Exponentially, for smooth solutions | Smooth problems needing high accuracy |
| [`Birkhoff`](../../api/mercury/transcription/struct.Birkhoff.html) | States, controls and state derivatives at nodes | Integration matrix (integral form) | Exponentially, better conditioned at high node counts | Many nodes, where differentiation matrices become ill-conditioned |

## The workflow

Every method follows the same steps:

1. Create an `Opti` and, for a free final time, a time variable
   ([`FinalTime::Free`](../../api/mercury/transcription/enum.FinalTime.html));
   otherwise `FinalTime::Fixed(tf)`. A free final time is not bounded for
   you: constrain it above the start time (and below a sensible maximum).
2. Construct the method with the number of states and controls, the start
   time and its options.
3. `add_dynamics` with a closure `|x, u, t| -> ẋ`. Write it by calling the
   generic model, so the dynamics are the same code that simulates natively.
4. Fix boundary conditions with `set_initial_state`, `set_final_state` or
   their `_component` forms, and seed the solver with `guess_state` and
   `guess_control`.
5. Add path constraints on `state_trajectory(i)` and
   `control_trajectory(i)` with the usual `Opti` constraint calls.
6. Minimize a cost: `integrate(|x, u, t| ..)` for a running cost with the
   method's own quadrature (`MultipleShooting` has no `integrate`; carry the
   running cost as an extra state and minimize its final value), or the
   final time for minimum-time problems.
7. `opti.solve(..)` and read trajectories back with `sol.values(..)`.

```rust
use mercury::opti::{Opti, SolveOptions};
use mercury::transcription::{FinalTime, Pseudospectral, PseudospectralOptions};

// Move a unit mass from rest at 0 to rest at 1 in 2 s with least effort.
// The optimal control is u = 1.5 (1 - t), with cost ∫u² dt = 1.5; the
// solution is polynomial, so the pseudospectral answer is exact.
let mut opti = Opti::new();
let mut ps = Pseudospectral::new(
    &mut opti, 2, 1, 0.0, FinalTime::Fixed(2.0), &PseudospectralOptions::default(),
)?;
ps.add_dynamics(&mut opti, |x, u, _t| vec![x[1], u[0]])?;
ps.set_initial_state(&mut opti, &[0.0, 0.0])?;
ps.set_final_state(&mut opti, &[1.0, 0.0])?;
opti.minimize(ps.integrate(|_x, u, _t| u[0] * u[0])?);
let sol = opti.solve(&SolveOptions::default())?;
assert!((sol.objective() - 1.5).abs() < 1e-6);
# Ok::<(), mercury::Error>(())
```

Swapping to `DirectCollocation::new(.., &CollocationOptions::default())`
or `Birkhoff::new(.., &PseudospectralOptions::default())` is a change of
type and options only, but the discrete optimum carries the method's
discretization error: the default trapezoidal `DirectCollocation` lands
near 1.515 here, so loosen the assertion to match. `MultipleShooting` has no `integrate`: add the
running cost as an extra state whose derivative is the integrand and
minimize its final value.

## Choosing node counts

Direct collocation's error falls like a fixed power of the node count
(second order for trapezoidal, fourth for Hermite-Simpson). The
pseudospectral methods' error falls exponentially while the solution is
smooth: on the problem below, about 10 nodes reach machine precision
while Hermite-Simpson collocation is still near `1e-8` at 21. At high node
counts the Birkhoff form keeps the problem well conditioned. Multiple
shooting integrates each interval to the tolerance in
[`ShootingOptions::ode`](../../api/mercury/transcription/struct.ShootingOptions.html),
but its piecewise-constant controls add their own discretization error,
which only more intervals reduce.

![Terminal error against node count for x' = -x + u: pseudospectral LGL and CGL fall to machine precision by 11 nodes; Hermite-Simpson and trapezoidal collocation fall algebraically](../images/pseudospectral-convergence.png)

The `spectral_convergence` example prints these numbers;
`transcription_comparison` solves the brachistochrone with all four methods
and reports time error, problem size, iterations and solve time.

## Example

The brachistochrone by direct collocation, with a free final time:

```rust,ignore
{{#include ../../examples/brachistochrone.rs}}
```
