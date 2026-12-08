# Examples

Complete programs in [`crates/mercury/examples/`](https://github.com/pantheon-rs/pantheon/tree/main/crates/mercury/examples).
CI builds and runs every one of them, so they stay in step with the API.
Run one from the repository root; `just example mercury` lists them and `just examples mercury` runs them all:

```bash
just example mercury flight
```

| Example | What it shows |
| --- | --- |
| [`aircraft_attitudes`](#aircraft_attitudes) | An aircraft's coordinated turn |
| [`beam_deflection`](#beam_deflection) | Cantilever beam under uniform load |
| [`brachistochrone`](#brachistochrone) | Brachistochrone by direct collocation |
| [`branching_logic`](#branching_logic) | Value-dependent branching written once for `f64` and `Sym` |
| [`drag_optimization`](#drag_optimization) | Aircraft drag minimization with `Opti` |
| [`flight`](#flight) | One vertical-flight model, written once |
| [`kinematics`](#kinematics) | A 3-D rigid body, written once with nalgebra fixed-size types |
| [`parametric_sweep`](#parametric_sweep) | Fastest cruise over 100 km for a range of air densities |
| [`rosenbrock`](#rosenbrock) | Rosenbrock problems solved with `Opti` |
| [`spectral_convergence`](#spectral_convergence) | Error against node count for pseudospectral and direct collocation on the same smooth problem |
| [`table_from_file`](#table_from_file) | Tables loaded from CSV files at start-up, then evaluated natively and traced with derivatives |
| [`transcription_comparison`](#transcription_comparison) | The brachistochrone solved by every transcription |

## aircraft_attitudes

An aircraft's coordinated turn: Euler angles, rotation matrices and quaternions, finite-difference rates, discrete integration, and the sensitivity of the final heading to the bank angle from the same model traced.

```rust,ignore
{{#include ../examples/aircraft_attitudes.rs}}
```

## beam_deflection

Cantilever beam under uniform load: the Euler-Bernoulli equations, discretized with the trapezoidal rule, solved as equality constraints and compared with the analytic deflection `w = q x^2 (x^2 - 4Lx + 6L^2) / 24EI`. `tests/optimization/opti.rs` includes this file and checks `solve` against the analytic profile.

```rust,ignore
{{#include ../examples/beam_deflection.rs}}
```

## brachistochrone

Brachistochrone by direct collocation: the fastest frictionless path from (0, 10) to (10, 5) for a bead released from rest. The dynamics are generic code, so the same function checks the optimum natively.

```rust,ignore
{{#include ../examples/brachistochrone.rs}}
```

## branching_logic

Value-dependent branching written once for `f64` and `Sym`: `if_else` for two-way branches, `select` for switch-like ones, `sigmoid_blend` for a differentiable switch. Rust's `if` cannot branch on a traced value.

```rust,ignore
{{#include ../examples/branching_logic.rs}}
```

## drag_optimization

Aircraft drag minimization with `Opti`. The aerodynamic model is generic code: the same functions evaluate the optimum natively afterwards.

```rust,ignore
{{#include ../examples/drag_optimization.rs}}
```

## flight

One vertical-flight model, written once: simulated natively, then traced for exact sensitivities and compiled for repeated evaluation.

```rust,ignore
{{#include ../examples/flight.rs}}
```

## kinematics

A 3-D rigid body, written once with nalgebra fixed-size types: simulated natively without allocating, traced for exact sensitivities.

```rust,ignore
{{#include ../examples/kinematics.rs}}
```

## parametric_sweep

Fastest cruise over 100 km for a range of air densities: one `solve_sweep`, warm-starting each density from the previous optimum.

```rust,ignore
{{#include ../examples/parametric_sweep.rs}}
```

## rosenbrock

Rosenbrock problems solved with `Opti`: unconstrained, constrained, N-dimensional, and a badly scaled variant fixed by explicit scales.

```rust,ignore
{{#include ../examples/rosenbrock.rs}}
```

## spectral_convergence

Error against node count for pseudospectral and direct collocation on the same smooth problem: x' = -x + u from x(0) = 1 with least effort, whose solution is u = 0, x(1) = e⁻¹. The pseudospectral error falls exponentially; collocation's falls like a fixed power of the node count.

```rust,ignore
{{#include ../examples/spectral_convergence.rs}}
```

## table_from_file

Tables loaded from CSV files at start-up, then evaluated natively and traced with derivatives: a thrust curve (1-D) and a drag coefficient table (2-D), as Metis' `table_from_file_demo`.

```rust,ignore
{{#include ../examples/table_from_file.rs}}
```

## transcription_comparison

The brachistochrone solved by every transcription: direct collocation, multiple shooting, pseudospectral and Birkhoff pseudospectral. Prints the optimal time, its error against the analytic cycloid, problem size, IPOPT iterations and solve time for each, then a convergence sweep.

```rust,ignore
{{#include ../examples/transcription_comparison.rs}}
```
