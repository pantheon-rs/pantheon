# Tracing and `Function`

Everything in Mercury starts from one idea: model code is a Rust function
generic over [`Scalar`](../../api/mercury/trait.Scalar.html). Instantiated
with `f64` it is ordinary, allocation-free arithmetic. Instantiated with
[`Sym`](../../api/mercury/struct.Sym.html) inside
[`Function::trace`](../../api/mercury/struct.Function.html#method.trace), the
same source records a CasADi SX graph that can be differentiated, compiled to
C, saved, and handed to solvers.

This page covers the tracing workflow end to end. The contract itself (what a
`Scalar` must provide, why values cannot drive an `if`) is in the
[architecture notes](../architecture.md#the-write-once-contract).

## Writing a model

Write models as free functions with a `T: Scalar` parameter. Use ordinary
Rust for structure (loops, sizes, configuration) and Mercury's
[logic functions](branching.md) for anything that depends on a value.

```rust
use mercury::Scalar;

/// Dynamic pressure [Pa] and drag [N].
fn aero<T: Scalar>(v: T, rho: T, cd_a: T) -> (T, T) {
    let q = rho * v * v * 0.5;
    (q, q * cd_a)
}

let (q, d) = aero(50.0, 1.225, 0.3);
assert!((q - 1531.25).abs() < 1e-12);
assert!((d - 459.375).abs() < 1e-12);
```

`f64` literals combine with `T` directly (`v * 0.5`, `x + 1.0`), and every
math function (`sin`, `exp`, `powi`, `atan2`, `hypot`, ...) is a method on
`Scalar`, so the code reads like plain numeric Rust.

## Tracing it

[`Function::trace`](../../api/mercury/struct.Function.html#method.trace)
takes a name, the input names with their lengths, the output names, and a
closure that receives one `Vec<Sym>` per input and returns one `Vec<Sym>` per
output. Inside the closure, call the generic model:

```rust
use mercury::{Function, Scalar};

fn aero<T: Scalar>(v: T, rho: T, cd_a: T) -> (T, T) {
    let q = rho * v * v * 0.5;
    (q, q * cd_a)
}

let f = Function::trace("aero", &[("v", 1), ("rho", 1), ("cd_a", 1)], &["q", "drag"], |x| {
    let (q, d) = aero(x[0][0], x[1][0], x[2][0]);
    vec![vec![q], vec![d]]
})?;

// Evaluate on CasADi's virtual machine: one Matrix per output.
let out = f.eval(&[&[50.0], &[1.225], &[0.3]])?;
assert_eq!(out[1][0], aero(50.0, 1.225, 0.3).1);
# Ok::<(), mercury::Error>(())
```

Inputs with matrix shape use
[`trace_shaped`](../../api/mercury/struct.Function.html#method.trace_shaped),
which takes `(rows, cols)` per input and output and passes elements
column-major. Results come back as
[`Matrix`](../../api/mercury/struct.Matrix.html), indexable by element
(`m[i]`) or by `(row, col)`.

A traced `Function` can be called from inside another trace with
[`call`](../../api/mercury/struct.Function.html#method.call), which is
generic too: it evaluates numerically on `f64` and inlines the graph on
`Sym`.

## Derivatives

Every derivative is itself a `Function`, so it can be evaluated, compiled,
differentiated again or saved. Indices are `(output, input)`.

| Method | Gives | Notes |
| --- | --- | --- |
| [`jacobian`](../../api/mercury/struct.Function.html#method.jacobian) | `∂y/∂x` | Mode picked by CasADi; force one with [`jacobian_with`](../../api/mercury/struct.Function.html#method.jacobian_with) and [`AdMode`](../../api/mercury/enum.AdMode.html) |
| [`gradient`](../../api/mercury/struct.Function.html#method.gradient) | `∇y` | Scalar output |
| [`hessian`](../../api/mercury/struct.Function.html#method.hessian) | `∇²y` | Scalar output |
| [`jvp`](../../api/mercury/struct.Function.html#method.jvp) | `J v` | Forward mode, no Jacobian formed; adds a seed input |
| [`vjp`](../../api/mercury/struct.Function.html#method.vjp) | `Jᵀ w` | Reverse mode, no Jacobian formed; adds a seed input |
| [`hessian_vector_product`](../../api/mercury/struct.Function.html#method.hessian_vector_product) | `∇²y v` | Forward over reverse |
| [`hessian_lagrangian`](../../api/mercury/struct.Function.html#method.hessian_lagrangian) | `∇²(f + λᵀg)` | What NLP solvers need |

```rust
use mercury::Function;

// f(x) = x0² x1, so ∇f = (2 x0 x1, x0²) and ∇²f = [[2 x1, 2 x0], [2 x0, 0]].
let f = Function::trace("f", &[("x", 2)], &["y"], |x| {
    vec![vec![x[0][0] * x[0][0] * x[0][1]]]
})?;
let g = f.gradient(0, 0)?.eval(&[&[3.0, 2.0]])?;
assert_eq!(g[0].as_slice(), &[12.0, 9.0]);
let h = f.hessian(0, 0)?.eval(&[&[3.0, 2.0]])?;
assert_eq!(h[0][(0, 1)], 6.0);
# Ok::<(), mercury::Error>(())
```

For large problems, the [sparsity guide](structure.md) covers Jacobian and
Hessian sparsity patterns, graph colorings and compressed evaluation.

## Evaluation paths

A `Function` evaluates three ways. The trade-offs are measured by
`cargo bench -p mercury --bench eval_paths`.

| Path | How | Use when |
| --- | --- | --- |
| Native | Call the generic model with `f64` | Simulation inner loops; no CasADi at all |
| Virtual machine | [`Function::eval`](../../api/mercury/struct.Function.html#method.eval) | Derivatives, one-off evaluations, solver callbacks |
| Compiled | [`Function::compile`](../../api/mercury/struct.Function.html#method.compile) then [`CompiledFunction::eval`](../../api/mercury/struct.CompiledFunction.html#method.eval) | Many evaluations of a fixed graph, especially derivatives |

`compile` generates C with CasADi, builds it with the system C compiler and
loads it, so the result runs without CasADi.
[`eval_into`](../../api/mercury/struct.CompiledFunction.html#method.eval_into)
writes into caller-owned buffers for allocation-free loops.
[`compile_sparse`](../../api/mercury/struct.Function.html#method.compile_sparse)
keeps only structural nonzeros, and
[`c_source`](../../api/mercury/struct.Function.html#method.c_source) returns
the C text without compiling it.

## Batching with `map`

[`map`](../../api/mercury/struct.Function.html#method.map) evaluates `n`
independent cases at once, case `k` in the `k`-th column block of each
input. [`Parallelization`](../../api/mercury/enum.Parallelization.html)
chooses how the virtual machine runs them: `Serial`, `Parallel` (threads)
or `Unroll`. Derivatives of a mapped function are block diagonal across
cases.

## Saving, loading and inspecting

- [`save`](../../api/mercury/struct.Function.html#method.save) /
  [`load`](../../api/mercury/struct.Function.html#method.load) and
  [`to_bytes`](../../api/mercury/struct.Function.html#method.to_bytes) /
  [`from_bytes`](../../api/mercury/struct.Function.html#method.from_bytes)
  serialize a function with CasADi's own format, so a trace built once can be
  shipped and reloaded.
- [`expression`](../../api/mercury/struct.Function.html#method.expression)
  prints an output as a CasADi expression; `Display` prints the signature.
- [`to_dot`](../../api/mercury/struct.Function.html#method.to_dot) and
  [`to_html`](../../api/mercury/struct.Function.html#method.to_html) render
  the operation graph as Graphviz DOT or a self-contained HTML viewer.

## Threads

CasADi is not thread-safe. Mercury serializes every call it makes into
CasADi behind one process-wide lock, so `Function`s can be shared across
threads; compiled code does not take the lock. Calls made directly through
the re-exported [`casadi`](../../api/mercury/index.html#reexports) crate are not
serialized. See [Threads](../architecture.md#threads) in the architecture
notes.

## Example

The `flight` example simulates, traces, differentiates and compiles one
model:

```rust,ignore
{{#include ../../examples/flight.rs}}
```
