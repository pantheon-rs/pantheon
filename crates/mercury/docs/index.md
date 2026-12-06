# Mercury

[![CI](https://github.com/pantheon-rs/pantheon/actions/workflows/mercury.yml/badge.svg)](https://github.com/pantheon-rs/pantheon/actions/workflows/mercury.yml)
[![codecov](https://codecov.io/gh/pantheon-rs/pantheon/branch/main/graph/badge.svg?flag=mercury)](https://app.codecov.io/gh/pantheon-rs/pantheon?flags%5B0%5D=mercury)
[![API](https://img.shields.io/badge/api-rustdoc-blue)](../api/mercury/index.html)

Write a model once. Run it as native `f64` for simulation, or trace it into a
[CasADi](https://web.casadi.org) graph for exact derivatives, generated C and
optimization. Mercury is the Rust counterpart of
[Metis](https://github.com/tanged123/metis), built on CasADi's official Rust
bindings.

```rust
use mercury::{Function, Scalar};

/// 100 explicit steps (1 s) of vertical flight with quadratic drag.
fn flight<T: Scalar>(h: T, v: T, mass: T, thrust: T) -> [T; 2] {
    let (mut h, mut v) = (h, v);
    for _ in 0..100 {
        let a = (thrust - v * (v * v + 1e-6).sqrt() * 0.05) / mass - 9.806_65;
        h = h + v * 0.01;
        v = v + a * 0.01;
    }
    [h, v]
}

// Simulate: plain f64, no CasADi involved.
let [h, v] = flight(100.0, 0.0, 2.0, 30.0);

// Trace the same source once, then differentiate it.
let model = Function::trace("flight", &[("x", 4)], &["state"], |x| {
    vec![flight(x[0][0], x[0][1], x[0][2], x[0][3]).to_vec()]
})?;
let jacobian = model.jacobian(0, 0)?;
let j = jacobian.eval(&[&[100.0, 0.0, 2.0, 30.0]])?;

// The trace evaluates to the same numbers as the native run.
let state = model.eval(&[&[100.0, 0.0, 2.0, 30.0]])?;
assert!((state[0][0] - h).abs() < 1e-9 && (state[0][1] - v).abs() < 1e-9);
// d(height)/d(height0) is exactly 1.
assert!((j[0][(0, 0)] - 1.0).abs() < 1e-12);
# Ok::<(), mercury::Error>(())
```

## What is in it

| Area | Highlights | Guide |
| --- | --- | --- |
| Tracing | `Scalar`, `Sym`, `Function`: Jacobians, Hessians, JVP/VJP, `map`, save/load, compile to native C | [Tracing and `Function`](guide/tracing.md) |
| Branching | `if_else`, `select`, comparisons, smooth max/min/abs, softplus, KS aggregation | [Branching and smooth surrogates](guide/branching.md) |
| Linear algebra | nalgebra fixed-size types over `Scalar`, `solve`/`inv`/`det`, eigen, rotations, quaternions, large sparse solves on faer | [Linear algebra and rotations](guide/linear-algebra.md) |
| Calculus | `trapz`, gradients, finite-difference stencils, point spacings, spectral nodes and matrices, adaptive `quad` | [Calculus and sampled data](guide/calculus.md) |
| Interpolation | N-D gridded tables (linear, Hermite, B-spline), radial basis functions, CSV tables | [Interpolation](guide/interpolation.md) |
| ODEs | fixed-step steps for model code, adaptive `solve_ivp`, differentiable CVODES/IDAS integrators, sensitivity regimes | [ODEs and integrators](guide/odes.md) |
| Optimization | `Opti` with IPOPT, SNOPT or qpOASES, scaling diagnostics, warm-started sweeps | [Optimization with `Opti`](guide/optimization.md) |
| Optimal control | direct collocation, multiple shooting, pseudospectral and Birkhoff transcriptions | [Optimal control transcription](guide/transcription.md) |
| Root finding | globalized Newton `RootSolver`, differentiable implicit functions | [Root finding and implicit functions](guide/root-finding.md) |
| Structure | sparsity patterns, colorings, sparse Jacobians, BLT and alias elimination, observability | [Sparsity and structure](guide/structure.md) |
| Uncertainty | quadrature on probability measures, Smolyak sparse grids, polynomial chaos | [Uncertainty quantification](guide/uncertainty.md) |
| Testing | native-vs-traced agreement and Jacobian checks for your own models | [Testing models](guide/testing.md) |

Start with the [architecture](architecture.md): it states the write-once
contract every guide builds on. The [examples](examples.md) are complete
programs that CI builds and runs.

## Using Mercury

Inside the workspace, depend on it by path, with the `testing` feature for
your tests:

```toml
[dependencies]
mercury = { path = "../mercury" }

[dev-dependencies]
mercury = { path = "../mercury", features = ["testing"] }
```

Mercury needs the CasADi libraries at build time; the workspace's
`nix develop` shell provides them through `CASADI_RUST_GEN`.

## Reference

- [API reference (rustdoc)](../api/mercury/index.html): every public item,
  with tested examples.
- [Source](https://github.com/pantheon-rs/pantheon/tree/main/crates/mercury)
  and [open issues](https://github.com/pantheon-rs/pantheon/issues).
- [Metis](https://github.com/tanged123/metis), the C++ library Mercury
  mirrors.

Mercury is MIT licensed. CasADi is LGPL-3.0-or-later and is loaded
dynamically.
