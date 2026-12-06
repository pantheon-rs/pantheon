# Mercury

[![CI](https://github.com/pantheon-rs/pantheon/actions/workflows/mercury.yml/badge.svg)](https://github.com/pantheon-rs/pantheon/actions/workflows/mercury.yml)
[![codecov](https://codecov.io/gh/pantheon-rs/pantheon/branch/main/graph/badge.svg?flag=mercury)](https://app.codecov.io/gh/pantheon-rs/pantheon?flags%5B0%5D=mercury)
[![Docs](https://img.shields.io/badge/docs-guide%20%26%20API-blue)](https://pantheon-rs.github.io/pantheon/mercury/)

Write a model once. Run it as native `f64` for simulation, or trace it into a
[CasADi](https://web.casadi.org) graph for exact derivatives, generated C and
optimization. Mercury is the Rust counterpart of
[Metis](https://github.com/tanged123/metis), built on CasADi's official Rust
bindings.

```rust
use mercury::{Function, Scalar};

fn flight<T: Scalar>(h: T, v: T, mass: T, thrust: T) -> [T; 2] {
    let (mut h, mut v) = (h, v);
    for _ in 0..100 {
        let a = (thrust - v * (v * v + 1e-6).sqrt() * 0.05) / mass - 9.806_65;
        h = h + v * 0.01;
        v = v + a * 0.01;
    }
    [h, v]
}

// Simulate: plain f64.
let state = flight(100.0, 0.0, 2.0, 30.0);

// Trace once, then differentiate and compile.
let model = Function::trace("flight", &[("x", 4)], &["state"], |x| {
    vec![flight(x[0][0], x[0][1], x[0][2], x[0][3]).to_vec()]
})?;
let mut jacobian = model.jacobian(0, 0)?.compile()?;
let j = jacobian.eval(&[&[100.0, 0.0, 2.0, 30.0]])?;
# Ok::<(), mercury::Error>(())
```

See [`examples/`](examples/) for runnable programs.

## Documentation

- [Guide and API reference](https://pantheon-rs.github.io/pantheon/mercury/):
  one guide per area (tracing, ODEs, `Opti`, transcription, ...), sources in
  [`docs/`](docs/)
- [Architecture](docs/architecture.md): the write-once contract, tracing,
  evaluation paths, errors

## Development

Everything runs in the pinned Nix shell (stable Rust, a C compiler and the
CasADi libraries); `just` recipes enter it on their own. Each CI job is one
recipe:

```bash
just test mercury                        # unit, integration and doc tests
just test-unit mercury                   # or one kind: test-integration, test-doc
just lint mercury                        # clippy, pedantic, -D warnings
just example mercury flight              # one example (no name: list them)
just examples mercury                    # build and run every example
just bench mercury                       # evaluation-path timings
just ci                                  # everything CI runs
```

Licensed MIT. CasADi is LGPL-3.0-or-later and is loaded dynamically.
