# Mercury

[![CI](https://github.com/pantheon-rs/mercury/actions/workflows/ci.yml/badge.svg)](https://github.com/pantheon-rs/mercury/actions/workflows/ci.yml) [![Format](https://github.com/pantheon-rs/mercury/actions/workflows/format.yml/badge.svg)](https://github.com/pantheon-rs/mercury/actions/workflows/format.yml) [![Security](https://github.com/pantheon-rs/mercury/actions/workflows/security.yml/badge.svg)](https://github.com/pantheon-rs/mercury/actions/workflows/security.yml)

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
        let a = (thrust - v * v.abs() * 0.05) / mass - 9.806_65;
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
```

See [`examples/`](examples/) for runnable programs.

## Documentation

- [Architecture](docs/architecture.md): the write-once contract, tracing,
  evaluation paths, errors

## Development

Everything runs in the pinned Nix shell. It provides stable Rust, a C
compiler and the CasADi libraries.

```bash
nix develop                 # or ./scripts/dev.sh
./scripts/test.sh           # tests and doctests
./scripts/ci.sh             # format, clippy, tests, docs, cargo-deny
./scripts/bench.sh          # evaluation-path timings
cargo run --release --example flight
nix flake check             # sandboxed CI
```

Licensed MIT. CasADi is LGPL-3.0-or-later and is loaded dynamically.
