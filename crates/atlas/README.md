# Atlas

[![CI](https://github.com/pantheon-rs/pantheon/actions/workflows/atlas.yml/badge.svg)](https://github.com/pantheon-rs/pantheon/actions/workflows/atlas.yml)
[![codecov](https://codecov.io/gh/pantheon-rs/pantheon/branch/main/graph/badge.svg?flag=atlas)](https://app.codecov.io/gh/pantheon-rs/pantheon?flags%5B0%5D=atlas)
[![Docs](https://img.shields.io/badge/docs-guide%20%26%20API-blue)](https://pantheon-rs.github.io/pantheon/atlas/)

The flight-safe math foundation of pantheon-rs. Physics, navigation and
guidance code is written once against the `Float` trait: it runs on plain `f64` on the host
and on the flight target with the same bits, and Mercury traces the same
code into CasADi for derivatives and generated C. Atlas is `no_std`, never
allocates and never links CasADi.

```rust
use atlas::{Float, if_else, lt};
use atlas::linalg::Vector3;
use atlas::quaternion::Quaternion;

/// Thrust in the reference frame, cut below a minimum throttle.
fn thrust<T: Float>(attitude: &Quaternion<T>, throttle: T) -> Vector3<T> {
    let force = if_else(lt(throttle, T::from(0.05)), T::zero(), throttle * 400.0);
    attitude.rotate(&Vector3::new(force, T::zero(), T::zero()))
}

let level = Quaternion::identity();
assert_eq!(thrust(&level, 0.5), Vector3::new(200.0, 0.0, 0.0));
assert_eq!(thrust(&level, 0.01), Vector3::zeros());
```

What is here: the `Float` trait and its libm-backed `f64` implementation, branch-free
logic (`if_else`, `lt`, `select`, ...), fixed-size linear algebra on
nalgebra with `expm`, quaternions, rotation matrices, all twelve Euler
sequences, attitude kinematics, spacing, gridded lookup tables, counter-based random
numbers, and integer-nanosecond time.
The [guide](docs/index.md) has the contracts, the [examples](examples/) run
in CI, and the API is in rustdoc.
