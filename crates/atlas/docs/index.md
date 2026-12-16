# Atlas

[![CI](https://github.com/pantheon-rs/pantheon/actions/workflows/atlas.yml/badge.svg)](https://github.com/pantheon-rs/pantheon/actions/workflows/atlas.yml)
[![codecov](https://codecov.io/gh/pantheon-rs/pantheon/branch/main/graph/badge.svg?flag=atlas)](https://app.codecov.io/gh/pantheon-rs/pantheon?flags%5B0%5D=atlas)
[![API](https://img.shields.io/badge/api-rustdoc-blue)](../api/atlas/index.html)

The flight-safe math foundation of pantheon-rs. Physics, navigation and
guidance code is written once against `Float`: it runs as `f64` on the host
and on the flight target with the same bits, and
[Mercury](../mercury/index.md) traces the same source into CasADi for
derivatives, optimization and generated C. Atlas is `no_std`, never
allocates and never links CasADi.

```rust
use atlas::linalg::Vector3;
use atlas::quaternion::Quaternion;
use atlas::{Float, if_else, lt};

/// Thrust in the reference frame, cut below a minimum throttle.
fn thrust<T: Float>(attitude: &Quaternion<T>, throttle: T) -> Vector3<T> {
    let force = if_else(lt(throttle, T::from(0.05)), T::zero(), throttle * 400.0);
    attitude.rotate(&Vector3::new(force, T::zero(), T::zero()))
}

// Yawed 90°: body x points along reference y.
let yawed = Quaternion::from_euler(0.0, 0.0, core::f64::consts::FRAC_PI_2);
let f = thrust(&yawed, 0.5);
assert!((f - Vector3::new(0.0, 200.0, 0.0)).amax() < 1e-12);
// Below the cutoff there is no thrust at all.
assert_eq!(thrust(&yawed, 0.01), Vector3::zeros());
```

## What is in it

| Area | Highlights | Guide |
| --- | --- | --- |
| Scalars and branching | `Float` with libm-backed `f64`; `if_else`, `select`, comparisons, `clamp`, `sigmoid_blend` | [The `Float` trait and branching](guide/scalar.md) |
| Vectors and attitude | nalgebra fixed-size types over `Float`, norms, `solve`, `det`, `eig_symmetric`, `expm`, rotation matrices, all twelve Euler sequences, axis-angle, quaternions with `exp`/`log`, `slerp`, `squad`, attitude kinematics | [Vectors, rotations and quaternions](guide/rotations.md) |
| Sampling | `linspace`, cosine and sine spacing, `logspace`, `geomspace` into caller-owned slices | [Point spacing](guide/spacing.md) |
| Lookup tables | `Table1`, `Table2`, `Table3`: gridded data in fixed-size arrays, interpolated multilinearly at any `Float`, clamped or extrapolated | [Lookup tables](guide/tables.md) |
| Time | `Time`: a signed count of nanoseconds, exact over ±292 years, with checked arithmetic, whole steps in a span, and `f64` seconds for model code | [`atlas::time`](../api/atlas/time/index.html) |
| Random numbers | Counter-based Philox4x64-10: draws as pure functions of a key and an index; keys from campaign, run, component and parameter ids; uniform, integer, normal and correlated draws, bit-identical on every target | [Random numbers](guide/random.md) |

Start with the [architecture](architecture.md): it states the flight-safe
rules and the `Float` trait every guide builds on. The
[examples](examples.md) are complete programs that CI builds and runs.

## Using Atlas

Inside the workspace, depend on it by path:

```toml
[dependencies]
atlas = { version = "0.1", path = "../atlas" }
```

Atlas builds anywhere Rust's `core` does, bare-metal targets included,
and needs neither CasADi nor the Nix shell's native libraries.

## Reference

- [API reference (rustdoc)](../api/atlas/index.html): every public item,
  with tested examples.
- [Source](https://github.com/pantheon-rs/pantheon/tree/main/crates/atlas)
  and [open issues](https://github.com/pantheon-rs/pantheon/issues).
- [#106](https://github.com/pantheon-rs/pantheon/issues/106), the crate
  architecture Atlas is the base of.

Atlas is MIT licensed.
