# Atlas

Atlas is the flight-safe base of pantheon-rs: the scalar contract that
physics, navigation and guidance code is written against, and the math
every one of them shares. It is `no_std`, never allocates and never links
CasADi, so it builds for bare-metal targets such as `thumbv7em-none-eabihf`.
Host crates build on it; [Mercury](../mercury/index.md) traces the same
generic code into CasADi.

```rust
use atlas::{Real, clamp};

/// Dynamic pressure, with density floored at zero.
fn dynamic_pressure<T: Real>(rho: T, v: T) -> T {
    clamp(rho, T::zero(), T::from(f64::INFINITY)) * v * v * 0.5
}

assert_eq!(dynamic_pressure(1.225, 10.0), 61.25);
```

## The `Real` contract

[`Real`](../api/atlas/trait.Real.html) is `Copy`, closed under `+ - * / %`
and negation with itself and with `f64`, and has the math functions of C's
`<math.h>`. It implies nalgebra's arithmetic bounds, so `Vector3<T>` and
`Matrix3<T>` work with only `T: Real`.

| Lane | Implemented by | What it is for |
| --- | --- | --- |
| `f64` | Atlas, through `libm` | simulation and flight; the same bits on every platform |
| `Sym` | Mercury | tracing into CasADi for derivatives, optimization and generated C |

Only `f64` is a numeric lane today. Whether flight code runs in `f32` is an
open question in [#106](https://github.com/pantheon-rs/pantheon/issues/106);
the `T op f64` bounds would need rethinking for it.

`libm` is a pure-Rust port of musl's math library. The platform's library
(glibc on Linux) can differ from it in the last bit, so Atlas never calls
`std`'s `sin`, `exp` or `ln` on `f64`. In generic code `x.sin()` is
`Real::sin`; on a concrete `f64` it is `std`'s inherent method, so tests
spell out `Real::sin(x)`.

## Branching

A trace has no values, so Rust's `if` cannot branch on a `Real`. Branch on
values with [`if_else`](../api/atlas/logic/fn.if_else.html) and the
comparisons in [`logic`](../api/atlas/logic/index.html), which return `1`
or `0` in the scalar type. Any nonzero condition, NaN included, is true.
Both arms are computed, so keep each finite over the whole domain,
derivatives included. Branch on structure (sizes, loop counts,
configuration) with ordinary Rust.

[`Real::constant`](../api/atlas/trait.Real.html#tymethod.constant) is the
value when it is known without evaluating: always for `f64`, and for a
traced constant. Argument checks use it, so they behave the same on both
lanes; values only known at evaluation are not checked.

## No allocation, no panics

Fixed sizes are const generics (`SMatrix<T, R, C>`, `select`'s arrays);
variable sizes are slices the caller owns (`spacing::linspace(start, end,
&mut out)`). Failures are typed errors such as
[`SpacingError`](../api/atlas/spacing/enum.SpacingError.html), never
panics; the crate denies `panic!`, `unwrap`, `expect` and friends outside
tests. A link-time check that no panic path survives in the flight build is
still to come.

## Rotation conventions

Rotations are active and right-handed. Euler angles are the aerospace Z-Y-X
sequence: yaw about z, pitch about the new y, roll about the newest x, and
`R = Rz(yaw) Ry(pitch) Rx(roll)` maps body-frame vectors to the reference
frame. A unit quaternion `(w, x, y, z)` rotates by `q v q*`, equal to its
rotation matrix times `v`; `q` and `-q` are the same rotation.

Every quaternion conversion is branch-free, so it traces into one graph
valid at every input: Shepperd's method selects among four candidates with
`if_else`, Euler angles handle gimbal lock with a selected formula, and the
rotation-vector maps and `slerp` switch to Taylor series near zero so their
derivatives stay exact there.

## Testing

Atlas's tests check `f64` against independent answers: Metis's known
values, round trips through every representation, golden libm bit patterns,
and edge cases (NaN, ±0, ±∞, subnormals, gimbal lock). Mercury's tests run
the same primitives native-vs-traced with derivatives.
