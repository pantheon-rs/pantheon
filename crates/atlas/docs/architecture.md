# Atlas architecture

Atlas is the base of the flight-safe crates of pantheon-rs
([#106](https://github.com/pantheon-rs/pantheon/issues/106)): the scalar
contract that physics, navigation and guidance code is written against,
and the math they all share. Everything above it, flight or host, builds on
these types, so its rules are stricter than any other crate's.

## Source layout

Sources are grouped by category, as in Mercury; tests mirror the same
folders, one test binary per category. Every module keeps a flat public
path (`atlas::quaternion`, `atlas::Real`), re-exported from `lib.rs`.

| Folder | Contents |
| --- | --- |
| `scalar/` | `Real` and its `f64` implementation; comparisons, `if_else`, `select`, `clamp`, `sigmoid_blend` |
| `geometry/` | nalgebra's fixed-size types with `inner`, `norm`, `normalize`, `solve`, `det`, `pinv`, `eig_symmetric`; rotation matrices and Euler angles; quaternions |
| `sampling/` | point spacings written into caller-provided slices |

`tests/layout.rs` fails if a file in a `tests/<category>/` folder is not
declared in that folder's `main.rs`; `tests/guides.rs` fails if a page
with runnable Rust is not run as a doctest.

## Flight-safe rules

`crate-layers` puts Atlas in the flight world with nothing below it, and
fails if CasADi appears anywhere in its dependency tree. `flight-build`
(`just flight`) builds every flight crate for `thumbv7em-none-eabihf`, a
Cortex-M target with no `std` and no allocator, and `no-panic`
(`just no-panic`) shows that no panic path survives there. The rest holds
by construction:

- **`no_std`, no `alloc`.** Fixed sizes are const generics
  (`SMatrix<T, R, C>`, `select`'s arrays); variable sizes are slices the
  caller owns (`spacing::linspace(start, end, &mut out)`).
  `benches/attitude_f64.rs` counts heap allocations through a wrapping
  global allocator and fails on any.
- **No explicit panics.** Failures are typed errors such as
  [`SpacingError`](../api/atlas/spacing/enum.SpacingError.html). Outside
  tests the crate denies `panic!`, `unwrap`, `expect`, `unreachable!`,
  `todo!` and `unimplemented!`.
- **No implicit panics.** The `no-panic` check links
  `nix/no-panic/src/main.rs`, which calls every public `f64` entry point,
  matrices of order 1 to 9 and 12, for the bare-metal target with a panic
  handler that does not exist. An index, slice or nalgebra assertion the
  optimizer cannot prove in range fails the link. The kernels are written
  so it can: rows are arrays walked with iterators, and the pivot index is
  clamped below `N`.
- **No `unsafe`.** The library forbids it.
- **Same bits everywhere.** Every `f64` math function goes through
  [libm](https://crates.io/crates/libm), a pure-Rust port of musl's math
  library, never the platform's. `tests/golden.rs` pins the bits of libm
  and the dense kernels; `cargo test` checks them on the host and
  `arm-golden` (`just arm-golden`) on a Cortex-M4F under QEMU, where `f64`
  is software floating point.

## The `Real` contract

[`Real`](../api/atlas/trait.Real.html) is what model code is generic over:

```rust
use atlas::Real;

fn drag<T: Real>(v: T, rho: T, cd_a: T) -> T {
    v * v.abs() * rho * cd_a * 0.5
}
assert_eq!(drag(10.0, 1.2, 0.5), 30.0);
```

It is `Copy`, closed under `+ - * / %` and negation with itself and with
`f64` on the right, and has C's `<math.h>` functions. It implies
nalgebra's arithmetic bounds, so `Vector3<T>` and `Matrix3<T>` work with
only `T: Real`.

| Lane | Implemented by | What it is for |
| --- | --- | --- |
| `f64` | Atlas, through libm | simulation and flight |
| `Sym` | Mercury | tracing into CasADi for derivatives, optimization and generated C |

`solve`, `det` and `eig_symmetric` must pivot or iterate on values, which
a trace cannot do, so `Real` carries a hidden hook for each: `f64`
implements them in `geometry/dense.rs` (partial pivoting, Jacobi
rotations) and `Sym` with CasADi's `solve` and `det` and closed forms. The
public functions in `linalg` check known values first, so both lanes
reject known non-finite elements and fully known non-symmetric matrices
alike. Singularity is lane-specific: `f64` returns `LinalgError::Singular`,
while a traced solve has no values to check and evaluates to infinities or
NaN at a singular matrix.

Mercury's model code is written against `Real` too. Its operations that
need CasADi on one lane (calling a traced function, table lookups) take
any `T: Real` and dispatch on whether `T` is `f64` or `Sym`, so no hook for
them reaches `Real`. Code that needs only `Real` builds without CasADi,
runs on the target, and Mercury still traces it.

Only `f64` is a numeric lane. Whether flight code runs in `f32` is an open
question in #106; the `T op f64` bounds would need rethinking for it.

## Branching and structure

A trace has no values, so Rust's `if` cannot branch on a `Real`. Values
branch through [`if_else`](../api/atlas/logic/fn.if_else.html) and the
comparisons, which return `1` or `0` in the scalar type and compute both
arms. Structure (sizes, loop counts, configuration) branches with ordinary
Rust and is unrolled into a trace. Every primitive in Atlas is branch-free
on values for this reason: quaternion conversions select among candidates
with `if_else`, and the small-angle formulas switch to Taylor series the
same way. The [scalar guide](guide/scalar.md) has the rules.

## Testing

Each primitive has one generic implementation, tested two ways:

- **Atlas** tests `f64` behavior against independent answers: Metis's
  known values, round trips through every representation, golden bit
  patterns, and edge cases (NaN, ±0, ±∞, subnormals, gimbal lock).
- **Mercury** runs the same primitives native-vs-traced with derivatives,
  through its `testing` feature, so a primitive that only works on `f64`
  fails there.

## Not here yet

From #106, tracked in
[#109](https://github.com/pantheon-rs/pantheon/issues/109): table
interpolation, a CasADi-free `subfunction` hook, integer-nanosecond `Time`
and the frame builder.
