# Testing models

The write-once contract only holds if the model really computes the same
thing on both lanes and its derivatives are right. Mercury ships the
harness it tests its own primitives with, in
[`mercury::testing`](../../api/mercury/testing/index.html), behind the
`testing` feature:

```toml
[dev-dependencies]
mercury = { path = "../mercury", features = ["testing"] }
```

## Models under test

A [`Model`](../../api/mercury/testing/trait.Model.html) maps a slice of
scalars to a vector of scalars, written once over `Scalar`.
[`model!`](../../api/mercury/macro.model.html) writes one from a
closure-like body; implement the trait on a struct for a model with
parameters.

## The checks

| Function | Checks |
| --- | --- |
| [`verify_dual_mode`](../../api/mercury/testing/fn.verify_dual_mode.html) / [`assert_dual_mode`](../../api/mercury/testing/fn.assert_dual_mode.html) | Native `f64` and traced evaluation agree at every point |
| [`verify_differentiable`](../../api/mercury/testing/fn.verify_differentiable.html) / [`assert_differentiable`](../../api/mercury/testing/fn.assert_differentiable.html) | The traced Jacobian matches central finite differences of the native model |

The `verify_*` functions return what they measured
([`Agreement`](../../api/mercury/testing/struct.Agreement.html),
[`Differentiability`](../../api/mercury/testing/struct.Differentiability.html))
or a [`Failure`](../../api/mercury/testing/enum.Failure.html) naming the
failing point and both sides; the `assert_*` forms panic with that message.
[`Options`](../../api/mercury/testing/struct.Options.html) sets the
[`Tolerance`](../../api/mercury/testing/struct.Tolerance.html)s and the
finite-difference step.

```rust
use mercury::testing::{Options, assert_differentiable, assert_dual_mode};

// Specific energy of a body at height h with speed v.
let energy = mercury::model!(|x| vec![x[1] * x[1] * 0.5 + x[0] * 9.806_65]);
let points: [&[f64]; 2] = [&[100.0, 20.0], &[0.0, -3.0]];
assert_dual_mode(&energy, &points, &Options::default());
assert_differentiable(&energy, &points, &Options::default());
```

## What to test

- Run both checks at points that cover every branch of `if_else` and
  `select`, both sides of table grid lines, and edge values (zero, large,
  negative).
- Check outputs against independent answers (closed forms, conservation
  laws) as well: agreement between lanes does not prove either is right.
- Mercury's own `tests/symbolic/scalar.rs` runs the harness on every
  operation and is a good template. The harness compares values, so it
  treats `-0.0` and `+0.0` as equal; that file checks signed zeros, NaN and
  ±∞ with separate edge-case tests.
