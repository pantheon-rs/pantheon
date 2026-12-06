# Branching and smooth surrogates

A traced value has no value while the graph is being built, so Rust's `if`
cannot branch on it: the branch taken during tracing would be baked into the
graph for every input. Mercury gives two tools instead:

- **Branch-free logic** in the crate root: comparisons that return `1`/`0`
  in the scalar type, and `if_else`/`select` that pick between arms. Exact,
  but non-smooth at the switch.
- **Smooth surrogates** in [`surrogate`](../../api/mercury/surrogate/index.html):
  differentiable stand-ins for `max`, `min`, `abs`, `clamp` and step
  functions, for optimization where a kink stalls the solver.

Both are single generic implementations, so the `f64` and traced results
agree.

## Conditions and `if_else`

| Function | Meaning |
| --- | --- |
| [`lt`](../../api/mercury/fn.lt.html), [`le`](../../api/mercury/fn.le.html), [`gt`](../../api/mercury/fn.gt.html), [`ge`](../../api/mercury/fn.ge.html), [`eq`](../../api/mercury/fn.eq.html), [`ne`](../../api/mercury/fn.ne.html) | Comparisons, `1` for true and `0` for false |
| [`and`](../../api/mercury/fn.and.html), [`or`](../../api/mercury/fn.or.html), [`not`](../../api/mercury/fn.not.html), [`all`](../../api/mercury/fn.all.html), [`any`](../../api/mercury/fn.any.html) | Logic on conditions |
| [`if_else`](../../api/mercury/fn.if_else.html) | Two-way branch |
| [`if_else_each`](../../api/mercury/fn.if_else_each.html) | Element-wise two-way branch over slices |
| [`select`](../../api/mercury/fn.select.html) | First true condition wins, like a `match` on ranges |
| [`clamp`](../../api/mercury/fn.clamp.html), [`minimum`](../../api/mercury/fn.minimum.html), [`maximum`](../../api/mercury/fn.maximum.html) | Bounds and extremes |
| [`sigmoid_blend`](../../api/mercury/fn.sigmoid_blend.html) | Smooth switch between two values around a point |

```rust
use mercury::{Function, Scalar, gt, if_else, lt};

/// -1 below -1, 1 above 1, x in between.
fn saturate<T: Scalar>(x: T) -> T {
    let one = T::from(1.0);
    if_else(lt(x, -one), -one, if_else(gt(x, one), one, x))
}

assert_eq!(saturate(3.0), 1.0);
assert_eq!(saturate(0.25), 0.25);

// The traced version takes the same branch as the native one, input by input.
let f = Function::trace("sat", &[("x", 1)], &["y"], |x| vec![vec![saturate(x[0][0])]])?;
assert_eq!(f.eval(&[&[-7.0]])?[0][0], -1.0);
assert_eq!(f.eval(&[&[0.5]])?[0][0], 0.5);
# Ok::<(), mercury::Error>(())
```

### Both arms are always evaluated

In a trace, `if_else` builds both arms and selects one at evaluation time
(any nonzero condition picks the first). The unused arm is still computed,
so a NaN or infinity in it, or in its derivative, can poison the result's
derivatives. Keep each arm and its derivative finite over the whole domain:
floor a `sqrt` or `ln` argument at a small positive value (`x.max(1e-12)`,
not `x.max(0.0)`, whose `sqrt` has an infinite derivative), and floor a
divisor away from zero.

### What may still use `if`

Anything known while tracing: sizes, loop counts, configuration flags,
`f64` constants. A value that is a numeric constant in the graph can be read
with [`Scalar::constant`](../../api/mercury/trait.Scalar.html#tymethod.constant),
which is how argument checks run identically on both lanes.

## Smooth surrogates

Gradient-based optimizers need smooth objectives and constraints. The
[`surrogate`](../../api/mercury/surrogate/index.html) module replaces kinks
with tunable smooth versions. Shape parameters are `f64` configuration and
are validated; larger `hardness` or `rho`, or smaller `softness`, approach
the hard function.

| Function | Smooths |
| --- | --- |
| [`smooth_max`](../../api/mercury/surrogate/fn.smooth_max.html), [`smooth_min`](../../api/mercury/surrogate/fn.smooth_min.html) | `max(a, b)`, `min(a, b)` |
| [`smooth_abs`](../../api/mercury/surrogate/fn.smooth_abs.html) | `abs(x)` |
| [`smooth_clamp`](../../api/mercury/surrogate/fn.smooth_clamp.html) | `clamp(x, low, high)` |
| [`softmax`](../../api/mercury/surrogate/fn.softmax.html), [`softmin`](../../api/mercury/surrogate/fn.softmin.html) | `max`/`min` over many values (log-sum-exp) |
| [`ks_max`](../../api/mercury/surrogate/fn.ks_max.html) | Kreisselmeier-Steinhauser aggregate of many constraints |
| [`softplus`](../../api/mercury/surrogate/fn.softplus.html), [`swish`](../../api/mercury/surrogate/fn.swish.html) | `max(0, x)` and its gated variant |
| [`sigmoid`](../../api/mercury/surrogate/fn.sigmoid.html) | Step functions, with [`SigmoidType`](../../api/mercury/surrogate/enum.SigmoidType.html) |
| [`blend`](../../api/mercury/surrogate/fn.blend.html) | `tanh` switch between two values |

```rust
use mercury::surrogate::{smooth_abs, smooth_max};

// Close to the hard function away from the kink, smooth across it.
let m = smooth_max(1.0, 3.0, 50.0)?;
assert!((m - 3.0).abs() < 1e-6);
let a = smooth_abs(0.0, 10.0)?;
assert!(a >= 0.0 && a < 0.2);
# Ok::<(), mercury::Error>(())
```

A common pattern is to aggregate many path constraints `gᵢ ≤ 0` into one
with `ks_max`, which overestimates the true maximum by at most
`ln(n)/rho`, so the aggregated constraint stays conservative.

## Example

```rust,ignore
{{#include ../../examples/branching_logic.rs}}
```
