# Point spacing

[`spacing`](../../api/atlas/spacing/index.html) fills a slice the caller
owns with points on an interval, so it never allocates. The slice's length
is the number of points, at least two, and the first and last elements are
the endpoints exactly, not the result of arithmetic on them. `logspace`
takes exponents, so its ends are `10^start` and `10^end`. Interior points
stay finite whenever the ends are, even when `end - start` or
`end / start` would overflow.

```rust
use atlas::spacing::{cosine_spacing, linspace, logspace};

let mut t = [0.0; 5];
linspace(0.0, 10.0, &mut t)?;
assert_eq!(t, [0.0, 2.5, 5.0, 7.5, 10.0]);

// Dense at both ends: Chebyshev–Lobatto nodes.
let mut nodes = [0.0; 5];
cosine_spacing(-1.0, 1.0, &mut nodes)?;
assert!(nodes[1] - nodes[0] < nodes[2] - nodes[1]);

let mut decades = [0.0; 3];
logspace(0.0, 2.0, &mut decades)?;
assert!((decades[2] - 100.0).abs() < 1e-12);
# Ok::<(), atlas::spacing::SpacingError>(())
```

| Function | Points |
| --- | --- |
| `linspace` | evenly spaced |
| `cosine_spacing` | dense at both ends |
| `sinspace` | dense at the start, or at the end when `reverse` is set |
| `logspace` | `10^e` for evenly spaced exponents |
| `geomspace` | a constant ratio between neighbors; endpoints nonzero and of one sign |

Endpoints may be any `Float`, traced ones included. Failures are a
[`SpacingError`](../../api/atlas/spacing/enum.SpacingError.html): too few
points, a non-finite `logspace` exponent, or `geomspace` endpoints that are
zero, non-finite or of opposite signs. Endpoints are checked before the
slice's length, so an empty slice checks them alone. Endpoints only known
when a trace is evaluated are not checked; an invalid pair gives points
that mean nothing there.

Mercury's `linspace` and friends allocate a `Vec` and call these.
