# Lookup tables

[`table`](../../api/atlas/table/index.html) holds gridded data in
fixed-size arrays (`Table1<N>`, `Table2<N1, N2>`, `Table3<N1, N2, N3>`)
and interpolates it multilinearly at any `Float`. Nothing allocates, so a
table can be part of flight code: a drag curve, a lift map over Mach and
angle of attack, a thrust profile.

```rust
use atlas::table::{Extrapolation, Table1, Table2};

// Thrust in N against burn time in s.
let thrust = Table1::new([0.0, 0.2, 2.5, 3.0], [0.0, 900.0, 600.0, 0.0])?;
assert_eq!(thrust.eval(0.2), 900.0); // a grid point gives its value exactly
assert!((thrust.eval(1.35) - 750.0).abs() < 1e-12);
assert_eq!(thrust.eval(5.0), 0.0); // held at the last value

// Lift coefficient: rows are Mach, columns angle of attack in rad.
let cl = Table2::new(
    [0.3, 0.9],
    [-0.1, 0.0, 0.1, 0.2],
    [[-0.45, 0.0, 0.50, 1.0], [-0.55, 0.0, 0.60, 1.1]],
)?
.with_extrapolation(Extrapolation::Linear);
assert!((cl.eval(0.6, 0.15) - 0.8).abs() < 1e-12);
assert!((cl.eval(0.3, 0.3) - 1.5).abs() < 1e-12); // continued past alpha = 0.2
# Ok::<(), atlas::table::TableError>(())
```

## Building a table

Grids are strictly increasing, finite, and at least two points long;
values are finite. `Table2` values are one row per first-axis point
(`values[i][k]` at `(x1[i], x2[k])`), and `Table3` nests one level deeper.
A bad table is a [`TableError`](../../api/atlas/table/enum.TableError.html)
that names the axis and index, or the row-major position of a bad value.

## Outside the grid

| Mode | Beyond the grid |
| --- | --- |
| `Extrapolation::Clamp` (default) | each coordinate is held to its grid's range, as the C++ Vulcan's tables did |
| `Extrapolation::Linear` | the boundary cell's multilinear function continues outward along every axis |

A NaN coordinate gives NaN in both modes rather than passing as a
boundary value, and so does an infinite one under linear extrapolation.

## How it traces

A symbolic query has no value to search the grid with, so a lookup
instead weighs every grid point by its linear-interpolation "hat":
`1 - t` and `t` for the two ends of the cell holding the query, exactly
zero elsewhere, with the cell picked by `lt` and `ge` rather than a
branch. Every table entry is visited once per lookup, so the cost is the
table's size and the same for every query. That suits aerodynamic and
propulsion tables of up to a few thousand entries. For larger tables, or
B-spline and cubic methods on the host, use Mercury's
[interpolation](../../mercury/guide/interpolation.md).

The derivative of a lookup is the slope of the cell it lands in, and it
jumps across grid lines, as linear interpolation does.
