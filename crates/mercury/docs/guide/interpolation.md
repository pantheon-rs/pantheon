# Interpolation

Aerodynamic coefficients, thrust curves and atmosphere tables usually arrive
as data. Mercury turns them into functions that work in generic model code:
built once from `f64` data, then evaluated natively in simulation and traced
with exact derivatives inside optimization.

| Data | Type | Module |
| --- | --- | --- |
| Values on a rectilinear N-D grid | [`Interpolator`](../../api/mercury/interp/struct.Interpolator.html) | [`interp`](../../api/mercury/interp/index.html) |
| Scattered points in N-D | [`Rbf`](../../api/mercury/scattered/struct.Rbf.html) | [`scattered`](../../api/mercury/scattered/index.html) |
| A table in a CSV file | [`Interpolator::from_csv`](../../api/mercury/interp/struct.Interpolator.html#method.from_csv) | [`interp`](../../api/mercury/interp/index.html) |

## Gridded tables

[`Interpolator::new`](../../api/mercury/interp/struct.Interpolator.html#method.new)
takes one strictly increasing grid per dimension and the table values with
the first dimension running fastest.
[`eval`](../../api/mercury/interp/struct.Interpolator.html#method.eval) is
generic over `Scalar`:

- **`f64`** finds the cell (by binary search for `Linear`, `Hermite` and
  `BSpline`; `Nearest` scans the grid midpoints) and touches only the table
  values around it: the `2^N` corners for `Linear`, up to `4^N` values for
  `Hermite` and `BSpline`. It never calls CasADi.
- **`Sym`** builds the same arithmetic as a branch-free expression over the
  whole table, so the graph grows with the table; traced lookups suit
  tables up to a few thousand entries.

Both lanes agree to the last bit, including outside the grid.

```rust
use mercury::Function;
use mercury::interp::{Interpolator, Method};

// A 1-D thrust curve: 0 N at t = 0 s, 10 N at 1 s, 30 N at 2 s.
let thrust = Interpolator::new(vec![vec![0.0, 1.0, 2.0]], vec![0.0, 10.0, 30.0], Method::Linear)?;
assert!((thrust.eval(&[1.5])? - 20.0).abs() < 1e-12);

// Traced, the slope on the second segment is exactly 20 N/s.
let f = Function::trace("thrust", &[("t", 1)], &["f"], |x| {
    vec![vec![thrust.eval(&x[0][..]).expect("one coordinate")]]
})?;
assert!((f.jacobian(0, 0)?.eval(&[&[1.5]])?[0][0] - 20.0).abs() < 1e-12);
# Ok::<(), mercury::Error>(())
```

### Methods

| [`Method`](../../api/mercury/interp/enum.Method.html) | Smoothness | Notes |
| --- | --- | --- |
| `Linear` | C⁰ | Multilinear in each cell; the only method with linear extrapolation |
| `Nearest` | Piecewise constant | Zero derivative; for lookups, not optimization |
| `Hermite` | C¹ | Catmull-Rom slopes as in Metis; local, monotone on mildly varying data |
| `BSpline` | C² | Not-a-knot cubic B-spline through every value; best for optimization, needs 4+ points per dimension |

### Outside the grid

[`with_extrapolation`](../../api/mercury/interp/struct.Interpolator.html#method.with_extrapolation)
chooses what a query outside the grid returns
([`Extrapolation`](../../api/mercury/interp/enum.Extrapolation.html)):
`Clamp` (the default) clamps each coordinate first, `Linear` continues the
boundary cell outward, and `Fill(v)` returns a constant.
[`with_output_bounds`](../../api/mercury/interp/struct.Interpolator.html#method.with_output_bounds)
clamps interpolated and extrapolated results, for tables that must stay
physical. A `Fill` value is returned as given, outside the bounds too, so
choose one within them.

### Tables whose values are variables

[`Interpolator::parametric`](../../api/mercury/interp/struct.Interpolator.html#method.parametric)
fixes only the grids; [`eval_with_values`](../../api/mercury/interp/struct.Interpolator.html#method.eval_with_values)
then takes the table values as `Scalar`s, so the values themselves can be
decision variables, for example when fitting a table to data with
[`Opti`](optimization.md). [`interpn`](../../api/mercury/interp/fn.interpn.html)
is a one-call convenience for fixed `f64` values.

## Scattered data

[`Rbf::fit`](../../api/mercury/scattered/struct.Rbf.html#method.fit) fits a
radial basis function interpolant with an affine tail through scattered
points, numerically and once. The fitted `Rbf` then evaluates in generic
model code, or resamples onto a regular grid with
[`resample`](../../api/mercury/scattered/struct.Rbf.html#method.resample) or
[`resample_uniform`](../../api/mercury/scattered/struct.Rbf.html#method.resample_uniform),
giving a gridded `Interpolator` whose traced cost no longer grows with the
number of data points, plus the reconstruction error of that grid.

[`Kernel`](../../api/mercury/scattered/enum.Kernel.html) offers thin-plate
spline (the default choice), multiquadric, Gaussian, linear and cubic
kernels. Fitting needs at least `dims + 1` points not all on one
hyperplane.

## CSV tables

[`from_csv`](../../api/mercury/interp/struct.Interpolator.html#method.from_csv),
[`read_csv`](../../api/mercury/interp/struct.Interpolator.html#method.read_csv),
[`to_csv`](../../api/mercury/interp/struct.Interpolator.html#method.to_csv) and
[`write_csv`](../../api/mercury/interp/struct.Interpolator.html#method.write_csv)
read and write the two layouts of Metis' `table_from_file_demo`: a 1-D
two-column table, and a 2-D table with the first row and column as grids.
Errors name the line and field of a malformed entry.

## Example

```rust,ignore
{{#include ../../examples/table_from_file.rs}}
```
