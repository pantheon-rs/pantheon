# Working on Atlas

- Atlas is flight code. It stays `no_std` with no `alloc`, has no panicking
  paths of its own, never depends on CasADi or a host crate, and builds for
  `thumbv7em-none-eabihf`. Failures are typed `Result`s; sizes are const
  generics or caller-provided slices.
- Everything generic is written once over `Real` and must also trace: no
  `if` on a value, no `==` on `T`, both arms of `if_else` finite. Mercury's
  tests run each primitive native-vs-traced; Atlas's own tests check `f64`
  behavior against independent answers.
- `f64` math goes through `libm`, never `std`, so host and target agree bit
  for bit. In tests, call `Real::sin(x)`, not `x.sin()`, which is `std`'s.
- Favor clarity over cleverness: plain functions, the formula in the doc
  comment, and the conventions in [docs](docs/index.md).
