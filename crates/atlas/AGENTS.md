# Working on Atlas

- Atlas is flight code. It stays `no_std` with no `alloc`, adds no panic
  paths, never depends on CasADi or a host crate, and must build for
  `thumbv7em-none-eabihf` (check by hand with
  `cargo build -p atlas --target thumbv7em-none-eabihf` until #110 puts it
  in CI). Failures are typed `Result`s; sizes are const
  generics or caller-provided slices.
- Everything generic is written once over `Real` and must also trace: no
  `if` on a value, no `==` on `T`, both arms of `if_else` finite. Mercury's
  tests run each primitive native-vs-traced; Atlas's own tests check `f64`
  behavior against independent answers.
- `f64` math goes through `libm`, never `std`, so host and target agree bit
  for bit. In tests, call `Real::sin(x)`, not `x.sin()`, which is `std`'s.
- Favor clarity over cleverness: plain functions, the formula in the doc
  comment, and the conventions in [docs](docs/index.md).
