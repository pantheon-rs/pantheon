# Working on Atlas

- Atlas is flight code. `crate-layers`, `flight-build` (`just flight`) and
  `no-panic` (`just no-panic`) enforce the dependency, target and
  panic-path rules; `tests/no_panic_probe.rs` fails until a new public
  function has a call in `nix/no-panic/src/main.rs`. Failures are typed
  `Result`s; sizes are const generics or caller-provided slices.
- Everything generic is written once over `Float` and must also trace: no
  `if` on a value, no `==` on `T`, both arms of `if_else` finite. Mercury's
  tests run each primitive native-vs-traced; Atlas's own tests check `f64`
  behavior against independent answers.
- `f64` math goes through `libm`, never `std`, so host and target agree bit
  for bit; `arm-golden` runs `tests/golden.rs` on the target to check. In
  tests, call `Float::sin(x)`, not `x.sin()`, which is `std`'s.
- Favor clarity over cleverness: plain functions, the formula in the doc
  comment, and the conventions in [docs](docs/index.md).
