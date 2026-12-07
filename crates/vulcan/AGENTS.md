# Working on Vulcan

- Vulcan is flight code, held to Atlas's rules by the same checks:
  `crate-layers`, `flight-build` (`just flight`) and `no-panic`
  (`just no-panic`); `tests/no_panic_probe.rs` fails until a new public
  function has a call in `nix/no-panic/src/main.rs`. `no_std`, no
  allocation, failures as typed `Result`s, sizes as const generics.
- Every model is written once over `atlas::Float` and must trace: no `if`
  on a value, no `==` on `T`, both arms of `if_else` finite, loops only
  over structural counts. Every generic function gets a native-vs-traced
  and finite-difference test with `mercury::testing` in this crate's
  `tests/`; mercury is a dev-dependency only (`testsWith` in
  `nix/crate-layers.nix`).
- Check models against outside references first (SOFA/ERFA, published
  model test values, an independent propagator); the C++ Vulcan's outputs
  are a cross-check, never the only check. Port its tests, not its layout,
  and fix its bugs, saying so in the PR.
- Values are plain `T: Float`; units and frames go in names (`alt_m`,
  `q_body_from_ned`, `dcm_ned_from_ecef`). Constants live once, in
  `constants` or `earth`, each with its source.
- Rustdoc on every public item gives the formula and its source.
