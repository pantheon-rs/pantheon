# Vulcan architecture

Vulcan holds the physics models of pantheon-rs
([#106](https://github.com/pantheon-rs/pantheon/issues/106)): the Earth
model, frames and time scales, atmosphere and wind, gravity, ephemerides,
magnetic field, mass properties, equations of motion, sensor error
processes and actuator dynamics. It is a flight crate built on Atlas only;
truth models in the plant and navigation models in the filter call the same
code at different fidelities.

## Source layout

Sources are grouped by category, as in Atlas; tests mirror the same
folders, one test binary per category. Every module keeps a flat public
path (`vulcan::earth`, `vulcan::units`), re-exported from `lib.rs`;
`atmosphere`, `gravity`, `magnetic` and `orbital` are themselves public, since their
models share a state type or coefficient tables, and `propulsion` is a
category of one module.

| Folder | Contents |
| --- | --- |
| `base/` | `constants`, `earth` (reference ellipsoids), `units`, `angle` |
| `coordinates/` | `geodetic`, `geodesic`, `line_of_sight`, `local_frames`, `vehicle_frames`, `frame_kinematics`, `earth_rotation`, `earth_orientation` |
| `time/` | `calendar`, `julian_date`, `leap_seconds`, `epoch` |
| `atmosphere/` | `atmosphere`: the shared `AtmosphereState`, `ussa1976`, `exponential` |
| `gravity/` | `gravity`: point mass, `Zonal`, `SphericalHarmonics`, third-body pulls, and the generated `egm2008` and `egm96` tables |
| `magnetic/` | `magnetic`: `Dipole`, `GeomagneticModel` with `WMM2025` and `IGRF14`, and the generated `wmm2025` and `igrf14` tables |
| `solar_system/` | `ephemeris` (Sun and Moon), `eclipse` |
| `dynamics/` | `mass`, `rigid_body`, `point_mass`, `guided`, `oscillators`, `slosh`, `rail_launch` |
| `systems/` | `linear_systems`, `nonlinear_elements` |
| `orbital/` | `orbital`: `InertialState`, `elements`, `equinoctial`, `anomaly`, `propagation`, `lambert`, `quantities`, `transfer` |
| `propulsion/` | `propulsion`: rocket, nozzle, electric and air-breathing relations |
| `aero/` | `air_data`, `aero_forces`, `trim` |
| `sensors/` | `noise`, `imu_noise` |
| `wind/` | `wind_profile`, `turbulence`, `dryden`, `von_karman` |

`tests/layout.rs` fails if a file in a `tests/<category>/` folder is not
declared in that folder's `main.rs`; `tests/guides.rs` fails if a page
with runnable Rust is not run as a doctest.

## Flight-safe rules

The rules are Atlas's ([Atlas architecture](../atlas/architecture.md)),
held by the same checks. `crate-layers` puts Vulcan in the flight world on
Atlas alone and fails if CasADi enters the tree of its normal or build
dependencies. `flight-build` builds it for `thumbv7em-none-eabihf`, and
`no-panic` links a probe that calls every public `f64` entry point, which
`tests/no_panic_probe.rs` keeps complete. The library is `no_std`, forbids
`unsafe`, and denies explicit panics outside tests. Every `f64` function
goes through Atlas's `Float`, so through libm, and gives the same bits on
host and target.

## Writing a model

- **Generic over `Float`, branch-free on values.** A model is a function
  or a small `Copy` struct over `T: Float`. Branch on values with
  `atlas::if_else` and `atlas::select`, on structure (a fidelity chosen by
  an enum, a loop count) with ordinary Rust.
- **Units and frames in names.** Values are plain `T`; a quantity carries
  its unit and frame in its name (`alt_m`, `v_ned_mps`,
  `dcm_ned_from_ecef`). There are no unit or frame types, and no runtime
  frame graph: a frame change is a function that returns the rotation it
  applies.
- **Constants once, with sources.** Physical constants live in
  [`constants`](../api/vulcan/constants/index.html) and the ellipsoids in
  [`earth`](../api/vulcan/earth/index.html); each names its source.
  Coefficients that belong to one model (a gravity field's, an
  atmosphere's) stay with that model's own parameters.
- **Fidelity is a choice of the caller.** Several fidelities of one model
  share an interface where they can, so truth and navigation pick their
  own.

## Testing a model

Every model has three kinds of test, in `tests/<category>/`:

1. **Outside references.** Values from the model's defining document or
   an independent implementation (SOFA/ERFA, published test values, the
   standard's own tables), never only from this code or the C++ Vulcan.
2. **Ported C++ tests.** The cases of the C++ Vulcan's tests at
   [`d694603`](https://github.com/tanged123/vulcan/tree/d6946033f2070adc26a0cf864350b40ef1f5c5e5),
   with its known bugs fixed and the fix stated in the pull request.
3. **Native against traced.** `mercury::testing::assert_differentiable`
   evaluates the model on `f64` and traced through Mercury's `Sym`, and
   checks the traced Jacobian against central finite differences.

Mercury is a dev-dependency, listed in Vulcan's `testsWith` in
`nix/crate-layers.nix`. The flight checks only ever run
`cargo build -p <package>` for the target, which never builds
dev-dependencies (`nix/flight-toolchain.nix` fails evaluation for any
other form), so CasADi stays out of every flight binary. An optional
`symbolic` feature was rejected: cargo unifies features across a build,
so one crate enabling it would put CasADi into a flight binary.
