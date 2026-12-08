# Vulcan

[![CI](https://github.com/pantheon-rs/pantheon/actions/workflows/vulcan.yml/badge.svg)](https://github.com/pantheon-rs/pantheon/actions/workflows/vulcan.yml)
[![codecov](https://codecov.io/gh/pantheon-rs/pantheon/branch/main/graph/badge.svg?flag=vulcan)](https://app.codecov.io/gh/pantheon-rs/pantheon?flags%5B0%5D=vulcan)
[![Docs](https://img.shields.io/badge/docs-guide%20%26%20API-blue)](https://pantheon-rs.github.io/pantheon/vulcan/)

The physics models of pantheon-rs, written once over Atlas's `Float`: they
run on plain `f64` on the host and on the flight target with the same bits,
and Mercury traces the same source for derivatives and optimization. Vulcan
is `no_std`, never allocates and never links CasADi. It is the Rust port of
the C++ [Vulcan](https://github.com/tanged123/vulcan).

```rust
use vulcan::angle::{deg_to_rad, wrap_to_pi};
use vulcan::earth::WGS84;
use vulcan::units::ft_to_m;

// Cruise at FL350 over the pole: the distance from the Earth's center.
let r_m = WGS84.b_m + ft_to_m(35_000.0);
assert!((r_m - 6_367_420.3).abs() < 0.1);

// A heading of 350° is -10° in [-π, π).
assert!((wrap_to_pi(deg_to_rad(350.0)) - deg_to_rad(-10.0)).abs() < 1e-15);
```

What is here: physical constants with their sources, the WGS 84, GRS 80
and spherical Earth models, unit conversions with exact factors, angle
wrapping, geodetic coordinates, great circles and geodesics, line-of-sight geometry, local
frames, time scales and leap seconds with an integer-nanosecond epoch,
the Earth rotation angle, the U.S. Standard
Atmosphere 1976 to 1000 km and an exponential
atmosphere, air data, gravity from a point mass to EGM2008 at degree
70, the geomagnetic field from a dipole to WMM2025 and IGRF-14, wind, shear and turbulence, rigid-body mass properties, 6-DOF, 3-DOF
and pseudo-5-DOF equations of motion, oscillators, slosh and rail
launch, linear systems and nonlinear elements for actuators, rocket,
electric and air-breathing propulsion, and two-body orbital mechanics. The [guide](docs/index.md) has the contracts, the
[examples](examples/) run in CI, and the API is in rustdoc.
