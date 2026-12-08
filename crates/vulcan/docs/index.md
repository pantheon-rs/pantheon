# Vulcan

[![CI](https://github.com/pantheon-rs/pantheon/actions/workflows/vulcan.yml/badge.svg)](https://github.com/pantheon-rs/pantheon/actions/workflows/vulcan.yml)
[![codecov](https://codecov.io/gh/pantheon-rs/pantheon/branch/main/graph/badge.svg?flag=vulcan)](https://app.codecov.io/gh/pantheon-rs/pantheon?flags%5B0%5D=vulcan)
[![API](https://img.shields.io/badge/api-rustdoc-blue)](../api/vulcan/index.html)

The physics models of pantheon-rs. Each is written once over
[Atlas](../atlas/index.md)'s `Float`: it runs as `f64` on the host and on
the flight target with the same bits, and [Mercury](../mercury/index.md)
traces the same source for derivatives, trim and optimization. Vulcan is
`no_std`, never allocates and never links CasADi.

```rust
use atlas::Float;
use vulcan::angle::{rad_to_deg, wrap_to_180};
use vulcan::units::{ft_to_m, kt_to_mps};

/// Climb angle in degrees, in [-180, 180), from a vertical speed in ft/min
/// and a ground speed in knots.
fn climb_angle_deg<T: Float>(vs_fpm: T, gs_kt: T) -> T {
    let vs_mps = ft_to_m(vs_fpm) / 60.0;
    wrap_to_180(rad_to_deg(vs_mps.atan2(kt_to_mps(gs_kt))))
}

// 1,000 ft/min at 120 kt: about 4.7 degrees.
let gamma = climb_angle_deg(1_000.0, 120.0);
assert!((gamma - 4.70).abs() < 0.01);
```

## What is in it

| Area | Highlights |
| --- | --- |
| Constants | EGM2008 zonal harmonics, Sun and Moon, CODATA 2018, the 1976 standard atmosphere, time epochs; each with its source |
| Earth model | `WGS84`, `GRS80` and `SPHERICAL` ellipsoids, derived `b`, `e²`, `e'²` and mean radius at compile time |
| Units | Length, speed, mass, force, inertia, pressure and temperature conversions with exact factors |
| Angles | Degrees, radians and arcseconds; branch-free wrapping to `[-π, π)`, `[0, 2π)`, `[-180, 180)`, `[0, 360)` |
| Geodetic coordinates | `Lla` and `Spherical` positions; Vermeille's closed-form ECEF to geodetic, exact to rounding with finite derivatives at the poles and equator; latitudes and radii of curvature |
| Geodesics | Great-circle distance, bearings and destination on a sphere; Karney's inverse and direct geodesic problems on the ellipsoid, to 15 nm, converging for antipodal points, traceable through a fixed Newton count |
| Line of sight | Look angles and rates finite at zero range; ray crossings of spheres, planes and the ellipsoid with a hit flag that traces; field-of-view cones, projections, the ground track point, horizon range and arc, and Earth blockage exact on the ellipsoid |
| Local frames | Rotations from ECEF to NED, ENU and geocentric NED, and from NED to a launch rail and the cross-range, down-range, altitude frame; positions in each |
| Vehicle frames | Body axes from Euler angles; flight-path angles and axes from velocity, finite at rest and in vertical flight; stability and wind axes |
| Time | Integer-nanosecond `Epoch`s read in TAI, TT, GPS, UTC (23:59:60 included) and TDB; two-part Julian dates that resolve nanoseconds; Gregorian dates and weekdays; the IERS leap-second table, which refuses dates it does not cover; GPS weeks with rollover resolution |
| Earth rotation | The rotation angle from ECEF to inertial at a constant rate or by IAU 1982 GMST, generic in the elapsed time |
| Earth orientation | GCRS to ITRS by the IAU 2006/2000A CIO-based chain, within 0.1 µas of ERFA, or by IAU 2000B, GMST or a constant rate; `UT1 − UTC`, polar motion and pole offsets interpolated from an IERS table |
| Sun and Moon | Geocentric positions in GCRS and ITRS from TT: the Almanac's Sun within 40″ of JPL DE441 and Meeus's 120-term Moon within 20 km, both carried from the ecliptic of date by IAU 2006 precession |
| Eclipses | Cylindrical shadows, and conical ones with the exact overlap of the solar and occulting disks through umbra, penumbra and annular phases, for the Earth or the Moon |
| Frame kinematics | Inertial velocity, Coriolis and centrifugal accelerations, the Earth and transport rates of the NED frame, range and range rate |
| Atmosphere | The U.S. Standard Atmosphere 1976 from -5 to 1000 km in its own closed forms, smooth for optimizers; an exponential model with inverse lookups; one `AtmosphereState` for both |
| Gravity | Point mass; `J₂`–`J₄` in closed form; spherical harmonics by the normalized Cunningham recursion with EGM2008 and EGM96 to degree and order 70; all finite over the poles; third-body pulls in Battin's form, exact however close to the center |
| Magnetic field | A tilted centered dipole in closed form; WMM2025 (2025 to 2030) and IGRF-14 (1900 to 2030) with secular variation, summed by the gravity models' pole-safe recursion; field in ECEF or NED and its declination, inclination and intensities |
| Mass properties | Mass, CG and inertia; sphere, cylinder and box; joining and removing parts by the parallel axis theorem; frame changes; principal axes that trace; physical checks as `Result` |
| Rigid-body dynamics | 6-DOF state and derivative with any inertia tensor, packed to a 13-vector for integrators; inertia-rate and jet-damping terms for variable mass; translational dynamics in ECEF |
| Point mass and guided | 3-DOF state, load factor, velocity from flight-path angles, specific energy; pseudo-5-DOF bank-to-turn and skid-to-turn force directions, velocity and turn rates, coordinated-turn bank, second-order attitude response |
| Oscillators and pendulums | Damped 1-DOF oscillators and spring-damper conversions, energies; planar motion; simple pendulums with the exact period by the arithmetic-geometric mean; a spherical pendulum in a unit-vector form with no singularity |
| Slosh | Pendulum and spring-mass analogs driven by the tank's specific force, so they hold on the pad, under boost and in free fall; their forces on the tank; Abramson's first-mode frequency and slosh mass for upright cylinders |
| Rail launch | Rail direction and on-rail attitude, acceleration along the rail with friction from the full normal load, the rail's reaction, a 0/1 on-rail flag to blend with |
| Linear systems | Exact discrete first- and second-order systems for any damping (branch-free across ζ = 1), their step responses, overshoot and settling; zero-order-hold, Tustin and Euler discretization at any size |
| Nonlinear elements | Saturation, rate limit, deadband and hysteresis, exact and smooth for optimizers |
| Orbital mechanics | Classical elements to and from position and velocity, with stated conventions at circular and equatorial orbits; modified equinoctial elements, nonsingular there and valid for every conic; Kepler's equation by Markley's solver, one fixed algorithm on every lane; continuous anomaly conversions that keep the revolution count; universal-variable propagation of any conic, a fixed Laguerre–Conway solve on every lane; Lambert's problem by Izzo's method with multiple revolutions; period, vis-viva, energy and escape speed; Hohmann and bi-elliptic transfers, plane changes and combined burns |
| Propulsion | Thrust, specific impulse and the rocket equation with its inverse; thrust with ambient pressure, thrust coefficient and characteristic velocity; electric thrust and flow from power; fuel flow and the Breguet range and endurance |
| Air data | Airspeed with wind, dynamic pressure, Mach and Reynolds numbers, angle of attack and sideslip that stay finite at rest |
| Wind | Wind from speed and direction; linear, power-law and logarithmic shear with Davenport-Wieringa roughness lengths |
| Turbulence | MIL-F-8785C intensities and scale lengths at every height, Dryden and von Kármán gusts discretized exactly at any step, gust angular rates, the 1-cosine discrete gust |

The [architecture](architecture.md) states the rules every model follows
and how models are tested; the [examples](examples.md) are complete
programs that CI builds and runs.

## Using Vulcan

Inside the workspace, depend on it by path:

```toml
[dependencies]
vulcan = { version = "0.1", path = "../vulcan" }
```

Vulcan builds anywhere Rust's `core` does, bare-metal targets included,
and needs neither CasADi nor the Nix shell's native libraries.

## Reference

- [API reference (rustdoc)](../api/vulcan/index.html): every public item,
  with tested examples.
- [Source](https://github.com/pantheon-rs/pantheon/tree/main/crates/vulcan)
  and the [parity plan with the C++ Vulcan](https://github.com/pantheon-rs/pantheon/issues/111).

Vulcan is MIT licensed.
