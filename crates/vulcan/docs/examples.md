# Examples

Complete programs in [`crates/vulcan/examples/`](https://github.com/pantheon-rs/pantheon/tree/main/crates/vulcan/examples).
CI builds and runs every one of them, so they stay in step with the API.
Run one from the repository root:

```bash
cargo run -p vulcan --release --example atmosphere_profile
```

| Example | What it shows |
| --- | --- |
| [`atmosphere_profile`](#atmosphere_profile) | The 1976 standard atmosphere from sea level to 1000 km, beside the exponential model |
| [`look_angles`](#look_angles) | Azimuth, elevation and range from a ground station to a satellite through the station's ENU frame |
| [`air_data`](#air_data) | Wind, body axes and the flight condition of a climbing aircraft at several altitudes |
| [`mass_budget`](#mass_budget) | A spacecraft joined from a bus, tanks and panels, its CG and inertia as the tanks drain, and its principal axes |
| [`tumbling_body`](#tumbling_body) | A torque-free box spun near its intermediate axis flips over and over while energy and momentum hold |
| [`guided_turn`](#guided_turn) | A bank-to-turn aircraft rolled into a level coordinated turn by a second-order autopilot |
| [`rail_departure`](#rail_departure) | A sounding rocket up its rail with friction, then its tank's slosh frequency and a pendulum analog swinging under the boost |
| [`fin_actuator`](#fin_actuator) | A rate-limited second-order fin servo with backlash, and its state-space model discretized four ways |
| [`orbit_transfer`](#orbit_transfer) | A parking orbit to GEO by Hohmann with the plane change at apogee, the transfer sampled through Kepler's equation, and GEO in classical and equinoctial elements |
| [`intercept`](#intercept) | A rendezvous planned by scanning Lambert transfers for the cheapest, then flown by the propagator to check it arrives |
| [`propulsion_budget`](#propulsion_budget) | An engine's thrust and Isp with altitude, a stage's Δv, an ion thruster's thrust and xenon use, and an airliner's Breguet range |
| [`gravity_field`](#gravity_field) | Gravity over the globe from a point mass, `J₂`–`J₄` and EGM2008, and the error of each truncation |

## atmosphere_profile

Temperature, pressure, density, speed of sound and viscosity of the U.S.
Standard Atmosphere 1976 at its layer boundaries and above, with the ratio
of the exponential model's density to the standard's.

```rust,ignore
{{#include ../examples/atmosphere_profile.rs}}
```

## look_angles

A ground station near Fairbanks watches a polar pass at 550 km: each
satellite position goes to ECEF, into the station's east-north-up frame,
and out as azimuth, elevation and range, with a round trip back to
geodetic coordinates.

```rust,ignore
{{#include ../examples/look_angles.rs}}
```

## air_data

An aircraft climbing north through an easterly wind: the wind comes out of
the ground velocity, the air velocity is rotated into body axes, and
dynamic pressure, Mach, Reynolds number, angle of attack and sideslip
follow from the standard atmosphere.

```rust,ignore
{{#include ../examples/air_data.rs}}
```

## gravity_field

Gravity at places on the ground, in low orbit and at geostationary
altitude from EGM2008 to degree 70, with how far `J₂`–`J₄` and a point
mass fall from it, then how the error of a truncated field shrinks with
degree.

```rust,ignore
{{#include ../examples/gravity_field.rs}}
```

## mass_budget

A small spacecraft joined from a box bus, two solar panels and two
propellant tanks: the dry body is checked as physical, then mass, CG and
inertia follow the tanks as they drain, and the principal axes show the
tilt a half-full tank gives.

```rust,ignore
{{#include ../examples/mass_budget.rs}}
```

## tumbling_body

A box spun about its intermediate axis is unstable: the spin flips over,
back and forth (the Dzhanibekov effect). The state is packed to a
13-vector for a Runge-Kutta step, the quaternion is renormalized after
each step, and energy and the inertial angular momentum are printed as
they hold.

```rust,ignore
{{#include ../examples/tumbling_body.rs}}
```

## guided_turn

A pseudo-5-DOF aircraft at 120 m/s is commanded into a 3°/s turn: the
bank for a coordinated turn comes from `bank_for_turn_rad`, the bank
follows its command through a second-order response, lift follows bank
so the turn stays level, and the velocity rate traces the circle.

```rust,ignore
{{#include ../examples/guided_turn.rs}}
```

## rail_departure

A 35 kg sounding rocket climbs an 84° rail under 2.4 kN with friction
from its full normal load until the rail ends. Its cylindrical tank's
first slosh mode under the boost comes from Abramson's parameters, and a
pendulum analog kicked 2° swings at that frequency, lightly damped.

```rust,ignore
{{#include ../examples/rail_departure.rs}}
```

## fin_actuator

A fin command passes a rate limit, a 15 Hz second-order servo sampled at
1 kHz and gear backlash. Without the limit, the discrete servo sits on its
continuous step response at every sample; the same servo as a
state-space model is then discretized by zero-order hold, Tustin and both
Euler methods, against the exact coefficients.

```rust,ignore
{{#include ../examples/fin_actuator.rs}}
```

## orbit_transfer

A satellite in a 300 km parking orbit at 28.5° goes to geostationary
orbit: the period and speed of both orbits, the Hohmann burns coplanar
and with the plane change folded into the apogee burn, the transfer
orbit hour by hour from Kepler's equation, and the final orbit in
classical elements, where circular and equatorial leave only the true
longitude, beside the equinoctial elements, which stay plain.

```rust,ignore
{{#include ../examples/orbit_transfer.rs}}
```

## intercept

A chaser in a 400 km orbit plans a rendezvous with a target 2000 km
higher and 40° ahead. For each time of flight it propagates the target to
the arrival time, solves Lambert's problem between the two positions and
adds up the two burns; the cheapest transfer is then flown by the
propagator and arrives within nanometers of the target.

```rust,ignore
{{#include ../examples/intercept.rs}}
```

## propulsion_budget

A kerosene engine's thrust and specific impulse rise from sea level to
vacuum as ambient pressure stops pushing on its nozzle exit; nine of them
drive a stage whose Δv and propellant come from the rocket equation. An
ion thruster's thrust and flow follow from its power, and an airliner's
range and endurance from the Breguet equations.

```rust,ignore
{{#include ../examples/propulsion_budget.rs}}
```
