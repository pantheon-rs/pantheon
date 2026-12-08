# Examples

Complete programs in [`crates/vulcan/examples/`](https://github.com/pantheon-rs/pantheon/tree/main/crates/vulcan/examples).
CI builds and runs every one of them, so they stay in step with the API.
Run one from the repository root; `just example vulcan` lists them and `just examples vulcan` runs them all:

```bash
just example vulcan atmosphere_profile
```

| Example | What it shows |
| --- | --- |
| [`atmosphere_profile`](#atmosphere_profile) | The 1976 standard atmosphere from sea level to 1000 km, beside the exponential model |
| [`look_angles`](#look_angles) | Azimuth, elevation and range from a ground station to a satellite through the station's ENU frame |
| [`geodesics`](#geodesics) | Great circles and ellipsoidal geodesics between airports, a waypoint out of the Cape, and a nearly antipodal pair |
| [`line_of_sight`](#line_of_sight) | Look angles and rates to a satellite, its ground point, Earth blockage and a sensor footprint |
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
| [`imu_allan`](#imu_allan) | The four IMU grades' datasheet figures, and the Allan deviation of an hour of simulated tactical-grade gyro noise |
| [`magnetic_survey`](#magnetic_survey) | WMM2025, IGRF-14 and their dipole at five sites on the ground and in LEO, and a century of declination at London |
| [`mission_clock`](#mission_clock) | A 1 kHz mission clock across the 2016 leap second, read in UTC, TT, GPS weeks and Earth rotation angles |
| [`station_in_gcrs`](#station_in_gcrs) | A ground station carried into the GCRS with IERS parameters, and how far each lower Earth orientation fidelity puts it |
| [`sunlit_orbit`](#sunlit_orbit) | Shadow entry and exit of a 400 km orbit by the conical model with the analytical Sun, and the Sun's and Moon's pulls beside the Earth's |
| [`turbulence`](#turbulence) | MIL-F-8785C intensities and scale lengths through the boundary layer, and a minute of Dryden and von Kármán gusts |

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

## geodesics

Heathrow to JFK on a sphere and on WGS 84, a waypoint 500 nmi out of
Kennedy Space Center by both, and Wellington to Salamanca, nearly
antipodal, where Vincenty's method fails and Karney's converges.

```rust,ignore
{{#include ../examples/geodesics.rs}}
```

## line_of_sight

A ground station near Fairbanks tracks a satellite at 550 km: look
angles and their rates, the point under the satellite, which satellites
further south it can see over the Earth, where its sensor boresight meets
the ground, and whether the station sits in that sensor's field of view.

```rust,ignore
{{#include ../examples/line_of_sight.rs}}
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

## imu_allan

The consumer, industrial, tactical and navigation presets in datasheet
units, then one hour of a tactical-grade gyro at 100 Hz drawn from a
seeded stream. Its overlapping Allan deviation follows the white-noise
`N/√τ` line at short averaging times and flattens onto the bias-instability
floor `0.664 B` near 100 s.

```rust,ignore
{{#include ../examples/imu_allan.rs}}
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

## magnetic_survey

The field at five sites, on the ground and at 550 km, from WMM2025 with
its declination and inclination, how far IGRF-14 differs, and the
magnitude of the models' centered dipole, which overstates the field in
the South Atlantic anomaly by half; then London's declination swinging east over 125 years
of IGRF.

```rust,ignore
{{#include ../examples/magnetic_survey.rs}}
```

## mission_clock

A launch two seconds before the leap second at the end of 2016: a 1 kHz
loop adds integer milliseconds, and each second the epoch is read as UTC,
through 23:59:60, as a TT modified Julian date, as a GPS week and seconds,
and as the IAU 1982 sidereal angle beside a constant-rate Earth.

```rust,ignore
{{#include ../examples/mission_clock.rs}}
```

## station_in_gcrs

Cape Canaveral in the GCRS every six hours over the first two days of
2024, with `UT1 − UTC`, polar motion and the pole offsets from IERS
Bulletin B interpolated from a three-day table. The IAU 2006/2000A chain
places the station; a constant rate and IAU 1982 GMST, which leave out
precession and nutation, are 8 to 37 km off, and IAU 2000B a few
millimetres.

```rust,ignore
{{#include ../examples/station_in_gcrs.rs}}
```

## sunlit_orbit

A circular 400 km orbit at 51.6° from the June 2024 solstice, with the Sun
from the analytical ephemeris. Each second the conical shadow model gives
the visible fraction of the solar disk; each orbit prints when the
spacecraft enters the penumbra and the umbra, when it leaves, and how
long the eclipse lasts, about 35 minutes with 9 s of penumbra. Then the
Earth's pull every quarter hour beside the Sun's and Moon's, a millionth
of it.

```rust,ignore
{{#include ../examples/sunlit_orbit.rs}}
```

## turbulence

Moderate turbulence from 10 m to 3 km: the MIL-F-8785C intensities and
scale lengths at each height, with the mean wind of a logarithmic profile
in the surface layer. Then a minute of flight at 300 m through Dryden and
von Kármán turbulence started in their stationary distributions, with the
sample RMS of each axis beside the model's and the Dryden gust angular
rates.

```rust,ignore
{{#include ../examples/turbulence.rs}}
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
