# Examples

Complete programs in [`crates/vulcan/examples/`](https://github.com/pantheon-rs/pantheon/tree/main/crates/vulcan/examples).
CI builds and runs every one of them, so they stay in step with the API.
Run one from the repository root; `just example vulcan` lists them and `just examples vulcan` runs them all:

```bash
just example vulcan atmosphere_profile
```

| Example | What it shows |
| --- | --- |
| [`getting_started`](#getting_started) | One generic density function evaluated as `f64`, then traced and differentiated exactly by mercury |
| [`atmosphere_profile`](#atmosphere_profile) | The 1976 standard atmosphere from sea level to 1000 km, beside the exponential model |
| [`look_angles`](#look_angles) | Azimuth, elevation and range from a ground station to a satellite through the station's ENU frame |
| [`geodesics`](#geodesics) | Great circles and ellipsoidal geodesics between airports, a waypoint out of the Cape, and a nearly antipodal pair |
| [`line_of_sight`](#line_of_sight) | Look angles and rates to a satellite, its ground point, Earth blockage and a sensor footprint |
| [`air_data`](#air_data) | Wind, body axes and the flight condition of a climbing aircraft at several altitudes |
| [`glider_6dof`](#glider_6dof) | A minimal 6-DOF: an unpowered aircraft with a lift table and stability derivatives settles back to its trimmed glide after a bank and sideslip upset |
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
| [`wind_climb`](#wind_climb) | Two climb waypoints through wind shear chosen by `Opti` from several starts, since the cost has a local minimum at each corner |
| [`orbital_optimization`](#orbital_optimization) | A bi-elliptic transfer's middle apoapsis, a rendezvous phase angle and a plane change split between two burns, each solved by `Opti` |
| [`slosh_stability`](#slosh_stability) | A pitch autopilot for a rocket with sloshing propellant, swept and then tuned by `Opti` through 500 RK4 steps of the step response |
| [`hypersonic_reentry`](#hypersonic_reentry) | The constant bank that flies a glider furthest sideways from entry to 30 km, under heating and load limits, solved by `Opti` through 200 RK4 steps |
| [`comprehensive_ascent`](#comprehensive_ascent) | A first stage's gravity turn with the pitch kick and a throttle bucket through max-Q chosen by `Opti` for the fastest burnout above 75 km |
| [`lunar_transfer`](#lunar_transfer) | A porkchop of Lambert arcs from a 400 km parking orbit to the Moon in January 2027, refined by `Opti` through the propagator for the cheapest injection plus capture |

## getting_started

The write-once claim in one page: `air_density` is generic over `Float`, so
it runs on `f64`, and `Function::trace` turns the same code into a CasADi
graph whose exact gradient matches a central difference. Also shows a few
unit conversions and constants.

```rust,ignore
{{#include ../examples/getting_started.rs}}
```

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

## glider_6dof

A small unpowered aircraft, roughly Beard and McLain's Aerosonde, flown on
the rigid-body equations with forces and moments from `aero_forces`: lift
from an atlas table that stalls past 14°, a parabolic drag polar, and
linear moment derivatives with rate damping. Released from its trimmed
glide with a 15° bank and 3° of sideslip, it settles to the flight-path
angle and angle of attack that `C_m = 0` predicts.

```rust,ignore
{{#include ../examples/glider_6dof.rs}}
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

## wind_climb

The C++ demo's climb from 100 m to 2,000 m through a power-law shear,
with a fuel rate that rises with the square of the airspeed needed
against the headwind. The cost, the trapezoids between two waypoints, is
written once over `Float`: the survey reads it in `f64`, and `Opti`
traces it through Mercury to place the waypoints. The trapezoids make it
nonconvex, so each corner of the feasible set is a local minimum; one
solve from the uniform climb, as the C++ demo did, stops at one of them,
so the example solves from four starts and keeps the best. Then the
MIL-F-8785C moderate intensities at the chosen heights.

```rust,ignore
{{#include ../examples/wind_climb.rs}}
```

## orbital_optimization

Three of the C++ demo's problems through `Opti`. A bi-elliptic transfer
from 7,000 km to 105,000 km whose cost falls as its middle apoapsis
rises, so the optimum is the bound. The lead angle for a Hohmann
rendezvous, checked against its closed form, with `1 − cos` of the miss
angle where the C++ squared its sine, which is also zero with the target
opposite. And the split of a 28.5° plane change between the two burns
of a transfer to GEO: about 8% at perigee.

```rust,ignore
{{#include ../examples/orbital_optimization.rs}}
```

## slosh_stability

A rigid rocket with a gimbaled engine and a pendulum slosh analog of its
propellant, coupled through the mass matrix of their kinetic energy, under
a PD autopilot with a low-pass filter on the rate. A sweep of the gains
picks a start, then `Opti` tunes both gains and the filter cutoff to
minimize tracking error, slosh and gimbal use over the simulated step
response, and the example checks the optimum is stationary by finite
differences of the `f64` simulation.

```rust,ignore
{{#include ../examples/slosh_stability.rs}}
```

## hypersonic_reentry

A lifting glider (L/D 1.5) enters at 120 km and 7.5 km/s and glides to
30 km over a spherical Earth with the 1976 atmosphere. A sweep of constant
bank angles shows the trade between turning and staying up; `Opti` then
chooses the bank and the flight time for the most cross-range, with
Sutton–Graves stagnation heating and load factor limited at every step.
The heating limit binds.

```rust,ignore
{{#include ../examples/hypersonic_reentry.rs}}
```

## comprehensive_ascent

A nine-engine first stage carrying its upper stage rises vertically,
pitches over, and flies a gravity turn to burnout, through the 1976
atmosphere with thrust falling with ambient pressure. The sweep shows that
when the kick starts hardly matters once its size is matched, so `Opti`
chooses the kick's size and how far to throttle back through max-Q, for
the fastest burnout at 75 km or higher with dynamic pressure under 30 kPa.
Both limits bind.

```rust,ignore
{{#include ../examples/comprehensive_ascent.rs}}
```

## lunar_transfer

The Moon's position comes from the analytical ephemeris over January 2027.
A porkchop grid of Lambert arcs from a 400 km parking orbit in the Moon's
plane prices each departure day and time of flight as the injection burn
plus the burn into a 100 km lunar orbit. `Opti` then refines the best cell.
It chooses the day, the time of flight, the departure angle and the
injection burn itself, flies that burn through the two-body propagator,
and requires the arc to end at the Moon. The optimum is checked against a
Lambert solve and against a Hohmann transfer to the Moon's distance on the
arrival day.

```rust,ignore
{{#include ../examples/lunar_transfer.rs}}
```
