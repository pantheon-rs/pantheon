//! Vulcan: the physics models of pantheon-rs, written once over
//! [`atlas::Float`].
//!
//! Every model is a plain function or a small `Copy` struct generic over
//! `T: Float`. With `f64` it runs natively, on the host and on the flight
//! target with the same bits; with Mercury's symbolic `Sym` the same source
//! traces into a CasADi graph for derivatives, trim and optimization. Like
//! Atlas, Vulcan is `no_std`, never allocates and has no panic path.
//!
//! Values are plain numbers. Units and frames go in names: `alt_m`,
//! `v_ned_mps`, `dcm_ned_from_ecef`.
//!
//! ```
//! use vulcan::angle::{deg_to_rad, wrap_to_pi};
//! use vulcan::earth::WGS84;
//! use vulcan::units::ft_to_m;
//!
//! // The WGS 84 polar radius, from its two defining parameters.
//! assert!((WGS84.b_m - 6_356_752.314_245).abs() < 1e-6);
//! // 10,000 ft in meters, exactly.
//! assert_eq!(ft_to_m(10_000.0), 3_048.0);
//! // A heading of 350° is -10° in [-π, π).
//! assert!((wrap_to_pi(deg_to_rad(350.0)) - deg_to_rad(-10.0)).abs() < 1e-15);
//! ```
//!
//! | Module | What it holds |
//! | --- | --- |
//! | [`constants`] | Physical constants, each with its source: Earth gravity (EGM2008), Sun, Moon, CODATA 2018, the 1976 standard atmosphere, time epochs |
//! | [`earth`] | Reference ellipsoids: [`WGS84`](earth::WGS84), [`GRS80`](earth::GRS80), [`SPHERICAL`](earth::SPHERICAL) |
//! | [`units`] | Unit conversions with exact factors: length, speed, mass, force, inertia, pressure, temperature |
//! | [`angle`] | Degrees and radians, and wrapping to `[-π, π)`, `[0, 2π)`, `[-180, 180)` and `[0, 360)` |
//! | [`geodetic`] | Geodetic ([`Lla`](geodetic::Lla)) and geocentric positions, Vermeille's closed-form ECEF to geodetic, latitudes and radii of curvature |
//! | [`geodesic`] | Great circles on a sphere (haversine, bearings, destination) and Karney's geodesics on the ellipsoid, the inverse and direct problems to 15 nm |
//! | [`line_of_sight`] | Look angles and their rates, rays against spheres, planes and the ellipsoid, cones, projections, the ground track point, the horizon and Earth blockage |
//! | [`local_frames`] | Rotations from ECEF to NED, ENU, geocentric NED, and from NED to a launch rail and the cross-range, down-range, altitude frame; positions in them |
//! | [`vehicle_frames`] | Body axes from Euler angles, flight-path axes and angles from velocity, stability and wind axes |
//! | [`frame_kinematics`] | Inertial velocity, Coriolis and centrifugal accelerations, the Earth and transport rates of the NED frame, range and range rate |
//! | [`calendar`] | Gregorian dates as whole numbers: validation, leap years, day of year, weekday, the modified Julian day |
//! | [`julian_date`] | Two-part Julian dates, as SOFA splits them, and Julian centuries |
//! | [`leap_seconds`] | `TAI − UTC` from the IERS table, which refuses dates it does not cover |
//! | [`epoch`] | Instants as integer TAI nanoseconds, read in TAI, TT, GPS, UTC and TDB, as Julian dates, UTC calendar times and GPS weeks |
//! | [`earth_orientation`] | GCRS to ITRS by the IAU 2006/2000A CIO-based chain at four fidelities, with Earth orientation parameters from an IERS table |
//! | [`earth_rotation`] | The Earth rotation angle, at a constant rate or by IAU 1982 GMST |
//! | [`ephemeris`] | Geocentric Sun and Moon in GCRS and ITRS: the Almanac's Sun to 40″, Meeus's Moon to 20 km |
//! | [`eclipse`] | Cylindrical and conical shadows, with the exact penumbra of two disks |
//! | [`atmosphere`] | The [U.S. Standard Atmosphere 1976](atmosphere::ussa1976) from -5 to 1000 km and an [exponential](atmosphere::exponential) model, behind one [`AtmosphereState`](atmosphere::AtmosphereState) |
//! | [`gravity`] | Point mass, the zonal harmonics `J₂`–`J₄`, spherical harmonics with EGM2008 and EGM96 to degree and order 70, and third-body pulls |
//! | [`magnetic`] | The geomagnetic field: a tilted centered dipole, WMM2025 and IGRF-14 with secular variation, in ECEF or NED, and the field's elements |
//! | [`mass`] | Mass, CG and inertia of rigid bodies: solid shapes, joining and removing parts by the parallel axis theorem, frame changes, principal axes, physical checks |
//! | [`rigid_body`] | 6-DOF equations of motion: state, derivative, 13-vector packing, variable-mass terms, translational dynamics in ECEF |
//! | [`point_mass`] | 3-DOF point mass: state and derivative, load factor, velocity from flight-path angles, specific energy |
//! | [`guided`] | Pseudo-5-DOF guided vehicles: bank-to-turn and skid-to-turn force directions, velocity and turn rates, coordinated-turn bank, second-order attitude response |
//! | [`oscillators`] | Damped oscillators and their spring-damper parameters, planar motion, simple pendulums with the exact large-amplitude period, and a nonsingular spherical pendulum |
//! | [`slosh`] | Pendulum and spring-mass slosh analogs driven by specific force, their forces on the tank, and cylindrical-tank parameters (Abramson) |
//! | [`rail_launch`] | Rail direction and attitude, motion along the rail with Coulomb friction, the rail's reaction, on-rail blending |
//! | [`linear_systems`] | Exact discrete first- and second-order systems for any damping, their step responses, and zero-order-hold, Tustin and Euler discretization |
//! | [`nonlinear_elements`] | Saturation, rate limit, deadband and hysteresis, exact and smooth |
//! | [`orbital`] | Classical and modified equinoctial elements to and from an inertial state, Kepler's equation and the anomalies, universal-variable propagation, Lambert's problem, orbital quantities, Hohmann and bi-elliptic transfers and plane changes |
//! | [`propulsion`] | Rocket thrust, specific impulse and the rocket equation, thrust with altitude, `C_F` and `c*`, electric thrust from power, fuel flow and the Breguet range and endurance |
//! | [`air_data`] | Airspeed, dynamic pressure, Mach and Reynolds numbers, angle of attack and sideslip |
//! | [`aero_forces`] | Forces and moments from body- or wind-axes coefficients and a reference geometry, moment transfer to the CG, nondimensional rates for damping derivatives |
//! | [`trim`] | Longitudinal trim for pseudo-6-DOF: angle of attack for a required lift coefficient, and with a pitch control the deflection that zeroes the pitching moment, by fixed-count Newton steps that trace |
//! | [`noise`] | White noise, random walk and Gauss-Markov processes discretized exactly, with their spectra and Allan variances |
//! | [`imu_noise`] | IMU noise from Allan parameters (white noise, bias instability, rate random walk), consumer to navigation grade |
//! | [`wind_profile`] | Wind from speed and direction, and linear, power-law and logarithmic shear |
//! | [`turbulence`] | MIL-F-8785C turbulence intensities and scale lengths, gust angular rates, the 1-cosine discrete gust |
//! | [`dryden`] | Dryden spectra and their forming filters, discretized exactly |
//! | [`von_karman`] | von Kármán spectra and the handbook's rational forming filters, discretized exactly |

#![no_std]
#![forbid(unsafe_code)]
// Flight code must not panic. These lints catch explicit panics early;
// the `no-panic` check (`just no-panic`) catches every other kind.
#![cfg_attr(
    not(test),
    deny(
        clippy::panic,
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::unreachable,
        clippy::todo,
        clippy::unimplemented
    )
)]

pub mod atmosphere;
pub mod gravity;
pub mod magnetic;
pub mod orbital;
pub mod propulsion;

mod aero;
mod base;
mod coordinates;
mod dynamics;
mod sensors;
mod solar_system;
mod systems;
mod time;
mod wind;

// The source is grouped by category; every module keeps a flat public path
// (`vulcan::earth`, `vulcan::units`, ...).
pub use aero::{aero_forces, air_data, trim};
pub use base::{angle, constants, earth, units};
pub use coordinates::{
    earth_orientation, earth_rotation, frame_kinematics, geodesic, geodetic, line_of_sight,
    local_frames, vehicle_frames,
};
pub use dynamics::{guided, mass, oscillators, point_mass, rail_launch, rigid_body, slosh};
pub use sensors::{imu_noise, noise};
pub use solar_system::{eclipse, ephemeris};
pub use systems::{linear_systems, nonlinear_elements};
pub use time::{calendar, epoch, julian_date, leap_seconds};
pub use wind::{dryden, turbulence, von_karman, wind_profile};

/// The README and the site's guide pages, run as doctests so their examples
/// stay correct. `tests/guides.rs` fails if a page with runnable Rust is
/// missing here.
#[cfg(doctest)]
#[allow(dead_code)]
mod guides {
    macro_rules! guide {
        ($name:ident, $path:literal) => {
            #[doc = include_str!($path)]
            struct $name;
        };
    }
    guide!(Readme, "../README.md");
    guide!(Landing, "../docs/index.md");
    guide!(Architecture, "../docs/architecture.md");
}
