//! Two-body orbital mechanics.
//!
//! Classical and modified equinoctial elements and their conversions to
//! and from an inertial state, Kepler's equation and the anomalies, the
//! quantities of an orbit, two-body propagation, Lambert's problem, and
//! impulsive transfers.
//!
//! The central body enters as its gravitational parameter `GM`, in m³/s²
//! (for the Earth, [`WGS84.gm_m3ps2`](crate::earth::WGS84)). States are in
//! the body-centered inertial frame that `GM` belongs to, such as ECI for
//! the Earth.
//!
//! | Module | What it holds |
//! | --- | --- |
//! | [`elements`] | [`OrbitalElements`](elements::OrbitalElements), to and from an [`InertialState`] |
//! | [`equinoctial`] | [`ModifiedEquinoctial`](equinoctial::ModifiedEquinoctial) elements, nonsingular for circular and equatorial orbits |
//! | [`anomaly`] | Kepler's equation and the mean, eccentric and true anomalies |
//! | [`propagation`] | Two-body propagation of any conic in universal variables |
//! | [`lambert`] | Lambert's problem by Izzo's method, for `f64` |
//! | [`quantities`] | Period, vis-viva, energy, escape and circular speed, mean motion, semi-latus rectum, radius |
//! | [`transfer`] | Hohmann and bi-elliptic transfers, plane changes and combined maneuvers |
//!
//! ```
//! use atlas::linalg::Vector3;
//! use vulcan::earth::WGS84;
//! use vulcan::orbital::InertialState;
//! use vulcan::orbital::elements::OrbitalElements;
//!
//! // A 7000 km circular orbit inclined 51.6°.
//! let gm = WGS84.gm_m3ps2;
//! let speed = (gm / 7.0e6).sqrt();
//! let incl = 51.6_f64.to_radians();
//! let state = InertialState {
//!     r_m: Vector3::new(7.0e6, 0.0, 0.0),
//!     v_mps: Vector3::new(0.0, speed * incl.cos(), speed * incl.sin()),
//! };
//! let oe = OrbitalElements::from_state(&state, gm);
//! assert!((oe.semi_major_axis_m - 7.0e6).abs() < 1e-6);
//! assert!((oe.inclination_rad - incl).abs() < 1e-15);
//! ```

use atlas::Float;
use atlas::linalg::Vector3;

pub mod anomaly;
pub mod elements;
pub mod equinoctial;
pub mod lambert;
pub mod propagation;
pub mod quantities;
pub mod transfer;

/// Position and velocity in a body-centered inertial frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InertialState<T> {
    /// Position, in m.
    pub r_m: Vector3<T>,
    /// Velocity, in m/s.
    pub v_mps: Vector3<T>,
}

/// Below this eccentricity an orbit counts as circular, and below this
/// `sin i` as equatorial, where the classical angles they define are
/// replaced by the conventions in [`elements`].
pub const SINGULAR_THRESHOLD: f64 = 1e-12;

/// `|v|` without `nalgebra`'s `norm`, which needs a real field.
fn norm<T: Float>(v: &Vector3<T>) -> T {
    v.dot(v).sqrt()
}
