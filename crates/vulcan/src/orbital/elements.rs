//! Classical (Keplerian) orbital elements, and their conversion to and
//! from an inertial position and velocity (Vallado, *Fundamentals of
//! Astrodynamics and Applications*, 4th ed., algorithms 9 and 10).
//!
//! The classical set loses angles where the orbit stops defining them.
//! Below [`SINGULAR_THRESHOLD`], these
//! conventions hold, and [`OrbitalElements::to_state`] inverts them:
//!
//! | Orbit | `Ω` | `ω` | `ν` |
//! | --- | --- | --- | --- |
//! | Equatorial | 0 | longitude of periapsis | true anomaly |
//! | Circular | right ascension of the node | 0 | argument of latitude |
//! | Both | 0 | 0 | true longitude |
//!
//! Angles near those thresholds are poorly determined, though the
//! position they give is not; the
//! [modified equinoctial elements](super::equinoctial) have no such
//! singularities.
//!
//! ```
//! use atlas::linalg::Vector3;
//! use vulcan::orbital::elements::OrbitalElements;
//!
//! let gm = 3.986_004_418e14;
//! let oe = OrbitalElements {
//!     semi_major_axis_m: 26_560e3,
//!     eccentricity: 0.01,
//!     inclination_rad: 55_f64.to_radians(),
//!     raan_rad: 1.0,
//!     arg_periapsis_rad: 2.0,
//!     true_anomaly_rad: 3.0,
//! };
//! let back = OrbitalElements::from_state(&oe.to_state(gm), gm);
//! assert!((back.semi_major_axis_m - oe.semi_major_axis_m).abs() < 1e-6);
//! assert!((back.arg_periapsis_rad - oe.arg_periapsis_rad).abs() < 1e-12);
//! ```

use atlas::linalg::Vector3;
use atlas::{Float, if_else, lt};

use super::{InertialState, SINGULAR_THRESHOLD, norm};
use crate::angle::wrap_to_2pi;

/// The six classical elements of a two-body orbit. Angles are in rad.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OrbitalElements<T> {
    /// Semi-major axis `a`, in m; negative for a hyperbola.
    pub semi_major_axis_m: T,
    /// Eccentricity `e`.
    pub eccentricity: T,
    /// Inclination `i`, in `[0, π]`.
    pub inclination_rad: T,
    /// Right ascension of the ascending node `Ω`, in `[0, 2π)`.
    pub raan_rad: T,
    /// Argument of periapsis `ω`, in `[0, 2π)`.
    pub arg_periapsis_rad: T,
    /// True anomaly `ν`, in `[0, 2π)`.
    pub true_anomaly_rad: T,
}

impl<T: Float> OrbitalElements<T> {
    /// The elements of the orbit through `state` about a body of
    /// gravitational parameter `gm_m3ps2` (Vallado algorithm 9).
    ///
    /// Angles come from `atan2` rather than `acos`, so they keep full
    /// precision near `0` and `π`. A parabola (`e = 1`) has an infinite
    /// semi-major axis; use the equinoctial elements there.
    ///
    /// The state must span a plane, `r⃗ × v⃗ ≠ 0`. A rectilinear state is
    /// not refused: it comes back with `e = 1` and arbitrary angles, so a
    /// caller that may pass one checks `|r⃗ × v⃗|` first.
    pub fn from_state(state: &InertialState<T>, gm_m3ps2: f64) -> Self {
        let (r, v) = (&state.r_m, &state.v_mps);
        let r_mag = norm(r);
        let h = r.cross(v);
        let h_mag = norm(&h);
        // Node vector ẑ × h, along the ascending node.
        let node = Vector3::new(-h.y, h.x, T::zero());
        let node_mag = h.x.hypot(h.y);
        let e_vec = v.cross(&h).map(|c| c / gm_m3ps2) - r.map(|c| c / r_mag);
        let e = norm(&e_vec);
        let energy = v.dot(v) * 0.5 - T::from(gm_m3ps2) / r_mag;

        // Where the node or periapsis is undefined, measure from the x
        // axis or the node instead.
        let equatorial = lt(node_mag, h_mag * SINGULAR_THRESHOLD);
        let circular = lt(e, T::from(SINGULAR_THRESHOLD));
        let x_axis = Vector3::new(h_mag, T::zero(), T::zero());
        let node = pick(equatorial, &x_axis, &node);
        let periapsis = pick(circular, &node, &e_vec);

        Self {
            semi_major_axis_m: T::from(-0.5 * gm_m3ps2) / energy,
            eccentricity: e,
            inclination_rad: node_mag.atan2(h.z),
            raan_rad: wrap_to_2pi(node.y.atan2(node.x)),
            arg_periapsis_rad: angle_about(&h, h_mag, &node, &periapsis),
            true_anomaly_rad: angle_about(&h, h_mag, &periapsis, r),
        }
    }

    /// The inertial position and velocity on these elements about a body
    /// of gravitational parameter `gm_m3ps2` (Vallado algorithm 10).
    ///
    /// The perifocal state, rotated by `R_z(Ω) R_x(i) R_z(ω)`.
    pub fn to_state(&self, gm_m3ps2: f64) -> InertialState<T> {
        let e = self.eccentricity;
        let p = self.semi_major_axis_m * (-e * e + 1.0);
        let (sin_nu, cos_nu) = (self.true_anomaly_rad.sin(), self.true_anomaly_rad.cos());
        let r = p / (e * cos_nu + 1.0);
        let speed = (T::from(gm_m3ps2) / p).sqrt();
        let [p_hat, q_hat] =
            perifocal_axes(self.raan_rad, self.inclination_rad, self.arg_periapsis_rad);
        InertialState {
            r_m: p_hat * (r * cos_nu) + q_hat * (r * sin_nu),
            v_mps: p_hat * (-speed * sin_nu) + q_hat * (speed * (e + cos_nu)),
        }
    }
}

/// The perifocal axes `P` (to periapsis) and `Q` (90° ahead in the
/// plane) of an orbit, the first two columns of `R_z(Ω) R_x(i) R_z(ω)`.
fn perifocal_axes<T: Float>(raan: T, inclination: T, arg_periapsis: T) -> [Vector3<T>; 2] {
    let (so, co) = (raan.sin(), raan.cos());
    let (si, ci) = (inclination.sin(), inclination.cos());
    let (sw, cw) = (arg_periapsis.sin(), arg_periapsis.cos());
    [
        Vector3::new(co * cw - so * sw * ci, so * cw + co * sw * ci, sw * si),
        Vector3::new(
            -(co * sw) - so * cw * ci,
            -(so * sw) + co * cw * ci,
            cw * si,
        ),
    ]
}

/// `if_true` where `condition`, else `if_false`, by component.
fn pick<T: Float>(condition: T, if_true: &Vector3<T>, if_false: &Vector3<T>) -> Vector3<T> {
    Vector3::new(
        if_else(condition, if_true.x, if_false.x),
        if_else(condition, if_true.y, if_false.y),
        if_else(condition, if_true.z, if_false.z),
    )
}

/// The angle from `from` to `to` measured about `h` (of length `h_mag`),
/// in `[0, 2π)`; both lie in the plane normal to `h`.
fn angle_about<T: Float>(h: &Vector3<T>, h_mag: T, from: &Vector3<T>, to: &Vector3<T>) -> T {
    wrap_to_2pi(from.cross(to).dot(h).atan2(from.dot(to) * h_mag))
}
