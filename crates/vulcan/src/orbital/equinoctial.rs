//! Modified equinoctial elements, nonsingular for circular and
//! equatorial orbits.
//!
//! They hold for every conic, where the classical set divides by zero
//! (M. J. H. Walker, B. Ireland and J. Owens, "A set of
//! modified equinoctial orbit elements", *Celestial Mechanics* 36 (1985),
//! 409–419).
//!
//! In terms of the classical elements:
//!
//! | Element | Definition |
//! | --- | --- |
//! | `p` | `a (1 - e²)` |
//! | `f`, `g` | `e cos(ω + Ω)`, `e sin(ω + Ω)` |
//! | `h`, `k` | `tan(i/2) cos Ω`, `tan(i/2) sin Ω` |
//! | `L` | `Ω + ω + ν` |
//!
//! Their one singularity is the retrograde equatorial orbit, `i = π`,
//! where `tan(i/2)` is infinite.
//!
//! ```
//! use atlas::linalg::Vector3;
//! use vulcan::orbital::InertialState;
//! use vulcan::orbital::equinoctial::ModifiedEquinoctial;
//!
//! // A circular equatorial orbit: every classical angle but one is
//! // undefined, but the equinoctial elements are plain.
//! let gm: f64 = 3.986_004_418e14;
//! let speed = (gm / 42.164e6).sqrt();
//! let geo = InertialState {
//!     r_m: Vector3::new(0.0, 42.164e6, 0.0),
//!     v_mps: Vector3::new(-speed, 0.0, 0.0),
//! };
//! let mee = ModifiedEquinoctial::from_state(&geo, gm);
//! assert!((mee.semi_latus_rectum_m - 42.164e6).abs() < 1e-6);
//! assert!(mee.f.abs() < 1e-15 && mee.h.abs() < 1e-15);
//! assert!((mee.true_longitude_rad - core::f64::consts::FRAC_PI_2).abs() < 1e-15);
//! ```

use atlas::linalg::Vector3;
use atlas::{Float, if_else, lt};

use super::elements::OrbitalElements;
use super::{InertialState, SINGULAR_THRESHOLD, norm};
use crate::angle::wrap_to_2pi;

/// The six modified equinoctial elements of a two-body orbit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModifiedEquinoctial<T> {
    /// Semi-latus rectum `p`, in m.
    pub semi_latus_rectum_m: T,
    /// `f = e cos(ω + Ω)`.
    pub f: T,
    /// `g = e sin(ω + Ω)`.
    pub g: T,
    /// `h = tan(i/2) cos Ω`.
    pub h: T,
    /// `k = tan(i/2) sin Ω`.
    pub k: T,
    /// True longitude `L = Ω + ω + ν`, in rad, in `[0, 2π)`.
    pub true_longitude_rad: T,
}

impl<T: Float> ModifiedEquinoctial<T> {
    /// The elements of the orbit through `state` about a body of
    /// gravitational parameter `gm_m3ps2`.
    ///
    /// With `h⃗ = r⃗ × v⃗`, its unit normal `n̂`, and the eccentricity vector
    /// `e⃗ = v⃗ × h⃗ / μ − r̂`:
    ///
    /// ```text
    /// p = |h⃗|² / μ
    /// k = n_x / (1 + n_z),   h = −n_y / (1 + n_z)
    /// f = e⃗ · f̂,   g = e⃗ · ĝ,   L = atan2(r⃗ · ĝ, r⃗ · f̂)
    /// ```
    ///
    /// with the equinoctial axes
    ///
    /// ```text
    /// f̂ = (1 + h² − k², 2hk, −2k) / s²
    /// ĝ = (2hk, 1 − h² + k², 2h) / s²,   s² = 1 + h² + k²
    /// ```
    ///
    /// (Walker, Ireland and Owens 1985; Vallado, *Fundamentals of
    /// Astrodynamics and Applications*, 4th ed., §2.4.3). Near the
    /// retrograde pole `1 + n_z` cancels, so there `k` and `h` come from
    /// the equal `n_x (1 − n_z) / (n_x² + n_y²)` and its `n_y` twin.
    ///
    /// The state must span a plane, `r⃗ × v⃗ ≠ 0`: a rectilinear or zero
    /// state gives NaN elements. Simulation assembly checks its inputs;
    /// this function does not.
    pub fn from_state(state: &InertialState<T>, gm_m3ps2: f64) -> Self {
        let (pos, vel) = (&state.r_m, &state.v_mps);
        let r_mag = norm(pos);
        let h_vec = pos.cross(vel);
        let h_mag = norm(&h_vec);
        let normal = h_vec / h_mag;
        // tan(i/2) = sin i / (1 + cos i) = (1 − cos i) / sin i: the first
        // form for prograde orbits, the second for retrograde ones, each
        // with its denominator kept off zero so both stay finite traced.
        let tiny = T::from(f64::MIN_POSITIVE);
        let prograde_scale = T::one() / (normal.z + 1.0).max(tiny);
        let sin2_i = normal.x * normal.x + normal.y * normal.y;
        let retrograde_scale = (-normal.z + 1.0) / sin2_i.max(tiny);
        let scale = if_else(lt(normal.z, T::zero()), retrograde_scale, prograde_scale);
        let k = normal.x * scale;
        let h = -normal.y * scale;
        let [f_hat, g_hat] = equinoctial_axes(h, k);
        let e_vec = vel.cross(&h_vec).map(|c| c / gm_m3ps2) - pos / r_mag;
        Self {
            semi_latus_rectum_m: h_mag * h_mag / gm_m3ps2,
            f: e_vec.dot(&f_hat),
            g: e_vec.dot(&g_hat),
            h,
            k,
            true_longitude_rad: wrap_to_2pi(pos.dot(&g_hat).atan2(pos.dot(&f_hat))),
        }
    }

    /// The inertial position and velocity on these elements about a body
    /// of gravitational parameter `gm_m3ps2`:
    ///
    /// ```text
    /// r = p / (1 + f cos L + g sin L)
    /// r⃗ = r (cos L f̂ + sin L ĝ)
    /// v⃗ = √(μ/p) (−(g + sin L) f̂ + (f + cos L) ĝ)
    /// ```
    ///
    /// with the axes of [`from_state`](Self::from_state) (Walker, Ireland
    /// and Owens 1985).
    pub fn to_state(&self, gm_m3ps2: f64) -> InertialState<T> {
        let [f_hat, g_hat] = equinoctial_axes(self.h, self.k);
        let (sin_l, cos_l) = (self.true_longitude_rad.sin(), self.true_longitude_rad.cos());
        let r = self.semi_latus_rectum_m / (self.f * cos_l + self.g * sin_l + 1.0);
        let speed = (T::from(gm_m3ps2) / self.semi_latus_rectum_m).sqrt();
        InertialState {
            r_m: f_hat * (r * cos_l) + g_hat * (r * sin_l),
            v_mps: f_hat * (-speed * (self.g + sin_l)) + g_hat * (speed * (self.f + cos_l)),
        }
    }

    /// The equinoctial elements of classical elements `oe`.
    pub fn from_classical(oe: &OrbitalElements<T>) -> Self {
        let e = oe.eccentricity;
        let periapsis_longitude = oe.raan_rad + oe.arg_periapsis_rad;
        let tan_half_i = (oe.inclination_rad * 0.5).tan();
        Self {
            semi_latus_rectum_m: oe.semi_major_axis_m * (-e * e + 1.0),
            f: e * periapsis_longitude.cos(),
            g: e * periapsis_longitude.sin(),
            h: tan_half_i * oe.raan_rad.cos(),
            k: tan_half_i * oe.raan_rad.sin(),
            true_longitude_rad: wrap_to_2pi(periapsis_longitude + oe.true_anomaly_rad),
        }
    }

    /// The classical elements of these, with the conventions of
    /// [`elements`](super::elements) where an angle is undefined.
    pub fn to_classical(&self) -> OrbitalElements<T> {
        let ecc = self.f.hypot(self.g);
        let tan_half_i = self.h.hypot(self.k);
        // sin i = 2 tan(i/2) / (1 + tan²(i/2)), against the same threshold
        // as `OrbitalElements::from_state`, so both routes pick the same
        // convention (also near i = π, where the node is as undefined).
        let sin_i = tan_half_i * 2.0 / (tan_half_i * tan_half_i + 1.0);
        let equatorial = lt(sin_i, T::from(SINGULAR_THRESHOLD));
        let circular = lt(ecc, T::from(SINGULAR_THRESHOLD));
        // Where i = 0, the node is the x axis: Ω = 0. Substituting the
        // inputs, not the output, keeps atan2(0, 0) out of the traced graph.
        let (h, k) = (
            if_else(equatorial, T::one(), self.h),
            if_else(equatorial, T::zero(), self.k),
        );
        let raan = k.atan2(h);
        // Where e = 0, measure from the node: ϖ = Ω.
        let (f, g) = (
            if_else(circular, T::one(), self.f),
            if_else(circular, T::zero(), self.g),
        );
        let periapsis_longitude = if_else(circular, raan, g.atan2(f));
        OrbitalElements {
            semi_major_axis_m: self.semi_latus_rectum_m / (-ecc * ecc + 1.0),
            eccentricity: ecc,
            inclination_rad: tan_half_i.atan() * 2.0,
            raan_rad: wrap_to_2pi(raan),
            arg_periapsis_rad: wrap_to_2pi(periapsis_longitude - raan),
            true_anomaly_rad: wrap_to_2pi(self.true_longitude_rad - periapsis_longitude),
        }
    }
}

/// The equinoctial axes `f̂` and `ĝ` in the orbit plane, `f̂` at
/// longitude 0 and `ĝ` at 90°.
fn equinoctial_axes<T: Float>(h: T, k: T) -> [Vector3<T>; 2] {
    let s2 = h * h + k * k + 1.0;
    let alpha2 = h * h - k * k;
    [
        Vector3::new(alpha2 + 1.0, h * k * 2.0, -k * 2.0) / s2,
        Vector3::new(h * k * 2.0, -alpha2 + 1.0, h * 2.0) / s2,
    ]
}
