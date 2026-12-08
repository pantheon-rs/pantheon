//! The zonal harmonics `J₂`, `J₃` and `J₄` in closed form.

use atlas::Float;
use atlas::linalg::Vector3;

use crate::constants::earth::{
    EGM2008_GM_M3PS2, EGM2008_J2, EGM2008_J3, EGM2008_J4, EGM2008_RADIUS_M,
};

/// Gravity of an axially symmetric body to degree 4: a point mass plus
/// the zonal harmonics `J₂` (oblateness), `J₃` (the north-south pear
/// shape) and `J₄`.
///
/// With `s = z / r` the sine of geocentric latitude and `Pₙ` the Legendre
/// polynomials, the potential is
///
/// `U = -GM / r (1 - Σₙ Jₙ (R / r)ⁿ Pₙ(s))`
///
/// and the acceleration, its negative gradient, is
///
/// `a = -GM r̂ / r² + GM Σₙ Jₙ Rⁿ / rⁿ⁺² (((n + 1) Pₙ + s P'ₙ) r̂ - P'ₙ ẑ)`
///
/// (Vallado, *Fundamentals of Astrodynamics and Applications*, 4th ed.,
/// §8.7). Nothing divides by `cos φ`, so it is finite over the poles. A
/// zero coefficient drops its term: [`Zonal::EGM2008_J2`] is the `J₂`
/// model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Zonal {
    /// Gravitational parameter `GM`, in m³/s².
    pub gm_m3ps2: f64,
    /// Reference radius `R` of the coefficients, in m.
    pub radius_m: f64,
    /// `J₂ = -√5 C̄₂₀`.
    pub j2: f64,
    /// `J₃ = -√7 C̄₃₀`.
    pub j3: f64,
    /// `J₄ = -3 C̄₄₀`.
    pub j4: f64,
}

impl Zonal {
    /// `J₂` to `J₄` of EGM2008 (tide-free), with its `GM` and radius.
    pub const EGM2008: Self = Self {
        gm_m3ps2: EGM2008_GM_M3PS2,
        radius_m: EGM2008_RADIUS_M,
        j2: EGM2008_J2,
        j3: EGM2008_J3,
        j4: EGM2008_J4,
    };

    /// `J₂` alone of EGM2008, with its `GM` and radius.
    pub const EGM2008_J2: Self = Self {
        j3: 0.0,
        j4: 0.0,
        ..Self::EGM2008
    };

    /// Gravitational acceleration at ECEF position `r_ecef_m`, in m/s².
    pub fn acceleration_mps2<T: Float>(&self, r_ecef_m: &Vector3<T>) -> Vector3<T> {
        let r2 = r_ecef_m.dot(r_ecef_m);
        let r = r2.sqrt();
        let r_hat = r_ecef_m / r;
        let s = r_hat.z;
        let s2 = s * s;
        let q = T::from(self.radius_m) / r;
        let q2 = q * q;
        // Pₙ(s) and P'ₙ(s).
        let p2 = (s2 * 3.0 - 1.0) * 0.5;
        let dp2 = s * 3.0;
        let p3 = s * (s2 * 5.0 - 3.0) * 0.5;
        let dp3 = (s2 * 15.0 - 3.0) * 0.5;
        let p4 = (s2 * (s2 * 35.0 - 30.0) + 3.0) * 0.125;
        let dp4 = s * (s2 * 35.0 - 15.0) * 0.5;
        // Jₙ (R / r)ⁿ, for n = 2, 3, 4.
        let k2 = q2 * self.j2;
        let k3 = q2 * q * self.j3;
        let k4 = q2 * q2 * self.j4;
        // a = GM / r² (c_r r̂ - c_z ẑ).
        let c_r =
            k2 * (p2 * 3.0 + s * dp2) + k3 * (p3 * 4.0 + s * dp3) + k4 * (p4 * 5.0 + s * dp4) - 1.0;
        let c_z = k2 * dp2 + k3 * dp3 + k4 * dp4;
        let scale = T::from(self.gm_m3ps2) / r2;
        Vector3::new(r_hat.x * c_r, r_hat.y * c_r, r_hat.z * c_r - c_z) * scale
    }

    /// Gravitational potential at ECEF position `r_ecef_m`, in m²/s².
    pub fn potential_m2ps2<T: Float>(&self, r_ecef_m: &Vector3<T>) -> T {
        let r = r_ecef_m.dot(r_ecef_m).sqrt();
        let s = r_ecef_m.z / r;
        let s2 = s * s;
        let q = T::from(self.radius_m) / r;
        let q2 = q * q;
        let p2 = (s2 * 3.0 - 1.0) * 0.5;
        let p3 = s * (s2 * 5.0 - 3.0) * 0.5;
        let p4 = (s2 * (s2 * 35.0 - 30.0) + 3.0) * 0.125;
        let correction = q2 * (p2 * self.j2 + q * (p3 * self.j3 + q * p4 * self.j4));
        (correction - 1.0) * self.gm_m3ps2 / r
    }
}
