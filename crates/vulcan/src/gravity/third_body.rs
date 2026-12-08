//! The pull of a third body, such as the Sun or the Moon, on a spacecraft
//! orbiting a central body.

use atlas::Float;
use atlas::linalg::Vector3;

/// The acceleration, in m/s², that a third body adds to a spacecraft's
/// motion about a central body.
///
/// The spacecraft is at `r_sat_m` and the third body, of gravitational
/// parameter `gm_m3ps2`, at `r_body_m`, both relative to the central body.
///
/// It is the body's pull on the spacecraft less its pull on the central
/// body, `GM [(s − r)/|s − r|³ − s/|s|³]`, in Battin's form (*An
/// Introduction to the Mathematics and Methods of Astrodynamics*, rev. ed.
/// (1999), section 8.4), which avoids the cancellation between the two
/// nearly equal terms when `|r| ≪ |s|`:
///
/// ```text
/// a = −GM / |r − s|³ · (r + f(q) s),
/// q = r · (r − 2s) / |s|²,  f(q) = q (3 + 3q + q²) / (1 + (1 + q)^{3/2}).
/// ```
///
/// Not finite with the spacecraft at the third body's center, or with
/// the third body at the central body's (`r_body_m` zero, as from an
/// unset ephemeris).
pub fn third_body_acceleration_mps2<T: Float>(
    r_sat_m: &Vector3<T>,
    r_body_m: &Vector3<T>,
    gm_m3ps2: f64,
) -> Vector3<T> {
    let q = r_sat_m.dot(&(r_sat_m - r_body_m * T::from(2.0))) / r_body_m.dot(r_body_m);
    let one_plus_q = q + 1.0;
    // (1 + q)^{3/2} = |r − s|³ / |s|³.
    let cubed_ratio = one_plus_q * one_plus_q.sqrt();
    let f = q * (q * (q + 3.0) + 3.0) / (cubed_ratio + 1.0);
    let d = r_sat_m - r_body_m;
    let d2 = d.dot(&d);
    (r_sat_m + r_body_m * f) * (T::from(-gm_m3ps2) / (d2 * d2.sqrt()))
}
