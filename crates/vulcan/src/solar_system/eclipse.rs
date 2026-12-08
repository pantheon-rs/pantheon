//! Eclipses: how much of the Sun a spacecraft sees past an occulting
//! body, by a cylindrical or a conical shadow.
//!
//! Positions are relative to the occulting body's center, in any inertial
//! or body-fixed frame, so the same functions serve the Earth's shadow
//! and the Moon's (subtract the Moon's position from the spacecraft's and
//! the Sun's first).
//!
//! | Model | Result | Use |
//! | --- | --- | --- |
//! | [`shadow_cylindrical`] | 0 or 1 | a parallel-ray shadow the width of the body |
//! | [`shadow_conical`] | the visible fraction of the solar disk, in `[0, 1]` | umbra, penumbra and annular phases |
//!
//! ```
//! use atlas::linalg::Vector3;
//! use vulcan::constants::sun::{AU_M, RADIUS_M};
//! use vulcan::earth::WGS84;
//! use vulcan::eclipse::shadow_conical;
//!
//! let r_sun_m = Vector3::new(AU_M, 0.0, 0.0);
//! let radius = WGS84.a_m;
//! // Directly behind the Earth in LEO: umbra.
//! let behind = Vector3::new(-7.0e6, 0.0, 0.0);
//! assert_eq!(shadow_conical(&behind, &r_sun_m, radius, RADIUS_M), 0.0);
//! // Off to the side: full Sun.
//! let side = Vector3::new(0.0, 7.0e6, 0.0);
//! assert_eq!(shadow_conical(&side, &r_sun_m, radius, RADIUS_M), 1.0);
//! ```

use atlas::linalg::Vector3;
use atlas::{Float, and, if_else, le, lt};

/// The illumination by a cylindrical shadow: `0` in the shadow, else `1`.
///
/// The spacecraft at `r_sat_m` is in the shadow when it is behind the body
/// of radius `body_radius_m`, as seen from the Sun at `r_sun_m`, and within
/// that radius of the shadow's axis.
///
/// The rays are parallel, so the penumbra is ignored and the shadow does
/// not narrow; it is a step, with no derivative at its edge.
///
/// A zero `r_sun_m`, as from an unset ephemeris, has no direction: the
/// result is `1` whatever `r_sat_m` is.
pub fn shadow_cylindrical<T: Float>(
    r_sat_m: &Vector3<T>,
    r_sun_m: &Vector3<T>,
    body_radius_m: f64,
) -> T {
    let sun_hat = r_sun_m / r_sun_m.dot(r_sun_m).sqrt();
    let along = r_sat_m.dot(&sun_hat);
    let off_axis = r_sat_m - sun_hat * along;
    let in_shadow = and(
        lt(along, T::zero()),
        lt(
            off_axis.dot(&off_axis),
            T::from(body_radius_m * body_radius_m),
        ),
    );
    T::one() - in_shadow
}

/// The fraction of the solar disk visible from `r_sat_m` past a body of
/// radius `body_radius_m`: `1` in full Sun, `0` in the umbra.
///
/// The Sun, of radius `sun_radius_m`, is at `r_sun_m`. A zero `r_sun_m`
/// puts it inside the body, so the result means nothing.
///
/// Montenbruck and Gill, *Satellite Orbits* (2000), section 3.4.2. Seen
/// from the spacecraft the Sun is a disk of angular radius
/// `a = asin(R☉ / |r☉ − r|)` and the body one of `b = asin(R / |r|)`,
/// their centers `c` apart. Where the disks overlap the hidden area is
///
/// ```text
/// A = a² acos(x / a) + b² acos((c − x) / b) − c y,
/// x = (c² + a² − b²) / (2c),  y = sqrt(a² − x²),
/// ```
///
/// and the visible fraction `1 − A / (π a²)`. With the Sun's disk inside
/// the body's it is `0`; with the body's inside the Sun's (an annular
/// eclipse, as by the Moon from far off), `1 − b² / a²`.
///
/// This is the exact overlap of two flat disks, without limb darkening.
/// The C++ Vulcan interpolated linearly in `c` across the penumbra
/// instead, which is up to 0.058 off where the body's limb is nearly
/// straight against the Sun, as from low orbit.
#[allow(
    clippy::many_single_char_names,
    reason = "Montenbruck and Gill's names"
)]
pub fn shadow_conical<T: Float>(
    r_sat_m: &Vector3<T>,
    r_sun_m: &Vector3<T>,
    body_radius_m: f64,
    sun_radius_m: f64,
) -> T {
    let to_sun = r_sun_m - r_sat_m;
    let to_body = -r_sat_m;
    let sun_distance = to_sun.dot(&to_sun).sqrt();
    let body_distance = to_body.dot(&to_body).sqrt();
    let a = (T::from(sun_radius_m) / sun_distance).asin();
    // Inside the body the shadow is total; the stand-in keeps asin finite.
    let b = (T::from(body_radius_m) / body_distance)
        .min(T::one())
        .asin();
    let normal = to_sun.cross(&to_body);
    let c = normal.dot(&normal).sqrt().atan2(to_sun.dot(&to_body));

    // The partial overlap, with stand-ins that keep every term finite
    // where it is not used.
    let tiny = T::from(f64::MIN_POSITIVE);
    let c_safe = c.max(tiny);
    let x = (c_safe * c_safe + a * a - b * b) / (c_safe * 2.0);
    let y = (a * a - x * x).max(tiny).sqrt();
    let unit_clamp = |v: T| v.max(-T::one()).min(T::one());
    let hidden =
        a * a * unit_clamp(x / a).acos() + b * b * unit_clamp((c_safe - x) / b).acos() - c_safe * y;
    let sun_area = a * a * core::f64::consts::PI;
    let partial = T::one() - hidden / sun_area;
    let annular = T::one() - (b * b) / (a * a);

    if_else(
        le(a + b, c),
        T::one(),
        if_else(
            le(c, b - a),
            T::zero(),
            if_else(le(c, a - b), annular, partial),
        ),
    )
}

/// `1` when the spacecraft is in the cylindrical shadow
/// ([`shadow_cylindrical`]), else `0`.
pub fn is_in_shadow<T: Float>(r_sat_m: &Vector3<T>, r_sun_m: &Vector3<T>, body_radius_m: f64) -> T {
    T::one() - shadow_cylindrical(r_sat_m, r_sun_m, body_radius_m)
}

/// `1` when the spacecraft is outside the cylindrical shadow
/// ([`shadow_cylindrical`]), else `0`.
pub fn is_sunlit<T: Float>(r_sat_m: &Vector3<T>, r_sun_m: &Vector3<T>, body_radius_m: f64) -> T {
    shadow_cylindrical(r_sat_m, r_sun_m, body_radius_m)
}
