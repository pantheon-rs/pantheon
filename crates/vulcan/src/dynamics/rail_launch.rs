//! Launch from a rail: the rail's direction and the vehicle's attitude on
//! it, motion along it with Coulomb friction, the rail's reaction, and
//! whether the vehicle is still on it.
//!
//! The vehicle's body `x` axis lies along the rail, which points at
//! azimuth `A` (clockwise from north) and elevation `e` (above the
//! horizon), the frame of
//! [`dcm_rail_from_ned`](crate::local_frames::dcm_rail_from_ned). Leaving
//! the rail is an event for the simulation, not this module: [`on_rail`]
//! gives a 0 or 1 to blend with.
//!
//! ```
//! use vulcan::rail_launch::{rail_acceleration_mps2, rail_direction_ned};
//! use atlas::linalg::Vector3;
//!
//! // 85° up, due east: almost straight up.
//! let (az, el) = (90_f64.to_radians(), 85_f64.to_radians());
//! assert!(rail_direction_ned(az, el).z < -0.99);
//! // 500 N of thrust on 20 kg, no friction: 25 m/s² less gravity's share.
//! let a = rail_acceleration_mps2(0.0, &Vector3::new(500.0, 0.0, 0.0), 20.0, 9.81, el, 0.0);
//! assert!((a - (25.0 - 9.81 * el.sin())).abs() < 1e-12);
//! ```

use atlas::linalg::Vector3;
use atlas::quaternion::Quaternion;
use atlas::{Float, ge, if_else, lt};

/// Unit vector along a rail at `azimuth_rad` and `elevation_rad`, in NED:
/// `(cos e cos A, cos e sin A, -sin e)`.
pub fn rail_direction_ned<T: Float>(azimuth_rad: T, elevation_rad: T) -> Vector3<T> {
    let (se, ce) = (elevation_rad.sin(), elevation_rad.cos());
    Vector3::new(ce * azimuth_rad.cos(), ce * azimuth_rad.sin(), -se)
}

/// Attitude of a vehicle on the rail, `q_ned_from_body`: yaw by the
/// azimuth, then pitch up by the elevation, no roll.
pub fn rail_q_ned_from_body<T: Float>(azimuth_rad: T, elevation_rad: T) -> Quaternion<T> {
    Quaternion::from_euler(T::zero(), elevation_rad, azimuth_rad)
}

/// Gravity in the body axes of a vehicle on the rail,
/// `g (-sin e, 0, cos e)`.
fn gravity_body<T: Float>(gravity_mps2: T, elevation_rad: T) -> Vector3<T> {
    Vector3::new(-elevation_rad.sin(), T::zero(), elevation_rad.cos()) * gravity_mps2
}

/// Acceleration along the rail, in m/s².
///
/// For a vehicle of mass `mass_kg` moving at `speed_mps` under applied
/// force `force_body_n` (body axes, gravity excluded), with Coulomb
/// friction coefficient `friction`:
///
/// `s̈ = (F_x - μ N sgn(ṡ)) / m - g sin e`, where the normal load `N` is
/// the magnitude of the force across the rail, applied force and weight
/// together. (The C++ Vulcan took `N` from the applied force alone, so a
/// vehicle resting on an inclined rail felt no friction.) Friction is zero
/// at `ṡ = 0`: holding the vehicle before ignition is the launcher's job.
pub fn rail_acceleration_mps2<T: Float>(
    speed_mps: T,
    force_body_n: &Vector3<T>,
    mass_kg: T,
    gravity_mps2: T,
    elevation_rad: T,
    friction: T,
) -> T {
    let normal = rail_reaction_force_body_n(force_body_n, mass_kg, gravity_mps2, elevation_rad);
    let normal_load = (normal.y * normal.y + normal.z * normal.z)
        .max(T::from(1e-30))
        .sqrt();
    let direction = if_else(
        lt(T::zero(), speed_mps),
        T::one(),
        if_else(lt(speed_mps, T::zero()), -T::one(), T::zero()),
    );
    (force_body_n.x - friction * normal_load * direction) / mass_kg
        - gravity_mps2 * elevation_rad.sin()
}

/// The rail's normal force on the vehicle, in body axes, in N: it cancels
/// the applied force and weight across the rail, `-(F + m g)` in `y` and
/// `z`, and nothing along it.
pub fn rail_reaction_force_body_n<T: Float>(
    force_body_n: &Vector3<T>,
    mass_kg: T,
    gravity_mps2: T,
    elevation_rad: T,
) -> Vector3<T> {
    let across = force_body_n + gravity_body(gravity_mps2, elevation_rad) * mass_kg;
    Vector3::new(T::zero(), -across.y, -across.z)
}

/// `1` while the distance traveled `s_m` is in `[0, rail_length_m)`, else
/// `0`.
pub fn on_rail<T: Float>(s_m: T, rail_length_m: T) -> T {
    if_else(
        lt(s_m, rail_length_m),
        if_else(ge(s_m, T::zero()), T::one(), T::zero()),
        T::zero(),
    )
}

/// Position `s_m` along the rail from `origin_m` in direction
/// `direction`, `r₀ + s d`, in the frame of both.
pub fn rail_position_m<T: Float>(
    s_m: T,
    origin_m: &Vector3<T>,
    direction: &Vector3<T>,
) -> Vector3<T> {
    origin_m + direction * s_m
}

/// Velocity at speed `speed_mps` along the rail, `ṡ d`, in m/s.
pub fn rail_velocity_mps<T: Float>(speed_mps: T, direction: &Vector3<T>) -> Vector3<T> {
    direction * speed_mps
}
