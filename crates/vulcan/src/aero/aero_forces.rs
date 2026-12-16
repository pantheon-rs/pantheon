//! Aerodynamic forces and moments from nondimensional coefficients.
//!
//! An aerodynamic model, whether a table, a stability-derivative
//! expansion or a fit, gives coefficients. This module turns them into the
//! body-axes force and the moment about the CG that
//! [`rigid_body::derivative`](crate::rigid_body::derivative) takes:
//!
//! - force `F = q S C_F`, from body-axes coefficients `(C_X, C_Y, C_Z)` or
//!   from wind-axes drag, side force and lift `(C_D, C_Y, C_L)`;
//! - moment about the moment reference point `M = q S (b C_l, c̄ C_m, b C_n)`
//!   in body axes, then moved to the CG as `M + (r_ref - r_cg) × F`;
//! - the nondimensional body rates `(p b / 2V, q c̄ / 2V, r b / 2V)` that
//!   damping derivatives multiply.
//!
//! The axes are the usual flight-mechanics ones (Stevens, Lewis & Johnson,
//! *Aircraft Control and Simulation*, 3rd ed., §2.3): body x forward,
//! y right, z down; wind x along the air-relative velocity. In wind axes
//! drag acts along `-x`, side force along `+y` and lift along `-z`, so the
//! body-axes force is
//!
//! - `X = q S (-C_D cos α cos β - C_Y cos α sin β + C_L sin α)`,
//! - `Y = q S (-C_D sin β + C_Y cos β)`,
//! - `Z = q S (-C_D sin α cos β - C_Y sin α sin β - C_L cos α)`.
//!
//! ```
//! use atlas::linalg::Vector3;
//! use vulcan::aero_forces::{
//!     MomentCoefficients, ReferenceGeometry, WindForceCoefficients, wrench,
//! };
//! use vulcan::air_data;
//! use vulcan::atmosphere::ussa1976;
//!
//! // A small aircraft: 0.55 m² wing, 0.19 m chord, 2.9 m span, moment
//! // reference 2 cm ahead of the CG.
//! let geometry = ReferenceGeometry {
//!     area_m2: 0.55,
//!     chord_m: 0.19,
//!     span_m: 2.9,
//!     moment_ref_body_m: Vector3::new(0.02, 0.0, 0.0),
//! };
//! let air = air_data::air_data(&ussa1976::state(1_000.0), &Vector3::new(25.0, 0.0, 1.3), 0.19);
//! let forces = WindForceCoefficients { drag: 0.04, side: 0.0, lift: 0.6 };
//! let moments = MomentCoefficients { roll: 0.0, pitch: 0.0, yaw: 0.0 };
//! let w = wrench(&air, &geometry, &Vector3::zeros(), &forces, &moments);
//! // Lift is mostly up (-z) and drag mostly back (-x); the lift ahead of
//! // the CG pitches the nose up.
//! assert!(w.force_body_n.z < -100.0 && w.force_body_n.x < 0.0);
//! assert!(w.moment_body_nm.y > 0.0);
//! ```

use atlas::Float;
use atlas::linalg::Vector3;

use crate::air_data::AirData;
use crate::rigid_body;
use crate::vehicle_frames::dcm_wind_from_body;

/// Below this airspeed, in m/s, [`nondimensional_rates`] divides by this
/// airspeed instead.
///
/// The nondimensional rates mean something only in flight; at rest they
/// would grow without bound and drive damping moments that dynamic
/// pressure, near zero there, barely cancels. Holding the divisor at 1 m/s
/// keeps `p̂ ≤ |p| b / 2` on the ground or a launch rail, where any damping
/// derivative times `q S` is negligible.
pub const MIN_AIRSPEED_MPS: f64 = 1.0;

/// The reference quantities coefficients are made nondimensional with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReferenceGeometry<T> {
    /// Reference area `S`, usually the wing area, in m².
    pub area_m2: T,
    /// Reference length for pitch, `c̄`, usually the mean aerodynamic chord,
    /// in m.
    pub chord_m: T,
    /// Reference length for roll and yaw, `b`, usually the span, in m. For
    /// a missile, often the same diameter as `chord_m`.
    pub span_m: T,
    /// Where the moment coefficients are taken about, in body axes, in m.
    pub moment_ref_body_m: Vector3<T>,
}

/// Force coefficients in body axes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BodyForceCoefficients<T> {
    /// `C_X`, along body x (forward). An axial-force coefficient `C_A` is
    /// `-C_X`.
    pub x: T,
    /// `C_Y`, along body y (right).
    pub y: T,
    /// `C_Z`, along body z (down). A normal-force coefficient `C_N` is
    /// `-C_Z`.
    pub z: T,
}

/// Force coefficients in wind axes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindForceCoefficients<T> {
    /// `C_D`, opposite the air-relative velocity.
    pub drag: T,
    /// `C_Y`, along wind y (right of the velocity).
    pub side: T,
    /// `C_L`, along wind -z (up, perpendicular to the velocity, in the
    /// plane of symmetry).
    pub lift: T,
}

/// Moment coefficients in body axes, about the moment reference point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MomentCoefficients<T> {
    /// `C_l`, rolling moment, positive right wing down; scaled by the span.
    pub roll: T,
    /// `C_m`, pitching moment, positive nose up; scaled by the chord.
    pub pitch: T,
    /// `C_n`, yawing moment, positive nose right; scaled by the span.
    pub yaw: T,
}

/// An aerodynamic force and moment, ready for
/// [`rigid_body::derivative`](crate::rigid_body::derivative).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AeroWrench<T> {
    /// Force in body axes, in N.
    pub force_body_n: Vector3<T>,
    /// Moment about the CG in body axes, in N m.
    pub moment_body_nm: Vector3<T>,
}

/// Body-axes force from body-axes coefficients, `q S (C_X, C_Y, C_Z)`, in N.
pub fn force_body_n<T: Float>(
    dynamic_pressure_pa: T,
    area_m2: T,
    coefficients: &BodyForceCoefficients<T>,
) -> Vector3<T> {
    Vector3::new(coefficients.x, coefficients.y, coefficients.z) * (dynamic_pressure_pa * area_m2)
}

/// Wind-axes force from drag, side force and lift,
/// `q S (-C_D, C_Y, -C_L)`, in N.
pub fn force_wind_n<T: Float>(
    dynamic_pressure_pa: T,
    area_m2: T,
    coefficients: &WindForceCoefficients<T>,
) -> Vector3<T> {
    Vector3::new(-coefficients.drag, coefficients.side, -coefficients.lift)
        * (dynamic_pressure_pa * area_m2)
}

/// Body-axes force from drag, side force and lift at angle of attack
/// `alpha_rad` and sideslip `beta_rad` (the module docs give it
/// component by component), in N.
pub fn force_body_from_wind_n<T: Float>(
    dynamic_pressure_pa: T,
    area_m2: T,
    alpha_rad: T,
    beta_rad: T,
    coefficients: &WindForceCoefficients<T>,
) -> Vector3<T> {
    dcm_wind_from_body(alpha_rad, beta_rad).transpose()
        * force_wind_n(dynamic_pressure_pa, area_m2, coefficients)
}

/// Moment about the moment reference point in body axes,
/// `q S (b C_l, c̄ C_m, b C_n)`, in N m.
pub fn moment_ref_nm<T: Float>(
    dynamic_pressure_pa: T,
    geometry: &ReferenceGeometry<T>,
    coefficients: &MomentCoefficients<T>,
) -> Vector3<T> {
    Vector3::new(
        coefficients.roll * geometry.span_m,
        coefficients.pitch * geometry.chord_m,
        coefficients.yaw * geometry.span_m,
    ) * (dynamic_pressure_pa * geometry.area_m2)
}

/// The moment about the CG at `cg_body_m` of a force `force_body_n` and a
/// moment `moment_ref_nm` taken about the geometry's moment reference
/// point: `M_ref + (r_ref - r_cg) × F`, in N m.
pub fn moment_about_cg_nm<T: Float>(
    force_body_n: &Vector3<T>,
    moment_ref_nm: &Vector3<T>,
    geometry: &ReferenceGeometry<T>,
    cg_body_m: &Vector3<T>,
) -> Vector3<T> {
    moment_ref_nm
        + rigid_body::moment_about_cg_nm(force_body_n, &geometry.moment_ref_body_m, cg_body_m)
}

/// Nondimensional body rates `(p b / 2V, q c̄ / 2V, r b / 2V)`, for damping
/// derivatives such as `C_l_p` and `C_m_q`.
///
/// `omega_body_radps` is the body rate relative to the air. Airspeeds below
/// [`MIN_AIRSPEED_MPS`] use that airspeed instead.
pub fn nondimensional_rates<T: Float>(
    omega_body_radps: &Vector3<T>,
    airspeed_mps: T,
    geometry: &ReferenceGeometry<T>,
) -> Vector3<T> {
    let two_v = airspeed_mps.max(T::from(MIN_AIRSPEED_MPS)) * 2.0;
    Vector3::new(
        omega_body_radps.x * geometry.span_m / two_v,
        omega_body_radps.y * geometry.chord_m / two_v,
        omega_body_radps.z * geometry.span_m / two_v,
    )
}

/// The force and moment about the CG at `cg_body_m` for one flight
/// condition `air` and the wind-axes force and body-axes moment
/// coefficients a model gave for it.
///
/// Nothing here is validated: the geometry, the flight condition and the
/// coefficients are taken as given, so a zero area gives zero force and a
/// NaN input a NaN wrench. Check geometry once where it is built
/// (`area_m2`, `chord_m` and `span_m` positive), not every step.
pub fn wrench<T: Float>(
    air: &AirData<T>,
    geometry: &ReferenceGeometry<T>,
    cg_body_m: &Vector3<T>,
    forces: &WindForceCoefficients<T>,
    moments: &MomentCoefficients<T>,
) -> AeroWrench<T> {
    let force = force_body_from_wind_n(
        air.dynamic_pressure_pa,
        geometry.area_m2,
        air.alpha_rad,
        air.beta_rad,
        forces,
    );
    with_moment(force, air, geometry, cg_body_m, moments)
}

/// [`wrench`] for body-axes force coefficients, with the same lack of
/// validation.
pub fn wrench_body<T: Float>(
    air: &AirData<T>,
    geometry: &ReferenceGeometry<T>,
    cg_body_m: &Vector3<T>,
    forces: &BodyForceCoefficients<T>,
    moments: &MomentCoefficients<T>,
) -> AeroWrench<T> {
    let force = force_body_n(air.dynamic_pressure_pa, geometry.area_m2, forces);
    with_moment(force, air, geometry, cg_body_m, moments)
}

/// The wrench of body-axes force `force_body_n` and the moment
/// coefficients, moved to the CG: the part [`wrench`] and [`wrench_body`]
/// share.
fn with_moment<T: Float>(
    force_body_n: Vector3<T>,
    air: &AirData<T>,
    geometry: &ReferenceGeometry<T>,
    cg_body_m: &Vector3<T>,
    moments: &MomentCoefficients<T>,
) -> AeroWrench<T> {
    let moment = moment_ref_nm(air.dynamic_pressure_pa, geometry, moments);
    AeroWrench {
        force_body_n,
        moment_body_nm: moment_about_cg_nm(&force_body_n, &moment, geometry, cg_body_m),
    }
}
