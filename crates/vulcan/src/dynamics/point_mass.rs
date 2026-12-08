//! Three-degree-of-freedom point-mass dynamics.
//!
//! A state of position and velocity, its derivative, and the quantities
//! trajectory work reads off it: load factor, velocity from flight-path
//! angles, and specific energy.
//!
//! The reference frame of [`derivative`] must be inertial; in the
//! rotating ECEF frame use
//! [`acceleration_ecef_mps2`](crate::rigid_body::acceleration_ecef_mps2)
//! for the velocity rate. Flight-path angle and course of a NED velocity
//! are [`flight_path_angles_rad`](crate::vehicle_frames::flight_path_angles_rad).
//!
//! ```
//! use atlas::linalg::Vector3;
//! use vulcan::point_mass::{load_factor, velocity_ned_mps};
//!
//! // 100 m/s climbing at 30° heading east.
//! let v = velocity_ned_mps(100.0, 30f64.to_radians(), 90f64.to_radians());
//! assert!((v - Vector3::new(0.0, 86.602_540_378, -50.0)).amax() < 1e-8);
//! // A 3 g pull-up.
//! assert!((load_factor(&Vector3::new(0.0, 0.0, -3.0 * 9.806_65)).z + 3.0).abs() < 1e-15);
//! ```

use atlas::Float;
use atlas::linalg::{SVector, Vector3};

use crate::constants::physics::G0_MPS2;

/// The state of a point mass: position and velocity in one frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PointMassState<T> {
    /// Position, in m.
    pub r_m: Vector3<T>,
    /// Velocity, in m/s.
    pub v_mps: Vector3<T>,
}

impl<T: Float> PointMassState<T> {
    /// The state as a 6-vector `[r, v]`, for an integrator.
    pub fn to_vector(&self) -> SVector<T, 6> {
        let (r, v) = (&self.r_m, &self.v_mps);
        SVector::<T, 6>::from_column_slice(&[r.x, r.y, r.z, v.x, v.y, v.z])
    }

    /// The state from a 6-vector `[r, v]`.
    pub fn from_vector(x: &SVector<T, 6>) -> Self {
        Self {
            r_m: x.fixed_rows::<3>(0).into_owned(),
            v_mps: x.fixed_rows::<3>(3).into_owned(),
        }
    }
}

/// The derivative of a point mass under force `force_n` (gravity
/// included), in an inertial frame: `ṙ = v`, `v̇ = F / m`, as a state
/// whose fields are the rates (m/s and m/s²). The mass must be positive.
pub fn derivative<T: Float>(
    state: &PointMassState<T>,
    force_n: &Vector3<T>,
    mass_kg: T,
) -> PointMassState<T> {
    PointMassState {
        r_m: state.v_mps,
        v_mps: force_n.map(|f| f / mass_kg),
    }
}

/// Load factor: specific force (non-gravitational acceleration) in units
/// of standard gravity, `f / g₀`. In NED, level flight gives `(0, 0, -1)`.
pub fn load_factor<T: Float>(specific_force_mps2: &Vector3<T>) -> Vector3<T> {
    specific_force_mps2.map(|f| f / G0_MPS2)
}

/// Velocity in NED, `V (cos γ cos χ, cos γ sin χ, -sin γ)`, in m/s.
///
/// From speed, flight-path angle `γ` (positive climbing) and course `χ`
/// (clockwise from north). The inverse is
/// [`flight_path_angles_rad`](crate::vehicle_frames::flight_path_angles_rad).
pub fn velocity_ned_mps<T: Float>(speed_mps: T, gamma_rad: T, chi_rad: T) -> Vector3<T> {
    let horizontal = speed_mps * gamma_rad.cos();
    Vector3::new(
        horizontal * chi_rad.cos(),
        horizontal * chi_rad.sin(),
        -(speed_mps * gamma_rad.sin()),
    )
}

/// Specific orbital energy about a point mass `gm_m3ps2`,
/// `v² / 2 - GM / r`, in J/kg: constant along a Keplerian orbit,
/// `-GM / 2a` on an ellipse of semi-major axis `a`.
///
/// The position must not be the center.
pub fn specific_energy_jpkg<T: Float>(r_m: &Vector3<T>, v_mps: &Vector3<T>, gm_m3ps2: f64) -> T {
    v_mps.dot(v_mps) * 0.5 - T::from(gm_m3ps2) / r_m.dot(r_m).sqrt()
}

/// Specific energy over flat ground with uniform gravity `g₀`,
/// `v² / 2 + g₀ h`, in J/kg; over `g₀` it is energy height.
pub fn specific_energy_flat_jpkg<T: Float>(alt_m: T, speed_mps: T) -> T {
    speed_mps * speed_mps * 0.5 + alt_m * G0_MPS2
}
