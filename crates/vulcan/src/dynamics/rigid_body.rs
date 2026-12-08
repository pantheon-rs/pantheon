//! Six-degree-of-freedom rigid-body equations of motion.
//!
//! The state is position in a reference frame, the velocity and angular
//! rate in body axes, and the attitude as a body-to-reference unit
//! quaternion. With the forces and moments about the CG in body axes and
//! the body's [`MassProperties`], the derivative is
//!
//! - `ṙ = C v` (`C` the attitude's rotation, body to reference),
//! - `v̇ = F / m - ω × v`, Newton's law in rotating body axes,
//! - `q̇ = ½ q ⊗ (0, ω)`,
//! - `I ω̇ = M - ω × (I ω)`, Euler's equations, here with any (full)
//!   inertia tensor;
//!
//! (Stevens, Lewis & Johnson, *Aircraft Control and Simulation*, 3rd ed.,
//! §1.7; Zipfel, *Modeling and Simulation of Aerospace Vehicle Dynamics*,
//! 2nd ed., ch. 9). The reference frame must be inertial for these to
//! hold, ECI for an Earth-orbiting body; [`acceleration_ecef_mps2`] gives
//! the translational part in the rotating ECEF frame instead.
//!
//! For a body losing mass, such as a rocket burning propellant,
//! [`derivative_with_mass_rates`] adds the inertia-rate and jet-damping
//! moments. The derivative never renormalizes the quaternion: the
//! integrator or the component that owns the state decides when, for
//! example with [`Quaternion::normalized`] after each step.
//!
//! ```
//! use atlas::linalg::Vector3;
//! use atlas::quaternion::Quaternion;
//! use vulcan::mass::MassProperties;
//! use vulcan::rigid_body::{RigidBodyState, derivative};
//!
//! // A 2 kg sphere moving along body x, pushed along body y, at rest in
//! // rotation.
//! let body = MassProperties::solid_sphere(2.0, 0.1, Vector3::zeros());
//! let state = RigidBodyState {
//!     r_m: Vector3::zeros(),
//!     v_body_mps: Vector3::new(10.0, 0.0, 0.0),
//!     q_ref_from_body: Quaternion::identity(),
//!     omega_body_radps: Vector3::zeros(),
//! };
//! let d = derivative(&state, &Vector3::new(0.0, 4.0, 0.0), &Vector3::zeros(), &body);
//! assert_eq!(d.r_dot_mps, Vector3::new(10.0, 0.0, 0.0));
//! assert_eq!(d.v_body_dot_mps2, Vector3::new(0.0, 2.0, 0.0));
//! ```

use atlas::Float;
use atlas::linalg::{Matrix3, SVector, Vector3};
use atlas::quaternion::Quaternion;

use crate::earth::EarthModel;
use crate::frame_kinematics::{centrifugal_mps2, coriolis_mps2};
use crate::mass::MassProperties;

/// The state of a rigid body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RigidBodyState<T> {
    /// Position of the CG in the reference frame, in m.
    pub r_m: Vector3<T>,
    /// Velocity of the CG relative to the reference frame, in body axes,
    /// in m/s.
    pub v_body_mps: Vector3<T>,
    /// Attitude: the unit quaternion that rotates body vectors into the
    /// reference frame.
    pub q_ref_from_body: Quaternion<T>,
    /// Angular rate of the body relative to the reference frame, in body
    /// axes, in rad/s.
    pub omega_body_radps: Vector3<T>,
}

/// The time derivative of a [`RigidBodyState`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RigidBodyDerivative<T> {
    /// `ṙ`, the velocity in the reference frame, in m/s.
    pub r_dot_mps: Vector3<T>,
    /// `v̇`, the rate of the body-axes velocity, in m/s².
    pub v_body_dot_mps2: Vector3<T>,
    /// `q̇`, the quaternion rate, per second.
    pub q_dot: Quaternion<T>,
    /// `ω̇`, the angular acceleration in body axes, in rad/s².
    pub omega_body_dot_radps2: Vector3<T>,
}

/// Packs three vectors and a quaternion as `[a, b, q (w, x, y, z), c]`.
fn pack<T: Float>(
    a: &Vector3<T>,
    b: &Vector3<T>,
    q: &Quaternion<T>,
    c: &Vector3<T>,
) -> SVector<T, 13> {
    SVector::<T, 13>::from_column_slice(&[
        a.x, a.y, a.z, b.x, b.y, b.z, q.w, q.x, q.y, q.z, c.x, c.y, c.z,
    ])
}

/// The inverse of [`pack`].
fn unpack<T: Float>(x: &SVector<T, 13>) -> (Vector3<T>, Vector3<T>, Quaternion<T>, Vector3<T>) {
    (
        x.fixed_rows::<3>(0).into_owned(),
        x.fixed_rows::<3>(3).into_owned(),
        Quaternion::new(x[6], x[7], x[8], x[9]),
        x.fixed_rows::<3>(10).into_owned(),
    )
}

impl<T: Float> RigidBodyState<T> {
    /// The state as a 13-vector, `[r, v, q (w, x, y, z), ω]`, for an
    /// integrator.
    pub fn to_vector(&self) -> SVector<T, 13> {
        pack(
            &self.r_m,
            &self.v_body_mps,
            &self.q_ref_from_body,
            &self.omega_body_radps,
        )
    }

    /// The state from a 13-vector laid out as [`to_vector`](Self::to_vector).
    pub fn from_vector(x: &SVector<T, 13>) -> Self {
        let (r_m, v_body_mps, q_ref_from_body, omega_body_radps) = unpack(x);
        Self {
            r_m,
            v_body_mps,
            q_ref_from_body,
            omega_body_radps,
        }
    }

    /// The velocity in the reference frame, `C v`, in m/s.
    pub fn v_ref_mps(&self) -> Vector3<T> {
        self.q_ref_from_body.rotate(&self.v_body_mps)
    }
}

impl<T: Float> RigidBodyDerivative<T> {
    /// The derivative as a 13-vector laid out as
    /// [`RigidBodyState::to_vector`].
    pub fn to_vector(&self) -> SVector<T, 13> {
        pack(
            &self.r_dot_mps,
            &self.v_body_dot_mps2,
            &self.q_dot,
            &self.omega_body_dot_radps2,
        )
    }

    /// The derivative from a 13-vector laid out as
    /// [`RigidBodyState::to_vector`].
    pub fn from_vector(x: &SVector<T, 13>) -> Self {
        let (r_dot_mps, v_body_dot_mps2, q_dot, omega_body_dot_radps2) = unpack(x);
        Self {
            r_dot_mps,
            v_body_dot_mps2,
            q_dot,
            omega_body_dot_radps2,
        }
    }
}

/// How a body's mass is changing, for [`derivative_with_mass_rates`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MassRates<T> {
    /// `ṁ`, negative while mass is expelled, in kg/s.
    pub mass_rate_kgps: T,
    /// `İ`, the rate of the inertia tensor about the CG in body axes, in
    /// kg m²/s.
    pub inertia_rate_kgm2ps: Matrix3<T>,
    /// Where the expelled mass leaves the body (the nozzle exit), from the
    /// CG, in body axes, in m.
    pub exit_from_cg_m: Vector3<T>,
}

/// Acceleration of the body-axes velocity, `F / m - ω × v`, in m/s².
pub fn velocity_body_rate_mps2<T: Float>(
    v_body_mps: &Vector3<T>,
    omega_body_radps: &Vector3<T>,
    force_body_n: &Vector3<T>,
    mass_kg: T,
) -> Vector3<T> {
    force_body_n.map(|f| f / mass_kg) - omega_body_radps.cross(v_body_mps)
}

/// Angular acceleration from Euler's equations,
/// `ω̇ = I⁻¹ (M - ω × (I ω))`, in rad/s², for any inertia tensor.
///
/// `I⁻¹` is the adjugate over the determinant, branch-free; a singular tensor
/// gives infinities or NaN. The dynamics need a positive mass and a
/// nonsingular inertia tensor, which [`MassProperties::check_physical`]
/// does not ensure: it accepts a point mass, whose tensor is zero, because
/// point masses are valid parts to join into a body.
pub fn angular_acceleration_radps2<T: Float>(
    omega_body_radps: &Vector3<T>,
    moment_body_nm: &Vector3<T>,
    inertia_kgm2: &Matrix3<T>,
) -> Vector3<T> {
    let h = inertia_kgm2 * omega_body_radps;
    solve_3x3(inertia_kgm2, &(moment_body_nm - omega_body_radps.cross(&h)))
}

/// `A⁻¹ b` by the adjugate: `adj(A) b / det A`.
fn solve_3x3<T: Float>(a: &Matrix3<T>, b: &Vector3<T>) -> Vector3<T> {
    let (c0, c1, c2) = (a.column(0), a.column(1), a.column(2));
    // The rows of adj(A) are the cross products of A's columns.
    let r0 = c1.cross(&c2);
    let r1 = c2.cross(&c0);
    let r2 = c0.cross(&c1);
    let det = c0.dot(&r0);
    Vector3::new(r0.dot(b), r1.dot(b), r2.dot(b)).map(|e| e / det)
}

/// The moment about the CG of a force `force_body_n` applied at
/// `point_body_m`, `(p - cg) × F`, in N m: for a thrust line offset from
/// a moving CG, for example.
pub fn moment_about_cg_nm<T: Float>(
    force_body_n: &Vector3<T>,
    point_body_m: &Vector3<T>,
    cg_body_m: &Vector3<T>,
) -> Vector3<T> {
    (point_body_m - cg_body_m).cross(force_body_n)
}

/// The full 6-DOF derivative of a rigid body of constant mass (see the
/// module docs) under force `force_body_n` and moment about the CG
/// `moment_body_nm`, both in body axes.
pub fn derivative<T: Float>(
    state: &RigidBodyState<T>,
    force_body_n: &Vector3<T>,
    moment_body_nm: &Vector3<T>,
    mass: &MassProperties<T>,
) -> RigidBodyDerivative<T> {
    RigidBodyDerivative {
        r_dot_mps: state.v_ref_mps(),
        v_body_dot_mps2: velocity_body_rate_mps2(
            &state.v_body_mps,
            &state.omega_body_radps,
            force_body_n,
            mass.mass_kg,
        ),
        q_dot: state.q_ref_from_body.rate(&state.omega_body_radps),
        omega_body_dot_radps2: angular_acceleration_radps2(
            &state.omega_body_radps,
            moment_body_nm,
            &mass.inertia_kgm2,
        ),
    }
}

/// [`derivative`] for a body expelling mass, with the variable-mass terms
/// of the rotational equation:
///
/// `I ω̇ = M - ω × (I ω) - İ ω + ṁ r_e × (ω × r_e)`,
///
/// the inertia-rate term and the jet-damping moment of the exhaust leaving
/// at `r_e` from the CG (Ashley, "On the dynamic behavior of variable-mass
/// systems", AIAA J. 5 (1967); Zipfel, §9.3). With `ṁ < 0` the jet-damping
/// moment opposes the transverse rate. Thrust and its offset from the CG
/// belong in `force_body_n` and `moment_body_nm`
/// ([`moment_about_cg_nm`]); the translational equation is unchanged.
/// Zero rates give [`derivative`] exactly.
pub fn derivative_with_mass_rates<T: Float>(
    state: &RigidBodyState<T>,
    force_body_n: &Vector3<T>,
    moment_body_nm: &Vector3<T>,
    mass: &MassProperties<T>,
    rates: &MassRates<T>,
) -> RigidBodyDerivative<T> {
    let omega = &state.omega_body_radps;
    let r_e = &rates.exit_from_cg_m;
    let jet_damping = r_e
        .cross(&omega.cross(r_e))
        .map(|e| e * rates.mass_rate_kgps);
    let moment = moment_body_nm - rates.inertia_rate_kgm2ps * omega + jet_damping;
    derivative(state, force_body_n, &moment, mass)
}

/// Acceleration relative to the rotating Earth, in ECEF, in m/s².
///
/// For a body at `r_ecef_m` moving at `v_ecef_mps` (relative to the
/// Earth) under specific force (force over mass, gravity included)
/// `specific_force_ecef_mps2`:
///
/// `a = f - 2 ω × v - ω × (ω × r)`,
///
/// the inertial acceleration less the [Coriolis](coriolis_mps2) and
/// [centrifugal](centrifugal_mps2) terms.
pub fn acceleration_ecef_mps2<T: Float>(
    r_ecef_m: &Vector3<T>,
    v_ecef_mps: &Vector3<T>,
    specific_force_ecef_mps2: &Vector3<T>,
    earth: &EarthModel,
) -> Vector3<T> {
    specific_force_ecef_mps2 + coriolis_mps2(v_ecef_mps, earth) + centrifugal_mps2(r_ecef_m, earth)
}
