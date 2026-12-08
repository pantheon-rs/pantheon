//! Pseudo-five-degree-of-freedom guided-vehicle dynamics.
//!
//! Point-mass translation is steered by lift and side force whose
//! directions follow the attitude, and the attitude follows its commands
//! through a second-order response.
//!
//! Two steering laws:
//!
//! - **Bank to turn** (aircraft, many missiles): lift lies in the plane
//!   normal to velocity, tilted from vertical by the bank angle `φ`;
//!   thrust and drag lie along velocity, at flight-path angle `γ` and
//!   course `χ`.
//! - **Skid to turn** (cruciform missiles): roll is held, and the body
//!   axis at pitch `θ` and yaw `ψ` carries thrust and drag; normal force
//!   lies along body up and side force along body right.
//!
//! Directions are unit vectors in NED. Gravity is `g` down.
//!
//! ```
//! use vulcan::guided::{bank_for_turn_rad, turn_rates_btt_radps};
//!
//! // A coordinated 3°/s turn at 120 m/s: bank so lift balances weight
//! // vertically, and the flight path stays level.
//! let (v, g, turn) = (120.0, 9.806_65, 3f64.to_radians());
//! let phi = bank_for_turn_rad(v, turn, g);
//! let (gamma_dot, chi_dot) = turn_rates_btt_radps(g / phi.cos(), v, 0.0, phi, g);
//! assert!(gamma_dot.abs() < 1e-15 && (chi_dot - turn).abs() < 1e-15);
//! ```

use atlas::Float;
use atlas::linalg::Vector3;

/// Below this speed, in m/s, turn rates use this speed instead: they
/// divide by `V`.
const MIN_SPEED_MPS: f64 = 1e-6;
/// Below this `cos γ`, the course rate uses this instead: course turns
/// infinitely fast in vertical flight.
const MIN_COS_GAMMA: f64 = 1e-9;

/// Acceleration of a second-order response toward a command,
/// `ẍ = ωₙ² (x_cmd - x) - 2 ζ ωₙ ẋ`: a closed-loop autopilot's attitude
/// angle, for example, in units/s².
pub fn second_order_response<T: Float>(
    x: T,
    x_dot: T,
    x_cmd: T,
    natural_frequency_radps: T,
    damping_ratio: T,
) -> T {
    let w = natural_frequency_radps;
    let error = x_cmd - x;
    w * w * error - w * x_dot * damping_ratio * 2.0
}

/// Unit vector at flight-path angle `γ` and course `χ`,
/// `(cos γ cos χ, cos γ sin χ, -sin γ)`.
///
/// It carries thrust and drag along velocity for bank to turn, and is
/// the body axis for skid to turn at pitch `γ = θ`, yaw `χ = ψ`.
pub fn axis_direction_ned<T: Float>(gamma_rad: T, chi_rad: T) -> Vector3<T> {
    let c = gamma_rad.cos();
    Vector3::new(c * chi_rad.cos(), c * chi_rad.sin(), -gamma_rad.sin())
}

/// Unit lift direction for bank to turn, `cos φ up + sin φ right`.
///
/// It is perpendicular to velocity: "up"
/// (`(-sin γ cos χ, -sin γ sin χ, -cos γ)`) at zero bank, tilted toward
/// "right" (`(-sin χ, cos χ, 0)`) by bank `φ` (right wing down positive).
pub fn lift_direction_btt_ned<T: Float>(gamma_rad: T, chi_rad: T, phi_rad: T) -> Vector3<T> {
    let (sg, cg) = (gamma_rad.sin(), gamma_rad.cos());
    let (sc, cc) = (chi_rad.sin(), chi_rad.cos());
    let up = Vector3::new(-sg * cc, -sg * sc, -cg);
    let right = Vector3::new(-sc, cc, T::zero());
    up * phi_rad.cos() + right * phi_rad.sin()
}

/// Unit normal-force direction for skid to turn at pitch `θ` and yaw `ψ`
/// with roll held at zero: body up, `(-sin θ cos ψ, -sin θ sin ψ, -cos θ)`.
pub fn normal_direction_stt_ned<T: Float>(theta_rad: T, psi_rad: T) -> Vector3<T> {
    lift_direction_btt_ned(theta_rad, psi_rad, T::zero())
}

/// Unit side-force direction for skid to turn at yaw `ψ` with roll held
/// at zero: body right, `(-sin ψ, cos ψ, 0)`.
pub fn side_direction_stt_ned<T: Float>(psi_rad: T) -> Vector3<T> {
    Vector3::new(-psi_rad.sin(), psi_rad.cos(), T::zero())
}

/// Velocity rate in NED for bank to turn: thrust minus drag along
/// velocity, lift along [`lift_direction_btt_ned`], and gravity `g`
/// down, in m/s². Forces in N.
#[allow(clippy::too_many_arguments)]
pub fn velocity_rate_btt_mps2<T: Float>(
    thrust_n: T,
    drag_n: T,
    lift_n: T,
    mass_kg: T,
    gravity_mps2: T,
    gamma_rad: T,
    chi_rad: T,
    phi_rad: T,
) -> Vector3<T> {
    let along = axis_direction_ned(gamma_rad, chi_rad) * ((thrust_n - drag_n) / mass_kg);
    let lift = lift_direction_btt_ned(gamma_rad, chi_rad, phi_rad) * (lift_n / mass_kg);
    along + lift + Vector3::new(T::zero(), T::zero(), gravity_mps2)
}

/// Velocity rate in NED for skid to turn at pitch `θ` and yaw `ψ`, in
/// m/s².
///
/// Thrust minus drag act along the body axis, normal force along body up,
/// side force along body right, and gravity `g` down. Forces in N.
#[allow(clippy::too_many_arguments)]
pub fn velocity_rate_stt_mps2<T: Float>(
    thrust_n: T,
    drag_n: T,
    normal_n: T,
    side_n: T,
    mass_kg: T,
    gravity_mps2: T,
    theta_rad: T,
    psi_rad: T,
) -> Vector3<T> {
    let along = axis_direction_ned(theta_rad, psi_rad) * ((thrust_n - drag_n) / mass_kg);
    let normal = normal_direction_stt_ned(theta_rad, psi_rad) * (normal_n / mass_kg);
    let side = side_direction_stt_ned(psi_rad) * (side_n / mass_kg);
    along + normal + side + Vector3::new(T::zero(), T::zero(), gravity_mps2)
}

/// Flight-path and course rates for bank to turn, from specific lift
/// `L / m` (m/s²), speed, `γ`, bank `φ` and gravity:
///
/// `γ̇ = (L/m cos φ - g cos γ) / V`, `χ̇ = L/m sin φ / (V cos γ)`,
///
/// in rad/s, for any `γ`, past ±90° too. Speeds below 1e-6 m/s and
/// `|cos γ|` below 1e-9 are floored there (keeping the sign of `cos γ`),
/// so the rates stay finite at rest and in vertical flight.
pub fn turn_rates_btt_radps<T: Float>(
    specific_lift_mps2: T,
    speed_mps: T,
    gamma_rad: T,
    phi_rad: T,
    gravity_mps2: T,
) -> (T, T) {
    let v = speed_mps.max(T::from(MIN_SPEED_MPS));
    let gamma_dot = (specific_lift_mps2 * phi_rad.cos() - gravity_mps2 * gamma_rad.cos()) / v;
    // Floor the size of cos γ and keep its sign: past ±90° (over the top)
    // it is negative, and the course turns the other way.
    let cos_gamma = gamma_rad.cos();
    let cos_gamma = cos_gamma
        .abs()
        .max(T::from(MIN_COS_GAMMA))
        .copysign(cos_gamma);
    let chi_dot = specific_lift_mps2 * phi_rad.sin() / (v * cos_gamma);
    (gamma_dot, chi_dot)
}

/// Load factor of lift `L` on weight `W`, `n = L / W`. The weight must not
/// be zero.
pub fn load_factor_from_lift<T: Float>(lift_n: T, weight_n: T) -> T {
    lift_n / weight_n
}

/// Bank for a level coordinated turn at `turn_rate_radps`,
/// `φ = atan(V χ̇ / g)`, in rad; the load factor is then `1 / cos φ`.
pub fn bank_for_turn_rad<T: Float>(speed_mps: T, turn_rate_radps: T, gravity_mps2: T) -> T {
    (speed_mps * turn_rate_radps).atan2(gravity_mps2)
}
