//! Propellant slosh: pendulum and spring-mass analogs of the first
//! sloshing mode, the forces they put on the tank, and the analog's
//! parameters for an upright cylindrical tank.
//!
//! Every model is driven by the tank's specific force `f` (its
//! acceleration less gravity, what an accelerometer on it reads), in the
//! tank's axes. The liquid feels `-f` as its gravity: `f = (0, 0, -g)`
//! standing on the pad with `z` down, and `0` in free fall, where nothing
//! restores the slosh. The slosh mass is a separate body, not part of the
//! vehicle's rigid mass; the forces below are what it adds to the tank.
//!
//! The cylindrical-tank parameters are the classical ones for the first
//! antisymmetric mode (H. N. Abramson, ed., *The Dynamic Behavior of Liquids
//! in Moving Containers*, NASA SP-106, 1966, ch. 6; F. T. Dodge, *The New
//! "Dynamic Behavior of Liquids in Moving Containers"*, Southwest Research Institute, 2000):
//! with `ξ₁ = 1.8412` the first zero of `J₁'`, fill height `h` and radius
//! `R`, `ω² = (ξ₁ g / R) tanh(ξ₁ h / R)` and
//! `m₁ / m = 2 R tanh(ξ₁ h / R) / (ξ₁ (ξ₁² - 1) h)`.
//!
//! ```
//! use vulcan::slosh::{cylinder_slosh_frequency_radps, cylinder_slosh_mass_fraction};
//!
//! // A 1 m radius tank filled 2 m deep, at 1 g.
//! let omega = cylinder_slosh_frequency_radps(1.0, 2.0, 9.806_65);
//! assert!((omega * omega - 1.841_18 * 9.806_65 * (1.841_18_f64 * 2.0).tanh()).abs() < 1e-3);
//! // About a fifth of the liquid sloshes; the rest moves with the tank.
//! assert!((cylinder_slosh_mass_fraction(1.0, 2.0) - 0.227).abs() < 1e-3);
//! ```

use atlas::Float;
use atlas::linalg::Vector3;

/// `ξ₁`, the first zero of the Bessel derivative `J₁'`.
pub const XI_1: f64 = 1.841_183_781_340_659;

/// Angular acceleration of a planar pendulum slosh analog in the tank's
/// `x`–`z` plane, hanging along `+z` at `θ = 0`, positive toward `+x`.
///
/// `θ̈ = -(f · e_θ) / L - 2 ζ ω θ̇` with `e_θ = (cos θ, 0, -sin θ)` and
/// `ω = sqrt(|f| / L)`, for specific force `specific_force_mps2`. On the
/// pad it is the simple pendulum; accelerating along `+x`, the liquid
/// swings back. (The C++ Vulcan added the transverse acceleration with the
/// opposite sign and a second `cos θ`.)
pub fn pendulum_slosh_acceleration<T: Float>(
    theta_rad: T,
    theta_dot_radps: T,
    length_m: T,
    zeta: T,
    specific_force_mps2: &Vector3<T>,
) -> T {
    let f = specific_force_mps2;
    let along = f.x * theta_rad.cos() - f.z * theta_rad.sin();
    // A floor under |f| keeps sqrt's derivative finite in free fall.
    let f_mag = f.dot(f).max(T::from(1e-30)).sqrt();
    let omega = (f_mag / length_m).sqrt();
    -along / length_m - zeta * omega * theta_dot_radps * 2.0
}

/// Position of the planar pendulum's slosh mass from its hinge,
/// `L (sin θ, 0, cos θ)`, in m.
pub fn pendulum_slosh_position_m<T: Float>(theta_rad: T, length_m: T) -> Vector3<T> {
    Vector3::new(theta_rad.sin(), T::zero(), theta_rad.cos()) * length_m
}

/// Force of a planar pendulum slosh mass on the tank, at its hinge, in N.
///
/// The rod's pull: `-m (f + a_rel)`, with the mass's acceleration
/// relative to the tank
/// `a_rel = L (θ̈ cos θ - θ̇² sin θ, 0, -θ̈ sin θ - θ̇² cos θ)`. On the pad
/// it is the slosh mass's weight. (The C++ Vulcan returned `-m a_rel`
/// alone, leaving out the weight it carries.)
pub fn pendulum_slosh_force_n<T: Float>(
    theta_rad: T,
    theta_dot_radps: T,
    theta_ddot_radps2: T,
    length_m: T,
    slosh_mass_kg: T,
    specific_force_mps2: &Vector3<T>,
) -> Vector3<T> {
    let (s, c) = (theta_rad.sin(), theta_rad.cos());
    let w2 = theta_dot_radps * theta_dot_radps;
    let a_rel = Vector3::new(
        theta_ddot_radps2 * c - w2 * s,
        T::zero(),
        -(theta_ddot_radps2 * s) - w2 * c,
    ) * length_m;
    (specific_force_mps2 + a_rel) * -slosh_mass_kg
}

/// Acceleration of a spring-mass slosh analog relative to the tank, in
/// m/s²: `ẍ = -(k ∘ x + c ∘ ẋ) / m - f`, by axis.
pub fn spring_slosh_acceleration_mps2<T: Float>(
    displacement_m: &Vector3<T>,
    velocity_mps: &Vector3<T>,
    stiffness_npm: &Vector3<T>,
    damping_nspm: &Vector3<T>,
    slosh_mass_kg: T,
    specific_force_mps2: &Vector3<T>,
) -> Vector3<T> {
    -(stiffness_npm.component_mul(displacement_m) + damping_nspm.component_mul(velocity_mps))
        / slosh_mass_kg
        - specific_force_mps2
}

/// Force of a spring-mass slosh analog on the tank, `k ∘ x + c ∘ ẋ`, in
/// N.
pub fn spring_slosh_force_n<T: Float>(
    displacement_m: &Vector3<T>,
    velocity_mps: &Vector3<T>,
    stiffness_npm: &Vector3<T>,
    damping_nspm: &Vector3<T>,
) -> Vector3<T> {
    stiffness_npm.component_mul(displacement_m) + damping_nspm.component_mul(velocity_mps)
}

/// First-mode slosh frequency of an upright cylindrical tank of radius
/// `radius_m` filled to `fill_height_m` under acceleration `gravity_mps2`,
/// `ω = sqrt((ξ₁ g / R) tanh(ξ₁ h / R))`, in rad/s.
pub fn cylinder_slosh_frequency_radps<T: Float>(
    radius_m: T,
    fill_height_m: T,
    gravity_mps2: T,
) -> T {
    (gravity_mps2 * XI_1 / radius_m * (fill_height_m * XI_1 / radius_m).tanh()).sqrt()
}

/// Fraction of the liquid in an upright cylindrical tank that sloshes in
/// the first mode, `m₁ / m = 2 R tanh(ξ₁ h / R) / (ξ₁ (ξ₁² - 1) h)`.
///
/// It tends to `2 / (ξ₁² - 1)`, 0.84, as the fill goes shallow, and falls
/// as `0.455 R / h` when deep. (The C++ Vulcan's fraction rose with depth
/// to 0.70.)
pub fn cylinder_slosh_mass_fraction<T: Float>(radius_m: T, fill_height_m: T) -> T {
    let depth = fill_height_m / radius_m;
    (depth * XI_1).tanh() * (2.0 / (XI_1 * (XI_1 * XI_1 - 1.0))) / depth
}

/// Length of the pendulum with natural frequency `omega_radps`,
/// `L = g / ω²`, in m.
pub fn slosh_pendulum_length_m<T: Float>(omega_radps: T, gravity_mps2: T) -> T {
    gravity_mps2 / (omega_radps * omega_radps)
}
