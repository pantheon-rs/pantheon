//! Oscillators and pendulums: the damped 1-DOF oscillator and its
//! spring-damper parameters, planar point-mass motion, and the simple and
//! spherical pendulums.
//!
//! The spherical pendulum is written for the bob's direction as a unit
//! vector, which has no singularity, where the C++ Vulcan's polar angles
//! divide by `sin θ` at the bottom (and regularized it with a bias of
//! `1e-10`). Its angle forms remain for positions and energy.
//!
//! ```
//! use vulcan::oscillators::{damping_ratio, natural_frequency_radps, oscillator_period_s};
//!
//! // A 2 kg mass on a 800 N/m spring with 8 N s/m of damping.
//! let omega = natural_frequency_radps(800.0, 2.0);
//! assert!((omega - 20.0).abs() < 1e-12);
//! assert!((damping_ratio(800.0, 8.0, 2.0) - 0.1).abs() < 1e-15);
//! assert!((oscillator_period_s(omega) - core::f64::consts::PI / 10.0).abs() < 1e-15);
//! ```

use atlas::Float;
use atlas::linalg::{Vector2, Vector3};
use core::f64::consts::TAU;

/// Acceleration of a damped oscillator, `ẍ = F/m - 2 ζ ωₙ ẋ - ωₙ² x`.
///
/// At displacement `x`, velocity `x_dot`, natural frequency
/// `omega_n_radps`, damping ratio `zeta` and applied force `force_n` on
/// mass `mass_kg`.
pub fn oscillator_acceleration<T: Float>(
    x: T,
    x_dot: T,
    omega_n_radps: T,
    zeta: T,
    force_n: T,
    mass_kg: T,
) -> T {
    force_n / mass_kg - zeta * omega_n_radps * x_dot * 2.0 - omega_n_radps * omega_n_radps * x
}

/// Acceleration of a mass on a spring and damper,
/// `ẍ = (F - c ẋ - k x) / m`.
pub fn spring_damper_acceleration<T: Float>(
    x: T,
    x_dot: T,
    stiffness_npm: T,
    damping_nspm: T,
    force_n: T,
    mass_kg: T,
) -> T {
    (force_n - damping_nspm * x_dot - stiffness_npm * x) / mass_kg
}

/// Natural frequency `ωₙ = sqrt(k / m)`, in rad/s.
pub fn natural_frequency_radps<T: Float>(stiffness_npm: T, mass_kg: T) -> T {
    (stiffness_npm / mass_kg).sqrt()
}

/// Damping ratio `ζ = c / (2 sqrt(k m))`.
pub fn damping_ratio<T: Float>(stiffness_npm: T, damping_nspm: T, mass_kg: T) -> T {
    damping_nspm / ((stiffness_npm * mass_kg).sqrt() * 2.0)
}

/// Stiffness for natural frequency `omega_n_radps`, `k = m ωₙ²`, in N/m.
pub fn stiffness_npm<T: Float>(omega_n_radps: T, mass_kg: T) -> T {
    mass_kg * omega_n_radps * omega_n_radps
}

/// Damping coefficient for damping ratio `zeta`, `c = 2 ζ m ωₙ`, in
/// N s/m.
pub fn damping_nspm<T: Float>(zeta: T, omega_n_radps: T, mass_kg: T) -> T {
    zeta * mass_kg * omega_n_radps * 2.0
}

/// Undamped period `T = 2π / ωₙ`, in s.
pub fn oscillator_period_s<T: Float>(omega_n_radps: T) -> T {
    T::from(TAU) / omega_n_radps
}

/// Kinetic energy `½ m ẋ²`, in J.
pub fn kinetic_energy_j<T: Float>(x_dot: T, mass_kg: T) -> T {
    mass_kg * x_dot * x_dot * 0.5
}

/// Potential energy of the spring `½ k x² = ½ m ωₙ² x²`, in J.
pub fn potential_energy_j<T: Float>(x: T, omega_n_radps: T, mass_kg: T) -> T {
    mass_kg * omega_n_radps * omega_n_radps * x * x * 0.5
}

/// Total energy of the undamped oscillator `½ m (ẋ² + ωₙ² x²)`, in J.
pub fn oscillator_energy_j<T: Float>(x: T, x_dot: T, omega_n_radps: T, mass_kg: T) -> T {
    kinetic_energy_j(x_dot, mass_kg) + potential_energy_j(x, omega_n_radps, mass_kg)
}

/// Acceleration of a point mass in a plane, `a = F/m + g`, in m/s², for
/// force `force_n` and the plane's gravity `gravity_mps2` (zero for none).
pub fn planar_acceleration_mps2<T: Float>(
    force_n: &Vector2<T>,
    mass_kg: T,
    gravity_mps2: &Vector2<T>,
) -> Vector2<T> {
    force_n / mass_kg + gravity_mps2
}

/// Small-amplitude natural frequency of a pendulum, `ω = sqrt(g / L)`, in
/// rad/s.
pub fn pendulum_frequency_radps<T: Float>(length_m: T, gravity_mps2: T) -> T {
    (gravity_mps2 / length_m).sqrt()
}

/// Angular acceleration of a simple pendulum,
/// `θ̈ = -(g/L) sin θ - 2 ζ ω θ̇`, with `θ` from the bottom.
pub fn simple_pendulum_acceleration<T: Float>(
    theta_rad: T,
    theta_dot_radps: T,
    length_m: T,
    gravity_mps2: T,
    zeta: T,
) -> T {
    let omega = pendulum_frequency_radps(length_m, gravity_mps2);
    -(gravity_mps2 / length_m) * theta_rad.sin() - zeta * omega * theta_dot_radps * 2.0
}

/// Small-amplitude period of a simple pendulum, `2π sqrt(L / g)`, in s.
pub fn simple_pendulum_period_s<T: Float>(length_m: T, gravity_mps2: T) -> T {
    oscillator_period_s(pendulum_frequency_radps(length_m, gravity_mps2))
}

/// Arithmetic-geometric mean steps for [`pendulum_period_s`]: enough for
/// round-off while `cos(θ₀/2)` is above 1e-100, which is every amplitude
/// short of π in `f64`.
const AGM_STEPS: usize = 12;

/// Exact period of an undamped simple pendulum swinging to amplitude
/// `amplitude_rad`, in s.
///
/// `T = 2π sqrt(L/g) / AGM(1, |cos(θ₀/2)|)`, the complete elliptic
/// integral by the arithmetic-geometric mean (Carvalhaes and Suppes,
/// "Approximations for the period of the simple pendulum based on the
/// arithmetic-geometric mean", *Am. J. Phys.* 76 (2008), 1150).
///
/// The sign of the amplitude does not matter, and an amplitude past π is
/// the swing `2π − θ₀` measured the other way round, so it has that
/// swing's period. Toward π, the inverted rest, the period grows as
/// `ln(1 / cos(θ₀/2))` without bound; `f64` never reaches π exactly.
pub fn pendulum_period_s<T: Float>(length_m: T, gravity_mps2: T, amplitude_rad: T) -> T {
    let start = (amplitude_rad * 0.5)
        .cos()
        .abs()
        .max(T::from(f64::MIN_POSITIVE));
    let (mut a, mut b) = (T::one(), start);
    for _ in 0..AGM_STEPS {
        let next = (a + b) * 0.5;
        b = (a * b).sqrt();
        a = next;
    }
    simple_pendulum_period_s(length_m, gravity_mps2) / a
}

/// Acceleration of the direction `u_hat` of a spherical pendulum of length
/// `length_m` in gravity `gravity_mps2` (a vector), with direction rate
/// `u_dot` and damping ratio `zeta`.
///
/// `ü = (g - (g · û) û) / L - |u̇|² û - 2 ζ ω u̇`, with `ω = sqrt(|g| / L)`:
/// gravity's part across the rod, the centripetal term that keeps `|û| = 1`,
/// and damping. Nonsingular everywhere; an integrator should renormalize
/// `û` and keep `u̇ ⊥ û` against drift. `|g|` is floored at 1e-12 m/s² in
/// `ω`, so derivatives stay finite in zero gravity, where the damping
/// vanishes anyway.
pub fn spherical_pendulum_acceleration<T: Float>(
    u_hat: &Vector3<T>,
    u_dot: &Vector3<T>,
    length_m: T,
    gravity_mps2: &Vector3<T>,
    zeta: T,
) -> Vector3<T> {
    let g_along = gravity_mps2.dot(u_hat);
    let g_floor = T::from(1e-24);
    let omega = (gravity_mps2.dot(gravity_mps2).max(g_floor).sqrt() / length_m).sqrt();
    (gravity_mps2 - u_hat * g_along) / length_m
        - u_hat * u_dot.dot(u_dot)
        - u_dot * (zeta * omega * 2.0)
}

/// Bob position of a spherical pendulum at polar angle `theta_rad` from
/// the downward `+z` and azimuth `phi_rad`,
/// `L (sin θ cos φ, sin θ sin φ, cos θ)`, in m.
pub fn spherical_pendulum_position_m<T: Float>(
    theta_rad: T,
    phi_rad: T,
    length_m: T,
) -> Vector3<T> {
    let (st, ct) = (theta_rad.sin(), theta_rad.cos());
    Vector3::new(st * phi_rad.cos(), st * phi_rad.sin(), ct) * length_m
}

/// Energy of a spherical pendulum in polar angles,
/// `½ m L² (θ̇² + sin² θ φ̇²) + m g L (1 - cos θ)`, zero at rest at the
/// bottom, in J.
pub fn spherical_pendulum_energy_j<T: Float>(
    theta_rad: T,
    theta_dot_radps: T,
    phi_dot_radps: T,
    length_m: T,
    mass_kg: T,
    gravity_mps2: T,
) -> T {
    let st = theta_rad.sin();
    let kinetic = mass_kg
        * length_m
        * length_m
        * (theta_dot_radps * theta_dot_radps + st * st * phi_dot_radps * phi_dot_radps)
        * 0.5;
    kinetic + mass_kg * gravity_mps2 * length_m * (-theta_rad.cos() + 1.0)
}
