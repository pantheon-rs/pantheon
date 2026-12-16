//! Longitudinal trim: the angle of attack, and with a pitch control its
//! deflection, that balance a vehicle at one flight condition.
//!
//! A pseudo-6-DOF (a point mass or a [`guided`](crate::guided) vehicle with
//! its attitude assumed trimmed) needs the lift it can make, and so the
//! angle of attack, at each step. Trim solves
//!
//! - [`trim_alpha`]: `C_L(α) = C_L,req` for `α`;
//! - [`trim_longitudinal`]: `C_L(α, δ) = C_L,req` and `C_m(α, δ) = 0` for
//!   `α` and the pitch-control deflection `δ`;
//!
//! with the required lift coefficient from
//! [`required_lift_coefficient`], `C_L,req = n W / (q S)`.
//!
//! The coefficient models are any functions over [`Float`], tables
//! included. The solver is Newton's method for a fixed number of steps, a
//! structural count, so it runs in flight code and traces: a traced trim
//! is differentiable in the flight condition. The Jacobian is a central
//! difference with a step of [`FD_STEP_RAD`], each Newton step is limited
//! to [`MAX_STEP_RAD`] in every angle so a guess on the far side of stall
//! does not jump off the curve, and a singular Jacobian is floored rather
//! than divided by zero. Nothing here can tell that the iteration
//! converged except the residuals it returns: check them, or start from
//! the last step's trim, which converges in one or two steps.
//!
//! ```
//! use vulcan::trim::{required_lift_coefficient, trim_longitudinal};
//!
//! // Linear lift and pitching moment with an elevator.
//! let cl = |alpha: f64, delta: f64| 0.28 + 3.45 * alpha + 0.36 * delta;
//! let cm = |alpha: f64, delta: f64| -0.02 - 0.38 * alpha - 0.5 * delta;
//! let cl_req = required_lift_coefficient(13.5 * 9.81, 1.0, 400.0, 0.55);
//! let trim = trim_longitudinal(cl, cm, cl_req, 0.0, 0.0, 8);
//! assert!(trim.lift_residual.abs() < 1e-12 && trim.moment_residual.abs() < 1e-12);
//! assert!(trim.alpha_rad > 0.0 && trim.delta_rad < 0.0); // nose up, trailing edge up
//! ```

use atlas::{Float, clamp};

/// Central-difference step for the Jacobian, in rad.
pub const FD_STEP_RAD: f64 = 1e-6;

/// The largest change in any angle in one Newton step, in rad (about 5.7°).
pub const MAX_STEP_RAD: f64 = 0.1;

/// The smallest Jacobian determinant (or, for [`trim_alpha`], lift slope)
/// a step divides by; smaller ones keep their sign and take this size.
const MIN_PIVOT: f64 = 1e-9;

/// The lift coefficient that holds load factor `n` at weight `weight_n`,
/// `C_L = n W / (q S)`.
///
/// For a steady glide or climb at flight-path angle `γ`, `n = cos γ`.
pub fn required_lift_coefficient<T: Float>(
    weight_n: T,
    load_factor: T,
    dynamic_pressure_pa: T,
    area_m2: T,
) -> T {
    load_factor * weight_n / (dynamic_pressure_pa * area_m2)
}

/// A trimmed angle of attack and what is left of the lift equation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AlphaTrim<T> {
    /// Angle of attack, in rad.
    pub alpha_rad: T,
    /// `C_L(α) - C_L,req` at that angle.
    pub lift_residual: T,
}

/// A longitudinal trim and what is left of its two equations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LongitudinalTrim<T> {
    /// Angle of attack, in rad.
    pub alpha_rad: T,
    /// Pitch-control deflection, in rad.
    pub delta_rad: T,
    /// `C_L(α, δ) - C_L,req` at the trim.
    pub lift_residual: T,
    /// `C_m(α, δ)` at the trim.
    pub moment_residual: T,
}

/// The angle of attack at which `lift_coefficient(α)` equals
/// `cl_required`, by `iterations` Newton steps from `alpha_guess_rad`.
///
/// Each step is `Δα = -(C_L(α) - C_L,req) / C_L'(α)`, limited to
/// [`MAX_STEP_RAD`], with `C_L'` a central difference. Past the maximum lift
/// coefficient there is no solution, and the iteration ends near the
/// stall angle with a nonzero residual.
#[must_use = "check the residual: an unconverged trim is returned too"]
pub fn trim_alpha<T: Float>(
    lift_coefficient: impl Fn(T) -> T,
    cl_required: T,
    alpha_guess_rad: T,
    iterations: usize,
) -> AlphaTrim<T> {
    let h = FD_STEP_RAD;
    let mut alpha = alpha_guess_rad;
    for _ in 0..iterations {
        let r = lift_coefficient(alpha) - cl_required;
        let slope = (lift_coefficient(alpha + h) - lift_coefficient(alpha - h)) / (2.0 * h);
        alpha += limited(-r / floored(slope));
    }
    AlphaTrim {
        alpha_rad: alpha,
        lift_residual: lift_coefficient(alpha) - cl_required,
    }
}

/// The angle of attack and pitch-control deflection that trim lift to
/// `cl_required` and the pitching moment to zero.
///
/// `lift_coefficient(α, δ)` and `moment_coefficient(α, δ)` are solved by
/// `iterations` Newton steps from `(alpha_guess_rad, delta_guess_rad)`.
/// Each step solves `J (Δα, Δδ) = -(C_L - C_L,req, C_m)` with the 2×2
/// Jacobian `J` of central differences, by Cramer's rule, and shortens the
/// whole step, keeping its direction, until neither component exceeds
/// [`MAX_STEP_RAD`]. Linear coefficients within that limit
/// trim in one step to the difference's rounding (about `1e-10` relative)
/// and in two to the last bits.
#[must_use = "check the residuals: an unconverged trim is returned too"]
pub fn trim_longitudinal<T: Float>(
    lift_coefficient: impl Fn(T, T) -> T,
    moment_coefficient: impl Fn(T, T) -> T,
    cl_required: T,
    alpha_guess_rad: T,
    delta_guess_rad: T,
    iterations: usize,
) -> LongitudinalTrim<T> {
    let h = FD_STEP_RAD;
    let (mut alpha, mut delta) = (alpha_guess_rad, delta_guess_rad);
    let residuals = |a: T, d: T| {
        (
            lift_coefficient(a, d) - cl_required,
            moment_coefficient(a, d),
        )
    };
    for _ in 0..iterations {
        let (lift, moment) = residuals(alpha, delta);
        let (lift_up, moment_up) = residuals(alpha + h, delta);
        let (lift_down, moment_down) = residuals(alpha - h, delta);
        let lift_per_alpha = (lift_up - lift_down) / (2.0 * h);
        let moment_per_alpha = (moment_up - moment_down) / (2.0 * h);
        let (lift_up, moment_up) = residuals(alpha, delta + h);
        let (lift_down, moment_down) = residuals(alpha, delta - h);
        let lift_per_delta = (lift_up - lift_down) / (2.0 * h);
        let moment_per_delta = (moment_up - moment_down) / (2.0 * h);
        let det = floored(lift_per_alpha * moment_per_delta - lift_per_delta * moment_per_alpha);
        // Cramer's rule for J (Δα, Δδ) = -(lift, moment).
        let step_alpha = (lift_per_delta * moment - moment_per_delta * lift) / det;
        let step_delta = (moment_per_alpha * lift - lift_per_alpha * moment) / det;
        // One factor for both, so a long step keeps Newton's direction.
        let scale = step_scale(step_alpha.abs().max(step_delta.abs()));
        alpha += step_alpha * scale;
        delta += step_delta * scale;
    }
    let (lift_residual, moment_residual) = residuals(alpha, delta);
    LongitudinalTrim {
        alpha_rad: alpha,
        delta_rad: delta,
        lift_residual,
        moment_residual,
    }
}

/// `x`, or `±MIN_PIVOT` with the sign of `x` where `|x|` is smaller.
fn floored<T: Float>(x: T) -> T {
    x.abs().max(T::from(MIN_PIVOT)).copysign(x)
}

/// The factor that shortens a step whose largest component is `largest`
/// to [`MAX_STEP_RAD`], or 1 for a shorter step.
fn step_scale<T: Float>(largest: T) -> T {
    T::from(MAX_STEP_RAD) / largest.max(T::from(MAX_STEP_RAD))
}

/// `step` limited to `±MAX_STEP_RAD`.
fn limited<T: Float>(step: T) -> T {
    clamp(step, T::from(-MAX_STEP_RAD), T::from(MAX_STEP_RAD))
}
