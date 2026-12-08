//! Lambert's problem: the orbit through two positions in a given time,
//! by Izzo's method, for `f64`.
//!
//! D. Izzo, "Revisiting Lambert's problem", *Celestial Mechanics and
//! Dynamical Astronomy* 121 (2015), 1–15. The problem is cast in Lancaster
//! and Blanchard's variable `x` and the non-dimensional time of flight
//! `T(x)`, solved by Householder's fourth-order iteration from Izzo's
//! starters, with Battin's hypergeometric series near the parabola. It
//! handles single and multiple revolutions, prograde and retrograde
//! transfers, and every transfer angle but 0 and π, where the plane is
//! undefined.
//!
//! Numeric only: the iteration stops at a tolerance, with a structural
//! cap on its count, and a traced solve would need the implicit-function
//! derivative, not the iteration's.
//!
//! ```
//! use atlas::linalg::Vector3;
//! use vulcan::orbital::lambert::{Direction, lambert};
//!
//! // Curtis, Orbital Mechanics for Engineering Students, example 5.2.
//! let gm = 398_600e9;
//! let r1 = Vector3::new(5_000e3, 10_000e3, 2_100e3);
//! let r2 = Vector3::new(-14_600e3, 2_500e3, 7_000e3);
//! let arc = lambert(&r1, &r2, 3_600.0, gm, Direction::Prograde, 0, None).unwrap();
//! assert!((arc.v1_mps - Vector3::new(-5_992.5, 1_925.4, 3_245.6)).norm() < 0.1);
//! ```

#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::suspicious_operation_groupings,
    reason = "Izzo's names and formulas"
)]

// `f64` math is a `Float` method in `no_std`; newer toolchains also have it
// inherent in `core`, which leaves the import unused there.
#[allow(unused_imports)]
use atlas::Float as _;
use atlas::linalg::Vector3;
use core::f64::consts::PI;

/// The sense of the transfer about the `z` axis of the frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    /// Counter-clockwise seen from `+z`: angular momentum with `h_z >= 0`.
    Prograde,
    /// Clockwise seen from `+z`.
    Retrograde,
}

/// Which of the two transfers with the same number of whole revolutions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Branch {
    /// Izzo's left branch: `x` below the point of least time of flight.
    Left,
    /// Izzo's right branch: `x` above the point of least time of flight.
    Right,
}

/// The velocities at both ends of a Lambert transfer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LambertArc {
    /// Velocity leaving the first position, in m/s.
    pub v1_mps: Vector3<f64>,
    /// Velocity arriving at the second position, in m/s.
    pub v2_mps: Vector3<f64>,
    /// Householder iterations taken.
    pub iterations: usize,
}

/// Why a Lambert problem has no answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LambertError {
    /// A time of flight that is not positive and finite, a position at the
    /// center or not finite, or a gravitational parameter that is not
    /// positive and finite.
    InvalidInput,
    /// The positions are collinear with the center: the transfer angle is
    /// 0 or π and the plane is undefined.
    Collinear,
    /// No transfer makes that many revolutions in that time.
    TooManyRevolutions,
    /// A multi-revolution transfer was asked for without a branch.
    MissingBranch,
    /// The iteration did not converge within its cap.
    NoConvergence,
}

/// Householder iterations allowed per solve.
pub const MAX_ITERATIONS: usize = 15;

/// The transfer from `r1_m` to `r2_m` in `tof_s` seconds about a body of
/// gravitational parameter `gm_m3ps2`, with `revolutions` whole
/// revolutions on the way.
///
/// A transfer with revolutions has two solutions, chosen by `branch`; a
/// direct transfer (`revolutions = 0`) has one, and ignores `branch`.
///
/// # Errors
///
/// [`LambertError`] for invalid or collinear inputs, a revolution count
/// the time cannot fit, or a missing branch.
pub fn lambert(
    r1_m: &Vector3<f64>,
    r2_m: &Vector3<f64>,
    tof_s: f64,
    gm_m3ps2: f64,
    direction: Direction,
    revolutions: u32,
    branch: Option<Branch>,
) -> Result<LambertArc, LambertError> {
    let (r1, r2) = (r1_m.norm(), r2_m.norm());
    let chord = (r2_m - r1_m).norm();
    let finite = tof_s.is_finite() && gm_m3ps2.is_finite() && r1.is_finite() && r2.is_finite();
    if !(finite && chord.is_finite() && tof_s > 0.0 && gm_m3ps2 > 0.0 && r1 > 0.0 && r2 > 0.0) {
        return Err(LambertError::InvalidInput);
    }
    let s = (chord + r1 + r2) / 2.0;
    let (ir1, ir2) = (r1_m / r1, r2_m / r2);
    let h = ir1.cross(&ir2);
    let h_norm = h.norm();
    if h_norm < 1e-12 {
        return Err(LambertError::Collinear);
    }
    let ih = h / h_norm;

    let mut lambda = (1.0 - chord / s).max(0.0).sqrt();
    let (mut it1, mut it2) = if ih.z < 0.0 {
        lambda = -lambda;
        (ir1.cross(&ih), ir2.cross(&ih))
    } else {
        (ih.cross(&ir1), ih.cross(&ir2))
    };
    if direction == Direction::Retrograde {
        lambda = -lambda;
        it1 = -it1;
        it2 = -it2;
    }
    let (it1, it2) = (it1.normalize(), it2.normalize());

    let t = (2.0 * gm_m3ps2 / (s * s * s)).sqrt() * tof_s;
    let problem = Problem { lambda, t };
    let (x, iterations) = problem.solve(revolutions, branch)?;

    // Velocities from x (Izzo 2015, section 2).
    let gamma = (gm_m3ps2 * s / 2.0).sqrt();
    let rho = (r1 - r2) / chord;
    let sigma = (1.0 - rho * rho).max(0.0).sqrt();
    let y = (1.0 - lambda * lambda + lambda * lambda * x * x).sqrt();
    let radial1 = gamma * ((lambda * y - x) - rho * (lambda * y + x)) / r1;
    let radial2 = -gamma * ((lambda * y - x) + rho * (lambda * y + x)) / r2;
    let tangential = gamma * sigma * (y + lambda * x);
    Ok(LambertArc {
        v1_mps: ir1 * radial1 + it1 * (tangential / r1),
        v2_mps: ir2 * radial2 + it2 * (tangential / r2),
        iterations,
    })
}

/// Lambert's problem in Izzo's non-dimensional form.
struct Problem {
    lambda: f64,
    /// Non-dimensional time of flight.
    t: f64,
}

impl Problem {
    fn solve(
        &self,
        revolutions: u32,
        branch: Option<Branch>,
    ) -> Result<(f64, usize), LambertError> {
        let (lambda, t) = (self.lambda, self.t);
        let n = f64::from(revolutions);
        if revolutions == 0 {
            let t00 = lambda.acos() + lambda * (1.0 - lambda * lambda).sqrt();
            let t1 = 2.0 / 3.0 * (1.0 - lambda * lambda * lambda);
            let x0 = if t >= t00 {
                -(t - t00) / (t - t00 + 4.0)
            } else if t <= t1 {
                t1 * (t1 - t) / (2.0 / 5.0 * (1.0 - lambda.powi(5)) * t) + 1.0
            } else {
                (t / t00).powf(core::f64::consts::LN_2 / (t1 / t00).ln()) - 1.0
            };
            return self.householder(x0, 0.0, 1e-11);
        }
        let branch = branch.ok_or(LambertError::MissingBranch)?;
        if t < self.minimum_time(n)? {
            return Err(LambertError::TooManyRevolutions);
        }
        let x0 = match branch {
            Branch::Left => {
                let k = ((n * PI + PI) / (8.0 * t)).powf(2.0 / 3.0);
                (k - 1.0) / (k + 1.0)
            }
            Branch::Right => {
                let k = (8.0 * t / (n * PI)).powf(2.0 / 3.0);
                (k - 1.0) / (k + 1.0)
            }
        };
        self.householder(x0, n, 1e-11)
    }

    /// The least time of flight with `n` revolutions, by Halley's method
    /// on `dT/dx = 0` from `x = 0`.
    fn minimum_time(&self, n: f64) -> Result<f64, LambertError> {
        let mut x = 0.0;
        let mut t_min = self.time_of_flight(x, n);
        for _ in 0..MAX_ITERATIONS {
            let [dt, ddt, dddt] = self.derivatives(x, t_min);
            let next = if dt == 0.0 {
                x
            } else {
                x - dt * ddt / (ddt * ddt - dt * dddt / 2.0)
            };
            let done = (next - x).abs() < 1e-13;
            x = next;
            t_min = self.time_of_flight(x, n);
            if done {
                return Ok(t_min);
            }
        }
        Err(LambertError::NoConvergence)
    }

    /// Householder's iteration on `T(x) = t` from `x0`.
    fn householder(&self, x0: f64, n: f64, tolerance: f64) -> Result<(f64, usize), LambertError> {
        let mut x = x0;
        for iteration in 1..=MAX_ITERATIONS {
            let tof = self.time_of_flight(x, n);
            let [dt, ddt, dddt] = self.derivatives(x, tof);
            let delta = tof - self.t;
            let dt2 = dt * dt;
            let next = x - delta * (dt2 - delta * ddt / 2.0)
                / (dt * (dt2 - delta * ddt) + dddt * delta * delta / 6.0);
            let step = (next - x).abs();
            x = next;
            if step < tolerance {
                return Ok((x, iteration));
            }
        }
        Err(LambertError::NoConvergence)
    }

    /// The first three derivatives of `T` at `x`, given `T(x)`.
    fn derivatives(&self, x: f64, tof: f64) -> [f64; 3] {
        let l2 = self.lambda * self.lambda;
        let l3 = l2 * self.lambda;
        let umx2 = 1.0 - x * x;
        let y = (1.0 - l2 * umx2).sqrt();
        let (y2, y3) = (y * y, y * y * y);
        let dt = (3.0 * tof * x - 2.0 + 2.0 * l3 * x / y) / umx2;
        let ddt = (3.0 * tof + 5.0 * x * dt + 2.0 * (1.0 - l2) * l3 / y3) / umx2;
        let dddt = (7.0 * x * ddt + 8.0 * dt - 6.0 * (1.0 - l2) * l2 * l3 * x / y3 / y2) / umx2;
        [dt, ddt, dddt]
    }

    /// The non-dimensional time of flight `T(x)` with `n` revolutions.
    fn time_of_flight(&self, x: f64, n: f64) -> f64 {
        let lambda = self.lambda;
        let distance = (x - 1.0).abs();
        if (0.01..0.2).contains(&distance) {
            return self.time_of_flight_lagrange(x, n);
        }
        let k = lambda * lambda;
        let e = x * x - 1.0;
        let rho = e.abs();
        let z = (1.0 + k * e).sqrt();
        if distance < 0.01 {
            // Battin's series, near the parabola.
            let eta = z - lambda * x;
            let s1 = 0.5 * (1.0 - lambda - x * eta);
            let q = 4.0 / 3.0 * hypergeometric(s1);
            return (eta * eta * eta * q + 4.0 * lambda * eta) * 0.5 + n * PI / (rho * rho.sqrt());
        }
        // Lancaster's form.
        let y = rho.sqrt();
        let g = x * z - lambda * e;
        let d = if e < 0.0 {
            n * PI + g.acos()
        } else {
            (y * (z - lambda * x) + g).ln()
        };
        (x - lambda * z - d / y) / e
    }

    /// `T(x)` by Lagrange's form in the semi-major axis.
    fn time_of_flight_lagrange(&self, x: f64, n: f64) -> f64 {
        let lambda = self.lambda;
        let a = 1.0 / (1.0 - x * x);
        if a > 0.0 {
            let alpha = 2.0 * x.acos();
            let beta = (2.0 * (lambda * lambda / a).sqrt().asin()).copysign(lambda);
            a * a.sqrt() * ((alpha - alpha.sin()) - (beta - beta.sin()) + 2.0 * PI * n) / 2.0
        } else {
            let alpha = 2.0 * x.acosh();
            let beta = (2.0 * (-lambda * lambda / a).sqrt().asinh()).copysign(lambda);
            -a * (-a).sqrt() * ((beta - beta.sinh()) - (alpha - alpha.sinh())) / 2.0
        }
    }
}

/// Battin's hypergeometric function `₂F₁(3, 1; 5/2; z)`, summed until a
/// term is below 1e-11 (Izzo 2015, eq. 21), at most 200 terms.
fn hypergeometric(z: f64) -> f64 {
    let (mut sum, mut term) = (1.0, 1.0);
    for j in 0..200 {
        let j = f64::from(j);
        term *= (3.0 + j) * (1.0 + j) / (2.5 + j) * z / (j + 1.0);
        sum += term;
        if term.abs() < 1e-11 {
            break;
        }
    }
    sum
}
