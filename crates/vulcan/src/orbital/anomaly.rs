//! Kepler's equation and conversions between the mean `M`, eccentric `E`
//! and true `ν` anomalies of an ellipse, `0 <= e < 1`.
//!
//! Every conversion is continuous and keeps the revolution count: an
//! anomaly past `2π` maps to one past `2π`, so a propagated anomaly never
//! jumps. Outside `0 <= e < 1` the results are unspecified, except that
//! every conversion to or from the true anomaly returns NaN for `e > 1`;
//! hyperbolic and parabolic arcs go through the equinoctial elements or a
//! universal-variable propagator.
//!
//! [`mean_to_eccentric`] runs the same fixed algorithm on every lane, so a
//! traced solve gives the native answer and the exact derivative
//! `∂E/∂M = 1 / (1 - e cos E)`.
//!
//! ```
//! use vulcan::orbital::anomaly::{eccentric_to_mean, mean_to_eccentric};
//!
//! let (m, e) = (0.3, 0.95);
//! let ecc = mean_to_eccentric(m, e);
//! assert!((ecc - e * ecc.sin() - m).abs() < 1e-15);
//! assert!((eccentric_to_mean(ecc, e) - m).abs() < 1e-15);
//! ```

use atlas::Float;
use core::f64::consts::PI;

use crate::angle::wrap_to_pi;

/// Kepler's equation, `M = E - e sin E`: mean anomaly from eccentric
/// anomaly, in rad.
pub fn eccentric_to_mean<T: Float>(eccentric_anomaly_rad: T, eccentricity: T) -> T {
    eccentric_anomaly_rad - eccentricity * eccentric_anomaly_rad.sin()
}

/// Kepler's equation solved for the eccentric anomaly `E`, in rad.
///
/// The mean anomaly is reduced to `[-π, π)`, Markley's cubic starter
/// gives `E` to about `1e-5`, and his fifth-order correction takes it to
/// round-off (F. L. Markley, "Kepler equation solver", *Celestial
/// Mechanics and Dynamical Astronomy* 63 (1995), 101–111). One Newton
/// step follows, which leaves the value alone but makes the traced
/// derivative the exact `1 / (1 - e cos E)`. The residual is below
/// `1e-15` for every `M` and `e <= 0.999`. Revolutions removed by the
/// reduction are added back.
// The names are Markley's.
#[allow(clippy::many_single_char_names)]
pub fn mean_to_eccentric<T: Float>(mean_anomaly_rad: T, eccentricity: T) -> T {
    let e = eccentricity;
    let reduced = wrap_to_pi(mean_anomaly_rad);
    // E(-M) = -E(M): solve for |M| in [0, π] and restore the sign.
    let m = reduced.abs();
    let pi2 = PI * PI;
    let alpha = ((-m + PI) * (1.6 * PI) / (e + 1.0) + 3.0 * pi2) / (pi2 - 6.0);
    let d = (-e + 1.0) * 3.0 + alpha * e;
    let q = alpha * d * (-e + 1.0) * 2.0 - m * m;
    let r = alpha * d * (d + e - 1.0) * m * 3.0 + m * m * m;
    let w = (r + (q * q * q + r * r).sqrt()).cbrt().square();
    let start = (r * w * 2.0 / (w.square() + w * q + q.square()) + m) / d;
    let corrected = markley_correction(start, e, m).copysign(reduced);
    // The last step runs on the signed values, so the traced derivative
    // reaches M itself, also at M = 0 where |M| has no derivative.
    let solved = newton_step(corrected, e, reduced);
    mean_anomaly_rad - reduced + solved
}

/// Markley's fifth-order correction of an estimate `x` of `E`.
fn markley_correction<T: Float>(x: T, e: T, m: T) -> T {
    let (sin, cos) = (x.sin(), x.cos());
    let f0 = x - e * sin - m;
    let f1 = -(e * cos) + 1.0;
    let f2 = e * sin;
    let f3 = e * cos;
    let f4 = -f2;
    let d3 = -f0 / (f1 - f0 * f2 * 0.5 / f1);
    let d4 = -f0 / (f1 + d3 * f2 * 0.5 + d3 * d3 * f3 / 6.0);
    let d5 = -f0 / (f1 + d4 * f2 * 0.5 + d4 * d4 * f3 / 6.0 + d4 * d4 * d4 * f4 / 24.0);
    x + d5
}

/// One Newton step on Kepler's equation from `x`.
fn newton_step<T: Float>(x: T, e: T, m: T) -> T {
    x - (x - e * x.sin() - m) / (-(e * x.cos()) + 1.0)
}

/// `β = e / (1 + sqrt(1 - e²))`, the coefficient of the series between
/// the eccentric and true anomalies.
fn beta<T: Float>(e: T) -> T {
    e / ((-e * e + 1.0).sqrt() + 1.0)
}

/// True anomaly from eccentric anomaly, in rad:
/// `ν = E + 2 atan(β sin E / (1 - β cos E))`, continuous in `E` with no
/// branch cut (Broucke and Cefola, *Celestial Mechanics* 7 (1973)).
pub fn eccentric_to_true<T: Float>(eccentric_anomaly_rad: T, eccentricity: T) -> T {
    let b = beta(eccentricity);
    let x = eccentric_anomaly_rad;
    x + (b * x.sin() / (-(b * x.cos()) + 1.0)).atan() * 2.0
}

/// Eccentric anomaly from true anomaly, in rad:
/// `E = ν - 2 atan(β sin ν / (1 + β cos ν))`, the inverse of
/// [`eccentric_to_true`].
pub fn true_to_eccentric<T: Float>(true_anomaly_rad: T, eccentricity: T) -> T {
    let b = beta(eccentricity);
    let x = true_anomaly_rad;
    x - (b * x.sin() / (b * x.cos() + 1.0)).atan() * 2.0
}

/// Mean anomaly from true anomaly, in rad.
pub fn true_to_mean<T: Float>(true_anomaly_rad: T, eccentricity: T) -> T {
    eccentric_to_mean(
        true_to_eccentric(true_anomaly_rad, eccentricity),
        eccentricity,
    )
}

/// True anomaly from mean anomaly, in rad.
pub fn mean_to_true<T: Float>(mean_anomaly_rad: T, eccentricity: T) -> T {
    eccentric_to_true(
        mean_to_eccentric(mean_anomaly_rad, eccentricity),
        eccentricity,
    )
}
