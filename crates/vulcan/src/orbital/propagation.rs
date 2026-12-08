//! Two-body propagation in universal variables: one algorithm for
//! ellipses, parabolas and hyperbolas.
//!
//! [`propagate`] solves the universal Kepler equation for the universal
//! anomaly `χ` and applies the Lagrange `f` and `g` coefficients
//! (Vallado, *Fundamentals of Astrodynamics and Applications*, 4th ed.,
//! algorithm 8, KEPLER). The solve is the same fixed sequence on every
//! lane, with no tolerance test:
//!
//! - an ellipse's time of flight is reduced to within half a period;
//! - four starters are tried (the linear `sqrt(GM) Δt / r₀`, Vallado's
//!   elliptic and hyperbolic guesses, and Barker's parabolic solution) and
//!   the one with the smallest residual kept;
//! - [`UNIVERSAL_ITERATIONS`] steps of the Laguerre–Conway method, which
//!   converges from any of them (B. A. Conway, "An improved algorithm due
//!   to Laguerre for the solution of Kepler's equation", *Celestial
//!   Mechanics* 39 (1986), 199–211).
//!
//! The tests hold every conic from circles to `e = 100`, for times from
//! milliseconds to centuries, to round-off after five steps; the rest are
//! margin, and at convergence each step's derivative is the exact one.
//!
//! ```
//! use atlas::linalg::Vector3;
//! use vulcan::orbital::InertialState;
//! use vulcan::orbital::propagation::propagate;
//! use vulcan::orbital::quantities::period_s;
//!
//! let gm = 3.986_004_418e14;
//! let r = 7.0e6_f64;
//! let start = InertialState {
//!     r_m: Vector3::new(r, 0.0, 0.0),
//!     v_mps: Vector3::new(0.0, (gm / r).sqrt(), 0.0),
//! };
//! // A quarter period later the circular orbit is at +y.
//! let later = propagate(&start, period_s(r, gm) / 4.0, gm);
//! assert!((later.r_m - Vector3::new(0.0, r, 0.0)).norm() < 1e-6);
//! ```

use atlas::{Float, if_else, lt};
use core::f64::consts::TAU;

use super::{InertialState, norm};

/// Laguerre–Conway steps on the universal Kepler equation.
pub const UNIVERSAL_ITERATIONS: usize = 8;

/// The Stumpff functions `[c₂(ψ), c₃(ψ)]`, smooth across `ψ = 0`.
///
/// `c₂ = (1 - cos √ψ) / ψ` and `c₃ = (√ψ - sin √ψ) / √ψ³` for `ψ > 0`,
/// with `cosh` and `sinh` for `ψ < 0`. For `|ψ| <= 1` their series
/// `Σ (-ψ)ᵏ / (2k + 2)!` and `Σ (-ψ)ᵏ / (2k + 3)!` stand in, to ten terms
/// (truncation under 1e-19), where the closed forms lose digits.
pub fn stumpff<T: Float>(psi: T) -> [T; 2] {
    let positive = lt(T::one(), psi);
    let negative = lt(psi, -T::one());
    // Stand-ins keep every arm finite; the hyperbolic one is capped where
    // sinh would overflow, far past any physical orbit (see `propagate`).
    let series_psi = psi.max(-T::one()).min(T::one());
    let pos = if_else(positive, psi, T::one());
    let neg = if_else(negative, -psi, T::one()).min(T::from(600.0 * 600.0));

    let (mut c2, mut c3) = (T::zero(), T::zero());
    let (mut term2, mut term3) = (T::from(0.5), T::from(1.0 / 6.0));
    for k in 0..10 {
        c2 += term2;
        c3 += term3;
        // From (2k + 2)! to (2k + 4)!, and (2k + 3)! to (2k + 5)!.
        let k = f64::from(k);
        term2 = -term2 * series_psi / ((2.0 * k + 3.0) * (2.0 * k + 4.0));
        term3 = -term3 * series_psi / ((2.0 * k + 4.0) * (2.0 * k + 5.0));
    }

    let s = pos.sqrt();
    let half = (s * 0.5).sin();
    let c2_pos = half * half * 2.0 / pos;
    let c3_pos = (s - s.sin()) / (pos * s);
    let h = neg.sqrt();
    let half_h = (h * 0.5).sinh();
    let c2_neg = half_h * half_h * 2.0 / neg;
    let c3_neg = (h.sinh() - h) / (neg * h);

    [
        if_else(positive, c2_pos, if_else(negative, c2_neg, c2)),
        if_else(positive, c3_pos, if_else(negative, c3_neg, c3)),
    ]
}

/// The state of a two-body orbit `dt_s` after `state`, about a body of
/// gravitational parameter `gm_m3ps2`; `dt_s` may be negative.
///
/// Every conic but the degenerate radial one, where the angular momentum
/// is zero, works alike.
///
/// The inputs are not checked: `r₀ = 0` or `GM <= 0` give NaN, as does a
/// radial orbit. A hyperbola is exact while the hyperbolic anomaly swept
/// stays under 600 rad, where [`stumpff`] caps `|ψ|` at 600²; past that
/// the radius would exceed 10²⁶⁰ semi-major axes, so the cap matters to
/// no trajectory, but the result there is wrong rather than NaN.
pub fn propagate<T: Float>(state: &InertialState<T>, dt_s: T, gm_m3ps2: f64) -> InertialState<T> {
    let (r0_vec, v0_vec) = (&state.r_m, &state.v_mps);
    let sqrt_mu = gm_m3ps2.sqrt();
    let r0 = norm(r0_vec);
    let sigma0 = r0_vec.dot(v0_vec) / sqrt_mu;
    // α = 1/a: positive for an ellipse, negative for a hyperbola.
    let alpha = T::from(2.0) / r0 - v0_vec.dot(v0_vec) / gm_m3ps2;
    let kepler = Kepler {
        r0,
        sigma0,
        alpha,
        sqrt_mu,
    };

    // Whole periods of an ellipse change nothing; drop them.
    let elliptic = lt(T::from(1e-9), alpha * r0);
    let alpha_e = if_else(elliptic, alpha, r0.powi(-1));
    let period = T::from(TAU) / (alpha_e * alpha_e.sqrt() * sqrt_mu);
    let dt = if_else(elliptic, dt_s - period * (dt_s / period).round(), dt_s);

    let mut chi = kepler.starter(dt, r0_vec, v0_vec, gm_m3ps2);
    for _ in 0..UNIVERSAL_ITERATIONS {
        chi = kepler.laguerre_step(chi, dt);
    }

    let psi = chi * chi * alpha;
    let [c2, c3] = stumpff(psi);
    let chi2_c2 = chi * chi * c2;
    let r = kepler.radius(chi, psi, c2, c3);
    let f = -chi2_c2 / r0 + 1.0;
    let g = dt - chi * chi * chi * c3 / sqrt_mu;
    let f_dot = chi * (psi * c3 - 1.0) * sqrt_mu / (r * r0);
    let g_dot = -chi2_c2 / r + 1.0;
    InertialState {
        r_m: r0_vec * f + v0_vec * g,
        v_mps: r0_vec * f_dot + v0_vec * g_dot,
    }
}

/// The universal Kepler equation of one initial state.
struct Kepler<T> {
    r0: T,
    /// `r₀ · v₀ / sqrt(GM)`.
    sigma0: T,
    alpha: T,
    sqrt_mu: f64,
}

impl<T: Float> Kepler<T> {
    /// `F(χ) = χ³ c₃ + σ₀ χ² c₂ + r₀ χ (1 - ψ c₃) - sqrt(GM) Δt`.
    fn residual(&self, chi: T, dt: T) -> T {
        let psi = chi * chi * self.alpha;
        let [c2, c3] = stumpff(psi);
        chi * chi * chi * c3 + self.sigma0 * chi * chi * c2 + self.r0 * chi * (-psi * c3 + 1.0)
            - dt * self.sqrt_mu
    }

    /// `F'(χ) = r`, the radius at `χ`.
    fn radius(&self, chi: T, psi: T, c2: T, c3: T) -> T {
        chi * chi * c2 + self.sigma0 * chi * (-psi * c3 + 1.0) + self.r0 * (-psi * c2 + 1.0)
    }

    /// One Laguerre step with `n = 5` (Conway 1986).
    fn laguerre_step(&self, chi: T, dt: T) -> T {
        let psi = chi * chi * self.alpha;
        let [c2, c3] = stumpff(psi);
        let f = self.residual(chi, dt);
        let df = self.radius(chi, psi, c2, c3);
        let ddf = self.sigma0 * (-psi * c2 + 1.0)
            + chi * (-self.r0 * self.alpha + 1.0) * (-psi * c3 + 1.0);
        let n = 5.0;
        let root = (df * df * ((n - 1.0) * (n - 1.0)) - f * ddf * (n * (n - 1.0)))
            .abs()
            .sqrt();
        chi - f * n / (df + root.copysign(df))
    }

    /// The starter with the smallest residual of four.
    fn starter(
        &self,
        dt: T,
        r0_vec: &atlas::linalg::Vector3<T>,
        v0_vec: &atlas::linalg::Vector3<T>,
        gm: f64,
    ) -> T {
        let sqrt_mu = self.sqrt_mu;
        let linear = dt * sqrt_mu / self.r0;
        let elliptic = dt * sqrt_mu * self.alpha;

        // Vallado's hyperbolic guess, where its logarithm is defined.
        let semi_major = T::one() / if_else(lt(self.alpha, T::zero()), self.alpha, -T::one());
        let sign = T::one().copysign(dt);
        let arg = (self.alpha * dt * gm * -2.0)
            / (r0_vec.dot(v0_vec)
                + sign * (-semi_major * gm).sqrt() * (-self.r0 * self.alpha + 1.0));
        let hyperbolic_valid = lt(self.alpha, T::zero()) * lt(T::zero(), arg);
        let hyperbolic = if_else(
            hyperbolic_valid,
            sign * (-semi_major).sqrt() * if_else(hyperbolic_valid, arg, T::one()).ln(),
            linear,
        );

        // Barker's equation solved for a parabola of the same p.
        let momentum = r0_vec.cross(v0_vec);
        let p = (momentum.dot(&momentum) / gm).max(self.r0 * 1e-12);
        let s = T::one().atan2(dt * (T::from(gm) / (p * p * p)).sqrt() * 3.0) * 0.5;
        let w = s.tan().cbrt().atan();
        let parabolic = p.sqrt() * 2.0 / (w * 2.0).tan();

        let mut best = linear;
        let mut best_residual = self.residual(linear, dt).abs();
        for candidate in [elliptic, hyperbolic, parabolic] {
            let residual = self.residual(candidate, dt).abs();
            // A NaN residual never wins.
            let better = lt(residual, best_residual);
            best = if_else(better, candidate, best);
            best_residual = if_else(better, residual, best_residual);
        }
        best
    }
}
