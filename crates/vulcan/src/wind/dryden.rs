//! Dryden turbulence: the rational spectra of MIL-F-8785C §3.7.2 and
//! their forming filters, discretized exactly.
//!
//! In spatial frequency `Ω` (rad/m), one-sided, so that `∫₀^∞ Φ dΩ = σ²`:
//!
//! - `Φ_u(Ω) = σ_u² (2L_u/π) / (1 + (L_u Ω)²)`
//! - `Φ_v(Ω) = σ_v² (L_v/π) (1 + 3(L_v Ω)²) / (1 + (L_v Ω)²)²`, and
//!   `Φ_w` alike.
//!
//! At airspeed `V` they are the outputs of the forming filters
//! `H_u(s) = σ_u √(2L_u/πV) / (1 + T_u s)` and
//! `H_v(s) = σ_v √(L_v/πV) (1 + √3 T_v s) / (1 + T_v s)²`, with
//! `T = L/V`, driven by white noise. [`step`] advances both exactly over
//! a step, for the airspeed and scale lengths of that step, so the sample
//! statistics hold at any step size; the 2nd-order filters take two draws
//! each.
//!
//! ```
//! use atlas::random::Key;
//! use vulcan::dryden::{DrydenDraws, DrydenState, step};
//! use vulcan::turbulence::{Severity, Spectrum, mil_spec_params};
//!
//! let params = mil_spec_params(300.0, Severity::Light.wind_20ft_mps(),
//!     Severity::Light.exceedance(), Spectrum::Dryden);
//! let key = Key::from_ids(&[1, Key::id("dryden")]);
//! // Start in the stationary distribution, then fly at 60 m/s and 50 Hz.
//! let mut state = DrydenState::stationary(&DrydenDraws::from_key(&key, 0));
//! for k in 1..500 {
//!     let (next, v_gust_mps) = step(&state, &params, 60.0, 0.02, &DrydenDraws::from_key(&key, k));
//!     state = next;
//!     assert!(v_gust_mps.norm() < 10.0);
//! }
//! ```

use atlas::Float;
use atlas::linalg::Vector3;
use atlas::random::{Key, gaussian};
use atlas::{if_else, lt};

use crate::turbulence::{TurbulenceParams, scale_lengths};

/// One-sided Dryden longitudinal spectrum at spatial frequency `omega`
/// (rad/m), (m/s)² per rad/m: `σ² (2L/π) / (1 + (LΩ)²)`.
pub fn psd_u<T: Float>(omega_radpm: T, sigma_mps: T, scale_m: T) -> T {
    let l_omega = scale_m * omega_radpm;
    sigma_mps * sigma_mps * scale_m * (2.0 / core::f64::consts::PI) / (l_omega * l_omega + 1.0)
}

/// One-sided Dryden lateral or vertical spectrum at spatial frequency
/// `omega` (rad/m), (m/s)² per rad/m:
/// `σ² (L/π) (1 + 3(LΩ)²) / (1 + (LΩ)²)²`.
pub fn psd_vw<T: Float>(omega_radpm: T, sigma_mps: T, scale_m: T) -> T {
    let x2 = scale_m * omega_radpm * (scale_m * omega_radpm);
    let d = x2 + 1.0;
    sigma_mps * sigma_mps * scale_m * (1.0 / core::f64::consts::PI) * (x2 * 3.0 + 1.0) / (d * d)
}

/// The Dryden filter states, each scaled to unit-order variance: one for
/// `u`, two each for `v` and `w`. The default is at rest.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DrydenState<T> {
    /// The longitudinal state.
    pub u: T,
    /// The lateral states.
    pub v: [T; 2],
    /// The vertical states.
    pub w: [T; 2],
}

/// One step's unit normal draws for [`step`]: one for `u`, two each for
/// `v` and `w`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DrydenDraws<T> {
    /// The longitudinal draw.
    pub u: T,
    /// The lateral draws.
    pub v: [T; 2],
    /// The vertical draws.
    pub w: [T; 2],
}

impl DrydenDraws<f64> {
    /// The draws of step `step` of stream `key`: the five normals of
    /// [`gaussian`] with `N = 5` at index `step`, in the order `u`, `v`,
    /// `w`.
    pub fn from_key(key: &Key, step: u64) -> Self {
        let z = gaussian::<5>(key, step);
        Self {
            u: z[0],
            v: [z[1], z[2]],
            w: [z[3], z[4]],
        }
    }
}

/// `β = 1/√3 - 1`: the 2nd-order output is `(√3/2)(z₁ + β z₂)` for the
/// cascade `z₁ = 1/(1 + Ts)`, `z₂ = 1/(1 + Ts) z₁` (scaled), which puts
/// the numerator zero at `1 + √3 T s`.
const BETA: f64 = 0.577_350_269_189_625_8 - 1.0;

/// `√3 / 2`, which makes the 2nd-order output's variance one.
const HALF_ROOT3: f64 = 0.866_025_403_784_438_6;

impl<T: Float> DrydenState<T> {
    /// A state drawn from the stationary distribution, so a run starts in
    /// fully developed turbulence: the `u` state is `N(0, 1)` and each
    /// pair is `N(0, [[2, 1], [1, 1]])`, using every draw in `draws`.
    pub fn stationary(draws: &DrydenDraws<T>) -> Self {
        let pair = |w: [T; 2]| {
            let r = core::f64::consts::FRAC_1_SQRT_2;
            [w[0] * core::f64::consts::SQRT_2, (w[0] + w[1]) * r]
        };
        Self {
            u: draws.u,
            v: pair(draws.v),
            w: pair(draws.w),
        }
    }
}

/// One step of Dryden turbulence: the next state and this step's gust
/// velocity `(u_g, v_g, w_g)`, m/s, along the turbulence axes.
///
/// `airspeed_mps` and `params` are this step's, `dt_s > 0` the step and
/// `draws` independent unit normals. At zero airspeed the turbulence is
/// frozen in place: the state holds and no noise enters. A scale length
/// of zero or less has no correlation: each moving step draws afresh.
///
/// With `h = Δt V / L`, the longitudinal state is the exact
/// first-order step `z ← e^(-h) z + √(1 - e^(-2h)) ξ` and `u_g = σ_u z`.
/// Each 2nd-order pair follows `ż₁ = (-z₁ + η)/T`, `ż₂ = (z₁ - z₂)/T`
/// with stationary covariance `M = [[2, 1], [1, 1]]`: its transition is
/// `e^(-h) [[1, 0], [h, 1]]` and its noise covariance
/// `M - Φ M Φᵀ = [[2P₁, P₂], [P₂, P₃]]`, where `Pₙ = P(n, 2h)` is the
/// regularized lower incomplete gamma function, drawn through its
/// Cholesky factor. The output is `σ (√3/2)(z₁ + β z₂)`, `β = 1/√3 - 1`.
pub fn step<T: Float>(
    state: &DrydenState<T>,
    params: &TurbulenceParams<T>,
    airspeed_mps: T,
    dt_s: T,
    draws: &DrydenDraws<T>,
) -> (DrydenState<T>, Vector3<T>) {
    // A negative airspeed is taken as zero: standing still, the state holds.
    let ds = dt_s * airspeed_mps.max(T::zero());
    let h_u = scale_lengths(ds, params.l_u_m);
    let u = (-h_u).exp() * state.u + root(-(-h_u * 2.0).exp_m1()) * draws.u;
    let (v, v_g) = second_order(state.v, scale_lengths(ds, params.l_v_m), draws.v);
    let (w, w_g) = second_order(state.w, scale_lengths(ds, params.l_w_m), draws.w);
    (
        DrydenState { u, v, w },
        Vector3::new(
            params.sigma_u_mps * u,
            params.sigma_v_mps * v_g,
            params.sigma_w_mps * w_g,
        ),
    )
}

/// One exact step of a 2nd-order pair over `h = Δt/T`, returning the
/// next pair and its unit-variance output.
fn second_order<T: Float>(z: [T; 2], h: T, xi: [T; 2]) -> ([T; 2], T) {
    let g = h * 2.0;
    let (p1, p2, p3) = (gamma_p(1, g), gamma_p(2, g), gamma_p(3, g));
    // At h = 0 (standing still) there is no noise: l11 = 0, and l21 stands
    // in as 0 rather than 0/0.
    let l11 = root(p1 * 2.0);
    let moving = lt(T::zero(), l11);
    let l21 = if_else(moving, p2 / if_else(moving, l11, T::one()), T::zero());
    // P₃ - P₂²/(2P₁) → g³/24 as g → 0: a factor of four of cancellation,
    // never a sign change.
    let l22 = root(p3 - l21 * l21);
    let e = (-h).exp();
    let z1 = e * z[0] + l11 * xi[0];
    let z2 = e * (h * z[0] + z[1]) + l21 * xi[0] + l22 * xi[1];
    ([z1, z2], (z1 + z2 * BETA) * HALF_ROOT3)
}

/// `√x` for `x > 0`, else 0, with a finite derivative at 0 when traced.
fn root<T: Float>(x: T) -> T {
    let positive = lt(T::zero(), x);
    if_else(positive, if_else(positive, x, T::one()).sqrt(), T::zero())
}

/// The regularized lower incomplete gamma function of integer order `n`:
/// `P(n, g) = 1 - e^(-g) Σ_{j<n} g^j/j! = e^(-g) Σ_{j≥n} g^j/j!`.
///
/// Below `g = 1` it sums the second series, whose terms are all positive,
/// so it keeps full relative accuracy as `P → gⁿ/n!`; above, the first
/// form has nothing to cancel.
fn gamma_p<T: Float>(n: u32, g: T) -> T {
    let small = lt(g, T::one());
    let gs = if_else(small, g, T::zero());
    // gⁿ/n!, then the 20 following terms: the first omitted is below
    // 1/21! ≈ 2e-20 of the sum.
    let mut term = T::one();
    for j in 1..=n {
        term = term * gs / f64::from(j);
    }
    let mut series = T::zero();
    for j in n + 1..=n + 21 {
        series += term;
        term = term * gs / f64::from(j);
    }
    let mut head = T::zero();
    let mut power = T::one();
    for j in 0..n {
        head += power;
        power = power * g / f64::from(j + 1);
    }
    if_else(small, (-gs).exp() * series, T::one() - (-g).exp() * head)
}
