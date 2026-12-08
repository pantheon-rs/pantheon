//! von Kármán turbulence: the spectra of MIL-F-8785C §3.7.2 and the
//! rational forming filters that approximate them, discretized exactly.
//!
//! In spatial frequency `Ω` (rad/m), one-sided, so that `∫₀^∞ Φ dΩ = σ²`:
//!
//! - `Φ_u(Ω) = σ_u² (2L_u/π) / (1 + (1.339 L_u Ω)²)^(5/6)`
//! - `Φ_v(Ω) = σ_v² (L_v/π) (1 + (8/3)(1.339 L_v Ω)²) /
//!   (1 + (1.339 L_v Ω)²)^(11/6)`, and `Φ_w` alike.
//!
//! No finite filter has these spectra. The handbook's rational
//! approximations (MIL-HDBK-1797, as in MATLAB's von Kármán blocks), with
//! `x = (L/V) s`, are
//!
//! - `H_u = σ_u √(2L_u/πV) (1 + 0.25x) / (1 + 1.357x + 0.1987x²)`
//! - `H_v = σ_v √(L_v/πV) (1 + 2.7478x + 0.3398x²) /
//!   (1 + 2.9958x + 1.9754x² + 0.1539x³)`, and `H_w` alike.
//!
//! They follow the spectra within 4 % up to `LΩ = 10` and roll off as
//! `Ω⁻²` beyond, so their variances are `0.969 σ_u²` and `0.962 σ_v²`.
//! Their poles are real and distinct, so each is a sum of first-order
//! lags driven by the same white noise ([`U_POLES`], [`U_RESIDUES`],
//! [`VW_POLES`], [`VW_RESIDUES`]); [`step`] advances the lags exactly over
//! a step, drawing their correlated increments through a Cholesky factor.
//!
//! ```
//! use atlas::random::Key;
//! use vulcan::turbulence::{Severity, Spectrum, mil_spec_params};
//! use vulcan::von_karman::{VonKarmanDraws, VonKarmanState, step};
//!
//! let params = mil_spec_params(3_000.0, Severity::Moderate.wind_20ft_mps(),
//!     Severity::Moderate.exceedance(), Spectrum::VonKarman);
//! let key = Key::from_ids(&[1, Key::id("von karman")]);
//! let mut state = VonKarmanState::stationary(&VonKarmanDraws::from_key(&key, 0));
//! for k in 1..500 {
//!     let (next, v_gust_mps) = step(&state, &params, 150.0, 0.01, &VonKarmanDraws::from_key(&key, k));
//!     state = next;
//!     assert!(v_gust_mps.norm() < 20.0);
//! }
//! ```

use atlas::linalg::Vector3;
use atlas::random::{Key, gaussian};
use atlas::{Float, if_else, lt};

use crate::turbulence::{TurbulenceParams, scale_lengths};

/// The von Kármán spectral constant `a = 1.339`, from
/// `Γ(1/3) / (√π Γ(5/6))`, which makes the spectra integrate to `σ²`.
pub const SPECTRAL_CONSTANT: f64 = 1.339;

/// One-sided von Kármán longitudinal spectrum at spatial frequency
/// `omega` (rad/m), (m/s)² per rad/m:
/// `σ² (2L/π) / (1 + (aLΩ)²)^(5/6)`.
pub fn psd_u<T: Float>(omega_radpm: T, sigma_mps: T, scale_m: T) -> T {
    let x = scale_m * omega_radpm * SPECTRAL_CONSTANT;
    sigma_mps * sigma_mps * scale_m * (2.0 / core::f64::consts::PI)
        / (x * x + 1.0).powf(T::from(5.0 / 6.0))
}

/// One-sided von Kármán lateral or vertical spectrum at spatial frequency
/// `omega` (rad/m), (m/s)² per rad/m:
/// `σ² (L/π) (1 + (8/3)(aLΩ)²) / (1 + (aLΩ)²)^(11/6)`.
pub fn psd_vw<T: Float>(omega_radpm: T, sigma_mps: T, scale_m: T) -> T {
    let x = scale_m * omega_radpm * SPECTRAL_CONSTANT;
    let x2 = x * x;
    sigma_mps * sigma_mps * scale_m * (1.0 / core::f64::consts::PI) * (x2 * (8.0 / 3.0) + 1.0)
        / (x2 + 1.0).powf(T::from(11.0 / 6.0))
}

/// The poles `pᵢ` of the longitudinal filter, in units of `V/L`: the
/// roots of `1 + 1.357x + 0.1987x²` are `x = -pᵢ`.
pub const U_POLES: [f64; 2] = [0.840_315_426_911_958_2, 5.989_075_614_859_557];

/// The residues `ρᵢ` of the longitudinal filter:
/// `(1 + 0.25x) / (1 + 1.357x + 0.1987x²) = Σ ρᵢ / (x + pᵢ)`.
pub const U_RESIDUES: [f64; 2] = [0.772_117_164_326_407_2, 0.486_060_993_700_769_66];

/// The poles of the lateral and vertical filter, in units of `V/L`: the
/// roots of `1 + 2.9958x + 1.9754x² + 0.1539x³`.
pub const VW_POLES: [f64; 3] = [
    0.480_106_213_193_209_45,
    1.214_821_158_639_552_5,
    11.140_680_165_529_16,
];

/// The residues of the lateral and vertical filter:
/// `(1 + 2.7478x + 0.3398x²) / (1 + 2.9958x + 1.9754x² + 0.1539x³) =
/// Σ ρᵢ / (x + pᵢ)`.
pub const VW_RESIDUES: [f64; 3] = [
    -0.199_856_858_206_801_7,
    1.636_408_844_637_572,
    0.771_375_239_040_314_8,
];

/// The von Kármán filter states, the first-order lags of each axis in
/// units where lag `i` has stationary covariance `2 / (pᵢ + pⱼ)` with lag
/// `j`. The default is at rest.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VonKarmanState<T> {
    /// The longitudinal lags.
    pub u: [T; 2],
    /// The lateral lags.
    pub v: [T; 3],
    /// The vertical lags.
    pub w: [T; 3],
}

/// One step's unit normal draws for [`step`]: one per lag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VonKarmanDraws<T> {
    /// The longitudinal draws.
    pub u: [T; 2],
    /// The lateral draws.
    pub v: [T; 3],
    /// The vertical draws.
    pub w: [T; 3],
}

impl VonKarmanDraws<f64> {
    /// The draws of step `step` of stream `key`: the eight normals of
    /// [`gaussian`] with `N = 8` at index `step`, in the order `u`, `v`,
    /// `w`.
    pub fn from_key(key: &Key, step: u64) -> Self {
        let z = gaussian::<8>(key, step);
        Self {
            u: [z[0], z[1]],
            v: [z[2], z[3], z[4]],
            w: [z[5], z[6], z[7]],
        }
    }
}

impl<T: Float> VonKarmanState<T> {
    /// A state drawn from the stationary distribution, so a run starts in
    /// fully developed turbulence: each axis's lags are
    /// `N(0, [2 / (pᵢ + pⱼ)])`, using every draw in `draws`.
    pub fn stationary(draws: &VonKarmanDraws<T>) -> Self {
        Self {
            u: correlate(
                &cholesky(&covariance(&U_POLES, |s| T::from(2.0 / s))),
                &draws.u,
            ),
            v: correlate(
                &cholesky(&covariance(&VW_POLES, |s| T::from(2.0 / s))),
                &draws.v,
            ),
            w: correlate(
                &cholesky(&covariance(&VW_POLES, |s| T::from(2.0 / s))),
                &draws.w,
            ),
        }
    }
}

/// One step of von Kármán turbulence: the next state and this step's gust
/// velocity `(u_g, v_g, w_g)`, m/s, along the turbulence axes.
///
/// `airspeed_mps` and `params` are this step's, `dt_s > 0` the step and
/// `draws` independent unit normals. At zero airspeed the state holds;
/// a scale length of zero or less has no correlation, so each moving
/// step draws afresh.
///
/// With `h = Δt V / L`, lag `i` decays by `e^(-pᵢ h)` and gains a normal
/// increment of covariance `Qᵢⱼ = 2 (1 - e^(-(pᵢ + pⱼ) h)) / (pᵢ + pⱼ)`
/// with the other lags, the exact discretization of `żᵢ = -pᵢ zᵢ + √2 η`
/// in time units of `L/V`, with `η` unit white noise. The gust is `σ Σ ρᵢ zᵢ` for `u` and
/// `σ Σ ρᵢ zᵢ / √2` for `v` and `w`, which matches `|H|²`.
pub fn step<T: Float>(
    state: &VonKarmanState<T>,
    params: &TurbulenceParams<T>,
    airspeed_mps: T,
    dt_s: T,
    draws: &VonKarmanDraws<T>,
) -> (VonKarmanState<T>, Vector3<T>) {
    // A negative airspeed is taken as zero: standing still, the state holds.
    let ds = dt_s * airspeed_mps.max(T::zero());
    let (u, u_g) = lags_step(
        &state.u,
        &U_POLES,
        &U_RESIDUES,
        scale_lengths(ds, params.l_u_m),
        &draws.u,
    );
    let (v, v_g) = lags_step(
        &state.v,
        &VW_POLES,
        &VW_RESIDUES,
        scale_lengths(ds, params.l_v_m),
        &draws.v,
    );
    let (w, w_g) = lags_step(
        &state.w,
        &VW_POLES,
        &VW_RESIDUES,
        scale_lengths(ds, params.l_w_m),
        &draws.w,
    );
    let r = core::f64::consts::FRAC_1_SQRT_2;
    (
        VonKarmanState { u, v, w },
        Vector3::new(
            params.sigma_u_mps * u_g,
            params.sigma_v_mps * v_g * r,
            params.sigma_w_mps * w_g * r,
        ),
    )
}

/// One exact step of parallel lags over `h`: the next lags and
/// `Σ ρᵢ zᵢ`.
fn lags_step<T: Float, const N: usize>(
    z: &[T; N],
    poles: &[f64; N],
    residues: &[f64; N],
    h: T,
    xi: &[T; N],
) -> ([T; N], T) {
    let q = covariance(poles, |s| (-(-h * s).exp_m1()) * 2.0 / s);
    let mut next = correlate(&cholesky(&q), xi);
    for ((n, &zi), &p) in next.iter_mut().zip(z).zip(poles) {
        *n += (-h * p).exp() * zi;
    }
    let out = next
        .iter()
        .zip(residues)
        .fold(T::zero(), |acc, (&zi, &r)| acc + zi * r);
    (next, out)
}

/// The symmetric matrix `[f(pᵢ + pⱼ)]`.
fn covariance<T: Float, const N: usize>(poles: &[f64; N], f: impl Fn(f64) -> T) -> [[T; N]; N] {
    let mut m = [[T::zero(); N]; N];
    for (row, &pi) in m.iter_mut().zip(poles) {
        for (cell, &pj) in row.iter_mut().zip(poles) {
            *cell = f(pi + pj);
        }
    }
    m
}

/// The lower Cholesky factor of a symmetric positive semidefinite `q`.
///
/// For short steps the increments are nearly collinear and a pivot can
/// round to zero or below; it is then taken as zero, with stand-ins that
/// keep every arm finite, which loses only a component of order rounding.
fn cholesky<T: Float, const N: usize>(q: &[[T; N]; N]) -> [[T; N]; N] {
    let mut l = [[T::zero(); N]; N];
    for j in 0..N {
        let d = (0..j).fold(q[j][j], |d, k| d - l[j][k] * l[j][k]);
        let positive = lt(T::zero(), d);
        let pivot = if_else(positive, d, T::one()).sqrt();
        l[j][j] = if_else(positive, pivot, T::zero());
        for i in j + 1..N {
            let s = (0..j).fold(q[i][j], |s, k| s - l[i][k] * l[j][k]);
            l[i][j] = if_else(positive, s / pivot, T::zero());
        }
    }
    l
}

/// `L ξ` for a lower-triangular `L`.
fn correlate<T: Float, const N: usize>(l: &[[T; N]; N], xi: &[T; N]) -> [T; N] {
    core::array::from_fn(|i| (0..=i).fold(T::zero(), |acc, k| acc + l[i][k] * xi[k]))
}
