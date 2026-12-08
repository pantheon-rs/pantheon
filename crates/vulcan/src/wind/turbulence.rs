//! Turbulence intensities and scale lengths from MIL-F-8785C, the gust
//! angular rates, and the discrete 1-cosine gust.
//!
//! The continuous models, [`dryden`](crate::dryden) and
//! [`von_karman`](crate::von_karman), shape white noise into gust
//! velocities with the spectra of MIL-F-8785C §3.7.2 and need, at each
//! height, the RMS intensities `σ` and scale lengths `L` of
//! [`TurbulenceParams`]. [`mil_spec_params`] gives them for a height
//! above ground, the wind at 20 ft and a probability of exceedance:
//!
//! - Low altitude, below 1000 ft (§3.7.2.3): `L_w = h`,
//!   `L_u = L_v = h / (0.177 + 0.000823 h)^1.2` with `h` in ft,
//!   `σ_w = 0.1 W₂₀` and `σ_u = σ_v = σ_w / (0.177 + 0.000823 h)^0.4`.
//!   The axes are the mean wind's: `u` along it, `w` vertical.
//! - Medium and high altitude, from 2000 ft (§3.7.2.1): isotropic, with
//!   `L = 1750 ft` for the Dryden form and `2500 ft` for the von Kármán
//!   form, and `σ` from the probability-of-exceedance curves of
//!   Figure 7. The axes are the body's.
//! - Between 1000 and 2000 ft, `σ` and `L` go linearly from the first to
//!   the second.
//!
//! Heights below 10 ft are taken as 10 ft. The gusts come out along the
//! model's axes; rotating them into body axes is the caller's.
//!
//! ```
//! use vulcan::turbulence::{Severity, Spectrum, mil_spec_params};
//!
//! // Moderate turbulence 100 m above the ground.
//! let p = mil_spec_params(100.0, Severity::Moderate.wind_20ft_mps(),
//!     Severity::Moderate.exceedance(), Spectrum::Dryden);
//! // σ_w is a tenth of the 30 kt wind at 20 ft.
//! assert!((p.sigma_w_mps - 1.543).abs() < 1e-3);
//! assert!((p.l_w_m - 100.0).abs() < 1e-9);
//! ```

use atlas::linalg::Vector3;
use atlas::{Float, and, if_else, lt, select};

use crate::units::{M_PER_FT, MPS_PER_KT};

/// The RMS intensities and scale lengths of continuous turbulence along
/// its three axes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TurbulenceParams<T> {
    /// Longitudinal RMS intensity `σ_u`, m/s.
    pub sigma_u_mps: T,
    /// Lateral RMS intensity `σ_v`, m/s.
    pub sigma_v_mps: T,
    /// Vertical RMS intensity `σ_w`, m/s.
    pub sigma_w_mps: T,
    /// Longitudinal scale length `L_u`, m.
    pub l_u_m: T,
    /// Lateral scale length `L_v`, m.
    pub l_v_m: T,
    /// Vertical scale length `L_w`, m.
    pub l_w_m: T,
}

/// Which spectral form the parameters are for: it sets the scale length
/// at medium and high altitude.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Spectrum {
    /// The Dryden form, with `L = 1750 ft` from 2000 ft up.
    Dryden,
    /// The von Kármán form, with `L = 2500 ft` from 2000 ft up.
    VonKarman,
}

impl Spectrum {
    /// The scale length at medium and high altitude, m.
    pub const fn high_altitude_scale_m(self) -> f64 {
        match self {
            Self::Dryden => 1_750.0 * M_PER_FT,
            Self::VonKarman => 2_500.0 * M_PER_FT,
        }
    }
}

/// A probability-of-exceedance curve of MIL-F-8785C Figure 7: the chance
/// that the medium- and high-altitude intensity exceeds the curve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exceedance {
    /// 2 × 10⁻¹.
    OneIn5,
    /// 10⁻¹.
    OneIn10,
    /// 10⁻²: light turbulence.
    OneIn100,
    /// 10⁻³: moderate turbulence.
    OneIn1000,
    /// 10⁻⁴.
    OneIn10k,
    /// 10⁻⁵: severe turbulence.
    OneIn100k,
    /// 10⁻⁶.
    OneInMillion,
}

impl Exceedance {
    /// The probability of exceeding the curve.
    pub const fn probability(self) -> f64 {
        match self {
            Self::OneIn5 => 0.2,
            Self::OneIn10 => 1e-1,
            Self::OneIn100 => 1e-2,
            Self::OneIn1000 => 1e-3,
            Self::OneIn10k => 1e-4,
            Self::OneIn100k => 1e-5,
            Self::OneInMillion => 1e-6,
        }
    }

    /// The curve's intensities, ft/s, at [`EXCEEDANCE_ALTITUDES_FT`].
    const fn sigmas_fps(self) -> &'static [f64; 12] {
        &EXCEEDANCE_SIGMAS_FPS[match self {
            Self::OneIn5 => 0,
            Self::OneIn10 => 1,
            Self::OneIn100 => 2,
            Self::OneIn1000 => 3,
            Self::OneIn10k => 4,
            Self::OneIn100k => 5,
            Self::OneInMillion => 6,
        }]
    }
}

/// The severities of MIL-F-8785C §3.7.2: a wind at 20 ft for low
/// altitude and an exceedance curve for medium and high altitude.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Severity {
    /// 15 kt at 20 ft; [`Exceedance::OneIn100`].
    Light,
    /// 30 kt at 20 ft; [`Exceedance::OneIn1000`].
    Moderate,
    /// 45 kt at 20 ft; [`Exceedance::OneIn100k`].
    Severe,
}

impl Severity {
    /// The wind speed at 20 ft, `W₂₀`, m/s.
    pub const fn wind_20ft_mps(self) -> f64 {
        let kt = match self {
            Self::Light => 15.0,
            Self::Moderate => 30.0,
            Self::Severe => 45.0,
        };
        kt * MPS_PER_KT
    }

    /// The probability-of-exceedance curve.
    pub const fn exceedance(self) -> Exceedance {
        match self {
            Self::Light => Exceedance::OneIn100,
            Self::Moderate => Exceedance::OneIn1000,
            Self::Severe => Exceedance::OneIn100k,
        }
    }
}

/// The altitudes, ft, of the curves of MIL-F-8785C Figure 7, as
/// tabulated by `JSBSim` (`FGWinds`, after the figure on p. 49).
pub const EXCEEDANCE_ALTITUDES_FT: [f64; 12] = [
    500.0, 1_750.0, 3_750.0, 7_500.0, 15_000.0, 25_000.0, 35_000.0, 45_000.0, 55_000.0, 65_000.0,
    75_000.0, 80_000.0,
];

/// The RMS intensities, ft/s, of MIL-F-8785C Figure 7 at
/// [`EXCEEDANCE_ALTITUDES_FT`], one row per [`Exceedance`] from 2 × 10⁻¹
/// to 10⁻⁶.
const EXCEEDANCE_SIGMAS_FPS: [[f64; 12]; 7] = [
    [3.2, 2.2, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [4.2, 3.6, 3.3, 1.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [6.6, 6.9, 7.4, 6.7, 4.6, 2.7, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0],
    [8.6, 9.6, 10.6, 10.1, 8.0, 6.6, 5.0, 4.2, 2.7, 0.0, 0.0, 0.0],
    [
        11.8, 13.0, 16.0, 15.1, 11.6, 9.7, 8.1, 8.2, 7.9, 4.9, 3.2, 2.1,
    ],
    [
        15.6, 17.6, 23.0, 23.6, 22.1, 20.0, 16.0, 15.1, 12.1, 7.9, 6.2, 5.1,
    ],
    [
        18.7, 21.5, 28.4, 30.2, 30.7, 31.0, 25.2, 23.1, 17.5, 10.7, 8.4, 7.2,
    ],
];

/// The medium- and high-altitude RMS intensity, m/s, at `alt_m` on the
/// curve `exceedance`: MIL-F-8785C Figure 7, linear between its
/// altitudes and held beyond them.
pub fn exceedance_sigma_mps<T: Float>(alt_m: T, exceedance: Exceedance) -> T {
    let table = exceedance.sigmas_fps();
    let first = EXCEEDANCE_ALTITUDES_FT[0];
    let last = EXCEEDANCE_ALTITUDES_FT[11];
    let h = alt_m / M_PER_FT;
    let h = if_else(lt(h, T::from(first)), T::from(first), h);
    let h = if_else(lt(T::from(last), h), T::from(last), h);
    let below: [T; 11] = core::array::from_fn(|i| lt(h, T::from(EXCEEDANCE_ALTITUDES_FT[i + 1])));
    let segment: [T; 11] = core::array::from_fn(|i| {
        let (h0, h1) = (EXCEEDANCE_ALTITUDES_FT[i], EXCEEDANCE_ALTITUDES_FT[i + 1]);
        (h - h0) * ((table[i + 1] - table[i]) / (h1 - h0)) + table[i]
    });
    select(below, segment, T::from(table[11])) * M_PER_FT
}

/// The MIL-F-8785C intensities and scale lengths at `alt_agl_m`.
///
/// The height is above the ground. `wind_20ft_mps` sets the low-altitude
/// intensities and the curve `exceedance` the medium- and high-altitude
/// ones; `spectrum` sets the high-altitude scale length. The three regimes
/// are in the [module docs](self).
pub fn mil_spec_params<T: Float>(
    alt_agl_m: T,
    wind_20ft_mps: T,
    exceedance: Exceedance,
    spectrum: Spectrum,
) -> TurbulenceParams<T> {
    let h_ft = alt_agl_m / M_PER_FT;
    let h_ft = if_else(lt(h_ft, T::from(10.0)), T::from(10.0), h_ft);
    // Low altitude, valid up to 1000 ft, where k = 1.
    let h_low = if_else(lt(h_ft, T::from(1_000.0)), h_ft, T::from(1_000.0));
    let k = h_low * 0.000_823 + 0.177;
    let sigma_w_low = wind_20ft_mps * 0.1;
    let sigma_uv_low = sigma_w_low / k.powf(T::from(0.4));
    let l_uv_low_m = h_low / k.powf(T::from(1.2)) * M_PER_FT;
    let l_w_low_m = h_low * M_PER_FT;
    // Medium and high altitude, from 2000 ft.
    let h_high = if_else(lt(h_ft, T::from(2_000.0)), T::from(2_000.0), h_ft);
    let sigma_high = exceedance_sigma_mps(h_high * M_PER_FT, exceedance);
    let l_high_m = T::from(spectrum.high_altitude_scale_m());
    // f = 0 up to 1000 ft, 1 from 2000 ft, linear between.
    let f = (h_ft - 1_000.0) / 1_000.0;
    let f = if_else(lt(f, T::zero()), T::zero(), f);
    let f = if_else(lt(T::one(), f), T::one(), f);
    let blend = |low: T, high: T| low + (high - low) * f;
    TurbulenceParams {
        sigma_u_mps: blend(sigma_uv_low, sigma_high),
        sigma_v_mps: blend(sigma_uv_low, sigma_high),
        sigma_w_mps: blend(sigma_w_low, sigma_high),
        l_u_m: blend(l_uv_low_m, l_high_m),
        l_v_m: blend(l_uv_low_m, l_high_m),
        l_w_m: blend(l_w_low_m, l_high_m),
    }
}

/// The state of the gust angular rates: the roll gust and the lags of the
/// vertical and lateral gusts that the pitch and yaw gusts difference.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GustRateState<T> {
    /// The roll gust `p_g`, rad/s.
    pub p_radps: T,
    /// The vertical gust through the pitch lag, m/s.
    pub w_lag_mps: T,
    /// The lateral gust through the yaw lag, m/s.
    pub v_lag_mps: T,
}

/// One step of the gust angular rates of MIL-F-8785C §3.7.2.2, for a
/// wingspan `wingspan_m` at airspeed `airspeed_mps`.
///
/// `v_gust_mps` is this step's linear gust from either continuous model,
/// and `draw` a unit normal for the roll gust. Returns the next state and
/// `(p_g, q_g, r_g)`, rad/s:
///
/// - `p_g` has the spectrum
///   `Φ_p(Ω) = (σ_w² / L_w) · 0.8 (π L_w / 4b)^(1/3) / (1 + (4bΩ/π)²)`:
///   a first-order process of time constant `τ_p = 4b / (πV)`,
///   discretized exactly, with variance
///   `σ_p² = σ_w² · 0.1 π² (π / 4b)^(1/3) / (b L_w^(2/3))`.
/// - `q_g = (s/V) / (1 + τ_q s) · w_g` with `τ_q = 4b / (πV)`, and
///   `r_g = -(s/V) / (1 + τ_r s) · v_g` with `τ_r = 3b / (πV)`: the gust
///   gradients along the wing and fuselage, in the `+q, -r` sign
///   convention. The lags hold the gust over each step, so steps should be
///   short against `τ_q` and `τ_r`.
///
/// A wingspan or `L_w` of zero or less gives zero rates and holds the
/// state.
pub fn gust_rates_step<T: Float>(
    state: &GustRateState<T>,
    params: &TurbulenceParams<T>,
    wingspan_m: T,
    airspeed_mps: T,
    dt_s: T,
    v_gust_mps: &Vector3<T>,
    draw: T,
) -> (GustRateState<T>, Vector3<T>) {
    let pi = core::f64::consts::PI;
    // A wingspan or vertical scale length of zero or less defines no gust
    // gradient: the rates are zero and the state holds. Stand-ins keep the
    // unused arm finite.
    let valid = and(lt(T::zero(), wingspan_m), lt(T::zero(), params.l_w_m));
    let b = if_else(valid, wingspan_m, T::one());
    let l_w = if_else(valid, params.l_w_m, T::one());
    // Written with the rates 1/τ = πV/(4b), πV/(3b) rather than τ, so a
    // standing aircraft (V = 0, τ infinite) holds its state instead of
    // dividing by zero; q and r are (gust − lag)/(τV), and τV is 4b/π or
    // 3b/π whatever the speed. A negative airspeed is taken as zero.
    let speed = airspeed_mps.max(T::zero());
    let rate_p = speed * pi / (b * 4.0);
    let rate_r = speed * pi / (b * 3.0);
    let sigma_p = params.sigma_w_mps
        * pi
        * (T::from(0.1) * (T::from(pi / 4.0) / b).cbrt() / (b * l_w.cbrt().powi(2))).sqrt();
    let phi_p = (-dt_s * rate_p).exp();
    let p = phi_p * state.p_radps + sigma_p * (-(-dt_s * rate_p * 2.0).exp_m1()).sqrt() * draw;
    // Pitch: the lag of w_g, with τ_q = τ_p; its rate is (w - lag) / τ.
    let w_lag = state.w_lag_mps + (v_gust_mps.z - state.w_lag_mps) * -(-dt_s * rate_p).exp_m1();
    let q = (v_gust_mps.z - w_lag) * pi / (b * 4.0);
    let v_lag = state.v_lag_mps + (v_gust_mps.y - state.v_lag_mps) * -(-dt_s * rate_r).exp_m1();
    let r = -(v_gust_mps.y - v_lag) * pi / (b * 3.0);
    let zero = T::zero();
    (
        GustRateState {
            p_radps: if_else(valid, p, state.p_radps),
            w_lag_mps: if_else(valid, w_lag, state.w_lag_mps),
            v_lag_mps: if_else(valid, v_lag, state.v_lag_mps),
        },
        Vector3::new(
            if_else(valid, p, zero),
            if_else(valid, q, zero),
            if_else(valid, r, zero),
        ),
    )
}

/// The steps past which a filter state has fully decorrelated: `e^(-h)`
/// for the slowest von Kármán pole (0.48) is below `1e-150` here.
const MAX_SCALE_LENGTHS: f64 = 745.0;

/// The path `path_m` flown in one step, in scale lengths `scale_m`: the
/// `h` of the exact discrete turbulence steps.
///
/// A scale length of zero or less has no correlation, so a moving step
/// decorrelates fully and a standing one holds. `h` is capped at
/// [`MAX_SCALE_LENGTHS`], which keeps a vanishing scale length finite and
/// changes no real step by more than rounding.
pub(crate) fn scale_lengths<T: Float>(path_m: T, scale_m: T) -> T {
    let valid = lt(T::zero(), scale_m);
    let moving = lt(T::zero(), path_m);
    let cap = T::from(MAX_SCALE_LENGTHS);
    let h = path_m / if_else(valid, scale_m, T::one());
    if_else(valid, h, if_else(moving, cap, T::zero())).min(cap)
}

/// The discrete gust of MIL-F-8785C §3.7.4, m/s, a distance `x_m` into
/// it: zero before, `(V_m / 2)(1 - cos(π x / d_m))` over the gust length
/// `length_m`, then held at the amplitude `amplitude_mps`.
///
/// A length of zero or less is a sharp-edged gust: a step to the
/// amplitude past `x = 0`.
pub fn discrete_gust_mps<T: Float>(x_m: T, amplitude_mps: T, length_m: T) -> T {
    let before = lt(x_m, T::zero());
    let after = lt(length_m, x_m);
    // Stand in a unit length for a sharp edge, so the ramp stays finite.
    let length = if_else(lt(T::zero(), length_m), length_m, T::one());
    let ramp = (T::one() - (x_m / length * core::f64::consts::PI).cos()) * amplitude_mps * 0.5;
    if_else(before, T::zero(), if_else(after, amplitude_mps, ramp))
}
