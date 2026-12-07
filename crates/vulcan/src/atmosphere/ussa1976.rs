//! The U.S. Standard Atmosphere, 1976 (NOAA-S/T 76-1562; NASA TM-X-74335),
//! from -5 to 1000 km geometric altitude, written once over [`Float`].
//!
//! - **To 86 km** the standard's own closed forms: seven geopotential
//!   layers of linear molecular-scale temperature `T_M`, with pressure
//!   exponential (isothermal layers) or a power law (the others), and
//!   density `ρ = P M₀ / (R* T_M)`. Kinetic temperature is `T_M · M/M₀`,
//!   where the molecular-weight ratio of the standard's Table 8 departs
//!   from 1 above 80 km. These reproduce the published tables to their
//!   printed digits.
//! - **Above 86 km** kinetic temperature is the standard's four analytic
//!   segments (eqs. 25-31). Pressure and density, which the standard
//!   obtains by integrating the diffusion of each species, are
//!   interpolated in `ln` between 25 tabulated knots by cubic Hermite
//!   polynomials with tabulated slopes (S. Pietrobon, as coded in PDAS
//!   `atmos76.f90`, public domain). The interpolant is smooth and holds
//!   the five digits PDAS tabulates every 5 km between the knots.
//!
//! Outside -5 to 1000 km the thermodynamic properties hold their values
//! at the nearer end; gravity follows the inverse square everywhere.
//!
//! The layer is chosen with [`select`] and every arm is evaluated at an
//! altitude clamped into its own layer, so all arms stay finite and the
//! trace has finite derivatives on both sides of every boundary.
//!
//! Altitudes are geometric, in meters; [`geopotential_altitude_m`] and
//! [`geometric_altitude_m`] convert. Speed of sound is `sqrt(γ P / ρ)`,
//! which is the standard's `sqrt(γ R* T_M / M₀)` to 86 km. The standard
//! defines speed of sound only to 86 km: above it, where the air is no
//! longer a well-mixed gas with `γ = 1.4` and sound hardly propagates,
//! the value (and a Mach number from it) is nominal, kept only so the
//! function is continuous and defined over the whole range.
//!
//! ```
//! use vulcan::atmosphere::ussa1976;
//!
//! // The standard's Table I at 86 km: 186.87 K, 3.7338e-1 Pa, 6.958e-6 kg/m³.
//! let s = ussa1976::state(86_000.0);
//! assert!((s.temperature_k - 186.87).abs() < 5e-3);
//! assert!((s.pressure_pa - 3.733_8e-1).abs() < 5e-5);
//! assert!((s.density_kgpm3 - 6.958e-6).abs() < 5e-10);
//! ```

use atlas::{Float, clamp, if_else, lt, select};

use super::{AtmosphereState, sutherland_viscosity_pas};

use crate::constants::atmosphere::{
    EARTH_RADIUS_M, GAMMA, GAS_CONSTANT_JPMOLK, MOLAR_MASS_KGPMOL, P0_PA, RHO0_KGPM3,
};
use crate::constants::physics::G0_MPS2;

/// The lowest altitude the standard defines, in m.
pub const MIN_ALTITUDE_M: f64 = -5_000.0;
/// The highest altitude the standard defines, in m.
pub const MAX_ALTITUDE_M: f64 = 1_000_000.0;
/// `g₀ M₀ / R*`, the hydrostatic constant, in K/m.
const HYDROSTATIC_KPM: f64 = G0_MPS2 * MOLAR_MASS_KGPMOL / GAS_CONSTANT_JPMOLK;

/// Geopotential altitude at the base of each layer to 86 km, in m'.
const LAYER_BASE_M: [f64; 8] = [
    0.0, 11_000.0, 20_000.0, 32_000.0, 47_000.0, 51_000.0, 71_000.0, 84_852.0,
];
/// Molecular-scale temperature gradient in each layer, in K/m'.
const LAYER_GRADIENT_KPM: [f64; 7] = [-0.0065, 0.0, 0.001, 0.0028, 0.0, -0.0028, -0.002];
/// Molecular-scale temperature at the base of each layer, in K.
const LAYER_BASE_TEMPERATURE_K: [f64; 7] = [288.15, 216.65, 216.65, 228.65, 270.65, 270.65, 214.65];
/// Pressure at the base of each layer, in Pa, carried up from `P₀` with
/// the layer formulas (the standard's Table 4 to its digits).
const LAYER_BASE_PRESSURE_PA: [f64; 7] = [
    101_325.0,
    22_632.063_973_462_926,
    5_474.888_669_677_778,
    868.018_684_755_228_8,
    110.906_305_554_966_05,
    66.938_873_118_687_37,
    3.956_420_428_040_732_7,
];

/// The geometric altitudes of [`WEIGHT_RATIO`], in m.
const WEIGHT_RATIO_Z_M: [f64; 13] = [
    80_000.0, 80_500.0, 81_000.0, 81_500.0, 82_000.0, 82_500.0, 83_000.0, 83_500.0, 84_000.0,
    84_500.0, 85_000.0, 85_500.0, 86_000.0,
];
/// Molecular-weight ratio `M / M₀` at [`WEIGHT_RATIO_Z_M`] (the
/// standard's Table 8); 1 below 80 km.
const WEIGHT_RATIO: [f64; 13] = [
    1.0, 0.999_996, 0.999_989, 0.999_971, 0.999_941, 0.999_909, 0.999_870, 0.999_829, 0.999_786,
    0.999_741, 0.999_694, 0.999_641, 0.999_579,
];

/// Knots above 86 km: geometric altitude, km.
const UPPER_Z_KM: [f64; 25] = [
    86.0, 93.0, 100.0, 107.0, 114.0, 121.0, 128.0, 135.0, 142.0, 150.0, 160.0, 170.0, 180.0, 190.0,
    200.0, 220.0, 260.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0, 900.0, 1000.0,
];
/// `ln(P / P₀)` at the knots, of the standard's tabulated pressures,
/// to full precision. At 86 km it is the value of the layers below,
/// which the table prints as 3.6850e-6, so the two sides meet.
const UPPER_LN_DELTA: [f64; 25] = [
    -12.511_237_447_909_815,
    -13.751_597_232_220_622,
    -14.967_745_166_885_795,
    -16.058_789_545_060_91,
    -16.941_533_765_817_86,
    -17.583_649_693_063_844,
    -18.084_422_816_007_9,
    -18.500_319_366_612_583,
    -18.860_116_371_631_683,
    -19.223_017_985_750_676,
    -19.624_753_553_278_634,
    -19.984_524_068_828_073,
    -20.313_012_212_106_45,
    -20.617_285_513_409_18,
    -20.902_057_630_690_12,
    -21.426_584_572_827_853,
    -22.351_173_265_664_173,
    -23.170_217_959_471_646,
    -24.968_805_451_170_137,
    -26.537_756_433_587_035,
    -27.841_051_028_097_375,
    -28.786_489_511_194_87,
    -29.414_038_905_219_847,
    -29.863_054_552_971_65,
    -30.232_618_897_716_76,
];
/// `ln(ρ / ρ₀)` at the knots, of the standard's tabulated densities, to
/// full precision. At 86 km it is the value of the layers below, which
/// the table prints as 5.680e-6.
const UPPER_LN_SIGMA: [f64; 25] = [
    -12.078_576_764_197_644,
    -13.325_704_301_422_359,
    -14.597_488_952_230_835,
    -15.824_680_046_658_779,
    -17.019_251_495_248_206,
    -17.941_965_174_104_61,
    -18.652_360_626_288_86,
    -19.227_892_880_800_283,
    -19.714_943_019_625_764,
    -20.196_173_240_716_547,
    -20.716_290_223_209_985,
    -21.172_682_832_583_757,
    -21.581_287_660_696_592,
    -21.953_240_443_811_35,
    -22.296_371_820_133_12,
    -22.916_100_065_981_336,
    -23.974_923_151_338_99,
    -24.881_189_380_811_38,
    -26.803_343_042_410_997,
    -28.485_041_522_076_58,
    -30.008_437_519_545_6,
    -31.317_503_445_442_764,
    -32.311_777_288_873_24,
    -32.991_001_142_868_69,
    -33.471_654_773_333_945,
];
/// `d ln δ / dz` at the knots, per km (Pietrobon).
const UPPER_DLN_DELTA: [f64; 25] = [
    -0.174_061, -0.177_924, -0.167_029, -0.142_755, -0.107_859, -0.079_322, -0.064_664, -0.054_879,
    -0.04826, -0.042_767, -0.037_854, -0.03427, -0.031_543, -0.029_384, -0.027_632, -0.02498,
    -0.021_559, -0.019_557, -0.016_735, -0.01453, -0.011_314, -0.007_677, -0.005_169, -0.003_944,
    -0.003_612,
];
/// `d ln σ / dz` at the knots, per km (Pietrobon).
const UPPER_DLN_SIGMA: [f64; 25] = [
    -0.172_421, -0.182_258, -0.17809, -0.176_372, -0.154_322, -0.11375, -0.090_582, -0.075_033,
    -0.064_679, -0.056_067, -0.048_461, -0.043_042, -0.038_869, -0.035_648, -0.033_063, -0.029_164,
    -0.02422, -0.021_336, -0.017_686, -0.016_035, -0.014_327, -0.011_631, -0.008_248, -0.00558,
    -0.004_227,
];

// The piecewise functions below evaluate every piece and pick one with
// `select`, so they are traceable. Each piece is built here, at compile
// time, and the pieces are walked with `map`: no index is taken at run
// time, so a flight build keeps no bounds check.

/// One layer below 86 km.
#[derive(Clone, Copy)]
struct Layer {
    /// Geopotential altitude of the base, in m'.
    base_m: f64,
    /// Geopotential altitude of the top, in m'.
    top_m: f64,
    /// Molecular-scale temperature at the base, in K.
    base_temperature_k: f64,
    /// Pressure at the base, in Pa.
    base_pressure_pa: f64,
    /// Molecular-scale temperature gradient, in K/m'.
    gradient_kpm: f64,
    /// Whether the layer also covers everything below its base (layer 0
    /// does, down to the standard's -5 km).
    open_below: bool,
}

const LAYERS: [Layer; 7] = {
    let mut layers = [Layer {
        base_m: 0.0,
        top_m: 0.0,
        base_temperature_k: 0.0,
        base_pressure_pa: 0.0,
        gradient_kpm: 0.0,
        open_below: false,
    }; 7];
    let mut i = 0;
    while i < 7 {
        layers[i] = Layer {
            base_m: LAYER_BASE_M[i],
            top_m: LAYER_BASE_M[i + 1],
            base_temperature_k: LAYER_BASE_TEMPERATURE_K[i],
            base_pressure_pa: LAYER_BASE_PRESSURE_PA[i],
            gradient_kpm: LAYER_GRADIENT_KPM[i],
            open_below: i == 0,
        };
        i += 1;
    }
    layers
};

/// One piece of a piecewise cubic Hermite interpolant on `[z0, z1]`:
/// values `f0`, `f1` and slopes `d0`, `d1` at its ends.
#[derive(Clone, Copy)]
struct Hermite {
    z0: f64,
    z1: f64,
    f0: f64,
    f1: f64,
    d0: f64,
    d1: f64,
}

impl Hermite {
    /// The interpolant at `z`. On `[z₀, z₁]` of width `h`, with
    /// `t = (z - z₀) / h` and `s = 1 - t`:
    /// `s f₀ + t f₁ + s t h (s (f'₀ - d) - t (f'₁ - d))`,
    /// `d = (f₁ - f₀) / h`.
    fn at<T: Float>(self, z: T) -> T {
        let width = self.z1 - self.z0;
        let chord = (self.f1 - self.f0) / width;
        let t = (z - self.z0) / width;
        let s = T::one() - t;
        s * self.f0 + t * self.f1 + s * t * width * (s * (self.d0 - chord) - t * (self.d1 - chord))
    }
}

/// The 24 Hermite pieces between the knots above 86 km.
const fn hermite_pieces(values: &[f64; 25], slopes: &[f64; 25]) -> [Hermite; 24] {
    let mut pieces = [Hermite {
        z0: 0.0,
        z1: 0.0,
        f0: 0.0,
        f1: 0.0,
        d0: 0.0,
        d1: 0.0,
    }; 24];
    let mut i = 0;
    while i < 24 {
        pieces[i] = Hermite {
            z0: UPPER_Z_KM[i],
            z1: UPPER_Z_KM[i + 1],
            f0: values[i],
            f1: values[i + 1],
            d0: slopes[i],
            d1: slopes[i + 1],
        };
        i += 1;
    }
    pieces
}

const LN_DELTA_PIECES: [Hermite; 24] = hermite_pieces(&UPPER_LN_DELTA, &UPPER_DLN_DELTA);
const LN_SIGMA_PIECES: [Hermite; 24] = hermite_pieces(&UPPER_LN_SIGMA, &UPPER_DLN_SIGMA);

/// One linear piece of Table 8 on `[z0, z1]`, from `r0` to `r1`.
#[derive(Clone, Copy)]
struct Linear {
    z0: f64,
    z1: f64,
    r0: f64,
    r1: f64,
}

const WEIGHT_RATIO_PIECES: [Linear; 12] = {
    let mut pieces = [Linear {
        z0: 0.0,
        z1: 0.0,
        r0: 0.0,
        r1: 0.0,
    }; 12];
    let mut i = 0;
    while i < 12 {
        pieces[i] = Linear {
            z0: WEIGHT_RATIO_Z_M[i],
            z1: WEIGHT_RATIO_Z_M[i + 1],
            r0: WEIGHT_RATIO[i],
            r1: WEIGHT_RATIO[i + 1],
        };
        i += 1;
    }
    pieces
};

/// The geopotential altitude of geometric altitude `z_m`, `r₀ z / (r₀ + z)`
/// with the standard's `r₀ = 6356.766 km`, in m'.
pub fn geopotential_altitude_m<T: Float>(z_m: T) -> T {
    z_m * EARTH_RADIUS_M / (z_m + EARTH_RADIUS_M)
}

/// The geometric altitude of geopotential altitude `h_m`,
/// `r₀ h / (r₀ - h)`, in m.
pub fn geometric_altitude_m<T: Float>(h_m: T) -> T {
    h_m * EARTH_RADIUS_M / (-h_m + EARTH_RADIUS_M)
}

/// Acceleration of gravity at geometric altitude `z_m`,
/// `g₀ (r₀ / (r₀ + z))²` (the standard, eq. 17).
pub fn gravity_mps2<T: Float>(z_m: T) -> T {
    let ratio = T::from(EARTH_RADIUS_M) / (z_m + EARTH_RADIUS_M);
    ratio * ratio * G0_MPS2
}

/// Molecular-scale temperature and pressure below 86 km.
fn lower<T: Float>(z_m: T) -> (T, T) {
    let h = geopotential_altitude_m(z_m);
    let [inner @ .., top] = LAYERS;
    let layer = |l: Layer| {
        let top = h.min(T::from(l.top_m));
        let dh = if l.open_below {
            top - l.base_m
        } else {
            top.max(T::from(l.base_m)) - l.base_m
        };
        let (tb, pb, gradient) = (l.base_temperature_k, l.base_pressure_pa, l.gradient_kpm);
        let t = dh * gradient + tb;
        // The gradient is a constant, so this is structure, not a value
        // branch.
        #[allow(clippy::float_cmp)]
        let p = if gradient == 0.0 {
            (dh * (-HYDROSTATIC_KPM / tb)).exp() * pb
        } else {
            (T::from(tb) / t).powf(T::from(HYDROSTATIC_KPM / gradient)) * pb
        };
        (t, p)
    };
    let below = inner.map(|l| lt(h, T::from(l.top_m)));
    let layers = inner.map(layer);
    let (t_top, p_top) = layer(top);
    let t = select(below, layers.map(|(t, _)| t), t_top);
    let p = select(below, layers.map(|(_, p)| p), p_top);
    (t, p)
}

/// `M / M₀` at geometric altitude `z_m`, linear between Table 8's rows.
fn weight_ratio<T: Float>(z_m: T) -> T {
    let z = clamp(
        z_m,
        T::from(WEIGHT_RATIO_Z_M[0]),
        T::from(WEIGHT_RATIO_Z_M[12]),
    );
    let [inner @ .., top] = WEIGHT_RATIO_PIECES;
    let piece = |l: Linear| (z - l.z0) * ((l.r1 - l.r0) / (l.z1 - l.z0)) + l.r0;
    select(
        inner.map(|l| lt(z, T::from(l.z1))),
        inner.map(piece),
        piece(top),
    )
}

/// Kinetic temperature above 86 km, from the standard's four segments.
fn upper_temperature<T: Float>(z_m: T) -> T {
    let alt_km = z_m / 1000.0;
    // 91 to 110 km: an ellipse, T = T_c + A sqrt(1 - ((z - 91) / a)²).
    let x = (clamp(alt_km, T::from(91.0), T::from(110.0)) - 91.0) / -19.942_9;
    let ellipse = (T::one() - x * x).sqrt() * -76.323_2 + 263.190_5;
    // 110 to 120 km: linear at 12 K/km.
    let linear = (alt_km - 110.0) * 12.0 + 240.0;
    // Above 120 km: exponential approach to T∞ = 1000 K in ξ.
    let r0_km = EARTH_RADIUS_M / 1000.0;
    let above = alt_km.max(T::from(120.0));
    let xi = (above - 120.0) * (r0_km + 120.0) / (above + r0_km);
    let exospheric = T::from(1000.0) - (xi * -0.018_75).exp() * 640.0;
    select(
        [
            lt(alt_km, T::from(91.0)),
            lt(alt_km, T::from(110.0)),
            lt(alt_km, T::from(120.0)),
        ],
        [T::from(186.867_3), ellipse, linear],
        exospheric,
    )
}

/// `ln(P / P₀)` and `ln(ρ / ρ₀)` above 86 km, by cubic Hermite
/// interpolation in the knots.
fn upper_logs<T: Float>(z_m: T) -> (T, T) {
    let z = clamp(z_m / 1000.0, T::from(86.0), T::from(1000.0));
    let [delta_inner @ .., delta_top] = LN_DELTA_PIECES;
    let [sigma_inner @ .., sigma_top] = LN_SIGMA_PIECES;
    let below = delta_inner.map(|h| lt(z, T::from(h.z1)));
    (
        select(below, delta_inner.map(|h| h.at(z)), delta_top.at(z)),
        select(below, sigma_inner.map(|h| h.at(z)), sigma_top.at(z)),
    )
}

/// Temperature, pressure and density at geometric altitude `z_m`.
fn thermodynamic<T: Float>(z_m: T) -> (T, T, T) {
    let z_m = clamp(z_m, T::from(MIN_ALTITUDE_M), T::from(MAX_ALTITUDE_M));
    let in_lower = lt(z_m, T::from(86_000.0));
    let (t_molecular, p_lower) = lower(z_m);
    let rho_lower = p_lower * (MOLAR_MASS_KGPMOL / GAS_CONSTANT_JPMOLK) / t_molecular;
    let (ln_delta, ln_sigma) = upper_logs(z_m);
    (
        if_else(
            in_lower,
            t_molecular * weight_ratio(z_m),
            upper_temperature(z_m),
        ),
        if_else(in_lower, p_lower, ln_delta.exp() * P0_PA),
        if_else(in_lower, rho_lower, ln_sigma.exp() * RHO0_KGPM3),
    )
}

/// Kinetic temperature at geometric altitude `z_m`, in K.
pub fn temperature_k<T: Float>(z_m: T) -> T {
    thermodynamic(z_m).0
}

/// Pressure at geometric altitude `z_m`, in Pa.
pub fn pressure_pa<T: Float>(z_m: T) -> T {
    thermodynamic(z_m).1
}

/// Density at geometric altitude `z_m`, in kg/m³.
pub fn density_kgpm3<T: Float>(z_m: T) -> T {
    thermodynamic(z_m).2
}

/// Speed of sound at geometric altitude `z_m`, `sqrt(γ P / ρ)` with
/// `γ = 1.4`, in m/s. The standard defines it only to 86 km; above, it is
/// nominal (see the module docs).
pub fn speed_of_sound_mps<T: Float>(z_m: T) -> T {
    let (_, p, rho) = thermodynamic(z_m);
    (p / rho * GAMMA).sqrt()
}

/// Dynamic viscosity at geometric altitude `z_m`, by
/// [Sutherland's law](sutherland_viscosity_pas) of the kinetic
/// temperature, in Pa s.
pub fn dynamic_viscosity_pas<T: Float>(z_m: T) -> T {
    sutherland_viscosity_pas(temperature_k(z_m))
}

/// Every property at geometric altitude `z_m`, computed once.
pub fn state<T: Float>(z_m: T) -> AtmosphereState<T> {
    let (t, p, rho) = thermodynamic(z_m);
    AtmosphereState {
        temperature_k: t,
        pressure_pa: p,
        density_kgpm3: rho,
        speed_of_sound_mps: (p / rho * GAMMA).sqrt(),
        gravity_mps2: gravity_mps2(z_m),
        dynamic_viscosity_pas: sutherland_viscosity_pas(t),
    }
}
