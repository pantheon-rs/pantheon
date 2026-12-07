//! Unit conversions, written once over [`Float`].
//!
//! Every factor comes exactly from the definitions of the units (products
//! of defined values, such as `lbm · g₀`, are exact to one rounding): the
//! international foot and pound (1959), the nautical mile (1929), the
//! standard acceleration of gravity, which ties pound-force and slug to the
//! pound, and the standard atmosphere. Conversions into SI multiply by the
//! factor and conversions out of it divide by the same factor, so a round
//! trip is exact or within one rounding.
//!
//! Values are plain numbers, so the unit goes in the variable's name
//! (`alt_ft`, `alt_m`). Angles are [`angle`](crate::angle).
//!
//! ```
//! use vulcan::units::{kt_to_mps, lbf_to_n, psi_to_pa};
//!
//! assert!((kt_to_mps(3_600.0) - 1_852.0).abs() < 1e-12);
//! assert!((lbf_to_n(1.0) - 4.448_221_615_260_5).abs() < 1e-15);
//! assert!((psi_to_pa(14.695_948_8) - 101_325.0).abs() < 1e-3);
//! ```

use atlas::Float;

use crate::constants::physics::G0_MPS2;

/// Meters per international foot: exact (1959).
pub const M_PER_FT: f64 = 0.3048;
/// Meters per inch: exact (1959).
pub const M_PER_IN: f64 = 0.0254;
/// Meters per international nautical mile: exact (1929).
pub const M_PER_NMI: f64 = 1852.0;
/// Meters per kilometer.
pub const M_PER_KM: f64 = 1000.0;
/// Meters per second per knot, one nautical mile per hour: `1852 / 3600`.
pub const MPS_PER_KT: f64 = M_PER_NMI / 3600.0;
/// Kilograms per pound (mass): exact (1959).
pub const KG_PER_LBM: f64 = 0.453_592_37;
/// Newtons per pound-force, `lbm · g₀`: exact to one rounding.
pub const N_PER_LBF: f64 = KG_PER_LBM * G0_MPS2;
/// Kilograms per slug, `lbf · s² / ft`: about 14.5939.
pub const KG_PER_SLUG: f64 = N_PER_LBF / M_PER_FT;
/// Pounds (mass) per slug, `g₀ / ft`: about 32.174.
pub const LBM_PER_SLUG: f64 = G0_MPS2 / M_PER_FT;
/// kg m² per slug ft².
pub const KGM2_PER_SLUGFT2: f64 = KG_PER_SLUG * M_PER_FT * M_PER_FT;
/// kg m² per lbm ft².
pub const KGM2_PER_LBMFT2: f64 = KG_PER_LBM * M_PER_FT * M_PER_FT;
/// kg m² per slug in².
pub const KGM2_PER_SLUGIN2: f64 = KG_PER_SLUG * M_PER_IN * M_PER_IN;
/// kg m² per lbm in².
pub const KGM2_PER_LBMIN2: f64 = KG_PER_LBM * M_PER_IN * M_PER_IN;
/// Pascals per psi, `lbf / in²`: about 6894.757.
pub const PA_PER_PSI: f64 = N_PER_LBF / (M_PER_IN * M_PER_IN);
/// Pascals per standard atmosphere: exact (10th CGPM, 1954).
pub const PA_PER_ATM: f64 = 101_325.0;
/// Kelvin at 0 °C: exact.
pub const KELVIN_AT_ZERO_CELSIUS: f64 = 273.15;

/// Feet to meters.
pub fn ft_to_m<T: Float>(x: T) -> T {
    x * M_PER_FT
}

/// Meters to feet.
pub fn m_to_ft<T: Float>(x: T) -> T {
    x / M_PER_FT
}

/// Inches to meters.
pub fn in_to_m<T: Float>(x: T) -> T {
    x * M_PER_IN
}

/// Meters to inches.
pub fn m_to_in<T: Float>(x: T) -> T {
    x / M_PER_IN
}

/// Nautical miles to meters.
pub fn nmi_to_m<T: Float>(x: T) -> T {
    x * M_PER_NMI
}

/// Meters to nautical miles.
pub fn m_to_nmi<T: Float>(x: T) -> T {
    x / M_PER_NMI
}

/// Kilometers to meters.
pub fn km_to_m<T: Float>(x: T) -> T {
    x * M_PER_KM
}

/// Meters to kilometers.
pub fn m_to_km<T: Float>(x: T) -> T {
    x / M_PER_KM
}

/// Knots to meters per second.
pub fn kt_to_mps<T: Float>(x: T) -> T {
    x * MPS_PER_KT
}

/// Meters per second to knots.
pub fn mps_to_kt<T: Float>(x: T) -> T {
    x / MPS_PER_KT
}

/// Feet per second to meters per second.
pub fn fps_to_mps<T: Float>(x: T) -> T {
    x * M_PER_FT
}

/// Meters per second to feet per second.
pub fn mps_to_fps<T: Float>(x: T) -> T {
    x / M_PER_FT
}

/// Pounds (mass) to kilograms.
pub fn lbm_to_kg<T: Float>(x: T) -> T {
    x * KG_PER_LBM
}

/// Kilograms to pounds (mass).
pub fn kg_to_lbm<T: Float>(x: T) -> T {
    x / KG_PER_LBM
}

/// Slugs to kilograms.
pub fn slug_to_kg<T: Float>(x: T) -> T {
    x * KG_PER_SLUG
}

/// Kilograms to slugs.
pub fn kg_to_slug<T: Float>(x: T) -> T {
    x / KG_PER_SLUG
}

/// Slugs to pounds (mass).
pub fn slug_to_lbm<T: Float>(x: T) -> T {
    x * LBM_PER_SLUG
}

/// Pounds (mass) to slugs.
pub fn lbm_to_slug<T: Float>(x: T) -> T {
    x / LBM_PER_SLUG
}

/// Pounds-force to newtons.
pub fn lbf_to_n<T: Float>(x: T) -> T {
    x * N_PER_LBF
}

/// Newtons to pounds-force.
pub fn n_to_lbf<T: Float>(x: T) -> T {
    x / N_PER_LBF
}

/// Moment of inertia, slug ft² to kg m².
pub fn slugft2_to_kgm2<T: Float>(x: T) -> T {
    x * KGM2_PER_SLUGFT2
}

/// Moment of inertia, kg m² to slug ft².
pub fn kgm2_to_slugft2<T: Float>(x: T) -> T {
    x / KGM2_PER_SLUGFT2
}

/// Moment of inertia, lbm ft² to kg m².
pub fn lbmft2_to_kgm2<T: Float>(x: T) -> T {
    x * KGM2_PER_LBMFT2
}

/// Moment of inertia, kg m² to lbm ft².
pub fn kgm2_to_lbmft2<T: Float>(x: T) -> T {
    x / KGM2_PER_LBMFT2
}

/// Moment of inertia, slug in² to kg m².
pub fn slugin2_to_kgm2<T: Float>(x: T) -> T {
    x * KGM2_PER_SLUGIN2
}

/// Moment of inertia, kg m² to slug in².
pub fn kgm2_to_slugin2<T: Float>(x: T) -> T {
    x / KGM2_PER_SLUGIN2
}

/// Moment of inertia, lbm in² to kg m².
pub fn lbmin2_to_kgm2<T: Float>(x: T) -> T {
    x * KGM2_PER_LBMIN2
}

/// Moment of inertia, kg m² to lbm in².
pub fn kgm2_to_lbmin2<T: Float>(x: T) -> T {
    x / KGM2_PER_LBMIN2
}

/// Pounds-force per square inch to pascals.
pub fn psi_to_pa<T: Float>(x: T) -> T {
    x * PA_PER_PSI
}

/// Pascals to pounds-force per square inch.
pub fn pa_to_psi<T: Float>(x: T) -> T {
    x / PA_PER_PSI
}

/// Standard atmospheres to pascals.
pub fn atm_to_pa<T: Float>(x: T) -> T {
    x * PA_PER_ATM
}

/// Pascals to standard atmospheres.
pub fn pa_to_atm<T: Float>(x: T) -> T {
    x / PA_PER_ATM
}

/// Degrees Celsius to kelvin, `C + 273.15`.
pub fn celsius_to_kelvin<T: Float>(c: T) -> T {
    c + KELVIN_AT_ZERO_CELSIUS
}

/// Kelvin to degrees Celsius, `K - 273.15`.
pub fn kelvin_to_celsius<T: Float>(k: T) -> T {
    k - KELVIN_AT_ZERO_CELSIUS
}

/// Degrees Rankine to kelvin, `R / 1.8`.
pub fn rankine_to_kelvin<T: Float>(r: T) -> T {
    r / 1.8
}

/// Kelvin to degrees Rankine, `K · 1.8`.
pub fn kelvin_to_rankine<T: Float>(k: T) -> T {
    k * 1.8
}

/// Degrees Fahrenheit to kelvin, through Rankine: `(F + 459.67) · 5/9`.
pub fn fahrenheit_to_kelvin<T: Float>(f: T) -> T {
    rankine_to_kelvin(f + 459.67)
}

/// Kelvin to degrees Fahrenheit, through Rankine: `K · 9/5 - 459.67`.
pub fn kelvin_to_fahrenheit<T: Float>(k: T) -> T {
    kelvin_to_rankine(k) - 459.67
}
