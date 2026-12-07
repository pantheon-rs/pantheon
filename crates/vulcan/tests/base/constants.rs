//! Constants against their sources and against each other.

#![allow(clippy::float_cmp)] // Exact constants compare exactly.

use vulcan::constants::{atmosphere, earth, moon, physics, sun, time};

fn close(a: f64, b: f64, rel: f64) -> bool {
    (a - b).abs() <= rel * b.abs()
}

#[test]
fn egm2008_zonals_are_the_unnormalized_coefficients() {
    // J_n = -sqrt(2n + 1) C̄_n0 for the zonal terms.
    assert!(close(
        earth::EGM2008_J2,
        -5.0_f64.sqrt() * earth::EGM2008_C20,
        1e-15
    ));
    assert!(close(
        earth::EGM2008_J3,
        -7.0_f64.sqrt() * earth::EGM2008_C30,
        1e-15
    ));
    assert!(close(earth::EGM2008_J4, -3.0 * earth::EGM2008_C40, 1e-15));
}

#[test]
fn egm2008_tide_free_c20_differs_from_zero_tide_by_the_permanent_tide() {
    // IERS Conventions (2010), section 6.2.2: C̄20(zero-tide) =
    // C̄20(tide-free) + A0 H0 k20, with A0 H0 = 4.4228e-8 · (-0.31460) and
    // EGM2008's nominal k20 = 0.3. The zero-tide EGM2008 C̄20 is
    // -0.484169317366974e-3.
    let zero_tide = -0.484_169_317_366_974e-3;
    let permanent_tide = 4.4228e-8 * -0.31460 * 0.3;
    assert!((zero_tide - earth::EGM2008_C20 - permanent_tide).abs() < 1e-12);
}

#[test]
fn published_values_match() {
    // Values as their sources print them.
    assert_eq!(earth::EGM2008_GM_M3PS2, 398_600.441_5e9);
    assert_eq!(sun::AU_M, 1.495_978_707e11);
    assert_eq!(moon::GM_M3PS2, 4_902.800_066e9);
    assert_eq!(physics::C_MPS, 299_792_458.0);
    assert_eq!(physics::G0_MPS2, 9.806_65);
}

#[test]
fn the_gas_constant_is_avogadro_times_boltzmann() {
    assert!(close(
        physics::GAS_CONSTANT_JPMOLK,
        physics::AVOGADRO_PMOL * physics::BOLTZMANN_JPK,
        1e-15
    ));
}

#[test]
fn standard_atmosphere_sea_level_state_is_consistent() {
    // USSA 1976 Table I: R_air = 287.0531 J/(kg K), and ρ₀ = P₀ / (R T₀)
    // = 1.2250 kg/m³ to the table's five digits.
    assert!((atmosphere::R_AIR_JPKGK - 287.0531).abs() < 1e-4);
    let rho = atmosphere::P0_PA / (atmosphere::R_AIR_JPKGK * atmosphere::T0_K);
    assert!((rho - atmosphere::RHO0_KGPM3).abs() < 5e-5);
}

#[test]
fn time_epochs_agree() {
    assert_eq!(time::MJD_J2000 + time::JD_MJD_ZERO, time::JD_J2000);
    // GPS epoch to J2000: 7300.5 days.
    assert_eq!(time::JD_J2000 - time::JD_GPS_EPOCH, 7_300.5);
    assert_eq!(time::SECONDS_PER_JULIAN_CENTURY, 3_155_760_000.0);
}
