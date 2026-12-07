//! Ellipsoids against the parameters their standards tabulate.

#![allow(clippy::float_cmp)] // Exact constants compare exactly.

use vulcan::earth::{EarthModel, GRS80, SPHERICAL, WGS84};

#[test]
fn wgs84_derived_parameters_match_nga_stnd_0036() {
    // NGA.STND.0036 1.0.0, Table 3.1 / 7.1.
    assert!((WGS84.b_m - 6_356_752.314_2).abs() < 1e-4);
    assert!((WGS84.e2 - 6.694_379_990_14e-3).abs() < 1e-14);
    assert!((WGS84.e_prime2 - 6.739_496_742_28e-3).abs() < 1e-14);
    assert_eq!(WGS84.a_m, 6_378_137.0);
    assert_eq!(WGS84.gm_m3ps2, 3.986_004_418e14);
    assert_eq!(WGS84.omega_radps, 7.292_115e-5);
}

#[test]
fn grs80_derived_parameters_match_moritz() {
    // Moritz (2000), Geodetic Reference System 1980: b = 6356752.3141 m,
    // e² = 0.00669438002290, e'² = 0.00673949677548.
    // He defines it by J₂, so 1/f is itself rounded: agree to the 14
    // places he prints.
    assert!((GRS80.b_m - 6_356_752.314_1).abs() < 1e-4);
    assert!((GRS80.e2 - 0.006_694_380_022_90).abs() < 5e-15);
    assert!((GRS80.e_prime2 - 0.006_739_496_775_48).abs() < 5e-15);
}

#[test]
fn mean_radius_is_the_iugg_r1() {
    // Moritz (2000): R₁ = 6371008.7714 m.
    assert!((WGS84.mean_radius_m() - 6_371_008.771_4).abs() < 1e-4);
    assert_eq!(SPHERICAL.a_m, WGS84.mean_radius_m());
    assert_eq!(SPHERICAL.b_m, SPHERICAL.a_m);
    assert_eq!(SPHERICAL.e2, 0.0);
    assert_eq!(SPHERICAL.e_prime2, 0.0);
}

#[test]
fn derived_quantities_satisfy_their_identities() {
    let m = EarthModel::new(6_378_388.0, 1.0 / 297.0, 7.292_115e-5, 3.986e14);
    let (a, b) = (m.a_m, m.b_m);
    assert!(((a * a - b * b) / (a * a) - m.e2).abs() < 5e-15);
    assert!(((a * a - b * b) / (b * b) - m.e_prime2).abs() < 5e-15);
    assert!(((a - b) / a - m.f).abs() < 5e-15);
}
