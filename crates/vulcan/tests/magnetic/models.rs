//! WMM2025 against NOAA's published test values, IGRF-14 against ppigrf,
//! interpolation between epochs, and the models' validity.

use atlas::linalg::Vector3;
use vulcan::calendar::Date;
use vulcan::earth::WGS84;
use vulcan::geodetic::Lla;
use vulcan::magnetic::{FieldElements, IGRF14, MagneticError, WMM2025};

use super::ppigrf_reference::IGRF14 as PPIGRF;
use super::wmm_test_values::WMM2025 as WMM_TEST;

fn site(lat_deg: f64, lon_deg: f64, alt_km: f64) -> Lla<f64> {
    Lla {
        lat_rad: lat_deg.to_radians(),
        lon_rad: lon_deg.to_radians(),
        alt_m: alt_km * 1e3,
    }
}

#[test]
fn wmm2025_matches_the_published_test_values() {
    let mut worst = 0.0_f64;
    for &(year, alt, lat, lon, x, y, z, decl, x_dot, y_dot, z_dot) in WMM_TEST {
        let field = WMM2025.coefficients_at(year).unwrap();
        let point = site(lat, lon, alt);
        let b = field.field_ned_t(&point, &WGS84) * 1e9;
        let what = format!("{year} {alt} km {lat} {lon}");
        // To a picotesla: the file prints six decimals, and NOAA's
        // reference code differs from this sum by under 1e-3 nT.
        for (got, want) in [(b.x, x), (b.y, y), (b.z, z)] {
            worst = worst.max((got - want).abs());
        }
        let elements = FieldElements::from_ned(&b);
        assert!(
            (elements.declination_rad.to_degrees() - decl).abs() < 0.01,
            "{what}"
        );
        // Secular variation, from the coefficients a year apart: linear
        // in time, so the difference is exact.
        let later = WMM2025.coefficients_at(year + 0.5).unwrap();
        let earlier = WMM2025.coefficients_at(year - 0.5).ok();
        if let Some(earlier) = earlier {
            let rate =
                (later.field_ned_t(&point, &WGS84) - earlier.field_ned_t(&point, &WGS84)) * 1e9;
            for (got, want) in [(rate.x, x_dot), (rate.y, y_dot), (rate.z, z_dot)] {
                assert!((got - want).abs() < 1e-5, "{what}: rate {got} vs {want}");
            }
        }
    }
    assert!(worst < 1e-3, "worst {worst} nT");
}

#[test]
fn igrf14_matches_ppigrf() {
    for &(y, mo, d, lat, lon, alt, x, east, z) in PPIGRF {
        let year = Date::new(y, mo, d).unwrap().decimal_year(0.0);
        let field = IGRF14.coefficients_at(year).unwrap();
        let b = field.field_ned_t(&site(lat, lon, alt), &WGS84) * 1e9;
        // Absolute bounds in nT. On the epochs the two agree to 3e-4 nT;
        // mid-2027 the two conventions for a fractional year differ by up
        // to 0.17 nT, while freezing the secular variation errs by ~300 nT.
        let tolerance_nt = if mo == 1 { 1e-3 } else { 0.5 };
        for (got, want) in [(b.x, x), (b.y, east), (b.z, z)] {
            assert!(
                (got - want).abs() < tolerance_nt,
                "{y}-{mo}-{d} {lat} {lon} {alt} km: {got} vs {want}"
            );
        }
    }
}

#[test]
fn models_agree_at_2025() {
    // Two fits to the same data: within a few hundred nT at the surface.
    let wmm = WMM2025.coefficients_at(2025.0).unwrap();
    let igrf = IGRF14.coefficients_at(2025.0).unwrap();
    for (lat, lon) in [(0.0, 0.0), (45.0, -90.0), (-60.0, 150.0), (80.0, 30.0)] {
        let point = site(lat, lon, 0.0);
        let gap = (wmm.field_ned_t(&point, &WGS84) - igrf.field_ned_t(&point, &WGS84)).norm();
        assert!(gap < 300e-9, "{lat} {lon}: {gap} T");
    }
}

#[test]
fn igrf14_is_linear_between_epochs() {
    let point = Vector3::new(4.0e6, -3.0e6, 3.5e6);
    let at = |year: f64| IGRF14.coefficients_at(year).unwrap().field_ecef_t(&point);
    let (a, b) = (at(1990.0), at(1995.0));
    let mid = at(1992.5);
    assert!((mid - (a + b) * 0.5).norm() < 1e-15);
    // Continuous at an epoch.
    assert!((at(1995.0 - 1e-9) - b).norm() < 1e-15);
}

#[test]
fn dates_outside_a_model_are_errors() {
    for year in [2024.99, 2030.01, f64::NAN, f64::INFINITY] {
        assert_eq!(
            WMM2025.coefficients_at(year),
            Err(MagneticError::OutsideModel),
            "{year}"
        );
    }
    for year in [1899.99, 2030.01, f64::NAN] {
        assert_eq!(
            IGRF14.coefficients_at(year),
            Err(MagneticError::OutsideModel),
            "{year}"
        );
    }
    assert!(WMM2025.coefficients_at(2030.0).is_ok());
    assert!(IGRF14.coefficients_at(1900.0).is_ok());
    assert_eq!((WMM2025.degree(), IGRF14.degree()), (12, 13));
}

#[test]
fn truncation_to_degree_one_is_the_dipole() {
    let field = IGRF14.coefficients_at(2025.0).unwrap();
    let dipole = field.dipole();
    let point = Vector3::new(-2.0e6, 5.5e6, -2.4e6);
    let truncated = field.truncated(1);
    assert_eq!(truncated.degree(), 1);
    assert_eq!(field.truncated(40).degree(), 13);
    let gap = (truncated.field_ecef_t(&point) - dipole.field_ecef_t(&point)).norm();
    assert!(gap < 1e-15, "{gap}");
    // The 2025 north geomagnetic pole: about 80.8° N, 72.6° W.
    let [x, y, z] = dipole.north_pole_ecef();
    let lat = z.asin().to_degrees();
    let lon = y.atan2(x).to_degrees();
    assert!(
        (lat - 80.8).abs() < 0.1 && (lon + 72.6).abs() < 0.2,
        "{lat} {lon}"
    );
    assert!((dipole.equatorial_field_t() - 29.7e-6).abs() < 0.2e-6);
}

#[test]
fn decimal_years_count_days() {
    let year = |y, m, d| Date::new(y, m, d).unwrap().decimal_year(0.0);
    assert!((year(2025, 1, 1) - 2025.0).abs() < 1e-12);
    assert!((year(2025, 7, 2) - (2025.0 + 182.0 / 365.0)).abs() < 1e-12);
    assert!((year(2024, 7, 2) - (2024.0 + 183.0 / 366.0)).abs() < 1e-12);
    let noon = Date::new(2024, 12, 31).unwrap().decimal_year(0.5);
    assert!((noon - (2024.0 + 365.5 / 366.0)).abs() < 1e-12);
}
