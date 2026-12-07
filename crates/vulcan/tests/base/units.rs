//! Unit conversions against their definitions (NIST SP 811, appendix B),
//! round trips, and the traced lane. Ports `tests/core/test_units.cpp`.

#![allow(clippy::float_cmp)] // Exact factors give exact results here.

use mercury::model;
use mercury::testing::{Options, assert_differentiable};
use vulcan::units::*;

fn close(a: f64, b: f64, rel: f64) -> bool {
    (a - b).abs() <= rel * b.abs().max(1.0)
}

#[test]
fn exact_definitions() {
    assert_eq!(ft_to_m(1.0), 0.3048);
    assert_eq!(in_to_m(1.0), 0.0254);
    assert_eq!(nmi_to_m(1.0), 1852.0);
    assert_eq!(km_to_m(1.5), 1500.0);
    assert!((kt_to_mps(3600.0) - 1852.0).abs() < 1e-12);
    assert_eq!(fps_to_mps(1.0), 0.3048);
    assert_eq!(lbm_to_kg(1.0), 0.453_592_37);
    assert_eq!(atm_to_pa(1.0), 101_325.0);
    assert_eq!(celsius_to_kelvin(0.0), 273.15);
    assert_eq!(kelvin_to_celsius(373.15), 100.0);
}

#[test]
fn derived_factors_match_nist_sp_811() {
    // NIST SP 811 (2008), appendix B.9, to the digits printed there.
    assert!(close(lbf_to_n(1.0), 4.448_222, 1e-7));
    assert!(close(slug_to_kg(1.0), 14.593_90, 1e-6));
    assert!(close(slug_to_lbm(1.0), 32.174_05, 1e-7));
    assert!(close(psi_to_pa(1.0), 6_894.757, 1e-7));
    assert!(close(slugft2_to_kgm2(1.0), 1.355_818, 1e-6));
    assert!(close(lbmft2_to_kgm2(1.0), 4.214_011e-2, 1e-6));
    assert!(close(lbmin2_to_kgm2(1.0), 2.926_397e-4, 1e-6));
    assert!(close(slugin2_to_kgm2(1.0), 9.415_402e-3, 1e-6));
}

#[test]
fn temperatures() {
    assert!(close(fahrenheit_to_kelvin(32.0), 273.15, 1e-15));
    assert!(close(fahrenheit_to_kelvin(212.0), 373.15, 1e-15));
    assert!(close(kelvin_to_fahrenheit(273.15), 32.0, 1e-14));
    assert!(close(rankine_to_kelvin(491.67), 273.15, 1e-15));
    assert!(close(kelvin_to_rankine(273.15), 491.67, 1e-15));
    // -40 is the same in both scales.
    assert!(close(
        kelvin_to_fahrenheit(celsius_to_kelvin(-40.0)),
        -40.0,
        1e-13
    ));
}

/// A conversion into SI and its inverse.
type Pair = (fn(f64) -> f64, fn(f64) -> f64);

#[test]
fn round_trips() {
    let pairs: [Pair; 16] = [
        (ft_to_m, m_to_ft),
        (in_to_m, m_to_in),
        (nmi_to_m, m_to_nmi),
        (km_to_m, m_to_km),
        (kt_to_mps, mps_to_kt),
        (fps_to_mps, mps_to_fps),
        (lbm_to_kg, kg_to_lbm),
        (slug_to_kg, kg_to_slug),
        (slug_to_lbm, lbm_to_slug),
        (lbf_to_n, n_to_lbf),
        (slugft2_to_kgm2, kgm2_to_slugft2),
        (lbmft2_to_kgm2, kgm2_to_lbmft2),
        (slugin2_to_kgm2, kgm2_to_slugin2),
        (lbmin2_to_kgm2, kgm2_to_lbmin2),
        (psi_to_pa, pa_to_psi),
        (atm_to_pa, pa_to_atm),
    ];
    for (to, from) in pairs {
        for x in [-123.456, 0.0, 1e-3, 1.0, 7.0, 4.2e6] {
            assert!(close(from(to(x)), x, 2e-16), "{x}");
        }
    }
    for x in [0.0, 100.0, 300.0] {
        assert!(close(kelvin_to_celsius(celsius_to_kelvin(x)), x, 1e-15));
        assert!(close(
            fahrenheit_to_kelvin(kelvin_to_fahrenheit(x)),
            x,
            1e-14
        ));
        assert!(close(rankine_to_kelvin(kelvin_to_rankine(x)), x, 1e-15));
    }
}

#[test]
fn conversions_trace_with_derivatives() {
    let m = model!(|x| vec![
        ft_to_m(x[0]),
        m_to_nmi(x[0]),
        mps_to_kt(x[0]),
        slug_to_kg(x[0]),
        n_to_lbf(x[0]),
        kgm2_to_slugft2(x[0]),
        pa_to_psi(x[0]),
        fahrenheit_to_kelvin(x[0]),
        kelvin_to_fahrenheit(x[0]),
    ]);
    assert_differentiable(
        &m,
        &[&[0.0], &[1.5], &[-300.0], &[1e4]],
        &Options::default(),
    );
}
