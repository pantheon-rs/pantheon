//! The U.S. Standard Atmosphere 1976 against the standard's tables, PDAS's
//! tabulation of it between the knots above 86 km, the independent
//! `ambiance` implementation and the C++ Vulcan's table.

#![allow(clippy::float_cmp)] // Held values compare exactly.

use mercury::model;
use mercury::testing::{Options, Tolerance, assert_differentiable};
use vulcan::atmosphere::ussa1976::{
    MAX_ALTITUDE_M, MIN_ALTITUDE_M, density_kgpm3, dynamic_viscosity_pas, geometric_altitude_m,
    geopotential_altitude_m, gravity_mps2, pressure_pa, speed_of_sound_mps, state, temperature_k,
};
use vulcan::constants::atmosphere::{P0_PA, RHO0_KGPM3};
use vulcan::constants::physics::G0_MPS2;

use crate::ambiance_reference::ROWS;
use crate::pdas_reference::UPPER;

fn assert_rel(name: &str, z_m: f64, got: f64, want: f64, rel: f64) {
    assert!(
        (got - want).abs() <= rel * want.abs(),
        "{name} at {z_m} m: {got:e}, want {want:e} (rel {:e})",
        (got / want - 1.0).abs()
    );
}

#[test]
fn matches_the_standards_layer_base_pressures() {
    // Table 4: geopotential altitude of each base (m') and its pressure
    // (Pa), as printed.
    let bases = [
        (11_000.0, 2.263_206e4),
        (20_000.0, 5.474_889e3),
        (32_000.0, 8.680_187e2),
        (47_000.0, 1.109_063e2),
        (51_000.0, 6.693_887e1),
        (71_000.0, 3.956_420),
        (84_852.0, 3.733_836e-1),
    ];
    for (h_m, p_pa) in bases {
        let z_m = geometric_altitude_m(h_m);
        assert_rel("pressure", z_m, pressure_pa(z_m), p_pa, 5e-7);
    }
}

#[test]
fn matches_the_standards_table_above_86_km() {
    // Table I, geometric altitude (km): temperature (K), P / P₀, ρ / ρ₀.
    let table = [
        (86.0, 186.87, 3.685_0e-6, 5.680e-6),
        (100.0, 195.08, 3.159_3e-7, 4.575e-7),
        (150.0, 634.39, 4.482_8e-9, 1.694e-9),
        (200.0, 854.56, 8.362_8e-10, 2.074e-10),
        (300.0, 976.01, 8.655_7e-11, 1.564e-11),
        (500.0, 999.24, 2.984_0e-12, 4.257e-13),
        (1000.0, 1000.00, 7.415_5e-14, 2.907e-15),
    ];
    for (z_km, t_k, delta, sigma) in table {
        let z_m = z_km * 1000.0;
        assert!((temperature_k(z_m) - t_k).abs() < 5e-3, "T at {z_km} km");
        // To the table's printed digits at 86 km, where the layers below
        // set the value, and exactly at the knots above.
        let rel = if z_km == 86.0 { 5e-5 } else { 1e-12 };
        assert_rel("pressure", z_m, pressure_pa(z_m), delta * P0_PA, rel);
        assert_rel("density", z_m, density_kgpm3(z_m), sigma * RHO0_KGPM3, rel);
    }
    // The four temperature segments at their joins.
    assert!((temperature_k(110_000.0) - 240.0).abs() < 1e-9);
    assert!((temperature_k(120_000.0) - 360.0).abs() < 1e-9);
}

#[test]
fn matches_ambiance_to_81_km() {
    for &(z_m, t_k, p_pa, rho, a_mps, g_mps2, mu) in ROWS {
        let s = state(z_m);
        // ambiance gives the molecular-scale temperature, which above 80 km
        // is the kinetic one over Table 8's M / M₀.
        let ratio = if z_m == 80_500.0 {
            0.999_996
        } else if z_m == 81_000.0 {
            0.999_989
        } else {
            1.0
        };
        assert_rel("temperature", z_m, s.temperature_k, t_k * ratio, 1e-12);
        // ambiance's layer base pressures differ from Table 4's in the
        // 6th digit (868.0016 Pa against 868.0187 Pa at 32 km'), where
        // these match Table 4 to its 7 (above). Both are well inside the
        // five digits of the standard's Table I.
        assert_rel("pressure", z_m, s.pressure_pa, p_pa, 1e-5);
        assert_rel("density", z_m, s.density_kgpm3, rho, 1e-5);
        // ambiance's speed of sound uses R = 287.05287 J/(kg K), not the
        // standard's R* / M₀ = 287.0531.
        assert_rel("speed of sound", z_m, s.speed_of_sound_mps, a_mps, 5e-7);
        assert_rel("gravity", z_m, s.gravity_mps2, g_mps2, 1e-12);
        assert_rel(
            "viscosity",
            z_m,
            s.dynamic_viscosity_pas,
            mu,
            (1.0 - ratio) + 1e-12,
        );
    }
}

/// The C++ Vulcan's reference table above 85 km (`reference/atmos_temp.txt`
/// at d694603): geometric altitude (m), temperature (K), pressure (Pa) and
/// density (kg/m³), printed to three significant digits.
const CPP_ROWS: [(f64, f64, f64, f64); 39] = [
    (90_000.0, 186.867, 1.84e-01, 3.44e-06),
    (95_000.0, 188.418, 7.58e-02, 1.39e-06),
    (100_000.0, 195.081, 3.20e-02, 5.60e-07),
    (105_000.0, 208.835, 1.44e-02, 2.33e-07),
    (110_000.0, 240.000, 7.15e-03, 9.67e-08),
    (115_000.0, 300.000, 4.00e-03, 4.28e-08),
    (120_000.0, 360.000, 2.54e-03, 2.22e-08),
    (125_000.0, 417.231, 1.74e-03, 1.29e-08),
    (130_000.0, 469.268, 1.25e-03, 8.15e-09),
    (135_000.0, 516.589, 9.36e-04, 5.46e-09),
    (140_000.0, 559.627, 7.20e-04, 3.83e-09),
    (145_000.0, 598.776, 5.67e-04, 2.78e-09),
    (150_000.0, 634.392, 4.54e-04, 2.08e-09),
    (155_000.0, 666.799, 3.69e-04, 1.58e-09),
    (160_000.0, 696.290, 3.04e-04, 1.23e-09),
    (165_000.0, 723.132, 2.53e-04, 9.75e-10),
    (170_000.0, 747.566, 2.12e-04, 7.82e-10),
    (175_000.0, 769.811, 1.79e-04, 6.34e-10),
    (180_000.0, 790.066, 1.53e-04, 5.19e-10),
    (185_000.0, 808.511, 1.31e-04, 4.30e-10),
    (190_000.0, 825.312, 1.13e-04, 3.58e-10),
    (195_000.0, 840.616, 9.75e-05, 3.01e-10),
    (200_000.0, 854.559, 8.47e-05, 2.54e-10),
    (250_000.0, 941.330, 2.48e-05, 6.07e-11),
    (300_000.0, 976.008, 8.77e-06, 1.92e-11),
    (350_000.0, 990.057, 3.44e-06, 7.00e-12),
    (400_000.0, 995.825, 1.45e-06, 2.80e-12),
    (450_000.0, 998.225, 6.45e-07, 1.18e-12),
    (500_000.0, 999.236, 3.02e-07, 5.21e-13),
    (550_000.0, 999.667, 1.51e-07, 2.38e-13),
    (600_000.0, 999.853, 8.21e-08, 1.14e-13),
    (650_000.0, 999.934, 4.89e-08, 5.71e-14),
    (700_000.0, 999.970, 3.19e-08, 3.07e-14),
    (750_000.0, 999.986, 2.26e-08, 1.79e-14),
    (800_000.0, 999.994, 1.70e-08, 1.14e-14),
    (850_000.0, 999.997, 1.34e-08, 7.82e-15),
    (900_000.0, 999.999, 1.09e-08, 5.76e-15),
    (950_000.0, 999.999, 9.00e-09, 4.45e-15),
    (1_000_000.0, 1000.000, 7.51e-09, 3.56e-15),
];

#[test]
fn matches_the_cpp_vulcan_table_above_85_km() {
    for (z_m, t_k, p_pa, rho) in CPP_ROWS {
        assert!((temperature_k(z_m) - t_k).abs() < 2e-3, "T at {z_m} m");
        // Three digits, and the C++ interpolates linearly between 5 km
        // rows where this interpolates the standard's knots smoothly.
        assert_rel("pressure", z_m, pressure_pa(z_m), p_pa, 1.5e-2);
        assert_rel("density", z_m, density_kgpm3(z_m), rho, 1.5e-2);
    }
}

#[test]
fn has_kinetic_temperature_from_80_to_86_km() {
    // The C++ Vulcan's 188.893 K at 85 km is the molecular-scale
    // temperature; the kinetic temperature is that times the standard's
    // Table 8 ratio M / M₀ = 0.999694, and only it is continuous with the
    // standard's 186.8673 K at 86 km.
    assert!((temperature_k(85_000.0) - 188.893 * 0.999_694).abs() < 2e-3);
    assert!((pressure_pa(85_000.0) - 4.46e-1).abs() < 5e-4);
}

#[test]
fn ports_the_cpp_vulcan_cases() {
    let sea = state(0.0);
    assert!((sea.temperature_k - 288.15).abs() < 1e-12);
    assert!((sea.pressure_pa - 101_325.0).abs() < 1e-9);
    assert!((sea.density_kgpm3 - 1.225).abs() < 2e-6);
    assert!((sea.speed_of_sound_mps - 340.294).abs() < 1e-3);
    assert_eq!(sea.gravity_mps2, G0_MPS2);
    assert!((sea.dynamic_viscosity_pas - 1.789_4e-5).abs() < 1e-9);

    assert!((temperature_k(10_000.0) - 223.252).abs() < 1e-3);
    assert!((pressure_pa(10_000.0) - 26_499.9).abs() < 0.1);
    assert!((density_kgpm3(10_000.0) - 0.413_51).abs() < 1e-5);
    assert!((speed_of_sound_mps(10_000.0) - 299.532).abs() < 1e-3);

    assert!((temperature_k(50_000.0) - 270.65).abs() < 1e-9);
    assert!((pressure_pa(50_000.0) - 79.779).abs() < 1e-3);
    assert!((density_kgpm3(50_000.0) - 1.026_9e-3).abs() < 1e-7);

    let s20 = state(20_000.0);
    assert!((s20.pressure_pa - 5_529.3).abs() < 0.1);
    assert!((s20.dynamic_viscosity_pas - 1.421_6e-5).abs() < 1e-9);

    // Strictly between the 7.0 and 7.5 km values, as the C++ checks.
    let t = temperature_k(7_250.0);
    assert!(t > temperature_k(7_500.0) && t < temperature_k(7_000.0));
}

/// Every altitude at which a formula or table segment changes, in m.
fn boundaries_m() -> Vec<f64> {
    let mut z: Vec<f64> = [11_000.0, 20_000.0, 32_000.0, 47_000.0, 51_000.0, 71_000.0]
        .into_iter()
        .map(geometric_altitude_m)
        .collect();
    z.extend((0..13).map(|i| 80_000.0 + 500.0 * f64::from(i)));
    z.extend([91_000.0, 110_000.0, 120_000.0]);
    z.extend(
        [
            93.0, 100.0, 107.0, 114.0, 121.0, 128.0, 135.0, 142.0, 150.0, 160.0, 170.0, 180.0,
        ]
        .into_iter()
        .chain([
            190.0, 200.0, 220.0, 260.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0, 900.0,
        ])
        .map(|km| km * 1000.0),
    );
    z
}

#[test]
fn is_continuous_at_every_boundary() {
    for z_m in boundaries_m() {
        let (below, above) = (state(z_m - 1e-6), state(z_m + 1e-6));
        // The standard prints its 86 km temperature, 186.8673 K, to seven
        // digits, and its ellipse constants meet the 240 K of 110 km to
        // 3e-4 K, so the sides agree to that.
        let rel = if z_m == 110_000.0 { 2e-6 } else { 5e-8 };
        for (name, b, a) in [
            ("temperature", below.temperature_k, above.temperature_k),
            ("pressure", below.pressure_pa, above.pressure_pa),
            ("density", below.density_kgpm3, above.density_kgpm3),
        ] {
            assert_rel(name, z_m, a, b, rel);
        }
    }
}

#[test]
fn holds_its_end_values_outside_its_range() {
    for (outside, end) in [(-20_000.0, MIN_ALTITUDE_M), (5.0e6, MAX_ALTITUDE_M)] {
        let (o, e) = (state(outside), state(end));
        assert_eq!(o.temperature_k, e.temperature_k);
        assert_eq!(o.pressure_pa, e.pressure_pa);
        assert_eq!(o.density_kgpm3, e.density_kgpm3);
        assert!(
            o.gravity_mps2 != e.gravity_mps2,
            "gravity follows the inverse square"
        );
    }
}

#[test]
fn converts_geometric_and_geopotential_altitude() {
    // 86 km geometric is the standard's 84.852 km'.
    assert!((geopotential_altitude_m(86_000.0) - 84_852.05).abs() < 0.01);
    for z_m in [-5_000.0, 0.0, 11_019.0, 86_000.0, 1.0e6] {
        let back = geometric_altitude_m(geopotential_altitude_m(z_m));
        assert!((back - z_m).abs() < 1e-9 * z_m.abs().max(1.0));
    }
    // Gravity falls with the inverse square: 9.5466 m/s² at 86 km (Table I).
    assert!((gravity_mps2(86_000.0) - 9.546_6).abs() < 5e-5);
}

#[test]
fn traces_with_derivatives_in_every_layer() {
    // Logarithms of pressure and density keep the finite-difference check
    // meaningful where they are tiny.
    let m = model!(|x| {
        let s = state(x[0]);
        vec![
            s.temperature_k,
            s.pressure_pa.ln(),
            s.density_kgpm3.ln(),
            s.speed_of_sound_mps,
            s.gravity_mps2,
            s.dynamic_viscosity_pas * 1e5,
            temperature_k(x[0]) + pressure_pa(x[0]).ln() + density_kgpm3(x[0]).ln(),
            speed_of_sound_mps(x[0]) + dynamic_viscosity_pas(x[0]) * 1e5,
        ]
    });
    let points: Vec<Vec<f64>> = [
        -3.0, 5.0, 15.0, 25.0, 40.0, 49.0, 60.0, 75.0, 82.3, 88.0, 95.0, 115.0, 130.0, 175.0,
        450.0, 950.0,
    ]
    .iter()
    .map(|km| vec![km * 1000.0])
    .collect();
    let points: Vec<&[f64]> = points.iter().map(Vec::as_slice).collect();
    let options = Options {
        values: Tolerance {
            abs: 1e-12,
            rel: 1e-11,
        },
        ..Options::default()
    };
    assert_differentiable(&m, &points, &options);
}

#[test]
fn matches_the_tabulated_standard_between_the_knots() {
    // Every 5 km row above 86 km that is not a knot, from PDAS's tables
    // of the standard: the interpolation between knots holds the printed
    // five digits.
    for &(z_km, t_k, p_pa, rho_kgpm3) in UPPER {
        let z_m = z_km * 1000.0;
        assert!((temperature_k(z_m) - t_k).abs() < 1e-3, "T at {z_km} km");
        assert_rel("pressure", z_m, pressure_pa(z_m), p_pa, 1e-4);
        assert_rel("density", z_m, density_kgpm3(z_m), rho_kgpm3, 1e-4);
    }
}
