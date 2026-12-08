//! Point mass, zonal and spherical-harmonic gravity against the mpmath
//! reference and each other, with the C++ Vulcan's cases ported.

use atlas::linalg::Vector3;
use vulcan::constants::earth::{EGM2008_C20, EGM2008_C30, EGM2008_C40, EGM2008_GM_M3PS2};
use vulcan::gravity::{
    HarmonicsError, SphericalHarmonics, Zonal, egm96, egm2008, point_mass_acceleration_mps2,
    point_mass_potential_m2ps2,
};

use crate::mpmath_reference::{EGM96_70, EGM2008_12, EGM2008_70, Row, ZONAL};

const fn vector(v: [f64; 3]) -> Vector3<f64> {
    Vector3::new(v[0], v[1], v[2])
}

/// Compares a model to reference rows: acceleration to `accel_mps2` per
/// component, potential to `rel` of its value.
fn check(
    name: &str,
    rows: &[Row],
    accel: impl Fn(&Vector3<f64>) -> Vector3<f64>,
    potential: impl Fn(&Vector3<f64>) -> f64,
    accel_mps2: f64,
    rel: f64,
) {
    for &(p, a, u) in rows {
        let r = vector(p);
        let got = accel(&r);
        let err = (got - vector(a)).amax();
        assert!(err < accel_mps2, "{name} at {p:?}: {got:?} vs {a:?}");
        let got = potential(&r);
        assert!(
            (got - u).abs() < rel * u.abs(),
            "{name} potential at {p:?}: {got} vs {u}"
        );
    }
}

#[test]
fn spherical_harmonics_match_the_reference() {
    // The reference's acceleration is a numerical gradient good to far
    // better than this; 1e-13 m/s² is about ten roundings of 10 m/s².
    // The potential sums 2556 terms: a few roundings of 6e7 m²/s².
    let egm2008 = SphericalHarmonics::EGM2008;
    check(
        "EGM2008 70",
        EGM2008_70,
        |r| egm2008.acceleration_mps2(r),
        |r| egm2008.potential_m2ps2(r),
        1e-13,
        1e-14,
    );
    let egm2008_12 = egm2008.truncated(12);
    check(
        "EGM2008 12",
        EGM2008_12,
        |r| egm2008_12.acceleration_mps2(r),
        |r| egm2008_12.potential_m2ps2(r),
        1e-13,
        1e-14,
    );
    let egm96 = SphericalHarmonics::EGM96;
    check(
        "EGM96 70",
        EGM96_70,
        |r| egm96.acceleration_mps2(r),
        |r| egm96.potential_m2ps2(r),
        1e-13,
        1e-14,
    );
}

/// EGM2008's `C̄₀₀` and `C̄₂₀` to `C̄₄₀` alone, as a degree-4 table.
const fn zonal_tables() -> ([f64; 15], [f64; 15]) {
    let mut c = [0.0; 15];
    c[0] = 1.0;
    c[3] = EGM2008_C20;
    c[6] = EGM2008_C30;
    c[10] = EGM2008_C40;
    (c, [0.0; 15])
}

#[test]
fn zonal_matches_the_reference_and_spherical_harmonics() {
    let zonal = Zonal::EGM2008;
    check(
        "zonal",
        ZONAL,
        |r| zonal.acceleration_mps2(r),
        |r| zonal.potential_m2ps2(r),
        1e-13,
        1e-15,
    );
    let (c, s) = zonal_tables();
    let harmonics =
        SphericalHarmonics::new(egm2008::GM_M3PS2, egm2008::RADIUS_M, 4, &c, &s).unwrap();
    check(
        "zonal harmonics",
        ZONAL,
        |r| harmonics.acceleration_mps2(r),
        |r| harmonics.potential_m2ps2(r),
        1e-13,
        1e-15,
    );
}

#[test]
fn zonal_j2_is_the_degree_2_truncation() {
    let (mut c, s) = zonal_tables();
    c[6] = 0.0;
    c[10] = 0.0;
    let harmonics =
        SphericalHarmonics::new(egm2008::GM_M3PS2, egm2008::RADIUS_M, 2, &c, &s).unwrap();
    for &(p, _, _) in ZONAL {
        let r = vector(p);
        let j2 = Zonal::EGM2008_J2.acceleration_mps2(&r);
        assert!((j2 - harmonics.acceleration_mps2(&r)).amax() < 1e-14);
        let u = Zonal::EGM2008_J2.potential_m2ps2(&r);
        assert!((u - harmonics.potential_m2ps2(&r)).abs() < 1e-15 * u.abs());
    }
}

#[test]
fn degree_0_is_the_point_mass() {
    let monopole = SphericalHarmonics::EGM2008.truncated(0);
    let none = Zonal {
        j2: 0.0,
        j3: 0.0,
        j4: 0.0,
        ..Zonal::EGM2008
    };
    for &(p, _, _) in EGM2008_70 {
        let r = vector(p);
        let point = point_mass_acceleration_mps2(&r, EGM2008_GM_M3PS2);
        assert!((monopole.acceleration_mps2(&r) - point).amax() < 1e-14);
        assert!((none.acceleration_mps2(&r) - point).amax() < 1e-14);
        let u = point_mass_potential_m2ps2(&r, EGM2008_GM_M3PS2);
        assert!((monopole.potential_m2ps2(&r) - u).abs() < 1e-15 * u.abs());
        assert!((none.potential_m2ps2(&r) - u).abs() < 1e-15 * u.abs());
    }
}

#[test]
fn truncation_never_goes_past_the_tables() {
    let model = SphericalHarmonics::EGM2008;
    assert_eq!(model.truncated(500).degree(), egm2008::DEGREE);
    assert_eq!(model.truncated(12).degree(), 12);
    assert_eq!(model.gm_m3ps2().to_bits(), egm2008::GM_M3PS2.to_bits());
    assert_eq!(model.radius_m().to_bits(), egm2008::RADIUS_M.to_bits());
}

#[test]
fn new_refuses_tables_that_do_not_reach_the_degree() {
    let (c, s) = zonal_tables();
    let (gm, radius) = (egm2008::GM_M3PS2, egm2008::RADIUS_M);
    // Degree 4 needs 15 terms; the zonal tables hold them.
    assert!(SphericalHarmonics::new(gm, radius, 4, &c, &s).is_ok());
    assert_eq!(
        SphericalHarmonics::new(gm, radius, 5, &c, &s),
        Err(HarmonicsError::TablesTooShort {
            needed: 21,
            len: c.len()
        })
    );
    assert_eq!(
        SphericalHarmonics::new(gm, radius, 2, &c, &s[..10]),
        Err(HarmonicsError::MismatchedTables { c: c.len(), s: 10 })
    );
    // A degree whose term count overflows is refused, not wrapped.
    assert!(matches!(
        SphericalHarmonics::new(gm, radius, usize::MAX, &c, &s),
        Err(HarmonicsError::TablesTooShort {
            needed: usize::MAX,
            ..
        })
    ));
    // The published models pass their own check.
    let m = SphericalHarmonics::EGM96;
    assert!(
        SphericalHarmonics::new(m.gm_m3ps2(), m.radius_m(), m.degree(), &egm96::C, &egm96::S)
            .is_ok()
    );
}

#[test]
fn every_model_is_singular_at_the_center() {
    let center = Vector3::<f64>::zeros();
    assert!(
        point_mass_acceleration_mps2(&center, EGM2008_GM_M3PS2)
            .x
            .is_nan()
    );
    assert!(point_mass_potential_m2ps2(&center, EGM2008_GM_M3PS2).is_infinite());
    assert!(Zonal::EGM2008.acceleration_mps2(&center).x.is_nan());
    assert!(
        SphericalHarmonics::EGM2008
            .truncated(8)
            .potential_m2ps2(&center)
            .is_nan()
    );
}

#[test]
#[allow(clippy::float_cmp)] // The tables copy the published digits.
fn tables_hold_the_published_low_degree_terms() {
    assert_eq!(egm2008::C[3], EGM2008_C20);
    assert_eq!(egm2008::C[6], EGM2008_C30);
    assert_eq!(egm2008::C[10], EGM2008_C40);
    assert_eq!(egm2008::GM_M3PS2, EGM2008_GM_M3PS2);
    // EGM96's C̄₂₀ (Lemoine et al., 1998, tide-free).
    assert_eq!(egm96::C[3], -0.484_165_371_736e-3);
    // Degree 1 is zero: the origin is the center of mass.
    for i in 1..3 {
        assert_eq!((egm2008::C[i], egm2008::S[i]), (0.0, 0.0));
        assert_eq!((egm96::C[i], egm96::S[i]), (0.0, 0.0));
    }
}

#[test]
fn point_mass_follows_the_inverse_square_law() {
    // The C++ Vulcan's cases.
    let gm = EGM2008_GM_M3PS2;
    let surface = Vector3::new(6_378_137.0, 0.0, 0.0);
    let g = point_mass_acceleration_mps2(&surface, gm);
    assert!((g.norm() - 9.8).abs() < 0.1);
    assert!(g.dot(&surface) < 0.0);
    let far = point_mass_acceleration_mps2(&(surface * 2.0), gm);
    assert!((g.norm() / far.norm() - 4.0).abs() < 1e-12);
    let leo = Vector3::new(6_778_137.0, 0.0, 0.0);
    assert!((point_mass_acceleration_mps2(&leo, gm).norm() - 8.7).abs() < 0.1);
    let geo = Vector3::new(42_164_000.0, 0.0, 0.0);
    assert!((point_mass_acceleration_mps2(&geo, gm).norm() - 0.224).abs() < 0.01);
    let u = point_mass_potential_m2ps2(&surface, gm);
    assert!((u + gm / 6_378_137.0).abs() < 1e-7);
}

#[test]
#[allow(clippy::float_cmp)] // J₂ alone gives exactly zero on the equator.
fn j3_makes_the_north_and_south_differ() {
    // J₃ < 0 points the pear's stem north: gravity is stronger at the
    // south pole than the north at the same radius.
    let north = Zonal::EGM2008.acceleration_mps2(&Vector3::new(0.0, 0.0, 6.4e6));
    let south = Zonal::EGM2008.acceleration_mps2(&Vector3::new(0.0, 0.0, -6.4e6));
    assert!(south.z > 0.0 && north.z < 0.0);
    assert!(south.z - north.z.abs() < 0.0);
    // J₃ also pulls along z on the equator, which J₂ does not.
    let equator = Vector3::new(6_378_137.0, 0.0, 0.0);
    assert!(Zonal::EGM2008.acceleration_mps2(&equator).z.abs() > 3e-5);
    assert_eq!(Zonal::EGM2008_J2.acceleration_mps2(&equator).z, 0.0);
}

#[test]
fn j2_strengthens_gravity_at_the_equator() {
    // At the same radius J₂ adds 1.5 J₂ (R / r)² of the point mass at the
    // equator and takes away 3 J₂ (R / r)² at the poles.
    let r = 6.4e6;
    let gm = Zonal::EGM2008_J2.gm_m3ps2;
    let q2 = (Zonal::EGM2008_J2.radius_m / r).powi(2);
    let point = gm / (r * r);
    let equator = Zonal::EGM2008_J2.acceleration_mps2(&Vector3::new(r, 0.0, 0.0));
    let pole = Zonal::EGM2008_J2.acceleration_mps2(&Vector3::new(0.0, 0.0, r));
    let j2 = Zonal::EGM2008_J2.j2;
    assert!((equator.x + point * (1.0 + 1.5 * j2 * q2)).abs() < 1e-13);
    assert!((pole.z + point * (1.0 - 3.0 * j2 * q2)).abs() < 1e-13);
}
