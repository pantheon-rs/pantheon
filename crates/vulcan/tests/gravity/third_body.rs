//! Third-body pulls against the direct form evaluated at 40 digits, where
//! the f64 direct form loses its digits, and traced through Mercury.

use atlas::linalg::Vector3;
use mercury::model;
use mercury::testing::{Options, assert_differentiable};
use vulcan::constants::sun;
use vulcan::gravity::third_body_acceleration_mps2;

use super::third_body_reference::CASES;

fn vector(v: &[f64]) -> Vector3<f64> {
    Vector3::new(v[0], v[1], v[2])
}

/// The textbook difference of two pulls, in f64.
fn direct(r: &Vector3<f64>, s: &Vector3<f64>, gm: f64) -> Vector3<f64> {
    let d = s - r;
    (d / d.norm().powi(3) - s / s.norm().powi(3)) * gm
}

#[test]
fn battins_form_matches_40_digits() {
    for case in CASES {
        let (r, s, gm, expected) = (
            vector(&case),
            vector(&case[3..]),
            case[6],
            vector(&case[7..]),
        );
        let got = third_body_acceleration_mps2(&r, &s, gm);
        let error = (got - expected).norm() / expected.norm();
        // Near the body the inputs' own rounding, amplified by |s| / |r − s|,
        // sets the floor: 2e-14 for the spacecraft 2,000 km from the Moon.
        assert!(error < 1e-13, "{case:?}: relative error {error:e}");
    }
}

#[test]
fn battins_form_keeps_the_digits_the_direct_form_loses() {
    // A metre from the Earth's center the Sun's tidal pull is 8e-14 m/s²,
    // the difference of two 6e-3 m/s² pulls: f64 keeps five of its digits.
    let case = CASES[5];
    let (r, s, gm, expected) = (
        vector(&case),
        vector(&case[3..]),
        case[6],
        vector(&case[7..]),
    );
    let battin = (third_body_acceleration_mps2(&r, &s, gm) - expected).norm() / expected.norm();
    let textbook = (direct(&r, &s, gm) - expected).norm() / expected.norm();
    assert!(battin < 1e-14, "Battin {battin:e}");
    assert!(textbook > 1e-7, "direct {textbook:e}");
}

#[test]
fn the_tidal_limit_is_twice_along_and_minus_once_across() {
    // Far from the body the pull is GM/s³ (3 (r·ŝ) ŝ − r).
    let s = Vector3::new(sun::AU_M, 0.0, 0.0);
    let gm = sun::GM_M3PS2;
    let tidal = gm / sun::AU_M.powi(3);
    let along = third_body_acceleration_mps2(&Vector3::new(7e6, 0.0, 0.0), &s, gm);
    let across = third_body_acceleration_mps2(&Vector3::new(0.0, 7e6, 0.0), &s, gm);
    assert!((along.x / (2.0 * tidal * 7e6) - 1.0).abs() < 1e-4);
    assert!((across.y / (-tidal * 7e6) - 1.0).abs() < 1e-4);
}

#[test]
fn third_body_traces() {
    // Positions in Mm against the Moon at 384 Mm.
    let m = model!(|x| {
        let r = Vector3::new(x[0], x[1], x[2]).map(|e| e * 1e6);
        let s = Vector3::new(3.6e8, 1.5e8, 4.0e7).map(Into::into);
        third_body_acceleration_mps2(&r, &s, 4.902_800_066e12)
            .iter()
            .map(|&a| a * 1e6)
            .collect()
    });
    let points: [&[f64]; 3] = [
        &[6.778, 0.12, -0.3],
        &[-42.164, 0.0, 0.002],
        &[200.0, -100.0, 30.0],
    ];
    assert_differentiable(&m, &points, &Options::default());
}

#[test]
fn a_zero_third_body_vector_is_not_finite() {
    // As documented: an unset ephemeris gives no pull, not a silent zero.
    let zero = Vector3::new(0.0, 0.0, 0.0);
    let a = third_body_acceleration_mps2(&Vector3::new(7.0e6, 0.0, 0.0), &zero, 4.9e12);
    assert!(a.iter().any(|c| !c.is_finite()), "{a:?}");
}
