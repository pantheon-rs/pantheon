//! Classical and modified equinoctial elements.

use core::f64::consts::PI;

use atlas::linalg::Vector3;
use mercury::model;
use mercury::testing::{Options, assert_differentiable};
use vulcan::orbital::InertialState;
use vulcan::orbital::elements::OrbitalElements;
use vulcan::orbital::equinoctial::ModifiedEquinoctial;

/// Vallado's `GM` for the Earth, in m³/s².
const GM: f64 = 3.986_004_418e14;

fn km(x: f64, y: f64, z: f64) -> Vector3<f64> {
    Vector3::new(x, y, z) * 1000.0
}

fn assert_state_close(a: &InertialState<f64>, b: &InertialState<f64>, rel: f64, what: &str) {
    let dr = (a.r_m - b.r_m).norm() / b.r_m.norm();
    let dv = (a.v_mps - b.v_mps).norm() / b.v_mps.norm();
    assert!(dr <= rel && dv <= rel, "{what}: dr {dr:e}, dv {dv:e}");
}

/// The angle between two angles, through the wrap.
fn angle_gap(a: f64, b: f64) -> f64 {
    let d = (a - b).rem_euclid(2.0 * PI);
    d.min(2.0 * PI - d)
}

/// Vallado, *Fundamentals of Astrodynamics and Applications*, 4th ed.,
/// example 2-5 (rv2coe), to the digits printed there.
#[test]
fn vallado_example_2_5() {
    let state = InertialState {
        r_m: km(6524.834, 6862.875, 6448.296),
        v_mps: km(4.901_327, 5.533_756, -1.976_341),
    };
    let oe = OrbitalElements::from_state(&state, GM);
    let p = oe.semi_major_axis_m * (1.0 - oe.eccentricity.powi(2));
    assert!((p / 1000.0 - 11_067.790).abs() < 0.01, "p {p}");
    assert!((oe.semi_major_axis_m / 1000.0 - 36_127.343).abs() < 0.01);
    assert!((oe.eccentricity - 0.832_853).abs() < 1e-6);
    for (got, deg) in [
        (oe.inclination_rad, 87.870),
        (oe.raan_rad, 227.898),
        (oe.arg_periapsis_rad, 53.385),
        (oe.true_anomaly_rad, 92.335),
    ] {
        assert!(
            (got.to_degrees() - deg).abs() < 1e-3,
            "{} vs {deg}",
            got.to_degrees()
        );
    }
}

/// Vallado example 2-6 (coe2rv), to the digits printed there.
#[test]
fn vallado_example_2_6() {
    let (p_m, e) = (11_067_790.0, 0.832_85);
    let oe = OrbitalElements {
        semi_major_axis_m: p_m / (1.0 - e * e),
        eccentricity: e,
        inclination_rad: 87.87_f64.to_radians(),
        raan_rad: 227.89_f64.to_radians(),
        arg_periapsis_rad: 53.38_f64.to_radians(),
        true_anomaly_rad: 92.335_f64.to_radians(),
    };
    let state = oe.to_state(GM);
    assert!((state.r_m - km(6525.368, 6861.532, 6449.119)).norm() < 1.0);
    assert!((state.v_mps - km(4.902_279, 5.533_140, -1.975_710)).norm() < 1e-3);
}

const ECCENTRICITIES: [f64; 8] = [0.0, 1e-14, 1e-6, 0.1, 0.7, 0.99, 1.5, 4.0];
const INCLINATIONS: [f64; 7] = [0.0, 1e-14, 1e-4, 0.9, PI / 2.0, 2.6, PI];

fn elements(e: f64, i: f64) -> OrbitalElements<f64> {
    // Hyperbolas take a negative semi-major axis and a true anomaly
    // inside their asymptotes.
    let a = if e < 1.0 { 9.0e6 } else { -9.0e6 };
    OrbitalElements {
        semi_major_axis_m: a,
        eccentricity: e,
        inclination_rad: i,
        raan_rad: 4.0,
        arg_periapsis_rad: 2.2,
        true_anomaly_rad: 0.8,
    }
}

/// State to elements and back, over every eccentricity and inclination
/// including the circular, equatorial, retrograde and hyperbolic ones.
#[test]
fn classical_round_trip_through_every_singularity() {
    for e in ECCENTRICITIES {
        for i in INCLINATIONS {
            let state = elements(e, i).to_state(GM);
            let back = OrbitalElements::from_state(&state, GM).to_state(GM);
            assert_state_close(&back, &state, 1e-12, &format!("e {e}, i {i}"));
        }
    }
}

/// Away from the singular orbits every element comes back.
#[test]
fn classical_elements_round_trip() {
    for e in [1e-6, 0.1, 0.7, 0.99, 1.5, 4.0] {
        for i in [1e-4, 0.9, PI / 2.0, 2.6] {
            let oe = elements(e, i);
            let back = OrbitalElements::from_state(&oe.to_state(GM), GM);
            let what = format!("e {e}, i {i}");
            let tol = 1e-15 / e.min(1e-4) + 1e-12;
            assert!(
                (back.semi_major_axis_m / oe.semi_major_axis_m - 1.0).abs() < 1e-12,
                "{what}"
            );
            assert!((back.eccentricity - e).abs() < 1e-14, "{what}");
            assert!((back.inclination_rad - i).abs() < 1e-14, "{what}");
            assert!(angle_gap(back.raan_rad, oe.raan_rad) < tol, "{what}");
            assert!(
                angle_gap(back.arg_periapsis_rad, oe.arg_periapsis_rad) < tol,
                "{what}"
            );
            assert!(
                angle_gap(back.true_anomaly_rad, oe.true_anomaly_rad) < tol,
                "{what}"
            );
        }
    }
}

/// The documented conventions where the classical angles vanish.
#[test]
fn singular_conventions() {
    let circular_inclined = OrbitalElements::from_state(&elements(0.0, 0.9).to_state(GM), GM);
    assert!(circular_inclined.arg_periapsis_rad.abs() < 1e-15);
    // ν is then the argument of latitude, ω + ν.
    assert!(angle_gap(circular_inclined.true_anomaly_rad, 2.2 + 0.8) < 1e-12);
    assert!(angle_gap(circular_inclined.raan_rad, 4.0) < 1e-12);

    let equatorial = OrbitalElements::from_state(&elements(0.1, 0.0).to_state(GM), GM);
    assert!(equatorial.raan_rad.abs() < 1e-15);
    // ω is then the longitude of periapsis, Ω + ω.
    assert!(angle_gap(equatorial.arg_periapsis_rad, 4.0 + 2.2) < 1e-12);

    let both = OrbitalElements::from_state(&elements(0.0, 0.0).to_state(GM), GM);
    assert!(both.raan_rad.abs() < 1e-15 && both.arg_periapsis_rad.abs() < 1e-15);
    // ν is then the true longitude, Ω + ω + ν.
    assert!(angle_gap(both.true_anomaly_rad, 4.0 + 2.2 + 0.8) < 1e-12);
}

/// The C++ Vulcan's case: the ISS-like circular orbit at 51.6°.
#[test]
fn cpp_vulcan_circular_orbit() {
    let r = 6.778e6;
    let speed = (GM / r).sqrt();
    let i = 51.6_f64.to_radians();
    let state = InertialState {
        r_m: Vector3::new(r, 0.0, 0.0),
        v_mps: Vector3::new(0.0, speed * i.cos(), speed * i.sin()),
    };
    let oe = OrbitalElements::from_state(&state, GM);
    assert!((oe.semi_major_axis_m - r).abs() < 1e-6);
    assert!(oe.eccentricity < 1e-12);
    assert!((oe.inclination_rad - i).abs() < 1e-14);
    assert!(oe.raan_rad.abs() < 1e-14);
}

#[test]
fn equinoctial_agrees_with_classical() {
    for e in ECCENTRICITIES {
        // The equinoctial set's one singularity is i = π.
        for i in &INCLINATIONS[..6] {
            let oe = elements(e, *i);
            let what = format!("e {e}, i {i}");
            let mee = ModifiedEquinoctial::from_classical(&oe);
            assert_state_close(&mee.to_state(GM), &oe.to_state(GM), 1e-13, &what);
            let from_state = ModifiedEquinoctial::from_state(&oe.to_state(GM), GM);
            assert_state_close(&from_state.to_state(GM), &oe.to_state(GM), 1e-13, &what);
            assert!((from_state.semi_latus_rectum_m / mee.semi_latus_rectum_m - 1.0).abs() < 1e-13);
            for (a, b) in [
                (from_state.f, mee.f),
                (from_state.g, mee.g),
                (from_state.h, mee.h),
                (from_state.k, mee.k),
            ] {
                assert!((a - b).abs() < 1e-13, "{what}: {a} vs {b}");
            }
            assert!(angle_gap(from_state.true_longitude_rad, mee.true_longitude_rad) < 1e-13);
            let classical = mee.to_classical().to_state(GM);
            assert_state_close(&classical, &oe.to_state(GM), 1e-13, &what);
        }
    }
}

/// A state that spans no plane has no elements: `e = 1` with arbitrary
/// angles classically, NaN equinoctially, as documented.
#[test]
fn rectilinear_states_have_no_elements() {
    let radial = InertialState {
        r_m: km(7_000.0, 0.0, 0.0),
        v_mps: Vector3::new(3_000.0, 0.0, 0.0),
    };
    let oe = OrbitalElements::from_state(&radial, GM);
    assert!((oe.eccentricity - 1.0).abs() < 1e-12, "{oe:?}");
    let mee = ModifiedEquinoctial::from_state(&radial, GM);
    assert!(mee.h.is_nan() && mee.k.is_nan(), "{mee:?}");
}

/// Both routes to the classical elements call an orbit equatorial at the
/// same inclination, prograde or retrograde, so they pick the same node.
#[test]
fn equatorial_threshold_is_the_same_on_both_routes() {
    for i in [0.6e-12, 1.5e-12, 3e-12, PI - 3e-12, PI - 1.5e-12] {
        let state = elements(0.3, i).to_state(GM);
        let direct = OrbitalElements::from_state(&state, GM);
        let via = ModifiedEquinoctial::from_state(&state, GM).to_classical();
        assert!(
            angle_gap(direct.raan_rad, via.raan_rad) < 1e-6,
            "i {i}: {} vs {}",
            direct.raan_rad,
            via.raan_rad
        );
    }
}

/// Near the retrograde pole `1 + cos i` cancels; the elements come from
/// the other half-angle form there and still round-trip.
#[test]
fn equinoctial_holds_near_the_retrograde_pole() {
    for i in [PI - 1e-6, PI - 1e-9] {
        for e in [0.0, 0.3] {
            let oe = elements(e, i);
            let what = format!("e {e}, i π − {}", PI - i);
            let state = oe.to_state(GM);
            let mee = ModifiedEquinoctial::from_state(&state, GM);
            let want = ModifiedEquinoctial::from_classical(&oe);
            for (a, b) in [(mee.h, want.h), (mee.k, want.k)] {
                assert!((a / b - 1.0).abs() < 1e-6, "{what}: {a} vs {b}");
            }
            assert_state_close(&mee.to_state(GM), &state, 1e-9, &what);
        }
    }
    // And the prograde equatorial orbit is still exact.
    let mee = ModifiedEquinoctial::from_state(&elements(0.1, 0.0).to_state(GM), GM);
    assert_eq!((mee.h, mee.k), (0.0, 0.0));
}

/// A parabola, where the classical semi-major axis is infinite, is an
/// ordinary orbit to the equinoctial elements.
#[test]
fn equinoctial_handles_a_parabola() {
    let r = 7.0e6;
    let state = InertialState {
        r_m: Vector3::new(r, 0.0, 0.0),
        v_mps: Vector3::new(0.0, (2.0 * GM / r).sqrt(), 0.0),
    };
    let mee = ModifiedEquinoctial::from_state(&state, GM);
    assert!((mee.f.hypot(mee.g) - 1.0).abs() < 1e-15);
    assert!((mee.semi_latus_rectum_m - 2.0 * r).abs() < 1e-6);
    assert_state_close(&mee.to_state(GM), &state, 1e-15, "parabola");
}

/// Positions in Mm and speeds in km/s, so finite differences see
/// well-scaled inputs.
fn state<T: atlas::Float>(x: &[T]) -> InertialState<T> {
    InertialState {
        r_m: Vector3::new(x[0], x[1], x[2]).map(|c| c * 1e6),
        v_mps: Vector3::new(x[3], x[4], x[5]).map(|c| c * 1e3),
    }
}

const STATES: [&[f64]; 3] = [
    &[6.5, 0.4, 1.2, -0.5, 7.1, 2.0],
    &[-4.0, 9.0, -2.0, -5.0, -1.5, 3.5],
    &[30.0, -20.0, 5.0, 2.0, 2.5, 0.5],
];

#[test]
fn classical_elements_trace() {
    let m = model!(|x| {
        let oe = OrbitalElements::from_state(&state(x), GM);
        vec![
            oe.semi_major_axis_m / 1e6,
            oe.eccentricity,
            oe.inclination_rad,
            oe.raan_rad,
            oe.arg_periapsis_rad,
            oe.true_anomaly_rad,
        ]
    });
    assert_differentiable(&m, &STATES, &Options::default());
    let m = model!(|x| {
        let back = OrbitalElements {
            semi_major_axis_m: x[0] * 1e6,
            eccentricity: x[1],
            inclination_rad: x[2],
            raan_rad: x[3],
            arg_periapsis_rad: x[4],
            true_anomaly_rad: x[5],
        }
        .to_state(GM);
        let mut out: Vec<_> = back.r_m.iter().map(|&c| c / 1e6).collect();
        out.extend(back.v_mps.iter().map(|&c| c / 1e3));
        out
    });
    assert_differentiable(&m, &ELEMENTS, &Options::default());
}

/// Elements as `a` (Mm), `e`, `i`, `Ω`, `ω`, `ν`, including a hyperbola
/// and a near-equatorial orbit; the equinoctial trace builds its own set
/// from them.
const ELEMENTS: [&[f64]; 3] = [
    &[7.0, 0.01, 0.9, 4.0, 2.2, 0.8],
    &[-12.0, 1.4, 2.5, 1.0, 5.0, 0.3],
    &[26.0, 0.6, 0.001, 0.5, 0.2, 4.0],
];

#[test]
fn equinoctial_elements_trace() {
    let m = model!(|x| {
        let mee = ModifiedEquinoctial::from_state(&state(x), GM);
        let classical = mee.to_classical();
        vec![
            mee.semi_latus_rectum_m / 1e6,
            mee.f,
            mee.g,
            mee.h,
            mee.k,
            mee.true_longitude_rad,
            classical.semi_major_axis_m / 1e6,
            classical.raan_rad,
            classical.arg_periapsis_rad,
            classical.true_anomaly_rad,
        ]
    });
    assert_differentiable(&m, &STATES, &Options::default());
    let m = model!(|x| {
        let mee = ModifiedEquinoctial {
            semi_latus_rectum_m: x[0].abs() * 1e6,
            f: x[1] * x[3].cos(),
            g: x[1] * x[3].sin(),
            h: (x[2] * 0.5).tan() * x[4].cos(),
            k: (x[2] * 0.5).tan() * x[4].sin(),
            true_longitude_rad: x[5],
        };
        let back = mee.to_state(GM);
        let mut out: Vec<_> = back.r_m.iter().map(|&c| c / 1e6).collect();
        out.extend(back.v_mps.iter().map(|&c| c / 1e3));
        out
    });
    assert_differentiable(&m, &ELEMENTS, &Options::default());
    let m = model!(|x| {
        let mee = ModifiedEquinoctial::from_classical(&OrbitalElements {
            semi_major_axis_m: x[0] * 1e6,
            eccentricity: x[1],
            inclination_rad: x[2],
            raan_rad: x[3],
            arg_periapsis_rad: x[4],
            true_anomaly_rad: x[5],
        });
        vec![
            mee.semi_latus_rectum_m / 1e6,
            mee.f,
            mee.g,
            mee.h,
            mee.k,
            mee.true_longitude_rad,
        ]
    });
    assert_differentiable(&m, &ELEMENTS, &Options::default());
}
