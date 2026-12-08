//! Universal-variable propagation against Kepler's equation for each
//! conic, solved independently here.

use core::f64::consts::PI;

use atlas::linalg::Vector3;
use mercury::model;
use mercury::testing::{Options, assert_differentiable};
use vulcan::orbital::InertialState;
use vulcan::orbital::anomaly::{mean_to_true, true_to_mean};
use vulcan::orbital::elements::OrbitalElements;
use vulcan::orbital::propagation::{propagate, stumpff};
use vulcan::orbital::quantities::mean_motion_radps;

const GM: f64 = 3.986_004_418e14;

fn km(x: f64, y: f64, z: f64) -> Vector3<f64> {
    Vector3::new(x, y, z) * 1000.0
}

fn assert_state_close(a: &InertialState<f64>, b: &InertialState<f64>, rel: f64, what: &str) {
    let dr = (a.r_m - b.r_m).norm() / b.r_m.norm();
    let dv = (a.v_mps - b.v_mps).norm() / b.v_mps.norm();
    assert!(dr <= rel && dv <= rel, "{what}: dr {dr:e}, dv {dv:e}");
}

/// Periapsis at 7000 km.
fn orbit(e: f64, nu: f64) -> OrbitalElements<f64> {
    OrbitalElements {
        semi_major_axis_m: 7.0e6 / (1.0 - e),
        eccentricity: e,
        inclination_rad: 0.7,
        raan_rad: 1.1,
        arg_periapsis_rad: 2.3,
        true_anomaly_rad: nu,
    }
}

/// Root of an increasing `f` by bisection on `[lo, hi]`.
fn bisect(f: impl Fn(f64) -> f64, mut lo: f64, mut hi: f64) -> f64 {
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if f(mid) < 0.0 { lo = mid } else { hi = mid }
    }
    0.5 * (lo + hi)
}

const TIMES_S: [f64; 9] = [
    1e-3, 1.0, 60.0, 3_600.0, 86_400.0, -5_000.0, -259_200.0, 3.0e7, 1.0e9,
];

#[test]
fn ellipses_follow_keplers_equation() {
    for e in [0.0, 1e-8, 0.1, 0.5, 0.9, 0.99, 0.999] {
        for nu in [0.0, 1.0, 3.0, -2.0] {
            let oe = orbit(e, nu);
            let n = mean_motion_radps(oe.semi_major_axis_m, GM);
            for dt in TIMES_S {
                let m = true_to_mean(nu, e) + n * dt;
                let expected = OrbitalElements {
                    true_anomaly_rad: mean_to_true(m, e),
                    ..oe
                };
                // Kepler's mean anomaly itself carries n·dt's rounding.
                let rel = 1e-12 * (1.0 + (n * dt).abs()) / (1.0 - e);
                assert_state_close(
                    &propagate(&oe.to_state(GM), dt, GM),
                    &expected.to_state(GM),
                    rel,
                    &format!("e {e}, ν {nu}, dt {dt}"),
                );
            }
        }
    }
}

#[test]
#[allow(clippy::many_single_char_names, reason = "the textbook's names")]
fn hyperbolas_follow_the_hyperbolic_keplers_equation() {
    // Closer to 1 this reference, not the propagator, loses digits; the
    // near-parabolic hyperbola is in `forward_then_back_returns`.
    for e in [1.01_f64, 1.5, 3.0, 10.0, 100.0] {
        let limit = (-1.0 / e).acos();
        for nu in [0.0, 0.5 * limit, -0.9 * limit] {
            let oe = orbit(e, nu);
            let a = oe.semi_major_axis_m;
            let n = mean_motion_radps(-a, GM);
            // Perifocal axes, from the state at periapsis.
            let periapsis = OrbitalElements {
                true_anomaly_rad: 0.0,
                ..oe
            }
            .to_state(GM);
            let (p_hat, q_hat) = (periapsis.r_m.normalize(), periapsis.v_mps.normalize());
            let k = ((e - 1.0) / (e + 1.0)).sqrt();
            let h0 = 2.0 * (k * (nu / 2.0).tan()).atanh();
            let m0 = e * h0.sinh() - h0;
            let b = -a * (e * e - 1.0).sqrt();
            for dt in TIMES_S {
                let m = m0 + n * dt;
                let h = bisect(|h| e * h.sinh() - h - m, -50.0, 50.0);
                // Position and velocity straight from H, well conditioned
                // all the way out the asymptote.
                let h_dot = n / (e * h.cosh() - 1.0);
                let expected = InertialState {
                    r_m: p_hat * (a * (h.cosh() - e)) + q_hat * (b * h.sinh()),
                    v_mps: p_hat * (a * h.sinh() * h_dot) + q_hat * (b * h.cosh() * h_dot),
                };
                assert_state_close(
                    &propagate(&oe.to_state(GM), dt, GM),
                    &expected,
                    1e-11,
                    &format!("e {e}, ν {nu}, dt {dt}"),
                );
            }
        }
    }
}

/// Barker's equation, `D + D³/3 = 2 sqrt(GM / p³) t` with `D = tan(ν/2)`.
#[test]
fn parabolas_follow_barkers_equation() {
    let p = 14.0e6;
    for nu in [0.0_f64, 1.0, -2.5] {
        let r0 = p / (1.0 + nu.cos());
        let start = InertialState {
            r_m: Vector3::new(r0 * nu.cos(), r0 * nu.sin(), 0.0),
            v_mps: Vector3::new(-nu.sin(), 1.0 + nu.cos(), 0.0) * (GM / p).sqrt(),
        };
        let barker = |d: f64| d + d * d * d / 3.0;
        for dt in TIMES_S {
            let target = barker((nu / 2.0).tan()) + 2.0 * (GM / p.powi(3)).sqrt() * dt;
            let d = bisect(|d| barker(d) - target, -1e6, 1e6);
            let nu1 = 2.0 * d.atan();
            let r1 = p / (1.0 + nu1.cos());
            let expected = InertialState {
                r_m: Vector3::new(r1 * nu1.cos(), r1 * nu1.sin(), 0.0),
                v_mps: Vector3::new(-nu1.sin(), 1.0 + nu1.cos(), 0.0) * (GM / p).sqrt(),
            };
            assert_state_close(
                &propagate(&start, dt, GM),
                &expected,
                1e-10,
                &format!("ν {nu}, dt {dt}"),
            );
        }
    }
}

/// Vallado, *Fundamentals of Astrodynamics and Applications*, 4th ed.,
/// example 2-4 (KEPLER), to the digits printed there.
#[test]
fn vallado_example_2_4() {
    let start = InertialState {
        r_m: km(1_131.340, -2_282.343, 6_672.423),
        v_mps: km(-5.643_05, 4.303_33, 2.428_79),
    };
    let end = propagate(&start, 40.0 * 60.0, GM);
    assert!(
        (end.r_m - km(-4_219.752_7, 4_363.029_2, -3_958.766_6)).norm() < 1.0,
        "{}",
        end.r_m / 1e3
    );
    assert!(
        (end.v_mps - km(3.689_866, -1.916_735, -6.112_511)).norm() < 1e-3,
        "{}",
        end.v_mps / 1e3
    );
}

#[test]
fn forward_then_back_returns() {
    for (e, nu) in [
        (0.3, 1.0),
        (0.97, 2.0),
        (0.999_999, 0.5),
        (1.000_001, 0.5),
        (2.0, -1.0),
    ] {
        let start = orbit(e, nu).to_state(GM);
        let there = propagate(&start, 12_345.6, GM);
        let back = propagate(&there, -12_345.6, GM);
        assert_state_close(&back, &start, 1e-12, &format!("e {e}"));
        // Energy and angular momentum hold.
        let energy = |s: &InertialState<f64>| s.v_mps.norm_squared() / 2.0 - GM / s.r_m.norm();
        // Relative to the kinetic term, since a near-parabola's energy is
        // near zero.
        let scale = start.v_mps.norm_squared() / 2.0;
        assert!((energy(&there) - energy(&start)).abs() / scale < 1e-12);
        let h = |s: &InertialState<f64>| s.r_m.cross(&s.v_mps);
        assert!((h(&there) - h(&start)).norm() / h(&start).norm() < 1e-12);
    }
}

/// A seeded random grid of conics, true anomalies and signed times, each
/// against an independent solution of Kepler's equation: the anomaly
/// module's for ellipses, bisection on `e sinh H - H` for hyperbolas. Any
/// lane the fixed Laguerre count left unconverged would miss.
#[test]
#[allow(clippy::many_single_char_names, reason = "the textbook's names")]
fn random_conics_converge() {
    // A 64-bit LCG (Knuth's MMIX constants) to uniform [0, 1).
    let mut seed = 0x5eed_u64;
    let mut uniform = || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        #[allow(clippy::cast_precision_loss, reason = "53 bits of 64 suffice")]
        let x = (seed >> 11) as f64 / (1_u64 << 53) as f64;
        x
    };
    for case in 0..2_000 {
        let hyperbolic = case % 2 == 1;
        // e in [0, 0.99) or (1.01, 100], log-spread above 1.
        let e = if hyperbolic {
            1.01 * (100.0_f64 / 1.01).powf(uniform())
        } else {
            0.99 * uniform()
        };
        let limit = if hyperbolic { (-1.0 / e).acos() } else { PI };
        let nu = 0.95 * limit * (2.0 * uniform() - 1.0);
        // |dt| from a millisecond to 30 years, either sign.
        let sign = if uniform() < 0.5 { -1.0 } else { 1.0 };
        let dt = sign * 1e-3 * 1e12_f64.powf(uniform());
        let oe = orbit(e, nu);
        let a = oe.semi_major_axis_m;
        let what = format!("case {case}: e {e}, ν {nu}, dt {dt}");
        let got = propagate(&oe.to_state(GM), dt, GM);
        let expected = if hyperbolic {
            let n = mean_motion_radps(-a, GM);
            let k = ((e - 1.0) / (e + 1.0)).sqrt();
            let h0 = 2.0 * (k * (nu / 2.0).tan()).atanh();
            let m = e * h0.sinh() - h0 + n * dt;
            let h = bisect(|h| e * h.sinh() - h - m, -60.0, 60.0);
            let nu1 = 2.0 * ((h / 2.0).tanh() / k).atan();
            OrbitalElements {
                true_anomaly_rad: nu1,
                ..oe
            }
            .to_state(GM)
        } else {
            let n = mean_motion_radps(a, GM);
            let m = true_to_mean(nu, e) + n * dt;
            OrbitalElements {
                true_anomaly_rad: mean_to_true(m % (2.0 * PI), e),
                ..oe
            }
            .to_state(GM)
        };
        assert_state_close(&got, &expected, 1e-9, &what);
    }
}

/// The Stumpff functions against their closed forms on both sides of the
/// series' edges, and their limits at 0.
#[test]
fn stumpff_functions() {
    let exact = |psi: f64| -> [f64; 2] {
        if psi > 0.0 {
            let s = psi.sqrt();
            [(1.0 - s.cos()) / psi, (s - s.sin()) / (psi * s)]
        } else {
            let s = (-psi).sqrt();
            [(s.cosh() - 1.0) / -psi, (s.sinh() - s) / (-psi * s)]
        }
    };
    for psi in [
        -400.0, -30.0, -1.000_001, -1.0, -0.999_999, 0.999_999, 1.0, 1.000_001, 30.0, 400.0,
    ] {
        let [c2, c3] = stumpff(psi);
        let [e2, e3] = exact(psi);
        assert!(
            (c2 / e2 - 1.0).abs() < 1e-14 && (c3 / e3 - 1.0).abs() < 1e-14,
            "ψ {psi}"
        );
    }
    let [c2, c3] = stumpff(0.0);
    assert!((c2 - 0.5).abs() < 1e-16 && (c3 - 1.0 / 6.0).abs() < 1e-16);
    // A circle of 2π: c₂(4π²) = 0.
    assert!(stumpff(4.0 * PI * PI)[0].abs() < 1e-16);
}

#[test]
fn propagation_traces() {
    let m = model!(|x| {
        let start = InertialState {
            r_m: Vector3::new(x[0], x[1], x[2]).map(|c| c * 1e6),
            v_mps: Vector3::new(x[3], x[4], x[5]).map(|c| c * 1e3),
        };
        let end = propagate(&start, x[6] * 1e3, GM);
        let mut out: Vec<_> = end.r_m.iter().map(|&c| c / 1e6).collect();
        out.extend(end.v_mps.iter().map(|&c| c / 1e3));
        out.extend(stumpff(x[7]));
        out
    });
    let points: [&[f64]; 4] = [
        // Ellipse, hyperbola, near-parabola, backwards.
        &[6.5, 0.4, 1.2, -0.5, 7.1, 2.0, 2.0, 0.5],
        &[7.0, 0.0, 0.0, 0.0, 12.0, 1.0, 5.0, -3.0],
        &[7.0, 0.0, 0.0, 0.0, 10.67, 0.1, 3.0, 2.0],
        &[30.0, -20.0, 5.0, 2.0, 2.5, 0.5, -10.0, -0.5],
    ];
    assert_differentiable(&m, &points, &Options::default());
}
