//! First- and second-order systems against their continuous responses,
//! and every discretization against `scipy.signal.cont2discrete`.

use atlas::linalg::{LinalgError, SMatrix, Vector2};
use mercury::model;
use mercury::testing::{Options, assert_differentiable};
use vulcan::linear_systems::{
    FirstOrder, MAX_ZOH_HALVINGS, SecondOrder, backward_euler, first_order_step_response,
    forward_euler, peak_overshoot, second_order_step_response, settling_time_s, tustin, zoh,
    zoh_with_halvings,
};

use crate::scipy_reference::{
    critical, double_integrator, overdamped, stiff, third_order, underdamped,
};

fn matrix<const R: usize, const C: usize>(rows: &[[f64; C]; R]) -> SMatrix<f64, R, C> {
    SMatrix::from_fn(|i, j| rows[i][j])
}

fn assert_close<const R: usize, const C: usize>(
    name: &str,
    got: &SMatrix<f64, R, C>,
    want: &[[f64; C]; R],
    tol: f64,
) {
    let want = matrix(want);
    let scale = want.amax().max(1.0);
    assert!(
        (got - want).amax() <= tol * scale,
        "{name}: {got} vs {want}"
    );
}

/// Checks all four discretizations of one `scipy_reference` case.
macro_rules! check_case {
    ($case:ident, $n:literal, $m:literal) => {{
        let a: SMatrix<f64, $n, $n> = matrix(&$case::A);
        let b: SMatrix<f64, $n, $m> = matrix(&$case::B);
        let dt = $case::DT;
        let name = stringify!($case);
        let (ad, bd) = zoh(&a, &b, dt).unwrap();
        assert_close(name, &ad, &$case::ZOH_A, 1e-14);
        assert_close(name, &bd, &$case::ZOH_B, 1e-14);
        let (ad, bd) = tustin(&a, &b, dt).unwrap();
        assert_close(name, &ad, &$case::TUSTIN_A, 1e-15);
        assert_close(name, &bd, &$case::TUSTIN_B, 1e-15);
        let (ad, bd) = forward_euler(&a, &b, dt);
        assert_close(name, &ad, &$case::FORWARD_A, 1e-15);
        assert_close(name, &bd, &$case::FORWARD_B, 1e-15);
        let (ad, bd) = backward_euler(&a, &b, dt).unwrap();
        assert_close(name, &ad, &$case::BACKWARD_A, 1e-15);
        assert_close(name, &bd, &$case::BACKWARD_B, 1e-15);
    }};
}

#[test]
fn discretizations_match_scipy() {
    check_case!(underdamped, 2, 1);
    check_case!(critical, 2, 1);
    check_case!(overdamped, 2, 1);
    check_case!(third_order, 3, 2);
    check_case!(double_integrator, 2, 1);
    check_case!(stiff, 2, 1);
}

#[test]
fn second_order_coefficients_are_the_zoh_of_the_system() {
    // SecondOrder::new in closed form against the reference ZOH of the same
    // (ωₙ = 6, K = 2) system, for every damping regime.
    for (zeta, case_a, case_b) in [
        (0.3, underdamped::ZOH_A, underdamped::ZOH_B),
        (1.0, critical::ZOH_A, critical::ZOH_B),
        (2.5, overdamped::ZOH_A, overdamped::ZOH_B),
    ] {
        let s = SecondOrder::new(6.0, zeta, 2.0, 0.05);
        assert_close("A", &s.a, &case_a, 1e-14);
        assert_close("B", &s.b, &case_b, 1e-14);
    }
    // Damping a hair either side of 1 meets the critical case smoothly.
    let c = SecondOrder::new(6.0, 1.0, 2.0, 0.05);
    for zeta in [1.0 - 1e-6, 1.0 + 1e-6] {
        assert!((SecondOrder::new(6.0, zeta, 2.0, 0.05).a - c.a).amax() < 1e-6);
    }
}

#[test]
fn stiff_overdamped_systems_stay_finite() {
    // ωₙ = 500, ζ = 2, dt = 1 s: w dt ≈ 866, where cosh overflows and
    // e^(-σ dt) = e^(-1000) underflows. The slow pole e^(-(σ-w)dt) ≈
    // e^(-134) is all that is left; the fast one has decayed to nothing.
    let (wn, zeta) = (500.0_f64, 2.0_f64);
    let s = SecondOrder::new(wn, zeta, 1.0, 1.0);
    assert!(s.a.iter().chain(s.b.iter()).all(|e| e.is_finite()), "{s:?}");
    let w = wn * (zeta * zeta - 1.0).sqrt();
    let slow = (-(wn * zeta - w)).exp();
    let want_a00 = slow * (wn * zeta + w) / (2.0 * w);
    assert!(
        (s.a[(0, 0)] - want_a00).abs() <= 1e-12 * want_a00,
        "{}",
        s.a[(0, 0)]
    );
    assert!((s.b[0] - (1.0 - want_a00)).abs() < 1e-15);
    // The step response has long settled.
    let y = second_order_step_response(wn, zeta, 1.0, 10.0);
    assert!((y - 1.0).abs() < 1e-15, "{y}");
}

#[test]
fn discrete_steps_land_on_the_continuous_responses() {
    let (tau, k, dt) = (0.4, 3.0, 0.01);
    let lag = FirstOrder::new(tau, k, dt);
    let mut x = 0.0;
    for n in 1..=300 {
        x = lag.step(x, 1.0);
        let want = first_order_step_response(tau, k, f64::from(n) * dt);
        assert!((x - want).abs() < 1e-14, "{n}: {x} vs {want}");
    }
    // At t = τ the lag is at 1 - 1/e of its gain (the C++ Vulcan's case).
    assert!((first_order_step_response(tau, k, tau) - k * (1.0 - (-1.0_f64).exp())).abs() < 1e-15);

    for zeta in [0.0, 0.2, 0.7, 1.0, 1.0 + 1e-9, 3.0] {
        let (wn, gain) = (10.0, 1.5);
        let sys = SecondOrder::new(wn, zeta, gain, dt);
        let mut x = Vector2::zeros();
        for n in 1..=300 {
            x = sys.step(&x, 1.0);
            let want = second_order_step_response(wn, zeta, gain, f64::from(n) * dt);
            assert!(
                (x[0] - want).abs() < 1e-13,
                "ζ = {zeta}, step {n}: {} vs {want}",
                x[0]
            );
        }
    }
}

#[test]
#[allow(clippy::float_cmp)] // Zero overshoot is exact.
fn step_characteristics_match_their_formulas() {
    // ζ = 0.5: 16.3 % overshoot, at the peak of the response.
    let os = peak_overshoot(0.5);
    assert!((os - 0.163_033).abs() < 1e-6);
    let (wn, zeta) = (2.0_f64, 0.5_f64);
    let peak_t = core::f64::consts::PI / (wn * (1.0 - zeta * zeta).sqrt());
    assert!((second_order_step_response(wn, zeta, 1.0, peak_t) - (1.0 + os)).abs() < 1e-15);
    assert_eq!(peak_overshoot(1.0), 0.0);
    assert_eq!(peak_overshoot(2.0), 0.0);
    assert!((settling_time_s(2.0, 0.5) - 4.0).abs() < 1e-15);
}

#[test]
fn zoh_halvings_cover_the_norm() {
    let a = SMatrix::<f64, 2, 2>::new(-50.0, 20.0, -30.0, -80.0);
    let b = SMatrix::<f64, 2, 1>::new(1.0, 2.0);
    // Any count past the needed one gives the same answer to rounding.
    let (ad4, _) = zoh_with_halvings(&a, &b, 0.1, 5);
    let (ad9, _) = zoh_with_halvings(&a, &b, 0.1, 9);
    assert!((ad4 - ad9).amax() < 1e-15);
    // Huge norms are refused, not looped on.
    let huge = SMatrix::<f64, 2, 2>::new(1e300, 0.0, 0.0, 0.0);
    assert!(zoh(&huge, &b, 1.0).is_err());
    assert!(zoh(&a, &b, f64::NAN).is_err());
    // An unstable pole over a long step overflows f64 (e^1000) and is
    // refused; the stable mirror decays to zero and is fine.
    let unstable = SMatrix::<f64, 1, 1>::new(1_000.0);
    let input = SMatrix::<f64, 1, 1>::new(1.0);
    assert_eq!(zoh(&unstable, &input, 1.0), Err(LinalgError::Overflow));
    let (ad, bd) = zoh(&(-unstable), &input, 1.0).unwrap();
    assert!(ad[0].abs() < f64::MIN_POSITIVE, "{ad}");
    assert!((bd[0] - 1e-3).abs() < 1e-15, "{bd}");
    // A count past the bound is taken as the bound.
    let (capped, _) = zoh_with_halvings(&a, &b, 0.1, u32::MAX);
    let (bound, _) = zoh_with_halvings(&a, &b, 0.1, MAX_ZOH_HALVINGS);
    assert_eq!(capped, bound);
}

#[test]
fn traces_with_derivatives() {
    let m = model!(|x| {
        let lag = FirstOrder::new(x[0], x[1], x[2]);
        let mut out = vec![lag.a, lag.b, lag.step(x[3], x[4])];
        out.push(first_order_step_response(x[0], x[1], x[3]));
        // ζ = x[5] on both sides of 1 across the two points.
        let sys = SecondOrder::new(x[1], x[5], x[0], x[2]);
        out.extend(sys.a.iter().copied());
        out.extend(sys.b.iter().copied());
        out.extend(sys.step(&Vector2::new(x[3], x[4]), x[0]).iter().copied());
        out.push(second_order_step_response(x[1], x[5], x[0], x[3]));
        out.push(peak_overshoot(x[5]));
        out.push(settling_time_s(x[1], x[5]));
        let a = SMatrix::<_, 2, 2>::new(x[0], x[1], -x[1], -x[5]);
        let b = SMatrix::<_, 2, 1>::new(x[4], x[3]);
        let (ad, bd) = zoh_with_halvings(&a, &b, x[2], 3);
        out.extend(ad.iter().chain(bd.iter()).copied());
        let (ad, bd) = tustin(&a, &b, x[2]).unwrap();
        out.extend(ad.iter().chain(bd.iter()).copied());
        let (ad, bd) = forward_euler(&a, &b, x[2]);
        out.extend(ad.iter().chain(bd.iter()).copied());
        let (ad, bd) = backward_euler(&a, &b, x[2]).unwrap();
        out.extend(ad.iter().chain(bd.iter()).copied());
        out
    });
    let points: [&[f64]; 3] = [
        &[0.3, 4.0, 0.05, 0.7, -1.2, 0.4],
        &[1.2, 7.0, 0.02, -0.3, 2.0, 1.8],
        &[0.5, 3.0, 0.04, 0.2, 0.5, 1.0],
    ];
    assert_differentiable(&m, &points, &Options::default());
}
