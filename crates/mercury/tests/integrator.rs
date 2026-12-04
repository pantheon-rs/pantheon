//! Fixed-step integrators: ports of Metis `tests/math/test_integrator_step.cpp`,
//! observed order of accuracy, long-run Verlet energy, and native-vs-traced
//! agreement with Jacobians checked against finite differences.

use mercury::integrator::{
    SecondOrderStep, euler_step, rk2_step, rk4_step, rk45_step, rkn4_step, stormer_verlet_step,
};
use mercury::testing::{Model, Options, assert_differentiable};
use mercury::{Error, Function, Scalar};

fn decay<T: Scalar>(_t: T, y: &[T]) -> Vec<T> {
    vec![-y[0]]
}

/// `[y, v]' = [v, -ω² y]` with `ω = 2`.
fn oscillator<T: Scalar>(_t: T, s: &[T]) -> Vec<T> {
    vec![s[1], -s[0] * 4.0]
}

fn spring<T: Scalar>(_t: T, q: &[T]) -> Vec<T> {
    q.iter().map(|&qi| -qi).collect()
}

#[derive(Clone, Copy, Debug)]
enum Method {
    Euler,
    Rk2,
    Rk4,
    Rk45,
}

fn step<T: Scalar>(
    method: Method,
    f: impl FnMut(T, &[T]) -> Vec<T>,
    x: &[T],
    t: T,
    dt: T,
) -> Vec<T> {
    match method {
        Method::Euler => euler_step(f, x, t, dt),
        Method::Rk2 => rk2_step(f, x, t, dt),
        Method::Rk4 => rk4_step(f, x, t, dt),
        Method::Rk45 => rk45_step(f, x, t, dt).map(|s| s.y5),
    }
    .unwrap()
}

/// Global error at `t = 1` after `n` steps of `method` on the oscillator
/// from `[1, 0]`; the exact solution is `[cos 2t, -2 sin 2t]`.
fn oscillator_error(method: Method, n: u32) -> f64 {
    let dt = 1.0 / f64::from(n);
    let mut x = vec![1.0, 0.0];
    for i in 0..n {
        x = step(method, oscillator, &x, f64::from(i) * dt, dt);
    }
    (x[0] - 2.0_f64.cos()).hypot(x[1] + 2.0 * 2.0_f64.sin())
}

fn decay_error(method: Method, n: u32) -> f64 {
    let dt = 1.0 / f64::from(n);
    let mut y = vec![1.0];
    for i in 0..n {
        y = step(method, decay, &y, f64::from(i) * dt, dt);
    }
    (y[0] - (-1.0_f64).exp()).abs()
}

fn observed_order(error: impl Fn(u32) -> f64, n: u32) -> f64 {
    (error(n) / error(2 * n)).log2()
}

// ---- Metis ports ---------------------------------------------------------

#[test]
fn euler_steps() {
    assert!((euler_step(decay, &[1.0], 0.0, 0.1).unwrap()[0] - 0.9).abs() < 1e-12);
    let constant = euler_step(|_t: f64, _y: &[f64]| vec![2.0], &[0.0], 0.0, 0.5).unwrap();
    assert!((constant[0] - 1.0).abs() < 1e-12);
}

#[test]
fn rk2_and_rk4_single_steps() {
    let exact = (-0.1_f64).exp();
    assert!((rk2_step(decay, &[1.0], 0.0, 0.1).unwrap()[0] - exact).abs() < 1e-3);
    assert!((rk4_step(decay, &[1.0], 0.0, 0.1).unwrap()[0] - exact).abs() < 1e-5);

    let s = rk4_step(oscillator, &[1.0, 0.0], 0.0, 0.1).unwrap();
    assert!((s[0] - 0.2_f64.cos()).abs() < 1e-5);
    assert!((s[1] + 2.0 * 0.2_f64.sin()).abs() < 1e-4);
}

#[test]
fn rk4_many_steps() {
    let (lambda, y0, n) = (0.5, 2.5, 100);
    let dt = 1.0 / f64::from(n);
    let mut y = vec![y0];
    for i in 0..n {
        y = rk4_step(
            |_t, y: &[f64]| vec![-lambda * y[0]],
            &y,
            f64::from(i) * dt,
            dt,
        )
        .unwrap();
    }
    assert!((y[0] - y0 * (-lambda).exp()).abs() < 1e-8);
}

#[test]
fn rk45_solutions_and_error_estimate() {
    let r = rk45_step(decay, &[1.0], 0.0, 0.1).unwrap();
    let exact = (-0.1_f64).exp();
    assert!((r.y5[0] - exact).abs() < 1e-6);
    assert!((r.y4[0] - exact).abs() < 1e-5);
    assert!(r.error < 1e-6);
    assert!((r.error - (r.y5[0] - r.y4[0]).abs()).abs() < 1e-18);

    let stiff = |_t: f64, y: &[f64]| vec![-10.0 * y[0]];
    let small = rk45_step(stiff, &[1.0], 0.0, 0.01).unwrap();
    let large = rk45_step(stiff, &[1.0], 0.0, 0.1).unwrap();
    assert!(small.error < large.error);
}

#[test]
fn rkn4_single_step() {
    let SecondOrderStep { q, v } =
        rkn4_step(|_t, q: &[f64]| vec![-4.0 * q[0]], &[1.0], &[0.0], 0.0, 0.1).unwrap();
    // Local error is O(dt⁵): (ω dt)⁵ / 120 ≈ 2.7e-6 in q, twice that in v.
    // Metis asserted 5e-6 on v with stages that are only third order.
    assert!((q[0] - 0.2_f64.cos()).abs() < 1e-6);
    assert!((v[0] + 2.0 * 0.2_f64.sin()).abs() < 1e-5);
    // On a linear system the step equals classic RK4 on [q, v].
    let rk4 = rk4_step(oscillator, &[1.0, 0.0], 0.0, 0.1).unwrap();
    assert!((q[0] - rk4[0]).abs() < 1e-15 && (v[0] - rk4[1]).abs() < 1e-15);
}

#[test]
fn stormer_verlet_single_step() {
    // q'' = -q from (1, 0), dt = 0.1: q = 1 - dt²/2, v = -dt (1 - dt²/4).
    let SecondOrderStep { q, v } = stormer_verlet_step(spring, &[1.0], &[0.0], 0.0, 0.1).unwrap();
    assert!((q[0] - 0.995).abs() < 1e-14);
    assert!((v[0] + 0.099_75).abs() < 1e-14);
}

// ---- Order of accuracy ---------------------------------------------------

#[test]
fn observed_order_matches_theory() {
    for (method, order) in [
        (Method::Euler, 1.0),
        (Method::Rk2, 2.0),
        (Method::Rk4, 4.0),
        (Method::Rk45, 5.0),
    ] {
        // RK45 reaches roundoff quickly; use coarser grids for it.
        let n = if order > 4.5 { 8 } else { 32 };
        let on_decay = observed_order(|n| decay_error(method, n), n);
        let on_oscillator = observed_order(|n| oscillator_error(method, n), n);
        assert!(
            (on_decay - order).abs() < 0.15,
            "{method:?} on y' = -y: observed {on_decay}, expected {order}"
        );
        assert!(
            (on_oscillator - order).abs() < 0.15,
            "{method:?} on the oscillator: observed {on_oscillator}, expected {order}"
        );
    }
}

#[test]
fn rk45_embedded_solution_is_fourth_order() {
    let error = |n: u32| {
        let dt = 1.0 / f64::from(n);
        let mut x = vec![1.0, 0.0];
        for i in 0..n {
            x = rk45_step(oscillator, &x, f64::from(i) * dt, dt).unwrap().y4;
        }
        (x[0] - 2.0_f64.cos()).hypot(x[1] + 2.0 * 2.0_f64.sin())
    };
    let order = observed_order(error, 16);
    assert!((order - 4.0).abs() < 0.15, "observed {order}");
}

#[test]
fn second_order_steppers_observed_order() {
    // q'' = -4q from (1, 0), exact q = cos 2t, v = -2 sin 2t at t = 1.
    let error = |verlet: bool, n: u32| {
        let dt = 1.0 / f64::from(n);
        let (mut q, mut v) = (vec![1.0], vec![0.0]);
        for i in 0..n {
            let accel = |_t: f64, q: &[f64]| vec![-4.0 * q[0]];
            let t = f64::from(i) * dt;
            let s = if verlet {
                stormer_verlet_step(accel, &q, &v, t, dt)
            } else {
                rkn4_step(accel, &q, &v, t, dt)
            }
            .unwrap();
            (q, v) = (s.q, s.v);
        }
        (q[0] - 2.0_f64.cos()).hypot(v[0] + 2.0 * 2.0_f64.sin())
    };
    let verlet = observed_order(|n| error(true, n), 32);
    let rkn4 = observed_order(|n| error(false, n), 32);
    assert!((verlet - 2.0).abs() < 0.15, "Verlet observed {verlet}");
    assert!((rkn4 - 4.0).abs() < 0.15, "RKN4 observed {rkn4}");
}

#[test]
fn verlet_energy_stays_bounded_over_ten_thousand_steps() {
    // H = (v² + q²)/2. Verlet conserves a modified energy, so the energy
    // error oscillates at O(dt²) instead of drifting: the last thousand
    // steps are no worse than the first thousand.
    let dt = 0.2;
    let energy = |q: &[f64], v: &[f64]| 0.5 * (v[0] * v[0] + q[0] * q[0]);
    let (mut q, mut v) = (vec![1.0], vec![0.0]);
    let e0 = energy(&q, &v);
    let mut drift = Vec::new();
    for i in 0..10_000 {
        let s = stormer_verlet_step(spring, &q, &v, f64::from(i) * dt, dt).unwrap();
        (q, v) = (s.q, s.v);
        drift.push((energy(&q, &v) - e0).abs());
    }
    let max = |d: &[f64]| d.iter().copied().fold(0.0, f64::max);
    let (early, late) = (max(&drift[..1000]), max(&drift[9000..]));
    assert!(max(&drift) < 6e-3, "max energy error {}", max(&drift));
    assert!(
        late < early * 1.01,
        "energy error grew from {early} to {late}"
    );
}

// ---- Native against traced -----------------------------------------------

/// Three steps of every integrator on a damped, forced pendulum
/// `θ'' = -sin θ - 0.1 θ' + 0.3 cos t`. Input `[θ, ω, t, dt]`; output the
/// final states of all six steppers and the RK45 error estimate.
struct Pendulum;

impl Model for Pendulum {
    fn eval<T: Scalar>(&self, input: &[T]) -> Vec<T> {
        let (t0, dt) = (input[2], input[3]);
        let time = |i: u8| t0 + dt * f64::from(i);
        let rhs = |t: T, s: &[T]| vec![s[1], -s[0].sin() - s[1] * 0.1 + t.cos() * 0.3];
        let accel = |t: T, q: &[T]| vec![-q[0].sin() + t.cos() * 0.3];
        let mut out = Vec::new();
        for method in [Method::Euler, Method::Rk2, Method::Rk4, Method::Rk45] {
            let mut state = input[..2].to_vec();
            for i in 0..3 {
                state = step(method, rhs, &state, time(i), dt);
            }
            out.extend(state);
        }
        let mut error = T::from(0.0);
        let mut state = input[..2].to_vec();
        for i in 0..3 {
            let result = rk45_step(rhs, &state, time(i), dt).unwrap();
            error = error + result.error;
            state = result.y5;
        }
        out.push(error);
        for verlet in [true, false] {
            let (mut q, mut v) = (vec![input[0]], vec![input[1]]);
            for i in 0..3 {
                let next = if verlet {
                    stormer_verlet_step(accel, &q, &v, time(i), dt)
                } else {
                    rkn4_step(accel, &q, &v, time(i), dt)
                }
                .unwrap();
                (q, v) = (next.q, next.v);
            }
            out.extend(q);
            out.extend(v);
        }
        out
    }
}

#[test]
fn steps_agree_native_and_traced_and_differentiate() {
    let points: &[&[f64]] = &[
        &[0.3, -0.2, 0.0, 0.1],
        &[2.0, 1.5, 1.7, 0.25],
        &[-1.0, 0.0, -3.0, 0.05],
    ];
    assert_differentiable(&Pendulum, points, &Options::default());
}

#[test]
fn traced_steps_are_symbolic_in_state_time_and_step() {
    // Metis `SymbolicEulerStep` / `SymbolicRK4Step` / `SymbolicStormerVerletStep`.
    let f = Function::trace(
        "steps",
        &[("x", 1), ("t", 1), ("dt", 1)],
        &["euler", "rk4", "q", "v"],
        |a| {
            let (x, t, dt) = (&a[0], a[1][0], a[2][0]);
            let vv = mercury::Sym::from(0.0);
            let SecondOrderStep { q, v } = stormer_verlet_step(spring, x, &[vv], t, dt).unwrap();
            vec![
                euler_step(decay, x, t, dt).unwrap(),
                rk4_step(decay, x, t, dt).unwrap(),
                q,
                v,
            ]
        },
    )
    .unwrap();
    let out = f.eval(&[&[1.0], &[0.0], &[0.1]]).unwrap();
    assert!((out[0][0] - 0.9).abs() < 1e-14);
    assert!((out[1][0] - (-0.1_f64).exp()).abs() < 1e-5);
    assert!((out[2][0] - 0.995).abs() < 1e-14);
    assert!((out[3][0] + 0.099_75).abs() < 1e-14);
}

// ---- Errors --------------------------------------------------------------

#[test]
fn wrong_lengths_are_shape_errors() {
    let bad = |_t: f64, _y: &[f64]| vec![0.0];
    for result in [
        euler_step(bad, &[1.0, 2.0], 0.0, 0.1),
        rk2_step(bad, &[1.0, 2.0], 0.0, 0.1),
        rk4_step(bad, &[1.0, 2.0], 0.0, 0.1),
        rk45_step(bad, &[1.0, 2.0], 0.0, 0.1).map(|r| r.y5),
        stormer_verlet_step(bad, &[1.0, 2.0], &[0.0, 0.0], 0.0, 0.1).map(|r| r.q),
        rkn4_step(bad, &[1.0, 2.0], &[0.0, 0.0], 0.0, 0.1).map(|r| r.q),
    ] {
        assert!(
            matches!(
                result,
                Err(Error::Shape {
                    expected: 2,
                    got: 1,
                    ..
                })
            ),
            "{result:?}"
        );
    }
    assert!(matches!(
        stormer_verlet_step(spring, &[1.0], &[0.0, 0.0], 0.0, 0.1),
        Err(Error::Shape { .. })
    ));
    assert!(matches!(
        rkn4_step(spring, &[1.0], &[0.0, 0.0], 0.0, 0.1),
        Err(Error::Shape { .. })
    ));
}
