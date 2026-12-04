//! Value-dependent branching written once for `f64` and `Sym`: `if_else`
//! for two-way branches, `select` for switch-like ones, `sigmoid_blend` for
//! a differentiable switch. Rust's `if` cannot branch on a traced value.

#![allow(clippy::float_cmp)] // Traced branches reproduce native ones exactly.

use mercury::{Function, Scalar, gt, if_else, lt, select, sigmoid_blend};

/// `-1` below `-1`, `1` above `1`, `x` in between: nested `if_else`.
fn saturate<T: Scalar>(x: T) -> T {
    let one = T::from(1.0);
    if_else(lt(x, -one), -one, if_else(gt(x, one), one, x))
}

/// Drag coefficient by Mach regime: the first true condition wins.
fn drag_coefficient<T: Scalar>(mach: T) -> T {
    select(
        &[
            lt(mach, T::from(0.3)),
            lt(mach, T::from(0.8)),
            lt(mach, T::from(1.2)),
        ],
        &[T::from(0.02), T::from(0.025), T::from(0.05)],
        T::from(0.03),
    )
    .expect("one value per condition")
}

/// Skin friction: both branches are multi-step and both are always computed.
fn skin_friction<T: Scalar>(reynolds: T, velocity: T) -> T {
    let turbulent = (velocity / 343.0).powi(2) * 0.144 + 1.0;
    let turbulent = turbulent * 0.074 / reynolds.powf(T::from(0.2));
    let laminar = T::from(1.328) / reynolds.sqrt();
    if_else(gt(reynolds, T::from(5e5)), turbulent, laminar)
}

/// ISA temperature: lapse rate in the troposphere, constant above 11 km.
fn temperature<T: Scalar>(altitude: T) -> T {
    let tropopause = 288.15 - 0.0065 * 11_000.0;
    if_else(
        lt(altitude, T::from(11_000.0)),
        T::from(288.15) - altitude * 0.0065,
        T::from(tropopause),
    )
}

/// Lift coefficient: linear below 15° of incidence, stalled above.
fn lift_coefficient<T: Scalar>(alpha_deg: T, reynolds: T) -> T {
    let cl_max = if_else(lt(reynolds, T::from(1e5)), T::from(1.2), T::from(1.5));
    if_else(
        lt(alpha_deg.abs(), T::from(15.0)),
        alpha_deg * 0.1,
        cl_max * alpha_deg.sign(),
    )
}

/// `n / d`, or `0` where `|d| < 1e-10`. The guarded denominator keeps the
/// unused branch finite: both arms are computed, and a NaN or infinity there
/// would poison derivatives even though `if_else` discards its value.
fn safe_division<T: Scalar>(n: T, d: T) -> T {
    let small = lt(d.abs(), T::from(1e-10));
    if_else(small, T::from(0.0), n / if_else(small, T::from(1.0), d))
}

fn main() -> mercury::Result<()> {
    println!("saturate: {:?}", [-2.0, 0.5, 3.0].map(saturate));
    println!(
        "drag coefficient at Mach 0.2, 0.5, 0.95, 2.0: {:?}",
        [0.2, 0.5, 0.95, 2.0].map(drag_coefficient)
    );
    println!(
        "skin friction at Re 1e5 (laminar), 1e6 (turbulent): {:.6}, {:.6}",
        skin_friction(1e5, 50.0),
        skin_friction(1e6, 50.0)
    );
    println!(
        "ISA temperature at 0, 5, 11, 15 km: {:?} K",
        [0.0, 5e3, 11e3, 15e3].map(temperature)
    );
    println!(
        "10 / 2 = {}, 5 / 1e-15 = {} (guarded)",
        safe_division(10.0, 2.0),
        safe_division(5.0, 1e-15)
    );

    // The same branching code traced: one graph, exact derivatives per branch.
    let lift = Function::trace("lift", &[("alpha", 1)], &["cl"], |x| {
        vec![vec![lift_coefficient(x[0][0], mercury::Sym::from(2e5))]]
    })?;
    let slope = lift.jacobian(0, 0)?;
    for alpha in [5.0, 20.0] {
        let traced = lift.eval(&[&[alpha]])?[0][(0, 0)];
        assert_eq!(traced, lift_coefficient(alpha, 2e5));
        println!(
            "lift at {alpha}°: {traced}, slope {} per degree",
            slope.eval(&[&[alpha]])?[0][(0, 0)]
        );
    }

    // A differentiable switch: blend the two lift laws smoothly around 15°.
    let smooth = Function::trace("smooth_lift", &[("alpha", 1)], &["cl"], |x| {
        let a = x[0][0];
        let linear = a * 0.1;
        let stalled = mercury::Sym::from(1.5);
        vec![vec![sigmoid_blend(
            a,
            mercury::Sym::from(15.0),
            linear,
            stalled,
            mercury::Sym::from(2.0),
        )]]
    })?;
    let smooth_slope = smooth.jacobian(0, 0)?;
    for alpha in [5.0, 15.0, 25.0] {
        println!(
            "blended lift at {alpha}°: {:.6}, slope {:.6}",
            smooth.eval(&[&[alpha]])?[0][(0, 0)],
            smooth_slope.eval(&[&[alpha]])?[0][(0, 0)]
        );
    }

    // Every branch above agrees with its traced graph.
    let all = Function::trace("branches", &[("x", 2)], &["y"], |x| {
        let (a, b) = (x[0][0], x[0][1]);
        vec![vec![
            saturate(a),
            drag_coefficient(a),
            skin_friction(b, a),
            temperature(b),
            safe_division(a, b),
        ]]
    })?;
    for point in [[0.5, 2e5], [1.0, 1e6], [-3.0, 12_000.0], [2.0, 0.0]] {
        let native = [
            saturate(point[0]),
            drag_coefficient(point[0]),
            skin_friction(point[1], point[0]),
            temperature(point[1]),
            safe_division(point[0], point[1]),
        ];
        let traced = all.eval(&[&point])?;
        for (n, t) in native.iter().zip(traced[0].as_slice()) {
            assert!(
                n == t || (n.is_nan() && t.is_nan()),
                "{point:?}: {n} vs {t}"
            );
        }
    }
    println!("native and traced agree on every branch");
    Ok(())
}
