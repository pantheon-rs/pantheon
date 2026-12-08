//! Lambert's problem against published examples and against propagating
//! the answer.

use atlas::linalg::Vector3;
use vulcan::orbital::InertialState;
use vulcan::orbital::lambert::{Branch, Direction, LambertError, lambert};
use vulcan::orbital::propagation::propagate;

const GM: f64 = 3.986_004_418e14;

fn km(x: f64, y: f64, z: f64) -> Vector3<f64> {
    Vector3::new(x, y, z) * 1000.0
}

/// Curtis, *Orbital Mechanics for Engineering Students*, example 5.2,
/// to the digits printed there.
#[test]
fn curtis_example_5_2() {
    let gm = 398_600e9;
    let arc = lambert(
        &km(5_000.0, 10_000.0, 2_100.0),
        &km(-14_600.0, 2_500.0, 7_000.0),
        3_600.0,
        gm,
        Direction::Prograde,
        0,
        None,
    )
    .unwrap();
    assert!(
        (arc.v1_mps - km(-5.9925, 1.9254, 3.2456)).norm() < 0.1,
        "{}",
        arc.v1_mps
    );
    assert!(
        (arc.v2_mps - km(-3.3125, -4.1966, -0.385_29)).norm() < 0.1,
        "{}",
        arc.v2_mps
    );
}

/// Vallado, *Fundamentals of Astrodynamics and Applications*, 4th ed.,
/// example 7-5, to the digits printed there.
#[test]
fn vallado_example_7_5() {
    let arc = lambert(
        &km(15_945.34, 0.0, 0.0),
        &km(12_214.838_99, 10_249.467_31, 0.0),
        76.0 * 60.0,
        GM,
        Direction::Prograde,
        0,
        None,
    )
    .unwrap();
    assert!(
        (arc.v1_mps - km(2.058_913, 2.915_965, 0.0)).norm() < 1e-2,
        "{}",
        arc.v1_mps
    );
    assert!(
        (arc.v2_mps - km(-3.451_565, 0.910_315, 0.0)).norm() < 1e-2,
        "{}",
        arc.v2_mps
    );
}

/// Every solution, propagated from the first position for the time of
/// flight, arrives at the second with the second velocity.
#[test]
fn solutions_propagate_to_the_target() {
    let r1 = km(7_000.0, 0.0, 0.0);
    let mut solved = 0;
    for angle_deg in [5.0, 60.0, 150.0, 179.0, 181.0, 250.0, 355.0] {
        let angle = f64::to_radians(angle_deg);
        let r2 = km(12_000.0 * angle.cos(), 12_000.0 * angle.sin(), 3_000.0);
        for tof in [600.0, 3_600.0, 20_000.0, 100_000.0] {
            for direction in [Direction::Prograde, Direction::Retrograde] {
                for (revolutions, branch) in [
                    (0, None),
                    (1, Some(Branch::Left)),
                    (1, Some(Branch::Right)),
                    (2, Some(Branch::Left)),
                    (2, Some(Branch::Right)),
                ] {
                    let Ok(arc) = lambert(&r1, &r2, tof, GM, direction, revolutions, branch) else {
                        assert!(revolutions > 0, "{angle_deg}°, {tof} s, {direction:?}");
                        continue;
                    };
                    solved += 1;
                    let what =
                        format!("{angle_deg}°, {tof} s, {direction:?}, {revolutions} {branch:?}");
                    let end = propagate(
                        &InertialState {
                            r_m: r1,
                            v_mps: arc.v1_mps,
                        },
                        tof,
                        GM,
                    );
                    assert!(
                        (end.r_m - r2).norm() / r2.norm() < 1e-9,
                        "{what}: {:e}",
                        (end.r_m - r2).norm()
                    );
                    assert!(
                        (end.v_mps - arc.v2_mps).norm() / arc.v2_mps.norm() < 1e-9,
                        "{what}"
                    );
                    let h_z = r1.cross(&arc.v1_mps).z;
                    assert_eq!(h_z > 0.0, direction == Direction::Prograde, "{what}");
                    assert!(
                        arc.iterations <= 10,
                        "{what}: {} iterations",
                        arc.iterations
                    );
                }
            }
        }
    }
    assert!(solved > 80, "only {solved} solved");
}

/// Two branches with the same revolutions are different orbits.
#[test]
fn branches_differ() {
    let (r1, r2) = (km(7_000.0, 0.0, 0.0), km(0.0, 9_000.0, 0.0));
    let left = lambert(
        &r1,
        &r2,
        30_000.0,
        GM,
        Direction::Prograde,
        1,
        Some(Branch::Left),
    )
    .unwrap();
    let right = lambert(
        &r1,
        &r2,
        30_000.0,
        GM,
        Direction::Prograde,
        1,
        Some(Branch::Right),
    )
    .unwrap();
    assert!((left.v1_mps - right.v1_mps).norm() > 10.0);
}

#[test]
fn errors() {
    let (r1, r2) = (km(7_000.0, 0.0, 0.0), km(0.0, 9_000.0, 0.0));
    let solve = |r2: &Vector3<f64>, tof: f64, revolutions: u32, branch: Option<Branch>| {
        lambert(&r1, r2, tof, GM, Direction::Prograde, revolutions, branch).err()
    };
    assert_eq!(solve(&r2, 0.0, 0, None), Some(LambertError::InvalidInput));
    assert_eq!(
        solve(&r2, f64::NAN, 0, None),
        Some(LambertError::InvalidInput)
    );
    assert_eq!(
        solve(&Vector3::zeros(), 1_000.0, 0, None),
        Some(LambertError::InvalidInput)
    );
    for bad in [
        km(f64::INFINITY, 0.0, 0.0),
        km(0.0, f64::NAN, 0.0),
        km(f64::INFINITY, f64::NEG_INFINITY, 0.0),
    ] {
        assert_eq!(
            solve(&bad, 1_000.0, 0, None),
            Some(LambertError::InvalidInput),
            "{bad:?}"
        );
    }
    for gm in [f64::INFINITY, f64::NAN, 0.0, -GM] {
        assert_eq!(
            lambert(&r1, &r2, 1_000.0, gm, Direction::Prograde, 0, None).err(),
            Some(LambertError::InvalidInput),
            "GM {gm}"
        );
    }
    assert_eq!(
        solve(&km(-9_000.0, 0.0, 0.0), 1_000.0, 0, None),
        Some(LambertError::Collinear)
    );
    assert_eq!(
        solve(&r2, 1_000.0, 1, None),
        Some(LambertError::MissingBranch)
    );
    // One revolution of the smaller orbit alone takes more than 1000 s.
    assert_eq!(
        solve(&r2, 1_000.0, 1, Some(Branch::Left)),
        Some(LambertError::TooManyRevolutions)
    );
}

/// Times of flight just either side of the parabolic time, where the
/// solver switches to Battin's series, still propagate to the target.
#[test]
fn near_parabolic_transfers_propagate_to_the_target() {
    let r1 = km(7_000.0, 0.0, 0.0);
    for angle_deg in [30.0, 120.0, 240.0] {
        let angle = f64::to_radians(angle_deg);
        let r2 = km(9_000.0 * angle.cos(), 9_000.0 * angle.sin(), 500.0);
        // Euler's parabolic time of flight for the short way round.
        let c = (r2 - r1).norm();
        let s = (r1.norm() + r2.norm() + c) / 2.0;
        let short = r1.cross(&r2).z > 0.0;
        let sign = if short { 1.0 } else { -1.0 };
        let t_p = (2.0 / GM).sqrt() / 3.0 * (s.powf(1.5) - sign * (s - c).powf(1.5));
        for factor in [0.999, 0.9999, 1.0, 1.0001, 1.001] {
            let tof = t_p * factor;
            let what = format!("{angle_deg}°, {factor} t_p");
            let arc = lambert(&r1, &r2, tof, GM, Direction::Prograde, 0, None).unwrap();
            let end = propagate(
                &InertialState {
                    r_m: r1,
                    v_mps: arc.v1_mps,
                },
                tof,
                GM,
            );
            assert!(
                (end.r_m - r2).norm() / r2.norm() < 1e-9,
                "{what}: {:e}",
                (end.r_m - r2).norm()
            );
            assert!(
                (end.v_mps - arc.v2_mps).norm() / arc.v2_mps.norm() < 1e-9,
                "{what}"
            );
            // Near the parabola the energy is near zero.
            let energy = arc.v1_mps.norm_squared() / 2.0 - GM / r1.norm();
            assert!(energy.abs() < 2e-2 * GM / r1.norm(), "{what}: {energy}");
        }
    }
}
